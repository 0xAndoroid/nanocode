use std::{
    collections::VecDeque,
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    ClaudeClient, HarnessFamily, ModelSelection, Nanocode, Thinking, Tools,
    antigravity::{AntigravityHarness, Auth, Endpoint, GoogleBuilder, Route},
    backend::Prompt,
    claude::{sim::Mutation as ClaudeMutation, transport::SenderTransport},
    codex::transport::host::{
        ConnectedHost, HostConnectRequest, HostError, HostFuture, HostHttpResponse, HostTransport,
        send_http,
    },
    durability::{SessionRecord, SessionStore},
    hedge::{HedgePolicy, Hedging},
    http::{BoxFuture, Error, Request, Response, Sender},
    session_host::{
        Delivery, Driven, InboxHost, LoggedEvent, Next, PassEnd, Submission, TurnInbox,
        TurnLog, TurnRecord, TurnState,
    },
};
use nanocode_agent::GateLog;
use nanocode_gatelog::{Codec, MemoryGates};
use nanocode_gates::{GateConfig, GateFacts, GateStateStore, Policy, SharedGates, Window};
use nanocode_tool_host::effects::EffectClass;
use nanocode_backend_codex::{client, sim::Mutation as CodexMutation};
use nanocode_http::sim::Mutation as HttpMutation;
use nanocode_subagents::sim::Mutation as SubagentsMutation;
use nanocode_sync::Atom;
use serde_json::{Value, json};

mod appends;
mod continued;
mod delivered;
mod fenced;
mod forked;
mod identified;
mod lost;
mod moved;
mod persist;
mod pinned;
mod reopened;
mod retry;
mod stall;
mod unresolved;

use crate::{
    antigravitydurable::Gemini,
    executor::{Clock, Ended},
    requestclose::pumped,
    rng::{FNV_OFFSET, Rng, fnv},
    steercarry::{epoch, event_stream},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000000057a1";
const REQUEST: &str = "host-interrupted";
const PROMPT: &str = "HOSTSTOP look the value up and answer";
const TOOL: &str = "lookup";
const FOUND: &str = "found-value";
const ANSWER: &str = "answered after the pause";
const UNKNOWN_OUTCOME: &str = "Tool execution interrupted by a host crash; outcome unknown.";
const CHILD_TASK: &str = "CHILDTASK look the value up";
const CHILD_MARK: &str = "CHILDTASK";
const COMPLETION_MARK: &str = "<subagent_completion";
const WAITING: &str = "waiting for the child";
const CHILD_DONE: &str = "child finished";
const BASE_URL: &str = "http://model.sim/v1";
const CLAUDE_MODEL: &str = "claude-haiku-5-5";
const CODEX_MODEL: &str = "gpt-6-luna";
const GEMINI_MODEL: &str = "gemini-4-neon";
const FAILURES_MAX: u64 = 2;
const EPOCHS_MAX: u64 = 3;
const DRIVES_MAX: u64 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostInterruptMutation {
    None,
    InterruptIgnored,
    CodexIdentifiedRefused,
    CodexReopenErrorDropped,
    ClaudeIdentifiedRefused,
    ReadyStopsRoot,
    CodexNudgeReplyReplaces,
    PersistenceNudgeIgnoresPolicy,
    SubmitKeepsTurn,
    TurnRateLimitUnclassified,
    FirstRetryPatientFloor,
    GenerationEofRetried,
    GenerationEofBeforeSelection,
    ModelProgressDeadlineDisabled,
    AntigravityFactsJournalOnStore,
    AntigravityFactsResumeExecutes,
    BlindRestart,
    PendingWireDrops,
    ResumedCacheTtlUpgraded,
    BoundaryUnpinned,
    FirstStartUnpinned,
    MixedStartPinned,
    ResumableReread,
    RecoveredTurnsDropped,
    GateTurnsUnread,
    TakeoverUnclaimed,
    FencedLogReused,
    UnansweredTurnsKept,
    ReopenedTurnsKept,
    TakenLogReopened,
    SendingKept,
    ForkTurnsUnhooked,
    SqliteForgottenGatesKept,
    SubmitDropsPendingOutput,
}

impl HostInterruptMutation {
    const ALL: [Self; 33] = [
        Self::InterruptIgnored,
        Self::CodexIdentifiedRefused,
        Self::CodexReopenErrorDropped,
        Self::ClaudeIdentifiedRefused,
        Self::ReadyStopsRoot,
        Self::CodexNudgeReplyReplaces,
        Self::PersistenceNudgeIgnoresPolicy,
        Self::SubmitKeepsTurn,
        Self::TurnRateLimitUnclassified,
        Self::FirstRetryPatientFloor,
        Self::GenerationEofRetried,
        Self::GenerationEofBeforeSelection,
        Self::ModelProgressDeadlineDisabled,
        Self::AntigravityFactsJournalOnStore,
        Self::AntigravityFactsResumeExecutes,
        Self::BlindRestart,
        Self::PendingWireDrops,
        Self::ResumedCacheTtlUpgraded,
        Self::BoundaryUnpinned,
        Self::FirstStartUnpinned,
        Self::MixedStartPinned,
        Self::ResumableReread,
        Self::RecoveredTurnsDropped,
        Self::GateTurnsUnread,
        Self::TakeoverUnclaimed,
        Self::FencedLogReused,
        Self::UnansweredTurnsKept,
        Self::ReopenedTurnsKept,
        Self::TakenLogReopened,
        Self::SendingKept,
        Self::ForkTurnsUnhooked,
        Self::SqliteForgottenGatesKept,
        Self::SubmitDropsPendingOutput,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::InterruptIgnored => "interrupt_ignored",
            Self::CodexIdentifiedRefused => "codex_identified_refused",
            Self::CodexReopenErrorDropped => "codex_reopen_error_dropped",
            Self::ClaudeIdentifiedRefused => "claude_identified_refused",
            Self::ReadyStopsRoot => "ready_stops_root",
            Self::CodexNudgeReplyReplaces => "codex_nudge_reply_replaces",
            Self::PersistenceNudgeIgnoresPolicy => "persistence_nudge_ignores_policy",
            Self::SubmitKeepsTurn => "submit_keeps_turn",
            Self::TurnRateLimitUnclassified => "turn_rate_limit_unclassified",
            Self::FirstRetryPatientFloor => "first_retry_patient_floor",
            Self::GenerationEofRetried => "generation_eof_retried",
            Self::GenerationEofBeforeSelection => "generation_eof_before_selection",
            Self::ModelProgressDeadlineDisabled => "model_progress_deadline_disabled",
            Self::AntigravityFactsJournalOnStore => "antigravity_facts_journal_on_store",
            Self::AntigravityFactsResumeExecutes => "antigravity_facts_resume_executes",
            Self::BlindRestart => "blind_restart",
            Self::PendingWireDrops => "pending_wire_drops",
            Self::ResumedCacheTtlUpgraded => "resumed_cache_ttl_upgraded",
            Self::BoundaryUnpinned => "boundary_unpinned",
            Self::FirstStartUnpinned => "first_start_unpinned",
            Self::MixedStartPinned => "mixed_start_pinned",
            Self::ResumableReread => "resumable_reread",
            Self::RecoveredTurnsDropped => "recovered_turns_dropped",
            Self::GateTurnsUnread => "gate_turns_unread",
            Self::TakeoverUnclaimed => "gates_takeover_unclaimed",
            Self::FencedLogReused => "fenced_log_reused",
            Self::UnansweredTurnsKept => "unanswered_turns_kept",
            Self::ReopenedTurnsKept => "reopened_turns_kept",
            Self::TakenLogReopened => "taken_log_reopened",
            Self::SendingKept => "sending_kept",
            Self::ForkTurnsUnhooked => "fork_turns_unhooked",
            Self::SqliteForgottenGatesKept => "sqlite_forgotten_gates_kept",
            Self::SubmitDropsPendingOutput => "submit_drops_pending_output",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        std::iter::once(Self::None)
            .chain(Self::ALL)
            .find(|mutation| mutation.name() == name)
    }

    pub fn names() -> String {
        Self::ALL
            .iter()
            .map(|mutation| mutation.name())
            .collect::<Vec<_>>()
            .join("|")
    }

    fn apply(self) {
        use nanocode_agent_core::backend::sim::{Mutation, mutate};
        nanocode_tool_host::sim::mutate(match self {
            Self::PersistenceNudgeIgnoresPolicy => {
                nanocode_tool_host::sim::Mutation::PersistenceNudgeIgnoresPolicy
            }
            _ => nanocode_tool_host::sim::Mutation::None,
        });
        nanocode_gatelog::sim::mutate(match self {
            Self::SqliteForgottenGatesKept => {
                nanocode_gatelog::sim::Mutation::SqliteForgottenGatesKept
            }
            _ => nanocode_gatelog::sim::Mutation::None,
        });
        mutate(match self {
            Self::UnansweredTurnsKept => Mutation::UnansweredTurnsKept,
            Self::ReopenedTurnsKept => Mutation::ReopenedTurnsKept,
            _ => Mutation::None,
        });
        nanocode_http::sim::mutate(match self {
            Self::InterruptIgnored => HttpMutation::InterruptIgnored,
            _ => HttpMutation::None,
        });
        nanocode_backend_codex::sim::mutate(match self {
            Self::CodexIdentifiedRefused => CodexMutation::IdentifiedRefused,
            Self::CodexReopenErrorDropped => CodexMutation::ReopenErrorDropped,
            Self::CodexNudgeReplyReplaces => CodexMutation::NudgeReplyReplacesFinal,
            Self::SubmitDropsPendingOutput => CodexMutation::SubmitDropsPendingOutput,
            _ => CodexMutation::None,
        });
        client::sim::mutate(match self {
            Self::TurnRateLimitUnclassified => client::sim::Mutation::TurnRateLimitUnclassified,
            Self::FirstRetryPatientFloor => client::sim::Mutation::FirstRetryPatientFloor,
            Self::GenerationEofRetried => client::sim::Mutation::GenerationEofRetried,
            Self::GenerationEofBeforeSelection => {
                client::sim::Mutation::GenerationEofBeforeSelection
            }
            Self::ModelProgressDeadlineDisabled => {
                client::sim::Mutation::ModelProgressDeadlineDisabled
            }
            _ => client::sim::Mutation::None,
        });
        nanocode::claude::sim::mutate(match self {
            Self::ClaudeIdentifiedRefused => ClaudeMutation::IdentifiedRefused,
            Self::PendingWireDrops => ClaudeMutation::PendingWireDrops,
            Self::ResumedCacheTtlUpgraded => ClaudeMutation::ResumedCacheTtlUpgraded,
            _ => ClaudeMutation::None,
        });
        nanocode_backend_antigravity::sim::mutate(match self {
            Self::AntigravityFactsJournalOnStore => nanocode_backend_antigravity::sim::Mutation::FactsJournalOnStore,
            Self::AntigravityFactsResumeExecutes => nanocode_backend_antigravity::sim::Mutation::FactsResumeExecutes,
            _ => nanocode_backend_antigravity::sim::Mutation::None,
        });
        nanocode_gates::sim::mutate(match self {
            Self::BoundaryUnpinned => nanocode_gates::sim::Mutation::BoundaryUnpinned,
            Self::FirstStartUnpinned => nanocode_gates::sim::Mutation::FirstStartUnpinned,
            Self::MixedStartPinned => nanocode_gates::sim::Mutation::MixedStartPinned,
            Self::ResumableReread => nanocode_gates::sim::Mutation::ResumableReread,
            Self::TakeoverUnclaimed => nanocode_gates::sim::Mutation::TakeoverUnclaimed,
            Self::TakenLogReopened => nanocode_gates::sim::Mutation::TakenLogReopened,
            Self::SendingKept => nanocode_gates::sim::Mutation::SendingKept,
            _ => nanocode_gates::sim::Mutation::None,
        });
        nanocode_agent::gate_log_sim::mutate(match self {
            Self::RecoveredTurnsDropped => nanocode_agent::gate_log_sim::Mutation::RecoveredTurnsDropped,
            Self::GateTurnsUnread => nanocode_agent::gate_log_sim::Mutation::TurnsUnread,
            Self::FencedLogReused => nanocode_agent::gate_log_sim::Mutation::FencedLogReused,
            Self::ForkTurnsUnhooked => nanocode_agent::gate_log_sim::Mutation::ForkTurnsUnhooked,
            _ => nanocode_agent::gate_log_sim::Mutation::None,
        });
        nanocode_subagents::sim::mutate(match self {
            Self::ReadyStopsRoot => SubagentsMutation::ReadyStopsRoot,
            Self::SubmitKeepsTurn => SubagentsMutation::SubmitKeepsTurn,
            _ => SubagentsMutation::None,
        });
        nanocode::session_host::inbox_sim::mutate(match self {
            Self::BlindRestart => nanocode::session_host::inbox_sim::Mutation::BlindRestart,
            _ => nanocode::session_host::inbox_sim::Mutation::None,
        });
    }

}

#[derive(Clone, Copy, Debug, Default)]
pub struct HostInterruptStats {
    pub seeds: u64,
    pub cases: u64,
    pub epochs: u64,
    pub interrupts: u64,
    pub failures: u64,
    pub identified: u64,
    pub moved: u64,
    pub unresolved: u64,
    pub lost_appends: u64,
    pub delivered: u64,
    pub pinned: u64,
    pub pinned_gates: u64,
    pub pinned_at_risk_gates: u64,
    pub pinned_turns: u64,
    pub pinned_rounds: u64,
    pub pinned_render_reads: u64,
    pub pinned_renders: u64,
    pub pinned_history: u64,
    pub pinned_open_reads: u64,
    pub pinned_opens: u64,
    pub pinned_life_reads: u64,
    pub pinned_direct_gates: u64,
    pub pinned_direct_opens: u64,
    pub model_calls: u64,
    pub facts_only: u64,
    pub facts_only_epochs: u64,
}

impl HostInterruptStats {
    pub const fn add(&mut self, other: &Self) {
        self.seeds += other.seeds;
        self.cases += other.cases;
        self.epochs += other.epochs;
        self.interrupts += other.interrupts;
        self.failures += other.failures;
        self.identified += other.identified;
        self.moved += other.moved;
        self.unresolved += other.unresolved;
        self.lost_appends += other.lost_appends;
        self.delivered += other.delivered;
        self.pinned += other.pinned;
        self.pinned_gates += other.pinned_gates;
        self.pinned_at_risk_gates += other.pinned_at_risk_gates;
        self.pinned_turns += other.pinned_turns;
        self.pinned_rounds += other.pinned_rounds;
        self.pinned_render_reads += other.pinned_render_reads;
        self.pinned_renders += other.pinned_renders;
        self.pinned_history += other.pinned_history;
        self.pinned_open_reads += other.pinned_open_reads;
        self.pinned_opens += other.pinned_opens;
        self.pinned_life_reads += other.pinned_life_reads;
        self.pinned_direct_gates += other.pinned_direct_gates;
        self.pinned_direct_opens += other.pinned_direct_opens;
        self.model_calls += other.model_calls;
        self.facts_only += other.facts_only;
        self.facts_only_epochs += other.facts_only_epochs;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Claude,
    Codex,
    Gemini,
}

const BACKENDS: [Backend; 3] = [Backend::Claude, Backend::Codex, Backend::Gemini];

impl Backend {
    const fn ends_submitted_turns(self) -> bool {
        matches!(self, Self::Codex)
    }

    fn selection(self) -> ModelSelection {
        match self {
            Self::Claude => ModelSelection::new(HarnessFamily::Claude, CLAUDE_MODEL),
            Self::Codex => ModelSelection::new(HarnessFamily::Codex, CODEX_MODEL),
            Self::Gemini => ModelSelection::new(
                HarnessFamily::new(nanocode::antigravity::FAMILY),
                GEMINI_MODEL,
            ),
        }
    }

    fn extract(self) -> Arc<dyn nanocode_gates::Extract> {
        let tools = vec![TOOL.to_owned()];
        match self {
            Self::Claude => Arc::new(nanocode::claude::durability::ClaudeExtract::new(tools)),
            Self::Codex => Arc::new(nanocode_backend_codex::durability::CodexExtract::new(
                false, tools,
            )),
            Self::Gemini => Arc::new(nanocode_backend_antigravity::AntigravityExtract::new(tools)),
        }
    }

    fn conversation(self, body: &str) -> Vec<Value> {
        let key = match self {
            Self::Claude => "messages",
            Self::Codex => "input",
            Self::Gemini => "contents",
        };
        serde_json::from_str::<Value>(body)
            .ok()
            .and_then(|value| value.get(key).and_then(Value::as_array).cloned())
            .unwrap_or_default()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Fail,
    Interrupt,
    RetryEof,
    CutAfterOutput,
    LosingEof,
    Call,
    Answer,
    Spawn,
    Wait,
    Submit,
    Finish,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pause {
    BeforeHeaders,
    BodyError,
    PrematureEnd,
}

#[derive(Clone, Copy, Debug)]
struct Case {
    backend: Backend,
    delegated: bool,
    pause: Pause,
    tool_first: bool,
    failures: u64,
    again: bool,
    reopen: bool,
    facts_only: bool,
}

impl Case {
    fn of(seed: u64, backend: Backend, facts_only: bool) -> Self {
        assert!(!facts_only || backend == Backend::Gemini);
        let label = if facts_only {
            format!("host_interrupt {backend:?} facts-only")
        } else {
            format!("host_interrupt {backend:?}")
        };
        let mut rng = Rng::derive(seed, &label);
        let delegated = backend == Backend::Claude && rng.chance(500_000);
        Self {
            backend,
            delegated,
            pause: if rng.chance(500_000) {
                Pause::BodyError
            } else {
                Pause::BeforeHeaders
            },
            tool_first: !delegated && rng.chance(500_000),
            failures: rng.range(0, FAILURES_MAX),
            again: !delegated && rng.chance(250_000),
            reopen: delegated || rng.chance(500_000),
            facts_only,
        }
    }

    fn script(self) -> VecDeque<Step> {
        let mut steps = VecDeque::new();
        if self.delegated {
            return steps;
        }
        if self.tool_first {
            steps.push_back(Step::Call);
        }
        steps.extend((0..self.failures).map(|_| Step::Fail));
        if self.backend == Backend::Codex && self.pause != Pause::PrematureEnd {
            steps.push_back(Step::RetryEof);
        }
        steps.push_back(Step::Interrupt);
        if self.again {
            steps.push_back(if self.pause == Pause::PrematureEnd {
                Step::CutAfterOutput
            } else {
                Step::Interrupt
            });
        }
        if self.pause == Pause::PrematureEnd {
            steps.push_back(Step::LosingEof);
        }
        steps.push_back(Step::Answer);
        steps
    }

    const fn interrupts(self) -> u64 {
        if self.again { 2 } else { 1 }
    }
}

struct Wire {
    backend: Backend,
    delegated: bool,
    pause: Pause,
    script: Atom<VecDeque<Step>>,
    failing: AtomicU64,
    paused: AtomicBool,
    cut: AtomicBool,
    sent: Atom<Vec<(Step, String)>>,
    lookups: AtomicU64,
    interruptions: AtomicU64,
    session_id: Atom<String>,
    hedging: Arc<Hedging>,
}

enum Reply {
    Tool(&'static str, Value),
    Text(&'static str),
}

impl Wire {
    async fn delegated_step(&self, body: &str) -> Step {
        let messages = Backend::Claude.conversation(body);
        let child = messages
            .first()
            .is_some_and(|message| message.to_string().contains(CHILD_MARK));
        let answered = messages.iter().any(|message| {
            message["content"].as_array().is_some_and(|blocks| {
                blocks
                    .iter()
                    .any(|block| block["type"].as_str() == Some("tool_result"))
            })
        });
        let completed = messages
            .iter()
            .any(|message| message.to_string().contains(COMPLETION_MARK));
        if !child && answered && !completed {
            while !self.cut.load(Ordering::Acquire) {
                nanocode_platform::sleep(Duration::from_millis(5)).await;
            }
        }
        if self.paused.load(Ordering::Acquire) {
            return Step::Interrupt;
        }
        match (child, answered) {
            (true, true) => Step::Finish,
            (true, false) if self.cut.load(Ordering::Acquire) => Step::Submit,
            (true, false)
                if self
                    .failing
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                        left.checked_sub(1)
                    })
                    .is_ok() =>
            {
                Step::Fail
            }
            (true, false) => {
                self.cut.store(true, Ordering::Release);
                self.paused.store(true, Ordering::Release);
                Step::Interrupt
            }
            (false, _) if completed => Step::Answer,
            (false, true) => Step::Wait,
            (false, false) => Step::Spawn,
        }
    }

    fn reply(&self, step: Step, number: usize) -> Result<Response, Error> {
        let reply = match step {
            Step::Fail => {
                return Err(Error::new("the model gateway is overloaded")
                    .retryable(true)
                    .unsent(true));
            }
            Step::RetryEof | Step::LosingEof => return Ok(premature_end(false)),
            Step::CutAfterOutput => return Ok(premature_end(true)),
            Step::Interrupt if self.pause == Pause::PrematureEnd => {
                return Ok(premature_end(false));
            }
            Step::Interrupt if self.pause == Pause::BodyError => return Ok(self.cut_stream(number)),
            Step::Interrupt => {
                return Err(Error::new("the host is pausing this run").interrupted(true));
            }
            Step::Call => Reply::Tool(TOOL, json!({})),
            Step::Answer => Reply::Text(ANSWER),
            Step::Spawn => Reply::Tool(
                "python",
                json!({"description": "Spawn a worker", "code": format!("spawned = tools.spawn_agent(role=\"worker\", task=\"{CHILD_TASK}\", harness=None, model=None, thinking=None, reasoning_mode=None, output_contract={{\"kind\": \"string\"}})\nprint(\"spawned\", spawned[\"agent_id\"])")}),
            ),
            Step::Wait => Reply::Text(WAITING),
            Step::Submit => Reply::Tool(
                "python",
                json!({"description": "Submit result", "code": format!("result = tools.submit_result(output=\"{FOUND}\")\nprint(json.dumps(result))")}),
            ),
            Step::Finish => Reply::Text(CHILD_DONE),
        };
        let body = match self.backend {
            Backend::Claude => claude_events(number, &reply),
            Backend::Codex => codex_events(number, &reply).trim_end().to_owned(),
            Backend::Gemini => gemini_events(&reply),
        };
        Ok(Response::new(
            nanocode_http::types::StatusCode::OK,
            event_stream(),
            Box::pin(nanocode_sync::stream::once(
                async move { Ok(body.into_bytes()) },
            )),
        ))
    }
}

impl Wire {
    fn cut_stream(&self, number: usize) -> Response {
        let reply = Reply::Text(ANSWER);
        let mut body = match self.backend {
            Backend::Claude => claude_events(number, &reply),
            Backend::Codex => codex_events(number, &reply),
            Backend::Gemini => gemini_events(&reply),
        }
        .into_bytes();
        body.truncate(body.len() / 2);
        Response::new(
            nanocode_http::types::StatusCode::OK,
            event_stream(),
            Box::pin(nanocode_sync::stream::iter([
                Ok(body),
                Err(Error::new("the host is pausing this run").interrupted(true)),
            ])),
        )
    }
}

fn claude_events(number: usize, reply: &Reply) -> String {
    let (block, delta, stop) = match reply {
        Reply::Tool(name, input) => (
            json!({"type": "tool_use", "id": format!("toolu_stop{number}"), "name": name, "input": {}}),
            json!({"type": "input_json_delta", "partial_json": input.to_string()}),
            "tool_use",
        ),
        Reply::Text(text) => (
            json!({"type": "text", "text": ""}),
            json!({"type": "text_delta", "text": text}),
            "end_turn",
        ),
    };
    crate::server::events(
        CLAUDE_MODEL,
        &format!("stop{number}"),
        &block,
        Some(delta),
        stop,
    )
}

fn premature_end(after_output: bool) -> Response {
    let mut body =
        b"data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_cut\"}}\n\n".to_vec();
    if after_output {
        body.extend_from_slice(
            b"data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n",
        );
    }
    Response::new(
        nanocode_http::types::StatusCode::OK,
        event_stream(),
        Box::pin(nanocode_sync::stream::once(async move { Ok(body) })),
    )
}

fn codex_events(number: usize, reply: &Reply) -> String {
    let id = format!("resp_stop{number}");
    let item = match reply {
        Reply::Tool(name, input) => json!({
            "type": "function_call",
            "id": format!("fc_stop{number}"),
            "call_id": format!("call_stop{number}"),
            "name": name,
            "arguments": input.to_string(),
        }),
        Reply::Text(text) => json!({
            "type": "message",
            "id": format!("msg_stop{number}"),
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        }),
    };
    [
        json!({"type": "response.created", "response": {"id": id}}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
        json!({"type": "response.completed", "response": {"id": id, "status": "completed", "output": [], "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}),
    ]
    .iter()
    .map(|event| {
        format!(
            "event: {}\ndata: {event}\n\n",
            event
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
        )
    })
    .collect()
}

fn gemini_events(reply: &Reply) -> String {
    let part = match reply {
        Reply::Tool(name, input) => json!({"functionCall": {"name": name, "args": input}}),
        Reply::Text(text) => json!({"text": text}),
    };
    let chunk = json!({
        "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
        "modelVersion": GEMINI_MODEL,
    });
    format!("data: {chunk}\n\n")
}

#[derive(Clone)]
struct Model(Arc<Wire>);

impl Sender for Model {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            nanocode_platform::sleep(Duration::from_millis(10)).await;
            let body = String::from_utf8_lossy(&request.body.collect().await?).into_owned();
            let step = if self.0.delegated {
                self.0.delegated_step(&body).await
            } else {
                self.0
                    .script
                    .update(VecDeque::pop_front)
                    .unwrap_or(Step::Answer)
            };
            let number = self.0.sent.update(|sent| {
                sent.push((step, body.clone()));
                sent.len()
            });
            if self.0.pause == Pause::PrematureEnd && matches!(step, Step::LosingEof | Step::Answer)
            {
                nanocode_platform::sleep(self.0.hedging.policy().floor).await;
            }
            self.0.reply(step, number)
        })
    }
}

impl HostTransport for Model {
    fn connect<'a>(
        &'a self,
        _request: HostConnectRequest<'a>,
    ) -> HostFuture<'a, Result<ConnectedHost, HostError>> {
        Box::pin(async { Err(HostError::new("the simulated host serves HTTPS only")) })
    }

    fn http<'a>(
        &'a self,
        request: HostConnectRequest<'a>,
        body: &'a str,
    ) -> HostFuture<'a, Result<HostHttpResponse, HostError>> {
        self.0
            .session_id
            .update(|id| request.session_id().clone_into(id));
        Box::pin(send_http(self, request, body))
    }

    fn interrupt_on_premature_generation_end(&self, session_id: &str) -> bool {
        if self.0.pause != Pause::PrematureEnd {
            return false;
        }
        if !self.0.session_id.read(|id| id == session_id) {
            return false;
        }
        self.0.interruptions.fetch_add(1, Ordering::AcqRel);
        true
    }

    fn sleep<'a>(&'a self, _session_id: &'a str, duration: Duration) -> HostFuture<'a, ()> {
        Box::pin(nanocode_platform::sleep(duration))
    }
}

struct Lookup(Arc<Wire>);

impl nanocode::FunctionHandler for Lookup {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            self.0.lookups.fetch_add(1, Ordering::AcqRel);
            Ok(Value::String(FOUND.to_owned()))
        })
    }
}

struct Inbox;

impl InboxHost for Inbox {
    fn publish(&self, _events: Vec<LoggedEvent>) -> nanocode::HostFuture<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }

    fn next<'a>(
        &'a self,
        _request_id: &'a str,
        _end: PassEnd,
        _delivery: &'a Delivery,
    ) -> nanocode::HostFuture<'a, Next> {
        Box::pin(async { Next::Done })
    }
}

struct GateProcess {
    inbox: TurnInbox<GateLog>,
    pump: nanocode::HostFuture<'static, ()>,
    facts: Arc<GateFacts>,
}

struct NoEffects;

impl nanocode_gates::Tools for NoEffects {
    fn effect(&self, _tool: &str) -> EffectClass {
        EffectClass::External
    }
}

fn assembled_gatelog(
    backend: Backend,
    delegated: bool,
    model: Model,
    lookup: Arc<dyn nanocode::FunctionHandler>,
    store: SessionStore,
    facts: Arc<GateFacts>,
) -> Result<Nanocode, String> {
    let mut tools = Tools::builder()
        .without_defaults()
        .tool(nanocode::FunctionTool::new(
            TOOL,
            "Look the value up",
            json!({"type": "object", "properties": {}}),
            lookup,
        ))
        .effect_gate(Arc::clone(&facts) as Arc<dyn nanocode_tool_host::effects::EffectGate>)
        .build()
        .map_err(|error| format!("tools: {error}"))?;
    if delegated {
        tools = tools.code_mode_host(crate::simpython::SimPythonHost::code_only());
    }
    let builder = Nanocode::builder(crate::context())
        .tools(tools)
        .runner_management(false)
        .thinking(Thinking::Low)
        .workspace(std::env::temp_dir())
        .durability(store);
    match backend {
        Backend::Claude => {
            let client = ClaudeClient::messages_api(
                BASE_URL,
                "sk-sim",
                Duration::from_secs(10),
                Duration::from_secs(600),
            )
            .map_err(|error| format!("claude client: {error}"))?
            .with_transport(SenderTransport(model));
            builder
                .claude(nanocode::ClaudeHarness::new(client).direct_tools_for(move |_| !delegated))
                .build()
        }
        Backend::Codex => {
            let mut openai =
                nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
                    .api_base_url(BASE_URL)
                    .transport(nanocode::codex::transport::ResponsesTransport::Https);
            if model.0.pause == Pause::PrematureEnd {
                openai = openai.hedging(Arc::clone(&model.0.hedging));
            }
            let openai = openai
                .host_transport(model)
                .model(nanocode::codex::Model::Luna)
                .build()
                .map_err(|error| format!("openai client: {error}"))?;
            builder
                .openai(nanocode::CodexHarness::new(openai).direct_tools_for(|_| true))
                .build()
        }
        Backend::Gemini => builder
            .google(
                AntigravityHarness::new()
                    .direct_tools_for(|_| true)
                    .endpoint(Endpoint {
                        base_url: "http://model.sim".to_owned(),
                        auth: Auth::ApiKey("sim".to_owned()),
                        user_agent: "sim".to_owned(),
                        route: Route::GeminiApi,
                        notice: None,
                    })
                    .sender(Arc::new(model))
                    .app_data(std::env::temp_dir().join("nanocode-sim-host-interrupt")),
            )
            .for_backend::<Gemini>()
            .model(GEMINI_MODEL)
            .build(),
    }
    .map_err(|error| format!("runtime build: {error}"))
}

async fn open_gatelog(gates: &Arc<MemoryGates>, wire: &Arc<Wire>) -> Result<GateProcess, String> {
    let facts = Arc::new(
        GateFacts::new(GateConfig {
            store: Arc::clone(gates) as SharedGates,
            policy: Policy {
                codec: Codec::Plain,
                at_risk: Default::default(),
                seen: Window::Turns(8),
                thinking: nanocode_gatelog::ThinkingRetention::Session,
            },
            extract: wire.backend.extract(),
            tools: Arc::new(NoEffects),
            workspace: None,
        })
        .pin_model_boundaries(),
    );
    let store = nanocode::session_store(GateStateStore::new(Arc::clone(&facts)))
        .map_err(|error| format!("session store: {error}"))?;
    let gate_log = GateLog::open(facts.log(SESSION), SESSION)
        .await
        .map_err(|error| format!("gate log: {error}"))?;
    let runtime = assembled_gatelog(
        wire.backend,
        wire.delegated,
        Model(Arc::clone(wire)),
        Arc::new(Lookup(Arc::clone(wire))),
        store.clone(),
        Arc::clone(&facts),
    )?;
    let record = SessionRecord::root(SESSION, wire.backend.selection(), None);
    let gate_log = Arc::new(gate_log);
    let (inbox, pump) = TurnInbox::open(
        (*runtime).clone(),
        &store,
        record,
        gate_log,
        Arc::new(Inbox),
        Duration::from_millis(5),
    )
    .await
    .map_err(|error| format!("open inbox: {error}"))?;
    Ok(GateProcess { inbox, pump, facts })
}

async fn gate_submit(process: &GateProcess) -> Result<(), String> {
    process
        .inbox
        .log()
        .submit(&Submission {
            request_id: REQUEST.to_owned(),
            prompt: Prompt::new(PROMPT),
            hand: None,
            metadata: serde_json::value::to_raw_value(&json!({})).expect("an empty object encodes"),
        })
        .await
        .map(drop)
        .map_err(|error| format!("submit: {error}"))
}

async fn gate_interrupted(process: &GateProcess, _wire: &Wire) -> Result<(), String> {
    let driven = process
        .inbox
        .drive(None)
        .await
        .map_err(|error| format!("drive: {error}"))?;
    let Driven::Interrupted(id) = driven else {
        let driven = match driven {
            Driven::Finished(record) => format!("a {:?} request", record.state),
            other => format!("{other:?}"),
        };
        return Err(format!("gatelog drive returned {driven} instead of Interrupted"));
    };
    if id != REQUEST {
        return Err(format!("the drive interrupted {id} instead of {REQUEST}"));
    }
    let state = process
        .inbox
        .log()
        .turn(REQUEST)
        .await
        .map(|record| record.map(|record| record.state))
        .map_err(|error| format!("turn: {error}"))?;
    if state != Some(TurnState::Running) {
        return Err(format!("the host-interrupted request is {state:?} instead of running"));
    }
    Ok(())
}

async fn gate_finished(process: &GateProcess) -> Result<TurnRecord, String> {
    for _ in 0..DRIVES_MAX {
        match process
            .inbox
            .drive(None)
            .await
            .map_err(|error| format!("drive: {error}"))?
        {
            Driven::Finished(record) => return Ok(record),
            Driven::Interrupted(_) => {
                return Err("a drive after the pause was interrupted again".to_owned());
            }
            Driven::Idle | Driven::Busy | Driven::Resumed(_) | Driven::Waiting(_) => {
                nanocode_platform::sleep(Duration::from_millis(50)).await;
            }
        }
    }
    Err(format!("the request did not finish in {DRIVES_MAX} drives"))
}

fn final_message(record: &TurnRecord) -> Option<String> {
    let outcome: Value = serde_json::from_str(record.result.as_ref()?.get()).ok()?;
    outcome
        .pointer("/ok/message")
        .and_then(Value::as_str)
        .map(str::to_owned)
}

#[derive(Default)]
struct Run {
    wrong: Vec<String>,
    epochs: u64,
}

fn simulate_case(seed: u64, case: Case) -> (Run, u64) {
    if case.delegated {
        return (Run::default(), 0);
    }
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let gates = Arc::new(MemoryGates::new());
    let wire = Arc::new(Wire {
        backend: case.backend,
        delegated: case.delegated,
        pause: case.pause,
        script: Atom::new(case.script()),
        failing: AtomicU64::new(case.failures),
        paused: AtomicBool::new(false),
        cut: AtomicBool::new(false),
        sent: Atom::new(Vec::new()),
        lookups: AtomicU64::new(0),
        interruptions: AtomicU64::new(0),
        session_id: Atom::new(String::new()),
        hedging: Arc::new(Hedging::new(HedgePolicy {
            quantile_percent: 100,
            cap_percent: 100,
            ..HedgePolicy::DEFAULT
        })),
    });
    let mut run = Run::default();
    let mut record = None;
    let mut interrupts = 0;
    for number in 0..EPOCHS_MAX {
        run.epochs += 1;
        wire.paused.store(false, Ordering::Release);
        let (ended, result) = epoch(
            seed,
            &clock,
            &format!("host_interrupt {case:?} {number}"),
            async {
                let mut process = open_gatelog(&gates, &wire).await?;
                let mut pump = std::mem::replace(&mut process.pump, Box::pin(async {}));
                pumped(&mut pump, async {
                    if number == 0 {
                        gate_submit(&process).await?;
                    }
                    let mut seen = 0;
                    while interrupts + seen < case.interrupts() {
                        gate_interrupted(&process, &wire).await?;
                        seen += 1;
                        if case.reopen {
                            process
                                .facts
                                .ack()
                                .await
                                .map_err(|error| format!("ack: {error}"))?;
                            return Ok((seen, None));
                        }
                    }
                    gate_finished(&process).await.map(|record| (seen, Some(record)))
                })
                .await
            },
        );
        match (ended, result) {
            (Ended::Finished, Some(Ok((seen, finished)))) => {
                interrupts += seen;
                if let Some(finished) = finished {
                    record = Some(finished);
                    break;
                }
            }
            (Ended::Finished, Some(Err(error))) => {
                run.wrong.push(format!("epoch {number}: {error}"));
                break;
            }
            (ended, _) => {
                let steps = wire
                    .sent
                    .read(|sent| sent.iter().map(|(step, _)| *step).collect::<Vec<_>>());
                run.wrong.push(format!(
                    "epoch {number} ended {ended:?} without a result after {steps:?}"
                ));
                break;
            }
        }
    }
    let sent = wire.sent.get();
    let calls = sent.len() as u64;
    if !run.wrong.is_empty() {
        return (run, calls);
    }
    let Some(record) = record else {
        run.wrong
            .push(format!("the request was still open after {EPOCHS_MAX} epochs"));
        return (run, calls);
    };
    if record.state != TurnState::Completed {
        run.wrong.push(format!(
            "the request resumed after the pause ended {:?}",
            record.state
        ));
    }
    let message = final_message(&record).unwrap_or_default();
    if message != ANSWER {
        run.wrong.push(format!(
            "the request resumed after the pause answered {message:?}"
        ));
    }
    let body = |step: Step| {
        sent.iter()
            .find(|(sent, _)| *sent == step)
            .map(|(_, body)| body.as_str())
            .unwrap_or_default()
    };
    let submits = sent.iter().filter(|(step, _)| *step == Step::Submit).count();
    if case.delegated && submits != 1 {
        run.wrong.push(format!(
            "the interrupted child submitted its result {submits} times instead of once"
        ));
    }
    if case.delegated && !body(Step::Answer).contains(FOUND) {
        run.wrong
            .push("the root answered without the interrupted child's result".to_owned());
    }
    if case.pause == Pause::PrematureEnd {
        let callbacks = wire.interruptions.load(Ordering::Acquire);
        if callbacks != interrupts {
            run.wrong.push(format!(
                "the host received {callbacks} callbacks for {interrupts} interruptions"
            ));
        }
    }
    let lookups = wire.lookups.load(Ordering::Acquire);
    let expected = u64::from(case.tool_first);
    if lookups != expected {
        run.wrong.push(format!(
            "the completed tool round ran {lookups} times instead of {expected}"
        ));
    }
    let rerun = if case.delegated { Step::Submit } else { Step::Answer };
    let (cut, resent) = (
        case.backend.conversation(body(Step::Interrupt)),
        case.backend.conversation(body(rerun)),
    );
    let recovered = |item: &Value| case.reopen && item.to_string().contains(UNKNOWN_OUTCOME);
    if let Some(at) = (0..cut.len().max(resent.len()))
        .find(|at| cut.get(*at) != resent.get(*at) && !resent.get(*at).is_some_and(recovered))
    {
        let shown = |item: Option<&Value>| item.map(Value::to_string).unwrap_or_default();
        run.wrong.push(format!(
            "the model call after the pause differs at item {at}: {:.200} instead of {:.200}",
            shown(resent.get(at)),
            shown(cut.get(at))
        ));
    }
    if case.facts_only {
        let prompts = body(rerun).matches(PROMPT).count();
        if prompts != 1 {
            run.wrong.push(format!(
                "the facts-only call after the pause holds the prompt {prompts} times instead of once"
            ));
        }
    }
    (run, calls)
}

fn simulate(seed: u64, mutation: HostInterruptMutation) -> Outcome {
    let mut stats = HostInterruptStats {
        seeds: 1,
        ..HostInterruptStats::default()
    };
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    if matches!(
        mutation,
        HostInterruptMutation::ForkTurnsUnhooked | HostInterruptMutation::SqliteForgottenGatesKept
    ) {
        wrong.extend(forked::simulate(seed));
        return Outcome {
            digest,
            stats,
            wrong: (!wrong.is_empty()).then(|| wrong.join(" | ")),
        };
    }
    if mutation == HostInterruptMutation::None {
        for identified in [false, true] {
            let (result, calls) = reopened::simulate_case(seed, identified);
            stats.model_calls += calls;
            digest = fnv(digest, format!("reopened {identified} {calls}").as_bytes());
            if let Err(error) = result {
                wrong.push(format!("reopened Claude (identified={identified}): {error}"));
            }
        }
    }
    if let Err(error) = retry::verify(seed) {
        wrong.push(error);
    }
    if let Err(error) = stall::verify(seed) {
        wrong.push(error);
    }
    if let Err(error) = pinned::verify_boundaries(seed) {
        wrong.push(error);
    }
    if matches!(
        mutation,
        HostInterruptMutation::None | HostInterruptMutation::FirstRetryPatientFloor
    ) && let Err(error) = retry::verify_first_retry(seed)
    {
        wrong.push(error);
    }
    let cases = BACKENDS
        .map(|backend| Case::of(seed, backend, false))
        .into_iter()
        .chain([
            Case::of(seed, Backend::Gemini, true),
            Case {
                backend: Backend::Codex,
                delegated: false,
                pause: Pause::PrematureEnd,
                tool_first: true,
                failures: 0,
                again: true,
                reopen: true,
                facts_only: false,
            },
        ]);
    for case in cases {
        let (run, calls) = simulate_case(seed, case);
        stats.cases += 1;
        stats.epochs += run.epochs;
        stats.interrupts += case.interrupts();
        stats.failures += case.failures;
        stats.model_calls += calls;
        digest = fnv(digest, format!("{case:?} {} {calls}", run.epochs).as_bytes());
        if case.facts_only {
            stats.facts_only += 1;
            stats.facts_only_epochs += run.epochs;
        }
        if !run.wrong.is_empty() {
            wrong.push(format!("{case:?}: {}", run.wrong.join("; ")));
        }
    }
    let plan = delivered::Plan::of(seed, Backend::Claude);
    for (pinning, host) in pinned::PINNINGS
        .into_iter()
        .flat_map(|pinning| pinned::HOSTS.map(|host| (pinning, host)))
    {
        let case = pinned::Case::of(seed, pinning, host);
        let (failed, calls, pinned, meters) = pinned::simulate_case(seed, &plan, case);
        stats.pinned += 1;
        match (pinning, host) {
            (pinned::Pinning::Pinned, pinned::Host::Runtime) => {
                stats.pinned_gates += meters.gates;
                stats.pinned_turns += meters.turns;
                stats.pinned_rounds += meters.rounds;
            }
            (pinned::Pinning::PinnedAtRisk, pinned::Host::Runtime) => {
                stats.pinned_at_risk_gates += meters.gates;
            }
            (_, pinned::Host::Direct) => stats.pinned_direct_gates += meters.gates,
        }
        stats.pinned_render_reads += meters.render_reads;
        stats.pinned_renders += meters.renders;
        stats.pinned_history += meters.history;
        stats.pinned_open_reads += meters.open_reads;
        stats.pinned_opens += meters.opens;
        stats.pinned_life_reads += meters.life_reads;
        if host == pinned::Host::Direct {
            stats.pinned_direct_opens += meters.opens;
        }
        stats.model_calls += calls;
        digest = fnv(
            digest,
            format!("pinned {case:?} {plan:?} {calls} {pinned:016x}").as_bytes(),
        );
        if !failed.is_empty() {
            wrong.push(format!("pinned {case:?} {plan:?}: {}", failed.join("; ")));
        }
    }
    let moved = moved::Case::of(seed);
    let (failed, calls) = moved::simulate_case(seed, moved);
    stats.moved += 1;
    stats.model_calls += calls;
    digest = fnv(digest, format!("moved {moved:?} {calls}").as_bytes());
    if !failed.is_empty() {
        wrong.push(format!("moved root {moved:?}: {}", failed.join("; ")));
    }
    for backend in BACKENDS {
        for durability in identified::DURABILITIES {
            if !durability.reaches(backend) {
                continue;
            }
            let (failed, calls) = identified::simulate_case(seed, backend, durability);
            stats.identified += 1;
            stats.model_calls += calls;
            digest = fnv(
                digest,
                format!("identified {backend:?} {durability:?} {calls}").as_bytes(),
            );
            if !failed.is_empty() {
                wrong.push(format!(
                    "identified child {backend:?} {durability:?}: {}",
                    failed.join("; ")
                ));
            }
        }
    }
    for follow_up in continued::FOLLOW_UPS {
        let (failed, calls) = continued::simulate_case(seed, follow_up);
        stats.model_calls += calls;
        digest = fnv(digest, format!("continued {follow_up:?} {calls}").as_bytes());
        if !failed.is_empty() {
            wrong.push(format!(
                "submitted child, follow-up {follow_up:?}: {}",
                failed.join("; ")
            ));
        }
    }
    if mutation == HostInterruptMutation::None {
        wrong.extend(forked::simulate(seed));
    }
    let (failed, calls) = fenced::simulate_case(seed);
    stats.model_calls += calls;
    digest = fnv(digest, format!("fenced {calls}").as_bytes());
    if !failed.is_empty() {
        wrong.push(format!("fenced owner: {}", failed.join("; ")));
    }
    for case in unresolved::cases() {
        let (failed, calls) = unresolved::simulate_case(seed, case);
        stats.unresolved += 1;
        stats.model_calls += calls;
        digest = fnv(digest, format!("unresolved {case:?} {calls}").as_bytes());
        if !failed.is_empty() {
            wrong.push(format!("unresolved append {case:?}: {}", failed.join("; ")));
        }
    }
    for case in appends::cases(seed) {
        let (failed, appends, calls) = appends::simulate_case(seed, case);
        stats.lost_appends += appends;
        stats.model_calls += calls;
        digest = fnv(
            digest,
            format!("appends {case:?} {appends} {calls}").as_bytes(),
        );
        if !failed.is_empty() {
            wrong.push(format!("lost append {case:?}: {}", failed.join("; ")));
        }
    }
    for lost in lost::LOSSES {
        let (failed, calls) = lost::simulate_case(seed, lost);
        stats.model_calls += calls;
        digest = fnv(digest, format!("lost {lost:?} {calls}").as_bytes());
        if !failed.is_empty() {
            wrong.push(format!("lost state {lost:?}: {}", failed.join("; ")));
        }
    }
    for (harness, follow_up) in persist::CASES {
        let (failed, calls) = persist::simulate_case(seed, harness, follow_up);
        stats.model_calls += calls;
        digest = fnv(
            digest,
            format!("persist {harness:?} {follow_up:?} {calls}").as_bytes(),
        );
        if !failed.is_empty() {
            wrong.push(format!(
                "persistence reply {harness:?} {follow_up:?}: {}",
                failed.join("; ")
            ));
        }
    }
    Outcome {
        digest,
        stats,
        wrong: (!wrong.is_empty()).then(|| wrong.join(" | ")),
    }
}

struct Outcome {
    digest: u64,
    stats: HostInterruptStats,
    wrong: Option<String>,
}

pub fn judge(
    seed: u64,
    mutation: HostInterruptMutation,
    twice: bool,
    verbose: bool,
    totals: &mut HostInterruptStats,
    _gatelog: bool,
) -> Option<String> {
    mutation.apply();
    let first = simulate(seed, mutation);
    totals.add(&first.stats);
    if verbose {
        println!("seed {seed} digest {:016x} {:?}", first.digest, first.stats);
    }
    if first.wrong.is_some() || !twice {
        return first.wrong;
    }
    let second = simulate(seed, mutation);
    (second.digest != first.digest || second.wrong.is_some()).then(|| {
        format!(
            "nondeterminism: digest {:016x} then {:016x}",
            first.digest, second.digest
        )
    })
}

pub fn replay(seed: u64, mutation: HostInterruptMutation) -> String {
    let mut command = format!("nanocode-sim --scenario host_interrupt --seed {seed}");
    if mutation != HostInterruptMutation::None {
        command.push_str(" --mutation ");
        command.push_str(mutation.name());
    }
    command
}

pub fn report(
    seeds: &Range<u64>,
    passed: u64,
    failed: u64,
    twice: bool,
    mutation: HostInterruptMutation,
    totals: &HostInterruptStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=host_interrupt mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        HostInterruptMutation::None if failed == 0 => ExitCode::SUCCESS,
        HostInterruptMutation::None => ExitCode::FAILURE,
        _ if failed > 0 => {
            println!("MUTATION {} caught by {failed} seeds", mutation.name());
            ExitCode::SUCCESS
        }
        _ => {
            println!("MUTATION {} NOT caught", mutation.name());
            ExitCode::FAILURE
        }
    }
}
