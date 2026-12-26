use std::{
    future::Future,
    path::PathBuf,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Agent, Nanocode, NanocodeError, PromptRequest, PromptRoute, SteerReceiptStatus, Tools, Turn,
};
use nanocode_durability_core::{Fact, FactLog, Input, InputKind, Marker, ModelOut, TurnStatus};
use nanocode_gatelog::MemoryGates;
use nanocode_gates::{GateFacts, SharedGates};
use nanocode_http::types::StatusCode;
use nanocode_sync::Atom;
use nanocode_types_core::{Prompt, UserInput};
use serde_json::{Value, json};

use crate::{
    cold_resume_wire::MeteredGates,
    executor::{Clock, Ended, Executor, Task},
    mocks::{
        Backend, CLAUDE_MODEL, Durability, ExternalEffects, GEMINI_MODEL, RuntimeConfig,
        WireResponse, anthropic_text_sse, anthropic_tool_use_sse, build_runtime,
        codex_function_call, codex_message, codex_output_sse, gate_facts_with, gemini_sse,
        scripted, spawn_default,
    },
    rng::{FNV_OFFSET, Rng, fnv},
    steercarry::HELD_IMAGE,
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000900e0e01";
const PI_MODEL: &str = "claude-opus-5-5";
const TOOL: &str = "probe";
const TOOLS: &str = "PROBE-THE-LEDGER";
const COMPACTS: &str = "\"type\":\"compaction_trigger\"";
const RESULT: &str = "ledger-result-mark";
const FIRST: &str = "mark-first";
const QUEUED: &str = "mark-queued";
const THIRD: &str = "mark-third";
const NEXT: &str = "mark-next";
const STEERS: [&str; 2] = ["steer-one", "steer-two"];
const PACE: Duration = Duration::from_millis(2);
const POLL: Duration = Duration::from_millis(5);
const SETTLED: Duration = Duration::from_secs(1);
const LIMIT: Duration = Duration::from_hours(1);
const POLLS: usize = 32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QueuedPromptMutation {
    #[default]
    None,
    OpenedBeforeEnded,
    ResumedBeforeClose,
    RefusedPromptKept,
    ClaudeWritesQueued,
    CodexWritesQueued,
    GeminiWritesQueued,
    CodexCancelQueuedNeedsAttempt,
    CodexFailureLeftPending,
    CodexEndedPromptAwaitsMedia,
    CodexFinishedSettlesPrompt,
    CodexInstallKeepsEndedPrompt,
    CodexRetryableFailureEnded,
    CodexRefusedStartBlocksInstall,
    PiForgetsUnreadSteers,
    GeminiEndsBeforeSteer,
    ClaudeLateEndKeepsSteers,
    ClaudeRemovedSteerContinues,
    DurableCancelledSteerAccepted,
    GeminiCancelBindsRetiredSteers,
}

impl QueuedPromptMutation {
    pub const ALL: &'static [Self] = &[
        Self::OpenedBeforeEnded,
        Self::ResumedBeforeClose,
        Self::RefusedPromptKept,
        Self::ClaudeWritesQueued,
        Self::CodexWritesQueued,
        Self::GeminiWritesQueued,
        Self::CodexCancelQueuedNeedsAttempt,
        Self::CodexFailureLeftPending,
        Self::CodexEndedPromptAwaitsMedia,
        Self::CodexFinishedSettlesPrompt,
        Self::CodexInstallKeepsEndedPrompt,
        Self::CodexRetryableFailureEnded,
        Self::CodexRefusedStartBlocksInstall,
        Self::PiForgetsUnreadSteers,
        Self::GeminiEndsBeforeSteer,
        Self::ClaudeLateEndKeepsSteers,
        Self::ClaudeRemovedSteerContinues,
        Self::DurableCancelledSteerAccepted,
        Self::GeminiCancelBindsRetiredSteers,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::OpenedBeforeEnded => "opened_before_ended",
            Self::ResumedBeforeClose => "resumed_before_close",
            Self::RefusedPromptKept => "refused_prompt_kept",
            Self::ClaudeWritesQueued => "claude_writes_queued",
            Self::CodexWritesQueued => "codex_writes_queued",
            Self::GeminiWritesQueued => "gemini_writes_queued",
            Self::CodexCancelQueuedNeedsAttempt => "codex_cancel_queued_needs_attempt",
            Self::CodexFailureLeftPending => "codex_failure_left_pending",
            Self::CodexEndedPromptAwaitsMedia => "codex_ended_prompt_awaits_media",
            Self::CodexFinishedSettlesPrompt => "codex_finished_settles_prompt",
            Self::CodexInstallKeepsEndedPrompt => "codex_install_keeps_ended_prompt",
            Self::CodexRetryableFailureEnded => "codex_retryable_failure_ended",
            Self::CodexRefusedStartBlocksInstall => "codex_refused_start_blocks_install",
            Self::PiForgetsUnreadSteers => "pi_forgets_unread_steers",
            Self::GeminiEndsBeforeSteer => "gemini_ends_before_steer",
            Self::ClaudeLateEndKeepsSteers => "claude_late_end_keeps_steers",
            Self::ClaudeRemovedSteerContinues => "claude_removed_steer_continues",
            Self::DurableCancelledSteerAccepted => "durable_cancelled_steer_accepted",
            Self::GeminiCancelBindsRetiredSteers => "gemini_cancel_binds_retired_steers",
        }
    }

    fn apply(self) {
        use nanocode::claude::sim as claude;
        use nanocode_agent::gate_log_sim as log;
        use nanocode_agent_core::backend::sim as agent;
        use nanocode_backend_antigravity::sim as gemini;
        use nanocode_backend_codex::sim as codex;
        use nanocode_backend_pi::sim as pi;
        use nanocode_durability::sim as durable;
        agent::mutate(match self {
            Self::OpenedBeforeEnded => agent::Mutation::OpenedBeforeEnded,
            Self::ResumedBeforeClose => agent::Mutation::ResumedBeforeClose,
            _ => agent::Mutation::None,
        });
        log::mutate(match self {
            Self::RefusedPromptKept => log::Mutation::RefusedPromptKept,
            _ => log::Mutation::None,
        });
        claude::mutate(match self {
            Self::ClaudeWritesQueued => claude::Mutation::QueuedPromptWritten,
            Self::ClaudeLateEndKeepsSteers => claude::Mutation::LateEndKeepsSteers,
            Self::ClaudeRemovedSteerContinues => claude::Mutation::RemovedSteerContinues,
            _ => claude::Mutation::None,
        });
        durable::mutate(match self {
            Self::DurableCancelledSteerAccepted => durable::Mutation::CancelledSteerStaysAccepted,
            _ => durable::Mutation::None,
        });
        codex::mutate(match self {
            Self::CodexWritesQueued => codex::Mutation::QueuedPromptWritten,
            Self::CodexCancelQueuedNeedsAttempt => codex::Mutation::CancelQueuedNeedsAttempt,
            Self::CodexFailureLeftPending => codex::Mutation::FactsFailureLeftPending,
            Self::CodexEndedPromptAwaitsMedia => codex::Mutation::EndedPromptAwaitsMedia,
            Self::CodexFinishedSettlesPrompt => codex::Mutation::FinishedSettlesPrompt,
            Self::CodexInstallKeepsEndedPrompt => codex::Mutation::InstallKeepsEndedPrompt,
            Self::CodexRetryableFailureEnded => codex::Mutation::RetryableFailureEnded,
            Self::CodexRefusedStartBlocksInstall => codex::Mutation::RefusedStartBlocksInstall,
            _ => codex::Mutation::None,
        });
        gemini::mutate(match self {
            Self::GeminiWritesQueued => gemini::Mutation::QueuedPromptWritten,
            Self::GeminiEndsBeforeSteer => gemini::Mutation::EndLeavesSteerUnsettled,
            Self::GeminiCancelBindsRetiredSteers => gemini::Mutation::CancelBindsRetiredSteers,
            _ => gemini::Mutation::None,
        });
        pi::mutate(match self {
            Self::PiForgetsUnreadSteers => pi::Mutation::UnreadSteersForgotten,
            _ => pi::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct QueuedPromptStats {
    pub cases: u64,
    pub started: u64,
    pub steered: u64,
    pub refused: u64,
    pub crashes: u64,
    pub unread: u64,
}

impl QueuedPromptStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.started += other.started;
        self.steered += other.steered;
        self.refused += other.refused;
        self.crashes += other.crashes;
        self.unread += other.unread;
    }
}

const BACKENDS: [Backend; 4] = [
    Backend::Claude,
    Backend::Codex,
    Backend::Gemini,
    Backend::Pi,
];

#[derive(Default)]
struct Model {
    sent: Atom<Vec<String>>,
    probes: AtomicU64,
    failing: AtomicBool,
    hold_model: AtomicBool,
    model_held: AtomicBool,
    hold_tool: AtomicBool,
    tool_held: AtomicBool,
}

async fn until(done: impl Fn() -> bool) {
    while !done() {
        nanocode_platform::sleep(POLL).await;
    }
}

fn answer(backend: Backend, number: usize, probed: bool, compacts: bool) -> String {
    let text = format!("answer-{number}.");
    let call = format!("call_{number}");
    match backend {
        Backend::Claude | Backend::Pi => {
            let model = match backend {
                Backend::Pi => PI_MODEL,
                _ => CLAUDE_MODEL,
            };
            let id = format!("msg_{number}");
            match probed {
                true => anthropic_tool_use_sse(&id, model, &call, TOOL, 100, 7),
                false => anthropic_text_sse(&id, model, &text, 100, 7),
            }
        }
        Backend::Codex => {
            let id = format!("resp_{number}");
            let item = match probed {
                _ if compacts => json!({
                    "type": "compaction", "id": format!("cmp_{number}"),
                    "encrypted_content": text,
                }),
                true => codex_function_call(&format!("fc_{number}"), &call, TOOL, "{}"),
                false => codex_message(&format!("msg_{number}"), &text),
            };
            codex_output_sse(&id, item, 100)
        }
        Backend::Gemini => {
            let part = match probed {
                true => json!({"functionCall": {"id": call, "name": TOOL, "args": {}}}),
                false => json!({"text": text}),
            };
            gemini_sse(part, 100, Some(GEMINI_MODEL))
        }
    }
}

async fn reply(backend: Backend, model: Arc<Model>, body: Vec<u8>) -> WireResponse {
    let body = String::from_utf8_lossy(&body).into_owned();
    let probed = body.matches(RESULT).count() < body.matches(TOOLS).count();
    let number = model.sent.update(|sent| {
        sent.push(body.clone());
        sent.len()
    });
    if model.hold_model.load(Ordering::Acquire) {
        model.model_held.store(true, Ordering::Release);
        until(|| !model.hold_model.load(Ordering::Acquire)).await;
    }
    if model.failing.load(Ordering::Acquire) {
        return WireResponse::Status(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"type": "error", "error": {
                "type": "api_error", "code": 500, "status": "INTERNAL",
                "message": "simulated outage",
            }}),
        );
    }
    let compacts = body.contains(COMPACTS);
    WireResponse::Sse(answer(backend, number, probed, compacts))
}

struct Probe(Arc<Model>);

impl nanocode::FunctionHandler for Probe {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            self.0.probes.fetch_add(1, Ordering::AcqRel);
            if self.0.hold_tool.load(Ordering::Acquire) {
                self.0.tool_held.store(true, Ordering::Release);
                until(|| !self.0.hold_tool.load(Ordering::Acquire)).await;
            }
            Ok(Value::String(RESULT.to_owned()))
        })
    }
}

fn assistant_tail(body: &str) -> bool {
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|json| {
            json.get("messages")?
                .as_array()?
                .last()?
                .get("role")?
                .as_str()
                .map(|role| role == "assistant")
        })
        .unwrap_or(false)
}

fn failed<E: std::fmt::Display>(what: &str) -> impl Fn(E) -> String + '_ {
    move |error| format!("{what}: {error}")
}

struct Session {
    backend: Backend,
    runtime: Nanocode,
    agent: Agent,
    facts: Arc<GateFacts>,
    gates: Arc<MeteredGates>,
    model: Arc<Model>,
}

impl Session {
    async fn open(backend: Backend, gates: MemoryGates, fresh: bool) -> Result<Self, String> {
        Self::open_with_ack(backend, gates, fresh, false).await
    }

    async fn open_with_ack(
        backend: Backend,
        gates: MemoryGates,
        fresh: bool,
        acknowledge: bool,
    ) -> Result<Self, String> {
        let model = Arc::new(Model::default());
        let wire = {
            let model = Arc::clone(&model);
            scripted(move |_url, body| reply(backend, Arc::clone(&model), body))
        };
        let gates = MeteredGates::paced(gates, PACE);
        let facts = gate_facts_with(
            backend,
            Arc::clone(&gates) as SharedGates,
            Arc::new(ExternalEffects),
            vec![TOOL.to_owned()],
        );
        let tools = Tools::builder()
            .without_defaults()
            .tool(nanocode::FunctionTool::new(
                TOOL,
                "Read the ledger",
                json!({"type": "object", "properties": {}}),
                Arc::new(Probe(Arc::clone(&model))),
            ))
            .build()
            .map_err(failed("tools"))?;
        let mut config = RuntimeConfig::new(
            Durability::Gates(Arc::clone(&facts)),
            PathBuf::from("/workspace"),
        );
        config.tools = Some(tools);
        config.direct_tools = Some(true);
        config.codex_store = Some(false);
        config.acknowledge_started = acknowledge;
        config.pi_model = PI_MODEL.to_owned();
        let runtime = build_runtime(backend, wire, config)?;
        let opened = match fresh {
            false => runtime.open_session(SESSION).await,
            true => spawn_default(&runtime, backend, SESSION).await,
        };
        let (agent, events) = opened.map_err(failed("open"))?;
        drop(events);
        if fresh {
            facts.log(SESSION).claim().await.map_err(failed("claim"))?;
        }
        Ok(Self {
            backend,
            runtime,
            agent,
            facts,
            gates,
            model,
        })
    }

    async fn started(backend: Backend) -> Result<Self, String> {
        let session = Self::open(backend, MemoryGates::new(), true).await?;
        session.ask("mark-old").await?;
        Ok(session)
    }

    async fn prompt(&self, text: &str) -> Result<Turn, String> {
        let id = named(text);
        self.agent
            .prompt(PromptRequest::new(text).request_id(id))
            .await
            .map_err(failed(id))
    }

    async fn ask(&self, text: &str) -> Result<String, String> {
        Ok(self
            .prompt(text)
            .await?
            .result()
            .await
            .map_err(failed(named(text)))?
            .final_message()
            .to_owned())
    }

    fn requests(&self) -> usize {
        self.model.sent.read(Vec::len)
    }

    async fn flushed(&self) -> Result<(), String> {
        self.agent.flush().await.map_err(failed("flush"))?;
        self.facts
            .log(SESSION)
            .ack()
            .await
            .map_err(failed("ack"))
            .map(drop)
    }

    async fn ordered(&self, expected: &[&str]) -> Result<(), String> {
        let replay = FactLog::replay(&*self.facts.log(SESSION))
            .await
            .map_err(failed("replay"))?;
        let mut turns: Vec<&str> = Vec::new();
        let mut open: Option<&str> = None;
        for (seq, fact) in &replay.facts {
            let turn = match fact {
                Fact::Input(Input {
                    turn,
                    kind: InputKind::Prompt,
                    ..
                }) => {
                    if let Some(open) = open {
                        return Err(format!(
                            "fact {seq} is the prompt of {turn} while {open} is open"
                        ));
                    }
                    open = Some(turn);
                    turns.push(turn);
                    continue;
                }
                Fact::Marker(Marker::Status {
                    turn,
                    status: TurnStatus::Finished { .. },
                }) => {
                    if open == Some(turn) {
                        open = None;
                        continue;
                    }
                    turn
                }
                Fact::ModelOut(ModelOut { turn, .. }) => turn,
                _ => continue,
            };
            if open != Some(turn) {
                return Err(format!(
                    "fact {seq} belongs to {turn} while {open:?} is open"
                ));
            }
        }
        if open.is_some() || !turns.ends_with(expected) {
            return Err(format!(
                "the log holds the turns {turns:?} with {open:?} open, not {expected:?}"
            ));
        }
        Ok(())
    }

    async fn settled_for(&self, next: &str) -> Result<(), String> {
        let reopened = self
            .runtime
            .prepare_serial_turn_with_status(&self.agent, next)
            .await
            .map_err(failed("prepare the next turn"))?;
        match reopened {
            true => Err(format!("a settled session was reopened before {next}")),
            false => Ok(()),
        }
    }

    async fn close(self) -> Result<(), String> {
        self.agent
            .shutdown()
            .await
            .map_err(failed("shutdown agent"))?;
        self.runtime
            .shutdown()
            .await
            .map_err(failed("shutdown runtime"))
    }

    async fn same_when_reopened(&self, expected: &[&str]) -> Result<u64, String> {
        self.flushed().await?;
        let reopened = Self::open(self.backend, self.gates.copied(), false).await?;
        let left = reopened.agent.interrupted_requests();
        if !left.is_empty() {
            return Err(format!("a reopened session runs {left:?} again"));
        }
        self.ordered(expected).await?;
        reopened
            .ordered(expected)
            .await
            .map_err(failed("reopened"))?;
        reopened.ask(NEXT).await?;
        let (requests, probes) = (
            reopened.requests(),
            reopened.model.probes.load(Ordering::Acquire),
        );
        if (requests, probes) != (1, 0) {
            return Err(format!(
                "the next prompt after a reopen sent {requests} requests and called the tool {probes} times"
            ));
        }
        let sent = reopened
            .model
            .sent
            .read(|sent| sent.last().cloned())
            .unwrap_or_default();
        for mark in expected {
            if sent.matches(&format!("{mark} ")).count() != 1 {
                return Err(format!("a reopened session does not send {mark} once"));
            }
        }
        reopened.close().await?;
        self.crashes(expected).await
    }

    async fn crashes(&self, expected: &[&str]) -> Result<u64, String> {
        let crashes = self.gates.crashes();
        let count = crashes.len() as u64;
        for gates in crashes {
            let crashed = Self::open(self.backend, gates, false)
                .await
                .map_err(failed("a crash"))?;
            let replay = FactLog::replay(&*crashed.facts.log(SESSION))
                .await
                .map_err(failed("replay a crash"))?;
            let turns = replay.prompt_turns();
            let open: Vec<&str> = turns
                .iter()
                .filter(|turn| !turn.finished)
                .map(|turn| turn.request_id.as_str())
                .collect();
            let last = turns.last().map(|turn| turn.request_id.as_str());
            if open.iter().any(|open| Some(*open) != last) {
                return Err(format!(
                    "a crash leaves {open:?} open behind the turns {turns:?} of {expected:?}"
                ));
            }
            if !open.is_empty() {
                let left = open.join(", ");
                crashed
                    .ask(NEXT)
                    .await
                    .map_err(|error| format!("a prompt after a crash in {left}: {error}"))?;
                crashed.flushed().await?;
                crashed.ordered(&[&left, NEXT]).await?;
            }
            crashed.close().await?;
        }
        Ok(count)
    }
}

fn named(text: &str) -> &str {
    text.split(' ').next().unwrap_or_default()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sends {
    Prompt,
    Route,
}

#[derive(Debug)]
enum Accepted {
    Queued,
    Steered,
    Refused,
}

impl Session {
    async fn send(&self, sends: Sends, text: &str) -> Result<(Accepted, Option<Turn>), String> {
        let request = PromptRequest::new(text).request_id(named(text));
        match sends {
            Sends::Prompt => match self.agent.prompt(request).await {
                Ok(turn) => Ok((Accepted::Queued, Some(turn))),
                Err(_) if self.backend == Backend::Pi => Ok((Accepted::Refused, None)),
                Err(error) => Err(format!("{text} was refused: {error}")),
            },
            Sends::Route => match self.agent.route_prompt_request(request).await {
                Ok(PromptRoute::Started(turn)) => Ok((Accepted::Queued, Some(turn))),
                Ok(PromptRoute::Steered) => Ok((Accepted::Steered, None)),
                Err(_) if self.backend == Backend::Pi => Ok((Accepted::Refused, None)),
                Err(error) => Err(format!("{text} was not routed: {error}")),
            },
        }
    }
}

async fn within<T>(what: &str, work: impl Future<Output = T>) -> Result<T, String> {
    use nanocode_sync::future::{Either, select};
    let (work, late) = (
        std::pin::pin!(work),
        std::pin::pin!(nanocode_platform::sleep(SETTLED)),
    );
    match select(work, late).await {
        Either::Left((done, _)) => Ok(done),
        Either::Right(_) => Err(format!("{what} did not end")),
    }
}

async fn queued(
    backend: Backend,
    in_tool: bool,
    sends: Sends,
    stats: &mut QueuedPromptStats,
) -> Result<(), String> {
    let session = Session::started(backend).await?;
    let held = match in_tool {
        true => (&session.model.hold_tool, &session.model.tool_held),
        false => (&session.model.hold_model, &session.model.model_held),
    };
    held.0.store(true, Ordering::Release);
    let first = session.prompt(&format!("{FIRST} {TOOLS}")).await?;
    until(|| held.1.load(Ordering::Acquire)).await;
    let mut turns = vec![(FIRST, first)];
    let mut sent = Vec::new();
    for text in [QUEUED, THIRD] {
        let (accepted, turn) = within(
            &format!("sending {text}"),
            session.send(sends, &format!("{text} .")),
        )
        .await??;
        match accepted {
            Accepted::Queued => stats.started += 1,
            Accepted::Steered => stats.steered += 1,
            Accepted::Refused => stats.refused += 1,
        }
        if let Some(turn) = turn {
            sent.push(text);
            turns.push((text, turn));
        }
    }
    session.flushed().await?;
    held.0.store(false, Ordering::Release);
    for (text, turn) in turns {
        turn.result().await.map_err(failed(text))?;
    }
    let mut expected = vec![FIRST];
    expected.extend(sent);
    stats.crashes += session.same_when_reopened(&expected).await?;
    session.close().await
}

async fn sent_at_end(
    backend: Backend,
    sends: Sends,
    stats: &mut QueuedPromptStats,
) -> Result<(), String> {
    for ahead in 0..=(2 * POLL + PACE).as_millis() as u64 {
        for polls in 0..3 {
            let session = Session::started(backend).await?;
            session.model.hold_tool.store(true, Ordering::Release);
            let first = session.prompt(&format!("{FIRST} {TOOLS}")).await?;
            until(|| session.model.tool_held.load(Ordering::Acquire)).await;
            session.model.hold_tool.store(false, Ordering::Release);
            nanocode_platform::sleep(Duration::from_millis(ahead)).await;
            for _ in 0..polls {
                nanocode_executor::yield_now().await;
            }
            let at = format!("{ahead} ms and {polls} polls after the tool");
            let (accepted, turn) = within(&at, session.send(sends, &format!("{QUEUED} .")))
                .await?
                .map_err(failed(&at))?;
            match accepted {
                Accepted::Queued => stats.started += 1,
                Accepted::Steered => stats.steered += 1,
                Accepted::Refused => stats.refused += 1,
            }
            let mut expected = vec![FIRST];
            expected.extend(turn.is_some().then_some(QUEUED));
            first.result().await.map_err(failed(FIRST))?;
            if let Some(turn) = turn {
                turn.result().await.map_err(failed(&at))?;
            }
            stats.crashes += session
                .same_when_reopened(&expected)
                .await
                .map_err(failed(&at))?;
            session.close().await?;
        }
    }
    Ok(())
}

async fn cancel_queued(
    backend: Backend,
    in_tool: bool,
    stats: &mut QueuedPromptStats,
) -> Result<(), String> {
    if backend == Backend::Pi {
        return Ok(());
    }
    let session = Session::started(backend).await?;
    let held = match in_tool {
        true => (&session.model.hold_tool, &session.model.tool_held),
        false => (&session.model.hold_model, &session.model.model_held),
    };
    held.0.store(true, Ordering::Release);
    let first = session.prompt(&format!("{FIRST} {TOOLS}")).await?;
    until(|| held.1.load(Ordering::Acquire)).await;
    let (_, turn) = within(
        "sending a queued prompt to cancel",
        session.send(Sends::Prompt, &format!("{QUEUED} .")),
    )
    .await??;
    let turn = turn.ok_or("queued prompt did not return a turn")?;
    let release = async {
        nanocode_platform::sleep(POLL).await;
        held.0.store(false, Ordering::Release);
    };
    let (cancelled, ()) = within(
        "cancelling a queued prompt",
        nanocode_sync::future::join(turn.control().cancel(), release),
    )
    .await?;
    cancelled.map_err(failed("cancel queued"))?;
    first.result().await.map_err(failed(FIRST))?;
    if let Ok(result) = turn.result().await {
        return Err(format!(
            "a cancelled queued prompt answered {}",
            result.final_message()
        ));
    }
    stats.crashes += session.same_when_reopened(&[FIRST]).await?;
    session.close().await
}

async fn steer_left_unread(backend: Backend) -> Result<(), String> {
    let session = Session::started(backend).await?;
    session.model.hold_tool.store(true, Ordering::Release);
    let first = session.prompt(&format!("{FIRST} {TOOLS}")).await?;
    until(|| session.model.tool_held.load(Ordering::Acquire)).await;
    let control = first.control();
    control
        .steer_with_id("steer-1".to_owned(), "mark-steer")
        .await
        .map_err(failed("steer"))?;
    let release = async {
        nanocode_platform::sleep(POLL).await;
        session.model.hold_tool.store(false, Ordering::Release);
    };
    let (cancelled, ()) = nanocode_sync::future::join(control.cancel(), release).await;
    cancelled.map_err(failed("cancel"))?;
    if first.result().await.is_ok() {
        return Err("a cancelled turn answered".to_owned());
    }
    session.flushed().await?;
    let live_receipt = session
        .agent
        .steer_receipt("steer-1".to_owned(), "mark-steer")
        .await
        .map_err(failed("steer receipt"))?;
    if live_receipt != SteerReceiptStatus::Withdrawn {
        return Err(format!(
            "unread steer receipt after cancel was {live_receipt:?}, not Withdrawn"
        ));
    }
    let reopened = Session::open(backend, session.gates.copied(), false).await?;
    let reopened_receipt = reopened
        .agent
        .steer_receipt("steer-1".to_owned(), "mark-steer")
        .await
        .map_err(failed("reopened steer receipt"))?;
    let expected_reopened = match backend {
        Backend::Claude | Backend::Codex => SteerReceiptStatus::Withdrawn,
        Backend::Gemini => SteerReceiptStatus::Absent,
        Backend::Pi => SteerReceiptStatus::Unknown,
    };
    if reopened_receipt != expected_reopened {
        return Err(format!(
            "reopened unread steer receipt after cancel was {reopened_receipt:?}, not {expected_reopened:?}"
        ));
    }
    for session in [&session, &reopened] {
        session.settled_for(THIRD).await?;
        session.ask(&format!("{THIRD} .")).await?;
        session.settled_for(NEXT).await?;
    }
    reopened.close().await?;
    session.close().await
}

async fn steer_read_before_cancel(backend: Backend) -> Result<(), String> {
    let session = Session::started(backend).await?;
    let model = &session.model;
    model.hold_tool.store(true, Ordering::Release);
    let first = session.prompt(&format!("{FIRST} {TOOLS}")).await?;
    until(|| model.tool_held.load(Ordering::Acquire)).await;
    let control = first.control();
    let steer = format!("mark-steer {TOOLS}");
    control
        .steer_with_id("steer-1".to_owned(), steer.as_str())
        .await
        .map_err(failed("steer"))?;
    model.hold_model.store(true, Ordering::Release);
    model.tool_held.store(false, Ordering::Release);
    model.hold_tool.store(false, Ordering::Release);
    until(|| model.model_held.load(Ordering::Acquire)).await;
    let read = model
        .sent
        .read(|sent| sent.last().is_some_and(|sent| sent.contains("mark-steer")));
    if !read {
        return Err("the model call after the tool did not carry the steer".to_owned());
    }
    model.hold_tool.store(true, Ordering::Release);
    model.hold_model.store(false, Ordering::Release);
    until(|| model.tool_held.load(Ordering::Acquire)).await;
    let release = async {
        nanocode_platform::sleep(POLL).await;
        model.hold_tool.store(false, Ordering::Release);
    };
    let (cancelled, ()) = nanocode_sync::future::join(control.cancel(), release).await;
    cancelled.map_err(failed("cancel"))?;
    match first.result().await {
        Err(NanocodeError::TurnCancelled) => {}
        Err(error) => return Err(format!("a cancelled turn failed: {error}")),
        Ok(_) => return Err("a cancelled turn answered".to_owned()),
    }
    session.flushed().await?;
    let receipt = session
        .agent
        .steer_receipt("steer-1".to_owned(), steer.as_str())
        .await
        .map_err(failed("steer receipt"))?;
    let expected = match backend {
        Backend::Claude | Backend::Codex | Backend::Gemini => SteerReceiptStatus::Accepted,
        Backend::Pi => SteerReceiptStatus::Unknown,
    };
    if receipt != expected {
        return Err(format!(
            "read steer receipt after cancel was {receipt:?}, not {expected:?}"
        ));
    }
    session.settled_for(THIRD).await?;
    session.ask(&format!("{THIRD} .")).await?;
    session.close().await
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TurnEnd {
    Answered,
    AfterTools,
    Cancelled(u64),
}

async fn steers_at_end(
    backend: Backend,
    ahead: u64,
    polls: usize,
    end: TurnEnd,
    stats: &mut QueuedPromptStats,
) -> Result<(), String> {
    let session = Session::started(backend).await?;
    session.model.hold_tool.store(true, Ordering::Release);
    let first = session.prompt(&format!("{FIRST} {TOOLS}")).await?;
    until(|| session.model.tool_held.load(Ordering::Acquire)).await;
    session.model.hold_tool.store(false, Ordering::Release);
    nanocode_platform::sleep(Duration::from_millis(ahead)).await;
    for _ in 0..polls {
        nanocode_executor::yield_now().await;
    }
    let control = first.control();
    let mut accepted = Vec::new();
    for text in STEERS {
        accepted.push(match control.steer_with_id(text.to_owned(), text).await {
            Ok(()) => true,
            Err(NanocodeError::TurnNotSteerable) => false,
            Err(error) => return Err(format!("{text}: {error}")),
        });
        if end == TurnEnd::AfterTools {
            control
                .end_after_tools()
                .await
                .map_err(failed("end after tools"))?;
        }
    }
    if let TurnEnd::Cancelled(after) = end {
        nanocode_platform::sleep(Duration::from_millis(after)).await;
        drop(control.cancel().await);
    }
    let answered = first.result().await;
    let cancelled = matches!(end, TurnEnd::Cancelled(_));
    if !cancelled {
        answered.map_err(failed(FIRST))?;
    }
    session.agent.flush().await.map_err(failed("flush"))?;
    let mut receipts = Vec::new();
    for text in STEERS {
        receipts.push(
            session
                .agent
                .steer_receipt(text.to_owned(), text)
                .await
                .map_err(failed(text))?,
        );
    }
    session.settled_for(NEXT).await?;
    session.ask(NEXT).await?;
    for ((text, accepted), receipt) in STEERS.into_iter().zip(accepted).zip(receipts) {
        let read = session
            .model
            .sent
            .read(|sent| sent.iter().any(|sent| sent.contains(text)));
        let honest = match receipt {
            _ if !accepted => !read,
            SteerReceiptStatus::Accepted => read,
            SteerReceiptStatus::Unknown => read,
            SteerReceiptStatus::Absent
            | SteerReceiptStatus::Different
            | SteerReceiptStatus::Withdrawn => !read,
        };
        if !honest {
            return Err(format!(
                "{text} was accepted: {accepted}, read: {read}, and its receipt was {receipt:?}"
            ));
        }
        stats.unread += u64::from(!read);
    }
    if backend == Backend::Claude
        && let Some(index) = session
            .model
            .sent
            .read(|sent| sent.iter().position(|body| assistant_tail(body)))
    {
        return Err(format!(
            "request {} ended with an assistant message",
            index + 1
        ));
    }
    session.close().await
}

async fn steered_at_end(
    backend: Backend,
    end: TurnEnd,
    stats: &mut QueuedPromptStats,
) -> Result<(), String> {
    let last = (2 * POLL + PACE).as_millis() as u64;
    for ahead in 0..=last {
        let ends: Vec<(usize, TurnEnd)> = match end {
            TurnEnd::Cancelled(first) => (first..=last - ahead)
                .map(|after| (0, TurnEnd::Cancelled(after)))
                .collect(),
            TurnEnd::Answered | TurnEnd::AfterTools => {
                (0..POLLS).step_by(2).map(|polls| (polls, end)).collect()
            }
        };
        for (polls, end) in ends {
            steers_at_end(backend, ahead, polls, end, stats)
                .await
                .map_err(|error| {
                    format!("{ahead} ms and {polls} polls after the tool, {end:?}: {error}")
                })?;
        }
    }
    Ok(())
}

async fn queued_behind_failure(
    backend: Backend,
    forgotten: bool,
    stats: &mut QueuedPromptStats,
) -> Result<(), String> {
    let session = Session::started(backend).await?;
    let text = format!("{FIRST} {TOOLS}");
    session.model.hold_tool.store(true, Ordering::Release);
    let first = session.prompt(&text).await?;
    until(|| session.model.tool_held.load(Ordering::Acquire)).await;
    let (_, turn) = within(
        "a prompt behind a running turn",
        session.send(Sends::Prompt, &format!("{QUEUED} .")),
    )
    .await??;
    session.model.failing.store(true, Ordering::Release);
    session.model.hold_tool.store(false, Ordering::Release);
    if first.result().await.is_ok() {
        return Err("a turn the provider failed answered".to_owned());
    }
    if let Some(turn) = turn
        && let Ok(result) = turn.result().await
    {
        return Err(format!(
            "a turn behind a failed one answered {}",
            result.final_message()
        ));
    }
    session.model.failing.store(false, Ordering::Release);
    if backend == Backend::Pi {
        stats.crashes += session.same_when_reopened(&[FIRST]).await?;
        return session.close().await;
    }
    session.ask(&text).await.map_err(failed("sent again"))?;
    if session.model.probes.load(Ordering::Acquire) != 1 {
        return Err("a turn sent again called its tool again".to_owned());
    }
    let mut expected = vec![FIRST];
    if forgotten {
        session
            .runtime
            .prepare_serial_turn_with_status(&session.agent, THIRD)
            .await
            .map_err(failed("prepare the next turn"))?;
        session.ask(&format!("{THIRD} .")).await?;
        expected.push(THIRD);
        session.settled_for(NEXT).await?;
    } else {
        session.ask(&format!("{QUEUED} .")).await?;
        expected.push(QUEUED);
    }
    stats.crashes += session.same_when_reopened(&expected).await?;
    session.close().await
}

pub(crate) fn beside_image(text: &str) -> PromptRequest {
    let prompt = Prompt::content([
        UserInput::Text {
            text: text.to_owned(),
        },
        UserInput::Image {
            image_url: HELD_IMAGE.to_owned(),
            detail: None,
        },
    ]);
    PromptRequest::new(prompt).request_id(named(text))
}

async fn behind_unanswered_instructions(
    backend: Backend,
    images: bool,
    stats: &mut QueuedPromptStats,
) -> Result<(), String> {
    let session = Session::open(backend, MemoryGates::new(), true).await?;
    let request = |text: &str| match images {
        true => beside_image(text),
        false => PromptRequest::new(text).request_id(named(text)),
    };
    let asked = Arc::new(AtomicBool::new(false));
    let refusing = Arc::new(AtomicBool::new(true));
    let source = (Arc::clone(&asked), Arc::clone(&refusing));
    session
        .agent
        .set_instructions_source(Arc::new(move |_| {
            let (asked, refusing) = source.clone();
            Box::pin(async move {
                if !refusing.load(Ordering::Acquire) {
                    return Ok("Read the ledger.".to_owned());
                }
                asked.store(true, Ordering::Release);
                nanocode_platform::sleep(POLL).await;
                Err(NanocodeError::InvalidRequest("no instructions".to_owned()))
            })
        }))
        .map_err(failed("instructions source"))?;
    let first = format!("{FIRST} .");
    let turn = session
        .agent
        .prompt(request(&first))
        .await
        .map_err(failed(FIRST))?;
    until(|| asked.load(Ordering::Acquire)).await;
    let notes = backend != Backend::Pi;
    let note = async {
        if notes {
            let appended = session.agent.append_developer_message("mark-note");
            within("a note behind a refused turn", appended)
                .await?
                .map_err(failed("note"))?;
        }
        Ok::<_, String>(())
    };
    let (noted, refused) = nanocode_sync::future::join(note, turn.result()).await;
    noted?;
    if !matches!(refused, Err(NanocodeError::InvalidRequest(_))) {
        return Err("a turn without instructions did not end refused".to_owned());
    }
    refusing.store(false, Ordering::Release);
    session.settled_for(THIRD).await?;
    let third = format!("{THIRD} .");
    session
        .agent
        .prompt(request(&third))
        .await
        .map_err(failed(THIRD))?
        .result()
        .await
        .map_err(failed(THIRD))?;
    session.settled_for(NEXT).await?;
    let noted = session
        .model
        .sent
        .read(|sent| sent.last().map(|sent| sent.matches("mark-note").count()));
    if noted != Some(usize::from(notes)) {
        return Err(format!("the next turn sent the note {noted:?} times"));
    }
    session.flushed().await?;
    session.ordered(&[FIRST, THIRD]).await?;
    stats.crashes += session.same_when_reopened(&[THIRD]).await?;
    session.close().await
}

fn refuses_instructions(session: &Session) -> Result<Arc<AtomicBool>, String> {
    let refusing = Arc::new(AtomicBool::new(true));
    let source = Arc::clone(&refusing);
    session
        .agent
        .set_instructions_source(Arc::new(move |_| {
            let refusing = source.load(Ordering::Acquire);
            Box::pin(async move {
                match refusing {
                    true => Err(NanocodeError::InvalidRequest("no instructions".to_owned())),
                    false => Ok("Read the ledger.".to_owned()),
                }
            })
        }))
        .map_err(failed("instructions source"))?;
    Ok(refusing)
}

impl Session {
    async fn ask_beside_image(&self, text: &str) -> Result<(), NanocodeError> {
        let turn = self.agent.prompt(beside_image(text)).await?;
        turn.result().await.map(drop)
    }

    async fn refused_beside_image(&self, text: &str) -> Result<(), String> {
        match self.ask_beside_image(text).await {
            Err(NanocodeError::InvalidRequest(_)) => Ok(()),
            ended => Err(format!("{text} without instructions ended {ended:?}")),
        }
    }

    fn resent(&self, mark: &str) -> usize {
        self.model
            .sent
            .read(|sent| sent.last().map_or(0, |sent| sent.matches(mark).count()))
    }
}

async fn image_behind_unsent_images(
    backend: Backend,
    reopens: bool,
    stats: &mut QueuedPromptStats,
) -> Result<(), String> {
    if backend == Backend::Codex && reopens {
        unsent_images(backend, reopens, true, stats).await?;
    }
    unsent_images(backend, reopens, false, stats).await
}

async fn unsent_images(
    backend: Backend,
    reopens: bool,
    committed: bool,
    stats: &mut QueuedPromptStats,
) -> Result<(), String> {
    let mut session = Session::open_with_ack(backend, MemoryGates::new(), true, committed).await?;
    let refusing = refuses_instructions(&session)?;
    let unsent = [FIRST, QUEUED];
    for text in unsent {
        session.refused_beside_image(&format!("{text} .")).await?;
    }
    refusing.store(false, Ordering::Release);
    if reopens {
        session.flushed().await?;
        let reopened =
            Session::open_with_ack(backend, session.gates.copied(), false, committed).await?;
        std::mem::replace(&mut session, reopened).close().await?;
    }
    session.settled_for(THIRD).await?;
    session
        .ask_beside_image(&format!("{THIRD} ."))
        .await
        .map_err(failed(THIRD))?;
    session.settled_for(NEXT).await?;
    session.flushed().await?;
    session.ordered(&[FIRST, QUEUED, THIRD]).await?;
    stats.crashes += session.same_when_reopened(&[THIRD]).await?;
    session.close().await
}

async fn after_idle_cut(committed: bool, image: bool) -> Result<(), String> {
    let session = Session::open_with_ack(
        Backend::Codex,
        MemoryGates::without_snapshots(),
        true,
        committed,
    )
    .await?;
    session.ask("mark-old .").await?;
    session.ask("mark-cut .").await?;
    let refusing = refuses_instructions(&session)?;
    session.refused_beside_image(&format!("{FIRST} .")).await?;
    refusing.store(false, Ordering::Release);
    session.settled_for(THIRD).await?;
    let ticket = session
        .agent
        .begin_compaction(None)
        .await
        .map_err(failed("begin after a refused image"))?
        .ok_or("no idle compaction ticket")?;
    let receipt = ticket.receipt().await;
    if receipt.installed().is_none() {
        return Err(format!("the idle compaction ended {}", receipt.status()));
    }
    let before = session.requests();
    let text = format!("{THIRD} .");
    let answer = if image {
        session.ask_beside_image(&text).await.map_err(failed(THIRD))
    } else {
        session.ask(&text).await.map(drop)
    };
    let calls = session.requests() - before;
    answer.map_err(|error| format!("after {calls} provider calls: {error}"))?;
    if calls != 1 {
        return Err(format!("{THIRD} made {calls} provider calls"));
    }
    session.flushed().await?;
    let reopened =
        Session::open_with_ack(Backend::Codex, session.gates.copied(), false, committed).await?;
    reopened.ask(NEXT).await?;
    let sent = reopened.resent(&format!("{THIRD} "));
    if sent != 1 {
        return Err(format!(
            "after an idle cut the reopened session sent {THIRD} {sent} times"
        ));
    }
    reopened.close().await?;
    session.close().await
}

async fn older_log() -> Result<MemoryGates, String> {
    let session = Session::open(Backend::Codex, MemoryGates::without_snapshots(), true).await?;
    session.ask("mark-old .").await?;
    let refusing = refuses_instructions(&session)?;
    session.refused_beside_image(&format!("{FIRST} .")).await?;
    refusing.store(false, Ordering::Release);
    session.settled_for(THIRD).await?;
    session.ask(&format!("{THIRD} .")).await?;
    session.flushed().await?;
    let gates = session.gates.copied();
    session.close().await?;
    Ok(gates)
}

async fn reads_older_log(mutation: QueuedPromptMutation) -> Result<(), String> {
    QueuedPromptMutation::CodexEndedPromptAwaitsMedia.apply();
    let written = older_log().await;
    mutation.apply();
    let session = Session::open(Backend::Codex, written?, false).await?;
    session.ask(NEXT).await?;
    for mark in ["mark-old ", "mark-third ", NEXT] {
        let sent = session.resent(mark);
        if sent != 1 {
            return Err(format!("an older log sends {mark} {sent} times"));
        }
    }
    session.close().await
}

async fn retried_after_instructions(
    backend: Backend,
    stats: &mut QueuedPromptStats,
) -> Result<(), String> {
    let session = Session::started(backend).await?;
    let failing = Arc::new(AtomicBool::new(true));
    let source = Arc::clone(&failing);
    session
        .agent
        .set_instructions_source(Arc::new(move |_| {
            let failing = source.load(Ordering::Acquire);
            Box::pin(async move {
                match failing {
                    true => Err(NanocodeError::Response(nanocode_agent_types::BackendError(
                        Box::new(nanocode_backend_claude_client::ClaudeError::IncompleteStream),
                    ))),
                    false => Ok("Read the ledger.".to_owned()),
                }
            })
        }))
        .map_err(failed("instructions source"))?;
    let text = format!("{FIRST} .");
    match session.prompt(&text).await?.result().await {
        Err(error) if error.leaves_turn_open() => {}
        Err(error) => return Err(format!("a retryable failure ended the turn: {error}")),
        Ok(_) => return Err("a turn without instructions answered".to_owned()),
    }
    failing.store(false, Ordering::Release);
    session.ask(&text).await.map_err(failed("sent again"))?;
    session.settled_for(THIRD).await?;
    session.ask(&format!("{THIRD} .")).await?;
    stats.crashes += session.same_when_reopened(&[FIRST, THIRD]).await?;
    session.close().await
}

async fn compacted_behind_refused_start(backend: Backend) -> Result<(), String> {
    if backend == Backend::Pi {
        return Ok(());
    }
    let session = Session::started(backend).await?;
    let carrying = |text: &str, steer: &str| {
        PromptRequest::new(text)
            .request_id(named(text))
            .carry_steer("steer-1", Prompt::new(steer))
    };
    let first = format!("{FIRST} .");
    session
        .agent
        .prompt(carrying(&first, "mark-steer"))
        .await
        .map_err(failed(FIRST))?
        .result()
        .await
        .map_err(failed(FIRST))?;
    let queued = format!("{QUEUED} .");
    let refused = match session.agent.prompt(carrying(&queued, "mark-other")).await {
        Ok(turn) => turn.result().await.map(drop),
        Err(error) => Err(error),
    };
    if !matches!(refused, Err(NanocodeError::InvalidRequest(_))) {
        return Err("a carried steer with another text was not refused".to_owned());
    }
    session.settled_for(THIRD).await?;
    let ticket = session
        .agent
        .begin_compaction(None)
        .await
        .map_err(failed("begin behind a refused start"))?
        .ok_or("begin found nothing to compact")?;
    let receipt = ticket.receipt().await;
    if receipt.installed().is_none() {
        return Err(format!(
            "the ticket behind a refused start ended {}",
            receipt.status()
        ));
    }
    let third = format!("{THIRD} .");
    session.ask(&third).await?;
    session.settled_for(NEXT).await?;
    session.flushed().await?;
    let reopened = Session::open(backend, session.gates.copied(), false).await?;
    reopened.ask(NEXT).await?;
    let resent = reopened
        .model
        .sent
        .read(|sent| sent.last().map(|sent| sent.matches(&third).count()));
    if resent != Some(1) {
        return Err(format!(
            "a session reopened behind the install sends {THIRD} {resent:?} times"
        ));
    }
    reopened.close().await?;
    session.close().await
}

async fn installed_beside_image(backend: Backend) -> Result<(), String> {
    let ask = async |session: &Session| {
        session
            .agent
            .prompt(beside_image(&format!("{QUEUED} .")))
            .await
            .map_err(failed("prompt with an image"))
    };
    let session = Session::started(backend).await?;
    session.ask(&format!("{FIRST} .")).await?;
    session.model.hold_model.store(true, Ordering::Release);
    let turn = ask(&session).await?;
    session
        .agent
        .acknowledge()
        .await
        .map_err(failed("acknowledge"))?;
    until(|| session.model.model_held.load(Ordering::Acquire)).await;
    let mut unread = 0;
    for gates in session.gates.crashes() {
        let crashed = Session::open(backend, gates, false).await?;
        if crashed.agent.interrupted_requests() == [QUEUED] {
            unread += 1;
            let ticket = crashed
                .agent
                .begin_compaction(None)
                .await
                .map_err(failed("begin"))?
                .ok_or("begin found nothing to compact")?;
            let receipt = ticket.receipt().await;
            if receipt.installed().is_none() {
                return Err(format!("the ticket ended {}", receipt.status()));
            }
            crashed.flushed().await?;
            let reopened = Session::open(backend, crashed.gates.copied(), false).await?;
            for session in [&crashed, &reopened] {
                ask(session)
                    .await?
                    .result()
                    .await
                    .map_err(failed("answer to an image"))?;
                let sent = session
                    .model
                    .sent
                    .read(|sent| sent.last().cloned())
                    .unwrap_or_default();
                let data = HELD_IMAGE.rsplit(',').next().unwrap_or_default();
                let counts = (
                    sent.matches(&format!("{QUEUED} ")).count(),
                    sent.matches(data).count(),
                );
                if counts != (1, 1) {
                    return Err(format!(
                        "beside an install the prompt and its image are sent {counts:?} times"
                    ));
                }
            }
            reopened.close().await?;
        }
        crashed.close().await?;
    }
    if unread == 0 {
        return Err("no crash left the prompt unanswered".to_owned());
    }
    session.model.hold_model.store(false, Ordering::Release);
    turn.result().await.map_err(failed("answer to an image"))?;
    session.close().await
}

type Case = (
    &'static str,
    for<'a> fn(
        Backend,
        &'a mut QueuedPromptStats,
    ) -> Pin<Box<dyn Future<Output = Result<(), String>> + 'a>>,
);

const CASES: &[Case] = &[
    ("prompt in a tool call", |backend, stats| {
        Box::pin(queued(backend, true, Sends::Prompt, stats))
    }),
    ("prompt in a model call", |backend, stats| {
        Box::pin(queued(backend, false, Sends::Prompt, stats))
    }),
    ("cancel queued in a tool call", |backend, stats| {
        Box::pin(cancel_queued(backend, true, stats))
    }),
    ("cancel queued in a model call", |backend, stats| {
        Box::pin(cancel_queued(backend, false, stats))
    }),
    ("prompt at a turn's end", |backend, stats| {
        Box::pin(sent_at_end(backend, Sends::Prompt, stats))
    }),
    ("route at a turn's end", |backend, stats| {
        Box::pin(sent_at_end(backend, Sends::Route, stats))
    }),
    ("prompt behind a failed turn", |backend, stats| {
        Box::pin(queued_behind_failure(backend, false, stats))
    }),
    ("forgotten prompt behind a failed turn", |backend, stats| {
        Box::pin(queued_behind_failure(backend, true, stats))
    }),
    ("prompt behind unanswered instructions", |backend, stats| {
        Box::pin(behind_unanswered_instructions(backend, false, stats))
    }),
    ("image behind unanswered instructions", |backend, stats| {
        Box::pin(behind_unanswered_instructions(backend, true, stats))
    }),
    ("image behind unsent images", |backend, stats| {
        Box::pin(image_behind_unsent_images(backend, false, stats))
    }),
    (
        "image behind unsent images of a reopened log",
        |backend, stats| Box::pin(image_behind_unsent_images(backend, true, stats)),
    ),
    (
        "prompt sent again for its instructions",
        |backend, stats| Box::pin(retried_after_instructions(backend, stats)),
    ),
    ("compaction behind a refused start", |backend, _| {
        Box::pin(compacted_behind_refused_start(backend))
    }),
    ("steer left unread", |backend, _| {
        Box::pin(steer_left_unread(backend))
    }),
    ("steer read before a cancel", |backend, _| {
        Box::pin(steer_read_before_cancel(backend))
    }),
    ("steers at a turn's end", |backend, stats| {
        Box::pin(steered_at_end(backend, TurnEnd::Answered, stats))
    }),
    ("steers at an end after tools", |backend, stats| {
        Box::pin(steered_at_end(backend, TurnEnd::AfterTools, stats))
    }),
    ("steers beside a cancel", |backend, stats| {
        Box::pin(steered_at_end(backend, TurnEnd::Cancelled(0), stats))
    }),
    ("install beside an unread image", |backend, _| {
        Box::pin(installed_beside_image(backend))
    }),
];

fn epoch(
    seed: u64,
    clock: &Arc<Clock>,
    label: &str,
    work: impl Future<Output = Result<(), String>>,
) -> Result<(), String> {
    let result = std::cell::RefCell::new(None);
    let mut executor = Executor::new(Arc::clone(clock), Rng::derive(seed, label));
    let task: Task<'_> = Box::pin(async {
        result.replace(Some(work.await));
    });
    let limit = clock.now_ns() + u64::try_from(LIMIT.as_nanos()).unwrap_or(u64::MAX);
    let ended = executor.run(vec![task], Some(limit));
    drop(executor);
    loop {
        let spawned = crate::host::spawned();
        if spawned.is_empty() {
            break;
        }
        drop(spawned);
    }
    match (ended, result.into_inner()) {
        (Ended::Finished, Some(result)) => result,
        (ended, _) => Err(format!("ended {ended:?} without a result")),
    }
}

pub(crate) fn run_checks(
    seed: u64,
    mutation: QueuedPromptMutation,
) -> Result<(u64, QueuedPromptStats), String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut stats = QueuedPromptStats::default();
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    for backend in BACKENDS {
        for (name, case) in CASES {
            let label = format!("queued_prompt {backend:?} {name}");
            stats.cases += 1;
            match epoch(seed, &clock, &label, case(backend, &mut stats)) {
                Ok(()) => digest = fnv(digest, format!("{label} {}", clock.now_ns()).as_bytes()),
                Err(error) => wrong.push(format!("{label}: {error}")),
            }
        }
    }
    for (start, committed) in [("deferred", false), ("acknowledged", true)] {
        for (prompt, image) in [("text", false), ("image", true)] {
            let label = format!("queued_prompt Codex {start} {prompt} after an idle cut");
            stats.cases += 1;
            match epoch(seed, &clock, &label, after_idle_cut(committed, image)) {
                Ok(()) => digest = fnv(digest, format!("{label} {}", clock.now_ns()).as_bytes()),
                Err(error) => wrong.push(format!("{label}: {error}")),
            }
        }
    }
    let label = "queued_prompt Codex log of an older writer";
    stats.cases += 1;
    match epoch(seed, &clock, label, reads_older_log(mutation)) {
        Ok(()) => digest = fnv(digest, format!("{label} {}", clock.now_ns()).as_bytes()),
        Err(error) => wrong.push(format!("{label}: {error}")),
    }
    QueuedPromptMutation::None.apply();
    match wrong.is_empty() {
        true => Ok((digest, stats)),
        false => Err(wrong.join(" | ")),
    }
}
