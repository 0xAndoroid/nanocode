use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    FunctionHandler, FunctionTool, HostFuture, PromptRequest, Tools,
    tools::{ToolContext, ToolOutput},
};
use nanocode_agent_core::compaction::CompactionTicket;
use nanocode_agent_core::events::{
    AgentEventData, AgentEventKind, ModelEvent, RefusalFallback, RunEvent, RunFailureReason,
};
use nanocode_gatelog::{Encoded, MemoryGates};
use nanocode_gates::{GateEffects, GateFacts, SharedGates};
use nanocode_sync::{Atom, Signal};
use nanocode_tool_host::effects::{EffectClass, EffectGate, Recovered};
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    host,
    mocks::{
        Backend, ClaudeLog, CrashAfterGates, Opened as BaseOpened, WireResponse,
        anthropic_refusal_sse, anthropic_text_sse, anthropic_tool_use_sse, claude_client,
        current_turn_contains, gate_facts_with, models, scripted,
    },
    rng::{FNV_OFFSET, fnv},
    steercarry::epoch,
};

const OPUS56_MODEL: &str = "claude-opus-5-6";
const OPUS5_MODEL: &str = "claude-opus-5";
const FABLE_MODEL: &str = "claude-fable-5-2";
const FABLE_FALLBACK: &str = "claude-opus-5";
const MAIN_MODEL: &str = "claude-sonnet-4-6";
const HAIKU_MODEL: &str = "claude-haiku-5-5";
const FALLBACK_MODEL: &str = "claude-opus-4-8";
const PROBE_TOOL: &str = "probe";
const SUMMARY_CUE: &str = "Your task is to create a detailed summary of the conversation so far";
const TOOL_ROUNDS: u64 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalFallbackMutation {
    None,
    ServedFallbackCourseUnsynced,
    ServedFallbackCourseMarksAnswered,
    StickyFallbackEvent,
    RefusalUntyped,
    CompactionKeepsLatch,
    TailRefusalUnlatches,
    TurnLatchLeaksAcrossTurns,
    FallbackRetriesRefusingModel,
    SummarySkipsFallback,
}

impl RefusalFallbackMutation {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "none" => Some(Self::None),
            "sticky_fallback_event" => Some(Self::StickyFallbackEvent),
            "refusal_untyped" => Some(Self::RefusalUntyped),
            "compaction_keeps_latch" => Some(Self::CompactionKeepsLatch),
            "tail_refusal_unlatches" => Some(Self::TailRefusalUnlatches),
            "served_fallback_course_unsynced" => Some(Self::ServedFallbackCourseUnsynced),
            "served_fallback_course_marks_answered" => {
                Some(Self::ServedFallbackCourseMarksAnswered)
            }
            "turn_latch_leaks_across_turns" => Some(Self::TurnLatchLeaksAcrossTurns),
            "summary_skips_fallback" => Some(Self::SummarySkipsFallback),
            "fallback_retries_refusing_model" => Some(Self::FallbackRetriesRefusingModel),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::StickyFallbackEvent => "sticky_fallback_event",
            Self::RefusalUntyped => "refusal_untyped",
            Self::CompactionKeepsLatch => "compaction_keeps_latch",
            Self::TailRefusalUnlatches => "tail_refusal_unlatches",
            Self::ServedFallbackCourseUnsynced => "served_fallback_course_unsynced",
            Self::ServedFallbackCourseMarksAnswered => "served_fallback_course_marks_answered",
            Self::TurnLatchLeaksAcrossTurns => "turn_latch_leaks_across_turns",
            Self::SummarySkipsFallback => "summary_skips_fallback",
            Self::FallbackRetriesRefusingModel => "fallback_retries_refusing_model",
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RefusalFallbackStats {
    pub bounce_checks: u64,
    pub single_refusal_reopens: u64,
    pub crash_settled_replays: u64,
    pub compactions: u64,
}

impl RefusalFallbackStats {
    pub const fn add(&mut self, other: &Self) {
        self.bounce_checks += other.bounce_checks;
        self.single_refusal_reopens += other.single_refusal_reopens;
        self.crash_settled_replays += other.crash_settled_replays;
        self.compactions += other.compactions;
    }
}

fn apply_mutation(mutation: RefusalFallbackMutation) {
    nanocode::claude::sim::mutate(match mutation {
        RefusalFallbackMutation::ServedFallbackCourseUnsynced => {
            nanocode::claude::sim::Mutation::ServedFallbackCourseUnsynced
        }
        RefusalFallbackMutation::ServedFallbackCourseMarksAnswered => {
            nanocode::claude::sim::Mutation::ServedFallbackCourseMarksAnswered
        }
        RefusalFallbackMutation::StickyFallbackEvent => {
            nanocode::claude::sim::Mutation::StickyFallbackEvent
        }
        RefusalFallbackMutation::RefusalUntyped => nanocode::claude::sim::Mutation::RefusalUntyped,
        RefusalFallbackMutation::CompactionKeepsLatch => {
            nanocode::claude::sim::Mutation::CompactionKeepsLatch
        }
        RefusalFallbackMutation::TailRefusalUnlatches => {
            nanocode::claude::sim::Mutation::TailRefusalUnlatches
        }
        RefusalFallbackMutation::TurnLatchLeaksAcrossTurns => {
            nanocode::claude::sim::Mutation::TurnLatchLeaksAcrossTurns
        }
        RefusalFallbackMutation::SummarySkipsFallback => {
            nanocode::claude::sim::Mutation::SummarySkipsFallback
        }
        RefusalFallbackMutation::FallbackRetriesRefusingModel => {
            nanocode::claude::sim::Mutation::FallbackRetriesRefusingModel
        }
        RefusalFallbackMutation::None => nanocode::claude::sim::Mutation::None,
    });
}

fn clear_mutations() {
    apply_mutation(RefusalFallbackMutation::None);
}

struct ProbeEffects {
    recover_output: Option<String>,
    recovered: Arc<AtomicU64>,
}

impl nanocode_gates::Tools for ProbeEffects {
    fn effect(&self, _tool: &str) -> EffectClass {
        EffectClass::External
    }

    fn recover<'a>(
        &'a self,
        _tool: &'a str,
        _key: &'a nanocode_gatelog::Key,
    ) -> HostFuture<'a, Result<Recovered, String>> {
        Box::pin(async move {
            match &self.recover_output {
                Some(output) => {
                    self.recovered.fetch_add(1, Ordering::AcqRel);
                    Ok(Recovered::Output(ToolOutput::text(output.clone())))
                }
                None => Ok(Recovered::Unknown),
            }
        })
    }
}

struct ProbeTool {
    runs: Arc<AtomicU64>,
    held: Arc<Atom<Option<Arc<Signal>>>>,
}

impl FunctionHandler for ProbeTool {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            self.runs.fetch_add(1, Ordering::AcqRel);
            if let Some(held) = Option::clone(&self.held.get()) {
                self.held.set(None);
                held.fire();
                nanocode_platform::sleep(Duration::from_millis(5)).await;
            }
            Ok(Value::String("probe-ran-locally".to_owned()))
        })
    }
}

fn gate_contains(gate: &Encoded, needle: &[u8]) -> bool {
    gate.bytes.windows(needle.len()).any(|w| w == needle)
        || gate
            .plain_chunks()
            .iter()
            .any(|chunk| chunk.body.windows(needle.len()).any(|w| w == needle))
}

fn holds_returned(gate: &Encoded) -> bool {
    gate_contains(gate, b"\"fallback_latch\":\"returned\"")
}

fn holds_latched_tool_intent(gate: &Encoded) -> bool {
    gate_contains(gate, b"\"latched\"") && gate_contains(gate, b"toolu_latch_")
}

fn refusal_sse_category(id: &str, model: &str, category: &str) -> String {
    anthropic_refusal_sse(id, model, None, 16, 1).replace(
        "\"category\":\"cyber\"",
        &format!("\"category\":\"{category}\""),
    )
}

fn open_facts(
    store: SharedGates,
    recover_output: Option<String>,
    recovered: Arc<AtomicU64>,
) -> Arc<GateFacts> {
    gate_facts_with(
        Backend::Claude,
        store,
        Arc::new(ProbeEffects {
            recover_output,
            recovered,
        }),
        vec![PROBE_TOOL.to_owned()],
    )
}

#[derive(Clone, Copy)]
enum MockMode {
    Summary(SummaryCase),
    TextOnly,
    ToolOnFallback,
    ToolRounds,
    TurnBoundChain,
    CrashWhileLatched,
}

struct MockClaude {
    mode: MockMode,
    seed: u64,
    rounds: AtomicU64,
    log: ClaudeLog,
    held: Arc<Atom<Option<Arc<Signal>>>>,
}

impl MockClaude {
    fn new(mode: MockMode, seed: u64) -> Arc<Self> {
        Arc::new(Self {
            mode,
            seed,
            rounds: AtomicU64::new(0),
            log: ClaudeLog::default(),
            held: Arc::new(Atom::new(None)),
        })
    }

    fn asking(&self, needle: &str) -> Vec<Value> {
        self.log.asking(needle)
    }

    async fn respond(self: Arc<Self>, body: Vec<u8>) -> WireResponse {
        let (call, parsed) = self.log.record(&body);
        let model = parsed
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(MAIN_MODEL);
        let current_refuses = current_turn_contains(&parsed, "REFUSE");
        let every_model_refuses = current_turn_contains(&parsed, "REFUSE-EVERYWHERE");
        let has_tool_result = current_turn_contains(&parsed, "tool_result");
        let summarizes =
            parsed.get("compaction").is_some() || current_turn_contains(&parsed, SUMMARY_CUE);
        if summarizes && let Some(held) = Option::clone(&self.held.get()) {
            held.wait().await;
        }
        let id = format!("msg_rf_{call}");
        let answer = |text: &str| anthropic_text_sse(&id, model, text, 16, 4);
        let tool = |tool_id: &str| anthropic_tool_use_sse(&id, model, tool_id, PROBE_TOOL, 120, 25);
        let refusal = || anthropic_refusal_sse(&id, model, None, 16, 1);
        let sse = match self.mode {
            MockMode::Summary(case) if summarizes => {
                if model == MAIN_MODEL {
                    refusal_sse_category(&id, model, "frontier_llm")
                } else if matches!(case, SummaryCase::Interrupted) {
                    let stream =
                        anthropic_refusal_sse("msg_partial", "claude-opus-4-6", None, 20, 0);
                    let (start, _) = stream
                        .split_once("event: message_delta")
                        .expect("message_start");
                    let error = json!({"type":"error","error":{"type":"invalid_request_error","message":"compaction interrupted"}});
                    format!("{start}event: error\ndata: {error}\n\n")
                } else if matches!(case, SummaryCase::BothRefuse) {
                    refusal()
                } else if parsed.get("compaction").is_some() {
                    crate::server::events(
                        model,
                        &id,
                        &json!({"type":"compaction", "content":"summary", "signature":"signed"}),
                        None,
                        "compaction",
                    )
                } else {
                    answer("summary")
                }
            }
            MockMode::Summary(_)
                if current_turn_contains(&parsed, "EXHAUST")
                    && self.rounds.fetch_add(1, Ordering::Relaxed) == 0 =>
            {
                answer("partial").replace("end_turn", "model_context_window_exceeded")
            }
            MockMode::Summary(_) => answer("done"),
            MockMode::TextOnly if current_turn_contains(&parsed, "REFUSE-BOUNCE") => {
                let bounced = models(&self.log.asking("REFUSE-BOUNCE"))
                    .iter()
                    .filter(|asked| *asked == OPUS5_MODEL)
                    .count();
                match model {
                    OPUS5_MODEL => refusal_sse_category(&id, model, "cyber"),
                    FALLBACK_MODEL if bounced > 1 => answer("bounced"),
                    _ => refusal_sse_category(&id, model, "frontier_llm"),
                }
            }
            MockMode::TextOnly => {
                if every_model_refuses || (current_refuses && model != FABLE_FALLBACK) {
                    refusal()
                } else {
                    answer(&format!("reply-{call}"))
                }
            }
            MockMode::ToolRounds => {
                if current_turn_contains(&parsed, "PROBE-ONCE") {
                    self.rounds.store(1, Ordering::Release);
                } else if current_turn_contains(&parsed, "PROBE") {
                    self.rounds.store(TOOL_ROUNDS, Ordering::Release);
                }
                let left = self.rounds.load(Ordering::Acquire);
                if summarizes {
                    answer("summary")
                } else if current_refuses && model != FALLBACK_MODEL {
                    refusal()
                } else if current_turn_contains(&parsed, "EXHAUST") {
                    answer("partial").replace("end_turn", "model_context_window_exceeded")
                } else if left > 0 {
                    self.rounds.store(left - 1, Ordering::Release);
                    tool(&format!("toolu_round_{call}"))
                } else {
                    answer(&format!("reply-{call}"))
                }
            }
            MockMode::ToolOnFallback => {
                if current_refuses && !has_tool_result && model != FALLBACK_MODEL {
                    refusal()
                } else if !has_tool_result && model == FALLBACK_MODEL {
                    tool(&format!("toolu_probe_{}", self.seed))
                } else {
                    answer("settled-done")
                }
            }
            MockMode::TurnBoundChain => {
                let msgs = parsed.get("messages").and_then(Value::as_array);
                let in_chain = msgs
                    .and_then(|msgs| {
                        msgs.iter()
                            .rev()
                            .find(|m| m["role"] == "user" && !m.to_string().contains("tool_result"))
                    })
                    .is_some_and(|m| m.to_string().contains("CHAIN-LATCH"));
                let tool_count = msgs.map_or(0, |msgs| {
                    msgs.iter()
                        .filter(|m| m.to_string().contains("tool_result"))
                        .count()
                });
                if every_model_refuses {
                    refusal()
                } else if in_chain {
                    match (tool_count, model) {
                        (0, OPUS56_MODEL) => refusal_sse_category(&id, model, "frontier_llm"),
                        (0, OPUS5_MODEL) => refusal_sse_category(&id, model, "cyber"),
                        (0, FALLBACK_MODEL) => tool(&format!("toolu_chain_0_{call}")),
                        (1, OPUS56_MODEL) => refusal_sse_category(&id, model, "cyber"),
                        (1, FALLBACK_MODEL) => tool(&format!("toolu_chain_1_{call}")),
                        _ => answer(&format!("chain-done-{call}")),
                    }
                } else if current_refuses && model != FALLBACK_MODEL {
                    refusal()
                } else {
                    answer(&format!("reply-{call}"))
                }
            }
            MockMode::CrashWhileLatched => {
                let msgs = parsed.get("messages").and_then(Value::as_array);
                let turn_refuses = msgs
                    .and_then(|msgs| {
                        msgs.iter()
                            .rev()
                            .find(|m| m["role"] == "user" && !m.to_string().contains("tool_result"))
                    })
                    .is_some_and(|m| m.to_string().contains("REFUSE"));
                let tool_count = msgs.map_or(0, |msgs| {
                    msgs.iter()
                        .filter(|m| m.to_string().contains("tool_result"))
                        .count()
                });
                if turn_refuses && tool_count == 0 && model != FALLBACK_MODEL {
                    refusal()
                } else if turn_refuses && tool_count == 0 && model == FALLBACK_MODEL {
                    tool(&format!("toolu_first_{}", self.seed))
                } else if turn_refuses && tool_count == 1 && model != FALLBACK_MODEL {
                    refusal()
                } else if turn_refuses && tool_count == 1 && model == FALLBACK_MODEL {
                    tool(&format!("toolu_latch_{}", self.seed))
                } else {
                    answer("latched-resumed-done")
                }
            }
        };
        WireResponse::SseWithId(sse, "req_refusal_fb")
    }
}

struct Opened(BaseOpened);

impl Opened {
    async fn open(
        session_id: &str,
        fresh: bool,
        model: nanocode::ClaudeModel,
        codesign: bool,
        facts: Arc<GateFacts>,
        mock: &Arc<MockClaude>,
        tool_runs: Option<Arc<AtomicU64>>,
    ) -> Result<Self, String> {
        Self::open_with_scope(
            session_id,
            fresh,
            model,
            codesign,
            nanocode::claude::RefusalFallbackScope::ReturnOnce,
            facts,
            mock,
            tool_runs,
        )
        .await
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "simulator helper passes explicit open parameters"
    )]
    async fn open_with_scope(
        session_id: &str,
        fresh: bool,
        model: nanocode::ClaudeModel,
        codesign: bool,
        scope: nanocode::claude::RefusalFallbackScope,
        facts: Arc<GateFacts>,
        mock: &Arc<MockClaude>,
        tool_runs: Option<Arc<AtomicU64>>,
    ) -> Result<Self, String> {
        let held = Arc::clone(&mock.held);
        let mock = Arc::clone(mock);
        let client = claude_client(scripted(move |_, body| Arc::clone(&mock).respond(body)))?;
        let tools = match tool_runs {
            Some(runs) => {
                let gate: Arc<dyn EffectGate> = Arc::new(GateEffects::new(facts.log(session_id)));
                Tools::builder()
                    .effect_gate(gate)
                    .without_defaults()
                    .tool(FunctionTool::new(
                        PROBE_TOOL,
                        "probe external effect",
                        json!({"type": "object"}),
                        Arc::new(ProbeTool { runs, held }),
                    ))
                    .build()
                    .map_err(|e| format!("tools: {e}"))?
            }
            None => Tools::builder()
                .without_defaults()
                .build()
                .map_err(|e| format!("tools: {e}"))?,
        };
        let mut harness = nanocode::ClaudeHarness::new(client)
            .direct_tools_for(|_| true)
            .configure(move |claude| Ok(claude.refusal_fallback_scope(scope)));
        if codesign {
            harness = harness.codesign(true);
        }
        let runtime = nanocode::Nanocode::builder(crate::context())
            .runner_management(false)
            .tools(tools)
            .gates(Arc::clone(&facts))
            .claude(harness)
            .build()
            .map_err(|e| format!("runtime: {e}"))?;
        let (agent, _events) = if fresh {
            runtime
                .spawn()
                .session_id(session_id)
                .backend::<nanocode::Claude>()
                .model(model)
                .build()
                .await
                .map_err(|e| format!("spawn: {e}"))?
        } else {
            runtime
                .open_session(session_id)
                .await
                .map_err(|e| format!("open: {e}"))?
        };
        if fresh {
            facts
                .log(session_id)
                .claim()
                .await
                .map_err(|e| format!("claim: {e}"))?;
        }
        Ok(Self(BaseOpened {
            runtime,
            agent,
            facts,
        }))
    }

    async fn turn(
        &self,
        id: &str,
        prompt: &str,
        expected: Option<&[RefusalFallback]>,
    ) -> Result<String, String> {
        let mut turn = self
            .0
            .agent
            .prompt(PromptRequest::new(prompt).request_id(id))
            .await
            .map_err(|e| format!("prompt {id}: {e}"))?;
        self.0
            .agent
            .acknowledge()
            .await
            .map_err(|e| format!("acknowledge {id}: {e}"))?;
        let result = (&mut turn).await.map_err(|e| format!("result {id}: {e}"))?;
        if let Some(expected) = expected {
            let mut courses = Vec::new();
            while let Some(event) = turn.try_next() {
                if event.kind == AgentEventKind::ModelRefusalFallback {
                    let AgentEventData::Model(ModelEvent::RefusalFallback(course)) =
                        event.data().map_err(|error| error.to_string())?
                    else {
                        return Err(format!("{id}: fallback event lost its typed payload"));
                    };
                    courses.push(course);
                }
            }
            if courses != expected {
                return Err(format!(
                    "{id}: fallback events {courses:?}, expected {expected:?}"
                ));
            }
        }
        Ok(result.final_message().to_owned())
    }

    async fn compacted(&self) -> Result<Option<RefusalFallback>, String> {
        let ticket = self.begin_compaction().await?;
        settled(&ticket).await
    }

    async fn begin_compaction(&self) -> Result<CompactionTicket, String> {
        self.0
            .agent
            .begin_compaction(None)
            .await
            .map_err(|e| format!("begin compaction: {e}"))?
            .ok_or_else(|| "a session with turns found nothing to compact".to_owned())
    }

    async fn refused_turn(&self, id: &str, prompt: &str) -> Result<(), String> {
        let mut turn = self
            .0
            .agent
            .prompt(PromptRequest::new(prompt).request_id(id))
            .await
            .map_err(|e| format!("prompt {id}: {e}"))?;
        match (&mut turn).await {
            Err(nanocode::NanocodeError::Response(failure))
                if failure.rejected() && !failure.retryable() => {}
            Err(error) => return Err(format!("{id}: refusal is not a provider error: {error:?}")),
            Ok(_) => return Err(format!("{id}: a turn every model refused succeeded")),
        }
        while let Some(event) = turn.try_next() {
            if let AgentEventData::Run(RunEvent::Failed(failed)) =
                event.data().map_err(|error| error.to_string())?
            {
                return match failed.reason_code {
                    RunFailureReason::Provider => Ok(()),
                    reason => Err(format!("{id}: refusal ended with reason {reason:?}")),
                };
            }
        }
        Err(format!("{id}: refused turn emitted no run.failed"))
    }

    async fn close(self) -> Result<(), String> {
        self.0.close().await
    }
}

async fn settled(ticket: &CompactionTicket) -> Result<Option<RefusalFallback>, String> {
    let receipt = ticket.receipt().await;
    receipt
        .installed()
        .map(|installed| installed.refusal_fallback.clone())
        .ok_or_else(|| {
            format!(
                "the compaction ended {} and not installed",
                receipt.status()
            )
        })
}

async fn check_refusal_never_returns_to_a_model_that_refused(
    seed: u64,
    stats: &mut RefusalFallbackStats,
) -> Result<u64, String> {
    let session = format!("0190f5a2-7c1e-7000-86f1-{seed:012x}");
    let gates = Arc::new(MemoryGates::new());
    let mock = MockClaude::new(MockMode::TextOnly, seed);
    let opened = Opened::open(
        &session,
        true,
        nanocode::ClaudeModel::Opus56,
        false,
        open_facts(gates as SharedGates, None, Arc::new(AtomicU64::new(0))),
        &mock,
        None,
    )
    .await?;
    let prompt = format!("REFUSE-BOUNCE {seed}");
    let ended = opened.turn("bounce", &prompt, None).await;
    opened.close().await?;
    let asked = models(&mock.asking(&prompt));
    let chain = [OPUS56_MODEL, OPUS5_MODEL, FALLBACK_MODEL];
    if asked.len() < chain.len()
        || asked.iter().zip(chain).any(|(asked, hop)| asked != hop)
        || asked[chain.len()..]
            .iter()
            .any(|model| model != FALLBACK_MODEL)
    {
        return Err(format!(
            "a refusal fell back to a model that had already refused the request: asked {asked:?}, ended {ended:?}"
        ));
    }
    stats.bounce_checks += 1;
    Ok(fnv(FNV_OFFSET, asked.join(",").as_bytes()))
}

async fn check_single_refusal_reopen_returns_to_main(
    seed: u64,
    stats: &mut RefusalFallbackStats,
) -> Result<u64, String> {
    use RefusalFallback::{Latched, Main, Returned, Serving};

    let session = format!("0190f5a2-7c1e-7000-8600-{seed:012x}");
    let gates = Arc::new(MemoryGates::new());
    let mock = MockClaude::new(MockMode::TextOnly, seed);
    let recovered = Arc::new(AtomicU64::new(0));
    let f1 = format!("safe-alpha-{seed}");
    let f2 = format!("bravo REFUSE-{seed}");
    let f3 = format!("charlie-benign-{seed}");
    let f4 = format!("delta REFUSE-{seed}");
    let f5 = format!("echo-fresh-main-{seed}");

    let open = |fresh| {
        Opened::open(
            &session,
            fresh,
            nanocode::ClaudeModel::Fable52,
            false,
            open_facts(
                Arc::clone(&gates) as SharedGates,
                None,
                Arc::clone(&recovered),
            ),
            &mock,
            None,
        )
    };
    let first = open(true).await?;
    let serving = Serving {
        model: FABLE_FALLBACK.into(),
        category: Some("cyber".into()),
    };
    first.turn("f1", &f1, Some(&[Main])).await?;
    first
        .turn("f2", &f2, Some(&[Main, serving.clone(), Returned]))
        .await?;
    first.close().await?;

    if models(&mock.asking(&f1)) != [FABLE_MODEL] {
        return Err(format!(
            "benign turn f1 ran on {:?}, expected [{FABLE_MODEL}]",
            models(&mock.asking(&f1))
        ));
    }
    if models(&mock.asking(&f2)) != [FABLE_MODEL, FABLE_FALLBACK] {
        return Err(format!(
            "first refusal f2 ran on {:?}, expected [{FABLE_MODEL}, {FABLE_FALLBACK}]",
            models(&mock.asking(&f2))
        ));
    }

    let second = open(false).await?;
    second.turn("f3", &f3, Some(&[Main])).await?;
    second
        .turn("f4", &f4, Some(&[Main, serving, Returned]))
        .await?;
    second.turn("f5", &f5, Some(&[Main])).await?;
    second
        .refused_turn("f6", &format!("golf REFUSE-EVERYWHERE-{seed}"))
        .await?;
    second.close().await?;

    if models(&mock.asking(&f3)) != [FABLE_MODEL] {
        return Err(format!(
            "turn f3 after single refusal + reopen ran on {:?}, expected [{FABLE_MODEL}]",
            models(&mock.asking(&f3))
        ));
    }
    if models(&mock.asking(&f4)) != [FABLE_MODEL, FABLE_FALLBACK] {
        return Err(format!(
            "second-turn refusal f4 ran on {:?}, expected [{FABLE_MODEL}, {FABLE_FALLBACK}]",
            models(&mock.asking(&f4))
        ));
    }
    let f5_bodies = mock.asking(&f5);
    if models(&f5_bodies) != [FABLE_MODEL] {
        return Err(format!(
            "turn f5 after refused turn ran on {:?}, expected [{FABLE_MODEL}]",
            models(&f5_bodies)
        ));
    }

    let chain_session = format!("0190f5a2-7c1e-7000-8604-{seed:012x}");
    let chain_gates = Arc::new(MemoryGates::new());
    let chain_mock = MockClaude::new(MockMode::TurnBoundChain, seed);
    let chain_runs = Arc::new(AtomicU64::new(0));
    let chain_recovered = Arc::new(AtomicU64::new(0));
    let open_chain = |fresh| {
        Opened::open(
            &chain_session,
            fresh,
            nanocode::ClaudeModel::Opus56,
            false,
            open_facts(
                Arc::clone(&chain_gates) as SharedGates,
                None,
                Arc::clone(&chain_recovered),
            ),
            &chain_mock,
            Some(Arc::clone(&chain_runs)),
        )
    };
    let c1 = format!("opus56 CHAIN-LATCH-{seed}");
    let c2 = format!("opus56-next-same-session-{seed}");
    let c3 = format!("opus56-next-after-reopen-{seed}");
    let chain = open_chain(true).await?;
    let before_o1 = chain_mock.log.requests().len();
    chain
        .turn(
            "o1",
            &c1,
            Some(&[
                Main,
                Serving {
                    model: OPUS5_MODEL.into(),
                    category: Some("frontier_llm".into()),
                },
                Serving {
                    model: FALLBACK_MODEL.into(),
                    category: Some("cyber".into()),
                },
                Returned,
                Latched {
                    model: FALLBACK_MODEL.into(),
                    category: Some("cyber".into()),
                },
                Main,
            ]),
        )
        .await?;
    let after_o1 = chain_mock.log.requests().len();
    chain.turn("o2", &c2, Some(&[Main])).await?;
    chain.close().await?;

    let c1_models = models(&chain_mock.log.requests()[before_o1..after_o1]);
    let want_c1 = [
        OPUS56_MODEL,
        OPUS5_MODEL,
        FALLBACK_MODEL,
        OPUS56_MODEL,
        FALLBACK_MODEL,
        FALLBACK_MODEL,
    ];
    if c1_models != want_c1 {
        return Err(format!(
            "Opus 5.6 two-hop + second-refusal turn ran on {c1_models:?}, expected {want_c1:?}"
        ));
    }
    let c2_bodies = chain_mock.asking(&c2);
    if models(&c2_bodies) != [OPUS56_MODEL] {
        return Err(format!(
            "next turn after same-turn latch ran on {:?}, expected [{OPUS56_MODEL}]",
            models(&c2_bodies)
        ));
    }
    let reopened_chain = open_chain(false).await?;
    reopened_chain.turn("o3", &c3, Some(&[Main])).await?;
    reopened_chain.close().await?;
    let c3_bodies = chain_mock.asking(&c3);
    if models(&c3_bodies) != [OPUS56_MODEL] {
        return Err(format!(
            "reopened turn after same-turn latch ran on {:?}, expected [{OPUS56_MODEL}]",
            models(&c3_bodies)
        ));
    }

    stats.single_refusal_reopens += 1;
    let wire = [f5_bodies, c2_bodies, c3_bodies];
    Ok(fnv(
        FNV_OFFSET,
        &serde_json::to_vec(&wire).map_err(|e| e.to_string())?,
    ))
}

#[derive(Clone, Copy, Debug)]
enum SummaryCase {
    Idle,
    Overflow,
    Disabled,
    BothRefuse,
    Interrupted,
}

async fn check_summary(seed: u64, case: SummaryCase) -> Result<(), String> {
    use nanocode::claude::RefusalFallbackScope::{Off, ReturnOnce};
    let mock = MockClaude::new(MockMode::Summary(case), seed);
    let disabled = matches!(case, SummaryCase::Disabled);
    let opened = Opened::open_with_scope(
        &format!("0190f5a2-7c1e-7000-8700-{seed:012x}"),
        true,
        nanocode::ClaudeModel::Sonnet46,
        false,
        if disabled { Off } else { ReturnOnce },
        open_facts(Arc::new(MemoryGates::new()), None, Arc::default()),
        &mock,
        None,
    )
    .await?;
    opened.turn("history", "before summary", None).await?;
    let before = mock.log.requests().len();
    if matches!(case, SummaryCase::Overflow) {
        opened
            .turn("overflow", "EXHAUST", None)
            .await
            .map_err(|error| {
                format!(
                    "{error}, requests {:?}",
                    models(&mock.log.requests()[before..])
                )
            })?;
    } else {
        let ticket = opened.begin_compaction().await?;
        let receipt = ticket.receipt().await;
        let success = matches!(case, SummaryCase::Idle);
        let usage = receipt.usage.reported();
        let expected = match case {
            SummaryCase::Idle => (17, 2),
            SummaryCase::BothRefuse => (32, 2),
            SummaryCase::Disabled => (16, 1),
            SummaryCase::Interrupted => (36, 1),
            SummaryCase::Overflow => unreachable!(),
        };
        if receipt.installed().is_some() != success
            || receipt.usage.is_exact() == matches!(case, SummaryCase::Interrupted)
            || (usage.input_tokens(), usage.output_tokens()) != expected
            || (matches!(case, SummaryCase::Interrupted)
                && usage.estimated_cost().map(|cost| cost.amount().nano_usd())
                    != Some(16 * 3_000 + 15_000 + 20 * 5_000))
        {
            return Err(format!(
                "{} with {:?}, requests {:?}",
                receipt.status(),
                usage,
                models(&mock.log.requests()[before..])
            ));
        }
    }
    opened.turn("after", "after summary", None).await?;
    let requests = mock.log.requests();
    let ran = models(&requests[before..]);
    let expected: &[&str] = match case {
        SummaryCase::Overflow => &[MAIN_MODEL, MAIN_MODEL, OPUS5_MODEL, MAIN_MODEL, MAIN_MODEL],
        SummaryCase::Disabled => &[MAIN_MODEL, MAIN_MODEL],
        SummaryCase::Idle | SummaryCase::BothRefuse | SummaryCase::Interrupted => {
            &[MAIN_MODEL, OPUS5_MODEL, MAIN_MODEL]
        }
    };
    if ran != expected {
        return Err(format!("ran on {ran:?}, expected {expected:?}"));
    }
    if !disabled {
        let at = before + usize::from(matches!(case, SummaryCase::Overflow));
        for field in ["messages", "compaction"] {
            if requests[at][field] != requests[at + 1][field] {
                return Err(format!("summary fallback changed {field}"));
            }
        }
    }
    opened.close().await
}

async fn check_compaction_returns_to_main(
    seed: u64,
    stats: &mut RefusalFallbackStats,
) -> Result<u64, String> {
    use RefusalFallback::{Latched, Main, Returned, Serving};

    let gates = Arc::new(MemoryGates::new());
    let mock = MockClaude::new(MockMode::ToolRounds, seed);
    let recovered = Arc::new(AtomicU64::new(0));
    let runs = Arc::new(AtomicU64::new(0));
    for case in [
        SummaryCase::Idle,
        SummaryCase::Overflow,
        SummaryCase::Disabled,
        SummaryCase::BothRefuse,
    ] {
        check_summary(seed, case)
            .await
            .map_err(|error| format!("{case:?}: {error}"))?;
        stats.compactions += 1;
    }
    let session = |kind: u8| format!("0190f5a2-7c1e-7000-86{kind:02x}-{seed:012x}");
    let open_scope = |id: String, fresh, scope| {
        let (gates, mock) = (Arc::clone(&gates), Arc::clone(&mock));
        let (recovered, runs) = (Arc::clone(&recovered), Arc::clone(&runs));
        async move {
            Opened::open_with_scope(
                &id,
                fresh,
                nanocode::ClaudeModel::Sonnet46,
                false,
                scope,
                open_facts(gates as SharedGates, None, recovered),
                &mock,
                Some(runs),
            )
            .await
        }
    };
    let open =
        |id: String, fresh| open_scope(id, fresh, nanocode::claude::RefusalFallbackScope::Session);
    let ran = |needle: &str, expected: &str| match models(&mock.asking(needle)) {
        ran if ran == [expected] => Ok(()),
        ran => Err(format!("{needle} ran on {ran:?}, expected [{expected}]")),
    };
    let serving = || Serving {
        model: FALLBACK_MODEL.into(),
        category: Some("cyber".into()),
    };
    let latched = |category: Option<&str>| Latched {
        model: FALLBACK_MODEL.into(),
        category: category.map(str::to_owned),
    };
    let refused = |id: &str| format!("{id} REFUSE-{seed}");
    let benign = |id: &str| format!("{id}-benign-{seed}");

    let turn_bound = open_scope(
        session(4),
        true,
        nanocode::claude::RefusalFallbackScope::ReturnOnce,
    )
    .await?;
    turn_bound
        .turn("tb1", &refused("tb1"), Some(&[Main, serving(), Returned]))
        .await?;
    let tb_after = turn_bound.compacted().await?;
    if tb_after != Some(Main) {
        return Err(format!(
            "turn-bound idle compaction after refused turn reported {tb_after:?}, expected Main"
        ));
    }
    turn_bound.close().await?;

    let first = open(session(2), true).await?;
    let latches_first = [Main, latched(Some("cyber"))];
    first
        .turn("c1", &refused("c1"), Some(&latches_first))
        .await?;
    first
        .turn("c3", &benign("c3"), Some(&[latched(None)]))
        .await?;
    ran(&benign("c3"), FALLBACK_MODEL)?;
    let after = first.compacted().await?;
    if after != Some(Main) {
        return Err(format!(
            "a compaction that summarized every refused request reports {after:?}, expected Main"
        ));
    }
    first.turn("c4", &benign("c4"), Some(&[Main])).await?;
    ran(&benign("c4"), MAIN_MODEL)?;
    first.close().await?;

    let second = open(session(2), false).await?;
    second.turn("c5", &benign("c5"), Some(&[Main])).await?;
    ran(&benign("c5"), MAIN_MODEL)?;
    second
        .turn("c6", &refused("c6"), Some(&latches_first))
        .await?;
    second
        .0
        .agent
        .set_auto_compact_token_limit(Some(1))
        .await
        .map_err(|e| format!("compaction trigger: {e}"))?;
    let before = mock.log.requests().len();
    second
        .turn(
            "c8",
            &format!("c8 PROBE-{seed}"),
            Some(&[latched(None), Main]),
        )
        .await?;
    second.close().await?;
    let rounds = models(
        &mock.log.requests()[before..]
            .iter()
            .filter(|body| {
                body.get("compaction").is_none() && !current_turn_contains(body, SUMMARY_CUE)
            })
            .cloned()
            .collect::<Vec<_>>(),
    );
    let switched = rounds.iter().position(|model| model == MAIN_MODEL);
    if rounds.first().map(String::as_str) != Some(FALLBACK_MODEL)
        || switched.is_none_or(|at| rounds[at..].iter().any(|model| model != MAIN_MODEL))
    {
        return Err(format!(
            "a turn compacted between its rounds ran on {rounds:?}, expected the fallback model and then only {MAIN_MODEL}"
        ));
    }

    let third_tb = open_scope(
        session(5),
        true,
        nanocode::claude::RefusalFallbackScope::ReturnOnce,
    )
    .await?;
    third_tb
        .turn("tbd1", &benign("tbd1"), Some(&[Main]))
        .await?;
    let held = Arc::new(Signal::new());
    mock.held.set(Some(Arc::clone(&held)));
    let ticket = third_tb.begin_compaction().await?;
    third_tb
        .turn(
            "tbd2",
            &format!("tbd2 PROBE-ONCE REFUSE-{seed}"),
            Some(&[Main, serving(), Returned]),
        )
        .await?;
    let after = settled(&ticket).await?;
    if after != Some(Returned) {
        return Err(format!(
            "a mid-turn compaction that kept a refused request reports {after:?}, expected Returned"
        ));
    }
    third_tb.close().await?;

    let third = open(session(3), true).await?;
    third.turn("d1", &benign("d1"), Some(&[Main])).await?;
    third
        .turn("d3", &refused("d3"), Some(&latches_first))
        .await?;
    third
        .turn("d4", "EXHAUST", Some(&[latched(None), Main]))
        .await?;
    let requests = mock.log.requests();
    let resumed = requests.last().and_then(|body| body["model"].as_str());
    if resumed != Some(MAIN_MODEL) {
        return Err(format!(
            "exhausted turn resumed on {resumed:?}, expected {MAIN_MODEL}"
        ));
    }
    third.close().await?;

    stats.compactions += 4;
    Ok(fnv(
        FNV_OFFSET,
        &serde_json::to_vec(&[mock.asking(&benign("c4")), mock.asking(&benign("c5"))])
            .map_err(|e| e.to_string())?,
    ))
}

fn check_crash_after_served_tool_intent_replays_settled(
    seed: u64,
    clock: &Arc<Clock>,
    stats: &mut RefusalFallbackStats,
) -> Result<u64, String> {
    let session = format!("0190f5a2-7c1e-7000-8601-{seed:012x}");
    let gates = Arc::new(MemoryGates::new());
    let crashed = Arc::new(AtomicBool::new(false));
    let crash_gates =
        CrashAfterGates::new(Arc::clone(&gates), Arc::clone(&crashed), holds_returned);
    let mock = MockClaude::new(MockMode::ToolOnFallback, seed);
    let tool_runs = Arc::new(AtomicU64::new(0));
    let recovered = Arc::new(AtomicU64::new(0));
    let prompt = format!("probe REFUSE-{seed}");

    let (ended, first_out) = epoch(seed, clock, "refusal_fallback_crash", async {
        let opened = Opened::open(
            &session,
            true,
            nanocode::ClaudeModel::Haiku55,
            true,
            open_facts(
                Arc::clone(&crash_gates) as SharedGates,
                None,
                Arc::clone(&recovered),
            ),
            &mock,
            Some(Arc::clone(&tool_runs)),
        )
        .await?;
        opened.turn("t1", &prompt, None).await?;
        opened.close().await?;
        Ok(())
    });
    if !crashed.load(Ordering::Acquire) {
        return Err(format!(
            "crash-after-served-tool-intent never hit returned+intent gate (ended={ended:?}, out={first_out:?})"
        ));
    }
    if !matches!(ended, Ended::Stuck | Ended::Crashed) {
        return Err(format!(
            "crash-after-served-tool-intent expected stuck/crashed epoch, got {ended:?}"
        ));
    }
    let before_reopen = mock.log.requests().len();
    if before_reopen != 2 {
        return Err(format!(
            "expected 2 model requests before crash (refusal + fallback tool_use), got {before_reopen}"
        ));
    }

    let (reopen_ended, reopen_out) = epoch(seed, clock, "refusal_fallback_reopen", async {
        let opened = Opened::open(
            &session,
            true,
            nanocode::ClaudeModel::Haiku55,
            true,
            open_facts(
                Arc::clone(&gates) as SharedGates,
                Some("probe-ok".to_owned()),
                Arc::clone(&recovered),
            ),
            &mock,
            Some(Arc::clone(&tool_runs)),
        )
        .await?;
        let answer = opened.turn("t1", &prompt, None).await?;
        opened.close().await?;
        Ok(answer)
    });
    let answer = match reopen_out {
        Some(Ok(answer)) => answer,
        other => {
            return Err(format!(
                "reopen after served-tool crash failed (ended={reopen_ended:?}, out={other:?})"
            ));
        }
    };
    if answer != "settled-done" {
        return Err(format!(
            "reopen answer {answer:?}, expected \"settled-done\""
        ));
    }
    if recovered.load(Ordering::Acquire) != 1 {
        return Err(format!(
            "expected exactly 1 reconciled external tool effect, got {}",
            recovered.load(Ordering::Acquire)
        ));
    }
    if tool_runs.load(Ordering::Acquire) != 0 {
        return Err(format!(
            "reconciled tool ran locally {} times, expected 0",
            tool_runs.load(Ordering::Acquire)
        ));
    }
    let requests = mock.log.requests();
    let resumed = &requests[before_reopen..];
    let resumed_models = models(resumed);
    if resumed_models != [HAIKU_MODEL] {
        return Err(format!(
            "resumed request after served-tool crash ran on {resumed_models:?}, expected [{HAIKU_MODEL}]"
        ));
    }
    let wire = resumed[0].to_string();
    if !current_turn_contains(&resumed[0], "probe-ok") {
        return Err(format!(
            "resumed request missing reconciled tool result: {wire}"
        ));
    }
    if !current_turn_contains(&resumed[0], "<total_tokens>") {
        return Err(format!(
            "resumed request dropped <total_tokens> settled-round notice after served fallback course: {wire}"
        ));
    }

    stats.crash_settled_replays += 1;
    Ok(fnv(FNV_OFFSET, wire.as_bytes()))
}

fn check_crash_while_latched_keeps_course_for_turn_only(
    seed: u64,
    clock: &Arc<Clock>,
    stats: &mut RefusalFallbackStats,
) -> Result<u64, String> {
    use RefusalFallback::{Latched, Main};

    let session = format!("0190f5a2-7c1e-7000-8605-{seed:012x}");
    let gates = Arc::new(MemoryGates::new());
    let crashed = Arc::new(AtomicBool::new(false));
    let crash_gates = CrashAfterGates::new(
        Arc::clone(&gates),
        Arc::clone(&crashed),
        holds_latched_tool_intent,
    );
    let mock = MockClaude::new(MockMode::CrashWhileLatched, seed);
    let tool_runs = Arc::new(AtomicU64::new(0));
    let recovered = Arc::new(AtomicU64::new(0));
    let prompt = format!("latch-cut REFUSE-{seed}");
    let next_prompt = format!("after-latch-cut-{seed}");

    let (ended, first_out) = epoch(seed, clock, "refusal_fallback_latch_crash", async {
        let opened = Opened::open(
            &session,
            true,
            nanocode::ClaudeModel::Opus56,
            false,
            open_facts(
                Arc::clone(&crash_gates) as SharedGates,
                None,
                Arc::clone(&recovered),
            ),
            &mock,
            Some(Arc::clone(&tool_runs)),
        )
        .await?;
        opened.turn("l1", &prompt, None).await?;
        opened.close().await?;
        Ok(())
    });
    if !crashed.load(Ordering::Acquire) || !matches!(ended, Ended::Stuck | Ended::Crashed) {
        return Err(format!(
            "crash-while-latched did not cut after latched tool intent (crashed={}, ended={ended:?}, out={first_out:?})",
            crashed.load(Ordering::Acquire)
        ));
    }
    let before_reopen = mock.log.requests().len();
    let (reopen_ended, reopen_out) = epoch(seed, clock, "refusal_fallback_latch_reopen", async {
        let opened = Opened::open(
            &session,
            true,
            nanocode::ClaudeModel::Opus56,
            false,
            open_facts(
                Arc::clone(&gates) as SharedGates,
                Some("latch-probe-ok".to_owned()),
                Arc::clone(&recovered),
            ),
            &mock,
            Some(Arc::clone(&tool_runs)),
        )
        .await?;
        let answer = opened
            .turn(
                "l1",
                &prompt,
                Some(&[
                    Latched {
                        model: FALLBACK_MODEL.into(),
                        category: None,
                    },
                    Main,
                ]),
            )
            .await?;
        opened.turn("l2", &next_prompt, Some(&[Main])).await?;
        opened.close().await?;
        Ok(answer)
    });
    let answer = match reopen_out {
        Some(Ok(answer)) => answer,
        other => {
            return Err(format!(
                "reopen after latched crash failed (ended={reopen_ended:?}, out={other:?})"
            ));
        }
    };
    if answer != "latched-resumed-done" {
        return Err(format!(
            "resumed latched turn answered {answer:?}, expected \"latched-resumed-done\""
        ));
    }
    let requests = mock.log.requests();
    let resumed_models = models(&requests[before_reopen..]);
    if resumed_models != [FALLBACK_MODEL, OPUS56_MODEL] {
        return Err(format!(
            "resumed latched turn + next turn ran on {resumed_models:?}, expected [{FALLBACK_MODEL}, {OPUS56_MODEL}]"
        ));
    }
    stats.crash_settled_replays += 1;
    Ok(fnv(
        FNV_OFFSET,
        requests[before_reopen].to_string().as_bytes(),
    ))
}

pub(crate) fn run_seed(
    seed: u64,
    mutation: RefusalFallbackMutation,
) -> Result<(u64, RefusalFallbackStats), String> {
    let clock = Arc::new(Clock::new());
    host::entered(seed, &clock, || {
        apply_mutation(mutation);
        let mut stats = RefusalFallbackStats::default();
        let mut digest = fnv(FNV_OFFSET, &seed.to_le_bytes());

        let result: Result<(), String> = (|| {
            let (ended, out) = epoch(
                seed,
                &clock,
                "refusal_fallback_bounce",
                check_refusal_never_returns_to_a_model_that_refused(seed, &mut stats),
            );
            let d0 = match out {
                Some(Ok(d)) => d,
                other => {
                    return Err(format!(
                        "refusal_fallback_bounce did not finish cleanly (ended={ended:?}, out={other:?})"
                    ));
                }
            };
            digest = fnv(digest, &d0.to_le_bytes());

            clock.skip(Duration::from_secs(seed % 3_600));
            let (ended, out) = epoch(
                seed,
                &clock,
                "refusal_fallback_single",
                check_single_refusal_reopen_returns_to_main(seed, &mut stats),
            );
            let d1 = match out {
                Some(Ok(d)) => d,
                other => {
                    return Err(format!(
                        "single_refusal_reopen did not finish cleanly (ended={ended:?}, out={other:?})"
                    ));
                }
            };
            digest = fnv(digest, &d1.to_le_bytes());

            let d2 =
                check_crash_after_served_tool_intent_replays_settled(seed, &clock, &mut stats)?;
            digest = fnv(digest, &d2.to_le_bytes());

            let d2b =
                check_crash_while_latched_keeps_course_for_turn_only(seed, &clock, &mut stats)?;
            digest = fnv(digest, &d2b.to_le_bytes());

            let (ended, out) = epoch(
                seed,
                &clock,
                "refusal_fallback_compaction",
                check_compaction_returns_to_main(seed, &mut stats),
            );
            let d3 = match out {
                Some(Ok(d)) => d,
                other => {
                    return Err(format!(
                        "compaction_returns_to_main did not finish cleanly (ended={ended:?}, out={other:?})"
                    ));
                }
            };
            digest = fnv(digest, &d3.to_le_bytes());
            let ((ended, out), spans) = crate::log::capture_spans(|| {
                epoch(
                    seed,
                    &clock,
                    "refusal_fallback_interrupted",
                    check_summary(seed, SummaryCase::Interrupted),
                )
            });
            if !matches!(out, Some(Ok(()))) {
                return Err(format!("interrupted summary: {ended:?}, {out:?}"));
            }
            let span = spans
                .iter()
                .find(|span| span.name == "model.compaction")
                .ok_or("missing compaction span")?;
            if span.str("model") != Some("claude-opus-4-6")
                || span.str("model.response.id") != Some("msg_partial")
                || span.u64("input_tokens") != Some(36)
            {
                return Err(format!(
                    "interrupted summary attributed to {:?}",
                    span.fields
                ));
            }
            stats.compactions += 1;
            Ok(())
        })();

        clear_mutations();
        result.map(|()| (digest, stats))
    })
}
