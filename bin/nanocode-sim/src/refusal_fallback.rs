use std::{
    cell::RefCell,
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Agent, ClaudeClient, FunctionHandler, FunctionTool, HostFuture, PromptRequest, Tools,
    claude::{
        durability::ClaudeExtract,
        transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    },
    tools::{ToolContext, ToolOutput},
};
use nanocode_agent_core::compaction::CompactionTicket;
use nanocode_agent_core::events::{
    AgentEventData, AgentEventKind, ModelEvent, RefusalFallback, RunEvent, RunFailureReason,
};
use nanocode_durability_core::{StoreError, StoreFuture};
use nanocode_gatelog::{
    ChunkKey, ChunkSink, Codec, Encoded, GateError, GateStore, Hash, Head, LiveSink, MemoryGates,
    Session, ThinkingRetention, Tip,
};
use nanocode_gates::{GateConfig, GateEffects, GateFacts, Policy, SharedGates, Window};
use nanocode_http::types::{HeaderMap, HeaderValue, StatusCode, header};
use nanocode_sync::{Atom, Signal};
use nanocode_tool_host::effects::{EffectClass, EffectGate, Recovered};
use serde_json::{Value, json};

use crate::{
    claudefacts,
    executor::{Clock, Ended, Executor, Task},
    host,
    rng::{FNV_OFFSET, Rng, fnv},
};

const BASE_URL: &str = "http://model.sim/v1";
const MAIN_MODEL: &str = "claude-sonnet-4-6";
const HAIKU_MODEL: &str = "claude-haiku-5-5";
const FALLBACK_MODEL: &str = "claude-opus-4-8";
const PROBE_TOOL: &str = "probe";
const SUMMARY_CUE: &str = "Your task is to create a detailed summary of the conversation so far";
const TOOL_ROUNDS: u64 = 4;
const EPOCH_LIMIT: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefusalFallbackMutation {
    None,
    ServedFallbackCourseUnsynced,
    ServedFallbackCourseMarksAnswered,
    StickyFallbackEvent,
    RefusalUntyped,
    CompactionKeepsLatch,
    TailRefusalUnlatches,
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
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RefusalFallbackStats {
    pub single_refusal_reopens: u64,
    pub crash_settled_replays: u64,
    pub compactions: u64,
}

impl RefusalFallbackStats {
    pub const fn add(&mut self, other: &Self) {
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

struct ProbeTool(Arc<AtomicU64>);

impl FunctionHandler for ProbeTool {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            self.0.fetch_add(1, Ordering::AcqRel);
            Ok(Value::String("probe-ran-locally".to_owned()))
        })
    }
}

struct CrashAfterReturnedGates {
    inner: Arc<MemoryGates>,
    crashed: Arc<AtomicBool>,
}

impl CrashAfterReturnedGates {
    fn new(inner: Arc<MemoryGates>, crashed: Arc<AtomicBool>) -> Arc<Self> {
        Arc::new(Self { inner, crashed })
    }

    fn holds_returned(gate: &Encoded) -> bool {
        const NEEDLE: &[u8] = b"\"fallback_latch\":\"returned\"";
        gate.bytes.windows(NEEDLE.len()).any(|w| w == NEEDLE)
            || gate
                .plain_chunks()
                .iter()
                .any(|chunk| chunk.body.windows(NEEDLE.len()).any(|w| w == NEEDLE))
    }
}

impl GateStore for CrashAfterReturnedGates {
    fn claim<'a>(&'a self, session: &'a Session) -> StoreFuture<'a, Result<Head, StoreError>> {
        self.inner.claim(session)
    }

    fn tip<'a>(&'a self, session: &'a Session) -> StoreFuture<'a, Result<Option<Tip>, StoreError>> {
        self.inner.tip(session)
    }

    fn append<'a>(
        &'a self,
        session: &'a Session,
        head: Head,
        gate: &'a Encoded,
    ) -> StoreFuture<'a, Result<Head, GateError>> {
        Box::pin(async move {
            let crash = Self::holds_returned(gate) && !self.crashed.load(Ordering::Acquire);
            let next = self.inner.append(session, head, gate).await?;
            if crash {
                self.crashed.store(true, Ordering::Release);
                std::future::pending::<()>().await;
            }
            Ok(next)
        })
    }

    fn live<'a>(
        &'a self,
        session: &'a Session,
        sink: &'a mut dyn LiveSink,
    ) -> StoreFuture<'a, Result<Head, StoreError>> {
        self.inner.live(session, sink)
    }

    fn chunks<'a>(
        &'a self,
        session: &'a Session,
        keys: &'a [ChunkKey],
        sink: &'a mut dyn ChunkSink,
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.inner.chunks(session, keys, sink)
    }

    fn template<'a>(
        &'a self,
        digest: &'a Hash,
    ) -> StoreFuture<'a, Result<Option<Vec<u8>>, StoreError>> {
        self.inner.template(digest)
    }

    fn put_template<'a>(
        &'a self,
        digest: &'a Hash,
        body: &'a [u8],
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.inner.put_template(digest, body)
    }
}

fn open_facts(
    store: SharedGates,
    recover_output: Option<String>,
    recovered: Arc<AtomicU64>,
) -> Arc<GateFacts> {
    Arc::new(GateFacts::new(GateConfig {
        store,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(ClaudeExtract::new(vec![PROBE_TOOL.to_owned()])),
        tools: Arc::new(ProbeEffects {
            recover_output,
            recovered,
        }),
        workspace: None,
    }))
}

fn event_stream_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert("request-id", HeaderValue::from_static("req_refusal_fb"));
    headers
}

#[derive(Clone, Copy)]
enum MockMode {
    TextOnly,
    ToolOnFallback,
    ToolRounds,
}

struct MockClaude {
    mode: MockMode,
    seed: u64,
    calls: AtomicU64,
    rounds: AtomicU64,
    requests: Atom<Vec<Value>>,
    held: Atom<Option<Arc<Signal>>>,
}

impl MockClaude {
    fn new(mode: MockMode, seed: u64) -> Arc<Self> {
        Arc::new(Self {
            mode,
            seed,
            calls: AtomicU64::new(0),
            rounds: AtomicU64::new(0),
            requests: Atom::new(Vec::new()),
            held: Atom::new(None),
        })
    }

    fn asking(&self, needle: &str) -> Vec<Value> {
        self.requests
            .get()
            .iter()
            .filter(|body| current_turn_contains(body, needle))
            .cloned()
            .collect()
    }
}

fn current_turn_contains(body: &Value, needle: &str) -> bool {
    body.get("messages")
        .and_then(Value::as_array)
        .is_some_and(|messages| {
            messages
                .iter()
                .rev()
                .take_while(|message| {
                    message.get("role").and_then(Value::as_str) != Some("assistant")
                })
                .any(|message| message.to_string().contains(needle))
        })
}

struct Transport(Arc<MockClaude>);

impl HttpTransport for Transport {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let parsed: Value = serde_json::from_str(&request.body).unwrap_or(Value::Null);
            let normalized = claudefacts::normalized(parsed.clone());
            self.0.requests.update(|seen| seen.push(normalized.clone()));
            let call = self.0.calls.fetch_add(1, Ordering::AcqRel) + 1;
            let model = parsed
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(MAIN_MODEL);
            let current_refuses = current_turn_contains(&parsed, "REFUSE");
            let every_model_refuses = current_turn_contains(&parsed, "REFUSE-EVERYWHERE");
            let has_tool_result = current_turn_contains(&parsed, "tool_result");
            let summarizes =
                parsed.get("compaction").is_some() || current_turn_contains(&parsed, SUMMARY_CUE);
            if summarizes && let Some(held) = Option::clone(&self.0.held.get()) {
                held.wait().await;
            }
            let sse = match self.0.mode {
                MockMode::TextOnly => {
                    if every_model_refuses || (current_refuses && model != FALLBACK_MODEL) {
                        refusal_sse(model, call)
                    } else {
                        answer_sse(model, call, &format!("reply-{call}"))
                    }
                }
                MockMode::ToolRounds => {
                    if current_turn_contains(&parsed, "PROBE") {
                        self.0.rounds.store(TOOL_ROUNDS, Ordering::Release);
                    }
                    let left = self.0.rounds.load(Ordering::Acquire);
                    if summarizes {
                        answer_sse(model, call, "summary")
                    } else if current_refuses && model != FALLBACK_MODEL {
                        refusal_sse(model, call)
                    } else if left > 0 {
                        self.0.rounds.store(left - 1, Ordering::Release);
                        tool_use_sse(model, call, &format!("toolu_round_{call}"))
                    } else {
                        answer_sse(model, call, &format!("reply-{call}"))
                    }
                }
                MockMode::ToolOnFallback => {
                    if current_refuses && !has_tool_result && model != FALLBACK_MODEL {
                        refusal_sse(model, call)
                    } else if !has_tool_result && model == FALLBACK_MODEL {
                        tool_use_sse(model, call, &format!("toolu_probe_{}", self.0.seed))
                    } else {
                        answer_sse(model, call, "settled-done")
                    }
                }
            };
            Ok(HttpResponse::new(
                StatusCode::OK,
                event_stream_headers(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

fn answer_sse(model: &str, call: u64, text: &str) -> String {
    let start = json!({"type":"message_start","message":{"id":format!("msg_rf_{call}"),"type":"message","role":"assistant","model":model,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":16,"output_tokens":0}}});
    let block =
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}});
    let delta =
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":text}});
    let stop = json!({"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":4}});
    format!(
        "event: message_start\ndata: {start}\n\nevent: content_block_start\ndata: {block}\n\nevent: content_block_delta\ndata: {delta}\n\nevent: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\nevent: message_delta\ndata: {stop}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
    )
}

fn tool_use_sse(model: &str, call: u64, tool_id: &str) -> String {
    let start = json!({"type":"message_start","message":{"id":format!("msg_rf_{call}"),"type":"message","role":"assistant","model":model,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":120,"output_tokens":0}}});
    let block = json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":tool_id,"name":PROBE_TOOL,"input":{}}});
    let delta = json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{}"}});
    let stop = json!({"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":25}});
    format!(
        "event: message_start\ndata: {start}\n\nevent: content_block_start\ndata: {block}\n\nevent: content_block_delta\ndata: {delta}\n\nevent: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\nevent: message_delta\ndata: {stop}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
    )
}

fn refusal_sse(model: &str, call: u64) -> String {
    let start = json!({"type":"message_start","message":{"id":format!("msg_rf_{call}"),"type":"message","role":"assistant","model":model,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":16,"output_tokens":0}}});
    let stop = json!({"type":"message_delta","delta":{"stop_reason":"refusal","stop_sequence":null,"stop_details":{"type":"refusal","category":"cyber"}},"usage":{"output_tokens":1}});
    format!(
        "event: message_start\ndata: {start}\n\nevent: message_delta\ndata: {stop}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
    )
}

struct Opened {
    runtime: nanocode::Nanocode,
    agent: Agent,
    facts: Arc<GateFacts>,
}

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
        let client = ClaudeClient::messages_api(
            BASE_URL,
            "sk-sim",
            Duration::from_secs(10),
            Duration::from_secs(600),
        )
        .map_err(|e| format!("claude client: {e}"))?
        .with_transport(Transport(Arc::clone(mock)));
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
                        Arc::new(ProbeTool(runs)),
                    ))
                    .build()
                    .map_err(|e| format!("tools: {e}"))?
            }
            None => Tools::builder()
                .without_defaults()
                .build()
                .map_err(|e| format!("tools: {e}"))?,
        };
        let mut harness = nanocode::ClaudeHarness::new(client).direct_tools_for(|_| true);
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
        Ok(Self {
            runtime,
            agent,
            facts,
        })
    }

    async fn turn(
        &self,
        id: &str,
        prompt: &str,
        expected: Option<&[RefusalFallback]>,
    ) -> Result<String, String> {
        let mut turn = self
            .agent
            .prompt(PromptRequest::new(prompt).request_id(id))
            .await
            .map_err(|e| format!("prompt {id}: {e}"))?;
        self.agent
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
        self.agent
            .begin_compaction(None, None)
            .await
            .map_err(|e| format!("begin compaction: {e}"))?
            .ok_or_else(|| "a session with turns found nothing to compact".to_owned())
    }

    async fn refused_turn(&self, id: &str, prompt: &str) -> Result<(), String> {
        let mut turn = self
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
        let id = self.agent.session_id().to_owned();
        self.agent
            .flush()
            .await
            .map_err(|e| format!("flush: {e}"))?;
        self.facts
            .log(&id)
            .ack()
            .await
            .map_err(|e| format!("ack: {e}"))?;
        self.agent
            .shutdown()
            .await
            .map_err(|e| format!("shutdown agent: {e}"))?;
        self.runtime
            .shutdown()
            .await
            .map_err(|e| format!("shutdown runtime: {e}"))?;
        Ok(())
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

fn models(bodies: &[Value]) -> Vec<String> {
    bodies
        .iter()
        .filter_map(|body| body.get("model").and_then(Value::as_str).map(str::to_owned))
        .collect()
}

fn run_epoch<T>(
    seed: u64,
    clock: &Arc<Clock>,
    label: &str,
    work: impl std::future::Future<Output = Result<T, String>>,
) -> (Ended, Option<Result<T, String>>) {
    let result = RefCell::new(None);
    let mut executor = Executor::new(Arc::clone(clock), Rng::derive(seed, label));
    let task: Task<'_> = Box::pin(async {
        result.replace(Some(work.await));
    });
    let limit = u64::try_from(EPOCH_LIMIT.as_nanos()).unwrap_or(u64::MAX);
    let ended = executor.run(vec![task], Some(clock.now_ns().saturating_add(limit)));
    while !host::spawned().is_empty() {}
    (ended, result.into_inner())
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
    let f5 = format!("echo-latched-{seed}");
    let f6 = format!("foxtrot-reopened-latched-{seed}");

    let open = |fresh| {
        Opened::open(
            &session,
            fresh,
            nanocode::ClaudeModel::Sonnet46,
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
        model: FALLBACK_MODEL.into(),
        category: Some("cyber".into()),
    };
    first.turn("f1", &f1, Some(&[Main])).await?;
    first
        .turn("f2", &f2, Some(&[Main, serving, Returned]))
        .await?;
    first.close().await?;

    let f1_models = models(&mock.asking(&f1));
    if f1_models != [MAIN_MODEL] {
        return Err(format!(
            "benign turn f1 ran on {f1_models:?}, expected [{MAIN_MODEL}]"
        ));
    }
    let f2_models = models(&mock.asking(&f2));
    if f2_models != [MAIN_MODEL, FALLBACK_MODEL] {
        return Err(format!(
            "first refusal f2 ran on {f2_models:?}, expected [{MAIN_MODEL}, {FALLBACK_MODEL}]"
        ));
    }

    let second = open(false).await?;
    let latched = |category| Latched {
        model: FALLBACK_MODEL.into(),
        category,
    };
    second.turn("f3", &f3, Some(&[Returned])).await?;
    second
        .turn("f4", &f4, Some(&[Returned, latched(Some("cyber".into()))]))
        .await?;
    second.turn("f5", &f5, Some(&[latched(None)])).await?;
    second.close().await?;

    let f3_models = models(&mock.asking(&f3));
    if f3_models != [MAIN_MODEL] {
        return Err(format!(
            "benign turn f3 after single refusal + reopen ran on {f3_models:?}, expected [{MAIN_MODEL}]"
        ));
    }
    let f4_models = models(&mock.asking(&f4));
    if f4_models != [MAIN_MODEL, FALLBACK_MODEL] {
        return Err(format!(
            "second refusal f4 ran on {f4_models:?}, expected [{MAIN_MODEL}, {FALLBACK_MODEL}]"
        ));
    }
    let f5_bodies = mock.asking(&f5);
    let f5_models = models(&f5_bodies);
    if f5_models != [FALLBACK_MODEL] {
        return Err(format!(
            "post-second-refusal turn f5 ran on {f5_models:?}, expected [{FALLBACK_MODEL}]"
        ));
    }

    let third = open(false).await?;
    third.turn("f6", &f6, Some(&[latched(None)])).await?;
    third
        .refused_turn("f7", &format!("golf REFUSE-EVERYWHERE-{seed}"))
        .await?;
    third.close().await?;
    let f6_bodies = mock.asking(&f6);
    let f6_models = models(&f6_bodies);
    if f6_models != [FALLBACK_MODEL] {
        return Err(format!(
            "turn f6 after latch + reopen ran on {f6_models:?}, expected [{FALLBACK_MODEL}]"
        ));
    }

    stats.single_refusal_reopens += 1;
    let wire = [f5_bodies, f6_bodies];
    Ok(fnv(
        FNV_OFFSET,
        &serde_json::to_vec(&wire).map_err(|e| e.to_string())?,
    ))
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
    let session = |kind: u8| format!("0190f5a2-7c1e-7000-86{kind:02x}-{seed:012x}");
    let open = |id: String, fresh| {
        let (gates, mock) = (Arc::clone(&gates), Arc::clone(&mock));
        let (recovered, runs) = (Arc::clone(&recovered), Arc::clone(&runs));
        async move {
            Opened::open(
                &id,
                fresh,
                nanocode::ClaudeModel::Sonnet46,
                false,
                open_facts(gates as SharedGates, None, recovered),
                &mock,
                Some(runs),
            )
            .await
        }
    };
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

    let first = open(session(2), true).await?;
    let served = [Main, serving(), Returned];
    first.turn("c1", &refused("c1"), Some(&served)).await?;
    let latches = [Returned, latched(Some("cyber"))];
    first.turn("c2", &refused("c2"), Some(&latches)).await?;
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
    second.turn("c6", &refused("c6"), Some(&served)).await?;
    second.turn("c7", &refused("c7"), Some(&latches)).await?;
    second
        .agent
        .set_auto_compact_token_limit(Some(1))
        .await
        .map_err(|e| format!("compaction trigger: {e}"))?;
    let before = mock.requests.get().len();
    second
        .turn(
            "c8",
            &format!("c8 PROBE-{seed}"),
            Some(&[latched(None), Main]),
        )
        .await?;
    second.close().await?;
    let rounds = models(
        &mock.requests.get()[before..]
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

    let third = open(session(3), true).await?;
    third.turn("d1", &benign("d1"), Some(&[Main])).await?;
    let held = Arc::new(Signal::new());
    mock.held.set(Some(Arc::clone(&held)));
    let ticket = third.begin_compaction().await?;
    third.turn("d2", &refused("d2"), Some(&served)).await?;
    mock.held.set(None);
    held.fire();
    let after = settled(&ticket).await?;
    if after != Some(Returned) {
        return Err(format!(
            "a compaction that kept a refused request reports {after:?}, expected Returned"
        ));
    }
    third.turn("d3", &refused("d3"), Some(&latches)).await?;
    third.close().await?;

    stats.compactions += 3;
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
    let crash_gates = CrashAfterReturnedGates::new(Arc::clone(&gates), Arc::clone(&crashed));
    let mock = MockClaude::new(MockMode::ToolOnFallback, seed);
    let tool_runs = Arc::new(AtomicU64::new(0));
    let recovered = Arc::new(AtomicU64::new(0));
    let prompt = format!("probe REFUSE-{seed}");

    let (ended, first_out) = run_epoch(seed, clock, "refusal_fallback_crash", async {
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
    let before_reopen = mock.requests.get().len();
    if before_reopen != 2 {
        return Err(format!(
            "expected 2 model requests before crash (refusal + fallback tool_use), got {before_reopen}"
        ));
    }

    let (reopen_ended, reopen_out) = run_epoch(seed, clock, "refusal_fallback_reopen", async {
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
    let requests = mock.requests.get();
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

fn run_seed(
    seed: u64,
    mutation: RefusalFallbackMutation,
) -> Result<(u64, RefusalFallbackStats), String> {
    let clock = Arc::new(Clock::new());
    host::entered(seed, &clock, || {
        apply_mutation(mutation);
        let mut stats = RefusalFallbackStats::default();
        let mut digest = fnv(FNV_OFFSET, &seed.to_le_bytes());

        let result: Result<(), String> = (|| {
            let (ended, out) = run_epoch(seed, &clock, "refusal_fallback_single", async {
                nanocode_platform::sleep(Duration::from_secs(seed % 3_600)).await;
                check_single_refusal_reopen_returns_to_main(seed, &mut stats).await
            });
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

            let (ended, out) = run_epoch(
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
            Ok(())
        })();

        clear_mutations();
        result.map(|()| (digest, stats))
    })
}

pub fn judge(
    seed: u64,
    mutation: RefusalFallbackMutation,
    twice: bool,
    verbose: bool,
    totals: &mut RefusalFallbackStats,
) -> Option<String> {
    match run_seed(seed, mutation) {
        Ok((digest, stats)) => {
            totals.add(&stats);
            if verbose {
                println!("seed {seed} digest {digest:016x} refusal_fallback stats={stats:?}");
            }
            if !twice {
                return None;
            }
            match run_seed(seed, mutation) {
                Ok((second, _)) if second == digest => None,
                Ok((second, _)) => Some(format!(
                    "refusal_fallback :: nondeterminism: digest {digest:016x} then {second:016x}"
                )),
                Err(error) => Some(format!("refusal_fallback :: {error}")),
            }
        }
        Err(error) => Some(format!("refusal_fallback :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: RefusalFallbackMutation) -> String {
    let mut command = format!("nanocode-sim --scenario refusal_fallback --seed {seed}");
    if mutation != RefusalFallbackMutation::None {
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
    mutation: RefusalFallbackMutation,
    totals: &RefusalFallbackStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=refusal_fallback mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    if mutation != RefusalFallbackMutation::None {
        use std::io::{self, Write};

        let name = mutation.name();
        if failed > 0 {
            let _ = writeln!(io::stdout(), "MUTATION {name} caught by {failed} seeds");
            return ExitCode::SUCCESS;
        }
        let _ = writeln!(io::stdout(), "MUTATION {name} NOT caught");
        return ExitCode::FAILURE;
    }
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
