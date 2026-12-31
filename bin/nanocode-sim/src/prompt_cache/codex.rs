mod interrupted;

use std::{
    collections::VecDeque,
    future::Future,
    path::PathBuf,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Agent, CodexHarness, CustomModel, ForkRequest, FunctionTool, HarnessFamily, ModelSelection,
    Nanocode, OpenAi, PromptRequest, ReasoningSummary, ServiceTier, Thinking, Tools, WeakAgent,
};
use nanocode_agent::TurnLog as _;
use nanocode_backend_codex::{
    CodexBuilder,
    client::{
        AgentEventKind, ContentItem, FunctionOutputBody, FunctionOutputContent, MessageRole, Model,
        ModelConfig, OpenAiAuth, PromptCacheRetention, PromptCacheTtl, ResponseItem,
        ResponsesHistory, ToolDefinition,
        responses::{JsonSchema, RenderTemplate, RequestProfile},
        session::SessionId,
        transport::{
            ChatGateway, ResponsesTransport, anthropic as codex_anthropic,
            host::{
                ConnectedHost, HostConnectRequest, HostConnection, HostConnectionMetadata,
                HostError, HostFuture, HostHttpBody, HostHttpResponse, HostMessage, HostTransport,
            },
        },
    },
    durability::{CodexDecision, CodexExtract, CodexFacts, CodexFold},
    execution::{
        AfterCompaction, AfterCompactionRequest, BeforeCompaction, BeforeCompactionRequest,
        BeforeToolCall, CompactionReceipt, ExecutionFuture, ToolCallDecision, ToolCallRequest,
    },
    sim::prefix_key_for_sim,
};
use nanocode_durability::{
    DurableAgentExt, DurableSession, MemoryBlobStore, SharedStore, StateStore,
    facts::{DurableFold, Fact, Input, InputKind, ModelOut, OwnedFact},
};
use nanocode_gatelog::{AtRisk, Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, GateStateStore, Policy, SharedGates, Window};
use nanocode_sync::{Slot, oneshot};
use nanocode_sys::base64::STANDARD;
use nanocode_tool_host::image::{Image, ImageHistory, Pixels, encode_png};
use nanocode_tool_runtime::{
    Tool, ToolContext, ToolInput, ToolOutput, ToolResult,
    contract::{ToolOutputBody, ToolOutputContent},
};
use nanocode_types_core::{Prompt, UserInput};
use serde_json::{Map, Value, json, value::RawValue};

use crate::{
    executor::{Clock, Ended, Executor},
    host,
    prompt_cache::{PromptCacheMutation, PromptCacheStats},
    rng::{Rng, fnv},
    sqlstore::SimSql,
};

const API_BASE: &str = "https://api.openai.com/v1";

pub fn run(
    seed: u64,
    _mutation: PromptCacheMutation,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    check_prompt_cache_retention_dropped(seed, digest, stats)?;
    check_prompt_cache_ttl_dropped(seed, digest, stats)?;
    check_reasoning_summary_opt_in(seed, digest, stats)?;
    check_reasoning_summary_parts_distinct(seed, digest, stats)?;
    check_unsorted_tool_schema_keys(seed, digest, stats)?;
    check_resumed_delta_cleared(seed, digest, stats)?;
    check_facts_session_id_unrestored(seed, digest, stats)?;
    check_resumed_continuation_policy_unseeded(seed, digest, stats)?;
    check_continuation_restored_after_image_rewrite(seed, digest, stats)?;
    check_tail_splice_discontinues(seed, digest, stats)?;
    check_web_reopen(seed, stats)?;
    check_legacy_restore_splices_live_tools(seed, digest, stats)?;
    check_chat_compaction_rewrites_system(seed, digest, stats)?;
    check_chat_drops_prompt_cache_key(seed, digest, stats)?;
    check_anthropic_single_message_breakpoint(seed, digest, stats)?;
    check_child_inherits_parent_session_cache_key(seed, digest, stats)?;
    check_stored_ws_renewal_drops_continuation(seed, digest, stats)?;
    check_stored_image_eviction(seed, digest, stats)?;
    check_pdf_input_file(seed, digest, stats)?;
    check_anthropic_pdf_document(seed, digest, stats)?;
    check_code_mode_view_pdf(seed, digest, stats)?;
    check_pdf_compaction_budget(seed, digest, stats)?;
    interrupted::check(seed, digest, stats)?;
    check_compaction_usage_reported(seed, digest, stats)?;
    check_fork_during_summary(seed)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Deterministic async runner & helpers
// ---------------------------------------------------------------------------

fn run_async<T: 'static>(
    seed: u64,
    clock: &Arc<Clock>,
    crash_at_ns: Option<u64>,
    future: impl std::future::Future<Output = Result<T, String>> + 'static,
) -> Result<Option<T>, String> {
    let outcome: Arc<Slot<Result<T, String>>> = Arc::new(Slot::new(None));
    let out_slot = Arc::clone(&outcome);
    let ended = host::entered(seed, clock, || {
        let mut executor = Executor::new(Arc::clone(clock), Rng::derive(seed, "codex-exec"));
        let task = Box::pin(async move {
            let res = future.await;
            let _ = out_slot.put(res);
        });
        executor.run(vec![task], crash_at_ns)
    });
    match ended {
        Ended::Finished => match outcome.take() {
            Some(Ok(val)) => Ok(Some(val)),
            Some(Err(err)) => Err(err),
            None => Err("task finished without producing an outcome".to_owned()),
        },
        Ended::Crashed => Ok(None),
        Ended::Stuck => Err("deterministic executor got stuck with no runnable tasks".to_owned()),
    }
}

fn run_to_completion<T: 'static>(
    seed: u64,
    clock: &Arc<Clock>,
    future: impl std::future::Future<Output = Result<T, String>> + 'static,
) -> Result<T, String> {
    run_async(seed, clock, None, future)?
        .ok_or_else(|| "expected task to complete without crashing".to_owned())
}

fn sim_workspace() -> PathBuf {
    std::env::temp_dir()
}

fn feed_bytes(digest: &mut u64, bytes: &[u8]) {
    *digest = fnv(*digest, bytes);
}

fn shuffle_slice<T>(rng: &mut Rng, items: &mut [T]) {
    for i in (1..items.len()).rev() {
        let j = rng.pick(i + 1);
        items.swap(i, j);
    }
}

fn raw_json(value: &impl serde::Serialize) -> Result<Box<RawValue>, String> {
    serde_json::value::to_raw_value(value).map_err(|err| format!("raw json encode: {err}"))
}

fn harness_fact(turn: &str, decision: CodexDecision) -> Result<OwnedFact<CodexDecision>, String> {
    Ok(Fact::Input(Input {
        turn: turn.to_owned(),
        kind: InputKind::Harness,
        value: raw_json(&decision)?,
        metadata: raw_json(&())?,
        hand: None,
        first: None,
        session_id: None,
        item_id: None,
    }))
}

fn deterministic_session_id(rng: &mut Rng) -> SessionId {
    let mut bytes = [0u8; 16];
    for chunk in bytes.chunks_exact_mut(8) {
        chunk.copy_from_slice(&rng.draw().to_be_bytes());
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x70;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let formatted = format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15]
    );
    formatted
        .parse()
        .expect("deterministic uuid parses as SessionId")
}

// ---------------------------------------------------------------------------
// Scripted HostTransport (HTTP Responses SSE, Chat JSON/SSE, WebSocket)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct RecordedHttpRequest {
    session_id: String,
    body: String,
    json: Value,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
struct RecordedWsMessage {
    connection_gen: usize,
    body: String,
    json: Value,
}

enum HttpPlan {
    Hold(oneshot::Sender<oneshot::Sender<Vec<u8>>>),
    ResponsesText {
        response_id: String,
        text: String,
    },
    ResponsesEvents(Vec<Value>),
    ResponsesFunctionCall {
        response_id: String,
        call_id: String,
        tool_name: String,
        arguments: String,
    },
    ResponsesFunctionCalls {
        response_id: String,
        call_ids: Vec<String>,
        tool_name: String,
    },
    ChatText {
        id: String,
        text: String,
    },
    ChatCompaction {
        id: String,
        summary: String,
    },
    ResponsesItem {
        response_id: String,
        item: Value,
        usage: Value,
    },
}

#[derive(Clone)]
#[allow(dead_code)]
enum WsPlan {
    Text { response_id: String, text: String },
    ConnectionLimitReached,
}

struct ChunkBody(Option<Vec<u8>>);

impl HostHttpBody for ChunkBody {
    fn next(&mut self) -> HostFuture<'_, Result<Option<Vec<u8>>, HostError>> {
        let chunk = self.0.take();
        Box::pin(async move { Ok(chunk) })
    }
}

struct SimWireState {
    http_plans: VecDeque<HttpPlan>,
    http_recorded: Vec<RecordedHttpRequest>,
    ws_plans: VecDeque<WsPlan>,
    ws_recorded: Vec<RecordedWsMessage>,
    ws_connections: usize,
}

struct SimWire {
    clock: Arc<Clock>,
    state: Slot<SimWireState>,
}

impl SimWire {
    fn new(clock: Arc<Clock>) -> Arc<Self> {
        Arc::new(Self {
            clock,
            state: Slot::new(Some(SimWireState {
                http_plans: VecDeque::new(),
                http_recorded: Vec::new(),
                ws_plans: VecDeque::new(),
                ws_recorded: Vec::new(),
                ws_connections: 0,
            })),
        })
    }

    fn with_state<R>(&self, f: impl FnOnce(&mut SimWireState) -> R) -> R {
        let mut st = self
            .state
            .take()
            .expect("single-threaded sim wire state never contended");
        let out = f(&mut st);
        let prev = self.state.put(st);
        debug_assert!(prev.is_none());
        out
    }

    fn push_http(&self, plan: HttpPlan) {
        self.with_state(|st| st.http_plans.push_back(plan));
    }

    #[allow(dead_code)]
    fn push_ws(&self, plan: WsPlan) {
        self.with_state(|st| st.ws_plans.push_back(plan));
    }

    fn http_requests(&self) -> Vec<RecordedHttpRequest> {
        self.with_state(|st| st.http_recorded.clone())
    }

    #[allow(dead_code)]
    fn ws_messages(&self) -> Vec<RecordedWsMessage> {
        self.with_state(|st| st.ws_recorded.clone())
    }

    #[allow(dead_code)]
    fn ws_connection_count(&self) -> usize {
        self.with_state(|st| st.ws_connections)
    }
}

fn responses_sse_events(events: &[Value]) -> Vec<u8> {
    let mut out = String::new();
    for event in events {
        let ty = event
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        out.push_str("event: ");
        out.push_str(ty);
        out.push_str("\ndata: ");
        out.push_str(&event.to_string());
        out.push_str("\n\n");
    }
    out.into_bytes()
}

fn responses_sse_with_usage(
    response_id: &str,
    items: impl IntoIterator<Item = Value>,
    usage: Value,
) -> Vec<u8> {
    let mut events = vec![json!({ "type": "response.created", "response": { "id": response_id } })];
    events.extend(items.into_iter().enumerate().map(|(index, item)| {
        json!({ "type": "response.output_item.done", "output_index": index, "item": item })
    }));
    events.push(json!({
            "type": "response.completed",
            "response": {
                "id": response_id,
                "status": "completed",
                "output": [],
                "usage": usage
            }
    }));
    responses_sse_events(&events)
}

fn responses_sse(response_id: &str, items: impl IntoIterator<Item = Value>) -> Vec<u8> {
    responses_sse_with_usage(
        response_id,
        items,
        json!({ "input_tokens": 12, "output_tokens": 6, "total_tokens": 18 }),
    )
}

fn chat_sse(id: &str, text: &str) -> Vec<u8> {
    let chunk1 = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "choices": [{
            "index": 0,
            "delta": { "role": "assistant", "content": text },
            "finish_reason": null
        }]
    });
    let chunk2 = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25 }
    });
    format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n").into_bytes()
}

struct SimWsConnection {
    wire: Arc<SimWire>,
    connection_gen: usize,
    pending_events: Slot<VecDeque<HostMessage>>,
    closed: AtomicBool,
}

impl HostConnection for SimWsConnection {
    fn send<'a>(&'a self, message: &'a str) -> HostFuture<'a, Result<(), HostError>> {
        let body = message.to_owned();
        Box::pin(async move {
            let parsed: Value = serde_json::from_str(&body)
                .map_err(|err| HostError::new(format!("invalid ws json: {err}")))?;
            let plan = self.wire.with_state(|st| {
                st.ws_recorded.push(RecordedWsMessage {
                    connection_gen: self.connection_gen,
                    body,
                    json: parsed,
                });
                st.ws_plans.pop_front()
            });
            let mut queue = self.pending_events.take().unwrap_or_default();
            match plan {
                Some(WsPlan::Text { response_id, text }) => {
                    queue.push_back(HostMessage::Text(
                        json!({
                            "type": "response.created",
                            "response": { "id": response_id }
                        })
                        .to_string(),
                    ));
                    queue.push_back(HostMessage::Text(
                        json!({
                            "type": "response.output_item.done",
                            "output_index": 0,
                            "item": {
                                "type": "message",
                                "id": format!("msg_{response_id}"),
                                "role": "assistant",
                                "content": [{ "type": "output_text", "text": text }]
                            }
                        })
                        .to_string(),
                    ));
                    queue.push_back(HostMessage::Text(
                        json!({
                            "type": "response.completed",
                            "response": {
                                "id": response_id,
                                "status": "completed",
                                "output": [],
                                "usage": { "input_tokens": 10, "output_tokens": 4, "total_tokens": 14 }
                            }
                        })
                        .to_string(),
                    ));
                }
                Some(WsPlan::ConnectionLimitReached) => {
                    queue.push_back(HostMessage::Text(
                        json!({
                            "type": "error",
                            "error": {
                                "type": "invalid_request_error",
                                "code": "websocket_connection_limit_reached",
                                "message": "WebSocket connection limit reached"
                            }
                        })
                        .to_string(),
                    ));
                }
                None => {
                    return Err(HostError::new("no scripted ws plan remaining"));
                }
            }
            let _ = self.pending_events.put(queue);
            Ok(())
        })
    }

    fn next(&mut self) -> HostFuture<'_, Result<HostMessage, HostError>> {
        Box::pin(async move {
            let mut queue = self.pending_events.take().unwrap_or_default();
            let msg = queue.pop_front().unwrap_or_else(|| HostMessage::Closed {
                detail: "sim ws closed".to_owned(),
            });
            let _ = self.pending_events.put(queue);
            Ok(msg)
        })
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn close(&mut self) {
        self.closed.store(true, Ordering::Release);
    }
}

struct ArcSimWire(Arc<SimWire>);

impl HostTransport for ArcSimWire {
    fn connect<'a>(
        &'a self,
        _request: HostConnectRequest<'a>,
    ) -> HostFuture<'a, Result<ConnectedHost, HostError>> {
        Box::pin(async move {
            let conn_gen = self.0.with_state(|st| {
                st.ws_connections += 1;
                st.ws_connections
            });
            let conn = SimWsConnection {
                wire: Arc::clone(&self.0),
                connection_gen: conn_gen,
                pending_events: Slot::new(Some(VecDeque::new())),
                closed: AtomicBool::new(false),
            };
            Ok(ConnectedHost::new(
                conn,
                HostConnectionMetadata::new(101).with_request_id(format!("ws_req_{conn_gen}")),
            ))
        })
    }

    fn http<'a>(
        &'a self,
        request: HostConnectRequest<'a>,
        body: &'a str,
    ) -> HostFuture<'a, Result<HostHttpResponse, HostError>> {
        let session_id = request.session_id().to_owned();
        let body = body.to_owned();
        Box::pin(async move {
            let parsed: Value = serde_json::from_str(&body)
                .map_err(|err| HostError::new(format!("invalid request json: {err}")))?;
            let plan = self.0.with_state(|st| {
                st.http_recorded.push(RecordedHttpRequest {
                    session_id,
                    body,
                    json: parsed,
                });
                st.http_plans.pop_front()
            });
            let bytes = match plan {
                Some(HttpPlan::Hold(entered)) => {
                    let (send, reply) = oneshot::channel();
                    entered
                        .send(send)
                        .map_err(|_| HostError::new("no observer for held request"))?;
                    reply
                        .await
                        .map_err(|_| HostError::new("held request lost its reply"))?
                }
                Some(HttpPlan::ResponsesText { response_id, text }) => {
                    let item = json!({
                        "type": "message",
                        "id": format!("msg_{response_id}"),
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": text }]
                    });
                    responses_sse(&response_id, [item])
                }
                Some(HttpPlan::ResponsesEvents(events)) => responses_sse_events(&events),
                Some(HttpPlan::ResponsesFunctionCall {
                    response_id,
                    call_id,
                    tool_name,
                    arguments,
                }) => {
                    let item = json!({
                        "type": "function_call",
                        "id": format!("fc_{call_id}"),
                        "call_id": call_id,
                        "name": tool_name,
                        "arguments": arguments
                    });
                    responses_sse(&response_id, [item])
                }
                Some(HttpPlan::ResponsesFunctionCalls {
                    response_id,
                    call_ids,
                    tool_name,
                }) => responses_sse(
                    &response_id,
                    call_ids.into_iter().map(|call_id| {
                        json!({
                            "type": "function_call",
                            "id": format!("fc_{call_id}"),
                            "call_id": call_id,
                            "name": tool_name,
                            "arguments": "{}"
                        })
                    }),
                ),
                Some(HttpPlan::ChatText { id, text }) => chat_sse(&id, &text),
                Some(HttpPlan::ChatCompaction { id, summary }) => json!({
                    "id": id,
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": summary },
                        "finish_reason": "stop"
                    }],
                    "usage": { "prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40 }
                })
                .to_string()
                .into_bytes(),
                Some(HttpPlan::ResponsesItem {
                    response_id,
                    item,
                    usage,
                }) => responses_sse_with_usage(&response_id, [item], usage),
                None => {
                    return Err(HostError::new("no scripted http plan remaining"));
                }
            };
            Ok(HostHttpResponse {
                body: Box::new(ChunkBody(Some(bytes))),
                metadata: HostConnectionMetadata::new(200).with_request_id("req_sim"),
            })
        })
    }

    fn sleep<'a>(&'a self, _session_id: &'a str, duration: Duration) -> HostFuture<'a, ()> {
        let clock = Arc::clone(&self.0.clock);
        Box::pin(async move {
            clock.sleep(duration).await;
        })
    }
}

// ---------------------------------------------------------------------------
// Facts-only GateLog store helper
// ---------------------------------------------------------------------------

struct SimGateTools;

impl nanocode_gates::Tools for SimGateTools {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

struct SimGateEnv {
    gates: Arc<MemoryGates>,
    facts: Arc<GateFacts>,
    store: SharedStore,
}

impl SimGateEnv {
    fn new(state_id: &str) -> Result<Self, String> {
        let gates = Arc::new(MemoryGates::new());
        let facts = Arc::new(GateFacts::new(GateConfig {
            store: Arc::clone(&gates) as SharedGates,
            policy: Policy {
                codec: Codec::Plain,
                at_risk: AtRisk { max: Some(0) },
                seen: Window::Turns(16),
                thinking: ThinkingRetention::Session,
            },
            extract: Arc::new(CodexExtract::new(false, Vec::new())),
            tools: Arc::new(SimGateTools),
            workspace: None,
        }));
        facts
            .bind(
                state_id,
                &(Arc::new(CodexExtract::new(false, Vec::new()))
                    as Arc<dyn nanocode_gates::Extract>),
            )
            .map_err(|err| format!("bind codex extract: {err}"))?;
        let store = SharedStore::new(GateStateStore::new(Arc::clone(&facts)))
            .map_err(|err| format!("SharedStore::new: {err}"))?;
        Ok(Self {
            gates,
            facts,
            store,
        })
    }

    fn reopen_facts(&self, state_id: &str) -> Result<Arc<GateFacts>, String> {
        let facts = Arc::new(GateFacts::new(GateConfig {
            store: Arc::clone(&self.gates) as SharedGates,
            policy: Policy {
                codec: Codec::Plain,
                at_risk: AtRisk { max: Some(0) },
                seen: Window::Turns(16),
                thinking: ThinkingRetention::Session,
            },
            extract: Arc::new(CodexExtract::new(false, Vec::new())),
            tools: Arc::new(SimGateTools),
            workspace: None,
        }));
        facts
            .bind(
                state_id,
                &(Arc::new(CodexExtract::new(false, Vec::new()))
                    as Arc<dyn nanocode_gates::Extract>),
            )
            .map_err(|err| format!("rebind codex extract: {err}"))?;
        Ok(facts)
    }

    fn reopen_store(&self, state_id: &str) -> Result<SharedStore, String> {
        let facts = self.reopen_facts(state_id)?;
        SharedStore::new(GateStateStore::new(facts))
            .map_err(|err| format!("SharedStore::new reopen: {err}"))
    }

    async fn open_durable(&self, state_id: &str) -> Result<DurableSession, String> {
        DurableSession::open_shared(self.store.clone(), state_id.to_owned(), None)
            .await
            .map_err(|err| format!("open durable session: {err}"))
    }

    async fn reopen_durable(&self, state_id: &str) -> Result<DurableSession, String> {
        let store = self.reopen_store(state_id)?;
        DurableSession::open_shared(store, state_id.to_owned(), None)
            .await
            .map_err(|err| format!("reopen durable session: {err}"))
    }

    fn codex_facts(&self, state_id: &str) -> Result<CodexFacts, String> {
        let log: Arc<dyn nanocode_durability::FactLog> = self
            .store
            .facts()
            .ok_or_else(|| "gate store missing facts".to_owned())?
            .scoped(state_id, false);
        CodexFacts::open(log)
            .map(|f| f.keeping_only_facts(true))
            .map_err(|err| format!("open CodexFacts: {err}"))
    }
}

fn direct_empty_tools() -> Tools {
    Tools::builder()
        .without_defaults()
        .exposure(nanocode_tool_host::ToolExposure::DirectOnly)
        .build()
        .expect("empty direct tools build")
}

async fn run_turn(agent: &Agent, prompt: &str, request_id: &str) -> Result<String, String> {
    let turn = agent
        .prompt(PromptRequest::new(prompt).request_id(request_id))
        .await
        .map_err(|err| format!("prompt {request_id}: {err}"))?;
    let completed = turn
        .result()
        .await
        .map_err(|err| format!("turn {request_id} result: {err}"))?;
    Ok(completed.final_message)
}

fn base_openai_https(wire: &Arc<SimWire>, model: Model, store: bool) -> Result<OpenAi, String> {
    OpenAi::builder(OpenAiAuth::api_key("sk-sim"))
        .api_base_url(API_BASE)
        .transport(ResponsesTransport::Https)
        .model(model)
        .store(store)
        .websocket_warmup(false)
        .host_transport(ArcSimWire(Arc::clone(wire)))
        .build()
        .map_err(|err| format!("openai build: {err}"))
}

// ---------------------------------------------------------------------------
// Check 1: codex_prompt_cache_retention_dropped
// ---------------------------------------------------------------------------

fn check_prompt_cache_retention_dropped(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-1");
    let clock = Clock::new();
    let state_id = format!("codex-retention-{seed}-{:x}", rng.draw());
    let prompt1 = format!("retention turn1 payload {:x}", rng.draw());
    let prompt2 = format!("retention turn2 payload {:x}", rng.draw());
    let wire = SimWire::new(Arc::clone(&clock));
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_ret1_{seed}"),
        text: "ack-ret-1".to_owned(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_ret2_{seed}"),
        text: "ack-ret-2".to_owned(),
    });

    let wire_run = Arc::clone(&wire);
    run_to_completion(seed ^ 0x1001, &clock, async move {
        let env = SimGateEnv::new(&state_id)?;
        let openai1 = OpenAi::builder(OpenAiAuth::api_key("sk-sim"))
            .api_base_url(API_BASE)
            .transport(ResponsesTransport::Https)
            .model(Model::Sol62)
            .store(true)
            .websocket_warmup(false)
            .prompt_cache_retention(PromptCacheRetention::Extended24h)
            .host_transport(ArcSimWire(Arc::clone(&wire_run)))
            .build()
            .map_err(|err| format!("openai1 build: {err}"))?;
        let durable1 = env.open_durable(&state_id).await?;
        let (agent1, _events1) = CodexBuilder::new(openai1, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable1)
            .await
            .map_err(|err| format!("durability1: {err}"))?
            .build()
            .map_err(|err| format!("agent1 build: {err}"))?;
        let _ = run_turn(&agent1, &prompt1, "ret-t1").await?;
        drop(agent1);

        // Cold-resume without re-specifying prompt_cache_retention on builder.
        let openai2 = base_openai_https(&wire_run, Model::Sol62, true)?;
        let durable2 = env.reopen_durable(&state_id).await?;
        let (agent2, _events2) = CodexBuilder::new(openai2, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable2)
            .await
            .map_err(|err| format!("durability2: {err}"))?
            .build()
            .map_err(|err| format!("agent2 build: {err}"))?;
        let _ = run_turn(&agent2, &prompt2, "ret-t2").await?;
        Ok(())
    })?;

    let reqs = wire.http_requests();
    if reqs.len() != 2 {
        return Err(format!(
            "check 1: expected 2 HTTP requests, got {}",
            reqs.len()
        ));
    }
    for (idx, req) in reqs.iter().enumerate() {
        let retention = req
            .json
            .get("prompt_cache_retention")
            .and_then(Value::as_str);
        if retention != Some("24h") {
            return Err(format!(
                "check 1 (prompt_cache_retention_dropped): turn {} missing prompt_cache_retention=24h (got {retention:?}, prev={:?}, cache_key={:?}, inputs={:?})",
                idx + 1,
                req.json.get("previous_response_id"),
                req.json.get("prompt_cache_key"),
                req.json
                    .get("input")
                    .and_then(Value::as_array)
                    .map(Vec::len),
            ));
        }
        feed_bytes(digest, req.body.as_bytes());
    }
    stats.codex_checks += 1;
    stats.cold_resumes += 1;
    stats.cache_hits += 1;
    Ok(())
}

// ---------------------------------------------------------------------------
// Check 2: codex_unsorted_tool_schema_keys
// ---------------------------------------------------------------------------

fn build_shuffled_object(rng: &mut Rng, entries: &mut Vec<(String, Value)>) -> Value {
    shuffle_slice(rng, entries);
    let mut map = Map::with_capacity(entries.len());
    for (k, v) in entries.drain(..) {
        map.insert(k, v);
    }
    Value::Object(map)
}

fn build_tool_schema(rng: &mut Rng, reverse: bool) -> JsonSchema {
    let mut leaf_a = vec![
        ("zeta".to_owned(), json!("string")),
        ("alpha".to_owned(), json!("description_a")),
        ("mu".to_owned(), json!(true)),
        ("beta".to_owned(), json!(42)),
    ];
    let mut leaf_b = vec![
        ("omega".to_owned(), json!("integer")),
        ("delta".to_owned(), json!(7)),
        ("gamma".to_owned(), json!("nested_b")),
    ];
    if reverse {
        leaf_a.reverse();
        leaf_b.reverse();
    }
    let prop_a = build_shuffled_object(rng, &mut leaf_a);
    let prop_b = build_shuffled_object(rng, &mut leaf_b);
    let mut props = vec![
        ("z_field".to_owned(), prop_a),
        ("a_field".to_owned(), prop_b),
        ("m_field".to_owned(), json!({ "type": "boolean" })),
    ];
    if reverse {
        props.reverse();
    }
    let props_obj = build_shuffled_object(rng, &mut props);
    let mut root = vec![
        ("type".to_owned(), json!("object")),
        ("properties".to_owned(), props_obj),
        ("additionalProperties".to_owned(), json!(false)),
        ("required".to_owned(), json!(["a_field", "z_field"])),
    ];
    if reverse {
        root.reverse();
    }
    JsonSchema::from(Arc::new(build_shuffled_object(rng, &mut root)))
}

fn make_tool_set(seed: u64, variant: u64) -> Vec<ToolDefinition> {
    let mut rng = Rng::derive(seed ^ variant, "codex-schema-keys");
    let reverse = (variant & 1) == 1;
    let fn_tool = ToolDefinition::Function {
        name: "alpha_op".into(),
        description: "Execute alpha operation".into(),
        strict: true,
        defer_loading: Some(false),
        asynchronous: false,
        parameters: build_tool_schema(&mut rng, reverse),
        output_schema: None,
    };
    let ns_child_a = ToolDefinition::Function {
        name: "query_ledger".into(),
        description: "Query ledger state".into(),
        strict: true,
        defer_loading: Some(false),
        asynchronous: false,
        parameters: build_tool_schema(&mut rng, !reverse),
        output_schema: None,
    };
    let ns_tool = ToolDefinition::Namespace {
        name: "tempo_ns".into(),
        description: "Tempo namespace tools".into(),
        tools: vec![ns_child_a],
    };
    vec![fn_tool, ns_tool]
}

fn check_unsorted_tool_schema_keys(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let tools_a = make_tool_set(seed, 0x2002_0000);
    let mut tools_b = make_tool_set(seed, 0x2002_0001);
    let mut tweak = 2u64;
    while serde_json::to_string(&tools_a).ok() == serde_json::to_string(&tools_b).ok() {
        tools_b = make_tool_set(seed, 0x2002_0000 + tweak);
        tweak += 1;
    }

    let system_prompt = format!("Deterministic Codex system prompt seed={seed}");
    let model = if (seed & 1) == 0 {
        Model::Sol62
    } else {
        Model::Astra62
    };

    let (key_a, prefix_a) =
        prefix_key_for_sim(model, tools_a.clone(), &system_prompt, false, false)
            .map_err(|err| format!("prefix_key_for_sim A: {err}"))?;
    let (key_b, prefix_b) =
        prefix_key_for_sim(model, tools_b.clone(), &system_prompt, false, false)
            .map_err(|err| format!("prefix_key_for_sim B: {err}"))?;

    if key_a != key_b {
        return Err(format!(
            "check 2 (unsorted_tool_schema_keys): prefix_key diverged ({key_a} != {key_b})"
        ));
    }

    let add_id = |items: &[ResponseItem]| -> Option<String> {
        items.iter().find_map(|item| match item {
            ResponseItem::AdditionalTools { id, .. } => id.as_ref().map(|i| i.as_str().to_owned()),
            _ => None,
        })
    };
    let id_a = add_id(&prefix_a).ok_or("check 2: missing AdditionalTools in prefix A")?;
    let id_b = add_id(&prefix_b).ok_or("check 2: missing AdditionalTools in prefix B")?;
    if id_a != id_b {
        return Err(format!(
            "check 2 (unsorted_tool_schema_keys): AdditionalTools.id diverged ({id_a} != {id_b})"
        ));
    }

    let clock_a = Clock::new();
    let clock_b = Clock::new();
    let wire_a = SimWire::new(Arc::clone(&clock_a));
    let wire_b = SimWire::new(Arc::clone(&clock_b));
    wire_a.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_schema_a_{seed}"),
        text: "ok".to_owned(),
    });
    wire_b.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_schema_b_{seed}"),
        text: "ok".to_owned(),
    });

    let cache_key = format!("schema-key-{seed}");
    let prompt_text = format!("schema check seed={seed}");

    let run_wire = |clock: &Arc<Clock>,
                    wire: &Arc<SimWire>,
                    tools: Vec<ToolDefinition>,
                    sys: String,
                    key: String,
                    prompt: String|
     -> Result<String, String> {
        let wire_run = Arc::clone(wire);
        run_to_completion(seed ^ 0x2002, clock, async move {
            let openai = base_openai_https(&wire_run, model, true)?;
            let mut session = openai
                .instructions(sys)
                .prompt_cache_key(key)
                .tool_definitions(tools)
                .build()
                .map_err(|err| format!("session build: {err}"))?;
            let _ = session
                .turn()
                .create(prompt)
                .await
                .map_err(|err| format!("session create: {err}"))?;
            Ok(())
        })?;
        let reqs = wire.http_requests();
        reqs.into_iter()
            .next()
            .map(|r| r.body)
            .ok_or_else(|| "check 2: missing recorded HTTP request".to_owned())
    };

    let wire_body_a = run_wire(
        &clock_a,
        &wire_a,
        tools_a,
        system_prompt.clone(),
        cache_key.clone(),
        prompt_text.clone(),
    )?;
    let wire_body_b = run_wire(
        &clock_b,
        &wire_b,
        tools_b,
        system_prompt,
        cache_key,
        prompt_text,
    )?;

    if wire_body_a != wire_body_b {
        return Err(
            "check 2 (unsorted_tool_schema_keys): serialized wire request JSON diverged on key order"
                .to_owned(),
        );
    }

    feed_bytes(digest, key_a.as_bytes());
    feed_bytes(digest, id_a.as_bytes());
    feed_bytes(digest, wire_body_a.as_bytes());
    stats.codex_checks += 1;
    stats.cache_hits += 1;
    Ok(())
}

// ---------------------------------------------------------------------------
// Check 3: codex_resumed_delta_cleared
// ---------------------------------------------------------------------------

fn check_resumed_delta_cleared(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-3");
    let clock = Clock::new();
    let state_id = format!("codex-delta-{seed}-{:x}", rng.draw());
    let resp1_id = format!("resp_delta1_{seed}");
    let unsent_marker = format!("UNSENT_CLIENT_DELTA_{seed}_{:x}", rng.draw());
    let prompt1 = format!("delta turn1 {:x}", rng.draw());
    let prompt2 = format!("delta turn2 {:x}", rng.draw());

    let wire = SimWire::new(Arc::clone(&clock));
    wire.push_http(HttpPlan::ResponsesText {
        response_id: resp1_id.clone(),
        text: "turn1-ok".to_owned(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_delta2_{seed}"),
        text: "turn2-ok".to_owned(),
    });

    let wire_run = Arc::clone(&wire);
    let marker_run = unsent_marker.clone();
    run_to_completion(seed ^ 0x3003, &clock, async move {
        let env = SimGateEnv::new(&state_id)?;
        let openai1 = base_openai_https(&wire_run, Model::Sol62, true)?;
        let durable1 = env.open_durable(&state_id).await?;
        let (agent1, _events1) = CodexBuilder::new(openai1, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable1)
            .await
            .map_err(|err| format!("durability1: {err}"))?
            .build()
            .map_err(|err| format!("agent1 build: {err}"))?;
        let _ = run_turn(&agent1, &prompt1, "delta-t1").await?;
        drop(agent1);

        let mut client_item = ResponseItem::message(
            MessageRole::Developer,
            [ContentItem::input_text(marker_run)],
        );
        if let ResponseItem::Message { id, .. } = &mut client_item {
            *id = Some("msg_unsent_client_1".into());
        }
        let facts = env.codex_facts(&state_id)?;
        let _ = facts
            .commit(harness_fact(
                "delta-client",
                CodexDecision::ClientItems(vec![client_item]),
            )?)
            .await
            .map_err(|err| format!("commit client item: {err}"))?;
        let _ = env
            .facts
            .log(&state_id)
            .ack()
            .await
            .map_err(|err| format!("ack client item: {err}"))?;

        let openai2 = base_openai_https(&wire_run, Model::Sol62, true)?;
        let durable2 = env.reopen_durable(&state_id).await?;
        let (agent2, _events2) = CodexBuilder::new(openai2, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable2)
            .await
            .map_err(|err| format!("durability2: {err}"))?
            .build()
            .map_err(|err| format!("agent2 build: {err}"))?;
        let _ = run_turn(&agent2, &prompt2, "delta-t2").await?;
        Ok(())
    })?;

    let reqs = wire.http_requests();
    if reqs.len() != 2 {
        return Err(format!(
            "check 3: expected 2 HTTP requests, got {}",
            reqs.len()
        ));
    }
    let req2 = &reqs[1];
    let prev_id = req2
        .json
        .get("previous_response_id")
        .and_then(Value::as_str);
    if prev_id != Some(resp1_id.as_str()) {
        return Err(format!(
            "check 3: expected turn 2 previous_response_id={resp1_id:?}, got {prev_id:?}"
        ));
    }
    if !req2.body.contains(&unsent_marker) {
        return Err(format!(
            "check 3 (resumed_delta_cleared): turn 2 incremental request dropped unsent delta item {unsent_marker}"
        ));
    }
    feed_bytes(digest, req2.body.as_bytes());
    stats.codex_checks += 1;
    stats.cold_resumes += 1;
    stats.cache_hits += 1;
    Ok(())
}

// ---------------------------------------------------------------------------
// Check 4: codex_facts_session_id_unrestored
// ---------------------------------------------------------------------------

fn check_facts_session_id_unrestored(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-4");
    let clock = Clock::new();
    let state_id = format!("codex-state-only-{seed}-{:x}", rng.draw());
    let explicit_session = deterministic_session_id(&mut rng);
    let explicit_session_str = explicit_session.to_string();
    assert_ne!(state_id, explicit_session_str);

    let prompt1 = format!("session-id turn1 {:x}", rng.draw());
    let prompt2 = format!("session-id turn2 {:x}", rng.draw());

    let wire = SimWire::new(Arc::clone(&clock));
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_sid1_{seed}"),
        text: "sid-1".to_owned(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_sid2_{seed}"),
        text: "sid-2".to_owned(),
    });

    let wire_run = Arc::clone(&wire);
    run_to_completion(seed ^ 0x4004, &clock, async move {
        let env = SimGateEnv::new(&state_id)?;
        let openai1 = base_openai_https(&wire_run, Model::Sol62, true)?;
        let durable1 = env.open_durable(&state_id).await?;
        let (agent1, _events1) = CodexBuilder::new(openai1, crate::context())
            .session_id(explicit_session)
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable1)
            .await
            .map_err(|err| format!("durability1: {err}"))?
            .build()
            .map_err(|err| format!("agent1 build: {err}"))?;
        let _ = run_turn(&agent1, &prompt1, "sid-t1").await?;
        drop(agent1);

        let openai2 = base_openai_https(&wire_run, Model::Sol62, true)?;
        let durable2 = env.reopen_durable(&state_id).await?;
        let (agent2, _events2) = CodexBuilder::new(openai2, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable2)
            .await
            .map_err(|err| format!("durability2: {err}"))?
            .build()
            .map_err(|err| format!("agent2 build: {err}"))?;
        let _ = run_turn(&agent2, &prompt2, "sid-t2").await?;
        Ok(())
    })?;

    let reqs = wire.http_requests();
    if reqs.len() != 2 {
        return Err(format!(
            "check 4: expected 2 HTTP requests, got {}",
            reqs.len()
        ));
    }
    if reqs[0].session_id != explicit_session_str {
        return Err(format!(
            "check 4: turn 1 session-id header was {:?}, expected {:?}",
            reqs[0].session_id, explicit_session_str
        ));
    }
    if reqs[1].session_id != reqs[0].session_id {
        return Err(format!(
            "check 4 (facts_session_id_unrestored): turn 2 session-id header {:?} != turn 1 {:?}",
            reqs[1].session_id, reqs[0].session_id
        ));
    }
    feed_bytes(digest, reqs[0].session_id.as_bytes());
    feed_bytes(digest, reqs[1].session_id.as_bytes());
    feed_bytes(digest, reqs[1].body.as_bytes());
    stats.codex_checks += 1;
    stats.cold_resumes += 1;
    stats.cache_hits += 1;
    Ok(())
}

// ---------------------------------------------------------------------------
// Check 5: codex_resumed_continuation_policy_unseeded
// ---------------------------------------------------------------------------

fn check_resumed_continuation_policy_unseeded(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-5");
    let clock = Clock::new();
    let state_id = format!("codex-policy-{seed}-{:x}", rng.draw());
    let prompt1 = format!("policy turn1 {:x}", rng.draw());
    let prompt2 = format!("policy turn2 {:x}", rng.draw());

    let wire = SimWire::new(Arc::clone(&clock));
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_pol1_{seed}"),
        text: "pol-1".to_owned(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_pol2_{seed}"),
        text: "pol-2".to_owned(),
    });

    let wire_run = Arc::clone(&wire);
    run_to_completion(seed ^ 0x5005, &clock, async move {
        let env = SimGateEnv::new(&state_id)?;
        let openai1 = base_openai_https(&wire_run, Model::Sol62, true)?;
        let durable1 = env.open_durable(&state_id).await?;
        let (agent1, _events1) = CodexBuilder::new(openai1, crate::context())
            .service_tier(ServiceTier::Fast)
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable1)
            .await
            .map_err(|err| format!("durability1: {err}"))?
            .build()
            .map_err(|err| format!("agent1 build: {err}"))?;
        let _ = run_turn(&agent1, &prompt1, "pol-t1").await?;
        drop(agent1);

        let openai2 = base_openai_https(&wire_run, Model::Sol62, true)?;
        let durable2 = env.reopen_durable(&state_id).await?;
        let (agent2, _events2) = CodexBuilder::new(openai2, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable2)
            .await
            .map_err(|err| format!("durability2: {err}"))?
            .build()
            .map_err(|err| format!("agent2 build: {err}"))?;
        agent2
            .set_service_tier(ServiceTier::Standard)
            .await
            .map_err(|err| format!("set_service_tier: {err}"))?;
        let _ = run_turn(&agent2, &prompt2, "pol-t2").await?;
        Ok(())
    })?;

    let reqs = wire.http_requests();
    if reqs.len() != 2 {
        return Err(format!(
            "check 5: expected 2 HTTP requests, got {}",
            reqs.len()
        ));
    }
    let req2 = &reqs[1];
    let prev_id = req2
        .json
        .get("previous_response_id")
        .and_then(Value::as_str);
    if prev_id.is_some() {
        return Err(format!(
            "check 5 (resumed_continuation_policy_unseeded): turn 2 sent stale previous_response_id={prev_id:?} after service_tier changed Fast -> Standard"
        ));
    }
    feed_bytes(digest, req2.body.as_bytes());
    stats.codex_checks += 1;
    stats.cold_resumes += 1;
    Ok(())
}

// ---------------------------------------------------------------------------
// Check 6: codex_continuation_restored_after_image_rewrite
// ---------------------------------------------------------------------------

fn check_continuation_restored_after_image_rewrite(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-6");
    let clock = Clock::new();
    let state_id = format!("codex-img-{seed}-{:x}", rng.draw());
    let prompt1 = format!("img turn1 {:x}", rng.draw());
    let prompt2 = format!("img turn2 {:x}", rng.draw());

    let wire = SimWire::new(Arc::clone(&clock));
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_img1_{seed}"),
        text: "img-1".to_owned(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_img2_{seed}"),
        text: "img-2".to_owned(),
    });

    let wire_run = Arc::clone(&wire);
    run_to_completion(seed ^ 0x6006, &clock, async move {
        let env = SimGateEnv::new(&state_id)?;
        let openai1 = base_openai_https(&wire_run, Model::Sol62, true)?;
        let durable1 = env.open_durable(&state_id).await?;
        let (agent1, _events1) = CodexBuilder::new(openai1, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable1)
            .await
            .map_err(|err| format!("durability1: {err}"))?
            .build()
            .map_err(|err| format!("agent1 build: {err}"))?;
        let _ = run_turn(&agent1, &prompt1, "img-t1").await?;
        drop(agent1);

        let call_id = format!("call_bad_img_{seed}");
        let bad_call_item: ResponseItem = serde_json::from_value(json!({
            "type": "function_call",
            "id": format!("fc_bad_img_{seed}"),
            "name": "read_image",
            "arguments": "{}",
            "call_id": call_id,
        }))
        .map_err(|err| format!("build bad call item: {err}"))?;
        let bad_img_item = ResponseItem::function_call_output(
            call_id,
            FunctionOutputBody::Content(vec![FunctionOutputContent::InputImage {
                image_url: "data:image/png;base64,!!!NOT_VALID_BASE64!!!".into(),
                detail: None,
            }]),
        );
        let facts = env.codex_facts(&state_id)?;
        let _ = facts
            .commit(harness_fact(
                "img-inject",
                CodexDecision::Items(vec![bad_call_item, bad_img_item]),
            )?)
            .await
            .map_err(|err| format!("commit bad image item: {err}"))?;
        let _ = env
            .facts
            .log(&state_id)
            .ack()
            .await
            .map_err(|err| format!("ack bad image item: {err}"))?;

        let openai2 = base_openai_https(&wire_run, Model::Sol62, true)?;
        let durable2 = env.reopen_durable(&state_id).await?;
        let (agent2, _events2) = CodexBuilder::new(openai2, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable2)
            .await
            .map_err(|err| format!("durability2: {err}"))?
            .build()
            .map_err(|err| format!("agent2 build: {err}"))?;
        let _ = run_turn(&agent2, &prompt2, "img-t2").await?;
        Ok(())
    })?;

    let reqs = wire.http_requests();
    if reqs.len() != 2 {
        return Err(format!(
            "check 6: expected 2 HTTP requests, got {}",
            reqs.len()
        ));
    }
    let req2 = &reqs[1];
    let prev_id = req2
        .json
        .get("previous_response_id")
        .and_then(Value::as_str);
    if prev_id.is_some() {
        return Err(format!(
            "check 6 (continuation_restored_after_image_rewrite): turn 2 blindly re-attached previous_response_id={prev_id:?} after invalid tool image rewrite"
        ));
    }
    feed_bytes(digest, req2.body.as_bytes());
    stats.codex_checks += 1;
    stats.cold_resumes += 1;
    Ok(())
}

// ---------------------------------------------------------------------------
// Check 7: codex_tail_splice_discontinues
// ---------------------------------------------------------------------------

fn fold_history_len(fold: &CodexFold) -> Result<u32, String> {
    let val = serde_json::to_value(fold).map_err(|err| format!("serialize CodexFold: {err}"))?;
    let len = val
        .get("history")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    u32::try_from(len).map_err(|err| format!("history len u32: {err}"))
}

fn check_tail_splice_discontinues(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-7");
    let clock = Clock::new();
    let state_id = format!("codex-splice-{seed}-{:x}", rng.draw());
    let resp1_id = format!("resp_splice1_{seed}");
    let prompt1 = format!("splice turn1 {:x}", rng.draw());
    let prompt2 = format!("splice turn2 {:x}", rng.draw());
    let env_diff_text = format!(
        "<environment_context>\n  <current_date>2026-12-14</current_date>\n  <seed>{seed}</seed>\n</environment_context>"
    );

    // Part A: Direct CodexFold check via DurableFold::apply with RenderTemplate (store=true),
    // ModelOut, and a pure tail-only CodexDecision::Splice { from: len, to: len, items: [env_diff] }.
    let mut fold = CodexFold::default();
    let mut seq = 1u64;
    let mut next_seq = || {
        let s = seq;
        seq += 1;
        s
    };

    let (_, prefix) = prefix_key_for_sim(Model::Sol62, Vec::new(), "fold system", false, false)
        .map_err(|err| format!("prefix_key_for_sim: {err}"))?;
    let profile = RequestProfile::new(
        format!("sess-fold-{seed}"),
        format!("pck-fold-{seed}"),
        Arc::from(prefix.clone()),
    );
    let mut cfg = ModelConfig::for_sim(Model::Sol62);
    cfg.store_responses = true;
    cfg.responses_history = ResponsesHistory::Incremental;
    let render_tpl = RenderTemplate::resolve(
        &cfg,
        Model::Sol62,
        Thinking::Medium,
        ServiceTier::Standard,
        &profile,
    )
    .map_err(|err| format!("RenderTemplate::resolve: {err}"))?;

    let user_item = ResponseItem::message(
        MessageRole::User,
        [ContentItem::input_text(prompt1.clone())],
    );

    let apply_owned =
        |fold: &mut CodexFold, s: u64, owned: OwnedFact<CodexDecision>| -> Result<(), String> {
            fold.apply(s, owned.seen())
                .map_err(|err| format!("fold.apply seq {s}: {err}"))
        };

    apply_owned(
        &mut fold,
        next_seq(),
        Fact::Decision(nanocode_durability::facts::Decision::Backend(
            CodexDecision::Render(Box::new(render_tpl)),
        )),
    )?;
    apply_owned(
        &mut fold,
        next_seq(),
        harness_fact("t1", CodexDecision::Prefix(prefix))?,
    )?;
    apply_owned(
        &mut fold,
        next_seq(),
        harness_fact("t1", CodexDecision::Items(vec![user_item]))?,
    )?;
    let out_body = json!({
        "id": resp1_id,
        "output": [{
            "type": "message",
            "id": format!("msg_fold_{seed}"),
            "role": "assistant",
            "content": [{ "type": "output_text", "text": "fold-ack" }]
        }]
    });
    apply_owned(
        &mut fold,
        next_seq(),
        Fact::ModelOut(ModelOut {
            turn: "t1".to_owned(),
            response: raw_json(&out_body)?,
            content: None,
            duration_ns: None,
            attempt: None,
            time_to_first_event_ns: None,
            time_to_first_output_ns: None,
            replayed: false,
        }),
    )?;

    let history_len = fold_history_len(&fold)?;
    let env_diff_item =
        ResponseItem::message(MessageRole::User, [ContentItem::input_text(env_diff_text)]);
    apply_owned(
        &mut fold,
        next_seq(),
        harness_fact(
            "t2-midnight",
            CodexDecision::Splice {
                from: history_len,
                to: history_len,
                items: vec![env_diff_item.clone()],
            },
        )?,
    )?;

    let folded_json =
        serde_json::to_value(&fold).map_err(|err| format!("serialize CodexFold: {err}"))?;
    let rendered_sent = folded_json
        .get("render")
        .and_then(|r| r.get("sent"))
        .and_then(Value::as_u64);
    let fold_prev_id = folded_json
        .get("previous_response_id")
        .and_then(Value::as_str);
    if rendered_sent.is_none() || fold_prev_id != Some(resp1_id.as_str()) {
        return Err(format!(
            "check 7 (tail_splice_discontinues): direct CodexFold lost continuation after pure tail splice (sent={rendered_sent:?}, prev={fold_prev_id:?})"
        ));
    }
    feed_bytes(digest, folded_json.to_string().as_bytes());

    // Part B: End-to-end facts-only Codex session with simulated midnight rollover (+24h)
    // and pure tail-only Splice committed to GateLog before Turn 2 cold-resume.
    let wire = SimWire::new(Arc::clone(&clock));
    wire.push_http(HttpPlan::ResponsesText {
        response_id: resp1_id.clone(),
        text: "day1-ack".to_owned(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_splice2_{seed}"),
        text: "day2-ack".to_owned(),
    });

    let wire_run = Arc::clone(&wire);
    let clock_run = Arc::clone(&clock);
    let env_diff_for_session = env_diff_item;
    run_to_completion(seed ^ 0x7007, &clock, async move {
        let env = SimGateEnv::new(&state_id)?;
        let openai1 = base_openai_https(&wire_run, Model::Sol62, true)?;
        let durable1 = env.open_durable(&state_id).await?;
        let (agent1, _events1) = CodexBuilder::new(openai1, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable1)
            .await
            .map_err(|err| format!("durability1: {err}"))?
            .build()
            .map_err(|err| format!("agent1 build: {err}"))?;
        let _ = run_turn(&agent1, &prompt1, "splice-t1").await?;
        drop(agent1);

        clock_run.skip(Duration::from_secs(86_400));

        let facts = env.codex_facts(&state_id)?;
        let current_len = facts
            .read(fold_history_len)
            .await
            .map_err(|err| format!("facts.read: {err}"))??;
        let _ = facts
            .commit(harness_fact(
                "splice-midnight",
                CodexDecision::Splice {
                    from: current_len,
                    to: current_len,
                    items: vec![env_diff_for_session],
                },
            )?)
            .await
            .map_err(|err| format!("commit tail splice: {err}"))?;

        let openai2 = base_openai_https(&wire_run, Model::Sol62, true)?;
        let durable2 = env.reopen_durable(&state_id).await?;
        let (agent2, _events2) = CodexBuilder::new(openai2, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable2)
            .await
            .map_err(|err| format!("durability2: {err}"))?
            .build()
            .map_err(|err| format!("agent2 build: {err}"))?;
        let _ = run_turn(&agent2, &prompt2, "splice-t2").await?;
        Ok(())
    })?;

    let reqs = wire.http_requests();
    if reqs.len() != 2 {
        return Err(format!(
            "check 7: expected 2 HTTP requests, got {}",
            reqs.len()
        ));
    }
    let prev_id = reqs[1]
        .json
        .get("previous_response_id")
        .and_then(Value::as_str);
    if prev_id != Some(resp1_id.as_str()) {
        return Err(format!(
            "check 7 (tail_splice_discontinues): turn 2 lost previous_response_id after tail splice (got {prev_id:?}, expected {resp1_id:?})"
        ));
    }
    feed_bytes(digest, reqs[1].body.as_bytes());
    stats.codex_checks += 1;
    stats.cold_resumes += 1;
    stats.midnight_rollovers += 1;
    stats.cache_hits += 1;
    Ok(())
}

// ---------------------------------------------------------------------------
// Check 8: codex_legacy_restore_splices_live_tools
// ---------------------------------------------------------------------------

struct DummyHandler {
    clock: Option<Arc<Clock>>,
    entered: Option<Arc<AtomicUsize>>,
}

impl nanocode::FunctionHandler for DummyHandler {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        let clock = self.clock.clone();
        let entered = self.entered.clone();
        Box::pin(async move {
            if let Some(entered) = entered {
                entered.fetch_add(1, Ordering::AcqRel);
            }
            if let Some(clock) = clock {
                clock.sleep(Duration::from_secs(60)).await;
            }
            Ok(Value::String("ok".to_owned()))
        })
    }
}

struct LegacyCrashBeforeTool {
    clock: Arc<Clock>,
    park_before_crash: bool,
    entered: Arc<AtomicUsize>,
}

impl BeforeToolCall for LegacyCrashBeforeTool {
    fn before(
        &self,
        _call: ToolCallRequest,
    ) -> ExecutionFuture<'_, Result<ToolCallDecision, String>> {
        let clock = Arc::clone(&self.clock);
        let park = self.park_before_crash;
        let entered = Arc::clone(&self.entered);
        Box::pin(async move {
            entered.fetch_add(1, Ordering::AcqRel);
            if park {
                clock.sleep(Duration::from_secs(60)).await;
            }
            Ok(ToolCallDecision::Deny(
                "sim legacy resume denied".to_owned(),
            ))
        })
    }
}

fn legacy_tools(desc: &str, switching: bool) -> Tools {
    use crate::simpython::SimPythonHost;
    use nanocode_tool_host::ToolExposure;
    let (exposure, host) = if switching {
        (ToolExposure::DirectAndCodeMode, SimPythonHost::new())
    } else {
        (ToolExposure::CodeModeOnly, SimPythonHost::code_only())
    };
    Tools::builder()
        .without_defaults()
        .exposure(exposure)
        .tool(FunctionTool::new(
            "sim_nested_op",
            desc,
            json!({ "type": "object", "properties": { "x": { "type": "string" } } }),
            Arc::new(DummyHandler {
                clock: None,
                entered: None,
            }),
        ))
        .build()
        .expect("code-mode tools build")
        .code_mode_host(host)
}

fn check_web_reopen(seed: u64, stats: &mut PromptCacheStats) -> Result<(), String> {
    use nanocode_backend_codex::client::transport::ResponsesGateway;
    let clock = Clock::new();
    let wire = SimWire::new(Arc::clone(&clock));
    let model = Model::Custom(nanocode::CustomModel::new("sim-custom"));
    let expected = [
        (true, false),
        (true, false),
        (false, false),
        (true, false),
        (true, false),
        (true, false),
    ];
    for index in 0..expected.len() {
        wire.push_http(HttpPlan::ResponsesText {
            response_id: format!("resp_web_{seed}_{index}"),
            text: "ok".into(),
        });
    }
    let target = Arc::clone(&wire);
    run_to_completion(seed, &clock, async move {
        let builder = |gateway| {
            let mut openai = OpenAi::builder(OpenAiAuth::api_key("sk-sim"))
                .model(model)
                .transport(ResponsesTransport::Https)
                .store(false)
                .websocket_warmup(false);
            if gateway {
                openai = openai.responses_gateway(ResponsesGateway::openrouter());
            }
            let client = openai
                .api_base_url(API_BASE)
                .host_transport(ArcSimWire(Arc::clone(&target)))
                .build()
                .map_err(|e| e.to_string())?;
            Ok::<_, String>(
                CodexBuilder::new(client, super::runtime::python_context(Some(true)))
                    .workspace(sim_workspace())
                    .tools(legacy_tools("web fixture", true)),
            )
        };
        let (root, _events) = builder(false)?.build().map_err(|e| e.to_string())?;
        run_turn(&root, "native", "web-native").await?;
        let checkpoint = root.checkpoint().await.map_err(|e| e.to_string())?;
        drop(root);
        let mut old = serde_json::to_value(&checkpoint).map_err(|e| e.to_string())?;
        let saved = &mut old["payload"]["conversation"];
        let python = saved["request_prefix"][0]["tools"]
            .as_array_mut()
            .into_iter()
            .flatten()
            .find(|tool| tool["name"] == "python")
            .ok_or("missing saved Python tool")?;
        let schema = &mut python["parameters"];
        schema["properties"]
            .as_object_mut()
            .and_then(|props| props.remove("description"))
            .ok_or("missing Python description in saved schema")?;
        schema["required"] = json!(["code"]);
        let old_settings = r#"{"exact_instructions":false,"no_subagents":null,"disable_background_tasks_tool":null,"web_fetch_command":null,"web_search_command":null,"load_project_instructions":null,"load_user_settings":null,"python_only":true,"shell_commands":"background"}"#;
        saved["request_prefix_settings"] =
            Value::String(json!([old_settings, "NativeResponsesSearch"]).to_string());
        let (upgraded, _events) = builder(false)?
            .resume(serde_json::from_value(old).map_err(|e| e.to_string())?)
            .and_then(|builder| builder.build())
            .map_err(|e| e.to_string())?;
        run_turn(&upgraded, "upgrade", "web-upgrade").await?;
        drop(upgraded);
        let (gateway, _events) = builder(true)?
            .resume(checkpoint)
            .and_then(|builder| builder.build())
            .map_err(|e| e.to_string())?;
        run_turn(&gateway, "gateway", "web-gateway").await?;
        let checkpoint = gateway.checkpoint().await.map_err(|e| e.to_string())?;
        drop(gateway);
        let gateway_pin = checkpoint.clone();
        let mut legacy = serde_json::to_value(&checkpoint).map_err(|e| e.to_string())?;
        legacy["payload"]["conversation"]["request_prefix_settings"] =
            json!(nanocode_agent_core::pinned_settings(
                &super::runtime::python_context(Some(true)).settings
            ));
        for (name, saved) in [
            ("reopen", checkpoint),
            (
                "legacy",
                serde_json::from_value(legacy).map_err(|e| e.to_string())?,
            ),
        ] {
            let (agent, _events) = builder(false)?
                .resume(saved)
                .and_then(|builder| builder.build())
                .map_err(|e| e.to_string())?;
            run_turn(&agent, name, name).await?;
            if name == "legacy" {
                let (child, _events) = agent
                    .fork(ForkRequest::at(gateway_pin.clone()))
                    .await
                    .map_err(|e| e.to_string())?;
                run_turn(&child, "fork", "web-fork").await?;
            }
        }
        Ok(())
    })?;
    let requests = wire.http_requests();
    if requests.len() != expected.len() {
        return Err(format!(
            "wrong web reopen request count: {}",
            requests.len()
        ));
    }
    for (index, (request, route)) in requests.iter().zip(expected).enumerate() {
        let tools = crate::pythononly::definitions(&request.body)?;
        let actual = (
            tools.iter().any(|tool| tool["type"] == "web_search"),
            tools.iter().any(|tool| {
                tool["description"]
                    .as_str()
                    .is_some_and(|desc| desc.contains("tools.web__run("))
            }),
        );
        if !tools.iter().any(|tool| {
            tool["name"] == "python"
                && tool["parameters"]["required"] == json!(["description", "code"])
                && tool["parameters"]["properties"]["description"]["type"] == "string"
        }) {
            return Err(format!("web reopen {index} sent a stale Python schema"));
        }
        if actual != route || !request.json["previous_response_id"].is_null() {
            return Err(format!(
                "web reopen {index} expected {route:?}, got {actual:?}"
            ));
        }
    }
    stats.codex_checks += 1;
    Ok(())
}

fn check_legacy_restore_splices_live_tools(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    legacy_restore(seed, digest, stats, LegacyChange::Preserve)?;
    legacy_restore(seed, digest, stats, LegacyChange::Repin)?;
    legacy_restore(seed, digest, stats, LegacyChange::FetchRecovery)?;
    Ok(())
}

#[derive(Clone, Copy)]
enum LegacyChange {
    Preserve,
    Repin,
    FetchRecovery,
}

fn legacy_restore(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
    change: LegacyChange,
) -> Result<(), String> {
    let switching = matches!(change, LegacyChange::FetchRecovery);
    let context = move || {
        let mut context = super::runtime::python_context(switching.then_some(true));
        if switching {
            Arc::get_mut(&mut context)
                .expect("fresh context")
                .settings
                .web_search_command = Some(Vec::new());
        }
        context
    };
    let saved_context = context();
    let mut resumed_context = context();
    if matches!(change, LegacyChange::Repin) {
        Arc::get_mut(&mut resumed_context)
            .expect("fresh context")
            .settings
            .python_environment_note = Some("New Python environment".into());
    }
    let saved_model = match change {
        LegacyChange::Preserve | LegacyChange::Repin => Model::Sol62,
        LegacyChange::FetchRecovery => Model::Custom(nanocode::CustomModel::new("sim-custom")),
    };
    let mut rng = Rng::derive(seed, "codex-check-8");
    let clock = Clock::new();
    let sql = SimSql::open(seed ^ 0x8008, &clock);
    let state_id = format!("codex-legacy-{seed}-{:x}", rng.draw());
    let op_id = format!("legacy-op-{seed}");
    let v1_marker = format!("LEGACY_CODEMODE_V1_{seed}_{:x}", rng.draw());
    let v2_marker = format!("LEGACY_CODEMODE_V2_{seed}_{:x}", rng.draw());
    let prompt_text = format!("legacy crash turn {:x}", rng.draw());

    let wire = SimWire::new(Arc::clone(&clock));
    wire.push_http(HttpPlan::ResponsesFunctionCall {
        response_id: format!("resp_leg1_{seed}"),
        call_id: format!("call_leg_{seed}"),
        tool_name: "python".to_owned(),
        arguments: json!({ "description": "Run a nested operation", "code": "tools.sim_nested_op(x=\"1\")\nprint(1)" }).to_string(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_leg2_{seed}"),
        text: "legacy-resumed-ok".to_owned(),
    });

    let entered_epoch1 = Arc::new(AtomicUsize::new(0));
    let crash_horizon_ns = Duration::from_secs(5).as_nanos() as u64;
    let sql_store1 = sql.store();
    let wire1 = Arc::clone(&wire);
    let clock1 = Arc::clone(&clock);
    let state1 = state_id.clone();
    let op1 = op_id.clone();
    let v1_desc = v1_marker.clone();
    let prompt1 = prompt_text.clone();
    let entered1 = Arc::clone(&entered_epoch1);

    let epoch1_res = run_async(
        seed ^ 0x8008_0010,
        &clock,
        Some(crash_horizon_ns),
        async move {
            let store1 =
                SharedStore::new(sql_store1).map_err(|err| format!("sql store1: {err}"))?;
            let openai = base_openai_https(&wire1, saved_model, false)?;
            let durable = DurableSession::open_shared(store1, state1, None)
                .await
                .map_err(|err| format!("legacy open1: {err}"))?;
            let (agent, _events) = CodexBuilder::new(openai, saved_context)
                .workspace(sim_workspace())
                .tools(legacy_tools(&v1_desc, switching))
                .before_tool_call(Arc::new(LegacyCrashBeforeTool {
                    clock: clock1,
                    park_before_crash: true,
                    entered: entered1,
                }))
                .durability(durable)
                .await
                .map_err(|err| format!("legacy durability1: {err}"))?
                .build()
                .map_err(|err| format!("legacy agent1 build: {err}"))?;
            let _ = run_turn(&agent, &prompt1, &op1).await?;
            Ok(())
        },
    )
    .map_err(|e| {
        format!(
            "check 8 epoch1: {e} (reqs={}, entered={}, req0_tools={:?})",
            wire.http_requests().len(),
            entered_epoch1.load(Ordering::Acquire),
            wire.http_requests()
                .first()
                .map(|r| r.body.contains("python"))
        )
    })?;

    if epoch1_res.is_some() {
        return Err(
            "check 8: epoch 1 unexpectedly finished instead of crashing mid-turn".to_owned(),
        );
    }
    if entered_epoch1.load(Ordering::Acquire) == 0 {
        return Err("check 8: epoch 1 crashed before entering before_tool_call".to_owned());
    }

    let wire2 = Arc::clone(&wire);
    let clock2 = Arc::clone(&clock);
    let entered2 = Arc::new(AtomicUsize::new(0));
    let v2_desc = v2_marker.clone();
    let resume = async move {
        let store2 = SharedStore::new(sql.store()).map_err(|err| format!("sql store2: {err}"))?;
        let openai = base_openai_https(&wire2, Model::Sol62, false)?;
        let durable = DurableSession::open_shared(store2, state_id, None)
            .await
            .map_err(|err| format!("legacy open2: {err}"))?;
        let (agent, _events) = CodexBuilder::new(openai, resumed_context)
            .workspace(sim_workspace())
            .tools(legacy_tools(&v2_desc, switching))
            .before_tool_call(Arc::new(LegacyCrashBeforeTool {
                clock: Arc::clone(&clock2),
                park_before_crash: false,
                entered: entered2,
            }))
            .durability(durable)
            .await
            .map_err(|err| format!("legacy durability2: {err}"))?
            .build()
            .map_err(|err| format!("legacy agent2 build: {err}"))?;
        let _ = run_turn(&agent, &prompt_text, &op_id).await?;
        if matches!(change, LegacyChange::FetchRecovery) {
            let checkpoint = agent.checkpoint().await.map_err(|e| e.to_string())?;
            drop(agent);
            let snapshot = serde_json::to_value(&checkpoint).map_err(|e| e.to_string())?;
            if !snapshot["payload"]["conversation"]["request_prefix"]
                .to_string()
                .contains("tools.web__run(")
            {
                return Err(
                    "configured Sol62 checkpoint lost native fetch after Custom recovery".into(),
                );
            }
            wire2.push_http(HttpPlan::ResponsesText {
                response_id: format!("resp_gateway_{seed}"),
                text: "gateway-ok".into(),
            });
            let gateway = OpenAi::builder(OpenAiAuth::api_key("sk-sim"))
                .model(Model::Sol62)
                .responses_gateway(
                    nanocode_backend_codex::client::transport::ResponsesGateway::openrouter(),
                )
                .api_base_url(API_BASE)
                .host_transport(ArcSimWire(Arc::clone(&wire2)))
                .build()
                .map_err(|e| e.to_string())?;
            let (agent, _events) = CodexBuilder::new(gateway, context())
                .workspace(sim_workspace())
                .tools(legacy_tools(&v2_desc, true))
                .resume(checkpoint)
                .and_then(|builder| builder.build())
                .map_err(|e| e.to_string())?;
            run_turn(&agent, "gateway", "after-recovery").await?;
        }
        Ok(())
    };
    run_to_completion(seed ^ 0x8008_0020, &clock, resume)
        .map_err(|e| format!("check 8 epoch2: {e}"))?;

    let reqs = wire.http_requests();
    if reqs.len() < 2 {
        return Err(format!(
            "check 8: expected >= 2 HTTP requests across crash+resume, got {}",
            reqs.len()
        ));
    }
    let req1 = &reqs[0];
    let req2 = &reqs[reqs.len() - 1];
    if !req1.body.contains(&v1_marker) {
        return Err(
            "check 8: epoch 1 wire request did not contain V1 code-mode tool description"
                .to_owned(),
        );
    }
    if matches!(change, LegacyChange::FetchRecovery) {
        if reqs.len() != 3
            || crate::pythononly::definitions(&req2.body)?
                .iter()
                .any(|tool| {
                    tool["type"] == "web_search"
                        || tool["description"]
                            .as_str()
                            .is_some_and(|desc| desc.contains("tools.web__run("))
                })
            || !req2.json["previous_response_id"].is_null()
        {
            return Err(
                "gateway inherited native web tools or continuation after Custom -> Sol62 recovery"
                    .into(),
            );
        }
    } else if matches!(change, LegacyChange::Repin) {
        if !req2.body.contains(&v2_marker) || req2.body.contains(&v1_marker) {
            return Err("interrupted Codex turn kept a stale Python prefix".into());
        }
    } else if !req2.body.contains(&v1_marker) || req2.body.contains(&v2_marker) {
        return Err(format!(
            "check 8 (legacy_restore_splices_live_tools): resumed request spliced V2 live tools instead of preserving V1 AdditionalTools (has_v1={}, has_v2={})",
            req2.body.contains(&v1_marker),
            req2.body.contains(&v2_marker)
        ));
    }
    feed_bytes(digest, req1.body.as_bytes());
    feed_bytes(digest, req2.body.as_bytes());
    stats.codex_checks += 1;
    stats.cold_resumes += 1;
    stats.cache_hits += u64::from(matches!(change, LegacyChange::Preserve));
    Ok(())
}

// ---------------------------------------------------------------------------
// Check 9: codex_chat_compaction_rewrites_system
// ---------------------------------------------------------------------------

fn check_chat_compaction_rewrites_system(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-9");
    let clock = Clock::new();
    let wire = SimWire::new(Arc::clone(&clock));
    let instructions = format!("Chat transport system prompt seed={seed} {:x}", rng.draw());
    let prompt_text = format!("Chat turn payload {:x}", rng.draw());
    let tool = ToolDefinition::Function {
        name: "chat_lookup".into(),
        description: "Lookup data in chat transport".into(),
        strict: true,
        defer_loading: Some(false),
        asynchronous: false,
        parameters: build_tool_schema(&mut rng, false),
        output_schema: None,
    };

    wire.push_http(HttpPlan::ChatText {
        id: format!("chat_t1_{seed}"),
        text: "chat-turn-answer".to_owned(),
    });
    wire.push_http(HttpPlan::ChatCompaction {
        id: format!("chat_cmp_{seed}"),
        summary: "Concise continuation summary.".to_owned(),
    });

    let wire_run = Arc::clone(&wire);
    run_to_completion(seed ^ 0x9009, &clock, async move {
        let openai = OpenAi::builder(OpenAiAuth::api_key("sk-or-sim"))
            .model(Model::Astra62)
            .chat_gateway(ChatGateway::openrouter())
            .host_transport(ArcSimWire(Arc::clone(&wire_run)))
            .build()
            .map_err(|err| format!("chat openai build: {err}"))?;
        let mut session = openai
            .instructions(instructions)
            .prompt_cache_key(format!("chat-cmp-key-{seed}"))
            .tool_definitions(vec![tool])
            .build()
            .map_err(|err| format!("chat session build: {err}"))?;
        let _ = session
            .turn()
            .create(prompt_text)
            .await
            .map_err(|err| format!("chat turn1: {err}"))?;
        let _ = session
            .turn()
            .compact()
            .await
            .map_err(|err| format!("chat compact: {err}"))?;
        Ok(())
    })?;

    let reqs = wire.http_requests();
    if reqs.len() != 2 {
        return Err(format!(
            "check 9: expected 2 chat HTTP requests (turn + compact), got {}",
            reqs.len()
        ));
    }
    let normal = &reqs[0].json;
    let compact = &reqs[1].json;

    let normal_sys = normal
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|m| m.first())
        .ok_or("check 9: normal chat request missing messages[0]")?;
    let compact_msgs = compact
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("check 9: compact chat request missing messages")?;
    let compact_sys = compact_msgs
        .first()
        .ok_or("check 9: compact chat request missing messages[0]")?;

    let normal_sys_bytes = serde_json::to_vec(normal_sys).map_err(|e| e.to_string())?;
    let compact_sys_bytes = serde_json::to_vec(compact_sys).map_err(|e| e.to_string())?;
    if normal_sys_bytes != compact_sys_bytes {
        return Err(
            "check 9 (chat_compaction_rewrites_system): compaction messages[0] diverged from normal turn system prompt"
                .to_owned(),
        );
    }

    let normal_tools_bytes =
        serde_json::to_vec(normal.get("tools").ok_or("check 9: normal missing tools")?)
            .map_err(|e| e.to_string())?;
    let compact_tools_bytes = serde_json::to_vec(
        compact
            .get("tools")
            .ok_or("check 9 (chat_compaction_rewrites_system): compaction dropped tools")?,
    )
    .map_err(|e| e.to_string())?;
    if normal_tools_bytes != compact_tools_bytes {
        return Err(
            "check 9 (chat_compaction_rewrites_system): compaction tools diverged from normal turn tools"
                .to_owned(),
        );
    }

    if compact.get("tool_choice").and_then(Value::as_str) != Some("none") {
        return Err(format!(
            "check 9 (chat_compaction_rewrites_system): expected compaction tool_choice=none, got {:?}",
            compact.get("tool_choice")
        ));
    }
    let last_msg = compact_msgs
        .last()
        .ok_or("check 9: empty compact messages")?;
    if last_msg.get("role").and_then(Value::as_str) != Some("user") {
        return Err(format!(
            "check 9: expected compaction trailing message role=user, got {:?}",
            last_msg.get("role")
        ));
    }

    feed_bytes(digest, &compact_sys_bytes);
    feed_bytes(digest, &compact_tools_bytes);
    feed_bytes(digest, reqs[1].body.as_bytes());
    stats.codex_checks += 1;
    stats.compactions += 1;
    stats.cache_hits += 1;
    Ok(())
}

// ---------------------------------------------------------------------------
// Check 10: codex_chat_drops_prompt_cache_key
// ---------------------------------------------------------------------------

fn check_chat_drops_prompt_cache_key(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-10");
    let clock = Clock::new();
    let wire = SimWire::new(Arc::clone(&clock));
    let expected_key = format!("or-pck-{seed}-{:x}", rng.draw());
    let prompt_text = format!("openrouter chat key check {:x}", rng.draw());

    wire.push_http(HttpPlan::ChatText {
        id: format!("or_chat_{seed}"),
        text: "or-ok".to_owned(),
    });

    let wire_run = Arc::clone(&wire);
    let key_run = expected_key.clone();
    run_to_completion(seed ^ 0xA00A, &clock, async move {
        let openai = OpenAi::builder(OpenAiAuth::api_key("sk-or-sim"))
            .model(Model::Glm53)
            .chat_gateway(ChatGateway::openrouter())
            .host_transport(ArcSimWire(Arc::clone(&wire_run)))
            .build()
            .map_err(|err| format!("openrouter openai build: {err}"))?;
        let mut session = openai
            .instructions("OpenRouter prompt cache key test")
            .prompt_cache_key(key_run)
            .build()
            .map_err(|err| format!("openrouter session build: {err}"))?;
        let _ = session
            .turn()
            .create(prompt_text)
            .await
            .map_err(|err| format!("openrouter turn: {err}"))?;
        Ok(())
    })?;

    let reqs = wire.http_requests();
    if reqs.len() != 1 {
        return Err(format!(
            "check 10: expected 1 OpenRouter chat request, got {}",
            reqs.len()
        ));
    }
    let got_key = reqs[0].json.get("prompt_cache_key").and_then(Value::as_str);
    if got_key != Some(expected_key.as_str()) {
        return Err(format!(
            "check 10 (chat_drops_prompt_cache_key): OpenRouter Chat body missing prompt_cache_key (expected {expected_key:?}, got {got_key:?})"
        ));
    }
    feed_bytes(digest, reqs[0].body.as_bytes());
    stats.codex_checks += 1;
    stats.cache_hits += 1;
    Ok(())
}

// ---------------------------------------------------------------------------
// Check 11: codex_anthropic_single_message_breakpoint
// ---------------------------------------------------------------------------

fn count_message_cache_breakpoints(messages: &[Value]) -> usize {
    let mut count = 0usize;
    for msg in messages {
        if let Some(content) = msg.get("content").and_then(Value::as_array) {
            for block in content {
                if block.get("cache_control").is_some() {
                    count += 1;
                }
            }
        }
    }
    count
}

fn check_anthropic_single_message_breakpoint(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-11");
    let body = json!({
        "model": "claude-opus-5-5",
        "instructions": format!("Anthropic cross-provider system prompt seed={seed}"),
        "max_output_tokens": 1024,
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": format!("turn 1 user {:x}", rng.draw()) }]
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": format!("turn 1 assistant {:x}", rng.draw()) }]
            },
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": format!("turn 2 user {:x}", rng.draw()) }]
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": format!("turn 2 assistant {:x}", rng.draw()) }]
            },
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": format!("turn 3 user {:x}", rng.draw()) }]
            }
        ]
    });

    let (translated_str, _custom, _names) =
        codex_anthropic::translate_request(&body.to_string(), false)
            .map_err(|err| format!("anthropic translate_request: {err}"))?;
    let translated: Value = serde_json::from_str(&translated_str)
        .map_err(|err| format!("parse translated Anthropic request: {err}"))?;
    let messages = translated
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("check 11: translated Anthropic request missing messages array")?;
    let breakpoints = count_message_cache_breakpoints(messages);
    if breakpoints < 2 {
        return Err(format!(
            "check 11 (anthropic_single_message_breakpoint): expected >= 2 cache_control breakpoints in messages, got {breakpoints}"
        ));
    }

    feed_bytes(digest, translated_str.as_bytes());
    stats.codex_checks += 1;
    stats.cache_hits += 1;
    Ok(())
}

// ---------------------------------------------------------------------------
// Check 12: codex_child_inherits_parent_session_cache_key
// ---------------------------------------------------------------------------

fn check_child_inherits_parent_session_cache_key(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-12");
    let clock = Clock::new();
    let wire = SimWire::new(Arc::clone(&clock));
    let root_prompt = format!("root turn {:x}", rng.draw());
    let clean_prompt = format!("clean child turn {:x}", rng.draw());
    let fork_prompt = format!("fork child turn {:x}", rng.draw());

    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_root_{seed}"),
        text: "root-ok".to_owned(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_clean_{seed}"),
        text: "clean-ok".to_owned(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_fork_{seed}"),
        text: "fork-ok".to_owned(),
    });

    let wire_run = Arc::clone(&wire);
    run_to_completion(seed ^ 0xC00C, &clock, async move {
        let openai = base_openai_https(&wire_run, Model::Sol62, true)?;
        let (root, _events) = CodexBuilder::new(openai, crate::context())
            .per_session_prompt_cache_key()
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .build()
            .map_err(|err| format!("root build: {err}"))?;
        let _ = run_turn(&root, &root_prompt, "root-t1").await?;

        let (clean_child, _clean_events) = root
            .spawn()
            .await
            .map_err(|err| format!("clean child spawn: {err}"))?;
        let _ = run_turn(&clean_child, &clean_prompt, "clean-t1").await?;

        let (fork_child, _fork_events) = root
            .fork(ForkRequest::latest())
            .await
            .map_err(|err| format!("fork child: {err}"))?;
        let _ = run_turn(&fork_child, &fork_prompt, "fork-t1").await?;
        Ok(())
    })?;

    let reqs = wire.http_requests();
    if reqs.len() != 3 {
        return Err(format!(
            "check 12: expected 3 HTTP requests (root, clean child, fork), got {}",
            reqs.len()
        ));
    }
    let key_of = |req: &RecordedHttpRequest, label: &str| -> Result<String, String> {
        req.json
            .get("prompt_cache_key")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| format!("check 12: {label} request missing prompt_cache_key"))
    };
    let root_key = key_of(&reqs[0], "root")?;
    let clean_key = key_of(&reqs[1], "clean_child")?;
    let fork_key = key_of(&reqs[2], "fork")?;

    if clean_key == root_key {
        return Err(format!(
            "check 12 (child_inherits_parent_session_cache_key): clean subagent inherited parent prompt_cache_key {root_key:?}"
        ));
    }
    if fork_key != root_key {
        return Err(format!(
            "check 12: fork did not share parent prompt_cache_key (fork={fork_key:?} != root={root_key:?})"
        ));
    }
    feed_bytes(digest, root_key.as_bytes());
    feed_bytes(digest, clean_key.as_bytes());
    feed_bytes(digest, fork_key.as_bytes());
    stats.codex_checks += 1;
    stats.cache_hits += 1;
    Ok(())
}

// ---------------------------------------------------------------------------
// Check 13: codex_stored_ws_renewal_drops_continuation
// ---------------------------------------------------------------------------

fn check_stored_ws_renewal_drops_continuation(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-13");
    let prev_id = format!("resp_ws_prev_{seed}_{:x}", rng.draw());
    let prompt_text = format!("after ws fallback {:x}", rng.draw());
    let clock = Clock::new();

    let prev_id_run = prev_id.clone();
    let (full_when_stored, full_when_unstored, kept_prev_id) =
        run_to_completion(seed ^ 0xD00D, &clock, async move {
            let (sink, _raw) = nanocode_backend_codex::client::events::EventSink::channel(format!(
                "ws-sim-{seed}"
            ));
            let prefix: Arc<[ResponseItem]> = Arc::from([ResponseItem::message(
                MessageRole::Developer,
                [ContentItem::input_text("WS renewal test instructions")],
            )]);
            let profile = nanocode_backend_codex::client::responses::RequestProfile::new(
                format!("ws-sim-{seed}"),
                format!("ws-pck-{seed}"),
                prefix,
            );
            let factory = nanocode_backend_codex::client::__private::ResponsesAttemptFactory::new(
                profile,
                sink,
                Arc::new(nanocode_backend_codex::client::TransportStats::default()),
            );
            let mut state =
                nanocode_backend_codex::client::__private::ManagedSessionState::new(vec![
                    ResponseItem::message(MessageRole::User, [ContentItem::input_text("turn 1")]),
                    ResponseItem::message(
                        MessageRole::Assistant,
                        [ContentItem::output_text("ok 1")],
                    ),
                ]);
            let _ = state.resume_continuation(&prev_id_run, 2);
            state.append([ResponseItem::message(
                MessageRole::User,
                [ContentItem::input_text(prompt_text)],
            )]);
            let request_history = state.generation_request();

            let mut stored_attempt = factory.generation(
                2,
                &request_history,
                Model::Sol62,
                nanocode_backend_codex::Thinking::default(),
                ServiceTier::Standard,
            );
            check_recovery_hints(&stored_attempt).await?;
            let full_when_stored = stored_attempt.prepare_transport_fallback_for_sim(true);
            let kept_prev_id = stored_attempt.previous_response_id().map(str::to_owned);

            let mut unstored_attempt = factory.generation(
                2,
                &request_history,
                Model::Sol62,
                nanocode_backend_codex::Thinking::default(),
                ServiceTier::Standard,
            );
            let full_when_unstored = unstored_attempt.prepare_transport_fallback_for_sim(false);

            Ok((full_when_stored, full_when_unstored, kept_prev_id))
        })?;

    if full_when_stored {
        return Err(
            "check 13 (stored_ws_renewal_drops_continuation): store_responses=true fallback forced full replay and dropped previous_response_id"
                .to_owned(),
        );
    }
    if !full_when_unstored {
        return Err("check 13: store_responses=false fallback must force full replay".to_owned());
    }
    if kept_prev_id.as_deref() != Some(prev_id.as_str()) {
        return Err(format!(
            "check 13: expected preserved previous_response_id={prev_id:?}, got {kept_prev_id:?}"
        ));
    }

    *digest = fnv(*digest, b"codex:check13:ok:");
    *digest = fnv(*digest, prev_id.as_bytes());
    stats.codex_checks += 1;
    stats.cache_hits += 1;
    Ok(())
}

async fn check_recovery_hints(
    generation: &nanocode_backend_codex::client::ResponsesAttempt,
) -> Result<(), String> {
    use nanocode_backend_codex::client::{
        ResponsesError, ResponsesRetryPolicy, sim, tower::Policy as _,
    };

    let delay = nanocode_http::layer::retry::PATIENCE + Duration::from_secs(1);
    let mut failures = Vec::new();
    for code in [
        "previous_response_not_found",
        "websocket_connection_limit_reached",
    ] {
        let expired = code == "websocket_connection_limit_reached";
        for (headers, expected) in [
            (json!({}), Some(Duration::ZERO)),
            (json!({"x-should-retry": "false"}), None),
            (
                json!({"Retry-After": delay.as_secs().to_string()}),
                Some(delay),
            ),
        ] {
            let event = json!({"type": "error", "headers": headers, "error": {"code": code}});
            let error = || ResponsesError::api_event(event.to_string());
            let renew = sim::renews_on_first_event(error());
            if renew != (expired && expected == Some(Duration::ZERO)) {
                failures.push(format!("{event}: immediate renewal={renew}"));
            }
            if renew {
                continue;
            }
            let mut request = generation.clone();
            let mut result = Err(error().into());
            let mut policy = ResponsesRetryPolicy::default();
            let start = nanocode_platform::now();
            let retry = policy.retry(&mut request, &mut result);
            if let Some(expected) = expected {
                let Some(wait) = retry else {
                    failures.push(format!("{event}: recovery refused"));
                    continue;
                };
                wait.await;
                let waited = nanocode_platform::now().duration_since(start);
                if waited != expected || !request.is_full_replay() {
                    failures.push(format!(
                        "{event}: expected full replay after {expected:?}, waited {waited:?}"
                    ));
                }
            } else if retry.is_some() || request.is_full_replay() || !error().rejected() {
                failures.push(format!("{event}: refusal did not stop recovery"));
            }
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

fn check_prompt_cache_ttl_dropped(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-ttl");
    let clock = Clock::new();
    let default_id = format!("codex-ttl-default-{seed}-{:x}", rng.draw());
    let ttl_id = format!("codex-ttl-12h-{seed}-{:x}", rng.draw());
    let prompt_def = format!("ttl default payload {:x}", rng.draw());
    let prompt1 = format!("ttl turn1 payload {:x}", rng.draw());
    let prompt2 = format!("ttl turn2 payload {:x}", rng.draw());
    let wire = SimWire::new(Arc::clone(&clock));
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_ttldef_{seed}"),
        text: "ack-def".to_owned(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_ttl1_{seed}"),
        text: "ack-ttl-1".to_owned(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_ttl2_{seed}"),
        text: "ack-ttl-2".to_owned(),
    });

    let wire_run = Arc::clone(&wire);
    run_to_completion(seed ^ 0x1014, &clock, async move {
        let def_env = SimGateEnv::new(&default_id)?;
        let openai_def = base_openai_https(&wire_run, Model::Astra62, false)?;
        let durable_def = def_env.open_durable(&default_id).await?;
        let (agent_def, _events_def) = CodexBuilder::new(openai_def, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable_def)
            .await
            .map_err(|err| format!("durability def: {err}"))?
            .build()
            .map_err(|err| format!("agent def build: {err}"))?;
        let _ = run_turn(&agent_def, &prompt_def, "ttl-def").await?;
        drop(agent_def);

        let env = SimGateEnv::new(&ttl_id)?;
        let openai1 = OpenAi::builder(OpenAiAuth::api_key("sk-sim"))
            .api_base_url(API_BASE)
            .transport(ResponsesTransport::Https)
            .model(Model::Astra62)
            .store(false)
            .websocket_warmup(false)
            .prompt_cache_ttl(PromptCacheTtl::TwelveHours)
            .host_transport(ArcSimWire(Arc::clone(&wire_run)))
            .build()
            .map_err(|err| format!("openai ttl1 build: {err}"))?;
        let durable1 = env.open_durable(&ttl_id).await?;
        let (agent1, _events1) = CodexBuilder::new(openai1, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable1)
            .await
            .map_err(|err| format!("durability ttl1: {err}"))?
            .build()
            .map_err(|err| format!("agent ttl1 build: {err}"))?;
        let _ = run_turn(&agent1, &prompt1, "ttl-t1").await?;
        drop(agent1);

        let openai2 = base_openai_https(&wire_run, Model::Astra62, false)?;
        let durable2 = env.reopen_durable(&ttl_id).await?;
        let (agent2, _events2) = CodexBuilder::new(openai2, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(durable2)
            .await
            .map_err(|err| format!("durability ttl2: {err}"))?
            .build()
            .map_err(|err| format!("agent ttl2 build: {err}"))?;
        let _ = run_turn(&agent2, &prompt2, "ttl-t2").await?;
        Ok(())
    })?;

    let reqs = wire.http_requests();
    if reqs.len() != 3 {
        return Err(format!(
            "codex_prompt_cache_ttl_dropped: expected 3 requests, got {}",
            reqs.len()
        ));
    }
    let def_body: Value = serde_json::from_str(&reqs[0].body).map_err(|e| e.to_string())?;
    if def_body.get("prompt_cache_options").is_some()
        || def_body.get("prompt_cache_retention").is_some()
    {
        return Err(format!(
            "codex_prompt_cache_ttl_dropped: default Codex config must omit prompt_cache_options and prompt_cache_retention: {def_body}"
        ));
    }
    for (idx, req) in reqs[1..].iter().enumerate() {
        let body: Value = serde_json::from_str(&req.body).map_err(|e| e.to_string())?;
        if body
            .pointer("/prompt_cache_options/ttl")
            .and_then(Value::as_str)
            != Some("12h")
        {
            return Err(format!(
                "codex_prompt_cache_ttl_dropped: turn {} missing prompt_cache_options.ttl=12h: {:?}",
                idx + 1,
                body.get("prompt_cache_options")
            ));
        }
    }

    feed_bytes(digest, b"codex:ttl:ok:");
    stats.codex_checks += 1;
    stats.cold_resumes += 1;
    stats.cache_hits += 1;
    Ok(())
}

struct PdfTool {
    name: &'static str,
    file_data: String,
}

impl Tool for PdfTool {
    fn definition(&self) -> nanocode_tool_runtime::ToolDefinition {
        nanocode_tool_runtime::ToolDefinition::function(
            self.name,
            "Return a PDF document",
            json!({ "type": "object", "properties": {} }),
        )
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        _input: ToolInput,
        _context: ToolContext<'life1>,
    ) -> Pin<Box<dyn Future<Output = ToolResult> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        let file_data = self.file_data.clone();
        Box::pin(async move {
            let mut output = ToolOutput::text("");
            output.output = ToolOutputBody::Content(vec![
                ToolOutputContent::InputText {
                    text: "fetched".to_owned(),
                },
                ToolOutputContent::InputFile {
                    file_data,
                    filename: Some("tool.pdf".to_owned()),
                    detail: None,
                },
            ]);
            Ok(output)
        })
    }
}

fn has_input_file(parts: Option<&Value>, file_data: &str, filename: &str) -> bool {
    parts.and_then(Value::as_array).is_some_and(|parts| {
        parts.iter().any(|part| {
            part.get("type").and_then(Value::as_str) == Some("input_file")
                && part.get("file_data").and_then(Value::as_str) == Some(file_data)
                && part.get("filename").and_then(Value::as_str) == Some(filename)
        })
    })
}

fn has_text(parts: Option<&Value>, text: &str) -> bool {
    parts.and_then(Value::as_array).is_some_and(|parts| {
        parts
            .iter()
            .any(|part| part.get("text").and_then(Value::as_str) == Some(text))
    })
}

fn input_items(request: &RecordedHttpRequest) -> &[Value] {
    request
        .json
        .get("input")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn check_pdf_input_file(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-pdf");
    let clock = Clock::new();
    let state_id = format!("codex-pdf-{seed}-{:x}", rng.draw());
    let prompt_pdf = sim_pdf(1, 0, &mut rng);
    let tool_pdf = sim_pdf(2, 0, &mut rng);
    let call_id = format!("call_pdf_{seed}");

    let wire = SimWire::new(Arc::clone(&clock));
    wire.push_http(HttpPlan::ResponsesFunctionCall {
        response_id: format!("resp_pdf1_{seed}"),
        call_id: call_id.clone(),
        tool_name: "fetch_pdf".to_owned(),
        arguments: "{}".to_owned(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_pdf2_{seed}"),
        text: "pdf-done".to_owned(),
    });

    let wire_run = Arc::clone(&wire);
    let prompt = Prompt::content([
        UserInput::Text {
            text: "read both documents".to_owned(),
        },
        UserInput::File {
            file_data: prompt_pdf.clone(),
            filename: Some("prompt.pdf".to_owned()),
        },
    ]);
    let tool_data = tool_pdf.clone();
    run_to_completion(seed ^ 0xbdf1, &clock, async move {
        let env = SimGateEnv::new(&state_id)?;
        let openai = base_openai_https(
            &wire_run,
            if nanocode_backend_codex::sim::input_files_released() {
                Model::Astra63
            } else {
                Model::Sol62
            },
            true,
        )?;
        let durable = env.open_durable(&state_id).await?;
        let tools = Tools::builder()
            .without_defaults()
            .exposure(nanocode_tool_host::ToolExposure::DirectOnly)
            .tool(PdfTool {
                name: "fetch_pdf",
                file_data: tool_data,
            })
            .build()
            .map_err(|err| format!("pdf tools build: {err}"))?;
        let (agent, _events) = CodexBuilder::new(openai, crate::context())
            .workspace(sim_workspace())
            .tools(tools)
            .durability(durable)
            .await
            .map_err(|err| format!("pdf durability: {err}"))?
            .build()
            .map_err(|err| format!("pdf agent build: {err}"))?;
        let turn = agent
            .prompt(PromptRequest::new(prompt).request_id("pdf-t1"))
            .await
            .map_err(|err| format!("prompt pdf-t1: {err}"))?;
        turn.result()
            .await
            .map_err(|err| format!("turn pdf-t1 result: {err}"))?;
        Ok(())
    })?;

    let reqs = wire.http_requests();
    let [first, second] = reqs.as_slice() else {
        return Err(format!(
            "check pdf: expected 2 HTTP requests, got {}",
            reqs.len()
        ));
    };
    if !nanocode_backend_codex::sim::input_files_released() {
        let ungated = [first, second]
            .iter()
            .any(|request| request.body.contains("\"input_file\""));
        let prompt_notice = input_items(first).iter().any(|item| {
            item.get("role").and_then(Value::as_str) == Some("user")
                && has_text(
                    item.get("content"),
                    "[document omitted: model or gateway does not support inline file input]",
                )
        });
        let output_notice = input_items(second).iter().any(|item| {
            item.get("type").and_then(Value::as_str) == Some("function_call_output")
                && has_text(
                    item.get("output"),
                    "[document omitted: model or gateway does not support inline file input]",
                )
        });
        if ungated || !prompt_notice || !output_notice {
            return Err(format!(
                "check pdf (codex_input_file_ungated): unsupported models must receive file notices: {} {}",
                first.body, second.body
            ));
        }
        feed_bytes(digest, first.body.as_bytes());
        feed_bytes(digest, second.body.as_bytes());
        stats.codex_checks += 1;
        return Ok(());
    }
    let prompt_sent = input_items(first).iter().any(|item| {
        item.get("role").and_then(Value::as_str) == Some("user")
            && has_input_file(item.get("content"), &prompt_pdf, "prompt.pdf")
    });
    if !prompt_sent {
        return Err(format!(
            "check pdf (tool_host_prompt_file_omitted): prompt PDF missing as input_file: {}",
            first.body
        ));
    }
    let output_sent = input_items(second).iter().any(|item| {
        item.get("type").and_then(Value::as_str) == Some("function_call_output")
            && item.get("call_id").and_then(Value::as_str) == Some(call_id.as_str())
            && has_input_file(item.get("output"), &tool_pdf, "tool.pdf")
    });
    if !output_sent {
        return Err(format!(
            "check pdf (codex_tool_file_omitted): tool PDF missing from function_call_output: {}",
            second.body
        ));
    }
    feed_bytes(digest, first.body.as_bytes());
    feed_bytes(digest, second.body.as_bytes());
    stats.codex_checks += 1;
    Ok(())
}

fn noise_image(rng: &mut Rng, width: u32, height: u32) -> Result<UserInput, String> {
    let bytes = (width * height * 3) as usize;
    let pixels = std::iter::repeat_with(|| rng.draw().to_le_bytes())
        .flatten()
        .take(bytes)
        .collect();
    let image =
        Image::new(width, height, Pixels::Rgb8(pixels)).ok_or("noise image has no pixels")?;
    Ok(UserInput::Image {
        image_url: format!(
            "data:image/png;base64,{}",
            STANDARD.encode(encode_png(&image))
        ),
        detail: None,
    })
}

fn sent_images(request: &RecordedHttpRequest) -> Vec<&str> {
    input_items(request)
        .iter()
        .filter_map(|item| item["content"].as_array())
        .flatten()
        .filter_map(|part| match part["type"].as_str() {
            Some("input_image") => part["image_url"].as_str(),
            _ => part["text"]
                .as_str()
                .filter(|text| text.starts_with("[image omitted")),
        })
        .collect()
}

fn check_stored_image_eviction(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    const GATEWAY_IMAGE_BYTES: usize = 2_641_785;
    let mut rng = Rng::derive(seed, "codex-check-stored-images");
    let mut turns = Vec::new();
    for small in [4, 5] {
        let mut images = vec![noise_image(&mut rng, 800, 800)?];
        for _ in 0..small {
            images.push(noise_image(&mut rng, 300, 270)?);
        }
        turns.push(images);
    }

    let mut requests = Vec::new();
    for stored in [false, true] {
        let clock = Clock::new();
        let wire = SimWire::new(Arc::clone(&clock));
        for turn in 0..turns.len() {
            wire.push_http(HttpPlan::ResponsesText {
                response_id: format!("resp_stored_images_{turn}_{seed}"),
                text: "seen".to_owned(),
            });
        }
        let wire_run = Arc::clone(&wire);
        let turns = turns.clone();
        run_to_completion(seed ^ 0xb10b, &clock, async move {
            let blobs = Arc::new(MemoryBlobStore::new());
            let images = match stored {
                true => ImageHistory::default().with_blob_store(Arc::clone(&blobs) as _),
                false => ImageHistory::default(),
            };
            let (agent, _events) = CodexBuilder::new(
                base_openai_https(
                    &wire_run,
                    Model::Custom(nanocode::CustomModel::new("sim-custom")),
                    false,
                )?,
                crate::context(),
            )
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .images(images)
            .build()
            .map_err(|err| format!("stored images agent build: {err}"))?;
            let sent = turns.iter().map(Vec::len).sum::<usize>();
            for (index, images) in turns.into_iter().enumerate() {
                agent
                    .prompt(
                        PromptRequest::new(Prompt::content(images))
                            .request_id(format!("stored-images-{index}")),
                    )
                    .await
                    .map_err(|err| format!("stored images prompt: {err}"))?
                    .result()
                    .await
                    .map_err(|err| format!("stored images turn: {err}"))?;
            }
            if stored && blobs.len() != sent {
                return Err(format!(
                    "stored images: {} of {sent} images reached the blob store",
                    blobs.len()
                ));
            }
            Ok(())
        })?;
        requests.push(wire.http_requests());
    }

    let [inline, stored] = requests.as_slice() else {
        return Err("stored images: expected an inline and a stored run".to_owned());
    };
    let last = stored.last().ok_or("stored images: no request was sent")?;
    let last = sent_images(last);
    let bytes: usize = last
        .iter()
        .filter(|image| image.starts_with("data:"))
        .map(|image| image.len())
        .sum();
    let omitted = last
        .iter()
        .filter(|image| image.contains("limit of 2.5 MiB of image data"))
        .count();
    if bytes > GATEWAY_IMAGE_BYTES || omitted == 0 {
        return Err(format!(
            "codex_stored_image_size_uses_url_len: a gateway request carried {bytes} bytes of stored images and omitted {omitted}"
        ));
    }
    for (inline, stored) in inline.iter().zip(stored) {
        let same = sent_images(inline)
            .into_iter()
            .zip(sent_images(stored))
            .all(|(inline, stored)| {
                inline == stored
                    || inline.starts_with("[image omitted") && stored.starts_with("[image omitted")
            });
        if !same || sent_images(inline).len() != sent_images(stored).len() {
            return Err(
                "codex_stored_image_size_uses_url_len: stored images were not sent as the same images inline are"
                    .to_owned(),
            );
        }
        feed_bytes(digest, stored.body.as_bytes());
    }
    stats.codex_checks += 1;
    Ok(())
}

fn sim_pdf(pages: usize, padding: usize, rng: &mut Rng) -> String {
    let mut pdf = b"%PDF-1.7\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n".to_vec();
    pdf.extend_from_slice(format!("2 0 obj << /Type /Pages /Count {pages} >> endobj\n").as_bytes());
    for page in 0..pages {
        pdf.extend_from_slice(
            format!(
                "{} 0 obj << /Type /Page /Parent 2 0 R >> endobj\n",
                page + 3
            )
            .as_bytes(),
        );
    }
    pdf.extend_from_slice(b"stream\n");
    while pdf.len() < padding {
        pdf.extend_from_slice(&rng.draw().to_le_bytes());
    }
    pdf.extend_from_slice(b"\nendstream\n%%EOF\n");
    format!(
        "data:application/pdf;base64,{}",
        nanocode_sys::base64::STANDARD.encode(&pdf)
    )
}

fn check_anthropic_pdf_document(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-anthropic-pdf");
    let prompt_data = format!("JVBERi0x{:x}", rng.draw());
    let tool_data = format!("JVBERi0y{:x}", rng.draw());
    let body = json!({
        "model": "claude-opus-5-5",
        "instructions": "Anthropic PDF translation",
        "max_output_tokens": 1024,
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_text", "text": "read both documents" },
                    {
                        "type": "input_file",
                        "file_data": format!("data:application/pdf;base64,{prompt_data}"),
                        "filename": "prompt.pdf"
                    }
                ]
            },
            {
                "type": "function_call",
                "call_id": "call_pdf",
                "name": "fetch_pdf",
                "arguments": "{}"
            },
            {
                "type": "function_call_output",
                "call_id": "call_pdf",
                "output": [
                    {
                        "type": "input_file",
                        "file_data": format!("data:application/pdf;base64,{tool_data}"),
                        "filename": "tool.pdf"
                    }
                ]
            }
        ]
    });
    let (translated, _custom, _names) =
        codex_anthropic::translate_request(&body.to_string(), false)
            .map_err(|err| format!("anthropic pdf translate_request: {err}"))?;
    let document = |data: &str, title: &str| {
        json!({
            "type": "document",
            "source": { "type": "base64", "media_type": "application/pdf", "data": data },
            "title": title,
        })
    };
    let parsed: Value = serde_json::from_str(&translated)
        .map_err(|err| format!("parse translated Anthropic pdf request: {err}"))?;
    let blocks = parsed["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|message| message["content"].as_array().into_iter().flatten())
        .flat_map(|block| {
            std::iter::once(block).chain(block["content"].as_array().into_iter().flatten())
        })
        .map(|block| {
            let mut block = block.clone();
            if let Some(block) = block.as_object_mut() {
                block.remove("cache_control");
            }
            block
        })
        .collect::<Vec<_>>();
    if !blocks.contains(&document(&prompt_data, "prompt.pdf"))
        || !blocks.contains(&document(&tool_data, "tool.pdf"))
    {
        return Err(format!(
            "check anthropic pdf (codex_anthropic_file_dropped): expected both PDFs as document blocks: {translated}"
        ));
    }
    feed_bytes(digest, translated.as_bytes());
    stats.codex_checks += 1;
    Ok(())
}

fn check_pdf_compaction_budget(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    use nanocode_backend_codex::client::session::estimate_item_tokens;

    let mut rng = Rng::derive(seed, "codex-check-pdf-compaction");
    let scanned = sim_pdf(1, 2 << 20, &mut rng);
    let item = ResponseItem::message(
        MessageRole::User,
        [ContentItem::InputFile {
            file_data: scanned.as_str().into(),
            filename: Some("scan.pdf".into()),
            detail: None,
        }],
    );
    let tokens = estimate_item_tokens(&item);
    let by_length = u64::try_from(scanned.len() / 4).unwrap_or(u64::MAX);
    if tokens.saturating_mul(10) > by_length {
        return Err(format!(
            "check pdf estimate (codex_file_estimated_by_length): a one-page {} byte PDF estimated {tokens} tokens",
            scanned.len()
        ));
    }
    let long = sim_pdf(40, 64 << 10, &mut rng);
    let text = format!("summarize the attached report {:x}", rng.draw());
    let compaction = ResponseItem::Compaction {
        id: None,
        encrypted_content: format!("enc_pdf_{seed}").into(),
        created_by: None,
        internal_chat_message_metadata_passthrough: None,
    };
    for image in [false, true] {
        let mut content = vec![ContentItem::input_text(text.as_str())];
        if image {
            content.push(ContentItem::input_image(
                "data:image/png;base64,iVBORw0KGgo=",
            ));
        }
        content.push(ContentItem::InputFile {
            file_data: long.as_str().into(),
            filename: Some("report.pdf".into()),
            detail: None,
        });
        let history = [
            ResponseItem::message(MessageRole::User, content),
            ResponseItem::message(MessageRole::User, [ContentItem::input_text("and this one")]),
            item.clone(),
        ];
        let installed = nanocode_backend_codex::client::__private::compaction::install_history(
            &history,
            &[],
            compaction.clone(),
        );
        let files = installed
            .iter()
            .filter_map(|item| match item {
                ResponseItem::Message { content, .. } => Some(content),
                _ => None,
            })
            .flatten()
            .filter_map(|part| match part {
                ContentItem::InputFile { filename, .. } => filename.as_deref(),
                _ => None,
            })
            .collect::<Vec<_>>();
        let kept_text = installed.iter().any(|item| {
            matches!(item, ResponseItem::Message { content, .. }
                if content.iter().any(|part| matches!(part, ContentItem::InputText { text: kept } if kept.as_ref() == text)))
        });
        if files != ["scan.pdf"] || !kept_text {
            return Err(format!(
                "check pdf compaction (codex_retained_file_uncharged): a 40-page PDF must not fit the retained budget while a one-page PDF does (image={image}): kept {files:?}, text kept {kept_text}"
            ));
        }
    }
    feed_bytes(digest, long.as_bytes());
    stats.codex_checks += 1;
    Ok(())
}

fn check_code_mode_view_pdf(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-code-mode-pdf");
    let clock = Clock::new();
    let state_id = format!("codex-cm-pdf-{seed}-{:x}", rng.draw());
    let pdf = sim_pdf(1, 0, &mut rng);
    let call_id = format!("call_cm_pdf_{seed}");
    let wire = SimWire::new(Arc::clone(&clock));
    wire.push_http(HttpPlan::ResponsesFunctionCall {
        response_id: format!("resp_cm_pdf1_{seed}"),
        call_id: call_id.clone(),
        tool_name: "python".to_owned(),
        arguments: json!({"description": "Read PDF as image", "code": "print(tools.view_image(path='doc.pdf'))"}).to_string(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_cm_pdf2_{seed}"),
        text: "cm-pdf-done".to_owned(),
    });
    let wire_run = Arc::clone(&wire);
    let bytes = nanocode_sys::base64::STANDARD
        .decode(
            pdf.strip_prefix("data:application/pdf;base64,")
                .ok_or("missing PDF URL")?,
        )
        .map_err(|error| error.to_string())?;
    run_to_completion(seed ^ 0xc0df, &clock, async move {
        let env = SimGateEnv::new(&state_id)?;
        let openai = base_openai_https(
            &wire_run,
            if nanocode_backend_codex::sim::input_files_released() {
                Model::Astra63
            } else {
                Model::Sol62
            },
            true,
        )?;
        let durable = env.open_durable(&state_id).await?;
        use nanocode_process_contracts::FileHost as _;
        let files = Arc::new(crate::pi_parity::MemFiles::new());
        files
            .write_bytes(&sim_workspace().join("doc.pdf"), &bytes)
            .await?;
        let tools = nanocode_backend_codex::builtin_tools::host_file_tools(sim_workspace(), files)
            .map_err(|err| format!("code mode pdf tools build: {err}"))?
            .code_mode_host(crate::simpython::SimPythonHost::code_only());
        let (agent, _events) = CodexBuilder::new(openai, crate::context())
            .workspace(sim_workspace())
            .tools(tools)
            .durability(durable)
            .await
            .map_err(|err| format!("code mode pdf durability: {err}"))?
            .build()
            .map_err(|err| format!("code mode pdf agent build: {err}"))?;
        agent
            .prompt(PromptRequest::new("view doc.pdf").request_id("cm-pdf-t1"))
            .await
            .map_err(|err| format!("prompt cm-pdf-t1: {err}"))?
            .result()
            .await
            .map_err(|err| format!("turn cm-pdf-t1 result: {err}"))?;
        Ok(())
    })?;
    let reqs = wire.http_requests();
    let [_, second] = reqs.as_slice() else {
        return Err(format!(
            "check code mode pdf: expected 2 HTTP requests, got {}",
            reqs.len()
        ));
    };
    let output = input_items(second)
        .iter()
        .find(|item| item.get("call_id").and_then(Value::as_str) == Some(call_id.as_str()))
        .and_then(|item| item.get("output"));
    let surfaced = if nanocode_backend_codex::sim::input_files_released() {
        has_input_file(output, &pdf, "doc.pdf")
    } else {
        has_text(
            output,
            "[document omitted: model or gateway does not support inline file input]",
        )
    };
    if !surfaced {
        return Err(format!(
            "check code mode pdf (codex_nested_pdf_hidden): a PDF from a nested view_image never reached the python output: {}",
            second.body
        ));
    }
    feed_bytes(digest, second.body.as_bytes());
    stats.codex_checks += 1;
    Ok(())
}

#[derive(Clone, Copy)]
struct ExpectedCallUsage {
    input: u64,
    cached: u64,
    cache_write: u64,
    output: u64,
    reasoning: u64,
}

impl ExpectedCallUsage {
    const fn total(self) -> u64 {
        self.input + self.output
    }

    const fn add(self, other: Self) -> Self {
        Self {
            input: self.input + other.input,
            cached: self.cached + other.cached,
            cache_write: self.cache_write + other.cache_write,
            output: self.output + other.output,
            reasoning: self.reasoning + other.reasoning,
        }
    }

    fn wire_json(self) -> Value {
        json!({
            "input_tokens": self.input,
            "input_tokens_details": {
                "cached_tokens": self.cached,
                "cache_write_tokens": self.cache_write
            },
            "output_tokens": self.output,
            "output_tokens_details": {
                "reasoning_tokens": self.reasoning
            },
            "total_tokens": self.total()
        })
    }
}

struct PingTool;

impl Tool for PingTool {
    fn definition(&self) -> nanocode_tool_runtime::ToolDefinition {
        nanocode_tool_runtime::ToolDefinition::function(
            "ping",
            "Return pong",
            json!({ "type": "object", "properties": {} }),
        )
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        _input: ToolInput,
        _context: ToolContext<'life1>,
    ) -> Pin<Box<dyn Future<Output = ToolResult> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move { Ok(ToolOutput::text("pong")) })
    }
}

fn assert_turn_usage(
    label: &str,
    actual: Option<&nanocode::TurnUsage>,
    expected: ExpectedCallUsage,
) -> Result<(), String> {
    let usage = actual.ok_or_else(|| format!("{label}: missing turn usage"))?;
    if usage.input_tokens() != expected.input
        || usage.cached_input_tokens() != expected.cached
        || usage.cache_write_input_tokens() != expected.cache_write
        || usage.output_tokens() != expected.output
        || usage.reasoning_output_tokens() != expected.reasoning
        || usage.total_tokens() != expected.total()
    {
        return Err(format!(
            "{label}: turn usage mismatch: got in={} cached={} write={} out={} reasoning={} total={}, expected in={} cached={} write={} out={} reasoning={} total={}",
            usage.input_tokens(),
            usage.cached_input_tokens(),
            usage.cache_write_input_tokens(),
            usage.output_tokens(),
            usage.reasoning_output_tokens(),
            usage.total_tokens(),
            expected.input,
            expected.cached,
            expected.cache_write,
            expected.output,
            expected.reasoning,
            expected.total(),
        ));
    }
    Ok(())
}

fn assert_summary_usage(
    agent: &Agent,
    label: &str,
    expected: ExpectedCallUsage,
) -> Result<(), String> {
    let installed = agent
        .last_compaction()
        .map_err(|error| error.to_string())?
        .ok_or_else(|| format!("{label}: no installed compaction"))?;
    if !installed.usage.is_exact() {
        return Err(format!("{label}: summary usage is not exact"));
    }
    assert_turn_usage(label, Some(installed.usage.reported()), expected)
}

fn parse_model_call_events(
    events: &[nanocode_agent::LoggedEvent],
) -> Result<Vec<(Option<String>, Value)>, String> {
    let mut calls = Vec::new();
    for logged in events {
        let parsed: Value = serde_json::from_str(logged.event.get())
            .map_err(|err| format!("parse logged event: {err}"))?;
        if parsed["event"]["type"].as_str() == Some("model.call.completed") {
            calls.push((logged.request_id.clone(), parsed["event"]["payload"].clone()));
        }
    }
    Ok(calls)
}

fn assert_call_payload(
    label: &str,
    payload: &Value,
    expected_model: &str,
    expected: ExpectedCallUsage,
) -> Result<(), String> {
    if payload["model"].as_str() != Some(expected_model) {
        return Err(format!(
            "{label}: expected model {expected_model}, got {:?}",
            payload["model"]
        ));
    }
    if payload["status"].as_str() != Some("completed") {
        return Err(format!(
            "{label}: expected status completed, got {:?}",
            payload["status"]
        ));
    }
    let usage = &payload["usage"];
    let input = usage["input_tokens"].as_u64().unwrap_or(0);
    let cached = usage["input_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    let cache_write = usage["input_tokens_details"]["cache_write_tokens"]
        .as_u64()
        .unwrap_or(0);
    let output = usage["output_tokens"].as_u64().unwrap_or(0);
    let reasoning = usage["output_tokens_details"]["reasoning_tokens"]
        .as_u64()
        .unwrap_or(0);
    let total = usage["total_tokens"].as_u64().unwrap_or(0);
    if input != expected.input
        || cached != expected.cached
        || cache_write != expected.cache_write
        || output != expected.output
        || reasoning != expected.reasoning
        || total != expected.total()
    {
        return Err(format!(
            "{label} (codex_compaction_usage_dropped): model.call.completed usage mismatch: got in={input} cached={cached} write={cache_write} out={output} reasoning={reasoning} total={total}, expected in={} cached={} write={} out={} reasoning={} total={}",
            expected.input,
            expected.cached,
            expected.cache_write,
            expected.output,
            expected.reasoning,
            expected.total(),
        ));
    }
    Ok(())
}

struct CheckCompactionBoundary(Arc<Slot<WeakAgent>>);

impl BeforeCompaction for CheckCompactionBoundary {
    fn preserve(
        &self,
        request: BeforeCompactionRequest,
    ) -> ExecutionFuture<'_, Result<CompactionReceipt, nanocode::NanocodeError>> {
        Box::pin(async move {
            if request
                .messages
                .iter()
                .any(|message| message.text == "turn 3")
            {
                let agent = self
                    .0
                    .take()
                    .and_then(|agent| agent.upgrade())
                    .ok_or_else(|| {
                        nanocode::NanocodeError::BeforeCompactionFailed(
                            "missing parent agent".into(),
                        )
                    })?;
                let parent_has_tool = checkpoint_has_tool_round(&agent).await?;
                let (child, _) = agent.fork(ForkRequest::latest()).await?;
                let fork_has_tool = checkpoint_has_tool_round(&child).await?;
                if !parent_has_tool || !fork_has_tool {
                    return Err(nanocode::NanocodeError::BeforeCompactionFailed(format!(
                        "missing recent tool round: parent={parent_has_tool}, fork={fork_has_tool}"
                    )));
                }
            }
            Ok(CompactionReceipt {
                receipt_id: request.boundary_id,
            })
        })
    }
}

async fn checkpoint_has_tool_round(agent: &Agent) -> Result<bool, nanocode::NanocodeError> {
    let payload: Value = agent
        .checkpoint()
        .await?
        .payload()
        .decode()
        .map_err(|error| nanocode::NanocodeError::InvalidCheckpoint(error.to_string()))?;
    let text = payload.to_string();
    Ok(text.contains("call_cu_t3_") && text.contains("\"pong\""))
}

const COMPACTION_CONTEXT: &str = "Read the host's compacted history note.";

#[derive(Default)]
struct CompactionNote(AtomicU32);

impl AfterCompaction for CompactionNote {
    fn additional_context(
        &self,
        request: AfterCompactionRequest,
    ) -> ExecutionFuture<'_, Result<Option<String>, nanocode::NanocodeError>> {
        Box::pin(async move {
            if request.root_session_id.is_empty() {
                return Err(nanocode::NanocodeError::InvalidRequest(
                    "missing post-compaction session ID".into(),
                ));
            }
            let number = self.0.fetch_add(1, Ordering::Relaxed) + 1;
            Ok(Some(format!("{COMPACTION_CONTEXT} {number}")))
        })
    }
}

fn check_compaction_note(label: &str, request: &Value, number: u32) -> Result<(), String> {
    let note = format!("{COMPACTION_CONTEXT} {number}");
    let items = request["input"]
        .as_array()
        .ok_or("missing Codex request input")?;
    let mut compaction = false;
    for item in items {
        compaction |= item["type"] == "compaction";
        if item["role"] == "user" && item["content"][0]["text"] == note.as_str() {
            return if compaction {
                Ok(())
            } else {
                Err(format!(
                    "{label}: post-compaction context preceded the summary"
                ))
            };
        }
    }
    Err(format!("{label}: missing post-compaction context"))
}

fn check_fork_during_summary(seed: u64) -> Result<(), String> {
    let clock = Clock::new();
    let wire = SimWire::new(Arc::clone(&clock));
    let (hold_summary, summary) = oneshot::channel();
    let (hold_generation, generation) = oneshot::channel();
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_before_summary_{seed}"),
        text: "finished before summary".into(),
    });
    wire.push_http(HttpPlan::Hold(hold_summary));
    wire.push_http(HttpPlan::Hold(hold_generation));
    run_to_completion(seed, &clock, async move {
        let env = SimGateEnv::new(&format!("codex-fork-summary-{seed}"))?;
        let client = base_openai_https(&wire, Model::Sol62, false)?;
        let runtime = Nanocode::builder(crate::context())
            .runner_management(false)
            .without_cua()
            .gates(Arc::clone(&env.facts))
            .acknowledge_started_turns()
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .openai(
                CodexHarness::new(client)
                    .direct_tools_for(|_| true)
                    .configure(|builder| {
                        Ok(builder.before_compaction(CheckCompactionBoundary(Arc::default())))
                    }),
            )
            .build()
            .map_err(|err| err.to_string())?;
        let (agent, _events) = runtime
            .spawn()
            .harness_model(ModelSelection::Codex(Model::Sol62))
            .build()
            .await
            .map_err(|err| err.to_string())?;
        run_turn(&agent, "first turn", "before-summary").await?;
        let ticket = agent
            .begin_compaction(None)
            .await
            .map_err(|err| err.to_string())?
            .ok_or("no summary after completed turn")?;
        let summary = summary.await.map_err(|_| "summary did not start")?;
        let turn = agent
            .prompt(PromptRequest::new("unfinished during summary").request_id("during-summary"))
            .await
            .map_err(|err| err.to_string())?;
        let generation = generation.await.map_err(|_| "generation did not start")?;
        let (child, _) = agent
            .fork(ForkRequest::latest())
            .await
            .map_err(|err| err.to_string())?;
        let checkpoint = child.checkpoint().await.map_err(|err| err.to_string())?;
        let payload: Value = checkpoint
            .payload()
            .decode()
            .map_err(|err| err.to_string())?;
        let text = payload.to_string();
        let requests = wire.http_requests();
        if !matches!(requests.as_slice(), [_, compact, next]
            if compact.body.contains("compaction_trigger") && next.body.contains("unfinished during summary"))
            || summary.is_closed()
            || generation.is_closed()
        {
            return Err(format!(
                "fork needed both requests pending: {} sends, summary closed={}, generation closed={}",
                requests.len(),
                summary.is_closed(),
                generation.is_closed()
            ));
        }
        if !text.contains("finished before summary") || text.contains("unfinished during summary") {
            return Err("ordinary fork during summary did not stop at the completed turn".into());
        }
        generation
            .send(responses_sse(
                "resp_after_fork",
                [json!({
                    "type": "message", "id": "msg_after_fork", "role": "assistant",
                    "content": [{ "type": "output_text", "text": "finished after fork" }]
                })],
            ))
            .map_err(|_| "generation ended before release")?;
        let result = turn
            .result()
            .await
            .map_err(|err| format!("turn after fork: {err}"))?;
        if result.final_message() != "finished after fork" {
            return Err("the held turn did not receive its reply".into());
        }
        ticket.cancel();
        let receipt = ticket.receipt().await;
        match &receipt.outcome {
            nanocode::compaction::CompactionOutcome::Cancelled => {}
            nanocode::compaction::CompactionOutcome::Failed(error) => {
                return Err(format!("held summary failed: {error}"));
            }
            nanocode::compaction::CompactionOutcome::Installed(_) => {
                return Err("held summary installed without a reply".into());
            }
        }
        Ok(())
    })
}

fn check_compaction_usage_reported(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "codex-check-compaction-usage");
    let clock = Clock::new();
    let state_id = format!("codex-cmp-usage-{seed}-{:x}", rng.draw());
    let auto_limit = 9_000_u64;

    let t1_usage = ExpectedCallUsage {
        input: 9_600 + (rng.draw() % 200),
        cached: 0,
        cache_write: 0,
        output: 11 + (rng.draw() % 10),
        reasoning: 0,
    };
    let pre_cmp_usage = ExpectedCallUsage {
        input: 320 + (rng.draw() % 100),
        cached: 110 + (rng.draw() % 50),
        cache_write: 12 + (rng.draw() % 10),
        output: 23 + (rng.draw() % 20),
        reasoning: 5 + (rng.draw() % 10),
    };
    let t2_usage = ExpectedCallUsage {
        input: 100 + (rng.draw() % 50),
        cached: 20 + (rng.draw() % 20),
        cache_write: 0,
        output: 7 + (rng.draw() % 10),
        reasoning: 2 + (rng.draw() % 5),
    };
    let t3_call1_usage = ExpectedCallUsage {
        input: 9_500 + (rng.draw() % 200),
        cached: 40 + (rng.draw() % 30),
        cache_write: 0,
        output: 15 + (rng.draw() % 10),
        reasoning: 3 + (rng.draw() % 5),
    };
    let mid_cmp_usage = ExpectedCallUsage {
        input: 410 + (rng.draw() % 100),
        cached: 140 + (rng.draw() % 50),
        cache_write: 8 + (rng.draw() % 10),
        output: 31 + (rng.draw() % 20),
        reasoning: 7 + (rng.draw() % 10),
    };
    let t3_call2_usage = ExpectedCallUsage {
        input: 130 + (rng.draw() % 50),
        cached: 30 + (rng.draw() % 20),
        cache_write: 0,
        output: 9 + (rng.draw() % 10),
        reasoning: 1 + (rng.draw() % 4),
    };
    let explicit_cmp_usage = ExpectedCallUsage {
        input: 512 + (rng.draw() % 100),
        cached: 200 + (rng.draw() % 50),
        cache_write: 16 + (rng.draw() % 10),
        output: 41 + (rng.draw() % 20),
        reasoning: 9 + (rng.draw() % 10),
    };

    let wire = SimWire::new(Arc::clone(&clock));
    wire.push_http(HttpPlan::ResponsesItem {
        response_id: format!("resp_cu_t1_{seed}"),
        item: json!({
            "type": "message",
            "id": format!("msg_cu_t1_{seed}"),
            "role": "assistant",
            "content": [{ "type": "output_text", "text": "t1-ok" }]
        }),
        usage: t1_usage.wire_json(),
    });
    wire.push_http(HttpPlan::ResponsesItem {
        response_id: format!("resp_cu_pre_{seed}"),
        item: json!({
            "type": "compaction",
            "id": format!("cmp_pre_{seed}"),
            "encrypted_content": format!("pre-summary-{seed}")
        }),
        usage: pre_cmp_usage.wire_json(),
    });
    wire.push_http(HttpPlan::ResponsesItem {
        response_id: format!("resp_cu_t2_{seed}"),
        item: json!({
            "type": "message",
            "id": format!("msg_cu_t2_{seed}"),
            "role": "assistant",
            "content": [{ "type": "output_text", "text": "t2-ok" }]
        }),
        usage: t2_usage.wire_json(),
    });
    wire.push_http(HttpPlan::ResponsesItem {
        response_id: format!("resp_cu_t3a_{seed}"),
        item: json!({
            "type": "function_call",
            "id": format!("fc_cu_t3_{seed}"),
            "call_id": format!("call_cu_t3_{seed}"),
            "name": "ping",
            "arguments": "{}"
        }),
        usage: t3_call1_usage.wire_json(),
    });
    wire.push_http(HttpPlan::ResponsesItem {
        response_id: format!("resp_cu_mid_{seed}"),
        item: json!({
            "type": "compaction",
            "id": format!("cmp_mid_{seed}"),
            "encrypted_content": format!("mid-summary-{seed}")
        }),
        usage: mid_cmp_usage.wire_json(),
    });
    wire.push_http(HttpPlan::ResponsesItem {
        response_id: format!("resp_cu_t3b_{seed}"),
        item: json!({
            "type": "message",
            "id": format!("msg_cu_t3b_{seed}"),
            "role": "assistant",
            "content": [{ "type": "output_text", "text": "t3-ok" }]
        }),
        usage: t3_call2_usage.wire_json(),
    });
    let wire_exp = SimWire::new(Arc::clone(&clock));
    wire_exp.push_http(HttpPlan::ResponsesItem {
        response_id: format!("resp_cu_expt1_{seed}"),
        item: json!({
            "type": "message",
            "id": format!("msg_cu_expt1_{seed}"),
            "role": "assistant",
            "content": [{ "type": "output_text", "text": "exp-t1-ok" }]
        }),
        usage: t2_usage.wire_json(),
    });
    wire_exp.push_http(HttpPlan::ResponsesItem {
        response_id: format!("resp_cu_exp_{seed}"),
        item: json!({
            "type": "compaction",
            "id": format!("cmp_exp_{seed}"),
            "encrypted_content": format!("exp-summary-{seed}")
        }),
        usage: explicit_cmp_usage.wire_json(),
    });

    wire_exp.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_cu_exp_reopened_{seed}"),
        text: "reopened".to_owned(),
    });

    let state_id_exp = format!("codex-cmp-usage-exp-{seed}-{:x}", rng.draw());
    let wire_run = Arc::clone(&wire);
    let wire_exp_run = Arc::clone(&wire_exp);
    let recorded = run_to_completion(seed ^ 0x1592, &clock, async move {
        let env = SimGateEnv::new(&state_id)?;
        let openai = OpenAi::builder(OpenAiAuth::api_key("sk-sim"))
            .api_base_url(API_BASE)
            .transport(ResponsesTransport::Https)
            .model(Model::Sol62)
            .store(false)
            .websocket_warmup(false)
            .context_window_tokens(auto_limit)
            .auto_compact_token_limit(auto_limit)
            .host_transport(ArcSimWire(Arc::clone(&wire_run)))
            .build()
            .map_err(|err| format!("compaction usage openai build: {err}"))?;
        let durable = env.open_durable(&state_id).await?;
        let tools = Tools::builder()
            .without_defaults()
            .exposure(nanocode_tool_host::ToolExposure::DirectOnly)
            .tool(PingTool)
            .build()
            .map_err(|err| format!("compaction usage tools build: {err}"))?;
        let boundary = Arc::new(Slot::new(None));
        let (agent, events) = CodexBuilder::new(openai, crate::context())
            .before_compaction(CheckCompactionBoundary(Arc::clone(&boundary)))
            .after_compaction(CompactionNote::default())
            .workspace(sim_workspace())
            .tools(tools)
            .durability(durable)
            .await
            .map_err(|err| format!("compaction usage durability: {err}"))?
            .build()
            .map_err(|err| format!("compaction usage agent build: {err}"))?;
        let _ = boundary.put(agent.downgrade());

        let gate_log = nanocode_agent::GateLog::open(env.facts.log(&state_id), &state_id)
            .await
            .map_err(|err| format!("open gate log: {err}"))?
            .acknowledging(true);
        let empty_meta =
            RawValue::from_string("{}".to_owned()).map_err(|err| format!("meta raw: {err}"))?;

        gate_log
            .submit(&nanocode_agent::Submission {
                request_id: "t1".to_owned(),
                prompt: Prompt::new("turn 1"),
                hand: None,
                metadata: empty_meta.clone(),
            })
            .await
            .map_err(|err| format!("submit t1: {err}"))?;
        gate_log
            .start("t1")
            .await
            .map_err(|err| format!("start t1: {err}"))?;
        let t1 = agent
            .prompt(PromptRequest::new("turn 1").request_id("t1"))
            .await
            .map_err(|err| format!("prompt t1: {err}"))?
            .result()
            .await
            .map_err(|err| format!("turn t1 result: {err}"))?;
        gate_log
            .finish("t1", nanocode_agent::TurnState::Completed, &Map::new())
            .await
            .map_err(|err| format!("finish t1: {err}"))?;
        assert_turn_usage("t1", t1.usage.as_ref(), t1_usage)?;

        gate_log
            .submit(&nanocode_agent::Submission {
                request_id: "t2".to_owned(),
                prompt: Prompt::new("turn 2"),
                hand: None,
                metadata: empty_meta.clone(),
            })
            .await
            .map_err(|err| format!("submit t2: {err}"))?;
        gate_log
            .start("t2")
            .await
            .map_err(|err| format!("start t2: {err}"))?;
        let t2 = agent
            .prompt(PromptRequest::new("turn 2").request_id("t2"))
            .await
            .map_err(|err| format!("prompt t2: {err}"))?
            .result()
            .await
            .map_err(|err| format!("turn t2 result: {err}"))?;
        gate_log
            .finish("t2", nanocode_agent::TurnState::Completed, &Map::new())
            .await
            .map_err(|err| format!("finish t2: {err}"))?;
        assert_turn_usage("t2", t2.usage.as_ref(), t2_usage)?;

        assert_summary_usage(&agent, "pre-turn compaction", pre_cmp_usage)?;
        let t2_page = gate_log
            .turn_page("t2", 0, 1_000)
            .await
            .map_err(|err| format!("turn_page t2: {err}"))?;
        let t2_calls = parse_model_call_events(&t2_page.events)?;
        if t2_calls.len() != 2 {
            return Err(format!(
                "pre-turn compaction: expected 2 model.call.completed events for t2, got {}",
                t2_calls.len()
            ));
        }
        assert_call_payload(
            "pre-turn compaction",
            &t2_calls[0].1,
            Model::Sol62.as_str(),
            pre_cmp_usage,
        )?;
        assert_call_payload(
            "t2 generation",
            &t2_calls[1].1,
            Model::Sol62.as_str(),
            t2_usage,
        )?;

        gate_log
            .submit(&nanocode_agent::Submission {
                request_id: "t3".to_owned(),
                prompt: Prompt::new("turn 3"),
                hand: None,
                metadata: empty_meta,
            })
            .await
            .map_err(|err| format!("submit t3: {err}"))?;
        gate_log
            .start("t3")
            .await
            .map_err(|err| format!("start t3: {err}"))?;
        let t3 = agent
            .prompt(PromptRequest::new("turn 3").request_id("t3"))
            .await
            .map_err(|err| format!("prompt t3: {err}"))?
            .result()
            .await
            .map_err(|err| format!("turn t3 result: {err}"))?;
        gate_log
            .finish("t3", nanocode_agent::TurnState::Completed, &Map::new())
            .await
            .map_err(|err| format!("finish t3: {err}"))?;
        if !boundary.is_empty() {
            return Err("mid-turn preservation hook did not run".to_owned());
        }
        assert_turn_usage("t3", t3.usage.as_ref(), t3_call1_usage.add(t3_call2_usage))?;

        assert_summary_usage(&agent, "mid-turn compaction", mid_cmp_usage)?;
        let t3_page = gate_log
            .turn_page("t3", 0, 1_000)
            .await
            .map_err(|err| format!("turn_page t3: {err}"))?;
        let t3_calls = parse_model_call_events(&t3_page.events)?;
        if t3_calls.len() < 2 {
            return Err(format!(
                "mid-turn compaction: expected at least 2 model.call.completed events for t3, got {}",
                t3_calls.len()
            ));
        }
        let mid_idx = t3_calls.len() - 2;
        assert_call_payload(
            "mid-turn compaction",
            &t3_calls[mid_idx].1,
            Model::Sol62.as_str(),
            mid_cmp_usage,
        )?;
        assert_call_payload(
            "t3 final generation",
            &t3_calls[mid_idx + 1].1,
            Model::Sol62.as_str(),
            t3_call2_usage,
        )?;

        super::check_context_windows(events, auto_limit, auto_limit, 4)?;
        drop(gate_log);
        drop(agent);

        let exp_env = SimGateEnv::new(&state_id_exp)?;
        let exp_openai = OpenAi::builder(OpenAiAuth::api_key("sk-sim"))
            .api_base_url(API_BASE)
            .transport(ResponsesTransport::Https)
            .model(Model::Sol62)
            .store(false)
            .websocket_warmup(false)
            .context_window_tokens(u64::MAX)
            .auto_compact_token_limit(auto_limit)
            .host_transport(ArcSimWire(Arc::clone(&wire_exp_run)))
            .build()
            .map_err(|err| format!("explicit compaction openai build: {err}"))?;
        let exp_durable = exp_env.open_durable(&state_id_exp).await?;
        let (exp_agent, exp_events) = CodexBuilder::new(exp_openai, crate::context())
            .after_compaction(CompactionNote::default())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(exp_durable)
            .await
            .map_err(|err| format!("explicit compaction durability: {err}"))?
            .build()
            .map_err(|err| format!("explicit compaction agent build: {err}"))?;
        let exp_log =
            nanocode_agent::GateLog::open(exp_env.facts.log(&state_id_exp), &state_id_exp)
                .await
                .map_err(|err| format!("open explicit gate log: {err}"))?
                .acknowledging(true);
        let exp_meta =
            RawValue::from_string("{}".to_owned()).map_err(|err| format!("exp meta raw: {err}"))?;
        exp_log
            .submit(&nanocode_agent::Submission {
                request_id: "exp-t1".to_owned(),
                prompt: Prompt::new("seed turn"),
                hand: None,
                metadata: exp_meta,
            })
            .await
            .map_err(|err| format!("submit exp-t1: {err}"))?;
        exp_log
            .start("exp-t1")
            .await
            .map_err(|err| format!("start exp-t1: {err}"))?;
        let exp_t1 = exp_agent
            .prompt(PromptRequest::new("seed turn").request_id("exp-t1"))
            .await
            .map_err(|err| format!("prompt exp-t1: {err}"))?
            .result()
            .await
            .map_err(|err| format!("turn exp-t1 result: {err}"))?;
        exp_log
            .finish("exp-t1", nanocode_agent::TurnState::Completed, &Map::new())
            .await
            .map_err(|err| format!("finish exp-t1: {err}"))?;
        assert_turn_usage("exp-t1", exp_t1.usage.as_ref(), t2_usage)?;

        exp_agent
            .compact()
            .await
            .map_err(|err| format!("explicit compact: {err}"))?;

        let window = Model::Sol62.max_context_window_tokens();
        super::check_context_windows(exp_events, window, auto_limit, 1)?;
        assert_summary_usage(&exp_agent, "explicit compaction", explicit_cmp_usage)?;
        let all_page = exp_log
            .page(0, 1_000)
            .await
            .map_err(|err| format!("page after explicit compact: {err}"))?;
        let explicit_calls = parse_model_call_events(&all_page.events)?;
        let [(_, explicit_payload)] = explicit_calls.as_slice() else {
            return Err(format!(
                "explicit compaction: expected 1 model.call.completed event after standalone compact, got {}",
                explicit_calls.len()
            ));
        };
        assert_call_payload(
            "explicit compaction",
            explicit_payload,
            Model::Sol62.as_str(),
            explicit_cmp_usage,
        )?;

        drop(exp_log);
        drop(exp_agent);

        let reopened_facts = exp_env.reopen_facts(&state_id_exp)?;
        let reopened_log =
            nanocode_agent::GateLog::open(reopened_facts.log(&state_id_exp), &state_id_exp)
                .await
                .map_err(|err| format!("reopen gate log: {err}"))?;
        let reopened_page = reopened_log
            .page(0, 1_000)
            .await
            .map_err(|err| format!("reopened page: {err}"))?;
        let reopened_calls = parse_model_call_events(&reopened_page.events)?;
        let [(_, reopened_payload)] = reopened_calls.as_slice() else {
            return Err(format!(
                "cold reopen: expected 1 model.call.completed event after standalone compact reopen, got {}",
                reopened_calls.len()
            ));
        };
        assert_call_payload(
            "reopened explicit compaction",
            reopened_payload,
            Model::Sol62.as_str(),
            explicit_cmp_usage,
        )?;

        let openai = base_openai_https(&wire_exp_run, Model::Sol62, false)?;
        let (reopened, _events) = CodexBuilder::new(openai, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .durability(exp_env.reopen_durable(&state_id_exp).await?)
            .await
            .map_err(|err| format!("reopen compacted agent durability: {err}"))?
            .build()
            .map_err(|err| format!("reopen compacted agent: {err}"))?;
        let _ = run_turn(&reopened, "after reopen", "exp-t2").await?;

        Ok((
            t2_calls[0].1.to_string(),
            t3_calls[mid_idx].1.to_string(),
            explicit_calls[0].1.to_string(),
        ))
    })?;

    let reqs = wire.http_requests();
    let [_, _, pre_turn, _, _, mid_turn] = reqs.as_slice() else {
        return Err(format!(
            "compaction usage: expected 6 auto-compaction HTTP requests, got {}",
            reqs.len()
        ));
    };
    check_compaction_note("pre-turn", &pre_turn.json, 1)?;
    check_compaction_note("mid-turn", &mid_turn.json, 2)?;
    let exp_reqs = wire_exp.http_requests();
    let [_, _, after_reopen] = exp_reqs.as_slice() else {
        return Err(format!(
            "compaction usage: expected 3 explicit-compaction HTTP requests, got {}",
            exp_reqs.len()
        ));
    };
    check_compaction_note("reopened explicit", &after_reopen.json, 1)?;
    feed_bytes(digest, recorded.0.as_bytes());
    feed_bytes(digest, recorded.1.as_bytes());
    feed_bytes(digest, recorded.2.as_bytes());
    stats.codex_checks += 1;
    Ok(())
}

fn check_reasoning_summary_opt_in(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    const GPT6_MODELS: &[Model] = &[
        Model::Astra63,
        Model::Astra62,
        Model::Sol62,
        Model::Astra,
        Model::Sol,
        Model::Terra,
        Model::Luna,
        Model::DaybreakBlue,
        Model::DaybreakRed,
    ];
    let mut rng = Rng::derive(seed, "codex-check-reasoning-summary");
    let model = GPT6_MODELS[rng.pick(GPT6_MODELS.len())];
    let mut modes = [
        ReasoningSummary::Auto,
        ReasoningSummary::Concise,
        ReasoningSummary::Detailed,
    ];
    shuffle_slice(&mut rng, &mut modes);
    let clock = Clock::new();
    let wire = SimWire::new(Arc::clone(&clock));
    let total_requests = 4 + modes.len() * 2;
    for index in 0..total_requests {
        wire.push_http(HttpPlan::ResponsesText {
            response_id: format!("resp_rs_{seed}_{index}"),
            text: format!("ack-rs-{index}"),
        });
    }

    let wire_run = Arc::clone(&wire);
    run_to_completion(seed ^ 0x1626, &clock, async move {
        let default_builder_client = base_openai_https(&wire_run, model, false)?;
        let (agent, _events) = CodexBuilder::new(default_builder_client, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .build()
            .map_err(|err| format!("default builder build: {err}"))?;
        let _ = run_turn(&agent, "default builder", "rs-def-builder").await?;

        let env = SimGateEnv::new(&format!("codex-rs-def-{seed}"))?;
        let default_harness_client = base_openai_https(&wire_run, model, false)?;
        let runtime = Nanocode::builder(crate::context())
            .runner_management(false)
            .without_cua()
            .gates(Arc::clone(&env.facts))
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .openai(CodexHarness::new(default_harness_client).direct_tools_for(|_| true))
            .build()
            .map_err(|err| format!("default harness runtime: {err}"))?;
        let (agent, _events) = runtime
            .spawn()
            .harness_model(ModelSelection::new(HarnessFamily::Codex, model.as_str()))
            .build()
            .await
            .map_err(|err| format!("default harness agent: {err}"))?;
        let _ = run_turn(&agent, "default harness", "rs-def-harness").await?;
        agent.shutdown().await.map_err(|err| err.to_string())?;

        let custom_model = Model::Custom(CustomModel::new("custom-codex-summary-model"));
        let custom_client = base_openai_https(&wire_run, custom_model, false)?;
        let (agent, _events) = CodexBuilder::new(custom_client, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .build()
            .map_err(|err| format!("custom builder build: {err}"))?;
        let _ = run_turn(&agent, "custom default", "rs-custom-def").await?;

        let openai_opt_in = OpenAi::builder(OpenAiAuth::api_key("sk-sim"))
            .api_base_url(API_BASE)
            .transport(ResponsesTransport::Https)
            .model(model)
            .store(false)
            .websocket_warmup(false)
            .reasoning_summary(ReasoningSummary::Concise)
            .host_transport(ArcSimWire(Arc::clone(&wire_run)))
            .build()
            .map_err(|err| format!("openai opt-in build: {err}"))?;
        let (agent, _events) = CodexBuilder::new(openai_opt_in, crate::context())
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .build()
            .map_err(|err| format!("openai opt-in agent: {err}"))?;
        let _ = run_turn(&agent, "openai opt-in", "rs-openai-opt").await?;

        for summary in modes {
            let client = base_openai_https(&wire_run, model, false)?;
            let (agent, _events) = CodexBuilder::new(client, crate::context())
                .workspace(sim_workspace())
                .tools(direct_empty_tools())
                .reasoning_summary(summary)
                .build()
                .map_err(|err| format!("opt-in builder build: {err}"))?;
            let _ = run_turn(&agent, "builder opt-in", "rs-builder-opt").await?;
        }

        for (idx, summary) in modes.into_iter().enumerate() {
            let env = SimGateEnv::new(&format!("codex-rs-opt-{seed}-{idx}"))?;
            let client = base_openai_https(&wire_run, model, false)?;
            let runtime = Nanocode::builder(crate::context())
                .runner_management(false)
                .without_cua()
                .gates(Arc::clone(&env.facts))
                .workspace(sim_workspace())
                .tools(direct_empty_tools())
                .openai(
                    CodexHarness::new(client)
                        .direct_tools_for(|_| true)
                        .reasoning_summary(summary),
                )
                .build()
                .map_err(|err| format!("opt-in harness runtime: {err}"))?;
            let (agent, _events) = runtime
                .spawn()
                .harness_model(ModelSelection::new(HarnessFamily::Codex, model.as_str()))
                .build()
                .await
                .map_err(|err| format!("opt-in harness agent: {err}"))?;
            let _ = run_turn(&agent, "harness opt-in", "rs-harness-opt").await?;
            agent.shutdown().await.map_err(|err| err.to_string())?;
        }
        Ok(())
    })?;

    let reqs = wire.http_requests();
    if reqs.len() != total_requests {
        return Err(format!(
            "codex_reasoning_summary_dropped: expected {total_requests} requests, got {}",
            reqs.len()
        ));
    }
    let mut expected: Vec<Option<&str>> = vec![None, None, Some("auto"), Some("concise")];
    for summary in modes {
        expected.push(Some(summary.as_str()));
    }
    for summary in modes {
        expected.push(Some(summary.as_str()));
    }
    for (index, (req, want)) in reqs.iter().zip(expected).enumerate() {
        let got = req.json.pointer("/reasoning/summary").and_then(Value::as_str);
        if got != want {
            return Err(format!(
                "codex_reasoning_summary_dropped: request {index} for {model} expected reasoning.summary={want:?}, got {got:?}"
            ));
        }
        feed_bytes(digest, req.body.as_bytes());
    }
    stats.codex_checks += 1;
    Ok(())
}

fn check_reasoning_summary_parts_distinct(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    let clock = Clock::new();
    let wire = SimWire::new(Arc::clone(&clock));
    let response_id = format!("resp_rs_parts_{seed}");
    let rs_one = format!("rs_one_{seed}");
    let rs_two = format!("rs_two_{seed}");
    let part0_a = "**Checking ";
    let part0_b = "A-seat cases**";
    let part0 = format!("{part0_a}{part0_b}");
    let part1 = "**Reading the next section**";
    let part2 = "**Checking candidate orderings**";
    let part_two_item = "**Confirming final answer**";
    wire.push_http(HttpPlan::ResponsesEvents(vec![
        json!({ "type": "response.created", "response": {
            "id": response_id,
            "model": (seed % 4 == 0).then_some("provider-snapshot")
        }}),
        json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": { "type": "reasoning", "id": rs_one, "summary": [] }
        }),
        json!({
            "type": "response.reasoning_summary_part.added",
            "output_index": 0,
            "item_id": rs_one,
            "summary_index": 0,
            "part": { "type": "summary_text", "text": "" }
        }),
        json!({
            "type": "response.reasoning_summary_text.delta",
            "output_index": 0,
            "item_id": rs_one,
            "summary_index": 0,
            "delta": part0_a
        }),
        json!({
            "type": "response.reasoning_summary_text.delta",
            "output_index": 0,
            "item_id": rs_one,
            "summary_index": 0,
            "delta": part0_b
        }),
        json!({
            "type": "response.reasoning_summary_text.done",
            "output_index": 0,
            "item_id": rs_one,
            "summary_index": 0,
            "text": part0
        }),
        json!({
            "type": "response.reasoning_summary_part.added",
            "output_index": 0,
            "item_id": rs_one,
            "summary_index": 1,
            "part": { "type": "summary_text", "text": "" }
        }),
        json!({
            "type": "response.reasoning_summary_text.delta",
            "output_index": 0,
            "item_id": rs_one,
            "summary_index": 1,
            "delta": part1
        }),
        json!({
            "type": "response.reasoning_summary_text.done",
            "output_index": 0,
            "item_id": rs_one,
            "summary_index": 1,
            "text": part1
        }),
        json!({
            "type": "response.reasoning_summary_part.added",
            "output_index": 0,
            "item_id": rs_one,
            "summary_index": 2,
            "part": { "type": "summary_text", "text": "" }
        }),
        json!({
            "type": "response.reasoning_summary.delta",
            "output_index": 0,
            "item_id": rs_one,
            "delta": part2
        }),
        json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "reasoning",
                "id": rs_one,
                "summary": [
                    { "type": "summary_text", "text": part0 },
                    { "type": "summary_text", "text": part1 },
                    { "type": "summary_text", "text": part2 }
                ]
            }
        }),
        json!({
            "type": "response.output_item.added",
            "output_index": 1,
            "item": { "type": "reasoning", "id": rs_two, "summary": [] }
        }),
        json!({
            "type": "response.reasoning_summary_part.added",
            "output_index": 1,
            "item_id": rs_two,
            "summary_index": 0,
            "part": { "type": "summary_text", "text": "" }
        }),
        json!({
            "type": "response.reasoning_summary_text.delta",
            "output_index": 1,
            "item_id": rs_two,
            "summary_index": 0,
            "delta": part_two_item
        }),
        json!({
            "type": "response.output_item.done",
            "output_index": 1,
            "item": {
                "type": "reasoning",
                "id": rs_two,
                "summary": [{ "type": "summary_text", "text": part_two_item }]
            }
        }),
        json!({
            "type": "response.output_item.done",
            "output_index": 2,
            "item": {
                "type": "message",
                "id": format!("msg_{response_id}"),
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "done-parts" }]
            }
        }),
        json!({
            "type": "response.completed",
            "response": {
                "id": response_id,
                "model": (seed % 4 == 2).then_some("provider-snapshot"),
                "status": "completed",
                "output": [],
                "usage": { "input_tokens": 12, "output_tokens": 6, "total_tokens": 18 }
            }
        }),
    ]));

    let wire_run = Arc::clone(&wire);
    let parts = run_to_completion(seed ^ 0x1627, &clock, async move {
        let env = SimGateEnv::new(&format!("codex-rs-parts-{seed}"))?;
        let client = base_openai_https(&wire_run, Model::Sol, false)?;
        let runtime = Nanocode::builder(crate::context())
            .runner_management(false)
            .without_cua()
            .gates(Arc::clone(&env.facts))
            .workspace(sim_workspace())
            .tools(direct_empty_tools())
            .openai(
                CodexHarness::new(client)
                    .direct_tools_for(|_| true)
                    .reasoning_summary(ReasoningSummary::Auto),
            )
            .build()
            .map_err(|err| format!("parts harness runtime: {err}"))?;
        let (agent, mut events) = runtime
            .spawn()
            .harness_model(ModelSelection::new(HarnessFamily::Codex, Model::Sol.as_str()))
            .build()
            .await
            .map_err(|err| format!("parts harness agent: {err}"))?;
        let reply = run_turn(&agent, "multi-part reasoning", "rs-parts").await?;
        agent.shutdown().await.map_err(|err| err.to_string())?;
        if reply != "done-parts" {
            return Err(format!("unexpected reply: {reply}"));
        }
        let mut grouped: Vec<(Option<String>, String)> = Vec::new();
        let mut completed = false;
        while let Some(event) = events.try_recv() {
            if event.kind == AgentEventKind::ModelCallCompleted {
                let payload: Value = event.decode_payload().map_err(|err| err.to_string())?;
                let reported = event
                    .model_call_reported_model()
                    .map_err(|err| err.to_string())?;
                let expected = (seed % 2 == 0).then_some("provider-snapshot");
                if payload["model"] != Model::Sol.as_str()
                    || reported.as_deref() != expected
                    || payload.get("reported_model").is_some() != expected.is_some()
                {
                    return Err(format!("codex_reported_model_dropped: {payload}"));
                }
                completed = true;
            }
            if event.kind != AgentEventKind::ReasoningSummaryDelta {
                continue;
            }
            let delta = event
                .text_delta()
                .ok_or_else(|| "reasoning summary delta missing text_delta".to_owned())?
                .map_err(|err| format!("decode reasoning summary delta: {err}"))?;
            let id = delta.item_id.map(std::borrow::Cow::into_owned);
            match grouped.last_mut() {
                Some((last_id, text)) if *last_id == id => text.push_str(&delta.text),
                _ => grouped.push((id, delta.text.into_owned())),
            }
        }
        if !completed {
            return Err("missing model.call.completed".to_owned());
        }
        Ok(grouped)
    })?;

    let expected = vec![
        (Some(format!("{rs_one}:summary:0")), part0),
        (Some(format!("{rs_one}:summary:1")), part1.to_owned()),
        (Some(format!("{rs_one}:summary:2")), part2.to_owned()),
        (Some(format!("{rs_two}:summary:0")), part_two_item.to_owned()),
    ];
    if parts != expected {
        return Err(format!(
            "codex_reasoning_summary_part_id_dropped: live reasoning summary parts mismatched: expected {expected:?}, got {parts:?}"
        ));
    }
    for (id, text) in &parts {
        if let Some(id) = id {
            feed_bytes(digest, id.as_bytes());
        }
        feed_bytes(digest, text.as_bytes());
    }
    stats.codex_checks += 1;
    Ok(())
}
