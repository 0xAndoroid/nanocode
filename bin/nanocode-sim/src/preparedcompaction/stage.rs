use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Agent, AgentEvents, ClaudeClient, ClaudeModel, Nanocode, PromptRequest, Thinking, Tools,
    TurnControl, TurnResult,
    claude::{
        ServerToolDefinition,
        durability::ClaudeExtract,
        transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    },
};
use nanocode_durability_core::{StoreError, StoreFuture};
use nanocode_gatelog::{
    ChunkKey, ChunkSink, Codec, Encoded, GateError, GateStore, Hash, Head, LiveSink, MemoryGates,
    Session as GateSession, SnapshotRows, SnapshotSink, ThinkingRetention, Tip,
};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_http::types::StatusCode;
use nanocode_platform::sleep;
use nanocode_sync::{Atom, Budget, Signal, Slot};
use nanocode_types_core::events::AgentEventKind;
use serde_json::{Value, json};

use crate::{
    executor::Clock,
    rng::Rng,
    sqlstore::SimSql,
    steercarry::{HELD_IMAGE, event_stream, json_headers},
};

pub(super) type Checked<T = ()> = Result<T, String>;

pub(super) const SESSION: &str = "0190f5a2-7c1e-7000-8000-00000e1ac0de";
pub(super) const FALLBACK_MODEL: &str = "claude-opus-4-8";
pub(super) const SPENT: u64 = 7_777;
pub(super) const REST: Duration = Duration::from_secs(1);
const BASE_URL: &str = "http://model.sim/v1";
const CUE: &str = "Your task is to create a detailed summary of the conversation so far";
const TURN_TOKENS: u64 = 100;
const BOUND: u64 = 16_384;
const PROBE: &str = "probe";
const BILLING: &str = "x-anthropic-billing-header:";
const AUDIT: &str = "mcp__ledger__audit";

pub(super) const HOLD: &str = "HOLD";
pub(super) const REFUSE: &str = "REFUSE";
pub(super) const UNSIGNED: &str = "UNSIGNED";
pub(super) const RELEASE: &str = "RELEASE";
pub(super) const HUGE: &str = "HUGE";
pub(super) const EXHAUST: &str = "EXHAUST";
pub(super) const SLOW: &str = "SLOW";
pub(super) const SLOWED: Duration = Duration::from_secs(4);
pub(super) const TOO_LONG: &str = "prompt is too long: 250000 tokens > 200000 maximum";
pub(super) const TOOLS: &str = "TOOLS:";
pub(super) const BATCHES: &str = "BATCHES:";
pub(super) const SEARCH: &str = "SEARCH";
const OVERSIZED: u64 = 5_000;
pub(super) const SIZE: &str = "SIZE:";

pub(super) fn marks(text: &str) -> Vec<String> {
    text.split("@@")
        .skip(1)
        .step_by(2)
        .map(str::to_owned)
        .collect()
}

fn directive(text: &str, name: &str) -> Option<u64> {
    let (_, rest) = text.split_once(name)?;
    let digits = rest
        .find(|character: char| !character.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..digits].parse().ok()
}

pub(super) struct Gate(Atom<Arc<Signal>>);

impl Gate {
    pub(super) fn new() -> Self {
        let gate = Self(Atom::new(Arc::new(Signal::new())));
        gate.open();
        gate
    }

    pub(super) fn close(&self) {
        self.0.set(Arc::new(Signal::new()));
    }

    pub(super) fn open(&self) {
        self.0.get().fire();
    }

    pub(super) async fn passed(&self) {
        let gate: Arc<Signal> = Arc::clone(&self.0.get());
        gate.wait().await;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Answer {
    Good,
    Refused,
    Broken,
    CutOnce,
    Hangs,
}

#[derive(Clone)]
pub(super) struct Call {
    pub(super) body: Arc<str>,
    pub(super) summary: bool,
    oauth: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Identity {
    pub(super) oauth: bool,
    pub(super) billing: bool,
    pub(super) metadata: String,
}

impl Call {
    fn identity(&self) -> Identity {
        let body: Value = serde_json::from_str(&self.body).unwrap_or(Value::Null);
        Identity {
            oauth: self.oauth,
            billing: body["system"].to_string().contains(BILLING),
            metadata: body["metadata"].to_string(),
        }
    }
}

pub(super) struct Wire {
    pub(super) calls: Atom<Vec<Call>>,
    pub(super) answer: Atom<Answer>,
    pub(super) summary: Gate,
    pub(super) stop: Slot<TurnControl>,
    pub(super) tools: Gate,
    pub(super) hangs: AtomicBool,
    pub(super) down: AtomicBool,
    pub(super) paid: AtomicU64,
    pub(super) oversized_batches: AtomicU64,
    pub(super) exhausts: AtomicU64,
    pub(super) too_long: AtomicU64,
    pub(super) images: AtomicBool,
    unsigned: AtomicBool,
    server: bool,
}

impl Wire {
    pub(super) fn new(server: bool) -> Arc<Self> {
        Arc::new(Self {
            calls: Atom::new(Vec::new()),
            answer: Atom::new(Answer::Good),
            summary: Gate::new(),
            stop: Slot::default(),
            tools: Gate::new(),
            hangs: AtomicBool::new(false),
            down: AtomicBool::new(false),
            paid: AtomicU64::new(0),
            oversized_batches: AtomicU64::new(0),
            exhausts: AtomicU64::new(0),
            too_long: AtomicU64::new(0),
            images: AtomicBool::new(false),
            unsigned: AtomicBool::new(false),
            server,
        })
    }

    pub(super) fn sent(&self, summary: bool) -> Vec<Arc<str>> {
        self.calls.read(|calls| {
            calls
                .iter()
                .filter(|call| call.summary == summary)
                .map(|call| Arc::clone(&call.body))
                .collect()
        })
    }

    pub(super) fn identity(&self, summary: bool) -> Checked<Identity> {
        self.calls
            .read(|calls| {
                calls
                    .iter()
                    .rfind(|call| call.summary == summary)
                    .map(Call::identity)
            })
            .ok_or_else(|| format!("no request was sent (summary {summary})"))
    }

    pub(super) fn last(&self, summary: bool) -> Checked<Arc<str>> {
        self.sent(summary)
            .pop()
            .ok_or_else(|| format!("no request was sent (summary {summary})"))
    }
}

struct Prompted {
    text: String,
    mark: String,
    rounds: usize,
}

fn prompted(body: &Value) -> Option<Prompted> {
    let messages = body["messages"].as_array()?;
    let text = |message: &Value| {
        let text = match &message["content"] {
            Value::String(text) => text.clone(),
            content => content
                .as_array()?
                .iter()
                .filter_map(|block| block["text"].as_str())
                .collect(),
        };
        (message["role"] == "user" && text.contains("@@p")).then_some(text)
    };
    let (at, text) = messages
        .iter()
        .enumerate()
        .rev()
        .find_map(|(at, message)| text(message).map(|text| (at, text)))?;
    let mark = marks(&text)
        .into_iter()
        .rev()
        .find(|mark| mark.starts_with('p'))?;
    let rounds = messages[at..]
        .iter()
        .filter(|message| message["role"] == "assistant")
        .count();
    Some(Prompted { text, mark, rounds })
}

fn stream(events: &[Value]) -> String {
    events
        .iter()
        .map(|event| {
            let name = event["type"].as_str().unwrap_or_default();
            format!("event: {name}\ndata: {event}\n\n")
        })
        .collect()
}

fn started(model: &str, id: &str, input: u64) -> Value {
    json!({"type": "message_start", "message": {
        "id": format!("msg_{id}"), "type": "message", "role": "assistant", "model": model,
        "content": [], "stop_reason": null, "stop_sequence": null,
        "usage": {"input_tokens": input, "output_tokens": 0},
    }})
}

fn message(model: &str, id: &str, input: u64, blocks: &[Value], stop: &str) -> String {
    let mut events = vec![started(model, id, input)];
    for (index, block) in blocks.iter().enumerate() {
        let (start, deltas) = match block["type"].as_str() {
            Some("text") => (
                json!({"type": "text", "text": ""}),
                vec![json!({"type": "text_delta", "text": block["text"]})],
            ),
            Some("thinking") => (
                json!({"type": "thinking", "thinking": "", "signature": ""}),
                vec![
                    json!({"type": "thinking_delta", "thinking": block["thinking"]}),
                    json!({"type": "signature_delta", "signature": block["signature"]}),
                ],
            ),
            Some("tool_use" | "server_tool_use") => (
                json!({"type": block["type"], "id": block["id"], "name": block["name"], "input": {}}),
                vec![
                    json!({"type": "input_json_delta", "partial_json": block["input"].to_string()}),
                ],
            ),
            _ => (block.clone(), Vec::new()),
        };
        events.push(json!({"type": "content_block_start", "index": index, "content_block": start}));
        events.extend(
            deltas.into_iter().map(
                |delta| json!({"type": "content_block_delta", "index": index, "delta": delta}),
            ),
        );
        events.push(json!({"type": "content_block_stop", "index": index}));
    }
    let details = match stop {
        "refusal" => json!({"type": "refusal", "category": "cyber"}),
        _ => Value::Null,
    };
    events.push(json!({"type": "message_delta", "delta": {
        "stop_reason": stop, "stop_sequence": null, "stop_details": details,
    }, "usage": {"output_tokens": 1}}));
    events.push(json!({"type": "message_stop"}));
    stream(&events)
}

fn streamed(sse: String, hangs: bool) -> HttpResponse {
    let mut sent = Some(sse.into_bytes());
    HttpResponse::new(
        StatusCode::OK,
        event_stream(),
        Box::pin(nanocode_sync::stream::unfold(
            sent.take(),
            move |sent| async move {
                match sent {
                    Some(sent) => Some((Ok(sent), None)),
                    None if hangs => std::future::pending().await,
                    None => None,
                }
            },
        )),
    )
}

fn orphaned(body: &Value) -> bool {
    let mut called = Vec::new();
    body["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| message["content"].as_array())
        .flatten()
        .any(|block| match block["type"].as_str() {
            Some("server_tool_use") => {
                called.push(&block["id"]);
                false
            }
            Some("web_search_tool_result") => !called.contains(&&block["tool_use_id"]),
            _ => false,
        })
}

fn invalid(text: &str) -> HttpResponse {
    failed(StatusCode::BAD_REQUEST, "invalid_request_error", text)
}

fn failed(status: StatusCode, kind: &str, text: &str) -> HttpResponse {
    let error = json!({"type": "error", "error": {"type": kind, "message": text}});
    HttpResponse::new(
        status,
        json_headers(),
        Box::pin(nanocode_sync::stream::once(async move {
            Ok(error.to_string().into_bytes())
        })),
    )
}

impl Wire {
    async fn summarize(&self, body: &Value, model: &str) -> HttpResponse {
        let server = body["compaction"]["type"] == "summarize";
        if server && !self.server {
            return invalid("compaction parameter is not supported");
        }
        self.summary.passed().await;
        if let Some(turn) = self.stop.take() {
            crate::mocks::stop(turn);
        }
        let id = format!("sum{}", self.paid.fetch_add(1, Ordering::SeqCst));
        match *self.answer.get() {
            Answer::Good if server => {
                let block =
                    json!({"type": "compaction", "content": "@@sum@@", "signature": "signed"});
                streamed(message(model, &id, SPENT, &[block], "compaction"), false)
            }
            Answer::Good => {
                let text = json!({"type": "text", "text": "<summary>@@sum@@</summary>"});
                streamed(message(model, &id, SPENT, &[text], "end_turn"), false)
            }
            Answer::Refused => streamed(message(model, &id, SPENT, &[], "refusal"), false),
            Answer::Broken => {
                let error = json!({"type": "error", "error": {
                    "type": "invalid_request_error", "message": "the summary broke",
                }});
                streamed(stream(&[started(model, &id, SPENT), error]), false)
            }
            Answer::CutOnce => {
                self.answer.set(Answer::Good);
                streamed(stream(&[started(model, &id, SPENT)]), false)
            }
            Answer::Hangs => streamed(stream(&[started(model, &id, SPENT)]), true),
        }
    }

    async fn answer(&self, body: &Value, model: &str) -> HttpResponse {
        if self.hangs.load(Ordering::Acquire) {
            return std::future::pending().await;
        }
        if self.down.load(Ordering::Acquire) {
            return failed(StatusCode::SERVICE_UNAVAILABLE, "api_error", "down");
        }
        if orphaned(body) {
            return invalid("unexpected web_search_tool_result: no server_tool_use before it");
        }
        let last = marks(&body["messages"].to_string())
            .pop()
            .unwrap_or_default();
        let left = self
            .oversized_batches
            .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                left.checked_sub(1)
            });
        if let Ok(left) = left {
            let call = json!({"type": "tool_use", "id": format!("toolu_big_{left}"), "name": PROBE, "input": {}});
            return streamed(message(model, &last, OVERSIZED, &[call], "tool_use"), false);
        }
        let prompt = prompted(body);
        let asked = |name: &str| {
            prompt
                .as_ref()
                .is_some_and(|prompt| prompt.rounds == 0 && prompt.text.contains(name))
        };
        if asked(HOLD) {
            return std::future::pending().await;
        }
        if asked(UNSIGNED) && !self.unsigned.swap(true, Ordering::AcqRel) {
            return invalid("Invalid `signature` in `thinking` block");
        }
        if asked(SLOW) {
            sleep(SLOWED).await;
        }
        let too_long = self
            .too_long
            .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                left.checked_sub(1)
            })
            .is_ok();
        if too_long || asked(HUGE) {
            return invalid(TOO_LONG);
        }
        let exhausts = self
            .exhausts
            .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                left.checked_sub(1)
            })
            .is_ok();
        if exhausts || asked(EXHAUST) {
            let cut = json!({"type": "text", "text": "@@cut@@"});
            let stop = "model_context_window_exceeded";
            return streamed(message(model, &last, TURN_TOKENS, &[cut], stop), false);
        }
        if asked(REFUSE) && model != FALLBACK_MODEL {
            return streamed(message(model, &last, TURN_TOKENS, &[], "refusal"), false);
        }
        if asked(RELEASE) {
            self.summary.open();
            sleep(REST).await;
        }
        if let Some(prompt) = prompt
            .as_ref()
            .filter(|prompt| prompt.text.contains(SEARCH))
        {
            let mark = &prompt.mark;
            let search = format!("srvtoolu_{mark}");
            let sent = body["messages"].to_string();
            if !sent.contains(&search) {
                let call = json!({"type": "server_tool_use", "id": search, "name": "web_search", "input": {"query": format!("@@s-{mark}@@")}});
                return streamed(
                    message(model, &last, TURN_TOKENS, &[call], "pause_turn"),
                    false,
                );
            }
            if !sent.contains(&format!("toolu_{mark}_0")) {
                let blocks = [
                    json!({"type": "web_search_tool_result", "tool_use_id": search, "content": []}),
                    json!({"type": "text", "text": format!("@@f-{mark}@@")}),
                    json!({"type": "tool_use", "id": format!("toolu_{mark}_0"), "name": PROBE, "input": {"mark": format!("@@c-{mark}-0@@")}}),
                ];
                let input = directive(&prompt.text, SIZE).unwrap_or(TURN_TOKENS);
                return streamed(message(model, &last, input, &blocks, "tool_use"), false);
            }
        }
        let size = prompt
            .as_ref()
            .and_then(|prompt| directive(&prompt.text, SIZE));
        let input = size.unwrap_or(TURN_TOKENS);
        let calls = prompt
            .as_ref()
            .filter(|prompt| {
                prompt.rounds as u64 <= directive(&prompt.text, BATCHES).unwrap_or_default()
            })
            .and_then(|prompt| {
                let calls = directive(&prompt.text, TOOLS)?;
                let first = prompt.rounds as u64 * calls;
                Some((&prompt.mark, first..first + calls))
            });
        let (blocks, stop) = match calls {
            Some((mark, calls)) => {
                let thinking = json!({"type": "thinking", "thinking": format!("plan {mark}"), "signature": format!("sig-{mark}")});
                let calls = calls.map(|call| {
                    json!({"type": "tool_use", "id": format!("toolu_{mark}_{call}"), "name": PROBE, "input": {"mark": format!("@@c-{mark}-{call}@@")}})
                });
                (std::iter::once(thinking).chain(calls).collect(), "tool_use")
            }
            None => (
                vec![json!({"type": "text", "text": format!("@@re-{last}@@")})],
                "end_turn",
            ),
        };
        streamed(message(model, &last, input, &blocks, stop), false)
    }
}

struct Transport(Arc<Wire>);

impl HttpTransport for Transport {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let text: Arc<str> = Arc::from(request.body.as_str());
            let oauth = request
                .headers
                .get("anthropic-beta")
                .and_then(|beta| beta.to_str().ok())
                .is_some_and(|beta| beta.contains("oauth"));
            drop(request);
            let body: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
            let summary = body.get("compaction").is_some() || text.contains(CUE);
            self.0.calls.update(|calls| {
                calls.push(Call {
                    body: Arc::clone(&text),
                    summary,
                    oauth,
                });
            });
            let model = body["model"].as_str().unwrap_or_default();
            Ok(match summary {
                true => self.0.summarize(&body, model).await,
                false => self.0.answer(&body, model).await,
            })
        })
    }
}

struct Probe(Arc<Wire>);

impl nanocode::FunctionHandler for Probe {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            self.0.tools.passed().await;
            if self.0.images.load(Ordering::Acquire) {
                let image =
                    json!({"type": "input_image", "image_url": HELD_IMAGE, "detail": "auto"});
                return Ok(json!({"content": [image]}));
            }
            let mark = input["mark"].as_str().unwrap_or_default();
            Ok(Value::String(mark.replacen("@@c-", "@@r-", 1)))
        })
    }
}

struct ExternalEffects;

impl nanocode_gates::Tools for ExternalEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

pub(super) struct PacedGates {
    inner: MemoryGates,
    pace: Atom<Option<Rng>>,
    pub(super) lost: AtomicBool,
    snapshots: bool,
}

impl GateStore for PacedGates {
    fn keeps_snapshots(&self) -> bool {
        self.snapshots
    }

    fn put_snapshot<'a>(
        &'a self,
        session: &'a GateSession,
        body: &'a [u8],
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.inner.put_snapshot(session, body)
    }

    fn snapshot<'a>(
        &'a self,
        session: &'a GateSession,
    ) -> StoreFuture<'a, Result<Option<Vec<u8>>, StoreError>> {
        self.inner.snapshot(session)
    }

    fn put_snapshot_rows<'a>(
        &'a self,
        session: &'a GateSession,
        write: SnapshotRows<'a>,
    ) -> StoreFuture<'a, Result<bool, StoreError>> {
        self.inner.put_snapshot_rows(session, write)
    }

    fn snapshot_rows<'a>(
        &'a self,
        session: &'a GateSession,
        sink: &'a mut dyn SnapshotSink,
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.inner.snapshot_rows(session, sink)
    }

    fn claim<'a>(&'a self, session: &'a GateSession) -> StoreFuture<'a, Result<Head, StoreError>> {
        self.inner.claim(session)
    }

    fn tip<'a>(
        &'a self,
        session: &'a GateSession,
    ) -> StoreFuture<'a, Result<Option<Tip>, StoreError>> {
        Box::pin(async move {
            match self.lost.load(Ordering::Acquire) {
                true => Err(StoreError::Backend("the store is gone".to_owned())),
                false => self.inner.tip(session).await,
            }
        })
    }

    fn append<'a>(
        &'a self,
        session: &'a GateSession,
        head: Head,
        gate: &'a Encoded,
    ) -> StoreFuture<'a, Result<Head, GateError>> {
        Box::pin(async move {
            let wait = self
                .pace
                .update(|pace| pace.as_mut().map(|pace| pace.range(1, 9)));
            if let Some(wait) = wait {
                sleep(Duration::from_millis(wait)).await;
            }
            match self.lost.load(Ordering::Acquire) {
                true => Err(GateError::Uncertain),
                false => self.inner.append(session, head, gate).await,
            }
        })
    }

    fn live<'a>(
        &'a self,
        session: &'a GateSession,
        sink: &'a mut dyn LiveSink,
    ) -> StoreFuture<'a, Result<Head, StoreError>> {
        self.inner.live(session, sink)
    }

    fn chunks<'a>(
        &'a self,
        session: &'a GateSession,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Store {
    Gates,
    Sql,
    Bounded,
    Snapshots,
}

pub(super) enum Medium {
    Gates(Arc<PacedGates>),
    Sql(SimSql, Budget),
}

impl Medium {
    pub(super) fn new(store: Store, seed: u64, clock: &Arc<Clock>, pace: Option<Rng>) -> Self {
        match store {
            Store::Gates | Store::Snapshots => Self::Gates(Arc::new(PacedGates {
                inner: MemoryGates::new(),
                pace: Atom::new(pace),
                lost: AtomicBool::new(false),
                snapshots: store == Store::Snapshots,
            })),
            Store::Sql => Self::Sql(SimSql::open(seed, clock), Budget::unbounded()),
            Store::Bounded => Self::Sql(SimSql::open(seed, clock), Budget::bounded(BOUND)),
        }
    }

    pub(super) fn gates(&self) -> Checked<&Arc<PacedGates>> {
        match self {
            Self::Gates(gates) => Ok(gates),
            Self::Sql(..) => Err("the case needs a gate log".to_owned()),
        }
    }
}

pub(super) fn facts(gates: &Arc<PacedGates>) -> Arc<GateFacts> {
    Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(gates) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(ClaudeExtract::new(Vec::new())),
        tools: Arc::new(ExternalEffects),
        workspace: None,
    }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Login {
    Key,
    Plan(&'static str),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Options {
    pub(super) model: ClaudeModel,
    pub(super) instructions: &'static str,
    pub(super) project: Option<&'static str>,
    pub(super) thinking: Thinking,
    pub(super) audit: bool,
    pub(super) login: Login,
    pub(super) searches: bool,
    pub(super) window: Option<u64>,
    pub(super) user_settings: Option<bool>,
    pub(super) fallback: nanocode::claude::RefusalFallbackScope,
    pub(super) diagnostics: bool,
}

pub(super) struct Session {
    pub(super) agent: Agent,
    events: AgentEvents,
    runtime: Nanocode,
    facts: Option<Arc<GateFacts>>,
}

pub(super) async fn open(
    wire: &Arc<Wire>,
    medium: &Medium,
    options: Options,
    fresh: bool,
) -> Checked<Session> {
    open_with_hook(wire, medium, options, fresh, None).await
}

pub(super) async fn open_with_hook(
    wire: &Arc<Wire>,
    medium: &Medium,
    options: Options,
    fresh: bool,
    hook: Option<Arc<dyn nanocode::claude::ClaudeToolHooks>>,
) -> Checked<Session> {
    let tool = |name: &str, about: &str| {
        nanocode::FunctionTool::new(
            name,
            about,
            json!({"type": "object", "properties": {"mark": {"type": "string"}}}),
            Arc::new(Probe(Arc::clone(wire))),
        )
        .content_results(true)
    };
    let tools = Tools::builder()
        .without_defaults()
        .tool(tool(PROBE, "Probe the ledger"));
    let tools = match options.audit {
        true => tools.tool(tool(AUDIT, "Audit the ledger")),
        false => tools,
    }
    .build()
    .map_err(|error| format!("tools: {error}"))?;
    let context = Arc::new(nanocode_home::SessionContext::new(
        std::env::temp_dir(),
        nanocode_home::SessionSettings {
            load_project_instructions: Some(false),
            load_user_settings: options.user_settings,
            ..nanocode_home::SessionSettings::default()
        },
        Vec::new(),
        nanocode_home::SessionShell::Disabled,
        None,
    ));
    let builder = Nanocode::builder(context)
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .instructions(options.instructions)
        .tools(tools);
    let mut held = None;
    let builder = match medium {
        Medium::Gates(gates) => builder.gates(Arc::clone(held.insert(facts(gates)))),
        Medium::Sql(kv, budget) => builder.durability(
            nanocode::session_store(kv.store())
                .map_err(|error| format!("session store: {error}"))?
                .with_memory_budget(budget.clone()),
        ),
    };
    let client = ClaudeClient::messages_api(
        BASE_URL,
        "sk-sim",
        Duration::from_secs(10),
        Duration::from_secs(600),
    )
    .map_err(|error| format!("claude client: {error}"))?
    .with_transport(Transport(Arc::clone(wire)));
    let client = match options.login {
        Login::Key => client,
        Login::Plan(account) => client
            .subscription_compatibility()
            .with_subscription_identity(nanocode::claude::SubscriptionIdentity {
                account_uuid: Some(account.to_owned()),
                ..nanocode::claude::SubscriptionIdentity::default()
            }),
    };
    let claude = nanocode::ClaudeHarness::new(client)
        .direct_tools_for(|_| true)
        .configure(move |builder| {
            let builder = builder.refusal_fallback_scope(options.fallback);
            let builder = match options.diagnostics {
                true => builder.message_diagnostics(),
                false => builder,
            };
            let builder = match options.window {
                Some(window) => builder.context_window_tokens(window),
                None => builder,
            };
            let builder = match options.project {
                Some(project) => builder.environment(
                    nanocode::claude::ClaudeEnvironment::new().project_instructions(project),
                ),
                None => builder,
            };
            let builder = match &hook {
                Some(hook) => builder.tool_hooks(Arc::clone(hook)),
                None => builder,
            };
            Ok(match options.searches {
                true => builder.server_tool(ServerToolDefinition::web_search_basic(5)),
                false => builder,
            })
        });
    let runtime = builder
        .claude(claude)
        .build()
        .map_err(|error| format!("runtime: {error}"))?;
    let (agent, events) = match medium {
        Medium::Sql(..) if !fresh => runtime.open_session(SESSION).await,
        Medium::Gates(_) | Medium::Sql(..) => {
            runtime
                .spawn()
                .session_id(SESSION)
                .backend::<nanocode::Claude>()
                .model(options.model)
                .thinking(options.thinking)
                .build()
                .await
        }
    }
    .map_err(|error| format!("open: {error}"))?;
    if !fresh {
        agent
            .set_thinking(options.thinking)
            .await
            .map_err(|error| format!("set thinking: {error}"))?;
    }
    if let Some(facts) = held.as_ref().filter(|_| fresh) {
        facts
            .log(SESSION)
            .claim()
            .await
            .map_err(|error| format!("claim: {error}"))?;
    }
    Ok(Session {
        agent,
        events,
        runtime,
        facts: held,
    })
}

impl Session {
    pub(super) async fn begun(&self, id: &str, asks: &str) -> Checked<nanocode::Turn> {
        self.agent
            .prompt(PromptRequest::new(format!("@@{id}@@ {asks}")).request_id(id))
            .await
            .map_err(|error| format!("prompt {id}: {error}"))
    }

    pub(super) async fn turn(&self, id: &str, asks: &str) -> Checked<TurnResult> {
        self.begun(id, asks)
            .await?
            .result()
            .await
            .map_err(|error| format!("turn {id}: {error}"))
    }

    pub(super) async fn compact(&self) -> Checked<nanocode::compaction::CompactionTicket> {
        let ticket = self
            .agent
            .begin_compaction(None)
            .await
            .map_err(|error| format!("begin a compaction: {error}"))?
            .ok_or_else(|| "a session with history had nothing to compact".to_owned())?;
        sleep(REST).await;
        Ok(ticket)
    }

    pub(super) fn seen(&mut self) -> Checked<Vec<Value>> {
        let mut seen = Vec::new();
        while let Some(Some(event)) =
            nanocode_sync::FutureExt::now_or_never(nanocode_sync::StreamExt::next(&mut self.events))
        {
            if matches!(
                event.kind,
                AgentEventKind::CompactionStarted | AgentEventKind::CompactionSettled
            ) {
                seen.push(
                    serde_json::from_str(event.payload.get())
                        .map_err(|error| format!("event: {error}"))?,
                );
            }
        }
        Ok(seen)
    }

    pub(super) async fn close(self) -> Checked {
        self.agent
            .flush()
            .await
            .map_err(|error| format!("flush: {error}"))?;
        if let Some(facts) = &self.facts {
            facts
                .log(SESSION)
                .ack()
                .await
                .map_err(|error| format!("ack: {error}"))?;
        }
        self.agent
            .shutdown()
            .await
            .map_err(|error| format!("shutdown agent: {error}"))?;
        self.runtime
            .shutdown()
            .await
            .map_err(|error| format!("shutdown runtime: {error}"))
    }
}
