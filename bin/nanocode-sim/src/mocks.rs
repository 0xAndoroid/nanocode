pub mod compaction;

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
    Agent, AgentEvents, ClaudeClient, Nanocode, NanocodeError, PromptRequest, Thinking, Tools,
    Turn, TurnControl,
    antigravity::GoogleBuilder,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    pi::{AnthropicEndpoint, OpenAiEndpoint, Pi, PiBuilder, PiExtract, PiHarness},
};
use nanocode_agent_core::events::AgentEventKind;
use nanocode_durability_core::{StoreError, StoreFuture};
use nanocode_gatelog::{
    ChunkKey, ChunkSink, Codec, Encoded, GateError, GateStore, Hash, Head, LiveSink, MemoryGates,
    Session, ThinkingRetention, Tip,
};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_http::types::{HeaderMap, HeaderValue, StatusCode, header};
use nanocode_sync::{Atom, FutureExt, Stream};
use serde_json::{Value, json};

use crate::{
    claudefacts,
    steercarry::{event_stream, json_headers},
};

pub const BASE_URL: &str = "http://model.sim/v1";
pub const ANTHROPIC_URL: &str = "https://api.anthropic.com";
pub const OPENAI_URL: &str = "https://api.openai.com/v1";
pub const GEMINI_URL: &str = "http://model.sim";
pub const CLAUDE_MODEL: &str = "claude-haiku-5-5";
pub const GEMINI_MODEL: &str = "gemini-4-neon";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Claude,
    Codex,
    Gemini,
    Pi,
}

pub enum WireResponse {
    Sse(String),
    SseWithId(String, &'static str),
    Rejected(Value),
    Status(StatusCode, Value),
    Limited {
        retry_after: Duration,
        error: Value,
    },
    Split {
        head: String,
        on_head: Box<dyn FnOnce() + Send>,
        tail: Pin<Box<dyn Future<Output = String> + Send>>,
    },
}

fn split_stream<E: Send + 'static>(
    head: String,
    on_head: Box<dyn FnOnce() + Send>,
    tail: Pin<Box<dyn Future<Output = String> + Send>>,
) -> Pin<Box<dyn Stream<Item = Result<Vec<u8>, E>> + Send>> {
    Box::pin(nanocode_sync::stream::unfold(
        (Some((head, on_head)), Some(tail)),
        |(head, tail)| async move {
            if let Some((head, on_head)) = head {
                on_head();
                return Some((Ok(head.into_bytes()), (None, tail)));
            }
            let tail = tail?.await;
            Some((Ok(tail.into_bytes()), (None, None)))
        },
    ))
}

impl WireResponse {
    fn into_claude(self) -> HttpResponse {
        match self {
            Self::Sse(sse) => claude_response(StatusCode::OK, event_stream(), sse),
            Self::SseWithId(sse, id) => {
                claude_response(StatusCode::OK, event_stream_with_id(id), sse)
            }
            Self::Rejected(error) => {
                claude_response(StatusCode::BAD_REQUEST, json_headers(), error.to_string())
            }
            Self::Status(status, error) => {
                claude_response(status, json_headers(), error.to_string())
            }
            Self::Limited { retry_after, error } => claude_response(
                StatusCode::TOO_MANY_REQUESTS,
                limited_headers(retry_after),
                error.to_string(),
            ),
            Self::Split {
                head,
                on_head,
                tail,
            } => HttpResponse::new(
                StatusCode::OK,
                event_stream(),
                split_stream(head, on_head, tail),
            ),
        }
    }

    fn into_http(self) -> nanocode::http::Response {
        match self {
            Self::Sse(sse) => http_response(StatusCode::OK, event_stream(), sse),
            Self::SseWithId(sse, id) => {
                http_response(StatusCode::OK, event_stream_with_id(id), sse)
            }
            Self::Rejected(error) => rejected(error),
            Self::Status(status, error) => http_response(status, json_headers(), error.to_string()),
            Self::Limited { retry_after, error } => http_response(
                StatusCode::TOO_MANY_REQUESTS,
                limited_headers(retry_after),
                error.to_string(),
            ),
            Self::Split {
                head,
                on_head,
                tail,
            } => nanocode::http::Response::new(
                StatusCode::OK,
                event_stream(),
                split_stream(head, on_head, tail),
            ),
        }
    }
}

#[derive(Clone)]
pub struct Scripted<F>(pub F);

pub const fn scripted<F, Fut>(f: F) -> Scripted<F>
where
    F: Fn(String, Vec<u8>) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = WireResponse> + Send + 'static,
{
    Scripted(f)
}

pub fn scripted_sync<F>(
    f: F,
) -> Scripted<impl Fn(String, Vec<u8>) -> std::future::Ready<WireResponse> + Send + Sync + 'static>
where
    F: Fn(String, Vec<u8>) -> WireResponse + Send + Sync + 'static,
{
    Scripted(move |url, body| std::future::ready(f(url, body)))
}

impl<F, Fut> HttpTransport for Scripted<F>
where
    F: Fn(String, Vec<u8>) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = WireResponse> + Send + 'static,
{
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        let url = request.endpoint;
        let body = request.body.into_bytes();
        let fut = (self.0)(url, body);
        Box::pin(async move { Ok(fut.await.into_claude()) })
    }
}

impl<F, Fut> nanocode::http::Sender for Scripted<F>
where
    F: Fn(String, Vec<u8>) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = WireResponse> + Send + 'static,
{
    fn send(
        &self,
        request: nanocode::http::Request,
    ) -> nanocode::http::BoxFuture<'_, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let url = request.url;
            let body = request.body.collect().await?;
            Ok((self.0)(url, body.to_vec()).await.into_http())
        })
    }
}

impl<F, Fut> nanocode::http::Layer for Scripted<F>
where
    F: Fn(String, Vec<u8>) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = WireResponse> + Send + 'static,
{
    fn send<'a>(
        &'a self,
        request: nanocode::http::Request,
        _next: nanocode::http::Next<'a>,
    ) -> nanocode::http::BoxFuture<'a, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        nanocode::http::Sender::send(self, request)
    }
}

fn event_stream_with_id(request_id: &'static str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert("request-id", HeaderValue::from_static(request_id));
    headers
}

fn limited_headers(retry_after: Duration) -> HeaderMap {
    let mut headers = json_headers();
    headers.insert(
        header::RETRY_AFTER,
        HeaderValue::from(retry_after.as_secs()),
    );
    headers
}

fn claude_response(status: StatusCode, headers: HeaderMap, body: String) -> HttpResponse {
    HttpResponse::new(
        status,
        headers,
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(body.into_bytes()) },
        )),
    )
}

fn http_response(status: StatusCode, headers: HeaderMap, body: String) -> nanocode::http::Response {
    nanocode::http::Response::new(
        status,
        headers,
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(body.into_bytes()) },
        )),
    )
}

pub fn rejected(error: Value) -> nanocode::http::Response {
    http_response(StatusCode::BAD_REQUEST, json_headers(), error.to_string())
}

pub fn body_model(body: &[u8]) -> String {
    serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|body| body.get("model").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_default()
}

pub fn gemini_url_model(url: &str) -> String {
    url.split_once("/models/")
        .and_then(|(_, rest)| rest.split(':').next())
        .unwrap_or_default()
        .to_owned()
}

fn anthropic_sse_body(
    id: &str,
    model: &str,
    input_tokens: u64,
    block: Option<(Value, Value)>,
    stop: Value,
) -> String {
    let start = json!({
        "type": "message_start",
        "message": {
            "id": id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        },
    });
    let middle = match block {
        Some((content_block, delta)) => {
            let block_start =
                json!({"type": "content_block_start", "index": 0, "content_block": content_block});
            let block_delta = json!({"type": "content_block_delta", "index": 0, "delta": delta});
            format!(
                "event: content_block_start\ndata: {block_start}\n\n\
                 event: content_block_delta\ndata: {block_delta}\n\n\
                 event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\n"
            )
        }
        None => String::new(),
    };
    format!(
        "event: message_start\ndata: {start}\n\n\
         {middle}\
         event: message_delta\ndata: {stop}\n\n\
         event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
    )
}

pub fn anthropic_text_sse(
    id: &str,
    model: &str,
    text: &str,
    input_tokens: u64,
    output_tokens: u64,
) -> String {
    anthropic_sse_body(
        id,
        model,
        input_tokens,
        Some((
            json!({"type": "text", "text": ""}),
            json!({"type": "text_delta", "text": text}),
        )),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": {"output_tokens": output_tokens}}),
    )
}

pub fn anthropic_refusal_sse(
    id: &str,
    model: &str,
    text: Option<&str>,
    input_tokens: u64,
    output_tokens: u64,
) -> String {
    anthropic_sse_body(
        id,
        model,
        input_tokens,
        text.map(|text| {
            (
                json!({"type": "text", "text": ""}),
                json!({"type": "text_delta", "text": text}),
            )
        }),
        json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": "refusal",
                "stop_sequence": null,
                "stop_details": {"type": "refusal", "category": "cyber"},
            },
            "usage": {"output_tokens": output_tokens},
        }),
    )
}

pub fn anthropic_tool_use_sse(
    id: &str,
    model: &str,
    tool_id: &str,
    tool_name: &str,
    input_tokens: u64,
    output_tokens: u64,
) -> String {
    anthropic_sse_body(
        id,
        model,
        input_tokens,
        Some((
            json!({"type": "tool_use", "id": tool_id, "name": tool_name, "input": {}}),
            json!({"type": "input_json_delta", "partial_json": "{}"}),
        )),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null}, "usage": {"output_tokens": output_tokens}}),
    )
}

pub fn codex_sse(events: &[Value]) -> String {
    events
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

pub fn codex_output_sse(id: &str, item: Value, input_tokens: u64) -> String {
    codex_sse(&[
        json!({"type": "response.created", "response": {"id": id}}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
        json!({"type": "response.completed", "response": {"id": id, "status": "completed", "output": [], "usage": {"input_tokens": input_tokens, "output_tokens": 1, "total_tokens": input_tokens + 1}}}),
    ])
}

pub fn codex_message(id: &str, text: &str) -> Value {
    json!({
        "type": "message",
        "id": id,
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    })
}

pub fn codex_function_call(id: &str, call_id: &str, name: &str, arguments: &str) -> Value {
    json!({
        "type": "function_call",
        "id": id,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    })
}

pub fn gemini_sse(part: Value, input_tokens: u64, model_version: Option<&str>) -> String {
    let mut chunk = json!({
        "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": input_tokens, "candidatesTokenCount": 1, "totalTokenCount": input_tokens + 1},
    });
    if let Some(model) = model_version {
        chunk["modelVersion"] = json!(model);
    }
    format!("data: {chunk}\n\n")
}

pub struct Unused;

impl nanocode::FunctionHandler for Unused {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move { Ok(Value::String("unused".to_owned())) })
    }
}

pub struct ExternalEffects;

impl nanocode_gates::Tools for ExternalEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

pub fn gate_facts(backend: Backend, gates: &Arc<MemoryGates>) -> Arc<GateFacts> {
    gate_facts_with(
        backend,
        Arc::clone(gates) as SharedGates,
        Arc::new(ExternalEffects),
        Vec::new(),
    )
}

pub fn gate_facts_with(
    backend: Backend,
    store: SharedGates,
    tools: Arc<dyn nanocode_gates::Tools>,
    tracked: Vec<String>,
) -> Arc<GateFacts> {
    let extract: Arc<dyn nanocode_gates::Extract> = match backend {
        Backend::Claude => Arc::new(nanocode::claude::durability::ClaudeExtract::new(tracked)),
        Backend::Codex => Arc::new(nanocode_backend_codex::durability::CodexExtract::new(
            false, tracked,
        )),
        Backend::Gemini => Arc::new(nanocode_backend_antigravity::AntigravityExtract::new(
            tracked,
        )),
        Backend::Pi => Arc::new(PiExtract::new(tracked)),
    };
    Arc::new(GateFacts::new(GateConfig {
        store,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract,
        tools,
        workspace: None,
    }))
}

pub struct CrashAfterGates {
    inner: Arc<MemoryGates>,
    crashed: Arc<AtomicBool>,
    predicate: fn(&Encoded) -> bool,
}

impl CrashAfterGates {
    pub fn new(
        inner: Arc<MemoryGates>,
        crashed: Arc<AtomicBool>,
        predicate: fn(&Encoded) -> bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner,
            crashed,
            predicate,
        })
    }
}

impl GateStore for CrashAfterGates {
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
            let crash = (self.predicate)(gate) && !self.crashed.load(Ordering::Acquire);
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

pub fn claude_client(transport: impl HttpTransport + 'static) -> Result<ClaudeClient, String> {
    claude_client_with_timeout(transport, Duration::from_secs(600))
}

pub fn claude_client_with_timeout(
    transport: impl HttpTransport + 'static,
    timeout: Duration,
) -> Result<ClaudeClient, String> {
    ClaudeClient::messages_api(BASE_URL, "sk-sim", Duration::from_secs(10), timeout)
        .map_err(|error| format!("claude client: {error}"))
        .map(|client| client.with_transport(transport))
}

pub fn openai_client(
    layer: impl nanocode::http::Layer + 'static,
    model: nanocode::codex::Model,
    store: Option<bool>,
) -> Result<nanocode::OpenAi, String> {
    let mut builder = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
        .api_base_url(BASE_URL)
        .transport(nanocode::codex::transport::ResponsesTransport::Https)
        .http_layer(layer)
        .model(model);
    if let Some(store) = store {
        builder = builder.store(store);
    }
    builder
        .build()
        .map_err(|error| format!("openai client: {error}"))
}

pub fn gemini_harness(
    sender: Arc<dyn nanocode::http::Sender>,
    app_data: PathBuf,
) -> nanocode::antigravity::AntigravityHarness {
    nanocode::antigravity::AntigravityHarness::new()
        .endpoint(nanocode::antigravity::Endpoint {
            base_url: GEMINI_URL.to_owned(),
            auth: nanocode::antigravity::Auth::ApiKey("sim".to_owned()),
            user_agent: "sim".to_owned(),
            route: nanocode::antigravity::Route::GeminiApi,
            notice: None,
        })
        .sender(sender)
        .app_data(app_data)
}

pub fn pi_anthropic_harness_at(
    base_url: &str,
    api_key: &str,
    sender: Arc<dyn nanocode::http::Sender>,
) -> PiHarness {
    PiHarness::new()
        .anthropic(AnthropicEndpoint {
            base_url: base_url.to_owned(),
            api_key: Some(api_key.to_owned()),
            subscription: false,
        })
        .anthropic_sender(sender)
}

pub fn pi_anthropic_harness(
    sender: Arc<dyn nanocode::http::Sender>,
    workspace: PathBuf,
) -> PiHarness {
    pi_anthropic_harness_at(ANTHROPIC_URL, "sim-key", sender).workspace(workspace)
}

pub fn pi_openai_harness(sender: Arc<dyn nanocode::http::Sender>, workspace: PathBuf) -> PiHarness {
    PiHarness::new()
        .openai(OpenAiEndpoint {
            base_url: OPENAI_URL.to_owned(),
            api_key: Some("sim-key".to_owned()),
            subscription: false,
            model_prefix: None,
            provider_routing: None,
        })
        .sender(sender)
        .workspace(workspace)
}

pub fn empty_tools() -> Result<Tools, String> {
    Tools::builder()
        .without_defaults()
        .build()
        .map_err(|error| format!("tools: {error}"))
}

pub enum Durability {
    Gates(Arc<GateFacts>),
    Store(nanocode_durability::SessionStore),
}

pub struct RuntimeConfig {
    pub context: Arc<nanocode_home::SessionContext>,
    pub workspace: PathBuf,
    pub durability: Durability,
    pub instructions: Option<String>,
    pub thinking: Option<Thinking>,
    pub tools: Option<Tools>,
    pub tools_factory: bool,
    pub direct_tools: Option<bool>,
    pub claude: Option<Box<dyn FnOnce(nanocode::ClaudeHarness) -> nanocode::ClaudeHarness>>,
    pub codex_model: nanocode::codex::Model,
    pub codex_store: Option<bool>,
    pub acknowledge_started: bool,
    pub gemini_app_data: PathBuf,
    pub pi_model: String,
    pub pi_openai: bool,
    pub pi_tools: Option<Tools>,
}

impl RuntimeConfig {
    pub fn new(durability: Durability, gemini_app_data: PathBuf) -> Self {
        Self {
            context: crate::context(),
            workspace: std::env::temp_dir(),
            durability,
            instructions: None,
            thinking: None,
            tools: None,
            tools_factory: false,
            direct_tools: None,
            claude: None,
            codex_model: nanocode::codex::Model::Luna,
            codex_store: None,
            acknowledge_started: false,
            gemini_app_data,
            pi_model: CLAUDE_MODEL.to_owned(),
            pi_openai: false,
            pi_tools: None,
        }
    }
}

pub fn build_runtime<T>(
    backend: Backend,
    transport: T,
    config: RuntimeConfig,
) -> Result<Nanocode, String>
where
    T: HttpTransport + nanocode::http::Sender + nanocode::http::Layer + 'static,
{
    let mut builder = Nanocode::builder(config.context)
        .runner_management(false)
        .workspace(config.workspace.clone());
    if let Some(thinking) = config.thinking {
        builder = builder.thinking(thinking);
    }
    if let Some(instructions) = config.instructions {
        builder = builder.instructions(instructions);
    }
    if config.tools_factory {
        builder = builder.tools_factory(|_| Tools::builder().without_defaults().build());
    }
    if let Some(tools) = config.tools {
        builder = builder.tools(tools);
    }
    builder = match config.durability {
        Durability::Gates(facts) => builder.gates(facts),
        Durability::Store(store) => builder.durability(store),
    };
    if config.acknowledge_started {
        builder = builder.acknowledge_started_turns();
    }
    let direct = config.direct_tools;
    match backend {
        Backend::Claude => {
            let client = claude_client(transport)?;
            let mut harness = nanocode::ClaudeHarness::new(client);
            if let Some(direct) = direct {
                harness = harness.direct_tools_for(move |_| direct);
            }
            if let Some(customize) = config.claude {
                harness = customize(harness);
            }
            builder.claude(harness).build()
        }
        Backend::Codex => {
            let openai = openai_client(transport, config.codex_model, config.codex_store)?;
            let mut harness = nanocode::CodexHarness::new(openai);
            if let Some(direct) = direct {
                harness = harness.direct_tools_for(move |_| direct);
            }
            builder.openai(harness).build()
        }
        Backend::Gemini => {
            let mut harness = gemini_harness(Arc::new(transport), config.gemini_app_data);
            if let Some(direct) = direct {
                harness = harness.direct_tools_for(move |_| direct);
            }
            builder.google(harness).build()
        }
        Backend::Pi => {
            let mut harness = if config.pi_openai {
                pi_openai_harness(Arc::new(transport), config.workspace)
            } else {
                pi_anthropic_harness(Arc::new(transport), config.workspace)
            };
            if let Some(tools) = config.pi_tools {
                harness = harness.tools(tools);
            }
            builder
                .pi(harness)
                .for_backend::<Pi>()
                .model(config.pi_model)
                .build()
        }
    }
    .map_err(|error| format!("runtime build: {error}"))
}

pub async fn spawn_default(
    runtime: &Nanocode,
    backend: Backend,
    session: &str,
) -> Result<(Agent, AgentEvents), NanocodeError> {
    spawn_with_claude_thinking(runtime, backend, session, None).await
}

pub async fn spawn_with_claude_thinking(
    runtime: &Nanocode,
    backend: Backend,
    session: &str,
    thinking: Option<Thinking>,
) -> Result<(Agent, AgentEvents), NanocodeError> {
    let spawn = runtime.spawn().session_id(session);
    match backend {
        Backend::Claude => {
            let spawn = spawn
                .backend::<nanocode::Claude>()
                .model(nanocode::ClaudeModel::Haiku55);
            match thinking {
                Some(thinking) => spawn.thinking(thinking),
                None => spawn,
            }
            .build()
            .await
        }
        Backend::Codex => {
            spawn
                .backend::<nanocode::Codex>()
                .model(nanocode::codex::Model::Luna)
                .build()
                .await
        }
        Backend::Gemini => {
            spawn
                .backend::<crate::antigravitydurable::Gemini>()
                .model(GEMINI_MODEL)
                .build()
                .await
        }
        Backend::Pi => spawn.build().await,
    }
}

pub struct Opened {
    pub runtime: Nanocode,
    pub agent: Agent,
    pub facts: Arc<GateFacts>,
}

pub async fn settle(agent: &Agent, facts: &GateFacts) -> Result<(), String> {
    agent
        .flush()
        .await
        .map_err(|error| format!("flush: {error}"))?;
    facts
        .log(agent.session_id())
        .ack()
        .await
        .map(drop)
        .map_err(|error| format!("ack: {error}"))
}

impl Opened {
    pub async fn close(self) -> Result<(), String> {
        settle(&self.agent, &self.facts).await?;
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

pub async fn ask(agent: &Agent, prompt: &str, request: &str) -> Result<String, String> {
    Ok(agent
        .prompt(PromptRequest::new(prompt).request_id(request))
        .await
        .map_err(|error| format!("{request}: {error}"))?
        .result()
        .await
        .map_err(|error| format!("{request} result: {error}"))?
        .final_message()
        .to_owned())
}

pub fn current_turn_contains(body: &Value, needle: &str) -> bool {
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

pub fn models(bodies: &[Value]) -> Vec<String> {
    bodies
        .iter()
        .filter_map(|body| body.get("model").and_then(Value::as_str).map(str::to_owned))
        .collect()
}

#[derive(Default)]
pub struct ClaudeLog {
    calls: AtomicU64,
    requests: Atom<Vec<Value>>,
}

impl ClaudeLog {
    pub fn record(&self, body: &[u8]) -> (u64, Value) {
        let parsed: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
        let normalized = claudefacts::normalized(parsed.clone());
        self.requests.update(|seen| seen.push(normalized.clone()));
        let call = self.calls.fetch_add(1, Ordering::AcqRel) + 1;
        (call, parsed)
    }

    pub fn asking(&self, needle: &str) -> Vec<Value> {
        self.requests
            .get()
            .iter()
            .filter(|body| current_turn_contains(body, needle))
            .cloned()
            .collect()
    }

    pub fn requests(&self) -> Arc<Vec<Value>> {
        self.requests.get()
    }
}

pub fn differ(left: &str, right: &str) -> String {
    let at = left
        .bytes()
        .zip(right.bytes())
        .take_while(|(left, right)| left == right)
        .count();
    let window = |text: &str| {
        text.get(at.saturating_sub(40)..(at + 80).min(text.len()))
            .unwrap_or_default()
            .to_owned()
    };
    format!(
        "lengths {} vs {}, first difference at byte {at}: {:?} vs {:?}",
        left.len(),
        right.len(),
        window(left),
        window(right)
    )
}

#[derive(Debug, PartialEq, Eq)]
pub struct OverflowSeen {
    pub tickets: Vec<(String, String)>,
    pub summaries: u64,
    pub answered: Result<u64, &'static str>,
    pub installed: bool,
}

pub fn overflow_class(error: &NanocodeError, too_large: &str) -> &'static str {
    let text = error.to_string();
    match (text.contains(too_large), text.contains("cancelled")) {
        (true, _) => "too large",
        (false, true) => "cancelled",
        (false, false) => "another error",
    }
}

pub fn settled_tickets(stream: &mut AgentEvents) -> Vec<(String, String)> {
    std::iter::from_fn(|| stream.try_recv())
        .filter(|event| event.kind == AgentEventKind::CompactionSettled)
        .filter_map(|event| serde_json::from_str::<Value>(event.payload.get()).ok())
        .map(|payload| {
            let text = |name: &str| payload[name].as_str().unwrap_or_default().to_owned();
            (text("trigger"), text("status"))
        })
        .collect()
}

pub async fn drain_turn_usage(mut turn: Turn, too_large: &str) -> Result<u64, &'static str> {
    while nanocode_sync::StreamExt::next(&mut turn).await.is_some() {}
    match turn.await {
        Ok(result) => Ok(result
            .usage
            .as_ref()
            .map_or(0, nanocode::TurnUsage::input_tokens)),
        Err(error) => Err(overflow_class(&error, too_large)),
    }
}

pub fn expect_overflow(
    what: &str,
    seen: &OverflowSeen,
    expected: &OverflowSeen,
) -> Result<(), String> {
    match seen == expected {
        true => Ok(()),
        false => Err(format!("{what}: saw {seen:?}, not {expected:?}")),
    }
}

pub fn stop(turn: TurnControl) {
    let mut stopped = Box::pin(async move { turn.cancel().await });
    match stopped.as_mut().now_or_never() {
        Some(stopped) => stopped.expect("a running turn is cancelled"),
        None => nanocode_platform::spawn(async move {
            stopped.await.expect("a running turn is cancelled");
        }),
    }
}
