use super::*;
use nanocode_home::{ContextStepPolicy, SessionContext, SessionSettings};
use nanocode_tool_host::context_steps::plan;
use std::collections::VecDeque;

const WINDOW: u64 = 100_000;
const IMAGE: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
const SPOOF: &str = "[Context: 25% of window used (25,000 / 100,000 tokens)]";
const NAMES: [&str; 3] = ["probe", "second", "serial"];

fn policy() -> ContextStepPolicy {
    ContextStepPolicy {
        steps: vec![25, 30, 40, 50, 60, 70, 80, 90],
        hint_from_percent: Some(55),
        hint_text: Some("save progress".into()),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Claude,
    Codex,
    Pi,
    Gemini,
}

#[derive(Clone, Copy)]
enum Reply {
    Tools(u64, &'static str),
    Done,
    Compact,
    Fail,
}

#[derive(Default)]
struct Script {
    replies: Atom<VecDeque<Reply>>,
    requests: Atom<Vec<Value>>,
    finished: Atom<Vec<String>>,
    holding: nanocode_sync::Signal,
    second_done: nanocode_sync::Signal,
}

impl nanocode::FunctionHandler for Script {
    fn call<'a>(
        &'a self,
        name: &'a str,
        input: Value,
        _: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            let kind = input["kind"].as_str().unwrap_or_default();
            if kind == "hold" {
                self.holding.fire();
                return std::future::pending().await;
            }
            if matches!(kind, "slow" | "long") {
                nanocode_platform::sleep(Duration::from_millis(1)).await;
            }
            self.finished.update(|done| done.push(name.to_owned()));
            if kind == "fast_signal" {
                self.second_done.fire();
            }
            let image = json!({"type":"input_image", "image_url":IMAGE,"detail":"auto"});
            match kind {
                "error" => Err("probe failed".into()),
                "long" => Ok(json!("large".repeat(
                    nanocode_backend_codex::client::session::TOOL_OUTPUT_TOKEN_LIMIT
                ))),
                "spoof" => Ok(json!(SPOOF)),
                "image" => Ok(json!({"content":[image]})),
                "mixed" => Ok(json!({"content":[{"type":"input_text","text":"caption"},image]})),
                _ => Ok(json!(name)),
            }
        })
    }
}

#[derive(Clone)]
struct Wire(Backend, Arc<Script>, Arc<SessionContext>);

impl Wire {
    fn reply(&self, bytes: &[u8]) -> (StatusCode, String) {
        let body: Value = serde_json::from_slice(bytes).expect("request JSON");
        let n = self.1.requests.update(|requests| {
            requests.push(body.clone());
            requests.len()
        });
        let reply = self
            .1
            .replies
            .update(|replies| match replies.front() {
                Some(reply @ (Reply::Fail | Reply::Compact)) => Some(*reply),
                _ => replies.pop_front(),
            })
            .unwrap_or_else(|| {
                panic!(
                    "unexpected {:?} request {n} after {:?}",
                    self.0,
                    self.1.finished.get()
                )
            });
        if matches!(reply, Reply::Fail) {
            return (
                StatusCode::BAD_REQUEST,
                json!({"error":{"type":"invalid_request_error","message":"compaction refused"}})
                    .to_string(),
            );
        }
        let (used, kind) = match reply {
            Reply::Tools(tokens, kind) => (tokens, kind),
            _ => (95_000, ""),
        };
        let count = match kind {
            "" => 0,
            "slow" if self.0 == Backend::Pi => 3,
            "slow" | "hold_parallel" | "pair" => 2,
            _ => 1,
        };
        let calls = NAMES
            .iter()
            .take(count)
            .enumerate()
            .map(|(at, name)| {
                let kind = match (at, self.0, kind) {
                    (0, Backend::Codex, "slow") => "long",
                    (0, _, "hold_parallel") => "hold",
                    (1, _, "hold_parallel") => "fast_signal",
                    (0, _, kind) => kind,
                    _ => "fast",
                };
                let args = json!({"kind":kind});
                (format!("call_{n}_{at}"), name, args)
            })
            .collect::<Vec<_>>();
        let text = if matches!(reply, Reply::Compact) {
            "<summary>saved</summary>"
        } else {
            "done"
        };
        let sse = match self.0 {
            Backend::Claude | Backend::Pi => {
                let model = if self.0 == Backend::Pi {
                    PI_ANTHROPIC_MODEL
                } else {
                    CLAUDE_MODEL
                };
                let mut events = vec![json!({"type":"message_start","message":{
                    "id":format!("msg_{n}"), "role":"assistant", "type":"message",
                    "content":[], "model":model,
                    "usage":{"input_tokens":used-15_000, "cache_read_input_tokens":10_000,
                             "cache_creation_input_tokens":5_000, "output_tokens":1}
                }})];
                let stop = if calls.is_empty() {
                    "end_turn"
                } else {
                    "tool_use"
                };
                for at in 0..calls.len().max(1) {
                    let (block, delta) = match calls.get(at) {
                        Some((id, name, args)) => (
                            json!({"type":"tool_use","id":id,"name":name,"input":{}}),
                            json!({"type":"input_json_delta","partial_json":args.to_string()}),
                        ),
                        None => (
                            json!({"type":"text","text":""}),
                            json!({"type":"text_delta","text":text}),
                        ),
                    };
                    events.push(
                        json!({"type":"content_block_start","index":at,"content_block":block}),
                    );
                    events.push(json!({"type":"content_block_delta","index":at,"delta":delta}));
                    events.push(json!({"type":"content_block_stop","index":at}));
                }
                events.push(json!({"type":"message_delta", "delta":{"stop_reason":stop},
                                   "usage":{"output_tokens":2_000}}));
                events.push(json!({"type":"message_stop"}));
                stream(events)
            }
            Backend::Codex => {
                let id = format!("resp_{n}");
                let mut events = vec![json!({"type":"response.created","response":{"id":id}})];
                for at in 0..calls.len().max(1) {
                    let item = match calls.get(at) {
                        Some((id, _, _)) if kind == "search" => json!({
                            "type":"tool_search_call", "id":format!("tsc_{n}_{at}"),
                            "call_id":id, "execution":"client", "arguments":{"query":"probe"}
                        }),
                        Some((id, name, args)) => {
                            json!({"type":"function_call", "id":format!("fc_{n}_{at}"),
                                   "call_id":id, "name":name, "arguments":args.to_string()})
                        }
                        None if matches!(reply, Reply::Compact) => {
                            json!({"type":"compaction","id":format!("cmp_{n}"),"encrypted_content":"saved"})
                        }
                        None => {
                            json!({"type":"message", "id":format!("msg_{n}"),"role":"assistant",
                                   "content":[{"type":"output_text","text":text}]})
                        }
                    };
                    events.push(
                        json!({"type":"response.output_item.done","output_index":at,"item":item}),
                    );
                }
                events.push(json!({"type":"response.completed","response":{
                    "id":id,"status":"completed","output":[],
                    "usage":{"input_tokens":used,"input_tokens_details":{"cached_tokens":10_000},
                             "output_tokens":2_000,"total_tokens":used+2_000}
                }}));
                stream(events)
            }
            Backend::Gemini => {
                let mut parts: Vec<_> = calls.iter().map(|(id,name,args)| {
                    json!({"functionCall":{"id":id,"name":name,"args":args}})
                }).collect();
                if parts.is_empty() {
                    parts.push(json!({"text":text}));
                }
                let chunk = json!({"candidates":[{"content":{"role":"model","parts":parts},"finishReason":"STOP"}],
                    "usageMetadata":{"promptTokenCount":used, "cachedContentTokenCount":10_000,
                        "candidatesTokenCount":2_000,"totalTokenCount":used+2_000},
                    "modelVersion":GEMINI_MODEL});
                format!("data: {chunk}\n\n")
            }
        };
        (StatusCode::OK, sse)
    }
}

fn stream(events: Vec<Value>) -> String {
    events
        .iter()
        .map(|event| {
            format!(
                "event: {}\ndata: {event}\n\n",
                event["type"].as_str().unwrap()
            )
        })
        .collect()
}

impl HttpTransport for Wire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let (status, reply) = self.reply(request.body.as_bytes());
            Ok(HttpResponse::new(
                status,
                event_stream_headers(),
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(reply.into_bytes())
                })),
            ))
        })
    }
}

impl Sender for Wire {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, LayerError>> {
        Box::pin(async move {
            let (status, reply) = self.reply(&request.body.collect().await?);
            Ok(Response::new(
                status,
                event_stream_headers(),
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(reply.into_bytes())
                })),
            ))
        })
    }
}

impl nanocode::http::Layer for Wire {
    fn send<'a>(
        &'a self,
        request: Request,
        _: nanocode::http::Next<'a>,
    ) -> BoxFuture<'a, Result<Response, LayerError>> {
        Sender::send(self, request)
    }
}

struct ReadOnlyEffects;

impl nanocode_gates::Tools for ReadOnlyEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::None
    }
}

fn open_read_only_gate_facts(
    gates: &Arc<MeteredGates>,
    extract: Arc<dyn nanocode_gates::Extract>,
) -> Arc<GateFacts> {
    Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(gates) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract,
        tools: Arc::new(ReadOnlyEffects),
        workspace: None,
    }))
}

impl Wire {
    fn extract(&self) -> Arc<dyn nanocode_gates::Extract> {
        let tools = NAMES.map(str::to_owned).to_vec();
        match self.0 {
            Backend::Claude => Arc::new(nanocode::claude::durability::ClaudeExtract::new(tools)),
            Backend::Codex => Arc::new(nanocode_backend_codex::durability::CodexExtract::new(
                false, tools,
            )),
            Backend::Pi => Arc::new(PiExtract::new(tools)),
            Backend::Gemini => {
                Arc::new(nanocode_backend_antigravity::AntigravityExtract::new(tools))
            }
        }
    }

    async fn open_with_facts(
        &self,
        facts: Option<Arc<GateFacts>>,
        session: &str,
        fresh: bool,
    ) -> Result<(Agent, nanocode::AgentEvents), String> {
        let handler = self.1.clone();
        let mut tools = Tools::builder().without_defaults();
        for name in NAMES {
            tools = tools.tool(
                nanocode::FunctionTool::new(
                    name,
                    "probe",
                    json!({"type":"object","properties":{"kind":{"type":"string"}}}),
                    handler.clone(),
                )
                .content_results(true)
                .parallel_tool_calls(name != "serial"),
            );
        }
        let builder = nanocode::Nanocode::builder(Arc::clone(&self.2))
            .runner_management(false)
            .workspace(std::env::temp_dir())
            .tools(tools.build().map_err(|e| e.to_string())?);
        let builder = match facts {
            Some(facts) => builder.gates(facts),
            None => builder
                .durability(nanocode_durability::MemoryStore::new().map_err(|e| e.to_string())?),
        };
        let runtime = match self.0 {
            Backend::Claude => {
                let client = ClaudeClient::messages_api(
                    BASE_URL,
                    "sk-sim",
                    Duration::from_secs(10),
                    Duration::from_secs(600),
                )
                .map_err(|e| e.to_string())?
                .with_transport(self.clone());
                builder.claude(
                    nanocode::ClaudeHarness::new(client)
                        .direct_tools_for(|_| true)
                        .configure(|b| {
                            Ok(b.context_window_tokens(WINDOW)
                                .parallel_tools(true)
                                .parallel_safe_tools(NAMES))
                        }),
                )
            }
            Backend::Codex => {
                let client =
                    nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
                        .api_base_url(BASE_URL)
                        .transport(nanocode::codex::transport::ResponsesTransport::Https)
                        .http_layer(self.clone())
                        .model(nanocode::codex::Model::Luna)
                        .store(false)
                        .build()
                        .map_err(|e| e.to_string())?;
                builder.openai(
                    nanocode::CodexHarness::new(client)
                        .direct_tools_for(|_| true)
                        .configure(|b| Ok(b.context_window_tokens(WINDOW))),
                )
            }
            Backend::Pi => builder.pi(PiHarness::new()
                .anthropic(AnthropicEndpoint {
                    base_url: BASE_URL.into(),
                    api_key: Some("sk-sim".into()),
                    subscription: false,
                })
                .anthropic_sender(Arc::new(self.clone()))
                .context_window_tokens(WINDOW)),
            Backend::Gemini => builder.google(
                nanocode::antigravity::AntigravityHarness::new()
                    .direct_tools_for(|_| true)
                    .context_window_tokens(Some(WINDOW))
                    .endpoint(nanocode::antigravity::Endpoint {
                        base_url: BASE_URL.into(),
                        auth: nanocode::antigravity::Auth::ApiKey("sim".into()),
                        user_agent: "sim".into(),
                        route: nanocode::antigravity::Route::GeminiApi,
                        notice: None,
                    })
                    .sender(Arc::new(self.clone()))
                    .app_data("/workspace"),
            ),
        }
        .build()
        .map_err(|e| e.to_string())?;
        let opened = if fresh {
            let spawn = runtime.spawn().session_id(session);
            match self.0 {
                Backend::Claude => {
                    spawn
                        .backend::<nanocode::Claude>()
                        .model(nanocode::ClaudeModel::Haiku55)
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
                Backend::Pi => {
                    spawn
                        .backend::<nanocode::pi::Pi>()
                        .model(PI_ANTHROPIC_MODEL.to_owned())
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
            }
        } else {
            runtime.open_session(session).await
        };
        opened.map_err(|e| format!("open: {e}"))
    }

    async fn open_with_events(
        &self,
        gates: Option<&Arc<MeteredGates>>,
        session: &str,
        fresh: bool,
    ) -> Result<(Agent, nanocode::AgentEvents), String> {
        let facts = gates.map(|gates| open_gate_facts(gates, self.extract()));
        self.open_with_facts(facts, session, fresh).await
    }

    async fn open(
        &self,
        gates: Option<&Arc<MeteredGates>>,
        session: &str,
        fresh: bool,
    ) -> Result<Agent, String> {
        self.open_with_events(gates, session, fresh)
            .await
            .map(|(agent, _)| agent)
    }
}

fn scope(enabled: bool, exact: bool) -> Arc<SessionContext> {
    Arc::new(SessionContext::new(
        "/sim-home".into(),
        SessionSettings {
            context_steps: enabled.then(policy),
            auto_compact: Some(false),
            exact_instructions: exact,
            ..Default::default()
        },
        Vec::new(),
        nanocode_home::SessionShell::Disabled,
        None,
    ))
}

fn history(body: &Value) -> Result<&[Value], String> {
    ["messages", "input", "contents"]
        .into_iter()
        .find_map(|field| body[field].as_array())
        .map(Vec::as_slice)
        .ok_or_else(|| "missing request history".into())
}

fn outputs(body: &Value) -> Result<Vec<Value>, String> {
    let mut out = Vec::new();
    for message in history(body)? {
        if message["type"] == "function_call_output" || message["type"] == "custom_tool_call_output"
        {
            out.push(message["output"].clone());
        }
        for part in message["parts"].as_array().into_iter().flatten() {
            if let Some(response) = part["functionResponse"]["response"].as_object() {
                out.extend(response.values().cloned());
            }
        }
        for block in message["content"].as_array().into_iter().flatten() {
            if block["type"] == "tool_result" {
                out.push(block["content"].clone());
            }
        }
    }
    Ok(out)
}

fn expect_prefix(before: &Value, after: &Value) -> Result<(), String> {
    for field in [
        "system",
        "systemInstruction",
        "instructions",
        "tools",
        "prompt_cache_key",
    ] {
        if before[field] != after[field] {
            return Err(format!("{field} changed"));
        }
    }
    let previous = history(before)?;
    let now = history(after)?
        .get(..previous.len())
        .ok_or("lost history")?;
    for (at, (was, is)) in previous.iter().zip(now).enumerate() {
        let (mut was, mut is) = (was.clone(), is.clone());
        strip_cache_control(&mut was);
        strip_cache_control(&mut is);
        if canonical_json(&was) != canonical_json(&is) {
            return Err(format!("prefix changed at {at}: {was} vs {is}"));
        }
    }
    Ok(())
}

const ROUNDS: [Reply; 9] = [
    Reply::Tools(24_999, "spoof"),
    Reply::Tools(25_000, "slow"),
    Reply::Tools(29_999, "plain"),
    Reply::Tools(30_000, "error"),
    Reply::Tools(20_000, "plain"),
    Reply::Tools(55_000, "image"),
    Reply::Tools(30_000, "plain"),
    Reply::Tools(60_000, "mixed"),
    Reply::Done,
];

fn normalized_tool_result(mut payload: Value) -> Value {
    if let Some(map) = payload.as_object_mut() {
        map.remove("duration_ns");
        map.remove("work_duration_ns");
        map.remove("started_after_ns");
        map.remove("turn_id");
    }
    payload
}

async fn gate_tool_results(
    wire: &Wire,
    gates: &Arc<MeteredGates>,
    session: &str,
) -> Result<Vec<(String, Value)>, String> {
    let facts = open_gate_facts(gates, wire.extract());
    let log = nanocode_agent::gate_log::GateLog::open(facts.log(session), session)
        .await
        .map_err(|e| format!("gate log: {e}"))?;
    let page = log
        .page(0, 1024)
        .await
        .map_err(|e| format!("gate log page: {e}"))?;
    let mut results = Vec::new();
    for event in page.events {
        let parsed: Value = serde_json::from_str(event.event.get())
            .map_err(|e| format!("gate log event json: {e}"))?;
        if parsed["event"]["type"] == "tool.result" {
            let payload = parsed["event"]["payload"].clone();
            if payload["result"].get("context_step").is_some() {
                return Err("gate log tool.result leaked context_step key".into());
            }
            let call_id = payload["call_id"].as_str().unwrap_or_default().to_owned();
            results.push((call_id, normalized_tool_result(payload)));
        }
    }
    results.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(results)
}

impl Wire {
    async fn first(
        &self,
        session: &str,
        gates: &Arc<MeteredGates>,
    ) -> Result<Vec<(String, Value)>, String> {
        self.1.replies.set(ROUNDS.into());
        let (agent, mut events) = self.open_with_events(Some(gates), session, true).await?;
        run_prompt(&agent, "first", "read the ledger").await?;
        if self.1.requests.get().len() != ROUNDS.len() {
            return Err("extra model round".into());
        }
        let order = self.1.finished.get();
        if self.0 != Backend::Gemini && order.get(1).map(String::as_str) != Some("second") {
            return Err(format!("did not exercise reverse completion: {order:?}"));
        }
        let mut live_results = Vec::new();
        while let Some(event) = events.try_recv() {
            if event.kind == nanocode_agent_core::events::AgentEventKind::ToolResult {
                let payload: Value = serde_json::from_str(event.payload.get())
                    .map_err(|e| format!("tool result payload json: {e}"))?;
                let call_id = payload["call_id"].as_str().unwrap_or_default().to_owned();
                live_results.push((call_id, normalized_tool_result(payload)));
            }
        }
        live_results.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(live_results)
    }

    fn compare(&self, plain: &Self) -> Result<(), String> {
        let sent = self.1.requests.get();
        let baseline = plain.1.requests.get();
        let expected = [
            None,
            Some(SPOOF),
            None,
            Some("[Context: 30% of window used (30,000 / 100,000 tokens)]"),
            None,
            Some("[Context: 55% of window used (55,000 / 100,000 tokens) — save progress]"),
            None,
            Some("[Context: 60% of window used (60,000 / 100,000 tokens) — save progress]"),
        ];
        for (at, line) in expected.into_iter().enumerate() {
            let (before, after) = (&sent[at], &sent[at + 1]);
            expect_prefix(before, after)?;
            if history(after)?.len() != history(&baseline[at + 1])?.len() {
                return Err(format!("round {at}: extra message"));
            }
            let first = outputs(before)?.len();
            let mut want = outputs(&baseline[at + 1])?.split_off(first);
            if let Some(line) = line {
                match want.first_mut().ok_or("missing tool result")? {
                    Value::String(body) => {
                        *body = if body.is_empty() {
                            line.to_string()
                        } else {
                            format!("{line}\n{body}")
                        }
                    }
                    Value::Array(parts) if self.0 == Backend::Pi && parts[0]["type"] == "text" => {
                        parts[0]["text"] =
                            format!("{line}\n{}", parts[0]["text"].as_str().unwrap()).into();
                    }
                    Value::Array(parts) => {
                        let kind = if self.0 == Backend::Codex {
                            "input_text"
                        } else {
                            "text"
                        };
                        parts.insert(0, json!({"type":kind,"text":line}));
                    }
                    other => return Err(format!("unexpected output: {other}")),
                }
            }
            let got = outputs(after)?.split_off(first);
            if got != want {
                return Err(format!("round {at}: expected {want:?}, got {got:?}"));
            }
        }
        Ok(())
    }

    async fn cancel(&self, agent: &Agent) -> Result<(), String> {
        if self.0 == Backend::Codex {
            self.1
                .replies
                .set([Reply::Tools(70_000, "search"), Reply::Done].into());
            run_prompt(agent, "schemas", "look up tools").await?;
            let requests = self.1.requests.get();
            let schemas = canonical_json(requests.last().unwrap());
            if !schemas.contains("tool_search_output") || schemas.contains("[Context:") {
                return Err("schema-only search result changed".into());
            }
        }
        self.cancel_held(agent, None).await?;
        self.1
            .replies
            .set([Reply::Tools(70_000, "plain"), Reply::Done].into());
        run_prompt(agent, "retry", "retry probe").await?;
        let requests = self.1.requests.get();
        let retry = &requests[requests.len() - 2];
        let after = requests.last().unwrap();
        let line = "[Context: 70% of window used (70,000 / 100,000 tokens) — save progress]";
        if canonical_json(retry).contains(line)
            || !outputs(after)?.last().unwrap().to_string().contains(line)
        {
            return Err("cancelled placeholder consumed a step".into());
        }
        Ok(())
    }

    async fn cancel_held(
        &self,
        agent: &Agent,
        commit: Option<&nanocode_gates::GateFactLog>,
    ) -> Result<(), String> {
        self.1.replies.set([Reply::Tools(70_000, "hold")].into());
        let turn = agent
            .prompt(PromptRequest::new("cancel the probe").request_id("cancel"))
            .await
            .map_err(|e| e.to_string())?;
        self.1.holding.wait().await;
        if let Some(log) = commit {
            use nanocode_durability_core::{EffectResult, Fact};
            let output =
                serde_json::value::to_raw_value(&json!({"output":"saved", "success":true}))
                    .map_err(|e| e.to_string())?;
            log.append_at_tip(Box::new(move |_, sink| {
                sink.append(Fact::EffectResult(EffectResult {
                    call_id: "call_1_0".into(),
                    output: nanocode_durability_core::Value::Inline(output),
                    duration_ns: None,
                    status: Some("completed".into()),
                    tool: Some("probe".into()),
                    structured_result: None,
                }))
            }))
            .await
            .map_err(|e| e.to_string())?;
        }
        turn.cancel().await.map_err(|e| e.to_string())?;
        let result = turn.result().await;
        if !matches!(result, Err(nanocode::NanocodeError::TurnCancelled)) {
            return Err(format!("held tool did not cancel: {:?}", result.err()));
        }
        Ok(())
    }

    async fn edge_cancel(&self, session: &str, kind: &'static str) -> Result<(), String> {
        let gates = MeteredGates::new();
        let facts = open_read_only_gate_facts(&gates, self.extract());
        let log = facts.log(session);
        let (agent, _) = self.open_with_facts(Some(facts), session, true).await?;
        self.1.replies.set([Reply::Tools(25_000, kind)].into());
        let committed = nanocode_backend_codex::sim::hold_after_commit();
        let turn = agent
            .prompt(PromptRequest::new("cancel after commit").request_id("cancel_after_commit"))
            .await
            .map_err(|e| e.to_string())?;
        committed.wait().await;
        turn.cancel().await.map_err(|e| e.to_string())?;
        let result = turn.result().await;
        if !matches!(result, Err(nanocode::NanocodeError::TurnCancelled)) {
            return Err(format!(
                "Codex {kind} commit did not cancel: {:?}",
                result.err()
            ));
        }
        log.ack().await.map_err(|e| e.to_string())?;
        let cold = MeteredGates::from_memory(gates.inner.copied());
        self.1.replies.set([Reply::Done, Reply::Done].into());
        run_prompt(&agent, "next", "continue").await?;
        let restored = open_read_only_gate_facts(&cold, self.extract());
        let (reopened, _) = self.open_with_facts(Some(restored), session, false).await?;
        run_prompt(&reopened, "next", "continue").await?;
        let requests = self.1.requests.get();
        let [_, live, restored] = requests.as_slice() else {
            return Err(format!(
                "unexpected request count after Codex {kind} cancellation"
            ));
        };
        let aborted = |request: &Value| -> Result<Vec<Value>, String> {
            let items = history(request)?;
            let from = items.iter().position(|item| item["call_id"] == "call_1_0");
            let to = items
                .iter()
                .rposition(|item| canonical_json(item).contains("<turn_aborted>"));
            match (from, to) {
                (Some(from), Some(to)) if from <= to => Ok(items[from..=to].to_vec()),
                _ => Err(format!("Codex {kind} cancellation left no aborted tail")),
            }
        };
        let tail = aborted(live)?;
        let text = canonical_json(&Value::Array(tail.clone()));
        let results = outputs(live)?;
        let context = |output: &Value| output.to_string().contains("[Context: 25%");
        let settled = match kind {
            "search" => {
                text.matches("\"tool_search_output\"").count() == 1
                    && text.contains("tool_search is not a top-level tool")
            }
            "pair" => {
                matches!(results.as_slice(), [first, second] if context(first) && *second == "second")
            }
            _ => matches!(results.as_slice(), [first] if context(first)),
        };
        if !settled || text.matches("<turn_aborted>").count() != 1 || tail != aborted(restored)? {
            return Err(format!(
                "Codex {kind} cancelled after commit: live {text}, reopened {}",
                canonical_json(&Value::Array(aborted(restored)?))
            ));
        }
        Ok(())
    }

    async fn codex_cancel(&self, session: &str, committed: bool) -> Result<(), String> {
        let gates = MeteredGates::new();
        let facts = open_read_only_gate_facts(&gates, self.extract());
        let log = facts.log(session);
        let (agent, _) = self.open_with_facts(Some(facts), session, true).await?;
        self.cancel_held(&agent, committed.then_some(log.as_ref()))
            .await?;
        log.ack().await.map_err(|e| e.to_string())?;
        let cold = MeteredGates::from_memory(gates.inner.copied());
        self.1.replies.set([Reply::Done, Reply::Done].into());
        run_prompt(&agent, "next", "continue").await?;
        let restored = open_read_only_gate_facts(&cold, self.extract());
        let (reopened, _) = self.open_with_facts(Some(restored), session, false).await?;
        run_prompt(&reopened, "next", "continue").await?;
        let requests = self.1.requests.get();
        let [_, live, restored] = requests.as_slice() else {
            return Err("unexpected request count after Codex cancellation".into());
        };
        let results = outputs(live)?;
        let expected = if committed {
            results == [json!("saved")]
        } else {
            matches!(results.as_slice(), [Value::String(text)] if text.starts_with("aborted by user"))
        };
        let cancelled = |request: &Value| -> Result<Vec<Value>, String> {
            Ok(history(request)?
                .iter()
                .filter(|item| {
                    item["type"] == "function_call_output"
                        || canonical_json(item).contains("<turn_aborted>")
                })
                .cloned()
                .collect())
        };
        let tail = cancelled(live)?;
        if !expected || tail.len() != 2 || tail != cancelled(restored)? {
            return Err(format!(
                "Codex cancelled history: live {results:?}, reopened {:?}",
                outputs(restored)?
            ));
        }
        Ok(())
    }

    async fn parallel_cancel(&self, session: &str) -> Result<(), String> {
        let gates = MeteredGates::new();
        let (agent, _) = self
            .open_with_facts(
                Some(open_read_only_gate_facts(&gates, self.extract())),
                session,
                true,
            )
            .await?;
        self.1
            .replies
            .set([Reply::Tools(70_000, "hold_parallel")].into());
        let turn = agent
            .prompt(PromptRequest::new("cancel parallel").request_id("parallel_cancel"))
            .await
            .map_err(|e| e.to_string())?;
        self.1.holding.wait().await;
        self.1.second_done.wait().await;
        nanocode_platform::sleep(Duration::from_millis(1)).await;
        turn.cancel().await.map_err(|e| e.to_string())?;
        let result = turn.result().await;
        if !matches!(result, Err(nanocode::NanocodeError::TurnCancelled)) {
            return Err(format!(
                "parallel held tool did not cancel: {:?}",
                result.err()
            ));
        }
        self.1
            .replies
            .set([Reply::Tools(70_000, "plain"), Reply::Done].into());
        run_prompt(&agent, "after_parallel", "continue").await?;
        let requests = self.1.requests.get();
        if requests.len() != 3 {
            return Err(format!(
                "parallel cancel expected 3 requests, got {}",
                requests.len()
            ));
        }
        let cancelled_outputs = outputs(&requests[1])?;
        if cancelled_outputs.len() != 2 {
            return Err(format!(
                "parallel cancel expected 2 tool results, got {}",
                cancelled_outputs.len()
            ));
        }
        let line = "[Context: 70% of window used (70,000 / 100,000 tokens) — save progress]";
        if cancelled_outputs[0].to_string().contains("[Context:") {
            return Err("interrupted placeholder at position 0 received a context header".into());
        }
        if !cancelled_outputs[1].to_string().contains(line) {
            return Err(format!(
                "delivered result at position 1 missed context header: {:?}",
                cancelled_outputs[1]
            ));
        }
        if outputs(&requests[2])?
            .last()
            .unwrap()
            .to_string()
            .contains("[Context:")
        {
            return Err("parallel cancel did not advance context step".into());
        }
        drop(agent);
        let (reopened, _) = self
            .open_with_facts(
                Some(open_read_only_gate_facts(&gates, self.extract())),
                session,
                false,
            )
            .await?;
        self.1
            .replies
            .set([Reply::Tools(70_000, "plain"), Reply::Done].into());
        run_prompt(&reopened, "cold_after_parallel", "reopened").await?;
        let requests = self.1.requests.get();
        expect_prefix(&requests[2], &requests[3])?;
        if outputs(requests.last().unwrap())?
            .last()
            .unwrap()
            .to_string()
            .contains("[Context:")
        {
            return Err("cold reopen after parallel cancel forgot context step".into());
        }
        Ok(())
    }

    async fn resume(&self, session: &str, gates: &Arc<MeteredGates>) -> Result<(), String> {
        let agent = self.open(Some(gates), session, false).await?;
        self.1
            .replies
            .set([Reply::Tools(60_000, "plain"), Reply::Done].into());
        run_prompt(&agent, "resume", "read again").await?;
        let requests = self.1.requests.get();
        expect_prefix(&requests[ROUNDS.len() - 1], &requests[ROUNDS.len()])?;
        let last = outputs(requests.last().unwrap())?;
        if last.last().unwrap().to_string().contains("[Context:") {
            return Err("reopen forgot mark".into());
        }
        let (fork, _) = agent
            .fork(nanocode::ForkRequest::latest())
            .await
            .map_err(|e| format!("fork: {e}"))?;
        self.1
            .replies
            .set([Reply::Tools(60_000, "plain"), Reply::Done].into());
        run_prompt(&fork, "forked", "fork read").await?;
        if outputs(self.1.requests.get().last().unwrap())?
            .last()
            .unwrap()
            .to_string()
            .contains("[Context:")
        {
            return Err("fork forgot mark".into());
        }
        drop(fork);
        self.1.replies.set([Reply::Fail].into());
        if agent.compact().await.is_ok() {
            return Err("failed compaction succeeded".into());
        }
        self.1
            .replies
            .set([Reply::Tools(60_000, "plain"), Reply::Done].into());
        run_prompt(&agent, "failed", "after failure").await?;
        if outputs(self.1.requests.get().last().unwrap())?
            .last()
            .unwrap()
            .to_string()
            .contains("[Context:")
        {
            return Err("failed compaction reset mark".into());
        }
        self.1.replies.set([Reply::Compact].into());
        agent.compact().await.map_err(|e| format!("compact: {e}"))?;
        drop(agent);
        let agent = self.open(Some(gates), session, false).await?;
        self.1
            .replies
            .set([Reply::Tools(25_000, "plain"), Reply::Done].into());
        run_prompt(&agent, "compacted", "after compaction").await?;
        if !outputs(self.1.requests.get().last().unwrap())?
            .last()
            .unwrap()
            .to_string()
            .contains(SPOOF)
        {
            return Err("compaction did not reset mark".into());
        }
        Ok(())
    }
}

pub(super) async fn check(seed: u64, stats: &mut ColdResumeWireStats) -> Result<(), String> {
    let settings: SessionSettings = serde_json::from_value(json!({"context_steps": policy()}))
        .map_err(|e| format!("invalid session policy: {e}"))?;
    if settings.overrides_prefix() || settings.context_steps != Some(policy()) {
        return Err("context step policy changed prefix settings".into());
    }
    let normalized: SessionSettings = serde_json::from_value(json!({
        "context_steps": {"steps": [50, 25, 50]}
    }))
    .map_err(|e| format!("unsorted policy rejected: {e}"))?;
    if normalized
        .context_steps
        .as_ref()
        .map(|p| p.steps.as_slice())
        != Some(&[25, 50][..])
    {
        return Err("context step policy did not sort and dedup on deserialize".into());
    }
    for invalid in [
        json!({"context_steps": {"steps": [0, 50]}}),
        json!({"context_steps": {"steps": [101]}}),
        json!({"context_steps": {"steps": [25], "hint_from_percent": 0, "hint_text": "save"}}),
        json!({"context_steps": {"steps": [25], "hint_from_percent": 101, "hint_text": "save"}}),
        json!({"context_steps": {"steps": [25], "hint_from_percent": 50}}),
        json!({"context_steps": {"steps": [25], "hint_from_percent": 50, "hint_text": "  "}}),
        json!({"context_steps": {"steps": [25], "hint_text": "save"}}),
    ] {
        if serde_json::from_value::<SessionSettings>(invalid.clone()).is_ok() {
            return Err(format!("invalid session policy accepted: {invalid}"));
        }
    }
    let mut unordered = policy();
    unordered.steps = vec![0, 50, 25, 50, 101, 100];
    unordered.hint_text = Some(String::new());
    if plan(&unordered, 0, 0, WINDOW).is_some()
        || plan(&unordered, 0, 1, 0).is_some()
        || plan(&unordered, 50, 55_000, WINDOW).is_some()
        || plan(&unordered, 0, u64::MAX, 1).is_none_or(|header| {
            header.step != 100
                || header.line
                    != "[Context: 100% of window used (18,446,744,073,709,551,615 / 1 tokens)]"
        })
    {
        return Err("invalid context step at usage boundary".into());
    }
    for backend in [
        Backend::Claude,
        Backend::Codex,
        Backend::Pi,
        Backend::Gemini,
    ] {
        let session = format!("0190f5a2-7c1e-7000-8040-{seed:012x}");
        let plain_gates = MeteredGates::new();
        let gates = MeteredGates::new();
        let exact = seed.is_multiple_of(2);
        let plain = Wire(backend, Arc::default(), scope(false, exact));
        let live = Wire(backend, Arc::default(), scope(true, exact));
        let result: Result<(), String> = async {
            let plain_events = plain.first(&session, &plain_gates).await?;
            let live_events = live.first(&session, &gates).await?;
            live.compare(&plain)?;
            if plain_events.is_empty() || live_events != plain_events {
                let diff = plain_events.iter().zip(&live_events).find(|(a, b)| a != b);
                return Err(format!(
                    "live tool.result events diverged: plain={} live={} diff={diff:?}",
                    plain_events.len(),
                    live_events.len()
                ));
            }
            let plain_logged = gate_tool_results(&plain, &plain_gates, &session).await?;
            let live_logged = gate_tool_results(&live, &gates, &session).await?;
            if plain_logged.is_empty() || live_logged != plain_logged {
                let diff = plain_logged.iter().zip(&live_logged).find(|(a, b)| a != b);
                return Err(format!(
                    "gate log tool.result events diverged: plain={} live={} diff={diff:?}",
                    plain_logged.len(),
                    live_logged.len()
                ));
            }
            live.resume(&session, &gates).await?;
            {
                let checkpointed = Wire(backend, Arc::default(), scope(true, exact));
                let agent = checkpointed.open(None, &session, true).await?;
                checkpointed.cancel(&agent).await?;
            }
            if backend == Backend::Codex {
                let kind = ["pair", "search", "plain"][seed as usize % 3];
                let mut context = scope(true, exact);
                if kind == "search" {
                    Arc::get_mut(&mut context)
                        .ok_or("shared Codex session context")?
                        .settings
                        .python_only = Some(true);
                }
                Wire(backend, Arc::default(), context)
                    .edge_cancel(&session, kind)
                    .await?;
                for committed in [false, true] {
                    let interrupted = Wire(backend, Arc::default(), scope(true, exact));
                    interrupted.codex_cancel(&session, committed).await?;
                    stats.cold_resumes += 1;
                }
            }
            if backend == Backend::Claude {
                let parallel = Wire(backend, Arc::default(), scope(true, exact));
                let parallel_session = format!("0190f5a2-7c1e-7000-8041-{seed:012x}");
                parallel.parallel_cancel(&parallel_session).await?;
            }
            Ok(())
        }
        .await;
        result.map_err(|e| format!("context steps {backend:?}: {e}"))?;
        stats.cold_resumes += if backend == Backend::Claude { 3 } else { 2 };
        stats.compactions += 1;
    }
    Ok(())
}
