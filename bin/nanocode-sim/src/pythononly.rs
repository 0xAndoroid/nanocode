mod services;
mod wire;

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    ClaudeClient, Nanocode, PromptRequest,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
};
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    sqlstore::SimSql,
    steercarry::{epoch, event_stream},
};

const SESSION_SET: &str = "0190f5a2-7c1e-7000-8000-0000007a4201";
const SESSION_UNSET: &str = "0190f5a2-7c1e-7000-8000-0000007a4202";
const CLAUDE_MODEL: &str = "claude-opus-5-5";
const BASE_URL: &str = "http://model.sim/v1";
const CALL_ID: &str = "toolu_python_only_bash";
const MOVED: [&str; 4] = ["Bash", "Edit", "Read", "Write"];
const SERVERS: &str = "MCP servers (each starts on its first use):\n- `stub`: stub MCP server\n";

struct Wire {
    direct_call: bool,
    calls: AtomicU64,
    bodies: Atom<Vec<String>>,
}

struct ClaudeWire(Arc<Wire>);

impl HttpTransport for ClaudeWire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let number = self.0.calls.fetch_add(1, Ordering::AcqRel) + 1;
            let body = request.body.clone();
            self.0.bodies.update(|bodies| bodies.push(body.clone()));
            drop(request);
            let sse = if self.0.direct_call && number == 1 {
                crate::server::events(
                    CLAUDE_MODEL,
                    &format!("po{number}"),
                    &json!({"type": "tool_use", "id": CALL_ID, "name": "Bash", "input": {}}),
                    Some(
                        json!({"type": "input_json_delta", "partial_json": "{\"command\":\"true\"}"}),
                    ),
                    "tool_use",
                )
            } else {
                crate::server::events(
                    CLAUDE_MODEL,
                    &format!("po{number}"),
                    &json!({"type": "text", "text": ""}),
                    Some(json!({"type": "text_delta", "text": "done"})),
                    "end_turn",
                )
            };
            Ok(HttpResponse::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

fn runtime(
    wire: &Arc<Wire>,
    kv: SimSql,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<Nanocode, String> {
    let client = ClaudeClient::messages_api(
        BASE_URL,
        "sk-sim",
        Duration::from_secs(10),
        Duration::from_secs(600),
    )
    .map_err(|error| format!("claude client: {error}"))?
    .with_transport(ClaudeWire(Arc::clone(wire)));
    let store =
        nanocode::session_store(kv.store()).map_err(|error| format!("session store: {error}"))?;
    let dispatch = nanocode_tool_runtime::mcp::Mcp::builder()
        .server(
            "stub",
            nanocode_tool_runtime::mcp::McpServer::stdio("false").description("stub MCP server"),
        )
        .build_dispatch()
        .map_err(|error| format!("mcp dispatch: {error}"))?;
    Nanocode::builder(context)
        .runner_management(false)
        .tool_provider(dispatch)
        .workspace(std::env::temp_dir())
        .durability(store)
        .claude(nanocode::ClaudeHarness::new(client).configure(|builder| {
            Ok(builder.tasks(Arc::new(nanocode::claude_tools::ClaudeTasks::new())))
        }))
        .build()
        .map_err(|error| format!("runtime: {error}"))
}

fn context(python_only: Option<bool>, native: bool) -> Arc<nanocode_home::SessionContext> {
    let web = |verb: &str| (!native).then(|| vec!["web".to_owned(), verb.to_owned()]);
    Arc::new(nanocode_home::SessionContext::new(
        PathBuf::from("/sim-home"),
        nanocode_home::SessionSettings {
            exact_instructions: true,
            no_subagents: Some(true),
            hidden_tools: if python_only == Some(true) {
                vec!["TodoWrite".into(), "update_plan".into()]
            } else {
                Vec::new()
            },
            disable_background_tasks_tool: Some(true),
            web_search_command: web("search"),
            web_fetch_command: web("fetch"),
            python_only,
            tool_output_max_chars: Some(CAP),
            tool_timeout_max_ms: Some(120_000),
            shell_commands: nanocode_home::ShellCommands::Foreground,
            ..Default::default()
        },
        Vec::new(),
        nanocode_home::SessionShell::Disabled,
        None,
    ))
}

async fn run_turn(
    wire: &Arc<Wire>,
    kv: SimSql,
    session: &str,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<String, String> {
    let nanocode = runtime(wire, kv, context)?;
    let (agent, _events) = nanocode
        .spawn()
        .session_id(session)
        .backend::<nanocode::Claude>()
        .model(nanocode::ClaudeModel::Opus55)
        .build()
        .await
        .map_err(|error| format!("open: {error}"))?;
    let turn = agent
        .prompt(PromptRequest::new("look around").request_id("turn-python-only"))
        .await
        .map_err(|error| format!("turn: {error}"))?;
    turn.result()
        .await
        .map(|reply| reply.final_message)
        .map_err(|error| error.to_string())
}

fn offered(body: &str) -> Result<Vec<(String, String)>, String> {
    let parsed: Value =
        serde_json::from_str(body).map_err(|error| format!("request is not JSON: {error}"))?;
    Ok(parsed
        .get("tools")
        .and_then(Value::as_array)
        .map(|tools| {
            tools
                .iter()
                .map(|tool| {
                    let field = |name: &str| {
                        tool.get(name)
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned()
                    };
                    (field("name"), field("description"))
                })
                .collect()
        })
        .unwrap_or_default())
}

fn session(
    seed: u64,
    clock: &Arc<Clock>,
    python_only: Option<bool>,
    id: &str,
) -> Result<(Vec<String>, u64), String> {
    let wire = Arc::new(Wire {
        direct_call: python_only.is_some(),
        calls: AtomicU64::new(0),
        bodies: Atom::new(Vec::new()),
    });
    let label = format!("python_only {python_only:?}");
    let (ended, result) = epoch(
        seed,
        clock,
        &label,
        run_turn(
            &wire,
            SimSql::open(seed, clock),
            id,
            context(python_only, false),
        ),
    );
    match (ended, result) {
        (Ended::Finished, Some(Ok(reply))) if reply == "done" => {}
        (ended, result) => return Err(format!("{label} turn ended {ended:?} with {result:?}")),
    }
    Ok((
        wire.bodies.get().to_vec(),
        wire.calls.load(Ordering::Acquire),
    ))
}

pub fn check(
    seed: u64,
    clock: &Arc<Clock>,
    mutation: crate::steercarry::CarryMutation,
) -> Result<u64, String> {
    use crate::steercarry::CarryMutation;
    let reset: fn() = match mutation {
        CarryMutation::PythonOnlyNoHint => {
            use nanocode_tool_host::sim;
            sim::mutate(sim::Mutation::PythonOnlyNoHint);
            || sim::mutate(sim::Mutation::None)
        }
        CarryMutation::PiPythonOnlyNoShared | CarryMutation::PiPythonOnlyNoImage => {
            use nanocode_backend_pi::sim;
            sim::mutate(if mutation == CarryMutation::PiPythonOnlyNoShared {
                sim::Mutation::PythonOnlyNoShared
            } else {
                sim::Mutation::PythonOnlyNoImage
            });
            || sim::mutate(sim::Mutation::None)
        }
        CarryMutation::CodexPythonOnlyShortOutput | CarryMutation::PythonOnlyNativeSearch => {
            use nanocode_backend_codex::sim;
            sim::mutate(if mutation == CarryMutation::PythonOnlyNativeSearch {
                sim::Mutation::PythonOnlyNativeSearch
            } else {
                sim::Mutation::PythonOnlyShortOutput
            });
            || sim::mutate(sim::Mutation::None)
        }
        CarryMutation::AntigravityPythonOnlyStaleTools => {
            use nanocode_backend_antigravity::sim;
            sim::mutate(sim::Mutation::PythonOnlyStaleTools);
            || sim::mutate(sim::Mutation::None)
        }
        _ => return sessions(seed, clock),
    };
    let result = sessions(seed, clock);
    reset();
    result
}

fn sessions(seed: u64, clock: &Arc<Clock>) -> Result<u64, String> {
    let mut wrong = Vec::new();
    let (bodies, set_calls) = session(seed, clock, Some(true), SESSION_SET)?;
    for (index, body) in bodies.iter().enumerate() {
        let tools = offered(body)?;
        let names = tools
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>();
        if names != ["python"] {
            wrong.push(format!("python-only request {index} offered {names:?}"));
        }
        if let Some((_, description)) = tools.iter().find(|(name, _)| name == "python")
            && (!description.contains("`python` is the primary top-level tool")
                || MOVED
                    .iter()
                    .any(|name| !description.contains(&format!("tools.{name}("))))
        {
            wrong.push(format!(
                "python-only request {index}: python does not describe the moved tools"
            ));
        }
        if !tools
            .iter()
            .any(|(name, description)| name == "python" && description.contains(SERVERS))
        {
            wrong.push(format!(
                "python-only request {index}: python does not list the MCP servers"
            ));
        }
    }
    if !bodies
        .get(1)
        .is_some_and(|body| body.contains(CALL_ID) && body.contains("Bash is not a top-level tool"))
    {
        wrong.push("a direct Bash call in a python-only session was not sent to python".into());
    }
    let (bodies, unset_calls) = session(seed.wrapping_add(1), clock, None, SESSION_UNSET)?;
    let names = bodies
        .first()
        .map(|body| offered(body))
        .transpose()?
        .unwrap_or_default()
        .into_iter()
        .map(|(name, _)| name)
        .collect::<Vec<_>>();
    if MOVED
        .iter()
        .chain(&["WebFetch", "WebSearch", "python", "TodoWrite"])
        .any(|name| !names.iter().any(|offered| offered == name))
    {
        wrong.push(format!("unset session offered {names:?}"));
    }
    let mut calls = set_calls + unset_calls;
    let checkpoint = || Storage::Checkpoint(SimSql::open(seed, clock));
    let gates = || Storage::Facts(Arc::new(nanocode_gatelog::MemoryGates::new()));
    for (harness, store) in [
        (Harness::Claude, gates()),
        (Harness::Claude, checkpoint()),
        (Harness::Codex, checkpoint()),
        (Harness::NativeSearch, checkpoint()),
        (Harness::Pi, checkpoint()),
        (Harness::Antigravity, gates()),
    ] {
        match roundtrip(seed, clock, harness, &store) {
            Ok(count) => calls += count,
            Err(error) => wrong.push(format!("{harness:?}: {error}")),
        }
    }
    if wrong.is_empty() {
        Ok(calls)
    } else {
        Err(format!("python_only: {}", wrong.join("; ")))
    }
}

const GEMINI: &str = "gemini-4-neon";
const PROBE: &str = "direct_probe";
const COMPUTER: &str = "mcp__cua_repl__js";
const CAP: usize = 200_000;

fn payload() -> String {
    "µ".repeat(CAP)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Harness {
    Claude,
    Codex,
    NativeSearch,
    Pi,
    Antigravity,
}

impl Harness {
    fn model(self) -> nanocode::codex::Model {
        if self == Self::NativeSearch {
            nanocode::codex::Model::Custom(nanocode::CustomModel::new("sim-custom"))
        } else {
            nanocode::codex::Model::Astra63
        }
    }
}

enum Storage {
    Checkpoint(SimSql),
    Facts(nanocode_gates::SharedGates),
}

fn build(
    script: &wire::Script,
    store: &Storage,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<nanocode::Runtime<services::Defaults>, String> {
    let builder =
        nanocode::Runtime::<services::Defaults>::builder(context).workspace(std::env::temp_dir());
    let builder = match store {
        Storage::Checkpoint(kv) => builder
            .durability(nanocode::session_store(kv.store()).map_err(|error| error.to_string())?),
        Storage::Facts(gates) => builder.gates(crate::gatetable::facts(
            gates,
            nanocode_tool_host::effects::EffectClass::External,
        )),
    };
    match script.harness {
        Harness::Claude => {
            let client = ClaudeClient::messages_api(
                BASE_URL,
                "sk-sim",
                Duration::from_secs(10),
                Duration::from_secs(600),
            )
            .map_err(|error| error.to_string())?
            .with_transport(script.clone());
            builder.claude(nanocode::ClaudeHarness::new(client))
        }
        Harness::Codex | Harness::NativeSearch => {
            let client = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
                .api_base_url(BASE_URL)
                .transport(nanocode::codex::transport::ResponsesTransport::Https)
                .http_layer(script.clone())
                .model(script.harness.model())
                .store(false)
                .build()
                .map_err(|error| error.to_string())?;
            builder.openai(nanocode::CodexHarness::new(client))
        }
        Harness::Pi => builder.harness(
            nanocode::pi::PiHarness::new()
                .anthropic(nanocode::pi::AnthropicEndpoint {
                    base_url: BASE_URL.to_owned(),
                    api_key: Some("sk-sim".to_owned()),
                    subscription: false,
                })
                .anthropic_sender(Arc::new(script.clone())),
        ),
        Harness::Antigravity => builder.harness(
            nanocode::antigravity::AntigravityHarness::new()
                .endpoint(nanocode::antigravity::Endpoint {
                    base_url: "http://model.sim".to_owned(),
                    auth: nanocode::antigravity::Auth::ApiKey("sim".to_owned()),
                    user_agent: "sim".to_owned(),
                    route: nanocode::antigravity::Route::GeminiApi,
                    notice: None,
                })
                .sender(Arc::new(script.clone()))
                .app_data(std::env::temp_dir()),
        ),
    }
    .build()
    .map_err(|error| error.to_string())
}

async fn turn(
    script: &wire::Script,
    store: &Storage,
    mode: Option<bool>,
    hand: bool,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<(), String> {
    let runtime = build(script, store, context)?;
    if hand {
        runtime.host().attach_hand();
    }
    let (agent, _events) = if mode.is_none() {
        let spawn = runtime.spawn().session_id(SESSION_SET);
        match script.harness {
            Harness::Claude => {
                spawn
                    .backend::<nanocode::Claude>()
                    .model(nanocode::ClaudeModel::Opus55)
                    .build()
                    .await
            }
            Harness::Codex | Harness::NativeSearch => {
                spawn
                    .backend::<nanocode::Codex>()
                    .model(script.harness.model())
                    .build()
                    .await
            }
            Harness::Pi => {
                spawn
                    .backend::<nanocode::pi::Pi>()
                    .model(CLAUDE_MODEL.to_owned())
                    .build()
                    .await
            }
            Harness::Antigravity => {
                spawn
                    .backend::<crate::antigravitydurable::Gemini>()
                    .model(GEMINI)
                    .build()
                    .await
            }
        }
    } else {
        runtime.open_session(SESSION_SET).await
    }
    .map_err(|error| format!("open: {error}"))?;
    let request = PromptRequest::new("look around")
        .request_id(format!("probe-{}", script.bodies.get().len()));
    let reply = agent
        .prompt(request)
        .await
        .map_err(|error| format!("prompt: {error}"))?
        .result()
        .await
        .map_err(|error| format!("result: {error}"))?;
    if reply.final_message != "done" || runtime.host().calls() != u64::from(mode.is_none()) {
        return Err(format!(
            "reply {:?}, direct dispatch count {}",
            reply.final_message,
            runtime.host().calls()
        ));
    }
    if hand {
        runtime
            .host()
            .check_hand_selection(agent.session_id())
            .await?;
    }
    agent.requests_settled().await;
    drop(agent);
    runtime.shutdown().await.map_err(|error| error.to_string())
}

fn roundtrip(
    seed: u64,
    clock: &Arc<Clock>,
    harness: Harness,
    store: &Storage,
) -> Result<u64, String> {
    let script = wire::Script {
        harness,
        bodies: Arc::default(),
    };
    let web = [(true, true), (false, false), (true, false), (false, true)];
    let python = [false, true]
        .into_iter()
        .flat_map(|hand| web.map(|pair| (Some(true), hand, Some(pair))));
    let initial = [
        (None, false, None),
        (Some(true), false, None),
        (Some(true), false, None),
    ];
    for (mode, hand, backend) in
        initial
            .into_iter()
            .chain(python)
            .chain([(Some(false), false, None)])
    {
        let start = script.bodies.get().len();
        let mut context = context(mode, backend.is_some() || harness == Harness::NativeSearch);
        if let Some((search, fetch)) = backend {
            let settings = &mut Arc::get_mut(&mut context).expect("fresh context").settings;
            settings.web_search_command = (!search).then(Vec::new);
            settings.web_fetch_command = (!fetch).then(Vec::new);
        }
        let label = format!("python-only {harness:?} {mode:?}");
        let (ended, result) = epoch(
            seed,
            clock,
            &label,
            turn(&script, store, mode, hand, context),
        );
        match (ended, result) {
            (Ended::Finished, Some(Ok(()))) => {}
            (ended, result) => return Err(format!("{label}: {ended:?}, {result:?}")),
        }
        let requests = script.bodies.get();
        let expected = match start {
            0 => 2,
            2 => 3,
            _ => 1,
        };
        if requests.len() - start != expected {
            return Err(format!(
                "{label}: expected {expected} requests, got {}",
                requests.len() - start
            ));
        }
        if mode == Some(true) {
            let (search, fetch) = backend.unwrap_or((
                harness == Harness::NativeSearch || harness == Harness::Antigravity,
                false,
            ));
            for body in &requests[start..] {
                check_python_catalog(harness, body, search, fetch)?;
            }
        }
    }
    check_roundtrip(harness, &script.bodies.get())
}

fn check_roundtrip(harness: Harness, bodies: &[Arc<str>]) -> Result<u64, String> {
    let [fresh, direct, switched, refused, result, .., restored] = bodies else {
        return Err(format!("missing model requests, saw {}", bodies.len()));
    };
    for body in [fresh, direct, restored] {
        let tools = definitions(body)?;
        if !tools.iter().any(|tool| tool["name"] == PROBE)
            || (harness == Harness::NativeSearch
                && !tools.iter().any(|tool| tool["type"] == "web_search"))
        {
            return Err(format!("missing direct tools: {:?}", names(&tools)));
        }
    }
    let stale = if harness == Harness::NativeSearch {
        "tool_search"
    } else {
        PROBE
    };
    let hint = format!("{stale} is not a top-level tool");
    if !refused.contains(&hint) || !refused.contains("`python`") {
        return Err("missing direct-call refusal and Python hint".into());
    }
    for body in [switched, restored] {
        if !body.contains("prior-direct-result") || !history_call(body, PROBE)? {
            return Err("mode change dropped the prior direct call or result".into());
        }
    }
    if !history_call(restored, "python")? || !restored.contains(&hint) {
        return Err("returning to direct tools dropped the Python round".into());
    }
    if !result.contains(&payload()) {
        return Err(format!(
            "missing {CAP}-character Python result (request {} bytes)",
            result.len()
        ));
    }
    if !result.contains("iVBORw0KGgo") || !result.contains("image/png") {
        return Err("nested screenshot missing from Python result".into());
    }
    Ok(bodies.len() as u64)
}

fn check_python_catalog(
    harness: Harness,
    body: &str,
    search: bool,
    fetch: bool,
) -> Result<(), String> {
    let mut tools = definitions(body)?;
    if harness == Harness::NativeSearch && search {
        let index = tools
            .iter()
            .position(|tool| tool["type"] == "web_search" && tool["external_web_access"] == true)
            .ok_or("missing native Responses web_search")?;
        tools.remove(index);
    }
    if tools.len() != 1 || names(&tools) != ["python"] {
        return Err(format!("python-only request offered {:?}", names(&tools)));
    }
    let description = tools
        .first()
        .and_then(|tool| tool["description"].as_str())
        .unwrap_or_default();
    for (name, expected) in [
        ("TodoWrite", false),
        ("update_plan", false),
        ("WebSearch", harness == Harness::Claude && search),
        ("WebFetch", harness == Harness::Claude && fetch),
        ("search_web", harness == Harness::Antigravity && search),
        ("web__run", harness == Harness::Codex && (search || fetch)),
    ] {
        if description.contains(&format!("tools.{name}(")) != expected {
            return Err(format!("{harness:?} nested {name} expected {expected}"));
        }
    }
    if !description.contains(SERVERS) || !description.contains(COMPUTER) {
        return Err("missing computer use or MCP server in Python catalog".into());
    }
    Ok(())
}

pub(crate) fn names(tools: &[Value]) -> Vec<&str> {
    tools
        .iter()
        .filter_map(|tool| tool["name"].as_str().or_else(|| tool["type"].as_str()))
        .collect()
}

pub(crate) fn definitions(body: &str) -> Result<Vec<Value>, String> {
    let request: Value = serde_json::from_str(body).map_err(|error| error.to_string())?;
    let mut tools = Vec::new();
    let additions = request["input"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|item| item["type"] == "additional_tools");
    for item in std::iter::once(&request).chain(additions) {
        for tool in item["tools"].as_array().into_iter().flatten() {
            if tool["type"] == "namespace" && tool["name"] == "functions" {
                let children = tool["tools"]
                    .as_array()
                    .ok_or("invalid functions namespace")?;
                tools.extend(children.iter().cloned());
            } else if let Some(declarations) = tool["functionDeclarations"].as_array() {
                tools.extend(declarations.iter().cloned());
            } else {
                tools.push(tool.clone());
            }
        }
    }
    for message in request["messages"].as_array().into_iter().flatten() {
        if message["role"] != "system" {
            continue;
        }
        for block in message["content"].as_array().into_iter().flatten() {
            let tool = &block["tool"];
            match block["type"].as_str() {
                Some("tool_addition") => {
                    let definition = &tool["definition"];
                    tools.retain(|old| old["name"] != definition["name"]);
                    tools.push(definition.clone());
                }
                Some("tool_removal") => tools.retain(|old| old["name"] != tool["name"]),
                _ => {}
            }
        }
    }
    Ok(tools)
}

fn history_call(body: &str, name: &str) -> Result<bool, String> {
    let request: Value = serde_json::from_str(body).map_err(|error| error.to_string())?;
    for field in ["messages", "contents", "input"] {
        for item in request[field].as_array().into_iter().flatten() {
            if (item["type"] == "function_call" && item["name"] == name)
                || item["content"].as_array().is_some_and(|items| {
                    items
                        .iter()
                        .any(|block| block["type"] == "tool_use" && block["name"] == name)
                })
                || item["parts"].as_array().is_some_and(|parts| {
                    parts
                        .iter()
                        .any(|part| part["functionCall"]["name"] == name)
                })
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}
