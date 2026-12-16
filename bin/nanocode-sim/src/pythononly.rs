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

fn runtime(wire: &Arc<Wire>, kv: SimSql) -> Result<Nanocode, String> {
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
    Nanocode::builder()
        .runner_management(false)
        .tool_provider(dispatch)
        .workspace(std::env::temp_dir())
        .durability(store)
        .claude(nanocode::ClaudeHarness::new(client))
        .build()
        .map_err(|error| format!("runtime: {error}"))
}

fn scope(python_only: Option<bool>) -> Arc<nanocode_home::SessionScope> {
    let web = |verb: &str| Some(vec!["web".to_owned(), verb.to_owned()]);
    Arc::new(nanocode_home::SessionScope {
        settings: Arc::new(nanocode_home::SessionSettings {
            exact_instructions: true,
            no_subagents: Some(true),
            disable_todo_tool: Some(true),
            disable_background_tasks_tool: Some(true),
            web_search_command: web("search"),
            web_fetch_command: web("fetch"),
            python_only,
            ..Default::default()
        }),
        nanocode_home: PathBuf::from("/sim-home"),
        environment: Vec::new(),
        pass_env: Vec::new(),
        pyrepl_bin: None,
        pre_tool_hook: None,
    })
}

async fn run_turn(wire: &Arc<Wire>, kv: SimSql, session: &str) -> Result<String, String> {
    let nanocode = runtime(wire, kv)?;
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
        scope(python_only).run(run_turn(&wire, SimSql::open(seed, clock), id)),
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

pub fn check(seed: u64, clock: &Arc<Clock>) -> Result<u64, String> {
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
        .chain(&["WebFetch", "WebSearch", "python"])
        .any(|name| !names.iter().any(|offered| offered == name))
    {
        wrong.push(format!("unset session offered {names:?}"));
    }
    if wrong.is_empty() {
        Ok(set_calls + unset_calls)
    } else {
        Err(format!("python_only: {}", wrong.join("; ")))
    }
}
