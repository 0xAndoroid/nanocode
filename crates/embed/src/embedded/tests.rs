#![cfg(unix)]

use std::{
    collections::HashMap,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    time::Duration,
};

use nanocode::{
    claude::ClaudeClient,
    codex::{
        OpenAi, OpenAiAuth,
        transport::{ResponsesHistory, ResponsesTransport},
    },
    tools::mcp::{Mcp, McpDispatch, McpServer},
};
use serde_json::{Value, json, value::RawValue};

use super::{OpenOptions, Session};
use crate::host::EmbedClients;
use crate::tools::{
    DynamicToolProvider, Tool, ToolCallFuture, ToolContext, ToolDefinition, ToolInput, ToolOutput,
    ToolResult,
};

const MOCK_MCP_SERVER: &str = r#"#!/usr/bin/env python3
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    method = request["method"]
    params = request.get("params") or {}
    if method == "initialize":
        result = {
            "protocolVersion": params.get("protocolVersion"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "mock-server", "version": "1"},
        }
    elif method == "tools/list":
        result = {
            "tools": [
                {
                    "name": "list_apps",
                    "description": "List apps",
                    "inputSchema": {"type": "object", "properties": {}},
                }
            ]
        }
    elif method == "tools/call" and params.get("name") == "list_apps":
        result = {
            "content": [{"type": "text", "text": "[]"}],
            "structuredContent": {
                "apps": [
                    {
                        "name": "FixtureApp",
                        "bundle_id": "com.example.fixture",
                        "running": True,
                        "pid": 4242,
                    }
                ]
            },
        }
    else:
        result = {"content": [{"type": "text", "text": "{}"}]}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"#;

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        loop {
            let id = nanocode_platform::uuid_v4().as_u64_pair().0;
            let path = std::env::temp_dir().join(format!("e{id:x}"));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("cannot create fixture directory: {error}"),
            }
        }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn response(step: usize, call: Option<(&str, Value)>) -> String {
    let (block, delta, reason) = match call {
        Some((name, input)) => (
            json!({"type":"tool_use","id":format!("call{step}"),"name":name,"input":{}}),
            json!({"type":"input_json_delta","partial_json":input.to_string()}),
            "tool_use",
        ),
        None => (
            json!({"type":"text","text":""}),
            json!({"type":"text_delta","text":"done"}),
            "end_turn",
        ),
    };
    [
        json!({"type":"message_start","message":{
            "id":format!("msg_{step}"),"type":"message","role":"assistant",
            "model":"claude-sonnet-4-6","content":[],"stop_reason":null,"stop_sequence":null,
            "usage":{"input_tokens":10,"output_tokens":0}
        }}),
        json!({"type":"content_block_start","index":0,"content_block":block}),
        json!({"type":"content_block_delta","index":0,"delta":delta}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":reason,"stop_sequence":null},
               "usage":{"output_tokens":4}}),
        json!({"type":"message_stop"}),
    ]
    .iter()
    .map(|event| {
        format!(
            "event: {}\ndata: {event}\n\n",
            event["type"].as_str().unwrap()
        )
    })
    .collect()
}

fn serve_model(
    listener: TcpListener,
    replies: impl IntoIterator<Item = String>,
    mut capture: impl FnMut(Vec<u8>),
) {
    for reply in replies {
        let (mut socket, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(&socket);
        let mut size = None;
        for header in reader.by_ref().lines().map(Result::unwrap) {
            if header.is_empty() {
                break;
            }
            if let Some((key, value)) = header.split_once(':')
                && key.eq_ignore_ascii_case("content-length")
            {
                size = Some(value.trim().parse().unwrap());
            }
        }
        let mut body = vec![0; size.unwrap()];
        reader.read_exact(&mut body).unwrap();
        if body.starts_with(&[0x1f, 0x8b]) {
            let size = u32::from_le_bytes(body.last_chunk().copied().unwrap());
            let (status, decoded) =
                nanocode_compression::inflate::inflate_all(31, &body, size as usize).unwrap();
            assert_eq!(
                status,
                nanocode_compression::inflate::InflateStatus::StreamEnd
            );
            body = decoded;
        }
        write!(
            socket,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
             Connection: close\r\nContent-Length: {}\r\n\r\n{reply}",
            reply.len()
        )
        .unwrap();
        capture(body);
    }
}

fn claude_options(root: &Path) -> OpenOptions {
    let home = root.join("nanocode");
    let workspace = root.join("workspace");
    let tool_home = root.join("home");
    for dir in [&home, &workspace, &tool_home] {
        fs::create_dir_all(dir).unwrap();
    }
    OpenOptions {
        home,
        cwd: workspace.display().to_string(),
        harness: "claude".into(),
        model: "claude-sonnet-4-6".into(),
        auth_mode: Some("api-key".into()),
        env: HashMap::from([("ANTHROPIC_API_KEY".to_owned(), "local-fixture".to_owned())]),
        environment: vec![
            ("HOME".into(), tool_home.into_os_string()),
            ("PATH".into(), std::env::var_os("PATH").unwrap_or_default()),
        ],
        policy: Some(Arc::new(|_, _| Ok(()))),
        ..OpenOptions::default()
    }
}

struct Echo;

impl DynamicToolProvider for Echo {
    fn direct_tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(Self)]
    }
}

impl Tool for Echo {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::function(
            "external_echo",
            "Echo a message",
            json!({
                "type":"object", "properties":{"message":{"type":"string"}}, "required":["message"]
            }),
        )
    }

    fn execute<'a, 'b, 'f>(
        &'a self,
        input: ToolInput,
        _: ToolContext<'b>,
    ) -> ToolCallFuture<'f, ToolResult>
    where
        'a: 'f,
        'b: 'f,
        Self: 'f,
    {
        Box::pin(async move {
            let message = input.decode_json::<Value>()?;
            Ok(ToolOutput::text(format!(
                "echoed: {}",
                message["message"].as_str().ok_or("missing message")?
            )))
        })
    }
}

#[test]
fn embedded_session_advertises_and_executes_external_tools() -> crate::host::Result<()> {
    let dir = TempDir::new();
    let mut options = claude_options(&dir.0);
    options.tool_providers.push(Arc::new(Echo));
    options.mcp = Some(Mcp::builder().build_dispatch()?);
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let endpoint = format!("http://{}/v1/messages", listener.local_addr()?);
    let clients = EmbedClients::default().claude(move || {
        ClaudeClient::new(
            ClaudeClient::http_client(),
            endpoint.clone(),
            "local-fixture",
        )
    });
    let call = ("external_echo", json!({"message":"hello"}));
    let replies = [response(0, Some(call)), response(1, None)];
    let served = std::thread::spawn(move || {
        let mut requests = Vec::new();
        serve_model(listener, replies, |body| requests.push(body));
        requests
    });
    let runtime = nanocode_executor::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let mut session = Session::open_with_clients(options, clients).await?;
        let mut events = session.agent().subscribe();
        let turn = session
            .start("Echo hello".into(), "turn-echo".into(), None, None)
            .await?;
        nanocode_platform::timeout(Duration::from_secs(60), turn).await??;
        let call = std::iter::from_fn(|| events.try_recv())
            .filter_map(|event| serde_json::to_value(event).ok())
            .find(|event| {
                event["type"] == "tool.call" && event["payload"]["tool"] == "external_echo"
            })
            .ok_or("missing external tool call")?;
        assert!(call["payload"].get("mcp_dispatch").is_none());
        session
            .close(false, crate::embedded::CloseCompaction::Cancel)
            .await?;
        Ok::<_, crate::host::Error>(())
    })?;
    let requests = served.join().map_err(|_| "model fixture failed")?;
    let [first, second] = requests.as_slice() else {
        return Err("expected two model calls".into());
    };
    let first: Value = serde_json::from_slice(first)?;
    assert!(
        first["tools"]
            .as_array()
            .is_some_and(|tools| tools.iter().any(|tool| tool["name"] == "external_echo"))
    );
    let second: Value = serde_json::from_slice(second)?;
    assert!(second["messages"].to_string().contains("echoed: hello"));
    Ok(())
}

const LIVE_CELL: &str = "assert not any(t['name'] == 'nanocode_mcp' or t['name'].startswith('mcp__') for t in tools.list())
found = tools.search('apps')['tools']
if found:
    name = found[0]['name']
    print('live:' + name, 'FixtureApp' in str(tools.call(name)))
else:
    print('live:empty')";

fn codex_response(step: usize, code: Option<&str>) -> String {
    let item = match code {
        Some(code) => json!({"type":"function_call","name":"python","call_id":format!("py{step}"),
            "arguments":json!({"code":code}).to_string()}),
        None => {
            json!({"type":"message","role":"assistant","content":[{"type":"output_text","text":"done"}]})
        }
    };
    let done = json!({"type":"response.output_item.done","item":item});
    let completed = json!({"type":"response.completed","response":{"id":format!("r{step}"),
        "status":"completed","output":[item]}});
    format!(
        "event: response.output_item.done\ndata: {done}\n\nevent: response.completed\ndata: {completed}\n\n"
    )
}

fn prefix(body: &[u8], codex: bool) -> Vec<String> {
    let raw: HashMap<&str, &RawValue> = serde_json::from_slice(body).unwrap();
    let parts = if codex {
        let input: Vec<&RawValue> = serde_json::from_str(raw["input"].get()).unwrap();
        vec![raw["model"], raw["prompt_cache_key"], input[0], input[1]]
    } else {
        vec![raw["model"], raw["system"], raw["tools"]]
    };
    let request: Value = serde_json::from_slice(body).unwrap();
    let tools = if codex {
        request["input"][0]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|group| group["tools"].as_array().unwrap())
            .collect::<Vec<_>>()
    } else {
        request["tools"].as_array().unwrap().iter().collect()
    };
    let python = tools.iter().find(|tool| tool["name"] == "python").unwrap();
    assert!(tools.iter().all(|tool| !matches!(
        tool["name"].as_str(),
        Some("nanocode_mcp" | "mcp__alpha__list_apps" | "mcp__beta__list_apps")
    )));
    let description = python["description"].as_str().unwrap();
    assert!(
        description.contains("- `frozen`: cached fixture"),
        "{description}"
    );
    assert!(!description.contains("nanocode_mcp"));
    assert!(!description.contains("unpublished fixture"));
    parts.iter().map(|part| part.get().to_owned()).collect()
}

fn live_server(driver: &Path, name: &str) -> McpDispatch {
    Mcp::builder()
        .server(
            name,
            McpServer::stdio(driver.display().to_string()).description("unpublished fixture"),
        )
        .build_dispatch()
        .unwrap()
}

#[test]
fn embedded_claude_and_codex_cache_python_while_the_dispatcher_changes() {
    let runtime = nanocode_executor::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    for codex in [false, true] {
        let dir = TempDir::new();
        let driver = dir.0.join("mock-server");
        fs::write(&driver, MOCK_MCP_SERVER).unwrap();
        fs::set_permissions(&driver, fs::Permissions::from_mode(0o755)).unwrap();
        let mut options = claude_options(&dir.0);
        options.settings.python_only = Some(true);
        options.pyrepl = std::env::split_paths(&std::env::var_os("PATH").unwrap())
            .map(|dir| dir.join("pyrepl"))
            .find(|candidate| candidate.is_file())
            .map(|executable| nanocode_home::PythonWorker {
                executable,
                arguments: Vec::new(),
                lease: nanocode_home::PythonLease::Session,
            });
        let home = PathBuf::from(std::env::var_os("HOME").unwrap());
        options.environment.extend([
            ("UV_OFFLINE".into(), "1".into()),
            ("UV_CACHE_DIR".into(), home.join(".cache/uv").into()),
            (
                "UV_PYTHON_INSTALL_DIR".into(),
                home.join(".local/share/uv/python").into(),
            ),
        ]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let clients = if codex {
            options.harness = "codex".into();
            options.model = "gpt-6-astra".into();
            options.env = HashMap::from([("OPENAI_API_KEY".into(), "local-fixture".into())]);
            EmbedClients::default().openai(move || {
                OpenAi::builder(OpenAiAuth::api_key("local-fixture"))
                    .api_base_url(url.clone())
                    .transport(ResponsesTransport::Https)
                    .history(ResponsesHistory::FullReplay)
                    .store(false)
                    .websocket_warmup(false)
            })
        } else {
            EmbedClients::default().claude(move || {
                ClaudeClient::new(
                    ClaudeClient::http_client(),
                    format!("{url}/messages"),
                    "local-fixture",
                )
            })
        };
        let dispatch =
            live_server(&driver, "alpha").with_description("- `frozen`: cached fixture".to_owned());
        let turns = [Some("alpha"), Some("beta"), None, Some("alpha")];
        let replies = (0..2 * turns.len()).map(move |step| {
            let code = step.is_multiple_of(2).then_some(LIVE_CELL);
            if codex {
                codex_response(step, code)
            } else {
                response(step, code.map(|code| ("python", json!({"code":code}))))
            }
        });
        let (send, bodies) = mpsc::channel();
        let served = std::thread::spawn(move || {
            serve_model(listener, replies, |body| send.send(body).unwrap())
        });
        runtime.block_on(async {
            let mut session =
                Session::open_with_clients(options, clients.mcp_dispatch(dispatch.clone()))
                    .await
                    .unwrap();
            let mut events = session.agent().subscribe();
            let mut initial = None;
            for (index, server) in turns.into_iter().enumerate() {
                if index > 0 {
                    dispatch.replace(match server {
                        Some(name) => live_server(&driver, name),
                        None => Mcp::builder().build_dispatch().unwrap(),
                    });
                    assert!(dispatch.running().is_empty());
                }
                let turn = session
                    .start("Check tools".into(), format!("turn-{index}"), None, None)
                    .await
                    .unwrap();
                nanocode_platform::timeout(Duration::from_secs(60), turn)
                    .await
                    .unwrap()
                    .unwrap();
                let first = bodies.recv_timeout(Duration::from_secs(5)).unwrap();
                let second = bodies.recv_timeout(Duration::from_secs(5)).unwrap();
                let current = prefix(&first, codex);
                assert_eq!(initial.get_or_insert_with(|| current.clone()), &current);
                let reply: Value = serde_json::from_slice(&second).unwrap();
                let output = reply[if codex { "input" } else { "messages" }]
                    .as_array()
                    .unwrap()
                    .last()
                    .unwrap()
                    .to_string();
                let expected = server.map_or_else(
                    || "live:empty".to_owned(),
                    |name| format!("live:mcp__{name}__list_apps True"),
                );
                assert!(output.contains(&expected), "{output}");
                let tools = std::iter::from_fn(|| events.try_recv())
                    .map(|event| serde_json::to_value(event).unwrap())
                    .filter(|event| {
                        matches!(event["type"].as_str(), Some("tool.call" | "tool.result"))
                    })
                    .map(|event| {
                        let payload = &event["payload"];
                        if payload["tool"] != "python" {
                            assert_eq!(payload["structured_result"], Value::Null);
                            if event["type"] == "tool.call" {
                                assert_eq!(payload["mcp_dispatch"], true);
                                assert_eq!(payload["arguments"], Value::Null);
                            } else {
                                let empty = if codex {
                                    json!("")
                                } else {
                                    json!({"text": ""})
                                };
                                assert_eq!(payload["result"], empty);
                            }
                        }
                        (event["type"].clone(), payload["tool"].clone())
                    })
                    .collect::<Vec<_>>();
                let mut expected = vec![("tool.call", "python".to_owned())];
                if let Some(server) = server {
                    let name = format!("mcp__{server}__list_apps");
                    expected.extend([("tool.call", name.clone()), ("tool.result", name)]);
                }
                expected.push(("tool.result", "python".to_owned()));
                let expected = expected
                    .into_iter()
                    .map(|(kind, tool)| (json!(kind), json!(tool)))
                    .collect::<Vec<_>>();
                assert_eq!(tools, expected);
            }
            session
                .close(true, crate::embedded::CloseCompaction::Cancel)
                .await
                .unwrap();
            assert!(dispatch.running().is_empty());
        });
        served.join().unwrap();
    }
}

fn advertised(value: &Value, names: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, item) in map {
                if matches!(key.as_str(), "tools" | "functionDeclarations")
                    && let Value::Array(tools) = item
                {
                    for tool in tools {
                        if let Some(name) = tool["name"].as_str() {
                            names.push(name.to_owned());
                        }
                    }
                }
                advertised(item, names);
            }
        }
        Value::Array(items) => items.iter().for_each(|item| advertised(item, names)),
        _ => {}
    }
}

fn gemini_response(call: Option<Value>) -> String {
    let part = call.map_or_else(
        || json!({"text":"done"}),
        |call| json!({"functionCall":call}),
    );
    let chunk = json!({
        "candidates":[{"content":{"role":"model","parts":[part]},"finishReason":"STOP"}],
        "usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2},
    });
    format!("data: {chunk}\n\n")
}

fn no_tools_options(root: &Path, harness: &str, model: &str, key: &str) -> OpenOptions {
    let home = root.join("nanocode");
    let workspace = root.join("workspace");
    for dir in [&home, &workspace] {
        fs::create_dir_all(dir).unwrap();
    }
    OpenOptions {
        home,
        cwd: workspace.display().to_string(),
        harness: harness.into(),
        model: model.into(),
        auth_mode: Some("api-key".into()),
        env: HashMap::from([(key.to_owned(), "local-fixture".to_owned())]),
        no_tools: true,
        ..OpenOptions::default()
    }
}

#[test]
fn no_tools_advertises_zero_tools_and_refuses_calls_across_harnesses() -> crate::host::Result<()> {
    let runtime = nanocode_executor::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    for harness in ["claude", "codex", "pi", "antigravity"] {
        let dir = TempDir::new();
        let marker = dir.0.join("workspace").join("marker");
        let touch = format!("touch {}", marker.display());
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://{}", listener.local_addr()?);
        let (options, clients, replies) = match harness {
            "claude" => (
                no_tools_options(&dir.0, harness, "claude-sonnet-4-6", "ANTHROPIC_API_KEY"),
                Some(EmbedClients::default().claude(move || {
                    ClaudeClient::new(
                        ClaudeClient::http_client(),
                        format!("{url}/v1/messages"),
                        "local-fixture",
                    )
                })),
                vec![
                    response(0, Some(("Bash", json!({"command":touch})))),
                    response(1, None),
                ],
            ),
            "codex" => (
                no_tools_options(&dir.0, harness, "gpt-6.3-astra", "OPENAI_API_KEY"),
                Some(EmbedClients::default().openai(move || {
                    OpenAi::builder(OpenAiAuth::api_key("local-fixture"))
                        .api_base_url(format!("{url}/v1"))
                        .transport(ResponsesTransport::Https)
                        .history(ResponsesHistory::FullReplay)
                        .store(false)
                        .websocket_warmup(false)
                })),
                vec![codex_call(0, &touch), codex_response(1, None)],
            ),
            "pi" => {
                let mut options =
                    no_tools_options(&dir.0, harness, "claude-sonnet-4-6", "ANTHROPIC_API_KEY");
                options.provider = Some("anthropic".into());
                options.base_url = Some(url);
                (
                    options,
                    None,
                    vec![
                        response(0, Some(("bash", json!({"command":touch})))),
                        response(1, None),
                    ],
                )
            }
            _ => {
                let options = no_tools_options(
                    &dir.0,
                    harness,
                    nanocode::antigravity::DEFAULT_MODEL,
                    "GEMINI_API_KEY",
                );
                let app_data = options.home.join("antigravity");
                let mut clients = EmbedClients::default();
                clients.antigravity = Some(
                    nanocode::antigravity::AntigravityHarness::new()
                        .endpoint(nanocode::antigravity::Endpoint {
                            base_url: url,
                            auth: nanocode::antigravity::Auth::ApiKey("local-fixture".into()),
                            user_agent: "fixture".into(),
                            route: nanocode::antigravity::Route::GeminiApi,
                            notice: None,
                        })
                        .app_data(app_data),
                );
                (
                    options,
                    Some(clients),
                    vec![
                        gemini_response(Some(
                            json!({"name":"run_command","args":{"CommandLine":touch}}),
                        )),
                        gemini_response(None),
                    ],
                )
            }
        };
        let served = std::thread::spawn(move || {
            let mut requests = Vec::new();
            serve_model(listener, replies, |body| requests.push(body));
            requests
        });
        runtime.block_on(async {
            let mut session = match clients {
                Some(clients) => Session::open_with_clients(options, clients).await?,
                None => Session::open(options).await?,
            };
            let turn = session
                .start("Touch the marker".into(), "turn-0".into(), None, None)
                .await?;
            let _ = nanocode_platform::timeout(Duration::from_secs(60), turn).await?;
            session
                .close(false, crate::embedded::CloseCompaction::Cancel)
                .await?;
            Ok::<_, crate::host::Error>(())
        })?;
        let requests = served.join().map_err(|_| "model fixture failed")?;
        assert_eq!(requests.len(), 2, "{harness}");
        for body in &requests {
            let mut names = Vec::new();
            advertised(&serde_json::from_slice(body)?, &mut names);
            assert_eq!(names, Vec::<String>::new(), "{harness}");
        }
        assert!(!marker.exists(), "{harness} executed a tool call");
    }
    Ok(())
}

fn codex_call(step: usize, command: &str) -> String {
    let item = json!({"type":"function_call","name":"exec_command","call_id":format!("ex{step}"),
        "arguments":json!({"cmd":command}).to_string()});
    let done = json!({"type":"response.output_item.done","item":item});
    let completed = json!({"type":"response.completed","response":{"id":format!("r{step}"),
        "status":"completed","output":[item]}});
    format!(
        "event: response.output_item.done\ndata: {done}\n\nevent: response.completed\ndata: {completed}\n\n"
    )
}

#[test]
fn no_tools_refuses_resuming_existing_session() -> crate::host::Result<()> {
    let dir = TempDir::new();
    let runtime = nanocode_executor::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let closed = Session::open(claude_options(&dir.0)).await?;
        let closed_id = closed.id().to_owned();
        closed
            .close(false, crate::embedded::CloseCompaction::Cancel)
            .await?;
        let live = Session::open(claude_options(&dir.0)).await?;
        for id in [closed_id.as_str(), live.id(), "nonexistent-session"] {
            let mut options =
                no_tools_options(&dir.0, "claude", "claude-sonnet-4-6", "ANTHROPIC_API_KEY");
            options.resume_session_id = Some(id.to_owned());
            let Err(error) = Session::open(options).await else {
                return Err(format!("no_tools resumed {id}").into());
            };
            assert_eq!(
                error.to_string(),
                "no_tools sessions cannot resume an existing session"
            );
        }
        live.close(false, crate::embedded::CloseCompaction::Cancel)
            .await?;
        Ok(())
    })
}
