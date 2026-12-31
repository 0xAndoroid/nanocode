#![cfg(unix)]

use std::{
    collections::HashMap,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    os::unix::fs::PermissionsExt,
    panic::AssertUnwindSafe,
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
    gates::log,
    tools::mcp::{Mcp, McpDispatch, McpServer},
};
use nanocode_http::layer;
use serde_json::{Value, json, value::RawValue};

use super::{CloseCompaction::Cancel, OpenOptions, Session};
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

fn read_request(socket: &TcpStream) -> Option<Vec<u8>> {
    let mut reader = BufReader::new(socket);
    let mut lines = reader.by_ref().lines().map(Result::unwrap);
    lines.next()?;
    let mut size = None;
    for header in lines {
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
    Some(body)
}

fn serve_model(
    listener: TcpListener,
    replies: impl IntoIterator<Item = String>,
    mut capture: impl FnMut(Vec<u8>),
) {
    let (send, requests) = mpsc::channel();
    std::thread::spawn(move || {
        for socket in listener.incoming() {
            let send = send.clone();
            std::thread::spawn(move || {
                let request = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    let socket = socket.unwrap();
                    read_request(&socket).map(|body| (socket, body))
                }));
                if let Some(request) = request.transpose() {
                    let _ = send.send(request);
                }
            });
        }
    });
    for reply in replies {
        let (mut socket, body) = requests
            .recv()
            .unwrap()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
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
            .start("Echo hello", "turn-echo".into(), None, None)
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
            "arguments":json!({"description":"Run Python","code":code}).to_string()}),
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
                response(
                    step,
                    code.map(|code| ("python", json!({"description":"Run Python","code":code}))),
                )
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
                    .start("Check tools", format!("turn-{index}"), None, None)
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

struct WithoutPreconnect;

impl layer::Layer for WithoutPreconnect {
    fn send<'a>(
        &'a self,
        request: layer::Request,
        next: layer::Next<'a>,
    ) -> layer::BoxFuture<'a, Result<layer::Response, layer::Error>> {
        next.send(request)
    }
}

fn scripted_model(
    root: &Path,
    harness: &str,
    url: String,
    touch: &str,
) -> (OpenOptions, Option<EmbedClients>, Vec<String>) {
    match harness {
        "claude" => (
            no_tools_options(root, harness, "claude-sonnet-4-6", "ANTHROPIC_API_KEY"),
            Some(EmbedClients::default().claude(move || {
                ClaudeClient::new(
                    ClaudeClient::http_client(),
                    format!("{url}/v1/messages"),
                    "local-fixture",
                )
                .with_http_layer(WithoutPreconnect)
            })),
            vec![
                response(0, Some(("Bash", json!({"command":touch})))),
                response(1, None),
            ],
        ),
        "codex" => (
            no_tools_options(root, harness, "gpt-6.3-astra", "OPENAI_API_KEY"),
            Some(EmbedClients::default().openai(move || {
                OpenAi::builder(OpenAiAuth::api_key("local-fixture"))
                    .api_base_url(format!("{url}/v1"))
                    .transport(ResponsesTransport::Https)
                    .history(ResponsesHistory::FullReplay)
                    .store(false)
                    .websocket_warmup(false)
            })),
            vec![codex_call(0, touch), codex_response(1, None)],
        ),
        "pi" => {
            let mut options =
                no_tools_options(root, harness, "claude-sonnet-4-6", "ANTHROPIC_API_KEY");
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
                root,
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
        let (options, clients, replies) = scripted_model(&dir.0, harness, url, &touch);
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
                .start("Touch the marker", "turn-0".into(), None, None)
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

fn fork_response(harness: &str, step: usize, code: Option<&str>) -> String {
    match harness {
        "codex" => codex_response(step, code),
        "antigravity" => {
            gemini_response(code.map(
                |code| json!({"name":"python","args":{"description":"Run Python","code":code}}),
            ))
        }
        _ => response(
            step,
            code.map(|code| ("python", json!({"description":"Run Python","code":code}))),
        ),
    }
}

async fn prompt(session: &mut Session, text: &str) -> crate::host::Result<()> {
    let turn = session.start(text, text.into(), None, None).await?;
    nanocode_platform::timeout(Duration::from_secs(60), turn).await??;
    Ok(())
}

#[test]
fn a_closed_session_releases_its_gate_store() -> crate::host::Result<()> {
    let runtime = nanocode_executor::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    for (harness, compacts) in [
        ("claude", true),
        ("codex", false),
        ("pi", true),
        ("antigravity", true),
    ] {
        let dir = TempDir::new();
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://{}", listener.local_addr()?);
        let (options, clients, _) = scripted_model(&dir.0, harness, url, "true");
        let wal = options.home.join("gates.sqlite-wal");
        let replies: Vec<String> = (0..4)
            .map(|step| {
                fork_response(harness, step, None).replace("done", "<summary>done</summary>")
            })
            .collect();
        std::thread::spawn(move || serve_model(listener, replies, drop));
        runtime.block_on(async {
            let mut session = match clients {
                Some(clients) => Session::open_with_clients(options, clients).await?,
                None => Session::open(options).await?,
            };
            for text in ["first", "second"] {
                prompt(&mut session, text).await?;
            }
            let agent = session.agent().downgrade();
            if compacts {
                let ticket = session
                    .begin_compaction(None)
                    .await?
                    .ok_or("nothing to compact")?;
                let receipt =
                    nanocode_platform::timeout(Duration::from_secs(60), ticket.receipt()).await?;
                assert_eq!(receipt.status(), "installed", "{harness}");
            }
            assert!(wal.exists());
            session.close(false, Cancel).await?;
            let released = async {
                while wal.exists() {
                    nanocode_platform::sleep(Duration::from_millis(5)).await;
                }
            };
            nanocode_platform::timeout(Duration::from_secs(5), released)
                .await
                .map_err(|_| format!("a weak {harness} agent kept the gate store open"))?;
            assert!(agent.upgrade().is_none());
            Ok::<_, crate::host::Error>(())
        })?;
    }
    Ok(())
}

#[test]
fn reading_a_committed_binding_closes_the_gate_store() -> crate::host::Result<()> {
    let dir = TempDir::new();
    let runtime = nanocode_executor::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    for _ in 0..20 {
        let binding = runtime.block_on(crate::read_committed_host_binding(&dir.0, "missing"))?;
        assert!(binding.is_none());
        assert!(!dir.0.join("gates.sqlite-wal").exists());
    }
    Ok(())
}

fn assert_same_body(a: &[u8], b: &[u8]) {
    if a != b {
        let at = a
            .iter()
            .zip(b)
            .position(|(a, b)| a != b)
            .unwrap_or(a.len().min(b.len()));
        let excerpt = |bytes: &[u8]| {
            String::from_utf8_lossy(&bytes[at.saturating_sub(80)..bytes.len().min(at + 160)])
                .into_owned()
        };
        panic!(
            "request differs at {at}: {:?} vs {:?}",
            excerpt(a),
            excerpt(b)
        );
    }
}

#[test]
fn transient_open_requires_a_source_without_execution_bindings() -> crate::host::Result<()> {
    let dir = TempDir::new();
    let mut options = claude_options(&dir.0);
    let runtime = nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()?;
    assert!(
        runtime
            .block_on(Session::open_transient_fork(options))
            .is_err()
    );
    let source = || {
        let mut options = claude_options(&dir.0);
        options.resume_session_id = Some("stored".into());
        options
    };
    options = source();
    options.hand = Some(super::options::tests::hand("ws://127.0.0.1:0".into()));
    assert!(options.transient_context().is_err());
    options = source();
    options.pyrepl = Some(super::PythonWorker {
        executable: dir.0.join("pyrepl"),
        arguments: vec![],
        lease: super::PythonLease::Session,
    });
    assert!(options.transient_context().is_err());
    options = source();
    options.mcp = Some(Mcp::builder().build_dispatch()?);
    assert!(options.transient_context().is_err());
    options = source();
    options.tool_providers.push(Arc::new(Echo));
    assert!(options.transient_context().is_err());
    Ok(())
}

fn normalized_request(harness: &str, bytes: &[u8]) -> crate::host::Result<String> {
    let body: Value = serde_json::from_slice(bytes)?;
    let mut raw = std::str::from_utf8(bytes)?.to_owned();
    let mut replace = |id: &str, field: &str| -> crate::host::Result<()> {
        nanocode_platform::Uuid::parse_str(id)?;
        raw = raw.replace(id, field);
        Ok(())
    };
    match harness {
        "claude" => {
            let user: Value = serde_json::from_str(
                body["metadata"]["user_id"]
                    .as_str()
                    .ok_or("missing user metadata")?,
            )?;
            replace(
                user["session_id"].as_str().ok_or("missing session ID")?,
                "CHILD",
            )?;
        }
        "codex" => {
            replace(
                body["client_metadata"]["thread_id"]
                    .as_str()
                    .ok_or("missing thread ID")?,
                "THREAD",
            )?;
            let prompt = body["input"]
                .as_array()
                .and_then(|input| input.last())
                .ok_or("missing input")?;
            assert_eq!(prompt["role"], "user");
            replace(
                prompt["id"]
                    .as_str()
                    .and_then(|id| id.strip_prefix("msg_"))
                    .ok_or("missing message ID")?,
                "PROMPT",
            )?;
        }
        "antigravity" => {
            for label in ["last_execution_id", "trajectory_id"] {
                replace(
                    body["labels"][label].as_str().ok_or("missing label")?,
                    label,
                )?;
            }
            let prefix = "The current local time is: ";
            let start = raw.rfind(prefix).ok_or("missing timestamp")? + prefix.len();
            let end = raw[start..].find(".\\n").ok_or("missing timestamp end")?;
            raw.replace_range(start..start + end, "NOW");
        }
        _ => {}
    }
    Ok(raw)
}

fn bind_python(options: &mut OpenOptions, home: &Path) -> crate::host::Result<()> {
    options.policy = Some(Arc::new(|_, _| Ok(())));
    options.environment = vec![
        ("HOME".into(), home.as_os_str().to_owned()),
        ("PATH".into(), std::env::var_os("PATH").ok_or("no PATH")?),
    ];
    let executable = std::env::split_paths(&std::env::var_os("PATH").ok_or("no PATH")?)
        .map(|dir| dir.join("pyrepl"))
        .find(|path| path.is_file())
        .ok_or("pyrepl not found")?;
    options.pyrepl = Some(super::PythonWorker {
        executable,
        arguments: vec![],
        lease: super::PythonLease::Session,
    });
    Ok(())
}

async fn check_stored(
    mut reopen: OpenOptions,
    clients: Option<EmbedClients>,
    source: &log::Session,
    workspace: &Path,
) -> crate::host::Result<()> {
    fs::remove_dir_all(&reopen.cwd)?;
    let gates = nanocode::gates::home_gates(&reopen.home).await?;
    let tip = gates.tip(source).await?.ok_or("missing stored session")?;
    let record = gates.record(source).await?;
    let cells = gates.cells(source).await?;
    reopen.resume_session_id = Some(source.id().into());
    let mut owned = match clients {
        Some(clients) => {
            let context = reopen.transient_context()?;
            Session::open_in(context, reopen, Some(clients)).await?
        }
        None => Session::open_transient_fork(reopen).await?,
    };
    assert_eq!(workspace, owned.host.config.workspace);
    assert!(owned.context.chosen_shell().is_none());
    assert!(owned.context.pyrepl.is_err());
    assert_ne!(source.id(), owned.id());
    let child = log::Session::new(owned.id());
    let host = owned.host.runtime.clone();
    prompt(&mut owned, "inspect").await?;
    owned.close(true, Cancel).await?;
    assert!(matches!(
        host.spawn().build().await,
        Err(nanocode::NanocodeError::AgentStopped)
    ));
    assert_eq!(gates.tip(source).await?, Some(tip));
    assert_eq!(gates.record(source).await?, record);
    assert_eq!(gates.cells(source).await?, cells);
    assert_eq!(gates.tip(&child).await?, None);
    Ok(())
}

async fn check_fork(harness: &str, hand: bool, shell: bool) -> crate::host::Result<()> {
    use super::options::tests;

    let dir = TempDir::new();
    let marker = dir.0.join("marker");
    let control = dir.0.join("control");
    let touch = format!("touch {}", marker.display());
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let url = format!("http://{}", listener.local_addr()?);
    let (mut options, clients, shell_replies) =
        scripted_model(&dir.0, harness, url.clone(), &touch);
    let (mut reopen, _, _) = scripted_model(&dir.0, harness, url, &touch);
    for options in [&mut options, &mut reopen] {
        options.no_tools = false;
        options.settings.python_only = Some(!shell);
        options.settings.no_subagents = Some(true);
        options.instructions = Some("A cached instruction".into());
    }
    let mut replies = Vec::new();
    let served_hand = if hand {
        let (endpoint, served) = tests::advertise("loopback", &options.cwd).await?;
        options.hand = Some(tests::hand(endpoint));
        reopen.settings.load_project_instructions = Some(false);
        reopen.settings.load_user_settings = Some(false);
        Some(served)
    } else {
        if harness == "claude" && shell {
            options.tool_providers.push(Arc::new(Echo));
        }
        bind_python(&mut options, &dir.0)?;
        let seed = format!("from pathlib import Path; Path({control:?}).touch()");
        replies.push(fork_response(harness, 4, Some(&seed)));
        None
    };
    replies.push(fork_response(harness, 1, None));
    let attempt = format!("from pathlib import Path; Path({marker:?}).touch()");
    for _ in 0..2 {
        if shell {
            replies.extend(shell_replies.clone());
        } else {
            replies.push(fork_response(harness, 2, Some(&attempt)));
            replies.push(fork_response(harness, 3, None));
        }
    }
    let (send, bodies) = mpsc::channel();
    let served = std::thread::spawn(move || {
        serve_model(listener, replies, |body| send.send(body).unwrap());
    });
    let receive = || bodies.recv_timeout(Duration::from_secs(5));
    let mut parent = match clients.clone() {
        Some(clients) => Session::open_with_clients(options, clients).await?,
        None => Session::open(options).await?,
    };
    let source = log::Session::new(parent.id());
    let workspace = parent.host.config.workspace.clone();
    prompt(&mut parent, "seed").await?;
    let first = receive()?;
    if !hand {
        let reply = receive()?;
        assert!(
            control.exists(),
            "parent failed to run Python: {}",
            String::from_utf8_lossy(&reply[reply.len().saturating_sub(600)..])
        );
    }
    let (raw, events) = parent
        .agent()
        .fork(nanocode::ForkRequest::latest().transient())
        .await?;
    drop(events);
    assert!(parent.executors().is_execution_denied(raw.session_id()));
    raw.shutdown().await?;
    assert!(!parent.executors().is_execution_denied(raw.session_id()));
    let mut live = parent.fork_transient().await?;
    prompt(&mut live, "inspect").await?;
    let live_body = receive()?;
    let refused = |body: &[u8]| {
        let text = String::from_utf8_lossy(body);
        assert!(
            text.contains("tool execution is disabled on transient forks"),
            "{}",
            String::from_utf8_lossy(&body[body.len().saturating_sub(650)..])
        );
        assert!(!marker.exists());
    };
    refused(&receive()?);
    live.close(false, Cancel).await?;
    parent.close(true, Cancel).await?;
    if let Some(served) = served_hand {
        served.await??;
    }
    check_stored(reopen, clients, &source, &workspace).await?;
    let owned_body = receive()?;
    refused(&receive()?);
    served.join().map_err(|_| "model fixture failed")?;
    compare_requests(harness, &first, &live_body, &owned_body)
}

fn compare_requests(
    harness: &str,
    first: &[u8],
    live_body: &[u8],
    owned_body: &[u8],
) -> crate::host::Result<()> {
    let mut names = Vec::new();
    advertised(&serde_json::from_slice(first)?, &mut names);
    assert!(names.iter().any(|name| name == "python"), "{names:?}");
    let declarations = |body: &[u8]| {
        let fields: HashMap<&str, &RawValue> = serde_json::from_slice(body).unwrap();
        match harness {
            "codex" => serde_json::from_str::<Vec<&RawValue>>(fields["input"].get()).unwrap()[0]
                .get()
                .to_owned(),
            _ => fields["tools"].get().to_owned(),
        }
    };
    assert_same_body(
        declarations(first).as_bytes(),
        declarations(live_body).as_bytes(),
    );
    assert_same_body(
        normalized_request(harness, live_body)?.as_bytes(),
        normalized_request(harness, owned_body)?.as_bytes(),
    );
    Ok(())
}

macro_rules! fork_test {
    ($name:ident, $harness:literal, $hand:literal, $shell:literal) => {
        #[test]
        fn $name() -> crate::host::Result<()> {
            nanocode_executor::Builder::new_current_thread()
                .enable_all()
                .build()?
                .block_on(check_fork($harness, $hand, $shell))
        }
    };
}

fork_test!(transient_claude_local, "claude", false, false);
fork_test!(transient_claude_hand, "claude", true, false);
fork_test!(transient_codex_local, "codex", false, false);
fork_test!(transient_codex_hand, "codex", true, false);
fork_test!(transient_pi_local, "pi", false, false);
fork_test!(transient_pi_hand, "pi", true, false);
fork_test!(transient_antigravity_local, "antigravity", false, false);
fork_test!(transient_antigravity_hand, "antigravity", true, false);
fork_test!(transient_bash, "claude", false, true);
fork_test!(transient_exec_command, "codex", false, true);

struct WebScript {
    requests: Arc<nanocode_sync::Atom<Vec<Value>>>,
    replies: Vec<String>,
}

impl layer::Layer for WebScript {
    fn send<'a>(
        &'a self,
        request: layer::Request,
        _: layer::Next<'a>,
    ) -> layer::BoxFuture<'a, Result<layer::Response, layer::Error>> {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let body: Value = serde_json::from_slice(&body).expect("JSON request");
            let index = self.requests.update(|requests| {
                requests.push(body.clone());
                requests.len() - 1
            });
            let reply = self
                .replies
                .get(index)
                .ok_or_else(|| layer::Error::new("unexpected request"))?
                .clone();
            let mut headers = nanocode_http::types::HeaderMap::new();
            headers.insert(
                "content-type",
                nanocode_http::types::HeaderValue::from_static("text/event-stream"),
            );
            Ok(layer::Response::new(
                nanocode_http::StatusCode::OK,
                headers,
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(reply.into_bytes())
                })),
            ))
        })
    }
}

async fn seed_web_fork(runtime: &nanocode::Nanocode) -> crate::host::Result<nanocode::Agent> {
    let (parent, _) = runtime.spawn().build().await?;
    seed_transient_fork(parent).await
}

async fn seed_transient_fork(parent: nanocode::Agent) -> crate::host::Result<nanocode::Agent> {
    parent.prompt("seed").await?.result().await?;
    parent.requests_settled().await;
    let (child, _) = parent
        .fork(nanocode::ForkRequest::latest().transient())
        .await?;
    parent.shutdown().await?;
    Ok(child)
}

#[test]
fn transient_claude_direct_web_search_never_sends_a_side_request() -> crate::host::Result<()> {
    let dir = TempDir::new();
    let mut options = claude_options(&dir.0);
    let model = options.selection()?;
    let requests = Arc::new(nanocode_sync::Atom::default());
    let client = ClaudeClient::new(
        ClaudeClient::http_client(),
        "http://model.invalid/v1/messages",
        "local-fixture",
    )
    .with_request_gzip(false)
    .with_http_layer(WebScript {
        requests: Arc::clone(&requests),
        replies: vec![
            response(0, None),
            response(1, Some(("WebSearch", json!({"query":"test query"})))),
            response(2, None),
        ],
    });
    nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(async {
            let runtime = nanocode::Nanocode::builder(options.take_context()?)
                .without_default_backends()
                .without_subagents()
                .workspace(options.cwd)
                .harness_model(model)
                .claude(nanocode::ClaudeHarness::new(client).direct_tools_for(|_| true))
                .build()?;
            let fork = seed_web_fork(&runtime).await?;
            fork.prompt("inspect").await?.result().await?;
            fork.shutdown().await?;
            runtime.shutdown().await?;
            let bodies = requests.get();
            assert_eq!(bodies.len(), 3);
            assert!(
                bodies[1]["tools"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|tool| tool["name"] == "WebSearch")
            );
            assert_eq!(bodies[0]["tools"], bodies[1]["tools"]);
            assert!(
                bodies[2]["messages"]
                    .to_string()
                    .contains("tool execution is disabled on transient forks")
            );
            Ok(())
        })
}

async fn refuse_server_tools(
    runtime: &nanocode::Nanocode,
    refusal: &str,
) -> crate::host::Result<()> {
    let fork = seed_web_fork(runtime).await?;
    check_server_refusal(fork, refusal).await?;
    runtime.shutdown().await?;
    Ok(())
}

async fn check_server_refusal(fork: nanocode::Agent, refusal: &str) -> crate::host::Result<()> {
    let side = fork
        .side_question("inspect")
        .await
        .expect_err("unsafe side question");
    assert!(side.to_string().contains(refusal), "{side}");
    let turn = fork
        .prompt("inspect")
        .await?
        .result()
        .await
        .expect_err("unsafe request");
    assert!(turn.to_string().contains(refusal), "{turn}");
    fork.shutdown().await?;
    Ok(())
}

#[test]
fn transient_claude_server_tools_fail_before_send() -> crate::host::Result<()> {
    let dir = TempDir::new();
    let mut options = claude_options(&dir.0);
    let model = options.selection()?;
    let requests = Arc::new(nanocode_sync::Atom::default());
    let client = ClaudeClient::new(
        ClaudeClient::http_client(),
        "http://model.invalid/v1/messages",
        "local-fixture",
    )
    .with_request_gzip(false)
    .with_http_layer(WebScript {
        requests: Arc::clone(&requests),
        replies: vec![response(0, None)],
    });
    let harness = nanocode::ClaudeHarness::new(client)
        .direct_tools_for(|_| true)
        .configure(|builder| {
            Ok(builder.server_tool(nanocode::claude::ServerToolDefinition::web_search_basic(1)))
        });
    nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(async {
            let runtime = nanocode::Nanocode::builder(options.take_context()?)
                .without_default_backends()
                .without_subagents()
                .workspace(options.cwd)
                .harness_model(model)
                .claude(harness)
                .build()?;
            refuse_server_tools(
                &runtime,
                "transient no-exec fork cannot send server-executed tools",
            )
            .await?;
            let bodies = requests.get();
            assert_eq!(bodies.len(), 1);
            let tools = bodies[0]["tools"].as_array().unwrap();
            assert!(
                tools
                    .iter()
                    .any(|tool| tool["type"] == "web_search_20250305")
            );
            Ok(())
        })
}

#[test]
fn transient_codex_server_web_search_fails_before_send() -> crate::host::Result<()> {
    let dir = TempDir::new();
    let mut options = claude_options(&dir.0);
    options.settings.python_only = Some(true);
    let model = nanocode::Model::Custom(nanocode::CustomModel::new("fixture-custom"));
    let requests = Arc::new(nanocode_sync::Atom::default());
    let client = OpenAi::builder(OpenAiAuth::api_key("local-fixture"))
        .api_base_url("http://model.invalid/v1")
        .transport(ResponsesTransport::Https)
        .history(ResponsesHistory::FullReplay)
        .store(false)
        .model(model)
        .http_layer(WebScript {
            requests: Arc::clone(&requests),
            replies: vec![codex_response(0, None)],
        })
        .build()?;
    let runtime = nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let runtime = nanocode::Nanocode::builder(options.take_context()?)
            .without_default_backends()
            .without_subagents()
            .workspace(options.cwd)
            .harness_model(nanocode::ModelSelection::Codex(model))
            .openai(nanocode::CodexHarness::new(client))
            .build()?;
        refuse_server_tools(
            &runtime,
            "transient no-exec fork cannot send server-side web_search",
        )
        .await?;
        let bodies = requests.get();
        assert_eq!(bodies.len(), 1);
        let tools = bodies[0]["tools"].as_array().unwrap();
        assert!(
            tools.iter().any(|tool| {
                tool["type"] == "web_search" && tool["external_web_access"] == true
            })
        );
        Ok(())
    })
}

fn standalone_codex(
    root: &Path,
    script: WebScript,
    web_search: bool,
) -> crate::host::Result<nanocode::Agent> {
    let mut options = claude_options(root);
    let client = OpenAi::builder(OpenAiAuth::api_key("local-fixture"))
        .api_base_url("http://model.invalid/v1")
        .transport(ResponsesTransport::Https)
        .history(ResponsesHistory::FullReplay)
        .store(false)
        .model(nanocode::Model::Custom(nanocode::CustomModel::new(
            "fixture-custom",
        )))
        .http_layer(script)
        .build()?;
    let tools = nanocode::Tools::builder().web_search(web_search).build()?;
    Ok(nanocode::CodexBuilder::new(client, options.take_context()?)
        .workspace(options.cwd)
        .tools(tools)
        .build()?
        .0)
}

fn standalone_claude(
    root: &Path,
    script: WebScript,
    server_tool: bool,
) -> crate::host::Result<nanocode::Agent> {
    let mut options = claude_options(root);
    let context = options.take_context()?;
    let client = ClaudeClient::new(
        ClaudeClient::http_client(),
        "http://model.invalid/v1/messages",
        "local-fixture",
    )
    .with_request_gzip(false)
    .with_http_layer(script);
    let builder = nanocode::Claude::builder(client, options.model, Arc::clone(&context))
        .workspace(options.cwd.clone())
        .tools_factory(move |handle| {
            nanocode::claude::install_default_tools(
                PathBuf::from(&options.cwd),
                &handle,
                None,
                Vec::new(),
                Arc::clone(&context),
            )
        });
    let builder = if server_tool {
        builder.server_tool(nanocode::claude::ServerToolDefinition::web_search_basic(1))
    } else {
        builder
    };
    Ok(builder.build()?.0)
}

async fn check_standalone_shell(
    parent: nanocode::Agent,
    requests: &nanocode_sync::Atom<Vec<Value>>,
    marker: &Path,
    tool: &str,
) -> crate::host::Result<()> {
    parent.prompt("seed").await?.result().await?;
    parent.requests_settled().await;
    let (child, _) = parent
        .fork(nanocode::ForkRequest::latest().transient())
        .await?;
    child.prompt("inspect").await?.result().await?;
    child.shutdown().await?;
    assert!(!marker.exists());
    let bodies = requests.get();
    assert_eq!(bodies.len(), 3);
    let mut names = Vec::new();
    advertised(&bodies[1], &mut names);
    assert!(names.iter().any(|name| name == tool), "{names:?}");
    assert!(
        bodies[2]
            .to_string()
            .contains("tool execution is disabled on transient forks")
    );
    parent
        .prompt("run the same command")
        .await?
        .result()
        .await?;
    parent.shutdown().await?;
    assert!(marker.with_file_name("parent-control").exists());
    assert!(!marker.exists());
    Ok(())
}

#[test]
fn transient_standalone_codex_refuses_exec_command() -> crate::host::Result<()> {
    let dir = TempDir::new();
    let marker = dir.0.join("ordinary-marker");
    let requests = Arc::new(nanocode_sync::Atom::default());
    let command = format!("touch {}", marker.display());
    let script = WebScript {
        requests: Arc::clone(&requests),
        replies: vec![
            codex_response(0, None),
            codex_call(1, &command),
            codex_response(2, None),
            codex_call(
                3,
                &format!("touch {}", dir.0.join("parent-control").display()),
            ),
            codex_response(4, None),
        ],
    };
    super::claude_script::block_on(async {
        let parent = standalone_codex(&dir.0, script, false)?;
        check_standalone_shell(parent, &requests, &marker, "exec_command").await
    })
}

#[test]
fn transient_standalone_claude_refuses_bash() -> crate::host::Result<()> {
    let dir = TempDir::new();
    let marker = dir.0.join("claude-marker");
    let requests = Arc::new(nanocode_sync::Atom::default());
    let command = json!({"command":format!("touch {}", marker.display())});
    let script = WebScript {
        requests: Arc::clone(&requests),
        replies: vec![
            response(0, None),
            response(1, Some(("Bash", command))),
            response(2, None),
            response(
                3,
                Some((
                    "Bash",
                    json!({"command":format!("touch {}", dir.0.join("parent-control").display())}),
                )),
            ),
            response(4, None),
        ],
    };
    super::claude_script::block_on(async {
        let parent = standalone_claude(&dir.0, script, false)?;
        check_standalone_shell(parent, &requests, &marker, "Bash").await
    })
}

#[test]
fn transient_standalone_codex_refuses_web_search_before_send() -> crate::host::Result<()> {
    let dir = TempDir::new();
    let requests = Arc::new(nanocode_sync::Atom::default());
    let script = WebScript {
        requests: Arc::clone(&requests),
        replies: vec![codex_response(0, None)],
    };
    super::claude_script::block_on(async {
        let fork = seed_transient_fork(standalone_codex(&dir.0, script, true)?).await?;
        check_server_refusal(
            fork,
            "transient no-exec fork cannot send server-side web_search",
        )
        .await?;
        let bodies = requests.get();
        assert_eq!(bodies.len(), 1);
        assert!(
            bodies[0]["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|tool| tool["type"] == "web_search")
        );
        Ok(())
    })
}

#[test]
fn transient_standalone_claude_refuses_server_tool_before_send() -> crate::host::Result<()> {
    let dir = TempDir::new();
    let requests = Arc::new(nanocode_sync::Atom::default());
    let script = WebScript {
        requests: Arc::clone(&requests),
        replies: vec![response(0, None)],
    };
    super::claude_script::block_on(async {
        let fork = seed_transient_fork(standalone_claude(&dir.0, script, true)?).await?;
        check_server_refusal(
            fork,
            "transient no-exec fork cannot send server-executed tools",
        )
        .await?;
        let bodies = requests.get();
        assert_eq!(bodies.len(), 1);
        assert!(
            bodies[0]["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|tool| tool["type"] == "web_search_20250305")
        );
        Ok(())
    })
}

#[test]
fn transient_pin_does_not_follow_a_reused_id_into_a_new_root() -> crate::host::Result<()> {
    use super::claude_script::{Home, block_on};

    let home = Home::new("fork-id-reuse")?;
    block_on(async {
        let mut parent = home.open_with(home.options(None)).await?;
        home.answer(&mut parent, "seed", "done").await?;
        let fork = parent.fork_transient().await?;
        let id = fork.id().to_owned();
        assert!(parent.executors().is_execution_denied(&id));
        fork.close(false, Cancel).await?;
        let (new_root, _) = parent.host.runtime.spawn().session_id(&id).build().await?;
        assert_eq!(new_root.session().lineage.origin, nanocode::Origin::Root);
        assert_eq!(new_root.session_id(), id);
        assert!(
            !parent
                .executors()
                .is_execution_denied(new_root.session_id())
        );
        new_root.shutdown().await?;
        parent.close(false, Cancel).await?;
        Ok(())
    })
}
