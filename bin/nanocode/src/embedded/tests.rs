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

use super::{Cua, OpenOptions, Session};
use crate::host::ModelClients;

const MOCK_CUA_DRIVER: &str = r#"#!/usr/bin/env python3
import json, os, sys
with open("__MARKER__", "a") as file:
    file.write(json.dumps({"argv": sys.argv[1:], "browser_socket": os.environ.get("CUA_REPL_BROWSER_SOCKET")}) + "\n")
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
            "serverInfo": {"name": "mock-cua-driver", "version": "1"},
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
            json!({"type":"tool_use","id":format!("cua{step}"),"name":name,"input":{}}),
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

fn mock_claude_clients(workdir: String) -> (ModelClients, mpsc::Receiver<Value>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}/v1/messages", listener.local_addr().unwrap());
    let (bodies, requests) = mpsc::channel();
    let call = (
        "mcp__cua_repl__js",
        json!({"workdir":workdir,"code":"await cua.listApps();"}),
    );
    let replies = [response(0, Some(call)), response(1, None)];
    std::thread::spawn(move || {
        serve_model(listener, replies, |body| {
            bodies.send(serde_json::from_slice(&body).unwrap()).unwrap();
        })
    });
    let clients = ModelClients::default().claude(move || {
        ClaudeClient::new(
            ClaudeClient::http_client(),
            endpoint.clone(),
            "local-fixture",
        )
    });
    (clients, requests)
}

#[test]
fn embedded_claude_session_runs_configured_cua_driver_with_mcp_not_current_exe() {
    let dir = TempDir::new();
    let marker = dir.0.join("driver-calls.jsonl");
    let driver = dir.0.join("mock-cua-driver");
    let script = MOCK_CUA_DRIVER.replace("__MARKER__", &marker.display().to_string());
    fs::write(&driver, script).unwrap();
    fs::set_permissions(&driver, fs::Permissions::from_mode(0o755)).unwrap();

    let options = claude_options(&dir.0);
    let (clients, requests) = mock_claude_clients(options.cwd.clone());

    let runtime = nanocode_executor::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let mut session = Session::open_with_clients(options, Cua::Driver(driver), clients)
            .await
            .unwrap();
        assert!(session.computer_use_unavailable().is_none());
        let mut events = session.agent().subscribe();
        let turn = session
            .start("List apps via CUA".into(), "turn-cua-1".into(), None, None)
            .await
            .unwrap();
        nanocode_platform::timeout(Duration::from_secs(60), turn)
            .await
            .expect("the turn finishes")
            .unwrap();
        let call = std::iter::from_fn(|| events.try_recv())
            .map(|event| serde_json::to_value(event).unwrap())
            .find(|event| {
                event["type"] == "tool.call" && event["payload"]["tool"] == "mcp__cua_repl__js"
            })
            .unwrap();
        assert!(call["payload"].get("mcp_dispatch").is_none());
        session.close(false).await.unwrap();
    });

    let first = requests.recv_timeout(Duration::from_secs(5)).unwrap();
    let cua_js = first["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "mcp__cua_repl__js")
        .unwrap_or_else(|| panic!("mcp__cua_repl__js missing from session tools: {first}"));
    assert!(
        cua_js["input_schema"]["properties"]
            .get("workdir")
            .is_some()
            && cua_js["input_schema"]["required"] == json!(["workdir"]),
        "mcp__cua_repl__js must require workdir: {cua_js}"
    );

    let second = requests
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .to_string();
    assert!(
        second.contains("com.example.fixture"),
        "expected fixture app in second model request: {second}"
    );

    let calls = fs::read_to_string(&marker).expect("configured cua-driver was never executed");
    let call: Value = serde_json::from_str(calls.trim()).unwrap();
    assert_eq!(call["argv"], json!(["mcp"]));
    let expected_socket = nanocode_computer_repl::browser_socket(&dir.0.join("home"));
    assert_eq!(
        call["browser_socket"].as_str(),
        Some(expected_socket.to_string_lossy().as_ref())
    );
}

#[test]
fn embedded_claude_session_marks_cua_unavailable_on_config_error_and_tool_reports_cause() {
    let dir = TempDir::new();
    let missing = dir.0.join("no-such-cua-driver");
    let missing_str = missing.display().to_string();
    let options = claude_options(&dir.0);
    let (clients, requests) = mock_claude_clients(options.cwd.clone());

    let runtime = nanocode_executor::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let unavailable = runtime.block_on(async {
        let mut session = Session::open_with_clients(options, Cua::Driver(missing), clients)
            .await
            .unwrap();
        let unavailable = session.computer_use_unavailable();
        let turn = session
            .start(
                "List apps via CUA".into(),
                "turn-cua-err".into(),
                None,
                None,
            )
            .await
            .unwrap();
        nanocode_platform::timeout(Duration::from_secs(60), turn)
            .await
            .expect("the turn finishes")
            .unwrap();
        session.close(false).await.unwrap();
        unavailable
    });

    let reason = unavailable.expect("missing cua-driver must mark computer use unavailable");
    assert!(
        reason.contains(&missing_str),
        "expected unavailable reason naming missing driver, got: {reason}"
    );

    let first = requests.recv_timeout(Duration::from_secs(5)).unwrap();
    let has_cua_js = first["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|tool| tool["name"] == "mcp__cua_repl__js");
    assert!(
        has_cua_js,
        "mcp__cua_repl__js should remain advertised so calls report unavailable: {first}"
    );

    let second = requests
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .to_string();
    assert!(
        second.contains("unavailable") && second.contains(&missing_str),
        "expected tool error reporting unavailable with cause in second model request: {second}"
    );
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
        fs::write(
            &driver,
            MOCK_CUA_DRIVER.replace("__MARKER__", &dir.0.join("marker").display().to_string()),
        )
        .unwrap();
        fs::set_permissions(&driver, fs::Permissions::from_mode(0o755)).unwrap();
        let mut options = claude_options(&dir.0);
        options.settings.python_only = Some(true);
        options.pyrepl = std::env::split_paths(&std::env::var_os("PATH").unwrap())
            .map(|dir| dir.join("pyrepl"))
            .find(|candidate| candidate.is_file())
            .map(|executable| nanocode_home::PythonWorker {
                executable,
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
            ModelClients::default().openai(move || {
                OpenAi::builder(OpenAiAuth::api_key("local-fixture"))
                    .api_base_url(url.clone())
                    .transport(ResponsesTransport::Https)
                    .history(ResponsesHistory::FullReplay)
                    .store(false)
                    .websocket_warmup(false)
            })
        } else {
            ModelClients::default().claude(move || {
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
            let mut session = Session::open_with_clients(
                options,
                Cua::Disabled,
                clients.mcp_dispatch(dispatch.clone()),
            )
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
                let calls = std::iter::from_fn(|| events.try_recv())
                    .map(|event| serde_json::to_value(event).unwrap())
                    .filter(|event| {
                        event["type"] == "tool.call"
                            && event["payload"]["parent_call_id"].is_string()
                    })
                    .map(|event| event["payload"].clone())
                    .collect::<Vec<_>>();
                assert_eq!(calls.len(), 1 + usize::from(server.is_some()), "{calls:?}");
                assert_eq!(calls[0]["tool"], "nanocode_mcp");
                assert!(
                    calls.iter().all(|call| call["mcp_dispatch"] == true),
                    "{calls:?}"
                );
            }
            session.close(true).await.unwrap();
            assert!(dispatch.running().is_empty());
        });
        served.join().unwrap();
    }
}
