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

use nanocode::claude::ClaudeClient;
use serde_json::{Value, json};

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
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "embedded-cua-unit-{name}-{}-{}",
            std::process::id(),
            nanocode_platform::uuid_v4()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn response(step: usize, call: Option<(&str, &str)>) -> String {
    let (block, delta, reason) = match call {
        Some((workdir, code)) => (
            json!({"type":"tool_use","id":format!("cua{step}"),"name":"mcp__cua_repl__js","input":{}}),
            json!({"type":"input_json_delta","partial_json":json!({"workdir":workdir,"code":code}).to_string()}),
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

fn serve_model(listener: TcpListener, workdir: String, bodies: mpsc::Sender<Value>) {
    for step in 0..2 {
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
        let reply = response(
            step,
            (step == 0).then_some((workdir.as_str(), "await cua.listApps();")),
        );
        write!(
            socket,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
             Connection: close\r\nContent-Length: {}\r\n\r\n{reply}",
            reply.len()
        )
        .unwrap();
        if bodies.send(serde_json::from_slice(&body).unwrap()).is_err() {
            return;
        }
    }
}

fn claude_options(root: &Path, cua: Cua) -> OpenOptions {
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
        policy: Some(Arc::new(|_: &str, _: &Path| Ok(()))),
        cua,
        ..OpenOptions::default()
    }
}

fn mock_claude_clients(workdir: String) -> (ModelClients, mpsc::Receiver<Value>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}/v1/messages", listener.local_addr().unwrap());
    let (bodies, requests) = mpsc::channel();
    std::thread::spawn(move || serve_model(listener, workdir, bodies));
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
    let dir = TempDir::new("configured");
    let marker = dir.0.join("driver-calls.jsonl");
    let driver = dir.0.join("mock-cua-driver");
    let script = MOCK_CUA_DRIVER.replace("__MARKER__", &marker.display().to_string());
    fs::write(&driver, script).unwrap();
    fs::set_permissions(&driver, fs::Permissions::from_mode(0o755)).unwrap();

    let options = claude_options(&dir.0, Cua::Driver(driver));
    let (clients, requests) = mock_claude_clients(options.cwd.clone());

    let runtime = nanocode_executor::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let mut session = Session::open_with_clients(options, clients).await.unwrap();
        assert!(session.computer_use_unavailable().is_none());
        let turn = session
            .start("List apps via CUA".into(), "turn-cua-1".into(), None, None)
            .await
            .unwrap();
        nanocode_platform::timeout(Duration::from_secs(60), turn)
            .await
            .expect("the turn finishes")
            .unwrap();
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
    let dir = TempDir::new("unavailable");
    let missing = dir.0.join("no-such-cua-driver");
    let missing_str = missing.display().to_string();
    let options = claude_options(&dir.0, Cua::Driver(missing));
    let (clients, requests) = mock_claude_clients(options.cwd.clone());

    let runtime = nanocode_executor::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let unavailable = runtime.block_on(async {
        let mut session = Session::open_with_clients(options, clients).await.unwrap();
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
