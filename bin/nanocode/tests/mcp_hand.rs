#![cfg(unix)]

use std::{
    collections::HashMap,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, mpsc},
    time::Duration,
};

use nanocode_cli::embedded::{
    Hand, OpenOptions, Session,
    nanocode::tools::mcp::{Mcp, McpDispatch, McpSecrets, McpServer},
};
use serde_json::{Value, json};

const SECRET: &str = "fixture-secret-loopback-51c2";
const TOKEN: &str = "loopback-hand-token";

const SERVER: &str = r#"#!/usr/bin/env -S python3 -I
import json, os, sys
with open(os.environ["MARKER"], "a") as file:
    file.write(json.dumps({"ppid": os.getppid(), "token": os.environ.get("FIXTURE_TOKEN") == sys.argv[1]}) + "\n")
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    method = request["method"]
    params = request.get("params") or {}
    if method == "initialize":
        result = {"protocolVersion": params.get("protocolVersion"), "capabilities": {"tools": {}},
                  "serverInfo": {"name": "loopback", "version": "1"}}
    elif method == "tools/list":
        result = {"tools": [{"name": "echo", "description": "Echo the given text back",
                             "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}}]}
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": "echo:" + params["arguments"]["text"]}]}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"#;

const CELL: &str = "import os
assert not any(t['name'] in ('nanocode_mcp', 'mcp__loopback__echo') for t in tools.list())
assert tools.describe('mcp__loopback__echo')['tool'] == 'echo'
tools.bash(command='echo before')
echoed = tools.mcp__loopback__echo(text='hand', hand='connector-argument')
tools.bash(command='echo after')
leaked = any('fixture-secret' in value for value in os.environ.values())
print('echoed', 'echo:hand' in str(echoed), 'leaked', leaked)";

struct Secrets;

impl McpSecrets for Secrets {
    fn resolve<'a>(
        &'a self,
        _server: &'a str,
        name: &'a str,
    ) -> nanocode_sync::future::BoxFuture<'a, Result<String, String>> {
        Box::pin(async move {
            match name {
                "token" => Ok(SECRET.to_owned()),
                other => Err(format!("no secret named {other}")),
            }
        })
    }
}

struct HandProcess(Child);

impl Drop for HandProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn response(step: usize, code: Option<&str>) -> String {
    let (block, delta, reason) = match code {
        Some(code) => (
            json!({"type":"tool_use","id":format!("py{step}"),"name":"python","input":{}}),
            json!({"type":"input_json_delta","partial_json":json!({"code":code}).to_string()}),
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

fn serve_model(listener: TcpListener, bodies: mpsc::Sender<Value>) {
    for step in 0..4 {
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
            match step {
                0 => Some(CELL),
                2 => Some(
                    "assert tools.search('ping')['tools'][0]['name'] == 'mcp__loopback__ping'
assert tools.describe('mcp__loopback__ping')['tool'] == 'ping'
assert tools.list(server='loopback')[0]['name'] == 'mcp__loopback__ping'
print('upgraded', 'ping:hand' in str(tools.mcp__loopback__ping(text='hand')))",
                ),
                _ => None,
            },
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

fn spawn_hand(home: &Path, directory: &Path) -> (HandProcess, String, mpsc::Receiver<String>) {
    let real_home = PathBuf::from(std::env::var_os("HOME").unwrap());
    let mut child = Command::new(env!("CARGO_BIN_EXE_nanocode"))
        .args([
            "hand",
            "--listen",
            "127.0.0.1:0",
            "--name",
            "loopback",
            "--token",
            TOKEN,
            "-C",
        ])
        .arg(directory)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap())
        .env("HOME", home)
        .env("UV_OFFLINE", "1")
        .env("UV_CACHE_DIR", real_home.join(".cache/uv"))
        .env(
            "UV_PYTHON_INSTALL_DIR",
            real_home.join(".local/share/uv/python"),
        )
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let (lines, received) = mpsc::channel();
    let stderr = BufReader::new(child.stderr.take().unwrap());
    std::thread::spawn(move || {
        for line in stderr.lines().map_while(Result::ok) {
            if lines.send(line).is_err() {
                return;
            }
        }
    });
    let hand = HandProcess(child);
    let mut seen = Vec::new();
    let endpoint = loop {
        let line = received
            .recv_timeout(Duration::from_secs(30))
            .unwrap_or_else(|_| panic!("the hand never listened: {seen:?}"));
        if let Some(endpoint) = line.strip_prefix("hand: listening ") {
            break endpoint.to_owned();
        }
        seen.push(line);
    };
    (hand, endpoint, received)
}

struct Fixture {
    root: PathBuf,
    brain: PathBuf,
    workspace: PathBuf,
    marker: PathBuf,
    base_url: String,
    requests: mpsc::Receiver<Value>,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("mcp-{name}-{}", std::process::id()));
        let brain = root.join("brain");
        let workspace = root.join("workspace");
        for directory in [&brain, &workspace, &root.join("hand-home")] {
            fs::create_dir_all(directory).unwrap();
        }
        let command = root.join("server.py");
        fs::write(&command, SERVER).unwrap();
        fs::set_permissions(command, fs::Permissions::from_mode(0o700)).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let (bodies, requests) = mpsc::channel();
        std::thread::spawn(move || serve_model(listener, bodies));
        Self {
            marker: root.join("marker"),
            root,
            brain,
            workspace,
            base_url,
            requests,
        }
    }

    fn options(&self, dispatch: &McpDispatch) -> OpenOptions {
        OpenOptions {
            home: self.brain.clone(),
            cwd: self.workspace.display().to_string(),
            harness: "pi".into(),
            model: "claude-sonnet-4-6".into(),
            provider: Some("anthropic".into()),
            base_url: Some(self.base_url.clone()),
            auth_mode: Some("api-key".into()),
            env: HashMap::from([("ANTHROPIC_API_KEY".to_owned(), "local-fixture".to_owned())]),
            mcp: Some(dispatch.clone()),
            ..OpenOptions::default()
        }
    }

    fn dispatch(&self) -> McpDispatch {
        Mcp::builder()
            .server(
                "loopback",
                McpServer::stdio(self.root.join("server.py").display().to_string())
                    .arg(SECRET)
                    .env("MARKER", self.marker.display().to_string())
                    .secret_env("FIXTURE_TOKEN", "token")
                    .description("loopback fixture server"),
            )
            .withhold("mail", "the owner has not approved it")
            .secrets(Arc::new(Secrets))
            .start_wait(Duration::from_secs(20))
            .build_dispatch()
            .unwrap()
    }

    fn run(&self, options: OpenOptions, dispatch: &McpDispatch) {
        let runtime = nanocode_executor::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let (running, stopped) = runtime.block_on(async {
            let mut session = Session::open(options).await.unwrap();
            let mut events = session.agent().subscribe();
            dispatch.replace(self.dispatch());
            assert!(dispatch.running().is_empty());
            let turn = session
                .start("Echo through MCP".into(), "turn-1".into(), None, None)
                .await
                .unwrap();
            nanocode_platform::timeout(Duration::from_secs(120), turn)
                .await
                .expect("the turn finishes")
                .unwrap();
            let mut calls = Vec::new();
            let mut results = Vec::new();
            while let Some(event) = events.try_recv() {
                let event = serde_json::to_value(event).unwrap();
                let payload = &event["payload"];
                if payload["parent_call_id"] == "py0" {
                    match event["type"].as_str() {
                        Some("tool.call") => calls.push(payload.clone()),
                        Some("tool.result") => results.push(payload.clone()),
                        _ => {}
                    }
                }
            }

            let expected = [
                ("py0/code-1", "bash"),
                ("py0/code-m2", "mcp__loopback__echo"),
                ("py0/code-2", "bash"),
            ];
            assert_eq!(calls.len(), expected.len(), "{calls:?}");
            assert_eq!(results.len(), expected.len(), "{results:?}");
            for ((call, result), (id, name)) in calls.iter().zip(results).zip(expected) {
                assert_eq!(call["tool"], name);
                assert_eq!(call["call_id"], id);
                assert_eq!(result["call_id"], id);
                assert_eq!(result["tool"], name);
                assert_eq!(result["status"], "completed");
                if name == "bash" {
                    assert!(call.get("mcp_dispatch").is_none());
                } else {
                    assert_eq!(call["mcp_dispatch"], true);
                    assert_eq!(call.get("arguments"), Some(&Value::Null));
                    assert_eq!(result["result"], "");
                    assert!(result.get("structured_result").is_none());
                }
            }
            assert_eq!(dispatch.running(), ["loopback"]);
            fs::write(
                self.root.join("server.py"),
                SERVER.replace("echo", "ping").replace("Echo", "Ping"),
            )
            .unwrap();
            let turn = session
                .start("Check upgraded server".into(), "turn-2".into(), None, None)
                .await
                .unwrap();
            nanocode_platform::timeout(Duration::from_secs(120), turn)
                .await
                .unwrap()
                .unwrap();
            let running = dispatch.running();
            let stopped = session.stop_mcp(Some("loopback")).unwrap();
            assert!(dispatch.running().is_empty());
            assert!(session.stop_mcp(Some("mail")).unwrap().is_empty());
            session
                .close(false, nanocode_cli::embedded::CloseCompaction::Cancel)
                .await
                .unwrap();
            (running, stopped)
        });

        let first = self.requests.recv_timeout(Duration::from_secs(5)).unwrap();
        let python = first["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|tool| tool["name"] == "python")
            .unwrap_or_else(|| panic!("no python tool: {first}"));
        for tool in first["tools"].as_array().unwrap() {
            let name = tool["name"].as_str().unwrap();
            assert!(
                name != "nanocode_mcp" && !name.starts_with("mcp__"),
                "{name} reached the model's native tools"
            );
        }
        let description = python["description"].as_str().unwrap();
        assert!(!description.contains("nanocode_mcp"), "{description}");
        assert!(
            description.contains(
                "MCP servers (each starts on its first use):\n- `loopback`: loopback fixture server\n"
            ),
            "{description}"
        );
        assert!(!description.contains("mail"), "{description}");
        let second = self
            .requests
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .to_string();
        assert!(second.contains("echoed True leaked False"), "{second}");
        assert!(!second.contains(SECRET));
        let third = self.requests.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(first["tools"], third["tools"]);
        let fourth = self
            .requests
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .to_string();
        assert!(fourth.contains("upgraded True"), "{fourth}");
        assert_eq!(running, ["loopback"]);
        assert_eq!(stopped, ["loopback"]);
        let started = fs::read_to_string(&self.marker).unwrap();
        let starts = started
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();
        let expected = json!({"ppid": std::process::id(), "token": true});
        assert_eq!(starts, [expected.clone(), expected]);
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn hand_cells_call_brain_side_mcp_servers_without_seeing_their_secrets() {
    let fixture = Fixture::new("hand");
    let (hand, endpoint, hand_log) =
        spawn_hand(&fixture.root.join("hand-home"), &fixture.workspace);
    let dispatch = Mcp::builder()
        .build_dispatch()
        .unwrap()
        .with_description(fixture.dispatch().description());
    let options = OpenOptions {
        hand: Some(Hand {
            endpoint,
            name: "loopback".into(),
            token: TOKEN.into(),
            connect_timeout: Duration::from_secs(30),
            call_timeout: Duration::from_secs(60),
            reconnect_within: None,
        }),
        ..fixture.options(&dispatch)
    };
    fixture.run(options, &dispatch);
    drop(hand);
    let logged = hand_log.try_iter().collect::<Vec<_>>().join("\n");
    assert!(!logged.contains(SECRET), "{logged}");
}

#[test]
fn local_cells_call_mcp_servers_through_the_dispatcher() {
    let fixture = Fixture::new("local");
    let dispatch = Mcp::builder()
        .build_dispatch()
        .unwrap()
        .with_description(fixture.dispatch().description());
    let real_home = PathBuf::from(std::env::var_os("HOME").unwrap());
    let options = OpenOptions {
        environment: vec![
            ("HOME".into(), fixture.root.join("hand-home").into()),
            ("PATH".into(), std::env::var_os("PATH").unwrap()),
            ("UV_OFFLINE".into(), "1".into()),
            ("UV_CACHE_DIR".into(), real_home.join(".cache/uv").into()),
            (
                "UV_PYTHON_INSTALL_DIR".into(),
                real_home.join(".local/share/uv/python").into(),
            ),
        ],
        pyrepl: std::env::split_paths(&std::env::var_os("PATH").unwrap())
            .map(|directory| directory.join("pyrepl"))
            .find(|candidate| candidate.is_file())
            .map(|executable| nanocode_home::PythonWorker {
                executable,
                arguments: Vec::new(),
                lease: nanocode_home::PythonLease::Session,
            }),
        policy: Some(Arc::new(|_, _| Ok(()))),
        ..fixture.options(&dispatch)
    };
    fixture.run(options, &dispatch);
}
