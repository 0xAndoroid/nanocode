#![cfg(unix)]

use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    os::unix::fs::PermissionsExt,
    path::Path,
    process::{Command, Stdio},
};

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

fn serve_claude(listener: TcpListener) -> Vec<String> {
    let mut names = Vec::new();
    let calls = [
        Some(
            "import os, sys, subprocess
assert sys.version_info[:2] == (3, 13)
x = 41
subprocess.run(['echo', 'blocked'])",
        ),
        Some(
            "print(x + 1, os.environ['RPC_SAMPLE'])
print(tools.Read(file_path=os.path.abspath('proof.txt')))",
        ),
        None,
    ];
    for (step, code) in calls.into_iter().enumerate() {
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
        let reply = response(step, code);
        write!(
            socket,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
             Connection: close\r\nContent-Length: {}\r\n\r\n{reply}",
            reply.len()
        )
        .unwrap();
        if step == 0 {
            let request: Value = serde_json::from_slice(&body).unwrap();
            for tool in request["tools"].as_array().unwrap() {
                names.push(tool["name"].as_str().unwrap().to_owned());
            }
        }
    }
    names
}

fn run_rpc(home: &Path, endpoint: &str) -> Vec<Value> {
    let cwd = home.join("workspace");
    fs::create_dir_all(&cwd).unwrap();
    fs::write(cwd.join("proof.txt"), "bridge proof").unwrap();
    let hook = home.join("hook");
    fs::write(&hook, r#"#!/bin/sh
case "$(cat)" in
    *blocked*) echo '{"hookSpecificOutput":{"permissionDecision":"deny","permissionDecisionReason":"RPC refused"}}' ;;
    *) echo '{"hookSpecificOutput":{"permissionDecision":"allow"}}' ;;
esac
"#).unwrap();
    fs::set_permissions(&hook, fs::Permissions::from_mode(0o700)).unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_nanocode"))
        .arg("--pre-tool-hook")
        .arg(&hook)
        .args([
            "--pass-env",
            "RPC_SAMPLE",
            "rpc",
            "--no-tempo-tools",
            "--home",
        ])
        .arg(home)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap())
        .env("HOME", home)
        .env("UV_OFFLINE", "1")
        .env(
            "UV_CACHE_DIR",
            Path::new(&std::env::var_os("HOME").unwrap()).join(".cache/uv"),
        )
        .env(
            "UV_PYTHON_INSTALL_DIR",
            Path::new(&std::env::var_os("HOME").unwrap()).join(".local/share/uv/python"),
        )
        .env("PYREPL_LEASE", home.join("parent.lease"))
        .env("NANOCODE_ANTHROPIC_BASE_URL", endpoint)
        .env("NANOCODE_ANTHROPIC_API_KEY", "local-fixture")
        .env("RPC_SAMPLE", "abcde")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let stdin = child.stdin.as_mut().unwrap();
    let open = json!({"id":"open","method":"session.open","params":{
        "cwd":cwd,"harness":"claude","model":"claude-sonnet-4-6","no_subagents":true
    }});
    let turn = json!({"id":"turn","method":"turn.start","params":{"prompt":"Run Python"}});
    writeln!(stdin, "{open}\n{turn}").unwrap();
    let mut events = Vec::new();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    loop {
        let line = lines.next().expect("run.completed").unwrap();
        assert!(!line.contains("abcde"));
        let event: Value = serde_json::from_str(&line).unwrap();
        assert_ne!(event["ok"], false, "{event}");
        assert_ne!(event["type"], "run.failed", "{event}");
        if event["type"] == "run.completed" {
            break;
        }
        events.push(event);
    }
    drop(child.stdin.take());
    assert!(child.wait().unwrap().success());
    events
}

#[test]
fn rpc_advertises_native_python_and_runs_stateful_calls_with_nested_tools() {
    let home = std::env::temp_dir().join(format!("rp-{}", std::process::id()));
    fs::create_dir(&home).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || serve_claude(listener));
    let events = run_rpc(&home, &endpoint);
    let session = events.iter().find(|e| e["id"] == "open").unwrap()["result"]["session_id"]
        .as_str()
        .unwrap();
    assert!(home.join(format!("pyrepl/{session}.lease")).is_file());
    assert!(!home.join("parent.lease").exists());
    let result = |id: &str| {
        let event = events
            .iter()
            .find(|e| e["type"] == "tool.result" && e["payload"]["call_id"] == id)
            .unwrap();
        &event["payload"]
    };
    let denied = result("py0");
    assert_eq!(denied["status"], "failed");
    assert!(
        denied["result"].to_string().contains("RPC refused"),
        "{denied}"
    );
    let allowed = result("py1");
    assert_eq!(allowed["status"], "completed", "{allowed}");
    let output = allowed["result"].to_string();
    assert!(output.contains("42 [REDACTED]"), "{output}");
    assert!(output.contains("bridge proof"));
    for kind in ["tool.call", "tool.result"] {
        assert!(events.iter().any(|e| e["type"] == kind
            && e["payload"]["parent_call_id"] == "py1"
            && e["payload"]["tool"] == "Read"));
    }
    let names = server.join().unwrap();
    assert!(names.iter().any(|name| name == "python"));
    assert!(
        !names
            .iter()
            .any(|name| matches!(name.as_str(), "djs" | "exec" | "wait"))
    );
    fs::remove_dir_all(home).unwrap();
}
