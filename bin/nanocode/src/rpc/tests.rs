use super::*;

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "nanocode-rpc-{label}-{}",
        nanocode_platform::uuid_v4()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn rpc_rejects_non_native_auth_idle_controls_and_fork_before_first_turn() {
    let home = temp_dir("home");
    let work = temp_dir("work");
    let runtime = nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");

    let rpc_args = RpcArgs {
        home: Some(home.clone()),
        no_tempo_tools: true,
        no_subagents: false,
        auth_mode: None,
        account: None,
        pre_tool_hook: None,
        pass_env: Vec::new(),
    };

    let (in_tx, in_rx) = mpsc::unbounded_channel();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel();

    in_tx
        .send(
            json!({
                "id": "req-zdr-agy",
                "method": "session.open",
                "params": {
                    "harness": "antigravity",
                    "model": "gemini-4-neon",
                    "auth_mode": "api-key",
                    "cwd": work.to_str().unwrap()
                }
            })
            .to_string(),
        )
        .unwrap();

    in_tx
        .send(
            json!({
                "id": "req-zdr-url",
                "method": "session.open",
                "params": {
                    "harness": "claude",
                    "model": "claude-sonnet-4-6",
                    "auth_mode": "api-key",
                    "base_url": "https://proxy.example.com",
                    "cwd": work.to_str().unwrap()
                }
            })
            .to_string(),
        )
        .unwrap();

    in_tx
        .send(
            json!({
                "id": "req-plan-missing",
                "method": "session.open",
                "params": {
                    "harness": "claude",
                    "model": "claude-sonnet-4-6",
                    "auth_mode": "plan",
                    "cwd": work.to_str().unwrap()
                }
            })
            .to_string(),
        )
        .unwrap();

    in_tx
        .send(
            json!({
                "id": "req-open",
                "method": "session.open",
                "params": {
                    "harness": "claude",
                    "model": "claude-sonnet-4-6",
                    "thinking": "medium",
                    "auth_mode": "auto",
                    "cwd": work.to_str().unwrap(),
                    "no_subagents": true
                }
            })
            .to_string(),
        )
        .unwrap();

    in_tx
        .send(
            json!({
                "id": "req-steer-idle",
                "method": "turn.steer",
                "params": { "steer_id": "s1", "text": "hello" }
            })
            .to_string(),
        )
        .unwrap();

    in_tx
        .send(
            json!({
                "id": "req-cancel-idle",
                "method": "turn.cancel",
                "params": { "mode": "immediate" }
            })
            .to_string(),
        )
        .unwrap();

    in_tx
        .send(
            json!({
                "id": "req-fork",
                "method": "session.fork",
                "params": {}
            })
            .to_string(),
        )
        .unwrap();

    in_tx
        .send(
            json!({
                "id": "req-close",
                "method": "session.close",
                "params": {}
            })
            .to_string(),
        )
        .unwrap();

    drop(in_tx);

    runtime
        .block_on(run_io(rpc_args, ModelClients::default(), in_rx, out_tx))
        .expect("rpc loop should complete cleanly");

    let mut messages = Vec::new();
    while let Ok(line) = out_rx.try_recv() {
        messages.push(serde_json::from_str::<Value>(&line).expect("valid JSONL line"));
    }

    let by_id = |id: &str| -> &Value {
        messages
            .iter()
            .find(|msg| msg.get("id").and_then(Value::as_str) == Some(id))
            .unwrap_or_else(|| panic!("missing response for {id}; all={messages:?}"))
    };

    assert_eq!(by_id("req-zdr-agy")["ok"], false);
    assert_eq!(by_id("req-zdr-url")["ok"], false);
    assert!(
        by_id("req-zdr-url")["error"]
            .as_str()
            .unwrap()
            .contains("base_url")
    );
    assert_eq!(by_id("req-plan-missing")["ok"], false);

    let started = messages
        .iter()
        .find(|msg| msg.get("type").and_then(Value::as_str) == Some("session.started"))
        .expect("session.started event");
    assert_eq!(started["protocol_version"], 1);
    let opened_id = by_id("req-open")["result"]["session_id"]
        .as_str()
        .expect("session_id");
    assert_eq!(started["payload"]["session_id"], opened_id);
    assert_eq!(by_id("req-open")["ok"], true);

    assert_eq!(by_id("req-steer-idle")["ok"], false);
    assert_eq!(by_id("req-cancel-idle")["ok"], false);

    let fork_resp = by_id("req-fork");
    assert_eq!(fork_resp["ok"], false);
    assert!(fork_resp["error"].as_str().unwrap().contains("boundary"));

    assert_eq!(by_id("req-close")["ok"], true);
    assert_eq!(by_id("req-close")["result"]["closed"], true);

    let _ = std::fs::remove_dir_all(&home);
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn build_session_args_wires_claude_1h_default_and_codex_daybreak_and_pi_endpoint() {
    let rpc_args = RpcArgs {
        home: Some(PathBuf::from("/tmp/h")),
        no_tempo_tools: true,
        no_subagents: false,
        auth_mode: None,
        account: None,
        pre_tool_hook: Some("/hook.py".to_owned()),
        pass_env: vec!["BASE_SECRET".to_owned()],
    };

    let claude_params: SessionOpenParams = serde_json::from_value(json!({
        "harness": "claude",
        "model": "claude-sonnet-4-6",
        "cwd": "/tmp",
        "pass_env": ["EXTRA_SECRET"]
    }))
    .unwrap();
    let (claude_args, mode) = build_session_args(&rpc_args, &claude_params).unwrap();
    assert_eq!(mode, AuthModeArg::Auto);
    assert_eq!(claude_args.cache_ttl, Some(CacheTtlArg::OneHour));
    assert_eq!(claude_args.pass_env, vec!["BASE_SECRET", "EXTRA_SECRET"]);
    assert_eq!(claude_args.pre_tool_hook.as_deref(), Some("/hook.py"));
    assert!(claude_args.gateway.no_tempo_tools);

    let claude_5m: SessionOpenParams = serde_json::from_value(json!({
        "harness": "claude",
        "model": "claude-sonnet-4-6",
        "cache_ttl": "5m",
        "cwd": "/tmp"
    }))
    .unwrap();
    let (claude_5m_args, _) = build_session_args(&rpc_args, &claude_5m).unwrap();
    assert_eq!(claude_5m_args.cache_ttl, Some(CacheTtlArg::FiveMinutes));

    let codex_params: SessionOpenParams = serde_json::from_value(json!({
        "harness": "codex",
        "model": "gpt-6-astra",
        "tier": "ultrafast",
        "cyber_access_program": "daybreak_red",
        "cwd": "/tmp"
    }))
    .unwrap();
    let (codex_args, _) = build_session_args(&rpc_args, &codex_params).unwrap();
    assert_eq!(codex_args.tier.as_deref(), Some("ultrafast"));
    assert_eq!(
        codex_args.cyber_access_program,
        Some(CyberAccessProgramArg::DaybreakRed)
    );

    let pi_params: SessionOpenParams = serde_json::from_value(json!({
        "harness": "pi",
        "model": "deepseek/deepseek-r1",
        "provider": "sparks",
        "base_url": "http://127.0.0.1:8000/v1",
        "cwd": "/tmp"
    }))
    .unwrap();
    let (pi_args, _) = build_session_args(&rpc_args, &pi_params).unwrap();
    assert_eq!(pi_args.pi_provider.as_deref(), Some("sparks"));
    assert_eq!(
        pi_args.pi_base_url.as_deref(),
        Some("http://127.0.0.1:8000/v1")
    );
}

const TOOL_ANSWER: &str = "The answer is nine. I checked twice. Both prices match.";

fn tool_round(second: bool) -> Vec<u8> {
    let id = if second { "second" } else { "first" };
    let mut events = vec![
        json!({"type":"message_start","message":{
            "id":id,"type":"message","role":"assistant","model":"claude-sonnet-4-6",
            "content":[],"usage":{"input_tokens":10,"output_tokens":0}
        }}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig"}}),
        json!({"type":"content_block_stop","index":0}),
    ];
    if second {
        events.extend([
            json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":"The answer"}}),
            json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":" is nine. I checked twice. Both prices match."}}),
            json!({"type":"content_block_stop","index":1}),
        ]);
    }
    let index = if second { 2 } else { 1 };
    events.push(json!({"type":"content_block_start","index":index,"content_block":{"type":"tool_use","id":format!("toolu_{id}"),"name":"python","input":{}}}));
    let tail = [
        json!({"type":"content_block_stop","index":index}),
        json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":if second {744} else {393}}}),
        json!({"type":"message_stop"}),
    ];
    let input = |part| json!({"type":"content_block_delta","index":index,"delta":{"type":"input_json_delta","partial_json":part}});
    events.push(input(r#"{"unused":""#));
    events.push(input("fragment"));
    events.push(input(r#""}"#));
    events.extend(tail);
    events
        .into_iter()
        .map(|event| {
            format!(
                "event: {}\ndata: {event}\n\n",
                event["type"].as_str().unwrap()
            )
        })
        .collect::<String>()
        .into_bytes()
}

#[derive(Clone)]
struct MockClaudeLayer {
    held: mpsc::UnboundedSender<oneshot::Sender<()>>,
    mode: std::sync::Arc<std::sync::atomic::AtomicU8>,
}

impl nanocode::http::Layer for MockClaudeLayer {
    fn send<'a>(
        &'a self,
        request: nanocode::http::Request,
        _next: nanocode::http::Next<'a>,
    ) -> nanocode::http::BoxFuture<
        'a,
        std::result::Result<nanocode::http::Response, nanocode::http::Error>,
    > {
        let mode = self.mode.swap(0, std::sync::atomic::Ordering::AcqRel);
        if matches!(mode, 3 | 4) {
            self.mode
                .store(mode + 1, std::sync::atomic::Ordering::Release);
        }
        let held = self.held.clone();
        Box::pin(async move {
            use nanocode_http::header::{HeaderMap, HeaderName, HeaderValue};
            if mode == 5 {
                let body: Value = serde_json::from_slice(&request.body.collect().await?).unwrap();
                let messages = body["messages"].as_array().unwrap();
                let blocks = messages
                    .iter()
                    .rev()
                    .find(|m| m["role"] == "assistant")
                    .unwrap()["content"]
                    .as_array()
                    .unwrap();
                assert!(
                    blocks
                        .iter()
                        .any(|b| b["type"] == "text" && b["text"] == TOOL_ANSWER)
                );
                assert!(
                    blocks
                        .iter()
                        .any(|b| b["type"] == "tool_use" && b["id"] == "toolu_second")
                );
            }
            let mut headers = HeaderMap::new();
            headers.insert(
                HeaderName::from_static("content-type"),
                HeaderValue::from_static("text/event-stream"),
            );
            headers.insert(
                HeaderName::from_static("anthropic-ratelimit-unified-status"),
                HeaderValue::from_static(if mode == 1 { "rejected" } else { "allowed" }),
            );
            headers.insert(
                HeaderName::from_static("anthropic-ratelimit-unified-5h-utilization"),
                HeaderValue::from_static(if mode == 1 { "1.0" } else { "0.25" }),
            );
            headers.insert(
                HeaderName::from_static("anthropic-ratelimit-unified-5h-reset"),
                HeaderValue::from_static("1797400000"),
            );
            headers.insert(
                HeaderName::from_static("anthropic-ratelimit-unified-5h-status"),
                HeaderValue::from_static(if mode == 1 { "rejected" } else { "allowed" }),
            );

            if mode == 1 {
                headers.insert(
                    HeaderName::from_static("x-should-retry"),
                    HeaderValue::from_static("false"),
                );
                let body_bytes = br#"{"type":"error","error":{"type":"rate_limit_error","message":"rate limited"}}"#.to_vec();
                let body = Box::pin(nanocode_sync::stream::once(async move { Ok(body_bytes) }));
                return Ok(nanocode::http::Response::new(
                    nanocode_http::StatusCode::TOO_MANY_REQUESTS,
                    headers,
                    body,
                ));
            }

            if matches!(mode, 3 | 4) {
                let body = Box::pin(nanocode_sync::stream::once(async move {
                    Ok(tool_round(mode == 4))
                }));
                return Ok(nanocode::http::Response::new(
                    nanocode_http::StatusCode::OK,
                    headers,
                    body,
                ));
            }
            let sse = concat!(
                "event: message_start\n",
                "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_rpc_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-sonnet-4-6\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n",
                "event: content_block_start\n",
                "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                "event: content_block_delta\n",
                "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello from RPC!\"}}\n\n",
                "event: content_block_stop\n",
                "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                "event: message_delta\n",
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":4}}\n\n",
                "event: message_stop\n",
                "data: {\"type\":\"message_stop\"}\n\n"
            )
            .as_bytes()
            .to_vec();
            if mode == 2 {
                let body = Box::pin(nanocode_sync::stream::once(async move {
                    let (release, wait) = oneshot::channel();
                    held.send(release).unwrap();
                    let _ = wait.await;
                    Ok(sse)
                }));
                return Ok(nanocode::http::Response::new(
                    nanocode_http::StatusCode::OK,
                    headers,
                    body,
                ));
            }
            let body = Box::pin(nanocode_sync::stream::once(async move { Ok(sse) }));
            Ok(nanocode::http::Response::new(
                nanocode_http::StatusCode::OK,
                headers,
                body,
            ))
        })
    }
}

#[test]
fn rpc_streams_events_rate_limits_steer_unconsumed_and_cancel() {
    let home = temp_dir("stream-home");
    let work = temp_dir("stream-work");
    let runtime = nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");

    let mode = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0));
    let (held, mut pending) = mpsc::unbounded_channel();
    let clients = ModelClients::default().claude_endpoint(
        "http://mock.invalid/v1/messages",
        MockClaudeLayer {
            held,
            mode: std::sync::Arc::clone(&mode),
        },
    );
    let rpc_args = RpcArgs {
        home: Some(home.clone()),
        no_tempo_tools: true,
        no_subagents: false,
        auth_mode: None,
        account: None,
        pre_tool_hook: None,
        pass_env: Vec::new(),
    };

    let (in_tx, in_rx) = mpsc::unbounded_channel();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel();

    runtime.block_on(async {
        let server = nanocode_platform::spawn_task(run_io(rpc_args, clients, in_rx, out_tx));

        in_tx
            .send(
                json!({
                    "id": "open-1",
                    "method": "session.open",
                    "params": {
                        "harness": "claude",
                        "model": "claude-sonnet-4-6",
                        "auth_mode": "auto",
                        "cwd": work.to_str().unwrap(),
                        "no_subagents": true
                    }
                })
                .to_string(),
            )
            .unwrap();

        let mut open_events = Vec::new();
        loop {
            let line = out_rx.recv().await.expect("open response");
            let msg: Value = serde_json::from_str(&line).unwrap();
            let done = msg.get("id").and_then(Value::as_str) == Some("open-1");
            open_events.push(msg);
            if done {
                break;
            }
        }
        assert!(
            open_events
                .iter()
                .any(|m| m.get("type").and_then(Value::as_str) == Some("session.started"))
        );
        let opened_id = open_events
            .iter()
            .find(|m| m.get("id").and_then(Value::as_str) == Some("open-1"))
            .unwrap()["result"]["session_id"]
            .as_str()
            .unwrap()
            .to_owned();

        mode.store(0, std::sync::atomic::Ordering::Release);
        in_tx
            .send(
                json!({
                    "id": "turn-single",
                    "method": "turn.start",
                    "params": { "prompt": "Say hello in one sentence" }
                })
                .to_string(),
            )
            .unwrap();
        let mut single_events = Vec::new();
        loop {
            let line = out_rx.recv().await.expect("turn-single event");
            let msg: Value = serde_json::from_str(&line).unwrap();
            let is_terminal = msg.get("type").and_then(Value::as_str) == Some("run.completed");
            single_events.push(msg);
            if is_terminal {
                break;
            }
        }
        let single_calls = single_events
            .iter()
            .filter(|m| m.get("type").and_then(Value::as_str) == Some("model.call.completed"))
            .count();
        assert_eq!(
            single_calls, 1,
            "1-sentence RPC turn must make exactly 1 model call without spurious finish check"
        );
        assert!(
            !single_events
                .iter()
                .any(|m| m.get("type").and_then(Value::as_str) == Some("context.notice")),
            "RPC turn must not trigger headless finish-check context.notice by default"
        );

        mode.store(3, std::sync::atomic::Ordering::Release);
        in_tx
            .send(
                json!({"id":"tools","method":"turn.start","params":{"prompt":"[batch input 1 of 2] Background task finished.\n[batch input 2 of 2] User: Check twice.\n[batch end]"}})
                    .to_string(),
            )
            .unwrap();
        let mut order = Vec::new();
        let mut streamed = String::new();
        let mut messages = Vec::new();
        loop {
            let msg: Value = serde_json::from_str(&out_rx.recv().await.unwrap()).unwrap();
            let payload = &msg["payload"];
            match msg["type"].as_str() {
                Some("run.completed") => break,
                Some("run.failed") => panic!("{msg}"),
                Some("tool.result") if payload["call_id"] == "toolu_first" => order.push("result"),
                Some("assistant.delta") if payload["model_call_index"] == 2 => {
                    streamed.push_str(payload["text"].as_str().unwrap());
                }
                Some("assistant.text_block_end") if payload["model_call_index"] == 2 => {
                    assert_eq!(streamed, TOOL_ANSWER);
                    assert_eq!(payload["item_id"], "second");
                    order.push("end");
                }
                Some("assistant.message") if payload["model_call_index"] == 2 => {
                    messages.push(payload["text"].clone());
                }
                Some("model.call.completed") if payload["call_index"] == 2 => {
                    order.push("complete");
                }
                _ => {}
            }
        }
        assert_eq!(order, ["result", "end", "complete"]);
        assert_eq!(messages, [TOOL_ANSWER]);

        mode.store(2, std::sync::atomic::Ordering::Release);
        in_tx
            .send(
                json!({
                    "id": "turn-1",
                    "method": "turn.start",
                    "params": { "prompt": "Say hello" }
                })
                .to_string(),
            )
            .unwrap();
        let turn_id = loop {
            let line = out_rx.recv().await.expect("turn-1 accept");
            let msg: Value = serde_json::from_str(&line).unwrap();
            if msg.get("id").and_then(Value::as_str) == Some("turn-1") {
                assert_eq!(msg["ok"], true);
                assert_eq!(msg["result"]["accepted"], true);
                break msg["result"]["turn_id"].as_str().unwrap().to_owned();
            }
        };
        in_tx
            .send(
                json!({
                    "id": "steer-1",
                    "method": "turn.steer",
                    "params": { "turn_id": turn_id, "steer_id": "st-absorbed", "text": "follow up" }
                })
                .to_string(),
            )
            .unwrap();

        let release = pending.recv().await.unwrap();
        let mut turn1_events = Vec::new();
        loop {
            let msg: Value = serde_json::from_str(&out_rx.recv().await.unwrap()).unwrap();
            if msg["id"] == "steer-1" {
                assert_eq!(msg["ok"], true);
                release.send(()).unwrap();
                break;
            }
            turn1_events.push(msg);
        }
        loop {
            let line = out_rx.recv().await.expect("turn-1 event");
            let msg: Value = serde_json::from_str(&line).unwrap();
            let is_terminal = msg.get("type").and_then(Value::as_str) == Some("run.completed");
            turn1_events.push(msg);
            if is_terminal {
                break;
            }
        }
        let rl = turn1_events
            .iter()
            .find(|m| m.get("type").and_then(Value::as_str) == Some("rate_limit.observed"))
            .expect("rate_limit.observed event");
        assert_eq!(rl["request_id"], "turn-1");
        assert_eq!(rl["payload"]["provider"], "claude");
        assert_eq!(rl["payload"]["buckets"][0]["bucket_id"], "five_hour");
        assert_eq!(rl["payload"]["buckets"][0]["remaining_fraction"], 0.75);

        assert!(
            turn1_events
                .iter()
                .any(|m| m.get("type").and_then(Value::as_str) == Some("assistant.delta"))
        );
        assert!(
            turn1_events
                .iter()
                .any(
                    |m| m.get("type").and_then(Value::as_str) == Some("steer.consumed")
                        && m["payload"]["steer_id"] == "st-absorbed"
                        && m["payload"]["recorded"] == true
                )
        );

        in_tx
            .send(
                json!({
                    "id": "fork-1",
                    "method": "session.fork",
                    "params": {}
                })
                .to_string(),
            )
            .unwrap();
        loop {
            let line = out_rx.recv().await.expect("fork-1 response");
            let msg: Value = serde_json::from_str(&line).unwrap();
            if msg.get("id").and_then(Value::as_str) == Some("fork-1") {
                assert_eq!(msg["ok"], true, "fork-1 failed: {msg}");
                let forked_id = msg["result"]["session_id"].as_str().unwrap();
                assert_ne!(forked_id, opened_id);
                break;
            }
        }

        mode.store(0, std::sync::atomic::Ordering::Release);
        in_tx
            .send(
                json!({
                    "id": "compact-1",
                    "method": "session.compact",
                    "params": {}
                })
                .to_string(),
            )
            .unwrap();
        loop {
            let line = out_rx.recv().await.expect("compact-1 response");
            let msg: Value = serde_json::from_str(&line).unwrap();
            if msg.get("id").and_then(Value::as_str) == Some("compact-1") {
                assert_eq!(msg["ok"], true, "compact-1 failed: {msg}");
                assert_eq!(msg["result"]["compacted"], true);
                break;
            }
        }

        mode.store(2, std::sync::atomic::Ordering::Release);
        in_tx
            .send(
                json!({
                    "id": "turn-2",
                    "method": "turn.start",
                    "params": { "prompt": "Cancel me" }
                })
                .to_string(),
            )
            .unwrap();
        let turn_id = loop {
            let line = out_rx.recv().await.expect("turn-2 accept");
            let msg: Value = serde_json::from_str(&line).unwrap();
            if msg.get("id").and_then(Value::as_str) == Some("turn-2") {
                assert_eq!(msg["ok"], true);
                break msg["result"]["turn_id"].as_str().unwrap().to_owned();
            }
        };
        let _held = pending.recv().await.unwrap();
        in_tx
            .send(
                json!({
                    "id": "steer-2",
                    "method": "turn.steer",
                    "params": {
                        "turn_id": turn_id,
                        "steer_id": "cancelled",
                        "text": "not committed"
                    }
                })
                .to_string(),
            )
            .unwrap();
        loop {
            let msg: Value = serde_json::from_str(&out_rx.recv().await.unwrap()).unwrap();
            if msg["id"] == "steer-2" {
                assert_eq!(msg["ok"], true);
                break;
            }
        }
        in_tx
            .send(
                json!({
                    "id": "cancel-2",
                    "method": "turn.cancel",
                    "params": { "turn_id": turn_id, "mode": "immediate" }
                })
                .to_string(),
            )
            .unwrap();

        let mut saw_cancel_ok = false;
        let mut saw_failed = false;
        let mut discarded = false;
        while !(saw_cancel_ok && saw_failed) {
            let line = out_rx.recv().await.expect("turn-2 cancel");
            let msg: Value = serde_json::from_str(&line).unwrap();
            if msg.get("id").and_then(Value::as_str) == Some("cancel-2") {
                assert_eq!(msg["ok"], true);
                assert_eq!(msg["result"]["cancelled"], true);
                saw_cancel_ok = true;
            }
            if msg["type"] == "steer.consumed" {
                assert_eq!(
                    msg["payload"],
                    json!({"steer_id":"cancelled","recorded":false})
                );
                discarded = true;
            }
            if msg.get("type").and_then(Value::as_str) == Some("run.failed") {
                assert!(discarded);
                assert_eq!(msg["payload"]["status"], "cancelled");
                saw_failed = true;
            }
        }

        mode.store(1, std::sync::atomic::Ordering::Release);
        in_tx
            .send(
                json!({
                    "id": "turn-429",
                    "method": "turn.start",
                    "params": { "prompt": "Trigger 429" }
                })
                .to_string(),
            )
            .unwrap();
        let mut turn429_events = Vec::new();
        loop {
            let line = out_rx.recv().await.expect("turn-429 event");
            let msg: Value = serde_json::from_str(&line).unwrap();
            let is_failed = msg.get("type").and_then(Value::as_str) == Some("run.failed");
            turn429_events.push(msg);
            if is_failed {
                break;
            }
        }
        let rl_429 = turn429_events
            .iter()
            .find(|m| m.get("type").and_then(Value::as_str) == Some("rate_limit.observed"))
            .expect("429 rate_limit.observed");
        assert_eq!(rl_429["payload"]["status"], "rejected");
        assert_eq!(rl_429["payload"]["buckets"][0]["remaining_fraction"], 0.0);
        let failed_429 = turn429_events
            .iter()
            .find(|m| m.get("type").and_then(Value::as_str) == Some("run.failed"))
            .expect("429 run.failed");
        assert_eq!(failed_429["payload"]["rate_limited"], true);
        assert_eq!(failed_429["payload"]["reset_at"], 1797400000);

        in_tx
            .send(
                json!({
                    "id": "close-1",
                    "method": "session.close",
                    "params": {}
                })
                .to_string(),
            )
            .unwrap();
        loop {
            let line = out_rx.recv().await.expect("close-1");
            let msg: Value = serde_json::from_str(&line).unwrap();
            if msg.get("id").and_then(Value::as_str) == Some("close-1") {
                assert_eq!(msg["ok"], true);
                assert_eq!(msg["result"]["closed"], true);
                break;
            }
        }
        drop(in_tx);
        server.await.unwrap().expect("server exited ok");
    });

    let _ = std::fs::remove_dir_all(&home);
    let _ = std::fs::remove_dir_all(&work);
}
