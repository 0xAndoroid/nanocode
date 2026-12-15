use std::{path::PathBuf, sync::Arc, time::Instant};

use nanocode_computer::{
    session::{
        AdmitOutcome, AstraProfile, HandoffAdmission, HandoffChannel, HudEvent, ImageDetailMode,
        LiveSnapshot, SidebandCommand, sideband_context_events,
    },
    stream::{
        AudioWireOutcome, CaptureSource, ControlGate, Frame, FrameFlow, InterruptReason,
        SteerEvent, SteerQueue, hash_bytes, summarize_latencies,
    },
    voice::{PersistentWsPool, TransportMode, VoiceAction, VoiceConfig, VoicePipe},
};
use nanocode_executor::process::{Child, ChildStdin, ChildStdout, Command};
use nanocode_io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use nanocode_sync::{SinkExt, StreamExt};
use nanocode_websocket::{
    Connector, IntoClientRequest, Message, WebSocketStream, connect_async_tls_with_config,
};
use serde_json::{Value, json};
use std::process::Stdio;

use super::repl::{CuaJsRepl, ReplHost, settle_wait_ms};
use crate::{cli::CuaRunArgs, host::Result};

enum Driver {
    #[cfg(target_os = "macos")]
    InProcess(nanocode_computer::embedded::Server),
    Subprocess {
        _child: Child,
        stdin: ChildStdin,
        lines: nanocode_io::Lines<BufReader<ChildStdout>>,
        next_id: u64,
    },
}

impl Driver {
    async fn connect() -> Result<Self> {
        if let Some(explicit) = std::env::var_os("CUA_DRIVER_PATH")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
        {
            return Self::spawn_stdio(explicit).await;
        }
        #[cfg(target_os = "macos")]
        {
            let server = nanocode_computer::embedded::Server::start("cua-run")
                .await
                .map_err(|e| format!("failed to start in-process desktop session: {e}"))?;
            Ok(Self::InProcess(server))
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err("Direct TURBO desktop control requires macOS, or set CUA_DRIVER_PATH".into())
        }
    }

    async fn spawn_stdio(path: PathBuf) -> Result<Self> {
        let mut child = Command::new(&path)
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let stdin = child.stdin.take().ok_or("driver stdin unavailable")?;
        let stdout = child.stdout.take().ok_or("driver stdout unavailable")?;
        let mut driver = Self::Subprocess {
            _child: child,
            stdin,
            lines: BufReader::new(stdout).lines(),
            next_id: 1,
        };
        let _ = driver
            .rpc(
                "initialize",
                json!({
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "nanocode-cua-run", "version": env!("CARGO_PKG_VERSION")},
                }),
            )
            .await?;
        Ok(driver)
    }

    async fn rpc(&mut self, method: &str, params: Value) -> Result<Value> {
        match self {
            #[cfg(target_os = "macos")]
            Self::InProcess(_) => unreachable!(),
            Self::Subprocess {
                stdin,
                lines,
                next_id,
                ..
            } => {
                let id = *next_id;
                *next_id += 1;
                let mut msg = serde_json::to_string(&json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": method,
                    "params": params,
                }))?;
                msg.push('\n');
                stdin.write_all(msg.as_bytes()).await?;
                stdin.flush().await?;
                let line = lines
                    .next_line()
                    .await?
                    .ok_or("driver closed stdout unexpectedly")?;
                let parsed: Value = serde_json::from_str(&line)?;
                if let Some(err) = parsed.get("error") {
                    return Err(format!("driver RPC error: {err}").into());
                }
                Ok(parsed["result"].clone())
            }
        }
    }

    async fn call_tool(&mut self, name: &str, arguments: Value) -> Result<Value> {
        match self {
            #[cfg(target_os = "macos")]
            Self::InProcess(server) => server
                .call_tool(name, arguments)
                .await
                .map_err(|e| e.message.into()),
            Self::Subprocess { .. } => {
                self.rpc("tools/call", json!({"name": name, "arguments": arguments}))
                    .await
            }
        }
    }

    fn live_snapshot(&self) -> Option<LiveSnapshot> {
        match self {
            #[cfg(target_os = "macos")]
            Self::InProcess(server) => Some(server.live_snapshot()),
            Self::Subprocess { .. } => None,
        }
    }

    fn interrupt_now(&self, reason: InterruptReason) {
        #[cfg(target_os = "macos")]
        if let Self::InProcess(server) = self {
            server.interrupt_now(reason);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = reason;
    }
}

type WsConn = WebSocketStream<nanocode_websocket::MaybeTlsStream<nanocode_executor::TcpStream>>;

const CODEX_RESPONSES_WS: &str = "wss://chatgpt.com/backend-api/codex/responses";
const RESPONSES_WS_BETA: &str = "responses_websockets=2026-02-06";
const SKYDIVE_INSTRUCTIONS: &str = "You are a high-speed macOS computer-use agent driving the target window over 60fps ScreenCaptureKit with a tiny top-center Pyramid COS pill and a transparent on-screen annotation canvas. All click (x, y) coordinates are in the screenshot's exact pixel dimensions (width x height reported in the prompt). For any multi-step sequence of visible targets, batch ALL steps into ONE persistent js tool call using await sky.click(x, y), await sky.typeText(text), await sky.paste(text), await sky.pressKey(key, modifiers), await sky.setValue(element_index, value), await sky.observe({ include_ax: true }), and await sky.annotate({...}) so the whole workflow finishes in 1-2 turns! Use screen_annotate (or sky.annotate inside js) with normalized 0..1 screen coordinates whenever helpful or requested to write live checklists, labels, highlights, and compact pill_label status directly on screen. Call done as soon as the final screenshot visibly verifies completion.";

#[derive(Clone)]
struct ResolvedAuth {
    bearer: Option<String>,
    account_id: Option<String>,
    codex_chatgpt: bool,
    endpoint: String,
    transport: TransportMode,
}

fn load_auth_file(path: &std::path::Path) -> Option<(String, Option<String>, bool)> {
    let raw = std::fs::read_to_string(path).ok()?;
    let parsed: Value = serde_json::from_str(&raw).ok()?;
    if let Some(access) = parsed["tokens"]["access_token"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
    {
        let account_id = parsed["tokens"]["account_id"]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned);
        return Some((access.to_owned(), account_id, true));
    }
    if let Some(key) = parsed["OPENAI_API_KEY"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
    {
        return Some((key.to_owned(), None, false));
    }
    None
}

fn resolve_auth(api_base_arg: Option<String>, transport_arg: Option<&str>) -> Result<ResolvedAuth> {
    let explicit_base = api_base_arg.or_else(|| std::env::var("OPENAI_BASE_URL").ok());
    let is_local = explicit_base.as_deref().is_some_and(|b| {
        b.starts_with("http://127.0.0.1")
            || b.starts_with("http://localhost")
            || b.starts_with("ws://127.0.0.1")
            || b.starts_with("ws://localhost")
    });
    let explicit_transport = transport_arg.and_then(TransportMode::parse);
    if is_local {
        let base = explicit_base.unwrap_or_default();
        let transport = explicit_transport.unwrap_or_else(|| {
            if base.starts_with("ws://") || base.starts_with("wss://") {
                TransportMode::PersistentWebSocket
            } else {
                TransportMode::HttpResponses
            }
        });
        return Ok(ResolvedAuth {
            bearer: std::env::var("OPENAI_API_KEY").ok(),
            account_id: None,
            codex_chatgpt: false,
            endpoint: base,
            transport,
        });
    }
    if let Ok(key) = std::env::var("OPENAI_API_KEY")
        && !key.trim().is_empty()
    {
        let base = explicit_base.unwrap_or_else(|| "https://api.openai.com/v1".into());
        let transport = explicit_transport.unwrap_or_else(|| {
            if base.starts_with("ws://") || base.starts_with("wss://") {
                TransportMode::PersistentWebSocket
            } else {
                TransportMode::HttpResponses
            }
        });
        return Ok(ResolvedAuth {
            bearer: Some(key),
            account_id: None,
            codex_chatgpt: base.contains("chatgpt.com/backend-api/codex"),
            endpoint: base,
            transport,
        });
    }
    let home = std::env::var_os("HOME").map(PathBuf::from);
    if let Some(home) = &home {
        for rel in [".codex/auth.json", ".nanocode/auth.json"] {
            if let Some((bearer, account_id, is_chatgpt)) = load_auth_file(&home.join(rel)) {
                let endpoint = explicit_base.unwrap_or_else(|| {
                    if is_chatgpt {
                        CODEX_RESPONSES_WS.to_owned()
                    } else {
                        "https://api.openai.com/v1".to_owned()
                    }
                });
                let codex_chatgpt = is_chatgpt || endpoint.contains("chatgpt.com/backend-api/codex");
                let transport = explicit_transport.unwrap_or_else(|| {
                    if codex_chatgpt || endpoint.starts_with("ws://") || endpoint.starts_with("wss://") {
                        TransportMode::PersistentWebSocket
                    } else {
                        TransportMode::HttpResponses
                    }
                });
                return Ok(ResolvedAuth {
                    bearer: Some(bearer),
                    account_id,
                    codex_chatgpt,
                    endpoint,
                    transport,
                });
            }
        }
        if let Ok(raw) = std::fs::read_to_string(home.join(".nanocode/openai-api-key")) {
            let key = raw.trim().to_owned();
            if !key.is_empty() {
                let base = explicit_base.unwrap_or_else(|| "https://api.openai.com/v1".into());
                let transport = explicit_transport.unwrap_or(TransportMode::HttpResponses);
                return Ok(ResolvedAuth {
                    bearer: Some(key),
                    account_id: None,
                    codex_chatgpt: false,
                    endpoint: base,
                    transport,
                });
            }
        }
    }
    Err("No auth found: set OPENAI_API_KEY or sign in via ~/.nanocode/auth.json or ~/.codex/auth.json (or pass --api-base ws://127.0.0.1:... for local testing)".into())
}

fn ws_endpoint_url(base: &str) -> String {
    let converted = if let Some(rest) = base.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = base.strip_prefix("http://") {
        format!("ws://{rest}")
    } else {
        base.to_owned()
    };
    let trimmed = converted.trim_end_matches('/');
    if trimmed.ends_with("/responses") {
        trimmed.to_owned()
    } else {
        format!("{trimmed}/responses")
    }
}

enum TurnStreamEvent {
    FunctionCall(Value),
    Completed(Value),
    Failed(u16, Value),
}

enum ModelLink {
    Http {
        client: nanocode_http::Client,
        endpoint: String,
        api_key: Option<String>,
        pending_http: Option<(u16, Value)>,
    },
    WebSocket {
        socket: WsConn,
        pool: PersistentWsPool,
        turn_state: Option<String>,
    },
}

impl ModelLink {
    async fn connect(
        auth: &ResolvedAuth,
        session_id: &str,
        turn_state_hdr: Option<&str>,
    ) -> Result<Self> {
        let wants_ws = auth.endpoint.starts_with("ws://")
            || auth.endpoint.starts_with("wss://")
            || auth.transport == TransportMode::PersistentWebSocket;
        if wants_ws {
            let url = ws_endpoint_url(&auth.endpoint);
            let connector = if url.starts_with("wss://") {
                Connector::Rustls(nanocode_tls::native_client_config().await?)
            } else {
                Connector::Plain
            };
            let mut request = url
                .as_str()
                .into_client_request()
                .map_err(|error| format!("invalid websocket url {url}: {error}"))?;
            let headers = request.headers_mut();
            if let Some(bearer) = &auth.bearer
                && let Ok(val) = nanocode_http::types::HeaderValue::from_str(&format!("Bearer {bearer}"))
            {
                headers.insert(nanocode_http::types::header::AUTHORIZATION, val);
            }
            if let Some(account_id) = &auth.account_id
                && let Ok(val) = nanocode_http::types::HeaderValue::from_str(account_id)
            {
                headers.insert("ChatGPT-Account-ID", val);
            }
            if let Some(state) = turn_state_hdr
                && let Ok(val) = nanocode_http::types::HeaderValue::from_str(state)
            {
                headers.insert("x-codex-turn-state", val);
            }
            headers.insert(
                "OpenAI-Beta",
                nanocode_http::types::HeaderValue::from_static(RESPONSES_WS_BETA),
            );
            headers.insert(
                "originator",
                nanocode_http::types::HeaderValue::from_static("nanocode"),
            );
            if let Ok(val) = nanocode_http::types::HeaderValue::from_str(session_id) {
                headers.insert("session-id", val.clone());
                headers.insert("thread-id", val.clone());
                headers.insert("x-client-request-id", val);
            }
            headers.insert(
                nanocode_http::types::header::USER_AGENT,
                nanocode_http::types::HeaderValue::from_static(concat!(
                    "nanocode/",
                    env!("CARGO_PKG_VERSION")
                )),
            );
            let (socket, response) = connect_async_tls_with_config(request, None, true, connector)
                .await
                .map_err(|error| format!("persistent websocket connect to {url} failed: {error}"))?;
            let turn_state = response
                .headers()
                .get("x-codex-turn-state")
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
            let pool = PersistentWsPool::new();
            pool.prewarm();
            return Ok(Self::WebSocket {
                socket,
                pool,
                turn_state,
            });
        }
        let trimmed = auth.endpoint.trim_end_matches('/');
        let endpoint = if trimmed.ends_with("/responses") {
            trimmed.to_owned()
        } else {
            format!("{trimmed}/responses")
        };
        Ok(Self::Http {
            client: nanocode_http::Client::new(),
            endpoint,
            api_key: auth.bearer.clone(),
            pending_http: None,
        })
    }

    async fn prewarm(&mut self, base_body: &Value) -> Option<String> {
        let Self::WebSocket { socket, .. } = self else {
            return None;
        };
        let mut obj = base_body.as_object().cloned().unwrap_or_default();
        obj.insert("type".into(), "response.create".into());
        obj.insert("generate".into(), false.into());
        obj.insert("input".into(), json!([]));
        let payload = Value::Object(obj);
        if socket
            .send(Message::Text(payload.to_string().into()))
            .await
            .is_err()
        {
            return None;
        }
        while let Ok(Some(Ok(msg))) = nanocode_platform::timeout(
            std::time::Duration::from_secs(6),
            socket.next(),
        )
        .await
        {
            match msg {
                Message::Text(text) => {
                    let Ok(parsed) = serde_json::from_str::<Value>(&text) else {
                        continue;
                    };
                    if parsed["type"] == "response.completed" {
                        return parsed["response"]["id"].as_str().map(str::to_owned);
                    }
                    if parsed["type"] == "response.failed" || parsed["type"] == "error" {
                        return None;
                    }
                }
                Message::Ping(bytes) => {
                    let _ = socket.send(Message::Pong(bytes)).await;
                }
                Message::Close(_) => return None,
                _ => {}
            }
        }
        None
    }

    async fn start_turn(&mut self, body: &Value, has_frame: bool) -> std::result::Result<(), String> {
        match self {
            Self::Http {
                client,
                endpoint,
                api_key,
                pending_http,
            } => {
                let res = post_response(client, endpoint, api_key.as_deref(), body).await?;
                *pending_http = Some(res);
                Ok(())
            }
            Self::WebSocket { socket, pool, .. } => {
                pool.dispatch_turn(has_frame);
                let mut obj = body.as_object().cloned().unwrap_or_default();
                obj.insert("type".into(), "response.create".into());
                let payload = Value::Object(obj);
                socket
                    .send(Message::Text(payload.to_string().into()))
                    .await
                    .map_err(|error| format!("ws send failed: {error}"))
            }
        }
    }

    async fn next_event(&mut self) -> std::result::Result<TurnStreamEvent, String> {
        match self {
            Self::Http { pending_http, .. } => {
                let (status, resp) = pending_http
                    .take()
                    .ok_or_else(|| "http turn already consumed".to_owned())?;
                if status >= 400 {
                    Ok(TurnStreamEvent::Failed(status, resp))
                } else {
                    Ok(TurnStreamEvent::Completed(resp))
                }
            }
            Self::WebSocket { socket, .. } => {
                while let Some(frame) = socket.next().await {
                    let msg = frame.map_err(|error| format!("ws recv failed: {error}"))?;
                    match msg {
                        Message::Text(text) => {
                            let parsed: Value = serde_json::from_str(&text)
                                .map_err(|error| format!("ws invalid json: {error}"))?;
                            match parsed["type"].as_str() {
                                Some("response.output_item.done") => {
                                    if parsed["item"]["type"] == "function_call" {
                                        return Ok(TurnStreamEvent::FunctionCall(
                                            parsed["item"].clone(),
                                        ));
                                    }
                                }
                                Some("response.completed") => {
                                    return Ok(TurnStreamEvent::Completed(
                                        parsed["response"].clone(),
                                    ));
                                }
                                Some("response.failed" | "error") => {
                                    return Ok(TurnStreamEvent::Failed(400, parsed));
                                }
                                None if parsed.get("output").is_some() => {
                                    return Ok(TurnStreamEvent::Completed(parsed));
                                }
                                _ => {}
                            }
                        }
                        Message::Ping(bytes) => {
                            let _ = socket.send(Message::Pong(bytes)).await;
                        }
                        Message::Close(_) => {
                            return Err("persistent websocket closed by peer".into());
                        }
                        _ => {}
                    }
                }
                Err("persistent websocket ended before response".into())
            }
        }
    }

    fn ws_connections(&self) -> u64 {
        match self {
            Self::WebSocket { pool, .. } => pool.stats().connections_opened,
            Self::Http { .. } => 0,
        }
    }

    fn turn_state(&self) -> Option<&str> {
        match self {
            Self::WebSocket { turn_state, .. } => turn_state.as_deref(),
            Self::Http { .. } => None,
        }
    }
}

fn build_request_body(
    auth: &ResolvedAuth,
    profile: &AstraProfile,
    tools_schema: &Value,
    session_id: &str,
    input_items: Value,
    previous_response_id: Option<&str>,
) -> Value {
    let mut body = if auth.codex_chatgpt {
        json!({
            "model": profile.model,
            "instructions": SKYDIVE_INSTRUCTIONS,
            "input": input_items,
            "tools": tools_schema,
            "tool_choice": "auto",
            "parallel_tool_calls": true,
            "reasoning": {"effort": profile.thinking},
            "store": false,
            "prompt_cache_key": session_id,
            "client_metadata": {
                "x-codex-responses-lite": if profile.responses_lite { "true" } else { "false" }
            }
        })
    } else {
        json!({
            "model": profile.model,
            "instructions": SKYDIVE_INSTRUCTIONS,
            "input": input_items,
            "tools": tools_schema,
            "tool_choice": "auto",
            "parallel_tool_calls": true,
            "reasoning": {"effort": profile.thinking},
            "service_tier": profile.service_tier,
            "prompt_cache_key": session_id,
            "prompt_cache_retention": "in-memory"
        })
    };
    if let Some(prev) = previous_response_id {
        body["previous_response_id"] = prev.into();
    }
    body
}

fn emit_hud_socket(
    path: Option<&std::path::Path>,
    snap: Option<&LiveSnapshot>,
    mode: &str,
    ws_connections: u64,
    voice_enabled: bool,
    step_ms: u64,
    finished: bool,
) {
    let Some(path) = path else {
        return;
    };
    let Some(snap) = snap else {
        return;
    };
    if let Ok(mut stream) = std::os::unix::net::UnixStream::connect(path) {
        let mut msg = snap.meta_json();
        msg["skydive_mode"] = mode.into();
        msg["mode"] = if voice_enabled { "voice" } else { "interactive" }.into();
        msg["ws_connections"] = ws_connections.into();
        msg["voice_enabled"] = voice_enabled.into();
        msg["driver_ms"] = step_ms.into();
        msg["last_driver_ms"] = step_ms.into();
        msg["done"] = finished.into();
        if let Some(jpeg) = &snap.frame_jpeg {
            msg["frame_jpeg_b64"] = nanocode_sys::base64::STANDARD.encode(jpeg).into();
        }
        if let Ok(mut line) = serde_json::to_string(&msg) {
            line.push('\n');
            let _ = std::io::Write::write_all(&mut stream, line.as_bytes());
        }
    }
}

fn text_of(result: &Value) -> String {
    result["content"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter(|item| item["type"] == "text")
                .filter_map(|item| item["text"].as_str())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

fn emit_hud(event: &HudEvent, as_json: bool, sideband: bool, handoff_id: &str) {
    if sideband {
        println!(
            "{}",
            json!({"type": "hud", "handoff_id": handoff_id, "payload": event.to_json()})
        );
        match event {
            HudEvent::ActionDispatched {
                step,
                tool,
                elapsed_ms,
                ..
            } => {
                for ev in sideband_context_events(
                    handoff_id,
                    HandoffChannel::Commentary,
                    &format!("[COMMENTARY] step {step}: {tool} ({elapsed_ms}ms)"),
                ) {
                    println!("{ev}");
                }
            }
            HudEvent::Completed { steps, summary, .. } => {
                for ev in sideband_context_events(
                    handoff_id,
                    HandoffChannel::Speakable,
                    &format!("[FINAL] completed in {steps} steps: {summary}"),
                ) {
                    println!("{ev}");
                }
            }
            _ => {}
        }
    } else if as_json {
        println!("{}", event.to_json());
    } else {
        println!("{}", event.format_line());
    }
}

fn driver_tools_schema() -> Value {
    json!([
        {
            "type": "function",
            "name": "js",
            "description": "Execute async JavaScript in a persistent VM REPL with sky and cua.getApp() helpers (await sky.click(x, y), await sky.click({ element_index }), await sky.typeText(text), await sky.paste(text), await sky.pressKey(key, modifiers), await sky.setValue(element_index, value), await sky.selectText(element_index, text), await sky.performSecondaryAction(element_index, action), await sky.observe({ include_ax: true }), await sky.annotate({...}), await sky.sleep(ms)). Assign to globalThis.x to persist values across calls. Intermediate calls skip screenshots and one fresh screenshot is captured automatically at the end. Prefer this for any multi-step sequence!",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"}
                },
                "required": ["code"]
            }
        },
        {
            "type": "function",
            "name": "js_reset",
            "description": "Reset the persistent JS REPL context.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "type": "function",
            "name": "observe",
            "description": "Observe the target window with stateful AX tree diffing (returns full AX tree with element_index first, compact +/~/- deltas thereafter) and optional screenshot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "include_ax": {"type": "boolean"},
                    "include_screenshot": {"type": "boolean"},
                    "disable_diff": {"type": "boolean"}
                }
            }
        },
        {
            "type": "function",
            "name": "click",
            "description": "Click window screenshot coordinates (x, y) or an AX element_index with fused fresh frame capture.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "element_index": {"type": "integer"},
                    "button": {"type": "string", "enum": ["left", "right", "middle"]},
                    "count": {"type": "integer"},
                    "modifiers": {"type": "array", "items": {"type": "string", "enum": ["cmd", "ctrl", "alt", "shift"]}},
                    "duration_ms": {"type": "number"}
                }
            }
        },
        {
            "type": "function",
            "name": "set_value",
            "description": "Set the AXValue of a text field/control directly by element_index without typing.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_index": {"type": "integer"},
                    "value": {"type": "string"}
                },
                "required": ["element_index", "value"]
            }
        },
        {
            "type": "function",
            "name": "select_text",
            "description": "Select text in an AX text element by element_index.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_index": {"type": "integer"},
                    "text": {"type": "string"}
                },
                "required": ["element_index", "text"]
            }
        },
        {
            "type": "function",
            "name": "perform_secondary_action",
            "description": "Invoke a named AX action (e.g. AXShowMenu, AXIncrement, AXConfirm) on element_index.",
            "parameters": {
                "type": "object",
                "properties": {
                    "element_index": {"type": "integer"},
                    "action": {"type": "string"}
                },
                "required": ["element_index", "action"]
            }
        },
        {
            "type": "function",
            "name": "press_key",
            "description": "Press a key chord with optional hold duration and fused fresh frame capture.",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "modifiers": {"type": "array", "items": {"type": "string", "enum": ["cmd", "ctrl", "alt", "shift"]}},
                    "duration_ms": {"type": "number"}
                },
                "required": ["key"]
            }
        },
        {
            "type": "function",
            "name": "type_text",
            "description": "Type text into the focused element with fused fresh frame capture.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"]
            }
        },
        {
            "type": "function",
            "name": "paste",
            "description": "Paste text via clipboard (preserving user clipboard) with fused fresh frame capture.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"]
            }
        },
        {
            "type": "function",
            "name": "run_steps",
            "description": "Execute a bounded local batch of steps with per-step interrupt checks and no replay.",
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "tool": {"type": "string"},
                                "args": {"type": "object"}
                            },
                            "required": ["tool"]
                        }
                    }
                },
                "required": ["steps"]
            }
        },
        {
            "type": "function",
            "name": "screen_annotate",
            "description": "Write or update floating click-through text, live checklists (with done checkmarks), highlights, or the top-center pill label directly on the user's screen using normalized 0..1 screen coordinates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["upsert", "remove", "clear", "set_status"]},
                    "id": {"type": "string"},
                    "kind": {"type": "string", "enum": ["text", "checklist", "highlight", "badge"]},
                    "x": {"type": "number"},
                    "y": {"type": "number"},
                    "width": {"type": "number"},
                    "height": {"type": "number"},
                    "text": {"type": "string"},
                    "pill_label": {"type": "string"},
                    "tone": {"type": "string", "enum": ["neutral", "accent", "success", "warning", "danger"]},
                    "size": {"type": "string", "enum": ["sm", "md", "lg"]},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string"},
                                "done": {"type": "boolean"}
                            },
                            "required": ["text"]
                        }
                    }
                }
            }
        },
        {
            "type": "function",
            "name": "done",
            "description": "Finish the computer-use task and report the verified outcome.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"]
            }
        }
    ])
}

fn image_from_result(result: &Value) -> Option<String> {
    result["content"]
        .as_array()?
        .iter()
        .find(|item| item["type"] == "image")
        .and_then(|item| item["data"].as_str())
        .map(str::to_owned)
}

fn source_from_result(result: &Value) -> CaptureSource {
    match result["structuredContent"]["capture_source"].as_str() {
        Some("screencapturekit") => CaptureSource::ScreenCaptureKit,
        Some("window_image") => CaptureSource::WindowImage,
        _ => CaptureSource::Simulated,
    }
}

fn push_frame_from_result(
    flow: &FrameFlow,
    window_id: u32,
    result: &Value,
    seq_fallback: &mut u64,
) -> Option<(String, bool, u64, CaptureSource)> {
    let b64 = image_from_result(result)?;
    let sc = &result["structuredContent"];
    *seq_fallback += 1;
    let seq = sc["frame_seq"].as_u64().unwrap_or(*seq_fallback);
    let changed = sc["frame_changed"].as_bool().unwrap_or(true);
    let lat = sc["action_to_frame_ms"].as_u64().unwrap_or(0);
    let source = source_from_result(result);
    let bytes = b64.as_bytes();
    flow.offer(Frame {
        seq,
        window_id,
        captured_at_ms: sc["frame_at_ms"].as_u64().unwrap_or(0),
        content_hash: hash_bytes(bytes),
        width: 0,
        height: 0,
        jpeg: Arc::from(bytes),
        source,
    });
    Some((b64, changed, lat, source))
}

fn spawn_stdin_steer(
    gate: Arc<ControlGate>,
    steers: Arc<SteerQueue>,
    admission: Arc<HandoffAdmission>,
    sideband: bool,
) {
    let _ = std::thread::Builder::new()
        .name("nanocode-cua-steer".into())
        .spawn(move || {
            for line in std::io::stdin().lines().map_while(std::io::Result::ok) {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if sideband && trimmed.starts_with('{') {
                    match SidebandCommand::parse_json_line(trimmed) {
                        Ok(SidebandCommand::Handoff { handoff_id, prompt }) => {
                            match admission.admit(&handoff_id, &gate) {
                                AdmitOutcome::Accepted {
                                    handoff_id,
                                    mode,
                                    seq,
                                } => {
                                    println!(
                                        "{}",
                                        json!({"type": "handoff.accepted", "handoff_id": handoff_id, "mode": mode.as_str(), "seq": seq})
                                    );
                                    steers.push(SteerEvent::Text(prompt), &gate);
                                }
                                AdmitOutcome::DuplicateIgnored(id) => {
                                    println!(
                                        "{}",
                                        json!({"type": "handoff.duplicate_ignored", "handoff_id": id})
                                    );
                                }
                                AdmitOutcome::Retired(reason) => {
                                    println!(
                                        "{}",
                                        json!({"type": "handoff.retired", "reason": reason})
                                    );
                                }
                                AdmitOutcome::Interrupted(reason) => {
                                    println!(
                                        "{}",
                                        json!({"type": "handoff.interrupted", "reason": reason.name()})
                                    );
                                }
                            }
                        }
                        Ok(SidebandCommand::SteerAudio {
                            wav_base64,
                            transcript_fallback,
                            consented,
                        }) => {
                            if let Ok(bytes) =
                                nanocode_sys::base64::STANDARD.decode(wav_base64.as_bytes())
                            {
                                steers.push(
                                    SteerEvent::AudioWav {
                                        wav_bytes: bytes,
                                        transcript_fallback,
                                        consented,
                                    },
                                    &gate,
                                );
                            }
                        }
                        Ok(SidebandCommand::Interrupt { reason }) => {
                            steers.push(SteerEvent::Takeover(reason), &gate);
                            break;
                        }
                        Ok(SidebandCommand::Resume) => {
                            gate.clear_interrupt();
                        }
                        Ok(SidebandCommand::Detach) => {
                            steers.push(
                                SteerEvent::Takeover(InterruptReason::CallerCancelled),
                                &gate,
                            );
                            break;
                        }
                        Err(message) => {
                            println!("{}", json!({"type": "sideband.error", "message": message}));
                        }
                    }
                    continue;
                }
                if matches!(
                    trimmed.to_ascii_lowercase().as_str(),
                    "q" | "quit" | "stop" | "esc" | "takeover"
                ) {
                    steers.push(SteerEvent::Takeover(InterruptReason::UserEscape), &gate);
                    break;
                }
                steers.push(SteerEvent::Text(trimmed.to_owned()), &gate);
            }
        });
}

async fn resolve_target(driver: &mut Driver, args: &CuaRunArgs) -> Result<(i64, u32)> {
    let pid = if let Some(pid) = args.pid {
        pid
    } else if let Some(wanted) = &args.app {
        let listed = driver
            .call_tool("list_apps", json!({"best_effort": true}))
            .await?;
        let needle = wanted.trim().to_ascii_lowercase();
        let found = listed["structuredContent"]["apps"]
            .as_array()
            .and_then(|apps| {
                apps.iter().find(|app| {
                    app["running"] == true
                        && (app["name"]
                            .as_str()
                            .is_some_and(|n| n.to_ascii_lowercase().contains(&needle))
                            || app["bundle_id"]
                                .as_str()
                                .is_some_and(|b| b.to_ascii_lowercase() == needle))
                })
            })
            .ok_or_else(|| format!("No running app matches {wanted:?}"))?;
        found["pid"]
            .as_i64()
            .ok_or_else(|| format!("Matched app {wanted:?} has no running pid"))?
    } else {
        return Err("nanocode cua run requires --pid PID or --app NAME".into());
    };
    let wins = driver.call_tool("list_windows", json!({"pid": pid})).await?;
    let window_id = wins["structuredContent"]["windows"]
        .as_array()
        .and_then(|items| items.first())
        .and_then(|win| win["window_id"].as_u64())
        .and_then(|id| u32::try_from(id).ok())
        .ok_or_else(|| format!("No visible window found for pid {pid}"))?;
    Ok((pid, window_id))
}

async fn post_response(
    http: &nanocode_http::Client,
    endpoint: &str,
    api_key: Option<&str>,
    body: &Value,
) -> std::result::Result<(u16, Value), String> {
    let mut req = http
        .post(endpoint)
        .header("content-type", "application/json");
    if let Some(key) = api_key
        && !key.is_empty()
    {
        req = req.header("authorization", format!("Bearer {key}"));
    }
    let resp = req
        .json(body)
        .send()
        .await
        .map_err(|error| format!("model request failed: {error}"))?;
    let status = resp.status().as_u16();
    let text = resp
        .text()
        .await
        .map_err(|error| format!("model response read failed: {error}"))?;
    let parsed: Value =
        serde_json::from_str(&text).unwrap_or_else(|_| json!({"error": {"message": text}}));
    Ok((status, parsed))
}

enum DispatchOutcome {
    Continue,
    Done(String),
    Interrupted(InterruptReason),
}

struct DriverReplHost<'a> {
    driver: &'a mut Driver,
    hud_socket: Option<&'a std::path::Path>,
    mode: &'a str,
    ws_connections: u64,
    voice_enabled: bool,
}

impl ReplHost for DriverReplHost<'_> {
    async fn dispatch(&mut self, tool: &str, args: Value) -> Result<Value> {
        let t0 = Instant::now();
        let out = self.driver.call_tool(tool, args).await;
        let ms = t0.elapsed().as_millis() as u64;
        if out.is_ok() {
            emit_hud_socket(
                self.hud_socket,
                self.driver.live_snapshot().as_ref(),
                self.mode,
                self.ws_connections,
                self.voice_enabled,
                ms,
                false,
            );
        }
        out
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_function_call(
    item: &Value,
    pid: i64,
    window_id: u32,
    args: &CuaRunArgs,
    skydive_mode: &str,
    ws_connections: u64,
    initial_handoff_id: &str,
    gate: &Arc<ControlGate>,
    admission: &Arc<HandoffAdmission>,
    voice_pipe: &Arc<VoicePipe>,
    flow: &FrameFlow,
    driver: &mut Driver,
    js_repl: &mut CuaJsRepl,
    voice_ws: &mut Option<WsConn>,
    seq_fallback: &mut u64,
    consecutive_unchanged: &mut u32,
    driver_latencies: &mut Vec<u64>,
    steps_done: &mut u64,
    pending_outputs: &mut Vec<Value>,
) -> Result<DispatchOutcome> {
    if let Some(reason) = gate.interrupted() {
        let _ = driver
            .call_tool("interrupt", json!({"reason": reason.name()}))
            .await;
        return Ok(DispatchOutcome::Interrupted(reason));
    }

    let call_id = item["call_id"].as_str().unwrap_or("call").to_owned();
    let tool = item["name"].as_str().unwrap_or_default();
    let raw_args = item["arguments"].as_str().unwrap_or("{}");
    let mut call_args: Value = serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));

    if tool == "done" {
        let summary = call_args["summary"]
            .as_str()
            .unwrap_or("completed")
            .to_owned();
        emit_hud_socket(
            args.hud_socket.as_deref(),
            driver.live_snapshot().as_ref(),
            skydive_mode,
            ws_connections,
            voice_pipe.enabled(),
            0,
            true,
        );
        return Ok(DispatchOutcome::Done(summary));
    }

    if tool == "js_reset" {
        js_repl.reset();
        *steps_done += 1;
        pending_outputs.push(json!({
            "type": "function_call_output",
            "call_id": call_id,
            "output": "JS REPL context reset."
        }));
        return Ok(DispatchOutcome::Continue);
    }

    if tool == "js" {
        let code = call_args["code"].as_str().unwrap_or_default().to_owned();
        let act_t0 = Instant::now();
        let mut host = DriverReplHost {
            driver,
            hud_socket: args.hud_socket.as_deref(),
            mode: skydive_mode,
            ws_connections,
            voice_enabled: voice_pipe.enabled(),
        };
        let eval_res = js_repl.eval(&code, pid, gate, &mut host).await;
        let act_ms = act_t0.elapsed().as_millis() as u64;
        *steps_done += 1;
        match eval_res {
            Ok(outcome) => {
                for step in &outcome.steps {
                    if step.ok {
                        driver_latencies.push(step.elapsed_ms);
                    }
                }
                if outcome.steps.is_empty() {
                    driver_latencies.push(act_ms);
                }
                let has_frame = outcome.final_frame_result.is_some();
                emit_hud(
                    &HudEvent::ActionDispatched {
                        step: *steps_done,
                        tool: format!("js({})", outcome.steps.len()),
                        fused_observe: has_frame,
                        elapsed_ms: act_ms,
                    },
                    args.json,
                    args.sideband,
                    initial_handoff_id,
                );
                if let Some(frame_res) = &outcome.final_frame_result
                    && let Some((_, changed, lat, src)) =
                        push_frame_from_result(flow, window_id, frame_res, seq_fallback)
                {
                    if changed {
                        *consecutive_unchanged = 0;
                    } else {
                        *consecutive_unchanged += 1;
                    }
                    emit_hud(
                        &HudEvent::FrameCaptured {
                            seq: frame_res["structuredContent"]["frame_seq"]
                                .as_u64()
                                .unwrap_or(0),
                            source: src,
                            changed,
                            latency_ms: lat,
                            dropped_superseded: flow.stats().dropped_superseded,
                        },
                        args.json,
                        args.sideband,
                        initial_handoff_id,
                    );
                }
                emit_hud_socket(
                    args.hud_socket.as_deref(),
                    driver.live_snapshot().as_ref(),
                    skydive_mode,
                    ws_connections,
                    voice_pipe.enabled(),
                    act_ms,
                    false,
                );
                if let Some(sock) = voice_ws.as_mut() {
                    for ev in voice_pipe.backpipe_events(
                        initial_handoff_id,
                        HandoffChannel::Commentary,
                        &format!("step {}: js({}) ({act_ms}ms)", *steps_done, outcome.steps.len()),
                    ) {
                        let _ = sock.send(Message::Text(ev.to_string().into())).await;
                    }
                }
                pending_outputs.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": outcome.output_text
                }));
                return Ok(DispatchOutcome::Continue);
            }
            Err(error) => {
                pending_outputs.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": format!("js REPL error: {error}")
                }));
                return Ok(DispatchOutcome::Continue);
            }
        }
    }

    if let Some(map) = call_args.as_object_mut() {
        map.entry("pid".to_owned()).or_insert_with(|| pid.into());
        if tool != "observe" && tool != "screen_annotate" {
            map.entry("auto_focus".to_owned())
                .or_insert_with(|| true.into());
        }
        if tool != "run_steps" && tool != "screen_annotate" && tool != "observe" {
            map.entry("include_screenshot".to_owned())
                .or_insert_with(|| true.into());
            let wait_ms = settle_wait_ms(tool);
            map.entry("wait_for_change_ms".to_owned())
                .or_insert_with(|| wait_ms.into());
        }
    }

    let act_t0 = Instant::now();
    let call_result = driver.call_tool(tool, call_args).await;
    let act_ms = act_t0.elapsed().as_millis() as u64;
    *steps_done += 1;
    match call_result {
        Ok(res) if res["isError"] == true => {
            let msg = text_of(&res);
            if msg.contains("Focus belongs to") {
                emit_hud(
                    &HudEvent::FocusLost {
                        expected_pid: pid,
                        actual_pid: None,
                    },
                    args.json,
                    args.sideband,
                    initial_handoff_id,
                );
            }
            pending_outputs.push(json!({
                "type": "function_call_output",
                "call_id": call_id,
                "output": msg
            }));
        }
        Ok(res) => {
            driver_latencies.push(act_ms);
            emit_hud_socket(
                args.hud_socket.as_deref(),
                driver.live_snapshot().as_ref(),
                skydive_mode,
                ws_connections,
                voice_pipe.enabled(),
                act_ms,
                false,
            );
            if let Some(sock) = voice_ws.as_mut() {
                for ev in voice_pipe.backpipe_events(
                    initial_handoff_id,
                    HandoffChannel::Commentary,
                    &format!("step {}: {tool} ({act_ms}ms)", *steps_done),
                ) {
                    let _ = sock.send(Message::Text(ev.to_string().into())).await;
                }
            }
            emit_hud(
                &HudEvent::ActionDispatched {
                    step: *steps_done,
                    tool: tool.to_owned(),
                    fused_observe: image_from_result(&res).is_some(),
                    elapsed_ms: act_ms,
                },
                args.json,
                args.sideband,
                initial_handoff_id,
            );
            if let Some((_, changed, lat, src)) =
                push_frame_from_result(flow, window_id, &res, seq_fallback)
            {
                if changed {
                    *consecutive_unchanged = 0;
                } else {
                    *consecutive_unchanged += 1;
                }
                emit_hud(
                    &HudEvent::FrameCaptured {
                        seq: res["structuredContent"]["frame_seq"].as_u64().unwrap_or(0),
                        source: src,
                        changed,
                        latency_ms: lat,
                        dropped_superseded: flow.stats().dropped_superseded,
                    },
                    args.json,
                    args.sideband,
                    initial_handoff_id,
                );
            }
            pending_outputs.push(json!({
                "type": "function_call_output",
                "call_id": call_id,
                "output": text_of(&res)
            }));
        }
        Err(error) => {
            admission.retire("uncertain_driver_transport");
            let message = format!(
                "Driver transport failed during {tool} ({error}); outcome is uncertain, stopping without replay."
            );
            emit_hud(
                &HudEvent::Error {
                    message: message.clone(),
                },
                args.json,
                args.sideband,
                initial_handoff_id,
            );
            return Err(message.into());
        }
    }
    Ok(DispatchOutcome::Continue)
}

pub(super) async fn execute(args: CuaRunArgs) -> Result<()> {
    let mut profile = AstraProfile::turbo();
    if let Some(model) = &args.model {
        profile.model.clone_from(model);
    }
    if let Some(thinking) = &args.thinking {
        profile.thinking.clone_from(thinking);
    }
    if let Some(detail) = &args.detail
        && let Some(parsed) = ImageDetailMode::parse(detail)
    {
        profile.default_image_detail = parsed;
    }

    let auth = resolve_auth(args.api_base.clone(), args.transport.as_deref())?;
    profile.transport = auth.transport.as_str().to_owned();
    let voice_pipe = Arc::new(if args.voice {
        VoicePipe::new(VoiceConfig::realtime(args.consent_audio))
    } else {
        VoicePipe::headless()
    });
    let skydive_mode = if voice_pipe.enabled() {
        "voice_skydive"
    } else {
        "headless_skydive"
    };

    let session_id = format!(
        "cua-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis())
    );
    let tools_schema = driver_tools_schema();

    let prewarm_auth = auth.clone();
    let prewarm_profile = profile.clone();
    let prewarm_tools = tools_schema.clone();
    let prewarm_sid = session_id.clone();
    let prewarm_handle = nanocode_executor::spawn(async move {
        let mut link = ModelLink::connect(&prewarm_auth, &prewarm_sid, None).await?;
        let prewarm_resp = if prewarm_profile.websocket_warmup && prewarm_auth.codex_chatgpt {
            let base_body = build_request_body(
                &prewarm_auth,
                &prewarm_profile,
                &prewarm_tools,
                &prewarm_sid,
                json!([]),
                None,
            );
            link.prewarm(&base_body).await
        } else {
            None
        };
        Ok::<(ModelLink, Option<String>), Box<dyn std::error::Error + Send + Sync>>((
            link,
            prewarm_resp,
        ))
    });

    let mut driver = Driver::connect().await?;
    let (pid, window_id) = resolve_target(&mut driver, &args).await?;
    let gate = Arc::new(ControlGate::new());
    if args.consent_audio {
        gate.set_audio_consent(true);
    }
    let steers = Arc::new(SteerQueue::new());
    let admission = Arc::new(HandoffAdmission::new());
    let initial_handoff_id = "cua-main".to_owned();
    let _ = admission.admit(&initial_handoff_id, &gate);
    let flow = FrameFlow::new();
    let mut js_repl = CuaJsRepl::new();

    if let Some(wav_path) = &args.audio_wav {
        let wav_bytes = std::fs::read(wav_path)?;
        steers.push(
            SteerEvent::AudioWav {
                wav_bytes,
                transcript_fallback: args.audio_transcript.clone(),
                consented: args.consent_audio,
            },
            &gate,
        );
    }

    if !args.no_stdin_steer {
        spawn_stdin_steer(
            Arc::clone(&gate),
            Arc::clone(&steers),
            Arc::clone(&admission),
            args.sideband,
        );
    }

    emit_hud(
        &HudEvent::SessionStarted {
            model: profile.model.clone(),
            transport: profile.transport.clone(),
            pid,
            window_id,
        },
        args.json,
        args.sideband,
        &initial_handoff_id,
    );

    let mut seq_fallback = 0u64;
    let init_t0 = Instant::now();
    let initial = driver
        .call_tool(
            "observe",
            json!({"pid": pid, "include_screenshot": true, "include_ax": true}),
        )
        .await?;
    let init_ms = init_t0.elapsed().as_millis() as u64;
    let Some((_, _, _, init_src)) =
        push_frame_from_result(&flow, window_id, &initial, &mut seq_fallback)
    else {
        return Err("initial screenshot unavailable".into());
    };
    let initial_ax_summary = initial["structuredContent"]["ax_summary"]
        .as_str()
        .or_else(|| initial["structuredContent"]["ax_tree"].as_str())
        .map(|s| s.chars().take(2400).collect::<String>())
        .filter(|s| !s.trim().is_empty());
    emit_hud(
        &HudEvent::FrameCaptured {
            seq: initial["structuredContent"]["frame_seq"].as_u64().unwrap_or(1),
            source: init_src,
            changed: true,
            latency_ms: init_ms,
            dropped_superseded: flow.stats().dropped_superseded,
        },
        args.json,
        args.sideband,
        &initial_handoff_id,
    );

    let init_w = initial["structuredContent"]["width"].as_u64().unwrap_or(0);
    let init_h = initial["structuredContent"]["height"].as_u64().unwrap_or(0);
    let (mut model_link, prewarm_resp_id) = prewarm_handle
        .await
        .map_err(|e| format!("model prewarm task failed: {e}"))??;
    let _sticky_turn_state = model_link.turn_state().map(str::to_owned);

    let mut voice_ws: Option<WsConn> = if let Some(voice_url) = args.voice_url.as_deref() {
        if voice_pipe.enabled() {
            let connector = if voice_url.starts_with("wss://") {
                Connector::Rustls(nanocode_tls::native_client_config().await?)
            } else {
                Connector::Plain
            };
            let (mut sock, _) = connect_async_tls_with_config(voice_url, None, true, connector)
                .await
                .map_err(|error| format!("voice websocket connect failed: {error}"))?;
            if let Some(update) = voice_pipe.session_update_frameless(&[]) {
                let _ = sock.send(Message::Text(update.to_string().into())).await;
            }
            Some(sock)
        } else {
            None
        }
    } else {
        None
    };
    emit_hud_socket(
        args.hud_socket.as_deref(),
        driver.live_snapshot().as_ref(),
        skydive_mode,
        model_link.ws_connections(),
        voice_pipe.enabled(),
        init_ms,
        false,
    );
    let max_steps = args.max_steps.unwrap_or(24).clamp(1, 200);
    let mut previous_response_id: Option<String> = prewarm_resp_id;
    let mut pending_outputs: Vec<Value> = Vec::new();
    let mut consecutive_unchanged = 0u32;
    let mut driver_latencies = Vec::new();
    let mut model_latencies = Vec::new();
    let mut steps_done = 0u64;
    let mut endpoint_supports_audio = profile.supports_native_audio_input;

    for turn in 1..=max_steps {
        if let Some(reason) = gate.interrupted() {
            let _ = driver
                .call_tool("interrupt", json!({"reason": reason.name()}))
                .await;
            emit_hud(
                &HudEvent::Interrupted { reason },
                args.json,
                args.sideband,
                &initial_handoff_id,
            );
            return Ok(());
        }

        let detail = profile.detail_for_step(false, consecutive_unchanged);
        let mut input_items = std::mem::take(&mut pending_outputs);
        let mut user_content = Vec::new();
        if turn == 1 {
            let mut prompt = format!(
                "Task: {}\nTarget pid={pid} window_id={window_id} screenshot={init_w}x{init_h}. Click coordinates (x, y) are in screenshot coordinates (0..{init_w}, 0..{init_h}). Prefer batching multi-step visible operations in one js call (await sky.click(...), await sky.typeText(...), await sky.paste(...), await sky.setValue(...), await sky.annotate(...)) and call done when verified.",
                args.task
            );
            if let Some(ax) = &initial_ax_summary {
                prompt.push_str("\nInitial AX elements:\n");
                prompt.push_str(ax);
            }
            user_content.push(json!({
                "type": "input_text",
                "text": prompt
            }));
        }

        for steer in steers.drain() {
            match steer {
                SteerEvent::Takeover(reason) => {
                    let _ = driver
                        .call_tool("interrupt", json!({"reason": reason.name()}))
                        .await;
                    emit_hud(
                        &HudEvent::Interrupted { reason },
                        args.json,
                        args.sideband,
                        &initial_handoff_id,
                    );
                    return Ok(());
                }
                SteerEvent::Text(text) => {
                    emit_hud(
                        &HudEvent::SteerApplied {
                            kind: "text".into(),
                            summary: text.clone(),
                        },
                        args.json,
                        args.sideband,
                        &initial_handoff_id,
                    );
                    user_content.push(json!({
                        "type": "input_text",
                        "text": format!("Live user steering: {text}")
                    }));
                }
                SteerEvent::AudioWav {
                    wav_bytes,
                    transcript_fallback,
                    consented,
                } => match SteerQueue::resolve_audio(
                    &wav_bytes,
                    transcript_fallback.as_deref(),
                    consented,
                    endpoint_supports_audio,
                    &gate,
                ) {
                    AudioWireOutcome::NativeInputAudio(url) => {
                        emit_hud(
                            &HudEvent::SteerApplied {
                                kind: "input_audio".into(),
                                summary: format!("wav {} bytes", wav_bytes.len()),
                            },
                            args.json,
                            args.sideband,
                            &initial_handoff_id,
                        );
                        user_content.push(json!({"type": "input_audio", "audio_url": url}));
                    }
                    AudioWireOutcome::TranscriptFallback { text, reason } => {
                        emit_hud(
                            &HudEvent::AudioFallback {
                                reason,
                                transcript: text.clone(),
                            },
                            args.json,
                            args.sideband,
                            &initial_handoff_id,
                        );
                        user_content.push(json!({
                            "type": "input_text",
                            "text": format!("Live user voice steering (fallback transcript): {text}")
                        }));
                    }
                    AudioWireOutcome::Refused(message) => {
                        emit_hud(
                            &HudEvent::Error { message },
                            args.json,
                            args.sideband,
                            &initial_handoff_id,
                        );
                    }
                },
            }
        }

        if let Some(latest) = flow.take_latest() {
            let b64 = String::from_utf8_lossy(&latest.jpeg);
            user_content.push(json!({
                "type": "input_image",
                "image_url": format!("data:image/jpeg;base64,{b64}"),
                "detail": detail.as_str()
            }));
        }

        if !user_content.is_empty() {
            input_items.push(json!({"role": "user", "content": user_content}));
        }

        let mut body = build_request_body(
            &auth,
            &profile,
            &tools_schema,
            &session_id,
            Value::Array(input_items),
            previous_response_id.as_deref(),
        );

        if let Some(sock) = &mut voice_ws {
            while let Ok(Some(Ok(Message::Text(raw)))) = nanocode_platform::timeout(
                std::time::Duration::from_millis(2),
                sock.next(),
            )
            .await
            {
                if let Ok(ev) = serde_json::from_str::<Value>(&raw) {
                    match voice_pipe.on_server_event(&ev, &gate, &steers, &admission) {
                        VoiceAction::BargeInInterrupt {
                            reason,
                            cancel_response,
                        } => {
                            driver.interrupt_now(reason);
                            let _ = sock
                                .send(Message::Text(cancel_response.to_string().into()))
                                .await;
                            emit_hud_socket(
                                args.hud_socket.as_deref(),
                                driver.live_snapshot().as_ref(),
                                skydive_mode,
                                model_link.ws_connections(),
                                voice_pipe.enabled(),
                                0,
                                false,
                            );
                            emit_hud(
                                &HudEvent::Interrupted { reason },
                                args.json,
                                args.sideband,
                                &initial_handoff_id,
                            );
                            return Ok(());
                        }
                        VoiceAction::Delegate { prompt, .. } => {
                            if let Some(arr) = body["input"].as_array_mut() {
                                arr.push(json!({
                                    "role": "user",
                                    "content": [{
                                        "type": "input_text",
                                        "text": format!("Live voice delegation: {prompt}"),
                                    }],
                                }));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let has_frame = body.to_string().contains("\"input_image\"");
        let ws_connections = model_link.ws_connections();
        let model_t0 = Instant::now();
        model_link.start_turn(&body, has_frame).await?;

        let mut dispatched_call_ids: Vec<String> = Vec::new();
        let mut saw_call = false;
        let completed_resp = loop {
            match model_link.next_event().await? {
                TurnStreamEvent::FunctionCall(item) => {
                    saw_call = true;
                    let cid = item["call_id"].as_str().unwrap_or_default().to_owned();
                    dispatched_call_ids.push(cid);
                    match execute_function_call(
                        &item,
                        pid,
                        window_id,
                        &args,
                        skydive_mode,
                        ws_connections,
                        &initial_handoff_id,
                        &gate,
                        &admission,
                        &voice_pipe,
                        &flow,
                        &mut driver,
                        &mut js_repl,
                        &mut voice_ws,
                        &mut seq_fallback,
                        &mut consecutive_unchanged,
                        &mut driver_latencies,
                        &mut steps_done,
                        &mut pending_outputs,
                    )
                    .await?
                    {
                        DispatchOutcome::Continue => {}
                        DispatchOutcome::Done(summary) => {
                            model_latencies.push(model_t0.elapsed().as_millis() as u64);
                            emit_hud(
                                &HudEvent::Completed {
                                    steps: steps_done,
                                    driver_latency: summarize_latencies(&driver_latencies),
                                    model_latency: summarize_latencies(&model_latencies),
                                    summary,
                                },
                                args.json,
                                args.sideband,
                                &initial_handoff_id,
                            );
                            return Ok(());
                        }
                        DispatchOutcome::Interrupted(reason) => {
                            emit_hud(
                                &HudEvent::Interrupted { reason },
                                args.json,
                                args.sideband,
                                &initial_handoff_id,
                            );
                            return Ok(());
                        }
                    }
                }
                TurnStreamEvent::Completed(resp) => break resp,
                TurnStreamEvent::Failed(status, resp) => {
                    if status >= 400
                        && endpoint_supports_audio
                        && body.to_string().contains("\"input_audio\"")
                        && let Some(transcript) = args.audio_transcript.as_deref()
                    {
                        endpoint_supports_audio = false;
                        emit_hud(
                            &HudEvent::AudioFallback {
                                reason: format!("http_{status}_rejected_input_audio"),
                                transcript: transcript.to_owned(),
                            },
                            args.json,
                            args.sideband,
                            &initial_handoff_id,
                        );
                        if let Some(arr) = body["input"].as_array_mut() {
                            for item in arr.iter_mut() {
                                if let Some(parts) = item["content"].as_array_mut() {
                                    for part in parts.iter_mut() {
                                        if part["type"] == "input_audio" {
                                            *part = json!({
                                                "type": "input_text",
                                                "text": format!("Live user voice steering (fallback transcript): {transcript}")
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        model_link.start_turn(&body, has_frame).await?;
                        continue;
                    }
                    let message = format!("model HTTP {status}: {resp}");
                    emit_hud(
                        &HudEvent::Error {
                            message: message.clone(),
                        },
                        args.json,
                        args.sideband,
                        &initial_handoff_id,
                    );
                    return Err(message.into());
                }
            }
        };

        let model_ms = model_t0.elapsed().as_millis() as u64;
        model_latencies.push(model_ms);

        let resp_id = completed_resp["id"].as_str().unwrap_or("resp").to_owned();
        let incremental = previous_response_id.is_some();
        previous_response_id = Some(resp_id.clone());
        emit_hud(
            &HudEvent::ModelTurn {
                turn,
                response_id: resp_id,
                incremental,
                detail,
                latency_ms: model_ms,
            },
            args.json,
            args.sideband,
            &initial_handoff_id,
        );

        let output_items = completed_resp["output"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        for item in output_items {
            if item["type"] != "function_call" {
                continue;
            }
            let cid = item["call_id"].as_str().unwrap_or_default();
            if dispatched_call_ids.iter().any(|seen| seen == cid) {
                continue;
            }
            saw_call = true;
            match execute_function_call(
                &item,
                pid,
                window_id,
                &args,
                skydive_mode,
                ws_connections,
                &initial_handoff_id,
                &gate,
                &admission,
                &voice_pipe,
                &flow,
                &mut driver,
                &mut js_repl,
                &mut voice_ws,
                &mut seq_fallback,
                &mut consecutive_unchanged,
                &mut driver_latencies,
                &mut steps_done,
                &mut pending_outputs,
            )
            .await?
            {
                DispatchOutcome::Continue => {}
                DispatchOutcome::Done(summary) => {
                    emit_hud(
                        &HudEvent::Completed {
                            steps: steps_done,
                            driver_latency: summarize_latencies(&driver_latencies),
                            model_latency: summarize_latencies(&model_latencies),
                            summary,
                        },
                        args.json,
                        args.sideband,
                        &initial_handoff_id,
                    );
                    return Ok(());
                }
                DispatchOutcome::Interrupted(reason) => {
                    emit_hud(
                        &HudEvent::Interrupted { reason },
                        args.json,
                        args.sideband,
                        &initial_handoff_id,
                    );
                    return Ok(());
                }
            }
        }

        if !saw_call {
            let text = completed_resp["output_text"]
                .as_str()
                .unwrap_or("model finished without tool calls")
                .to_owned();
            emit_hud(
                &HudEvent::Completed {
                    steps: steps_done,
                    driver_latency: summarize_latencies(&driver_latencies),
                    model_latency: summarize_latencies(&model_latencies),
                    summary: text,
                },
                args.json,
                args.sideband,
                &initial_handoff_id,
            );
            return Ok(());
        }
    }

    emit_hud(
        &HudEvent::Completed {
            steps: steps_done,
            driver_latency: summarize_latencies(&driver_latencies),
            model_latency: summarize_latencies(&model_latencies),
            summary: format!("reached max_steps={max_steps}"),
        },
        args.json,
        args.sideband,
        &initial_handoff_id,
    );
    Ok(())
}
