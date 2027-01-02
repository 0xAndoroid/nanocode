mod refused_pdf;

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use nanocode::{
    Agent, AgentEvents, Claude, ClaudeClient, ForkRequest, Nanocode, PromptRequest, SteerPriority,
    Thinking,
    antigravity::{AntigravityHarness, Auth, Endpoint, GoogleBuilder, Profile, Route},
    backend::{Prompt, SpawnOptions},
    claude::{
        ContentBlock, ContentDelta, MessageAccumulator, MessageChange, MessageResponse, Role,
        StopReason, StreamEvent as ClaudeStreamEvent, Usage as ClaudeUsage, UsageDelta,
        check_missing_blob_for_sim, sim as claude_sim,
        tools::{
            BashExecutor, BashRequest, BashResult, ClaudeBash, SessionEnvironment,
            bash::MAX_BACKGROUND_TIMEOUT_MS,
        },
        transport::{
            HttpError as ClaudeHttpError, HttpFuture as ClaudeHttpFuture,
            HttpRequest as ClaudeHttpRequest, HttpResponse as ClaudeHttpResponse,
            HttpTransport as ClaudeHttpTransport,
        },
    },
    oai::{CustomModel, ImageDetail, PromptInput, UserInput},
};
use nanocode_agent::{GateHolds, GateWakes};
use nanocode_agent_core::events::AgentEventKind;
use nanocode_agent_core::{ClaudeModel, ModelSelection};
use nanocode_backend_antigravity::{AntigravityExtract, InlineData, Part, sim};
use nanocode_backend_codex::client::{Model as CodexModel, transport::translate_for_sim};
use nanocode_durability::StoreError;
use nanocode_gatelog::{Codec, GateStore, MemoryGates, Session, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFactLog, Policy, SharedGates, Window};
use nanocode_http::layer::{BoxFuture, Error as HttpError, Request, Response, Sender};
use nanocode_http::types::StatusCode;
use nanocode_sync::{Atom, Signal, StreamExt as _};
use nanocode_tool_host::{
    ToolContext, ToolDefinition, ToolInput, ToolOutput,
    contract::{Tool, ToolOutputBody, ToolOutputContent, ToolResult},
};
use serde_json::{Value, json};

use nanocode_sys::base64::STANDARD;

use crate::{
    antigravitydurable::{Gemini, agy_tools},
    audit_parity::images::png,
    executor::{Clock, Ended},
    rng::fnv,
    sqlstore::SimSql,
    steercarry::{epoch, event_stream},
    wire_parity::{WireParityMutation, WireParityStats},
};

struct ScriptedSender {
    bodies: Atom<Vec<Value>>,
    chunks: Atom<VecDeque<Value>>,
}

impl ScriptedSender {
    fn new(chunks: Vec<Value>) -> Arc<Self> {
        Arc::new(Self {
            bodies: Atom::new(Vec::new()),
            chunks: Atom::new(chunks.into()),
        })
    }
}

impl Sender for ScriptedSender {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, HttpError>> {
        Box::pin(async move {
            let bytes = request.body.collect().await?;
            let value = serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null);
            self.bodies.update(|bodies| bodies.push(value.clone()));
            let next = self
                .chunks
                .update(VecDeque::pop_front)
                .unwrap_or_else(|| stop_chunk("fallback"));
            Ok(sse_response(next))
        })
    }
}

fn sse_response(chunk: Value) -> Response {
    let body = format!("data: {chunk}\n\n");
    Response::new(
        StatusCode::OK,
        event_stream(),
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(body.into_bytes()) },
        )),
    )
}

fn stop_chunk(text: &str) -> Value {
    json!({
        "candidates": [{
            "content": {"role": "model", "parts": [{"text": text}]},
            "finishReason": "STOP"
        }],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
        "modelVersion": "gemini-4-neon"
    })
}

fn finish_chunk(parts: Vec<Value>, finish_reason: Option<&str>) -> Value {
    let mut candidate = json!({"content": {"role": "model", "parts": parts}});
    if let Some(reason) = finish_reason {
        candidate["finishReason"] = json!(reason);
    }
    json!({
        "candidates": [candidate],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
        "modelVersion": "gemini-4-neon"
    })
}

fn agy_harness(sender: Arc<dyn Sender>) -> AntigravityHarness {
    agy_route(sender, Route::GeminiApi)
}

fn agy_route(sender: Arc<dyn Sender>, route: Route) -> AntigravityHarness {
    AntigravityHarness::new()
        .direct_tools_for(|_| true)
        .endpoint(Endpoint {
            base_url: "http://silent.sim".to_owned(),
            auth: Auth::ApiKey("sim".to_owned()),
            user_agent: "sim".to_owned(),
            route,
            notice: None,
        })
        .sender(sender)
        .app_data(std::env::temp_dir().join("nanocode-sim-silent"))
}

struct MultimodalTool;

impl Tool for MultimodalTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::function(
            "inspect_media",
            "Return multimodal output",
            json!({"type": "object", "properties": {}}),
        )
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        _input: ToolInput,
        _context: ToolContext<'life1>,
    ) -> Pin<Box<dyn Future<Output = ToolResult> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let mut output = ToolOutput::text("");
            output.output = ToolOutputBody::Content(vec![
                ToolOutputContent::InputText {
                    text: "tool caption".to_owned(),
                },
                ToolOutputContent::InputImage {
                    image_url: format!("DATA:IMAGE/PNG;BASE64,{}", STANDARD.encode(png(1600))),
                    detail: ImageDetail::Auto,
                },
                ToolOutputContent::InputImageFile {
                    file_id: "file_123".to_owned(),
                    detail: ImageDetail::Auto,
                },
                ToolOutputContent::InputAudio {
                    audio_url: "data:audio/wav;base64,UklGRg==".to_owned(),
                    format: None,
                },
                ToolOutputContent::EncryptedContent {
                    encrypted_content: "enc".to_owned(),
                },
            ]);
            Ok(output)
        })
    }
}

fn build_agy_runtime(
    kv: &SimSql,
    sender: Arc<dyn Sender>,
    with_tool: bool,
) -> Result<Nanocode, String> {
    agy_runtime(kv, agy_harness(sender), with_tool)
}

fn agy_runtime(
    kv: &SimSql,
    harness: AntigravityHarness,
    with_tool: bool,
) -> Result<Nanocode, String> {
    let mut tools_builder = agy_tools().into_builder();
    if with_tool {
        tools_builder = tools_builder.tool(MultimodalTool);
    }
    let tools = tools_builder
        .build()
        .map_err(|error| format!("tools build: {error}"))?;
    let store =
        nanocode::session_store(kv.store()).map_err(|error| format!("session store: {error}"))?;
    Nanocode::builder(crate::context())
        .tools(tools)
        .durability(store)
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .google(harness.model("gemini-4-neon"))
        .for_backend::<Gemini>()
        .model("gemini-4-neon")
        .build()
        .map_err(|error| format!("runtime build: {error}"))
}

async fn check_antigravity_resume_session_id(kv: SimSql) -> Result<(), String> {
    let sender = ScriptedSender::new(vec![stop_chunk("turn one"), stop_chunk("turn two")]);
    let runtime = build_agy_runtime(&kv, Arc::clone(&sender) as Arc<dyn Sender>, false)?;
    let (agent, events) = runtime
        .spawn()
        .build()
        .await
        .map_err(|error| format!("spawn: {error}"))?;
    drop(events);
    let original_id = agent.session_id().to_owned();
    agent
        .prompt(PromptRequest::new("hello"))
        .await
        .map_err(|error| format!("prompt 1: {error}"))?
        .result()
        .await
        .map_err(|error| format!("turn 1: {error}"))?;
    let checkpoint = agent
        .checkpoint()
        .await
        .map_err(|error| format!("checkpoint: {error}"))?;
    let (resumed, events2) = runtime
        .resume(checkpoint)
        .await
        .map_err(|error| format!("resume: {error}"))?;
    drop(events2);
    if resumed.session_id() != original_id {
        return Err(format!(
            "NC-C3-01: resume minted session {} instead of {original_id}",
            resumed.session_id()
        ));
    }
    resumed
        .prompt(PromptRequest::new("again"))
        .await
        .map_err(|error| format!("prompt 2: {error}"))?
        .result()
        .await
        .map_err(|error| format!("turn 2: {error}"))?;
    let bodies = sender.bodies.get();
    if bodies.len() != 2 || bodies[0]["systemInstruction"] != bodies[1]["systemInstruction"] {
        return Err("NC-C3-01: systemInstruction drifted across resume".to_owned());
    }
    Ok(())
}

struct CutStreams(Arc<ScriptedSender>);

impl Sender for CutStreams {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, HttpError>> {
        Box::pin(async move {
            let mut response = self.0.send(request).await?;
            if self.0.bodies.get().len() >= 2 {
                response.body = Box::pin(response.body.chain(nanocode_sync::stream::once(async {
                    Err(HttpError::new("connection reset"))
                })));
            }
            Ok(response)
        })
    }
}

async fn check_antigravity_eof_and_blocks(kv: SimSql) -> Result<(), String> {
    let partial = finish_chunk(
        vec![
            json!({"text": "partial before drop"}),
            json!({"functionCall": {"name": "inspect_media", "args": {}}}),
        ],
        None,
    );
    let sender = ScriptedSender::new(vec![partial.clone(), partial, stop_chunk("complete")]);
    let eof_rt = build_agy_runtime(&kv, Arc::new(CutStreams(Arc::clone(&sender))), true)?;
    let (agent, mut events) = eof_rt
        .spawn()
        .build()
        .await
        .map_err(|error| format!("eof spawn: {error}"))?;
    let outcome = agent
        .prompt(PromptRequest::new("eof test"))
        .await
        .map_err(|error| format!("eof admit: {error}"))?
        .result()
        .await
        .map_err(|error| format!("NC-S2: cut stream retry failed: {error}"))?;
    let bodies = sender.bodies.get();
    if !matches!(bodies.as_slice(), [first, second, third] if first == second && second == third) {
        return Err(
            "NC-S2: retry only EOF and reset before finishReason, with the same request".to_owned(),
        );
    }
    if outcome.final_message != "complete" {
        return Err("NC-S2: accepted text from a cut stream".to_owned());
    }
    while let Some(event) = events.try_recv() {
        if matches!(
            event.kind,
            AgentEventKind::ToolCall | AgentEventKind::ToolResult
        ) {
            return Err("NC-S2: executed a call from a cut stream".to_owned());
        }
    }

    let blocked_sender = ScriptedSender::new(vec![json!({
        "promptFeedback": {"blockReason": "SAFETY", "blockReasonMessage": "blocked"},
        "candidates": []
    })]);
    let blocked_rt = build_agy_runtime(&kv, Arc::clone(&blocked_sender) as Arc<dyn Sender>, false)?;
    let (blocked_agent, _events) = blocked_rt
        .spawn()
        .build()
        .await
        .map_err(|error| format!("blocked spawn: {error}"))?;
    let blocked_outcome = blocked_agent
        .prompt(PromptRequest::new("blocked test"))
        .await
        .map_err(|error| format!("blocked admit: {error}"))?
        .result()
        .await;
    if blocked_outcome.is_ok() || blocked_sender.bodies.get().len() != 1 {
        return Err("NC-S1: promptFeedback blockReason must fail immediately".to_owned());
    }
    Ok(())
}

async fn check_antigravity_finish_reasons(kv: SimSql) -> Result<(), String> {
    for reason in [
        "SAFETY",
        "RECITATION",
        "PROHIBITED_CONTENT",
        "BLOCKLIST",
        "SPII",
        "UNEXPECTED_TOOL_CALL",
    ] {
        let sender = ScriptedSender::new(vec![
            stop_chunk("stale earlier text"),
            finish_chunk(vec![json!({"text": "cut"})], Some(reason)),
        ]);
        let rt = build_agy_runtime(&kv, sender as Arc<dyn Sender>, false)?;
        let (agent, _events) = rt
            .spawn()
            .build()
            .await
            .map_err(|error| format!("spawn {reason}: {error}"))?;
        agent
            .prompt(PromptRequest::new("turn 1"))
            .await
            .map_err(|error| format!("admit 1 {reason}: {error}"))?
            .result()
            .await
            .map_err(|error| format!("turn 1 {reason}: {error}"))?;
        let second = agent
            .prompt(PromptRequest::new("turn 2"))
            .await
            .map_err(|error| format!("admit 2 {reason}: {error}"))?
            .result()
            .await;
        if second.is_ok() {
            return Err(format!(
                "NC-S1: finishReason={reason} without tool calls silently succeeded"
            ));
        }
    }

    let sender = ScriptedSender::new(vec![
        finish_chunk(
            vec![json!({"functionCall": {"name": "inspect_media", "args": {}}})],
            Some("MAX_TOKENS"),
        ),
        stop_chunk("done after tool"),
    ]);
    let rt = build_agy_runtime(&kv, sender as Arc<dyn Sender>, true)?;
    let (agent, _events) = rt
        .spawn()
        .build()
        .await
        .map_err(|error| format!("max_tokens tool spawn: {error}"))?;
    let outcome = agent
        .prompt(PromptRequest::new("use tool"))
        .await
        .map_err(|error| format!("max_tokens tool admit: {error}"))?
        .result()
        .await
        .map_err(|error| format!("NC-S1: MAX_TOKENS with tool call failed: {error}"))?;
    if outcome.final_message != "done after tool" {
        return Err(format!(
            "NC-S1: unexpected output {:?}",
            outcome.final_message
        ));
    }
    Ok(())
}

async fn check_antigravity_finish_recovery(kv: SimSql) -> Result<(), String> {
    let mut failures = Vec::new();
    for reason in ["MAX_TOKENS", "MALFORMED_FUNCTION_CALL"] {
        let partial = match reason {
            "MAX_TOKENS" => vec![json!({"text": "cut "})],
            _ => vec![json!({"functionCall": {"name": "inspect_media", "args": {}}})],
        };
        let sender = ScriptedSender::new(vec![
            finish_chunk(partial, Some(reason)),
            stop_chunk("finished"),
        ]);
        let runtime = build_agy_runtime(&kv, sender.clone() as Arc<dyn Sender>, true)?;
        let (agent, mut events) = runtime.spawn().build().await.map_err(|e| e.to_string())?;
        let result = agent
            .prompt(PromptRequest::new("answer"))
            .await
            .map_err(|e| e.to_string())?
            .result()
            .await;
        let result = match result {
            Ok(result) => result,
            Err(error) => {
                failures.push(format!("{reason}: {error}"));
                continue;
            }
        };
        if !result
            .usage()
            .is_some_and(|usage| usage.input_tokens() == 2 && usage.output_tokens() == 2)
        {
            return Err(format!("{reason}: usage did not include both attempts"));
        }
        check_recovery_events(&mut events, &[(1, Some(1))], 2)
            .map_err(|error| format!("{reason}: {error}"))?;
        let bodies = sender.bodies.get();
        let [before, after] = bodies.as_slice() else {
            return Err(format!("{reason}: expected two model requests"));
        };
        let expected = match reason {
            "MAX_TOKENS" => {
                let contents = after["contents"].as_array().ok_or("missing contents")?;
                let [.., model, user] = contents.as_slice() else {
                    return Err("missing continuation turns".to_owned());
                };
                if model["role"] != "model"
                    || model["parts"][0]["text"] != "cut "
                    || user["role"] != "user"
                    || !user["parts"][0]["text"].as_str().is_some_and(|text| {
                        text.contains("Continue directly from where it stopped.")
                    })
                {
                    return Err(format!("{reason}: continuation lost partial output"));
                }
                "cut finished"
            }
            _ => {
                if after["contents"] != before["contents"] {
                    return Err(format!("{reason}: retry carried rejected content"));
                }
                "finished"
            }
        };
        if result.final_message != expected {
            return Err(format!(
                "{reason}: unexpected output {:?}",
                result.final_message
            ));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

fn check_recovery_events(
    events: &mut AgentEvents,
    completed: &[(u64, Option<u64>)],
    total: u64,
) -> Result<(), String> {
    let input = |usage: &Value| usage["input_tokens"].as_u64();
    let mut calls = Vec::new();
    let mut ended = None;
    while let Some(event) = events.try_recv() {
        let payload: Value =
            serde_json::from_str(event.payload.get()).map_err(|error| error.to_string())?;
        match event.kind {
            AgentEventKind::ModelCallCompleted => calls.push((
                input(&payload["usage"]).unwrap_or_default(),
                input(&payload["recovery_usage"]),
            )),
            AgentEventKind::RunCompleted | AgentEventKind::RunFailed => {
                ended = input(&payload["usage"]);
            }
            _ => {}
        }
    }
    if calls != completed || ended != Some(total) {
        return Err(format!(
            "expected completed calls {completed:?} and {total} input tokens for the run, \
             got {calls:?} and {ended:?}"
        ));
    }
    Ok(())
}

struct HeldContinuation {
    replies: Arc<ScriptedSender>,
    held: Signal,
}

impl Sender for HeldContinuation {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, HttpError>> {
        Box::pin(async move {
            let response = self.replies.send(request).await;
            if self.replies.bodies.get().len() == 2 {
                self.held.fire();
                std::future::pending::<()>().await;
            }
            response
        })
    }
}

async fn check_antigravity_stopped_recovery(kv: SimSql, cancel: bool) -> Result<(), String> {
    let replies = ScriptedSender::new(vec![
        finish_chunk(vec![json!({"text": "cut "})], Some("MAX_TOKENS")),
        stop_chunk("preempted"),
        stop_chunk("steered"),
    ]);
    let sender = Arc::new(HeldContinuation {
        replies,
        held: Signal::new(),
    });
    let runtime = build_agy_runtime(&kv, sender.clone() as Arc<dyn Sender>, false)?;
    let (agent, mut events) = runtime.spawn().build().await.map_err(|e| e.to_string())?;
    let turn = agent
        .prompt(PromptRequest::new("answer"))
        .await
        .map_err(|e| e.to_string())?;
    sender.held.wait().await;
    if cancel {
        turn.cancel().await.map_err(|e| e.to_string())?;
        if turn.result().await.is_ok() {
            return Err("a cancelled continuation completed".to_owned());
        }
        return check_recovery_events(&mut events, &[], 1);
    }
    turn.control()
        .steer_with_priority("now".to_owned(), Prompt::new("change"), SteerPriority::Now)
        .await
        .map_err(|e| e.to_string())?;
    let result = turn.result().await.map_err(|e| e.to_string())?;
    let usage = result.usage().map(nanocode::TurnUsage::input_tokens);
    if result.final_message != "steered" || usage != Some(2) {
        return Err(format!(
            "preempted recovery: {:?} with {usage:?} input tokens, expected both completed replies",
            result.final_message
        ));
    }
    check_recovery_events(&mut events, &[(1, None)], 2)
}

async fn check_antigravity_output_limit_retry(kv: SimSql) -> Result<(), String> {
    let cut = finish_chunk(
        vec![json!({"text": "unfinished reasoning", "thought": true})],
        Some("MAX_TOKENS"),
    );
    for exhaust in [true, false] {
        let chunks = if exhaust {
            vec![cut.clone(); 6]
        } else {
            vec![cut.clone(), cut.clone(), stop_chunk("finished")]
        };
        let sender = ScriptedSender::new(chunks);
        let harness = agy_harness(sender.clone() as Arc<dyn Sender>).retry(
            nanocode::antigravity::RetryPolicy {
                max_retries: if exhaust { 5 } else { 0 },
                ..nanocode::antigravity::RetryPolicy::NONE
            },
        );
        let runtime = agy_runtime(&kv, harness, false)?;
        let (agent, _events) = runtime.spawn().build().await.map_err(|e| e.to_string())?;
        let result = agent
            .prompt(PromptRequest::new("answer"))
            .await
            .map_err(|e| e.to_string())?
            .result()
            .await;
        let bodies = sender.bodies.get();
        check_antigravity_output_limit_requests(&bodies)?;
        if exhaust {
            if bodies.len() != 4
                || !result.is_err_and(|error| error.to_string().contains("MAX_TOKENS"))
            {
                return Err("thinking-only replies did not stop after three retries".to_owned());
            }
        } else {
            let result = result.map_err(|error| error.to_string())?;
            if bodies.len() != 3
                || result.final_message != "finished"
                || !result
                    .usage()
                    .is_some_and(|usage| usage.input_tokens() == 3 && usage.output_tokens() == 3)
            {
                return Err("thinking-only retry lost output or usage".to_owned());
            }
        }
    }
    Ok(())
}

fn check_antigravity_output_limit_requests(bodies: &[Value]) -> Result<(), String> {
    let [first, retries @ ..] = bodies else {
        return Err("missing initial model request".to_owned());
    };
    let initial = first["contents"].as_array().ok_or("missing contents")?;
    for (remaining, body) in (1..=3).rev().zip(retries) {
        let contents = body["contents"].as_array().ok_or("missing contents")?;
        let [prefix @ .., nudge] = contents.as_slice() else {
            return Err("missing output limit nudge".to_owned());
        };
        let text = nudge["parts"][0]["text"].as_str().unwrap_or_default();
        if prefix != initial
            || nudge["role"] != "user"
            || !text.contains("Please keep your reasoning and response shorter")
            || !text.contains(&format!("Retries remaining: {remaining}"))
        {
            return Err("thinking-only retry did not send one shorter-reasoning nudge".to_owned());
        }
    }
    Ok(())
}

async fn check_antigravity_finish_exhaustion(kv: SimSql) -> Result<(), String> {
    for reason in ["MAX_TOKENS", "MALFORMED_FUNCTION_CALL"] {
        let reply = finish_chunk(vec![json!({"text": "cut "})], Some(reason));
        let sender = ScriptedSender::new(vec![reply.clone(), reply]);
        let retry = nanocode::antigravity::RetryPolicy {
            max_retries: 1,
            ..nanocode::antigravity::RetryPolicy::NONE
        };
        let harness = agy_harness(sender.clone() as Arc<dyn Sender>).retry(retry);
        let runtime = agy_runtime(&kv, harness, false)?;
        let (agent, mut events) = runtime.spawn().build().await.map_err(|e| e.to_string())?;
        let result = agent
            .prompt(PromptRequest::new("answer"))
            .await
            .map_err(|e| e.to_string())?
            .result()
            .await;
        if result.is_ok() || sender.bodies.get().len() != 2 {
            return Err(format!(
                "{reason}: did not stop at the configured retry limit"
            ));
        }
        check_recovery_events(&mut events, &[(1, Some(1))], 2)
            .map_err(|error| format!("{reason}: {error}"))?;
    }
    Ok(())
}

fn check_antigravity_wire_parity() -> Result<(), String> {
    let sample = Part::inline_data("image/png", "iVBORw0KGgo=");
    let mut written = Vec::new();
    sample
        .write_json(&mut written)
        .map_err(|error| error.to_string())?;
    if String::from_utf8(written).map_err(|error| error.to_string())? != sample.to_json().encode() {
        return Err(
            "NC-M1: Part::write_json diverged from Part::to_json for inlineData".to_owned(),
        );
    }
    let resp_part = Part::response_with_parts("view", "output", "ok", vec![sample]);
    let mut written_resp = Vec::new();
    resp_part
        .write_json(&mut written_resp)
        .map_err(|error| error.to_string())?;
    if String::from_utf8(written_resp).map_err(|error| error.to_string())?
        != resp_part.to_json().encode()
    {
        return Err(
            "NC-M1: Part::write_json diverged from Part::to_json for functionResponse.parts"
                .to_owned(),
        );
    }
    if InlineData::from_data_url("DATA:IMAGE/PNG;BASE64,AAAA").is_none() {
        return Err("NC-M1: case-insensitive data URL failed".to_owned());
    }
    Ok(())
}

async fn check_antigravity_multimodal(kv: SimSql) -> Result<(), String> {
    check_antigravity_wire_parity()?;
    let sender = ScriptedSender::new(vec![
        finish_chunk(
            vec![json!({"functionCall": {"name": "inspect_media", "args": {}}})],
            Some("STOP"),
        ),
        stop_chunk("saw media"),
    ]);
    let rt = build_agy_runtime(&kv, Arc::clone(&sender) as Arc<dyn Sender>, true)?;
    let (agent, _events) = rt
        .spawn()
        .build()
        .await
        .map_err(|error| format!("mm spawn: {error}"))?;
    let input = PromptInput::Content(vec![
        UserInput::Text {
            text: "inspect this".to_owned(),
        },
        UserInput::Image {
            image_url: format!("DATA:IMAGE/PNG;BASE64,{}", STANDARD.encode(png(1600))),
            detail: None,
        },
        UserInput::ImageFile {
            file_id: "file_99".to_owned(),
            detail: None,
        },
        UserInput::Audio {
            audio_url: "https://example.invalid/a.wav".to_owned(),
        },
    ]);
    let mut prompt = Prompt::new("");
    prompt.instruction = input;
    agent
        .prompt(PromptRequest::new(prompt))
        .await
        .map_err(|error| format!("mm admit: {error}"))?
        .result()
        .await
        .map_err(|error| format!("mm turn: {error}"))?;

    let bodies = sender.bodies.get();
    if bodies.len() != 2 {
        return Err(format!("NC-M1: expected 2 requests, got {}", bodies.len()));
    }
    let user_parts = bodies[0]["contents"][0]["parts"]
        .as_array()
        .ok_or("NC-M1: missing user parts")?;
    let user_text = user_parts[0]["text"].as_str().unwrap_or_default();
    if !user_text.contains("inspect this")
        || !user_text.contains("image file references")
        || !user_text.contains("audio")
    {
        return Err(format!(
            "NC-M1: missing user text or omission notices: {user_text}"
        ));
    }
    if user_parts
        .get(1)
        .and_then(|part| part.get("inlineData"))
        .and_then(|data| data.get("mimeType"))
        .and_then(Value::as_str)
        != Some("image/png")
    {
        return Err(format!(
            "NC-M1: missing inlineData in user prompt: {user_parts:?}"
        ));
    }
    let resp_parts = bodies[1]["contents"][2]["parts"]
        .as_array()
        .ok_or("NC-M1: missing functionResponse parts")?;
    let fr = &resp_parts[0]["functionResponse"];
    let fr_text = fr["response"]["output"].as_str().unwrap_or_default();
    if !fr_text.contains("tool caption")
        || !fr_text.contains("image file references")
        || !fr_text.contains("audio")
        || !fr_text.contains("encrypted")
    {
        return Err(format!("NC-M1: missing tool omission notices: {fr_text}"));
    }
    if fr["parts"][0]["inlineData"]["mimeType"].as_str() != Some("image/png") {
        return Err(format!(
            "NC-M1: missing tool inlineData in functionResponse: {fr}"
        ));
    }
    Ok(())
}

async fn check_antigravity_blob_images(kv: SimSql) -> Result<(), String> {
    use nanocode_durability::{BlobUrl, MemoryBlobStore};
    use nanocode_gates::GateFacts;
    use nanocode_tool_host::image::ImageHistory;

    let blobs = Arc::new(MemoryBlobStore::new());
    let prompt_data_url = "data:image/png;base64,iVBORw0KGgo=";
    let prompt_blob = BlobUrl::store_data_url(blobs.as_ref(), prompt_data_url)
        .await
        .map_err(|error| format!("store prompt blob: {error}"))?
        .ok_or("store prompt blob returned None")?
        .to_string();
    let source = STANDARD.encode(png(1600));
    let inline_prompt_b64 = STANDARD.encode(png(1568));

    // 1. Durable store + BlobStore: offloads inline data URLs and hydrates both
    // pre-stored blob URLs and offloaded tool images across cold resume.
    let sender = ScriptedSender::new(vec![
        finish_chunk(
            vec![json!({"functionCall": {"name": "inspect_media", "args": {}}})],
            Some("STOP"),
        ),
        stop_chunk("saw blobs"),
        stop_chunk("resumed with blobs"),
    ]);
    let tools = agy_tools()
        .into_builder()
        .tool(MultimodalTool)
        .build()
        .map_err(|error| format!("blob tools build: {error}"))?;
    let store = nanocode::session_store(kv.store())
        .map_err(|error| format!("blob session store: {error}"))?;
    let runtime = Nanocode::builder(crate::context())
        .tools(tools)
        .durability(store)
        .images(ImageHistory::default().with_blob_store(Arc::clone(&blobs) as _))
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .google(agy_harness(Arc::clone(&sender) as Arc<dyn Sender>).model("gemini-4-neon"))
        .for_backend::<Gemini>()
        .model("gemini-4-neon")
        .build()
        .map_err(|error| format!("blob runtime build: {error}"))?;

    let (agent, _events) = runtime
        .spawn()
        .build()
        .await
        .map_err(|error| format!("blob spawn: {error}"))?;
    let mut prompt = Prompt::new("");
    prompt.instruction = PromptInput::Content(vec![
        UserInput::Text {
            text: "inspect blob".to_owned(),
        },
        UserInput::Image {
            image_url: prompt_blob.clone(),
            detail: None,
        },
        UserInput::Image {
            image_url: format!("DATA:IMAGE/PNG;BASE64,{source}"),
            detail: None,
        },
    ]);
    agent
        .prompt(PromptRequest::new(prompt))
        .await
        .map_err(|error| format!("blob admit: {error}"))?
        .result()
        .await
        .map_err(|error| format!("blob turn: {error}"))?;

    if blobs.len() < 2 {
        return Err(format!(
            "NC-M2: expected inline prompt image to be offloaded to blob store, blobs={}",
            blobs.len()
        ));
    }
    let checkpoint = agent
        .checkpoint()
        .await
        .map_err(|error| format!("blob checkpoint: {error}"))?;
    let checkpoint_json = serde_json::to_string(&checkpoint)
        .map_err(|error| format!("serialize checkpoint: {error}"))?;
    if !checkpoint_json.contains("nanocode-blob:") {
        return Err("NC-M2: checkpoint did not persist nanocode-blob reference".to_owned());
    }
    if checkpoint_json.contains("iVBORw0KGgo=") || checkpoint_json.contains(&inline_prompt_b64) {
        return Err(
            "NC-M2: checkpoint inlined base64 image data instead of offloading to blob store"
                .to_owned(),
        );
    }

    let (resumed, _resumed_events) = runtime
        .resume(checkpoint)
        .await
        .map_err(|error| format!("blob resume: {error}"))?;
    resumed
        .prompt(PromptRequest::new("follow up"))
        .await
        .map_err(|error| format!("blob follow up admit: {error}"))?
        .result()
        .await
        .map_err(|error| format!("blob follow up turn: {error}"))?;

    let bodies = sender.bodies.get();
    if bodies.len() != 3 {
        return Err(format!("NC-M2: expected 3 requests, got {}", bodies.len()));
    }
    for (idx, body) in bodies.iter().enumerate() {
        let first_inline = &body["contents"][0]["parts"][1]["inlineData"];
        let second_inline = &body["contents"][0]["parts"][2]["inlineData"];
        if first_inline["mimeType"].as_str() != Some("image/png")
            || first_inline["data"].as_str() != Some("iVBORw0KGgo=")
            || second_inline["mimeType"].as_str() != Some("image/png")
            || second_inline["data"].as_str() != Some(inline_prompt_b64.as_str())
        {
            return Err(format!(
                "NC-M2: request {idx} did not hydrate prompt blob inlineData: {body}"
            ));
        }
    }
    for idx in [1usize, 2usize] {
        let fr_inline =
            &bodies[idx]["contents"][2]["parts"][0]["functionResponse"]["parts"][0]["inlineData"];
        if fr_inline["mimeType"].as_str() != Some("image/png")
            || fr_inline["data"].as_str() != Some(inline_prompt_b64.as_str())
        {
            return Err(format!(
                "NC-M2: request {idx} did not hydrate tool functionResponse blob inlineData: {}",
                bodies[idx]
            ));
        }
    }

    // 2. Facts-only session with a host BlobStore must keep images inline and never
    // write new blobs outside its gate log.
    let facts_blobs = Arc::new(MemoryBlobStore::new());
    let facts_blob_url = BlobUrl::store_data_url(facts_blobs.as_ref(), prompt_data_url)
        .await
        .map_err(|error| format!("store facts blob: {error}"))?
        .ok_or("store facts blob returned None")?
        .to_string();
    let stored_before = facts_blobs.len();
    let gates = Arc::new(MemoryGates::new());
    let facts = Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(&gates) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(4),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(AntigravityExtract::new(vec!["inspect_media".to_owned()])),
        tools: Arc::new(NoGateTools),
        workspace: None,
    }));
    let facts_sender = ScriptedSender::new(vec![
        finish_chunk(
            vec![json!({"functionCall": {"name": "inspect_media", "args": {}}})],
            Some("STOP"),
        ),
        stop_chunk("facts inline ok"),
    ]);
    let facts_tools = agy_tools()
        .into_builder()
        .tool(MultimodalTool)
        .build()
        .map_err(|error| format!("facts tools build: {error}"))?;
    let facts_rt = Nanocode::builder(crate::context())
        .tools(facts_tools)
        .gates(facts)
        .images(ImageHistory::default().with_blob_store(Arc::clone(&facts_blobs) as _))
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .google(agy_harness(Arc::clone(&facts_sender) as Arc<dyn Sender>).model("gemini-4-neon"))
        .for_backend::<Gemini>()
        .model("gemini-4-neon")
        .build()
        .map_err(|error| format!("facts runtime build: {error}"))?;
    let (facts_agent, _events) = facts_rt
        .spawn()
        .build()
        .await
        .map_err(|error| format!("facts spawn: {error}"))?;
    let mut facts_prompt = Prompt::new("");
    facts_prompt.instruction = PromptInput::Content(vec![
        UserInput::Text {
            text: "facts inline".to_owned(),
        },
        UserInput::Image {
            image_url: facts_blob_url,
            detail: None,
        },
        UserInput::Image {
            image_url: format!("data:image/png;base64,{source}"),
            detail: None,
        },
    ]);
    facts_agent
        .prompt(PromptRequest::new(facts_prompt))
        .await
        .map_err(|error| format!("facts admit: {error}"))?
        .result()
        .await
        .map_err(|error| format!("facts turn: {error}"))?;
    if facts_blobs.len() != stored_before {
        return Err(format!(
            "NC-M2: facts-only session wrote {} blobs outside its gate log",
            facts_blobs.len() - stored_before
        ));
    }
    let facts_checkpoint = facts_agent
        .checkpoint()
        .await
        .map_err(|error| format!("facts checkpoint: {error}"))?;
    let facts_checkpoint_json = serde_json::to_string(&facts_checkpoint)
        .map_err(|error| format!("serialize facts checkpoint: {error}"))?;
    if facts_checkpoint_json.contains(&source)
        || facts_checkpoint_json.contains("nanocode-blob:")
        || !facts_checkpoint_json.contains("iVBORw0KGgo=")
        || !facts_checkpoint_json.contains(&inline_prompt_b64)
    {
        return Err(
            "NC-M2: facts-only checkpoint referenced a host blob URL instead of holding inline base64"
                .to_owned(),
        );
    }

    // 3. Without a blob store, a nanocode-blob URL is omitted rather than sent as raw data.
    let no_blob_sender = ScriptedSender::new(vec![stop_chunk("no blob store")]);
    let no_blob_rt = build_agy_runtime(&kv, Arc::clone(&no_blob_sender) as Arc<dyn Sender>, false)?;
    let (no_blob_agent, _events) = no_blob_rt
        .spawn()
        .build()
        .await
        .map_err(|error| format!("no blob spawn: {error}"))?;
    let mut no_blob_prompt = Prompt::new("");
    no_blob_prompt.instruction = PromptInput::Content(vec![
        UserInput::Text {
            text: "inspect missing store".to_owned(),
        },
        UserInput::Image {
            image_url: prompt_blob,
            detail: None,
        },
    ]);
    no_blob_agent
        .prompt(PromptRequest::new(no_blob_prompt))
        .await
        .map_err(|error| format!("no blob admit: {error}"))?
        .result()
        .await
        .map_err(|error| format!("no blob turn: {error}"))?;
    let no_blob_bodies = no_blob_sender.bodies.get();
    let no_blob_parts = no_blob_bodies[0]["contents"][0]["parts"]
        .as_array()
        .ok_or("NC-M2: missing parts without blob store")?;
    if no_blob_parts
        .iter()
        .any(|part| part.get("inlineData").is_some())
    {
        return Err(format!(
            "NC-M2: sent inlineData when no blob store was configured: {no_blob_parts:?}"
        ));
    }
    let combined_text = no_blob_parts
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<Vec<_>>()
        .join("\n");
    if !combined_text.contains("no blob store is configured") {
        return Err(format!(
            "NC-M2: missing omission notice without blob store: {combined_text}"
        ));
    }

    // 4. With a configured blob store that does not contain the referenced blob,
    // the request fails with a store error rather than sending a raw blob URL.
    let empty_blobs = Arc::new(MemoryBlobStore::new());
    let missing_sender = ScriptedSender::new(vec![stop_chunk("should not send")]);
    let missing_store = nanocode::session_store(kv.store())
        .map_err(|error| format!("missing blob session store: {error}"))?;
    let missing_rt = Nanocode::builder(crate::context())
        .tools(agy_tools())
        .durability(missing_store)
        .images(ImageHistory::default().with_blob_store(empty_blobs))
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .google(agy_harness(Arc::clone(&missing_sender) as Arc<dyn Sender>).model("gemini-4-neon"))
        .for_backend::<Gemini>()
        .model("gemini-4-neon")
        .build()
        .map_err(|error| format!("missing blob runtime build: {error}"))?;
    let (missing_agent, _events) = missing_rt
        .spawn()
        .build()
        .await
        .map_err(|error| format!("missing blob spawn: {error}"))?;
    let mut missing_prompt = Prompt::new("");
    missing_prompt.instruction = PromptInput::Content(vec![
        UserInput::Text {
            text: "missing blob".to_owned(),
        },
        UserInput::Image {
            image_url: format!("nanocode-blob:image/png;b3:{}", "0".repeat(64)),
            detail: None,
        },
    ]);
    let missing_outcome = missing_agent
        .prompt(PromptRequest::new(missing_prompt))
        .await
        .map_err(|error| format!("missing blob admit: {error}"))?
        .result()
        .await;
    if missing_outcome.is_ok() || !missing_sender.bodies.get().is_empty() {
        return Err(
            "NC-M2: missing blob in configured store did not fail before sending".to_owned(),
        );
    }
    Ok(())
}

async fn check_antigravity_fast_mode_and_routed_spawn(kv: SimSql) -> Result<(), String> {
    let low = Profile::for_model("claude-sonnet-4-6")
        .with_level(Some("LOW"))
        .generation(8_192)
        .encode();
    let xhigh = Profile::for_model("claude-sonnet-4-6")
        .with_level(Some("XHIGH"))
        .generation(8_192)
        .encode();
    let minimal = Profile::for_model("claude-sonnet-4-6")
        .with_level(Some("MINIMAL"))
        .generation(8_192)
        .encode();
    if !low.contains("\"thinkingBudget\":1024")
        || !xhigh.contains("\"thinkingBudget\":6144")
        || !minimal.contains("\"includeThoughts\":false")
    {
        return Err(format!(
            "NC-C1-05: budget override failed: {low} / {xhigh} / {minimal}"
        ));
    }

    let sender = ScriptedSender::new(Vec::new());
    let runtime = build_agy_runtime(&kv, sender as Arc<dyn Sender>, false)?;
    let (parent, _events) = runtime
        .spawn()
        .build()
        .await
        .map_err(|error| format!("parent spawn: {error}"))?;
    for enabled in [true, false] {
        parent
            .set_fast_mode(enabled)
            .await
            .map_err(|error| format!("NC-C1-05: Gemini API priority {enabled}: {error}"))?;
    }
    let (non_priority, _non_priority_events) = runtime
        .spawn()
        .backend::<Gemini>()
        .model("claude-sonnet-4-6")
        .build()
        .await
        .map_err(|error| format!("non-priority spawn: {error}"))?;
    if non_priority.set_fast_mode(true).await.is_ok() {
        return Err(
            "NC-C1-05: Antigravity non-priority model set_fast_mode(true) must be rejected"
                .to_owned(),
        );
    }
    non_priority
        .shutdown()
        .await
        .map_err(|error| format!("non-priority shutdown: {error}"))?;
    parent
        .set_thinking(Thinking::Low)
        .await
        .map_err(|error| format!("set_thinking: {error}"))?;
    let (child, _child_events) = parent
        .spawn_with(SpawnOptions::new().provider("antigravity"))
        .await
        .map_err(|error| format!("NC-C1-04 spawn_subagent: {error}"))?;
    let (_, child_thinking, _) = child
        .settings()
        .await
        .map_err(|error| format!("child settings: {error}"))?;
    if child_thinking != Thinking::Low {
        return Err(format!(
            "NC-C1-04: child inherited {child_thinking:?} instead of parent's live Thinking::Low"
        ));
    }
    parent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown: {error}"))?;
    if !matches!(
        parent.set_fast_mode(false).await,
        Err(nanocode::NanocodeError::AgentStopped)
    ) {
        return Err("NC-C1-05: set_fast_mode on stopped agent must return AgentStopped".to_owned());
    }
    let vertex = agy_route(ScriptedSender::new(Vec::new()), Route::VertexExpress);
    let runtime = agy_runtime(&kv, vertex, false)?;
    let (agent, _events) = runtime
        .spawn()
        .build()
        .await
        .map_err(|error| format!("Vertex spawn: {error}"))?;
    if !matches!(
        agent.set_fast_mode(true).await,
        Err(nanocode::NanocodeError::InvalidRequest(_))
    ) {
        return Err("NC-C1-05: Vertex Express accepted Gemini priority".to_owned());
    }
    agent.shutdown().await.map_err(|error| error.to_string())?;
    Ok(())
}

fn check_claude_truncated_thinking() -> Result<(), String> {
    let mut acc = MessageAccumulator::new(ClaudeStreamEvent::MessageStart {
        message: MessageResponse {
            id: "msg_sim".to_owned(),
            role: Role::Assistant,
            model: "claude-sonnet-4-6".to_owned(),
            content: Vec::new(),
            stop_reason: None,
            stop_details: None,
            usage: ClaudeUsage::default(),
            container: None,
        },
    })
    .map_err(|error| format!("NC-S3 start: {error}"))?;
    acc.push(ClaudeStreamEvent::ContentBlockStart {
        index: 0,
        content_block: ContentBlock::Thinking {
            thinking: String::new(),
            signature: String::new(),
            extra: Default::default(),
        },
    })
    .map_err(|error| format!("NC-S3 block start: {error}"))?;
    acc.push(ClaudeStreamEvent::ContentBlockDelta {
        index: 0,
        delta: ContentDelta::ThinkingDelta {
            thinking: "reasoning cut off".to_owned(),
        },
    })
    .map_err(|error| format!("NC-S3 delta: {error}"))?;
    acc.push(ClaudeStreamEvent::MessageDelta {
        delta: MessageChange {
            stop_reason: Some(StopReason::MaxTokens),
            stop_details: None,
            container: None,
            model: None,
        },
        usage: UsageDelta::default(),
    })
    .map_err(|error| format!("NC-S3 message delta: {error}"))?;
    acc.push(ClaudeStreamEvent::MessageStop)
        .map_err(|error| format!("NC-S3 message stop: {error}"))?;
    let message = acc
        .finish()
        .map_err(|error| format!("NC-S3: truncated thinking failed finish(): {error}"))?;
    if !matches!(
        message.content.first(),
        Some(ContentBlock::Thinking { thinking, .. }) if thinking == "reasoning cut off"
    ) {
        return Err("NC-S3: finished message missing truncated thinking block".to_owned());
    }
    Ok(())
}

struct NoGateTools;

impl nanocode_gates::Tools for NoGateTools {
    fn effect(&self, _name: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::None
    }
}

async fn check_image_gates(config: &GateConfig) -> Result<(), String> {
    use nanocode::gates::{ClaudeExtract, CodexExtract, Extract, GateLog, PiExtract};
    use nanocode_agent::{Submission, Submitted, TurnLog};

    let heic = "data:image/heic;base64,AAAAGGZ0eXBoZWlj";
    let svg = "data:image/svg+xml;base64,PHN2Zy8+";
    let large = format!("data:image/png;base64,{}", STANDARD.encode(png(1600)));
    let small = format!("data:image/png;base64,{}", STANDARD.encode(png(1568)));
    let mut execution: nanocode_code_mode::embedded::CodeModeExecution = serde_json::from_value(json!({
        "success": true, "output": "", "nested_calls": [{
            "call_id":"read", "name":"Read", "input":{}, "success":true, "started_after_ns":0, "duration_ns":1,
            "output":[{"type":"input_image", "image_url":large, "detail":"high"}],
            "structured_result":{"content":[{"image_url":large}]}
        }]
    })).map_err(|e|e.to_string())?;
    execution.prepare_nested_images().await;
    let nested = nanocode_code_mode::remote::nested(&execution.nested_calls[0]);
    if nested["output"][0]["image_url"] != small
        || nested["structured_result"]["content"][0]["image_url"] != small
    {
        return Err("nested tool metadata retained the source image".into());
    }
    let adapters: [Arc<dyn Extract>; 4] = [
        Arc::new(ClaudeExtract::new(vec![])),
        Arc::new(CodexExtract::new(false, vec![])),
        Arc::new(PiExtract::new(vec![])),
        Arc::clone(&config.extract),
    ];
    for (index, extract) in adapters.into_iter().enumerate() {
        let session = format!("image-{index}");
        let config = Arc::new(GateConfig {
            extract,
            ..config.clone()
        });
        let open = || {
            let facts = GateFactLog::new(config.clone(), Session::new(&session));
            GateLog::open(Arc::new(facts), &session)
        };
        let mut request = Submission {
            request_id: "image".to_owned(),
            prompt: Prompt::content([
                UserInput::Image {
                    image_url: large.clone(),
                    detail: None,
                },
                UserInput::Image {
                    image_url: heic.into(),
                    detail: None,
                },
                UserInput::File {
                    file_data: svg.into(),
                    filename: None,
                },
                UserInput::File {
                    file_data: large.clone(),
                    filename: None,
                },
                UserInput::File {
                    file_data: "data:application/pdf;base64,JVBERi0=".into(),
                    filename: None,
                },
            ]),
            metadata: serde_json::value::to_raw_value(&nested).map_err(|e| e.to_string())?,
            hand: None,
        };
        let log = open().await.map_err(|e| e.to_string())?.acknowledging(true);
        let Submitted::Accepted { record, .. } =
            log.submit(&request).await.map_err(|e| e.to_string())?
        else {
            return Err("image prompt not accepted".into());
        };
        let stored = serde_json::to_string(&record.prompt).map_err(|e| e.to_string())?;
        if stored.contains(&large)
            || stored.matches(&small).count() != 2
            || !stored.contains(heic)
            || !stored.contains(svg)
            || !stored.contains("JVBERi0=")
        {
            return Err("gate missed a resize or changed unsupported media".into());
        }
        log.start("image").await.map_err(|e| e.to_string())?;
        drop(log);
        let log = open().await.map_err(|e| e.to_string())?;
        let Submitted::Existing(held) = log.submit(&request).await.map_err(|e| e.to_string())?
        else {
            return Err("image retry lost identity".into());
        };
        if held.digest != record.digest
            || held.metadata.get() != request.metadata.get()
            || serde_json::to_string(&held.prompt).map_err(|e| e.to_string())? != stored
        {
            return Err("gate changed image prompt on reopen".into());
        }
        request.prompt = Prompt::content([UserInput::Image {
            image_url: large.clone(),
            detail: Some(ImageDetail::Original),
        }]);
        if !matches!(
            log.submit(&request).await.map_err(|e| e.to_string())?,
            Submitted::Conflict(_)
        ) {
            return Err("gate accepted a changed image retry".into());
        }
    }
    Ok(())
}

async fn check_corrupt_gate_records() -> Result<(), String> {
    let gates = Arc::new(MemoryGates::new());
    let shared: SharedGates = Arc::clone(&gates) as SharedGates;
    let config = Arc::new(GateConfig {
        store: Arc::clone(&shared),
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(4),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(AntigravityExtract::new(Vec::new())),
        tools: Arc::new(NoGateTools),
        workspace: None,
    });
    check_image_gates(&config).await?;
    let facts = Arc::new(GateFactLog::new(config, Session::new("sess-corrupt")));

    GateHolds::open(Arc::clone(&facts), Arc::clone(&shared), "sess-missing")
        .await
        .map_err(|error| format!("NC-S4: missing hold record should default: {error}"))?;
    GateWakes::open(
        Arc::clone(&facts),
        Arc::clone(&shared),
        "sess-missing",
        None,
    )
    .await
    .map_err(|error| format!("NC-S4: missing wake record should default: {error}"))?;

    gates
        .put_record(&Session::new("nanocode-holds:sess-corrupt"), b"{not-json")
        .await
        .map_err(|error| format!("put corrupt hold: {error}"))?;
    gates
        .put_record(&Session::new("nanocode-wakes:sess-corrupt"), b"{not-json")
        .await
        .map_err(|error| format!("put corrupt wake: {error}"))?;

    if !matches!(
        GateHolds::open(Arc::clone(&facts), Arc::clone(&shared), "sess-corrupt").await,
        Err(StoreError::Backend(_))
    ) {
        return Err("NC-S4: corrupt hold record must return StoreError::Backend".to_owned());
    }
    if !matches!(
        GateWakes::open(facts, shared, "sess-corrupt", None).await,
        Err(StoreError::Backend(_))
    ) {
        return Err("NC-S4: corrupt wake record must return StoreError::Backend".to_owned());
    }
    Ok(())
}

fn check_codex_chat_multimodal() -> Result<(), String> {
    let tool_output = json!([
        {"type": "input_text", "text": "caption"},
        {"type": "input_image", "image_url": "DATA:IMAGE/PNG;BASE64,iVBORw0KGgo="},
        {"type": "input_image", "file_id": "file_abc"},
        {"type": "input_image", "image_url": "http://insecure.invalid/x.png"},
        {"type": "encrypted_content", "encrypted_content": "secret"}
    ]);
    let request = json!({
        "model": CodexModel::Kimi.as_str(),
        "instructions": "system",
        "input": [
            {"type": "function_call", "call_id": "c1", "name": "view", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": tool_output}
        ]
    });
    let vision_body = translate_for_sim(&request, CodexModel::Kimi)
        .map_err(|error| format!("NC-M2 vision translate failed: {error}"))?;
    let vision_text = serde_json::to_string(&vision_body).map_err(|error| error.to_string())?;
    if !vision_text.contains("data:image/png;base64,iVBORw0KGgo=")
        || !vision_text.contains(CodexModel::Kimi.as_str())
        || !vision_text.contains("image file references")
        || !vision_text.contains("encrypted")
        || vision_text.contains("GLM-5.3")
    {
        return Err(format!("NC-M2 vision output unexpected: {vision_text}"));
    }

    let text_body = translate_for_sim(&request, CodexModel::Glm53)
        .map_err(|error| format!("NC-M2 text translate failed: {error}"))?;
    let text_json = serde_json::to_string(&text_body).map_err(|error| error.to_string())?;
    if !text_json.contains(CodexModel::Glm53.as_str())
        || !text_json.contains("encrypted")
        || text_json.contains("GLM-5.3")
    {
        return Err(format!("NC-M2 text-only output unexpected: {text_json}"));
    }
    let custom = CodexModel::Custom(CustomModel::new("custom-chat-v1"));
    let custom_body = translate_for_sim(&request, custom)
        .map_err(|error| format!("NC-M2 custom translate failed: {error}"))?;
    let custom_json = serde_json::to_string(&custom_body).map_err(|error| error.to_string())?;
    if !custom_json.contains("custom-chat-v1") || custom_json.contains("GLM-5.3") {
        return Err(format!("NC-M2 custom output unexpected: {custom_json}"));
    }
    Ok(())
}

fn run_async<F>(seed: u64, label: &str, build: impl FnOnce(SimSql) -> F) -> Result<(), String>
where
    F: Future<Output = Result<(), String>>,
{
    let clock = Clock::new();
    let kv = SimSql::open(seed, &clock);
    let future = build(kv);
    match crate::host::entered(seed, &clock, || epoch(seed, &clock, label, future)) {
        (Ended::Finished, Some(Ok(()))) => Ok(()),
        (Ended::Finished, Some(Err(error))) => Err(error),
        (ended, _) => Err(format!("{label}: ended {ended:?} without a result")),
    }
}

struct MockSleepExecutor {
    busy: bool,
}

impl BashExecutor for MockSleepExecutor {
    fn has_background_jobs(&self, _session: Option<&SessionEnvironment>) -> bool {
        self.busy
    }

    async fn execute(&self, _request: BashRequest) -> Result<BashResult, String> {
        Ok(BashResult {
            stdout: "ok".to_owned(),
            stderr: String::new(),
            exit_code: 0,
            truncated: false,
        })
    }
}

fn check_eval_drilldown_3_sync(mutation: WireParityMutation) -> Result<(), String> {
    let multimodal_ok = if mutation == WireParityMutation::StringifyMultimodalFact {
        Err("mutated: stringified multimodal fact".to_owned())
    } else {
        claude_sim::check_multimodal_tool_output_for_sim()
    };
    multimodal_ok?;

    let mut single_img = nanocode::claude::Message::text(Role::User, "inspect");
    single_img.content.push(ContentBlock::Image {
        source: json!({"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}),
        extra: Default::default(),
    });
    let (_, total, evicted) = claude_sim::evict_images_counts_for_sim(vec![single_img]);
    let evicted = if mutation == WireParityMutation::DirtyWireOnEveryImage {
        total
    } else {
        evicted
    };
    if total != 1 || evicted != 0 {
        return Err(format!(
            "evict_images_cached expected total=1 evicted=0 for <=window images, got total={total} evicted={evicted}"
        ));
    }

    let rendered_exec = if mutation == WireParityMutation::StripHeadlessImagePathDoc {
        String::from("Run JS")
    } else {
        claude_sim::headless_exec_description_for_sim()
    };
    if rendered_exec.contains("missing from `ALL_TOOLS`")
        || rendered_exec.contains("`audio(")
        || rendered_exec.contains("`yield_control()")
        || !rendered_exec.contains("`image` takes an image file's path")
    {
        return Err(format!(
            "headless exec description failed to retain image(path) guidance: {rendered_exec}"
        ));
    }

    let bg_max = MAX_BACKGROUND_TIMEOUT_MS;
    if bg_max < 8 * 3_600_000 {
        return Err(format!(
            "MAX_BACKGROUND_TIMEOUT_MS must be >= 8h (28800000 ms), got {bg_max}"
        ));
    }

    let image_item = json!({
        "type": "input_image",
        "image_url": "data:image/png;base64,iVBORw0KGgo=",
        "detail": "auto"
    });
    let execution = json!({
        "cell": null,
        "output": [
            {"type": "input_text", "text": "x".repeat(8000)},
            image_item.clone()
        ],
        "success": true,
        "nested_calls": [],
        "notifications": []
    });
    let cut = if mutation == WireParityMutation::DropImagesOnFrameCut {
        Some(json!({"output": "cut string"}))
    } else {
        nanocode_code_mode::remote::cut_output_for_sim(execution, 2000)
    };
    let Some(cut_exec) = cut else {
        return Err("cut_output_for_sim failed to fit oversized text + small image".to_owned());
    };
    check_dispatch_cuts()?;
    let preserved = cut_exec
        .get("output")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items.iter().any(|item| {
                item.get("type").and_then(Value::as_str) == Some("input_image")
                    && item.get("image_url").and_then(Value::as_str)
                        == Some("data:image/png;base64,iVBORw0KGgo=")
            }) && items.iter().any(|item| {
                item.get("type").and_then(Value::as_str) == Some("input_text")
                    && item
                        .get("text")
                        .and_then(Value::as_str)
                        .is_some_and(|text| text.contains("were cut here"))
            })
        });
    if !preserved {
        return Err(format!(
            "remote/hand cut_output failed to preserve InputImage when trimming text: {cut_exec}"
        ));
    }
    Ok(())
}

pub(crate) fn check_dispatch_cuts() -> Result<(), String> {
    let warning = nanocode_code_mode::code_mode::pyrepl::DISPATCH_UNCERTAIN;
    let file = json!({"type": "input_file", "file_data": "x".repeat(8000)});
    let image = json!({"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="});
    let long = "🍃".repeat(2000);
    for suffix in ["", "(no output)", "python exited with status 1", &long] {
        let text = format!("{warning}{suffix}");
        let joined = format!("{warning}\n{suffix}");
        for (output, whole) in [
            (json!(text), &text),
            (json!([{"type":"input_text","text":text}, image]), &text),
            (
                json!([{"type":"input_text","text":warning}, file, {"type":"input_text","text":suffix}]),
                &joined,
            ),
        ] {
            let failed = json!({"cell":null, "output":output, "success":false, "nested_calls":[], "notifications":[]});
            for limit in (0..=2000).rev().step_by(warning.len()) {
                let Some(cut) =
                    nanocode_code_mode::remote::cut_output_for_sim(failed.clone(), limit)
                else {
                    if limit == 2000 {
                        return Err("failed execution no longer fits the control frame".to_owned());
                    }
                    break;
                };
                let output = &cut["output"];
                let body = output
                    .as_str()
                    .or_else(|| output[0]["text"].as_str())
                    .unwrap_or_default();
                if !body.starts_with(warning) {
                    return Err(format!(
                        "frame cut lost the uncertainty warning at {limit} bytes"
                    ));
                }
                if body == whole {
                    continue;
                }
                let valid = body.split_once("\n…[").and_then(|(head, marker)| {
                    let (count, marker) = marker.split_once(" of this output's ")?;
                    let (_, tail) = marker.split_once("]…\n")?;
                    Some(
                        whole.starts_with(head)
                            && whole.ends_with(tail)
                            && whole.len().checked_sub(head.len() + tail.len())
                                == Some(count.parse::<usize>().ok()?),
                    )
                });
                if valid != Some(true) {
                    return Err(format!(
                        "frame cut miscounted omitted bytes at {limit} bytes"
                    ));
                }
            }
        }
    }
    Ok(())
}

async fn check_leading_sleep_gating(mutation: WireParityMutation) -> Result<(), String> {
    let idle_bash = ClaudeBash::new(
        MockSleepExecutor {
            busy: mutation == WireParityMutation::BlockSleepWithoutBgJobs,
        },
        crate::context(),
    );
    let idle_res = idle_bash
        .execute_call(
            "Bash",
            json!({"command": "sleep 90 && echo ok"}),
            None,
            Some("call_1/code-1"),
        )
        .await;
    if idle_res.is_err() {
        return Err(format!(
            "leading_sleep must succeed when no background job is active, got {idle_res:?}"
        ));
    }
    let busy_bash = ClaudeBash::new(MockSleepExecutor { busy: true }, crate::context());
    let busy_res = busy_bash
        .execute_call(
            "Bash",
            json!({"command": "sleep 90 && echo ok"}),
            None,
            Some("call_2/code-2"),
        )
        .await;
    if !matches!(busy_res, Err(ref msg) if msg.starts_with("Blocked:")) {
        return Err(format!(
            "leading_sleep must remain blocked when a background job is active, got {busy_res:?}"
        ));
    }
    Ok(())
}

struct RecordingClaudeTransport {
    bodies: Arc<Atom<Vec<String>>>,
    calls: &'static [&'static str],
}

impl ClaudeHttpTransport for RecordingClaudeTransport {
    fn post(
        &self,
        request: ClaudeHttpRequest,
    ) -> ClaudeHttpFuture<'_, Result<ClaudeHttpResponse, ClaudeHttpError>> {
        Box::pin(async move {
            let text = String::from_utf8_lossy(request.body.as_bytes()).into_owned();
            let parsed: Value = serde_json::from_str(&text).unwrap_or_default();
            let model = parsed["model"]
                .as_str()
                .unwrap_or("claude-opus-5-5")
                .to_owned();
            let index = self.bodies.update(|bodies| {
                let index = bodies.len();
                bodies.push(text.clone());
                index
            });
            let id = format!("recorded_{index}");
            let sse = if let Some(name) = self.calls.get(index) {
                crate::server::events(
                    &model,
                    &id,
                    &json!({"type":"tool_use", "id":name, "name":name, "input":{}}),
                    Some(json!({"type":"input_json_delta", "partial_json":"{}"})),
                    "tool_use",
                )
            } else {
                crate::server::events(
                    &model,
                    &id,
                    &json!({"type": "text", "text": ""}),
                    Some(json!({"type": "text_delta", "text": "ok"})),
                    "end_turn",
                )
            };
            Ok(ClaudeHttpResponse::new(
                StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(async { Ok(sse.into_bytes()) })),
            ))
        })
    }
}

async fn check_async_wait() -> Result<(), String> {
    use crate::memory::{CONNECT_TIMEOUT, IDLE_TIMEOUT};
    use std::time::Duration;

    let bodies = Arc::new(Atom::new(Vec::new()));
    let client =
        ClaudeClient::messages_api("http://wait.sim", "sk-sim", CONNECT_TIMEOUT, IDLE_TIMEOUT)
            .map_err(|e| e.to_string())?
            .with_transport(RecordingClaudeTransport {
                bodies: Arc::clone(&bodies),
                calls: &["exec", "wait"],
            });
    let tool = nanocode::claude::ToolDefinition {
        name: "exec".into(),
        description: "Read the probe".into(),
        input_schema: json!({"type":"object", "properties":{}}).into(),
        strict: None,
        defer_loading: false,
        cache_control: None,
    };
    let (agent, _events) = Claude::builder(client, "claude-opus-5-5", crate::context())
        .async_tools(true)
        .async_tool_yield(Duration::from_millis(1))
        .tool(tool, |_| async {
            nanocode_platform::sleep(Duration::from_secs(1)).await;
            Ok("probe complete".to_owned())
        })
        .build()
        .map_err(|e| e.to_string())?;
    agent
        .prompt(PromptRequest::new("read the probe and wait"))
        .await
        .map_err(|e| e.to_string())?
        .result()
        .await
        .map_err(|e| e.to_string())?;
    let requests = bodies.get();
    let [first, running, finished] = requests.as_slice() else {
        return Err(format!("async wait made {} requests", requests.len()));
    };
    let parse = |body: &str| serde_json::from_str::<Value>(body).map_err(|e| e.to_string());
    let offered = parse(first)?;
    if !offered["tools"].as_array().is_some_and(|tools| {
        tools
            .iter()
            .any(|tool| tool["name"] == "wait" && tool["type"] == "wait_20261101")
    }) {
        return Err("Claude omitted the async wait tool".to_owned());
    }
    let running = parse(running)?;
    let finished = parse(finished)?;
    let results = |body: &Value| {
        body["messages"]
            .as_array()
            .and_then(|messages| messages.last())
            .and_then(|message| message["content"].as_array())
            .cloned()
            .ok_or("missing tool results")
    };
    let open = results(&running)?;
    let closed = results(&finished)?;
    if !open
        .iter()
        .any(|r| r["tool_use_id"] == "exec" && r["status"] == "running")
        || !closed
            .iter()
            .any(|r| r["tool_use_id"] == "wait" && r["content"] == "A result arrived.")
        || !closed.iter().any(|r| {
            r["tool_use_id"] == "exec"
                && r["status"] == "completed"
                && r["content"] == "probe complete"
        })
    {
        return Err(format!(
            "async wait lost a host result: {open:?} -> {closed:?}"
        ));
    }
    Ok(())
}

async fn check_claude_subagent_policy(mutation: WireParityMutation) -> Result<(), String> {
    let sim_mutation = match mutation {
        WireParityMutation::SubagentInheritsFastMode => {
            claude_sim::Mutation::SubagentInheritsFastMode
        }
        WireParityMutation::SubagentInheritsOneHourCache => {
            claude_sim::Mutation::SubagentInheritsOneHourCache
        }
        _ => claude_sim::Mutation::None,
    };
    claude_sim::mutate(sim_mutation);
    let result = check_claude_subagent_policy_inner().await;
    claude_sim::mutate(claude_sim::Mutation::None);
    result
}

async fn check_claude_subagent_policy_inner() -> Result<(), String> {
    let bodies = Arc::new(Atom::new(Vec::new()));
    let client = ClaudeClient::messages_api(
        "http://claude-subagent-policy.sim/v1",
        "sk-sim",
        std::time::Duration::from_secs(30),
        std::time::Duration::from_secs(30),
    )
    .map_err(|error| format!("claude client: {error}"))?
    .with_transport(RecordingClaudeTransport {
        bodies: Arc::clone(&bodies),
        calls: &[],
    });
    let (parent, _events): (Agent, _) =
        Claude::builder(client, "claude-opus-5-5", crate::context())
            .fast_mode(true)
            .cache_one_hour()
            .build()
            .map_err(|error| format!("parent build: {error}"))?;
    parent
        .prompt(PromptRequest::new("parent turn"))
        .await
        .map_err(|error| format!("parent prompt: {error}"))?
        .result()
        .await
        .map_err(|error| format!("parent result: {error}"))?;

    let (default_child, _default_events) = parent
        .spawn_with(SpawnOptions::new())
        .await
        .map_err(|error| format!("default subagent spawn: {error}"))?;
    default_child
        .prompt(PromptRequest::new("default child turn"))
        .await
        .map_err(|error| format!("default child prompt: {error}"))?
        .result()
        .await
        .map_err(|error| format!("default child result: {error}"))?;

    let (explicit_child, _explicit_events) = parent
        .spawn_with(SpawnOptions::new().harness_model(ModelSelection::Claude(ClaudeModel::Opus55)))
        .await
        .map_err(|error| format!("explicit subagent spawn: {error}"))?;
    explicit_child
        .prompt(PromptRequest::new("explicit child turn"))
        .await
        .map_err(|error| format!("explicit child prompt: {error}"))?
        .result()
        .await
        .map_err(|error| format!("explicit child result: {error}"))?;

    let (forked, _fork_events) = parent
        .fork(ForkRequest::latest())
        .await
        .map_err(|error| format!("fork: {error}"))?;
    forked
        .prompt(PromptRequest::new("fork turn"))
        .await
        .map_err(|error| format!("fork prompt: {error}"))?
        .result()
        .await
        .map_err(|error| format!("fork result: {error}"))?;

    let recorded = bodies.read(Clone::clone);
    if recorded.len() != 4 {
        return Err(format!(
            "expected 4 Claude requests, got {}",
            recorded.len()
        ));
    }
    let has_fast = |body: &str| {
        serde_json::from_str::<Value>(body)
            .ok()
            .and_then(|v| v.get("speed").and_then(Value::as_str).map(str::to_owned))
            .as_deref()
            == Some("fast")
    };
    let has_1h_ttl = |body: &str| body.contains(r#""ttl":"1h""#);
    if !has_fast(&recorded[0]) || !has_1h_ttl(&recorded[0]) {
        return Err(format!(
            "parent request must send fast speed and 1h cache TTL: fast={} ttl1h={}",
            has_fast(&recorded[0]),
            has_1h_ttl(&recorded[0])
        ));
    }
    for (label, body) in [
        ("default subagent", &recorded[1]),
        ("explicit subagent", &recorded[2]),
    ] {
        if has_fast(body) {
            return Err(format!("{label} must not inherit parent fast_mode"));
        }
        if has_1h_ttl(body) {
            return Err(format!("{label} must not inherit parent 1h cache TTL"));
        }
    }
    if !has_fast(&recorded[3]) || !has_1h_ttl(&recorded[3]) {
        return Err(format!(
            "fork must preserve parent fast_mode and 1h cache TTL: fast={} ttl1h={}",
            has_fast(&recorded[3]),
            has_1h_ttl(&recorded[3])
        ));
    }
    Ok(())
}

pub fn verify(
    seed: u64,
    mutation: WireParityMutation,
    stats: &mut WireParityStats,
    digest: &mut u64,
) -> Result<(), String> {
    check_claude_truncated_thinking()?;
    check_codex_chat_multimodal()?;
    check_eval_drilldown_3_sync(mutation)?;
    run_async(seed, "silent_failures leading_sleep", |_| {
        check_leading_sleep_gating(mutation)
    })?;
    run_async(
        seed,
        "silent_failures resume",
        check_antigravity_resume_session_id,
    )?;
    run_async(
        seed,
        "silent_failures eof",
        check_antigravity_eof_and_blocks,
    )?;
    run_async(
        seed,
        "silent_failures finish",
        check_antigravity_finish_reasons,
    )?;
    if mutation == WireParityMutation::AntigravityFinishRecoverySkipped {
        sim::mutate(sim::Mutation::FinishRecoverySkipped);
    }
    let result = run_async(
        seed,
        "silent_failures finish recovery",
        check_antigravity_finish_recovery,
    );
    sim::mutate(sim::Mutation::None);
    result?;
    if mutation == WireParityMutation::AntigravityOutputLimitRetryUsesContinuation {
        sim::mutate(sim::Mutation::OutputLimitRetryUsesContinuation);
    }
    let result = run_async(
        seed,
        "silent_failures output limit retry",
        check_antigravity_output_limit_retry,
    );
    sim::mutate(sim::Mutation::None);
    result?;
    run_async(
        seed,
        "silent_failures finish exhaustion",
        check_antigravity_finish_exhaustion,
    )?;
    for cancel in [false, true] {
        run_async(seed, "silent_failures stopped recovery", |kv| {
            check_antigravity_stopped_recovery(kv, cancel)
        })?;
    }
    run_async(
        seed,
        "silent_failures multimodal",
        check_antigravity_multimodal,
    )?;
    run_async(
        seed,
        "silent_failures antigravity_blobs",
        check_antigravity_blob_images,
    )?;
    run_async(
        seed,
        "silent_failures routed",
        check_antigravity_fast_mode_and_routed_spawn,
    )?;
    run_async(seed, "silent_failures blobs", |_| {
        check_missing_blob_for_sim()
    })?;
    run_async(seed, "silent_failures gates", |_| {
        check_corrupt_gate_records()
    })?;
    run_async(seed, "silent_failures claude_subagent_policy", |_| {
        check_claude_subagent_policy(mutation)
    })?;
    run_async(seed, "silent_failures code_mode_image_and_wait", |_| {
        check_code_mode_image_paths_and_wait_guidance()
    })?;
    if mutation == WireParityMutation::AsyncWaitLosesResult {
        claude_sim::mutate(claude_sim::Mutation::AsyncWaitLosesResult);
    }
    let waited = run_async(seed, "silent_failures async_wait", |_| check_async_wait());
    claude_sim::mutate(claude_sim::Mutation::None);
    waited?;
    refused_pdf::verify(seed, mutation)?;
    stats.prefix_checks += 21;
    *digest = fnv(*digest, b"silent_failures_v3");
    Ok(())
}

async fn check_code_mode_image_paths_and_wait_guidance() -> Result<(), String> {
    use nanocode_code_mode::code_mode::CodeModeRuntime;

    let runtime = CodeModeRuntime::new_with_turn(
        Arc::new(std::sync::atomic::AtomicU64::new(1)),
        crate::context(),
    );
    let wait_context =
        ToolContext::new("sim", "sess", "wait-call", &[], 1000).with_turn_id(Some("turn-1"));
    let wait_result = runtime
        .wait(r#"{"cell_id":42,"yield_time_ms":50}"#, wait_context)
        .await;
    if wait_result.success {
        return Err("wait on nonexistent cell_id 42 unexpectedly succeeded".to_owned());
    }
    let wait_text = match &wait_result.output {
        ToolOutputBody::Text(text) => text.clone(),
        ToolOutputBody::Content(items) => items
            .iter()
            .filter_map(|item| match item {
                ToolOutputContent::InputText { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
    };
    if !wait_text.contains("python") || !wait_text.contains("unsupported") {
        return Err(format!(
            "wait error lacked Python code-mode guidance: {wait_text}"
        ));
    }
    Ok(())
}
