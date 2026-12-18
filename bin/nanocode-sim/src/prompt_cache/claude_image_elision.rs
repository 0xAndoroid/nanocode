use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Claude, ClaudeClient, DurableAgentExt, PromptRequest, Thinking,
    claude::{
        CacheControl, ClaudeToolReply, ClaudeToolSpec, ClaudeTools, ContentBlock, ImageElision,
        Message, MessageLayout, MessagesRequest, Role, ToolDefinition, ToolResultContent,
        durability::{Resumed, resumed, spliced},
        sim as claude_sim,
        transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    },
    durability::{DurableSession, SessionRecord},
};
use nanocode_durability::{
    FactLog,
    facts::{Decision as FactDecision, Fact, Marker, Outcome as FactOutcome, TurnStatus},
};
use nanocode_gatelog::{
    AtRisk, Codec, GateStore, MemoryGates, Session, ThinkingRetention as GateThinkingRetention,
};
use nanocode_gates::{GateFactLog, GateStateStore, Policy, Window};
use nanocode_sync::{Atom, Budget, future::join};
use nanocode_types_core::{Prompt, UserInput};
use serde_json::{Value, json};

use super::{
    MODEL_OPUS, MODEL_SONNET, MockTransport, NoEffects, ScriptedReply, TINY_PNG_DATA_URL,
    gate_facts, has_cache_marker, messages_contain_text, parse_wire, record_wires, run_prompt,
    run_sync, sim_client, sse_text, sse_tool_use,
};
use crate::{
    executor::Clock,
    prompt_cache::PromptCacheStats,
    rng::{Rng, fnv},
};

type DelayedHandler =
    Arc<dyn Fn(usize, &super::CapturedRequest) -> (Duration, ScriptedReply) + Send + Sync>;

struct DelayedTransport {
    requests: Arc<Atom<Vec<super::CapturedRequest>>>,
    clock: Arc<Clock>,
    handler: DelayedHandler,
}

impl DelayedTransport {
    fn new(
        clock: &Arc<Clock>,
        handler: impl Fn(usize, &super::CapturedRequest) -> (Duration, ScriptedReply)
        + Send
        + Sync
        + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            requests: Arc::new(Atom::new(Vec::new())),
            clock: Arc::clone(clock),
            handler: Arc::new(handler),
        })
    }

    fn captured(&self) -> Vec<super::CapturedRequest> {
        (*self.requests.get()).clone()
    }
}

struct DelayedHandle(Arc<DelayedTransport>);

impl HttpTransport for DelayedHandle {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        let captured = super::CapturedRequest {
            body: String::from_utf8_lossy(request.body.as_bytes()).into_owned(),
        };
        let index = self.0.requests.update(|list| {
            let idx = list.len();
            list.push(captured.clone());
            idx
        });
        let (delay, reply) = (self.0.handler)(index, &captured);
        let clock = Arc::clone(&self.0.clock);
        Box::pin(async move {
            if !delay.is_zero() {
                clock.sleep(delay).await;
            }
            match reply {
                ScriptedReply::Sse { status, body } => {
                    let status_code = nanocode_http::types::StatusCode::from_u16(status)
                        .unwrap_or(nanocode_http::types::StatusCode::OK);
                    let mut headers = nanocode_http::header::HeaderMap::new();
                    let content_type = if status == 200 {
                        "text/event-stream"
                    } else {
                        "application/json"
                    };
                    headers.insert(
                        nanocode_http::header::CONTENT_TYPE,
                        nanocode_http::header::HeaderValue::from_static(content_type),
                    );
                    Ok(HttpResponse::new(
                        status_code,
                        headers,
                        Box::pin(nanocode_sync::stream::once(async { Ok(body.into_bytes()) })),
                    ))
                }
                ScriptedReply::Hang => {
                    clock.sleep(Duration::from_secs(3_600)).await;
                    Err(HttpError::Transport {
                        detail: "simulated hang timeout".into(),
                        retryable: false,
                        timeout: true,
                        unsent: false,
                    })
                }
            }
        })
    }
}

fn delayed_client(transport: Arc<DelayedTransport>) -> Result<ClaudeClient, String> {
    let client = ClaudeClient::messages_api(
        "http://claude.sim",
        "sk-ant-sim-key",
        Duration::from_secs(600),
        Duration::from_secs(600),
    )
    .map_err(|err| format!("build delayed sim client: {err}"))?;
    Ok(client.with_transport(DelayedHandle(transport)))
}

fn sse_multi_tool_use(msg_id: &str, model: &str, calls: &[(&str, &str, Value)]) -> String {
    let start = json!({
        "type": "message_start",
        "message": {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": { "input_tokens": 180, "output_tokens": 0 }
        }
    });
    let mut out = format!("event: message_start\ndata: {start}\n\n");
    for (index, (call_id, tool_name, input)) in calls.iter().enumerate() {
        let tool_start = json!({
            "type": "content_block_start",
            "index": index,
            "content_block": {
                "type": "tool_use",
                "id": call_id,
                "name": tool_name,
                "input": {}
            }
        });
        let input_json = serde_json::to_string(input).expect("tool input json");
        let tool_delta = json!({
            "type": "content_block_delta",
            "index": index,
            "delta": { "type": "input_json_delta", "partial_json": input_json }
        });
        let tool_stop = json!({ "type": "content_block_stop", "index": index });
        out.push_str(&format!(
            "event: content_block_start\ndata: {tool_start}\n\n\
             event: content_block_delta\ndata: {tool_delta}\n\n\
             event: content_block_stop\ndata: {tool_stop}\n\n"
        ));
    }
    let msg_delta = json!({
        "type": "message_delta",
        "delta": { "stop_reason": "tool_use", "stop_sequence": null },
        "usage": { "output_tokens": 32 }
    });
    let msg_stop = json!({ "type": "message_stop" });
    out.push_str(&format!(
        "event: message_delta\ndata: {msg_delta}\n\n\
         event: message_stop\ndata: {msg_stop}\n\n"
    ));
    out
}

fn tiny_png_b64() -> &'static str {
    TINY_PNG_DATA_URL
        .split_once(',')
        .expect("tiny png data url")
        .1
}

fn tool_def(name: &str, prop: Option<&str>) -> ToolDefinition {
    let schema = match prop {
        Some(key) => json!({
            "type": "object",
            "properties": { key: { "type": "string" } }
        }),
        None => json!({ "type": "object" }),
    };
    ToolDefinition {
        name: name.into(),
        description: format!("sim tool {name}").into(),
        input_schema: schema.into(),
        strict: None,
        defer_loading: false,
        cache_control: None,
    }
}

fn total_cache_breakpoints(wire: &Value) -> usize {
    let mut count = usize::from(wire.get("cache_control").is_some());
    for field in ["system", "tools"] {
        if let Some(items) = wire.get(field).and_then(Value::as_array) {
            count += items
                .iter()
                .filter(|item| item.get("cache_control").is_some())
                .count();
        }
    }
    if let Some(messages) = wire.get("messages").and_then(Value::as_array) {
        for msg in messages {
            if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
                count += blocks
                    .iter()
                    .filter(|block| block.get("cache_control").is_some())
                    .count();
            }
        }
    }
    count
}

fn message_floor_indices(wire: &Value) -> Vec<usize> {
    let Some(messages) = wire.get("messages").and_then(Value::as_array) else {
        return Vec::new();
    };
    messages
        .iter()
        .enumerate()
        .filter_map(|(idx, msg)| {
            msg.get("content")
                .and_then(Value::as_array)
                .is_some_and(|blocks| blocks.iter().any(|b| b.get("cache_control").is_some()))
                .then_some(idx)
        })
        .collect()
}

fn count_wire_media(wire: &Value) -> (usize, usize, usize) {
    let mut user_direct_images = 0usize;
    let mut tool_images = 0usize;
    let mut tool_documents = 0usize;
    let Some(messages) = wire.get("messages").and_then(Value::as_array) else {
        return (0, 0, 0);
    };
    for msg in messages {
        let Some(blocks) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };
        let has_tool_result = blocks
            .iter()
            .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"));
        for block in blocks {
            match block.get("type").and_then(Value::as_str) {
                Some("image") => {
                    if has_tool_result {
                        tool_images += 1;
                    } else {
                        user_direct_images += 1;
                    }
                }
                Some("tool_result") => {
                    if let Some(items) = block.get("content").and_then(Value::as_array) {
                        for item in items {
                            match item.get("type").and_then(Value::as_str) {
                                Some("image") => tool_images += 1,
                                Some("document") => tool_documents += 1,
                                _ => {}
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    (user_direct_images, tool_images, tool_documents)
}

fn check_boundary_steers_and_notices(
    seed: u64,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    let clock = Clock::new();
    let png = tiny_png_b64().to_owned();
    let pdf = nanocode_sys::base64::STANDARD
        .encode(b"%PDF-1.4\n1 0 obj << /Type /Pages /Count 1 /Kids [2 0 R] >> endobj\n%%EOF");

    let wires_a = run_sync(seed, "image_elision_boundary_a", &clock, {
        let clock = Arc::clone(&clock);
        let png = png.clone();
        async move {
            let transport = MockTransport::scripted(
                &clock,
                vec![
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_multi_tool_use(
                            "msg_ie_1",
                            MODEL_SONNET,
                            &[
                                (
                                    "tu_read_1",
                                    "Read",
                                    json!({ "file_path": "/tmp/diagram.png" }),
                                ),
                                ("tu_shot_1", "screenshot", json!({})),
                                ("tu_err_1", "fail_img", json!({})),
                            ],
                        ),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_tool_use(
                            "msg_ie_2",
                            MODEL_SONNET,
                            None,
                            "tu_step_2",
                            "step_tool",
                            &json!({}),
                        ),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_ie_3", MODEL_SONNET, "turn1_done", 300, 16),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_ie_4", MODEL_SONNET, "turn2_done", 320, 16),
                    },
                ],
            );

            let tool_clock = Arc::clone(&clock);
            let (agent, _events) = Claude::builder(
                sim_client(Arc::clone(&transport), "http://claude.sim")?,
                MODEL_SONNET,
            )
            .image_elision(ImageElision::FinishedTurns)
            .tools_factory(move |_| {
                let png = png.clone();
                let pdf = pdf.clone();
                let tool_clock = Arc::clone(&tool_clock);
                Ok(ClaudeTools::new()
                    .tool_with_context(tool_def("Read", Some("file_path")), {
                        let png = png.clone();
                        let tool_clock = Arc::clone(&tool_clock);
                        move |_input: Value, _inv| {
                            let png = png.clone();
                            let pdf = pdf.clone();
                            let tool_clock = Arc::clone(&tool_clock);
                            async move {
                                tool_clock.sleep(Duration::from_millis(40)).await;
                                Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                    json!({
                                        "type": "image",
                                        "source": { "type": "base64", "media_type": "image/png", "data": png }
                                    }),
                                    json!({
                                        "type": "document",
                                        "source": { "type": "base64", "media_type": "application/pdf", "data": pdf }
                                    }),
                                ])))
                            }
                        }
                    })
                    .tool_with_context(tool_def("screenshot", None), {
                        let png = png.clone();
                        move |_input: Value, _inv| {
                            let png = png.clone();
                            async move {
                                Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                    json!({
                                        "type": "image",
                                        "source": { "type": "base64", "media_type": "image/png", "data": png }
                                    }),
                                ])))
                            }
                        }
                    })
                    .tool_with_context(tool_def("fail_img", None), {
                        move |_input: Value, _inv| {
                            let png = png.clone();
                            async move {
                                Ok(ClaudeToolReply {
                                    content: ToolResultContent::Blocks(vec![
                                        json!({ "type": "text", "text": "tool failed with screenshot" }),
                                        json!({
                                            "type": "image",
                                            "source": { "type": "base64", "media_type": "image/png", "data": png }
                                        }),
                                    ]),
                                    is_error: true,
                                    metadata: None,
                                    structured_result: None,
                                })
                            }
                        }
                    })
                    .tool_with_context(tool_def("step_tool", None), |_input: Value, _inv| async {
                        Ok(ClaudeToolReply::success(ToolResultContent::Text("ok".into())))
                    }))
            })
            .build()
            .map_err(|err| format!("build image elision agent A: {err}"))?;

            let prompt1 = PromptRequest::new(Prompt::content(vec![
                UserInput::Text {
                    text: format!("inspect-turn1-{seed}"),
                },
                UserInput::Image {
                    image_url: TINY_PNG_DATA_URL.to_owned(),
                    detail: None,
                },
            ]));
            let turn1 = agent
                .prompt(prompt1)
                .await
                .map_err(|err| format!("submit turn1: {err}"))?;
            let control = turn1.control();
            let steer_task = async {
                clock.sleep(Duration::from_millis(15)).await;
                control
                    .steer(format!("mid-turn-steer-{seed}"))
                    .await
                    .map_err(|err| format!("mid-turn steer failed: {err}"))
            };
            let (turn_res, steer_res) = join(turn1.result(), steer_task).await;
            steer_res?;
            turn_res.map_err(|err| format!("turn1 failed: {err}"))?;

            agent
                .append_developer_message(format!("env-notice-{seed}"))
                .await
                .map_err(|err| format!("append_developer_message failed: {err}"))?;

            run_prompt(&agent, PromptRequest::new(format!("turn2-{seed}"))).await?;
            Ok(transport.captured())
        }
    })?;

    if wires_a.len() != 4 {
        return Err(format!(
            "image_elision_boundary_a: expected 4 requests, got {}",
            wires_a.len()
        ));
    }
    let w_round2 = parse_wire(&wires_a[1].body, "ie_a_r2")?;
    let w_round3 = parse_wire(&wires_a[2].body, "ie_a_r3")?;
    let w_turn2 = parse_wire(&wires_a[3].body, "ie_a_t2")?;

    for (label, w) in [("round2", &w_round2), ("round3", &w_round3)] {
        let (user_imgs, tool_imgs, docs) = count_wire_media(w);
        if user_imgs != 1 || tool_imgs != 3 || docs != 1 {
            return Err(format!(
                "claude_image_elision_mid_turn_steer_moves_boundary: {label} expected (user=1, tool=3, doc=1), got ({user_imgs}, {tool_imgs}, {docs})"
            ));
        }
        let floors = message_floor_indices(w);
        if floors != [1] {
            return Err(format!(
                "claude_image_elision_drops_floor: {label} expected floor at [1], got {floors:?}"
            ));
        }
        if total_cache_breakpoints(w) > 4 {
            return Err(format!(
                "image_elision_boundary_a: {label} exceeded 4 cache breakpoints: {}",
                total_cache_breakpoints(w)
            ));
        }
    }

    let (user_imgs_t2, tool_imgs_t2, docs_t2) = count_wire_media(&w_turn2);
    if user_imgs_t2 != 1 {
        return Err(format!(
            "claude_image_elision_elides_user_images: Turn 2 expected 1 user-attached image kept, got {user_imgs_t2}"
        ));
    }
    if tool_imgs_t2 != 0 {
        return Err(format!(
            "claude_image_elision_blocks_notice_turn_start: Turn 2 after developer notice expected 0 tool images, got {tool_imgs_t2}"
        ));
    }
    if docs_t2 != 1 {
        return Err(format!(
            "image_elision_boundary_a: Turn 2 expected PDF document kept (1), got {docs_t2}"
        ));
    }
    let expected_placeholders = [
        "[image omitted after its turn ended: /tmp/diagram.png (tool call tu_read_1); read the file again for its current contents]",
        "[image from screenshot omitted after its turn ended (tool call tu_shot_1); if it came from a file, read the file again, otherwise recapture it]",
        "[image from fail_img omitted after its turn ended (tool call tu_err_1); if it came from a file, read the file again, otherwise recapture it]",
    ];
    for expected in expected_placeholders {
        if !messages_contain_text(&w_turn2, expected) {
            return Err(format!(
                "image_elision_boundary_a: Turn 2 missing verbatim placeholder {expected:?}"
            ));
        }
    }
    let floors_t2 = message_floor_indices(&w_turn2);
    if floors_t2 != [1] {
        return Err(format!(
            "claude_image_elision_drops_floor: Turn 2 expected floor at [1], got {floors_t2:?}"
        ));
    }
    if total_cache_breakpoints(&w_turn2) > 4 {
        return Err(format!(
            "image_elision_boundary_a: Turn 2 exceeded 4 breakpoints: {}",
            total_cache_breakpoints(&w_turn2)
        ));
    }
    record_wires(digest, &wires_a);

    let clock_b = Clock::new();
    let wires_b = run_sync(seed, "image_elision_steer_after_reply", &clock_b, {
        let clock = Arc::clone(&clock_b);
        let png = png.clone();
        async move {
            let transport = DelayedTransport::new(&clock, move |index, _req| match index {
                0 => (
                    Duration::ZERO,
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_tool_use(
                            "msg_sar_1",
                            MODEL_SONNET,
                            None,
                            "tu_sar_1",
                            "Read",
                            &json!({ "file_path": "/tmp/sar.png" }),
                        ),
                    },
                ),
                1 => (
                    Duration::from_millis(50),
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_sar_2", MODEL_SONNET, "initial_answer", 220, 16),
                    },
                ),
                _ => (
                    Duration::ZERO,
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_sar_3", MODEL_SONNET, "steered_answer", 240, 16),
                    },
                ),
            });

            let (agent, _events) = Claude::builder(
                delayed_client(Arc::clone(&transport))?,
                MODEL_SONNET,
            )
            .image_elision(ImageElision::FinishedTurns)
            .tools_factory(move |_| {
                let png = png.clone();
                Ok(ClaudeTools::new().tool_with_context(
                    tool_def("Read", Some("file_path")),
                    move |_input: Value, _inv| {
                        let png = png.clone();
                        async move {
                            Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                json!({
                                    "type": "image",
                                    "source": { "type": "base64", "media_type": "image/png", "data": png }
                                }),
                            ])))
                        }
                    },
                ))
            })
            .build()
            .map_err(|err| format!("build steer-after-reply agent: {err}"))?;

            let turn = agent
                .prompt(PromptRequest::new(format!("sar-prompt-{seed}")))
                .await
                .map_err(|err| format!("submit sar turn: {err}"))?;
            let control = turn.control();
            let steer_task = async {
                clock.sleep(Duration::from_millis(20)).await;
                control
                    .steer(format!("steer-after-reply-{seed}"))
                    .await
                    .map_err(|err| format!("steer-after-reply failed: {err}"))
            };
            let (turn_res, steer_res) = join(turn.result(), steer_task).await;
            steer_res?;
            turn_res.map_err(|err| format!("sar turn failed: {err}"))?;
            Ok(transport.captured())
        }
    })?;

    if wires_b.len() != 3 {
        return Err(format!(
            "image_elision_steer_after_reply: expected 3 requests, got {}",
            wires_b.len()
        ));
    }
    let w_sar_2 = parse_wire(&wires_b[1].body, "sar_2")?;
    let w_sar_3 = parse_wire(&wires_b[2].body, "sar_3")?;
    if count_wire_media(&w_sar_2).1 != 1 {
        return Err("image_elision_steer_after_reply: Round 2 must still carry live image".into());
    }
    if count_wire_media(&w_sar_3).1 != 0
        || !messages_contain_text(
            &w_sar_3,
            "[image omitted after its turn ended: /tmp/sar.png (tool call tu_sar_1); read the file again for its current contents]",
        )
    {
        return Err(
            "image_elision_steer_after_reply: steer after FinalReply did not elide earlier image one round early"
                .into(),
        );
    }
    record_wires(digest, &wires_b);

    let clock_c = Clock::new();
    let wires_c = run_sync(seed, "image_elision_cancelled_multiturn", &clock_c, {
        let clock = Arc::clone(&clock_c);
        async move {
            let transport = MockTransport::scripted(
                &clock,
                vec![
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_tool_use(
                            "msg_can_1",
                            MODEL_SONNET,
                            None,
                            "tu_can_1",
                            "Read",
                            &json!({ "file_path": "/tmp/cancel.png" }),
                        ),
                    },
                    ScriptedReply::Hang,
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_can_2", MODEL_SONNET, "text_turn_2_reply", 220, 16),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_can_3", MODEL_SONNET, "text_turn_3_reply", 240, 16),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_can_4", MODEL_SONNET, "text_turn_4_reply", 260, 16),
                    },
                ],
            );

            let (agent, _events) = Claude::builder(
                sim_client(Arc::clone(&transport), "http://claude.sim")?,
                MODEL_SONNET,
            )
            .image_elision(ImageElision::FinishedTurns)
            .tools_factory(move |_| {
                let png = png.clone();
                Ok(ClaudeTools::new().tool_with_context(
                    tool_def("Read", Some("file_path")),
                    move |_input: Value, _inv| {
                        let png = png.clone();
                        async move {
                            Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                json!({
                                    "type": "image",
                                    "source": { "type": "base64", "media_type": "image/png", "data": png }
                                }),
                            ])))
                        }
                    },
                ))
            })
            .build()
            .map_err(|err| format!("build cancelled agent: {err}"))?;

            let turn1 = agent
                .prompt(PromptRequest::new(format!("cancel-t1-{seed}")))
                .await
                .map_err(|err| format!("submit cancel t1: {err}"))?;
            let control = turn1.control();
            let cancel_task = async {
                clock.sleep(Duration::from_millis(50)).await;
                control.cancel().await
            };
            let (res1, _) = join(turn1.result(), cancel_task).await;
            if res1.is_ok() {
                return Err("cancelled turn1 unexpectedly succeeded".into());
            }

            run_prompt(&agent, PromptRequest::new(format!("text-t2-{seed}"))).await?;
            run_prompt(&agent, PromptRequest::new(format!("text-t3-{seed}"))).await?;
            run_prompt(&agent, PromptRequest::new(format!("text-t4-{seed}"))).await?;
            Ok(transport.captured())
        }
    })?;

    if wires_c.len() != 5 {
        return Err(format!(
            "image_elision_cancelled_multiturn: expected 5 requests, got {}",
            wires_c.len()
        ));
    }
    let w_t2 = parse_wire(&wires_c[2].body, "can_t2")?;
    let w_t3 = parse_wire(&wires_c[3].body, "can_t3")?;
    let w_t4 = parse_wire(&wires_c[4].body, "can_t4")?;

    if count_wire_media(&w_t2).1 != 1 {
        return Err(
            "image_elision_cancelled_multiturn: cancelled turn image must stay live on Turn 2"
                .into(),
        );
    }
    if message_floor_indices(&w_t2) != [1] {
        return Err(format!(
            "image_elision_cancelled_multiturn: Turn 2 expected floor at [1], got {:?}",
            message_floor_indices(&w_t2)
        ));
    }
    if count_wire_media(&w_t3).1 != 0 {
        return Err(
            "image_elision_cancelled_multiturn: Turn 3 after Turn 2 FinalReply must elide cancelled turn image"
                .into(),
        );
    }
    let floors_t3 = message_floor_indices(&w_t3);
    if floors_t3 != [1] {
        return Err(format!(
            "claude_image_elision_floor_single_turn_only: multi-turn jump Turn 3 must place floor in [P, b) at [1], got {floors_t3:?}"
        ));
    }
    let floors_t4 = message_floor_indices(&w_t4);
    if !floors_t4.is_empty() {
        return Err(format!(
            "image_elision_cancelled_multiturn: Turn 4 (no images in open turn or [P, b)) must drop floor, got {floors_t4:?}"
        ));
    }

    record_wires(digest, &wires_c);
    stats.claude_checks += 3;
    stats.cache_hits += 3;
    Ok(())
}

fn check_floor_choice_and_subscription(
    seed: u64,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    let clock = Clock::new();
    let png = tiny_png_b64().to_owned();

    let wires = run_sync(seed, "image_elision_floor_choice", &clock, {
        let clock = Arc::clone(&clock);
        async move {
            let transport = MockTransport::scripted(
                &clock,
                vec![
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_tool_use(
                            "msg_fc_1",
                            MODEL_SONNET,
                            None,
                            "tu_fc_1",
                            "Read",
                            &json!({ "file_path": "/tmp/img1.png" }),
                        ),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_fc_2", MODEL_SONNET, "turn1_img_ok", 220, 16),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_tool_use(
                            "msg_fc_3",
                            MODEL_SONNET,
                            None,
                            "tu_fc_2",
                            "Read",
                            &json!({ "file_path": "/tmp/img2.png" }),
                        ),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_fc_4", MODEL_SONNET, "turn2_img_ok", 260, 16),
                    },
                ],
            );

            let (agent, _events) = Claude::builder(
                sim_client(Arc::clone(&transport), "http://claude.sim")?,
                MODEL_SONNET,
            )
            .image_elision(ImageElision::FinishedTurns)
            .tools_factory(move |_| {
                let png = png.clone();
                Ok(ClaudeTools::new().tool_with_context(
                    tool_def("Read", Some("file_path")),
                    move |_input: Value, _inv| {
                        let png = png.clone();
                        async move {
                            Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                json!({
                                    "type": "image",
                                    "source": { "type": "base64", "media_type": "image/png", "data": png }
                                }),
                            ])))
                        }
                    },
                ))
            })
            .build()
            .map_err(|err| format!("build floor choice agent: {err}"))?;

            run_prompt(&agent, PromptRequest::new(format!("fc-t1-{seed}"))).await?;
            run_prompt(&agent, PromptRequest::new(format!("fc-t2-{seed}"))).await?;
            Ok(transport.captured())
        }
    })?;

    if wires.len() != 4 {
        return Err(format!(
            "image_elision_floor_choice: expected 4 requests, got {}",
            wires.len()
        ));
    }
    let w_t2_r1 = parse_wire(&wires[2].body, "fc_t2_r1")?;
    let w_t2_r2 = parse_wire(&wires[3].body, "fc_t2_r2")?;

    if message_floor_indices(&w_t2_r1) != [1] {
        return Err(format!(
            "claude_image_elision_drops_floor: Turn 2 R1 expected floor at [1], got {:?}",
            message_floor_indices(&w_t2_r1)
        ));
    }
    let floors_t2_r2 = message_floor_indices(&w_t2_r2);
    if floors_t2_r2 != [5] {
        return Err(format!(
            "claude_image_elision_floor_stays_on_finished_turn: Turn 2 R2 (holding open-turn image at msg 6) must place floor at [5], got {floors_t2_r2:?}"
        ));
    }
    if total_cache_breakpoints(&w_t2_r2) > 4 {
        return Err(format!(
            "image_elision_floor_choice: Turn 2 R2 exceeded 4 breakpoints: {}",
            total_cache_breakpoints(&w_t2_r2)
        ));
    }

    let mut sub_req = MessagesRequest {
        model: MODEL_OPUS.to_owned(),
        max_tokens: 1024,
        cache_control: Some(CacheControl::ephemeral()),
        output_config: None,
        speed: None,
        tool_choice: None,
        thinking: None,
        context_management: None,
        compaction: None,
        diagnostics: None,
        system: Some(Arc::new(json!([
            { "type": "text", "text": "custom system prefix", "cache_control": { "type": "ephemeral" } },
            { "type": "text", "text": format!("core sub {seed}"), "cache_control": { "type": "ephemeral" } }
        ]))),
        messages: Vec::new(),
        container: None,
        tools: vec![ClaudeToolSpec::Client(tool_def("Read", Some("file_path")))],
        effort_updates: false,
    };
    let mut sub_msgs = vec![
        Message::text(Role::User, "m0"),
        Message::text(Role::Assistant, "m1"),
        Message::text(Role::User, "m2"),
        Message::text(Role::Assistant, "m3"),
        Message::text(Role::User, "m4"),
        Message::text(Role::Assistant, "m5"),
        Message::text(Role::User, "m6"),
    ];
    sub_req
        .cache_floors_editing(
            MessageLayout::plain_eligible(),
            &mut sub_msgs,
            [Some(2), Some(4), Some(6)],
            true,
            |msg, f| f(msg),
        )
        .map_err(|err| format!("subscription cache_floors_editing failed: {err}"))?;
    let sys_marks = sub_req
        .system
        .as_ref()
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter(|b| b.get("cache_control").is_some())
                .count()
        })
        .unwrap_or(0);
    let marked_msgs: Vec<usize> = sub_msgs
        .iter()
        .enumerate()
        .filter_map(|(idx, m)| {
            m.content
                .iter()
                .any(ContentBlock::has_cache_control)
                .then_some(idx)
        })
        .collect();
    if sys_marks != 1 || marked_msgs != [1] {
        return Err(format!(
            "subscription path must release 1 system marker and keep only elision floor [1] while dropping window floors (sys_marks={sys_marks}, marked_msgs={marked_msgs:?})"
        ));
    }

    let sub_clock = Clock::new();
    let sub_wires = run_sync(seed, "image_elision_subscription_eviction", &sub_clock, {
        let clock = Arc::clone(&sub_clock);
        let png = tiny_png_b64().to_owned();
        async move {
            let transport = MockTransport::scripted(
                &clock,
                vec![
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_tool_use(
                            "msg_sub_1",
                            MODEL_SONNET,
                            None,
                            "tu_sub_1",
                            "Read",
                            &json!({ "file_path": "/tmp/sub1.png" }),
                        ),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_tool_use(
                            "msg_sub_2",
                            MODEL_SONNET,
                            None,
                            "tu_sub_2",
                            "burst",
                            &json!({}),
                        ),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_sub_3", MODEL_SONNET, "sub_evict_done", 240, 16),
                    },
                ],
            );
            let sub_client = sim_client(Arc::clone(&transport), "http://claude.sim")?
                .subscription_compatibility();
            let (agent, _events) = Claude::builder(sub_client, MODEL_SONNET)
                .system_blocks(vec![
                    json!({ "type": "text", "text": "sub custom prefix", "cache_control": { "type": "ephemeral" } }),
                    json!({ "type": "text", "text": format!("sub core {seed}"), "cache_control": { "type": "ephemeral" } }),
                ])
                .image_elision(ImageElision::FinishedTurns)
                .tools_factory(move |_| {
                    let png_read = png.clone();
                    let png_burst = png.clone();
                    Ok(ClaudeTools::new()
                        .tool_with_context(tool_def("Read", Some("file_path")), move |_input: Value, _inv| {
                            let png = png_read.clone();
                            async move {
                                Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![json!({
                                    "type": "image",
                                    "source": { "type": "base64", "media_type": "image/png", "data": png }
                                })])))
                            }
                        })
                        .tool_with_context(tool_def("burst", None), move |_input: Value, _inv| {
                            let png = png_burst.clone();
                            async move {
                                let blocks = (0..100)
                                    .map(|_| {
                                        json!({
                                            "type": "image",
                                            "source": { "type": "base64", "media_type": "image/png", "data": png }
                                        })
                                    })
                                    .collect();
                                Ok(ClaudeToolReply::success(ToolResultContent::Blocks(blocks)))
                            }
                        }))
                })
                .build()
                .map_err(|err| format!("build subscription eviction agent: {err}"))?;
            run_prompt(&agent, PromptRequest::new(format!("sub-evict-{seed}"))).await?;
            Ok(transport.captured())
        }
    })?;
    if sub_wires.len() != 3 {
        return Err(format!(
            "image_elision_subscription_eviction: expected 3 requests, got {}",
            sub_wires.len()
        ));
    }
    let w_sub_r1 = parse_wire(&sub_wires[0].body, "sub_evict_r1")?;
    let w_sub_r2 = parse_wire(&sub_wires[1].body, "sub_evict_r2")?;
    let w_sub_r3 = parse_wire(&sub_wires[2].body, "sub_evict_r3")?;
    let count_sys_marked = |wire: &Value| {
        wire.get("system")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter(|b| b.get("cache_control").is_some())
                    .count()
            })
            .unwrap_or(0)
    };
    let sys_r1 = count_sys_marked(&w_sub_r1);
    if sys_r1 != 3 {
        return Err(format!(
            "image_elision_subscription_eviction: sub_r1 expected 3 system cache markers before floor release, got {sys_r1}"
        ));
    }
    for (label, wire, expected_marked) in [
        ("sub_r2", &w_sub_r2, [1usize, 2]),
        ("sub_r3", &w_sub_r3, [1usize, 4]),
    ] {
        let sys_marked = count_sys_marked(wire);
        if sys_marked != 2 {
            return Err(format!(
                "image_elision_subscription_eviction: {label} expected 2 remaining system cache markers (1 released from {sys_r1}, released_system gate), got {sys_marked}"
            ));
        }
        if total_cache_breakpoints(wire) > 4 {
            return Err(format!(
                "image_elision_subscription_eviction: {label} exceeded 4 breakpoints: {}",
                total_cache_breakpoints(wire)
            ));
        }
        if message_floor_indices(wire) != expected_marked {
            return Err(format!(
                "image_elision_subscription_eviction: {label} expected elision floor + subscription tail at {expected_marked:?}, got {:?}",
                message_floor_indices(wire)
            ));
        }
    }
    record_wires(digest, &sub_wires);

    record_wires(digest, &wires);
    stats.claude_checks += 3;
    stats.cache_hits += 3;
    Ok(())
}

fn check_request_only_and_compaction(
    seed: u64,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    let clock = Clock::new();
    let png = tiny_png_b64().to_owned();

    let wires = run_sync(seed, "image_elision_compaction", &clock, {
        let clock = Arc::clone(&clock);
        async move {
            let step = Arc::new(AtomicU64::new(0));
            let transport = MockTransport::dynamic(&clock, move |idx, req| {
                let parsed: Value = serde_json::from_str(&req.body).unwrap_or(Value::Null);
                if parsed.get("compaction").is_some() {
                    return ScriptedReply::Sse {
                        status: 400,
                        body: json!({
                            "type": "error",
                            "error": {
                                "type": "invalid_request_error",
                                "message": "compaction parameter is not supported"
                            }
                        })
                        .to_string(),
                    };
                }
                match step.fetch_add(1, Ordering::AcqRel) {
                    0 => ScriptedReply::Sse {
                        status: 200,
                        body: sse_tool_use(
                            "msg_cmp_1",
                            MODEL_SONNET,
                            None,
                            "tu_cmp_1",
                            "Read",
                            &json!({ "file_path": "/tmp/compact.png" }),
                        ),
                    },
                    1 => ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_cmp_2", MODEL_SONNET, "saw_img_cmp", 18_500, 32),
                    },
                    2 => ScriptedReply::Sse {
                        status: 200,
                        body: sse_text(
                            "msg_cmp_3",
                            MODEL_SONNET,
                            "<summary>compacted with image</summary>",
                            18_600,
                            40,
                        ),
                    },
                    _ => ScriptedReply::Sse {
                        status: 200,
                        body: sse_text(
                            &format!("msg_cmp_{idx}"),
                            MODEL_SONNET,
                            "after_cmp",
                            600,
                            20,
                        ),
                    },
                }
            });

            let (agent, _events) = Claude::builder(
                sim_client(Arc::clone(&transport), "http://claude.sim")?,
                MODEL_SONNET,
            )
            .image_elision(ImageElision::FinishedTurns)
            .context_window_tokens(20_000)
            .auto_compact_window_tokens(10_000)
            .tools_factory(move |_| {
                let png = png.clone();
                Ok(ClaudeTools::new().tool_with_context(
                    tool_def("Read", Some("file_path")),
                    move |_input: Value, _inv| {
                        let png = png.clone();
                        async move {
                            Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                json!({
                                    "type": "image",
                                    "source": { "type": "base64", "media_type": "image/png", "data": png }
                                }),
                            ])))
                        }
                    },
                ))
            })
            .build()
            .map_err(|err| format!("build compaction elision agent: {err}"))?;

            run_prompt(&agent, PromptRequest::new(format!("cmp-t1-{seed}"))).await?;
            run_prompt(&agent, PromptRequest::new(format!("cmp-t2-{seed}"))).await?;
            Ok(transport.captured())
        }
    })?;

    let compact_req = wires
        .iter()
        .skip(2)
        .filter_map(|w| parse_wire(&w.body, "cmp_req").ok())
        .find(|v| {
            v.get("compaction").is_none()
                && messages_contain_text(v, &format!("cmp-t1-{seed}"))
                && !messages_contain_text(v, &format!("cmp-t2-{seed}"))
        })
        .ok_or_else(|| {
            format!(
                "image_elision_compaction: did not observe prompt-based compaction request (got {} wires)",
                wires.len()
            )
        })?;

    let (_, tool_imgs, _) = count_wire_media(&compact_req);
    if tool_imgs != 1 {
        return Err(format!(
            "claude_image_elision_includes_request_only: prepare-compact request-only COMPACTION_INSTRUCTIONS moved boundary and elided Turn 1 image (tool_imgs={tool_imgs})"
        ));
    }
    if compact_req.get("cache_control").is_some() {
        return Err("image_elision_compaction: compaction kept top-level cache_control".into());
    }
    let messages = compact_req["messages"]
        .as_array()
        .ok_or("image_elision_compaction: missing messages")?;
    if messages.last().is_some_and(has_cache_marker) {
        return Err("image_elision_compaction: compaction cached the discarded tail".into());
    }
    if total_cache_breakpoints(&compact_req) > 4 {
        return Err(format!(
            "image_elision_compaction: compaction exceeded 4 breakpoints: {}",
            total_cache_breakpoints(&compact_req)
        ));
    }

    record_wires(digest, &wires);
    stats.claude_checks += 1;
    stats.compactions += 1;
    stats.cache_hits += 1;
    Ok(())
}

fn check_incremental_rebuilds(
    seed: u64,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    let clock = Clock::new();
    let png = tiny_png_b64().to_owned();

    let (wires, rebuild_deltas, rewrite_delta) = run_sync(
        seed,
        "image_elision_incremental",
        &clock,
        {
            let clock = Arc::clone(&clock);
            async move {
                let transport = MockTransport::scripted(
                    &clock,
                    vec![
                        ScriptedReply::Sse {
                            status: 200,
                            body: sse_tool_use(
                                "msg_inc_1",
                                MODEL_SONNET,
                                None,
                                "tu_inc_1",
                                "Read",
                                &json!({ "file_path": "/tmp/inc.png" }),
                            ),
                        },
                        ScriptedReply::Sse {
                            status: 200,
                            body: sse_tool_use(
                                "msg_inc_2",
                                MODEL_SONNET,
                                None,
                                "tu_inc_2",
                                "step_tool",
                                &json!({}),
                            ),
                        },
                        ScriptedReply::Sse {
                            status: 200,
                            body: sse_tool_use(
                                "msg_inc_3",
                                MODEL_SONNET,
                                None,
                                "tu_inc_3",
                                "step_tool",
                                &json!({}),
                            ),
                        },
                        ScriptedReply::Sse {
                            status: 200,
                            body: sse_text("msg_inc_4", MODEL_SONNET, "t1_done", 240, 16),
                        },
                        ScriptedReply::Sse {
                            status: 200,
                            body: sse_tool_use(
                                "msg_inc_5",
                                MODEL_SONNET,
                                None,
                                "tu_inc_4",
                                "step_tool",
                                &json!({}),
                            ),
                        },
                        ScriptedReply::Sse {
                            status: 200,
                            body: sse_tool_use(
                                "msg_inc_6",
                                MODEL_SONNET,
                                None,
                                "tu_inc_5",
                                "step_tool",
                                &json!({}),
                            ),
                        },
                        ScriptedReply::Sse {
                            status: 200,
                            body: sse_text("msg_inc_7", MODEL_SONNET, "t2_done", 260, 16),
                        },
                        ScriptedReply::Sse {
                            status: 200,
                            body: sse_text("msg_inc_8", MODEL_SONNET, "t3_done", 280, 16),
                        },
                    ],
                );

                let counters = Arc::new(claude_sim::WireCounters::default());
                let (agent, _events) = claude_sim::track_wire(
                    Claude::builder(
                        sim_client(Arc::clone(&transport), "http://claude.sim")?,
                        MODEL_SONNET,
                    )
                    .image_elision(ImageElision::FinishedTurns)
                    .tools_factory(move |_| {
                        let png = png.clone();
                        Ok(ClaudeTools::new()
                            .tool_with_context(
                                tool_def("Read", Some("file_path")),
                                move |_input: Value, _inv| {
                                    let png = png.clone();
                                    async move {
                                        Ok(ClaudeToolReply::success(ToolResultContent::Blocks(
                                            vec![json!({
                                                "type": "image",
                                                "source": { "type": "base64", "media_type": "image/png", "data": png }
                                            })],
                                        )))
                                    }
                                },
                            )
                            .tool_with_context(
                                tool_def("step_tool", None),
                                |_input: Value, _inv| async {
                                    Ok(ClaudeToolReply::success(ToolResultContent::Text(
                                        "ok".into(),
                                    )))
                                },
                            ))
                    }),
                    Arc::clone(&counters),
                )
                .build()
                .map_err(|err| format!("build incremental agent: {err}"))?;

                let rw_before = counters.elision_rewrites();
                let r0 = counters.wire_rebuilds();
                run_prompt(&agent, PromptRequest::new(format!("inc-t1-{seed}"))).await?;
                let r1 = counters.wire_rebuilds();
                run_prompt(&agent, PromptRequest::new(format!("inc-t2-{seed}"))).await?;
                let r2 = counters.wire_rebuilds();
                run_prompt(&agent, PromptRequest::new(format!("inc-t3-{seed}"))).await?;
                let r3 = counters.wire_rebuilds();
                let rw_after = counters.elision_rewrites();

                Ok((
                    transport.captured(),
                    [r1 - r0, r2 - r1, r3 - r2],
                    rw_after - rw_before,
                ))
            }
        },
    )?;

    if wires.len() != 8 {
        return Err(format!(
            "image_elision_incremental: expected 8 requests, got {}",
            wires.len()
        ));
    }
    if rebuild_deltas[0] != 0 || rebuild_deltas[1] != 0 || rebuild_deltas[2] > 1 {
        return Err(format!(
            "claude_image_elision_rebuilds_every_request: expected rebuild deltas [0, 0, <=1] across same-floor turns and floor drop, got {rebuild_deltas:?}"
        ));
    }
    if rewrite_delta != 1 {
        return Err(format!(
            "image_elision_incremental: expected elided message rewritten once (memoized), got {rewrite_delta}"
        ));
    }

    record_wires(digest, &wires);
    stats.claude_checks += 1;
    stats.cache_hits += 1;
    Ok(())
}

fn check_policy_off_parity(
    seed: u64,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    let clock = Clock::new();
    let png = tiny_png_b64().to_owned();

    let (wires_default, wires_off) = run_sync(seed, "image_elision_off_parity", &clock, {
        let clock = Arc::clone(&clock);
        async move {
            let run_one = |explicit_off: bool| {
                let clock = Arc::clone(&clock);
                let png = png.clone();
                async move {
                    let transport = MockTransport::scripted(
                        &clock,
                        vec![
                            ScriptedReply::Sse {
                                status: 200,
                                body: sse_tool_use(
                                    "msg_off_1",
                                    MODEL_SONNET,
                                    None,
                                    "tu_off_1",
                                    "Read",
                                    &json!({ "file_path": "/tmp/off.png" }),
                                ),
                            },
                            ScriptedReply::Sse {
                                status: 200,
                                body: sse_text("msg_off_2", MODEL_SONNET, "t1_ok", 200, 16),
                            },
                            ScriptedReply::Sse {
                                status: 200,
                                body: sse_text("msg_off_3", MODEL_SONNET, "t2_ok", 220, 16),
                            },
                        ],
                    );
                    let mut builder = Claude::builder(
                        sim_client(Arc::clone(&transport), "http://claude.sim")?,
                        MODEL_SONNET,
                    )
                    .session_id(format!("sim-off-{seed}"))
                    .tools_factory(move |_| {
                        let png = png.clone();
                        Ok(ClaudeTools::new().tool_with_context(
                            tool_def("Read", Some("file_path")),
                            move |_input: Value, _inv| {
                                let png = png.clone();
                                async move {
                                    Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                        json!({
                                            "type": "image",
                                            "source": { "type": "base64", "media_type": "image/png", "data": png }
                                        }),
                                    ])))
                                }
                            },
                        ))
                    });
                    if explicit_off {
                        builder = builder.image_elision(ImageElision::Off);
                    }
                    let (agent, _events) = builder
                        .build()
                        .map_err(|err| format!("build off agent: {err}"))?;
                    run_prompt(&agent, PromptRequest::new(format!("off-t1-{seed}"))).await?;
                    run_prompt(&agent, PromptRequest::new(format!("off-t2-{seed}"))).await?;
                    Ok::<_, String>(transport.captured())
                }
            };
            let a = run_one(false).await?;
            let b = run_one(true).await?;
            Ok((a, b))
        }
    })?;

    if wires_default.len() != 3 || wires_off.len() != 3 {
        return Err(format!(
            "image_elision_off_parity: expected 3 requests each, got {} and {}",
            wires_default.len(),
            wires_off.len()
        ));
    }
    for (idx, (a, b)) in wires_default.iter().zip(&wires_off).enumerate() {
        if a.body != b.body {
            return Err(format!(
                "image_elision_off_parity: default vs explicit Off differed at request {idx}"
            ));
        }
    }
    let w_t2 = parse_wire(&wires_default[2].body, "off_t2")?;
    if count_wire_media(&w_t2).1 != 1
        || messages_contain_text(&w_t2, "omitted after its turn ended")
    {
        return Err(
            "claude_image_elision_off_still_elides: policy Off elided Turn 1 tool image".into(),
        );
    }
    if !message_floor_indices(&w_t2).is_empty() {
        return Err(format!(
            "claude_image_elision_off_still_elides: policy Off emitted unexpected floor {:?}",
            message_floor_indices(&w_t2)
        ));
    }

    record_wires(digest, &wires_default);
    stats.claude_checks += 1;
    stats.cache_hits += 1;
    Ok(())
}

async fn close_gate_turn(log: &GateFactLog, turn_id: &str) -> Result<(), String> {
    let replay = log
        .replay()
        .await
        .map_err(|err| format!("replay gate log before close: {err}"))?;
    let after = replay.facts.last().map_or(0, |(seq, _)| *seq);
    let finished_raw = serde_json::value::to_raw_value(&Value::Null)
        .map_err(|err| format!("finished raw: {err}"))?;
    let fact = Fact::Marker(Marker::Status {
        turn: turn_id.to_owned(),
        status: TurnStatus::Finished {
            last: after + 1,
            outcome: FactOutcome::Completed,
            result: finished_raw,
            cost_usd: None,
        },
    });
    log.append(after, Box::new(move |_, sink| sink.append(fact)))
        .await
        .map_err(|err| format!("append TurnStatus::Finished: {err}"))?;
    log.ack()
        .await
        .map_err(|err| format!("ack gate log after close: {err}"))?;
    Ok(())
}

async fn append_continuation_id(log: &GateFactLog, id: &str) -> Result<(), String> {
    let replay = log
        .replay()
        .await
        .map_err(|err| format!("replay gate log before continuation id: {err}"))?;
    let after = replay.facts.last().map_or(0, |(seq, _)| *seq);
    let fact = Fact::Decision(FactDecision::Id { id: id.to_owned() });
    log.append(after, Box::new(move |_, sink| sink.append(fact)))
        .await
        .map_err(|err| format!("append continuation id: {err}"))?;
    log.ack()
        .await
        .map_err(|err| format!("ack gate log after continuation id: {err}"))?;
    Ok(())
}

pub(crate) fn check_image_elision_spliced(seed: u64, digest: &mut u64) -> Result<(), String> {
    let clock = Clock::new();
    let png = tiny_png_b64().to_owned();
    let session_id = format!("sim-ie-spliced-{seed}");
    let text_session_id = format!("sim-ie-spliced-text-{seed}");

    let (spliced_img_declined, resumed_body, live_body, text_spliced_ok) = run_sync(
        seed,
        "image_elision_spliced",
        &clock,
        {
            let clock = Arc::clone(&clock);
            async move {
                let gates = Arc::new(MemoryGates::new());
                let transport = MockTransport::scripted(
                    &clock,
                    vec![
                        ScriptedReply::Sse {
                            status: 200,
                            body: sse_tool_use(
                                "msg_sp_1",
                                MODEL_SONNET,
                                None,
                                "tu_sp_1",
                                "Read",
                                &json!({ "file_path": "/tmp/spliced.png" }),
                            ),
                        },
                        ScriptedReply::Sse {
                            status: 200,
                            body: sse_text("msg_sp_2", MODEL_SONNET, "t1_done", 200, 16),
                        },
                        ScriptedReply::Sse {
                            status: 200,
                            body: sse_text("msg_sp_3", MODEL_SONNET, "t2_done", 240, 16),
                        },
                    ],
                );
                let tool_names = vec!["Read".to_owned()];

                let sys_blocks = vec![json!({
                    "type": "text",
                    "text": format!("sim spliced system {seed}"),
                    "cache_control": { "type": "ephemeral" }
                })];

                {
                    let facts = gate_facts(&gates, tool_names.clone());
                    let state = DurableSession::open(
                        GateStateStore::new(Arc::clone(&facts)),
                        session_id.clone(),
                    )
                    .await
                    .map_err(|err| format!("open spliced session 1: {err}"))?;
                    let (agent, _events) = Claude::builder(
                        sim_client(Arc::clone(&transport), "http://claude.sim")?,
                        MODEL_SONNET,
                    )
                    .session_id(session_id.clone())
                    .system_blocks(sys_blocks.clone())
                    .image_elision(ImageElision::FinishedTurns)
                    .tools_factory({
                        let png = png.clone();
                        move |_| {
                            let png = png.clone();
                            Ok(ClaudeTools::new().tool_with_context(
                                tool_def("Read", Some("file_path")),
                                move |_input: Value, _inv| {
                                    let png = png.clone();
                                    async move {
                                        Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                            json!({
                                                "type": "image",
                                                "source": { "type": "base64", "media_type": "image/png", "data": png }
                                            }),
                                        ])))
                                    }
                                },
                            ))
                        }
                    })
                    .durability(state)
                    .await
                    .map_err(|err| format!("spliced durability 1: {err}"))?
                    .build()
                    .map_err(|err| format!("build spliced agent 1: {err}"))?;

                    run_prompt(
                        &agent,
                        PromptRequest::new(format!("sp-t1-{seed}")).request_id("sp-t1"),
                    )
                    .await?;
                    clock.sleep(Duration::from_millis(10)).await;
                    let gate_log = facts.log(&session_id);
                    close_gate_turn(&gate_log, "sp-t1").await?;
                    let saved = agent
                        .snapshot(0, 0)
                        .await
                        .map_err(|err| format!("snapshot spliced agent 1: {err}"))?;
                    if !saved {
                        return Err("snapshot spliced agent 1 did not persist".into());
                    }
                    agent
                        .shutdown()
                        .await
                        .map_err(|err| format!("shutdown spliced agent 1: {err}"))?;
                }

                let gate_policy = Policy {
                    codec: Codec::Plain,
                    at_risk: AtRisk::default(),
                    seen: Window::Turns(16),
                    thinking: GateThinkingRetention::Session,
                };
                let cloned_gates = Arc::clone(&gates);
                let store: Arc<dyn GateStore> = cloned_gates;
                let next_prompt = Prompt::new(format!("sp-t2-{seed}"));
                let spliced_res = spliced(
                    Arc::clone(&store),
                    Session::new(session_id.clone()),
                    gate_policy,
                    tool_names.clone(),
                    "turn-2",
                    &next_prompt,
                )
                .await?;
                let spliced_declined = matches!(spliced_res, Resumed::Declined(_));

                let resumed_res = resumed(
                    Arc::clone(&store),
                    Session::new(session_id.clone()),
                    gate_policy,
                    None,
                    &NoEffects,
                    tool_names.clone(),
                    "turn-2",
                    &next_prompt,
                )
                .await?;
                let resumed_body = match resumed_res {
                    Resumed::Rendered { body, .. } => body,
                    Resumed::Declined(reason) => {
                        return Err(format!("resumed() declined unexpectedly: {reason}"));
                    }
                };

                {
                    let facts = gate_facts(&gates, tool_names.clone());
                    let state = DurableSession::open(
                        GateStateStore::new(Arc::clone(&facts)),
                        session_id.clone(),
                    )
                    .await
                    .map_err(|err| format!("open spliced session 2: {err}"))?;
                    let (agent, _events) = Claude::builder(
                        sim_client(Arc::clone(&transport), "http://claude.sim")?,
                        MODEL_SONNET,
                    )
                    .session_id(session_id.clone())
                    .system_blocks(sys_blocks.clone())
                    .image_elision(ImageElision::FinishedTurns)
                    .tools_factory({
                        let png = png.clone();
                        move |_| {
                            let png = png.clone();
                            Ok(ClaudeTools::new().tool_with_context(
                                tool_def("Read", Some("file_path")),
                                move |_input: Value, _inv| {
                                    let png = png.clone();
                                    async move {
                                        Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                            json!({
                                                "type": "image",
                                                "source": { "type": "base64", "media_type": "image/png", "data": png }
                                            }),
                                        ])))
                                    }
                                },
                            ))
                        }
                    })
                    .durability(state)
                    .await
                    .map_err(|err| format!("spliced durability 2: {err}"))?
                    .build()
                    .map_err(|err| format!("build spliced agent 2: {err}"))?;

                    run_prompt(&agent, PromptRequest::new(format!("sp-t2-{seed}"))).await?;
                }

                let captured = transport.captured();
                let live_body = captured
                    .get(2)
                    .ok_or("spliced parity: missing Turn 2 live wire")?
                    .body
                    .clone();

                let text_gates = Arc::new(MemoryGates::new());
                let text_transport = MockTransport::scripted(
                    &clock,
                    vec![ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_spt_1", MODEL_SONNET, "t1_text", 120, 12),
                    }],
                );
                {
                    let facts = gate_facts(&text_gates, Vec::new());
                    let state = DurableSession::open(
                        GateStateStore::new(Arc::clone(&facts)),
                        text_session_id.clone(),
                    )
                    .await
                    .map_err(|err| format!("open text spliced session: {err}"))?;
                    let (agent, _events) = Claude::builder(
                        sim_client(Arc::clone(&text_transport), "http://claude.sim")?,
                        MODEL_SONNET,
                    )
                    .session_id(text_session_id.clone())
                    .system_blocks(sys_blocks)
                    .image_elision(ImageElision::FinishedTurns)
                    .durability(state)
                    .await
                    .map_err(|err| format!("text spliced durability: {err}"))?
                    .build()
                    .map_err(|err| format!("build text spliced agent: {err}"))?;
                    run_prompt(
                        &agent,
                        PromptRequest::new(format!("spt-t1-{seed}")).request_id("spt-t1"),
                    )
                    .await?;
                    clock.sleep(Duration::from_millis(10)).await;
                    let gate_log = facts.log(&text_session_id);
                    close_gate_turn(&gate_log, "spt-t1").await?;
                    let saved = agent
                        .snapshot(0, 0)
                        .await
                        .map_err(|err| format!("snapshot text spliced agent: {err}"))?;
                    if !saved {
                        return Err("snapshot text spliced agent did not persist".into());
                    }
                    agent
                        .shutdown()
                        .await
                        .map_err(|err| format!("shutdown text spliced agent: {err}"))?;
                }
                let cloned_text_gates = Arc::clone(&text_gates);
                let text_store: Arc<dyn GateStore> = cloned_text_gates;
                let text_spliced = spliced(
                    text_store,
                    Session::new(text_session_id),
                    gate_policy,
                    Vec::new(),
                    "turn-2",
                    &Prompt::new(format!("spt-t2-{seed}")),
                )
                .await?;
                let text_spliced_reason = match &text_spliced {
                    Resumed::Rendered { .. } => None,
                    Resumed::Declined(reason) => Some((*reason).to_owned()),
                };

                Ok((
                    spliced_declined,
                    resumed_body,
                    live_body,
                    text_spliced_reason,
                ))
            }
        },
    )?;

    if !spliced_img_declined {
        return Err(
            "claude_image_elision_skips_spliced_decline: try_fast_spliced did not decline when tool-result image lies before boundary"
                .into(),
        );
    }
    if let Some(reason) = text_spliced_ok {
        return Err(format!(
            "image_elision_spliced: text-only session with FinishedTurns unexpectedly declined spliced fast path: {reason}"
        ));
    }
    let w_resumed = parse_wire(&resumed_body, "spliced_resumed")?;
    let w_live = parse_wire(&live_body, "spliced_live")?;
    if count_wire_media(&w_resumed).1 != 0
        || !messages_contain_text(
            &w_resumed,
            "[image omitted after its turn ended: /tmp/spliced.png (tool call tu_sp_1); read the file again for its current contents]",
        )
    {
        return Err("image_elision_spliced: resumed wire did not elide Turn 1 tool image".into());
    }
    if w_resumed["messages"] != w_live["messages"] {
        return Err(format!(
            "image_elision_spliced: resumed messages diverged from cold-resumed live wire:\nresumed={}\nlive={}",
            w_resumed["messages"], w_live["messages"]
        ));
    }

    *digest = fnv(*digest, resumed_body.as_bytes());
    *digest = fnv(*digest, live_body.as_bytes());
    Ok(())
}

fn check_elision_estimates(
    seed: u64,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    use nanocode_sys::base64::STANDARD;
    use nanocode_tool_host::image::{Image, Pixels, encode_png};

    let mut rng = Rng::derive(seed, "image_elision_estimates");
    let rgb = (0..256 * 256 * 3)
        .map(|_| rng.draw().to_le_bytes()[0])
        .collect();
    let image = Image::new(256, 256, Pixels::Rgb8(rgb)).ok_or("invalid estimate image")?;
    let png = STANDARD.encode(encode_png(&image));
    let pdf = STANDARD.encode(
        format!(
            "%PDF-1.4\n1 0 obj << /Type /Pages /Count 2 /Kids [2 0 R 3 0 R] >> endobj\n%{}\n%%EOF",
            "x".repeat(150_000)
        )
        .as_bytes(),
    );

    let tool_msg = Message::tool_results(vec![ContentBlock::tool_result_blocks(
        "tu_est_1",
        vec![
            json!({"type": "text", "text": "x".repeat(4000)}),
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}),
            json!({"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": pdf}}),
        ],
        false,
    )]);
    let base_messages = vec![
        Message::text(Role::User, format!("turn1-{seed}")),
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolUse {
                id: "tu_est_1".to_owned(),
                name: "Read".to_owned(),
                input: json!({ "file_path": "/tmp/est.png" }).into(),
                extra: Default::default(),
            }],
            output_config: None,
        },
        tool_msg,
        Message::text(Role::Assistant, "turn1_done"),
    ];
    let mut ended_messages = base_messages;
    ended_messages.push(Message::text(Role::User, format!("turn2-{seed}")));

    let req_ended = MessagesRequest {
        model: MODEL_OPUS.to_owned(),
        max_tokens: 4096,
        cache_control: None,
        output_config: None,
        speed: None,
        tool_choice: None,
        thinking: None,
        context_management: None,
        compaction: None,
        diagnostics: None,
        system: None,
        messages: ended_messages,
        container: None,
        tools: Vec::new(),
        effort_updates: false,
    };

    let (packed_off, _retain_off) =
        claude_sim::media_history_eliding_for_sim(&req_ended, ImageElision::Off);
    let (packed_elided, _retain_elided) =
        claude_sim::media_history_eliding_for_sim(&req_ended, ImageElision::FinishedTurns);
    let image_visual_tokens = 4784u64;
    if packed_off.saturating_sub(packed_elided) != image_visual_tokens {
        return Err(format!(
            "claude_image_elision_counts_elided_media: packed_off={packed_off} packed_elided={packed_elided} diff={} expected={image_visual_tokens}",
            packed_off.saturating_sub(packed_elided)
        ));
    }

    let fold_clock = Clock::new();
    let (fold_before, fold_after) = run_sync(seed, "image_elision_fold_estimate", &fold_clock, {
        let clock = Arc::clone(&fold_clock);
        let session_id = format!("sim-ie-fold-est-{seed}");
        async move {
            let gates = Arc::new(MemoryGates::new());
            let facts = gate_facts(&gates, vec!["Read".to_owned()]);
            let transport = MockTransport::scripted(
                &clock,
                vec![
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_tool_use(
                            "msg_fest_1",
                            MODEL_OPUS,
                            None,
                            "tu_fest_1",
                            "Read",
                            &json!({ "file_path": "/tmp/est.png" }),
                        ),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_fest_2", MODEL_OPUS, "turn1_done", 240, 16),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_fest_3", MODEL_OPUS, "ok", 260, 12),
                    },
                ],
            );
            let build_est_agent = |facts: &Arc<nanocode_gates::GateFacts>,
                                   transport: &Arc<MockTransport>,
                                   session_id: &str,
                                   png: String,
                                   pdf: String| {
                let facts = Arc::clone(facts);
                let transport = Arc::clone(transport);
                let session_id = session_id.to_owned();
                async move {
                    let state =
                        DurableSession::open(GateStateStore::new(facts), session_id.clone())
                            .await
                            .map_err(|err| format!("open fold est session: {err}"))?;
                    let (agent, _events) = Claude::builder(
                        sim_client(transport, "http://claude.sim")?,
                        MODEL_OPUS,
                    )
                    .session_id(session_id)
                    .image_elision(ImageElision::FinishedTurns)
                    .tools_factory(move |_| {
                        let png = png.clone();
                        let pdf = pdf.clone();
                        Ok(ClaudeTools::new().tool_with_context(
                            tool_def("Read", Some("file_path")),
                            move |_input: Value, _inv| {
                                let png = png.clone();
                                let pdf = pdf.clone();
                                async move {
                                    Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                        json!({"type": "text", "text": "x".repeat(4000)}),
                                        json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}),
                                        json!({"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": pdf}}),
                                    ])))
                                }
                            },
                        ))
                    })
                    .durability(state)
                    .await
                    .map_err(|err| format!("fold est durability: {err}"))?
                    .build()
                    .map_err(|err| format!("build fold est agent: {err}"))?;
                    Ok::<_, String>(agent)
                }
            };

            let agent1 =
                build_est_agent(&facts, &transport, &session_id, png.clone(), pdf.clone()).await?;
            run_prompt(
                &agent1,
                PromptRequest::new(format!("fest-t1-{seed}")).request_id("fest-t1"),
            )
            .await?;
            let gate_log = facts.log(&session_id);
            close_gate_turn(&gate_log, "fest-t1").await?;
            agent1
                .shutdown()
                .await
                .map_err(|err| format!("shutdown fold est agent 1: {err}"))?;

            append_continuation_id(&gate_log, "nanocode:continuation:est-before").await?;
            let agent2 =
                build_est_agent(&facts, &transport, &session_id, png.clone(), pdf.clone()).await?;
            let before = agent2
                .context_budget()
                .await
                .map_err(|err| format!("before context_budget: {err}"))?
                .estimated_input;
            run_prompt(
                &agent2,
                PromptRequest::new(format!("fest-t2-{seed}")).request_id("fest-t2"),
            )
            .await?;
            close_gate_turn(&gate_log, "fest-t2").await?;
            agent2
                .shutdown()
                .await
                .map_err(|err| format!("shutdown fold est agent 2: {err}"))?;

            append_continuation_id(&gate_log, "nanocode:continuation:est-after").await?;
            let agent3 = build_est_agent(&facts, &transport, &session_id, png, pdf).await?;
            let after = agent3
                .context_budget()
                .await
                .map_err(|err| format!("after context_budget: {err}"))?
                .estimated_input;
            agent3
                .shutdown()
                .await
                .map_err(|err| format!("shutdown fold est agent 3: {err}"))?;
            Ok((before, after))
        }
    })?;
    if fold_after + 4000 > fold_before {
        return Err(format!(
            "claude_image_elision_counts_elided_media: fold estimate did not drop across boundary move (before={fold_before}, after={fold_after})"
        ));
    }

    *digest = fnv(*digest, &packed_elided.to_le_bytes());
    *digest = fnv(*digest, &fold_after.to_le_bytes());
    stats.claude_checks += 1;
    Ok(())
}

fn check_identity_mapping_with_dropped_effort_update(
    seed: u64,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    let clock = Clock::new();
    let png = tiny_png_b64().to_owned();
    let model = "claude-haiku-5-5";
    let wires = run_sync(seed, "image_elision_identity_mapping", &clock, {
        let clock = Arc::clone(&clock);
        async move {
            let transport = MockTransport::scripted(
                &clock,
                vec![
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_id_1", model, "t1_ok", 140, 12),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_id_2", model, "t2_ok", 160, 12),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_tool_use(
                            "msg_id_3",
                            model,
                            None,
                            "tu_id_1",
                            "Read",
                            &json!({ "file_path": "/tmp/shifted.png" }),
                        ),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_id_4", model, "t3_ok", 220, 12),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_id_5", model, "t4_ok", 240, 12),
                    },
                ],
            );
            let (agent, _events) = Claude::builder(
                sim_client(Arc::clone(&transport), "http://claude.sim")?,
                model,
            )
            .thinking(Thinking::High)
            .map_err(|err| format!("thinking high: {err}"))?
            .image_elision(ImageElision::FinishedTurns)
            .tools_factory(move |_| {
                let png = png.clone();
                Ok(ClaudeTools::new().tool_with_context(
                    tool_def("Read", Some("file_path")),
                    move |_input: Value, _inv| {
                        let png = png.clone();
                        async move {
                            Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                json!({
                                    "type": "image",
                                    "source": { "type": "base64", "media_type": "image/png", "data": png }
                                }),
                            ])))
                        }
                    },
                ))
            })
            .build()
            .map_err(|err| format!("build identity agent: {err}"))?;

            run_prompt(&agent, PromptRequest::new(format!("id-t1-{seed}"))).await?;
            agent
                .set_thinking(Thinking::Low)
                .await
                .map_err(|err| format!("set_thinking low: {err}"))?;
            run_prompt(&agent, PromptRequest::new(format!("id-t2-{seed}"))).await?;
            agent
                .set_thinking(Thinking::None)
                .await
                .map_err(|err| format!("set_thinking none: {err}"))?;
            run_prompt(&agent, PromptRequest::new(format!("id-t3-{seed}"))).await?;
            run_prompt(&agent, PromptRequest::new(format!("id-t4-{seed}"))).await?;
            Ok(transport.captured())
        }
    })?;

    if wires.len() != 5 {
        return Err(format!(
            "image_elision_identity_mapping: expected 5 requests, got {}",
            wires.len()
        ));
    }
    let w_t3_r2 = parse_wire(&wires[3].body, "id_t3_r2")?;
    let w_t4 = parse_wire(&wires[4].body, "id_t4")?;
    let expected_floor = [5];
    if message_floor_indices(&w_t3_r2) != expected_floor {
        return Err(format!(
            "claude_image_elision_uses_index_lookup: Turn 3 R2 after dropped effort update expected floor at {expected_floor:?}, got {:?}",
            message_floor_indices(&w_t3_r2)
        ));
    }
    let (_, tool_imgs_t4, _) = count_wire_media(&w_t4);
    let placeholder = "[image omitted after its turn ended: /tmp/shifted.png (tool call tu_id_1); read the file again for its current contents]";
    if tool_imgs_t4 != 0 || !messages_contain_text(&w_t4, placeholder) {
        return Err(format!(
            "claude_image_elision_uses_index_lookup: Turn 4 after dropped effort update did not elide tool image by identity (tool_imgs={tool_imgs_t4})"
        ));
    }
    if message_floor_indices(&w_t4) != expected_floor {
        return Err(format!(
            "claude_image_elision_uses_index_lookup: Turn 4 expected floor at {expected_floor:?}, got {:?}",
            message_floor_indices(&w_t4)
        ));
    }
    record_wires(digest, &wires);
    stats.claude_checks += 1;
    stats.cache_hits += 1;
    Ok(())
}

fn check_refusal_recovery_keeps_images(
    seed: u64,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    let clock = Clock::new();
    let png = tiny_png_b64().to_owned();
    let sse_refusal = {
        let start = json!({
            "type": "message_start",
            "message": {
                "id": "msg_ref_2",
                "type": "message",
                "role": "assistant",
                "model": MODEL_SONNET,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": { "input_tokens": 220, "output_tokens": 0 }
            }
        });
        let bstart = json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": { "type": "text", "text": "" }
        });
        let delta = json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": { "type": "text_delta", "text": "partial kept reply" }
        });
        let bstop = json!({ "type": "content_block_stop", "index": 0 });
        let mdelta = json!({
            "type": "message_delta",
            "delta": { "stop_reason": "refusal", "stop_sequence": null },
            "usage": { "output_tokens": 12 }
        });
        let mstop = json!({ "type": "message_stop" });
        format!(
            "event: message_start\ndata: {start}\n\n\
             event: content_block_start\ndata: {bstart}\n\n\
             event: content_block_delta\ndata: {delta}\n\n\
             event: content_block_stop\ndata: {bstop}\n\n\
             event: message_delta\ndata: {mdelta}\n\n\
             event: message_stop\ndata: {mstop}\n\n"
        )
    };

    let wires = run_sync(seed, "image_elision_refusal_recovery", &clock, {
        let clock = Arc::clone(&clock);
        async move {
            let transport = MockTransport::scripted(
                &clock,
                vec![
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_tool_use(
                            "msg_ref_1",
                            MODEL_SONNET,
                            None,
                            "tu_ref_1",
                            "Read",
                            &json!({ "file_path": "/tmp/refusal.png" }),
                        ),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_refusal.clone(),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_refusal,
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_ref_3", MODEL_SONNET, "recovered_reply", 260, 16),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_ref_4", MODEL_SONNET, "turn2_ok", 280, 16),
                    },
                ],
            );
            let (agent, _events) = Claude::builder(
                sim_client(Arc::clone(&transport), "http://claude.sim")?,
                MODEL_SONNET,
            )
            .refusal_continuations(2)
            .image_elision(ImageElision::FinishedTurns)
            .tools_factory(move |_| {
                let png = png.clone();
                Ok(ClaudeTools::new().tool_with_context(
                    tool_def("Read", Some("file_path")),
                    move |_input: Value, _inv| {
                        let png = png.clone();
                        async move {
                            Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                json!({
                                    "type": "image",
                                    "source": { "type": "base64", "media_type": "image/png", "data": png }
                                }),
                            ])))
                        }
                    },
                ))
            })
            .build()
            .map_err(|err| format!("build refusal agent: {err}"))?;

            run_prompt(&agent, PromptRequest::new(format!("ref-t1-{seed}"))).await?;
            run_prompt(&agent, PromptRequest::new(format!("ref-t2-{seed}"))).await?;
            Ok(transport.captured())
        }
    })?;

    if wires.len() != 5 {
        return Err(format!(
            "image_elision_refusal_recovery: expected 5 requests, got {}",
            wires.len()
        ));
    }
    let w_ref1 = parse_wire(&wires[2].body, "ref_cont_1")?;
    let w_ref2 = parse_wire(&wires[3].body, "ref_cont_2")?;
    let w_t2 = parse_wire(&wires[4].body, "ref_t2")?;
    if count_wire_media(&w_ref1).1 != 1 {
        return Err(
            "image_elision_refusal_recovery: first refusal-recovery continuation prematurely elided running turn image"
                .into(),
        );
    }
    if count_wire_media(&w_ref2).1 != 1 {
        return Err(
            "image_elision_refusal_recovery: second refusal-recovery continuation prematurely elided running turn image"
                .into(),
        );
    }
    let placeholder = "[image omitted after its turn ended: /tmp/refusal.png (tool call tu_ref_1); read the file again for its current contents]";
    if count_wire_media(&w_t2).1 != 0 || !messages_contain_text(&w_t2, placeholder) {
        return Err(
            "image_elision_refusal_recovery: Turn 2 after recovered refusal did not elide Turn 1 image"
                .into(),
        );
    }
    record_wires(digest, &wires);
    stats.claude_checks += 1;
    stats.cache_hits += 1;
    Ok(())
}

fn check_index_only_non_resident_elision(
    seed: u64,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    let clock = Clock::new();
    let png = tiny_png_b64().to_owned();
    let session_id = format!("sim-ie-index-only-{seed}");
    let pad = "p".repeat(1200);

    let wires = run_sync(seed, "image_elision_index_only", &clock, {
        let clock = Arc::clone(&clock);
        async move {
            let kv = crate::sqlstore::SimSql::open(seed, &clock);
            let sessions = nanocode::session_store(kv.store())
                .map_err(|err| format!("session store: {err}"))?
                .with_memory_budget(Budget::bounded(16_384));
            sessions
                .register_format(Arc::new(
                    nanocode::claude::durability::ClaudeCheckpointFormat,
                ))
                .map_err(|err| format!("register claude format: {err}"))?;
            let transport = MockTransport::scripted(
                &clock,
                vec![
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_tool_use(
                            "msg_io_1",
                            MODEL_SONNET,
                            None,
                            "tu_io_1",
                            "Read",
                            &json!({ "file_path": "/tmp/index_only.png" }),
                        ),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_io_2", MODEL_SONNET, &format!("r1-{pad}"), 200, 16),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_io_3", MODEL_SONNET, &format!("r2-{pad}"), 240, 16),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_io_4", MODEL_SONNET, &format!("r3-{pad}"), 280, 16),
                    },
                    ScriptedReply::Sse {
                        status: 200,
                        body: sse_text("msg_io_5", MODEL_SONNET, "r4_reopened", 320, 16),
                    },
                ],
            );

            {
                let state = sessions
                    .session(SessionRecord::root(
                        session_id.clone(),
                        nanocode::ModelSelection::Claude(nanocode::ClaudeModel::Sonnet46),
                        None,
                    ))
                    .await
                    .map_err(|err| format!("open index-only session 1: {err}"))?;
                let (agent, _events) = Claude::builder(
                    sim_client(Arc::clone(&transport), "http://claude.sim")?,
                    MODEL_SONNET,
                )
                .session_id(session_id.clone())
                .image_elision(ImageElision::FinishedTurns)
                .tools_factory({
                    let png = png.clone();
                    move |_| {
                        let png = png.clone();
                        Ok(ClaudeTools::new().tool_with_context(
                            tool_def("Read", Some("file_path")),
                            move |_input: Value, _inv| {
                                let png = png.clone();
                                async move {
                                    Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                        json!({
                                            "type": "image",
                                            "source": { "type": "base64", "media_type": "image/png", "data": png }
                                        }),
                                    ])))
                                }
                            },
                        ))
                    }
                })
                .durability(state)
                .await
                .map_err(|err| format!("index-only durability 1: {err}"))?
                .build()
                .map_err(|err| format!("build index-only agent 1: {err}"))?;

                run_prompt(&agent, PromptRequest::new(format!("io-t1-{pad}-{seed}"))).await?;
                run_prompt(&agent, PromptRequest::new(format!("io-t2-{pad}-{seed}"))).await?;
                run_prompt(&agent, PromptRequest::new(format!("io-t3-{pad}-{seed}"))).await?;
                agent
                    .shutdown()
                    .await
                    .map_err(|err| format!("shutdown index-only agent 1: {err}"))?;
            }

            {
                let resumable = sessions
                    .load_resumable_deferred(&session_id)
                    .await
                    .map_err(|err| format!("load resumable index-only session 2: {err}"))?;
                let state = sessions
                    .prepare_resume_resumable(&resumable)
                    .await
                    .map_err(|err| format!("open index-only session 2: {err}"))?;
                let (agent, _events) = Claude::builder(
                    sim_client(Arc::clone(&transport), "http://claude.sim")?,
                    MODEL_SONNET,
                )
                .session_id(session_id)
                .image_elision(ImageElision::FinishedTurns)
                .tools_factory(move |_| {
                    let png = png.clone();
                    Ok(ClaudeTools::new().tool_with_context(
                        tool_def("Read", Some("file_path")),
                        move |_input: Value, _inv| {
                            let png = png.clone();
                            async move {
                                Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                    json!({
                                        "type": "image",
                                        "source": { "type": "base64", "media_type": "image/png", "data": png }
                                    }),
                                ])))
                            }
                        },
                    ))
                })
                .durability(state)
                .await
                .map_err(|err| format!("index-only durability 2: {err}"))?
                .build()
                .map_err(|err| format!("build index-only agent 2: {err}"))?;

                run_prompt(&agent, PromptRequest::new(format!("io-t4-{seed}"))).await?;
                agent
                    .shutdown()
                    .await
                    .map_err(|err| format!("shutdown index-only agent 2: {err}"))?;
            }

            Ok(transport.captured())
        }
    })?;

    if wires.len() != 5 {
        return Err(format!(
            "image_elision_index_only: expected 5 requests, got {}",
            wires.len()
        ));
    }
    let w_t4 = parse_wire(&wires[4].body, "io_t4")?;
    let placeholder = "[image omitted after its turn ended: /tmp/index_only.png (tool call tu_io_1); read the file again for its current contents]";
    if count_wire_media(&w_t4).1 != 0 || !messages_contain_text(&w_t4, placeholder) {
        return Err(
            "image_elision_index_only: cold index-only restore with FinishedTurns failed to elide Turn 1 image"
                .into(),
        );
    }
    record_wires(digest, &wires);
    stats.claude_checks += 1;
    stats.cold_resumes += 1;
    Ok(())
}

fn check_bounded_reopen_elision_loads(
    seed: u64,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    let clock = Clock::new();
    let png = tiny_png_b64().to_owned();
    let session_id = format!("sim-ie-bounded-loads-{seed}");
    let pad = "p".repeat(1200);
    let turns = 20_usize;

    let (wires, plan_loads, wire_loads) = run_sync(seed, "image_elision_bounded_loads", &clock, {
        let clock = Arc::clone(&clock);
        async move {
            let kv = crate::sqlstore::SimSql::open(seed, &clock);
            let sessions = nanocode::session_store(kv.store())
                .map_err(|err| format!("session store: {err}"))?
                .with_memory_budget(Budget::bounded(16_384));
            sessions
                .register_format(Arc::new(
                    nanocode::claude::durability::ClaudeCheckpointFormat,
                ))
                .map_err(|err| format!("register claude format: {err}"))?;
            let mut replies = Vec::with_capacity(turns * 2 + 3);
            for k in 0..turns {
                let path = if k == 0 {
                    "/tmp/early_img.png".to_owned()
                } else if k == turns - 1 {
                    "/tmp/recent_img.png".to_owned()
                } else {
                    format!("/tmp/text_{k}.txt")
                };
                replies.push(ScriptedReply::Sse {
                    status: 200,
                    body: sse_tool_use(
                        &format!("msg_bl_a{k}"),
                        MODEL_SONNET,
                        None,
                        &format!("tu_bl_{k}"),
                        "Read",
                        &json!({ "file_path": path }),
                    ),
                });
                replies.push(ScriptedReply::Sse {
                    status: 200,
                    body: sse_text(
                        &format!("msg_bl_b{k}"),
                        MODEL_SONNET,
                        &format!("r{k}-{pad}"),
                        200,
                        16,
                    ),
                });
            }
            replies.push(ScriptedReply::Sse {
                status: 200,
                body: sse_tool_use(
                    "msg_bl_a20",
                    MODEL_SONNET,
                    None,
                    "tu_bl_20",
                    "Read",
                    &json!({ "file_path": "/tmp/reopen_img.png" }),
                ),
            });
            replies.push(ScriptedReply::Sse {
                status: 200,
                body: sse_text("msg_bl_b20", MODEL_SONNET, "r20_ok", 220, 16),
            });
            replies.push(ScriptedReply::Sse {
                status: 200,
                body: sse_text("msg_bl_b21", MODEL_SONNET, "r21_ok", 240, 16),
            });
            let transport = MockTransport::scripted(&clock, replies);
            let counters = Arc::new(claude_sim::WireCounters::default());
            let req1_plan = Arc::new(std::sync::atomic::AtomicU64::new(u64::MAX));
            let req1_wire = Arc::new(std::sync::atomic::AtomicU64::new(u64::MAX));
            let tools = {
                let png = png.clone();
                let pad = pad.clone();
                let counters = Arc::clone(&counters);
                let req1_plan = Arc::clone(&req1_plan);
                let req1_wire = Arc::clone(&req1_wire);
                move |_| {
                    let png = png.clone();
                    let pad = pad.clone();
                    let counters = Arc::clone(&counters);
                    let req1_plan = Arc::clone(&req1_plan);
                    let req1_wire = Arc::clone(&req1_wire);
                    Ok(ClaudeTools::new().tool_with_context(
                        tool_def("Read", Some("file_path")),
                        move |input: Value, _inv| {
                            let png = png.clone();
                            let pad = pad.clone();
                            let counters = Arc::clone(&counters);
                            let req1_plan = Arc::clone(&req1_plan);
                            let req1_wire = Arc::clone(&req1_wire);
                            async move {
                                let path = input
                                    .get("file_path")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default();
                                if path == "/tmp/reopen_img.png" {
                                    req1_plan.store(
                                        counters.elision_plan_loads(),
                                        std::sync::atomic::Ordering::Release,
                                    );
                                    req1_wire.store(
                                        counters.elision_wire_loads(),
                                        std::sync::atomic::Ordering::Release,
                                    );
                                }
                                if path.ends_with(".png") {
                                    Ok(ClaudeToolReply::success(ToolResultContent::Blocks(vec![
                                        json!({
                                            "type": "image",
                                            "source": { "type": "base64", "media_type": "image/png", "data": png }
                                        }),
                                    ])))
                                } else {
                                    Ok(ClaudeToolReply::success(ToolResultContent::Text(format!(
                                        "plain-{path}-{pad}"
                                    ))))
                                }
                            }
                        },
                    ))
                }
            };

            {
                let state = sessions
                    .session(SessionRecord::root(
                        session_id.clone(),
                        nanocode::ModelSelection::Claude(nanocode::ClaudeModel::Sonnet46),
                        None,
                    ))
                    .await
                    .map_err(|err| format!("open bounded loads 1: {err}"))?;
                let (agent, _events) = Claude::builder(
                    sim_client(Arc::clone(&transport), "http://claude.sim")?,
                    MODEL_SONNET,
                )
                .session_id(session_id.clone())
                .image_elision(ImageElision::FinishedTurns)
                .tools_factory(tools.clone())
                .durability(state)
                .await
                .map_err(|err| format!("bounded loads durability 1: {err}"))?
                .build()
                .map_err(|err| format!("build bounded loads 1: {err}"))?;
                for k in 0..turns {
                    run_prompt(&agent, PromptRequest::new(format!("bl-t{k}-{pad}-{seed}"))).await?;
                }
                agent
                    .shutdown()
                    .await
                    .map_err(|err| format!("shutdown bounded loads 1: {err}"))?;
            }

            let (p0, w0, p1, w1, p2, w2, p3, w3) = {
                let resumable = sessions
                    .load_resumable_deferred(&session_id)
                    .await
                    .map_err(|err| format!("load resumable bounded loads 2: {err}"))?;
                let state = sessions
                    .prepare_resume_resumable(&resumable)
                    .await
                    .map_err(|err| format!("open bounded loads 2: {err}"))?;
                let (agent, _events) = claude_sim::track_wire(
                    Claude::builder(
                        sim_client(Arc::clone(&transport), "http://claude.sim")?,
                        MODEL_SONNET,
                    )
                    .session_id(session_id)
                    .image_elision(ImageElision::FinishedTurns)
                    .tools_factory(tools)
                    .durability(state)
                    .await
                    .map_err(|err| format!("bounded loads durability 2: {err}"))?,
                    Arc::clone(&counters),
                )
                .build()
                .map_err(|err| format!("build bounded loads 2: {err}"))?;

                let p0 = counters.elision_plan_loads();
                let w0 = counters.elision_wire_loads();
                run_prompt(&agent, PromptRequest::new(format!("bl-reopen-t20-{seed}"))).await?;
                let p1 = req1_plan.load(std::sync::atomic::Ordering::Acquire);
                let w1 = req1_wire.load(std::sync::atomic::Ordering::Acquire);
                if p1 == u64::MAX || w1 == u64::MAX {
                    return Err("bounded loads: missing req1 snapshot".to_owned());
                }
                let p2 = counters.elision_plan_loads();
                let w2 = counters.elision_wire_loads();
                run_prompt(&agent, PromptRequest::new(format!("bl-reopen-t21-{seed}"))).await?;
                let p3 = counters.elision_plan_loads();
                let w3 = counters.elision_wire_loads();
                agent
                    .shutdown()
                    .await
                    .map_err(|err| format!("shutdown bounded loads 2: {err}"))?;
                (p0, w0, p1, w1, p2, w2, p3, w3)
            };

            Ok((
                transport.captured(),
                [p1 - p0, p2 - p1, p3 - p2],
                [w1 - w0, w2 - w1, w3 - w2],
            ))
        }
    })?;

    let expected_reqs = turns * 2 + 3;
    if wires.len() != expected_reqs {
        return Err(format!(
            "image_elision_bounded_loads: expected {expected_reqs} requests, got {}",
            wires.len()
        ));
    }
    let w_r1 = parse_wire(&wires[turns * 2].body, "bl_r1")?;
    let w_r2 = parse_wire(&wires[turns * 2 + 1].body, "bl_r2")?;
    let w_r3 = parse_wire(&wires[turns * 2 + 2].body, "bl_r3")?;
    let early_ph = "[image omitted after its turn ended: /tmp/early_img.png (tool call tu_bl_0); read the file again for its current contents]";
    let recent_ph = "[image omitted after its turn ended: /tmp/recent_img.png (tool call tu_bl_19); read the file again for its current contents]";
    let reopen_ph = "[image omitted after its turn ended: /tmp/reopen_img.png (tool call tu_bl_20); read the file again for its current contents]";
    if count_wire_media(&w_r1).1 != 0
        || !messages_contain_text(&w_r1, early_ph)
        || !messages_contain_text(&w_r1, recent_ph)
    {
        return Err(
            "image_elision_bounded_loads: req1 after bounded reopen lost path placeholders for non-resident paired assistants"
                .into(),
        );
    }
    if count_wire_media(&w_r2).1 != 1 || !messages_contain_text(&w_r2, early_ph) {
        return Err(
            "image_elision_bounded_loads: req2 after bounded reopen dropped open-turn image or finished placeholder"
                .into(),
        );
    }
    if count_wire_media(&w_r3).1 != 0
        || !messages_contain_text(&w_r3, early_ph)
        || !messages_contain_text(&w_r3, recent_ph)
        || !messages_contain_text(&w_r3, reopen_ph)
    {
        return Err(
            "image_elision_bounded_loads: req3 after bounded reopen did not elide newly finished image"
                .into(),
        );
    }
    if plan_loads[0] < 1
        || plan_loads[0] > 2
        || plan_loads[1] != 0
        || plan_loads[2] > 1
        || wire_loads[0] > 1
        || wire_loads[1] != 0
        || wire_loads[2] > 1
    {
        return Err(format!(
            "image_elision_bounded_loads: O(history) elision loads on bounded reopen: plan={plan_loads:?} wire={wire_loads:?}"
        ));
    }
    record_wires(digest, &wires);
    stats.claude_checks += 1;
    stats.cold_resumes += 1;
    Ok(())
}

pub(super) fn run(seed: u64, stats: &mut PromptCacheStats, digest: &mut u64) -> Result<(), String> {
    check_boundary_steers_and_notices(seed, stats, digest)?;
    check_floor_choice_and_subscription(seed, stats, digest)?;
    check_request_only_and_compaction(seed, stats, digest)?;
    check_incremental_rebuilds(seed, stats, digest)?;
    check_policy_off_parity(seed, stats, digest)?;
    check_image_elision_spliced(seed, digest)?;
    stats.claude_checks += 1;
    check_elision_estimates(seed, stats, digest)?;
    check_identity_mapping_with_dropped_effort_update(seed, stats, digest)?;
    check_refusal_recovery_keeps_images(seed, stats, digest)?;
    check_index_only_non_resident_elision(seed, stats, digest)?;
    check_bounded_reopen_elision_loads(seed, stats, digest)?;
    Ok(())
}
