use super::telemetry::CallTiming;
use crate::{CacheTtl, StopReason, ToolResultContent};
use nanocode_agent_core::{
    CostStatus, EstimatedUsdCost, TurnUsage, hedge::HedgeOutcome, input::PromptInput,
};
use nanocode_types::preview;
use serde::{Serialize, Serializer, ser::SerializeMap as _};
use serde_json::Value;
use std::borrow::Cow;

#[derive(Serialize)]
pub(super) struct InTurn<'a, T> {
    #[serde(flatten)]
    pub(super) payload: T,
    pub(super) turn_id: &'a str,
}

#[derive(Serialize)]
pub(super) struct InputAccepted<'a> {
    pub(super) session_id: &'a str,
    pub(super) turn_id: &'a str,
    pub(super) item_id: String,
    pub(super) kind: &'static str,
    pub(super) request_id: Option<&'a str>,
    pub(super) input: &'a PromptInput,
}

#[derive(Serialize)]
pub(super) struct RunStarted<'a> {
    pub(super) mode: &'static str,
    pub(super) model: &'a str,
    pub(super) reasoning_mode: &'a str,
    pub(super) effort: &'a str,
    pub(super) transport: &'static str,
    pub(super) orchestration: &'static str,
    pub(super) websocket_url: &'static str,
    pub(super) workspace: &'a str,
    pub(super) instruction_bytes: usize,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub(super) struct RunUsage {
    pub(super) input_tokens: u64,
    pub(super) cached_input_tokens: u64,
    pub(super) cache_write_input_tokens: u64,
    pub(super) output_tokens: u64,
    pub(super) reasoning_output_tokens: u64,
    pub(super) total_tokens: u64,
}

impl From<Option<&TurnUsage>> for RunUsage {
    fn from(usage: Option<&TurnUsage>) -> Self {
        match usage {
            Some(usage) => Self {
                input_tokens: usage.input_tokens(),
                cached_input_tokens: usage.cached_input_tokens(),
                cache_write_input_tokens: usage.cache_write_input_tokens(),
                output_tokens: usage.output_tokens(),
                reasoning_output_tokens: usage.reasoning_output_tokens(),
                total_tokens: usage.total_tokens(),
            },
            None => Self::default(),
        }
    }
}

#[derive(Serialize)]
pub(super) struct RunFinished<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) reason_code: Option<nanocode_types::events::RunFailureReason>,
    pub(super) status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) failure: Option<nanocode_agent_core::events::RunFailure>,
    pub(super) model: &'a str,
    pub(super) reasoning_mode: &'a str,
    pub(super) effort: &'a str,
    pub(super) transport: &'static str,
    pub(super) orchestration: &'static str,
    pub(super) duration_ms: u64,
    pub(super) duration_ns: u64,
    pub(super) usage: RunUsage,
    pub(super) estimated_cost: Option<&'a EstimatedUsdCost>,
    pub(super) cost_usd: Option<f64>,
    pub(super) cost_status: CostStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) rate_limited: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) reset_at: Option<u64>,
}

#[derive(Serialize)]
pub(super) struct ModelCallStarted<'a> {
    pub(super) call_index: u32,
    pub(super) model: &'a str,
    pub(super) context_window: nanocode_agent_core::events::ModelCallContextWindow,
    pub(super) reasoning_mode: &'a str,
    pub(super) effort: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) cache_ttl: Option<CacheTtl>,
}

#[derive(Serialize)]
pub(super) struct ModelCallCompleted<'a> {
    pub(super) call_index: u32,
    pub(super) model: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) reported_model: Option<&'a str>,
    pub(super) response_id: &'a str,
    pub(super) attempt: u32,
    pub(super) connection_generation: u32,
    pub(super) status: StopReason,
    pub(super) duration_ns: u64,
    pub(super) time_to_first_event_ns: u64,
    pub(super) time_to_first_output_ns: Option<u64>,
    pub(super) time_to_dispatch_ns: Option<u64>,
    pub(super) tool_calls: usize,
    pub(super) usage: ModelCallUsage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) billing: Option<nanocode_types::events::ModelCallBilling>,
    pub(super) speed: &'static str,
    pub(super) timing: CallTiming,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) message_thread: Option<MessageThread>,
    #[serde(skip_serializing_if = "HedgeOutcome::unneeded")]
    pub(super) hedge: HedgeOutcome,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub(super) tool_results: &'a [String],
}

#[derive(Serialize)]
pub(super) struct ModelCallUsage {
    pub(super) input_tokens: u64,
    pub(super) input_tokens_details: InputTokensDetails,
    pub(super) output_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) output_tokens_details: Option<OutputTokensDetails>,
    pub(super) total_tokens: u64,
}

impl From<&crate::Usage> for ModelCallUsage {
    fn from(usage: &crate::Usage) -> Self {
        let input_tokens = usage
            .input_tokens
            .saturating_add(usage.cache_read_input_tokens)
            .saturating_add(usage.cache_creation_input_tokens);
        Self {
            input_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: usage.cache_read_input_tokens,
                cache_write_tokens: usage.cache_creation_input_tokens,
            },
            output_tokens: usage.output_tokens,
            output_tokens_details: (usage.reasoning_output_tokens > 0).then_some(
                OutputTokensDetails {
                    reasoning_tokens: usage.reasoning_output_tokens,
                },
            ),
            total_tokens: input_tokens.saturating_add(usage.output_tokens),
        }
    }
}

#[derive(Serialize)]
pub(super) struct OutputTokensDetails {
    pub(super) reasoning_tokens: u64,
}

#[derive(Serialize)]
pub(super) struct InputTokensDetails {
    pub(super) cached_tokens: u64,
    pub(super) cache_write_tokens: u64,
}

#[derive(Serialize)]
pub(super) struct MessageThread {
    pub(super) mode: &'static str,
    pub(super) create_reason: Option<&'static str>,
}

#[derive(Serialize)]
pub(super) struct AssistantMessage<'a> {
    pub(super) model_call_index: u32,
    pub(super) item_id: &'a str,
    pub(super) phase: Option<&'a str>,
    pub(super) text: &'a str,
    pub(super) citations: &'a [Value],
}

/// The value a shared event encodes in place of the value it splices in: a string no event
/// field holds, whose encoding (quotes included) cannot appear inside another string.
const SPLICED: &str = "\0nanocode:spliced\0";

pub(super) fn spliced_arguments() -> Value {
    Value::String(SPLICED.into())
}

pub(super) const fn spliced_placeholder() -> &'static str {
    r#""\u0000nanocode:spliced\u0000""#
}

#[derive(Serialize)]
pub(super) struct ToolCall<'a> {
    pub(super) call_id: &'a str,
    pub(super) tool: &'a str,
    pub(super) arguments: Cow<'a, Value>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) mcp_dispatch: bool,
    pub(super) model_call_index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) parent_call_id: Option<&'a Value>,
}

impl<'a> ToolCall<'a> {
    pub(super) fn nested(
        call_id: &'a str,
        tool: &'a str,
        input: Option<&'a Value>,
        model_call_index: u32,
        parent: &'a Value,
        route: super::NestedToolRoute,
    ) -> Self {
        Self {
            call_id,
            tool,
            mcp_dispatch: route == super::NestedToolRoute::McpDispatch,
            arguments: Cow::Borrowed(input.unwrap_or(&Value::Null)),
            model_call_index,
            parent_call_id: Some(parent),
        }
    }
}

#[derive(Serialize)]
struct Text<T> {
    text: T,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Shown<'a> {
    Text(&'a str),
    ContentBlocks(Vec<Value>),
}

#[derive(Serialize)]
struct CodeSummary<'a> {
    origin_call_id: Option<&'a Value>,
    nested_call_count: usize,
    running: Option<&'a Value>,
}

struct Metadata<'a>(Option<&'a Value>);

impl Serialize for Metadata<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Some(Value::Object(object)) if object.contains_key("_nanocode_code") => {
                let mut map = serializer.serialize_map(Some(object.len()))?;
                for (key, value) in object {
                    let calls = value
                        .get("calls")
                        .and_then(Value::as_array)
                        .filter(|_| key == "_nanocode_code");
                    match calls {
                        Some(calls) => map.serialize_entry(
                            key,
                            &CodeSummary {
                                origin_call_id: value.get("origin_call_id"),
                                nested_call_count: calls.len(),
                                running: value.get("running"),
                            },
                        )?,
                        None => map.serialize_entry(key, value)?,
                    }
                }
                map.end()
            }
            Some(value) if preview::encoded_len(value) > preview::RESULT_BYTES => {
                serializer.serialize_unit()
            }
            Some(value) => preview::event_value(value, false).serialize(serializer),
            None => serializer.serialize_none(),
        }
    }
}

pub(super) fn sanitize_event_blocks(blocks: &[Value], metadata: Option<&Value>) -> Vec<Value> {
    let provider_only = metadata.is_some_and(preview::provider_media);
    blocks
        .iter()
        .map(|block| preview::event_value(block, provider_only).into_owned())
        .collect()
}

#[derive(Serialize)]
pub(super) struct ToolResult<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    truncated: Option<bool>,
    result: Shown<'a>,
    structured_result: Cow<'a, Value>,
    metadata: Metadata<'a>,
    call_id: &'a str,
    tool: &'a str,
    status: &'static str,
    duration_ns: u64,
    started_after_ns: Option<u64>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    refused_before_words: bool,
}

pub(super) struct Call<'a> {
    pub(super) call_id: &'a str,
    pub(super) tool: &'a str,
    pub(super) status: &'static str,
    pub(super) duration_ns: u64,
}

impl<'a> ToolResult<'a> {
    pub(super) fn new(
        call: Call<'a>,
        content: &'a ToolResultContent,
        code_truncated: bool,
        structured_result: Option<&'a Value>,
        metadata: Option<&'a Value>,
    ) -> Self {
        let structured = structured_result.unwrap_or(&Value::Null);
        let (result, text) = match content {
            ToolResultContent::Text(text) => (Shown::Text(text), Some(text.as_str())),
            ToolResultContent::Blocks(blocks) => (
                Shown::ContentBlocks(sanitize_event_blocks(blocks, metadata)),
                None,
            ),
        };
        Self {
            truncated: code_truncated.then_some(true),
            result,
            structured_result: preview::event_structured_result(text, structured),
            metadata: Metadata(metadata),
            call_id: call.call_id,
            tool: call.tool,
            status: call.status,
            duration_ns: call.duration_ns,
            started_after_ns: None,
            refused_before_words: false,
        }
    }

    pub(super) const fn refused_before_words(mut self) -> Self {
        self.refused_before_words = true;
        self
    }
}

#[derive(Serialize)]
pub(super) struct NestedToolResult<'a> {
    result: Text<Cow<'a, Value>>,
    structured_result: Cow<'a, Value>,
    metadata: Option<Cow<'a, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truncated: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    original_bytes: Option<&'a Value>,
    call_id: &'a str,
    tool: &'a str,
    status: &'static str,
    duration_ns: Option<&'a Value>,
    started_after_ns: Option<&'a Value>,
    parent_call_id: &'a Value,
}

impl<'a> NestedToolResult<'a> {
    pub(super) fn new(call_id: &'a str, tool: &'a str, call: &'a Value, parent: &'a Value) -> Self {
        let output = call.get("output");
        let structured = call.get("structured_result").unwrap_or(&Value::Null);
        let metadata = call.get("metadata");
        let host_truncated = call.get("event_truncated").and_then(Value::as_bool) == Some(true);
        let provider_only = metadata.is_some_and(preview::provider_media);
        let result = if output.is_none()
            && call.get("output_from_structured") == Some(&Value::Bool(true))
            && structured.is_object()
        {
            Cow::Owned(Value::String(
                preview::event_value(structured, provider_only).to_string(),
            ))
        } else {
            preview::event_value(output.unwrap_or(&Value::Null), provider_only)
        };
        let sanitized = preview::event_structured_result(result.as_str(), structured);
        let sanitized_metadata = metadata.map(|value| preview::event_value(value, false));
        Self {
            result: Text { text: result },
            structured_result: sanitized,
            metadata: sanitized_metadata
                .filter(|meta| preview::encoded_len(meta) <= preview::RESULT_BYTES),
            truncated: host_truncated.then_some(true),
            original_bytes: call.get("event_original_bytes"),
            call_id,
            tool,
            status: if call.get("success").and_then(Value::as_bool) == Some(true) {
                "completed"
            } else {
                "failed"
            },
            duration_ns: call.get("duration_ns"),
            started_after_ns: call.get("started_after_ns"),
            parent_call_id: parent,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sanitize_event_blocks_redacts_large_base64_images_without_mutating_small_blocks() {
        let payload = "A".repeat(200_000);
        let blocks = vec![
            json!({"type": "text", "text": "screenshot captured"}),
            json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": payload,
                }
            }),
        ];
        let sanitized = sanitize_event_blocks(&blocks, None);
        let encoded = serde_json::to_string(&sanitized).unwrap();
        assert!(
            encoded.len() < 512,
            "expected compact event payload, got {} bytes",
            encoded.len()
        );
        assert!(!encoded.contains("AAAAAAAAAAAA"));
        assert_eq!(sanitized[0]["text"], "screenshot captured");
        assert_eq!(sanitized[1]["source"]["media_type"], "image/png");
        assert_eq!(sanitized[1]["source"]["encoded_bytes"], 200_000);

        let tiny = ToolResultContent::Blocks(vec![json!({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "eHl6"}
        })]);
        let provider = json!({"_nanocode_code": {"provider_media": true}});
        for (tool, metadata) in [
            ("python", None),
            ("exec", None),
            ("Read", None),
            ("python", Some(&provider)),
        ] {
            let stopped = ToolResult::new(
                Call {
                    call_id: "stopped",
                    tool,
                    status: "cancelled",
                    duration_ns: 10,
                },
                &tiny,
                false,
                None,
                metadata,
            );
            let event = serde_json::to_string(&stopped).unwrap();
            assert_eq!(event.contains("eHl6"), metadata.is_none());
        }
    }

    #[test]
    fn sanitize_event_blocks_redacts_large_input_image_data_urls_and_keeps_small_or_non_data() {
        let payload = "A".repeat(200_000);
        let blocks = vec![
            json!({
                "type": "input_image",
                "image_url": format!("data:image/png;base64,{payload}"),
                "detail": "auto",
            }),
            json!({
                "type": "input_image",
                "image_url": "data:image/png;base64,iVBORw0KGgo=",
                "detail": "auto",
            }),
            json!({
                "type": "input_image",
                "image_url": "https://example.com/screenshot.png",
                "detail": "high",
            }),
            json!({
                "type": "input_image",
                "image_url": "nanocode-blob://image/png;abc123",
                "detail": "auto",
            }),
        ];
        let sanitized = sanitize_event_blocks(&blocks, None);
        let encoded = serde_json::to_string(&sanitized).unwrap();
        assert!(encoded.len() < 1024, "got {} bytes", encoded.len());
        assert!(!encoded.contains("AAAAAAAAAAAA"));

        assert_eq!(
            sanitized[0]["image_url"],
            "data:image/png;base64,[omitted base64: 200000 bytes]"
        );
        assert_eq!(sanitized[0]["encoded_bytes"], 200_000);
        assert_eq!(sanitized[0]["detail"], "auto");

        assert_eq!(
            sanitized[1]["image_url"],
            "data:image/png;base64,iVBORw0KGgo="
        );
        assert!(sanitized[1].get("encoded_bytes").is_none());

        assert_eq!(
            sanitized[2]["image_url"],
            "https://example.com/screenshot.png"
        );
        assert!(sanitized[2].get("encoded_bytes").is_none());

        assert_eq!(
            sanitized[3]["image_url"],
            "nanocode-blob://image/png;abc123"
        );
        assert!(sanitized[3].get("encoded_bytes").is_none());

        assert_eq!(
            blocks[0]["image_url"].as_str().unwrap().len(),
            "data:image/png;base64,".len() + 200_000
        );
    }

    #[test]
    fn tool_results_redact_large_images_and_exclude_interrupted_mcp_from_history() {
        #[cfg(not(target_family = "wasm"))]
        interrupted_mcp_stays_live_only();

        let payload = "B".repeat(765_000);
        let data_url = format!("data:image/png;base64,{payload}");

        let content = ToolResultContent::Blocks(vec![json!({
            "type": "input_image",
            "image_url": data_url.clone(),
            "detail": "auto",
        })]);
        let structured = json!({
            "image_url": data_url.clone(),
            "note": "x".repeat(40_000),
        });
        let top = ToolResult::new(
            Call {
                call_id: "call_top",
                tool: "exec",
                status: "completed",
                duration_ns: 10,
            },
            &content,
            false,
            Some(&structured),
            None,
        );
        let top_json = serde_json::to_value(&top).unwrap();
        let top_encoded = serde_json::to_string(&top_json).unwrap();
        assert_eq!(top_json["structured_result"]["note"], structured["note"]);
        assert!(
            top_encoded.len() < structured["note"].as_str().unwrap().len() + 1024,
            "got {} bytes",
            top_encoded.len()
        );
        assert!(!top_encoded.contains("BBBBBBBBBBBB"));
        assert_eq!(
            top_json["result"]["content_blocks"][0]["image_url"],
            "data:image/png;base64,[omitted base64: 765000 bytes]"
        );
        assert_eq!(
            top_json["result"]["content_blocks"][0]["encoded_bytes"],
            765_000
        );
        assert_eq!(
            top_json["structured_result"]["image_url"],
            "data:image/png;base64,[omitted base64: 765000 bytes]"
        );
        assert_eq!(top_json["structured_result"]["encoded_bytes"], 765_000);

        let nested_call = json!({
            "call_id": "nested_1",
            "name": "Read",
            "output": [{
                "type": "input_image",
                "image_url": data_url.clone(),
                "detail": "auto",
            }],
            "structured_result": {
                "content": [{
                    "type": "input_image",
                    "image_url": data_url.clone(),
                    "detail": "auto",
                }]
            },
            "success": true,
            "duration_ns": 5,
            "started_after_ns": 1,
        });
        let parent = json!("call_top");
        let nested = NestedToolResult::new("nested_1", "Read", &nested_call, &parent);
        let nested_json = serde_json::to_value(&nested).unwrap();
        let nested_encoded = serde_json::to_string(&nested_json).unwrap();
        assert!(
            nested_encoded.len() < 1024,
            "got {} bytes",
            nested_encoded.len()
        );
        assert!(!nested_encoded.contains("BBBBBBBBBBBB"));
        assert_eq!(
            nested_json["result"]["text"][0]["image_url"],
            "data:image/png;base64,[omitted base64: 765000 bytes]"
        );
        assert_eq!(nested_json["result"]["text"][0]["encoded_bytes"], 765_000);
        assert_eq!(
            nested_json["structured_result"]["content"][0]["image_url"],
            "data:image/png;base64,[omitted base64: 765000 bytes]"
        );
        assert_eq!(
            nested_json["structured_result"]["content"][0]["encoded_bytes"],
            765_000
        );

        let ToolResultContent::Blocks(ref orig_blocks) = content else {
            unreachable!();
        };
        assert_eq!(orig_blocks[0]["image_url"], data_url);
        assert_eq!(nested_call["output"][0]["image_url"], data_url);
    }

    #[cfg(not(target_family = "wasm"))]
    fn interrupted_mcp_stays_live_only() {
        use super::super::{
            AgentEventKind, AgentEventPublisher, Claude, ClaudeNestedToolUpdate, LiveNestedCalls,
            NestedToolRoute, assemble, test_runtime,
        };
        let runtime = test_runtime();
        let _guard = runtime.enter();
        let client = crate::ClaudeClient::new(
            nanocode_http::Client::new(),
            "http://127.0.0.1:0",
            "fixture",
        );
        let context = nanocode_home::SessionContext::new(
            std::env::temp_dir(),
            Default::default(),
            Vec::new(),
            nanocode_home::SessionShell::Disabled,
            None,
        );
        let builder = Claude::builder(client, "claude-sonnet-4-6", context.into()).headless(true);
        let (state, _agent, _) = assemble::build_inner(builder).unwrap();
        let (events, mut stream) = AgentEventPublisher::channel("turn");
        let mut live = LiveNestedCalls {
            state: &state,
            events: &events,
            model_call_index: 0,
            fallback_parent: "py",
            open: Vec::new(),
            completed: Default::default(),
            unknown: Vec::new(),
        };
        let calls = [
            ("py/code-m1", NestedToolRoute::McpDispatch),
            ("py/code-1", NestedToolRoute::Direct),
        ];
        for (id, route) in calls {
            live.publish((
                ClaudeNestedToolUpdate::Started {
                    call_id: id.into(),
                    name: "mcp__alpha__echo".into(),
                    input: Value::Null,
                },
                route,
            ));
            assert_eq!(stream.try_recv().unwrap().kind, AgentEventKind::ToolCall);
        }
        live.settle_unknown();
        for (id, _) in calls {
            let event = stream.try_recv().unwrap();
            assert_eq!(event.kind, AgentEventKind::ToolResult);
            let payload: Value = event.decode_payload().unwrap();
            assert_eq!(payload["call_id"], id);
            assert_eq!(payload["status"], "unknown");
            assert_eq!(payload["outcome_unknown"], true);
        }
        assert_eq!(
            live.unknown,
            [json!({
                "call_id": "py/code-1", "parent_call_id": "py", "name": "mcp__alpha__echo", "status": "unknown"
            })]
        );
    }

    #[test]
    fn run_finished_populates_usage_and_cost_matching_run_terminal() {
        use nanocode_agent_core::{ReportedTurnUsage, ServiceTier, UsdAmount};
        let cost = EstimatedUsdCost::new(
            UsdAmount::from_nano_usd(5_000_000),
            UsdAmount::from_nano_usd(1_000_000),
            UsdAmount::from_nano_usd(2_340_000),
            UsdAmount::from_nano_usd(4_000_000),
            ServiceTier::Standard,
        );
        let usage = TurnUsage::from_reported(ReportedTurnUsage {
            input_tokens: 1200,
            cached_input_tokens: 300,
            cache_write_input_tokens: 400,
            output_tokens: 250,
            reasoning_output_tokens: 50,
            total_tokens: 2150,
            estimated_cost: Some(cost),
            cost_status: CostStatus::EstimatedFromUsage,
        });
        let finished = RunFinished {
            status: "completed",
            reason_code: None,
            failure: None,
            model: "claude-opus-4-6",
            reasoning_mode: "adaptive",
            effort: "high",
            transport: "messages_sse",
            orchestration: "claude",
            duration_ms: 42,
            duration_ns: 42_000_000,
            usage: RunUsage::from(Some(&usage)),
            estimated_cost: usage.estimated_cost(),
            cost_usd: usage.estimated_cost().map(|cost| cost.amount().as_f64()),
            cost_status: usage.cost_status(),
            rate_limited: None,
            reset_at: None,
        };
        let encoded = serde_json::to_value(&finished).expect("serialize RunFinished");
        assert!(encoded.get("reason_code").is_none());
        assert_eq!(encoded["usage"]["input_tokens"], 1200);
        assert_eq!(encoded["usage"]["cached_input_tokens"], 300);
        assert_eq!(encoded["usage"]["cache_write_input_tokens"], 400);
        assert_eq!(encoded["usage"]["output_tokens"], 250);
        assert_eq!(encoded["usage"]["reasoning_output_tokens"], 50);
        assert_eq!(encoded["usage"]["total_tokens"], 2150);
        assert_eq!(encoded["cost_usd"], 0.01234);
        assert!(encoded["estimated_cost"].is_object());

        let json_str = serde_json::to_string(&finished).expect("serialize RunFinished to string");
        let decoded: nanocode_types::events::RunTerminal =
            serde_json::from_str(&json_str).expect("decode as RunTerminal");
        assert_eq!(
            decoded.metrics.usage.input_tokens, 1200,
            "json={json_str} decoded={decoded:?}"
        );
        assert_eq!(decoded.metrics.usage.cache_write_input_tokens, 400);
        assert_eq!(decoded.metrics.usage.output_tokens, 250);
        assert_eq!(decoded.metrics.usage.total_tokens, 2150);
        assert_eq!(decoded.cost_usd, Some(0.01234));
        assert_eq!(
            decoded.reason_code,
            nanocode_types::events::RunFailureReason::Unknown
        );
    }

    #[test]
    fn terminal_reason_distinguishes_other_from_an_unknown_wire_code()
    -> Result<(), serde_json::Error> {
        use nanocode_types::events::{RunFailureReason, RunTerminal};
        for (code, expected) in [
            ("other", RunFailureReason::Other),
            ("future_code", RunFailureReason::Unknown),
        ] {
            let terminal: RunTerminal = serde_json::from_value(serde_json::json!({
                "status": "failed", "model": "claude", "transport": "messages_sse",
                "orchestration": "claude", "duration_ns": 0, "reason_code": code
            }))?;
            assert_eq!(terminal.reason_code, expected);
        }
        Ok(())
    }
}
