use std::{ops::Range, path::Path, process::ExitCode, sync::Arc, time::Duration};

use nanocode::{
    ClaudeClient, ForkRequest, Nanocode, NanocodeError, PromptRequest, Thinking, Tools,
    antigravity::GoogleBuilder,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    pi::{AnthropicEndpoint, PiBuilder, PiExtract, PiHarness},
};
use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    hosttext::{Host, Render},
    rng::{FNV_OFFSET, fnv},
    steercarry::{epoch, event_stream, json_headers},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000000d1c01";
const FORK: &str = "0190f5a2-7c1e-7000-8000-0000000d1c02";
const BARE_FORK: &str = "0190f5a2-7c1e-7000-8000-0000000d1c03";
const LATEST_FORK: &str = "0190f5a2-7c1e-7000-8000-0000000d1c04";
const PYTHON_ONLY: &str = "0190f5a2-7c1e-7000-8000-0000000d1c05";
const DIRECT_TOOLS: &str = "0190f5a2-7c1e-7000-8000-0000000d1c06";
const OPEN: &str = "0190f5a2-7c1e-7000-8000-0000000d1c07";
const UNSENT: &str = "0190f5a2-7c1e-7000-8000-0000000d1c08";
const BASE_URL: &str = "http://model.sim/v1";
const PI_MODEL: &str = "claude-haiku-5-5";
const GEMINI_MODEL: &str = "gemini-4-neon";
const FIRST: &str = "You keep the ledger.\nPINLINE_A keep entries short.\nAnswer in one word.";
const SECOND: &str = "You keep the ledger.\nPINLINE_B keep entries terse.\nAnswer in one word.";
const THIRD: &str = "You keep the ledger.\nPINLINE_C keep entries dated.\nAnswer in one word.";
const FOURTH: &str = "You keep the ledger.\nPINLINE_D keep entries signed.\nAnswer in one word.";
const FIFTH: &str = "You keep the ledger.\nPINLINE_E keep entries audited.\nAnswer in one word.";
const SIXTH: &str = "You keep the ledger.\nPINLINE_F keep entries indexed.\nAnswer in one word.";
const SEVENTH: &str = "You keep the ledger.\nPINLINE_G keep entries sealed.\nAnswer in one word.";
const QUOTED: &str = "You keep the ledger.\nPINLINE_H keep \"Updated session context (preserving cached system prefix)\" short.\nAnswer in one word.";
const FIRST_MARK: &str = "PINLINE_A";
const SECOND_MARK: &str = "PINLINE_B";
const THIRD_MARK: &str = "PINLINE_C";
const FOURTH_MARK: &str = "PINLINE_D";
const FIFTH_MARK: &str = "PINLINE_E";
const SIXTH_MARK: &str = "PINLINE_F";
const SEVENTH_MARK: &str = "PINLINE_G";
const QUOTED_MARK: &str = "PINLINE_H";
const FINGERPRINT: &str = r#"{"exact_instructions":false,"no_subagents":null,"disable_background_tasks_tool":null,"web_fetch_command":null,"web_search_command":null,"load_project_instructions":false,"load_user_settings":false,"python_only":null,"shell_commands":"background"}"#;
const REPLY: &str = "<summary>done</summary>";
const SUMMARY_CUE: &str = "Your task is to create a detailed summary of the conversation so far";
const CODEX_COMPACTION: &str = "\"type\":\"compaction_trigger\"";
const FILLER: &str = "The ledger lists every entry in order. ";
const PROBE: &str = "ledger_probe";
const AUDIT: &str = "ledger_audit";
const UNDONE: &str = "applies as it is written";
const SUPERSEDED: &str = "This replaces every earlier update";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PromptPinMutation {
    #[default]
    None,
    ClaudePinDropsOnSettings,
    ClaudeSystemDriftSilent,
    ClaudeDriftNoticeRepeats,
    ClaudeQuotedTitleRead,
    CodexPinDropsOnSettings,
    CodexDriftNoticeRepeats,
    GeminiPinDropsOnSettings,
    GeminiDriftNoticeRepeats,
    PiPinDropsOnSettings,
    PiDriftNoticeRepeats,
    ClaudeCompactionKeepsPin,
    CodexCompactionKeepsPin,
    GeminiCompactionKeepsPin,
    PiCompactionKeepsPin,
    ClaudeSettingsChangeKeepsPin,
    CodexSettingsChangeKeepsPin,
    GeminiSettingsChangeKeepsPin,
    PiSettingsChangeKeepsPin,
    FingerprintMapOrder,
    RepinWithoutSettings,
    NoticeSpansEdits,
    ClaudeForkDropsTemplate,
    ClaudeLatestForkDropsTemplate,
    ClaudeSummaryRepins,
    ClaudePlantedBodyUnchecked,
    ClaudeForkForgetsInstructions,
    ClaudeUnsentPromptKept,
    CodexTurnUnchecked,
    CodexUnsentPromptKept,
    CodexRenderedInstructionsForgotten,
    GeminiTurnUnchecked,
    GeminiUnsentPromptKept,
    GeminiForkForgetsInstructions,
    PiForkForgetsInstructions,
    PiTurnUnchecked,
    UndoneInstructionsSilent,
    EarlierNoticeStands,
    StandingNoticeWithdrawn,
    FailedAnswerIgnored,
    ReopenForgetsSource,
    ReopenForgetsText,
}

impl PromptPinMutation {
    pub const ALL: &'static [Self] = &[
        Self::ClaudePinDropsOnSettings,
        Self::ClaudeSystemDriftSilent,
        Self::ClaudeDriftNoticeRepeats,
        Self::ClaudeQuotedTitleRead,
        Self::CodexPinDropsOnSettings,
        Self::CodexDriftNoticeRepeats,
        Self::GeminiPinDropsOnSettings,
        Self::GeminiDriftNoticeRepeats,
        Self::PiPinDropsOnSettings,
        Self::PiDriftNoticeRepeats,
        Self::ClaudeCompactionKeepsPin,
        Self::CodexCompactionKeepsPin,
        Self::GeminiCompactionKeepsPin,
        Self::PiCompactionKeepsPin,
        Self::ClaudeSettingsChangeKeepsPin,
        Self::CodexSettingsChangeKeepsPin,
        Self::GeminiSettingsChangeKeepsPin,
        Self::PiSettingsChangeKeepsPin,
        Self::FingerprintMapOrder,
        Self::RepinWithoutSettings,
        Self::NoticeSpansEdits,
        Self::ClaudeForkDropsTemplate,
        Self::ClaudeLatestForkDropsTemplate,
        Self::ClaudeSummaryRepins,
        Self::ClaudePlantedBodyUnchecked,
        Self::ClaudeForkForgetsInstructions,
        Self::ClaudeUnsentPromptKept,
        Self::CodexTurnUnchecked,
        Self::CodexUnsentPromptKept,
        Self::CodexRenderedInstructionsForgotten,
        Self::GeminiTurnUnchecked,
        Self::GeminiUnsentPromptKept,
        Self::GeminiForkForgetsInstructions,
        Self::PiForkForgetsInstructions,
        Self::PiTurnUnchecked,
        Self::UndoneInstructionsSilent,
        Self::EarlierNoticeStands,
        Self::StandingNoticeWithdrawn,
        Self::FailedAnswerIgnored,
        Self::ReopenForgetsSource,
        Self::ReopenForgetsText,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ClaudePinDropsOnSettings => "claude_pin_drops_on_settings",
            Self::ClaudeSystemDriftSilent => "claude_system_drift_silent",
            Self::ClaudeDriftNoticeRepeats => "claude_drift_notice_repeats",
            Self::ClaudeQuotedTitleRead => "claude_quoted_title_read",
            Self::CodexPinDropsOnSettings => "codex_pin_drops_on_settings",
            Self::CodexDriftNoticeRepeats => "codex_drift_notice_repeats",
            Self::GeminiPinDropsOnSettings => "gemini_pin_drops_on_settings",
            Self::GeminiDriftNoticeRepeats => "gemini_drift_notice_repeats",
            Self::PiPinDropsOnSettings => "pi_pin_drops_on_settings",
            Self::PiDriftNoticeRepeats => "pi_drift_notice_repeats",
            Self::ClaudeCompactionKeepsPin => "claude_compaction_keeps_pin",
            Self::CodexCompactionKeepsPin => "codex_compaction_keeps_pin",
            Self::GeminiCompactionKeepsPin => "gemini_compaction_keeps_pin",
            Self::PiCompactionKeepsPin => "pi_compaction_keeps_pin",
            Self::ClaudeSettingsChangeKeepsPin => "claude_settings_change_keeps_pin",
            Self::CodexSettingsChangeKeepsPin => "codex_settings_change_keeps_pin",
            Self::GeminiSettingsChangeKeepsPin => "gemini_settings_change_keeps_pin",
            Self::PiSettingsChangeKeepsPin => "pi_settings_change_keeps_pin",
            Self::FingerprintMapOrder => "fingerprint_map_order",
            Self::RepinWithoutSettings => "repin_without_settings",
            Self::NoticeSpansEdits => "notice_spans_edits",
            Self::ClaudeForkDropsTemplate => "claude_fork_drops_template",
            Self::ClaudeLatestForkDropsTemplate => "claude_latest_fork_drops_template",
            Self::ClaudeSummaryRepins => "claude_summary_repins",
            Self::ClaudePlantedBodyUnchecked => "claude_planted_body_unchecked",
            Self::ClaudeForkForgetsInstructions => "claude_fork_forgets_instructions",
            Self::ClaudeUnsentPromptKept => "claude_unsent_prompt_kept",
            Self::CodexTurnUnchecked => "codex_turn_unchecked",
            Self::CodexUnsentPromptKept => "codex_unsent_prompt_kept",
            Self::CodexRenderedInstructionsForgotten => "codex_rendered_instructions_forgotten",
            Self::GeminiTurnUnchecked => "gemini_turn_unchecked",
            Self::GeminiUnsentPromptKept => "gemini_unsent_prompt_kept",
            Self::GeminiForkForgetsInstructions => "gemini_fork_forgets_instructions",
            Self::PiForkForgetsInstructions => "pi_fork_forgets_instructions",
            Self::PiTurnUnchecked => "pi_turn_unchecked",
            Self::UndoneInstructionsSilent => "undone_instructions_silent",
            Self::EarlierNoticeStands => "earlier_notice_stands",
            Self::StandingNoticeWithdrawn => "standing_notice_withdrawn",
            Self::FailedAnswerIgnored => "failed_answer_ignored",
            Self::ReopenForgetsSource => "reopen_forgets_source",
            Self::ReopenForgetsText => "reopen_forgets_text",
        }
    }

    pub fn names() -> String {
        Self::ALL
            .iter()
            .map(|entry| entry.name())
            .collect::<Vec<_>>()
            .join("|")
    }

    pub fn parse(raw: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|entry| entry.name() == raw)
    }

    fn apply(self) {
        nanocode::claude::sim::mutate(match self {
            Self::ClaudePinDropsOnSettings => nanocode::claude::sim::Mutation::PinDropsOnSettings,
            Self::ClaudeSystemDriftSilent => nanocode::claude::sim::Mutation::SystemDriftSilent,
            Self::ClaudeDriftNoticeRepeats => nanocode::claude::sim::Mutation::DriftNoticeRepeats,
            Self::ClaudeQuotedTitleRead => nanocode::claude::sim::Mutation::QuotedTitleRead,
            Self::ClaudeCompactionKeepsPin => nanocode::claude::sim::Mutation::CompactionKeepsPin,
            Self::ClaudeSettingsChangeKeepsPin => {
                nanocode::claude::sim::Mutation::SettingsChangeKeepsPin
            }
            Self::ClaudeForkDropsTemplate => nanocode::claude::sim::Mutation::ForkDropsTemplate,
            Self::ClaudeLatestForkDropsTemplate => {
                nanocode::claude::sim::Mutation::LatestForkDropsTemplate
            }
            Self::ClaudeSummaryRepins => nanocode::claude::sim::Mutation::SummaryRepins,
            Self::ClaudeForkForgetsInstructions => {
                nanocode::claude::sim::Mutation::ForkForgetsInstructions
            }
            Self::ClaudeUnsentPromptKept => nanocode::claude::sim::Mutation::UnsentPromptKept,
            _ => nanocode::claude::sim::Mutation::None,
        });
        nanocode_backend_claude_client::sim::mutate(match self {
            Self::ClaudePlantedBodyUnchecked => {
                nanocode_backend_claude_client::sim::Mutation::PlantedBodyUnchecked
            }
            _ => nanocode_backend_claude_client::sim::Mutation::None,
        });
        nanocode_backend_codex::sim::mutate(match self {
            Self::CodexPinDropsOnSettings => {
                nanocode_backend_codex::sim::Mutation::PinDropsOnSettings
            }
            Self::CodexDriftNoticeRepeats => {
                nanocode_backend_codex::sim::Mutation::DriftNoticeRepeats
            }
            Self::CodexCompactionKeepsPin => {
                nanocode_backend_codex::sim::Mutation::CompactionKeepsPin
            }
            Self::CodexSettingsChangeKeepsPin => {
                nanocode_backend_codex::sim::Mutation::SettingsChangeKeepsPin
            }
            Self::CodexTurnUnchecked => nanocode_backend_codex::sim::Mutation::TurnUnchecked,
            Self::CodexUnsentPromptKept => nanocode_backend_codex::sim::Mutation::UnsentPromptKept,
            Self::CodexRenderedInstructionsForgotten => {
                nanocode_backend_codex::sim::Mutation::RenderedInstructionsForgotten
            }
            _ => nanocode_backend_codex::sim::Mutation::None,
        });
        nanocode_backend_antigravity::sim::mutate(match self {
            Self::GeminiPinDropsOnSettings => {
                nanocode_backend_antigravity::sim::Mutation::PinDropsOnSettings
            }
            Self::GeminiDriftNoticeRepeats => {
                nanocode_backend_antigravity::sim::Mutation::DriftNoticeRepeats
            }
            Self::GeminiCompactionKeepsPin => {
                nanocode_backend_antigravity::sim::Mutation::CompactionKeepsPin
            }
            Self::GeminiSettingsChangeKeepsPin => {
                nanocode_backend_antigravity::sim::Mutation::SettingsChangeKeepsPin
            }
            Self::GeminiTurnUnchecked => nanocode_backend_antigravity::sim::Mutation::TurnUnchecked,
            Self::GeminiUnsentPromptKept => {
                nanocode_backend_antigravity::sim::Mutation::UnsentPromptKept
            }
            Self::GeminiForkForgetsInstructions => {
                nanocode_backend_antigravity::sim::Mutation::ForkForgetsInstructions
            }
            _ => nanocode_backend_antigravity::sim::Mutation::None,
        });
        nanocode_backend_pi::sim::mutate(match self {
            Self::PiPinDropsOnSettings => nanocode_backend_pi::sim::Mutation::PinDropsOnSettings,
            Self::PiDriftNoticeRepeats => nanocode_backend_pi::sim::Mutation::DriftNoticeRepeats,
            Self::PiCompactionKeepsPin => nanocode_backend_pi::sim::Mutation::CompactionKeepsPin,
            Self::PiSettingsChangeKeepsPin => {
                nanocode_backend_pi::sim::Mutation::SettingsChangeKeepsPin
            }
            Self::PiForkForgetsInstructions => {
                nanocode_backend_pi::sim::Mutation::ForkForgetsInstructions
            }
            Self::PiTurnUnchecked => nanocode_backend_pi::sim::Mutation::TurnUnchecked,
            _ => nanocode_backend_pi::sim::Mutation::None,
        });
        nanocode_agent_core::backend::sim::mutate(match self {
            Self::FingerprintMapOrder => {
                nanocode_agent_core::backend::sim::Mutation::FingerprintMapOrder
            }
            Self::RepinWithoutSettings => {
                nanocode_agent_core::backend::sim::Mutation::RepinWithoutSettings
            }
            Self::NoticeSpansEdits => nanocode_agent_core::backend::sim::Mutation::NoticeSpansEdits,
            Self::UndoneInstructionsSilent => {
                nanocode_agent_core::backend::sim::Mutation::UndoneInstructionsSilent
            }
            Self::EarlierNoticeStands => {
                nanocode_agent_core::backend::sim::Mutation::EarlierNoticeStands
            }
            Self::StandingNoticeWithdrawn => {
                nanocode_agent_core::backend::sim::Mutation::StandingNoticeWithdrawn
            }
            Self::FailedAnswerIgnored => {
                nanocode_agent_core::backend::sim::Mutation::FailedAnswerIgnored
            }
            Self::ReopenForgetsSource => {
                nanocode_agent_core::backend::sim::Mutation::ReopenForgetsSource
            }
            Self::ReopenForgetsText => {
                nanocode_agent_core::backend::sim::Mutation::ReopenForgetsText
            }
            _ => nanocode_agent_core::backend::sim::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PromptPinStats {
    pub cases: u64,
    pub opens: u64,
    pub notices: u64,
    pub compactions: u64,
    pub repins: u64,
}

impl PromptPinStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.opens += other.opens;
        self.notices += other.notices;
        self.compactions += other.compactions;
        self.repins += other.repins;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Claude,
    Codex,
    Gemini,
    Pi,
}

#[derive(Default)]
struct Wire {
    bodies: Atom<Vec<Value>>,
}

impl Wire {
    fn record(&self, body: &[u8]) {
        let body = serde_json::from_slice::<Value>(body).unwrap_or(Value::Null);
        self.bodies.update(|bodies| bodies.push(body.clone()));
    }

    fn calls(&self) -> usize {
        self.bodies.read(Vec::len)
    }

    fn last(&self) -> Option<Value> {
        self.bodies.read(|bodies| bodies.last().cloned())
    }

    fn summary_differs(&self, live: usize, summary: usize) -> Option<String> {
        self.bodies.read(|bodies| {
            let (Some(live), Some(summary)) = (bodies.get(live), bodies.get(summary)) else {
                return Some("no summary was sent".to_owned());
            };
            if summary["compaction"]["type"] != "summarize"
                && !summary["messages"].to_string().contains(SUMMARY_CUE)
            {
                return Some("the compaction did not start with a summary".to_owned());
            }
            for key in ["model", "system", "tools", "thinking", "output_config"] {
                if live[key] != summary[key] {
                    return Some(format!(
                        "{key}: {}",
                        differ(&live[key].to_string(), &summary[key].to_string())
                    ));
                }
            }
            let (live, sent) = (unmarked(live), unmarked(summary));
            if live.is_empty() || !sent.starts_with(&live) {
                return Some("messages".to_owned());
            }
            (!summary["messages"][live.len() - 1]
                .to_string()
                .contains("cache_control"))
            .then(|| "no cache breakpoint on the last sent message".to_owned())
        })
    }
}

fn unmarked(body: &Value) -> Vec<Value> {
    let mut messages = body["messages"].as_array().cloned().unwrap_or_default();
    for block in messages
        .iter_mut()
        .filter_map(|message| message["content"].as_array_mut())
        .flatten()
        .filter_map(Value::as_object_mut)
    {
        block.remove("cache_control");
    }
    messages
}

fn claude_streamed(sse: String) -> HttpResponse {
    HttpResponse::new(
        nanocode_http::types::StatusCode::OK,
        event_stream(),
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(sse.into_bytes()) },
        )),
    )
}

fn streamed(sse: String) -> nanocode::http::Response {
    nanocode::http::Response::new(
        nanocode_http::types::StatusCode::OK,
        event_stream(),
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(sse.into_bytes()) },
        )),
    )
}

fn anthropic_sse(model: &str) -> String {
    let start = json!({
        "type": "message_start",
        "message": {
            "id": "msg_pin",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {"input_tokens": 100, "output_tokens": 0},
        },
    });
    let block_start = json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}});
    let delta = json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": REPLY}});
    let block_stop = json!({"type": "content_block_stop", "index": 0});
    let message_delta = json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null}, "usage": {"output_tokens": 1}});
    let message_stop = json!({"type": "message_stop"});
    format!(
        "event: message_start\ndata: {start}\n\n\
         event: content_block_start\ndata: {block_start}\n\n\
         event: content_block_delta\ndata: {delta}\n\n\
         event: content_block_stop\ndata: {block_stop}\n\n\
         event: message_delta\ndata: {message_delta}\n\n\
         event: message_stop\ndata: {message_stop}\n\n"
    )
}

fn body_model(body: &[u8]) -> String {
    serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|body| body.get("model").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_default()
}

struct ClaudeWire(Arc<Wire>);

impl HttpTransport for ClaudeWire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let body = request.body.as_bytes().to_vec();
            drop(request);
            self.0.record(&body);
            if serde_json::from_slice::<Value>(&body)
                .is_ok_and(|body| body.get("compaction").is_some())
            {
                return Ok(HttpResponse::new(
                    nanocode_http::types::StatusCode::BAD_REQUEST,
                    json_headers(),
                    Box::pin(nanocode_sync::stream::once(async move {
                        Ok(json!({"type": "error", "error": {"type": "invalid_request_error", "message": "compaction parameter is not supported"}}).to_string().into_bytes())
                    })),
                ));
            }
            Ok(claude_streamed(anthropic_sse(&body_model(&body))))
        })
    }
}

struct PiWire(Arc<Wire>);

impl nanocode::http::Sender for PiWire {
    fn send(
        &self,
        request: nanocode::http::Request,
    ) -> nanocode::http::BoxFuture<'_, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            self.0.record(&body);
            Ok(streamed(anthropic_sse(&body_model(&body))))
        })
    }
}

struct GeminiWire(Arc<Wire>);

impl nanocode::http::Sender for GeminiWire {
    fn send(
        &self,
        request: nanocode::http::Request,
    ) -> nanocode::http::BoxFuture<'_, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            self.0.record(&request.body.collect().await?);
            let chunk = json!({
                "candidates": [{"content": {"role": "model", "parts": [{"text": REPLY}]}, "finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 1, "totalTokenCount": 101},
            });
            Ok(streamed(format!("data: {chunk}\n\n")))
        })
    }
}

struct CodexWire(Arc<Wire>);

impl nanocode::http::Layer for CodexWire {
    fn send<'a>(
        &'a self,
        request: nanocode::http::Request,
        _next: nanocode::http::Next<'a>,
    ) -> nanocode::http::BoxFuture<'a, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            self.0.record(&body);
            let id = format!("resp_pin{}", self.0.calls());
            let item = if String::from_utf8_lossy(&body).contains(CODEX_COMPACTION) {
                json!({"type": "compaction", "id": format!("cmp_{id}"), "encrypted_content": format!("COMPACTED_{id}")})
            } else {
                json!({
                    "type": "message",
                    "id": format!("msg_{id}"),
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": REPLY}],
                })
            };
            let events = [
                json!({"type": "response.created", "response": {"id": id}}),
                json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
                json!({"type": "response.completed", "response": {"id": id, "status": "completed", "output": [], "usage": {"input_tokens": 100, "output_tokens": 1, "total_tokens": 101}}}),
            ];
            let sse: String = events
                .iter()
                .map(|event| {
                    format!(
                        "event: {}\ndata: {event}\n\n",
                        event
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                    )
                })
                .collect();
            Ok(streamed(sse))
        })
    }
}

struct Unused;

impl nanocode::FunctionHandler for Unused {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move { Ok(Value::String("unused".to_owned())) })
    }
}

struct ExternalEffects;

impl nanocode_gates::Tools for ExternalEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

fn facts(backend: Backend, gates: &Arc<MemoryGates>) -> Arc<GateFacts> {
    let extract: Arc<dyn nanocode_gates::Extract> = match backend {
        Backend::Claude => Arc::new(nanocode::claude::durability::ClaudeExtract::new(Vec::new())),
        Backend::Codex => Arc::new(nanocode_backend_codex::durability::CodexExtract::new(
            false,
            Vec::new(),
        )),
        Backend::Gemini => Arc::new(nanocode_backend_antigravity::AntigravityExtract::new(
            Vec::new(),
        )),
        Backend::Pi => Arc::new(PiExtract::new(Vec::new())),
    };
    Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(gates) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract,
        tools: Arc::new(ExternalEffects),
        workspace: None,
    }))
}

fn tools(audit: bool, python: bool) -> Result<Tools, String> {
    let tool = |name: &str, description: &str| {
        nanocode::FunctionTool::new(
            name,
            description,
            json!({"type": "object", "properties": {}}),
            Arc::new(Unused),
        )
    };
    let builder = Tools::builder()
        .without_defaults()
        .tool(tool(PROBE, "Probe the ledger"));
    let builder = match python {
        true => builder.code_mode_host(crate::simpython::SimPythonHost::new()),
        false => builder,
    };
    match audit {
        true => builder.tool(tool(AUDIT, "Audit the ledger")),
        false => builder,
    }
    .build()
    .map_err(|error| format!("tools: {error}"))
}

fn sim_context(settings: nanocode_home::SessionSettings) -> Arc<nanocode_home::SessionContext> {
    Arc::new(nanocode_home::SessionContext::new(
        std::env::temp_dir(),
        settings,
        Vec::new(),
        nanocode_home::SessionShell::Disabled,
        None,
    ))
}

fn runtime(
    harness: &Harness<'_>,
    facts: Arc<GateFacts>,
    instructions: &str,
    audit: bool,
    settings: nanocode_home::SessionSettings,
) -> Result<Nanocode, String> {
    let wire = harness.wire;
    let builder = Nanocode::builder(sim_context(settings))
        .runner_management(false)
        .workspace(harness.workspace)
        .instructions(instructions)
        .tools(tools(audit, harness.python)?)
        .gates(facts);
    match harness.backend {
        Backend::Claude => {
            let client = ClaudeClient::messages_api(
                BASE_URL,
                "sk-sim",
                Duration::from_secs(10),
                Duration::from_secs(600),
            )
            .map_err(|error| format!("claude client: {error}"))?
            .with_transport(ClaudeWire(Arc::clone(wire)));
            builder
                .claude(nanocode::ClaudeHarness::new(client).direct_tools_for(|_| true))
                .build()
        }
        Backend::Codex => {
            let openai = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
                .api_base_url(BASE_URL)
                .transport(nanocode::codex::transport::ResponsesTransport::Https)
                .http_layer(CodexWire(Arc::clone(wire)))
                .model(nanocode::codex::Model::Luna)
                .build()
                .map_err(|error| format!("openai client: {error}"))?;
            builder
                .openai(nanocode::CodexHarness::new(openai).direct_tools_for(|_| true))
                .build()
        }
        Backend::Gemini => builder
            .google(
                nanocode::antigravity::AntigravityHarness::new()
                    .direct_tools_for(|_| true)
                    .endpoint(nanocode::antigravity::Endpoint {
                        base_url: "http://model.sim".to_owned(),
                        auth: nanocode::antigravity::Auth::ApiKey("sim".to_owned()),
                        user_agent: "sim".to_owned(),
                        route: nanocode::antigravity::Route::GeminiApi,
                        notice: None,
                    })
                    .sender(Arc::new(GeminiWire(Arc::clone(wire))))
                    .app_data(std::env::temp_dir().join("nanocode-sim-prompt-pin")),
            )
            .build(),
        Backend::Pi => builder
            .pi(PiHarness::new()
                .anthropic(AnthropicEndpoint {
                    base_url: "https://api.anthropic.com".to_owned(),
                    api_key: Some("sim-key".to_owned()),
                    subscription: false,
                })
                .anthropic_sender(Arc::new(PiWire(Arc::clone(wire))))
                .workspace(harness.workspace))
            .for_backend::<nanocode::pi::Pi>()
            .model(PI_MODEL.to_owned())
            .build(),
    }
    .map_err(|error| format!("runtime build: {error}"))
}

async fn spawn(
    runtime: &Nanocode,
    backend: Backend,
    session: &str,
    thinking: Option<Thinking>,
) -> Result<(nanocode::Agent, nanocode::AgentEvents), NanocodeError> {
    let spawn = runtime.spawn().session_id(session);
    match backend {
        Backend::Claude => {
            let spawn = spawn
                .backend::<nanocode::Claude>()
                .model(nanocode::ClaudeModel::Haiku55);
            match thinking {
                Some(thinking) => spawn.thinking(thinking),
                None => spawn,
            }
            .build()
            .await
        }
        Backend::Codex => {
            spawn
                .backend::<nanocode::Codex>()
                .model(nanocode::codex::Model::Luna)
                .build()
                .await
        }
        Backend::Gemini => {
            spawn
                .backend::<crate::antigravitydurable::Gemini>()
                .model(GEMINI_MODEL)
                .build()
                .await
        }
        Backend::Pi => spawn.build().await,
    }
}

struct Sent {
    prefix: String,
    conversation: String,
    key: Option<Value>,
}

fn split(backend: Backend, body: &Value) -> Sent {
    let body = body.get("request").unwrap_or(body);
    let (prefix, conversation) = match backend {
        Backend::Claude | Backend::Pi => (
            json!([body["system"], body["tools"]]),
            body["messages"].clone(),
        ),
        Backend::Gemini => (
            json!([body["systemInstruction"], body["tools"]]),
            body["contents"].clone(),
        ),
        Backend::Codex => {
            let input = body["input"].as_array().cloned().unwrap_or_default();
            let head = input
                .iter()
                .take_while(|item| {
                    item["type"] == "additional_tools"
                        || item["id"].as_str().is_some_and(|id| id.starts_with("msg"))
                            && item["role"] == "developer"
                            && !item.to_string().contains("Updated session context")
                })
                .count()
                .min(2);
            (
                json!([body["instructions"], body["tools"], input[..head]]),
                Value::Array(input[head..].to_vec()),
            )
        }
    };
    let key = match backend {
        Backend::Claude | Backend::Pi => None,
        Backend::Gemini => Some(body["labels"]["cascade_id"].clone()),
        Backend::Codex => Some(body["prompt_cache_key"].clone()),
    };
    Sent {
        prefix: prefix.to_string(),
        conversation: conversation.to_string(),
        key,
    }
}

fn differ(left: &str, right: &str) -> String {
    let at = left
        .bytes()
        .zip(right.bytes())
        .take_while(|(left, right)| left == right)
        .count();
    let window = |text: &str| {
        text.get(at.saturating_sub(40)..(at + 80).min(text.len()))
            .unwrap_or_default()
            .to_owned()
    };
    format!(
        "lengths {} vs {}, first difference at byte {at}: {:?} vs {:?}",
        left.len(),
        right.len(),
        window(left),
        window(right)
    )
}

struct Ran {
    wrong: Vec<String>,
    opens: u64,
    notices: u64,
    compactions: u64,
    repins: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Compaction {
    No,
    NoLong,
    Manual,
    InTurn,
}

struct Harness<'a> {
    backend: Backend,
    wire: &'a Arc<Wire>,
    gates: &'a Arc<MemoryGates>,
    session: &'a str,
    workspace: &'a Path,
    thinking: Option<Thinking>,
    python: bool,
}

impl Harness<'_> {
    async fn fork(&self, request: ForkRequest, child: &str) -> Result<(), String> {
        let facts = facts(self.backend, self.gates);
        let runtime = runtime(
            self,
            Arc::clone(&facts),
            SIXTH,
            true,
            nanocode_home::SessionSettings::default(),
        )?;
        let (agent, events) = spawn(&runtime, self.backend, self.session, self.thinking)
            .await
            .map_err(|error| format!("open the source of {child}: {error}"))?;
        drop(events);
        let (forked, events) = agent
            .fork(request.session_id(child))
            .await
            .map_err(|error| format!("fork {child}: {error}"))?;
        drop(events);
        forked
            .flush()
            .await
            .map_err(|error| format!("flush {child}: {error}"))?;
        facts
            .log(child)
            .ack()
            .await
            .map_err(|error| format!("ack {child}: {error}"))?;
        for agent in [forked, agent] {
            agent
                .shutdown()
                .await
                .map_err(|error| format!("shutdown around {child}: {error}"))?;
        }
        runtime
            .shutdown()
            .await
            .map_err(|error| format!("shutdown runtime: {error}"))
    }

    async fn turn(
        &self,
        instructions: &str,
        audit: bool,
        index: usize,
        compaction: Compaction,
        settings: nanocode_home::SessionSettings,
    ) -> Result<Sent, String> {
        let (backend, wire, gates) = (self.backend, self.wire, self.gates);
        let facts = facts(backend, gates);
        let runtime = runtime(self, Arc::clone(&facts), instructions, audit, settings)?;
        let (agent, events) = spawn(&runtime, backend, self.session, self.thinking)
            .await
            .map_err(|error| format!("open {index}: {error}"))?;
        drop(events);
        if index == 0 {
            facts
                .log(self.session)
                .claim()
                .await
                .map_err(|error| format!("claim: {error}"))?;
        }
        let from = wire.calls();
        let mut asked = format!("turn {index}");
        let text = match compaction {
            Compaction::No => format!("turn {index}"),
            Compaction::NoLong => format!("turn {index} {}", FILLER.repeat(4_000)),
            Compaction::Manual => {
                agent
                    .compact_with_result(None)
                    .await
                    .map_err(|error| format!("compact before turn {index}: {error}"))?
                    .ok_or_else(|| {
                        format!("compact before turn {index} found nothing to compact")
                    })?;
                format!("turn {index}")
            }
            Compaction::InTurn => {
                agent
                    .set_auto_compact_token_limit(Some(1))
                    .await
                    .map_err(|error| format!("trigger for turn {index}: {error}"))?;
                format!("turn {index} {}", FILLER.repeat(4_000))
            }
        };
        agent
            .prompt(PromptRequest::new(text).request_id(format!("pin-{index}")))
            .await
            .map_err(|error| format!("turn {index}: {error}"))?
            .result()
            .await
            .map_err(|error| format!("turn {index} result: {error}"))?;
        if let Some(ticket) = agent
            .open_compaction()
            .map_err(|error| format!("compaction of turn {index}: {error}"))?
        {
            ticket.receipt().await;
        }
        let installed = agent
            .last_compaction()
            .map_err(|error| format!("compaction of turn {index}: {error}"))?
            .is_some();
        if compaction == Compaction::InTurn && installed {
            agent
                .set_auto_compact_token_limit(None)
                .await
                .map_err(|error| format!("trigger after turn {index}: {error}"))?;
            asked = format!("after {index}");
            agent
                .prompt(PromptRequest::new(asked.clone()).request_id(format!("pin-{index}-after")))
                .await
                .map_err(|error| format!("turn after {index}: {error}"))?
                .result()
                .await
                .map_err(|error| format!("turn after {index} result: {error}"))?;
        }
        let calls = wire.calls() - from;
        match compaction {
            Compaction::No | Compaction::NoLong if calls != 1 => {
                return Err(format!("turn {index} made {calls} model calls, not 1"));
            }
            Compaction::Manual | Compaction::InTurn if calls < 2 => {
                return Err(format!(
                    "turn {index} made {calls} model calls, fewer than a compaction and a reply"
                ));
            }
            _ => {}
        }
        let body = wire
            .last()
            .ok_or_else(|| format!("turn {index} sent nothing"))?;
        let sent = split(backend, &body);
        if !sent.conversation.contains(&asked) {
            return Err(format!(
                "the last request of turn {index} does not carry its prompt"
            ));
        }
        agent
            .flush()
            .await
            .map_err(|error| format!("flush: {error}"))?;
        facts
            .log(self.session)
            .ack()
            .await
            .map_err(|error| format!("ack: {error}"))?;
        agent
            .shutdown()
            .await
            .map_err(|error| format!("shutdown agent: {error}"))?;
        runtime
            .shutdown()
            .await
            .map_err(|error| format!("shutdown runtime: {error}"))?;
        Ok(sent)
    }
}

struct Open<'a> {
    harness: &'a Harness<'a>,
    runtime: Nanocode,
    agent: nanocode::Agent,
    facts: Arc<GateFacts>,
    host: Host,
}

impl<'a> Open<'a> {
    async fn new(harness: &'a Harness<'a>, instructions: &str) -> Result<Self, String> {
        let facts = facts(harness.backend, harness.gates);
        let runtime = runtime(
            harness,
            Arc::clone(&facts),
            instructions,
            false,
            settings(false),
        )?;
        let (agent, events) = spawn(&runtime, harness.backend, harness.session, None)
            .await
            .map_err(|error| format!("open {instructions:?}: {error}"))?;
        drop(events);
        Ok(Self {
            host: Host::of(&agent, instructions)?,
            harness,
            runtime,
            agent,
            facts,
        })
    }

    async fn claimed(self) -> Result<Self, String> {
        self.facts
            .log(self.harness.session)
            .claim()
            .await
            .map_err(|error| format!("claim: {error}"))?;
        Ok(self)
    }

    async fn ask(&self, agent: &nanocode::Agent, index: usize) -> Result<Sent, String> {
        let asked = format!("open turn {index}.");
        agent
            .prompt(PromptRequest::new(asked.clone()).request_id(format!("open-{index}")))
            .await
            .map_err(|error| format!("{asked} {error}"))?
            .result()
            .await
            .map_err(|error| format!("{asked} result: {error}"))?;
        let body = self
            .harness
            .wire
            .last()
            .ok_or_else(|| format!("{asked} sent nothing"))?;
        let sent = split(self.harness.backend, &body);
        match sent.conversation.contains(&asked) {
            true => Ok(sent),
            false => Err(format!("the last request does not carry {asked}")),
        }
    }

    async fn close(self) -> Result<(), String> {
        self.agent
            .flush()
            .await
            .map_err(|error| format!("flush: {error}"))?;
        self.facts
            .log(self.harness.session)
            .ack()
            .await
            .map_err(|error| format!("ack: {error}"))?;
        self.agent
            .shutdown()
            .await
            .map_err(|error| format!("shutdown agent: {error}"))?;
        self.runtime
            .shutdown()
            .await
            .map_err(|error| format!("shutdown runtime: {error}"))
    }
}

fn told(sent: &Sent) -> [usize; 3] {
    [
        nanocode_agent_core::INSTRUCTIONS_CHANGED,
        SUPERSEDED,
        UNDONE,
    ]
    .map(|text| sent.conversation.matches(text).count())
}

async fn edited_open(harness: &Harness<'_>, ran: &mut Ran) -> Result<(), String> {
    let unsent = Harness {
        session: UNSENT,
        workspace: Path::new("."),
        ..*harness
    };
    let open = Open::new(&unsent, FIRST).await?.claimed().await?;
    open.agent
        .preconnect()
        .await
        .map_err(|error| format!("preconnect: {error}"))?;
    open.host.edit(SECOND);
    let sent = open.ask(&open.agent, 0).await?;
    if !sent.prefix.contains(SECOND_MARK) || told(&sent) != [0, 0, 0] {
        ran.wrong.push(format!(
            "instructions set before the first request sent {:?} notices beside {}",
            told(&sent),
            sent.prefix
        ));
    }
    open.close().await?;

    let harness = Harness {
        session: OPEN,
        ..*harness
    };
    let mut expect = |what: &str, sent: &Sent, prefix: &Sent, mark: &str, notices: [usize; 3]| {
        if sent.prefix != prefix.prefix {
            ran.wrong.push(format!(
                "{what} rebuilt the cached prefix: {}",
                differ(&prefix.prefix, &sent.prefix)
            ));
        }
        if told(sent) != notices || !sent.conversation.contains(mark) {
            ran.wrong.push(format!(
                "{what} left {:?} changes, superseding and undone notices, not {notices:?} with {mark}",
                told(sent)
            ));
        }
    };
    let open = Open::new(&harness, FIRST).await?.claimed().await?;
    let first = open.ask(&open.agent, 0).await?;
    open.host.edit(FIRST);
    let sent = open.ask(&open.agent, 1).await?;
    expect("the opening text again", &sent, &first, "", [0, 0, 0]);
    open.host.edit(THIRD);
    open.host.edit(SECOND);
    let sent = open.ask(&open.agent, 2).await?;
    expect("a first edit", &sent, &first, SECOND_MARK, [1, 0, 0]);
    open.host.edit(SECOND);
    let sent = open.ask(&open.agent, 3).await?;
    expect("the same edit again", &sent, &first, SECOND_MARK, [1, 0, 0]);
    open.host.edit(THIRD);
    for index in [4, 12] {
        let sent = open.ask(&open.agent, index).await?;
        expect("a second edit", &sent, &first, THIRD_MARK, [2, 1, 0]);
    }
    open.host.edit(FIRST);
    for index in [5, 6] {
        let sent = open.ask(&open.agent, index).await?;
        expect("an undone edit", &sent, &first, THIRD_MARK, [3, 2, 1]);
    }
    open.host.edit(FOURTH);
    let sent = open.ask(&open.agent, 7).await?;
    expect(
        "an edit after an undone one",
        &sent,
        &first,
        FOURTH_MARK,
        [4, 3, 1],
    );
    let (child, events) = open
        .agent
        .fork(ForkRequest::latest().transient())
        .await
        .map_err(|error| format!("fork: {error}"))?;
    drop(events);
    let asks = open.host.turns();
    let sent = open.ask(&child, 8).await?;
    expect("a fork", &sent, &first, FOURTH_MARK, [4, 3, 1]);
    if open.host.turns() != asks {
        return Err("a transient fork asked the host for its instructions".to_owned());
    }
    child
        .shutdown()
        .await
        .map_err(|error| format!("shutdown the fork: {error}"))?;
    open.host.edit(FIFTH);
    open.agent
        .reopen()
        .await
        .map_err(|error| format!("reopen in place: {error}"))?;
    let sent = open.ask(&open.agent, 9).await?;
    expect(
        "an edit before a reopen in place",
        &sent,
        &first,
        FIFTH_MARK,
        [5, 4, 1],
    );
    open.agent
        .reopen()
        .await
        .map_err(|error| format!("reopen after a told edit: {error}"))?;
    let (child, events) = open
        .agent
        .fork(ForkRequest::latest().transient())
        .await
        .map_err(|error| format!("fork after a reopen in place: {error}"))?;
    drop(events);
    let sent = open.ask(&child, 12).await?;
    expect(
        "a fork after a reopen in place",
        &sent,
        &first,
        FIFTH_MARK,
        [5, 4, 1],
    );
    child
        .shutdown()
        .await
        .map_err(|error| format!("shutdown the second fork: {error}"))?;
    let calls = harness.wire.calls();
    open.host.fail(true);
    if open.ask(&open.agent, 14).await.is_ok() {
        return Err("a turn ran though the host could not answer".to_owned());
    }
    open.host.fail(false);
    let held = Render::held(FIFTH);
    open.host.answer_turn(&held);
    let request = PromptRequest::new("open turn 15.").request_id("open-15");
    let stopped = open
        .agent
        .prompt(request)
        .await
        .map_err(|error| format!("a turn to stop: {error}"))?;
    held.asked().await;
    stopped
        .cancel()
        .await
        .map_err(|error| format!("stop a turn that waits for the host: {error}"))?;
    if !matches!(stopped.result().await, Err(NanocodeError::TurnCancelled)) {
        return Err("a turn stopped beside the host's answer did not end cancelled".to_owned());
    }
    if harness.wire.calls() != calls {
        return Err("a turn without the host's answer sent a request".to_owned());
    }
    held.answer();
    let sent = open.ask(&open.agent, 16).await?;
    expect(
        "a turn after a failed and a stopped one",
        &sent,
        &first,
        FIFTH_MARK,
        [5, 4, 1],
    );
    open.host.edit(SIXTH);
    open.close().await?;

    let open = Open::new(&harness, SIXTH).await?;
    let sent = open.ask(&open.agent, 10).await?;
    expect(
        "an edit before a reopen",
        &sent,
        &first,
        SIXTH_MARK,
        [6, 5, 1],
    );
    open.close().await?;
    let open = Open::new(&harness, FIRST).await?;
    let sent = open.ask(&open.agent, 11).await?;
    expect(
        "an edit undone at a reopen",
        &sent,
        &first,
        SIXTH_MARK,
        [7, 6, 2],
    );
    open.host.edit(SEVENTH);
    open.agent
        .compact_with_result(None)
        .await
        .map_err(|error| format!("compact: {error}"))?
        .ok_or("the open session held nothing to compact")?;
    let compacted = open.ask(&open.agent, 13).await?;
    if !compacted.prefix.contains(SEVENTH_MARK) || compacted.conversation.contains(SEVENTH_MARK) {
        ran.wrong.push(format!(
            "a compaction after an edit pinned {}",
            compacted.prefix
        ));
    }
    open.host.edit(QUOTED);
    for index in [17, 18] {
        let sent = open.ask(&open.agent, index).await?;
        let told = sent.conversation.matches(QUOTED_MARK).count();
        if told != 1 {
            ran.wrong.push(format!(
                "an edit that quotes a notice's title was told {told} times by turn {index}"
            ));
        }
    }
    open.close().await
}

const EDITS: [(&str, &str); 6] = [
    ("head\nold\ntail", "head\nnew\ntail"),
    ("head\nkept\ntail", "head\nabove\nkept\nbelow\ntail"),
    ("head\ntail", "head\nadded\ntail"),
    ("head\nremoved\ntail", "head\ntail"),
    ("old", "new\ntext"),
    ("same\nhead\nsame", "head\nsame"),
];

fn kept_notices(wrong: &mut Vec<String>) {
    let told = |pinned: &str, live: &str, notice: Option<&str>| {
        nanocode_agent_core::instructions_changed((pinned, live), Some(live), notice)
    };
    for (before, after) in EDITS {
        let notice = told(before, after, None);
        let undone = told(before, before, notice.as_deref());
        if notice.is_none() || !undone.as_deref().is_some_and(|text| text.contains(UNDONE)) {
            wrong.push(format!("{before:?} after {notice:?} is told {undone:?}"));
        }
        for (pinned, live, last) in [
            (before, before, &None),
            (before, after, &notice),
            (after, after, &notice),
            (before, before, &undone),
        ] {
            let again = told(pinned, live, last.as_deref());
            if again.is_some() {
                wrong.push(format!(
                    "{live:?} over {pinned:?} after {last:?} is told {again:?}"
                ));
            }
        }
        let old = notice
            .as_deref()
            .and_then(|notice| notice.split_once("\n\nSession context version: "))
            .map(|(old, _)| old);
        if told(before, after, old).is_some() {
            wrong.push(format!("{old:?}, told by an older build, is told again"));
        }
    }
}

fn settings(user: bool) -> nanocode_home::SessionSettings {
    nanocode_home::SessionSettings {
        load_project_instructions: Some(false),
        load_user_settings: user.then_some(false),
        ..nanocode_home::SessionSettings::default()
    }
}

async fn run(backend: Backend, wire: &Arc<Wire>) -> Result<Ran, String> {
    let gates = Arc::new(MemoryGates::new());
    let workspace = std::env::temp_dir();
    let harness = Harness {
        backend,
        wire,
        gates: &gates,
        session: SESSION,
        workspace: &workspace,
        thinking: None,
        python: false,
    };
    let mut ran = Ran {
        wrong: Vec::new(),
        opens: 0,
        notices: 0,
        compactions: 0,
        repins: 0,
    };
    edited_open(&harness, &mut ran).await?;
    let first = harness
        .turn(FIRST, false, 0, Compaction::No, settings(false))
        .await?;
    ran.opens += 1;
    if !first.prefix.contains(FIRST_MARK) {
        ran.wrong
            .push("turn 0 prefix does not carry the instructions".to_owned());
    }
    for index in [1, 2] {
        let sent = harness
            .turn(SECOND, false, index, Compaction::No, settings(false))
            .await?;
        ran.opens += 1;
        if sent.prefix != first.prefix {
            ran.wrong.push(format!(
                "turn {index} reopened with changed instructions and rebuilt the pinned prefix: {}",
                differ(&first.prefix, &sent.prefix)
            ));
        }
        let notices = sent.conversation.matches(SECOND_MARK).count();
        if notices != 1 {
            let seen = sent
                .conversation
                .match_indices(SECOND_MARK)
                .map(|(at, _)| {
                    sent.conversation
                        .get(at.saturating_sub(300)..(at + 40).min(sent.conversation.len()))
                        .unwrap_or_default()
                        .to_owned()
                })
                .collect::<Vec<_>>();
            ran.wrong.push(format!(
                "turn {index} carries {notices} notices of the changed line, not 1: {seen:?}"
            ));
        }
        if sent.conversation.contains(FIRST_MARK) && !sent.conversation.contains(SECOND_MARK) {
            ran.wrong
                .push(format!("turn {index} notice omits the changed line"));
        }
        ran.notices += notices as u64;
    }
    let sent = harness
        .turn(SECOND, true, 3, Compaction::No, settings(false))
        .await?;
    ran.opens += 1;
    match backend {
        Backend::Claude => {
            if !sent.conversation.contains(AUDIT) && !sent.prefix.contains(AUDIT) {
                ran.wrong
                    .push("turn 3 added a tool that no request offers".to_owned());
            }
        }
        _ => {
            if sent.prefix != first.prefix {
                ran.wrong.push(format!(
                    "turn 3 reopened with an added tool and rebuilt the pinned prefix: {}",
                    differ(&first.prefix, &sent.prefix)
                ));
            }
            let notices = sent.conversation.matches(SECOND_MARK).count();
            if notices != 1 {
                ran.wrong.push(format!(
                    "turn 3 carries {notices} notices of the changed line, not the 1 delivered before"
                ));
            }
        }
    }
    let mut last = None;
    for (index, instructions, mark, old, compaction) in [
        (4, THIRD, THIRD_MARK, SECOND_MARK, Compaction::Manual),
        (6, FOURTH, FOURTH_MARK, THIRD_MARK, Compaction::InTurn),
    ] {
        let compacted = harness
            .turn(instructions, true, index, compaction, settings(false))
            .await?;
        ran.opens += 1;
        let wrong = ran.wrong.len();
        if !compacted.prefix.contains(mark) || compacted.prefix.contains(old) {
            ran.wrong.push(format!(
                "turn {index} compacted under changed instructions and kept the old pinned prefix"
            ));
        }
        if !compacted.prefix.contains(AUDIT) {
            ran.wrong.push(format!(
                "turn {index} re-pinned at its compaction without the session's tools"
            ));
        }
        let notices = compacted.conversation.matches(mark).count();
        if notices > 1 {
            ran.wrong.push(format!(
                "turn {index} carries {notices} notices of the changed line after its compaction re-pinned it"
            ));
        }
        let index = index + 1;
        let sent = harness
            .turn(instructions, true, index, Compaction::No, settings(false))
            .await?;
        ran.opens += 1;
        if sent.prefix != compacted.prefix {
            ran.wrong.push(format!(
                "turn {index} reopened after a compaction and lost the re-pinned prefix: {}",
                differ(&compacted.prefix, &sent.prefix)
            ));
        }
        if sent.conversation.matches(mark).count() > notices {
            ran.wrong.push(format!(
                "turn {index} reopened after a compaction re-pinned the instructions and announced them again"
            ));
        }
        if ran.wrong.len() == wrong {
            ran.compactions += 1;
        }
        last = Some(sent);
    }
    let last = last.ok_or("turn 7 sent nothing")?;
    let repinned = harness
        .turn(FIFTH, true, 8, Compaction::No, settings(true))
        .await?;
    ran.opens += 1;
    let wrong = ran.wrong.len();
    if !repinned.prefix.contains(FIFTH_MARK) || repinned.prefix.contains(FOURTH_MARK) {
        ran.wrong.push(
            "turn 8 reopened with changed explicit settings and kept the pinned prefix".to_owned(),
        );
    }
    if repinned.conversation.contains(FIFTH_MARK) {
        ran.wrong.push(
            "turn 8 re-pinned under changed settings and announced the instructions its prefix carries"
                .to_owned(),
        );
    }
    if let Some(key) = &repinned.key
        && (!key.is_string() || repinned.key != last.key)
    {
        ran.wrong.push(format!(
            "turn 8 re-pinned under changed settings and changed the cache key: {:?} vs {key}",
            last.key
        ));
    }
    let sent = harness
        .turn(FIFTH, true, 9, Compaction::No, settings(true))
        .await?;
    ran.opens += 1;
    if sent.prefix != repinned.prefix || sent.key != repinned.key {
        ran.wrong.push(format!(
            "turn 9 reopened with unchanged settings and rebuilt the re-pinned prefix: {}",
            differ(&repinned.prefix, &sent.prefix)
        ));
    }
    let kept = harness
        .turn(
            SIXTH,
            true,
            10,
            Compaction::No,
            nanocode_home::SessionSettings::default(),
        )
        .await?;
    ran.opens += 1;
    if kept.prefix != sent.prefix || kept.key != sent.key {
        ran.wrong.push(format!(
            "turn 10 reopened without explicit settings and rebuilt the pinned prefix: {}",
            differ(&sent.prefix, &kept.prefix)
        ));
    }
    let notices = kept.conversation.matches(SIXTH_MARK).count();
    if notices != 1 {
        ran.wrong.push(format!(
            "turn 10 kept the pin without explicit settings and carries {notices} notices of the changed line, not 1"
        ));
    }
    if ran.wrong.len() == wrong {
        ran.repins += 1;
    }
    if backend == Backend::Claude {
        let live = wire
            .calls()
            .checked_sub(1)
            .ok_or("no live request before the fork")?;
        switched(&harness, &mut ran).await?;
        forked(&harness, live, &mut ran).await?;
    }
    Ok(ran)
}

async fn switched(harness: &Harness<'_>, ran: &mut Ran) -> Result<(), String> {
    let python_only = |only: bool| nanocode_home::SessionSettings {
        python_only: Some(only),
        ..settings(false)
    };
    for (session, from) in [(PYTHON_ONLY, true), (DIRECT_TOOLS, false)] {
        let harness = Harness {
            session,
            python: true,
            ..*harness
        };
        for (index, instructions, only, compaction) in [
            (0, SIXTH, from, Compaction::No),
            (1, SEVENTH, !from, Compaction::Manual),
        ] {
            harness
                .turn(instructions, false, index, compaction, python_only(only))
                .await?;
            ran.opens += 1;
            let names = harness
                .wire
                .last()
                .map(|body| tool_names(&body))
                .unwrap_or_default();
            if names.iter().any(|name| name == PROBE) == only
                || !names.iter().any(|name| name == "python")
            {
                ran.wrong.push(format!(
                    "python_only from {from}: request {index} with python_only {only} offers {names:?}"
                ));
            }
        }
    }
    Ok(())
}

fn tool_names(body: &Value) -> Vec<String> {
    body["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|tool| tool["name"].as_str().map(str::to_owned))
        .collect()
}

async fn forked(harness: &Harness<'_>, live: usize, ran: &mut Ran) -> Result<(), String> {
    let wrong = ran.wrong.len();
    for (kind, request, session, index) in [
        ("compactable", ForkRequest::compactable(), FORK, 11),
        ("latest", ForkRequest::latest(), LATEST_FORK, 14),
    ] {
        harness.fork(request, session).await?;
        let child = Harness {
            session,
            thinking: Some(Thinking::Low),
            ..*harness
        };
        let summary = harness.wire.calls();
        let compacted = child
            .turn(
                SEVENTH,
                false,
                index,
                Compaction::Manual,
                nanocode_home::SessionSettings::default(),
            )
            .await?;
        ran.opens += 1;
        if let Some(difference) = harness.wire.summary_differs(live, summary) {
            ran.wrong.push(format!(
                "a stored {kind} fork's summary differs from its source's last request: {difference}"
            ));
        }
        if !compacted.prefix.contains(SEVENTH_MARK) || compacted.prefix.contains(FIFTH_MARK) {
            ran.wrong.push(format!(
                "a stored {kind} fork compacted and kept its source's instructions"
            ));
        }
    }
    harness
        .turn(
            SIXTH,
            true,
            15,
            Compaction::NoLong,
            nanocode_home::SessionSettings::default(),
        )
        .await?;
    ran.opens += 1;
    let live = harness.wire.calls() - 1;
    let summary = live + 1;
    let compacted = harness
        .turn(SEVENTH, false, 13, Compaction::Manual, settings(false))
        .await?;
    ran.opens += 1;
    if let Some(difference) = harness.wire.summary_differs(live, summary) {
        ran.wrong.push(format!(
            "a summary under changed settings differs from the session's last request: {difference}"
        ));
    }
    if !compacted.prefix.contains(SEVENTH_MARK) || compacted.prefix.contains(AUDIT) {
        ran.wrong.push(
            "a compaction under changed settings kept the old instructions or tools".to_owned(),
        );
    }
    nanocode::claude::sim::mutate(nanocode::claude::sim::Mutation::ForkDropsTemplate);
    let bare = harness.fork(ForkRequest::compactable(), BARE_FORK).await;
    nanocode::claude::sim::mutate(nanocode::claude::sim::Mutation::None);
    bare?;
    let child = Harness {
        session: BARE_FORK,
        thinking: Some(Thinking::Low),
        ..*harness
    };
    let compacted = child
        .turn(
            SEVENTH,
            false,
            12,
            Compaction::Manual,
            nanocode_home::SessionSettings::default(),
        )
        .await?;
    ran.opens += 1;
    if !compacted.prefix.contains(SEVENTH_MARK) {
        ran.wrong
            .push("a fork stored without a template compacted without instructions".to_owned());
    }
    if ran.wrong.len() == wrong {
        ran.compactions += 4;
    }
    Ok(())
}

fn case(seed: u64, clock: &Arc<Clock>, backend: Backend) -> Result<(Ran, usize), String> {
    let wire = Arc::new(Wire::default());
    let label = format!("prompt_pin {backend:?}");
    match epoch(seed, clock, &label, run(backend, &wire)) {
        (Ended::Finished, Some(Ok(ran))) if ran.wrong.is_empty() => Ok((ran, wire.calls())),
        (Ended::Finished, Some(Ok(ran))) => Err(format!("{label}: {}", ran.wrong.join("; "))),
        (Ended::Finished, Some(Err(error))) => Err(format!("{label}: {error}")),
        (ended, _) => Err(format!("{label}: ended {ended:?} without a result")),
    }
}

fn distant_edits() -> Option<String> {
    let bundle = |ask: &str, card: &str| {
        let unchanged = |name: &str| {
            (0..400)
                .map(|line| format!("- {name} rule {line} stays as it was.\n\n"))
                .collect::<String>()
        };
        format!(
            "# Memory\n{}## Current state\n- {ask}\n{}# Board\n{}## Todo\n- {card}\n{}",
            unchanged("memory"),
            unchanged("skill"),
            unchanged("review"),
            unchanged("done"),
        )
    };
    let expected = format!(
        "{}:\nUnder \"## Current state\":\n- Ask: ship the fix.\n\nThis replaces:\n- Ask: find the cause.\n\nUnder \"## Todo\":\n- #7 [desc]\n\nThis replaces:\n- #7",
        nanocode_agent_core::INSTRUCTIONS_CHANGED
    );
    let notice = nanocode_agent_core::instructions_changed(
        (
            &bundle("Ask: find the cause.", "#7"),
            &bundle("Ask: ship the fix.", "#7 [desc]"),
        ),
        None,
        None,
    );
    let sections = notice
        .as_deref()
        .and_then(|notice| notice.split_once("\n\nSession context version: "))
        .map(|(sections, _)| sections);
    (sections != Some(expected.as_str())).then(|| {
        format!(
            "two distant edits did not send exactly their own sections: {} bytes, not {}",
            notice.map_or(0, |notice| notice.len()),
            expected.len()
        )
    })
}

fn run_checks(seed: u64, mutation: PromptPinMutation) -> Result<(u64, PromptPinStats), String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut stats = PromptPinStats::default();
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    let mut scoped = settings(true);
    scoped.python_environment_note = Some(String::new());
    let fingerprint = nanocode_agent_core::pinned_settings(&scoped);
    if fingerprint.as_deref() != Some(FINGERPRINT) {
        wrong.push(format!(
            "the settings fingerprint is not the fixed field order: {fingerprint:?}"
        ));
    }
    wrong.extend(distant_edits());
    scoped.hidden_tools = vec![
        "update_plan".into(),
        "TodoWrite".into(),
        "update_plan".into(),
    ];
    let hidden = nanocode_agent_core::pinned_settings(&scoped);
    scoped.hidden_tools = vec!["TodoWrite".into(), "update_plan".into()];
    if hidden == fingerprint || nanocode_agent_core::pinned_settings(&scoped) != hidden {
        wrong.push("hidden tool fingerprint is not a canonical set".into());
    }
    scoped.python_environment_note = Some("runtime changed".into());
    if nanocode_agent_core::pinned_settings(&scoped) == hidden {
        wrong.push("Python environment did not change the settings fingerprint".into());
    }
    kept_notices(&mut wrong);
    for backend in [
        Backend::Claude,
        Backend::Codex,
        Backend::Gemini,
        Backend::Pi,
    ] {
        stats.cases += 1;
        match case(seed, &clock, backend) {
            Ok((ran, calls)) => {
                stats.opens += ran.opens;
                stats.notices += ran.notices;
                stats.compactions += ran.compactions;
                stats.repins += ran.repins;
                digest = fnv(
                    digest,
                    format!(
                        "{backend:?} {calls} {} {} {} {}",
                        ran.opens, ran.notices, ran.compactions, ran.repins
                    )
                    .as_bytes(),
                );
            }
            Err(error) => wrong.push(error),
        }
    }
    PromptPinMutation::None.apply();
    if wrong.is_empty() {
        Ok((digest, stats))
    } else {
        Err(wrong.join(" | "))
    }
}

pub fn judge(
    seed: u64,
    mutation: PromptPinMutation,
    twice: bool,
    verbose: bool,
    totals: &mut PromptPinStats,
) -> Option<String> {
    let (digest, stats) = match run_checks(seed, mutation) {
        Ok(first) => first,
        Err(error) => return Some(format!("prompt_pin :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} prompt_pin stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match run_checks(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "prompt_pin :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("prompt_pin :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: PromptPinMutation) -> String {
    let mut command = format!("nanocode-sim --scenario prompt_pin --seed {seed}");
    if mutation != PromptPinMutation::None {
        command.push_str(" --mutation ");
        command.push_str(mutation.name());
    }
    command
}

pub fn report(
    seeds: &Range<u64>,
    passed: u64,
    failed: u64,
    twice: bool,
    mutation: PromptPinMutation,
    totals: &PromptPinStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=prompt_pin mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        PromptPinMutation::None if failed == 0 => ExitCode::SUCCESS,
        PromptPinMutation::None => ExitCode::FAILURE,
        _ if failed > 0 => {
            println!("MUTATION {} caught by {failed} seeds", mutation.name());
            ExitCode::SUCCESS
        }
        _ => {
            println!("MUTATION {} NOT caught", mutation.name());
            ExitCode::FAILURE
        }
    }
}
