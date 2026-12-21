use crate::{
    Policy,
    session::LiveSnapshot,
    stream::{DesktopMode, InterruptReason},
};
use nanocode_tool_contracts::{
    Tool, ToolContext, ToolDefinition, ToolError, ToolInput, ToolResult, json_schema,
};
#[cfg(target_os = "macos")]
use nanocode_tool_contracts::{ToolOutput, ToolOutputContent};
#[cfg(target_os = "macos")]
use nanocode_types::ImageDetail;
#[cfg(target_os = "macos")]
use serde_json::{Value, json};
#[cfg(target_os = "macos")]
use std::sync::Arc;
use std::{future::Future, path::PathBuf, pin::Pin, time::Duration};

#[derive(Clone)]
pub struct ComputerConfig {
    pub driver_path: Option<PathBuf>,
    pub mode: DesktopMode,
    pub policy: Option<Policy>,
    pub lease_idle: Duration,
}

impl Default for ComputerConfig {
    fn default() -> Self {
        Self {
            driver_path: None,
            mode: DesktopMode::Interactive,
            policy: None,
            lease_idle: Duration::from_secs(180),
        }
    }
}

impl ComputerConfig {
    pub fn detect() -> Result<Self, ToolError> {
        Ok(Self {
            driver_path: nanocode_computer_repl::embedded_driver(),
            ..Self::default()
        })
    }

    #[must_use]
    pub const fn observe_only(mut self) -> Self {
        self.mode = DesktopMode::ObserveOnly;
        self
    }

    #[must_use]
    pub const fn interactive(mut self) -> Self {
        self.mode = DesktopMode::Interactive;
        self
    }

    #[must_use]
    pub fn with_policy(mut self, policy: Policy) -> Self {
        self.policy = Some(policy);
        self
    }

    #[must_use]
    pub const fn with_lease_idle(mut self, idle: Duration) -> Self {
        self.lease_idle = idle;
        self
    }

    #[must_use]
    pub fn unavailable(&self) -> Option<String> {
        if cfg!(target_os = "macos") {
            None
        } else {
            Some("Native TURBO desktop control currently requires macOS ScreenCaptureKit.".into())
        }
    }
}

#[derive(Clone)]
pub struct ComputerTools {
    #[cfg(target_os = "macos")]
    server: Arc<crate::embedded::Server>,
}

impl ComputerTools {
    pub async fn connect(config: ComputerConfig) -> Result<Self, ToolError> {
        #[cfg(target_os = "macos")]
        {
            let session_config = crate::embedded::SessionConfig {
                mode: config.mode,
                policy: config.policy,
                lease_idle: config.lease_idle,
            };
            let server = crate::embedded::Server::start_with("in-process", session_config)
                .await
                .map_err(ToolError::from)?;
            Ok(Self {
                server: Arc::new(server),
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = config;
            Err("Native TURBO desktop control currently requires macOS ScreenCaptureKit.".into())
        }
    }

    #[must_use]
    pub fn live_snapshot(&self) -> LiveSnapshot {
        #[cfg(target_os = "macos")]
        {
            self.server.live_snapshot()
        }
        #[cfg(not(target_os = "macos"))]
        {
            LiveSnapshot::default()
        }
    }

    #[cfg_attr(not(target_os = "macos"), allow(clippy::missing_const_for_fn))]
    pub fn interrupt(&self, reason: InterruptReason) {
        #[cfg(target_os = "macos")]
        {
            self.server.interrupt_now(reason);
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = reason;
        }
    }

    pub fn tools(&self) -> impl Iterator<Item = DesktopTool> {
        [
            DesktopTool {
                kind: ToolKind::Desktop,
                #[cfg(target_os = "macos")]
                server: Arc::clone(&self.server),
            },
            DesktopTool {
                kind: ToolKind::Interrupt,
                #[cfg(target_os = "macos")]
                server: Arc::clone(&self.server),
            },
        ]
        .into_iter()
    }
}

#[derive(Clone, Copy)]
enum ToolKind {
    Desktop,
    Interrupt,
}

#[derive(Clone)]
pub struct DesktopTool {
    kind: ToolKind,
    #[cfg(target_os = "macos")]
    server: Arc<crate::embedded::Server>,
}

#[cfg(target_os = "macos")]
impl DesktopTool {
    fn convert_result(result: &Value, detail: ImageDetail) -> ToolOutput {
        let is_error = result["isError"] == true;
        let mut items = Vec::new();
        if let Some(arr) = result["content"].as_array() {
            for part in arr {
                match part["type"].as_str() {
                    Some("text") => {
                        if let Some(text) = part["text"].as_str()
                            && !text.is_empty()
                        {
                            items.push(ToolOutputContent::InputText {
                                text: text.to_owned(),
                            });
                        }
                    }
                    Some("image") => {
                        if let Some(data) = part["data"].as_str() {
                            let mime = part["mimeType"].as_str().unwrap_or("image/jpeg");
                            items.push(ToolOutputContent::InputImage {
                                image_url: format!("data:{mime};base64,{data}"),
                                detail,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(sc) = result.get("structuredContent")
            && !sc.is_null()
            && sc != &json!({})
        {
            items.push(ToolOutputContent::InputText {
                text: sc.to_string(),
            });
        }
        if items.is_empty() {
            items.push(ToolOutputContent::InputText {
                text: "ok".to_owned(),
            });
        }
        let mut output = ToolOutput::content(items);
        output.success = !is_error;
        output
    }
}

impl Tool for DesktopTool {
    fn definition(&self) -> ToolDefinition {
        match self.kind {
            ToolKind::Desktop => ToolDefinition::Function {
                name: "desktop".into(),
                description: "Direct TURBO macOS desktop control (60fps ScreenCaptureKit, fused 1-RTT action+frame, zero blind sleeps, focus & policy gated).".into(),
                strict: false,
                defer_loading: None,
                asynchronous: false,
                parameters: json_schema!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["list_apps", "launch_app", "list_windows", "observe", "click", "drag", "press_key", "type_text", "paste", "scroll", "set_value", "select_text", "perform_secondary_action", "run_steps", "screen_annotate", "interrupt", "resume", "turn_ended", "stream_status", "clipboard_read", "clipboard_write"]
                        },
                        "args": {"type": "object"},
                        "detail": {"type": "string", "enum": ["low", "high", "original", "auto"], "description": "Image detail defaults to `high` (at most 1,568 px on the longest side). Use `original` for full resolution up to model and transport limits."}
                    },
                    "required": ["action"]
                }),
                output_schema: None,
            },
            ToolKind::Interrupt => ToolDefinition::Function {
                name: "desktop_interrupt".into(),
                description: "Immediately interrupt active or queued desktop actions (user takeover, zero replay).".into(),
                strict: false,
                defer_loading: None,
                asynchronous: false,
                parameters: json_schema!({
                    "type": "object",
                    "properties": {
                        "reason": {"type": "string"}
                    }
                }),
                output_schema: None,
            },
        }
    }

    fn end_turn<'life0, 'life1, 'life2, 'life3, 'async_trait>(
        &'life0 self,
        session_id: &'life1 str,
        turn_id: &'life2 str,
        _hook_event_name: &'life3 str,
    ) -> Pin<Box<dyn Future<Output = Result<(), ToolError>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        'life3: 'async_trait,
        Self: 'async_trait,
    {
        let session_id = session_id.to_owned();
        let turn_id = turn_id.to_owned();
        Box::pin(async move {
            #[cfg(target_os = "macos")]
            {
                self.server.end_turn(&session_id, &turn_id);
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (session_id, turn_id);
            }
            Ok(())
        })
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        input: ToolInput,
        context: ToolContext<'life1>,
    ) -> Pin<Box<dyn Future<Output = ToolResult> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        let session_id = context.session_id().to_owned();
        let turn_id = context.turn_id().map(str::to_owned);
        Box::pin(async move {
            #[cfg(target_os = "macos")]
            {
                let raw = input
                    .function_str()
                    .map_err(|error| ToolError::from(error.to_string()))?;
                let value: Value = serde_json::from_str(raw)
                    .map_err(|error| ToolError::from(error.to_string()))?;
                match self.kind {
                    ToolKind::Interrupt => {
                        let reason = match value["reason"].as_str() {
                            Some("user_pointer_move") => InterruptReason::UserPointerMove,
                            Some("focus_lost") => InterruptReason::FocusLost,
                            Some("user_voice_barge_in") => InterruptReason::UserVoiceBargeIn,
                            Some("window_closed") => InterruptReason::WindowClosed,
                            Some("caller_cancelled") => InterruptReason::CallerCancelled,
                            _ => InterruptReason::UserEscape,
                        };
                        self.server.interrupt_now(reason);
                        Ok(ToolOutput::text(format!(
                            "Interrupted ({}).",
                            reason.name()
                        )))
                    }
                    ToolKind::Desktop => {
                        let action = value["action"]
                            .as_str()
                            .ok_or_else(|| ToolError::from("desktop requires action"))?;
                        let mut args = value.get("args").cloned().unwrap_or_else(|| json!({}));
                        if let Some(map) = args.as_object_mut() {
                            if !session_id.is_empty() {
                                map.entry("session_id".to_owned())
                                    .or_insert_with(|| session_id.into());
                            }
                            if let Some(turn_id) = turn_id {
                                map.entry("turn_id".to_owned())
                                    .or_insert_with(|| turn_id.into());
                            }
                            if matches!(
                                action,
                                "click" | "drag" | "press_key" | "type_text" | "paste" | "scroll"
                            ) {
                                map.entry("include_screenshot".to_owned())
                                    .or_insert_with(|| true.into());
                            }
                        }
                        let detail = match value["detail"].as_str() {
                            Some("original") => ImageDetail::Original,
                            Some("low") => ImageDetail::Low,
                            Some("auto") => ImageDetail::Auto,
                            _ => ImageDetail::High,
                        };
                        let res = self
                            .server
                            .call_tool(action, args)
                            .await
                            .map_err(|error| ToolError::from(error.message))?;
                        Ok(Self::convert_result(&res, detail))
                    }
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (input, session_id, turn_id, InterruptReason::UserEscape);
                Err(
                    "Native TURBO desktop control currently requires macOS ScreenCaptureKit."
                        .into(),
                )
            }
        })
    }
}
