pub use nanocode_types_core::events::*;

mod attempt;
pub mod stream;
mod withheld;

pub use attempt::{AttemptBoundary, AttemptDecision, AttemptGate, BeforeAttempt};

pub use stream::{
    AgentEventPublisher, AgentEventTiming, AgentEvents, EventError, SharedTextDelta,
    TimedAgentEvent, WeakAgentEventPublisher, monotonic_now_ns,
};
pub use withheld::WithheldToolInput;

struct OpenToolCall {
    id: String,
    tool: String,
    parent: Option<String>,
    started: nanocode_platform::Instant,
}

pub struct OpenToolCalls<'a> {
    events: &'a AgentEventPublisher,
    calls: Vec<OpenToolCall>,
}

impl<'a> OpenToolCalls<'a> {
    pub const INTERRUPTED: &'static str =
        "Interrupted tool call. The outcome is unknown; check effects before retrying.";

    #[must_use]
    pub const fn new(events: &'a AgentEventPublisher) -> Self {
        Self {
            events,
            calls: Vec::new(),
        }
    }

    pub fn start(&mut self, id: &str, tool: &str, parent: Option<&str>) {
        self.calls.push(OpenToolCall {
            id: id.to_owned(),
            tool: tool.to_owned(),
            parent: parent.map(str::to_owned),
            started: nanocode_platform::now(),
        });
    }

    pub fn complete(&mut self, id: &str) {
        self.calls.retain(|call| call.id != id);
    }
}

impl Drop for OpenToolCalls<'_> {
    fn drop(&mut self) {
        for call in &self.calls {
            let mut result = serde_json::json!({
                "turn_id": self.events.turn_id().unwrap_or(self.events.request_id()),
                "call_id": call.id,
                "tool": call.tool,
                "status": "cancelled",
                "duration_ns": u64::try_from(nanocode_platform::elapsed(call.started).as_nanos()).unwrap_or(u64::MAX),
                "result": Self::INTERRUPTED,
            });
            if let Some(parent) = &call.parent {
                result["parent_call_id"] = serde_json::json!(parent);
            }
            if let Ok(payload) = EventPayload::encode(&result) {
                let _ = self
                    .events
                    .publish_next(AgentEventKind::ToolResult, payload);
            }
        }
    }
}
