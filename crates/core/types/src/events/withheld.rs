use std::{borrow::Cow, time::Duration};

use nanocode_platform::Instant;

use super::{AgentEventKind, AgentEventPublisher, EventError, TextDeltaRef};

pub struct WithheldToolInput {
    signalled_at: Instant,
}

impl WithheldToolInput {
    pub const INTERVAL: Duration = Duration::from_secs(300);

    #[must_use]
    pub const fn since(signalled_at: Instant) -> Self {
        Self { signalled_at }
    }

    pub fn due(&mut self) -> bool {
        let now = nanocode_platform::now();
        let due = now.saturating_duration_since(self.signalled_at) >= Self::INTERVAL;
        if due {
            self.signalled_at = now;
        }
        due
    }

    pub fn signal(
        &mut self,
        events: &AgentEventPublisher,
        model_call_index: u32,
        call_id: &str,
        tool: &str,
    ) -> Result<(), EventError> {
        if !self.due() {
            return Ok(());
        }
        events.emit_text_delta(
            AgentEventKind::ToolInputDelta,
            TextDeltaRef {
                model_call_index,
                item_id: None,
                call_id: Some(Cow::Borrowed(call_id)),
                tool: Some(Cow::Borrowed(tool)),
                phase: None,
                text: Cow::Borrowed(""),
                model_elapsed_ns: None,
            },
            None,
        )?;
        events.flush_deltas()
    }
}
