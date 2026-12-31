use std::time::Duration;

use nanocode_mcp::{EventStreamMessage, StreamEventsParams, events::HEARTBEAT_LIVENESS_MULTIPLIER};
use nanocode_platform::timeout;

use crate::{McpEventStream, McpTransport, McpTransportError};

pub struct PushStream {
    name: String,
    stream: Option<Box<dyn McpEventStream>>,
    phase: Phase,
}

enum Phase {
    Opening(Duration),
    Active(Duration),
}

impl PushStream {
    pub async fn open(
        transport: &dyn McpTransport,
        params: &StreamEventsParams,
        activation_timeout: Duration,
    ) -> Result<Self, McpTransportError> {
        if params.heartbeat_ms == Some(0) {
            return Err(protocol("heartbeatMs must be positive"));
        }
        let stream = timeout(activation_timeout, transport.open_event_stream(params))
            .await
            .map_err(|_| McpTransportError::IdleTimeout)??;
        Ok(Self {
            name: params.name.clone(),
            stream: Some(stream),
            phase: Phase::Opening(activation_timeout),
        })
    }

    pub async fn next(&mut self) -> Result<Option<EventStreamMessage>, McpTransportError> {
        let Some(stream) = self.stream.as_mut() else {
            return Ok(None);
        };
        let limit = match self.phase {
            Phase::Opening(limit) | Phase::Active(limit) => limit,
        };
        let message = timeout(limit, stream.next(None))
            .await
            .map_err(|_| McpTransportError::IdleTimeout)
            .and_then(std::convert::identity)
            .and_then(|message| message.ok_or(McpTransportError::Closed))
            .and_then(|message| self.validate(message));
        if matches!(
            message,
            Err(_) | Ok(EventStreamMessage::Terminated(_) | EventStreamMessage::Closed)
        ) {
            self.stream = None;
        }
        message.map(Some)
    }

    fn validate(
        &mut self,
        message: EventStreamMessage,
    ) -> Result<EventStreamMessage, McpTransportError> {
        let cursor = match &message {
            EventStreamMessage::Active(active) => active.cursor.as_deref(),
            EventStreamMessage::Event(event) => event.cursor.as_deref(),
            EventStreamMessage::Heartbeat(heartbeat) => heartbeat.cursor.as_deref(),
            _ => None,
        };
        if cursor.is_some_and(|cursor| cursor.is_empty() || cursor.chars().any(char::is_control)) {
            return Err(protocol("invalid event cursor"));
        }
        match &message {
            EventStreamMessage::Active(active) => {
                let millis = active
                    .heartbeat_ms
                    .filter(|ms| *ms > 0)
                    .and_then(|ms| ms.checked_mul(HEARTBEAT_LIVENESS_MULTIPLIER))
                    .ok_or_else(|| protocol("invalid events/active heartbeatMs"))?;
                self.phase = Phase::Active(Duration::from_millis(millis));
            }
            EventStreamMessage::Heartbeat(_)
                if crate::sim::mutated(crate::sim::Mutation::AcceptEarlyHeartbeat) => {}
            _ if matches!(self.phase, Phase::Opening(_)) => {
                return Err(protocol("expected notifications/events/active"));
            }
            EventStreamMessage::Event(event)
                if event.name != self.name
                    || event.event_id.is_empty()
                    || event.event_id.chars().any(char::is_control)
                    || !event.data.is_object()
                    || crate::parse_iso8601_millis(&event.timestamp).is_none() =>
            {
                return Err(protocol("invalid event occurrence"));
            }
            _ => {}
        }
        Ok(message)
    }
}

fn protocol(reason: &str) -> McpTransportError {
    McpTransportError::Protocol(reason.to_owned())
}
