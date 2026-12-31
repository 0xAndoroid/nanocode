use std::time::Duration;

use nanocode_mcp::{
    DeliveryMode, EventDescriptor, Session, StreamEventsParams, protocol::EVENTS_LIST,
};
use nanocode_mcp_events::{
    DriverError, McpEventDriver, McpTransportError, PushStream, SessionTransport, SubscriptionSpec,
};

use super::pagination::collect_paginated;

pub struct McpEventCatalog {
    descriptors: Vec<EventDescriptor>,
    transport: SessionTransport,
    timeout: Duration,
}

impl McpEventCatalog {
    pub async fn discover(session: &Session, timeout: Duration) -> Result<Option<Self>, String> {
        if !session.supports_events() {
            return Ok(None);
        }
        let (_, descriptors) = collect_paginated(
            EVENTS_LIST,
            timeout,
            || (),
            |cursor| async move {
                let page = session
                    .list_events(cursor)
                    .await
                    .map_err(|error| format!("events/list: {error}"))?;
                Ok::<_, String>((page.events, page.next_cursor))
            },
        )
        .await?;
        let mut names = std::collections::BTreeSet::new();
        for event in &descriptors {
            if event.name.is_empty()
                || !names.insert(&event.name)
                || event.delivery.is_empty()
                || event
                    .input_schema
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                    != Some("object")
                || event
                    .payload_schema
                    .get("type")
                    .and_then(serde_json::Value::as_str)
                    != Some("object")
            {
                return Err("invalid or duplicate events/list descriptor".to_owned());
            }
        }
        Ok(Some(Self {
            descriptors,
            transport: SessionTransport::new(session.clone()),
            timeout,
        }))
    }

    #[must_use]
    pub fn descriptors(&self) -> &[EventDescriptor] {
        &self.descriptors
    }

    fn require_push(&self, name: &str) -> Result<(), McpTransportError> {
        if !self
            .descriptors
            .iter()
            .any(|event| event.name == name && event.supports(DeliveryMode::Push))
        {
            return Err(McpTransportError::Protocol(
                "event does not advertise push delivery".to_owned(),
            ));
        }
        Ok(())
    }

    pub async fn drive_push_once(
        &self,
        driver: &McpEventDriver,
        spec: &SubscriptionSpec,
    ) -> Result<u32, DriverError> {
        self.require_push(&spec.event_name)?;
        driver.resume_push(&self.transport, spec).await
    }

    pub async fn open_push(
        &self,
        params: &StreamEventsParams,
    ) -> Result<PushStream, McpTransportError> {
        self.require_push(&params.name)?;
        PushStream::open(&self.transport, params, self.timeout).await
    }
}
