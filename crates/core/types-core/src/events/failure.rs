use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::{AgentEvent, AgentEventKind};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RunFailureKind {
    Cancelled,
    Interrupted,
    Auth,
    RateLimit,
    UsageLimit,
    ServiceUnavailable,
    RequestRejected,
    Timeout,
    Transport,
    Provider,
    ContextWindowExceeded,
    ExecutionPolicy,
    Uncertain,
    #[serde(other)]
    Unknown,
}

impl RunFailureKind {
    #[must_use]
    pub const fn from_http_status(status: u16) -> Self {
        match status {
            401 | 403 => Self::Auth,
            408 | 504 => Self::Timeout,
            429 => Self::RateLimit,
            500 | 502 | 503 | 529 => Self::ServiceUnavailable,
            400..=499 => Self::RequestRejected,
            _ => Self::Provider,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct RunFailure {
    pub kind: RunFailureKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_retryable: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_resets_after_ms: Option<u64>,
}

impl RunFailure {
    #[must_use]
    pub const fn new(kind: RunFailureKind) -> Self {
        Self {
            kind,
            provider_retryable: None,
            retry_after_ms: None,
            limit_resets_after_ms: None,
        }
    }

    #[must_use]
    pub fn provider(kind: RunFailureKind, retryable: bool, delay: Option<Duration>) -> Self {
        let retryable =
            retryable || crate::sim::mutated(crate::sim::Mutation::ProviderRetryVetoLost);
        Self {
            kind,
            provider_retryable: Some(retryable),
            retry_after_ms: delay.filter(|_| retryable).and_then(millis),
            limit_resets_after_ms: None,
        }
    }

    #[must_use]
    pub fn limit_resets_after(mut self, reset: Option<Duration>) -> Self {
        self.limit_resets_after_ms = reset.and_then(millis);
        self
    }
}

fn millis(duration: Duration) -> Option<u64> {
    u64::try_from(duration.as_nanos().div_ceil(1_000_000)).ok()
}

impl AgentEvent {
    pub fn run_failure(&self) -> Result<Option<RunFailure>, serde_json::Error> {
        #[derive(Deserialize)]
        struct Payload {
            failure: Option<RunFailure>,
        }
        if self.kind != AgentEventKind::RunFailed
            || crate::sim::mutated(crate::sim::Mutation::RunFailureKindLost)
        {
            return Ok(None);
        }
        self.decode_payload::<Payload>().map(|value| value.failure)
    }
}
