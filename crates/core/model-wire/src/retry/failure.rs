use nanocode_agent_core::{BackendError, BackendFailure, NanocodeError};
use nanocode_http::{header::HeaderMap, layer::retry};
use serde_json::Value;
use std::fmt;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    Transport,
    Interrupted,
    Empty,
    Invalid,
    Overflow,
    Refused,
    Rejected,
    Account,
    ModelUnavailable,
    RateLimited,
    Overloaded,
    Unavailable,
    Server,
    Failed,
}

impl Cause {
    const fn description(self) -> &'static str {
        match self {
            Self::Transport => "The connection to the provider failed",
            Self::Interrupted => "The provider stream was interrupted",
            Self::Empty => "The provider returned an empty response",
            Self::Invalid => "The provider returned an invalid response",
            Self::Overflow => "The request exceeded the context window",
            Self::Refused => "The provider refused the request",
            Self::Rejected | Self::Account | Self::ModelUnavailable => {
                "The provider rejected the request"
            }
            Self::RateLimited => "The provider rate limited the request",
            Self::Overloaded => "The provider was overloaded",
            Self::Unavailable => "The provider was unavailable",
            Self::Server | Self::Failed => "The provider request failed",
        }
    }

    const fn transient(self) -> bool {
        matches!(
            self,
            Self::Transport
                | Self::Interrupted
                | Self::Empty
                | Self::RateLimited
                | Self::Overloaded
                | Self::Unavailable
                | Self::Server
        )
    }

    fn code(code: &str) -> Option<Self> {
        match code.to_ascii_lowercase().as_str() {
            "refusal"
            | "content_filter"
            | "content_policy_violation"
            | "safety"
            | "inference_hook_denied"
            | "cyber_policy"
            | "bio_policy"
            | "misalignment_policy_violation" => Some(Self::Refused),
            "unauthorized"
            | "authentication_error"
            | "invalid_api_key"
            | "invalid_key"
            | "invalid_credentials"
            | "invalid_token"
            | "permission_error"
            | "permission_denied"
            | "usage_limit_reached"
            | "usage_not_included"
            | "credit_balance_exhausted"
            | "api_key_spend_limit_exceeded"
            | "project_spend_limit_exceeded"
            | "organization_spend_limit_exceeded"
            | "budget_reached"
            | "invalid_access_program"
            | "unsupported_access_program"
            | "access_program_not_enabled"
            | "forbidden"
            | "insufficient_quota" => Some(Self::Account),
            "model_not_found" => Some(Self::ModelUnavailable),
            "invalid_request_error"
            | "invalid_request"
            | "bad_request"
            | "flex_unavailable"
            | "invalid_prompt" => Some(Self::Rejected),
            "rate_limit_exceeded"
            | "turn_rate_limit_exceeded"
            | "rate_limit_error"
            | "rate_limit"
            | "too_many_requests" => Some(Self::RateLimited),
            "server_is_overloaded"
            | "slow_down"
            | "policy_capacity_unavailable"
            | "overloaded"
            | "overload"
            | "overloaded_error"
            | "server_overloaded"
            | "model_overloaded"
            | "service_overloaded" => Some(Self::Overloaded),
            "service_unavailable"
            | "service_unavailable_error"
            | "temporarily_unavailable"
            | "unavailable"
            | "model_unavailable" => Some(Self::Unavailable),
            "server_error"
            | "websocket_connection_limit_reached"
            | "internal_server_error"
            | "bad_gateway"
            | "gateway_timeout" => Some(Self::Server),
            _ => None,
        }
    }

    fn message(message: &str) -> Option<Self> {
        let lower = message.trim().to_ascii_lowercase();
        let phrase = lower.split(['.', ':', '!', ',']).next()?.trim();
        match phrase {
            "overloaded"
            | "upstream overloaded"
            | "server overloaded"
            | "model overloaded"
            | "server is overloaded"
            | "model is overloaded"
            | "the server is overloaded"
            | "the model is overloaded"
            | "the service is overloaded"
            | "the model is currently overloaded"
            | "the server is currently overloaded" => Some(Self::Overloaded),
            "service unavailable"
            | "temporarily unavailable"
            | "service temporarily unavailable"
            | "service is unavailable"
            | "service is temporarily unavailable"
            | "the service is unavailable"
            | "the service is temporarily unavailable"
            | "the model is temporarily unavailable"
            | "the server is temporarily unavailable" => Some(Self::Unavailable),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Problem {
    cause: Cause,
    status: Option<u16>,
    details: Option<Box<ProviderDetails>>,
    pub(super) retry_after: Option<Duration>,
    should_retry: Option<bool>,
}

impl Problem {
    pub(crate) const fn new(cause: Cause) -> Self {
        Self {
            cause,
            status: None,
            details: None,
            retry_after: None,
            should_retry: None,
        }
    }

    pub(super) fn http(status: u16, body: &str, headers: &HeaderMap) -> Self {
        let parsed = serde_json::from_str::<Value>(body).ok();
        let value = parsed.as_ref().unwrap_or(&Value::Null);
        let fields = [&value["response"]["error"], &value["error"], value];
        let code = Self::code(&fields, Some(status));
        let diagnostic = body.trim();
        Self {
            details: (!diagnostic.is_empty())
                .then(|| ProviderDetails::new(&fields, diagnostic.to_owned())),
            retry_after: retry::retry_after(headers),
            should_retry: retry::should_retry(headers),
            ..Self::classify(Some(status), code, body)
        }
    }

    fn code(fields: &[&Value], status: Option<u16>) -> Option<Cause> {
        let mut transient = None;
        for field in fields {
            for key in ["code", "type", "status"] {
                let Some(text) = field[key].as_str() else {
                    continue;
                };
                if status == Some(401)
                    && (text.eq_ignore_ascii_case("unauthorized")
                        || text.eq_ignore_ascii_case("authentication_error"))
                {
                    continue;
                }
                if let Some(cause) = Cause::code(text) {
                    if !cause.transient() {
                        return Some(cause);
                    }
                    transient = transient.or(Some(cause));
                }
            }
        }
        transient
    }

    pub(crate) fn error_status(fields: &[&Value]) -> Option<u16> {
        [
            "status",
            "status_code",
            "http_status",
            "http_status_code",
            "code",
        ]
        .into_iter()
        .find_map(|key| fields.iter().find_map(|field| status_number(&field[key])))
    }

    pub(crate) fn frame(value: &Value) -> Self {
        let response = &value["response"];
        let fields = [&response["error"], &value["error"], response, value];
        let error = fields[..2].iter().find(|field| !field.is_null());
        let diagnostic = error.map_or(value, |error| *error).to_string();
        let details = Some(ProviderDetails::new(&fields, diagnostic));
        let status = Self::error_status(&fields);
        if fields.iter().any(|field| {
            ["code", "type", "message"]
                .iter()
                .any(|key| field[*key].as_str().is_some_and(context_overflow))
        }) {
            return Self {
                status,
                details,
                ..Self::new(Cause::Overflow)
            };
        }
        let message = fields
            .iter()
            .find_map(|field| field["message"].as_str().or_else(|| field.as_str()))
            .unwrap_or_default();
        Self {
            details,
            retry_after: fields.into_iter().find_map(retry_after),
            ..Self::classify(status, Self::code(&fields, status), message)
        }
    }

    fn classify(status: Option<u16>, code: Option<Cause>, message: &str) -> Self {
        let cause = match (status, code) {
            _ if context_overflow(message) => Cause::Overflow,
            (Some(401..=403), Some(Cause::Rejected)) => Cause::Account,
            (_, Some(terminal)) if !terminal.transient() => terminal,
            (Some(429), _) => Cause::RateLimited,
            (Some(503), _) => Cause::Unavailable,
            (Some(529), _) => Cause::Overloaded,
            (Some(n), _) if retry::retryable_status_with_body(n, message) => Cause::Server,
            (Some(401..=403), _) => Cause::Account,
            (Some(404), _) => Cause::ModelUnavailable,
            (Some(_), _) => Cause::Rejected,
            (None, Some(cause)) => cause,
            (None, None) => Cause::message(message).unwrap_or(Cause::Failed),
        };
        Self {
            status,
            ..Self::new(cause)
        }
    }

    pub(super) const fn transient(&self) -> bool {
        match self.should_retry {
            Some(value) => value,
            None => self.cause.transient(),
        }
    }

    pub(super) fn diagnostic(&mut self, api_key: Option<&str>) -> Option<String> {
        let details = self.details.as_deref_mut()?;
        if let Some(key) = api_key.filter(|key| !key.is_empty()) {
            for value in [
                &mut details.error_type,
                &mut details.code,
                &mut details.message,
            ]
            .into_iter()
            .flatten()
            {
                *value = value.replace(key, "[REDACTED]");
            }
            details.diagnostic = details.diagnostic.replace(key, "[REDACTED]");
        }
        Some(std::mem::take(&mut details.diagnostic))
    }

    pub(super) fn failure(self, attempts: u32, elapsed: Duration) -> NanocodeError {
        NanocodeError::Response(BackendError(Box::new(ProviderFailure {
            problem: self,
            attempts,
            elapsed,
        })))
    }
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.cause.description())?;
        if let Some(status) = self.status {
            write!(f, " (HTTP {status})")?;
        }
        Ok(())
    }
}

impl From<Problem> for NanocodeError {
    fn from(problem: Problem) -> Self {
        Self::MalformedResponse {
            detail: problem.cause.description(),
        }
    }
}

fn retry_after(field: &Value) -> Option<Duration> {
    let delay = |value: &Value, scale: f64| {
        let amount = value
            .as_f64()
            .or_else(|| value.as_str()?.trim().parse().ok())?;
        Duration::try_from_secs_f64(amount / scale).ok()
    };
    delay(&field["retry_after"], 1.0)
        .or_else(|| delay(&field["retry_after_ms"], 1000.0))
        .or_else(|| {
            field["headers"]
                .as_object()?
                .iter()
                .find_map(|(key, value)| {
                    if key.eq_ignore_ascii_case("retry-after-ms") {
                        delay(value, 1000.0)
                    } else if key.eq_ignore_ascii_case("retry-after") {
                        delay(value, 1.0)
                    } else {
                        None
                    }
                })
        })
}

fn status_number(value: &Value) -> Option<u16> {
    let number = match value {
        Value::String(text) => text.parse().ok()?,
        _ => u16::try_from(value.as_u64()?).ok()?,
    };
    (400..=599).contains(&number).then_some(number)
}

#[must_use]
pub fn context_overflow(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("context_length_exceeded")
        || lower.contains("context_window_exceeded")
        || lower.contains("prompt is too long")
        || lower.contains("maximum context length")
        || lower.contains("exceed context limit")
        || lower.contains("exceeds the context window")
        || lower.contains("exceeds the maximum number of tokens")
        || (lower.contains("input token count") && lower.contains("exceed"))
        || (lower.contains("input length")
            && lower.contains("max_tokens")
            && lower.contains("exceed"))
}

#[derive(Clone)]
struct ProviderDetails {
    diagnostic: String,
    error_type: Option<String>,
    code: Option<String>,
    message: Option<String>,
}

impl ProviderDetails {
    fn new(fields: &[&Value], diagnostic: String) -> Box<Self> {
        let field = |key: &str| {
            fields.iter().find_map(|v| match &v[key] {
                Value::String(s) => Some(s.clone()),
                Value::Number(n) => Some(n.to_string()),
                _ => None,
            })
        };
        let message =
            field("message").or_else(|| fields.iter().find_map(|v| v.as_str().map(str::to_owned)));
        Box::new(Self {
            error_type: field("type"),
            code: field("code"),
            message: message.or_else(|| {
                fields
                    .iter()
                    .all(|v| v.is_null())
                    .then(|| diagnostic.clone())
            }),
            diagnostic,
        })
    }
}

impl fmt::Debug for ProviderDetails {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

#[derive(Debug)]
pub struct ProviderFailure {
    problem: Problem,
    attempts: u32,
    elapsed: Duration,
}

impl ProviderFailure {
    #[must_use]
    pub fn error_type(&self) -> Option<&str> {
        self.problem.details.as_ref()?.error_type.as_deref()
    }

    #[must_use]
    pub fn code(&self) -> Option<&str> {
        self.problem.details.as_ref()?.code.as_deref()
    }

    #[must_use]
    pub fn message(&self) -> Option<&str> {
        self.problem.details.as_ref()?.message.as_deref()
    }

    #[must_use]
    pub const fn cause(&self) -> Cause {
        self.problem.cause
    }

    #[must_use]
    pub const fn status(&self) -> Option<u16> {
        self.problem.status
    }

    #[must_use]
    pub const fn transient(&self) -> bool {
        self.problem.transient()
    }

    #[must_use]
    pub fn get(error: &NanocodeError) -> Option<&Self> {
        let NanocodeError::Response(backend) = error else {
            return None;
        };
        backend.as_any().downcast_ref()
    }

    #[must_use]
    pub const fn overflow(&self) -> bool {
        matches!(self.problem.cause, Cause::Overflow)
    }
}

impl fmt::Display for ProviderFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let plural = if self.attempts == 1 { "" } else { "s" };
        write!(
            f,
            "{} after {} attempt{plural} ",
            self.problem, self.attempts
        )?;
        match self.elapsed.as_secs() {
            0 => f.write_str("in under a second."),
            1 => f.write_str("over 1 second."),
            seconds => write!(f, "over {seconds} seconds."),
        }
    }
}

impl std::error::Error for ProviderFailure {}

impl BackendFailure for ProviderFailure {
    fn retryable(&self) -> bool {
        false
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_exposes_http_status_when_present() {
        let http = ProviderFailure {
            problem: Problem::http(402, "", &HeaderMap::new()),
            attempts: 1,
            elapsed: Duration::ZERO,
        };
        let non_http = ProviderFailure {
            problem: Problem::new(Cause::Failed),
            attempts: 1,
            elapsed: Duration::ZERO,
        };

        assert_eq!(http.status(), Some(402));
        assert_eq!(non_http.status(), None);
    }
}
