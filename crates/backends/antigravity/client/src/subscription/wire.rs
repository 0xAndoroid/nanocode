use super::{CLIENT_SECRET, TOKEN_URL, now};
use crate::http::{SUBSCRIPTION_BASE_URL, USER_AGENT_SUBSCRIPTION};
use nanocode_http::Method;
use nanocode_http::header::{HeaderMap, HeaderValue};
use nanocode_http::layer::{Request, Sender};
use nanocode_sync::StreamExt;
use nanocode_sys::base64::URL_SAFE_NO_PAD;
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::Duration;

const REQUEST_TIMEOUT_SECS: u64 = 30;
const ONBOARD_INTERVAL_SECS: u64 = 1;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(REQUEST_TIMEOUT_SECS);
const ONBOARD_INTERVAL: Duration = Duration::from_secs(ONBOARD_INTERVAL_SECS);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum WireError {
    InvalidGrant(String),
    Refused(String),
    Transient(String),
    InvalidResponse(String),
}

impl WireError {
    pub(super) fn into_message(self) -> String {
        match self {
            Self::InvalidGrant(message)
            | Self::Refused(message)
            | Self::Transient(message)
            | Self::InvalidResponse(message) => message,
        }
    }
}

#[derive(Deserialize)]
pub(super) struct Token {
    pub access_token: String,
    pub refresh_token: Option<String>,
    expires_in: u64,
    token_type: Option<String>,
    id_token: Option<String>,
}

#[derive(Deserialize)]
struct IdClaims {
    sub: String,
}

impl Token {
    pub fn expiry(&self, started: u64) -> Result<u64, WireError> {
        if self.access_token.trim().is_empty()
            || self.expires_in == 0
            || self
                .token_type
                .as_deref()
                .is_some_and(|kind| !kind.eq_ignore_ascii_case("bearer"))
        {
            return Err(WireError::InvalidResponse(
                "Google returned an invalid Antigravity access token".into(),
            ));
        }
        started
            .checked_add(self.expires_in)
            .filter(|expiry| *expiry > now())
            .ok_or_else(|| {
                WireError::InvalidResponse(
                    "Google returned an invalid Antigravity token expiry".into(),
                )
            })
    }
}

impl Token {
    pub fn subject(&self) -> Result<Option<String>, String> {
        let Some(id_token) = &self.id_token else {
            return Ok(None);
        };
        id_token
            .split('.')
            .nth(1)
            .and_then(|payload| URL_SAFE_NO_PAD.decode(payload).ok())
            .and_then(|payload| serde_json::from_slice::<IdClaims>(&payload).ok())
            .map(|claims| claims.sub)
            .filter(|subject| !subject.trim().is_empty())
            .map(Some)
            .ok_or_else(|| "Google returned an invalid Antigravity ID token".into())
    }
}

fn redact(text: &str, secrets: &[&str]) -> String {
    let mut sanitized = text.trim().to_owned();
    if !CLIENT_SECRET.is_empty() {
        sanitized = sanitized.replace(CLIENT_SECRET, "[REDACTED]");
    }
    for secret in secrets {
        if !secret.is_empty() {
            sanitized = sanitized.replace(secret, "[REDACTED]");
        }
    }
    sanitized
}

fn non_success_error(status: u16, bytes: &[u8]) -> WireError {
    assert!(!(200..300).contains(&status));
    if (400..500).contains(&status) {
        let body = serde_json::from_slice::<Value>(bytes).unwrap_or_default();
        match body.get("error").and_then(Value::as_str) {
            Some("invalid_grant") => {
                return WireError::InvalidGrant(
                    "Google revoked the Antigravity refresh token (invalid_grant); sign in again"
                        .into(),
                );
            }
            Some("unauthorized_client") => {
                return WireError::Refused(
                    "Google refused the Antigravity client (unauthorized_client); sign in again"
                        .into(),
                );
            }
            _ => {}
        }
    }
    WireError::Transient(format!("Antigravity authentication returned HTTP {status}"))
}

async fn call(sender: &dyn Sender, request: Request, secrets: &[&str]) -> Result<Value, WireError> {
    let operation = async {
        let response = sender.send(request).await.map_err(|error| {
            let detail = redact(error.detail(), secrets);
            WireError::Transient(format!(
                "Antigravity authentication request failed; its outcome may be unknown: {detail}"
            ))
        })?;
        let status = response.status.as_u16();
        let mut stream = response.body;
        let mut bytes = Vec::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|error| {
                let detail = redact(error.detail(), secrets);
                WireError::Transient(format!(
                    "Antigravity authentication response was interrupted: {detail}"
                ))
            })?;
            bytes.extend_from_slice(&chunk);
        }
        if !(200..300).contains(&status) {
            return Err(non_success_error(status, &bytes));
        }
        serde_json::from_slice(&bytes).map_err(|error| {
            WireError::InvalidResponse(format!(
                "Antigravity authentication returned invalid JSON: {error}"
            ))
        })
    };
    nanocode_platform::timeout(REQUEST_TIMEOUT, operation)
        .await
        .map_err(|_| {
            WireError::Transient(
                "Antigravity authentication request timed out; its outcome is unknown".into(),
            )
        })?
}

pub(super) async fn token(sender: &dyn Sender, pairs: &[(&str, &str)]) -> Result<Token, WireError> {
    let mut pairs = pairs.to_vec();
    pairs.sort_by_key(|(key, _)| *key);
    let secrets: Vec<&str> = pairs
        .iter()
        .filter(|(key, _)| {
            matches!(
                *key,
                "refresh_token" | "client_secret" | "code" | "code_verifier"
            )
        })
        .map(|(_, value)| *value)
        .collect();
    let mut body = nanocode_url::form::Serializer::new(String::new());
    body.extend_pairs(pairs);
    let mut headers = HeaderMap::new();
    headers.insert(
        "content-type",
        HeaderValue::from_static("application/x-www-form-urlencoded"),
    );
    headers.insert("user-agent", HeaderValue::from_static("Go-http-client/1.1"));
    let value = call(
        sender,
        Request {
            method: Method::POST,
            url: TOKEN_URL.to_owned(),
            headers,
            body: body.finish().into_bytes().into(),
        },
        &secrets,
    )
    .await?;
    serde_json::from_value(value).map_err(|_| {
        WireError::InvalidResponse("Google returned an invalid Antigravity token response".into())
    })
}

async fn api_request(
    sender: &dyn Sender,
    token: &str,
    method: Method,
    path: &str,
    body: Option<Value>,
) -> Result<Value, String> {
    let mut headers = HeaderMap::new();
    if body.is_some() {
        headers.insert("content-type", HeaderValue::from_static("application/json"));
    }
    let mut bearer = HeaderValue::from_str(&format!("Bearer {token}"))
        .map_err(|_| "Google returned a token that cannot be used as a bearer credential")?;
    bearer.set_sensitive(true);
    headers.insert("authorization", bearer);
    headers.insert(
        "user-agent",
        HeaderValue::from_static(USER_AGENT_SUBSCRIPTION),
    );
    call(
        sender,
        Request {
            method,
            url: format!("{SUBSCRIPTION_BASE_URL}/{path}"),
            headers,
            body: body
                .map(|body| body.to_string().into_bytes())
                .unwrap_or_default()
                .into(),
        },
        &[token],
    )
    .await
    .map_err(WireError::into_message)
}

async fn api(sender: &dyn Sender, token: &str, action: &str, body: Value) -> Result<Value, String> {
    api_request(
        sender,
        token,
        Method::POST,
        &format!("v1internal:{action}"),
        Some(body),
    )
    .await
}

fn project(value: &Value) -> Result<String, String> {
    match value.get("cloudaicompanionProject") {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(project)) => Ok(project.clone()),
        _ => Err("Antigravity returned an invalid managed project".into()),
    }
}

async fn load(sender: &dyn Sender, token: &str) -> Result<Value, String> {
    api(
        sender,
        token,
        "loadCodeAssist",
        json!({"metadata":{"ideType":"ANTIGRAVITY"}}),
    )
    .await
}

async fn onboard(sender: &dyn Sender, token: &str) -> Result<(), String> {
    let operation = async {
        let mut response = api(
            sender,
            token,
            "onboardUser",
            json!({
                "tierId":"free-tier",
                "metadata":{"ideType":"ANTIGRAVITY"}
            }),
        )
        .await?;
        loop {
            if response.get("error").is_some_and(|error| !error.is_null()) {
                return Err("Antigravity onboarding failed; finish account setup in Antigravity and sign in again".into());
            }
            if response.get("done").and_then(Value::as_bool) == Some(true) {
                let valid = response
                    .pointer("/response/@type")
                    .and_then(Value::as_str)
                    .is_some_and(|kind| {
                        kind.rsplit('/').next()
                            == Some("google.internal.cloud.code.v1internal.OnboardUserResponse")
                    });
                return if valid {
                    Ok(())
                } else {
                    Err("Antigravity returned an invalid onboarding response; sign in again".into())
                };
            }
            let name = response
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| {
                    !name.is_empty()
                        && name.split('/').all(|part| {
                            !part.is_empty()
                                && part != "."
                                && part != ".."
                                && part.bytes().all(|byte| {
                                    byte.is_ascii_alphanumeric()
                                        || matches!(byte, b'-' | b'_' | b'.')
                                })
                        })
                })
                .ok_or_else(|| "Antigravity returned an invalid onboarding operation".to_owned())?;
            let path = format!("v1internal/{name}");
            nanocode_platform::sleep(ONBOARD_INTERVAL).await;
            response = api_request(sender, token, Method::GET, &path, None).await?;
        }
    };
    nanocode_platform::timeout(REQUEST_TIMEOUT, operation)
        .await
        .map_err(|_| {
            "Antigravity onboarding timed out; its outcome is unknown, finish account setup in Antigravity and sign in again"
                .to_owned()
        })?
}

pub(super) async fn discover_project(sender: &dyn Sender, token: &str) -> Result<String, String> {
    let mut loaded = load(sender, token).await?;
    let free_allowed = loaded
        .get("allowedTiers")
        .and_then(Value::as_array)
        .is_some_and(|tiers| {
            tiers
                .iter()
                .any(|tier| tier.get("id").and_then(Value::as_str) == Some("free-tier"))
        });
    let free_ineligible = loaded
        .get("ineligibleTiers")
        .and_then(Value::as_array)
        .is_some_and(|tiers| {
            tiers
                .iter()
                .any(|tier| tier.get("tierId").and_then(Value::as_str) == Some("free-tier"))
        });
    if !free_allowed && free_ineligible {
        return Err("This Google account is not eligible for Antigravity; finish account validation in Antigravity and sign in again".into());
    }
    if loaded.get("currentTier").is_none_or(Value::is_null) {
        onboard(sender, token).await?;
        loaded = load(sender, token).await?;
    }
    project(&loaded)
}

fn project_body(project: &str) -> Value {
    if project.is_empty() {
        json!({})
    } else {
        json!({ "project": project })
    }
}

pub(super) async fn available_models(
    sender: &dyn Sender,
    token: &str,
    project: &str,
) -> Result<Value, String> {
    api(sender, token, "fetchAvailableModels", project_body(project)).await
}

pub(super) async fn quota_summary(
    sender: &dyn Sender,
    token: &str,
    project: &str,
) -> Result<Value, String> {
    api(
        sender,
        token,
        "retrieveUserQuotaSummary",
        project_body(project),
    )
    .await
}
