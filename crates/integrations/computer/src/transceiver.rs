use crate::stream::sim;
use nanocode_sync::Atom;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

pub const DEFAULT_SIGNALING_URL: &str = "https://chatgpt.com/realtime/sd";
pub const USER_AGENT: &str = "Skydive/1.0 (macOS)";
pub const CODEX_OAUTH_CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
pub const CODEX_OAUTH_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
pub const CODEX_OAUTH_AUTHORIZE_URL: &str = "https://auth.openai.com/oauth/authorize";
pub const CODEX_OAUTH_REDIRECT_URI: &str = "http://127.0.0.1:1455/auth/callback";
pub const DATA_CHANNEL_LABEL: &str = "";
pub const DATA_CHANNEL_ID: u16 = 0;
pub const DATA_CHANNEL_NEGOTIATED: bool = true;
pub const ANSWER_MAX_BYTES: usize = 131_072;
pub const INPUT_TEXT_MAX_BYTES: usize = 8_192;
pub const EVENT_MAX_BYTES: usize = 65_536;
pub const MAX_UPDATES_PER_BATCH: usize = 64;
pub const MAX_INK_POINTS: usize = 512;
pub const MAX_PICTURES: usize = 256;
pub const HANDSHAKE_TIMEOUT_MS: u64 = 15_000;
pub const CALL_LIFETIME_MS: u64 = 600_000;
pub const HOLD_WATCHDOG_MS: u64 = 10_000;
pub const ICE_RECONNECT_WINDOW_MS: u64 = 20_000;
pub const ACCESS_DENIED_MESSAGE: &str =
    "This ChatGPT account does not have Skydive access enabled for /realtime/sd.";

pub const STIME_HEADER: [u8; 18] = [
    0x05, 0x28, 0x76, 0x8b, 0xb5, 0x8b, 0x6d, 0x65, 0x47, 0x3f, 0xa6, 0x8d, 0x53, 0x54, 0x49, 0x4d,
    0x45, 0x03,
];
pub const STIME_HEADROOM: usize = 72;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransceiverError {
    InvalidSignalingUrl(String),
    InvalidCredential(String),
    Oversized {
        kind: &'static str,
        bytes: usize,
        limit: usize,
    },
    InvalidJson(String),
    InvalidEvent(String),
    InvalidCommand(String),
    InvalidBootstrap(String),
    SessionMismatch(String),
    SequenceError(String),
    AccessDenied(String),
    SignalingRejected {
        status: u16,
        category: String,
    },
    Disconnected(String),
}

impl fmt::Display for TransceiverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSignalingUrl(msg) => write!(f, "Invalid Skydive signaling URL: {msg}"),
            Self::InvalidCredential(msg) => write!(f, "{msg}"),
            Self::Oversized { kind, bytes, limit } => {
                write!(
                    f,
                    "Skydive {kind} exceeds the {limit}-byte limit ({bytes} bytes)."
                )
            }
            Self::InvalidJson(msg) => write!(f, "Skydive event contains invalid JSON: {msg}"),
            Self::InvalidEvent(msg) => write!(f, "Invalid Skydive event: {msg}"),
            Self::InvalidCommand(msg) => write!(f, "Invalid Skydive command: {msg}"),
            Self::InvalidBootstrap(msg) => write!(f, "Invalid Skydive answer: {msg}"),
            Self::SessionMismatch(msg) => write!(f, "{msg}"),
            Self::SequenceError(msg) => write!(f, "{msg}"),
            Self::AccessDenied(msg) => write!(f, "{msg}"),
            Self::SignalingRejected { status, category } => {
                if category.is_empty() {
                    write!(f, "Skydive HTTP {status}")
                } else {
                    write!(f, "Skydive HTTP {status} ({category})")
                }
            }
            Self::Disconnected(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for TransceiverError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Platform {
    Macos,
    Android,
}

impl Platform {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Macos => "macos",
            Self::Android => "android",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseReason {
    ClientClosed,
    Hangup,
    Expired,
    ProtocolError,
    ServerClosed,
}

impl CloseReason {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClientClosed => "client_closed",
            Self::Hangup => "hangup",
            Self::Expired => "expired",
            Self::ProtocolError => "protocol_error",
            Self::ServerClosed => "server_closed",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct OfferConfig {
    pub platform: Platform,
    pub reasoning_effort: ReasoningEffort,
    pub drawing_supported: bool,
    pub command_extensions: Vec<String>,
    pub input: Vec<Value>,
}

impl Default for OfferConfig {
    fn default() -> Self {
        Self {
            platform: Platform::Macos,
            reasoning_effort: ReasoningEffort::Low,
            drawing_supported: true,
            command_extensions: vec!["hangup".to_owned()],
            input: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnswerPayload {
    pub session_id: String,
    pub transport_type: String,
    pub sdp: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignalingErrorCategory {
    pub category: &'static str,
    pub access_denied: bool,
}

pub fn resolve_signaling_url(raw: &str) -> Result<String, TransceiverError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return Err(TransceiverError::InvalidSignalingUrl(
            "empty or contains whitespace".into(),
        ));
    }
    let Some(rest) = trimmed.strip_prefix("https://") else {
        return Err(TransceiverError::InvalidSignalingUrl(format!(
            "unsupported scheme in {trimmed}"
        )));
    };
    let without_query = rest.split(['?', '#']).next().unwrap_or_default();
    let host = without_query.split('/').next().unwrap_or_default();
    if host.is_empty() || host.starts_with(':') {
        return Err(TransceiverError::InvalidSignalingUrl("missing host".into()));
    }
    Ok(format!("https://{without_query}"))
}

pub fn validate_bearer_token(token: &str) -> Result<&str, TransceiverError> {
    if token.is_empty()
        || token.chars().any(char::is_whitespace)
        || token.to_ascii_lowercase().starts_with("bearer")
    {
        return Err(TransceiverError::InvalidCredential(
            "Use the credential by itself, without spaces or the 'Bearer' prefix.".into(),
        ));
    }
    Ok(token)
}

pub fn build_offer_headers(token: &str) -> Result<Vec<(String, String)>, TransceiverError> {
    let clean = validate_bearer_token(token)?;
    Ok(vec![
        ("Authorization".to_owned(), format!("Bearer {clean}")),
        ("Content-Type".to_owned(), "application/json".to_owned()),
        ("User-Agent".to_owned(), USER_AGENT.to_owned()),
    ])
}

#[must_use]
pub fn build_oauth_refresh_body(refresh_token: &str) -> String {
    format!(
        "grant_type=refresh_token&refresh_token={}&client_id={}",
        percent_encode(refresh_token),
        percent_encode(CODEX_OAUTH_CLIENT_ID)
    )
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(byte));
        } else {
            let _ = fmt::write(&mut out, format_args!("%{byte:02X}"));
        }
    }
    out
}

pub fn encode_offer_payload(sdp: &str, config: &OfferConfig) -> Result<String, TransceiverError> {
    if !sdp.starts_with("v=0") {
        return Err(TransceiverError::InvalidBootstrap(
            "Offer SDP must start with v=0".into(),
        ));
    }
    let payload = json!({
        "session": {
            "type": "skydive",
            "computer": {
                "platform": config.platform.as_str(),
                "reasoning_effort": config.reasoning_effort.as_str(),
                "command_extensions": config.command_extensions,
                "timing": {
                    "sleep_mode": "relative",
                    "client_monotonic": true,
                    "client_action_freshness": true,
                },
                "keyboard": {
                    "keys": [],
                    "symbolic_hotkeys": [],
                },
                "drawing": {
                    "supported": config.drawing_supported,
                },
                "previews": [],
            },
            "input": config.input,
        },
        "transport": {
            "type": "webrtc",
            "dcid": DATA_CHANNEL_ID,
            "sdp": sdp,
        },
    });
    serde_json::to_string(&payload).map_err(|err| TransceiverError::InvalidJson(err.to_string()))
}

pub fn decode_answer_payload(raw: &str) -> Result<AnswerPayload, TransceiverError> {
    if raw.len() > ANSWER_MAX_BYTES && !sim::mutated(sim::Mutation::IgnoreTransceiverLimits) {
        return Err(TransceiverError::Oversized {
            kind: "signaling answer",
            bytes: raw.len(),
            limit: ANSWER_MAX_BYTES,
        });
    }
    let val: Value =
        serde_json::from_str(raw).map_err(|err| TransceiverError::InvalidJson(err.to_string()))?;
    let Some(obj) = val.as_object() else {
        return Err(TransceiverError::InvalidBootstrap("Expected object".into()));
    };
    let Some(session) = obj.get("session").and_then(Value::as_object) else {
        return Err(TransceiverError::InvalidBootstrap("Missing session".into()));
    };
    let Some(transport) = obj.get("transport").and_then(Value::as_object) else {
        return Err(TransceiverError::InvalidBootstrap(
            "Missing transport".into(),
        ));
    };
    let Some(transport_type) = transport.get("type").and_then(Value::as_str) else {
        return Err(TransceiverError::InvalidBootstrap(
            "Missing transport.type".into(),
        ));
    };
    if transport_type != "webrtc" {
        return Err(TransceiverError::InvalidBootstrap(
            "Unsupported transport.type".into(),
        ));
    }
    if let Some(raw_dcid) = transport.get("dcid")
        && raw_dcid.as_u64() != Some(u64::from(DATA_CHANNEL_ID))
    {
        return Err(TransceiverError::InvalidBootstrap("Invalid dcid".into()));
    }
    let Some(session_id) = session.get("id").and_then(Value::as_str) else {
        return Err(TransceiverError::InvalidBootstrap(
            "Missing session.id".into(),
        ));
    };
    if !is_valid_identifier(session_id) {
        return Err(TransceiverError::InvalidBootstrap(
            "Invalid session.id".into(),
        ));
    }
    let Some(sdp) = transport.get("sdp").and_then(Value::as_str) else {
        return Err(TransceiverError::InvalidBootstrap("Missing sdp".into()));
    };
    if !sdp.starts_with("v=0") {
        return Err(TransceiverError::InvalidBootstrap(
            "Answer SDP must start with v=0".into(),
        ));
    }
    Ok(AnswerPayload {
        session_id: session_id.to_owned(),
        transport_type: transport_type.to_owned(),
        sdp: sdp.to_owned(),
    })
}

pub fn validate_h264_only_sdp(sdp: &str) -> Result<(), TransceiverError> {
    let mut in_video = false;
    let mut has_h264 = false;
    for raw_line in sdp.lines() {
        let line = raw_line.trim_end_matches('\r');
        if let Some(media) = line.strip_prefix("m=") {
            in_video = media.starts_with("video ");
            continue;
        }
        if !in_video {
            continue;
        }
        if let Some(rtpmap) = line.strip_prefix("a=rtpmap:") {
            let codec = rtpmap
                .split_once(' ')
                .map(|(_, rhs)| rhs)
                .unwrap_or_default()
                .split('/')
                .next()
                .unwrap_or_default()
                .to_ascii_uppercase();
            if codec == "H264" {
                has_h264 = true;
            } else if matches!(codec.as_str(), "VP8" | "VP9" | "AV1" | "H265") {
                return Err(TransceiverError::InvalidBootstrap(format!(
                    "Non-H264 video codec present in offer SDP: {codec}"
                )));
            }
        }
    }
    if !has_h264 {
        return Err(TransceiverError::InvalidBootstrap(
            "Offer SDP video m-line missing H264 codec".into(),
        ));
    }
    Ok(())
}

#[must_use]
pub fn categorize_signaling_error(status: u16, body: Option<&[u8]>) -> SignalingErrorCategory {
    if status == 401 {
        return SignalingErrorCategory {
            category: "access",
            access_denied: false,
        };
    }
    if status == 403 {
        return SignalingErrorCategory {
            category: "access",
            access_denied: true,
        };
    }
    if status != 400 {
        return SignalingErrorCategory {
            category: "",
            access_denied: false,
        };
    }
    let Some(bytes) = body.filter(|b| !b.is_empty()) else {
        return SignalingErrorCategory {
            category: "empty",
            access_denied: false,
        };
    };
    let capped = bytes.get(..bytes.len().min(8_192)).unwrap_or(bytes);
    let message = String::from_utf8_lossy(capped).to_ascii_lowercase();
    let trimmed = message.trim();
    if trimmed.is_empty() {
        return SignalingErrorCategory {
            category: "empty",
            access_denied: false,
        };
    }
    if message.contains("<html") {
        return SignalingErrorCategory {
            category: "html",
            access_denied: false,
        };
    }
    if message.contains("platform") || message.contains("macos") || message.contains("android") {
        return SignalingErrorCategory {
            category: "platform",
            access_denied: false,
        };
    }
    let words = message.replace(['_', '-'], " ");
    const ENTITLEMENT_MARKERS: [&str; 12] = [
        "entitlement",
        "access denied",
        "no access",
        "not have access",
        "n’t have access",
        "n't have access",
        "skydive access required",
        "forbidden",
        "not entitled",
        "permission denied",
        "skydive not enabled",
        "skydive is not enabled",
    ];
    if ENTITLEMENT_MARKERS.iter().any(|m| words.contains(m)) {
        return SignalingErrorCategory {
            category: "entitlement",
            access_denied: true,
        };
    }
    const ACCESS_MARKERS: [&str; 9] = [
        "permission",
        "access",
        "unauthorized",
        "not allowed",
        "unsupported client",
        "entitlement",
        "forbidden",
        "not enabled",
        "authorization",
    ];
    if ACCESS_MARKERS.iter().any(|m| message.contains(m)) {
        return SignalingErrorCategory {
            category: "access",
            access_denied: false,
        };
    }
    if message.contains("sdp") || message.contains("webrtc") {
        return SignalingErrorCategory {
            category: "transport",
            access_denied: false,
        };
    }
    const FIELD_MARKERS: [&str; 13] = [
        "keyboard",
        "command_extensions",
        "timing",
        "reasoning_effort",
        "drawing",
        "previews",
        "model",
        "audio",
        "video",
        "transport",
        "computer",
        "input",
        "session",
    ];
    for field in FIELD_MARKERS {
        if message.contains(field) {
            return SignalingErrorCategory {
                category: field,
                access_denied: false,
            };
        }
    }
    if message.contains("missing") || message.contains("required") || message.contains("validation")
    {
        return SignalingErrorCategory {
            category: "schema",
            access_denied: false,
        };
    }
    SignalingErrorCategory {
        category: if trimmed.starts_with('{') {
            "json"
        } else {
            "other"
        },
        access_denied: false,
    }
}

#[must_use]
pub fn classify_service_error(
    code: Option<&str>,
    message: Option<&str>,
    before_creation: bool,
) -> TransceiverError {
    let mut joined = String::new();
    if let Some(c) = code {
        joined.push_str(c);
        joined.push(' ');
    }
    if let Some(m) = message {
        joined.push_str(m);
    }
    let lowered = joined.to_ascii_lowercase();
    let terms: Vec<&str> = lowered
        .split(|ch: char| !ch.is_ascii_alphabetic())
        .filter(|s| !s.is_empty())
        .collect();
    let phrase = terms.join(" ");
    const ENTITLEMENT_PHRASES: [&str; 12] = [
        "entitlement",
        "forbidden",
        "not entitled",
        "access denied",
        "permission denied",
        "no access",
        "not have access",
        "don t have access",
        "doesn t have access",
        "skydive access required",
        "skydive not enabled",
        "skydive is not enabled",
    ];
    if before_creation && ENTITLEMENT_PHRASES.iter().any(|p| phrase.contains(p)) {
        return TransceiverError::AccessDenied(ACCESS_DENIED_MESSAGE.to_owned());
    }
    let mut seen = BTreeSet::new();
    let mut categories = Vec::new();
    for term in terms {
        if is_known_error_term(term) && seen.insert(term) {
            categories.push(term);
        }
    }
    if categories.is_empty() {
        TransceiverError::Disconnected("Skydive service error".into())
    } else {
        TransceiverError::Disconnected(format!("Skydive service error ({})", categories.join(",")))
    }
}

fn is_known_error_term(term: &str) -> bool {
    matches!(
        term,
        "access"
            | "denied"
            | "forbidden"
            | "unauthorized"
            | "entitlement"
            | "authentication"
            | "quota"
            | "limit"
            | "platform"
            | "macos"
            | "android"
            | "keyboard"
            | "keys"
            | "drawing"
            | "previews"
            | "reasoning"
            | "extensions"
            | "timing"
            | "monotonic"
            | "freshness"
            | "model"
            | "context"
            | "input"
            | "audio"
            | "video"
            | "transport"
            | "computer"
            | "session"
            | "unsupported"
            | "invalid"
            | "missing"
            | "required"
            | "unknown"
            | "expected"
            | "allowed"
            | "unavailable"
            | "command"
            | "status"
            | "result"
            | "results"
            | "interrupted"
            | "cancelled"
            | "failed"
            | "code"
            | "timestamp"
            | "error"
            | "value"
    )
}

pub fn inject_stime_sei(
    input: &[u8],
    ntp_ms: u64,
    elapsed_us: i64,
) -> Result<Vec<u8>, TransceiverError> {
    let mut cut = None;
    if input.len() >= 4 {
        let limit = input.len() - 3;
        for i in 0..limit {
            let b0 = input.get(i).copied().unwrap_or(1);
            let b1 = input.get(i + 1).copied().unwrap_or(1);
            let b2 = input.get(i + 2).copied().unwrap_or(0);
            let b3 = input.get(i + 3).copied().unwrap_or(0);
            if b0 == 0 && b1 == 0 && b2 == 1 {
                let nal_type = b3 & 0x1F;
                if (1..=5).contains(&nal_type) {
                    cut = Some(i);
                    break;
                }
            }
        }
    }
    let Some(slice_index) = cut else {
        return Err(TransceiverError::InvalidEvent("Missing H.264 slice".into()));
    };
    let at = if slice_index > 0 && input.get(slice_index - 1).copied() == Some(0) {
        slice_index - 1
    } else {
        slice_index
    };
    let ntp_sec = (ntp_ms / 1_000) as u32;
    let ntp_frac = ((((ntp_ms % 1_000) << 32).wrapping_add(999)) / 1_000) as u32;
    let mut payload = Vec::with_capacity(42);
    payload.extend_from_slice(&STIME_HEADER);
    if sim::mutated(sim::Mutation::CorruptStimeSei)
        && let Some(last) = payload.last_mut()
    {
        *last = 0x02;
    }
    payload.extend_from_slice(&ntp_sec.to_be_bytes());
    payload.extend_from_slice(&ntp_frac.to_be_bytes());
    payload.extend_from_slice(&elapsed_us.to_be_bytes());
    payload.extend_from_slice(&i64::MIN.to_be_bytes());

    let mut out = Vec::with_capacity(input.len() + STIME_HEADROOM);
    if let Some(prefix) = input.get(..at) {
        out.extend_from_slice(prefix);
    }
    out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01, 0x06]);
    let mut zeros = 0u8;
    for &byte in &payload {
        if zeros == 2 && byte <= 3 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(byte);
        zeros = if byte == 0 {
            zeros.saturating_add(1)
        } else {
            0
        };
    }
    out.push(0x80);
    if let Some(suffix) = input.get(at..) {
        out.extend_from_slice(suffix);
    }
    Ok(out)
}

#[must_use]
pub fn extract_stime_sei(input: &[u8]) -> Option<(u64, i64)> {
    let mut i = 0usize;
    while i + 4 < input.len() {
        let start_len = if input.get(i..i + 4) == Some(&[0, 0, 0, 1]) {
            4
        } else if input.get(i..i + 3) == Some(&[0, 0, 1]) {
            3
        } else {
            i += 1;
            continue;
        };
        let nal_start = i + start_len;
        let nal_header = *input.get(nal_start)?;
        let mut nal_end = input.len();
        let mut j = nal_start + 1;
        while j + 3 <= input.len() {
            if input.get(j..j + 4) == Some(&[0, 0, 0, 1]) || input.get(j..j + 3) == Some(&[0, 0, 1])
            {
                nal_end = j;
                break;
            }
            j += 1;
        }
        if (nal_header & 0x1F) == 6 {
            let ebsp = input.get(nal_start + 1..nal_end)?;
            let rbsp = unescape_epb(ebsp);
            if rbsp.len() >= 43 && rbsp.get(..18) == Some(&STIME_HEADER) {
                let ntp_sec = u32::from_be_bytes([
                    *rbsp.get(18)?,
                    *rbsp.get(19)?,
                    *rbsp.get(20)?,
                    *rbsp.get(21)?,
                ]);
                let ntp_frac = u32::from_be_bytes([
                    *rbsp.get(22)?,
                    *rbsp.get(23)?,
                    *rbsp.get(24)?,
                    *rbsp.get(25)?,
                ]);
                let elapsed_us = i64::from_be_bytes([
                    *rbsp.get(26)?,
                    *rbsp.get(27)?,
                    *rbsp.get(28)?,
                    *rbsp.get(29)?,
                    *rbsp.get(30)?,
                    *rbsp.get(31)?,
                    *rbsp.get(32)?,
                    *rbsp.get(33)?,
                ]);
                let sentinel = i64::from_be_bytes([
                    *rbsp.get(34)?,
                    *rbsp.get(35)?,
                    *rbsp.get(36)?,
                    *rbsp.get(37)?,
                    *rbsp.get(38)?,
                    *rbsp.get(39)?,
                    *rbsp.get(40)?,
                    *rbsp.get(41)?,
                ]);
                if sentinel == i64::MIN {
                    let sub_ms = (u64::from(ntp_frac) * 1_000) >> 32;
                    let ntp_ms = u64::from(ntp_sec) * 1_000 + sub_ms;
                    return Some((ntp_ms, elapsed_us));
                }
            }
        }
        i = nal_end;
    }
    None
}

fn unescape_epb(ebsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ebsp.len());
    let mut zeros = 0u8;
    for &byte in ebsp {
        if zeros == 2 && byte == 0x03 {
            zeros = 0;
            continue;
        }
        out.push(byte);
        zeros = if byte == 0 {
            zeros.saturating_add(1)
        } else {
            0
        };
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisValue {
    pub absolute: Option<i32>,
    pub relative: Option<i32>,
}

impl AxisValue {
    pub fn resolve(self, origin: Option<i32>) -> Result<i32, TransceiverError> {
        if let (Some(abs), None) = (self.absolute, self.relative)
            && abs >= 0
        {
            return Ok(abs);
        }
        if let (None, Some(rel), Some(orig)) = (self.absolute, self.relative, origin)
            && let Some(pos) = orig.checked_add(rel)
            && pos >= 0
        {
            return Ok(pos);
        }
        Err(TransceiverError::InvalidCommand(
            "Invalid or unanchored move axis".into(),
        ))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct InkStroke {
    pub points: Vec<(u32, u32)>,
    pub color: String,
    pub size: f64,
    pub text: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SkydiveCommand {
    Move {
        x: AxisValue,
        y: AxisValue,
    },
    Click {
        button: String,
        x: Option<f64>,
        y: Option<f64>,
        click_count: u8,
    },
    DragStart {
        button: String,
    },
    Release {
        key: Option<String>,
        button: Option<String>,
    },
    Scroll {
        dx: i32,
        dy: i32,
    },
    Hold {
        key: String,
    },
    Press {
        key: Option<String>,
        character: Option<String>,
    },
    Hotkey {
        name: String,
    },
    Text(String),
    Sleep {
        ms: u64,
    },
    Ink {
        tool: String,
        points: Vec<String>,
        text: Option<String>,
        color: Option<String>,
        gesture: Option<String>,
        size: Option<f64>,
    },
    AnnotationsClear,
    Label(String),
    Stop,
    Hangup,
    Unknown(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommandOp {
    Begin,
    Delta,
    Ready,
    Cancelled,
}

impl CommandOp {
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "begin" => Some(Self::Begin),
            "delta" => Some(Self::Delta),
            "ready" => Some(Self::Ready),
            "cancelled" => Some(Self::Cancelled),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CommandUpdate {
    pub op: CommandOp,
    pub command_id: String,
    pub command_type: Option<String>,
    pub field: Option<String>,
    pub append_text: Option<String>,
    pub append_points: Option<Vec<String>>,
    pub capture_ntp_ms: Option<u64>,
    pub command: Option<SkydiveCommand>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandResultItem {
    pub command_id: String,
    pub status: String,
    pub code: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClientEvent {
    InputTextAppend {
        event_id: String,
        submission_id: String,
        text: String,
    },
    CommandResults {
        event_id: String,
        results: Vec<CommandResultItem>,
        held_modifiers: Vec<String>,
    },
    ToolResultSubmit {
        event_id: String,
        call_id: String,
        status: String,
        output: String,
    },
    SessionClose {
        event_id: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum ServerEvent {
    SessionCreated {
        session_id: String,
    },
    InputAccepted {
        client_event_id: String,
        submission_id: Option<String>,
        delivery: String,
    },
    TelemetryFrame,
    LabelUpdated {
        text: String,
        capture_ntp_ms: Option<u64>,
    },
    ToolCall {
        call_id: String,
    },
    SafetyStarted {
        check_id: String,
    },
    SafetyFinished {
        check_id: String,
        outcome: String,
    },
    Commands {
        batch_seq: u64,
        updates: Vec<CommandUpdate>,
    },
    Closed {
        reason: String,
    },
    Error {
        code: Option<String>,
        message: Option<String>,
    },
}

pub fn encode_client_event(event: &ClientEvent) -> Result<String, TransceiverError> {
    let payload = match event {
        ClientEvent::InputTextAppend {
            event_id,
            submission_id,
            text,
        } => {
            if text.trim().is_empty()
                || (text.len() > INPUT_TEXT_MAX_BYTES
                    && !sim::mutated(sim::Mutation::IgnoreTransceiverLimits))
            {
                return Err(TransceiverError::InvalidEvent(
                    "A typed Skydive instruction is required.".into(),
                ));
            }
            json!({
                "type": "input.text.append",
                "source": "typed",
                "text": text,
                "event_id": event_id,
                "submission_id": submission_id,
            })
        }
        ClientEvent::CommandResults {
            event_id,
            results,
            held_modifiers,
        } => {
            let items: Vec<Value> = results
                .iter()
                .map(|item| {
                    let mut map = Map::new();
                    map.insert(
                        "command_id".to_owned(),
                        Value::String(item.command_id.clone()),
                    );
                    map.insert("status".to_owned(), Value::String(item.status.clone()));
                    if let Some(code) = &item.code {
                        map.insert("code".to_owned(), Value::String(code.clone()));
                    }
                    Value::Object(map)
                })
                .collect();
            json!({
                "type": "computer.command.results",
                "results": items,
                "held_modifiers": held_modifiers,
                "event_id": event_id,
            })
        }
        ClientEvent::ToolResultSubmit {
            event_id,
            call_id,
            status,
            output,
        } => json!({
            "type": "tool.result.submit",
            "call_id": call_id,
            "status": status,
            "output": output,
            "event_id": event_id,
        }),
        ClientEvent::SessionClose { event_id } => json!({
            "type": "session.close",
            "event_id": event_id,
        }),
    };
    let encoded = serde_json::to_string(&payload)
        .map_err(|err| TransceiverError::InvalidJson(err.to_string()))?;
    if encoded.len() > EVENT_MAX_BYTES && !sim::mutated(sim::Mutation::IgnoreTransceiverLimits) {
        return Err(TransceiverError::Oversized {
            kind: "client event",
            bytes: encoded.len(),
            limit: EVENT_MAX_BYTES,
        });
    }
    Ok(encoded)
}

pub fn decode_server_event(raw: &str) -> Result<ServerEvent, TransceiverError> {
    if raw.len() > EVENT_MAX_BYTES && !sim::mutated(sim::Mutation::IgnoreTransceiverLimits) {
        return Err(TransceiverError::Oversized {
            kind: "server event",
            bytes: raw.len(),
            limit: EVENT_MAX_BYTES,
        });
    }
    let val: Value =
        serde_json::from_str(raw).map_err(|err| TransceiverError::InvalidJson(err.to_string()))?;
    let Some(obj) = val.as_object() else {
        return Err(TransceiverError::InvalidJson(
            "Malformed Skydive server event.".into(),
        ));
    };
    let Some(kind) = obj.get("type").and_then(Value::as_str) else {
        return Err(TransceiverError::InvalidJson("Missing event type.".into()));
    };
    match kind {
        "error" => {
            let err_obj = obj.get("error").and_then(Value::as_object);
            let code = err_obj
                .and_then(|e| e.get("code"))
                .or_else(|| obj.get("code"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            let message = err_obj
                .and_then(|e| e.get("message"))
                .or_else(|| obj.get("message"))
                .or_else(|| obj.get("error"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            Ok(ServerEvent::Error { code, message })
        }
        "closed" => Ok(ServerEvent::Closed {
            reason: obj
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        }),
        "session.created" => {
            let id = obj
                .get("session")
                .and_then(Value::as_object)
                .and_then(|s| s.get("id"))
                .and_then(Value::as_str)
                .filter(|s| is_valid_identifier(s))
                .ok_or_else(|| TransceiverError::InvalidEvent("Missing session.id".into()))?;
            Ok(ServerEvent::SessionCreated {
                session_id: id.to_owned(),
            })
        }
        "input.accepted" => Ok(ServerEvent::InputAccepted {
            client_event_id: obj
                .get("client_event_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            submission_id: obj
                .get("submission_id")
                .and_then(Value::as_str)
                .map(str::to_owned),
            delivery: obj
                .get("delivery")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        }),
        "telemetry.frame" => Ok(ServerEvent::TelemetryFrame),
        "computer.label.updated" => {
            let text = obj
                .get("label")
                .and_then(Value::as_object)
                .and_then(|l| l.get("text"))
                .or_else(|| obj.get("label"))
                .or_else(|| obj.get("text"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let capture_ntp_ms = obj
                .get("input_video_capture_ntp_ms")
                .and_then(Value::as_u64);
            Ok(ServerEvent::LabelUpdated {
                text,
                capture_ntp_ms,
            })
        }
        "tool.call" => {
            let call_id = obj
                .get("call_id")
                .and_then(Value::as_str)
                .filter(|s| is_valid_identifier(s))
                .ok_or_else(|| TransceiverError::InvalidEvent("Invalid tool call ID".into()))?;
            Ok(ServerEvent::ToolCall {
                call_id: call_id.to_owned(),
            })
        }
        "computer.safety.started" => {
            let check_id = obj
                .get("check_id")
                .and_then(Value::as_str)
                .filter(|s| is_valid_identifier(s))
                .ok_or_else(|| TransceiverError::InvalidEvent("Invalid safety check ID".into()))?;
            Ok(ServerEvent::SafetyStarted {
                check_id: check_id.to_owned(),
            })
        }
        "computer.safety.finished" => {
            let check_id = obj
                .get("check_id")
                .and_then(Value::as_str)
                .filter(|s| is_valid_identifier(s))
                .ok_or_else(|| TransceiverError::InvalidEvent("Invalid safety check ID".into()))?;
            let outcome = obj
                .get("outcome")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            Ok(ServerEvent::SafetyFinished {
                check_id: check_id.to_owned(),
                outcome,
            })
        }
        "computer.commands" => {
            let Some(batch_seq) = obj.get("batch_seq").and_then(Value::as_u64) else {
                return Err(TransceiverError::InvalidEvent("Invalid batch_seq".into()));
            };
            let Some(raw_updates) = obj.get("updates").and_then(Value::as_array) else {
                return Err(TransceiverError::InvalidEvent("Missing updates".into()));
            };
            if raw_updates.len() > MAX_UPDATES_PER_BATCH
                && !sim::mutated(sim::Mutation::IgnoreTransceiverLimits)
            {
                return Err(TransceiverError::Oversized {
                    kind: "command batch",
                    bytes: raw_updates.len(),
                    limit: MAX_UPDATES_PER_BATCH,
                });
            }
            let mut updates = Vec::with_capacity(raw_updates.len());
            for raw_update in raw_updates {
                updates.push(decode_command_update(raw_update)?);
            }
            Ok(ServerEvent::Commands { batch_seq, updates })
        }
        other => Err(TransceiverError::InvalidEvent(format!(
            "Unsupported Skydive event: {other}"
        ))),
    }
}

fn decode_command_update(raw: &Value) -> Result<CommandUpdate, TransceiverError> {
    let Some(obj) = raw.as_object() else {
        return Err(TransceiverError::InvalidEvent(
            "Invalid command update".into(),
        ));
    };
    let op = obj
        .get("op")
        .and_then(Value::as_str)
        .and_then(CommandOp::parse)
        .ok_or_else(|| TransceiverError::InvalidEvent("Invalid command op".into()))?;
    let command_id = obj
        .get("command_id")
        .and_then(Value::as_str)
        .filter(|s| is_valid_identifier(s))
        .ok_or_else(|| TransceiverError::InvalidEvent("Invalid command_id".into()))?
        .to_owned();
    let command_type = obj
        .get("command_type")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let field = obj.get("field").and_then(Value::as_str).map(str::to_owned);
    let append_text = obj.get("append").and_then(Value::as_str).map(str::to_owned);
    let append_points = match obj.get("append").and_then(Value::as_array) {
        Some(arr) => {
            let mut pts = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(TransceiverError::InvalidEvent("Invalid ink preview".into()));
                };
                pts.push(s.to_owned());
            }
            Some(pts)
        }
        None => None,
    };
    let capture_ntp_ms = obj
        .get("input_video_capture_ntp_ms")
        .and_then(Value::as_u64);
    let command = match obj.get("command") {
        Some(cmd_val) if !cmd_val.is_null() => Some(decode_command(cmd_val)?),
        _ => None,
    };
    Ok(CommandUpdate {
        op,
        command_id,
        command_type,
        field,
        append_text,
        append_points,
        capture_ntp_ms,
        command,
    })
}

pub fn decode_command(val: &Value) -> Result<SkydiveCommand, TransceiverError> {
    let Some(obj) = val.as_object() else {
        return Err(TransceiverError::InvalidCommand(
            "Command must be an object".into(),
        ));
    };
    let Some(kind) = obj.get("type").and_then(Value::as_str) else {
        return Err(TransceiverError::InvalidCommand(
            "Missing command type".into(),
        ));
    };
    match kind {
        "computer.move" => Ok(SkydiveCommand::Move {
            x: decode_axis(obj.get("x")),
            y: decode_axis(obj.get("y")),
        }),
        "computer.click" => Ok(SkydiveCommand::Click {
            button: obj
                .get("button")
                .and_then(Value::as_str)
                .unwrap_or("left")
                .to_owned(),
            x: obj.get("x").and_then(Value::as_f64),
            y: obj.get("y").and_then(Value::as_f64),
            click_count: obj
                .get("click_count")
                .and_then(Value::as_u64)
                .and_then(|v| u8::try_from(v).ok())
                .unwrap_or(1),
        }),
        "computer.double_click" => Ok(SkydiveCommand::Click {
            button: obj
                .get("button")
                .and_then(Value::as_str)
                .unwrap_or("left")
                .to_owned(),
            x: obj.get("x").and_then(Value::as_f64),
            y: obj.get("y").and_then(Value::as_f64),
            click_count: 2,
        }),
        "computer.drag" => {
            if obj.get("x").is_some() || obj.get("y").is_some() {
                return Err(TransceiverError::InvalidCommand(
                    "Invalid drag start".into(),
                ));
            }
            Ok(SkydiveCommand::DragStart {
                button: obj
                    .get("button")
                    .and_then(Value::as_str)
                    .unwrap_or("left")
                    .to_owned(),
            })
        }
        "computer.release" => {
            if obj.get("character").is_some() || obj.get("x").is_some() || obj.get("y").is_some() {
                return Err(TransceiverError::InvalidCommand("Invalid release".into()));
            }
            Ok(SkydiveCommand::Release {
                key: obj.get("key").and_then(Value::as_str).map(str::to_owned),
                button: obj.get("button").and_then(Value::as_str).map(str::to_owned),
            })
        }
        "computer.scroll" => {
            let Some(dx) = obj
                .get("dx")
                .and_then(Value::as_i64)
                .and_then(|v| i32::try_from(v).ok())
            else {
                return Err(TransceiverError::InvalidCommand(
                    "Invalid scroll deltas".into(),
                ));
            };
            let Some(dy) = obj
                .get("dy")
                .and_then(Value::as_i64)
                .and_then(|v| i32::try_from(v).ok())
            else {
                return Err(TransceiverError::InvalidCommand(
                    "Invalid scroll deltas".into(),
                ));
            };
            Ok(SkydiveCommand::Scroll { dx, dy })
        }
        "computer.hold" => {
            if obj.get("button").is_some() || obj.get("character").is_some() {
                return Err(TransceiverError::InvalidCommand(
                    "Invalid modifier hold".into(),
                ));
            }
            let Some(key) = obj.get("key").and_then(Value::as_str) else {
                return Err(TransceiverError::InvalidCommand(
                    "Invalid modifier hold".into(),
                ));
            };
            Ok(SkydiveCommand::Hold {
                key: key.to_owned(),
            })
        }
        "computer.press" => {
            if obj.get("button").is_some() || obj.get("name").is_some() {
                return Err(TransceiverError::InvalidCommand(
                    "Ambiguous key command".into(),
                ));
            }
            Ok(SkydiveCommand::Press {
                key: obj.get("key").and_then(Value::as_str).map(str::to_owned),
                character: obj
                    .get("character")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            })
        }
        "computer.hotkey" => {
            if obj.get("button").is_some()
                || obj.get("key").is_some()
                || obj.get("character").is_some()
            {
                return Err(TransceiverError::InvalidCommand(
                    "Ambiguous hotkey command".into(),
                ));
            }
            let Some(name) = obj.get("name").and_then(Value::as_str) else {
                return Err(TransceiverError::InvalidCommand(
                    "Ambiguous hotkey command".into(),
                ));
            };
            Ok(SkydiveCommand::Hotkey {
                name: name.to_owned(),
            })
        }
        "computer.text" => {
            let Some(text) = obj.get("text").and_then(Value::as_str) else {
                return Err(TransceiverError::InvalidCommand("Invalid text".into()));
            };
            if text.is_empty() || text.len() > INPUT_TEXT_MAX_BYTES {
                return Err(TransceiverError::InvalidCommand("Invalid text".into()));
            }
            Ok(SkydiveCommand::Text(text.to_owned()))
        }
        "computer.sleep" => {
            let ms = obj
                .get("ms")
                .or_else(|| obj.get("duration_ms"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
            Ok(SkydiveCommand::Sleep { ms })
        }
        "computer.ink" => {
            let tool = obj
                .get("tool")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let points = obj
                .get("points")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            Ok(SkydiveCommand::Ink {
                tool,
                points,
                text: obj.get("text").and_then(Value::as_str).map(str::to_owned),
                color: obj.get("color").and_then(Value::as_str).map(str::to_owned),
                gesture: obj
                    .get("gesture")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                size: obj.get("size").and_then(Value::as_f64),
            })
        }
        "computer.annotations.clear" => Ok(SkydiveCommand::AnnotationsClear),
        "computer.label" => Ok(SkydiveCommand::Label(
            obj.get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        )),
        "computer.stop" => Ok(SkydiveCommand::Stop),
        "computer.hangup" => Ok(SkydiveCommand::Hangup),
        other => Ok(SkydiveCommand::Unknown(other.to_owned())),
    }
}

fn decode_axis(raw: Option<&Value>) -> AxisValue {
    let Some(val) = raw else {
        return AxisValue {
            absolute: None,
            relative: None,
        };
    };
    if let Some(obj) = val.as_object() {
        return AxisValue {
            absolute: obj
                .get("absolute")
                .and_then(Value::as_i64)
                .and_then(|v| i32::try_from(v).ok()),
            relative: obj
                .get("relative")
                .and_then(Value::as_i64)
                .and_then(|v| i32::try_from(v).ok()),
        };
    }
    AxisValue {
        absolute: val.as_i64().and_then(|v| i32::try_from(v).ok()),
        relative: None,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct InkStrokeRequest<'a> {
    pub tool: &'a str,
    pub points: &'a [String],
    pub text: Option<&'a str>,
    pub color: Option<&'a str>,
    pub gesture: Option<&'a str>,
    pub size: Option<f64>,
    pub frame_width: u32,
    pub frame_height: u32,
}

pub fn parse_ink_stroke(req: &InkStrokeRequest<'_>) -> Result<InkStroke, TransceiverError> {
    let writing = req.tool == "text1";
    let valid_pen = req.tool == "pen"
        || (req.tool.starts_with("pen")
            && req.tool.len() == 4
            && req
                .tool
                .as_bytes()
                .get(3)
                .is_some_and(|b| (b'2'..=b'7').contains(b)));
    if !(writing || valid_pen)
        || (req.gesture.is_some() && req.gesture != Some("stroke"))
        || req.points.is_empty()
        || req.points.len() > MAX_INK_POINTS
        || req.size.is_some_and(|s| !s.is_finite() || s <= 0.0)
    {
        return Err(TransceiverError::InvalidCommand("Unsupported ink".into()));
    }
    if writing {
        let valid_text = req
            .text
            .filter(|t| !t.trim().is_empty() && t.len() <= INPUT_TEXT_MAX_BYTES)
            .is_some();
        if !valid_text || req.points.len() != 1 {
            return Err(TransceiverError::InvalidCommand("Invalid ink text".into()));
        }
    }
    let mut parsed = Vec::with_capacity(req.points.len());
    for raw in req.points {
        let Some((xs, ys)) = raw.split_once(',') else {
            return Err(TransceiverError::InvalidCommand("Invalid ink point".into()));
        };
        if ys.contains(',')
            || xs.is_empty()
            || xs.len() > 5
            || ys.is_empty()
            || ys.len() > 5
            || !xs.bytes().all(|b| b.is_ascii_digit())
            || !ys.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(TransceiverError::InvalidCommand("Invalid ink point".into()));
        }
        let Ok(x) = xs.parse::<u32>() else {
            return Err(TransceiverError::InvalidCommand("Invalid ink point".into()));
        };
        let Ok(y) = ys.parse::<u32>() else {
            return Err(TransceiverError::InvalidCommand("Invalid ink point".into()));
        };
        if x >= req.frame_width || y >= req.frame_height {
            return Err(TransceiverError::InvalidCommand("Invalid ink point".into()));
        }
        parsed.push((x, y));
    }
    let resolved_color = match req.color.filter(|c| is_valid_ink_color(c)) {
        Some(c) => c.to_owned(),
        None => if writing { "white" } else { "blue" }.to_owned(),
    };
    Ok(InkStroke {
        points: parsed,
        color: resolved_color,
        size: req.size.unwrap_or(if writing { 24.0 } else { 4.0 }),
        text: if writing {
            req.text.map(str::to_owned)
        } else {
            None
        },
    })
}

fn is_valid_ink_color(color: &str) -> bool {
    matches!(
        color,
        "red" | "orange" | "yellow" | "green" | "blue" | "purple" | "white" | "black"
    ) || (color.len() == 7
        && color.starts_with('#')
        && color.bytes().skip(1).all(|b| b.is_ascii_hexdigit()))
}

fn is_valid_identifier(raw: &str) -> bool {
    let trimmed = raw.trim();
    !trimmed.is_empty() && trimmed.len() <= 256 && !trimmed.chars().any(char::is_whitespace)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodedFrame {
    pub input_window: u64,
    pub capture_ntp_ms: u64,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionLifecycle {
    Idle,
    AwaitingSessionCreated,
    Active,
    Closed,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SessionEffect {
    ActivateMedia,
    SendClientEvent(ClientEvent),
    ExecuteCommand {
        command_id: String,
        command: SkydiveCommand,
        capture_ntp_ms: Option<u64>,
    },
    ShowLabel(String),
    ClearAnnotations,
    TurnReset,
    ReleaseAllHolds,
    Closed(CloseReason),
}

#[derive(Clone, Debug)]
struct SessionState {
    lifecycle: SessionLifecycle,
    expected_session_id: Option<String>,
    active_session_id: Option<String>,
    started_at_ms: u64,
    connected_at_ms: Option<u64>,
    last_batch_seq: Option<u64>,
    next_event_seq: u64,
    input_window: u64,
    pictures: BTreeMap<u64, EncodedFrame>,
    picture_order: VecDeque<u64>,
    held_modifiers: BTreeSet<String>,
    hold_started_ms: Option<u64>,
    active_drag: Option<String>,
    active_safety_checks: BTreeSet<String>,
    staged_commands: BTreeSet<String>,
}

impl Default for SessionState {
    fn default() -> Self {
        Self {
            lifecycle: SessionLifecycle::Idle,
            expected_session_id: None,
            active_session_id: None,
            started_at_ms: 0,
            connected_at_ms: None,
            last_batch_seq: None,
            next_event_seq: 1,
            input_window: 1,
            pictures: BTreeMap::new(),
            picture_order: VecDeque::new(),
            held_modifiers: BTreeSet::new(),
            hold_started_ms: None,
            active_drag: None,
            active_safety_checks: BTreeSet::new(),
            staged_commands: BTreeSet::new(),
        }
    }
}

pub struct TransceiverSession {
    state: Atom<SessionState>,
}

impl Default for TransceiverSession {
    fn default() -> Self {
        Self::new()
    }
}

impl TransceiverSession {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Atom::new(SessionState::default()),
        }
    }

    #[must_use]
    pub fn lifecycle(&self) -> SessionLifecycle {
        self.state.read(|s| s.lifecycle)
    }

    #[must_use]
    pub fn active_session_id(&self) -> Option<String> {
        self.state.read(|s| s.active_session_id.clone())
    }

    #[must_use]
    pub fn current_input_window(&self) -> u64 {
        self.state.read(|s| s.input_window)
    }

    pub fn begin_handshake(&self, answer: &AnswerPayload, now_ms: u64) {
        self.state.update(|s| {
            s.lifecycle = SessionLifecycle::AwaitingSessionCreated;
            s.expected_session_id = Some(answer.session_id.clone());
            s.active_session_id = None;
            s.started_at_ms = now_ms;
            s.connected_at_ms = None;
            s.last_batch_seq = None;
            s.held_modifiers.clear();
            s.hold_started_ms = None;
            s.active_drag = None;
            s.active_safety_checks.clear();
            s.staged_commands.clear();
        });
    }

    pub fn advance_input_window(&self) -> u64 {
        self.state.update(|s| {
            s.input_window = s.input_window.saturating_add(1);
            s.input_window
        })
    }

    pub fn record_encoded_frame(&self, frame: EncodedFrame) {
        self.state.update(|s| {
            if !s.pictures.contains_key(&frame.capture_ntp_ms) {
                s.picture_order.push_back(frame.capture_ntp_ms);
            }
            s.pictures.insert(frame.capture_ntp_ms, frame);
            while s.picture_order.len() > MAX_PICTURES {
                if let Some(oldest) = s.picture_order.pop_front() {
                    s.pictures.remove(&oldest);
                }
            }
        });
    }

    #[must_use]
    pub fn is_frame_fresh(&self, capture_ntp_ms: u64) -> bool {
        if sim::mutated(sim::Mutation::IgnoreStaleContext) {
            return true;
        }
        self.state.read(|s| {
            s.pictures
                .get(&capture_ntp_ms)
                .is_some_and(|frame| frame.input_window == s.input_window)
        })
    }

    pub fn on_server_event(
        &self,
        event: ServerEvent,
        now_ms: u64,
    ) -> Result<Vec<SessionEffect>, TransceiverError> {
        self.state.update(|s| {
            let mut effects = Vec::new();
            match &event {
                ServerEvent::SessionCreated { session_id } => {
                    if s.lifecycle != SessionLifecycle::AwaitingSessionCreated {
                        return Err(TransceiverError::SessionMismatch(
                            "Unexpected session.created".into(),
                        ));
                    }
                    if let Some(expected) = &s.expected_session_id
                        && expected != session_id
                        && !sim::mutated(sim::Mutation::SkipSessionCreatedMatch)
                    {
                        return Err(TransceiverError::SessionMismatch(format!(
                            "session.created id {session_id} != answer id {expected}"
                        )));
                    }
                    s.lifecycle = SessionLifecycle::Active;
                    s.active_session_id = Some(session_id.clone());
                    s.connected_at_ms = Some(now_ms);
                    effects.push(SessionEffect::ActivateMedia);
                    Ok(effects)
                }
                ServerEvent::InputAccepted { .. } | ServerEvent::TelemetryFrame => Ok(effects),
                ServerEvent::LabelUpdated { text, .. } => {
                    if s.lifecycle == SessionLifecycle::Active {
                        effects.push(SessionEffect::ShowLabel(text.clone()));
                    }
                    Ok(effects)
                }
                ServerEvent::ToolCall { call_id } => {
                    let event_id = next_id(s);
                    effects.push(SessionEffect::SendClientEvent(
                        ClientEvent::ToolResultSubmit {
                            event_id,
                            call_id: call_id.clone(),
                            status: "error".to_owned(),
                            output: "Tools are not supported.".to_owned(),
                        },
                    ));
                    Ok(effects)
                }
                ServerEvent::SafetyStarted { check_id } => {
                    s.active_safety_checks.insert(check_id.clone());
                    Ok(effects)
                }
                ServerEvent::SafetyFinished { check_id, .. } => {
                    s.active_safety_checks.remove(check_id);
                    Ok(effects)
                }
                ServerEvent::Commands { batch_seq, updates } => {
                    if s.lifecycle != SessionLifecycle::Active {
                        return Err(TransceiverError::InvalidEvent(
                            "Received commands before session.created".into(),
                        ));
                    }
                    if let Some(prev) = s.last_batch_seq
                        && *batch_seq <= prev
                        && !sim::mutated(sim::Mutation::IgnoreBatchSeqOrder)
                    {
                        return Err(TransceiverError::SequenceError(format!(
                            "Non-monotonic batch_seq {batch_seq} after {prev}"
                        )));
                    }
                    s.last_batch_seq = Some(*batch_seq);
                    process_command_batch(s, updates.clone(), now_ms, &mut effects);
                    Ok(effects)
                }
                ServerEvent::Closed { .. } => {
                    s.lifecycle = SessionLifecycle::Closed;
                    s.held_modifiers.clear();
                    s.hold_started_ms = None;
                    s.active_drag = None;
                    effects.push(SessionEffect::ReleaseAllHolds);
                    effects.push(SessionEffect::Closed(CloseReason::ServerClosed));
                    Ok(effects)
                }
                ServerEvent::Error { code, message } => {
                    let before_creation = s.lifecycle != SessionLifecycle::Active;
                    s.lifecycle = SessionLifecycle::Closed;
                    s.held_modifiers.clear();
                    s.hold_started_ms = None;
                    s.active_drag = None;
                    Err(classify_service_error(
                        code.as_deref(),
                        message.as_deref(),
                        before_creation,
                    ))
                }
            }
        })
    }

    #[must_use]
    pub fn tick_watchdogs(&self, now_ms: u64) -> Vec<SessionEffect> {
        let mut effects = Vec::new();
        self.state.update(|s| {
            if s.lifecycle == SessionLifecycle::AwaitingSessionCreated
                && now_ms.saturating_sub(s.started_at_ms) >= HANDSHAKE_TIMEOUT_MS
            {
                s.lifecycle = SessionLifecycle::Closed;
                effects.push(SessionEffect::Closed(CloseReason::Expired));
                return;
            }
            if s.lifecycle == SessionLifecycle::Active {
                if let Some(conn_ms) = s.connected_at_ms
                    && now_ms.saturating_sub(conn_ms) >= CALL_LIFETIME_MS
                {
                    s.lifecycle = SessionLifecycle::Closed;
                    s.held_modifiers.clear();
                    s.hold_started_ms = None;
                    s.active_drag = None;
                    let event_id = next_id(s);
                    effects.push(SessionEffect::ReleaseAllHolds);
                    effects.push(SessionEffect::SendClientEvent(ClientEvent::SessionClose {
                        event_id,
                    }));
                    effects.push(SessionEffect::Closed(CloseReason::Expired));
                    return;
                }
                if let Some(hold_ms) = s.hold_started_ms
                    && now_ms.saturating_sub(hold_ms) >= HOLD_WATCHDOG_MS
                {
                    s.held_modifiers.clear();
                    s.hold_started_ms = None;
                    s.active_drag = None;
                    effects.push(SessionEffect::ReleaseAllHolds);
                }
            }
        });
        effects
    }
}

fn next_id(s: &mut SessionState) -> String {
    let id = s.next_event_seq;
    s.next_event_seq = s.next_event_seq.saturating_add(1);
    format!("evt_{id}")
}

fn process_command_batch(
    s: &mut SessionState,
    updates: Vec<CommandUpdate>,
    now_ms: u64,
    effects: &mut Vec<SessionEffect>,
) {
    let mut results = Vec::new();
    let mut should_hangup = false;
    for update in updates {
        match update.op {
            CommandOp::Begin => {
                s.staged_commands.insert(update.command_id);
            }
            CommandOp::Delta => {}
            CommandOp::Cancelled => {
                s.staged_commands.remove(&update.command_id);
            }
            CommandOp::Ready => {
                s.staged_commands.remove(&update.command_id);
                let Some(cmd) = update.command else {
                    results.push(CommandResultItem {
                        command_id: update.command_id,
                        status: "failed".to_owned(),
                        code: Some("invalid_command".to_owned()),
                    });
                    continue;
                };
                if let Some(stamp) = update.capture_ntp_ms {
                    let fresh = sim::mutated(sim::Mutation::IgnoreStaleContext)
                        || s.pictures
                            .get(&stamp)
                            .is_some_and(|frame| frame.input_window == s.input_window);
                    if !fresh {
                        results.push(CommandResultItem {
                            command_id: update.command_id,
                            status: "skipped".to_owned(),
                            code: Some("stale_context".to_owned()),
                        });
                        continue;
                    }
                }
                match &cmd {
                    SkydiveCommand::Stop => {
                        s.held_modifiers.clear();
                        s.hold_started_ms = None;
                        s.active_drag = None;
                        effects.push(SessionEffect::ReleaseAllHolds);
                        effects.push(SessionEffect::TurnReset);
                        results.push(CommandResultItem {
                            command_id: update.command_id,
                            status: "succeeded".to_owned(),
                            code: None,
                        });
                    }
                    SkydiveCommand::Hangup => {
                        s.held_modifiers.clear();
                        s.hold_started_ms = None;
                        s.active_drag = None;
                        should_hangup = true;
                        results.push(CommandResultItem {
                            command_id: update.command_id,
                            status: "succeeded".to_owned(),
                            code: None,
                        });
                    }
                    SkydiveCommand::Label(text) => {
                        effects.push(SessionEffect::ShowLabel(text.clone()));
                        results.push(CommandResultItem {
                            command_id: update.command_id,
                            status: "succeeded".to_owned(),
                            code: None,
                        });
                    }
                    SkydiveCommand::AnnotationsClear => {
                        effects.push(SessionEffect::ClearAnnotations);
                        results.push(CommandResultItem {
                            command_id: update.command_id,
                            status: "succeeded".to_owned(),
                            code: None,
                        });
                    }
                    SkydiveCommand::Hold { key } => {
                        s.held_modifiers.insert(key.clone());
                        if s.hold_started_ms.is_none() {
                            s.hold_started_ms = Some(now_ms);
                        }
                        effects.push(SessionEffect::ExecuteCommand {
                            command_id: update.command_id.clone(),
                            command: cmd,
                            capture_ntp_ms: update.capture_ntp_ms,
                        });
                        results.push(CommandResultItem {
                            command_id: update.command_id,
                            status: "succeeded".to_owned(),
                            code: None,
                        });
                    }
                    SkydiveCommand::DragStart { button } => {
                        s.active_drag = Some(button.clone());
                        if s.hold_started_ms.is_none() {
                            s.hold_started_ms = Some(now_ms);
                        }
                        effects.push(SessionEffect::ExecuteCommand {
                            command_id: update.command_id.clone(),
                            command: cmd,
                            capture_ntp_ms: update.capture_ntp_ms,
                        });
                        results.push(CommandResultItem {
                            command_id: update.command_id,
                            status: "succeeded".to_owned(),
                            code: None,
                        });
                    }
                    SkydiveCommand::Release { key, button } => {
                        if let Some(k) = key {
                            s.held_modifiers.remove(k);
                        }
                        if button.is_some() {
                            s.active_drag = None;
                        }
                        if key.is_none() && button.is_none() {
                            s.held_modifiers.clear();
                            s.active_drag = None;
                        }
                        if s.held_modifiers.is_empty() && s.active_drag.is_none() {
                            s.hold_started_ms = None;
                        }
                        effects.push(SessionEffect::ExecuteCommand {
                            command_id: update.command_id.clone(),
                            command: cmd,
                            capture_ntp_ms: update.capture_ntp_ms,
                        });
                        results.push(CommandResultItem {
                            command_id: update.command_id,
                            status: "succeeded".to_owned(),
                            code: None,
                        });
                    }
                    SkydiveCommand::Unknown(_) => {
                        results.push(CommandResultItem {
                            command_id: update.command_id,
                            status: "failed".to_owned(),
                            code: Some("unsupported_command".to_owned()),
                        });
                    }
                    _ => {
                        effects.push(SessionEffect::ExecuteCommand {
                            command_id: update.command_id.clone(),
                            command: cmd,
                            capture_ntp_ms: update.capture_ntp_ms,
                        });
                        results.push(CommandResultItem {
                            command_id: update.command_id,
                            status: "succeeded".to_owned(),
                            code: None,
                        });
                    }
                }
            }
        }
    }
    if !results.is_empty() {
        let event_id = next_id(s);
        let held_modifiers: Vec<String> = s.held_modifiers.iter().cloned().collect();
        effects.push(SessionEffect::SendClientEvent(
            ClientEvent::CommandResults {
                event_id,
                results,
                held_modifiers,
            },
        ));
    }
    if should_hangup {
        s.lifecycle = SessionLifecycle::Closed;
        let event_id = next_id(s);
        effects.push(SessionEffect::ReleaseAllHolds);
        effects.push(SessionEffect::SendClientEvent(ClientEvent::SessionClose {
            event_id,
        }));
        effects.push(SessionEffect::Closed(CloseReason::Hangup));
    }
}
