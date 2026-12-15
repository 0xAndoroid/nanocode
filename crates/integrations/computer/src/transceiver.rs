use crate::session::{InkAction, ScreenAnnotation, parse_ink_commands};
use crate::stream::sim;
use nanocode_sync::Atom;
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::fmt;

pub const DEFAULT_SIGNALING_URL: &str = "https+skydive-v1://chatgpt.com/realtime/sd";
pub const DEFAULT_SKYDIVE_MODEL: &str = "gpt-6.1-terra";
pub const SIGNALING_SCHEME: &str = "https+skydive-v1";
pub const USER_AGENT: &str = "Skydive/1.0 (macOS) SkydiveEvents/1";
pub const DATA_CHANNEL_LABEL: &str = "";
pub const DATA_CHANNEL_ID: i32 = 0;
pub const DATA_CHANNEL_NEGOTIATED: bool = true;
pub const HEADER_PREVIEW: &str = "X-Skydive-Preview";
pub const HEADER_ACCOUNT_ID: &str = "ChatGPT-Account-ID";
pub const HEADER_CLIENT_VERSION: &str = "OAI-Client-Version";
pub const HEADER_CACHE_EXPIRES_AT: &str = "OpenAI-Cache-Expires-At";
pub const WEBRTC_FIELD_TRIALS: &str = "WebRTC-ForceDtls13/Enabled/WebRTC-Sctp-Snap/Enabled/WebRTC-IceHandshakeDtls/Enabled/WebRTC-ProbingScreenshareBwe/2.0,2875,80,40,-60,3/WebRTC-Pacer-PadInSilence/Enabled/WebRTC-Bwe-ProbingBehavior/min_packet_size:0/";
pub const OFFER_MAX_BYTES: usize = 10 * 1024 * 1024;
pub const BOOTSTRAP_MAX_BYTES: usize = 8 * 1024 * 1024;
pub const STATE_SNAPSHOT_MAX_BYTES: usize = 7 * 1024 * 1024;
pub const CONTEXT_MAX_BYTES: usize = 32_768;
pub const INPUT_TEXT_MAX_BYTES: usize = 8_192;
pub const EVENT_MAX_BYTES: usize = 65_536;
pub const AUDIO_SAMPLE_RATE_HZ: u32 = 48_000;
pub const AUDIO_CHANNELS: u16 = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransceiverError {
    InvalidSignalingUrl(String),
    InvalidCredential(String),
    Oversized { kind: &'static str, bytes: usize, limit: usize },
    InvalidJson(String),
    InvalidEvent(String),
    InvalidCommand(String),
    InvalidBootstrap(String),
    SessionMismatch(String),
    SequenceError(String),
    InterleavedMemoryUpdate(String),
    ReservationExpired,
}

impl fmt::Display for TransceiverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSignalingUrl(msg) => write!(f, "Invalid Transceiver signaling URL: {msg}"),
            Self::InvalidCredential(msg) => write!(f, "{msg}"),
            Self::Oversized { kind, bytes, limit } => {
                write!(f, "Skydive {kind} exceeds the {limit}-byte limit ({bytes} bytes).")
            }
            Self::InvalidJson(msg) => write!(f, "Skydive event contains invalid JSON: {msg}"),
            Self::InvalidEvent(msg) => write!(f, "Skydive event does not match the v1 protocol: {msg}"),
            Self::InvalidCommand(msg) => write!(f, "Invalid Skydive command: {msg}"),
            Self::InvalidBootstrap(msg) => write!(f, "Invalid Skydive bootstrap session: {msg}"),
            Self::SessionMismatch(msg) => write!(f, "{msg}"),
            Self::SequenceError(msg) => write!(f, "{msg}"),
            Self::InterleavedMemoryUpdate(msg) => write!(f, "{msg}"),
            Self::ReservationExpired => write!(f, "Skydive WebRTC reservation expired."),
        }
    }
}

impl std::error::Error for TransceiverError {}

pub fn resolve_signaling_url(raw: &str) -> Result<String, TransceiverError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return Err(TransceiverError::InvalidSignalingUrl("empty or contains whitespace".into()));
    }
    let rest = if let Some(after) = trimmed.strip_prefix("https+skydive-v1://") {
        after
    } else if let Some(after) = trimmed.strip_prefix("https://") {
        after
    } else {
        return Err(TransceiverError::InvalidSignalingUrl(format!("unsupported scheme in {trimmed}")));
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

pub fn build_offer_headers(
    token: &str,
    account_id: Option<&str>,
    client_version: Option<&str>,
    preview: Option<&str>,
) -> Result<Vec<(String, String)>, TransceiverError> {
    let clean = validate_bearer_token(token)?;
    let mut headers = vec![
        ("Authorization".into(), format!("Bearer {clean}")),
        ("Content-Type".into(), "application/json".into()),
        ("User-Agent".into(), USER_AGENT.into()),
    ];
    if let Some(acct) = account_id.map(str::trim).filter(|s| !s.is_empty()) {
        headers.push((HEADER_ACCOUNT_ID.into(), acct.to_owned()));
    }
    if let Some(ver) = client_version.map(str::trim).filter(|s| !s.is_empty()) {
        headers.push((HEADER_CLIENT_VERSION.into(), ver.to_owned()));
    }
    if let Some(prev) = preview.map(str::trim).filter(|s| !s.is_empty()) {
        headers.push((HEADER_PREVIEW.into(), prev.to_owned()));
    }
    Ok(headers)
}

#[must_use]
pub fn parse_cache_expires_at(header_val: &str) -> Option<u64> {
    let raw = header_val.trim().parse::<u64>().ok()?;
    if raw == 0 {
        return None;
    }
    if raw < 10_000_000_000 {
        Some(raw.saturating_mul(1_000))
    } else {
        Some(raw)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    XLow,
    Low,
    Medium,
    High,
    ThreeXHigh,
}

impl ReasoningEffort {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::XLow => "xlow",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::ThreeXHigh => "3xhigh",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "xlow" => Some(Self::XLow),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "3xhigh" => Some(Self::ThreeXHigh),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionBackend {
    Driver,
    TransceiverNative,
    TransceiverApp,
}

impl SessionBackend {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Driver => "driver",
            Self::TransceiverNative => "transceiver_native",
            Self::TransceiverApp => "transceiver_app",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseReason {
    ClientClosed,
    Expired,
    ProtocolError,
    ServerClosed,
}

impl CloseReason {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClientClosed => "client_closed",
            Self::Expired => "expired",
            Self::ProtocolError => "protocol_error",
            Self::ServerClosed => "server_closed",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "client_closed" => Some(Self::ClientClosed),
            "expired" => Some(Self::Expired),
            "protocol_error" => Some(Self::ProtocolError),
            "server_closed" => Some(Self::ServerClosed),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WebRtcReservation {
    pub sdp: String,
    pub session_id: String,
    pub expiry_ms: u64,
    pub dot_id: Option<String>,
    pub history_id: Option<String>,
    pub digest: Option<String>,
}

impl WebRtcReservation {
    #[must_use]
    pub const fn is_expired(&self, now_ms: u64) -> bool {
        now_ms >= self.expiry_ms
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BootstrapSession {
    pub model: Option<String>,
    pub messages: Vec<Value>,
    pub context: Option<String>,
    pub reasoning_effort: ReasoningEffort,
    pub elapsed_credit: Option<u64>,
    pub symbolic_hotkeys: bool,
    pub previews: bool,
    pub canvases: bool,
    pub ink: bool,
    pub state_snapshot: Option<Value>,
    pub submission_id: Option<String>,
    pub history_id: Option<String>,
    pub state_checkpoint: Option<Value>,
    pub frame_telemetry: bool,
    pub inspect: bool,
    pub reserving: bool,
    pub command_extensions: Vec<String>,
    pub client_action_freshness: bool,
}

impl BootstrapSession {
    #[must_use]
    pub fn new(model: impl Into<String>) -> Self {
        Self::with_optional_model(Some(model.into()))
    }

    #[must_use]
    pub fn default_terra() -> Self {
        Self::with_optional_model(Some(DEFAULT_SKYDIVE_MODEL.to_owned()))
    }

    #[must_use]
    pub const fn server_default() -> Self {
        Self::with_optional_model(None)
    }

    #[must_use]
    pub const fn with_optional_model(model: Option<String>) -> Self {
        Self {
            model,
            messages: Vec::new(),
            context: None,
            reasoning_effort: ReasoningEffort::Low,
            elapsed_credit: None,
            symbolic_hotkeys: true,
            previews: true,
            canvases: true,
            ink: true,
            state_snapshot: None,
            submission_id: None,
            history_id: None,
            state_checkpoint: None,
            frame_telemetry: true,
            inspect: true,
            reserving: false,
            command_extensions: Vec::new(),
            client_action_freshness: true,
        }
    }

    pub fn validate_and_encode(&self) -> Result<String, TransceiverError> {
        if let Some(m) = &self.model
            && m.trim().is_empty()
        {
            return Err(TransceiverError::InvalidBootstrap("empty model".into()));
        }
        if let Some(ctx) = &self.context
            && ctx.len() > CONTEXT_MAX_BYTES
            && !sim::mutated(sim::Mutation::IgnoreTransceiverLimits)
        {
            return Err(TransceiverError::Oversized {
                kind: "application context",
                bytes: ctx.len(),
                limit: CONTEXT_MAX_BYTES,
            });
        }
        if self.state_checkpoint.is_some() && self.history_id.as_deref().is_none_or(str::is_empty) {
            return Err(TransceiverError::InvalidBootstrap(
                "A Skydive history checkpoint requires a resumed session.".into(),
            ));
        }
        if self.history_id.as_deref().is_some_and(|id| !id.is_empty())
            && self.state_snapshot.is_none()
            && self.state_checkpoint.is_none()
        {
            return Err(TransceiverError::InvalidBootstrap(
                "A Skydive history session requires a matching snapshot or checkpoint.".into(),
            ));
        }
        if self.submission_id.is_some() && self.messages.is_empty() {
            return Err(TransceiverError::InvalidBootstrap(
                "A task submission requires one message and a task state revision.".into(),
            ));
        }
        if let Some(snap) = &self.state_snapshot {
            let snap_bytes = serde_json::to_string(snap)
                .map_err(|e| TransceiverError::InvalidJson(e.to_string()))?
                .len();
            if snap_bytes > STATE_SNAPSHOT_MAX_BYTES
                && !sim::mutated(sim::Mutation::IgnoreTransceiverLimits)
            {
                return Err(TransceiverError::Oversized {
                    kind: "task snapshot",
                    bytes: snap_bytes,
                    limit: STATE_SNAPSHOT_MAX_BYTES,
                });
            }
        }
        let mut obj = Map::new();
        if let Some(model) = &self.model {
            obj.insert("model".into(), json!(model));
        }
        obj.insert("messages".into(), Value::Array(self.messages.clone()));
        if let Some(ctx) = &self.context {
            obj.insert("context".into(), json!(ctx));
        }
        obj.insert("reasoning_effort".into(), json!(self.reasoning_effort.as_str()));
        if let Some(ec) = self.elapsed_credit {
            obj.insert("elapsed_credit".into(), json!(ec));
        }
        obj.insert("symbolic_hotkeys".into(), json!(self.symbolic_hotkeys));
        obj.insert("previews".into(), json!(self.previews));
        obj.insert("canvases".into(), json!(self.canvases));
        obj.insert("ink".into(), json!(self.ink));
        if let Some(snap) = &self.state_snapshot {
            obj.insert("state_snapshot".into(), snap.clone());
        }
        if let Some(sub) = &self.submission_id {
            obj.insert("submission_id".into(), json!(sub));
        }
        if let Some(hid) = &self.history_id {
            obj.insert("history".into(), json!(hid));
        }
        if let Some(chk) = &self.state_checkpoint {
            obj.insert("state_checkpoint".into(), chk.clone());
        }
        obj.insert("frame_telemetry".into(), json!(self.frame_telemetry));
        obj.insert("inspect".into(), json!(self.inspect));
        obj.insert("reserving".into(), json!(self.reserving));
        if !self.command_extensions.is_empty() {
            obj.insert("command_extensions".into(), json!(self.command_extensions));
        }
        obj.insert("client_action_freshness".into(), json!(self.client_action_freshness));

        let encoded = serde_json::to_string(&Value::Object(obj))
            .map_err(|e| TransceiverError::InvalidJson(e.to_string()))?;
        if encoded.len() > BOOTSTRAP_MAX_BYTES
            && !sim::mutated(sim::Mutation::IgnoreTransceiverLimits)
        {
            return Err(TransceiverError::Oversized {
                kind: "bootstrap session",
                bytes: encoded.len(),
                limit: BOOTSTRAP_MAX_BYTES,
            });
        }
        Ok(encoded)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnswerPayload {
    pub session_id: String,
    pub transport_type: String,
    pub sdp: String,
}

pub fn encode_offer_payload(
    sdp: &str,
    bootstrap: &BootstrapSession,
) -> Result<String, TransceiverError> {
    if sdp.trim().is_empty() {
        return Err(TransceiverError::InvalidBootstrap("Missing the local WebRTC offer.".into()));
    }
    let boot_json = bootstrap.validate_and_encode()?;
    let boot_val: Value =
        serde_json::from_str(&boot_json).map_err(|e| TransceiverError::InvalidJson(e.to_string()))?;
    let payload = serde_json::to_string(&json!({
        "session": boot_val,
        "transport": {
            "type": "webrtc",
            "sdp": sdp,
        },
    }))
    .map_err(|e| TransceiverError::InvalidJson(e.to_string()))?;
    if payload.len() > OFFER_MAX_BYTES && !sim::mutated(sim::Mutation::IgnoreTransceiverLimits) {
        return Err(TransceiverError::Oversized {
            kind: "offer",
            bytes: payload.len(),
            limit: OFFER_MAX_BYTES,
        });
    }
    Ok(payload)
}

pub fn decode_answer_payload(raw: &str) -> Result<AnswerPayload, TransceiverError> {
    let val: Value =
        serde_json::from_str(raw).map_err(|e| TransceiverError::InvalidJson(e.to_string()))?;
    let session_id = val["session"]["id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| TransceiverError::InvalidEvent("Invalid Skydive session answer.".into()))?
        .to_owned();
    let transport_type = val["transport"]["type"]
        .as_str()
        .filter(|s| *s == "webrtc")
        .ok_or_else(|| TransceiverError::InvalidEvent("Invalid WebRTC answer.".into()))?
        .to_owned();
    let sdp = val["transport"]["sdp"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| TransceiverError::InvalidEvent("Invalid WebRTC answer.".into()))?
        .to_owned();
    Ok(AnswerPayload {
        session_id,
        transport_type,
        sdp,
    })
}

#[must_use]
pub fn is_valid_history_item_id(id: &str) -> bool {
    let mut parts = id.split('/');
    let (Some(sess), Some(win), Some(item), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    let Some(s_digits) = sess.strip_prefix("session") else {
        return false;
    };
    if s_digits.is_empty()
        || s_digits.len() > 19
        || !s_digits.bytes().all(|b| b.is_ascii_digit())
        || s_digits.starts_with('0')
    {
        return false;
    }
    let Some(w_digits) = win.strip_prefix("window") else {
        return false;
    };
    let win_ok = w_digits == "0"
        || (!w_digits.is_empty()
            && w_digits.len() <= 19
            && w_digits.bytes().all(|b| b.is_ascii_digit())
            && !w_digits.starts_with('0'));
    if !win_ok {
        return false;
    }
    let Some(i_digits) = item.strip_prefix("item") else {
        return false;
    };
    i_digits.len() == 6 && i_digits.bytes().all(|b| b.is_ascii_digit())
}

#[derive(Clone, Debug, PartialEq)]
pub enum InkCommand {
    Stroke { points: Vec<(f64, f64)>, tool: Option<String>, color: Option<String> },
    Hold { x: f64, y: f64 },
    Lift,
    Move { x: f64, y: f64 },
    Down { x: f64, y: f64 },
    Off,
    Copy,
    Cut,
    Paste,
    Tool(String),
    BgOn { color: Option<String> },
    BgOff,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SkydiveCommand {
    Move { x: f64, y: f64 },
    Click { x: f64, y: f64, button: Option<String> },
    Hold { x: f64, y: f64, button: Option<String> },
    Drag { from: (f64, f64), to: (f64, f64) },
    Scroll { x: f64, y: f64, dx: f64, dy: f64 },
    Press { key: String },
    Hotkey { keys: Vec<String> },
    Sleep { ms: u64 },
    Wait { timestamp_ms: u64 },
    Stop,
    Hangup,
    Release,
    Inspect,
    Clear,
    Box { x: f64, y: f64, w: f64, h: f64, color: Option<String> },
    Fill { x: f64, y: f64, w: f64, h: f64, color: Option<String> },
    Rect { x: f64, y: f64, w: f64, h: f64, color: Option<String> },
    Platter { x: f64, y: f64, w: f64, h: f64, color: Option<String> },
    Line { x1: f64, y1: f64, x2: f64, y2: f64, color: Option<String>, width: Option<f64> },
    Circle { cx: f64, cy: f64, radius: f64, color: Option<String> },
    Arc { cx: f64, cy: f64, radius: f64, start_deg: f64, end_deg: f64, color: Option<String> },
    Polyline { points: Vec<(f64, f64)>, color: Option<String>, width: Option<f64> },
    Canvas { action: String, id: Option<String> },
    CanvasList,
    Ink(InkCommand),
    Angle { degrees: f64 },
    Confirm { message: Option<String> },
    ConfirmCancel,
    TaskActivate { task_id: String },
    TaskDismiss { task_id: String },
    TaskFinish { task_id: String },
}

fn parse_point_token(tok: &str) -> Result<(f64, f64), TransceiverError> {
    let mut parts = tok.split(',');
    let (Some(xs), Some(ys), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(TransceiverError::InvalidCommand("Invalid Skydive point.".into()));
    };
    let x = xs
        .parse::<f64>()
        .map_err(|_| TransceiverError::InvalidCommand("Invalid Skydive point.".into()))?;
    let y = ys
        .parse::<f64>()
        .map_err(|_| TransceiverError::InvalidCommand("Invalid Skydive point.".into()))?;
    if !x.is_finite() || !y.is_finite() {
        return Err(TransceiverError::InvalidCommand("Invalid Skydive point.".into()));
    }
    Ok((x, y))
}

fn parse_color_token(tok: &str) -> Result<String, TransceiverError> {
    let t = tok.trim();
    if let Some(hex) = t.strip_prefix('#') {
        if (hex.len() == 6 || hex.len() == 8) && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(t.to_owned());
        }
        return Err(TransceiverError::InvalidCommand("Invalid ink color.".into()));
    }
    if matches!(
        t.to_ascii_lowercase().as_str(),
        "red" | "green" | "blue" | "yellow" | "orange" | "purple" | "cyan" | "white" | "black" | "gray" | "grey" | "pink" | "teal" | "indigo" | "mint" | "accent"
    ) {
        return Ok(t.to_ascii_lowercase());
    }
    Err(TransceiverError::InvalidCommand("Invalid ink color.".into()))
}

fn parse_task_id(raw: Option<&str>) -> Result<String, TransceiverError> {
    let id = raw.map(str::trim).unwrap_or_default();
    if id.is_empty()
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(TransceiverError::InvalidCommand("Invalid Skydive task ID.".into()));
    }
    Ok(id.to_owned())
}

pub fn parse_command_line(raw: &str) -> Result<SkydiveCommand, TransceiverError> {
    if raw.contains('\n') || raw.contains('\r') {
        return Err(TransceiverError::InvalidCommand(
            "Invalid line break in a Skydive command.".into(),
        ));
    }
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    let Some(&head) = tokens.first() else {
        return Err(TransceiverError::InvalidCommand("Empty command.".into()));
    };
    let rest = &tokens[1..];
    match head {
        "inspect" => {
            if !rest.is_empty() {
                return Err(TransceiverError::InvalidCommand("inspect takes no arguments.".into()));
            }
            Ok(SkydiveCommand::Inspect)
        }
        "clear" => {
            if !rest.is_empty() {
                return Err(TransceiverError::InvalidCommand("clear takes no arguments.".into()));
            }
            Ok(SkydiveCommand::Clear)
        }
        "stop" => Ok(SkydiveCommand::Stop),
        "hangup" => Ok(SkydiveCommand::Hangup),
        "release" => Ok(SkydiveCommand::Release),
        "confirm.cancel" => Ok(SkydiveCommand::ConfirmCancel),
        "canvas.list" => Ok(SkydiveCommand::CanvasList),
        "move" => {
            let (x, y) = parse_point_token(rest.first().copied().unwrap_or_default())?;
            Ok(SkydiveCommand::Move { x, y })
        }
        "click" => {
            let (x, y) = parse_point_token(rest.first().copied().unwrap_or_default())?;
            let button = rest.get(1).map(|s| (*s).to_owned());
            Ok(SkydiveCommand::Click { x, y, button })
        }
        "hold" => {
            let (x, y) = parse_point_token(rest.first().copied().unwrap_or_default())?;
            let button = rest.get(1).map(|s| (*s).to_owned());
            Ok(SkydiveCommand::Hold { x, y, button })
        }
        "drag" => {
            let from = parse_point_token(rest.first().copied().unwrap_or_default())?;
            let to = parse_point_token(rest.get(1).copied().unwrap_or_default())?;
            Ok(SkydiveCommand::Drag { from, to })
        }
        "scroll" => {
            let (x, y) = parse_point_token(rest.first().copied().unwrap_or_default())?;
            let dx = rest
                .get(1)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .ok_or_else(|| TransceiverError::InvalidCommand("Invalid scroll dx.".into()))?;
            let dy = rest
                .get(2)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .ok_or_else(|| TransceiverError::InvalidCommand("Invalid scroll dy.".into()))?;
            Ok(SkydiveCommand::Scroll { x, y, dx, dy })
        }
        "press" => {
            let key = rest
                .first()
                .copied()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| TransceiverError::InvalidCommand("press needs key.".into()))?;
            Ok(SkydiveCommand::Press { key: key.to_owned() })
        }
        "hotkey" => {
            if rest.is_empty() {
                return Err(TransceiverError::InvalidCommand("Unsupported Skydive hotkey.".into()));
            }
            let keys: Vec<String> = rest
                .iter()
                .flat_map(|tok| tok.split('+'))
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            if keys.is_empty() {
                return Err(TransceiverError::InvalidCommand("Unsupported Skydive hotkey.".into()));
            }
            Ok(SkydiveCommand::Hotkey { keys })
        }
        "sleep" => {
            let ms = rest
                .first()
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or_else(|| TransceiverError::InvalidCommand("Invalid sleep duration.".into()))?;
            Ok(SkydiveCommand::Sleep { ms })
        }
        "wait" => {
            let timestamp_ms = rest
                .first()
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or_else(|| TransceiverError::InvalidCommand("Invalid Skydive wait timestamp.".into()))?;
            Ok(SkydiveCommand::Wait { timestamp_ms })
        }
        "box" | "fill" | "rect" | "platter" => {
            let (x, y) = parse_point_token(rest.first().copied().unwrap_or_default())?;
            let (w, h) = parse_point_token(rest.get(1).copied().unwrap_or_default())?;
            let color = match rest.get(2) {
                Some(c) => Some(parse_color_token(c)?),
                None => None,
            };
            match head {
                "box" => Ok(SkydiveCommand::Box { x, y, w, h, color }),
                "fill" => Ok(SkydiveCommand::Fill { x, y, w, h, color }),
                "rect" => Ok(SkydiveCommand::Rect { x, y, w, h, color }),
                _ => Ok(SkydiveCommand::Platter { x, y, w, h, color }),
            }
        }
        "circle" => {
            let (cx, cy) = parse_point_token(rest.first().copied().unwrap_or_default())?;
            let radius = rest
                .get(1)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| TransceiverError::InvalidCommand("Invalid circle radius.".into()))?;
            let color = match rest.get(2) {
                Some(c) => Some(parse_color_token(c)?),
                None => None,
            };
            Ok(SkydiveCommand::Circle { cx, cy, radius, color })
        }
        "line" => {
            let (x1, y1) = parse_point_token(rest.first().copied().unwrap_or_default())?;
            let (x2, y2) = parse_point_token(rest.get(1).copied().unwrap_or_default())?;
            let color = match rest.get(2) {
                Some(c) => Some(parse_color_token(c)?),
                None => None,
            };
            let width = rest.get(3).and_then(|w| w.parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0);
            Ok(SkydiveCommand::Line { x1, y1, x2, y2, color, width })
        }
        "arc" => {
            let (cx, cy) = parse_point_token(rest.first().copied().unwrap_or_default())?;
            let radius = rest
                .get(1)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| TransceiverError::InvalidCommand("Invalid arc radius.".into()))?;
            let start_deg = rest
                .get(2)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            let end_deg = rest
                .get(3)
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(360.0);
            let color = match rest.get(4) {
                Some(c) => Some(parse_color_token(c)?),
                None => None,
            };
            Ok(SkydiveCommand::Arc { cx, cy, radius, start_deg, end_deg, color })
        }
        "polyline" => {
            let mut points = Vec::new();
            let mut color = None;
            let mut width = None;
            for tok in rest {
                if tok.contains(',') {
                    points.push(parse_point_token(tok)?);
                } else if let Ok(c) = parse_color_token(tok) {
                    color = Some(c);
                } else if let Ok(w) = tok.parse::<f64>()
                    && w.is_finite()
                    && w > 0.0
                {
                    width = Some(w);
                } else {
                    return Err(TransceiverError::InvalidCommand("Invalid Skydive polyline.".into()));
                }
            }
            if points.len() < 2 {
                return Err(TransceiverError::InvalidCommand("Invalid Skydive polyline.".into()));
            }
            Ok(SkydiveCommand::Polyline { points, color, width })
        }
        "canvas" => {
            let action = rest
                .first()
                .copied()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| TransceiverError::InvalidCommand("Invalid Skydive command argument.".into()))?;
            Ok(SkydiveCommand::Canvas {
                action: action.to_owned(),
                id: rest.get(1).map(|s| (*s).to_owned()),
            })
        }
        "ink" => {
            let Some(&sub) = rest.first() else {
                return Err(TransceiverError::InvalidCommand("Invalid ink path.".into()));
            };
            let sub_rest = &rest[1..];
            let cmd = match sub {
                "stroke" => {
                    let mut points = Vec::new();
                    let mut tool = None;
                    let mut color = None;
                    for tok in sub_rest {
                        if tok.contains(',') {
                            points.push(parse_point_token(tok)?);
                        } else if matches!(*tok, "pen" | "pen2" | "pen3" | "pen4" | "pen5" | "pen6" | "pen7" | "eraser" | "selection") {
                            tool = Some((*tok).to_owned());
                        } else {
                            color = Some(parse_color_token(tok)?);
                        }
                    }
                    if points.len() < 2 {
                        return Err(TransceiverError::InvalidCommand("Invalid ink path.".into()));
                    }
                    InkCommand::Stroke { points, tool, color }
                }
                "hold" => {
                    let (x, y) = parse_point_token(sub_rest.first().copied().unwrap_or_default())?;
                    InkCommand::Hold { x, y }
                }
                "lift" => InkCommand::Lift,
                "move" => {
                    let (x, y) = parse_point_token(sub_rest.first().copied().unwrap_or_default())?;
                    InkCommand::Move { x, y }
                }
                "down" => {
                    let (x, y) = parse_point_token(sub_rest.first().copied().unwrap_or_default())?;
                    InkCommand::Down { x, y }
                }
                "off" => InkCommand::Off,
                "copy" => InkCommand::Copy,
                "cut" => InkCommand::Cut,
                "paste" => InkCommand::Paste,
                "pen" | "pen2" | "pen3" | "pen4" | "pen5" | "pen6" | "pen7" | "eraser" | "selection" => InkCommand::Tool(sub.to_owned()),
                "bg" => match sub_rest.first().copied() {
                    Some("on") => {
                        let color = match sub_rest.get(1) {
                            Some(c) => Some(parse_color_token(c)?),
                            None => None,
                        };
                        InkCommand::BgOn { color }
                    }
                    Some("off") => InkCommand::BgOff,
                    _ => {
                        return Err(TransceiverError::InvalidCommand(
                            "Use bg on [COLOR] or bg off.".into(),
                        ));
                    }
                },
                _ => {
                    return Err(TransceiverError::InvalidCommand(format!(
                        "Unsupported ink subcommand {sub}"
                    )));
                }
            };
            Ok(SkydiveCommand::Ink(cmd))
        }
        "angle" => {
            let degrees = rest
                .first()
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .ok_or_else(|| TransceiverError::InvalidCommand("Invalid angle.".into()))?;
            Ok(SkydiveCommand::Angle { degrees })
        }
        "confirm" => {
            let msg = if rest.is_empty() {
                None
            } else {
                Some(rest.join(" "))
            };
            Ok(SkydiveCommand::Confirm { message: msg })
        }
        "task.activate" => Ok(SkydiveCommand::TaskActivate {
            task_id: parse_task_id(rest.first().copied())?,
        }),
        "task.dismiss" => Ok(SkydiveCommand::TaskDismiss {
            task_id: parse_task_id(rest.first().copied())?,
        }),
        "task.finish" => Ok(SkydiveCommand::TaskFinish {
            task_id: parse_task_id(rest.first().copied())?,
        }),
        other => Err(TransceiverError::InvalidCommand(format!(
            "Unsupported Skydive command {other}"
        ))),
    }
}

#[must_use]
pub fn command_to_ink_actions(cmd: &SkydiveCommand, id_prefix: &str) -> Vec<InkAction> {
    match cmd {
        SkydiveCommand::Clear => vec![InkAction::Clear],
        SkydiveCommand::Box { x, y, w, h, color }
        | SkydiveCommand::Rect { x, y, w, h, color } => vec![InkAction::Upsert(ScreenAnnotation {
            id: format!("{id_prefix}-box"),
            kind: "rect".into(),
            x: x.clamp(0.0, 1.0),
            y: y.clamp(0.0, 1.0),
            width: Some(w.clamp(0.0, 1.0)),
            height: Some(h.clamp(0.0, 1.0)),
            text: None,
            items: Vec::new(),
            tone: None,
            size: None,
            x2: None,
            y2: None,
            radius: None,
            stroke_width: Some(2.5),
            fill: None,
            color: color.clone(),
            symbol: None,
            points: Vec::new(),
        })],
        SkydiveCommand::Fill { x, y, w, h, color }
        | SkydiveCommand::Platter { x, y, w, h, color } => vec![InkAction::Upsert(ScreenAnnotation {
            id: format!("{id_prefix}-fill"),
            kind: "platter".into(),
            x: x.clamp(0.0, 1.0),
            y: y.clamp(0.0, 1.0),
            width: Some(w.clamp(0.0, 1.0)),
            height: Some(h.clamp(0.0, 1.0)),
            text: None,
            items: Vec::new(),
            tone: None,
            size: None,
            x2: None,
            y2: None,
            radius: None,
            stroke_width: None,
            fill: color.clone(),
            color: color.clone(),
            symbol: None,
            points: Vec::new(),
        })],
        SkydiveCommand::Line { x1, y1, x2, y2, color, width } => {
            vec![InkAction::Upsert(ScreenAnnotation {
                id: format!("{id_prefix}-line"),
                kind: "line".into(),
                x: x1.clamp(0.0, 1.0),
                y: y1.clamp(0.0, 1.0),
                width: None,
                height: None,
                text: None,
                items: Vec::new(),
                tone: None,
                size: None,
                x2: Some(x2.clamp(0.0, 1.0)),
                y2: Some(y2.clamp(0.0, 1.0)),
                radius: None,
                stroke_width: *width,
                fill: None,
                color: color.clone(),
                symbol: None,
                points: Vec::new(),
            })]
        }
        SkydiveCommand::Circle { cx, cy, radius, color }
        | SkydiveCommand::Arc { cx, cy, radius, color, .. } => {
            vec![InkAction::Upsert(ScreenAnnotation {
                id: format!("{id_prefix}-arc"),
                kind: "circle".into(),
                x: cx.clamp(0.0, 1.0),
                y: cy.clamp(0.0, 1.0),
                width: None,
                height: None,
                text: None,
                items: Vec::new(),
                tone: None,
                size: None,
                x2: None,
                y2: None,
                radius: Some(radius.clamp(0.0, 1.0)),
                stroke_width: Some(2.5),
                fill: None,
                color: color.clone(),
                symbol: None,
                points: Vec::new(),
            })]
        }
        SkydiveCommand::Polyline { points, color, width } => {
            let clamped: Vec<(f64, f64)> = points
                .iter()
                .map(|(x, y)| (x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)))
                .collect();
            let first = clamped.first().copied().unwrap_or((0.0, 0.0));
            vec![InkAction::Upsert(ScreenAnnotation {
                id: format!("{id_prefix}-poly"),
                kind: "polyline".into(),
                x: first.0,
                y: first.1,
                width: None,
                height: None,
                text: None,
                items: Vec::new(),
                tone: None,
                size: None,
                x2: None,
                y2: None,
                radius: None,
                stroke_width: *width,
                fill: None,
                color: color.clone(),
                symbol: None,
                points: clamped,
            })]
        }
        SkydiveCommand::Ink(InkCommand::Stroke { points, tool, color }) => {
            let width = match tool.as_deref() {
                Some("pen3") => Some(3.0),
                Some("pen5") => Some(5.0),
                Some("pen7") => Some(7.0),
                _ => Some(4.0),
            };
            let clamped: Vec<(f64, f64)> = points
                .iter()
                .map(|(x, y)| (x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)))
                .collect();
            let first = clamped.first().copied().unwrap_or((0.0, 0.0));
            vec![InkAction::Upsert(ScreenAnnotation {
                id: format!("{id_prefix}-ink"),
                kind: "pen".into(),
                x: first.0,
                y: first.1,
                width: None,
                height: None,
                text: None,
                items: Vec::new(),
                tone: None,
                size: None,
                x2: None,
                y2: None,
                radius: None,
                stroke_width: width,
                fill: None,
                color: color.clone(),
                symbol: None,
                points: clamped,
            })]
        }
        SkydiveCommand::Ink(InkCommand::Off) => vec![InkAction::Clear],
        SkydiveCommand::Canvas { action, id } if action == "clear" => {
            if let Some(target) = id {
                vec![InkAction::Erase(target.clone())]
            } else {
                vec![InkAction::Clear]
            }
        }
        _ => parse_ink_commands(""),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TelemetryEvent {
    Startup {
        offer_to_channel_open_ms: u64,
        channel_open_to_session_created_ms: u64,
    },
    FirstAcceptedToken {
        elapsed_ms: u64,
    },
    Command {
        command_id: String,
        input_video_capture_ntp_ms: u64,
        capture_to_ready_ms: u64,
        ready_to_start_ms: u64,
        execution_ms: u64,
    },
    Guardian {
        check_id: String,
        outcome: String,
        client_wait_ms: u64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum ClientEvent {
    InputTextAppend {
        submission_id: String,
        text: String,
        state_revision: u64,
    },
    CommandResults {
        batch_seq: u64,
        results: Vec<Value>,
    },
    ToolResultSubmit {
        call_id: String,
        output: Value,
        is_error: bool,
    },
    TelemetryReport {
        event_id: String,
        observed_at_ntp_ms: u64,
        payload: TelemetryEvent,
    },
    AnnotationsClear,
    AudioClear,
    MemoryHistoryPage {
        transfer_id: String,
        page_index: u64,
        chunk_index: u64,
        chunk_count: u64,
        data: String,
    },
    MemoryAttachmentChunk {
        transfer_id: String,
        attachment_id: String,
        index: u64,
        count: u64,
        data: String,
    },
    MemoryAttachmentUnavailable {
        transfer_id: String,
        attachment_id: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum ServerEvent {
    SessionCreated {
        session_id: String,
        state_revision: Option<u64>,
        history_id: Option<String>,
    },
    SessionClosed {
        reason: CloseReason,
    },
    ComputerCommands {
        batch_seq: u64,
        commands: Vec<String>,
        input_video_capture_ntp_ms: Option<u64>,
    },
    ComputerInputNack {
        submission_id: String,
        code: String,
        message: String,
    },
    ComputerLabelUpdated {
        label_id: String,
        title: String,
    },
    ComputerSafetyStarted {
        check_id: String,
    },
    ComputerSafetyFinished {
        check_id: String,
        outcome: String,
        explanation: Option<String>,
    },
    ComputerInspectStarted {
        frame_id: String,
    },
    ToolCall {
        call_id: String,
        name: String,
        arguments: Value,
    },
    MemoryHistoryRequest {
        transfer_id: String,
        window_index: u64,
    },
    MemoryAttachmentRequest {
        transfer_id: String,
        attachment_id: String,
    },
    MemoryUpdateChunk {
        update_id: String,
        base_revision: u64,
        chunk_index: u64,
        chunk_count: u64,
        data: String,
    },
    FrameTelemetry {
        frame_id: String,
        input_tokens: u64,
        output_tokens: u64,
        reasoning_tokens: u64,
    },
    ProtocolError {
        code: String,
        message: String,
    },
}

#[must_use]
pub const fn audio_clear_json() -> &'static str {
    r#"{"type":"audio_clear"}"#
}

pub fn encode_client_event(event: &ClientEvent) -> Result<String, TransceiverError> {
    if let ClientEvent::InputTextAppend { text, .. } = event
        && text.len() > INPUT_TEXT_MAX_BYTES
        && !sim::mutated(sim::Mutation::IgnoreTransceiverLimits)
    {
        return Err(TransceiverError::Oversized {
            kind: "input",
            bytes: text.len(),
            limit: INPUT_TEXT_MAX_BYTES,
        });
    }
    let val = match event {
        ClientEvent::InputTextAppend {
            submission_id,
            text,
            state_revision,
        } => json!({
            "type": "input.text.append",
            "submission_id": submission_id,
            "text": text,
            "state_revision": state_revision,
        }),
        ClientEvent::CommandResults { batch_seq, results } => json!({
            "type": "computer.command.results",
            "batch_seq": batch_seq,
            "results": results,
        }),
        ClientEvent::ToolResultSubmit {
            call_id,
            output,
            is_error,
        } => json!({
            "type": "tool.result.submit",
            "call_id": call_id,
            "output": output,
            "is_error": is_error,
        }),
        ClientEvent::TelemetryReport {
            event_id,
            observed_at_ntp_ms,
            payload,
        } => {
            let (record_type, data) = match payload {
                TelemetryEvent::Startup {
                    offer_to_channel_open_ms,
                    channel_open_to_session_created_ms,
                } => (
                    "startup",
                    json!({
                        "offer_to_data_channel_open_ms": offer_to_channel_open_ms,
                        "data_channel_open_to_session_created_ms": channel_open_to_session_created_ms,
                    }),
                ),
                TelemetryEvent::FirstAcceptedToken { elapsed_ms } => (
                    "first_accepted_token",
                    json!({
                        "prompt_send_to_first_accepted_token_ms": elapsed_ms,
                    }),
                ),
                TelemetryEvent::Command {
                    command_id,
                    input_video_capture_ntp_ms,
                    capture_to_ready_ms,
                    ready_to_start_ms,
                    execution_ms,
                } => (
                    "command",
                    json!({
                        "command_id": command_id,
                        "input_video_capture_ntp_ms": input_video_capture_ntp_ms,
                        "capture_to_ready_ms": capture_to_ready_ms,
                        "ready_to_start_ms": ready_to_start_ms,
                        "execution_ms": execution_ms,
                    }),
                ),
                TelemetryEvent::Guardian {
                    check_id,
                    outcome,
                    client_wait_ms,
                } => (
                    "guardian",
                    json!({
                        "check_id": check_id,
                        "outcome": outcome,
                        "client_wait_ms": client_wait_ms,
                    }),
                ),
            };
            json!({
                "type": "telemetry.report",
                "event_id": event_id,
                "records": [{
                    "type": record_type,
                    "observed_at_ntp_ms": observed_at_ntp_ms,
                    "data": data,
                }],
            })
        }
        ClientEvent::AnnotationsClear => json!({"type": "annotations.clear"}),
        ClientEvent::AudioClear => json!({"type": "audio_clear"}),
        ClientEvent::MemoryHistoryPage {
            transfer_id,
            page_index,
            chunk_index,
            chunk_count,
            data,
        } => json!({
            "type": "memory.history.page",
            "transfer_id": transfer_id,
            "page_index": page_index,
            "chunk_index": chunk_index,
            "chunk_count": chunk_count,
            "data": data,
        }),
        ClientEvent::MemoryAttachmentChunk {
            transfer_id,
            attachment_id,
            index,
            count,
            data,
        } => json!({
            "type": "memory.attachment.chunk",
            "transfer_id": transfer_id,
            "attachment_id": attachment_id,
            "index": index,
            "count": count,
            "data": data,
        }),
        ClientEvent::MemoryAttachmentUnavailable {
            transfer_id,
            attachment_id,
        } => json!({
            "type": "memory.attachment.unavailable",
            "transfer_id": transfer_id,
            "attachment_id": attachment_id,
        }),
    };
    let encoded =
        serde_json::to_string(&val).map_err(|e| TransceiverError::InvalidJson(e.to_string()))?;
    if encoded.len() > EVENT_MAX_BYTES && !sim::mutated(sim::Mutation::IgnoreTransceiverLimits) {
        return Err(TransceiverError::Oversized {
            kind: "event",
            bytes: encoded.len(),
            limit: EVENT_MAX_BYTES,
        });
    }
    Ok(encoded)
}

pub fn decode_server_event(raw: &str) -> Result<ServerEvent, TransceiverError> {
    if raw.len() > EVENT_MAX_BYTES && !sim::mutated(sim::Mutation::IgnoreTransceiverLimits) {
        return Err(TransceiverError::Oversized {
            kind: "event",
            bytes: raw.len(),
            limit: EVENT_MAX_BYTES,
        });
    }
    let val: Value =
        serde_json::from_str(raw).map_err(|e| TransceiverError::InvalidJson(e.to_string()))?;
    let kind = val["type"]
        .as_str()
        .ok_or_else(|| TransceiverError::InvalidEvent("missing type".into()))?;
    match kind {
        "session.created" => {
            let session_id = val["session"]["id"]
                .as_str()
                .or_else(|| val["session_id"].as_str())
                .ok_or_else(|| TransceiverError::InvalidEvent("session.created missing session_id".into()))?
                .to_owned();
            let state_revision = val["state_revision"]
                .as_u64()
                .or_else(|| val["session"]["state_revision"].as_u64());
            let history_id = val["history"]
                .as_str()
                .or_else(|| val["session"]["history"].as_str())
                .map(str::to_owned);
            Ok(ServerEvent::SessionCreated {
                session_id,
                state_revision,
                history_id,
            })
        }
        "session.closed" => {
            let reason = val["reason"]
                .as_str()
                .and_then(CloseReason::parse)
                .unwrap_or(CloseReason::ServerClosed);
            Ok(ServerEvent::SessionClosed { reason })
        }
        "computer.commands" => {
            let batch_seq = val["batch_seq"]
                .as_u64()
                .ok_or_else(|| TransceiverError::InvalidEvent("computer.commands missing batch_seq".into()))?;
            let commands = val["commands"]
                .as_array()
                .ok_or_else(|| TransceiverError::InvalidEvent("computer.commands missing commands".into()))?
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| TransceiverError::InvalidEvent("command must be string".into()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let input_video_capture_ntp_ms = val["input_video_capture_ntp_ms"].as_u64();
            Ok(ServerEvent::ComputerCommands {
                batch_seq,
                commands,
                input_video_capture_ntp_ms,
            })
        }
        "computer.input.nack" => Ok(ServerEvent::ComputerInputNack {
            submission_id: val["submission_id"].as_str().unwrap_or_default().to_owned(),
            code: val["code"].as_str().unwrap_or("rejected").to_owned(),
            message: val["message"].as_str().unwrap_or_default().to_owned(),
        }),
        "computer.label.updated" => Ok(ServerEvent::ComputerLabelUpdated {
            label_id: val["label_id"].as_str().unwrap_or_default().to_owned(),
            title: val["title"].as_str().unwrap_or_default().to_owned(),
        }),
        "computer.safety.started" => Ok(ServerEvent::ComputerSafetyStarted {
            check_id: val["check_id"].as_str().unwrap_or_default().to_owned(),
        }),
        "computer.safety.finished" => Ok(ServerEvent::ComputerSafetyFinished {
            check_id: val["check_id"].as_str().unwrap_or_default().to_owned(),
            outcome: val["outcome"].as_str().unwrap_or("allowed").to_owned(),
            explanation: val["explanation"].as_str().map(str::to_owned),
        }),
        "computer.inspect.started" => Ok(ServerEvent::ComputerInspectStarted {
            frame_id: val["frame_id"].as_str().unwrap_or_default().to_owned(),
        }),
        "tool.call" => Ok(ServerEvent::ToolCall {
            call_id: val["call_id"]
                .as_str()
                .ok_or_else(|| TransceiverError::InvalidEvent("tool.call missing call_id".into()))?
                .to_owned(),
            name: val["name"].as_str().unwrap_or_default().to_owned(),
            arguments: val["arguments"].clone(),
        }),
        "memory.history.request" => Ok(ServerEvent::MemoryHistoryRequest {
            transfer_id: val["transfer_id"].as_str().unwrap_or_default().to_owned(),
            window_index: val["window_index"].as_u64().unwrap_or(0),
        }),
        "memory.attachment.request" => Ok(ServerEvent::MemoryAttachmentRequest {
            transfer_id: val["transfer_id"].as_str().unwrap_or_default().to_owned(),
            attachment_id: val["attachment_id"].as_str().unwrap_or_default().to_owned(),
        }),
        "memory.update.chunk" => Ok(ServerEvent::MemoryUpdateChunk {
            update_id: val["update_id"]
                .as_str()
                .ok_or_else(|| TransceiverError::InvalidEvent("memory.update.chunk missing update_id".into()))?
                .to_owned(),
            base_revision: val["base_revision"].as_u64().unwrap_or(0),
            chunk_index: val["chunk_index"].as_u64().unwrap_or(0),
            chunk_count: val["chunk_count"].as_u64().unwrap_or(0),
            data: val["data"].as_str().unwrap_or_default().to_owned(),
        }),
        "frame_telemetry" | "frame.telemetry" => Ok(ServerEvent::FrameTelemetry {
            frame_id: val["frame_id"].as_str().unwrap_or_default().to_owned(),
            input_tokens: val["input_tokens"].as_u64().unwrap_or(0),
            output_tokens: val["output_tokens"].as_u64().unwrap_or(0),
            reasoning_tokens: val["reasoning_tokens"].as_u64().unwrap_or(0),
        }),
        "error" => Ok(ServerEvent::ProtocolError {
            code: val["code"].as_str().unwrap_or("unknown").to_owned(),
            message: val["message"].as_str().unwrap_or_default().to_owned(),
        }),
        other => Err(TransceiverError::InvalidEvent(format!("unsupported event {other}"))),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionLifecycle {
    Disconnected,
    Offering,
    Connected { session_id: String },
    Closed(CloseReason),
}

#[derive(Clone, Debug, PartialEq)]
pub enum SessionEffect {
    Ready { session_id: String },
    Commands { batch_seq: u64, parsed: Vec<SkydiveCommand> },
    InputNack { submission_id: String, code: String, message: String },
    MemoryUpdateAssembled { update_id: String, base_revision: u64, payload: String },
    MemoryUpdatePending { update_id: String, received: u64, total: u64 },
    Safety { check_id: String, finished: bool, outcome: Option<String> },
    LabelUpdated { label_id: String, title: String },
    Closed(CloseReason),
    PassThrough(ServerEvent),
}

#[derive(Clone, Debug)]
struct MemoryReassembly {
    update_id: String,
    base_revision: u64,
    chunk_count: u64,
    next_index: u64,
    buffer: String,
}

#[derive(Clone, Debug)]
struct SessionInner {
    lifecycle: SessionLifecycle,
    expected_session_id: Option<String>,
    expected_state_revision: Option<u64>,
    expected_history_id: Option<String>,
    next_batch_seq: u64,
    in_flight_submissions: HashSet<String>,
    memory_reassembly: Option<MemoryReassembly>,
    reservation: Option<WebRtcReservation>,
}

pub struct TransceiverSession {
    inner: Atom<SessionInner>,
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
            inner: Atom::new(SessionInner {
                lifecycle: SessionLifecycle::Disconnected,
                expected_session_id: None,
                expected_state_revision: None,
                expected_history_id: None,
                next_batch_seq: 1,
                in_flight_submissions: HashSet::new(),
                memory_reassembly: None,
                reservation: None,
            }),
        }
    }

    #[must_use]
    pub fn lifecycle(&self) -> SessionLifecycle {
        self.inner.read(|s| s.lifecycle.clone())
    }

    pub fn begin_offer(
        &self,
        expected_session_id: impl Into<String>,
        expected_state_revision: Option<u64>,
        expected_history_id: Option<String>,
    ) {
        let sid = expected_session_id.into();
        self.inner.update(|s| {
            s.lifecycle = SessionLifecycle::Offering;
            s.expected_session_id = Some(sid.clone());
            s.expected_state_revision = expected_state_revision;
            s.expected_history_id = expected_history_id.clone();
            s.next_batch_seq = 1;
            s.in_flight_submissions.clear();
            s.memory_reassembly = None;
        });
    }

    pub fn store_reservation(&self, reservation: WebRtcReservation) {
        self.inner
            .update(|s| s.reservation = Some(reservation.clone()));
    }

    pub fn take_valid_reservation(&self, now_ms: u64) -> Result<WebRtcReservation, TransceiverError> {
        self.inner.update(|s| {
            let Some(res) = s.reservation.take() else {
                return Err(TransceiverError::ReservationExpired);
            };
            if res.is_expired(now_ms) && !sim::mutated(sim::Mutation::IgnoreReservationExpiry) {
                return Err(TransceiverError::ReservationExpired);
            }
            Ok(res)
        })
    }

    pub fn record_submission(&self, submission_id: impl Into<String>) {
        let id = submission_id.into();
        self.inner.update(|s| {
            s.in_flight_submissions.insert(id.clone());
        });
    }

    pub fn apply_server_event(&self, event: ServerEvent) -> Result<SessionEffect, TransceiverError> {
        self.inner.update(|s| match &event {
            ServerEvent::SessionCreated {
                session_id,
                state_revision,
                history_id,
            } => {
                if !sim::mutated(sim::Mutation::SkipSessionCreatedMatch) {
                    if s.expected_session_id.as_deref() != Some(session_id.as_str()) {
                        return Err(TransceiverError::SessionMismatch(
                            "Skydive session.created did not match the WebRTC answer.".into(),
                        ));
                    }
                    if let Some(exp_rev) = s.expected_state_revision
                        && *state_revision != Some(exp_rev)
                    {
                        return Err(TransceiverError::SessionMismatch(
                            "Skydive did not restore the requested task state revision.".into(),
                        ));
                    }
                    if let Some(exp_hist) = s.expected_history_id.as_deref()
                        && history_id.as_deref() != Some(exp_hist)
                    {
                        return Err(TransceiverError::SessionMismatch(
                            "Skydive did not restore the requested history session.".into(),
                        ));
                    }
                }
                s.lifecycle = SessionLifecycle::Connected {
                    session_id: session_id.clone(),
                };
                Ok(SessionEffect::Ready {
                    session_id: session_id.clone(),
                })
            }
            ServerEvent::SessionClosed { reason } => {
                s.lifecycle = SessionLifecycle::Closed(*reason);
                Ok(SessionEffect::Closed(*reason))
            }
            ServerEvent::ComputerCommands {
                batch_seq,
                commands,
                ..
            } => {
                if *batch_seq != s.next_batch_seq
                    && !sim::mutated(sim::Mutation::IgnoreBatchSeqOrder)
                {
                    return Err(TransceiverError::SequenceError(format!(
                        "Expected Skydive command batch {}, got {batch_seq}.",
                        s.next_batch_seq
                    )));
                }
                let parsed = commands
                    .iter()
                    .map(|line| parse_command_line(line))
                    .collect::<Result<Vec<_>, _>>()?;
                s.next_batch_seq = *batch_seq + 1;
                Ok(SessionEffect::Commands {
                    batch_seq: *batch_seq,
                    parsed,
                })
            }
            ServerEvent::ComputerInputNack {
                submission_id,
                code,
                message,
            } => {
                if !s.in_flight_submissions.remove(submission_id) {
                    return Err(TransceiverError::SequenceError(
                        "Unexpected Skydive input receipt.".into(),
                    ));
                }
                Ok(SessionEffect::InputNack {
                    submission_id: submission_id.clone(),
                    code: code.clone(),
                    message: message.clone(),
                })
            }
            ServerEvent::MemoryUpdateChunk {
                update_id,
                base_revision,
                chunk_index,
                chunk_count,
                data,
            } => {
                if *chunk_count == 0 || *chunk_index >= *chunk_count {
                    return Err(TransceiverError::InterleavedMemoryUpdate(
                        "Invalid Skydive memory update chunk.".into(),
                    ));
                }
                let state = match s.memory_reassembly.take() {
                    None => {
                        if *chunk_index != 0 {
                            return Err(TransceiverError::InterleavedMemoryUpdate(
                                "Invalid Skydive memory update chunk.".into(),
                            ));
                        }
                        MemoryReassembly {
                            update_id: update_id.clone(),
                            base_revision: *base_revision,
                            chunk_count: *chunk_count,
                            next_index: 1,
                            buffer: data.clone(),
                        }
                    }
                    Some(mut current) => {
                        if current.update_id != *update_id
                            && !sim::mutated(sim::Mutation::AllowInterleavedMemoryChunks)
                        {
                            s.memory_reassembly = Some(current);
                            return Err(TransceiverError::InterleavedMemoryUpdate(
                                "Interleaved Skydive memory updates.".into(),
                            ));
                        }
                        if *chunk_index != current.next_index
                            || *chunk_count != current.chunk_count
                        {
                            s.memory_reassembly = Some(current);
                            return Err(TransceiverError::InterleavedMemoryUpdate(
                                "Invalid Skydive memory update chunk.".into(),
                            ));
                        }
                        current.buffer.push_str(data);
                        current.next_index += 1;
                        current
                    }
                };
                if state.next_index == state.chunk_count {
                    Ok(SessionEffect::MemoryUpdateAssembled {
                        update_id: state.update_id,
                        base_revision: state.base_revision,
                        payload: state.buffer,
                    })
                } else {
                    let received = state.next_index;
                    let total = state.chunk_count;
                    s.memory_reassembly = Some(state);
                    Ok(SessionEffect::MemoryUpdatePending {
                        update_id: update_id.clone(),
                        received,
                        total,
                    })
                }
            }
            ServerEvent::ComputerSafetyStarted { check_id } => Ok(SessionEffect::Safety {
                check_id: check_id.clone(),
                finished: false,
                outcome: None,
            }),
            ServerEvent::ComputerSafetyFinished {
                check_id, outcome, ..
            } => Ok(SessionEffect::Safety {
                check_id: check_id.clone(),
                finished: true,
                outcome: Some(outcome.clone()),
            }),
            ServerEvent::ComputerLabelUpdated { label_id, title } => {
                Ok(SessionEffect::LabelUpdated {
                    label_id: label_id.clone(),
                    title: title.clone(),
                })
            }
            other => Ok(SessionEffect::PassThrough(other.clone())),
        })
    }
}
