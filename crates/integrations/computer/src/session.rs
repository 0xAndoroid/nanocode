use crate::stream::{CaptureSource, ControlGate, InterruptReason, LatencySummary, sim};
use nanocode_sync::Atom;
use nanocode_sys::base64::STANDARD;
use serde_json::{Value, json};

pub const ASTRA_MODEL: &str = "gpt-6.3-astra";
pub const ASTRA_TRANSPORT: &str = "responses_websocket_v2";
pub const TURBO_CAPTURE_FPS: u32 = 60;
pub const TURBO_WAIT_BUDGET_MS: u64 = 550;
pub const TURBO_KEY_WAIT_MS: u64 = 90;
pub const TURBO_POINTER_WAIT_MS: u64 = 220;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageDetailMode {
    Low,
    Original,
    Auto,
}

impl ImageDetailMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Original => "original",
            Self::Auto => "auto",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "original" | "high" => Some(Self::Original),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AstraProfile {
    pub model: String,
    pub transport: String,
    pub responses_lite: bool,
    pub websocket_warmup: bool,
    pub incremental_history: bool,
    pub thinking: String,
    pub escalate_thinking: String,
    pub service_tier: String,
    pub default_image_detail: ImageDetailMode,
    pub precision_image_detail: ImageDetailMode,
    pub target_fps: u32,
    pub wait_budget_ms: u64,
    pub max_inflight_frames: usize,
    pub supports_native_audio_input: bool,
    pub supports_native_video_stream: bool,
}

impl AstraProfile {
    #[must_use]
    pub fn turbo() -> Self {
        Self {
            model: ASTRA_MODEL.to_owned(),
            transport: ASTRA_TRANSPORT.to_owned(),
            responses_lite: true,
            websocket_warmup: true,
            incremental_history: true,
            thinking: "low".to_owned(),
            escalate_thinking: "medium".to_owned(),
            service_tier: "priority".to_owned(),
            default_image_detail: ImageDetailMode::Low,
            precision_image_detail: ImageDetailMode::Original,
            target_fps: TURBO_CAPTURE_FPS,
            wait_budget_ms: TURBO_WAIT_BUDGET_MS,
            max_inflight_frames: 1,
            supports_native_audio_input: true,
            supports_native_video_stream: false,
        }
    }

    #[must_use]
    pub const fn detail_for_step(&self, precision_needed: bool, consecutive_unchanged: u32) -> ImageDetailMode {
        if precision_needed || consecutive_unchanged >= 2 {
            self.precision_image_detail
        } else {
            self.default_image_detail
        }
    }

    #[must_use]
    pub fn thinking_for_step(&self, consecutive_unchanged: u32) -> &str {
        if consecutive_unchanged >= 2 {
            &self.escalate_thinking
        } else {
            &self.thinking
        }
    }

    #[must_use]
    pub fn wire_summary(&self) -> Value {
        json!({
            "model": self.model,
            "transport": self.transport,
            "responses_lite": self.responses_lite,
            "websocket_warmup": self.websocket_warmup,
            "incremental_history": self.incremental_history,
            "thinking": self.thinking,
            "escalate_thinking": self.escalate_thinking,
            "service_tier": self.service_tier,
            "default_image_detail": self.default_image_detail.as_str(),
            "precision_image_detail": self.precision_image_detail.as_str(),
            "target_fps": self.target_fps,
            "wait_budget_ms": self.wait_budget_ms,
            "max_inflight_frames": self.max_inflight_frames,
            "supports_native_audio_input": self.supports_native_audio_input,
            "supports_native_video_stream": self.supports_native_video_stream,
            "video_fallback": "bounded_latest_frame_screencapturekit_60fps",
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HudEvent {
    SessionStarted {
        model: String,
        transport: String,
        pid: i64,
        window_id: u32,
    },
    FrameCaptured {
        seq: u64,
        source: CaptureSource,
        changed: bool,
        latency_ms: u64,
        dropped_superseded: u64,
    },
    ActionDispatched {
        step: u64,
        tool: String,
        fused_observe: bool,
        elapsed_ms: u64,
    },
    ModelTurn {
        turn: u64,
        response_id: String,
        incremental: bool,
        detail: ImageDetailMode,
        latency_ms: u64,
    },
    SteerApplied {
        kind: String,
        summary: String,
    },
    AudioFallback {
        reason: String,
        transcript: String,
    },
    Interrupted {
        reason: InterruptReason,
    },
    FocusLost {
        expected_pid: i64,
        actual_pid: Option<i64>,
    },
    Completed {
        steps: u64,
        driver_latency: LatencySummary,
        model_latency: LatencySummary,
        summary: String,
    },
    Error {
        message: String,
    },
}

impl HudEvent {
    #[must_use]
    pub fn format_line(&self) -> String {
        match self {
            Self::SessionStarted {
                model,
                transport,
                pid,
                window_id,
            } => format!(
                "[cua] start model={model} transport={transport} pid={pid} window={window_id}"
            ),
            Self::FrameCaptured {
                seq,
                source,
                changed,
                latency_ms,
                dropped_superseded,
            } => format!(
                "[cua] frame seq={seq} src={} changed={changed} lat={latency_ms}ms dropped={dropped_superseded}",
                source.name()
            ),
            Self::ActionDispatched {
                step,
                tool,
                fused_observe,
                elapsed_ms,
            } => format!(
                "[cua] act step={step} tool={tool} fused={fused_observe} elapsed={elapsed_ms}ms"
            ),
            Self::ModelTurn {
                turn,
                response_id,
                incremental,
                detail,
                latency_ms,
            } => format!(
                "[cua] model turn={turn} id={response_id} delta={incremental} detail={} lat={latency_ms}ms",
                detail.as_str()
            ),
            Self::SteerApplied { kind, summary } => {
                format!("[cua] steer kind={kind} text={summary}")
            }
            Self::AudioFallback { reason, transcript } => {
                format!("[cua] audio-fallback reason={reason} transcript={transcript}")
            }
            Self::Interrupted { reason } => {
                format!("[cua] STOP interrupted={} (zero replay)", reason.name())
            }
            Self::FocusLost {
                expected_pid,
                actual_pid,
            } => format!(
                "[cua] FOCUS-LOST expected_pid={expected_pid} actual_pid={actual_pid:?} (refused)"
            ),
            Self::Completed {
                steps,
                driver_latency,
                model_latency,
                summary,
            } => format!(
                "[cua] done steps={steps} driver_p50={}ms model_p50={}ms: {summary}",
                driver_latency.p50_ms, model_latency.p50_ms
            ),
            Self::Error { message } => format!("[cua] error: {message}"),
        }
    }

    #[must_use]
    pub fn to_json(&self) -> Value {
        match self {
            Self::SessionStarted {
                model,
                transport,
                pid,
                window_id,
            } => json!({"event": "session_started", "model": model, "transport": transport, "pid": pid, "window_id": window_id}),
            Self::FrameCaptured {
                seq,
                source,
                changed,
                latency_ms,
                dropped_superseded,
            } => json!({"event": "frame_captured", "seq": seq, "source": source.name(), "changed": changed, "latency_ms": latency_ms, "dropped_superseded": dropped_superseded}),
            Self::ActionDispatched {
                step,
                tool,
                fused_observe,
                elapsed_ms,
            } => json!({"event": "action_dispatched", "step": step, "tool": tool, "fused_observe": fused_observe, "elapsed_ms": elapsed_ms}),
            Self::ModelTurn {
                turn,
                response_id,
                incremental,
                detail,
                latency_ms,
            } => json!({"event": "model_turn", "turn": turn, "response_id": response_id, "incremental": incremental, "detail": detail.as_str(), "latency_ms": latency_ms}),
            Self::SteerApplied { kind, summary } => {
                json!({"event": "steer_applied", "kind": kind, "summary": summary})
            }
            Self::AudioFallback { reason, transcript } => {
                json!({"event": "audio_fallback", "reason": reason, "transcript": transcript})
            }
            Self::Interrupted { reason } => {
                json!({"event": "interrupted", "reason": reason.name()})
            }
            Self::FocusLost {
                expected_pid,
                actual_pid,
            } => json!({"event": "focus_lost", "expected_pid": expected_pid, "actual_pid": actual_pid}),
            Self::Completed {
                steps,
                driver_latency,
                model_latency,
                summary,
            } => json!({
                "event": "completed",
                "steps": steps,
                "driver_p50_ms": driver_latency.p50_ms,
                "driver_p95_ms": driver_latency.p95_ms,
                "model_p50_ms": model_latency.p50_ms,
                "model_p95_ms": model_latency.p95_ms,
                "summary": summary,
            }),
            Self::Error { message } => json!({"event": "error", "message": message}),
        }
    }
}

#[must_use]
pub fn encode_wav_data_url(wav_bytes: &[u8]) -> String {
    format!("data:audio/wav;base64,{}", STANDARD.encode(wav_bytes))
}

#[must_use]
pub fn synth_pcm_wav(duration_ms: u32, freq_hz: u32) -> Vec<u8> {
    let sample_rate: u32 = 16_000;
    let samples = ((u64::from(sample_rate) * u64::from(duration_ms.clamp(20, 5_000))) / 1000) as usize;
    let data_len = (samples * 2) as u32;
    let riff_len = 36 + data_len;
    let mut out = Vec::with_capacity(44 + samples * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    let period = (sample_rate / freq_hz.max(80)).max(2) as usize;
    for idx in 0..samples {
        let half = period / 2;
        let sample: i16 = if idx % period < half { 6_000 } else { -6_000 };
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

pub const SIDEBAND_MAX_BYTES: usize = 1024 * 1024;
pub const CONTEXT_APPEND_MAX_BYTES: usize = 500;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandoffMode {
    Start,
    Steer,
}

impl HandoffMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Steer => "steer",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandoffChannel {
    Speakable,
    Commentary,
}

impl HandoffChannel {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Speakable => "speakable",
            Self::Commentary => "commentary",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SidebandCommand {
    Handoff {
        handoff_id: String,
        prompt: String,
    },
    SteerAudio {
        wav_base64: String,
        transcript_fallback: Option<String>,
        consented: bool,
    },
    Interrupt {
        reason: InterruptReason,
    },
    Resume,
    Detach,
}

impl SidebandCommand {
    pub fn parse_json_line(line: &str) -> Result<Self, String> {
        if line.len() > SIDEBAND_MAX_BYTES {
            return Err("sideband message exceeds 1 MiB limit".into());
        }
        let value: Value =
            serde_json::from_str(line).map_err(|error| format!("invalid sideband JSON: {error}"))?;
        let kind = value["type"]
            .as_str()
            .ok_or("sideband message missing type")?;
        match kind {
            "handoff" | "delegation.created" => {
                let handoff_id = value["handoff_id"]
                    .as_str()
                    .or_else(|| value["id"].as_str())
                    .filter(|id| !id.trim().is_empty())
                    .ok_or("handoff requires non-empty handoff_id")?
                    .to_owned();
                let prompt = value["prompt"]
                    .as_str()
                    .or_else(|| value["text"].as_str())
                    .filter(|text| !text.trim().is_empty())
                    .ok_or("handoff requires non-empty prompt")?
                    .to_owned();
                Ok(Self::Handoff { handoff_id, prompt })
            }
            "steer_audio" => {
                let wav_base64 = value["wav_base64"]
                    .as_str()
                    .ok_or("steer_audio requires wav_base64")?
                    .to_owned();
                let transcript_fallback = value["transcript_fallback"].as_str().map(str::to_owned);
                let consented = value["consented"].as_bool().unwrap_or(false);
                Ok(Self::SteerAudio {
                    wav_base64,
                    transcript_fallback,
                    consented,
                })
            }
            "interrupt" => {
                let reason = match value["reason"].as_str() {
                    Some("user_pointer_move") => InterruptReason::UserPointerMove,
                    Some("focus_lost") => InterruptReason::FocusLost,
                    Some("window_closed") => InterruptReason::WindowClosed,
                    Some("caller_cancelled") => InterruptReason::CallerCancelled,
                    _ => InterruptReason::UserEscape,
                };
                Ok(Self::Interrupt { reason })
            }
            "resume" => Ok(Self::Resume),
            "detach" => Ok(Self::Detach),
            other => Err(format!("unsupported sideband command type {other:?}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmitOutcome {
    Accepted {
        handoff_id: String,
        mode: HandoffMode,
        seq: u64,
    },
    DuplicateIgnored(String),
    Retired(String),
    Interrupted(InterruptReason),
}

#[derive(Clone, Debug, Default)]
struct AdmissionState {
    active_handoff_id: Option<String>,
    accepted_ids: Vec<String>,
    retired_reason: Option<String>,
    seq: u64,
    duplicates_blocked: u64,
    retired_blocked: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdmissionStats {
    pub accepted: u64,
    pub duplicates_blocked: u64,
    pub retired_blocked: u64,
    pub retired: bool,
}

pub struct HandoffAdmission {
    state: Atom<AdmissionState>,
}

impl Default for HandoffAdmission {
    fn default() -> Self {
        Self::new()
    }
}

impl HandoffAdmission {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Atom::new(AdmissionState::default()),
        }
    }

    pub fn admit(&self, handoff_id: &str, gate: &ControlGate) -> AdmitOutcome {
        if let Some(reason) = gate.interrupted() {
            return AdmitOutcome::Interrupted(reason);
        }
        self.state.update(|state| {
            if let Some(reason) = &state.retired_reason
                && !sim::mutated(sim::Mutation::AdmitAfterRetire)
            {
                state.retired_blocked += 1;
                return AdmitOutcome::Retired(reason.clone());
            }
            if state.accepted_ids.iter().any(|id| id == handoff_id)
                && !sim::mutated(sim::Mutation::ReplayDuplicateHandoff)
            {
                state.duplicates_blocked += 1;
                return AdmitOutcome::DuplicateIgnored(handoff_id.to_owned());
            }
            let mode = if state.active_handoff_id.is_some() {
                HandoffMode::Steer
            } else {
                HandoffMode::Start
            };
            state.seq += 1;
            state.active_handoff_id = Some(handoff_id.to_owned());
            if state.accepted_ids.len() >= 1024 {
                state.accepted_ids.remove(0);
            }
            state.accepted_ids.push(handoff_id.to_owned());
            AdmitOutcome::Accepted {
                handoff_id: handoff_id.to_owned(),
                mode,
                seq: state.seq,
            }
        })
    }

    pub fn finish(&self, handoff_id: &str) {
        self.state.update(|state| {
            if state.active_handoff_id.as_deref() == Some(handoff_id) {
                state.active_handoff_id = None;
            }
        });
    }

    pub fn retire(&self, reason: impl Into<String>) {
        let reason = reason.into();
        self.state.update(|state| {
            state.active_handoff_id = None;
            if state.retired_reason.is_none() {
                state.retired_reason = Some(reason.clone());
            }
        });
    }

    #[must_use]
    pub fn active(&self) -> Option<String> {
        self.state.read(|state| state.active_handoff_id.clone())
    }

    #[must_use]
    pub fn stats(&self) -> AdmissionStats {
        self.state.read(|state| AdmissionStats {
            accepted: state.seq,
            duplicates_blocked: state.duplicates_blocked,
            retired_blocked: state.retired_blocked,
            retired: state.retired_reason.is_some(),
        })
    }
}

#[must_use]
pub fn chunk_bem_context(text: &str, max_bytes: usize) -> Vec<String> {
    let cap = max_bytes.max(1);
    if text.len() <= cap {
        return vec![text.to_owned()];
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let mut end = (start + cap).min(text.len());
        while end > start && !text.is_char_boundary(end) {
            end -= 1;
        }
        if end == start {
            if let Some(ch) = text[start..].chars().next() {
                end = start + ch.len_utf8();
            } else {
                break;
            }
        }
        chunks.push(text[start..end].to_owned());
        start = end;
    }
    chunks
}

#[must_use]
pub fn sideband_context_events(
    handoff_id: &str,
    channel: HandoffChannel,
    text: &str,
) -> Vec<Value> {
    chunk_bem_context(text, CONTEXT_APPEND_MAX_BYTES)
        .into_iter()
        .map(|chunk| {
            json!({
                "type": "delegation.context.append",
                "handoff_id": handoff_id,
                "channel": channel.as_str(),
                "text": chunk,
            })
        })
        .collect()
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChecklistItem {
    pub text: String,
    pub done: bool,
}

pub const SUPPORTED_ANNOTATION_KINDS: [&str; 11] = [
    "text",
    "checklist",
    "highlight",
    "badge",
    "platter",
    "line",
    "arrow",
    "polyline",
    "pen",
    "circle",
    "rect",
];

#[must_use]
pub fn is_supported_annotation_kind(kind: &str) -> bool {
    SUPPORTED_ANNOTATION_KINDS.contains(&kind)
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScreenAnnotation {
    pub id: String,
    pub kind: String,
    pub x: f64,
    pub y: f64,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub text: Option<String>,
    pub items: Vec<ChecklistItem>,
    pub tone: Option<String>,
    pub size: Option<String>,
    pub x2: Option<f64>,
    pub y2: Option<f64>,
    pub radius: Option<f64>,
    pub stroke_width: Option<f64>,
    pub fill: Option<String>,
    pub color: Option<String>,
    pub symbol: Option<String>,
    pub points: Vec<(f64, f64)>,
}

impl ScreenAnnotation {
    #[must_use]
    pub fn to_json(&self) -> Value {
        let items: Vec<Value> = self
            .items
            .iter()
            .map(|item| json!({"text": item.text, "done": item.done}))
            .collect();
        let mut obj = serde_json::Map::new();
        obj.insert("id".into(), json!(self.id));
        obj.insert("kind".into(), json!(self.kind));
        obj.insert("x".into(), json!(self.x));
        obj.insert("y".into(), json!(self.y));
        obj.insert("width".into(), json!(self.width));
        obj.insert("height".into(), json!(self.height));
        obj.insert("text".into(), json!(self.text));
        obj.insert("items".into(), Value::Array(items));
        obj.insert("tone".into(), json!(self.tone));
        obj.insert("size".into(), json!(self.size));
        if let Some(x2) = self.x2 {
            obj.insert("x2".into(), json!(x2));
        }
        if let Some(y2) = self.y2 {
            obj.insert("y2".into(), json!(y2));
        }
        if let Some(radius) = self.radius {
            obj.insert("radius".into(), json!(radius));
        }
        if let Some(stroke_width) = self.stroke_width {
            obj.insert("stroke_width".into(), json!(stroke_width));
        }
        if let Some(fill) = self.fill.as_deref().filter(|s| !s.is_empty()) {
            obj.insert("fill".into(), json!(fill));
        }
        if let Some(color) = self.color.as_deref().filter(|s| !s.is_empty()) {
            obj.insert("color".into(), json!(color));
        }
        if let Some(symbol) = self.symbol.as_deref().filter(|s| !s.is_empty()) {
            obj.insert("symbol".into(), json!(symbol));
        }
        if !self.points.is_empty() {
            let pts: Vec<Value> = self.points.iter().map(|(px, py)| json!([px, py])).collect();
            obj.insert("points".into(), Value::Array(pts));
        }
        Value::Object(obj)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum InkAction {
    Upsert(ScreenAnnotation),
    Erase(String),
    Clear,
}

fn parse_ink_coord(raw: &str) -> Option<f64> {
    let v = raw.trim().parse::<f64>().ok()?;
    if !v.is_finite() {
        return None;
    }
    if sim::mutated(sim::Mutation::CorruptInkCoords) {
        return Some(f64::NAN);
    }
    Some(v.clamp(0.0, 1.0))
}

fn parse_ink_finite(raw: &str, min: f64, max: f64) -> Option<f64> {
    let v = raw.trim().parse::<f64>().ok()?;
    if !v.is_finite() {
        return None;
    }
    if sim::mutated(sim::Mutation::CorruptInkCoords) {
        return Some(f64::NAN);
    }
    Some(v.clamp(min, max))
}

fn parse_pair(token: &str) -> Option<(f64, f64)> {
    let mut parts = token.split(',');
    let x = parse_ink_coord(parts.next()?)?;
    let y = parse_ink_coord(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some((x, y))
}

fn parse_quad(token: &str) -> Option<(f64, f64, f64, f64)> {
    let mut parts = token.split(',');
    let x1 = parse_ink_coord(parts.next()?)?;
    let y1 = parse_ink_coord(parts.next()?)?;
    let x2 = parse_ink_coord(parts.next()?)?;
    let y2 = parse_ink_coord(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some((x1, y1, x2, y2))
}

fn parse_triple(token: &str) -> Option<(f64, f64, f64)> {
    let mut parts = token.split(',');
    let cx = parse_ink_coord(parts.next()?)?;
    let cy = parse_ink_coord(parts.next()?)?;
    let r = parse_ink_finite(parts.next()?, 0.0, 1.0)?;
    if parts.next().is_some() {
        return None;
    }
    Some((cx, cy, r))
}

fn extract_sf_symbol(text: &str) -> Option<String> {
    let start = text.find("[[sf:")?;
    let rest = &text[start + 5..];
    let end = rest.find("]]")?;
    let sym = rest[..end].trim();
    (!sym.is_empty()).then(|| sym.to_owned())
}

#[must_use]
pub fn parse_ink_commands(script: &str) -> Vec<InkAction> {
    if sim::mutated(sim::Mutation::DropInkPrimitives) {
        return Vec::new();
    }
    let mut actions = Vec::new();
    let mut auto_seq: u64 = 0;
    for raw_line in script.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut head_iter = line.split_whitespace();
        let Some(cmd_raw) = head_iter.next() else {
            continue;
        };
        let cmd = cmd_raw.to_ascii_lowercase();
        match cmd.as_str() {
            "clear" => {
                actions.push(InkAction::Clear);
            }
            "erase" => {
                if let Some(id) = head_iter.next().filter(|s| !s.is_empty()) {
                    actions.push(InkAction::Erase(id.to_owned()));
                }
            }
            "platter" => {
                let Some(coords) = head_iter.next().and_then(parse_quad) else {
                    continue;
                };
                let rest: Vec<&str> = head_iter.collect();
                let mut fill = None;
                let mut radius = None;
                let mut id = None;
                let mut idx = 0;
                let mut bad = false;
                while idx < rest.len() {
                    match rest[idx].to_ascii_lowercase().as_str() {
                        "tint" | "fill" => {
                            if let Some(v) = rest.get(idx + 1) {
                                fill = Some((*v).to_owned());
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        "radius" => {
                            if let Some(v) = rest.get(idx + 1).and_then(|s| parse_ink_finite(s, 0.0, 512.0)) {
                                radius = Some(v);
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        "id" => {
                            if let Some(v) = rest.get(idx + 1) {
                                id = Some((*v).to_owned());
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        _ => {
                            idx += 1;
                        }
                    }
                }
                if bad {
                    continue;
                }
                auto_seq += 1;
                let (x1, y1, x2, y2) = coords;
                actions.push(InkAction::Upsert(ScreenAnnotation {
                    id: id.unwrap_or_else(|| format!("ink-{auto_seq}")),
                    kind: "platter".into(),
                    x: x1,
                    y: y1,
                    width: Some((x2 - x1).abs()),
                    height: Some((y2 - y1).abs()),
                    x2: Some(x2),
                    y2: Some(y2),
                    radius,
                    fill,
                    ..ScreenAnnotation::default()
                }));
            }
            "label" => {
                let after_cmd = line[cmd_raw.len()..].trim_start();
                let Some((meta, text_part)) = after_cmd.split_once(':') else {
                    continue;
                };
                let text = text_part.trim();
                if text.is_empty() {
                    continue;
                }
                let mut meta_tokens = meta.split_whitespace();
                let Some((x, y)) = meta_tokens.next().and_then(parse_pair) else {
                    continue;
                };
                let rest: Vec<&str> = meta_tokens.collect();
                let mut color = None;
                let mut size = None;
                let mut id = None;
                let mut idx = 0;
                let mut bad = false;
                while idx < rest.len() {
                    match rest[idx].to_ascii_lowercase().as_str() {
                        "size" => {
                            if let Some(v) = rest.get(idx + 1) {
                                if let Ok(n) = v.parse::<f64>()
                                    && !n.is_finite()
                                {
                                    bad = true;
                                    break;
                                }
                                size = Some((*v).to_owned());
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        "id" => {
                            if let Some(v) = rest.get(idx + 1) {
                                id = Some((*v).to_owned());
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        "color" => {
                            if let Some(v) = rest.get(idx + 1) {
                                color = Some((*v).to_owned());
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        _ => {
                            if color.is_none() {
                                color = Some(rest[idx].to_owned());
                            }
                            idx += 1;
                        }
                    }
                }
                if bad {
                    continue;
                }
                auto_seq += 1;
                let symbol = extract_sf_symbol(text);
                actions.push(InkAction::Upsert(ScreenAnnotation {
                    id: id.unwrap_or_else(|| format!("ink-{auto_seq}")),
                    kind: "text".into(),
                    x,
                    y,
                    text: Some(text.to_owned()),
                    size,
                    color,
                    symbol,
                    ..ScreenAnnotation::default()
                }));
            }
            "line" | "arrow" => {
                let Some((x1, y1, x2, y2)) = head_iter.next().and_then(parse_quad) else {
                    continue;
                };
                let rest: Vec<&str> = head_iter.collect();
                let mut color = None;
                let mut stroke_width = None;
                let mut id = None;
                let mut idx = 0;
                let mut bad = false;
                while idx < rest.len() {
                    match rest[idx].to_ascii_lowercase().as_str() {
                        "width" => {
                            if let Some(v) = rest.get(idx + 1).and_then(|s| parse_ink_finite(s, 0.5, 64.0)) {
                                stroke_width = Some(v);
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        "id" => {
                            if let Some(v) = rest.get(idx + 1) {
                                id = Some((*v).to_owned());
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        _ => {
                            if color.is_none() {
                                color = Some(rest[idx].to_owned());
                            }
                            idx += 1;
                        }
                    }
                }
                if bad {
                    continue;
                }
                auto_seq += 1;
                actions.push(InkAction::Upsert(ScreenAnnotation {
                    id: id.unwrap_or_else(|| format!("ink-{auto_seq}")),
                    kind: cmd,
                    x: x1,
                    y: y1,
                    x2: Some(x2),
                    y2: Some(y2),
                    stroke_width,
                    color,
                    ..ScreenAnnotation::default()
                }));
            }
            "polyline" | "pen" => {
                let tokens: Vec<&str> = head_iter.collect();
                let mut points = Vec::new();
                let mut idx = 0;
                let mut bad = false;
                while idx < tokens.len() && tokens[idx].contains(',') {
                    if let Some(pt) = parse_pair(tokens[idx]) {
                        points.push(pt);
                        idx += 1;
                    } else {
                        bad = true;
                        break;
                    }
                }
                if bad || points.len() < 2 {
                    continue;
                }
                let mut color = None;
                let mut stroke_width = None;
                let mut id = None;
                while idx < tokens.len() {
                    match tokens[idx].to_ascii_lowercase().as_str() {
                        "width" => {
                            if let Some(v) = tokens.get(idx + 1).and_then(|s| parse_ink_finite(s, 0.5, 64.0)) {
                                stroke_width = Some(v);
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        "id" => {
                            if let Some(v) = tokens.get(idx + 1) {
                                id = Some((*v).to_owned());
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        _ => {
                            if color.is_none() {
                                color = Some(tokens[idx].to_owned());
                            }
                            idx += 1;
                        }
                    }
                }
                if bad {
                    continue;
                }
                auto_seq += 1;
                let (x, y) = points[0];
                let (x2, y2) = points[points.len() - 1];
                actions.push(InkAction::Upsert(ScreenAnnotation {
                    id: id.unwrap_or_else(|| format!("ink-{auto_seq}")),
                    kind: cmd,
                    x,
                    y,
                    x2: Some(x2),
                    y2: Some(y2),
                    stroke_width,
                    color,
                    points,
                    ..ScreenAnnotation::default()
                }));
            }
            "circle" => {
                let Some((cx, cy, r)) = head_iter.next().and_then(parse_triple) else {
                    continue;
                };
                let rest: Vec<&str> = head_iter.collect();
                let mut color = None;
                let mut fill = None;
                let mut stroke_width = None;
                let mut id = None;
                let mut idx = 0;
                let mut bad = false;
                while idx < rest.len() {
                    match rest[idx].to_ascii_lowercase().as_str() {
                        "fill" => {
                            if let Some(v) = rest.get(idx + 1) {
                                fill = Some((*v).to_owned());
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        "width" => {
                            if let Some(v) = rest.get(idx + 1).and_then(|s| parse_ink_finite(s, 0.5, 64.0)) {
                                stroke_width = Some(v);
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        "id" => {
                            if let Some(v) = rest.get(idx + 1) {
                                id = Some((*v).to_owned());
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        _ => {
                            if color.is_none() {
                                color = Some(rest[idx].to_owned());
                            }
                            idx += 1;
                        }
                    }
                }
                if bad {
                    continue;
                }
                auto_seq += 1;
                actions.push(InkAction::Upsert(ScreenAnnotation {
                    id: id.unwrap_or_else(|| format!("ink-{auto_seq}")),
                    kind: "circle".into(),
                    x: cx,
                    y: cy,
                    radius: Some(r),
                    stroke_width,
                    fill,
                    color,
                    ..ScreenAnnotation::default()
                }));
            }
            "rect" => {
                let Some((x1, y1, x2, y2)) = head_iter.next().and_then(parse_quad) else {
                    continue;
                };
                let rest: Vec<&str> = head_iter.collect();
                let mut color = None;
                let mut fill = None;
                let mut stroke_width = None;
                let mut id = None;
                let mut idx = 0;
                let mut bad = false;
                while idx < rest.len() {
                    match rest[idx].to_ascii_lowercase().as_str() {
                        "fill" => {
                            if let Some(v) = rest.get(idx + 1) {
                                fill = Some((*v).to_owned());
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        "width" => {
                            if let Some(v) = rest.get(idx + 1).and_then(|s| parse_ink_finite(s, 0.5, 64.0)) {
                                stroke_width = Some(v);
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        "id" => {
                            if let Some(v) = rest.get(idx + 1) {
                                id = Some((*v).to_owned());
                                idx += 2;
                            } else {
                                bad = true;
                                break;
                            }
                        }
                        _ => {
                            if color.is_none() {
                                color = Some(rest[idx].to_owned());
                            }
                            idx += 1;
                        }
                    }
                }
                if bad {
                    continue;
                }
                auto_seq += 1;
                actions.push(InkAction::Upsert(ScreenAnnotation {
                    id: id.unwrap_or_else(|| format!("ink-{auto_seq}")),
                    kind: "rect".into(),
                    x: x1,
                    y: y1,
                    width: Some((x2 - x1).abs()),
                    height: Some((y2 - y1).abs()),
                    x2: Some(x2),
                    y2: Some(y2),
                    stroke_width,
                    fill,
                    color,
                    ..ScreenAnnotation::default()
                }));
            }
            _ => {}
        }
    }
    actions
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveSnapshot {
    pub active: bool,
    pub session_id: String,
    pub pid: Option<i64>,
    pub window_id: Option<u32>,
    pub app_name: String,
    pub bundle_id: String,
    pub pill_label: String,
    pub step_summary: String,
    pub cursor_x: Option<f64>,
    pub cursor_y: Option<f64>,
    pub frame_seq: u64,
    pub frame_width: u32,
    pub frame_height: u32,
    pub frame_jpeg: Option<std::sync::Arc<[u8]>>,
    pub annotations: Vec<ScreenAnnotation>,
    pub interrupted: Option<InterruptReason>,
    pub updated_ms: u64,
}

impl LiveSnapshot {
    #[must_use]
    pub fn meta_json(&self) -> Value {
        let annotations: Vec<Value> = self.annotations.iter().map(ScreenAnnotation::to_json).collect();
        let pill = if self.pill_label.is_empty() {
            &self.step_summary
        } else {
            &self.pill_label
        };
        json!({
            "active": self.active,
            "session_id": self.session_id,
            "pid": self.pid,
            "window_id": self.window_id,
            "app": self.app_name,
            "app_name": self.app_name,
            "bundle_id": self.bundle_id,
            "pill_label": pill,
            "step_line": self.step_summary,
            "step_summary": self.step_summary,
            "cursor": self.cursor_x.zip(self.cursor_y).map(|(x, y)| json!({"x": x, "y": y})),
            "cursor_x": self.cursor_x,
            "cursor_y": self.cursor_y,
            "frame_seq": self.frame_seq,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "frame_bytes": self.frame_jpeg.as_ref().map_or(0, |bytes| bytes.len()),
            "annotations": annotations,
            "interrupted": self.interrupted.map(InterruptReason::name),
            "interrupted_reason": self.interrupted.map(InterruptReason::name),
            "updated_ms": self.updated_ms,
        })
    }
}

pub struct LiveHud {
    state: Atom<LiveSnapshot>,
}

impl Default for LiveHud {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveHud {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Atom::new(LiveSnapshot::default()),
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> LiveSnapshot {
        self.state.read(Clone::clone)
    }

    pub fn record_step(&self, step: &LiveStep<'_>) {
        self.state.update(|snap| {
            snap.active = true;
            snap.session_id.clear();
            snap.session_id.push_str(step.session_id);
            snap.pid = step.pid;
            snap.window_id = step.window_id;
            snap.app_name.clear();
            snap.app_name.push_str(step.app_name);
            snap.bundle_id.clear();
            snap.bundle_id.push_str(step.bundle_id);
            snap.step_summary.clear();
            snap.step_summary.push_str(step.step_summary);
            snap.cursor_x = step.cursor.map(|(x, _)| x);
            snap.cursor_y = step.cursor.map(|(_, y)| y);
            snap.interrupted = None;
            snap.updated_ms = step.updated_ms;
        });
    }

    pub fn record_frame(
        &self,
        seq: u64,
        width: u32,
        height: u32,
        jpeg: std::sync::Arc<[u8]>,
        updated_ms: u64,
    ) {
        self.state.update(|snap| {
            if seq >= snap.frame_seq {
                snap.frame_seq = seq;
                snap.frame_width = width;
                snap.frame_height = height;
                snap.frame_jpeg = Some(std::sync::Arc::clone(&jpeg));
                snap.updated_ms = updated_ms;
            }
        });
    }

    pub fn record_interrupt(&self, reason: InterruptReason, updated_ms: u64) {
        self.state.update(|snap| {
            snap.interrupted = Some(reason);
            snap.cursor_x = None;
            snap.cursor_y = None;
            snap.step_summary = format!("Interrupted ({})", reason.name());
            snap.updated_ms = updated_ms;
        });
    }

    pub fn clear_interrupt(&self, updated_ms: u64) {
        self.state.update(|snap| {
            snap.interrupted = None;
            snap.updated_ms = updated_ms;
        });
    }

    pub fn set_pill_label(&self, label: &str, updated_ms: u64) {
        self.state.update(|snap| {
            snap.active = true;
            snap.pill_label.clear();
            snap.pill_label.push_str(label.trim());
            snap.updated_ms = updated_ms;
        });
    }

    pub fn upsert_annotation(&self, annotation: ScreenAnnotation, updated_ms: u64) {
        self.state.update(|snap| {
            snap.active = true;
            if let Some(existing) = snap.annotations.iter_mut().find(|a| a.id == annotation.id) {
                *existing = annotation.clone();
            } else {
                if snap.annotations.len() >= 16 {
                    snap.annotations.remove(0);
                }
                snap.annotations.push(annotation.clone());
            }
            snap.updated_ms = updated_ms;
        });
    }

    pub fn remove_annotation(&self, id: &str, updated_ms: u64) {
        self.state.update(|snap| {
            snap.annotations.retain(|a| a.id != id);
            snap.updated_ms = updated_ms;
        });
    }

    pub fn clear_annotations(&self, updated_ms: u64) {
        self.state.update(|snap| {
            snap.annotations.clear();
            snap.updated_ms = updated_ms;
        });
    }

    pub fn end_turn(&self, session_id: &str, updated_ms: u64) {
        self.state.update(|snap| {
            if session_id.is_empty() || snap.session_id == session_id {
                snap.active = false;
                snap.cursor_x = None;
                snap.cursor_y = None;
                snap.step_summary = "Idle".into();
                snap.pill_label.clear();
                snap.annotations.clear();
                snap.updated_ms = updated_ms;
            }
        });
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LiveStep<'a> {
    pub session_id: &'a str,
    pub pid: Option<i64>,
    pub window_id: Option<u32>,
    pub app_name: &'a str,
    pub bundle_id: &'a str,
    pub step_summary: &'a str,
    pub cursor: Option<(f64, f64)>,
    pub updated_ms: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WireTurnEvent {
    TextDelta {
        phase: crate::voice::BemPhase,
        text: String,
    },
    StreamedStatement {
        call_id: String,
        tool_name: String,
        statement: String,
    },
    FunctionCall(Value),
    Completed(Value),
    Failed(u16, Value),
}

#[derive(Clone, Debug, Default)]
pub struct StreamingStatementParser {
    buf: String,
    depth: usize,
    in_quote: Option<char>,
    escaped: bool,
    in_line_comment: bool,
    in_block_comment: bool,
    prev_char: Option<char>,
}

impl StreamingStatementParser {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_delta(&mut self, delta: &str) -> Vec<String> {
        let mut out = Vec::new();
        if sim::mutated(sim::Mutation::BreakStatementStreaming) {
            self.buf.push_str(delta);
            return out;
        }
        for ch in delta.chars() {
            if self.in_line_comment {
                self.buf.push(ch);
                if ch == '\n' {
                    self.in_line_comment = false;
                }
                self.prev_char = Some(ch);
                continue;
            }
            if self.in_block_comment {
                self.buf.push(ch);
                if self.prev_char == Some('*') && ch == '/' {
                    self.in_block_comment = false;
                }
                self.prev_char = Some(ch);
                continue;
            }
            if let Some(q) = self.in_quote {
                self.buf.push(ch);
                if self.escaped {
                    self.escaped = false;
                } else if ch == '\\' {
                    self.escaped = true;
                } else if ch == q {
                    self.in_quote = None;
                }
                self.prev_char = Some(ch);
                continue;
            }
            if self.prev_char == Some('/') && ch == '/' {
                self.buf.push(ch);
                self.in_line_comment = true;
                self.prev_char = Some(ch);
                continue;
            }
            if self.prev_char == Some('/') && ch == '*' {
                self.buf.push(ch);
                self.in_block_comment = true;
                self.prev_char = Some(ch);
                continue;
            }
            match ch {
                '\'' | '"' | '\u{60}' => {
                    self.in_quote = Some(ch);
                    self.buf.push(ch);
                }
                '(' | '{' | '[' => {
                    self.depth += 1;
                    self.buf.push(ch);
                }
                ')' | '}' | ']' => {
                    self.depth = self.depth.saturating_sub(1);
                    self.buf.push(ch);
                }
                ';' | '\n' if self.depth == 0 => {
                    let trimmed = self.buf.trim();
                    if !trimmed.is_empty() && !trimmed.starts_with("//") {
                        out.push(trimmed.to_owned());
                    }
                    self.buf.clear();
                }
                _ => self.buf.push(ch),
            }
            self.prev_char = Some(ch);
        }
        out
    }

    pub fn finish(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        let trimmed = self.buf.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_owned());
        }
        self.buf.clear();
        self.depth = 0;
        self.in_quote = None;
        self.escaped = false;
        self.in_line_comment = false;
        self.in_block_comment = false;
        self.prev_char = None;
        out
    }
}

pub struct AstraWireSession {
    profile: AstraProfile,
    codex_chatgpt: bool,
    session_id: String,
    instructions: String,
    developer_prompt: Option<String>,
    tools_schema: Value,
    use_priority_tier: bool,
    turn_state: Option<String>,
    previous_response_id: Option<String>,
    turn_index: u64,
    dispatched_call_ids: Vec<String>,
    active_custom_call_id: Option<String>,
    active_custom_call_name: Option<String>,
    active_custom_streamed_count: usize,
    stmt_parser: StreamingStatementParser,
    bem: crate::voice::BemChannelParser,
}

impl AstraWireSession {
    #[must_use]
    pub fn new(
        profile: AstraProfile,
        codex_chatgpt: bool,
        session_id: String,
        instructions: String,
        tools_schema: Value,
    ) -> Self {
        Self::with_developer_prompt(
            profile,
            codex_chatgpt,
            session_id,
            instructions,
            None,
            tools_schema,
        )
    }

    #[must_use]
    pub fn with_developer_prompt(
        profile: AstraProfile,
        codex_chatgpt: bool,
        session_id: String,
        instructions: String,
        developer_prompt: Option<String>,
        tools_schema: Value,
    ) -> Self {
        let use_priority_tier = profile.service_tier == "priority";
        Self {
            profile,
            codex_chatgpt,
            session_id,
            instructions,
            developer_prompt,
            tools_schema,
            use_priority_tier,
            turn_state: None,
            previous_response_id: None,
            turn_index: 0,
            dispatched_call_ids: Vec::new(),
            active_custom_call_id: None,
            active_custom_call_name: None,
            active_custom_streamed_count: 0,
            stmt_parser: StreamingStatementParser::new(),
            bem: crate::voice::BemChannelParser::new(),
        }
    }

    pub const fn disable_priority_tier(&mut self) {
        self.use_priority_tier = false;
    }

    #[must_use]
    pub const fn priority_tier_enabled(&self) -> bool {
        self.use_priority_tier
    }

    pub fn record_upgrade_turn_state(&mut self, header: Option<&str>) {
        if sim::mutated(sim::Mutation::DropStickyTurnState) {
            self.turn_state = None;
            return;
        }
        if let Some(value) = header.map(str::trim).filter(|s| !s.is_empty()) {
            self.turn_state = Some(value.to_owned());
        }
    }

    #[must_use]
    pub fn sticky_turn_state(&self) -> Option<&str> {
        if sim::mutated(sim::Mutation::DropStickyTurnState) {
            return None;
        }
        self.turn_state.as_deref()
    }

    #[must_use]
    pub fn previous_response_id(&self) -> Option<&str> {
        self.previous_response_id.as_deref()
    }

    pub fn set_previous_response_id(&mut self, id: Option<String>) {
        if sim::mutated(sim::Mutation::SkipWsPrewarm) && self.turn_index == 0 {
            self.previous_response_id = None;
            return;
        }
        self.previous_response_id = id;
    }

    #[must_use]
    pub fn build_prewarm_request(&self) -> Option<Value> {
        if !self.profile.websocket_warmup || sim::mutated(sim::Mutation::SkipWsPrewarm) {
            return None;
        }
        let prewarm_input = if let Some(dev) = &self.developer_prompt
            && !sim::mutated(sim::Mutation::SkipDeveloperPrewarm)
        {
            json!([{
                "role": "developer",
                "content": [{ "type": "input_text", "text": dev }]
            }])
        } else {
            json!([])
        };
        let mut body = self.base_request(prewarm_input, false);
        body["type"] = "response.create".into();
        body["generate"] = false.into();
        Some(body)
    }

    #[must_use]
    pub fn build_turn_request(&mut self, input_items: Value) -> Value {
        self.turn_index += 1;
        let mutate_props =
            sim::mutated(sim::Mutation::MutateContinuationProps) && self.turn_index >= 2;
        let mut body = self.base_request(input_items, mutate_props);
        if let Some(prev) = &self.previous_response_id {
            body["previous_response_id"] = prev.clone().into();
        }
        body
    }

    fn base_request(&self, input_items: Value, mutate_props: bool) -> Value {
        let effort = if mutate_props {
            self.profile.escalate_thinking.as_str()
        } else {
            self.profile.thinking.as_str()
        };
        let mut reasoning = json!({"effort": effort});
        if sim::mutated(sim::Mutation::InvalidReasoningSummary) {
            reasoning["summary"] = "none".into();
        }
        let effective_instructions = if sim::mutated(sim::Mutation::SkipDeveloperPrewarm)
            && let Some(dev) = &self.developer_prompt
        {
            dev.as_str()
        } else {
            self.instructions.as_str()
        };
        let tools_val = if sim::mutated(sim::Mutation::BreakCustomToolMode) {
            json!([{
                "type": "function",
                "name": "cua_repl",
                "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}
            }])
        } else {
            self.tools_schema.clone()
        };
        if self.codex_chatgpt {
            let mut body = json!({
                "model": self.profile.model,
                "instructions": effective_instructions,
                "input": input_items,
                "tools": tools_val,
                "tool_choice": "auto",
                "parallel_tool_calls": true,
                "reasoning": reasoning,
                "store": false,
                "prompt_cache_key": self.session_id,
                "client_metadata": {
                    "x-codex-responses-lite": if self.profile.responses_lite { "true" } else { "false" }
                }
            });
            if self.use_priority_tier && !sim::mutated(sim::Mutation::DropPriorityTier) {
                body["service_tier"] = "priority".into();
            }
            body
        } else {
            let mut body = json!({
                "model": self.profile.model,
                "instructions": effective_instructions,
                "input": input_items,
                "tools": tools_val,
                "tool_choice": "auto",
                "parallel_tool_calls": true,
                "reasoning": reasoning,
                "prompt_cache_key": self.session_id,
                "prompt_cache_retention": "in-memory"
            });
            if self.use_priority_tier && !sim::mutated(sim::Mutation::DropPriorityTier) {
                body["service_tier"] = self.profile.service_tier.clone().into();
            }
            body
        }
    }

    #[must_use]
    pub fn continuation_fingerprint(request: &Value) -> u64 {
        let projected = json!({
            "model": request["model"],
            "instructions": request["instructions"],
            "tools": request["tools"],
            "tool_choice": request["tool_choice"],
            "parallel_tool_calls": request["parallel_tool_calls"],
            "reasoning": request["reasoning"],
            "store": request["store"],
            "prompt_cache_key": request["prompt_cache_key"],
            "service_tier": request["service_tier"],
            "client_metadata": request["client_metadata"],
        });
        let raw = projected.to_string();
        crate::stream::hash_bytes(raw.as_bytes())
    }

    #[must_use]
    pub fn tool_output_item(call_item: &Value, call_id: &str, output: String) -> Value {
        let is_custom = call_item["type"] == "custom_tool_call"
            && !sim::mutated(sim::Mutation::BreakCustomToolMode);
        json!({
            "type": if is_custom { "custom_tool_call_output" } else { "function_call_output" },
            "call_id": call_id,
            "output": output,
        })
    }

    pub fn begin_turn(&mut self) {
        self.dispatched_call_ids.clear();
        self.active_custom_call_id = None;
        self.active_custom_call_name = None;
        self.active_custom_streamed_count = 0;
        self.stmt_parser = StreamingStatementParser::new();
        self.bem = crate::voice::BemChannelParser::new();
    }

    pub fn on_ws_event(&mut self, event: &Value) -> Vec<WireTurnEvent> {
        let mut out = Vec::new();
        match event["type"].as_str() {
            Some("response.output_text.delta") => {
                if let Some(delta) = event["delta"].as_str() {
                    for (phase, text) in self.bem.push_delta(delta) {
                        out.push(WireTurnEvent::TextDelta { phase, text });
                    }
                }
            }
            Some("response.output_item.added") => {
                if event["item"]["type"] == "custom_tool_call" {
                    let cid = event["item"]["call_id"]
                        .as_str()
                        .unwrap_or("call")
                        .to_owned();
                    let name = event["item"]["name"]
                        .as_str()
                        .unwrap_or("cua_repl")
                        .to_owned();
                    self.active_custom_call_id = Some(cid);
                    self.active_custom_call_name = Some(name);
                    self.active_custom_streamed_count = 0;
                    self.stmt_parser = StreamingStatementParser::new();
                }
            }
            Some("response.custom_tool_call_input.delta") => {
                if let Some(delta) = event["delta"].as_str() {
                    let cid = self
                        .active_custom_call_id
                        .clone()
                        .unwrap_or_else(|| "call".to_owned());
                    let name = self
                        .active_custom_call_name
                        .clone()
                        .unwrap_or_else(|| "cua_repl".to_owned());
                    for statement in self.stmt_parser.push_delta(delta) {
                        self.active_custom_streamed_count += 1;
                        out.push(WireTurnEvent::StreamedStatement {
                            call_id: cid.clone(),
                            tool_name: name.clone(),
                            statement,
                        });
                    }
                }
            }
            Some("response.output_item.done") => {
                let it = event["item"]["type"].as_str();
                if matches!(it, Some("function_call" | "custom_tool_call")) {
                    if it == Some("custom_tool_call") {
                        let cid = event["item"]["call_id"]
                            .as_str()
                            .or(self.active_custom_call_id.as_deref())
                            .unwrap_or("call")
                            .to_owned();
                        let name = event["item"]["name"]
                            .as_str()
                            .or(self.active_custom_call_name.as_deref())
                            .unwrap_or("cua_repl")
                            .to_owned();
                        for statement in self.stmt_parser.finish() {
                            self.active_custom_streamed_count += 1;
                            out.push(WireTurnEvent::StreamedStatement {
                                call_id: cid.clone(),
                                tool_name: name.clone(),
                                statement,
                            });
                        }
                        self.active_custom_call_id = None;
                        self.active_custom_call_name = None;
                    }
                    let cid = event["item"]["call_id"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned();
                    let already = !cid.is_empty()
                        && self.dispatched_call_ids.iter().any(|seen| seen == &cid);
                    if !already || sim::mutated(sim::Mutation::DuplicateStreamedToolCall) {
                        if !cid.is_empty() {
                            self.dispatched_call_ids.push(cid);
                        }
                        let mut item = event["item"].clone();
                        if it == Some("custom_tool_call") && self.active_custom_streamed_count > 0 {
                            item["streamed_statements"] =
                                (self.active_custom_streamed_count as u64).into();
                        }
                        self.active_custom_streamed_count = 0;
                        out.push(WireTurnEvent::FunctionCall(item));
                    }
                }
            }
            Some("response.completed") => {
                for (phase, text) in self.bem.finish() {
                    out.push(WireTurnEvent::TextDelta { phase, text });
                }
                let resp = event["response"].clone();
                if let Some(id) = resp["id"].as_str().filter(|s| !s.is_empty()) {
                    self.previous_response_id = Some(id.to_owned());
                }
                if let Some(items) = resp["output"].as_array() {
                    for item in items {
                        if !matches!(
                            item["type"].as_str(),
                            Some("function_call" | "custom_tool_call")
                        ) {
                            continue;
                        }
                        let cid = item["call_id"].as_str().unwrap_or_default();
                        let already = !cid.is_empty()
                            && self.dispatched_call_ids.iter().any(|seen| seen == cid);
                        if !already || sim::mutated(sim::Mutation::DuplicateStreamedToolCall) {
                            if !cid.is_empty() {
                                self.dispatched_call_ids.push(cid.to_owned());
                            }
                            out.push(WireTurnEvent::FunctionCall(item.clone()));
                        }
                    }
                }
                out.push(WireTurnEvent::Completed(resp));
            }
            Some("response.failed" | "error") => {
                let raw = event.to_string();
                if raw.contains("previous_response_not_found")
                    || raw.contains("responses_request_properties_mismatch")
                {
                    self.previous_response_id = None;
                }
                out.push(WireTurnEvent::Failed(400, event.clone()));
            }
            None if event.get("output").is_some() => {
                if let Some(id) = event["id"].as_str().filter(|s| !s.is_empty()) {
                    self.previous_response_id = Some(id.to_owned());
                }
                if let Some(items) = event["output"].as_array() {
                    for item in items {
                        if matches!(
                            item["type"].as_str(),
                            Some("function_call" | "custom_tool_call")
                        ) {
                            let cid = item["call_id"].as_str().unwrap_or_default();
                            let already = !cid.is_empty()
                                && self.dispatched_call_ids.iter().any(|seen| seen == cid);
                            if !already || sim::mutated(sim::Mutation::DuplicateStreamedToolCall) {
                                if !cid.is_empty() {
                                    self.dispatched_call_ids.push(cid.to_owned());
                                }
                                out.push(WireTurnEvent::FunctionCall(item.clone()));
                            }
                        }
                    }
                }
                out.push(WireTurnEvent::Completed(event.clone()));
            }
            _ => {}
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipboardGuard {
    previous: Option<String>,
    pasted: String,
}

impl ClipboardGuard {
    #[must_use]
    pub fn new(previous: Option<String>, pasted: &str) -> Self {
        Self {
            previous,
            pasted: pasted.to_owned(),
        }
    }

    #[must_use]
    pub fn restore_value(&self, current: Option<&str>) -> Option<&str> {
        if sim::mutated(sim::Mutation::ClobberClipboardOnPaste) {
            return None;
        }
        let prev = self.previous.as_deref()?;
        if current == Some(self.pasted.as_str()) {
            Some(prev)
        } else {
            None
        }
    }
}
