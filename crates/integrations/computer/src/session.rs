use crate::stream::{CaptureSource, ControlGate, InterruptReason, LatencySummary, sim};
use nanocode_sync::Atom;
use serde_json::{Value, json};

pub const TURBO_CAPTURE_FPS: u32 = 60;
pub const TURBO_WAIT_BUDGET_MS: u64 = 550;
pub const TURBO_KEY_WAIT_MS: u64 = 90;
pub const TURBO_POINTER_WAIT_MS: u64 = 220;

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
    SteerApplied {
        kind: String,
        summary: String,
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
            Self::SteerApplied { kind, summary } => {
                format!("[cua] steer kind={kind} text={summary}")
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
            } => {
                json!({"event": "session_started", "model": model, "transport": transport, "pid": pid, "window_id": window_id})
            }
            Self::FrameCaptured {
                seq,
                source,
                changed,
                latency_ms,
                dropped_superseded,
            } => {
                json!({"event": "frame_captured", "seq": seq, "source": source.name(), "changed": changed, "latency_ms": latency_ms, "dropped_superseded": dropped_superseded})
            }
            Self::ActionDispatched {
                step,
                tool,
                fused_observe,
                elapsed_ms,
            } => {
                json!({"event": "action_dispatched", "step": step, "tool": tool, "fused_observe": fused_observe, "elapsed_ms": elapsed_ms})
            }
            Self::SteerApplied { kind, summary } => {
                json!({"event": "steer_applied", "kind": kind, "summary": summary})
            }
            Self::Interrupted { reason } => {
                json!({"event": "interrupted", "reason": reason.name()})
            }
            Self::FocusLost {
                expected_pid,
                actual_pid,
            } => {
                json!({"event": "focus_lost", "expected_pid": expected_pid, "actual_pid": actual_pid})
            }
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
        let value: Value = serde_json::from_str(line)
            .map_err(|error| format!("invalid sideband JSON: {error}"))?;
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
                            if let Some(v) = rest
                                .get(idx + 1)
                                .and_then(|s| parse_ink_finite(s, 0.0, 512.0))
                            {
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
                            if let Some(v) = rest
                                .get(idx + 1)
                                .and_then(|s| parse_ink_finite(s, 0.5, 64.0))
                            {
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
                            if let Some(v) = tokens
                                .get(idx + 1)
                                .and_then(|s| parse_ink_finite(s, 0.5, 64.0))
                            {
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
                            if let Some(v) = rest
                                .get(idx + 1)
                                .and_then(|s| parse_ink_finite(s, 0.5, 64.0))
                            {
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
                            if let Some(v) = rest
                                .get(idx + 1)
                                .and_then(|s| parse_ink_finite(s, 0.5, 64.0))
                            {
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
        let annotations: Vec<Value> = self
            .annotations
            .iter()
            .map(ScreenAnnotation::to_json)
            .collect();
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
