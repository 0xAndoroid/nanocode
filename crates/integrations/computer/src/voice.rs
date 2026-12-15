use crate::{
    session::{
        AdmitOutcome, CONTEXT_APPEND_MAX_BYTES, HandoffAdmission, HandoffChannel, HandoffMode,
        ImageDetailMode, sideband_context_events,
    },
    stream::{ControlGate, InterruptReason, SteerEvent, SteerQueue, sim},
};
use nanocode_sync::Atom;
use nanocode_sys::base64::STANDARD;
use serde_json::{Value, json};

pub const DEFAULT_REALTIME_MODEL: &str = "gpt-realtime-1.5";
pub const CHATGPT_REALTIME_MODEL: &str = "gpt-live-1.1-codex";
pub const DEFAULT_VOICE_NAME: &str = "marin";
pub const CHATGPT_VOICE_NAME: &str = "cove";
pub const REALTIME_SAMPLE_RATE_HZ: u32 = 24_000;
pub const OPENAI_ALPHA_QUICKSILVER: &str = "quicksilver=v2";
pub const ATTESTATION_UNAVAILABLE: &str = r#"{"v":1,"s":1}"#;
pub const CHATGPT_REALTIME_CALLS_URL: &str =
    "https://chatgpt.com/backend-api/realtime/calls?intent=quicksilver&architecture=avas";
pub const CHATGPT_LIVE_SIDEBAND_BASE: &str = "wss://chatgpt.com/backend-api/live";
pub const OPENAI_REALTIME_WS: &str = "wss://api.openai.com/v1/realtime?model=gpt-realtime-1.5";
pub const OPENAI_REALTIME_CALLS_URL: &str = "https://api.openai.com/v1/realtime/calls";
pub const WEBRTC_INPUT_FRAME_SAMPLES: usize = 480;
pub const SIDEBAND_RECONNECT_BASE_MS: u64 = 200;
pub const SIDEBAND_RECONNECT_MAX_MS: u64 = 5_000;
pub const WEBRTC_MAX_QUEUED_FRAMES: usize = 64;

#[must_use]
pub const fn default_voice_url(codex_chatgpt: bool) -> &'static str {
    if codex_chatgpt {
        CHATGPT_LIVE_SIDEBAND_BASE
    } else {
        OPENAI_REALTIME_WS
    }
}

#[must_use]
pub fn chatgpt_realtime_alpha_header() -> &'static str {
    if sim::mutated(sim::Mutation::WrongQuicksilverHeader) {
        "realtime=v1"
    } else {
        OPENAI_ALPHA_QUICKSILVER
    }
}

#[must_use]
pub fn chatgpt_live_sideband_url(call_id: &str) -> String {
    let trimmed = call_id.trim().trim_matches('/');
    format!("{CHATGPT_LIVE_SIDEBAND_BASE}/{trimmed}")
}

#[must_use]
pub fn parse_call_id_from_location(location: &str) -> Option<String> {
    location
        .split('?')
        .next()
        .unwrap_or(location)
        .rsplit('/')
        .find(|seg| {
            (seg.starts_with("rtc_") && seg.len() > 4)
                || (seg.len() == 36
                    && seg.char_indices().all(|(i, c)| match i {
                        8 | 13 | 18 | 23 => c == '-',
                        _ => c.is_ascii_hexdigit(),
                    }))
        })
        .map(str::to_owned)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransportMode {
    #[default]
    PersistentWebSocket,
    HttpResponses,
}

impl TransportMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PersistentWebSocket => "responses_websocket_v2",
            Self::HttpResponses => "http_responses",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "ws" | "websocket" | "responses_websocket_v2" => Some(Self::PersistentWebSocket),
            "http" | "https" | "http_responses" => Some(Self::HttpResponses),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RealtimeProtocolMode {
    #[default]
    FramelessBidi,
    RealtimeV2,
}

impl RealtimeProtocolMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FramelessBidi => "frameless_bidi",
            Self::RealtimeV2 => "realtime_v2",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BemPhase {
    Analysis,
    Commentary,
    Final,
}

impl BemPhase {
    #[must_use]
    pub const fn channel(self) -> Option<HandoffChannel> {
        match self {
            Self::Analysis => None,
            Self::Commentary => Some(HandoffChannel::Commentary),
            Self::Final => Some(HandoffChannel::Speakable),
        }
    }
}

const BEM_TAGS: [(&str, BemPhase); 3] = [
    ("[ANALYSIS]", BemPhase::Analysis),
    ("[COMMENTARY]", BemPhase::Commentary),
    ("[FINAL]", BemPhase::Final),
];

#[derive(Clone, Debug, Default)]
pub struct BemChannelParser {
    phase: Option<BemPhase>,
    pending: String,
}

impl BemChannelParser {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn current_phase(&self) -> Option<BemPhase> {
        self.phase
    }

    pub fn push_delta(&mut self, delta: &str) -> Vec<(BemPhase, String)> {
        self.pending.push_str(delta);
        self.drain_ready(false)
    }

    pub fn finish(&mut self) -> Vec<(BemPhase, String)> {
        self.drain_ready(true)
    }

    fn drain_ready(&mut self, flush: bool) -> Vec<(BemPhase, String)> {
        let mut out = Vec::new();
        loop {
            if self.pending.is_empty() {
                break;
            }
            if let Some(bracket_pos) = self.pending.find('[') {
                if bracket_pos > 0 {
                    let prefix = self.pending[..bracket_pos].to_owned();
                    self.pending.drain(..bracket_pos);
                    let phase = self.phase.unwrap_or(BemPhase::Commentary);
                    if !prefix.is_empty() {
                        out.push((phase, prefix));
                    }
                    continue;
                }
                let mut matched = None;
                let mut partial = false;
                for (tag, phase) in BEM_TAGS {
                    if self.pending.starts_with(tag) {
                        matched = Some((tag.len(), phase));
                        break;
                    }
                    if tag.starts_with(self.pending.as_str()) {
                        partial = true;
                    }
                }
                if let Some((tag_len, next_phase)) = matched {
                    self.pending.drain(..tag_len);
                    let trimmed = self.pending.trim_start_matches([' ', '\t']).len();
                    let ws = self.pending.len() - trimmed;
                    if ws > 0 {
                        self.pending.drain(..ws);
                    }
                    self.phase = Some(next_phase);
                    continue;
                }
                if partial && !flush && !sim::mutated(sim::Mutation::FlushPartialBemTag) {
                    break;
                }
                let ch_len = self.pending.chars().next().map_or(1, char::len_utf8);
                let head = self.pending[..ch_len].to_owned();
                self.pending.drain(..ch_len);
                let phase = self.phase.unwrap_or(BemPhase::Commentary);
                out.push((phase, head));
                continue;
            }
            let text = std::mem::take(&mut self.pending);
            let phase = self.phase.unwrap_or(BemPhase::Commentary);
            if !text.is_empty() {
                out.push((phase, text));
            }
            break;
        }
        out
    }
}

fn chunk_utf8_bytes(text: &str, max_bytes: usize) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let limit = max_bytes.max(16);
    let mut chunks = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        let len = ch.len_utf8();
        if !current.is_empty() && current.len() + len > limit {
            chunks.push(std::mem::take(&mut current));
        }
        current.push(ch);
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceConfig {
    pub enabled: bool,
    pub realtime_model: String,
    pub voice: String,
    pub sample_rate_hz: u32,
    pub barge_in_interrupt: bool,
    pub audio_consent: bool,
    pub protocol: RealtimeProtocolMode,
    pub ack_filler: bool,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self::headless()
    }
}

impl VoiceConfig {
    #[must_use]
    pub fn headless() -> Self {
        Self {
            enabled: false,
            realtime_model: DEFAULT_REALTIME_MODEL.to_owned(),
            voice: DEFAULT_VOICE_NAME.to_owned(),
            sample_rate_hz: REALTIME_SAMPLE_RATE_HZ,
            barge_in_interrupt: true,
            audio_consent: false,
            protocol: RealtimeProtocolMode::RealtimeV2,
            ack_filler: true,
        }
    }

    #[must_use]
    pub fn realtime(audio_consent: bool) -> Self {
        Self {
            enabled: true,
            audio_consent,
            ..Self::headless()
        }
    }

    #[must_use]
    pub fn frameless_bidi(audio_consent: bool) -> Self {
        Self {
            enabled: true,
            audio_consent,
            realtime_model: CHATGPT_REALTIME_MODEL.to_owned(),
            voice: CHATGPT_VOICE_NAME.to_owned(),
            protocol: RealtimeProtocolMode::FramelessBidi,
            ack_filler: true,
            ..Self::headless()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoiceAction {
    Delegate {
        handoff_id: String,
        mode: HandoffMode,
        prompt: String,
    },
    BargeInInterrupt {
        reason: InterruptReason,
        cancel_response: Value,
    },
    TranscriptDelta {
        role: String,
        delta: String,
    },
    TranscriptDone {
        role: String,
        text: String,
    },
    AudioDelta {
        base64_pcm: String,
        sample_rate_hz: u32,
        num_channels: u16,
    },
    Ignored,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VoiceStats {
    pub voice_enabled: bool,
    pub audio_chunks_sent: u64,
    pub frames_piped: u64,
    pub delegations_admitted: u64,
    pub barge_ins: u64,
    pub backpipe_messages: u64,
}

#[derive(Clone, Debug)]
struct VoiceState {
    config: VoiceConfig,
    stats: VoiceStats,
    next_delegation_seq: u64,
}

pub struct VoicePipe {
    state: Atom<VoiceState>,
}

impl VoicePipe {
    #[must_use]
    pub fn headless() -> Self {
        Self::new(VoiceConfig::headless())
    }

    #[must_use]
    pub fn new(config: VoiceConfig) -> Self {
        let enabled = config.enabled;
        Self {
            state: Atom::new(VoiceState {
                config,
                stats: VoiceStats {
                    voice_enabled: enabled,
                    ..VoiceStats::default()
                },
                next_delegation_seq: 0,
            }),
        }
    }

    #[must_use]
    pub fn enabled(&self) -> bool {
        self.state.read(|state| state.config.enabled)
    }

    #[must_use]
    pub fn stats(&self) -> VoiceStats {
        self.state.read(|state| state.stats)
    }

    #[must_use]
    pub fn session_update(&self) -> Option<Value> {
        let cfg = self.state.read(|state| state.config.clone());
        if !cfg.enabled && !sim::mutated(sim::Mutation::CoupleVoiceToHeadless) {
            return None;
        }
        Some(json!({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "model": cfg.realtime_model,
                "voice": cfg.voice,
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "turn_detection": {
                    "type": "semantic_vad",
                    "eagerness": "high",
                    "interrupt_response": cfg.barge_in_interrupt,
                },
                "tools": [
                    {
                        "type": "function",
                        "name": "delegate_desktop",
                        "description": "Dispatch or live-steer the local 60fps desktop executor without blocking voice.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "handoff_id": {"type": "string"},
                                "prompt": {"type": "string"},
                            },
                            "required": ["prompt"],
                        },
                    },
                    {
                        "type": "function",
                        "name": "interrupt_desktop",
                        "description": "Immediately halt active desktop actions with zero replay.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "reason": {"type": "string"},
                            },
                        },
                    },
                ],
            },
        }))
    }

    #[must_use]
    pub fn session_update_frameless(&self, initial_items: &[Value]) -> Option<Value> {
        let cfg = self.state.read(|state| state.config.clone());
        if !cfg.enabled && !sim::mutated(sim::Mutation::CoupleVoiceToHeadless) {
            return None;
        }
        if sim::mutated(sim::Mutation::DropFramelessDelegation) {
            return Some(json!({
                "type": "session.update",
                "session": {
                    "type": "realtime",
                    "model": cfg.realtime_model,
                    "voice": cfg.voice,
                },
            }));
        }
        Some(json!({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "protocol": RealtimeProtocolMode::FramelessBidi.as_str(),
                "model": cfg.realtime_model,
                "voice": cfg.voice,
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "turn_detection": {
                    "type": "semantic_vad",
                    "eagerness": "high",
                    "interrupt_response": cfg.barge_in_interrupt,
                },
                "delegation": {
                    "type": "client",
                    "ack_filler": cfg.ack_filler,
                },
                "initial_items": initial_items,
            },
        }))
    }

    #[must_use]
    pub fn delegation_context_append_events(
        &self,
        delegation_id: &str,
        channel: HandoffChannel,
        text: &str,
    ) -> Vec<Value> {
        let chunks = chunk_utf8_bytes(text, CONTEXT_APPEND_MAX_BYTES);
        let events: Vec<Value> = chunks
            .into_iter()
            .map(|chunk| {
                if sim::mutated(sim::Mutation::WrongQuicksilverHeader) {
                    json!({
                        "type": "delegation.context.append",
                        "channel": channel.as_str(),
                        "text": chunk,
                    })
                } else {
                    json!({
                        "type": "delegation.context.append",
                        "delegation_item_id": delegation_id,
                        "delegation_id": delegation_id,
                        "channel": channel.as_str(),
                        "text": chunk,
                    })
                }
            })
            .collect();
        let count = events.len() as u64;
        self.state
            .update(|state| state.stats.backpipe_messages += count);
        events
    }

    #[must_use]
    pub fn chatgpt_call_request(&self, sdp_offer: &str, initial_items: &[Value]) -> Option<Value> {
        let update = self.session_update_frameless(initial_items)?;
        Some(json!({
            "sdp": sdp_offer,
            "session": update["session"],
        }))
    }

    #[must_use]
    pub fn session_context_append_events(
        &self,
        channel: HandoffChannel,
        text: &str,
    ) -> Vec<Value> {
        let chunks = chunk_utf8_bytes(text, CONTEXT_APPEND_MAX_BYTES);
        let events: Vec<Value> = chunks
            .into_iter()
            .map(|chunk| {
                json!({
                    "type": "session.context.append",
                    "channel": channel.as_str(),
                    "text": chunk,
                })
            })
            .collect();
        let count = events.len() as u64;
        self.state
            .update(|state| state.stats.backpipe_messages += count);
        events
    }

    pub fn encode_audio_append(&self, pcm16: &[u8]) -> Result<Option<Value>, String> {
        let cfg = self.state.read(|state| state.config.clone());
        if !cfg.enabled {
            if sim::mutated(sim::Mutation::CoupleVoiceToHeadless) {
                return Err(
                    "Headless mode must not require audio or emit PCM frames.".into(),
                );
            }
            return Ok(None);
        }
        if !cfg.audio_consent {
            return Err("Voice audio streaming requires explicit consent.".into());
        }
        if pcm16.is_empty() {
            return Ok(None);
        }
        self.state.update(|state| state.stats.audio_chunks_sent += 1);
        Ok(Some(json!({
            "type": "input_audio_buffer.append",
            "audio": STANDARD.encode(pcm16),
        })))
    }

    #[must_use]
    pub fn encode_frame_update(&self, jpeg_b64: &str, detail: ImageDetailMode) -> Value {
        self.state.update(|state| state.stats.frames_piped += 1);
        json!({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{
                    "type": "input_image",
                    "image_url": format!("data:image/jpeg;base64,{jpeg_b64}"),
                    "detail": detail.as_str(),
                }],
            },
        })
    }

    #[must_use]
    pub fn backpipe_events(
        &self,
        handoff_id: &str,
        channel: HandoffChannel,
        text: &str,
    ) -> Vec<Value> {
        let mut events = sideband_context_events(handoff_id, channel, text);
        let cfg = self.state.read(|state| state.config.clone());
        if cfg.enabled {
            match cfg.protocol {
                RealtimeProtocolMode::FramelessBidi => {
                    for chunk in chunk_utf8_bytes(text, CONTEXT_APPEND_MAX_BYTES) {
                        events.push(json!({
                            "type": "delegation.context.append",
                            "delegation_item_id": handoff_id,
                            "delegation_id": handoff_id,
                            "channel": channel.as_str(),
                            "text": chunk,
                        }));
                    }
                }
                RealtimeProtocolMode::RealtimeV2 => {
                    events.push(json!({
                        "type": "conversation.item.create",
                        "item": {
                            "type": "message",
                            "role": "user",
                            "content": [{
                                "type": "input_text",
                                "text": format!("[{}] {}", channel.as_str(), text),
                            }],
                        },
                    }));
                    if channel == HandoffChannel::Speakable {
                        events.push(json!({"type": "response.create"}));
                    }
                }
            }
        }
        let count = events.len() as u64;
        self.state
            .update(|state| state.stats.backpipe_messages += count);
        events
    }

    pub fn on_server_event(
        &self,
        event: &Value,
        gate: &ControlGate,
        steers: &SteerQueue,
        admission: &HandoffAdmission,
    ) -> VoiceAction {
        let kind = event["type"].as_str().unwrap_or_default();
        match kind {
            "input_audio_buffer.speech_started" => {
                let barge_in = self.state.read(|state| state.config.barge_in_interrupt);
                if barge_in && !sim::mutated(sim::Mutation::IgnoreVoiceBargeIn) {
                    gate.interrupt(InterruptReason::UserVoiceBargeIn);
                    steers.push(SteerEvent::Takeover(InterruptReason::UserVoiceBargeIn), gate);
                    self.state.update(|state| state.stats.barge_ins += 1);
                    return VoiceAction::BargeInInterrupt {
                        reason: InterruptReason::UserVoiceBargeIn,
                        cancel_response: json!({"type": "response.cancel"}),
                    };
                }
                VoiceAction::Ignored
            }
            "delegation.created" => {
                let prompt = event["prompt"]
                    .as_str()
                    .or_else(|| event["text"].as_str())
                    .or_else(|| event["delegation"]["prompt"].as_str())
                    .unwrap_or_default()
                    .trim();
                if prompt.is_empty() {
                    return VoiceAction::Ignored;
                }
                let seq = self.state.update(|state| {
                    state.next_delegation_seq += 1;
                    state.next_delegation_seq
                });
                let handoff_id = event["delegation_id"]
                    .as_str()
                    .or_else(|| event["id"].as_str())
                    .or_else(|| event["handoff_id"].as_str())
                    .or_else(|| event["delegation"]["id"].as_str())
                    .filter(|id| !id.trim().is_empty())
                    .map_or_else(|| format!("voice-delegation-{seq}"), str::to_owned);
                if let AdmitOutcome::Accepted {
                    handoff_id, mode, ..
                } = admission.admit(&handoff_id, gate)
                {
                    steers.push(SteerEvent::Text(prompt.to_owned()), gate);
                    self.state
                        .update(|state| state.stats.delegations_admitted += 1);
                    return VoiceAction::Delegate {
                        handoff_id,
                        mode,
                        prompt: prompt.to_owned(),
                    };
                }
                VoiceAction::Ignored
            }
            "response.function_call_arguments.done" => {
                let name = event["name"].as_str().unwrap_or_default();
                let args: Value = event["arguments"]
                    .as_str()
                    .and_then(|raw| serde_json::from_str(raw).ok())
                    .unwrap_or_else(|| event["arguments"].clone());
                if name == "interrupt_desktop" {
                    let reason = match args["reason"].as_str() {
                        Some("user_escape") => InterruptReason::UserEscape,
                        Some("user_pointer_move") => InterruptReason::UserPointerMove,
                        _ => InterruptReason::UserVoiceBargeIn,
                    };
                    if !sim::mutated(sim::Mutation::IgnoreVoiceBargeIn) {
                        gate.interrupt(reason);
                        steers.push(SteerEvent::Takeover(reason), gate);
                        self.state.update(|state| state.stats.barge_ins += 1);
                        return VoiceAction::BargeInInterrupt {
                            reason,
                            cancel_response: json!({"type": "response.cancel"}),
                        };
                    }
                    return VoiceAction::Ignored;
                }
                if name == "delegate_desktop"
                    && let Some(prompt) = args["prompt"].as_str().filter(|p| !p.trim().is_empty())
                {
                    let seq = self.state.update(|state| {
                        state.next_delegation_seq += 1;
                        state.next_delegation_seq
                    });
                    let handoff_id = args["handoff_id"]
                        .as_str()
                        .filter(|id| !id.trim().is_empty())
                        .map_or_else(|| format!("voice-handoff-{seq}"), str::to_owned);
                    if let AdmitOutcome::Accepted {
                        handoff_id, mode, ..
                    } = admission.admit(&handoff_id, gate)
                    {
                        steers.push(SteerEvent::Text(prompt.to_owned()), gate);
                        self.state
                            .update(|state| state.stats.delegations_admitted += 1);
                        return VoiceAction::Delegate {
                            handoff_id,
                            mode,
                            prompt: prompt.to_owned(),
                        };
                    }
                }
                VoiceAction::Ignored
            }
            "response.audio_transcript.delta" => VoiceAction::TranscriptDelta {
                role: "assistant".into(),
                delta: event["delta"].as_str().unwrap_or_default().to_owned(),
            },
            "response.audio_transcript.done" | "output_transcript.added" => {
                let text = event["transcript"]
                    .as_str()
                    .or_else(|| event["text"].as_str())
                    .unwrap_or_default()
                    .to_owned();
                VoiceAction::TranscriptDone {
                    role: "assistant".into(),
                    text,
                }
            }
            "conversation.item.input_audio_transcription.completed" | "input_transcript.added" => {
                let text = event["transcript"]
                    .as_str()
                    .or_else(|| event["text"].as_str())
                    .unwrap_or_default()
                    .to_owned();
                if let Some(prompt) = parse_realtime_delegation(&text) {
                    let seq = self.state.update(|state| {
                        state.next_delegation_seq += 1;
                        state.next_delegation_seq
                    });
                    let handoff_id = format!("voice-tx-{seq}");
                    if let AdmitOutcome::Accepted {
                        handoff_id, mode, ..
                    } = admission.admit(&handoff_id, gate)
                    {
                        steers.push(SteerEvent::Text(prompt.clone()), gate);
                        self.state
                            .update(|state| state.stats.delegations_admitted += 1);
                        return VoiceAction::Delegate {
                            handoff_id,
                            mode,
                            prompt,
                        };
                    }
                }
                VoiceAction::TranscriptDone {
                    role: "user".into(),
                    text,
                }
            }
            "response.audio.delta" | "output_audio.delta" => VoiceAction::AudioDelta {
                base64_pcm: event["delta"]
                    .as_str()
                    .or_else(|| event["audio"].as_str())
                    .unwrap_or_default()
                    .to_owned(),
                sample_rate_hz: self.state.read(|state| state.config.sample_rate_hz),
                num_channels: 1,
            },
            _ => VoiceAction::Ignored,
        }
    }
}

#[must_use]
pub fn parse_realtime_delegation(text: &str) -> Option<String> {
    let trimmed = text.trim();
    let body = trimmed
        .strip_prefix("<realtime_delegation>")?
        .strip_suffix("</realtime_delegation>")?
        .trim();
    (!body.is_empty()).then(|| body.to_owned())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WsPoolStats {
    pub connections_opened: u64,
    pub turns_reused: u64,
    pub frames_sent: u64,
    pub warmed: bool,
}

pub struct PersistentWsPool {
    state: Atom<WsPoolStats>,
}

impl Default for PersistentWsPool {
    fn default() -> Self {
        Self::new()
    }
}

impl PersistentWsPool {
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Atom::new(WsPoolStats::default()),
        }
    }

    pub fn prewarm(&self) {
        self.state.update(|state| {
            if !state.warmed {
                state.warmed = true;
                state.connections_opened += 1;
            }
        });
    }

    pub fn dispatch_turn(&self, with_frame: bool) {
        self.state.update(|state| {
            if !state.warmed || sim::mutated(sim::Mutation::ReopenWsPerStep) {
                state.warmed = true;
                state.connections_opened += 1;
            } else {
                state.turns_reused += 1;
            }
            if with_frame {
                state.frames_sent += 1;
            }
        });
    }

    #[must_use]
    pub fn stats(&self) -> WsPoolStats {
        self.state.read(|state| *state)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallState {
    Idle,
    OfferCreated,
    CallAccepted {
        call_id: String,
        answer_sdp: String,
        sideband_url: String,
    },
    SidebandConnected {
        call_id: String,
    },
    Reconnecting {
        call_id: String,
        attempt: u32,
        backoff_ms: u64,
    },
    Closed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CallHttpSpec {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

#[derive(Clone, Debug)]
struct RealtimeCallInner {
    codex_chatgpt: bool,
    config: VoiceConfig,
    state: CallState,
    reconnect_attempt: u32,
    pcm_queue: std::collections::VecDeque<Vec<i16>>,
}

pub struct RealtimeCallSession {
    inner: Atom<RealtimeCallInner>,
}

impl RealtimeCallSession {
    #[must_use]
    pub fn new(codex_chatgpt: bool, config: VoiceConfig) -> Self {
        Self {
            inner: Atom::new(RealtimeCallInner {
                codex_chatgpt,
                config,
                state: CallState::Idle,
                reconnect_attempt: 0,
                pcm_queue: std::collections::VecDeque::new(),
            }),
        }
    }

    #[must_use]
    pub fn state(&self) -> CallState {
        self.inner.read(|inner| inner.state.clone())
    }

    pub fn build_call_http_spec(
        &self,
        bearer: &str,
        account_id: Option<&str>,
        session_id: &str,
        sdp_offer: &str,
        initial_items: &[Value],
    ) -> Result<CallHttpSpec, String> {
        let (codex_chatgpt, config) = self
            .inner
            .read(|inner| (inner.codex_chatgpt, inner.config.clone()));
        if !config.enabled {
            return Err("Realtime WebRTC call disabled in headless mode.".into());
        }
        if bearer.trim().is_empty() {
            return Err("Realtime WebRTC call requires non-empty bearer token.".into());
        }
        if sdp_offer.trim().is_empty() {
            return Err("Realtime WebRTC call requires non-empty SDP offer.".into());
        }
        let voice_pipe = VoicePipe::new(config);
        let body = voice_pipe
            .chatgpt_call_request(sdp_offer, initial_items)
            .ok_or_else(|| "Failed to build realtime call request body.".to_owned())?;
        let url = if sim::mutated(sim::Mutation::BreakWebRtcCallFlow) {
            "https://invalid.local/broken".to_owned()
        } else if codex_chatgpt {
            CHATGPT_REALTIME_CALLS_URL.to_owned()
        } else {
            OPENAI_REALTIME_CALLS_URL.to_owned()
        };
        let mut headers = vec![
            ("Authorization".into(), format!("Bearer {}", bearer.trim())),
            ("Content-Type".into(), "application/json".into()),
        ];
        if codex_chatgpt {
            headers.push((
                "OpenAI-Alpha".into(),
                chatgpt_realtime_alpha_header().to_owned(),
            ));
            headers.push(("X-OpenAI-Session-Id".into(), session_id.to_owned()));
            headers.push((
                "X-OpenAI-Attestation".into(),
                ATTESTATION_UNAVAILABLE.to_owned(),
            ));
            if let Some(acct) = account_id.map(str::trim).filter(|s| !s.is_empty()) {
                headers.push(("ChatGPT-Account-Id".into(), acct.to_owned()));
            }
        }
        if !sim::mutated(sim::Mutation::BreakWebRtcCallFlow) {
            self.inner.update(|inner| {
                inner.state = CallState::OfferCreated;
                inner.reconnect_attempt = 0;
            });
        }
        Ok(CallHttpSpec { url, headers, body })
    }

    pub fn on_call_response(
        &self,
        status: u16,
        location: Option<&str>,
        answer_sdp: &str,
    ) -> Result<CallState, String> {
        if sim::mutated(sim::Mutation::BreakWebRtcCallFlow) {
            return Err("Broken WebRTC call response transition.".into());
        }
        self.inner.update(|inner| {
            if inner.state != CallState::OfferCreated {
                return Err("Cannot process call response before OfferCreated.".into());
            }
            if !(200..300).contains(&status) {
                return Err(format!("Realtime call rejected with HTTP status {status}."));
            }
            if answer_sdp.trim().is_empty() {
                return Err("Realtime call response missing answer SDP.".into());
            }
            let loc = location
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "Realtime call response missing Location header.".to_owned())?;
            let call_id = parse_call_id_from_location(loc)
                .ok_or_else(|| format!("Invalid call_id in Location header {loc:?}."))?;
            let sideband_url = if inner.codex_chatgpt {
                chatgpt_live_sideband_url(&call_id)
            } else {
                format!("{OPENAI_REALTIME_WS}&call_id={call_id}")
            };
            let next = CallState::CallAccepted {
                call_id,
                answer_sdp: answer_sdp.to_owned(),
                sideband_url,
            };
            inner.state = next.clone();
            Ok(next)
        })
    }

    pub fn mark_sideband_connected(&self) -> Result<CallState, String> {
        self.inner.update(|inner| {
            let call_id = match &inner.state {
                CallState::CallAccepted { call_id, .. }
                | CallState::Reconnecting { call_id, .. }
                | CallState::SidebandConnected { call_id } => call_id.clone(),
                _ => {
                    return Err("Cannot mark sideband connected before call is accepted.".into());
                }
            };
            inner.reconnect_attempt = 0;
            let next = CallState::SidebandConnected { call_id };
            inner.state = next.clone();
            Ok(next)
        })
    }

    #[must_use]
    pub fn on_sideband_disconnected(&self) -> u64 {
        self.inner.update(|inner| {
            let shift = inner.reconnect_attempt.min(20);
            let raw = SIDEBAND_RECONNECT_BASE_MS.saturating_mul(1u64 << shift);
            let backoff_ms = if sim::mutated(sim::Mutation::UnboundedSidebandBackoff) {
                raw
            } else {
                raw.min(SIDEBAND_RECONNECT_MAX_MS)
            };
            inner.reconnect_attempt = inner.reconnect_attempt.saturating_add(1);
            let call_id = match &inner.state {
                CallState::CallAccepted { call_id, .. }
                | CallState::SidebandConnected { call_id }
                | CallState::Reconnecting { call_id, .. } => call_id.clone(),
                _ => String::new(),
            };
            inner.state = CallState::Reconnecting {
                call_id,
                attempt: inner.reconnect_attempt,
                backoff_ms,
            };
            backoff_ms
        })
    }

    pub fn close(&self) {
        self.inner.update(|inner| {
            inner.state = CallState::Closed;
            inner.pcm_queue.clear();
        });
    }

    pub fn queue_pcm_frame(&self, samples: &[i16]) -> Result<usize, String> {
        self.inner.update(|inner| {
            if !inner.config.enabled {
                return Err("Headless mode rejects WebRTC PCM frames.".into());
            }
            if !inner.config.audio_consent {
                return Err("Audio consent required to queue WebRTC PCM frames.".into());
            }
            if samples.len() != WEBRTC_INPUT_FRAME_SAMPLES {
                return Err(format!(
                    "Expected {WEBRTC_INPUT_FRAME_SAMPLES}-sample 20ms PCM frame, got {}.",
                    samples.len()
                ));
            }
            if inner.pcm_queue.len() >= WEBRTC_MAX_QUEUED_FRAMES
                && !sim::mutated(sim::Mutation::UnboundedAudioFrameQueue)
            {
                inner.pcm_queue.pop_front();
            }
            inner.pcm_queue.push_back(samples.to_vec());
            Ok(inner.pcm_queue.len())
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RealtimeConversationVersion {
    V1,
    V2,
    V3,
}

impl RealtimeConversationVersion {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V1 => "v1",
            Self::V2 => "v2",
            Self::V3 => "v3",
        }
    }

    #[must_use]
    pub const fn alpha_header(self) -> &'static str {
        match self {
            Self::V1 => "quicksilver=v1",
            Self::V2 => "quicksilver=v2",
            Self::V3 => "quicksilver=v3",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoiceTransport {
    WebSocket,
    WebRtc,
}

impl VoiceTransport {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WebSocket => "websocket",
            Self::WebRtc => "webrtc",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoiceSessionMode {
    Conversational,
    Transcription,
}

impl VoiceSessionMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Conversational => "conversational",
            Self::Transcription => "transcription",
        }
    }
}

#[must_use]
pub fn build_realtime_session_headers(
    version: RealtimeConversationVersion,
    session_id: Option<&str>,
) -> Vec<(String, String)> {
    let mut headers = vec![("openai-alpha".into(), version.alpha_header().to_owned())];
    if let Some(sid) = session_id.map(str::trim).filter(|s| !s.is_empty()) {
        headers.push(("x-session-id".into(), sid.to_owned()));
    }
    headers
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdpExchange {
    pub call_id: Option<String>,
    pub sdp: String,
    pub mode: VoiceSessionMode,
    pub transport: VoiceTransport,
}

impl SdpExchange {
    #[must_use]
    pub fn thread_realtime_sdp_payload(&self, thread_id: &str) -> Value {
        let mut params = serde_json::Map::new();
        params.insert("threadId".into(), json!(thread_id));
        params.insert("sdp".into(), json!(self.sdp));
        params.insert("mode".into(), json!(self.mode.as_str()));
        params.insert("transport".into(), json!(self.transport.as_str()));
        if let Some(cid) = &self.call_id {
            params.insert("callId".into(), json!(cid));
            params.insert("existingCall".into(), json!(true));
        }
        json!({
            "method": "thread/realtime/sdp",
            "params": Value::Object(params),
        })
    }
}

#[must_use]
pub fn thread_realtime_append_speech_payload(
    thread_id: &str,
    pcm_b64: &str,
    sample_rate_hz: u32,
    num_channels: u16,
) -> Value {
    json!({
        "method": "thread/realtime/appendSpeech",
        "params": {
            "threadId": thread_id,
            "audio": pcm_b64,
            "sampleRateHz": sample_rate_hz,
            "numChannels": num_channels,
        },
    })
}

#[must_use]
pub fn audio_clear_payload() -> Value {
    json!({"type": "audio_clear"})
}

pub fn validate_pcm48k_stereo_frame(bytes: &[u8]) -> Result<usize, String> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err("Skydive audio requires 48 kHz stereo PCM.".into());
    }
    Ok(bytes.len() / 4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bem_channel_parser_handles_split_prefix_chunks() {
        let mut parser = BemChannelParser::new();
        assert!(parser.push_delta("[COM").is_empty());
        let first = parser.push_delta("MENTARY] clicking submit [FI");
        assert_eq!(
            first,
            vec![(BemPhase::Commentary, "clicking submit ".to_owned())]
        );
        let second = parser.push_delta("NAL] Done shipping!");
        assert_eq!(second, vec![(BemPhase::Final, "Done shipping!".to_owned())]);
        assert!(parser.finish().is_empty());
        assert_eq!(parser.current_phase(), Some(BemPhase::Final));
    }

    #[test]
    fn frameless_bidi_session_update_and_delegation_work() {
        let headless = VoicePipe::headless();
        assert!(headless.session_update_frameless(&[]).is_none());

        let voice = VoicePipe::new(VoiceConfig::realtime(true));
        let update = voice
            .session_update_frameless(&[json!({"role": "system", "text": "brief"})])
            .expect("realtime update");
        assert_eq!(update["session"]["delegation"]["type"], "client");
        assert_eq!(update["session"]["delegation"]["ack_filler"], true);

        let gate = ControlGate::new();
        let steers = SteerQueue::new();
        let admission = HandoffAdmission::new();
        let action = voice.on_server_event(
            &json!({"type": "delegation.created", "id": "del-42", "prompt": "click ship"}),
            &gate,
            &steers,
            &admission,
        );
        assert_eq!(
            action,
            VoiceAction::Delegate {
                handoff_id: "del-42".to_owned(),
                mode: HandoffMode::Start,
                prompt: "click ship".to_owned(),
            }
        );

        let big = "a".repeat(1200);
        let events = voice.delegation_context_append_events("del-42", HandoffChannel::Commentary, &big);
        assert_eq!(events.len(), 3);
        assert_eq!(events[0]["type"], "delegation.context.append");
        assert_eq!(events[0]["delegation_id"], "del-42");
        assert_eq!(events[0]["channel"], "commentary");
    }
}
