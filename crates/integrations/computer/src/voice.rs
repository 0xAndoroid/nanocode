use crate::{
    session::{
        AdmitOutcome, HandoffAdmission, HandoffChannel, HandoffMode, ImageDetailMode,
        sideband_context_events,
    },
    stream::{ControlGate, InterruptReason, SteerEvent, SteerQueue, sim},
};
use nanocode_sync::Atom;
use nanocode_sys::base64::STANDARD;
use serde_json::{Value, json};

pub const DEFAULT_REALTIME_MODEL: &str = "gpt-realtime-1.5";
pub const DEFAULT_VOICE_NAME: &str = "marin";
pub const REALTIME_SAMPLE_RATE_HZ: u32 = 24_000;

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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiceConfig {
    pub enabled: bool,
    pub realtime_model: String,
    pub voice: String,
    pub sample_rate_hz: u32,
    pub barge_in_interrupt: bool,
    pub audio_consent: bool,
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
        let enabled = self.enabled();
        if enabled {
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
            "response.audio_transcript.done" => VoiceAction::TranscriptDone {
                role: "assistant".into(),
                text: event["transcript"].as_str().unwrap_or_default().to_owned(),
            },
            "conversation.item.input_audio_transcription.completed" => {
                let text = event["transcript"].as_str().unwrap_or_default().to_owned();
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
            "response.audio.delta" => VoiceAction::AudioDelta {
                base64_pcm: event["delta"].as_str().unwrap_or_default().to_owned(),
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
