use std::{ops::Range, process::ExitCode, sync::Arc};

use nanocode_computer::{
    App, Leases,
    session::{
        AdmitOutcome, AstraProfile, AstraWireSession, CONTEXT_APPEND_MAX_BYTES, ClipboardGuard,
        HandoffAdmission, HandoffChannel, HandoffMode, ImageDetailMode, InkAction, LiveHud,
        LiveStep, SidebandCommand, StreamingStatementParser, WireTurnEvent, chunk_bem_context,
        is_supported_annotation_kind, parse_ink_commands, sideband_context_events, synth_pcm_wav,
    },
    stream::{
        AudioWireOutcome, BATCH_STEPS_MAX, BatchStep, CaptureSource, ControlGate,
        DEFAULT_CLICK_QUIET_MS, DEFAULT_KEY_DELAY_US, DEFAULT_KEYBOARD_QUIET_MS,
        DEFAULT_POINTER_QUIET_MS, DesktopMode, DispatchState, FastLoop, FocusTarget, Frame,
        FrameAccept, FrameFlow, Freshness, HOLD_DURATION_MAX_MS, InputQuietGuard, InterruptReason,
        MAX_KEY_DELAY_US, ObservationMode, ObservationStep, SteerEvent, SteerQueue, StepExecutor,
        TargetCache, WAIT_BUDGET_MAX_MS, WindowStream, check_deadline, evaluate_freshness,
        hash_bytes, repl_should_abort, run_batch, settle_budget_for_action, sim as stream_sim,
        step_line, validate_hold_duration_ms, validate_wait_budget_ms, validated_key_delay_us,
    },
    ax_diff::{AxDiffEngine, AxNode},
    transceiver::{
        BootstrapSession, CONTEXT_MAX_BYTES, ClientEvent, CloseReason, DATA_CHANNEL_ID,
        DATA_CHANNEL_LABEL, DATA_CHANNEL_NEGOTIATED, DEFAULT_SIGNALING_URL, DEFAULT_SKYDIVE_MODEL,
        EVENT_MAX_BYTES, INPUT_TEXT_MAX_BYTES, ReasoningEffort, ServerEvent, SessionEffect,
        SessionLifecycle, TelemetryEvent, TransceiverSession, WebRtcReservation, audio_clear_json,
        build_offer_headers, command_to_ink_actions, decode_answer_payload, decode_server_event,
        encode_client_event, encode_offer_payload, is_valid_history_item_id,
        parse_cache_expires_at, parse_command_line, resolve_signaling_url,
    },
    usage::{
        PlanType, RateLimitReachedType, ReadinessBlocker, ReadinessInput, UsageHudState,
        UsageMilestone, UsageMonitor, UsageSnapshot, evaluate_readiness,
    },
    voice::{
        BemChannelParser, BemPhase, CHATGPT_REALTIME_CALLS_URL, CHATGPT_REALTIME_MODEL, CallState,
        PersistentWsPool, RealtimeCallSession, RealtimeConversationVersion,
        SIDEBAND_RECONNECT_MAX_MS, SdpExchange, VoiceAction, VoiceConfig, VoicePipe,
        VoiceSessionMode, VoiceTransport, WEBRTC_INPUT_FRAME_SAMPLES, WEBRTC_MAX_QUEUED_FRAMES,
        audio_clear_payload, build_realtime_session_headers, chatgpt_live_sideband_url,
        chatgpt_realtime_alpha_header, parse_call_id_from_location,
        thread_realtime_append_speech_payload, validate_pcm48k_stereo_frame,
    },
};

use crate::rng::{FNV_OFFSET, Rng, fnv};

pub use stream_sim::Mutation as ComputerFastMutation;

const ROUNDS_MIN: u64 = 16;
const ROUNDS_MAX: u64 = 40;
const FRAME_INTERVAL_MS: u64 = 16;
const SETTLE_BUDGET_MS: u64 = 400;
const BASELINE_WAIT_MS: u64 = 210;
const SENSITIVE_IDS: [&str; 4] = [
    "com.apple.Terminal",
    "com.1password.1password",
    "com.apple.keychainaccess",
    "gnome-terminal",
];
const SAFE_APPS: [(&str, &str); 3] = [
    ("Notes", "com.apple.Notes"),
    ("Calculator", "com.apple.calculator"),
    ("Fixture", "com.tempo.fixture"),
];
const INTERRUPT_REASONS: [InterruptReason; 4] = [
    InterruptReason::UserPointerMove,
    InterruptReason::UserEscape,
    InterruptReason::CallerCancelled,
    InterruptReason::FocusLost,
];

pub fn names() -> String {
    ComputerFastMutation::ALL
        .iter()
        .map(|mutation| mutation.name())
        .collect::<Vec<_>>()
        .join("|")
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ComputerFastStats {
    pub seeds: u64,
    pub rounds: u64,
    pub frames_pushed: u64,
    pub stale_rejected: u64,
    pub reordered_rejected: u64,
    pub fresh_changes: u64,
    pub stale_timeouts: u64,
    pub batches: u64,
    pub uncertain_halts: u64,
    pub interrupts_honored: u64,
    pub focus_refusals: u64,
    pub policy_refusals: u64,
    pub confirm_refusals: u64,
    pub cache_evictions: u64,
    pub window_resizes: u64,
    pub frames_superseded: u64,
    pub steers_delivered: u64,
    pub fast_latency_sum_ms: u64,
    pub baseline_latency_sum_ms: u64,
    pub sideband_handoffs: u64,
    pub sideband_duplicates_blocked: u64,
    pub sideband_retired_blocked: u64,
}

impl ComputerFastStats {
    pub const fn add(&mut self, other: &Self) {
        self.seeds += other.seeds;
        self.rounds += other.rounds;
        self.frames_pushed += other.frames_pushed;
        self.stale_rejected += other.stale_rejected;
        self.reordered_rejected += other.reordered_rejected;
        self.fresh_changes += other.fresh_changes;
        self.stale_timeouts += other.stale_timeouts;
        self.batches += other.batches;
        self.uncertain_halts += other.uncertain_halts;
        self.interrupts_honored += other.interrupts_honored;
        self.focus_refusals += other.focus_refusals;
        self.policy_refusals += other.policy_refusals;
        self.confirm_refusals += other.confirm_refusals;
        self.cache_evictions += other.cache_evictions;
        self.window_resizes += other.window_resizes;
        self.frames_superseded += other.frames_superseded;
        self.steers_delivered += other.steers_delivered;
        self.fast_latency_sum_ms += other.fast_latency_sum_ms;
        self.baseline_latency_sum_ms += other.baseline_latency_sum_ms;
        self.sideband_handoffs += other.sideband_handoffs;
        self.sideband_duplicates_blocked += other.sideband_duplicates_blocked;
        self.sideband_retired_blocked += other.sideband_retired_blocked;
    }
}

struct SimExecutor<'a> {
    rng: &'a mut Rng,
    gate: &'a ControlGate,
    dispatches: Vec<u32>,
    uncertain_step: Option<usize>,
    interrupt_after: Option<(usize, InterruptReason)>,
}

impl StepExecutor for SimExecutor<'_> {
    fn execute(&mut self, index: usize, _step: &BatchStep) -> DispatchState {
        if index >= self.dispatches.len() {
            self.dispatches.resize(index + 1, 0);
        }
        self.dispatches[index] += 1;
        if self.uncertain_step == Some(index) {
            if self.dispatches[index] == 1 {
                return DispatchState::Uncertain("transport dropped mid-step".into());
            }
            return DispatchState::Confirmed("replayed".into());
        }
        if let Some((at, reason)) = self.interrupt_after
            && at == index
        {
            self.gate.interrupt(reason);
        }
        let _ = self.rng.draw();
        DispatchState::Confirmed(format!("step {index} ok"))
    }
}

fn make_frame(window_id: u32, seq: u64, captured_at_ms: u64, tag: &str) -> Frame {
    let bytes: Vec<u8> = format!("frame:{window_id}:{tag}").into_bytes();
    let content_hash = hash_bytes(&bytes);
    Frame {
        seq,
        window_id,
        captured_at_ms,
        content_hash,
        width: 1280,
        height: 800,
        jpeg: Arc::from(bytes),
        source: CaptureSource::Simulated,
    }
}

fn check_bounds() -> Result<(), String> {
    if validate_hold_duration_ms(HOLD_DURATION_MAX_MS).is_err() {
        return Err("max hold duration was rejected".into());
    }
    if validate_hold_duration_ms(HOLD_DURATION_MAX_MS + 1).is_ok() {
        return Err("over-limit hold duration was accepted".into());
    }
    if validate_wait_budget_ms(WAIT_BUDGET_MAX_MS).is_err() {
        return Err("max wait budget was rejected".into());
    }
    if validate_wait_budget_ms(WAIT_BUDGET_MAX_MS + 1).is_ok() {
        return Err("over-limit wait budget was accepted".into());
    }
    Ok(())
}

fn run_frame_phase(
    rng: &mut Rng,
    stream: &WindowStream,
    gate: &ControlGate,
    fast_loop: &mut FastLoop,
    now_ms: &mut u64,
    next_seq: &mut u64,
    stats: &mut ComputerFastStats,
    digest: &mut u64,
) -> Result<(), String> {
    let window_id = stream.window_id();
    let baseline_tag = format!("before-{next_seq}");
    *next_seq += 1;
    let initial = make_frame(window_id, *next_seq, *now_ms, &baseline_tag);
    if stream.push(initial.clone()) != FrameAccept::Accepted {
        return Err("fresh initial frame was rejected".into());
    }
    stats.frames_pushed += 1;

    let stale = make_frame(window_id, *next_seq, *now_ms + 1, "dup-seq");
    match stream.push(stale) {
        FrameAccept::Stale => stats.stale_rejected += 1,
        other => {
            return Err(format!(
                "stale frame with duplicate seq {} was not rejected: {other:?}",
                *next_seq
            ));
        }
    }

    if *now_ms >= 5 {
        let reordered = make_frame(window_id, *next_seq + 1, *now_ms - 5, "older-ts");
        match stream.push(reordered) {
            FrameAccept::Reordered => stats.reordered_rejected += 1,
            other => {
                return Err(format!(
                    "reordered frame with earlier timestamp was not rejected: {other:?}"
                ));
            }
        }
    }
    let latest_before = stream.latest().ok_or("stream lost latest frame")?;
    if latest_before.seq != initial.seq || latest_before.captured_at_ms != initial.captured_at_ms {
        return Err("stale or reordered push corrupted latest frame".into());
    }

    *now_ms += FRAME_INTERVAL_MS;
    let dispatched_at = *now_ms;
    let fence = fast_loop.begin_fence(stream, dispatched_at);
    let stall = rng.below(10) == 0;
    let interrupt_mid_wait = !stall && rng.below(9) == 0;
    let ui_lag_ms = if interrupt_mid_wait {
        rng.range(64, 320)
    } else {
        rng.range(10, 320)
    };
    let drop_first_changed = !stall && rng.below(4) == 0;
    let ax_only = !stall && !interrupt_mid_wait && rng.below(5) == 0;

    let pre_action_late = make_frame(
        window_id,
        *next_seq + 1,
        dispatched_at.saturating_sub(1),
        "pre-action-late",
    );
    if pre_action_late.captured_at_ms >= latest_before.captured_at_ms {
        *next_seq += 1;
        let _ = stream.push(pre_action_late);
        stats.frames_pushed += 1;
    }

    let early_step = evaluate_freshness(
        &fence,
        stream.latest().as_ref(),
        stream.ax_epoch(),
        dispatched_at + 4,
        SETTLE_BUDGET_MS,
        gate.interrupted(),
    );
    if let ObservationStep::Ready(
        Freshness::Changed { frame, .. } | Freshness::Unchanged { frame, .. },
    ) = &early_step
        && (frame.captured_at_ms < dispatched_at || frame.seq <= fence.baseline_seq)
    {
        return Err(format!(
            "pre-action frame seq={} at={} accepted as fresh after dispatch at={dispatched_at}",
            frame.seq, frame.captured_at_ms
        ));
    }
    if !matches!(early_step, ObservationStep::Pending) {
        return Err(format!(
            "premature observation before UI rendered: {early_step:?}"
        ));
    }

    let mut settled = None;
    let mut t = dispatched_at;
    let mut dropped_once = false;
    while t <= dispatched_at + SETTLE_BUDGET_MS + FRAME_INTERVAL_MS {
        t += FRAME_INTERVAL_MS;
        if interrupt_mid_wait && t >= dispatched_at + 2 * FRAME_INTERVAL_MS {
            let reason = INTERRUPT_REASONS[rng.pick(INTERRUPT_REASONS.len())];
            gate.interrupt(reason);
        }
        if !stall {
            let changed_now = t >= dispatched_at + ui_lag_ms;
            if changed_now && drop_first_changed && !dropped_once {
                dropped_once = true;
                stream.note_drop();
            } else {
                *next_seq += 1;
                let tag = if changed_now && !ax_only {
                    format!("after-{dispatched_at}")
                } else {
                    baseline_tag.clone()
                };
                if changed_now && ax_only {
                    let _ = stream.note_ax_change(t);
                }
                let frame = make_frame(window_id, *next_seq, t, &tag);
                if stream.push(frame) != FrameAccept::Accepted {
                    return Err("monotonic post-action frame was rejected".into());
                }
                stats.frames_pushed += 1;
            }
        }
        match evaluate_freshness(
            &fence,
            stream.latest().as_ref(),
            stream.ax_epoch(),
            t,
            SETTLE_BUDGET_MS,
            gate.interrupted(),
        ) {
            ObservationStep::Pending => {}
            ObservationStep::Ready(freshness) => {
                settled = Some((t, freshness));
                break;
            }
        }
    }
    *now_ms = t;
    let (done_at, freshness) = settled.ok_or("observation never settled within budget")?;
    let semantic = rng.below(3) == 0;
    fast_loop.record_observation(semantic, &freshness);
    if interrupt_mid_wait {
        match freshness {
            Freshness::Interrupted(_) => {
                stats.interrupts_honored += 1;
                gate.clear_interrupt();
            }
            other => {
                return Err(format!("interrupt during wait was ignored, got {other:?}"));
            }
        }
    } else if stall {
        match freshness {
            Freshness::StaleTimeout { .. } => stats.stale_timeouts += 1,
            other => {
                return Err(format!(
                    "capture stall must return StaleTimeout, got {other:?}"
                ));
            }
        }
    } else {
        match &freshness {
            Freshness::Changed {
                frame, latency_ms, ..
            } => {
                if frame.captured_at_ms < dispatched_at || frame.seq <= fence.baseline_seq {
                    return Err("changed frame violated post-action fence".into());
                }
                if frame.captured_at_ms < dispatched_at + ui_lag_ms {
                    return Err("changed frame arrived before simulated UI change".into());
                }
                stats.fresh_changes += 1;
                stats.fast_latency_sum_ms += *latency_ms;
                let baseline_ms = if ui_lag_ms <= BASELINE_WAIT_MS {
                    BASELINE_WAIT_MS
                } else {
                    BASELINE_WAIT_MS + SETTLE_BUDGET_MS
                };
                stats.baseline_latency_sum_ms += baseline_ms;
            }
            other => {
                return Err(format!(
                    "expected Freshness::Changed after UI lag {ui_lag_ms}ms, got {other:?}"
                ));
            }
        }
    }
    *digest = fnv(*digest, &done_at.to_le_bytes());
    *digest = fnv(*digest, &stats.fresh_changes.to_le_bytes());
    Ok(())
}

fn run_batch_phase(
    rng: &mut Rng,
    gate: &ControlGate,
    fast_loop: &mut FastLoop,
    stats: &mut ComputerFastStats,
    digest: &mut u64,
) -> Result<(), String> {
    stats.batches += 1;
    gate.clear_interrupt();
    if gate.check_audio_consent().is_ok() {
        return Err("audio recording was allowed without explicit consent".into());
    }
    let expected = FocusTarget {
        pid: 42,
        window_id: 7,
    };
    let wrong_focus = FocusTarget {
        pid: 99,
        window_id: 13,
    };
    let fault = rng.below(5);
    let step_count = rng.range(3, 7) as usize;
    let (app_name, app_id) = SAFE_APPS[rng.pick(SAFE_APPS.len())];
    let mut steps: Vec<BatchStep> = (0..step_count)
        .map(|i| BatchStep {
            tool: if i % 2 == 0 {
                "click".into()
            } else {
                "type_text".into()
            },
            app_name: app_name.into(),
            app_id: app_id.into(),
            target: expected,
            requires_focus: i % 2 == 1,
            destructive: false,
            confirmed: true,
        })
        .collect();

    let mut uncertain_step = None;
    let mut interrupt_after = None;
    gate.set_focus(Some(expected));

    match fault {
        0 => {
            gate.set_focus(Some(wrong_focus));
            steps[1].requires_focus = true;
        }
        1 => {
            let sensitive = SENSITIVE_IDS[rng.pick(SENSITIVE_IDS.len())];
            steps[0].app_name = "Sensitive".into();
            steps[0].app_id = sensitive.into();
        }
        2 => {
            steps[1].destructive = true;
            steps[1].confirmed = false;
        }
        3 => {
            uncertain_step = Some(1);
        }
        _ => {
            let reason = INTERRUPT_REASONS[rng.pick(INTERRUPT_REASONS.len())];
            interrupt_after = Some((0, reason));
        }
    }

    let mut executor = SimExecutor {
        rng,
        gate,
        dispatches: vec![0; step_count],
        uncertain_step,
        interrupt_after,
    };
    let outcome = run_batch(&steps, gate, &mut executor)?;
    for (idx, &count) in executor.dispatches.iter().enumerate() {
        if count > 1 {
            return Err(format!(
                "step {idx} was dispatched {count} times (replayed uncertain action)"
            ));
        }
    }
    match fault {
        0 => {
            if outcome.refused_at != Some(1) || executor.dispatches[1] != 0 {
                return Err(format!(
                    "mismatched focus was not refused before dispatch: {outcome:?}"
                ));
            }
            stats.focus_refusals += 1;
        }
        1 => {
            if outcome.refused_at != Some(0) || executor.dispatches[0] != 0 {
                return Err(format!("sensitive app action was not refused: {outcome:?}"));
            }
            stats.policy_refusals += 1;
        }
        2 => {
            if outcome.refused_at != Some(1) || executor.dispatches[1] != 0 {
                return Err(format!(
                    "unconfirmed destructive action was not refused: {outcome:?}"
                ));
            }
            stats.confirm_refusals += 1;
        }
        3 => {
            if outcome.uncertain_at != Some(1)
                || outcome.completed != 1
                || outcome.skipped != step_count - 2
            {
                return Err(format!(
                    "uncertain dispatch did not halt batch cleanly: {outcome:?}"
                ));
            }
            fast_loop.record_uncertain();
            stats.uncertain_halts += 1;
        }
        _ => {
            if outcome.interrupted.is_none()
                || outcome.completed != 1
                || executor.dispatches[1] != 0
            {
                return Err(format!(
                    "user interrupt did not stop batch before next step: {outcome:?}"
                ));
            }
            stats.interrupts_honored += 1;
            gate.clear_interrupt();
        }
    }
    let oversize = vec![steps[0].clone(); BATCH_STEPS_MAX + 1];
    if run_batch(&oversize, gate, &mut executor).is_ok() {
        return Err("oversized batch above BATCH_STEPS_MAX was accepted".into());
    }
    *digest = fnv(*digest, &(outcome.completed as u64).to_le_bytes());
    *digest = fnv(*digest, &(outcome.skipped as u64).to_le_bytes());
    Ok(())
}

fn run_turbo_phase(
    rng: &mut Rng,
    gate: &ControlGate,
    now_ms: u64,
    stats: &mut ComputerFastStats,
    digest: &mut u64,
) -> Result<(), String> {
    let mut cache = TargetCache::new();
    let pid = 1000 + rng.range(1, 500) as i64;
    let mut loads = 0u64;
    let first = cache.resolve_app(
        pid,
        |_| true,
        |id| {
            loads += 1;
            Ok(App {
                pid: id,
                name: "Fixture".into(),
                id: "com.tempo.fixture".into(),
                ..App::default()
            })
        },
    )?;
    if first.pid != pid || loads != 1 {
        return Err("initial cache miss did not load app once".into());
    }
    let second = cache.resolve_app(pid, |_| true, |_| {
        loads += 1;
        Err("should have hit cache".into())
    })?;
    if second.pid != pid || loads != 1 {
        return Err("live pid did not hit TargetCache".into());
    }
    let w1 = 400.0 + rng.range(0, 200) as f64;
    let h1 = 300.0 + rng.range(0, 150) as f64;
    let init_win = cache
        .resolve_window(pid, Some((7, (10.0, 20.0, w1, h1))), 1)
        .ok_or("initial window missing")?;
    if !init_win.window_changed || init_win.resized {
        return Err("initial window update flags wrong".into());
    }
    let w2 = w1 + 120.0;
    let h2 = h1 + 80.0;
    let resized = cache
        .resolve_window(pid, Some((7, (10.0, 20.0, w2, h2))), 2)
        .ok_or("resized window missing")?;
    if !resized.resized
        || resized.window.width_px != w2 as usize
        || resized.window.height_px != h2 as usize
    {
        return Err(format!(
            "window resize was not detected or kept stale dimensions: {resized:?}"
        ));
    }
    stats.window_resizes += 1;
    let closed = cache.resolve_window(pid, None, 3);
    if closed.is_some() {
        return Err("closed window was not evicted".into());
    }
    if cache
        .resolve_app(pid, |_| false, |_| Err("dead pid".into()))
        .is_ok()
    {
        return Err("dead pid was served from stale TargetCache".into());
    }
    stats.cache_evictions += cache.stats().dead_pid_evictions;

    let flow = FrameFlow::new();
    let burst = rng.range(3, 8);
    for step in 1..=burst {
        flow.offer(make_frame(7, step, now_ms + step * 16, &format!("burst-{step}")));
    }
    let flow_stats = flow.stats();
    if flow_stats.pending > 1 || flow_stats.dropped_superseded != burst - 1 {
        return Err(format!(
            "FrameFlow violated bounded latest-frame invariant: {flow_stats:?}"
        ));
    }
    let latest = flow.take_latest().ok_or("FrameFlow lost latest frame")?;
    if latest.seq != burst || flow.take_latest().is_some() {
        return Err("FrameFlow did not deliver solely the latest frame".into());
    }
    stats.frames_superseded += flow_stats.dropped_superseded;

    let steers = SteerQueue::new();
    let wav = synth_pcm_wav(60, 440);
    if !matches!(
        SteerQueue::resolve_audio(&wav, Some("click green"), false, true, gate),
        AudioWireOutcome::Refused(_)
    ) {
        return Err("unconsented audio steering was not refused".into());
    }
    if !matches!(
        SteerQueue::resolve_audio(&wav, Some("click green"), true, true, gate),
        AudioWireOutcome::NativeInputAudio(url) if url.starts_with("data:audio/wav;base64,")
    ) {
        return Err("consented native audio did not encode WAV data URL".into());
    }
    if !matches!(
        SteerQueue::resolve_audio(&wav, Some("click green"), true, false, gate),
        AudioWireOutcome::TranscriptFallback { text, .. } if text == "click green"
    ) {
        return Err("audio fallback did not emit transcript when endpoint omits input_audio".into());
    }
    steers.push(SteerEvent::Text("switch to blue".into()), gate);
    steers.push(SteerEvent::Takeover(InterruptReason::UserPointerMove), gate);
    let drained = steers.drain();
    if drained.len() != 2 || gate.interrupted() != Some(InterruptReason::UserPointerMove) {
        return Err(format!(
            "SteerQueue dropped events or failed takeover interrupt: len={} int={:?}",
            drained.len(),
            gate.interrupted()
        ));
    }
    gate.clear_interrupt();
    stats.steers_delivered += drained.len() as u64;

    let profile = AstraProfile::turbo();
    if profile.detail_for_step(false, 0) != ImageDetailMode::Low
        || profile.detail_for_step(false, 2) != ImageDetailMode::Original
    {
        return Err("AstraProfile detail escalation invariant failed".into());
    }
    *digest = fnv(*digest, &stats.cache_evictions.to_le_bytes());
    *digest = fnv(*digest, &stats.frames_superseded.to_le_bytes());
    *digest = fnv(*digest, &stats.steers_delivered.to_le_bytes());
    Ok(())
}


fn run_sideband_phase(
    rng: &mut Rng,
    stats: &mut ComputerFastStats,
    digest: &mut u64,
) -> Result<(), String> {
    let gate = ControlGate::new();
    let admission = HandoffAdmission::new();
    let id1 = format!("hf-{}-1", rng.below(10_000));
    let id2 = format!("hf-{}-2", rng.below(10_000));
    let id3 = format!("hf-{}-3", rng.below(10_000));

    let parsed = SidebandCommand::parse_json_line(&format!(
        "{{\"type\":\"handoff\",\"handoff_id\":\"{id1}\",\"prompt\":\"click blue\"}}"
    ))?;
    if !matches!(parsed, SidebandCommand::Handoff { .. }) {
        return Err("sideband parser failed to decode handoff".into());
    }

    match admission.admit(&id1, &gate) {
        AdmitOutcome::Accepted { mode: HandoffMode::Start, .. } => {
            stats.sideband_handoffs += 1;
        }
        other => return Err(format!("expected initial Start handoff, got {other:?}")),
    }

    match admission.admit(&id1, &gate) {
        AdmitOutcome::DuplicateIgnored(_) => {
            stats.sideband_duplicates_blocked += 1;
        }
        other => return Err(format!("duplicate handoff_id replayed: {other:?}")),
    }

    match admission.admit(&id2, &gate) {
        AdmitOutcome::Accepted { mode: HandoffMode::Steer, .. } => {
            stats.sideband_handoffs += 1;
        }
        other => return Err(format!("expected active handoff to upgrade to Steer, got {other:?}")),
    }

    let long_utf8 = format!(
        "[COMMENTARY] {}",
        "Δpixel-update-✓ ".repeat(60)
    );
    let chunks = chunk_bem_context(&long_utf8, CONTEXT_APPEND_MAX_BYTES);
    if chunks.len() < 2 || chunks.iter().any(|c| c.len() > CONTEXT_APPEND_MAX_BYTES) {
        return Err("BEM context chunking exceeded CONTEXT_APPEND_MAX_BYTES".into());
    }
    if chunks.concat() != long_utf8 {
        return Err("BEM context chunking corrupted UTF-8 text".into());
    }
    let events = sideband_context_events(&id2, HandoffChannel::Commentary, &long_utf8);
    if events.len() != chunks.len() {
        return Err("sideband_context_events count mismatch".into());
    }

    admission.retire("focus_misalignment");
    match admission.admit(&id3, &gate) {
        AdmitOutcome::Retired(_) => {
            stats.sideband_retired_blocked += 1;
        }
        other => return Err(format!("retired sideband session admitted handoff: {other:?}")),
    }

    let st = admission.stats();
    *digest = fnv(*digest, &st.accepted.to_le_bytes());
    *digest = fnv(*digest, &st.duplicates_blocked.to_le_bytes());
    *digest = fnv(*digest, &st.retired_blocked.to_le_bytes());
    Ok(())
}

fn run(seed: u64, stats: &mut ComputerFastStats) -> Result<u64, String> {
    check_bounds()?;
    let mut rng = Rng::derive(seed, "computer_fast");
    let stream = WindowStream::new(7);
    let gate = ControlGate::new();
    let mode = match rng.below(4) {
        0 => ObservationMode::ScreenshotOnly,
        1 => ObservationMode::Auto,
        2 => ObservationMode::AxDiff,
        _ => ObservationMode::AxFull,
    };
    let mut fast_loop = FastLoop::new(mode);
    let mut now_ms = 100_u64;
    let mut next_seq = 0_u64;
    let mut digest = FNV_OFFSET;
    let rounds = rng.range(ROUNDS_MIN, ROUNDS_MAX);
    run_turbo_phase(&mut rng, &gate, now_ms, stats, &mut digest)?;
    run_hand_integration_phase(&mut rng, now_ms, &mut digest)?;
    run_voice_and_ws_phase(&mut rng, &mut digest)?;
    run_astra_wire_phase(&mut rng, &mut digest)?;
    run_sky_ax_and_settle_phase(&mut rng, &mut digest)?;
    run_frameless_voice_and_bem_phase(&mut rng, &mut digest)?;
    run_repl_interrupt_phase(&mut rng, &mut digest)?;
    run_ink_dsl_and_fuzz_phase(&mut rng, &mut digest)?;
    run_quiet_guard_phase(&mut rng, &mut digest)?;
    run_webrtc_call_lifecycle_phase(&mut rng, &mut digest)?;
    run_transceiver_protocol_phase(&mut rng, &mut digest)?;
    run_usage_and_readiness_phase(&mut rng, &mut digest)?;
    run_sideband_phase(&mut rng, stats, &mut digest)?;
    for _ in 0..rounds {
        stats.rounds += 1;
        fast_loop.open_persistent();
        run_frame_phase(
            &mut rng,
            &stream,
            &gate,
            &mut fast_loop,
            &mut now_ms,
            &mut next_seq,
            stats,
            &mut digest,
        )?;
        run_batch_phase(&mut rng, &gate, &mut fast_loop, stats, &mut digest)?;
    }
    let metrics = fast_loop.metrics();
    if mode == ObservationMode::ScreenshotOnly && metrics.ax_reads != 0 {
        return Err("ScreenshotOnly mode performed unexpected AX reads".into());
    }
    if rounds > 1 && metrics.connection_reuses != rounds - 1 {
        return Err("persistent loop did not reuse its session across rounds".into());
    }
    let summary = fast_loop.latency_summary();
    digest = fnv(digest, &summary.p50_ms.to_le_bytes());
    digest = fnv(digest, &summary.p95_ms.to_le_bytes());
    Ok(digest)
}

pub fn judge(
    seed: u64,
    mutation: ComputerFastMutation,
    twice: bool,
    verbose: bool,
    totals: &mut ComputerFastStats,
) -> Option<String> {
    let once = |stats: &mut ComputerFastStats| {
        stream_sim::mutate(mutation);
        let result = run(seed, stats);
        stream_sim::mutate(ComputerFastMutation::None);
        result
    };
    let mut stats = ComputerFastStats {
        seeds: 1,
        ..ComputerFastStats::default()
    };
    let first = once(&mut stats);
    totals.add(&stats);
    if verbose {
        println!("seed {seed} {first:?} stats={stats:?}");
    }
    let digest = match first {
        Ok(digest) => digest,
        Err(wrong) => return Some(wrong),
    };
    if !twice {
        return None;
    }
    match once(&mut ComputerFastStats::default()) {
        Ok(again) if again == digest => None,
        Ok(again) => Some(format!(
            "nondeterminism: digest {digest:016x} then {again:016x}"
        )),
        Err(wrong) => Some(format!("nondeterminism: the second run failed: {wrong}")),
    }
}

pub fn replay(seed: u64, mutation: ComputerFastMutation) -> String {
    let mut command = format!("nanocode-sim --scenario computer_fast --seed {seed}");
    if mutation != ComputerFastMutation::None {
        command.push_str(" --mutation ");
        command.push_str(mutation.name());
    }
    command
}

pub fn report(
    seeds: &Range<u64>,
    passed: u64,
    failed: u64,
    twice: bool,
    mutation: ComputerFastMutation,
    totals: &ComputerFastStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=computer_fast mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    if mutation != ComputerFastMutation::None {
        if failed > 0 {
            println!("MUTATION {} caught by {failed} seeds", mutation.name());
            return ExitCode::SUCCESS;
        }
        println!(
            "MUTATION {} MISSED across {} seeds",
            mutation.name(),
            passed + failed
        );
        return ExitCode::FAILURE;
    }
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn run_hand_integration_phase(
    rng: &mut Rng,
    now_ms: u64,
    digest: &mut u64,
) -> Result<(), String> {
    if !DesktopMode::ObserveOnly.permits("observe")
        || !DesktopMode::ObserveOnly.permits("scroll")
        || !DesktopMode::ObserveOnly.permits("turn_ended")
    {
        return Err("ObserveOnly mode blocked a permitted read/scroll action".into());
    }
    for blocked in ["click", "drag", "press_key", "type_text", "paste", "launch_app", "run_steps"] {
        if DesktopMode::ObserveOnly.permits(blocked) {
            return Err(format!("ObserveOnly mode permitted write action {blocked}"));
        }
        if !DesktopMode::Interactive.permits(blocked) {
            return Err(format!("Interactive mode refused valid action {blocked}"));
        }
    }
    let expired = now_ms.saturating_sub(rng.range(0, 50));
    if check_deadline(now_ms, Some(expired)).is_ok() {
        return Err("expired deadline_ms was not rejected before dispatch".into());
    }
    let future = now_ms + 1 + rng.range(1, 500);
    check_deadline(now_ms, Some(future))?;
    let mut leases = Leases::new(std::time::Duration::from_secs(180));
    let t0 = std::time::Instant::now();
    if !leases.take("com.apple.Notes", "thread-a", "turn-1", t0) {
        return Err("first thread failed to take idle app lease".into());
    }
    if leases.take("com.apple.Notes", "thread-b", "turn-2", t0) {
        return Err("second thread stole active app lease before turn_ended".into());
    }
    leases.end("thread-a", "turn-1");
    if !leases.is_empty() || !leases.take("com.apple.Notes", "thread-b", "turn-2", t0) {
        return Err("app lease was not released by turn_ended".into());
    }
    let secret = format!("sk-secret-{}", rng.range(1000, 9999));
    let typed_line = step_line(
        "type_text",
        "Notes",
        &serde_json::json!({"text": secret}),
    );
    let pasted_line = step_line(
        "paste",
        "Notes",
        &serde_json::json!({"text": secret}),
    );
    if typed_line.contains(&secret) || pasted_line.contains(&secret) {
        return Err("HUD step_line leaked typed or pasted text".into());
    }
    let hud = LiveHud::new();
    hud.record_step(&LiveStep {
        session_id: "thread-b",
        pid: Some(42),
        window_id: Some(99),
        app_name: "Notes",
        bundle_id: "com.apple.Notes",
        step_summary: &typed_line,
        cursor: Some((120.0, 240.0)),
        updated_ms: now_ms,
    });
    hud.record_frame(7, 800, 600, Arc::from([1u8, 2, 3, 4]), now_ms + 16);
    let snap = hud.snapshot();
    if !snap.active || snap.frame_seq != 7 || snap.cursor_x != Some(120.0) {
        return Err(format!("LiveHud did not record live step/frame: {snap:?}"));
    }
    hud.record_interrupt(InterruptReason::UserEscape, now_ms + 20);
    let intr = hud.snapshot();
    if intr.interrupted != Some(InterruptReason::UserEscape) || intr.cursor_x.is_some() {
        return Err("LiveHud did not clear cursor on UserEscape interrupt".into());
    }
    hud.end_turn("thread-b", now_ms + 30);
    let ended = hud.snapshot();
    if ended.active || ended.cursor_x.is_some() {
        return Err("LiveHud did not return to idle on end_turn".into());
    }
    *digest = fnv(*digest, typed_line.as_bytes());
    *digest = fnv(*digest, &snap.frame_seq.to_le_bytes());
    Ok(())
}

fn run_voice_and_ws_phase(rng: &mut Rng, digest: &mut u64) -> Result<(), String> {
    let headless = VoicePipe::headless();
    if headless.enabled() || headless.session_update().is_some() {
        return Err("headless Skydive mode must stay decoupled from voice session.update".into());
    }
    if !matches!(headless.encode_audio_append(&[1, 2, 3, 4]), Ok(None)) {
        return Err("headless Skydive mode must not emit or require voice audio".into());
    }
    let ws = PersistentWsPool::new();
    ws.prewarm();
    let turns = 3 + rng.range(1, 6);
    for _ in 0..turns {
        ws.dispatch_turn(true);
    }
    let ws_stats = ws.stats();
    if ws_stats.connections_opened != 1 || ws_stats.turns_reused != turns {
        return Err(format!(
            "persistent WebSocket reopened per step instead of reusing connection: {ws_stats:?}"
        ));
    }

    let voice = VoicePipe::new(VoiceConfig::realtime(true));
    if !voice.enabled() || voice.session_update().is_none() {
        return Err("realtime voice mode did not produce session.update".into());
    }
    if !matches!(voice.encode_audio_append(&[0u8; 64]), Ok(Some(_))) {
        return Err("consented realtime voice mode did not encode PCM16 append".into());
    }
    let gate = ControlGate::new();
    let steers = SteerQueue::new();
    let admission = HandoffAdmission::new();
    let delegate_ev = serde_json::json!({
        "type": "response.function_call_arguments.done",
        "name": "delegate_desktop",
        "arguments": serde_json::json!({"handoff_id": format!("vh-{}", rng.range(1, 999)), "prompt": "click green tile"}).to_string(),
    });
    match voice.on_server_event(&delegate_ev, &gate, &steers, &admission) {
        VoiceAction::Delegate { mode, .. } if mode == HandoffMode::Start => {}
        other => return Err(format!("voice delegation failed to admit Start handoff: {other:?}")),
    }
    let barge_ev = serde_json::json!({"type": "input_audio_buffer.speech_started"});
    match voice.on_server_event(&barge_ev, &gate, &steers, &admission) {
        VoiceAction::BargeInInterrupt {
            reason: InterruptReason::UserVoiceBargeIn,
            ..
        } if gate.interrupted() == Some(InterruptReason::UserVoiceBargeIn) => {}
        other => {
            return Err(format!(
                "voice barge-in speech_started did not halt CUA immediately: {other:?}"
            ));
        }
    }
    let backpipe = voice.backpipe_events("vh-1", HandoffChannel::Speakable, "Clicked green tile.");
    if backpipe.len() < 3 {
        return Err("voice speakable backpipe did not emit delegation + conversation + response.create".into());
    }
    let frameless = VoicePipe::new(VoiceConfig::frameless_bidi(true));
    let Some(fu) = frameless.session_update_frameless(&[]) else {
        return Err("frameless_bidi session_update_frameless returned None".into());
    };
    if fu["session"]["delegation"]["type"] != "client" {
        return Err("frameless_bidi session update missing client delegation".into());
    }
    let gate2 = ControlGate::new();
    let steers2 = SteerQueue::new();
    let admission2 = HandoffAdmission::new();
    let del_ev = serde_json::json!({"type": "delegation.created", "id": "fd-1", "prompt": "ship it"});
    match frameless.on_server_event(&del_ev, &gate2, &steers2, &admission2) {
        VoiceAction::Delegate { handoff_id, .. } if handoff_id == "fd-1" => {}
        other => return Err(format!("frameless delegation.created failed: {other:?}")),
    }
    let chunks = frameless.delegation_context_append_events("fd-1", HandoffChannel::Commentary, &"x".repeat(1100));
    if chunks.len() != 3 || chunks[0]["type"] != "delegation.context.append" {
        return Err("frameless delegation_context_append_events did not chunk at 500 bytes".into());
    }
    let mut bem = BemChannelParser::new();
    if !bem.push_delta("[COM").is_empty() {
        return Err("BEM parser flushed partial prefix early".into());
    }
    let c1 = bem.push_delta("MENTARY] working [FI");
    let c2 = bem.push_delta("NAL] shipped");
    if c1 != vec![(BemPhase::Commentary, "working ".to_owned())]
        || c2 != vec![(BemPhase::Final, "shipped".to_owned())]
    {
        return Err(format!("BEM parser produced wrong phases: {c1:?} {c2:?}"));
    }
    let mut ax = AxDiffEngine::new();
    let n0 = AxNode {
        index: 0,
        role: "AXButton".into(),
        title: "Ship".into(),
        value: String::new(),
        actions: vec!["AXPress".into()],
        frame: Some((10.0, 20.0, 80.0, 30.0)),
    };
    let n1 = AxNode {
        index: 1,
        role: "AXTextField".into(),
        title: "Title".into(),
        value: "Draft".into(),
        actions: vec![],
        frame: Some((10.0, 60.0, 200.0, 24.0)),
    };
    let first = ax.update(99, vec![n0.clone(), n1.clone()], false);
    let same = ax.update(99, vec![n0.clone(), n1], false);
    let n1_mod = AxNode {
        index: 1,
        role: "AXTextField".into(),
        title: "Title".into(),
        value: "Live".into(),
        actions: vec![],
        frame: Some((10.0, 60.0, 200.0, 24.0)),
    };
    let diff = ax.update(99, vec![n0, n1_mod], false);
    if first.is_diff || !same.is_diff || same.changed || !diff.is_diff || diff.modified != 1 {
        return Err(format!("AXDiffEngine invariant failed: {first:?} {same:?} {diff:?}"));
    }
    *digest = fnv(*digest, &ws_stats.turns_reused.to_le_bytes());
    *digest = fnv(*digest, &voice.stats().barge_ins.to_le_bytes());
    *digest = fnv(*digest, &(diff.modified as u64).to_le_bytes());
    Ok(())
}

fn run_astra_wire_phase(rng: &mut Rng, digest: &mut u64) -> Result<(), String> {
    let tools = serde_json::json!([
        {"type": "custom", "name": "cua_repl"},
    ]);
    let session_id = format!("sim-cua-{}", rng.range(100, 9999));
    let instructions = "You are a fast CUA agent.";
    let developer_prompt = "Use cua_repl custom tool for desktop actions.";
    let mut wire = AstraWireSession::with_developer_prompt(
        AstraProfile::turbo(),
        true,
        session_id,
        instructions.into(),
        Some(developer_prompt.into()),
        tools,
    );
    let sticky = format!("ts-{}", rng.range(1000, 99999));
    wire.record_upgrade_turn_state(Some(&sticky));
    if wire.sticky_turn_state() != Some(sticky.as_str()) {
        return Err("AstraWireSession dropped sticky x-codex-turn-state header".into());
    }
    let Some(prewarm) = wire.build_prewarm_request() else {
        return Err("AstraWireSession skipped generate=false WS prewarm".into());
    };
    if prewarm["generate"] != false || prewarm["type"] != "response.create" {
        return Err(format!("invalid WS prewarm payload: {prewarm}"));
    }
    if prewarm["input"][0]["role"] != "developer" || prewarm["instructions"] == developer_prompt {
        return Err(format!("WS prewarm missing developer prompt input or clobbered instructions: {prewarm}"));
    }
    if prewarm["service_tier"] != "priority" {
        return Err(format!("WS prewarm dropped priority service_tier: {prewarm}"));
    }
    if prewarm["reasoning"].get("summary").is_some_and(|v| !v.is_null()) {
        return Err(format!("WS prewarm included forbidden reasoning.summary: {prewarm}"));
    }
    if prewarm["tools"][0]["type"] != "custom" || prewarm["tools"][0]["name"] != "cua_repl" {
        return Err(format!("WS prewarm broke custom tool mode: {prewarm}"));
    }
    if prewarm["client_metadata"]["x-codex-responses-lite"] != "true" {
        return Err("ChatGPT Codex WS prewarm missing x-codex-responses-lite metadata".into());
    }
    let prewarm_fp = AstraWireSession::continuation_fingerprint(&prewarm);
    let prewarm_id = format!("resp_prewarm_{}", rng.range(1, 9999));
    wire.set_previous_response_id(Some(prewarm_id.clone()));
    if wire.previous_response_id() != Some(prewarm_id.as_str()) {
        return Err("AstraWireSession failed to seed Turn 1 previous_response_id from prewarm".into());
    }

    let mut parser = StreamingStatementParser::new();
    let p1 = parser.push_delta("await sky.type(\"a;b\"); ");
    let p2 = parser.push_delta("if (ok) { await sky.click(1, 2); await sky.click(3, 4); }\n");
    let p3 = parser.push_delta("await sky.click(5, 6)");
    let p4 = parser.finish();
    if p1 != vec!["await sky.type(\"a;b\")".to_owned()]
        || p2 != vec!["if (ok) { await sky.click(1, 2); await sky.click(3, 4); }".to_owned()]
        || !p3.is_empty()
        || p4 != vec!["await sky.click(5, 6)".to_owned()]
    {
        return Err(format!(
            "StreamingStatementParser failed statement boundary invariants: {p1:?} {p2:?} {p3:?} {p4:?}"
        ));
    }

    let turns = 3 + rng.range(1, 5);
    for t in 0..turns {
        wire.begin_turn();
        let req = wire.build_turn_request(serde_json::json!([
            {"role": "user", "content": [{"type": "input_text", "text": format!("turn {t}")}]}
        ]));
        if req["service_tier"] != "priority" {
            return Err(format!("turn {t} dropped priority service_tier"));
        }
        if req["reasoning"].get("summary").is_some_and(|v| !v.is_null()) {
            return Err(format!("turn {t} included forbidden reasoning.summary"));
        }
        if req["tools"][0]["type"] != "custom" || req["tools"][0]["name"] != "cua_repl" {
            return Err(format!("turn {t} broke custom tool mode"));
        }
        if req["previous_response_id"].as_str().is_none() {
            return Err(format!("turn {t} lost incremental previous_response_id"));
        }
        let fp = AstraWireSession::continuation_fingerprint(&req);
        if fp != prewarm_fp {
            return Err(format!(
                "WS continuation properties drifted on turn {t} (fp {fp:016x} != {prewarm_fp:016x}), busting server cache"
            ));
        }

        let call_id = format!("call_{t}_{}", rng.range(1, 999));
        let added = wire.on_ws_event(&serde_json::json!({
            "type": "response.output_item.added",
            "item": {
                "type": "custom_tool_call",
                "call_id": call_id,
                "name": "cua_repl",
            },
        }));
        if !added.is_empty() {
            return Err(format!("response.output_item.added emitted unexpected events: {added:?}"));
        }

        let stmt_a = format!("await sky.type(\"semi;colon-{t}\")");
        let stmt_b = format!("if (true) {{ await sky.click(10, {}); }}", 20 + t);
        let stmt_c = format!("await sky.click(30, {})", 40 + t);
        let d1 = wire.on_ws_event(&serde_json::json!({
            "type": "response.custom_tool_call_input.delta",
            "delta": format!("{stmt_a}; "),
        }));
        let d2 = wire.on_ws_event(&serde_json::json!({
            "type": "response.custom_tool_call_input.delta",
            "delta": format!("{stmt_b}\n{stmt_c}"),
        }));
        let streamed_before_done: Vec<String> = d1
            .into_iter()
            .chain(d2)
            .filter_map(|ev| match ev {
                WireTurnEvent::StreamedStatement {
                    call_id: cid,
                    tool_name,
                    statement,
                } if cid == call_id && tool_name == "cua_repl" => Some(statement),
                _ => None,
            })
            .collect();
        if streamed_before_done != vec![stmt_a.clone(), stmt_b.clone()] {
            return Err(format!(
                "expected 2 streamed statements before output_item.done, got {streamed_before_done:?}"
            ));
        }

        let custom_item = serde_json::json!({
            "type": "custom_tool_call",
            "call_id": call_id,
            "name": "cua_repl",
            "input": format!("{stmt_a}; {stmt_b}\n{stmt_c}"),
        });
        let tool_out = AstraWireSession::tool_output_item(&custom_item, &call_id, "ok".into());
        if tool_out["type"] != "custom_tool_call_output" || tool_out["call_id"] != call_id {
            return Err(format!("tool_output_item broke custom_tool_call_output: {tool_out}"));
        }

        let early = wire.on_ws_event(&serde_json::json!({
            "type": "response.output_item.done",
            "item": custom_item,
        }));
        let trailing_stmts: Vec<String> = early
            .iter()
            .filter_map(|ev| match ev {
                WireTurnEvent::StreamedStatement { statement, .. } => Some(statement.clone()),
                _ => None,
            })
            .collect();
        if trailing_stmts != vec![stmt_c] {
            return Err(format!("expected trailing streamed statement on output_item.done, got {trailing_stmts:?}"));
        }
        let early_calls = early
            .iter()
            .filter(|ev| matches!(ev, WireTurnEvent::FunctionCall(_)))
            .count();
        if early_calls != 1 {
            return Err(format!("expected 1 early streamed FunctionCall, got {early_calls}"));
        }

        let resp_id = format!("resp_turn_{t}_{}", rng.range(1, 9999));
        let done = wire.on_ws_event(&serde_json::json!({
            "type": "response.completed",
            "response": {
                "id": resp_id,
                "output": [custom_item],
            }
        }));
        let dup_calls = done
            .iter()
            .filter(|ev| matches!(ev, WireTurnEvent::FunctionCall(_)))
            .count();
        if dup_calls != 0 {
            return Err(format!(
                "streamed custom_tool_call was duplicated on response.completed ({dup_calls} extra)"
            ));
        }
        if wire.previous_response_id() != Some(resp_id.as_str()) {
            return Err("response.completed did not advance previous_response_id".into());
        }
        *digest = fnv(*digest, &fp.to_le_bytes());
    }

    let _ = wire.on_ws_event(&serde_json::json!({
        "type": "error",
        "error": {"code": "previous_response_not_found"}
    }));
    if wire.previous_response_id().is_some() {
        return Err("previous_response_not_found did not reset continuation chain".into());
    }
    Ok(())
}

fn run_sky_ax_and_settle_phase(rng: &mut Rng, digest: &mut u64) -> Result<(), String> {
    let mut engine = AxDiffEngine::new();
    let pid = 100 + rng.range(1, 900) as i64;
    let count = 4 + rng.range(1, 6) as usize;
    let mut nodes: Vec<AxNode> = (0..count)
        .map(|i| AxNode {
            index: i,
            role: if i % 2 == 0 {
                "AXButton".into()
            } else {
                "AXTextField".into()
            },
            title: format!("Item {i}"),
            value: format!("v{i}"),
            actions: vec!["AXPress".into()],
            frame: Some(((i * 40) as f64, 20.0, 80.0, 28.0)),
        })
        .collect();
    let first = engine.update(pid, nodes.clone(), false);
    if first.is_diff || !first.changed || first.node_count != count {
        return Err(format!("first AX observation must emit full tree: {first:?}"));
    }
    let unchanged = engine.update(pid, nodes.clone(), false);
    if !unchanged.is_diff || unchanged.changed {
        return Err(format!("identical AX observation must emit unchanged diff: {unchanged:?}"));
    }
    let target_idx = rng.range(0, count as u64 - 1) as usize;
    nodes[target_idx].value = format!("edited-{}", rng.range(10, 999));
    let modified = engine.update(pid, nodes.clone(), false);
    if !modified.is_diff || !modified.changed || modified.modified != 1 || modified.added != 0 || modified.removed != 0 {
        return Err(format!("AXDiffEngine did not emit exact 1-node delta: {modified:?}"));
    }
    if engine.lookup(pid, target_idx).map(|n| n.value.as_str()) != Some(nodes[target_idx].value.as_str()) {
        return Err("AXDiffEngine lookup returned stale element value".into());
    }
    let forced_full = engine.update(pid, nodes, true);
    if forced_full.is_diff {
        return Err("disable_diff=true did not force full AX snapshot".into());
    }

    let user_clip = format!("user-clipboard-{}", rng.range(100, 999));
    let pasted = format!("sk-secret-{}", rng.range(100, 999));
    let guard = ClipboardGuard::new(Some(user_clip.clone()), &pasted);
    if guard.restore_value(Some(&pasted)) != Some(user_clip.as_str()) {
        return Err("ClipboardGuard failed to restore previous user clipboard after paste".into());
    }
    if guard.restore_value(Some("newer-user-copy")).is_some() {
        return Err("ClipboardGuard clobbered a newer user copy made after paste".into());
    }

    for key_act in ["press_key", "type_text", "paste", "set_value", "select_text"] {
        let wait = settle_budget_for_action(key_act);
        if wait > 120 {
            return Err(format!("keyboard/AX action {key_act} used slow settle budget {wait}ms"));
        }
        *digest = fnv(*digest, &wait.to_le_bytes());
    }
    for ptr_act in ["click", "drag", "scroll", "perform_secondary_action"] {
        let wait = settle_budget_for_action(ptr_act);
        if wait > 260 {
            return Err(format!("pointer action {ptr_act} used slow settle budget {wait}ms"));
        }
        *digest = fnv(*digest, &wait.to_le_bytes());
    }
    *digest = fnv(*digest, &(modified.modified as u64).to_le_bytes());
    Ok(())
}

fn run_frameless_voice_and_bem_phase(rng: &mut Rng, digest: &mut u64) -> Result<(), String> {
    if chatgpt_realtime_alpha_header() != "quicksilver=v2" {
        return Err(format!(
            "chatgpt_realtime_alpha_header mismatch: {}",
            chatgpt_realtime_alpha_header()
        ));
    }
    let frameless = VoicePipe::new(VoiceConfig::frameless_bidi(true));
    let initial_items = [serde_json::json!({"role": "system", "text": "skydive"})];
    let Some(fu) = frameless.session_update_frameless(&initial_items) else {
        return Err("frameless_bidi session_update_frameless returned None".into());
    };
    if fu["session"]["model"] != CHATGPT_REALTIME_MODEL {
        return Err(format!("frameless_bidi wrong realtime model: {fu}"));
    }
    if fu["session"]["delegation"]["type"] != "client"
        || fu["session"]["delegation"]["ack_filler"] != true
    {
        return Err(format!("frameless_bidi missing client delegation + ack_filler: {fu}"));
    }
    let Some(call_req) = frameless.chatgpt_call_request("v=0\r\ns=-\r\n", &initial_items) else {
        return Err("chatgpt_call_request returned None".into());
    };
    if call_req["sdp"] != "v=0\r\ns=-\r\n"
        || call_req["session"]["model"] != CHATGPT_REALTIME_MODEL
        || call_req["session"]["delegation"]["type"] != "client"
    {
        return Err(format!("chatgpt_call_request invalid payload: {call_req}"));
    }
    let rtc_id = format!("rtc_{}", rng.range(1000, 99999));
    let rtc_loc = format!("https://chatgpt.com/backend-api/realtime/calls/{rtc_id}?intent=quicksilver");
    if parse_call_id_from_location(&rtc_loc).as_deref() != Some(rtc_id.as_str()) {
        return Err(format!("parse_call_id_from_location failed for rtc id: {rtc_loc}"));
    }
    let uuid_id = "550e8400-e29b-41d4-a716-446655440000";
    let uuid_loc = format!("/backend-api/realtime/calls/{uuid_id}");
    if parse_call_id_from_location(&uuid_loc).as_deref() != Some(uuid_id) {
        return Err(format!("parse_call_id_from_location failed for uuid: {uuid_loc}"));
    }
    let sideband_url = chatgpt_live_sideband_url(&rtc_id);
    if sideband_url != format!("wss://chatgpt.com/backend-api/live/{rtc_id}") {
        return Err(format!("chatgpt_live_sideband_url mismatch: {sideband_url}"));
    }

    let gate = ControlGate::new();
    let steers = SteerQueue::new();
    let admission = HandoffAdmission::new();
    let del_id = format!("del-{}", rng.range(10, 9999));
    let del_ev = serde_json::json!({
        "type": "delegation.created",
        "id": del_id,
        "prompt": "hit 5 green tiles and ship",
    });
    match frameless.on_server_event(&del_ev, &gate, &steers, &admission) {
        VoiceAction::Delegate { handoff_id, mode, .. }
            if handoff_id == del_id && mode == HandoffMode::Start => {}
        other => return Err(format!("frameless delegation.created failed: {other:?}")),
    }

    let stream = "[ANALYSIS] internal plan [COMMENTARY] clicking tile 1 [FINAL] All 5 hits shipped!";
    let mut bem = BemChannelParser::new();
    let mut pos = 0usize;
    let mut analysis_out = String::new();
    let mut commentary_out = String::new();
    let mut final_out = String::new();
    let bytes = stream.as_bytes();
    while pos < bytes.len() {
        let step = (1 + rng.range(0, 4) as usize).min(bytes.len() - pos);
        let chunk = std::str::from_utf8(&bytes[pos..pos + step]).unwrap_or_default();
        for (phase, text) in bem.push_delta(chunk) {
            if text.contains("[COM") || text.contains("[FIN") || text.contains("[ANA") {
                return Err(format!("BemChannelParser leaked partial BEM tag: {text:?}"));
            }
            match phase {
                BemPhase::Analysis => analysis_out.push_str(&text),
                BemPhase::Commentary => commentary_out.push_str(&text),
                BemPhase::Final => final_out.push_str(&text),
            }
        }
        pos += step;
    }
    for (phase, text) in bem.finish() {
        match phase {
            BemPhase::Analysis => analysis_out.push_str(&text),
            BemPhase::Commentary => commentary_out.push_str(&text),
            BemPhase::Final => final_out.push_str(&text),
        }
    }
    if analysis_out.trim() != "internal plan"
        || commentary_out.trim() != "clicking tile 1"
        || final_out.trim() != "All 5 hits shipped!"
    {
        return Err(format!(
            "BEM split-chunk routing mismatch: analysis={analysis_out:?} commentary={commentary_out:?} final={final_out:?}"
        ));
    }
    if BemPhase::Analysis.channel().is_some()
        || BemPhase::Commentary.channel() != Some(HandoffChannel::Commentary)
        || BemPhase::Final.channel() != Some(HandoffChannel::Speakable)
    {
        return Err("BEM phase-to-voice-channel mapping violated".into());
    }

    let unicode_big = "π✓".repeat(320);
    let chunks = frameless.delegation_context_append_events(
        &del_id,
        HandoffChannel::Speakable,
        &unicode_big,
    );
    if chunks.len() < 3 {
        return Err("frameless delegation_context_append_events failed to chunk multi-byte UTF-8".into());
    }
    for ev in &chunks {
        let len = ev["text"].as_str().map_or(0, str::len);
        if ev["type"] != "delegation.context.append"
            || ev["delegation_item_id"] != del_id
            || len == 0
            || len > CONTEXT_APPEND_MAX_BYTES
        {
            return Err(format!("invalid delegation.context.append chunk: {ev}"));
        }
    }
    *digest = fnv(*digest, &(chunks.len() as u64).to_le_bytes());
    Ok(())
}

fn run_repl_interrupt_phase(rng: &mut Rng, digest: &mut u64) -> Result<(), String> {
    let gate = ControlGate::new();
    let total_calls = 4 + rng.range(2, 8) as usize;
    let interrupt_at = rng.range(1, (total_calls - 1) as u64) as usize;
    let reason = INTERRUPT_REASONS[(rng.draw() as usize) % INTERRUPT_REASONS.len()];
    let mut executed = 0usize;
    for step in 0..total_calls {
        if repl_should_abort(&gate).is_some() {
            break;
        }
        executed += 1;
        if step == interrupt_at {
            gate.interrupt(reason);
        }
    }
    if executed != interrupt_at + 1 {
        return Err(format!(
            "JS REPL executed {executed} calls after interrupt at step {interrupt_at} (expected zero post-interrupt dispatch)"
        ));
    }
    *digest = fnv(*digest, &(executed as u64).to_le_bytes());
    Ok(())
}

fn check_ink_annotation_invariants(ann: &nanocode_computer::session::ScreenAnnotation) -> Result<(), String> {
    if !is_supported_annotation_kind(&ann.kind) {
        return Err(format!("unsupported annotation kind {:?}", ann.kind));
    }
    if !ann.x.is_finite() || !(0.0..=1.0).contains(&ann.x) {
        return Err(format!("invalid ink x coord: {}", ann.x));
    }
    if !ann.y.is_finite() || !(0.0..=1.0).contains(&ann.y) {
        return Err(format!("invalid ink y coord: {}", ann.y));
    }
    if let Some(x2) = ann.x2
        && (!x2.is_finite() || !(0.0..=1.0).contains(&x2))
    {
        return Err(format!("invalid ink x2 coord: {x2}"));
    }
    if let Some(y2) = ann.y2
        && (!y2.is_finite() || !(0.0..=1.0).contains(&y2))
    {
        return Err(format!("invalid ink y2 coord: {y2}"));
    }
    if let Some(r) = ann.radius
        && (!r.is_finite() || r < 0.0)
    {
        return Err(format!("invalid ink radius: {r}"));
    }
    if let Some(sw) = ann.stroke_width
        && (!sw.is_finite() || sw <= 0.0)
    {
        return Err(format!("invalid ink stroke_width: {sw}"));
    }
    for &(px, py) in &ann.points {
        if !px.is_finite() || !py.is_finite() || !(0.0..=1.0).contains(&px) || !(0.0..=1.0).contains(&py) {
            return Err(format!("invalid ink polyline point: ({px}, {py})"));
        }
    }
    Ok(())
}

fn run_ink_dsl_and_fuzz_phase(rng: &mut Rng, digest: &mut u64) -> Result<(), String> {
    let script = "platter 0.05,0.08,0.45,0.32 tint #10203080 radius 16 id card1
label 0.08,0.12 #ffffff size lg id title1 : [[sf:checkmark.circle.fill]] Ship Ready
line 0.1,0.2,0.8,0.2 #00ff88 width 2.5 id l1
arrow 0.2,0.3,0.7,0.6 #ff8800 width 3 id a1
polyline 0.1,0.1 0.3,0.4 0.6,0.2 #38bdf8 width 2 id p1
pen 0.15,0.15 0.25,0.35 0.45,0.25 #a855f7 width 1.5 id pen1
circle 0.5,0.5,0.12 #22c55e fill #22c55e40 width 2 id c1
rect 0.6,0.6,0.9,0.85 #eab308 fill #eab30830 width 2 id r1
erase l1
clear
";
    let actions = parse_ink_commands(script);
    if actions.len() != 10 {
        return Err(format!(
            "parse_ink_commands expected 10 actions, got {}",
            actions.len()
        ));
    }
    let hud = LiveHud::new();
    let mut saw_symbol = false;
    for action in &actions {
        match action {
            InkAction::Upsert(ann) => {
                check_ink_annotation_invariants(ann)?;
                let j = ann.to_json();
                if j["kind"].as_str() != Some(ann.kind.as_str()) {
                    return Err(format!("to_json kind mismatch: {j}"));
                }
                if ann.id == "title1" {
                    if ann.symbol.as_deref() != Some("checkmark.circle.fill")
                        || ann.text.as_deref() != Some("[[sf:checkmark.circle.fill]] Ship Ready")
                    {
                        return Err(format!("label sf symbol extraction failed: {ann:?}"));
                    }
                    if j["symbol"].as_str() != Some("checkmark.circle.fill") {
                        return Err(format!("to_json missing symbol: {j}"));
                    }
                    saw_symbol = true;
                }
                if ann.id == "p1" && ann.points.len() != 3 {
                    return Err(format!("polyline expected 3 points, got {}", ann.points.len()));
                }
                hud.upsert_annotation(ann.clone(), 100);
            }
            InkAction::Erase(id) => hud.remove_annotation(id, 101),
            InkAction::Clear => hud.clear_annotations(102),
        }
    }
    if !saw_symbol {
        return Err("missing label with SF symbol in parsed ink actions".into());
    }
    if !hud.snapshot().annotations.is_empty() {
        return Err("clear ink action did not clear HUD annotations".into());
    }

    let bad_script = "line NaN,0.1,0.2,0.3\ncircle 0.5,inf,0.1\nrect -inf,0,1,1\npolyline 0.1,0.2\n";
    let bad_actions = parse_ink_commands(bad_script);
    if !bad_actions.is_empty() {
        return Err(format!(
            "parse_ink_commands accepted non-finite or malformed lines: {bad_actions:?}"
        ));
    }

    let clamped = parse_ink_commands("line -5.0,2.5,99.0,-1.0 #fff width 2 id clamp1");
    if clamped.len() != 1 {
        return Err("clamped finite line was unexpectedly rejected".into());
    }
    if let InkAction::Upsert(ann) = &clamped[0] {
        check_ink_annotation_invariants(ann)?;
        if (ann.x - 0.0).abs() > f64::EPSILON
            || (ann.y - 1.0).abs() > f64::EPSILON
            || ann.x2 != Some(1.0)
            || ann.y2 != Some(0.0)
        {
            return Err(format!("ink coordinate clamping failed: {ann:?}"));
        }
    }

    let fuzz_tokens: [&str; 28] = [
        "platter", "label", "line", "arrow", "polyline", "pen", "circle", "rect", "erase", "clear",
        "0.25,0.75", "-9.5,4.2,1.5,0.5", "0.5,0.5,0.2", "NaN,0.1", "inf,-inf", "1e309,0",
        "tint", "fill", "radius", "width", "size", "id", "#ff00aa", ":", "[[sf:bolt.fill]]",
        ";\n", "sky.click({x:1});", "π✓🚀",
    ];
    let mut fuzz_total = 0u64;
    for _ in 0..30 {
        let count = 3 + rng.range(0, 10) as usize;
        let mut s = String::new();
        for idx in 0..count {
            if idx > 0 {
                let sep = match rng.below(4) {
                    0 => " ",
                    1 => "\n",
                    2 => ",",
                    _ => ";",
                };
                s.push_str(sep);
            }
            let tok = fuzz_tokens[(rng.draw() as usize) % fuzz_tokens.len()];
            s.push_str(tok);
        }
        let parsed = parse_ink_commands(&s);
        for action in &parsed {
            if let InkAction::Upsert(ann) = action {
                check_ink_annotation_invariants(ann)?;
            }
        }
        fuzz_total += parsed.len() as u64;

        let mut stmt_parser = StreamingStatementParser::new();
        let bytes = s.as_bytes();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let mut end = (pos + 1 + rng.range(0, 5) as usize).min(bytes.len());
            while end < bytes.len() && !s.is_char_boundary(end) {
                end += 1;
            }
            fuzz_total += stmt_parser.push_delta(&s[pos..end]).len() as u64;
            pos = end;
        }
        fuzz_total += stmt_parser.finish().len() as u64;
    }
    *digest = fnv(*digest, &fuzz_total.to_le_bytes());
    Ok(())
}

fn run_quiet_guard_phase(rng: &mut Rng, digest: &mut u64) -> Result<(), String> {
    let default_delay = validated_key_delay_us(None)?;
    if default_delay != DEFAULT_KEY_DELAY_US || default_delay > MAX_KEY_DELAY_US {
        return Err(format!(
            "default key delay mismatch: got {default_delay} us (expected {DEFAULT_KEY_DELAY_US} us)"
        ));
    }
    if validated_key_delay_us(Some(MAX_KEY_DELAY_US))? != MAX_KEY_DELAY_US {
        return Err("MAX_KEY_DELAY_US was not accepted".into());
    }
    let over = MAX_KEY_DELAY_US + 1 + rng.range(0, 10_000);
    if validated_key_delay_us(Some(over)).is_ok() {
        return Err(format!("excessive key delay {over} us was accepted"));
    }

    let guard = InputQuietGuard::new();
    let t0 = 10_000 + rng.range(0, 50_000);
    guard.on_user_click(t0);
    let click_wait = guard.quiet_wait_ms(t0 + 100, "click");
    if click_wait != DEFAULT_CLICK_QUIET_MS - 100 {
        return Err(format!(
            "click quiet period violated: got {click_wait}ms expected {}ms",
            DEFAULT_CLICK_QUIET_MS - 100
        ));
    }
    if guard.quiet_wait_ms(t0 + DEFAULT_CLICK_QUIET_MS, "click") != 0 {
        return Err("click quiet period did not expire cleanly".into());
    }
    if guard.quiet_wait_ms(t0 + 50, "observe") != 0 {
        return Err("read-only observe should not wait on quiet period".into());
    }

    let t1 = t0 + 1_000;
    guard.on_user_pointer(t1);
    let ptr_wait = guard.quiet_wait_ms(t1 + 50, "drag");
    if ptr_wait != DEFAULT_POINTER_QUIET_MS - 50 {
        return Err(format!(
            "pointer quiet period violated: got {ptr_wait}ms expected {}ms",
            DEFAULT_POINTER_QUIET_MS - 50
        ));
    }

    let t2 = t1 + 1_000;
    guard.on_user_keyboard(t2);
    let kb_wait = guard.quiet_wait_ms(t2 + 50, "type_text");
    if kb_wait != DEFAULT_KEYBOARD_QUIET_MS - 50 {
        return Err(format!(
            "keyboard quiet period violated: got {kb_wait}ms expected {}ms",
            DEFAULT_KEYBOARD_QUIET_MS - 50
        ));
    }

    *digest = fnv(*digest, &(click_wait + ptr_wait + kb_wait + default_delay).to_le_bytes());
    Ok(())
}

fn run_webrtc_call_lifecycle_phase(rng: &mut Rng, digest: &mut u64) -> Result<(), String> {
    let headless = RealtimeCallSession::new(true, VoiceConfig::headless());
    if headless
        .build_call_http_spec("tok", None, "sess", "v=0\r\n", &[])
        .is_ok()
    {
        return Err("headless RealtimeCallSession must reject build_call_http_spec".into());
    }
    let valid_frame = vec![0i16; WEBRTC_INPUT_FRAME_SAMPLES];
    if headless.queue_pcm_frame(&valid_frame).is_ok() {
        return Err("headless RealtimeCallSession must reject PCM frames".into());
    }

    let session = RealtimeCallSession::new(true, VoiceConfig::frameless_bidi(true));
    if session.state() != CallState::Idle {
        return Err("new RealtimeCallSession did not start Idle".into());
    }
    if session
        .on_call_response(201, Some("/calls/rtc_early"), "v=0\r\n")
        .is_ok()
    {
        return Err("on_call_response accepted before OfferCreated".into());
    }

    let spec = session.build_call_http_spec(
        "bearer-tok",
        Some("acct-42"),
        "sess-99",
        "v=0\r\ns=-\r\n",
        &[serde_json::json!({"role": "system", "text": "voice"})],
    )?;
    if spec.url != CHATGPT_REALTIME_CALLS_URL {
        return Err(format!("wrong ChatGPT WebRTC calls URL: {}", spec.url));
    }
    if session.state() != CallState::OfferCreated {
        return Err(format!(
            "build_call_http_spec did not transition to OfferCreated: {:?}",
            session.state()
        ));
    }
    let has_alpha = spec
        .headers
        .iter()
        .any(|(k, v)| k == "OpenAI-Alpha" && v == "quicksilver=v2");
    let has_acct = spec
        .headers
        .iter()
        .any(|(k, v)| k == "ChatGPT-Account-Id" && v == "acct-42");
    if !has_alpha || !has_acct {
        return Err(format!("missing required ChatGPT call headers: {:?}", spec.headers));
    }

    let call_id = format!("rtc_{}", rng.range(1000, 999_999));
    let location = format!("https://chatgpt.com/backend-api/realtime/calls/{call_id}?intent=quicksilver");
    let accepted = session.on_call_response(201, Some(&location), "v=0\r\na=answer\r\n")?;
    let expected_sb = chatgpt_live_sideband_url(&call_id);
    match accepted {
        CallState::CallAccepted {
            call_id: cid,
            sideband_url,
            ..
        } if cid == call_id && sideband_url == expected_sb => {}
        other => return Err(format!("unexpected CallAccepted state: {other:?}")),
    }

    let connected = session.mark_sideband_connected()?;
    if connected != (CallState::SidebandConnected { call_id: call_id.clone() }) {
        return Err(format!("unexpected SidebandConnected state: {connected:?}"));
    }

    let expected_backoffs = [200u64, 400, 800, 1600, 3200, 5000, 5000, 5000];
    let mut backoff_sum = 0u64;
    for expected in expected_backoffs {
        let b = session.on_sideband_disconnected();
        if b != expected || b > SIDEBAND_RECONNECT_MAX_MS {
            return Err(format!(
                "sideband reconnect backoff mismatch: got {b}ms expected {expected}ms (cap {SIDEBAND_RECONNECT_MAX_MS}ms)"
            ));
        }
        backoff_sum += b;
    }

    let _ = session.mark_sideband_connected()?;
    if session.on_sideband_disconnected() != 200 {
        return Err("sideband reconnect backoff did not reset after reconnect".into());
    }

    if session.queue_pcm_frame(&[0i16; 160]).is_ok() {
        return Err("non-480 sample PCM frame was accepted".into());
    }
    let mut max_depth = 0usize;
    for _ in 0..(WEBRTC_MAX_QUEUED_FRAMES + 24) {
        let depth = session.queue_pcm_frame(&valid_frame)?;
        if depth > WEBRTC_MAX_QUEUED_FRAMES {
            return Err(format!(
                "WebRTC PCM audio queue exceeded bound: {depth} > {WEBRTC_MAX_QUEUED_FRAMES}"
            ));
        }
        max_depth = max_depth.max(depth);
    }
    session.close();
    if session.state() != CallState::Closed {
        return Err("close() did not transition RealtimeCallSession to Closed".into());
    }

    *digest = fnv(*digest, &(backoff_sum + max_depth as u64).to_le_bytes());
    Ok(())
}

fn run_transceiver_protocol_phase(rng: &mut Rng, digest: &mut u64) -> Result<(), String> {
    if DEFAULT_SKYDIVE_MODEL != "gpt-6.1-terra"
        || DATA_CHANNEL_ID != 0
        || !DATA_CHANNEL_NEGOTIATED
        || !DATA_CHANNEL_LABEL.is_empty()
    {
        return Err("transceiver Skydive constants mismatch".into());
    }
    let url = resolve_signaling_url(DEFAULT_SIGNALING_URL).map_err(|e| e.to_string())?;
    if url != "https://chatgpt.com/realtime/sd" {
        return Err(format!("resolved signaling URL mismatch: {url}"));
    }
    let stripped = resolve_signaling_url("https+skydive-v1://chatgpt.com/realtime/sd?foo=bar#frag")
        .map_err(|e| e.to_string())?;
    if stripped != "https://chatgpt.com/realtime/sd" {
        return Err(format!("signaling URL did not strip query/fragment: {stripped}"));
    }
    if resolve_signaling_url("http://insecure.local/realtime/sd").is_ok() {
        return Err("insecure http signaling URL was accepted".into());
    }
    if build_offer_headers("Bearer tok", None, None, None).is_ok() {
        return Err("token with Bearer prefix was accepted".into());
    }
    let headers = build_offer_headers("raw_tok_123", Some("acct-1"), Some("1.0"), Some("1"))
        .map_err(|e| e.to_string())?;
    if !headers.iter().any(|(k, v)| k == "Authorization" && v == "Bearer raw_tok_123")
        || !headers.iter().any(|(k, v)| k == "X-Skydive-Preview" && v == "1")
    {
        return Err(format!("missing expected transceiver offer headers: {headers:?}"));
    }
    if parse_cache_expires_at("1700000000") != Some(1_700_000_000_000) {
        return Err("cache expiry seconds conversion failed".into());
    }

    let server_default = BootstrapSession::server_default();
    let default_val: serde_json::Value =
        serde_json::from_str(&server_default.validate_and_encode().map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    if default_val.get("model").is_some() {
        return Err(format!("server_default unexpectedly emitted model: {default_val}"));
    }

    let mut boot = BootstrapSession::default_terra();
    boot.reasoning_effort = ReasoningEffort::XLow;
    boot.context = Some("x".repeat(CONTEXT_MAX_BYTES + 1));
    if boot.validate_and_encode().is_ok() {
        return Err("oversized application context was accepted".into());
    }
    boot.context = Some("short context".into());
    boot.state_checkpoint = Some(serde_json::json!({"rev": 1}));
    if boot.validate_and_encode().is_ok() {
        return Err("state_checkpoint without history_id was accepted".into());
    }
    boot.history_id = Some("hist-1".into());
    let offer = encode_offer_payload("v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\n", &boot)
        .map_err(|e| e.to_string())?;
    let offer_val: serde_json::Value = serde_json::from_str(&offer).map_err(|e| e.to_string())?;
    if offer_val.get("sdp").is_some()
        || offer_val["transport"]["type"] != "webrtc"
        || offer_val["transport"]["sdp"] != "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\n"
        || offer_val["session"]["model"] != "gpt-6.1-terra"
    {
        return Err(format!("offer wire format violated /realtime/sd schema: {offer_val}"));
    }
    let ans = decode_answer_payload(
        r#"{"session":{"id":"sd_ans_1"},"transport":{"type":"webrtc","sdp":"v=0\r\n"}}"#,
    )
    .map_err(|e| e.to_string())?;
    if ans.session_id != "sd_ans_1" || ans.transport_type != "webrtc" || ans.sdp != "v=0\r\n" {
        return Err(format!("answer decode mismatch: {ans:?}"));
    }
    if decode_answer_payload(r#"{"session":{"id":"sd_1"},"transport":{"type":"ws","sdp":"v=0"}}"#)
        .is_ok()
        || decode_answer_payload(r#"{"session":{"id":""},"transport":{"type":"webrtc","sdp":"v=0"}}"#)
            .is_ok()
    {
        return Err("invalid WebRTC answer payload was accepted".into());
    }

    if !is_valid_history_item_id("session12345/window0/item000001")
        || is_valid_history_item_id("session0/window0/item000001")
        || is_valid_history_item_id("session1/window01/item000001")
        || is_valid_history_item_id("session1/window0/item12345")
    {
        return Err("history item ID validator failed".into());
    }

    let over_input = ClientEvent::InputTextAppend {
        submission_id: "sub-1".into(),
        text: "a".repeat(INPUT_TEXT_MAX_BYTES + 1),
        state_revision: 1,
    };
    if encode_client_event(&over_input).is_ok() {
        return Err("oversized input.text.append was accepted".into());
    }
    if decode_server_event(&" ".repeat(EVENT_MAX_BYTES + 1)).is_ok() {
        return Err("oversized server event was accepted".into());
    }
    if audio_clear_json() != r#"{"type":"audio_clear"}"# {
        return Err("audio_clear_json mismatch".into());
    }

    let all_cmds = [
        "move 0.25,0.25",
        "click 0.5,0.5 left",
        "hold 0.3,0.4 left",
        "drag 0.1,0.2 0.8,0.9",
        "scroll 0.5,0.5 0 -120",
        "press Return",
        "hotkey cmd+shift+p",
        "sleep 50",
        "wait 1700000000",
        "stop",
        "hangup",
        "release",
        "inspect",
        "clear",
        "box 0.1,0.1 0.3,0.2 #ff00aa",
        "fill 0.2,0.2 0.4,0.3 blue",
        "rect 0.15,0.15 0.25,0.2 red",
        "platter 0.2,0.2 0.3,0.25 #11223380",
        "line 0.1,0.1 0.9,0.9 green 3",
        "circle 0.5,0.5 0.15 yellow",
        "arc 0.5,0.5 0.2 0 180 cyan",
        "polyline 0.1,0.1 0.5,0.5 0.9,0.2 #00ff00 2.5",
        "canvas clear c1",
        "canvas.list",
        "ink stroke 0.1,0.2 0.3,0.4 pen5 red",
        "ink hold 0.4,0.4",
        "ink lift",
        "ink move 0.5,0.5",
        "ink down 0.5,0.5",
        "ink off",
        "ink copy",
        "ink cut",
        "ink paste",
        "ink pen2",
        "ink pen3",
        "ink selection",
        "ink bg on #112233",
        "ink bg off",
        "angle 45",
        "confirm proceed?",
        "confirm.cancel",
        "task.activate t_1",
        "task.dismiss t_1",
        "task.finish t_1",
    ];
    let mut ink_count = 0u64;
    for (idx, line) in all_cmds.iter().enumerate() {
        let parsed = parse_command_line(line).map_err(|e| format!("{line}: {e}"))?;
        ink_count += command_to_ink_actions(&parsed, &format!("c{idx}")).len() as u64;
    }
    if parse_command_line("inspect extra").is_ok()
        || parse_command_line("clear extra").is_ok()
        || parse_command_line("click 0.5,0.5
stop").is_ok()
    {
        return Err("invalid Skydive command was accepted".into());
    }

    let sess = TransceiverSession::new();
    let sid = format!("sd_{}", rng.range(100, 999_999));
    sess.store_reservation(WebRtcReservation {
        sdp: "v=0
".into(),
        session_id: sid.clone(),
        expiry_ms: 5_000,
        dot_id: Some("dot-1".into()),
        history_id: Some("hist-1".into()),
        digest: Some("sha256:abc".into()),
    });
    if sess.take_valid_reservation(5_000).is_ok() {
        return Err("expired WebRTC reservation was accepted".into());
    }
    sess.store_reservation(WebRtcReservation {
        sdp: "v=0
".into(),
        session_id: sid.clone(),
        expiry_ms: 10_000,
        dot_id: Some("dot-1".into()),
        history_id: Some("hist-1".into()),
        digest: None,
    });
    let _ = sess.take_valid_reservation(9_999).map_err(|e| e.to_string())?;

    sess.begin_offer(&sid, Some(7), Some("hist-1".into()));
    if sess
        .apply_server_event(ServerEvent::SessionCreated {
            session_id: "wrong-id".into(),
            state_revision: Some(7),
            history_id: Some("hist-1".into()),
        })
        .is_ok()
    {
        return Err("mismatched session.created was accepted".into());
    }
    let ready = sess
        .apply_server_event(ServerEvent::SessionCreated {
            session_id: sid.clone(),
            state_revision: Some(7),
            history_id: Some("hist-1".into()),
        })
        .map_err(|e| e.to_string())?;
    if ready != (SessionEffect::Ready { session_id: sid.clone() })
        || sess.lifecycle() != (SessionLifecycle::Connected { session_id: sid })
    {
        return Err(format!("unexpected session.created effect: {ready:?}"));
    }

    if sess
        .apply_server_event(ServerEvent::ComputerCommands {
            batch_seq: 2,
            commands: vec!["inspect".into()],
            input_video_capture_ntp_ms: Some(1234),
        })
        .is_ok()
    {
        return Err("out-of-order batch_seq 2 accepted before batch_seq 1".into());
    }
    let cmd_ev = decode_server_event(
        r#"{"type":"computer.commands","batch_seq":1,"commands":["box 0.1,0.1 0.2,0.2 red","inspect"],"input_video_capture_ntp_ms":1234}"#,
    )
    .map_err(|e| e.to_string())?;
    let _ = sess.apply_server_event(cmd_ev).map_err(|e| e.to_string())?;

    sess.record_submission("sub-42");
    let _ = sess
        .apply_server_event(ServerEvent::ComputerInputNack {
            submission_id: "sub-42".into(),
            code: "busy".into(),
            message: "retry".into(),
        })
        .map_err(|e| e.to_string())?;

    let _ = sess
        .apply_server_event(ServerEvent::MemoryUpdateChunk {
            update_id: "u1".into(),
            base_revision: 7,
            chunk_index: 0,
            chunk_count: 2,
            data: "part1-".into(),
        })
        .map_err(|e| e.to_string())?;
    if sess
        .apply_server_event(ServerEvent::MemoryUpdateChunk {
            update_id: "u2".into(),
            base_revision: 7,
            chunk_index: 1,
            chunk_count: 2,
            data: "wrong".into(),
        })
        .is_ok()
    {
        return Err("interleaved memory update chunk was accepted".into());
    }
    let assembled = sess
        .apply_server_event(ServerEvent::MemoryUpdateChunk {
            update_id: "u1".into(),
            base_revision: 7,
            chunk_index: 1,
            chunk_count: 2,
            data: "part2".into(),
        })
        .map_err(|e| e.to_string())?;
    match assembled {
        SessionEffect::MemoryUpdateAssembled { payload, .. } if payload == "part1-part2" => {}
        other => return Err(format!("memory chunk reassembly failed: {other:?}")),
    }

    let tel = encode_client_event(&ClientEvent::TelemetryReport {
        event_id: "ev-1".into(),
        observed_at_ntp_ms: 9000,
        payload: TelemetryEvent::Command {
            command_id: "cmd-1".into(),
            input_video_capture_ntp_ms: 8800,
            capture_to_ready_ms: 40,
            ready_to_start_ms: 10,
            execution_ms: 15,
        },
    })
    .map_err(|e| e.to_string())?;
    let tel_val: serde_json::Value = serde_json::from_str(&tel).map_err(|e| e.to_string())?;
    if tel_val["type"] != "telemetry.report"
        || tel_val["records"][0]["type"] != "command"
        || tel_val["records"][0]["observed_at_ntp_ms"] != 9000
        || tel_val["records"][0]["data"]["command_id"] != "cmd-1"
    {
        return Err(format!("telemetry.report wire format violated /realtime/sd schema: {tel_val}"));
    }
    let guardian_tel = encode_client_event(&ClientEvent::TelemetryReport {
        event_id: "ev-2".into(),
        observed_at_ntp_ms: 9010,
        payload: TelemetryEvent::Guardian {
            check_id: "chk-1".into(),
            outcome: "allowed".into(),
            client_wait_ms: 12,
        },
    })
    .map_err(|e| e.to_string())?;
    let g_val: serde_json::Value = serde_json::from_str(&guardian_tel).map_err(|e| e.to_string())?;
    if g_val["records"][0]["type"] != "guardian" || g_val["records"][0]["data"]["client_wait_ms"] != 12 {
        return Err(format!("guardian telemetry record mismatch: {g_val}"));
    }
    let _ = sess
        .apply_server_event(ServerEvent::SessionClosed {
            reason: CloseReason::ClientClosed,
        })
        .map_err(|e| e.to_string())?;

    let v_hdrs = build_realtime_session_headers(RealtimeConversationVersion::V3, Some("xs-9"));
    if !v_hdrs.iter().any(|(k, v)| k == "openai-alpha" && v == "quicksilver=v3")
        || !v_hdrs.iter().any(|(k, v)| k == "x-session-id" && v == "xs-9")
    {
        return Err(format!("realtime v3 headers mismatch: {v_hdrs:?}"));
    }
    let sdp_ex = SdpExchange {
        call_id: Some("rtc_55".into()),
        sdp: "v=0
".into(),
        mode: VoiceSessionMode::Conversational,
        transport: VoiceTransport::WebRtc,
    };
    let sdp_msg = sdp_ex.thread_realtime_sdp_payload("th-1");
    if sdp_msg["method"] != "thread/realtime/sdp" || sdp_msg["params"]["existingCall"] != true {
        return Err(format!("thread/realtime/sdp payload invalid: {sdp_msg}"));
    }
    let speech_msg = thread_realtime_append_speech_payload("th-1", "AAAA", 48_000, 2);
    if speech_msg["method"] != "thread/realtime/appendSpeech"
        || audio_clear_payload()["type"] != "audio_clear"
        || validate_pcm48k_stereo_frame(&[0u8; 16]).ok() != Some(4)
        || validate_pcm48k_stereo_frame(&[0u8; 3]).is_ok()
    {
        return Err("realtime voice v3 / 48kHz PCM validation failed".into());
    }

    *digest = fnv(*digest, &(ink_count + tel.len() as u64).to_le_bytes());
    Ok(())
}

fn run_usage_and_readiness_phase(rng: &mut Rng, digest: &mut u64) -> Result<(), String> {
    let monitor = UsageMonitor::new(80);
    let warn_json = serde_json::json!({
        "plan_type": "pro",
        "rate_limit": {
            "limit_reached": false,
            "primary_window": {
                "used_percent": 85.0,
                "limit_window_seconds": 18000,
                "reset_after_seconds": 1200
            }
        },
        "credits": {"has_credits": false, "unlimited": false}
    });
    let warn_snap = UsageSnapshot::parse_wham_json(&warn_json)?;
    if warn_snap.plan_type != PlanType::Pro {
        return Err(format!("unexpected plan_type: {:?}", warn_snap.plan_type));
    }
    let (hud1, ms1) = monitor.update(&warn_snap);
    if !matches!(hud1, UsageHudState::Warning { used_percent: 85, .. })
        || ms1 != Some(UsageMilestone::NoticeShown)
    {
        return Err(format!("expected Warning + NoticeShown, got {hud1:?} {ms1:?}"));
    }

    let credits_json = serde_json::json!({
        "plan_type": "plus",
        "rate_limit": {"limit_reached": true},
        "credits": {"has_credits": true, "unlimited": false, "balance": "14.50"}
    });
    let (hud2, ms2) = monitor.update(&UsageSnapshot::parse_wham_json(&credits_json)?);
    if !matches!(hud2, UsageHudState::UsingCredits { .. })
        || ms2 != Some(UsageMilestone::CreditsNoticeShown)
    {
        return Err(format!("expected UsingCredits, got {hud2:?} {ms2:?}"));
    }

    let denied_json = serde_json::json!({
        "plan_type": "plus",
        "rate_limit": {"limit_reached": true},
        "rate_limit_reached_type": "plus_rate_limit_reached",
        "blocked_model_slug": "gpt-6.3-astra",
        "credits": {"has_credits": false, "unlimited": false}
    });
    let (hud3, ms3) = monitor.update(&UsageSnapshot::parse_wham_json(&denied_json)?);
    if !matches!(
        hud3,
        UsageHudState::Denied {
            reached_type: RateLimitReachedType::Plus,
            ..
        }
    ) || ms3 != Some(UsageMilestone::Denied)
    {
        return Err(format!("expected Denied(Plus), got {hud3:?} {ms3:?}"));
    }

    let blockers = evaluate_readiness(&ReadinessInput {
        os_major_version: Some(15),
        min_os_major: Some(26),
        accessibility_granted: false,
        screen_recording_granted: true,
        microphone_granted: false,
        require_microphone: true,
        network_unrestricted: false,
        has_credentials: true,
        account_matches: true,
        feature_enabled: false,
        usage_state: hud3,
    })
    .err()
    .unwrap_or_default();
    if !blockers.contains(&ReadinessBlocker::OsVersionUnsupported {
        current: 15,
        minimum: 26,
    }) || !blockers.contains(&ReadinessBlocker::AccessibilityMissing)
        || !blockers.contains(&ReadinessBlocker::MicrophoneMissing)
        || !blockers.contains(&ReadinessBlocker::NetworkRestricted)
        || !blockers.contains(&ReadinessBlocker::FeatureDisabled)
    {
        return Err(format!("readiness blockers incomplete: {blockers:?}"));
    }
    let ready = evaluate_readiness(&ReadinessInput {
        os_major_version: Some(26),
        min_os_major: Some(26),
        accessibility_granted: true,
        screen_recording_granted: true,
        microphone_granted: true,
        require_microphone: true,
        network_unrestricted: true,
        has_credentials: true,
        account_matches: true,
        feature_enabled: true,
        usage_state: UsageHudState::Healthy,
    });
    if ready.is_err() {
        return Err(format!("healthy readiness rejected: {ready:?}"));
    }
    let m_len = monitor.milestones().len() as u64 + rng.range(1, 5);
    *digest = fnv(*digest, &m_len.to_le_bytes());
    Ok(())
}

