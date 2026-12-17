use std::{ops::Range, process::ExitCode, sync::Arc};

use nanocode_computer::{
    App, Button, Leases,
    ax_diff::{AxDiffEngine, AxNode},
    session::{
        AdmitOutcome, ClipboardGuard, HandoffAdmission, HandoffMode, InkAction, LiveHud, LiveStep,
        SidebandCommand, is_supported_annotation_kind, parse_ink_commands,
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
    transceiver::{
        ANSWER_MAX_BYTES, AnswerPayload, AxisValue, CALL_LIFETIME_MS, CODEX_OAUTH_CLIENT_ID,
        ClientEvent, CloseReason, CommandOp, CommandResultItem, DATA_CHANNEL_ID,
        DATA_CHANNEL_LABEL, DATA_CHANNEL_NEGOTIATED, DEFAULT_SIGNALING_URL, DesktopAction,
        DesktopActuator, EVENT_MAX_BYTES, EncodedFrame, HANDSHAKE_TIMEOUT_MS, HOLD_WATCHDOG_MS,
        INPUT_TEXT_MAX_BYTES, InkStrokeRequest, OfferBuilder, OfferConfig, Platform,
        ReasoningEffort, ScreenGeometry, ServerEvent, SessionEffect, SessionLifecycle,
        SkydiveCommand, SkydiveDriver, StreamingCommandDecoder, TransceiverError,
        TransceiverSession, build_oauth_refresh_body, build_offer_headers, capture_size,
        categorize_signaling_error, decode_answer_payload, decode_server_event,
        encode_client_event, encode_offer_payload, extract_stime_sei, inject_stime_sei,
        parse_ink_stroke, resolve_signaling_url, skydive_command_batch_json_schema,
        validate_h264_only_sdp,
    },
    usage::{
        PlanType, RateLimitReachedType, ReadinessBlocker, ReadinessInput, UsageHudState,
        UsageMilestone, UsageMonitor, UsageSnapshot, evaluate_readiness,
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
    let second = cache.resolve_app(
        pid,
        |_| true,
        |_| {
            loads += 1;
            Err("should have hit cache".into())
        },
    )?;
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
        flow.offer(make_frame(
            7,
            step,
            now_ms + step * 16,
            &format!("burst-{step}"),
        ));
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
    let wav = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00".to_vec();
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
        return Err(
            "audio fallback did not emit transcript when endpoint omits input_audio".into(),
        );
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
        AdmitOutcome::Accepted {
            mode: HandoffMode::Start,
            ..
        } => {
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
        AdmitOutcome::Accepted {
            mode: HandoffMode::Steer,
            ..
        } => {
            stats.sideband_handoffs += 1;
        }
        other => {
            return Err(format!(
                "expected active handoff to upgrade to Steer, got {other:?}"
            ));
        }
    }

    admission.retire("focus_misalignment");
    match admission.admit(&id3, &gate) {
        AdmitOutcome::Retired(_) => {
            stats.sideband_retired_blocked += 1;
        }
        other => {
            return Err(format!(
                "retired sideband session admitted handoff: {other:?}"
            ));
        }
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
    run_sky_ax_and_settle_phase(&mut rng, &mut digest)?;
    run_repl_interrupt_phase(&mut rng, &mut digest)?;
    run_ink_dsl_and_fuzz_phase(&mut rng, &mut digest)?;
    run_quiet_guard_phase(&mut rng, &mut digest)?;
    run_transceiver_protocol_phase(&mut rng, &mut digest)?;
    run_sdk_phase(&mut Rng::derive(seed, "skydive-sdk"), &mut digest)
        .map_err(|error| error.to_string())?;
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

fn run_hand_integration_phase(rng: &mut Rng, now_ms: u64, digest: &mut u64) -> Result<(), String> {
    if !DesktopMode::ObserveOnly.permits("observe")
        || !DesktopMode::ObserveOnly.permits("scroll")
        || !DesktopMode::ObserveOnly.permits("turn_ended")
    {
        return Err("ObserveOnly mode blocked a permitted read/scroll action".into());
    }
    for blocked in [
        "click",
        "drag",
        "press_key",
        "type_text",
        "paste",
        "launch_app",
        "run_steps",
    ] {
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
    let typed_line = step_line("type_text", "Notes", &serde_json::json!({"text": secret}));
    let pasted_line = step_line("paste", "Notes", &serde_json::json!({"text": secret}));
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
        return Err(format!(
            "first AX observation must emit full tree: {first:?}"
        ));
    }
    let unchanged = engine.update(pid, nodes.clone(), false);
    if !unchanged.is_diff || unchanged.changed {
        return Err(format!(
            "identical AX observation must emit unchanged diff: {unchanged:?}"
        ));
    }
    let target_idx = rng.range(0, count as u64 - 1) as usize;
    nodes[target_idx].value = format!("edited-{}", rng.range(10, 999));
    let modified = engine.update(pid, nodes.clone(), false);
    if !modified.is_diff
        || !modified.changed
        || modified.modified != 1
        || modified.added != 0
        || modified.removed != 0
    {
        return Err(format!(
            "AXDiffEngine did not emit exact 1-node delta: {modified:?}"
        ));
    }
    if engine.lookup(pid, target_idx).map(|n| n.value.as_str())
        != Some(nodes[target_idx].value.as_str())
    {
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

    for key_act in [
        "press_key",
        "type_text",
        "paste",
        "set_value",
        "select_text",
    ] {
        let wait = settle_budget_for_action(key_act);
        if wait > 120 {
            return Err(format!(
                "keyboard/AX action {key_act} used slow settle budget {wait}ms"
            ));
        }
        *digest = fnv(*digest, &wait.to_le_bytes());
    }
    for ptr_act in ["click", "drag", "scroll", "perform_secondary_action"] {
        let wait = settle_budget_for_action(ptr_act);
        if wait > 260 {
            return Err(format!(
                "pointer action {ptr_act} used slow settle budget {wait}ms"
            ));
        }
        *digest = fnv(*digest, &wait.to_le_bytes());
    }
    *digest = fnv(*digest, &(modified.modified as u64).to_le_bytes());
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
    if executed != interrupt_at + 1 || repl_should_abort(&gate) != Some(reason) {
        return Err(format!(
            "JS REPL executed {executed} calls after interrupt at step {interrupt_at} (expected zero post-interrupt dispatch)"
        ));
    }
    *digest = fnv(*digest, &(executed as u64).to_le_bytes());
    Ok(())
}

fn check_ink_annotation_invariants(
    ann: &nanocode_computer::session::ScreenAnnotation,
) -> Result<(), String> {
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
        if !px.is_finite()
            || !py.is_finite()
            || !(0.0..=1.0).contains(&px)
            || !(0.0..=1.0).contains(&py)
        {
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
                    return Err(format!(
                        "polyline expected 3 points, got {}",
                        ann.points.len()
                    ));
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

    let bad_script =
        "line NaN,0.1,0.2,0.3\ncircle 0.5,inf,0.1\nrect -inf,0,1,1\npolyline 0.1,0.2\n";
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
        "platter",
        "label",
        "line",
        "arrow",
        "polyline",
        "pen",
        "circle",
        "rect",
        "erase",
        "clear",
        "0.25,0.75",
        "-9.5,4.2,1.5,0.5",
        "0.5,0.5,0.2",
        "NaN,0.1",
        "inf,-inf",
        "1e309,0",
        "tint",
        "fill",
        "radius",
        "width",
        "size",
        "id",
        "#ff00aa",
        ":",
        "[[sf:bolt.fill]]",
        ";\n",
        "sky.click({x:1});",
        "π✓🚀",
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

    *digest = fnv(
        *digest,
        &(click_wait + ptr_wait + kb_wait + default_delay).to_le_bytes(),
    );
    Ok(())
}

fn run_transceiver_protocol_phase(rng: &mut Rng, digest: &mut u64) -> Result<(), String> {
    if DEFAULT_SIGNALING_URL != "https://chatgpt.com/realtime/sd"
        || DATA_CHANNEL_ID != 0
        || !DATA_CHANNEL_NEGOTIATED
        || !DATA_CHANNEL_LABEL.is_empty()
    {
        return Err("Joyride transceiver constants mismatch".into());
    }
    let url = resolve_signaling_url(DEFAULT_SIGNALING_URL).map_err(|e| e.to_string())?;
    if url != "https://chatgpt.com/realtime/sd" {
        return Err(format!("resolved signaling URL mismatch: {url}"));
    }
    let stripped = resolve_signaling_url("https://chatgpt.com/realtime/sd?foo=bar#frag")
        .map_err(|e| e.to_string())?;
    if stripped != "https://chatgpt.com/realtime/sd" {
        return Err(format!(
            "signaling URL did not strip query/fragment: {stripped}"
        ));
    }
    if resolve_signaling_url("http://insecure.local/realtime/sd").is_ok()
        || resolve_signaling_url("https+skydive-v1://chatgpt.com/realtime/sd").is_ok()
    {
        return Err("non-HTTPS signaling URL was accepted".into());
    }
    if build_offer_headers("Bearer tok").is_ok() {
        return Err("token with Bearer prefix was accepted".into());
    }
    let headers = build_offer_headers("raw_tok_123").map_err(|e| e.to_string())?;
    if headers.len() != 3
        || !headers
            .iter()
            .any(|(k, v)| k == "Authorization" && v == "Bearer raw_tok_123")
        || !headers
            .iter()
            .any(|(k, v)| k == "Content-Type" && v == "application/json")
        || headers
            .iter()
            .any(|(k, _)| k == "ChatGPT-Account-ID" || k == "X-Skydive-Preview")
    {
        return Err(format!("offer headers violated Joyride spec: {headers:?}"));
    }
    let refresh_body = build_oauth_refresh_body("rt_abc+123/=");
    if !refresh_body.contains("grant_type=refresh_token")
        || !refresh_body.contains(CODEX_OAUTH_CLIENT_ID)
        || !refresh_body.contains("rt_abc%2B123%2F%3D")
    {
        return Err(format!("OAuth refresh body invalid: {refresh_body}"));
    }

    let h264_sdp = "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\na=rtpmap:96 H264/90000\r\n";
    validate_h264_only_sdp(h264_sdp).map_err(|e| e.to_string())?;
    let vp8_sdp = "v=0\r\nm=video 9 UDP/TLS/RTP/SAVPF 96 97\r\na=rtpmap:96 H264/90000\r\na=rtpmap:97 VP8/90000\r\n";
    if validate_h264_only_sdp(vp8_sdp).is_ok() {
        return Err("non-H264 video codec was accepted in offer SDP".into());
    }

    let cfg = OfferConfig {
        platform: Platform::Macos,
        reasoning_effort: ReasoningEffort::Low,
        drawing_supported: true,
        command_extensions: vec!["hangup".into()],
        input: Vec::new(),
    };
    let offer = encode_offer_payload(h264_sdp, &cfg).map_err(|e| e.to_string())?;
    let offer_val: serde_json::Value = serde_json::from_str(&offer).map_err(|e| e.to_string())?;
    if offer_val["session"]["type"] != "skydive"
        || offer_val["session"]["computer"]["platform"] != "macos"
        || offer_val["session"]["computer"]["reasoning_effort"] != "low"
        || offer_val["session"]["computer"]["timing"]["sleep_mode"] != "relative"
        || offer_val["session"]["computer"]["timing"]["client_monotonic"] != true
        || offer_val["session"]["computer"]["timing"]["client_action_freshness"] != true
        || offer_val["transport"]["type"] != "webrtc"
        || offer_val["transport"]["dcid"] != 0
        || offer_val["session"].get("model").is_some()
    {
        return Err(format!(
            "offer JSON violated Joyride /realtime/sd schema: {offer_val}"
        ));
    }

    let cat403 = categorize_signaling_error(403, Some(br#"{"error":{"code":"forbidden"}}"#));
    let cat400_ent = categorize_signaling_error(400, Some(b"Skydive access required"));
    let cat401 = categorize_signaling_error(401, None);
    if !cat403.access_denied || !cat400_ent.access_denied || cat401.access_denied {
        return Err("signaling error categorization mismatch".into());
    }

    let oversized_answer = "x".repeat(ANSWER_MAX_BYTES + 1);
    if decode_answer_payload(&oversized_answer).is_ok() {
        return Err("oversized signaling answer was accepted".into());
    }
    let answer_json = serde_json::json!({
        "session": {"id": "sess_joy_1"},
        "transport": {"type": "webrtc", "dcid": 0, "sdp": h264_sdp},
    })
    .to_string();
    let answer = decode_answer_payload(&answer_json).map_err(|e| e.to_string())?;
    if answer.session_id != "sess_joy_1" {
        return Err("answer session_id mismatch".into());
    }

    let sample_idr = [
        0x00, 0x00, 0x00, 0x01, 0x67, 0x42, 0x00, 0x1e, 0x00, 0x00, 0x00, 0x01, 0x68, 0xce, 0x3c,
        0x80, 0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00,
    ];
    let ntp_ms = 3_999_000_000_000_u64 + rng.below(10_000);
    let elapsed_us = 12_345_678_i64 + rng.below(5_000) as i64;
    let timed = inject_stime_sei(&sample_idr, ntp_ms, elapsed_us).map_err(|e| e.to_string())?;
    let Some((got_ntp, got_elapsed)) = extract_stime_sei(&timed) else {
        return Err("STIME v3 SEI failed round-trip extraction".into());
    };
    if got_ntp.abs_diff(ntp_ms) > 1 || got_elapsed != elapsed_us {
        return Err(format!(
            "STIME v3 SEI values corrupted: got ({got_ntp}, {got_elapsed}) vs ({ntp_ms}, {elapsed_us})"
        ));
    }

    let sess = TransceiverSession::new();
    sess.begin_handshake(&answer, 1_000);
    let wrong_created = ServerEvent::SessionCreated {
        session_id: "sess_wrong".into(),
    };
    if sess.on_server_event(wrong_created, 1_100).is_ok() {
        return Err("mismatched session.created id was accepted".into());
    }
    let effects = sess
        .on_server_event(
            ServerEvent::SessionCreated {
                session_id: "sess_joy_1".into(),
            },
            1_200,
        )
        .map_err(|e| e.to_string())?;
    if sess.lifecycle() != SessionLifecycle::Active
        || !effects.contains(&SessionEffect::ActivateMedia)
    {
        return Err("session.created did not activate media".into());
    }

    let win1 = sess.current_input_window();
    sess.record_encoded_frame(EncodedFrame {
        input_window: win1,
        capture_ntp_ms: ntp_ms,
        width: 1440,
        height: 900,
    });
    if !sess.is_frame_fresh(ntp_ms) {
        return Err("current window frame reported stale".into());
    }

    let batch1_json = serde_json::json!({
        "type": "computer.commands",
        "batch_seq": 1,
        "updates": [
            {
                "op": "ready",
                "command_id": "cmd_1",
                "input_video_capture_ntp_ms": ntp_ms,
                "command": {"type": "computer.move", "x": {"absolute": 420}, "y": {"absolute": 300}}
            },
            {
                "op": "ready",
                "command_id": "cmd_2",
                "input_video_capture_ntp_ms": ntp_ms,
                "command": {"type": "computer.hold", "key": "shift"}
            }
        ]
    })
    .to_string();
    let ev1 = decode_server_event(&batch1_json).map_err(|e| e.to_string())?;
    let eff1 = sess
        .on_server_event(ev1, 1_500)
        .map_err(|e| e.to_string())?;
    let executed_count = eff1
        .iter()
        .filter(|e| matches!(e, SessionEffect::ExecuteCommand { .. }))
        .count();
    if executed_count != 2 {
        return Err(format!(
            "expected 2 executed commands, got {executed_count}"
        ));
    }

    let dup_batch = decode_server_event(&batch1_json).map_err(|e| e.to_string())?;
    if sess.on_server_event(dup_batch, 1_600).is_ok() {
        return Err("non-monotonic batch_seq was accepted".into());
    }

    let hold_watchdog = sess.tick_watchdogs(1_500 + HOLD_WATCHDOG_MS);
    if !hold_watchdog.contains(&SessionEffect::ReleaseAllHolds) {
        return Err("hold watchdog did not release held modifier".into());
    }

    let _win2 = sess.advance_input_window();
    let stale_batch_json = serde_json::json!({
        "type": "computer.commands",
        "batch_seq": 2,
        "updates": [
            {
                "op": "ready",
                "command_id": "cmd_stale",
                "input_video_capture_ntp_ms": ntp_ms,
                "command": {"type": "computer.click", "button": "left", "x": 100.0, "y": 100.0}
            }
        ]
    })
    .to_string();
    let stale_ev = decode_server_event(&stale_batch_json).map_err(|e| e.to_string())?;
    let stale_eff = sess
        .on_server_event(stale_ev, 2_000)
        .map_err(|e| e.to_string())?;
    let has_stale_skip = stale_eff.iter().any(|e| {
        matches!(
            e,
            SessionEffect::SendClientEvent(ClientEvent::CommandResults { results, .. })
                if results.iter().any(|r| r.command_id == "cmd_stale" && r.status == "skipped" && r.code.as_deref() == Some("stale_context"))
        )
    });
    if !has_stale_skip {
        return Err("stale_context frame command was not skipped".into());
    }

    let tool_ev = decode_server_event(r#"{"type":"tool.call","call_id":"tc_1"}"#)
        .map_err(|e| e.to_string())?;
    let tool_eff = sess
        .on_server_event(tool_ev, 2_100)
        .map_err(|e| e.to_string())?;
    let refused_tool = tool_eff.iter().any(|e| {
        matches!(
            e,
            SessionEffect::SendClientEvent(ClientEvent::ToolResultSubmit { call_id, status, .. })
                if call_id == "tc_1" && status == "error"
        )
    });
    if !refused_tool {
        return Err("tool.call was not refused".into());
    }

    let stop_batch = decode_server_event(
        r#"{"type":"computer.commands","batch_seq":3,"updates":[{"op":"ready","command_id":"cmd_stop","command":{"type":"computer.stop"}}]}"#,
    )
    .map_err(|e| e.to_string())?;
    let stop_eff = sess
        .on_server_event(stop_batch, 2_200)
        .map_err(|e| e.to_string())?;
    if !stop_eff.contains(&SessionEffect::TurnReset) || sess.lifecycle() != SessionLifecycle::Active
    {
        return Err("computer.stop must reset turn while keeping session active".into());
    }

    let hangup_batch = decode_server_event(
        r#"{"type":"computer.commands","batch_seq":4,"updates":[{"op":"ready","command_id":"cmd_bye","command":{"type":"computer.hangup"}}]}"#,
    )
    .map_err(|e| e.to_string())?;
    let hangup_eff = sess
        .on_server_event(hangup_batch, 2_300)
        .map_err(|e| e.to_string())?;
    if sess.lifecycle() != SessionLifecycle::Closed
        || !hangup_eff.contains(&SessionEffect::Closed(CloseReason::Hangup))
    {
        return Err("computer.hangup did not close session".into());
    }

    let expired_sess = TransceiverSession::new();
    expired_sess.begin_handshake(&answer, 5_000);
    let hs_timeout = expired_sess.tick_watchdogs(5_000 + HANDSHAKE_TIMEOUT_MS);
    if !hs_timeout.contains(&SessionEffect::Closed(CloseReason::Expired)) {
        return Err("handshake timeout did not close session".into());
    }

    let long_sess = TransceiverSession::new();
    long_sess.begin_handshake(&answer, 1_000);
    let _ = long_sess.on_server_event(
        ServerEvent::SessionCreated {
            session_id: "sess_joy_1".into(),
        },
        1_100,
    );
    let life_timeout = long_sess.tick_watchdogs(1_100 + CALL_LIFETIME_MS);
    if !life_timeout.contains(&SessionEffect::Closed(CloseReason::Expired)) {
        return Err("call lifetime watchdog did not close session".into());
    }

    let stroke_pts = ["10,20".to_owned(), "100,200".to_owned()];
    let stroke = parse_ink_stroke(&InkStrokeRequest {
        tool: "pen",
        points: &stroke_pts,
        text: None,
        color: Some("blue"),
        gesture: Some("stroke"),
        size: Some(4.0),
        frame_width: 1440,
        frame_height: 900,
    })
    .map_err(|e| e.to_string())?;
    if stroke.points.len() != 2 {
        return Err("parse_ink_stroke failed".into());
    }

    let oversized_input = "a".repeat(INPUT_TEXT_MAX_BYTES + 1);
    if encode_client_event(&ClientEvent::InputTextAppend {
        event_id: "e1".into(),
        submission_id: "s1".into(),
        text: oversized_input,
    })
    .is_ok()
    {
        return Err("oversized input.text.append was accepted".into());
    }
    let oversized_srv = " ".repeat(EVENT_MAX_BYTES + 1);
    if decode_server_event(&oversized_srv).is_ok() {
        return Err("oversized server event was accepted".into());
    }
    let axis = AxisValue {
        absolute: None,
        relative: Some(-5),
    };
    if axis.resolve(Some(20)).map_err(|e| e.to_string())? != 15 {
        return Err("relative axis resolution failed".into());
    }
    let cmd_check = CommandOp::parse("ready");
    let res_item = CommandResultItem {
        command_id: "c1".into(),
        status: "succeeded".into(),
        code: None,
    };
    let encoded_res = encode_client_event(&ClientEvent::CommandResults {
        event_id: "e2".into(),
        results: vec![res_item],
        held_modifiers: Vec::new(),
    })
    .map_err(|e| e.to_string())?;
    if cmd_check != Some(CommandOp::Ready) || !encoded_res.contains("computer.command.results") {
        return Err("command results encoding failed".into());
    }
    if matches!(
        sess.on_server_event(
            ServerEvent::Error {
                code: Some("forbidden".into()),
                message: Some("Skydive access required".into()),
            },
            3_000,
        ),
        Ok(_)
    ) {
        return Err("service error did not fail".into());
    }
    let _ = std::mem::discriminant(&SkydiveCommand::Stop);
    let _ = std::mem::discriminant(&TransceiverError::AccessDenied(String::new()));

    *digest = fnv(*digest, &got_ntp.to_le_bytes());
    *digest = fnv(*digest, &got_elapsed.to_le_bytes());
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
    if !matches!(
        hud1,
        UsageHudState::Warning {
            used_percent: 85,
            ..
        }
    ) || ms1 != Some(UsageMilestone::NoticeShown)
    {
        return Err(format!(
            "expected Warning + NoticeShown, got {hud1:?} {ms1:?}"
        ));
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

fn sdk_check(ok: bool, message: &str) -> Result<(), TransceiverError> {
    if ok {
        Ok(())
    } else {
        Err(TransceiverError::InvalidEvent(message.into()))
    }
}

fn run_sdk_phase(rng: &mut Rng, digest: &mut u64) -> Result<(), TransceiverError> {
    let geometry = ScreenGeometry::new(1440.0, 900.0, 2.0, 960, 600)?;
    sdk_check(
        geometry.map_frame_point(480.0, 300.0)? == (720.0, 450.0)
            && geometry.map_frame_point(960.0, 0.0).is_err()
            && geometry.map_frame_point(0.0, 600.0).is_err()
            && geometry.map_frame_point(-1.0, 0.0).is_err()
            && geometry.map_frame_point(0.0, f64::NAN).is_err(),
        "Invalid frame mapping",
    )?;
    for invalid in [f64::INFINITY, f64::NAN, -1.0, 0.0] {
        sdk_check(
            ScreenGeometry::new(invalid, 1.0, 1.0, 1, 1).is_err()
                && ScreenGeometry::new(1.0, invalid, 1.0, 1, 1).is_err()
                && ScreenGeometry::new(1.0, 1.0, invalid, 1, 1).is_err(),
            "Invalid geometry accepted",
        )?;
    }
    sdk_check(
        ScreenGeometry::new(1.0, 1.0, 1.0, 0, 1).is_err()
            && capture_size(0, 200).is_err()
            && capture_size(1921, 1081)? == (1918, 1080)
            && capture_size(3840, 2160)? == (1920, 1080)
            && capture_size(1025, 769)? == (1024, 768)
            && Platform::Android.capture_size(1080, 2426)? == (540, 1212),
        "Capture budget or rounding changed",
    )?;
    sdk_offer()?;
    sdk_schema()?;
    sdk_stream(rng, digest)?;
    sdk_driver(geometry, digest)?;
    for time in [0, 1, 999, 1000, 4_294_967_295_999] {
        let frame = [0, 0, 1, 6, 7, 0, 0, 1, 1, 20];
        let timed = inject_stime_sei(&frame, time, i64::MIN)?;
        sdk_check(
            timed.starts_with(&[0, 0, 1, 6, 7, 0, 0, 0, 1, 6])
                && timed.ends_with(&[0, 0, 1, 1, 20])
                && extract_stime_sei(&timed) == Some((time, i64::MIN)),
            "STIME escaping, position or NTP conversion changed",
        )?;
    }
    sdk_check(
        inject_stime_sei(&[0, 0, 1, 7], 0, 0).is_err()
            && extract_stime_sei(&[0, 0, 1, 6, 5, 40]).is_none(),
        "Malformed STIME accepted",
    )
}

fn sdk_offer() -> Result<(), TransceiverError> {
    let sdp =
        "v=0\r\nm=video 9 RTP/AVP 96 97\r\na=rtpmap:96 H264/90000\r\na=rtpmap:97 rtx/90000\r\n";
    let offer = OfferBuilder::new("token", sdp)
        .platform(Platform::Android)
        .reasoning_effort(ReasoningEffort::High)
        .drawing_supported(false)
        .instruction("Open Notes")
        .build()?;
    let json: serde_json::Value = serde_json::from_str(offer.body())
        .map_err(|error| TransceiverError::InvalidJson(error.to_string()))?;
    let computer = &json["session"]["computer"];
    sdk_check(
        offer.url() == DEFAULT_SIGNALING_URL
            && offer.headers() == build_offer_headers("token")?
            && computer["platform"] == "android"
            && computer["reasoning_effort"] == "high"
            && computer["drawing"]["supported"] == false
            && json["transport"]["sdp"] == sdp
            && json["session"]["input"][0]["content"][0]["text"] == "Open Notes",
        "Offer builder changed wire fields",
    )?;
    sdk_check(
        OfferBuilder::new("Bearer token", sdp).build().is_err()
            && OfferBuilder::new("token", &sdp.replace("rtx", "VP8"))
                .build()
                .is_err()
            && OfferBuilder::new("token", &sdp.replace("96 97", "96 97 98"))
                .build()
                .is_err()
            && OfferBuilder::new("token", sdp)
                .instruction("  ")
                .build()
                .is_err(),
        "Invalid SDP, credentials or instruction accepted",
    )
}

fn sdk_schema() -> Result<(), TransceiverError> {
    let schema = skydive_command_batch_json_schema();
    let mut stack = vec![&schema];
    while let Some(node) = stack.pop() {
        if node["type"] == "object" {
            let fields = node["properties"]
                .as_object()
                .ok_or_else(|| TransceiverError::InvalidEvent("Missing properties".into()))?;
            sdk_check(
                node["additionalProperties"] == false
                    && node["required"].as_array().is_some_and(|keys| {
                        keys.len() == fields.len()
                            && fields
                                .keys()
                                .all(|key| keys.iter().any(|item| item == key.as_str()))
                    }),
                "Schema allows extra or missing keys",
            )?;
            stack.extend(fields.values());
        }
        if let Some(items) = node.get("items") {
            stack.push(items);
        }
        if let Some(variants) = node["anyOf"].as_array() {
            stack.extend(variants);
        }
    }
    let kinds = [
        "move",
        "click",
        "double_click",
        "drag",
        "release",
        "scroll",
        "hold",
        "press",
        "hotkey",
        "text",
        "sleep",
        "ink",
        "annotations.clear",
        "label",
        "stop",
        "hangup",
    ];
    let variants = schema["properties"]["commands"]["items"]["anyOf"]
        .as_array()
        .ok_or_else(|| TransceiverError::InvalidEvent("No command schema".into()))?;
    sdk_check(
        variants.len() == kinds.len()
            && kinds.iter().all(|name| {
                variants.iter().any(|entry| {
                    entry["properties"]["type"]["enum"][0] == format!("computer.{name}")
                })
            }),
        "Missing structured command",
    )
}

fn sdk_stream(rng: &mut Rng, digest: &mut u64) -> Result<(), TransceiverError> {
    let text = r#"{"type":"computer.text","text":"🪂 } { \"雪\" \\"}"#;
    let movement = r#"{"type":"computer.move","x":{"relative":-3},"y":{"absolute":40}}"#;
    let expected = [
        SkydiveCommand::Text("🪂 } { \"雪\" \\".into()),
        SkydiveCommand::Move {
            x: AxisValue {
                absolute: None,
                relative: Some(-3),
            },
            y: AxisValue {
                absolute: Some(40),
                relative: None,
            },
        },
    ];
    for raw in [
        format!("{text}\r\n{movement}\n"),
        format!("[{text},{movement}]"),
        format!("{{ \"commands\" : [{text}, {movement}]}}"),
    ] {
        for chunk in [1, rng.pick(16) + 1, raw.len()] {
            let mut decoder = StreamingCommandDecoder::new();
            let mut got = Vec::new();
            let mut bytes = raw.as_bytes();
            let first = raw
                .find(text)
                .ok_or_else(|| TransceiverError::InvalidEvent("fixture".into()))?
                + text.len();
            while !bytes.is_empty() {
                let step = if chunk == 1 || chunk == raw.len() {
                    chunk
                } else {
                    rng.pick(chunk) + 1
                };
                let (delta, tail) = bytes.split_at(bytes.len().min(step));
                decoder.push(delta, |cmd| {
                    got.push(cmd);
                    Ok(())
                })?;
                bytes = tail;
                sdk_check(
                    (raw.len() - bytes.len() >= first) == !got.is_empty(),
                    "Decoder delayed command or emitted before closing brace",
                )?;
            }
            decoder.finish()?;
            sdk_check(got == expected, "Split command changed")?;
            *digest = fnv(*digest, raw.as_bytes());
        }
    }
    sdk_bad_streams()
}

fn sdk_bad_streams() -> Result<(), TransceiverError> {
    for bad in [
        b"[".as_slice(),
        b"{}",
        b"[{}]",
        b"[1]",
        br#"{"type":"computer.click","x":"bad","y":"bad"}"#,
        br#"{"type":"computer.move","x":{"absolute":1,"relative":1},"y":3}"#,
        br#"{"type":"computer.sleep","ms":-1}"#,
        br#"{"type":"computer.press","key":"X","character":"Y"}"#,
        br#"{"type":"computer.ink","tool":"pen","points":[true]}"#,
        b"{\"type\":\"computer.stop\"}{}",
        b"{\"type\":\"computer.text\",\"text\":\"\xff\"}",
        b"[{\"type\":\"computer.stop\"},]",
    ] {
        let mut decoder = StreamingCommandDecoder::new();
        sdk_check(
            decoder.push(bad, |_| Ok(())).is_err() || decoder.finish().is_err(),
            "Invalid JSON stream accepted",
        )?;
    }
    let mut decoder = StreamingCommandDecoder::new();
    decoder.push(b"{", |_| Ok(()))?;
    sdk_check(
        matches!(
            decoder.push(&vec![b' '; EVENT_MAX_BYTES], |_| Ok(())),
            Err(TransceiverError::Oversized { .. })
        ),
        "Command buffer unbounded",
    )
}

#[derive(Default)]
struct MockActuator {
    log: Vec<&'static str>,
}

impl DesktopActuator for MockActuator {
    fn perform(&mut self, action: DesktopAction<'_>) -> Result<(), TransceiverError> {
        self.log.push(match action {
            DesktopAction::ActivateMedia => "active",
            DesktopAction::Move {
                point: (150.0, 75.0),
                drag: None,
            } => "move",
            DesktopAction::Move {
                point: (153.0, 72.0),
                drag: Some(Button::Left),
            } => "drag",
            DesktopAction::Click {
                point: (153.0, 72.0),
                count: 1,
                second_tap: false,
                ..
            } => "click",
            DesktopAction::Click {
                point: (153.0, 72.0),
                count: 1,
                second_tap: true,
                ..
            } => "tap",
            DesktopAction::Click {
                point: (153.0, 72.0),
                count: 2,
                ..
            } => "double",
            DesktopAction::Hold("shift") => "shift",
            DesktopAction::Hold("ctrl") => {
                return Err(TransceiverError::Disconnected("mock".into()));
            }
            DesktopAction::DragStart {
                point: (150.0, 75.0),
                button: Button::Left,
            } => "down",
            DesktopAction::Release {
                key: None,
                button: Some(Button::Left),
            } => "up",
            DesktopAction::Release {
                key: Some("shift"),
                button: None,
            } => "unshift",
            DesktopAction::Scroll {
                point: (153.0, 72.0),
                dx: -1,
                dy: 4,
            } => "scroll",
            DesktopAction::PressKey("Return") => "return",
            DesktopAction::PressCharacter("é") => "character",
            DesktopAction::Hotkey("copy") => "copy",
            DesktopAction::Text("only once") => "text",
            DesktopAction::Sleep { ms: 15 } => "sleep",
            DesktopAction::Ink { points, .. } if points == [(15.0, 30.0)] => "ink",
            DesktopAction::ClearAnnotations => "clear",
            DesktopAction::Label("Ready") => "label",
            DesktopAction::TurnReset => "reset",
            DesktopAction::ReleaseAllHolds => "release",
            DesktopAction::Closed(CloseReason::Hangup) => "hangup",
            _ => {
                return Err(TransceiverError::InvalidCommand(
                    "Unexpected actuator action".into(),
                ));
            }
        });
        Ok(())
    }
}

fn sdk_batch(
    seq: u64,
    stamp: u64,
    commands: &[serde_json::Value],
) -> Result<ServerEvent, TransceiverError> {
    let updates = commands.iter().enumerate().map(|(i,cmd)| serde_json::json!({
        "op":"ready","command_id":format!("c{i}"),"input_video_capture_ntp_ms":stamp,"command":cmd
    })).collect::<Vec<_>>();
    decode_server_event(
        &serde_json::json!({
            "type":"computer.commands","batch_seq":seq,"updates":updates
        })
        .to_string(),
    )
}

fn sdk_driver(geometry: ScreenGeometry, digest: &mut u64) -> Result<(), TransceiverError> {
    use serde_json::json;
    let mut driver = SkydiveDriver::new(MockActuator::default(), geometry);
    let answer = AnswerPayload {
        session_id: "sdk".into(),
        transport_type: "webrtc".into(),
        sdp: "v=0".into(),
    };
    driver.begin_handshake(&answer, 0)?;
    driver.on_server_event(
        ServerEvent::SessionCreated {
            session_id: "sdk".into(),
        },
        1,
    )?;
    driver.record_frame(90);
    let batch = sdk_batch(
        1,
        90,
        &[
            json!({"type":"computer.move","x":100,"y":50}),
            json!({"type":"computer.hold","key":"shift"}),
            json!({"type":"computer.drag","button":"left"}),
            json!({"type":"computer.move","x":{"relative":2},"y":{"relative":-2}}),
            json!({"type":"computer.release","button":"left"}),
            json!({"type":"computer.hold","key":"ctrl"}),
            json!({"type":"computer.click"}),
            json!({"type":"computer.click"}),
            json!({"type":"computer.double_click"}),
            json!({"type":"computer.scroll","dx":-1,"dy":4}),
            json!({"type":"computer.scroll","dx":-1,"dy":4}),
        ],
    )?;
    let events = driver.on_server_event(batch.clone(), 5)?;
    sdk_check(
        driver.on_server_event(batch, 6).is_err(),
        "Duplicate batch executed",
    )?;
    sdk_results(&driver, &events, digest)?;
    sdk_controls(&mut driver)?;
    sdk_resize(&mut driver)
}

fn sdk_results(
    driver: &SkydiveDriver<MockActuator>,
    events: &[ClientEvent],
    digest: &mut u64,
) -> Result<(), TransceiverError> {
    let [
        event @ ClientEvent::CommandResults {
            results,
            held_modifiers,
            ..
        },
    ] = events
    else {
        return Err(TransceiverError::InvalidEvent(
            "Missing command results".into(),
        ));
    };
    sdk_check(
        held_modifiers == &["shift"]
            && results.len() == 11
            && results.iter().enumerate().all(|(index, result)| {
                result.command_id == format!("c{index}")
                    && match index {
                        5 => {
                            result.status == "failed"
                                && result.code.as_deref() == Some("execution_failed")
                        }
                        10 => {
                            result.status == "skipped"
                                && result.code.as_deref() == Some("stale_context")
                        }
                        _ => result.status == "succeeded" && result.code.is_none(),
                    }
            }),
        "Incorrect physical acknowledgements",
    )?;
    sdk_check(
        driver.actuator().log
            == [
                "active", "move", "shift", "down", "drag", "up", "click", "tap", "double", "scroll",
            ],
        "Gesture order or coordinate transformation changed",
    )?;
    let encoded = encode_client_event(event)?;
    let wire: serde_json::Value = serde_json::from_str(&encoded)
        .map_err(|error| TransceiverError::InvalidJson(error.to_string()))?;
    sdk_check(
        wire["type"] == "computer.command.results"
            && wire["held_modifiers"][0] == "shift"
            && wire["results"][0].get("code").is_none()
            && wire["results"][5]["status"] == "failed"
            && wire["results"][10]["code"] == "stale_context",
        "Encoded results changed",
    )?;
    *digest = fnv(*digest, encoded.as_bytes());
    Ok(())
}

fn sdk_controls(driver: &mut SkydiveDriver<MockActuator>) -> Result<(), TransceiverError> {
    use serde_json::json;
    let batch = sdk_batch(
        2,
        90,
        &[
            json!({"type":"computer.release","key":"shift"}),
            json!({"type":"computer.press","key":"Return"}),
            json!({"type":"computer.press","character":"é"}),
            json!({"type":"computer.hotkey","name":"copy"}),
            json!({"type":"computer.text","text":"only once"}),
            json!({"type":"computer.sleep","ms":15}),
            json!({"type":"computer.ink","tool":"pen","points":["10,20"]}),
            json!({"type":"computer.annotations.clear"}),
            json!({"type":"computer.label","text":"Ready"}),
            json!({"type":"computer.hold","key":"shift"}),
            json!({"type":"computer.stop"}),
            json!({"type":"computer.text","text":"only once"}),
        ],
    )?;
    let events = driver.on_server_event(batch, 10)?;
    sdk_check(
        matches!(events.as_slice(),
        [ClientEvent::CommandResults{results,held_modifiers,..}] if held_modifiers.is_empty()
        && results.iter().take(11).all(|r|r.status=="succeeded")
        && results.last().is_some_and(|r|r.status=="skipped"))
            && driver.lifecycle() == SessionLifecycle::Active
            && driver.actuator().log.ends_with(&[
                "unshift",
                "return",
                "character",
                "copy",
                "text",
                "sleep",
                "ink",
                "clear",
                "label",
                "shift",
                "release",
                "reset",
            ]),
        "Stop failed to release holds or revoke trailing input",
    )?;
    driver.dispatch(
        SkydiveCommand::Hold {
            key: "shift".into(),
        },
        Some(90),
        15,
    )?;
    driver.tick_watchdogs(15 + HOLD_WATCHDOG_MS)?;
    sdk_check(
        driver.actuator().log.ends_with(&["shift", "release"]),
        "Missing watchdog release",
    )
}

fn sdk_resize(driver: &mut SkydiveDriver<MockActuator>) -> Result<(), TransceiverError> {
    driver.resize(ScreenGeometry::new(1600.0, 900.0, 1.0, 1600, 900)?)?;
    let count = driver.actuator().log.len();
    let mut decoder = StreamingCommandDecoder::new();
    decoder.push(br#"{"type":"computer.click"}"#, |cmd| {
        let events = driver.dispatch(cmd, Some(90), 11_000)?;
        sdk_check(
            matches!(events.as_slice(),[ClientEvent::CommandResults{results,..}]
            if results.first().is_some_and(|r| r.status=="skipped"
                && r.code.as_deref()==Some("stale_context"))),
            "Stale frame acted on after resize",
        )
    })?;
    decoder.finish()?;
    driver.record_frame(91);
    let events = driver.dispatch(
        SkydiveCommand::Click {
            button: "left".into(),
            x: None,
            y: None,
            click_count: 1,
        },
        Some(91),
        11_001,
    )?;
    sdk_check(
        driver.actuator().log.len() == count
            && matches!(events.as_slice(),
        [ClientEvent::CommandResults{results,..}] if results.first().is_some_and(|r|
        r.status=="failed" && r.code.as_deref()==Some("invalid_command"))),
        "Stale cursor reused",
    )?;
    let events = driver.dispatch(SkydiveCommand::Hangup, None, 11_002)?;
    sdk_check(
        matches!(
            events.as_slice(),
            [
                ClientEvent::CommandResults { .. },
                ClientEvent::SessionClose { .. }
            ]
        ) && driver.lifecycle() == SessionLifecycle::Closed
            && driver.actuator().log.ends_with(&["release", "hangup"])
            && driver.dispatch(SkydiveCommand::Stop, None, 11_003).is_err(),
        "Hangup did not close",
    )
}
