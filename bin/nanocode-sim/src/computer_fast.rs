use std::{ops::Range, process::ExitCode, sync::Arc};

use nanocode_computer::{
    App, Leases,
    session::{
        AdmitOutcome, AstraProfile, AstraWireSession, CONTEXT_APPEND_MAX_BYTES, ClipboardGuard,
        HandoffAdmission, HandoffChannel, HandoffMode, ImageDetailMode, LiveHud, LiveStep,
        SidebandCommand, WireTurnEvent, chunk_bem_context, sideband_context_events, synth_pcm_wav,
    },
    stream::{
        AudioWireOutcome, BATCH_STEPS_MAX, BatchStep, CaptureSource, ControlGate, DesktopMode,
        DispatchState, FastLoop, FocusTarget, Frame, FrameAccept, FrameFlow, Freshness,
        HOLD_DURATION_MAX_MS, InterruptReason, ObservationMode, ObservationStep, SteerEvent,
        SteerQueue, StepExecutor, TargetCache, WAIT_BUDGET_MAX_MS, WindowStream, check_deadline,
        evaluate_freshness, hash_bytes, repl_should_abort, run_batch, settle_budget_for_action,
        sim as stream_sim, step_line, validate_hold_duration_ms, validate_wait_budget_ms,
    },
    ax_diff::{AxDiffEngine, AxNode},
    voice::{BemChannelParser, BemPhase, PersistentWsPool, VoiceAction, VoiceConfig, VoicePipe},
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
        {"type": "function", "name": "js", "parameters": {"type": "object"}},
        {"type": "function", "name": "click", "parameters": {"type": "object"}},
        {"type": "function", "name": "screen_annotate", "parameters": {"type": "object"}},
    ]);
    let session_id = format!("sim-cua-{}", rng.range(100, 9999));
    let mut wire = AstraWireSession::new(
        AstraProfile::turbo(),
        true,
        session_id,
        "You are a fast CUA agent.".into(),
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
    if prewarm.get("service_tier").is_some() {
        return Err("ChatGPT Codex WS prewarm sent forbidden service_tier".into());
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

    let turns = 3 + rng.range(1, 5);
    for t in 0..turns {
        wire.begin_turn();
        let req = wire.build_turn_request(serde_json::json!([
            {"role": "user", "content": [{"type": "input_text", "text": format!("turn {t}")}]}
        ]));
        if req.get("service_tier").is_some() {
            return Err("ChatGPT Codex WS turn sent forbidden service_tier".into());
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
        let fn_item = serde_json::json!({
            "type": "function_call",
            "call_id": call_id,
            "name": "js",
            "arguments": "{\"code\":\"await sky.click(10, 20)\"}",
        });
        let early = wire.on_ws_event(&serde_json::json!({
            "type": "response.output_item.done",
            "item": fn_item,
        }));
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
                "output": [fn_item],
            }
        }));
        let dup_calls = done
            .iter()
            .filter(|ev| matches!(ev, WireTurnEvent::FunctionCall(_)))
            .count();
        if dup_calls != 0 {
            return Err(format!(
                "streamed function_call was duplicated on response.completed ({dup_calls} extra)"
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
    let frameless = VoicePipe::new(VoiceConfig::frameless_bidi(true));
    let Some(fu) = frameless.session_update_frameless(&[serde_json::json!({"role": "system", "text": "skydive"})]) else {
        return Err("frameless_bidi session_update_frameless returned None".into());
    };
    if fu["session"]["delegation"]["type"] != "client"
        || fu["session"]["delegation"]["ack_filler"] != true
    {
        return Err(format!("frameless_bidi missing client delegation + ack_filler: {fu}"));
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
        if ev["type"] != "delegation.context.append" || len == 0 || len > CONTEXT_APPEND_MAX_BYTES {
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

