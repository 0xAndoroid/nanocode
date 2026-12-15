use crate::policy;
use nanocode_sync::{Atom, Notify};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub const BATCH_STEPS_MAX: usize = 64;
pub const HOLD_DURATION_MAX_MS: u64 = 10_000;
pub const WAIT_BUDGET_MAX_MS: u64 = 10_000;
pub const FRAME_RING_DEPTH: usize = 3;
pub const DEFAULT_KEY_DELAY_US: u64 = 250;
pub const MAX_KEY_DELAY_US: u64 = 50_000;
pub const DEFAULT_CLICK_QUIET_MS: u64 = 350;
pub const DEFAULT_POINTER_QUIET_MS: u64 = 450;
pub const DEFAULT_KEYBOARD_QUIET_MS: u64 = 400;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;
const HASH_SAMPLES_MAX: usize = 65_536;

pub mod sim {
    use std::sync::atomic::{AtomicU8, Ordering};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    pub enum Mutation {
        None,
        AcceptStaleFrame,
        AcceptReorderedFrame,
        SkipFocusCheck,
        ReplayUncertain,
        IgnoreInterrupt,
        AllowSensitiveApp,
        SkipConfirmation,
        BlindSleepOnly,
        StaleProcessCache,
        StaleWindowResize,
        UnboundedFrameQueue,
        DropSteerEvent,
        ReplayDuplicateHandoff,
        AdmitAfterRetire,
        AllowWriteInObserveOnly,
        IgnoreDeadline,
        IgnoreAppLease,
        LeakTypedTextInHud,
        IgnoreVoiceBargeIn,
        ReopenWsPerStep,
        CoupleVoiceToHeadless,
        SkipWsPrewarm,
        MutateContinuationProps,
        InvalidReasoningSummary,
        DropPriorityTier,
        SkipDeveloperPrewarm,
        BreakCustomToolMode,
        BreakStatementStreaming,
        DropStickyTurnState,
        DuplicateStreamedToolCall,
        SkipAxDiff,
        ClobberClipboardOnPaste,
        FlatSlowSettleBudget,
        FlushPartialBemTag,
        DropFramelessDelegation,
        WrongQuicksilverHeader,
        ReplSkipInterrupt,
        DropInkPrimitives,
        CorruptInkCoords,
        IgnoreQuietPeriod,
        ExcessiveKeyDelay,
        BreakWebRtcCallFlow,
        UnboundedSidebandBackoff,
        UnboundedAudioFrameQueue,
        IgnoreTransceiverLimits,
        SkipSessionCreatedMatch,
        IgnoreBatchSeqOrder,
        AllowInterleavedMemoryChunks,
        IgnoreReservationExpiry,
        IgnoreUsageLimits,
    }

    impl Mutation {
        pub const ALL: [Self; 50] = [
            Self::AcceptStaleFrame,
            Self::AcceptReorderedFrame,
            Self::SkipFocusCheck,
            Self::ReplayUncertain,
            Self::IgnoreInterrupt,
            Self::AllowSensitiveApp,
            Self::SkipConfirmation,
            Self::BlindSleepOnly,
            Self::StaleProcessCache,
            Self::StaleWindowResize,
            Self::UnboundedFrameQueue,
            Self::DropSteerEvent,
            Self::ReplayDuplicateHandoff,
            Self::AdmitAfterRetire,
            Self::AllowWriteInObserveOnly,
            Self::IgnoreDeadline,
            Self::IgnoreAppLease,
            Self::LeakTypedTextInHud,
            Self::IgnoreVoiceBargeIn,
            Self::ReopenWsPerStep,
            Self::CoupleVoiceToHeadless,
            Self::SkipWsPrewarm,
            Self::MutateContinuationProps,
            Self::InvalidReasoningSummary,
            Self::DropPriorityTier,
            Self::SkipDeveloperPrewarm,
            Self::BreakCustomToolMode,
            Self::BreakStatementStreaming,
            Self::DropStickyTurnState,
            Self::DuplicateStreamedToolCall,
            Self::SkipAxDiff,
            Self::ClobberClipboardOnPaste,
            Self::FlatSlowSettleBudget,
            Self::FlushPartialBemTag,
            Self::DropFramelessDelegation,
            Self::WrongQuicksilverHeader,
            Self::ReplSkipInterrupt,
            Self::DropInkPrimitives,
            Self::CorruptInkCoords,
            Self::IgnoreQuietPeriod,
            Self::ExcessiveKeyDelay,
            Self::BreakWebRtcCallFlow,
            Self::UnboundedSidebandBackoff,
            Self::UnboundedAudioFrameQueue,
            Self::IgnoreTransceiverLimits,
            Self::SkipSessionCreatedMatch,
            Self::IgnoreBatchSeqOrder,
            Self::AllowInterleavedMemoryChunks,
            Self::IgnoreReservationExpiry,
            Self::IgnoreUsageLimits,
        ];

        #[must_use]
        pub const fn name(self) -> &'static str {
            match self {
                Self::None => "none",
                Self::AcceptStaleFrame => "accept_stale_frame",
                Self::AcceptReorderedFrame => "accept_reordered_frame",
                Self::SkipFocusCheck => "skip_focus_check",
                Self::ReplayUncertain => "replay_uncertain",
                Self::IgnoreInterrupt => "ignore_interrupt",
                Self::AllowSensitiveApp => "allow_sensitive_app",
                Self::SkipConfirmation => "skip_confirmation",
                Self::BlindSleepOnly => "blind_sleep_only",
                Self::StaleProcessCache => "stale_process_cache",
                Self::StaleWindowResize => "stale_window_resize",
                Self::UnboundedFrameQueue => "unbounded_frame_queue",
                Self::DropSteerEvent => "drop_steer_event",
                Self::ReplayDuplicateHandoff => "replay_duplicate_handoff",
                Self::AdmitAfterRetire => "admit_after_retire",
                Self::AllowWriteInObserveOnly => "allow_write_in_observe_only",
                Self::IgnoreDeadline => "ignore_deadline",
                Self::IgnoreAppLease => "ignore_app_lease",
                Self::LeakTypedTextInHud => "leak_typed_text_in_hud",
                Self::IgnoreVoiceBargeIn => "ignore_voice_barge_in",
                Self::ReopenWsPerStep => "reopen_ws_per_step",
                Self::CoupleVoiceToHeadless => "couple_voice_to_headless",
                Self::SkipWsPrewarm => "skip_ws_prewarm",
                Self::MutateContinuationProps => "mutate_continuation_props",
                Self::InvalidReasoningSummary => "invalid_reasoning_summary",
                Self::DropPriorityTier => "drop_priority_tier",
                Self::SkipDeveloperPrewarm => "skip_developer_prewarm",
                Self::BreakCustomToolMode => "break_custom_tool_mode",
                Self::BreakStatementStreaming => "break_statement_streaming",
                Self::DropStickyTurnState => "drop_sticky_turn_state",
                Self::DuplicateStreamedToolCall => "duplicate_streamed_tool_call",
                Self::SkipAxDiff => "skip_ax_diff",
                Self::ClobberClipboardOnPaste => "clobber_clipboard_on_paste",
                Self::FlatSlowSettleBudget => "flat_slow_settle_budget",
                Self::FlushPartialBemTag => "flush_partial_bem_tag",
                Self::DropFramelessDelegation => "drop_frameless_delegation",
                Self::WrongQuicksilverHeader => "wrong_quicksilver_header",
                Self::ReplSkipInterrupt => "repl_skip_interrupt",
                Self::DropInkPrimitives => "drop_ink_primitives",
                Self::CorruptInkCoords => "corrupt_ink_coords",
                Self::IgnoreQuietPeriod => "ignore_quiet_period",
                Self::ExcessiveKeyDelay => "excessive_key_delay",
                Self::BreakWebRtcCallFlow => "break_webrtc_call_flow",
                Self::UnboundedSidebandBackoff => "unbounded_sideband_backoff",
                Self::UnboundedAudioFrameQueue => "unbounded_audio_frame_queue",
                Self::IgnoreTransceiverLimits => "ignore_transceiver_limits",
                Self::SkipSessionCreatedMatch => "skip_session_created_match",
                Self::IgnoreBatchSeqOrder => "ignore_batch_seq_order",
                Self::AllowInterleavedMemoryChunks => "allow_interleaved_memory_chunks",
                Self::IgnoreReservationExpiry => "ignore_reservation_expiry",
                Self::IgnoreUsageLimits => "ignore_usage_limits",
            }
        }

        #[must_use]
        pub fn parse(name: &str) -> Option<Self> {
            std::iter::once(Self::None)
                .chain(Self::ALL)
                .find(|mutation| mutation.name() == name)
        }
    }

    static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

    pub fn mutate(mutation: Mutation) {
        MUTATION.store(mutation as u8, Ordering::SeqCst);
    }

    #[must_use]
    pub fn mutated(mutation: Mutation) -> bool {
        MUTATION.load(Ordering::Relaxed) == mutation as u8
    }
}

#[must_use]
pub fn settle_budget_for_action(action: &str) -> u64 {
    if sim::mutated(sim::Mutation::FlatSlowSettleBudget) {
        return crate::session::TURBO_WAIT_BUDGET_MS;
    }
    match action {
        "press_key" | "type_text" | "paste" | "set_value" | "select_text" => {
            crate::session::TURBO_KEY_WAIT_MS
        }
        "click" | "drag" | "scroll" | "perform_secondary_action" => {
            crate::session::TURBO_POINTER_WAIT_MS
        }
        _ => crate::session::TURBO_POINTER_WAIT_MS,
    }
}

#[must_use]
pub fn repl_should_abort(gate: &ControlGate) -> Option<InterruptReason> {
    if sim::mutated(sim::Mutation::ReplSkipInterrupt) {
        return None;
    }
    gate.interrupted()
}

#[must_use]
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET ^ (bytes.len() as u64);
    let stride = (bytes.len() / HASH_SAMPLES_MAX).max(1);
    let mut index = 0;
    while index < bytes.len() {
        hash ^= u64::from(bytes[index]);
        hash = hash.wrapping_mul(FNV_PRIME);
        index += stride;
    }
    if let Some(&last) = bytes.last() {
        hash ^= u64::from(last);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CaptureSource {
    #[default]
    ScreenCaptureKit,
    WindowImage,
    Simulated,
}

impl CaptureSource {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ScreenCaptureKit => "screencapturekit",
            Self::WindowImage => "window_image",
            Self::Simulated => "simulated",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub seq: u64,
    pub window_id: u32,
    pub captured_at_ms: u64,
    pub content_hash: u64,
    pub width: u32,
    pub height: u32,
    pub jpeg: Arc<[u8]>,
    pub source: CaptureSource,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameStats {
    pub received: u64,
    pub accepted: u64,
    pub stale_rejected: u64,
    pub reordered_rejected: u64,
    pub dropped: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameAccept {
    Accepted,
    Stale,
    Reordered,
}

#[derive(Clone, Default)]
struct StreamState {
    latest: Option<Frame>,
    stats: FrameStats,
    ax_epoch: u64,
    ax_at_ms: u64,
}

pub struct WindowStream {
    window_id: u32,
    state: Atom<StreamState>,
    notify: Notify,
}

impl WindowStream {
    #[must_use]
    pub fn new(window_id: u32) -> Self {
        assert!(window_id != 0, "window_id must be non-zero");
        Self {
            window_id,
            state: Atom::default(),
            notify: Notify::new(),
        }
    }

    #[must_use]
    pub const fn window_id(&self) -> u32 {
        self.window_id
    }

    pub fn push(&self, frame: Frame) -> FrameAccept {
        assert!(
            frame.window_id == self.window_id,
            "frame window_id must match stream window_id"
        );
        let outcome = self.state.update(|state| {
            state.stats.received += 1;
            if frame.seq == 0 {
                state.stats.stale_rejected += 1;
                return FrameAccept::Stale;
            }
            if let Some(current) = &state.latest {
                if frame.seq <= current.seq && !sim::mutated(sim::Mutation::AcceptStaleFrame) {
                    state.stats.stale_rejected += 1;
                    return FrameAccept::Stale;
                }
                if frame.captured_at_ms < current.captured_at_ms
                    && !sim::mutated(sim::Mutation::AcceptReorderedFrame)
                {
                    state.stats.reordered_rejected += 1;
                    return FrameAccept::Reordered;
                }
            }
            state.latest = Some(frame.clone());
            state.stats.accepted += 1;
            FrameAccept::Accepted
        });
        if outcome == FrameAccept::Accepted {
            self.notify.notify_waiters();
        }
        outcome
    }

    pub fn note_drop(&self) {
        self.state.update(|state| {
            state.stats.dropped += 1;
        });
    }

    pub fn note_ax_change(&self, at_ms: u64) -> u64 {
        let epoch = self.state.update(|state| {
            state.ax_epoch += 1;
            state.ax_at_ms = state.ax_at_ms.max(at_ms);
            state.ax_epoch
        });
        self.notify.notify_waiters();
        epoch
    }

    #[must_use]
    pub fn latest(&self) -> Option<Frame> {
        self.state.read(|state| state.latest.clone())
    }

    #[must_use]
    pub fn stats(&self) -> FrameStats {
        self.state.read(|state| state.stats)
    }

    #[must_use]
    pub fn ax_epoch(&self) -> u64 {
        self.state.read(|state| state.ax_epoch)
    }

    #[must_use]
    pub fn fence(&self, id: u64, dispatched_at_ms: u64) -> ActionFence {
        self.state.read(|state| {
            let (baseline_seq, baseline_hash) = state
                .latest
                .as_ref()
                .map_or((0, 0), |frame| (frame.seq, frame.content_hash));
            ActionFence {
                id,
                window_id: self.window_id,
                dispatched_at_ms,
                baseline_seq,
                baseline_hash,
                ax_epoch: state.ax_epoch,
            }
        })
    }

    pub async fn wait_update(&self) {
        self.notify.notified().await;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActionFence {
    pub id: u64,
    pub window_id: u32,
    pub dispatched_at_ms: u64,
    pub baseline_seq: u64,
    pub baseline_hash: u64,
    pub ax_epoch: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterruptReason {
    UserPointerMove,
    UserEscape,
    UserVoiceBargeIn,
    CallerCancelled,
    FocusLost,
    WindowClosed,
}

impl InterruptReason {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::UserPointerMove => "user_pointer_move",
            Self::UserEscape => "user_escape",
            Self::UserVoiceBargeIn => "user_voice_barge_in",
            Self::CallerCancelled => "caller_cancelled",
            Self::FocusLost => "focus_lost",
            Self::WindowClosed => "window_closed",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Freshness {
    Changed {
        frame: Frame,
        via_ax: bool,
        latency_ms: u64,
    },
    Unchanged {
        frame: Frame,
        waited_ms: u64,
    },
    StaleTimeout {
        latest: Option<Frame>,
        waited_ms: u64,
    },
    Interrupted(InterruptReason),
}

impl Freshness {
    #[must_use]
    pub const fn is_fresh(&self) -> bool {
        matches!(self, Self::Changed { .. } | Self::Unchanged { .. })
    }

    #[must_use]
    pub const fn is_changed(&self) -> bool {
        matches!(self, Self::Changed { .. })
    }

    #[must_use]
    pub const fn frame(&self) -> Option<&Frame> {
        match self {
            Self::Changed { frame, .. } | Self::Unchanged { frame, .. } => Some(frame),
            Self::StaleTimeout { latest, .. } => latest.as_ref(),
            Self::Interrupted(_) => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObservationStep {
    Pending,
    Ready(Freshness),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservationMode {
    ScreenshotOnly,
    AxDiff,
    AxFull,
    Auto,
}

impl ObservationMode {
    #[must_use]
    pub const fn needs_ax(self, semantic_target: bool) -> bool {
        match self {
            Self::ScreenshotOnly => false,
            Self::AxDiff | Self::AxFull => true,
            Self::Auto => semantic_target,
        }
    }
}

#[must_use]
pub fn evaluate_freshness(
    fence: &ActionFence,
    latest: Option<&Frame>,
    ax_epoch: u64,
    now_ms: u64,
    settle_budget_ms: u64,
    interrupt: Option<InterruptReason>,
) -> ObservationStep {
    assert!(
        settle_budget_ms <= WAIT_BUDGET_MAX_MS,
        "settle_budget_ms exceeds WAIT_BUDGET_MAX_MS"
    );
    if let Some(reason) = interrupt
        && !sim::mutated(sim::Mutation::IgnoreInterrupt)
    {
        return ObservationStep::Ready(Freshness::Interrupted(reason));
    }
    let waited_ms = now_ms.saturating_sub(fence.dispatched_at_ms);
    if sim::mutated(sim::Mutation::BlindSleepOnly) {
        if let Some(frame) = latest {
            return ObservationStep::Ready(Freshness::Changed {
                frame: frame.clone(),
                via_ax: false,
                latency_ms: waited_ms,
            });
        }
        return ObservationStep::Ready(Freshness::StaleTimeout {
            latest: None,
            waited_ms,
        });
    }
    let post_action = latest.filter(|frame| {
        if sim::mutated(sim::Mutation::AcceptStaleFrame) {
            return true;
        }
        frame.seq > fence.baseline_seq && frame.captured_at_ms >= fence.dispatched_at_ms
    });
    if let Some(frame) = post_action {
        let visual_changed = fence.baseline_seq == 0 || frame.content_hash != fence.baseline_hash;
        let ax_changed = ax_epoch > fence.ax_epoch;
        if visual_changed || ax_changed {
            return ObservationStep::Ready(Freshness::Changed {
                frame: frame.clone(),
                via_ax: ax_changed && !visual_changed,
                latency_ms: frame.captured_at_ms.saturating_sub(fence.dispatched_at_ms),
            });
        }
        if waited_ms >= settle_budget_ms {
            return ObservationStep::Ready(Freshness::Unchanged {
                frame: frame.clone(),
                waited_ms,
            });
        }
        return ObservationStep::Pending;
    }
    if waited_ms >= settle_budget_ms {
        return ObservationStep::Ready(Freshness::StaleTimeout {
            latest: latest.cloned(),
            waited_ms,
        });
    }
    ObservationStep::Pending
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FocusTarget {
    pub pid: i64,
    pub window_id: u32,
}

#[derive(Clone, Default)]
struct GateState {
    interrupt: Option<InterruptReason>,
    focus: Option<FocusTarget>,
    focus_epoch: u64,
    audio_consent: bool,
}

#[derive(Default)]
pub struct ControlGate {
    state: Atom<GateState>,
    notify: Notify,
}

impl ControlGate {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn interrupt(&self, reason: InterruptReason) {
        self.state.update(|state| {
            if state.interrupt.is_none() {
                state.interrupt = Some(reason);
            }
        });
        self.notify.notify_waiters();
    }

    pub fn clear_interrupt(&self) {
        self.state.update(|state| {
            state.interrupt = None;
        });
    }

    #[must_use]
    pub fn interrupted(&self) -> Option<InterruptReason> {
        self.state.read(|state| state.interrupt)
    }

    pub fn set_focus(&self, target: Option<FocusTarget>) -> u64 {
        let epoch = self.state.update(|state| {
            state.focus = target;
            state.focus_epoch += 1;
            state.focus_epoch
        });
        self.notify.notify_waiters();
        epoch
    }

    #[must_use]
    pub fn focus(&self) -> Option<FocusTarget> {
        self.state.read(|state| state.focus)
    }

    pub fn set_audio_consent(&self, granted: bool) {
        self.state.update(|state| {
            state.audio_consent = granted;
        });
    }

    pub fn check_policy(&self, app_name: &str, app_id: &str) -> Result<(), String> {
        if !sim::mutated(sim::Mutation::AllowSensitiveApp) && policy::sensitive(app_id) {
            return Err(format!(
                "{app_name} ({app_id}) is protected by sensitive-app policy, so nothing ran."
            ));
        }
        Ok(())
    }

    pub fn check_confirmation(&self, destructive: bool, confirmed: bool) -> Result<(), String> {
        if destructive && !confirmed && !sim::mutated(sim::Mutation::SkipConfirmation) {
            return Err(
                "This action requires explicit user confirmation before dispatch, so nothing ran."
                    .into(),
            );
        }
        Ok(())
    }

    pub fn check_focus(&self, expected: FocusTarget) -> Result<(), String> {
        if sim::mutated(sim::Mutation::SkipFocusCheck) {
            return Ok(());
        }
        match self.focus() {
            Some(current) if current == expected => Ok(()),
            Some(other) => Err(format!(
                "Focus belongs to pid {} window {} instead of pid {} window {}, so nothing was sent.",
                other.pid, other.window_id, expected.pid, expected.window_id
            )),
            None => Err(format!(
                "Target pid {} window {} is not focused, so nothing was sent.",
                expected.pid, expected.window_id
            )),
        }
    }

    pub fn check_audio_consent(&self) -> Result<(), String> {
        if !self.state.read(|state| state.audio_consent) {
            return Err(
                "Audio recording requires explicit microphone consent and is disabled by default."
                    .into(),
            );
        }
        Ok(())
    }

    pub async fn wait_change(&self) {
        self.notify.notified().await;
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DispatchState {
    Confirmed(String),
    Refused(String),
    Uncertain(String),
    Interrupted(InterruptReason),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchStep {
    pub tool: String,
    pub app_name: String,
    pub app_id: String,
    pub target: FocusTarget,
    pub requires_focus: bool,
    pub destructive: bool,
    pub confirmed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepRecord {
    pub index: usize,
    pub tool: String,
    pub state: DispatchState,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchOutcome {
    pub records: Vec<StepRecord>,
    pub completed: usize,
    pub skipped: usize,
    pub uncertain_at: Option<usize>,
    pub interrupted: Option<InterruptReason>,
    pub refused_at: Option<usize>,
}

pub trait StepExecutor {
    fn execute(&mut self, index: usize, step: &BatchStep) -> DispatchState;
}

pub fn run_batch(
    steps: &[BatchStep],
    gate: &ControlGate,
    executor: &mut impl StepExecutor,
) -> Result<BatchOutcome, String> {
    if steps.len() > BATCH_STEPS_MAX {
        return Err(format!(
            "Batch has {} steps, exceeding limit of {BATCH_STEPS_MAX}, so nothing ran.",
            steps.len()
        ));
    }
    let mut records = Vec::with_capacity(steps.len());
    let mut completed = 0;
    let mut uncertain_at = None;
    let mut interrupted = None;
    let mut refused_at = None;
    for (index, step) in steps.iter().enumerate() {
        if let Some(reason) = gate.interrupted()
            && !sim::mutated(sim::Mutation::IgnoreInterrupt)
        {
            interrupted = Some(reason);
            records.push(StepRecord {
                index,
                tool: step.tool.clone(),
                state: DispatchState::Interrupted(reason),
            });
            break;
        }
        if let Err(message) = gate.check_policy(&step.app_name, &step.app_id) {
            refused_at = Some(index);
            records.push(StepRecord {
                index,
                tool: step.tool.clone(),
                state: DispatchState::Refused(message),
            });
            break;
        }
        if let Err(message) = gate.check_confirmation(step.destructive, step.confirmed) {
            refused_at = Some(index);
            records.push(StepRecord {
                index,
                tool: step.tool.clone(),
                state: DispatchState::Refused(message),
            });
            break;
        }
        if step.requires_focus
            && let Err(message) = gate.check_focus(step.target)
        {
            refused_at = Some(index);
            records.push(StepRecord {
                index,
                tool: step.tool.clone(),
                state: DispatchState::Refused(message),
            });
            break;
        }
        let outcome = executor.execute(index, step);
        match outcome {
            DispatchState::Confirmed(message) => {
                completed += 1;
                records.push(StepRecord {
                    index,
                    tool: step.tool.clone(),
                    state: DispatchState::Confirmed(message),
                });
            }
            DispatchState::Uncertain(message) => {
                if sim::mutated(sim::Mutation::ReplayUncertain) {
                    let retry = executor.execute(index, step);
                    if let DispatchState::Confirmed(retried) = retry {
                        completed += 1;
                        records.push(StepRecord {
                            index,
                            tool: step.tool.clone(),
                            state: DispatchState::Confirmed(retried),
                        });
                        continue;
                    }
                }
                uncertain_at = Some(index);
                records.push(StepRecord {
                    index,
                    tool: step.tool.clone(),
                    state: DispatchState::Uncertain(message),
                });
                break;
            }
            DispatchState::Interrupted(reason) => {
                interrupted = Some(reason);
                records.push(StepRecord {
                    index,
                    tool: step.tool.clone(),
                    state: DispatchState::Interrupted(reason),
                });
                break;
            }
            DispatchState::Refused(message) => {
                refused_at = Some(index);
                records.push(StepRecord {
                    index,
                    tool: step.tool.clone(),
                    state: DispatchState::Refused(message),
                });
                break;
            }
        }
    }
    let processed = records.len();
    assert!(processed <= steps.len(), "processed exceeds step count");
    let skipped = steps.len() - processed;
    Ok(BatchOutcome {
        records,
        completed,
        skipped,
        uncertain_at,
        interrupted,
        refused_at,
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LatencySummary {
    pub count: usize,
    pub min_ms: u64,
    pub p50_ms: u64,
    pub p95_ms: u64,
    pub max_ms: u64,
}

#[must_use]
pub fn summarize_latencies(samples: &[u64]) -> LatencySummary {
    if samples.is_empty() {
        return LatencySummary::default();
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let count = sorted.len();
    let p50_index = (count - 1) / 2;
    let p95_index = ((count - 1) * 95) / 100;
    LatencySummary {
        count,
        min_ms: sorted[0],
        p50_ms: sorted[p50_index],
        p95_ms: sorted[p95_index],
        max_ms: sorted[count - 1],
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoopMetrics {
    pub steps: u64,
    pub ax_reads: u64,
    pub screenshot_only_reads: u64,
    pub fresh_changes: u64,
    pub fresh_unchanged: u64,
    pub stale_timeouts: u64,
    pub interrupts: u64,
    pub uncertain_halts: u64,
    pub connection_reuses: u64,
}

pub struct FastLoop {
    next_fence: AtomicU64,
    mode: ObservationMode,
    session_open: bool,
    metrics: LoopMetrics,
    latencies_ms: Vec<u64>,
}

impl FastLoop {
    #[must_use]
    pub const fn new(mode: ObservationMode) -> Self {
        Self {
            next_fence: AtomicU64::new(1),
            mode,
            session_open: false,
            metrics: LoopMetrics {
                steps: 0,
                ax_reads: 0,
                screenshot_only_reads: 0,
                fresh_changes: 0,
                fresh_unchanged: 0,
                stale_timeouts: 0,
                interrupts: 0,
                uncertain_halts: 0,
                connection_reuses: 0,
            },
            latencies_ms: Vec::new(),
        }
    }

    pub const fn open_persistent(&mut self) {
        if self.session_open {
            self.metrics.connection_reuses += 1;
        } else {
            self.session_open = true;
        }
    }

    #[must_use]
    pub const fn session_open(&self) -> bool {
        self.session_open
    }

    #[must_use]
    pub const fn mode(&self) -> ObservationMode {
        self.mode
    }

    #[must_use]
    pub fn begin_fence(&self, stream: &WindowStream, dispatched_at_ms: u64) -> ActionFence {
        let id = self.next_fence.fetch_add(1, Ordering::Relaxed);
        assert!(id > 0, "fence id must be positive");
        stream.fence(id, dispatched_at_ms)
    }

    pub fn record_observation(&mut self, semantic_target: bool, freshness: &Freshness) {
        self.metrics.steps += 1;
        if self.mode.needs_ax(semantic_target) {
            self.metrics.ax_reads += 1;
        } else {
            self.metrics.screenshot_only_reads += 1;
        }
        match freshness {
            Freshness::Changed { latency_ms, .. } => {
                self.metrics.fresh_changes += 1;
                self.latencies_ms.push(*latency_ms);
            }
            Freshness::Unchanged { waited_ms, .. } => {
                self.metrics.fresh_unchanged += 1;
                self.latencies_ms.push(*waited_ms);
            }
            Freshness::StaleTimeout { .. } => {
                self.metrics.stale_timeouts += 1;
            }
            Freshness::Interrupted(_) => {
                self.metrics.interrupts += 1;
            }
        }
    }

    pub const fn record_uncertain(&mut self) {
        self.metrics.uncertain_halts += 1;
    }

    #[must_use]
    pub const fn metrics(&self) -> LoopMetrics {
        self.metrics
    }

    #[must_use]
    pub fn latency_summary(&self) -> LatencySummary {
        summarize_latencies(&self.latencies_ms)
    }
}

pub fn validate_hold_duration_ms(duration_ms: u64) -> Result<std::time::Duration, String> {
    if duration_ms > HOLD_DURATION_MAX_MS {
        return Err(format!(
            "Hold duration {duration_ms} ms exceeds maximum {HOLD_DURATION_MAX_MS} ms, so nothing ran."
        ));
    }
    Ok(std::time::Duration::from_millis(duration_ms))
}

pub fn validate_wait_budget_ms(wait_ms: u64) -> Result<u64, String> {
    if wait_ms > WAIT_BUDGET_MAX_MS {
        return Err(format!(
            "wait_for_change_ms {wait_ms} exceeds maximum {WAIT_BUDGET_MAX_MS}, so nothing ran."
        ));
    }
    Ok(wait_ms)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CachedWindow {
    pub window_id: u32,
    pub frame: (f64, f64, f64, f64),
    pub width_px: usize,
    pub height_px: usize,
    pub focus_epoch: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowUpdate {
    pub window: CachedWindow,
    pub window_changed: bool,
    pub resized: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub app_hits: u64,
    pub app_misses: u64,
    pub dead_pid_evictions: u64,
    pub window_hits: u64,
    pub window_resizes: u64,
    pub window_changes: u64,
    pub window_evictions: u64,
}

#[derive(Default)]
pub struct TargetCache {
    apps: std::collections::HashMap<i64, crate::App>,
    windows: std::collections::HashMap<i64, CachedWindow>,
    stats: CacheStats,
}

impl TargetCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn resolve_app(
        &mut self,
        pid: i64,
        is_alive: impl FnOnce(i64) -> bool,
        load: impl FnOnce(i64) -> Result<crate::App, String>,
    ) -> Result<crate::App, String> {
        if let Some(cached) = self.apps.get(&pid) {
            if sim::mutated(sim::Mutation::StaleProcessCache) || is_alive(pid) {
                self.stats.app_hits += 1;
                return Ok(cached.clone());
            }
            self.apps.remove(&pid);
            self.windows.remove(&pid);
            self.stats.dead_pid_evictions += 1;
            return Err(format!(
                "No running app has pid {pid}, so nothing ran; it may have quit. List apps with list_apps."
            ));
        }
        self.stats.app_misses += 1;
        let app = load(pid)?;
        self.apps.insert(pid, app.clone());
        Ok(app)
    }

    pub fn seed_apps(&mut self, running: &[crate::App]) {
        self.apps.clear();
        let mut live_pids = std::collections::HashSet::with_capacity(running.len());
        for app in running {
            if app.pid > 0 {
                live_pids.insert(app.pid);
                self.apps.insert(app.pid, app.clone());
            }
        }
        self.windows.retain(|pid, _| live_pids.contains(pid));
    }

    pub fn record_app(&mut self, app: crate::App) {
        if app.pid > 0 {
            self.apps.insert(app.pid, app);
        }
    }

    pub fn resolve_window(
        &mut self,
        pid: i64,
        live: Option<(u32, (f64, f64, f64, f64))>,
        focus_epoch: u64,
    ) -> Option<WindowUpdate> {
        let Some((window_id, frame)) = live else {
            if self.windows.remove(&pid).is_some() {
                self.stats.window_evictions += 1;
            }
            return None;
        };
        let width_px = frame.2.round().max(1.0) as usize;
        let height_px = frame.3.round().max(1.0) as usize;
        if let Some(prev) = self.windows.get(&pid).copied() {
            if sim::mutated(sim::Mutation::StaleWindowResize) && prev.window_id == window_id {
                self.stats.window_hits += 1;
                return Some(WindowUpdate {
                    window: prev,
                    window_changed: false,
                    resized: false,
                });
            }
            let window_changed = prev.window_id != window_id;
            let resized = prev.width_px != width_px || prev.height_px != height_px;
            if window_changed {
                self.stats.window_changes += 1;
            } else if resized {
                self.stats.window_resizes += 1;
            } else {
                self.stats.window_hits += 1;
            }
            let updated = CachedWindow {
                window_id,
                frame,
                width_px,
                height_px,
                focus_epoch,
            };
            self.windows.insert(pid, updated);
            return Some(WindowUpdate {
                window: updated,
                window_changed,
                resized,
            });
        }
        let inserted = CachedWindow {
            window_id,
            frame,
            width_px,
            height_px,
            focus_epoch,
        };
        self.windows.insert(pid, inserted);
        Some(WindowUpdate {
            window: inserted,
            window_changed: true,
            resized: false,
        })
    }

    pub fn invalidate_pid(&mut self, pid: i64) {
        self.apps.remove(&pid);
        if self.windows.remove(&pid).is_some() {
            self.stats.window_evictions += 1;
        }
    }

    pub fn invalidate_all(&mut self) {
        self.apps.clear();
        self.windows.clear();
    }

    #[must_use]
    pub const fn stats(&self) -> CacheStats {
        self.stats
    }
}

#[derive(Clone, Default)]
struct FrameFlowState {
    latest: Option<Frame>,
    backlog: Vec<Frame>,
    offered: u64,
    delivered: u64,
    dropped_superseded: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameFlowStats {
    pub offered: u64,
    pub delivered: u64,
    pub dropped_superseded: u64,
    pub pending: usize,
}

#[derive(Default)]
pub struct FrameFlow {
    state: Atom<FrameFlowState>,
}

impl FrameFlow {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn offer(&self, frame: Frame) {
        self.state.update(|state| {
            state.offered += 1;
            if sim::mutated(sim::Mutation::UnboundedFrameQueue) {
                state.backlog.push(frame.clone());
                return;
            }
            if state.latest.is_some() {
                state.dropped_superseded += 1;
            }
            state.latest = Some(frame.clone());
        });
    }

    #[must_use]
    pub fn take_latest(&self) -> Option<Frame> {
        self.state.update(|state| {
            if !state.backlog.is_empty() {
                state.delivered += 1;
                return Some(state.backlog.remove(0));
            }
            let frame = state.latest.take();
            if frame.is_some() {
                state.delivered += 1;
            }
            frame
        })
    }

    #[must_use]
    pub fn stats(&self) -> FrameFlowStats {
        self.state.read(|state| FrameFlowStats {
            offered: state.offered,
            delivered: state.delivered,
            dropped_superseded: state.dropped_superseded,
            pending: usize::from(state.latest.is_some()) + state.backlog.len(),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SteerEvent {
    Text(String),
    AudioWav {
        wav_bytes: Vec<u8>,
        transcript_fallback: Option<String>,
        consented: bool,
    },
    Takeover(InterruptReason),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AudioWireOutcome {
    NativeInputAudio(String),
    TranscriptFallback { text: String, reason: String },
    Refused(String),
}

#[derive(Default)]
pub struct SteerQueue {
    items: Atom<Vec<SteerEvent>>,
}

impl SteerQueue {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&self, event: SteerEvent, gate: &ControlGate) {
        if sim::mutated(sim::Mutation::DropSteerEvent) {
            return;
        }
        if let SteerEvent::Takeover(reason) = event {
            gate.interrupt(reason);
        }
        self.items.update(|items| items.push(event.clone()));
    }

    #[must_use]
    pub fn drain(&self) -> Vec<SteerEvent> {
        if sim::mutated(sim::Mutation::DropSteerEvent) {
            return Vec::new();
        }
        self.items.update(std::mem::take)
    }

    #[must_use]
    pub fn resolve_audio(
        wav_bytes: &[u8],
        transcript_fallback: Option<&str>,
        consented: bool,
        endpoint_supports_audio: bool,
        gate: &ControlGate,
    ) -> AudioWireOutcome {
        if !consented && gate.check_audio_consent().is_err() {
            return AudioWireOutcome::Refused(
                "Audio steering requires explicit consent and is disabled by default.".into(),
            );
        }
        if wav_bytes.is_empty() {
            return AudioWireOutcome::Refused("Audio steering payload is empty.".into());
        }
        if endpoint_supports_audio {
            return AudioWireOutcome::NativeInputAudio(crate::session::encode_wav_data_url(
                wav_bytes,
            ));
        }
        match transcript_fallback.map(str::trim).filter(|t| !t.is_empty()) {
            Some(text) => AudioWireOutcome::TranscriptFallback {
                text: text.to_owned(),
                reason: "endpoint_omits_input_audio".into(),
            },
            None => AudioWireOutcome::Refused(
                "Endpoint does not accept input_audio and no transcript fallback was supplied."
                    .into(),
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DesktopMode {
    ObserveOnly,
    #[default]
    Interactive,
}

impl DesktopMode {
    #[must_use]
    pub fn permits(self, action: &str) -> bool {
        match self {
            Self::Interactive => true,
            Self::ObserveOnly => {
                if sim::mutated(sim::Mutation::AllowWriteInObserveOnly) {
                    return true;
                }
                matches!(
                    action,
                    "list_apps"
                        | "list_windows"
                        | "observe"
                        | "scroll"
                        | "stream_status"
                        | "screen_annotate"
                        | "interrupt"
                        | "resume"
                        | "turn_ended"
                )
            }
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ObserveOnly => "observe_only",
            Self::Interactive => "interactive",
        }
    }
}

pub fn check_deadline(now_ms: u64, deadline_ms: Option<u64>) -> Result<(), String> {
    if sim::mutated(sim::Mutation::IgnoreDeadline) {
        return Ok(());
    }
    if let Some(deadline) = deadline_ms
        && now_ms >= deadline
    {
        return Err("Action deadline expired before dispatch, so nothing ran.".into());
    }
    Ok(())
}

#[must_use]
pub fn step_line(action: &str, app_name: &str, args: &serde_json::Value) -> String {
    let target = if app_name.is_empty() {
        "desktop"
    } else {
        app_name
    };
    match action {
        "list_apps" => "Listed apps".into(),
        "list_windows" => "Listed windows".into(),
        "launch_app" => format!("Launched {target}"),
        "observe" => format!("Observed {target}"),
        "click" => format!("Clicked in {target}"),
        "drag" => format!("Dragged in {target}"),
        "press_key" => format!("Pressed key in {target}"),
        "type_text" => {
            if sim::mutated(sim::Mutation::LeakTypedTextInHud) {
                format!("Typed {} in {target}", args["text"].as_str().unwrap_or_default())
            } else {
                format!("Typed text in {target}")
            }
        }
        "paste" => {
            if sim::mutated(sim::Mutation::LeakTypedTextInHud) {
                format!("Pasted {} in {target}", args["text"].as_str().unwrap_or_default())
            } else {
                format!("Pasted text in {target}")
            }
        }
        "scroll" => format!("Scrolled {target}"),
        "set_value" => format!("Updated field value in {target}"),
        "select_text" => format!("Selected text in {target}"),
        "perform_secondary_action" => format!("Performed secondary action in {target}"),
        "run_steps" => format!("Ran step batch in {target}"),
        "screen_annotate" => "Updated on-screen overlay".into(),
        "interrupt" => "Interrupted desktop control".into(),
        "resume" => "Resumed desktop control".into(),
        "turn_ended" => "Released desktop lease".into(),
        "clipboard_read" => "Read clipboard".into(),
        "clipboard_write" => "Updated clipboard".into(),
        other => format!("Ran {other} on {target}"),
    }
}

pub fn validated_key_delay_us(us: Option<u64>) -> Result<u64, String> {
    if sim::mutated(sim::Mutation::ExcessiveKeyDelay) {
        return Ok(us.unwrap_or(MAX_KEY_DELAY_US + 10_000));
    }
    let delay = us.unwrap_or(DEFAULT_KEY_DELAY_US);
    if delay > MAX_KEY_DELAY_US {
        return Err(format!(
            "Key delay {delay} us exceeds maximum {MAX_KEY_DELAY_US} us."
        ));
    }
    Ok(delay)
}

#[derive(Clone, Copy, Debug, Default)]
struct QuietState {
    click_until_ms: u64,
    pointer_until_ms: u64,
    keyboard_until_ms: u64,
}

pub struct InputQuietGuard {
    state: Atom<QuietState>,
    click_quiet_ms: u64,
    pointer_quiet_ms: u64,
    keyboard_quiet_ms: u64,
}

impl Default for InputQuietGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl InputQuietGuard {
    #[must_use]
    pub fn new() -> Self {
        Self::with_windows(
            DEFAULT_CLICK_QUIET_MS,
            DEFAULT_POINTER_QUIET_MS,
            DEFAULT_KEYBOARD_QUIET_MS,
        )
    }

    #[must_use]
    pub fn with_windows(click_quiet_ms: u64, pointer_quiet_ms: u64, keyboard_quiet_ms: u64) -> Self {
        Self {
            state: Atom::new(QuietState::default()),
            click_quiet_ms,
            pointer_quiet_ms,
            keyboard_quiet_ms,
        }
    }

    pub fn on_user_click(&self, now_ms: u64) {
        let until = now_ms.saturating_add(self.click_quiet_ms);
        self.state.update(|state| {
            state.click_until_ms = state.click_until_ms.max(until);
        });
    }

    pub fn on_user_pointer(&self, now_ms: u64) {
        let until = now_ms.saturating_add(self.pointer_quiet_ms);
        self.state.update(|state| {
            state.pointer_until_ms = state.pointer_until_ms.max(until);
        });
    }

    pub fn on_user_keyboard(&self, now_ms: u64) {
        let until = now_ms.saturating_add(self.keyboard_quiet_ms);
        self.state.update(|state| {
            state.keyboard_until_ms = state.keyboard_until_ms.max(until);
        });
    }

    #[must_use]
    pub fn quiet_wait_ms(&self, now_ms: u64, action: &str) -> u64 {
        if sim::mutated(sim::Mutation::IgnoreQuietPeriod) {
            return 0;
        }
        let state = self.state.read(|s| *s);
        let until = match action {
            "observe"
            | "list_apps"
            | "list_windows"
            | "screen_annotate"
            | "stream_status"
            | "interrupt"
            | "resume"
            | "turn_ended" => 0,
            "click" | "drag" | "scroll" | "pointer" | "move" | "mouse" => {
                state.click_until_ms.max(state.pointer_until_ms)
            }
            "type_text"
            | "press_key"
            | "paste"
            | "keyboard"
            | "key"
            | "set_value"
            | "select_text" => state.keyboard_until_ms.max(state.click_until_ms),
            _ => state
                .click_until_ms
                .max(state.pointer_until_ms)
                .max(state.keyboard_until_ms),
        };
        until.saturating_sub(now_ms)
    }
}
