use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mutation {
    None,
    CancelAdmissionCorruptsState,
    ReplayTextBlock,
    ResumeRebuildsPrefix,
    GoogleAliasStripsThoughtSignature,
    ResumeDropsOneHourCache,
    SubagentPromotesOneHourCache,
    OpenAiRetentionMissing,
    OpenAiAssistantIdShifts,
    ToolOrderShuffled,
    ResumeDropsThinking,
    ResumeDropsDeveloperMessage,
    ShortRetentionEmitsLongCache,
    SubscriptionUsesTopLevelInstructions,
    OpenAiFunctionCallOmitsStatus,
    GoogleRawThoughtsEchoed,
    GoogleSessionIdOmitted,
    ContinuationAnswerUnchecked,
    ContinuationRoundUnpaired,
    ForkCompletionDropped,
    CompactionCompletionDropped,
    FailedTurnUnrecorded,
    BoundaryCompletionDropped,
    UnrecordedRefused,
    ForkPointAtLastClose,
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

#[must_use]
pub fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}

static LEGACY_RECORDS: AtomicBool = AtomicBool::new(false);

/// Writes compaction records without completion records, as Pi did before
/// it kept them, so the simulator can build sessions an older binary left.
pub fn write_legacy_records(legacy: bool) {
    LEGACY_RECORDS.store(legacy, Ordering::SeqCst);
}

pub(crate) fn legacy_records() -> bool {
    LEGACY_RECORDS.load(Ordering::Relaxed)
}
