use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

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
    CompactionUsageRaw,
    CompactionRejectedUsageDropped,
    EndAfterToolsIgnored,
    EndAfterToolsKeepsSteers,
    TurnUsageExclusive,
    NowWaits,
    SteerDeadlineIgnored,
    SteerPreemptsCell,
    NowKeepsOutput,
    TriggerAsWindow,
    ReopenKeepsRecordedModel,
    HarnessToolsUnlisted,
    PinDropsOnSettings,
    DriftNoticeRepeats,
    CompactionKeepsPin,
    UnlistedDropped,
    UnlistedUnread,
    UnlistedRefused,
    CancelledTurnUnforkable,
    ToolOnlyEndUnrecorded,
    TransientForkPersists,
    TransientForkChangesCacheKey,
    SettingsChangeKeepsPin,
    PythonOnlyNoShared,
    PythonOnlyNoImage,
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

#[must_use]
pub fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}

pub const LEGACY_SESSION_ID: &str = "pi-legacy-record";

thread_local! {
    static LEGACY_SESSION: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// Makes this thread's compactions of the session named [`LEGACY_SESSION_ID`]
/// write no completion records, as Pi did before it kept them, so the
/// simulator can build sessions an older binary left; other sessions and
/// threads keep writing them.
pub fn write_legacy_records(legacy: bool) {
    LEGACY_SESSION.set(legacy.then_some(LEGACY_SESSION_ID));
}

pub(crate) fn legacy_records(session_id: &str) -> bool {
    LEGACY_SESSION.get() == Some(session_id)
}
