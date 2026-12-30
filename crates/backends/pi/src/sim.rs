use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mutation {
    None,
    ConfiguredProvidersMissing,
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
    PromptFileDropped,
    ToolFileDropped,
    GemmaFileSent,
    GemmaFileEstimated,
    FileEstimatedByLength,
    EndAfterToolsIgnored,
    UnreadSteersForgotten,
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
    OldToolLogAccepted,
    OldToolLogRewound,
    CancelledTurnUnforkable,
    TransientForkPersists,
    TransientForkChangesCacheKey,
    SettingsChangeKeepsPin,
    PythonOnlyNoShared,
    PythonOnlyNoImage,
    InstallDropsItem,
    InstallRepeatsItem,
    InstallForgetsTurnEnd,
    InstallIdUnstored,
    TailRewindKeepsTurn,
    GrowthInstalled,
    RootCallShifted,
    SummaryTakesTurnCall,
    SummaryTakesTurnRound,
    SummaryLogged,
    AttemptUngated,
    PromptRefusedAtInstall,
    IdleRefoldErrorDropped,
    UnresolvedInstallKeepsDriver,
    ShutdownLeavesTicket,
    LostAppendReturned,
    NoteClosesOpenTurn,
    UnstartedPromptUnheld,
    RefusedAppendRetried,
    ForkForgetsInstructions,
    TurnUnchecked,
    ToldBeforeInstall,
    TurnErrorSkipsRunFailed,
    TurnOverwritesLiveNotice,
    RollbackKeepsTurn,
    CloseOutsideWriter,
    CalibrateWithNotice,
    StaleStartupReplay,
    NoteDrivenByCaller,
    AbandonedQueuedNote,
    InstallUsesOldTail,
    CheckpointImportSkipped,
    SeedAfterMetadata,
    CheckpointReadsStaleFold,
    SaveSnapshotsEarly,
    ShutdownHoldsWriter,
    KeepInvisibleReasoning,
    ReportedModelDropped,
}

type OutputHold = (
    std::sync::Arc<nanocode_sync::Signal>,
    std::sync::Arc<nanocode_sync::Signal>,
);

std::thread_local! {
    static NEXT_OUTPUT: std::cell::Cell<Option<OutputHold>> = const { std::cell::Cell::new(None) };
    static NEXT_DELIVERY: std::cell::Cell<Option<OutputHold>> = const { std::cell::Cell::new(None) };
}

pub fn hold_next_delivery() -> OutputHold {
    let hold = OutputHold::default();
    NEXT_DELIVERY.set(Some(hold.clone()));
    hold
}

pub(crate) fn take_delivery_hold() -> Option<OutputHold> {
    NEXT_DELIVERY.take()
}

pub fn hold_next_output() -> OutputHold {
    let hold = OutputHold::default();
    NEXT_OUTPUT.set(Some(hold.clone()));
    hold
}

pub(crate) fn take_output_hold() -> Option<OutputHold> {
    NEXT_OUTPUT.take()
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

#[must_use]
pub fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}
