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
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

#[must_use]
pub fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}
