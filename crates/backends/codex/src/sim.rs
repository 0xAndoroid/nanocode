use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mutation {
    None,
    AbandonedCommitPoisons,
    IdentifiedRefused,
    NudgeReplyReplacesFinal,
    SteerPreemptsCell,
    ExtractUnshifted,
    FactsResumeExecutes,
    FactsTurnUnseeded,
    CompactionUnclassified,
    CompactionTurnUncounted,
    CompactionKeepsReasoning,
    SettingsUnrestored,
    ContinuationUnrestored,
    ResultUntruncated,
    FactsRoundUnreplayed,
    FoldedSettingsOverride,
    FactsSteerReceiptsUnsupported,
    FactsSteerUnwritten,
    FactsSteerFoldIgnored,
    FactsPlacedSteerCarried,
    FactsChildInMemory,
    DeferredJournalOnStore,
    HistoryDiffedStale,
    UndispatchedUnknown,
    FactsStaleFoldKept,
    FactsBatchInMemory,
    FactsModelUnrestored,
    FactsTextUnrestored,
    FactsForkInMemory,
    FactsDeferredChildInMemory,
    FactsForkOverHistory,
    FactsForkSeedSkipped,
    FactsChildUnrecorded,
    FactsCacheKeyUnrestored,
    FactsUsageUnrestored,
    FactsOverflowUnrestored,
    FactsContextUnreinjected,
    SharedPrefixCacheKey,
    TurnEnvelopeDropped,
    UnpricedAsZero,
    UnsentDeltaCleared,
    FactsSessionIdUnrestored,
    ResumedContinuationPolicyUnseeded,
    ContinuationRestoredAfterImageRewrite,
    TailSpliceDiscontinues,
    LegacyRestoreSplicesLiveTools,
    ChildInheritsParentSessionCacheKey,
    ServedTierIgnored,
    TierLabelsReparsed,
    CallBillingLost,
    CallBillingReplayed,
    ToolFileOmitted,
    InputFileUngated,
    EndAfterToolsKeepsSteers,
    NowWaits,
    SteerDeadlineIgnored,
    TriggerIgnored,
    ReopenKeepsRecordedModel,
    PinDropsOnSettings,
    DriftNoticeRepeats,
    CompactionKeepsPin,
    NowKeepsOutput,
    CutUnsettled,
    CutUngated,
    TransientForkPersists,
    SettingsChangeKeepsPin,
    PythonOnlyShortOutput,
    PythonOnlyNativeSearch,
    InterruptedResultDropped,
    SpliceKeepsRound,
    StoppedTurnInterrupted,
    CutCallKeepsResending,
    StoredImageSizeUsesUrlLen,
    TailLosesEffort,
    EmptySummaryInstalled,
    SummaryKeepsRejectedImage,
    SummaryUsesOpenedPrefix,
    SummaryUsesOpenedEffort,
    SummaryLogged,
    ViolationKeepsSession,
    SummaryUngated,
    RenderedInstructionsForgotten,
    InstallKeepsNotice,
    RenderHoldsDriver,
    RetriedTurnCounted,
    RefusedTurnCounted,
    RejectedStartBlocksInstall,
    OverflowPassesCancel,
    OverflowDrainsRefills,
    InstallKeepsSettling,
    InstallDropsPrompt,
    InstallKeepsEndedPrompt,
    RoutedPromptUnordered,
    UnresolvedKeepsDriver,
    FailedTurnKeepsHistory,
    RefoldedHistoryRevised,
    InstallBehindFailedTurn,
    CaptureBehindFailedTurn,
    BlockedInstallCounts,
    TailRewindKeepsTurn,
    FirstTurnUnmarked,
    InstallKeepsForce,
    InstallMovesDeadline,
    TurnUnchecked,
    UnsentPromptKept,
    NoticeReadAsHost,
    QueuedPromptWritten,
    CancelQueuedNeedsAttempt,
    FactsFailureLeftPending,
    RetryableFailureEnded,
    RefusedStartBlocksInstall,
    EndedPromptAwaitsMedia,
    FinishedSettlesPrompt,
    SplitHistorySync,
    CompactionWithoutTemplate,
    ReportedModelDropped,
    CompactionUsageDropped,
    CancelLeavesToolUnsettled,
    SubmitDropsPendingOutput,
    ResumedDeltaReplayed,
    CompactionUnbounded,
    TitleThinkingIgnored,
    ReopenErrorDropped,
    PreCompactionSnapshotStale,
    PostCompactionContextDropped,
    WebSearchIncompleteAsSuccess,
    ImageOriginMissing,
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

#[doc(hidden)]
pub use crate::model::run::responses::prefix_key_for_sim;
pub use crate::model::{BudgetPhase, persistent_budget_update};

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

pub fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}

const NO_PRECONNECT: u8 = u8::MAX;

static FIRST_PRECONNECT_TIER: AtomicU8 = AtomicU8::new(NO_PRECONNECT);

pub(crate) fn preconnected(service_tier: crate::ServiceTier) {
    if FIRST_PRECONNECT_TIER.load(Ordering::SeqCst) == NO_PRECONNECT {
        FIRST_PRECONNECT_TIER.store(service_tier as u8, Ordering::SeqCst);
    }
}

pub fn forget_preconnect() {
    FIRST_PRECONNECT_TIER.store(NO_PRECONNECT, Ordering::SeqCst);
}

pub fn first_preconnect_tier() -> Option<crate::ServiceTier> {
    use crate::ServiceTier::{Fast, Priority, Standard, Ultrafast};
    let seen = FIRST_PRECONNECT_TIER.load(Ordering::SeqCst);
    [Standard, Priority, Fast, Ultrafast]
        .into_iter()
        .find(|service_tier| *service_tier as u8 == seen)
}

static INPUT_FILES_RELEASED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub fn release_input_files(released: bool) {
    INPUT_FILES_RELEASED.store(released, Ordering::SeqCst);
}

pub fn input_files_released() -> bool {
    INPUT_FILES_RELEASED.load(Ordering::Relaxed)
}
