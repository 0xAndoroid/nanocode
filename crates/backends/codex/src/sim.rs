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
    FactsChildUnrecorded,
    FactsCacheKeyUnrestored,
    FactsContextUnreinjected,
    SharedPrefixCacheKey,
    TurnEnvelopeDropped,
    UnpricedAsZero,
    ResumedDeltaCleared,
    FactsSessionIdUnrestored,
    ResumedContinuationPolicyUnseeded,
    ContinuationRestoredAfterImageRewrite,
    TailSpliceDiscontinues,
    LegacyRestoreSplicesLiveTools,
    ChildInheritsParentSessionCacheKey,
    ServedTierIgnored,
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
    TransientForkChangesCacheKey,
    SettingsChangeKeepsPin,
    PythonOnlyShortOutput,
    PythonOnlyNativeSearch,
    LegacyPythonOnlyStaleTools,
    CacheWriteDetailsDropped,
    InterruptedResultDropped,
    SpliceKeepsRound,
    StoppedTurnInterrupted,
    CutCallKeepsResending,
    StoredImageSizeUsesUrlLen,
    TailLosesEffort,
    EmptySummaryInstalled,
    SummaryUsesOpenedPrefix,
    SummaryUsesOpenedEffort,
    SummaryLogged,
    ViolationKeepsSession,
    SummaryUngated,
    RenderedInstructionsForgotten,
    InstallKeepsNotice,
    RenderHoldsDriver,
    RetriedTurnCounted,
    AdmissionHoldsTurn,
    RoutedPromptUnordered,
    UnresolvedKeepsDriver,
    FailedTurnKeepsHistory,
    InstallBehindFailedTurn,
    CaptureBehindFailedTurn,
    BlockedInstallCounts,
    RefusedCompactionEndsTurn,
    RefusalCompactsAgain,
    TailRewindKeepsTurn,
    FirstTurnUnmarked,
    InstallKeepsForce,
    InstallMovesDeadline,
    InstallCompactsAgain,
    ForegroundForgetsInstall,
    TurnUnchecked,
    UnsentPromptKept,
    NoticeReadAsHost,
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

#[doc(hidden)]
pub use crate::model::run::responses::prefix_key_for_sim;
pub use crate::model::{BudgetPhase, persistent_budget_update};

#[doc(hidden)]
pub fn compaction_decision_for_sim(
    fold: &crate::durability::CodexFold,
    logical_turn: u64,
    owner: &str,
    pre_turn: bool,
) -> crate::durability::CodexDecision {
    crate::durability::CodexDecision::Compacting(Box::new(fold.compaction(
        logical_turn,
        owner,
        None,
        pre_turn,
    )))
}

#[doc(hidden)]
pub fn compaction_state_for_sim(
    fold: &crate::durability::CodexFold,
    check_steers: &[&str],
) -> (Option<String>, bool, Vec<String>, Vec<String>, usize) {
    let open = fold.open_turn().map(ToOwned::to_owned);
    let unprepared = fold.unprepared().is_some();
    let pending = fold
        .pending_steers()
        .into_iter()
        .map(|(id, _, _)| id)
        .collect();
    let placed = check_steers
        .iter()
        .filter(|id| {
            matches!(
                fold.steer(id),
                Some(crate::durability::SteerReceipt::Placed(_))
            )
        })
        .map(|id| (*id).to_owned())
        .collect();
    (open, unprepared, pending, placed, fold.history().len())
}

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

pub fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}

static INPUT_FILES_RELEASED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub fn release_input_files(released: bool) {
    INPUT_FILES_RELEASED.store(released, Ordering::SeqCst);
}

pub fn input_files_released() -> bool {
    INPUT_FILES_RELEASED.load(Ordering::Relaxed)
}

std::thread_local! {
    static MODEL_CUT_RELEASED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn release_model_cut(released: bool) {
    MODEL_CUT_RELEASED.set(released);
}

pub(crate) fn model_cut_released() -> bool {
    MODEL_CUT_RELEASED.get()
}
