use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mutation {
    None,
    ConfiguredProvidersMissing,
    MovedForgetsResults,
    ReplayReruns,
    FactSyncSkipped,
    RevisionMissing,
    HostContextMissing,
    SteerRevisionIgnored,
    RevisionForgotten,
    OriginMissing,
    CompactionOriginMissing,
    XhighAsHigh,
    HarnessDefaultsHigh,
    SteerJoinsResponses,
    IgnoreWorkspaceOverride,
    DirectToolsIgnored,
    NestedResultUnparented,
    BusyIgnored,
    DefaultToolsMissing,
    CloseSkipped,
    ContentsCopied,
    SteerBoundaryPerProcess,
    RunSteeredMissing,
    CostDropped,
    PriorityOmitted,
    TranscriptRewritten,
    FactsResumeExecutes,
    FactsTurnUnseeded,
    FactsQueuedAbandonSkipped,
    FactsQueuedResultIgnored,
    FactsRoundUnreplayed,
    FactsSteerUnwritten,
    FactsSteerFoldIgnored,
    FoldedSettingsOverride,
    FactsJournalOnStore,
    FactsPromptOpens,
    FactsPromptTwice,
    FactsUndispatchedUnknown,
    FactsChildInMemory,
    FactsChildModelUnrestored,
    FactsForkInMemory,
    FactsForkSeedSkipped,
    FactsBatchInMemory,
    FactsDeferredChildInMemory,
    FactsForkBased,
    FactsCompactionSpliced,
    FactsStaleFoldKept,
    AbandonedCommitPoisons,
    FactsRoundSpliced,
    ForkIdMinted,
    FactsResultFormatted,
    FactsResultStamped,
    FactsForkOverHistory,
    FactsForkRequestsDropped,
    FactsChildUnrecorded,
    SteerPreemptsCell,
    ModelSteerWaits,
    SteerBoundaryRaces,
    SteerRetainDuplicates,
    SteerOrderBroken,
    CarryBeforeAttempt,
    RetryEventMissing,
    RetryAttemptLost,
    TimingDropped,
    SessionPrefixUnique,
    SessionPathsBeforeInstructions,
    ClearingSkipped,
    CompactionAdvancesOnResume,
    OverflowCompactionSkipped,
    CompactionOverflowNotRecovered,
    CompactionSnapshotMissing,
    CompactionContextDropped,
    CodeModeReminded,
    CancelAdmissionSkipsAttempt,
    ResumeRebuildsPrefix,
    PythonOnlyStaleTools,
    ForkPrefixDiverges,
    ToolsOrderShuffled,
    ClearingMediaEstimateDiverges,
    RawThoughtsEchoed,
    VertexConversationLabelOmitted,
    GatewayTrajectorySourceOmitted,
    UserRulesDropped,
    UserRulesDedupeDropped,
    ReopenRepeatsContext,
    EndAfterToolsIgnored,
    EndAfterToolsKeepsSteers,
    EndAfterToolsReminds,
    NowWaits,
    SteerDeadlineIgnored,
    NowKeepsOutput,
    TriggerClamped,
    ReopenKeepsRecordedModel,
    PinDropsOnSettings,
    DriftNoticeRepeats,
    CompactionKeepsPin,
    TransientForkPersists,
    TransientForkChangesCacheKey,
    SettingsChangeKeepsPin,
    TransientForkOwnIdentity,
    TransientForkWritesLogs,
    FactsPersistAdvances,
    TailDropped,
    TailTurnsUnmarked,
    RequestsPassCut,
    InstallOnlyWhenIdle,
    InstallUncommitted,
    PrepareWritesFact,
    SummaryUsesLivePin,
    CutSplitsContent,
    RevisionIgnored,
    TicketUsageInTurn,
    InstallBesideTurn,
    AdmissionUnguarded,
    UnfinishedTurnIgnored,
    UnfinishedTurnUntyped,
    UnfinishedInstallUnread,
    EmptySummaryInstalled,
    UnreportedSpendExact,
    UnsentUncounted,
    InstalledUnsentCountedTwice,
    ShutdownKeepsTicket,
    UnresolvedInstallKeepsDriver,
    ForkForgetsInstructions,
    UnsentPromptKept,
    TurnUnchecked,
    QueuedPromptWritten,
    EndLeavesSteerUnsettled,
    CancelBindsRetiredSteers,
    ToolResultPartsDropped,
    ToolResultBase64Kept,
    NestedToolResultBase64Kept,
    ProviderImageExposed,
    UnsentCellMoved,
    UnsentCellAnyOutcome,
    ModelCallSpanMissing,
    SubscriptionHarnessResetSkipped,
    ModelCallContextWindowMissing,
    ReportedModelDropped,
    RefusedPdfRecoverySkipped,
    FinishRecoverySkipped,
    OutputLimitRetryUsesContinuation,
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

pub fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}

pub fn transcript_prefix(old: &[u8], body: &[u8]) -> std::io::Result<usize> {
    crate::turn::transcript_prefix(std::io::BufReader::new(old), body)
}

#[doc(hidden)]
pub fn compaction_decision_for_sim(
    fold: &crate::AntigravityFold,
    requests: Vec<String>,
    turn: Option<String>,
    call: Option<u32>,
) -> crate::AntigravityDecision {
    crate::AntigravityDecision::Compacting(crate::fold::Compaction::new(
        requests,
        (
            nanocode_agent_core::ModelSelection::default(),
            nanocode_agent_core::Thinking::default(),
        ),
        fold.fast_mode(),
        (turn, call),
        fold.placed_steers(None),
    ))
}

#[doc(hidden)]
pub fn compaction_state_for_sim(
    fold: &crate::AntigravityFold,
    turn: &str,
) -> (bool, Vec<String>, usize) {
    let has_prompted = fold.prompted(turn).is_some();
    let pending = fold
        .resumed()
        .steers
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    (has_prompted, pending, fold.contents().len())
}
