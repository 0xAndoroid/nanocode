use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mutation {
    None,
    ExplicitLoginSymlinkFollowed,
    LoginReloadSymlinkFollowed,
    UpstreamPromptMutated,
    TurnRateLimitUnclassified,
    AnthropicFirstPartyRetarget,
    PromptCacheRetentionDropped,
    PromptCacheTtlDropped,
    CacheWriteDetailsDropped,
    CheckpointMissingNoFallback,
    CheckpointMissingReusesSocket,
    RecoveryIgnoresRetryHints,
    StoreFalseKeepsContinuation,
    UnsortedToolSchemaKeys,
    ChatCompactionRewritesSystem,
    ChatDropsPromptCacheKey,
    AnthropicSingleMessageBreakpoint,
    StoredWsRenewalDropsContinuation,
    GenerationEofRetried,
    GenerationEofBeforeSelection,
    AnthropicFileDropped,
    FileEstimatedByLength,
    RetainedFileUncharged,
    RejectedRetried,
    ModelProgressDeadlineDisabled,
    TailKeepsReasoning,
    TailDropsItem,
    TailRepeatsItem,
    RoutingHintDropped,
    RoutingHintUnscoped,
    HostTokensEmptyRefreshRejected,
    MissingRefreshSelectsHostTokens,
    HostTokenReloadUnchecked,
    ExpiredHostTokenSelected,
    HostTokenAccountIgnored,
    InvalidPayloadEchoesRawEvent,
    ReasoningSummaryDropped,
    ReasoningSummaryPartIdDropped,
    UsageLimitUnclassified,
    LimitResetCoolsCredential,
    FirstRetryPatientFloor,
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

pub fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}

pub fn renews_on_first_event(error: crate::ResponsesError) -> bool {
    crate::ResponsesServiceError::from(error)
        .with_connection_renewal(true)
        .can_renew_connection()
}

pub fn throttled_for(error: &crate::ResponsesError) -> Option<Option<std::time::Duration>> {
    error.throttled_for()
}
