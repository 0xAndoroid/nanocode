use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mutation {
    None,
    NestedEndsFirst,
    NestedStartsFirst,
    HeldSkipsTools,
    UnsharedToolMetadata,
    FailureDropsDelivered,
    LostDispatchWarning,
    ClippedDispatchWarning,
    BindsPostCell,
    ForceRemote10sYield,
    ExecDescPlatformDrift,
    DeadlineCountsOffline,
    SupersedeSkipsHold,
    SupersedeSkipsReset,
    CompactDropsFlags,
    LoseCallbackAnswer,
    SkipCallbackRetire,
    PythonTimeoutNoAdvice,
    PythonWithoutDescription,
    PreemptSkipsFirstHand,
    PreemptForgetsHand,
    HandFactsFromHost,
    DetachClearsBinding,
    DetachLeavesRunning,
    SessionEndUnconfirmed,
    RetireRepliesEarly,
    ForkReachesNewHand,
    ForegroundPinKept,
    AttachIgnoresPlace,
    AttachKeepsFacts,
    EndedHandConnected,
    RecoverShortCircuitsUnsent,
    CompositeMissReturnsUnsent,
    CompositeRefusalReturnsUnknown,
    StaleAdmissionDispatches,
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

pub fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}

#[cfg(any(not(target_family = "wasm"), feature = "local-cells"))]
pub fn nested_overlap(calls: &[crate::embedded::NestedToolCall]) -> (u64, u64) {
    crate::code_mode::nested_overlap(calls)
}

#[cfg(not(target_family = "wasm"))]
pub fn python_timeout(
    context: &nanocode_home::SessionContext,
    timeout: Option<std::time::Duration>,
) -> String {
    crate::code_mode::pyrepl::interrupted_timeout(context, None, timeout)
}
