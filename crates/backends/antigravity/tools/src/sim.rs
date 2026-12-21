use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mutation {
    None,
    CloseEndsWholeShell,
    CloseForgetsLateCommand,
    FailedPollReleases,
    CloseKeepsPolling,
    OwnerIsConversation,
    OutputKept,
    LogRewritten,
    StepsRepeat,
    EnvironmentDropped,
    ReadMediaAsText,
    ReadImageDropped,
    ReadImageStructuredDropped,
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

pub fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}

static NOTICES_DROPPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_notices_dropped(dropped: bool) {
    NOTICES_DROPPED.store(dropped, Ordering::SeqCst);
}

pub fn notices_dropped() -> bool {
    NOTICES_DROPPED.load(Ordering::Relaxed)
}
