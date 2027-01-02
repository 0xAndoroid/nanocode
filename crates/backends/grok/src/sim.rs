use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mutation {
    None = 0,
    CompactionSummaryLeaked = 1,
    CompactionUsageNotCounted = 2,
    ToolSchemaNameMismatch = 3,
    UserQueryUnwrapped = 4,
    CodeModeDisabled = 5,
    ToolImageDropped = 6,
    TodoReminderNotReset = 7,
    InstructionRevisionDropped = 8,
}

static ACTIVE: AtomicU8 = AtomicU8::new(Mutation::None as u8);

pub fn set_mutation(mutation: Mutation) {
    ACTIVE.store(mutation as u8, Ordering::Release);
}

pub fn clear_mutation() {
    ACTIVE.store(Mutation::None as u8, Ordering::Release);
}

#[must_use]
pub fn mutated(mutation: Mutation) -> bool {
    ACTIVE.load(Ordering::Acquire) == mutation as u8
}
