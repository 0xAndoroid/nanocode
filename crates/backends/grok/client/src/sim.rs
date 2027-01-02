use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ClientMutation {
    None,
    StoreNotFalse,
    PromptCacheKeyOmitted,
    ReasoningEncryptedDropped,
    ContextDetailsIgnored,
    ShouldRetryIgnored,
}

static CLIENT_MUTATION: AtomicU8 = AtomicU8::new(ClientMutation::None as u8);

pub fn mutate_client(mutation: ClientMutation) {
    CLIENT_MUTATION.store(mutation as u8, Ordering::SeqCst);
}

#[must_use]
pub fn client_mutated(mutation: ClientMutation) -> bool {
    CLIENT_MUTATION.load(Ordering::Relaxed) == mutation as u8
}
