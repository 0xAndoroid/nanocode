use std::{
    cell::Cell,
    sync::atomic::{AtomicU8, Ordering},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mutation {
    None,
    FillKeepsAbandoned,
    AcquireIgnoresDeadline,
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

pub fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}

type SendMessage = Box<dyn FnOnce()>;

thread_local! {
    static AFTER_COUNT: Cell<Option<SendMessage>> = const { Cell::new(None) };
}

pub fn send_after_message_count(send: impl FnOnce() + 'static) {
    assert!(AFTER_COUNT.replace(Some(Box::new(send))).is_none());
}

pub(crate) fn after_message_count() {
    if let Ok(Some(send)) = AFTER_COUNT.try_with(Cell::take) {
        send();
    }
}
