use std::{
    cell::Cell,
    sync::atomic::{AtomicU8, AtomicU64, Ordering},
    time::Duration,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mutation {
    None,
    UncountedPolls,
    UncheckedDrive,
    StaleWaiters,
    StrandsRefused,
    RefusesServed,
    UnchainedSearch,
    StrayWake,
    ForeignDrive,
    Unroused,
    StrandsBlocked,
    StrandsCompacted,
    StrandsPolled,
}

static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);
static PAUSE_NS: AtomicU64 = AtomicU64::new(0);
static THREADS_REFUSED: AtomicU64 = AtomicU64::new(0);

pub fn mutate(mutation: Mutation) {
    MUTATION.store(mutation as u8, Ordering::SeqCst);
}

pub fn pause_before_drive(pause: Duration) {
    let nanos = u64::try_from(pause.as_nanos()).expect("a pause fits in u64 nanoseconds");
    PAUSE_NS.store(nanos, Ordering::SeqCst);
}

type Wake = Box<dyn FnOnce() + Send>;

thread_local! {
    static COMPETING_TURN: Cell<Option<Wake>> = const { Cell::new(None) };
}

pub fn compete_on_next_pause(wake: impl FnOnce() + Send + 'static) {
    assert!(COMPETING_TURN.replace(Some(Box::new(wake))).is_none());
}

pub(crate) fn mutated(mutation: Mutation) -> bool {
    MUTATION.load(Ordering::Relaxed) == mutation as u8
}

pub(crate) fn pause() {
    let nanos = PAUSE_NS.load(Ordering::Relaxed);
    if nanos == 0 {
        return;
    }
    let Some(wake) = COMPETING_TURN.take() else {
        std::thread::sleep(Duration::from_nanos(nanos));
        return;
    };
    let reactor = crate::reactor::home().expect("the driver has a reactor");
    std::thread::scope(|scope| {
        scope.spawn(move || {
            wake();
            while !reactor.try_turn(Some(Duration::ZERO), || false, || {}) {
                std::thread::yield_now();
            }
        });
    });
}

pub fn rescue() {
    crate::reactor::rescue();
}

pub fn refuse_threads(count: u64) {
    THREADS_REFUSED.store(count, Ordering::SeqCst);
}

pub(crate) fn refuses_thread() -> bool {
    THREADS_REFUSED.load(Ordering::Relaxed) > 0
        && THREADS_REFUSED
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                left.checked_sub(1)
            })
            .is_ok()
}
