use std::{
    future::Future,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use nanocode_sync::Atom;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AttemptBoundary {
    pub session_id: String,
    pub request_id: String,
    pub turn_id: String,
    pub attempt: u64,
    pub through: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttemptDecision {
    Continue,
    Finish,
}

type Answer = Option<(AttemptBoundary, AttemptDecision)>;
pub type BeforeAttempt =
    Arc<dyn Fn(AttemptBoundary) -> Pin<Box<dyn Future<Output = Answer> + Send>> + Send + Sync>;

#[derive(Clone)]
enum Phase {
    Ready(u64),
    Asking(u64),
    Superseded(u64),
    Finished(Arc<AttemptBoundary>),
    Stopping(u64),
    Interrupted,
    Lost,
}

struct Asking<'a> {
    phase: &'a Atom<Phase>,
    attempt: u64,
}

impl Drop for Asking<'_> {
    fn drop(&mut self) {
        self.phase.update(|phase| {
            if matches!(phase, Phase::Asking(attempt) if *attempt == self.attempt) {
                *phase = Phase::Superseded(self.attempt);
            }
        });
    }
}

pub struct AttemptGate {
    session_id: String,
    request_id: String,
    turn_id: String,
    through: AtomicU64,
    phase: Atom<Phase>,
    check: BeforeAttempt,
}

impl AttemptGate {
    pub fn new(
        session_id: String,
        request_id: String,
        turn_id: String,
        check: BeforeAttempt,
    ) -> Self {
        Self {
            session_id,
            request_id,
            turn_id,
            through: AtomicU64::new(0),
            phase: Atom::new(Phase::Ready(0)),
            check,
        }
    }

    pub(super) fn published(&self, seq: u64) {
        self.through.store(seq, Ordering::Release);
    }

    pub(super) async fn admit(
        &self,
        live: impl Fn() -> bool,
        closed: impl Future<Output = ()>,
    ) -> bool {
        let attempt = self.phase.update(|phase| match phase {
            Phase::Ready(last) | Phase::Superseded(last) if *last < u64::MAX => {
                let next = *last + 1;
                *phase = Phase::Asking(next);
                Some(next)
            }
            Phase::Stopping(_) => {
                *phase = Phase::Interrupted;
                None
            }
            Phase::Finished(_) | Phase::Interrupted => None,
            _ => {
                *phase = Phase::Lost;
                None
            }
        });
        let Some(attempt) = attempt else { return false };
        let _asking = Asking {
            phase: &self.phase,
            attempt,
        };
        let boundary = AttemptBoundary {
            session_id: self.session_id.clone(),
            request_id: self.request_id.clone(),
            turn_id: self.turn_id.clone(),
            attempt,
            through: self.through.load(Ordering::Acquire),
        };
        let answer = if live() {
            nanocode_sync::select! {
                () = closed => None,
                reply = (self.check)(boundary.clone()) => reply,
            }
        } else {
            None
        };
        let decision = answer.filter(|(ack, _)| *ack == boundary && live());
        self.phase.update(|phase| {
            if !matches!(phase, Phase::Asking(active) if *active == attempt) {
                return false;
            }
            *phase = match decision {
                Some((_, AttemptDecision::Continue)) => Phase::Ready(attempt),
                Some((_, AttemptDecision::Finish)) => Phase::Finished(Arc::new(boundary.clone())),
                None => Phase::Lost,
            };
            matches!(phase, Phase::Ready(_))
        })
    }

    pub fn invalidate(&self) {
        self.phase.update(|phase| match phase {
            Phase::Ready(last) => *phase = Phase::Stopping(*last),
            Phase::Asking(_) | Phase::Superseded(_) => *phase = Phase::Interrupted,
            Phase::Stopping(_) | Phase::Interrupted | Phase::Finished(_) | Phase::Lost => {}
        });
    }

    #[must_use]
    pub fn interrupted(&self) -> bool {
        self.phase.read(|phase| matches!(phase, Phase::Interrupted))
    }

    #[must_use]
    pub fn blocked(&self) -> bool {
        self.phase.read(|phase| !matches!(phase, Phase::Ready(_)))
    }

    #[must_use]
    pub fn finished(&self) -> Option<Arc<AttemptBoundary>> {
        self.phase.read(|phase| match phase {
            Phase::Finished(boundary) => Some(Arc::clone(boundary)),
            _ => None,
        })
    }

    #[must_use]
    pub fn acknowledged(&self) -> bool {
        self.phase.read(|phase| {
            matches!(
                phase,
                Phase::Ready(1..) | Phase::Stopping(1..) | Phase::Finished(_)
            )
        })
    }
}
