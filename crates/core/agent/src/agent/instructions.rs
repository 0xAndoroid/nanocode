use std::{
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use nanocode_sync::Atom;

use super::{
    backend::{
        BackendFuture,
        sim::{Mutation, mutated},
    },
    compaction::CompactionId,
};
use crate::{NanocodeError, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstructionsFor {
    Turn,
    Install(CompactionId),
}

pub type InstructionsSource =
    Arc<dyn Fn(InstructionsFor) -> BackendFuture<Result<String>> + Send + Sync>;

#[derive(Clone)]
pub(super) struct Answer {
    asked: u64,
    text: Option<Arc<str>>,
}

pub(super) type Asking = Box<dyn FnOnce() -> BackendFuture<Result<Answer>> + Send>;

struct Shared {
    live: Atom<Answer>,
    asks: AtomicU64,
    source: Atom<Option<InstructionsSource>>,
}

#[derive(Clone)]
pub struct LiveInstructions(Arc<Shared>);

impl LiveInstructions {
    #[must_use]
    pub fn new(text: Option<Arc<str>>) -> Self {
        Self(Arc::new(Shared {
            live: Atom::new(Answer { asked: 0, text }),
            asks: AtomicU64::new(0),
            source: Atom::new(None),
        }))
    }

    #[must_use]
    pub fn text(&self) -> Option<Arc<str>> {
        self.0.live.read(|live| live.text.clone())
    }

    fn source(&self) -> Option<InstructionsSource> {
        Option::clone(&self.0.source.get())
    }

    pub(super) fn set_source(&self, source: Option<InstructionsSource>) {
        self.0.source.set(source);
    }

    pub(super) fn carry(&self, from: &Self) {
        if let Some(source) = from.source() {
            self.set_source(Some(source));
            if mutated(Mutation::ReopenForgetsText) {
                return;
            }
            self.0.live.set(Answer {
                asked: 0,
                text: from.text(),
            });
        }
    }

    pub(super) fn asking(&self, reason: InstructionsFor) -> Option<Asking> {
        let source = self.source()?;
        let shared = Arc::clone(&self.0);
        Some(Box::new(move || {
            let asked = shared.asks.fetch_add(1, Ordering::AcqRel) + 1;
            let answer = source(reason);
            Box::pin(async move {
                Ok(Answer {
                    asked,
                    text: Some(answer.await?.into()),
                })
            })
        }))
    }

    pub(super) async fn ask_turn(&self, cancelled: impl Future<Output = ()>) -> Result<()> {
        let Some(ask) = self.asking(InstructionsFor::Turn) else {
            return Ok(());
        };
        let answer = nanocode_sync::select! {
            answer = ask() => answer,
            () = cancelled => Err(NanocodeError::TurnCancelled),
        };
        match answer {
            Err(_) if mutated(Mutation::FailedAnswerIgnored) => Ok(()),
            answer => {
                self.accept(answer?);
                Ok(())
            }
        }
    }

    pub(super) fn accept(&self, answer: Answer) {
        self.0.live.update(|live| {
            let later = answer.asked > live.asked || mutated(Mutation::EarlierAnswerWins);
            if answer.text == live.text {
                if mutated(Mutation::EqualAnswerCounts) {
                    live.asked = live.asked.max(answer.asked);
                }
            } else if later {
                live.clone_from(&answer);
            }
        });
    }
}
