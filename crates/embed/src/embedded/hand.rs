use std::{fmt, sync::Arc};

use nanocode::tools::attachment::AttachmentError;

use super::{Error, Keep, Session, Settlement, options::Hand};
use crate::sim::{Mutation, mutated};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandRefusal {
    NotBound,
    Connected,
    TurnActive,
    ForkOpen,
    Drained,
    Transient,
}

impl fmt::Display for HandRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotBound => "this session was not opened with a hand",
            Self::Connected => "this session's hand is still connected",
            Self::TurnActive => "a session turn is active",
            Self::ForkOpen => "a transient fork of this session is open",
            Self::Drained => "this session's foreground was drained",
            Self::Transient => "a transient session uses its source's hand",
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandEnded {
    pub reason: String,
}

impl Hand {
    pub(super) fn runner(&self) -> nanocode::Runner {
        let runner = nanocode::Runner::connect(self.endpoint.as_str())
            .token(self.token.as_str())
            .replace()
            .call_timeout(self.call_timeout)
            .connect_within(self.connect_timeout);
        match self.reconnect_within {
            Some(within) => runner.reconnect_within(within),
            None => runner,
        }
    }
}

impl Session {
    pub(crate) fn executors(&self) -> nanocode::CodeModeExecutors {
        self.host.runtime.runner_pool().code_mode_executors()
    }

    pub(crate) fn hand_connected(&self) -> bool {
        self.executors().hand_connected()
    }

    pub fn hand_ended(&self) -> impl Future<Output = Option<HandEnded>> + Send + use<> + 'static {
        let ended = self.host.runtime.runner_pool().replacement_ended();
        async move { ended.await.map(|reason| HandEnded { reason }) }
    }

    pub(super) async fn require_hand(&self) -> Result<(), Error> {
        if !self.host.config.replace {
            return Ok(self.host.replacement_hand().await?);
        }
        if self.keep == Keep::Stored
            && !self.hand_connected()
            && !mutated(Mutation::StartWithoutHand)
        {
            return Err(Error::NoHand);
        }
        self.host.bound_hand();
        Ok(())
    }

    pub(super) async fn describe_hand(&self) -> Result<(), Error> {
        if self.host.config.replace {
            self.host.bound_hand();
            return Ok(());
        }
        Ok(self.host.replacement_hand().await?)
    }

    fn between_runs(&self) -> Result<(), Error> {
        let refusal = if self.keep == Keep::Transient {
            HandRefusal::Transient
        } else if !self.host.config.replace {
            HandRefusal::NotBound
        } else if !self.agent.turn_controls().is_empty() {
            HandRefusal::TurnActive
        } else if Arc::strong_count(&self.forks) > 1 && !mutated(Mutation::OpenForkIgnored) {
            HandRefusal::ForkOpen
        } else if matches!(self.settlement, Settlement::Sealed(_)) {
            HandRefusal::Drained
        } else {
            return Ok(());
        };
        Err(Error::HandRefused(refusal))
    }

    pub async fn detach_hand(&mut self) -> Result<(), Error> {
        self.between_runs()?;
        let pool = self.host.runtime.runner_pool();
        self.agent
            .detach_attachment(Box::pin(async move {
                pool.detach_replacement()
                    .await
                    .map_err(|error| error.to_string())
            }))
            .await
            .map_err(|error| Error::Host(error.into()))?;
        if !mutated(Mutation::ForegroundOwnerKept) {
            self.settlement = Settlement::Fresh;
        }
        Ok(())
    }

    pub async fn attach_hand(&mut self, hand: Hand) -> Result<(), Error> {
        self.between_runs()?;
        if self.hand_connected() {
            return Err(Error::HandRefused(HandRefusal::Connected));
        }
        self.detach_hand().await?;
        self.host
            .runtime
            .runner_pool()
            .attach_replacement(hand.runner(), &hand.name)
            .await
            .map_err(|error| match error {
                AttachmentError::HandChanged => Error::HandChanged,
                error => Error::Host(error.into()),
            })?;
        self.host.bound_hand();
        Ok(())
    }
}
