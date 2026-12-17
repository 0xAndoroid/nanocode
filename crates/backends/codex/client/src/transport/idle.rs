use std::{future::Future, time::Duration};

use nanocode_platform::Instant;
use nanocode_sync::Atom;

use super::ResponsesError;

pub(crate) const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(300);

pub(crate) const STALLED: &str = "the stream stalled";

#[derive(Default)]
pub(crate) struct IdleTimer(Option<nanocode_platform::Sleep>);

impl IdleTimer {
    pub(crate) async fn within<T>(
        &mut self,
        timeout: Duration,
        read: impl Future<Output = T>,
    ) -> Option<T> {
        let deadline = nanocode_platform::now() + timeout;
        let sleep = self
            .0
            .get_or_insert_with(|| nanocode_platform::Sleep::until(deadline));
        let mut read = std::pin::pin!(read);
        loop {
            nanocode_sync::select! {
                value = &mut read => return Some(value),
                () = &mut *sleep => {
                    if nanocode_platform::now() >= deadline {
                        self.0 = None;
                        return None;
                    }
                    sleep.reset(deadline);
                }
            }
        }
    }
}

pub(crate) struct HedgeProgress(Atom<Instant>);

impl HedgeProgress {
    pub(crate) fn new() -> Self {
        Self(Atom::new(nanocode_platform::now() + STREAM_IDLE_TIMEOUT))
    }

    pub(crate) fn record(&self) {
        self.0.set(nanocode_platform::now() + STREAM_IDLE_TIMEOUT);
    }

    pub(crate) async fn wait<T>(&self, race: impl Future<Output = T>) -> Result<T, ResponsesError> {
        let mut race = std::pin::pin!(race);
        loop {
            if let Ok(result) = nanocode_platform::timeout_at(*self.0.get(), &mut race).await {
                return Ok(result);
            }
            if nanocode_platform::now() >= *self.0.get() {
                return Err(ResponsesError::ReceiveTimeout {
                    seconds: STREAM_IDLE_TIMEOUT.as_secs(),
                });
            }
        }
    }
}
