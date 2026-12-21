use std::{pin::pin, sync::Arc};

use nanocode_platform::{Duration, Instant};
use nanocode_sync::future::{Either, select};
use nanocode_sync::watch;

#[derive(Clone, Copy)]
struct Span {
    banked: Duration,
    since: Option<Instant>,
}

#[derive(Clone)]
pub struct Uptime {
    origin: Instant,
    span: Arc<watch::Sender<Span>>,
}

impl Uptime {
    #[must_use]
    pub fn connected() -> Self {
        let origin = nanocode_platform::now();
        Self {
            origin,
            span: Arc::new(watch::Sender::new(Span {
                banked: Duration::ZERO,
                since: Some(origin),
            })),
        }
    }

    pub fn up(&self) {
        self.span.send_if_modified(|span| {
            if span.since.is_some() {
                return false;
            }
            span.since = Some(nanocode_platform::now());
            true
        });
    }

    pub fn down(&self) {
        self.span.send_if_modified(|span| {
            let Some(since) = span.since.take() else {
                return false;
            };
            span.banked += nanocode_platform::now().saturating_duration_since(since);
            true
        });
    }

    fn counting(span: Span) -> bool {
        span.since.is_some() || crate::sim::mutated(crate::sim::Mutation::DeadlineCountsOffline)
    }

    #[must_use]
    pub fn now(&self) -> Instant {
        let now = nanocode_platform::now();
        if crate::sim::mutated(crate::sim::Mutation::DeadlineCountsOffline) {
            return now;
        }
        let span = *self.span.borrow();
        let live = span
            .since
            .map_or(Duration::ZERO, |since| now.saturating_duration_since(since));
        self.origin + span.banked + live
    }

    pub async fn sleep_until(&self, deadline: Instant) {
        let mut changes = self.span.subscribe();
        loop {
            let span = *changes.borrow_and_update();
            if !Self::counting(span) {
                if changes.changed().await.is_err() {
                    return;
                }
                continue;
            }
            let Some(left) = deadline
                .checked_duration_since(self.now())
                .filter(|left| !left.is_zero())
            else {
                return;
            };
            if let Either::Right((Err(_), _)) = select(
                pin!(nanocode_platform::sleep(left)),
                pin!(changes.changed()),
            )
            .await
            {
                return;
            }
        }
    }

    pub async fn timeout<F: Future>(&self, limit: Duration, future: F) -> Option<F::Output> {
        let expiry = async {
            match self.now().checked_add(limit) {
                Some(deadline) => self.sleep_until(deadline).await,
                None => std::future::pending().await,
            }
        };
        match select(pin!(future), pin!(expiry)).await {
            Either::Left((output, _)) => Some(output),
            Either::Right(_) => None,
        }
    }
}
