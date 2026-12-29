use std::{
    collections::VecDeque,
    future::Future,
    path::{Path, PathBuf},
    pin::pin,
    sync::{Arc, LazyLock, Weak},
    task::{Context, Poll, Wake, Waker},
    thread::{self, Thread, ThreadId},
    time::{Duration, Instant},
};

use nanocode_durability_core::{SqlAccess, StoreError};
use nanocode_sync::{AtomMap, watch};
use rusqlite::{Connection, ffi};

use crate::{backend, io};

static FILES: LazyLock<AtomMap<PathBuf, Weak<Queue>>> = LazyLock::new(AtomMap::new);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Write,
    Vacuum,
}

#[derive(Clone, Copy)]
struct Waiting {
    worker: ThreadId,
    kind: Kind,
}

#[derive(Clone, Default)]
struct Line {
    writers: VecDeque<Waiting>,
    charged: Duration,
    running_since: Option<Instant>,
}

impl Line {
    fn clock(&self, now: Instant) -> Duration {
        self.charged
            + self
                .running_since
                .map_or(Duration::ZERO, |start| now.saturating_duration_since(start))
    }

    // Watch notifications can coalesce, so only the queue can time each owner.
    fn change_owner(&mut self, now: Instant) {
        self.charged = self.clock(now);
        self.running_since = self.writers.front().and_then(|front| {
            (front.kind == Kind::Write || crate::sim::mutated(crate::sim::Mutation::VacuumCharged))
                .then_some(now)
        });
    }
}

struct Queue {
    path: PathBuf,
    line: watch::Sender<Line>,
}

impl Drop for Queue {
    fn drop(&mut self) {
        FILES.remove_if(&self.path, |queue| std::ptr::eq(queue.as_ptr(), self));
    }
}

pub fn writer_registered(path: &Path) -> bool {
    FILES.contains_key(path)
}

pub async fn writer_depth(path: &Path, depth: usize) -> bool {
    let Some(queue) = FILES.get(path).and_then(|entry| entry.upgrade()) else {
        return false;
    };
    let mut receiver = queue.line.subscribe();
    let arrived = receiver.wait_for(|line| line.writers.len() >= depth);
    matches!(
        nanocode_platform::timeout(crate::DEFAULT_BUSY, arrived).await,
        Ok(Ok(_))
    )
}

struct Unpark(Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

// A worker is a real thread outside any platform host's seed, so the queue waits on the real
// clock, as SQLite's busy handler does.
fn parked_until<F: Future>(deadline: Option<Instant>, future: F) -> Option<F::Output> {
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut context) {
            return Some(output);
        }
        let Some(deadline) = deadline else {
            thread::park();
            continue;
        };
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return None;
        }
        thread::park_timeout(left);
    }
}

struct Turn {
    queue: Arc<Queue>,
    worker: ThreadId,
}

impl Turn {
    fn enter(queue: &Arc<Queue>, busy: Duration, kind: Kind) -> Result<Self, StoreError> {
        let worker = thread::current().id();
        let turn = Self {
            queue: Arc::clone(queue),
            worker,
        };
        let mut joined = Duration::ZERO;
        queue.line.send_modify(|line| {
            let now = Instant::now();
            joined = line.clock(now);
            line.writers.push_back(Waiting { worker, kind });
            if line.writers.len() == 1 {
                line.change_owner(now);
            }
        });
        let mut receiver = queue.line.subscribe();
        loop {
            let now = Instant::now();
            let line = queue.line.borrow();
            let Some(front) = line.writers.front() else {
                return Err(StoreError::Backend(
                    "SQLite writer queue lost its owner".into(),
                ));
            };
            if front.worker == worker {
                break;
            }
            let elapsed = line.clock(now).saturating_sub(joined);
            if elapsed > busy || (elapsed == busy && line.running_since.is_some()) {
                return Err(backend(rusqlite::Error::SqliteFailure(
                    ffi::Error::new(ffi::SQLITE_BUSY),
                    Some("database is locked".into()),
                )));
            }
            let changed = receiver.wait_for(|next| {
                next.writers
                    .front()
                    .is_none_or(|owner| owner.worker != front.worker)
            });
            let deadline = line
                .running_since
                .and_then(|_| now.checked_add(busy - elapsed));
            if let Some(turned) = parked_until(deadline, changed) {
                turned.map_err(|_| crate::stopped())?;
            }
        }
        Ok(turn)
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        self.queue.line.send_modify(|line| {
            let owner = line
                .writers
                .front()
                .is_some_and(|entry| entry.worker == self.worker);
            line.writers.retain(|entry| entry.worker != self.worker);
            if owner {
                line.change_owner(Instant::now());
            }
        });
    }
}

pub(super) struct Writer {
    queue: Option<Arc<Queue>>,
    busy: Duration,
    turn: Option<Turn>,
}

impl Writer {
    pub(super) fn new(path: &Path, busy: Duration) -> Result<Self, StoreError> {
        let queue = if path.as_os_str().is_empty() || path == Path::new(":memory:") {
            None
        } else {
            let path = path.canonicalize().map_err(io)?;
            Some(FILES.update(|files| {
                if let Some(queue) = files.get(&path).and_then(Weak::upgrade) {
                    return queue;
                }
                let queue = Arc::new(Queue {
                    path: path.clone(),
                    line: watch::Sender::default(),
                });
                files.insert(path.clone(), Arc::downgrade(&queue));
                queue
            }))
        };
        Ok(Self {
            queue,
            busy,
            turn: None,
        })
    }

    pub(super) fn waiting(&self) -> bool {
        self.queue
            .as_ref()
            .is_some_and(|queue| queue.line.borrow().writers.len() > 1)
    }

    pub(super) fn run<T>(
        &mut self,
        connection: &Connection,
        access: SqlAccess,
        kind: Kind,
        work: impl FnOnce(&Self) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        let needs_turn = access != SqlAccess::Read;
        let wrap_transaction =
            needs_turn && access != SqlAccess::Autocommit && connection.is_autocommit();
        if needs_turn
            && self.turn.is_none()
            && let Some(queue) = &self.queue
        {
            self.turn = Some(Turn::enter(queue, self.busy, kind)?);
        }
        if wrap_transaction && let Err(error) = crate::execute(connection, crate::BEGIN_WRITE) {
            if connection.is_autocommit() {
                self.turn = None;
            }
            return Err(error);
        }
        let result = work(self);
        let result = if wrap_transaction {
            match result {
                Ok(value) => match crate::execute(connection, crate::COMMIT) {
                    Ok(()) => Ok(value),
                    Err(error) => {
                        if connection.is_autocommit() {
                            Err(StoreError::Unanswered {
                                call: "sqlite commit",
                                scope: error.to_string(),
                                within_ms: 0,
                            })
                        } else {
                            match crate::execute(connection, crate::ROLLBACK) {
                                Ok(()) => Err(if crate::is_sqlite_lock_error(&error) {
                                    StoreError::NotCommitted("SQLite commit was busy".to_owned())
                                } else {
                                    StoreError::NotCommitted(error.to_string())
                                }),
                                Err(rollback) => Err(StoreError::Unanswered {
                                    call: "sqlite commit rollback",
                                    scope: format!("commit: {error}; rollback: {rollback}"),
                                    within_ms: 0,
                                }),
                            }
                        }
                    }
                },
                Err(error) => {
                    if !connection.is_autocommit()
                        && let Err(rollback) = crate::execute(connection, crate::ROLLBACK)
                    {
                        Err(StoreError::Unanswered {
                            call: "sqlite rollback",
                            scope: rollback.to_string(),
                            within_ms: 0,
                        })
                    } else {
                        Err(error)
                    }
                }
            }
        } else {
            result
        };
        if connection.is_autocommit() {
            self.turn = None;
        }
        result
    }
}
