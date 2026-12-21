use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Weak},
    thread::{self, ThreadId},
    time::Duration,
};

use nanocode_durability_core::{SqlAccess, StoreError};
use nanocode_sync::{AtomMap, block_on, watch};
use rusqlite::{Connection, ffi};

use crate::{backend, io};

static FILES: LazyLock<AtomMap<PathBuf, Weak<Queue>>> = LazyLock::new(AtomMap::new);

struct Queue {
    path: PathBuf,
    writers: watch::Sender<VecDeque<ThreadId>>,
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
    let mut receiver = queue.writers.subscribe();
    let arrived = receiver.wait_for(|writers| writers.len() >= depth);
    matches!(
        nanocode_platform::timeout(crate::DEFAULT_BUSY, arrived).await,
        Ok(Ok(_))
    )
}

struct Turn {
    queue: Arc<Queue>,
    worker: ThreadId,
}

impl Turn {
    fn enter(queue: &Arc<Queue>, busy: Duration) -> Result<Self, StoreError> {
        let worker = thread::current().id();
        let turn = Self {
            queue: Arc::clone(queue),
            worker,
        };
        queue
            .writers
            .send_modify(|writers| writers.push_back(worker));
        if queue.writers.borrow().front() != Some(&worker) {
            let mut receiver = queue.writers.subscribe();
            let ready = receiver.wait_for(|writers| writers.front() == Some(&worker));
            if !matches!(block_on(nanocode_platform::timeout(busy, ready)), Ok(Ok(_))) {
                return Err(backend(rusqlite::Error::SqliteFailure(
                    ffi::Error::new(ffi::SQLITE_BUSY),
                    Some("database is locked".into()),
                )));
            }
        }
        Ok(turn)
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        self.queue
            .writers
            .send_modify(|writers| writers.retain(|id| *id != self.worker));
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
                    writers: watch::Sender::default(),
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
            .is_some_and(|queue| queue.writers.borrow().len() > 1)
    }

    pub(super) fn run<T>(
        &mut self,
        connection: &Connection,
        access: SqlAccess,
        work: impl FnOnce(&Self) -> Result<T, StoreError>,
    ) -> Result<T, StoreError> {
        if access != SqlAccess::Read
            && self.turn.is_none()
            && let Some(queue) = &self.queue
        {
            self.turn = Some(Turn::enter(queue, self.busy)?);
        }
        let result = work(self);
        if connection.is_autocommit() {
            self.turn = None;
        }
        result
    }
}
