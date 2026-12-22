use std::sync::Arc;

use nanocode_sync::{Budget, Reservation};

pub(super) const MAX_BUFFERED_FRAMES: usize = 1024;
pub(super) const SOCKET_MESSAGE_BYTES: u64 = 64 << 20;
pub(super) const REFUSED: &str = "callback budget exhausted; not invoked";
pub(super) const RETIRED: &str = "outcome unknown; result no longer replayable; not retried";

#[derive(Clone)]
pub(super) struct Limits {
    pub calls: Budget,
    pub bytes: Budget,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            calls: Budget::bounded(MAX_BUFFERED_FRAMES as u64),
            bytes: Budget::bounded(4 * SOCKET_MESSAGE_BYTES),
        }
    }
}

impl Limits {
    pub fn reserve(&self, bytes: usize) -> Option<Arc<Reservation>> {
        self.bytes.try_reserve(bytes as u64).map(Arc::new)
    }
}

pub(super) fn origin(call_id: &str) -> &str {
    call_id
        .rsplit_once("/code-")
        .map_or(call_id, |(origin, _)| origin)
}
