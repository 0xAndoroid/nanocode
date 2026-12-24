use super::*;
use nanocode_durability_core::{StoreError, StoreFuture};
use nanocode_gatelog::{
    ChunkKey, ChunkSink, Encoded, GateError, GateStore, Hash, Head, LiveSink, Session, Tip,
};

#[derive(Default)]
pub(super) struct Losing {
    inner: MemoryGates,
    landed: Atom<Option<bool>>,
    silent: AtomicBool,
}

impl Losing {
    pub(super) fn lose_next(&self, landed: bool) {
        self.landed.set(Some(landed));
    }
}

impl GateStore for Losing {
    fn claim<'a>(&'a self, session: &'a Session) -> StoreFuture<'a, Result<Head, StoreError>> {
        self.inner.claim(session)
    }

    fn tip<'a>(&'a self, session: &'a Session) -> StoreFuture<'a, Result<Option<Tip>, StoreError>> {
        if self.silent.swap(false, Ordering::AcqRel) {
            return Box::pin(async {
                Err(StoreError::Backend("the store did not answer".to_owned()))
            });
        }
        self.inner.tip(session)
    }

    fn append<'a>(
        &'a self,
        session: &'a Session,
        head: Head,
        gate: &'a Encoded,
    ) -> StoreFuture<'a, Result<Head, GateError>> {
        self.append_templated(session, head, gate, &[], &[])
    }

    fn append_templated<'a>(
        &'a self,
        session: &'a Session,
        head: Head,
        gate: &'a Encoded,
        templates: &'a [Hash],
        uploads: &'a [(Hash, &'a [u8])],
    ) -> StoreFuture<'a, Result<Head, GateError>> {
        Box::pin(async move {
            let lost = self.landed.update(Option::take);
            if lost != Some(false) {
                let head = self
                    .inner
                    .append_templated(session, head, gate, templates, uploads)
                    .await?;
                if lost.is_none() {
                    return Ok(head);
                }
            }
            self.silent.store(true, Ordering::Release);
            Err(GateError::Uncertain)
        })
    }

    fn keeps_records(&self) -> bool {
        self.inner.keeps_records()
    }

    fn put_record<'a>(
        &'a self,
        session: &'a Session,
        body: &'a [u8],
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.inner.put_record(session, body)
    }

    fn compare_record<'a>(
        &'a self,
        session: &'a Session,
        expected: Option<&'a [u8]>,
        body: &'a [u8],
    ) -> StoreFuture<'a, Result<bool, StoreError>> {
        self.inner.compare_record(session, expected, body)
    }

    fn records(&self) -> StoreFuture<'_, Result<Vec<(String, Vec<u8>)>, StoreError>> {
        self.inner.records()
    }

    fn live<'a>(
        &'a self,
        session: &'a Session,
        sink: &'a mut dyn LiveSink,
    ) -> StoreFuture<'a, Result<Head, StoreError>> {
        self.inner.live(session, sink)
    }

    fn chunks<'a>(
        &'a self,
        session: &'a Session,
        keys: &'a [ChunkKey],
        sink: &'a mut dyn ChunkSink,
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.inner.chunks(session, keys, sink)
    }

    fn template<'a>(
        &'a self,
        digest: &'a Hash,
    ) -> StoreFuture<'a, Result<Option<Vec<u8>>, StoreError>> {
        self.inner.template(digest)
    }

    fn put_template<'a>(
        &'a self,
        digest: &'a Hash,
        body: &'a [u8],
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.inner.put_template(digest, body)
    }
}
