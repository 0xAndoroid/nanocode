use nanocode::{
    durability::{StoreError, StoreFuture},
    gates::{
        SharedGates,
        log::{
            ChunkKey, ChunkSink, Encoded, GateError, GateStore, Hash, Head, LiveSink, Session,
            SnapshotSink, Tip,
        },
    },
};

use super::{OpenOptions, host};

struct ForkSource {
    inner: SharedGates,
}

pub(super) async fn open(
    options: &mut OpenOptions,
    model: &nanocode::ModelSelection,
) -> host::Result<(
    nanocode::durability::SessionStore,
    nanocode_agent_host::GateLogs,
)> {
    let inner = nanocode::gates::home_gates(&options.home).await?;
    if let Some(id) = &options.resume_session_id
        && let Some(record) = inner.record(&Session::new(id)).await?
        && let Some(workspace) = nanocode::durability::StateSummary::from_record(&record)?
            .and_then(|record| record.scope)
    {
        options.cwd = workspace;
    }
    host::gate_store(std::sync::Arc::new(ForkSource { inner }), model, true)
}

fn read_only() -> StoreError {
    StoreError::Backend("a transient fork cannot write its source session".into())
}

impl GateStore for ForkSource {
    fn keeps_records(&self) -> bool {
        self.inner.keeps_records()
    }

    fn record<'a>(
        &'a self,
        session: &'a Session,
    ) -> StoreFuture<'a, Result<Option<Vec<u8>>, StoreError>> {
        self.inner.record(session)
    }

    fn reads_snapshots(&self) -> bool {
        self.inner.reads_snapshots()
    }

    fn snapshot_rows<'a>(
        &'a self,
        session: &'a Session,
        sink: &'a mut dyn SnapshotSink,
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.inner.snapshot_rows(session, sink)
    }

    fn snapshot_rows_and_tip<'a>(
        &'a self,
        session: &'a Session,
        sink: &'a mut dyn SnapshotSink,
    ) -> StoreFuture<'a, Result<Option<Tip>, StoreError>> {
        self.inner.snapshot_rows_and_tip(session, sink)
    }

    fn tip<'a>(&'a self, session: &'a Session) -> StoreFuture<'a, Result<Option<Tip>, StoreError>> {
        self.inner.tip(session)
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

    fn claim<'a>(&'a self, _: &'a Session) -> StoreFuture<'a, Result<Head, StoreError>> {
        Box::pin(async { Err(read_only()) })
    }

    fn append<'a>(
        &'a self,
        _: &'a Session,
        _: Head,
        _: &'a Encoded,
    ) -> StoreFuture<'a, Result<Head, GateError>> {
        Box::pin(async { Err(GateError::Backend(read_only())) })
    }

    fn put_template<'a>(
        &'a self,
        _: &'a Hash,
        _: &'a [u8],
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        Box::pin(async { Err(read_only()) })
    }
}
