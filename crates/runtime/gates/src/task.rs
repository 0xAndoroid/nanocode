use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use nanocode_durability_core::{Replay, Snapshot, StoredFact};
use nanocode_gatelog::{
    Accepted, Block, Call, ChunkKey, ClientId, Committed, Entry, GateStore, Hash, Head, InputClass,
    Key, LiveContext, Outcome, Session, Status, ValueKind,
};
use nanocode_sync::{Actor, AtomMap};

use crate::events::Followed;
use crate::effects::{Tools, Workspace};
use crate::extract::Extract;
use crate::facts::{AppendReceipt, FactWrite, Frontier, PromptWrite};
use crate::open::{Recovery, Unresolved};
use crate::writer::{Batch, GateSession, GatesError, Policy, Resumable};

macro_rules! owned {
    ($task:expr, |$session:ident| $body:expr) => {
        owned!($task, run, |$session| $body)
    };
    ($task:expr, $method:ident, |$session:ident| $body:expr) => {
        $task
            .actor
            .$method(move |$session: &mut GateSession| Box::pin(async move { $body }))
            .await
            .map_err(|_| GatesError::Stopped)?
    };
}

macro_rules! published {
    ($task:expr, $method:ident, |$session:ident| $body:expr) => {{
        let tip = Arc::clone(&$task.tip);
        owned!($task, $method, |$session| {
            let result: Result<(_, u64), GatesError> = $body;
            if let Ok((_, last)) = &result {
                tip.store(*last, Ordering::Release);
            }
            result
        })
    }};
}

#[derive(Clone)]
pub struct GateTask {
    actor: Actor<GateSession>,
    tip: Arc<AtomicU64>,
}

impl GateTask {
    pub async fn open(
        store: Arc<dyn GateStore>,
        session: Session,
        policy: Policy,
        workspace: Option<Arc<dyn Workspace>>,
    ) -> Result<Self, GatesError> {
        Self::from_session(GateSession::open(store, session, policy).await?, workspace)
    }

    pub(crate) fn last(&self) -> u64 {
        self.tip.load(Ordering::Acquire)
    }

    pub(crate) fn from_session(
        session: GateSession,
        workspace: Option<Arc<dyn Workspace>>,
    ) -> Result<Self, GatesError> {
        let opened = session.with_workspace(workspace);
        let actor = Actor::spawn(opened).map_err(|_| GatesError::Stopped)?;
        Ok(Self {
            actor,
            tip: Arc::default(),
        })
    }

    pub async fn open_resumed(
        store: Arc<dyn GateStore>,
        session: Session,
        policy: Policy,
        workspace: Option<Arc<dyn Workspace>>,
        live: LiveContext,
        prefetched: Vec<(Hash, Vec<u8>)>,
        prefetched_chunks: Vec<(ChunkKey, Vec<u8>)>,
    ) -> Result<Self, GatesError> {
        let session =
            GateSession::open_resumed(store, session, policy, live, prefetched, prefetched_chunks)
                .await?;
        Self::from_session(session, workspace)
    }

    pub(crate) async fn open_resumable(
        store: Arc<dyn GateStore>,
        session: Session,
        policy: Policy,
        workspace: Option<Arc<dyn Workspace>>,
        resumable: Resumable,
    ) -> Result<Self, GatesError> {
        let session = GateSession::open_resumable(store, session, policy, resumable).await?;
        Self::from_session(session, workspace)
    }

    pub async fn fenced(&self) -> Result<Option<Head>, GatesError> {
        Ok(owned!(self, |session| session.fenced()))
    }

    pub async fn unanswered(&self) -> Result<bool, GatesError> {
        owned!(self, |session| session.unanswered().await)
    }

    pub async fn head(&self) -> Result<Head, GatesError> {
        owned!(self, |session| session.live().map(|live| live.head()))
    }

    pub async fn input(
        &self,
        class: InputClass,
        id: ClientId,
        bytes: Vec<u8>,
    ) -> Result<Accepted, GatesError> {
        owned!(self, |session| session.input(class, id, &bytes))
    }

    pub async fn template(&self, digest: Hash, body: Vec<u8>) -> Result<(), GatesError> {
        owned!(self, |session| session.template(digest, &body).await)
    }

    pub async fn value(&self, what: ValueKind, bytes: Vec<u8>) -> Result<(), GatesError> {
        owned!(self, |session| session.value(what, bytes))
    }

    pub async fn output(
        &self,
        call: u64,
        blocks: Vec<Block>,
        cost: u64,
        retrievable: bool,
    ) -> Result<Option<Committed>, GatesError> {
        owned!(self, |session| session
            .output(call, blocks, cost, retrievable)
            .await)
    }

    pub async fn batch(&self, calls: Vec<Call>) -> Result<Batch, GatesError> {
        owned!(self, |session| session.batch(calls).await)
    }

    pub async fn result(
        &self,
        call: u64,
        block: u64,
        status: Status,
        bytes: Vec<u8>,
    ) -> Result<(), GatesError> {
        owned!(self, |session| session.result(call, block, status, &bytes))
    }

    pub async fn reply(&self, outcome: Outcome) -> Result<Committed, GatesError> {
        owned!(self, |session| session.reply(outcome).await)
    }

    pub async fn published(&self) -> Result<(), GatesError> {
        owned!(self, |session| session.published())
    }

    pub async fn tool_uses(&self, extract: Arc<dyn Extract>) -> Result<(), GatesError> {
        owned!(self, |session| session.tool_uses(&*extract).await)
    }

    pub async fn ack(&self) -> Result<Option<Committed>, GatesError> {
        owned!(self, run_to_completion, |session| session.ack().await)
    }

    pub(crate) async fn write_prompt(
        &self,
        write: PromptWrite,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
    ) -> Result<AppendReceipt, GatesError> {
        published!(self, run_to_completion, |session| session
            .write_prompt(write, &*extract, &*tools, &keys)
            .await)
        .map(|(receipt, _)| receipt)
    }

    pub(crate) async fn acknowledge_prompt(
        &self,
        id: ClientId,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
    ) -> Result<(), GatesError> {
        owned!(self, run_to_completion, |session| session
            .acknowledge_prompt(id, &*extract, &*tools, &keys)
            .await)
    }

    pub(crate) async fn ack_input(
        &self,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
        rejected: Arc<nanocode_sync::Atom<Option<String>>>,
    ) -> Result<(), GatesError> {
        owned!(self, run_to_completion, |session| {
            let result = async {
                session.drain(&*extract, &*tools, &keys).await?;
                session.ack().await.map(drop)
            }
            .await;
            if result.is_err() {
                if !session.facts.turn.is_empty() {
                    rejected.set(Some(session.facts.turn.clone()));
                }
                session.rollback(&*extract, &*tools, &keys).await?;
            }
            result
        })
    }

    pub async fn claim(&self) -> Result<(), GatesError> {
        owned!(self, |session| session.claim().await)
    }

    pub async fn verify_fence(&self) -> Result<(), GatesError> {
        owned!(self, |session| session.verify_fence().await)
    }

    pub async fn flush(&self) -> Result<Committed, GatesError> {
        owned!(self, |session| session.flush().await)
    }

    pub async fn unresolved(&self) -> Result<Vec<Unresolved>, GatesError> {
        owned!(self, |session| session.unresolved())
    }

    pub async fn recovered(
        &self,
        open: Unresolved,
        recovery: Recovery,
    ) -> Result<bool, GatesError> {
        owned!(self, |session| session.recovered(open, recovery))
    }

    pub async fn compact(
        &self,
        template: Hash,
        summary: Vec<u8>,
        retained: Vec<Entry>,
    ) -> Result<Committed, GatesError> {
        owned!(self, |session| session
            .compact(template, &summary, retained)
            .await)
    }

    pub async fn seen(&self, id: ClientId) -> Result<bool, GatesError> {
        self.held_input(id, false).await
    }

    pub(crate) async fn held_input(&self, id: ClientId, steer: bool) -> Result<bool, GatesError> {
        owned!(self, |session| session.writer().map(|writer| {
            (steer && writer.live().seen(&crate::input::proof_id(&id, true)))
                || writer.live().seen(&id)
                || writer
                    .pending()
                    .iter()
                    .any(|entry| matches!(entry, Entry::Input { id: known, .. } if *known == id))
        }))
    }

    pub(crate) async fn steer_read(&self, id: ClientId) -> Result<Option<bool>, GatesError> {
        owned!(self, |session| session.writer().map(|writer| {
            crate::open::steer_status(writer.live(), writer.pending(), id)
        }))
    }

    pub(crate) async fn apply(
        &self,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
        call: Option<String>,
    ) -> Result<(), GatesError> {
        owned!(self, run_to_completion, |session| {
            session.drain(&*extract, &*tools, &keys).await?;
            match call {
                Some(call) => session.gate_call(&call, &keys).await,
                None => Ok(()),
            }
        })
    }

    pub(crate) async fn abandon(
        &self,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
        call: String,
        reason: String,
        owners: Option<Arc<AtomMap<String, String>>>,
    ) -> Result<Option<String>, GatesError> {
        let tip = Arc::clone(&self.tip);
        owned!(self, |session| {
            if !crate::sim::mutated(crate::sim::Mutation::AbandonUndrained) {
                session.drain(&*extract, &*tools, &keys).await?;
            }
            let result = session.abandon_call(&call, &*extract, &keys, reason)?;
            if let Some(owners) = owners {
                owners.remove_if(&call, |owner| owner == session.session().id());
            }
            Ok(result.map(|(last, message)| {
                tip.store(last, Ordering::Release);
                message
            }))
        })
    }

    pub(crate) async fn pin(
        &self,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
        running: std::collections::HashSet<String>,
    ) -> Result<Option<Committed>, GatesError> {
        owned!(self, run_to_completion, |session| session
            .pinned(&*extract, &*tools, &keys, &running)
            .await)
    }

    pub(crate) async fn replay(
        &self,
        reader: Frontier,
        wanted: Option<(String, u32)>,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
    ) -> Result<(Replay, u64), GatesError> {
        published!(self, run, |session| {
            let wanted = wanted
                .as_ref()
                .map(|(family, format)| (family.as_str(), *format));
            session
                .replayed(&reader, wanted, &*extract, &*tools, &keys)
                .await
        })
    }

    pub(crate) async fn keep(
        &self,
        snapshot: Snapshot,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
    ) -> Result<bool, GatesError> {
        owned!(self, |session| session
            .kept(snapshot, &*extract, &*tools, &keys)
            .await)
    }

    pub(crate) async fn snapshot_due(&self, gates: u64, bytes: u64) -> Result<bool, GatesError> {
        owned!(self, |session| session.snapshot_due(gates, bytes))
    }

    pub(crate) async fn snapshot_budget(&self) -> Result<Option<u64>, GatesError> {
        owned!(self, |session| session.snapshot_budget())
    }

    pub(crate) async fn visit<R: Send + 'static>(
        &self,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
        visit: impl FnOnce(&mut dyn Iterator<Item = &StoredFact>) -> R + Send + 'static,
    ) -> Result<(R, u64), GatesError> {
        published!(self, run, |session| session
            .visited(&*extract, &*tools, &keys, visit)
            .await)
    }

    pub(crate) async fn fold_turns<S: Send + 'static>(
        &self,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
        state: S,
        fold: impl FnMut(&mut S, &StoredFact) + Send + 'static,
    ) -> Result<(S, u64), GatesError> {
        published!(self, run, |session| session
            .turns_folded(state, &*extract, &*tools, &keys, fold)
            .await)
    }

    pub(crate) async fn turn_index(
        &self,
        reader: Frontier,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
    ) -> Result<(crate::TurnIndex, u64), GatesError> {
        published!(self, run, |session| session
            .turn_indexed(&reader, &*extract, &*tools, &keys)
            .await)
    }

    pub(crate) async fn visit_sequenced<R: Send + 'static>(
        &self,
        reader: Frontier,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
        visit: impl FnOnce(&mut dyn Iterator<Item = (u64, &StoredFact)>) -> R + Send + 'static,
    ) -> Result<(R, u64), GatesError> {
        published!(self, run, |session| session
            .visited_sequenced(&reader, &*extract, &*tools, &keys, visit)
            .await)
    }

    pub(crate) async fn visit_from<S: Send + 'static>(
        &self,
        through: u64,
        turn: Option<String>,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
        state: S,
        visit: impl FnMut(&mut S, u64, &StoredFact) -> ControlFlow<()> + Send + 'static,
    ) -> Result<(S, u64), GatesError> {
        published!(self, run, |session| {
            let mut state = state;
            let mut visit = visit;
            let last = session
                .visited_from(
                    through,
                    turn.as_deref(),
                    &*extract,
                    &*tools,
                    &keys,
                    &mut |seq, fact| visit(&mut state, seq, fact),
                )
                .await?;
            Ok((state, last))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn events_from<S: Send + 'static>(
        &self,
        after: u64,
        turn: Option<String>,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
        state: S,
        visit: impl FnMut(&mut S, Option<u64>, &StoredFact) -> ControlFlow<()> + Send + 'static,
    ) -> Result<S, GatesError> {
        owned!(self, |session| {
            let mut state = state;
            let mut visit = visit;
            session
                .visited_events(
                    after,
                    turn.as_deref(),
                    &*extract,
                    &*tools,
                    &keys,
                    &mut |entry, fact| visit(&mut state, entry, fact),
                )
                .await?;
            Ok(state)
        })
    }

    pub(crate) async fn compacted_events(&self) -> Result<u64, GatesError> {
        owned!(self, |session| session
            .origin()
            .map(crate::events::Origin::compacted))
    }

    pub(crate) async fn follow_events<S: Send + 'static>(
        &self,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
        state: S,
        visit: impl FnMut(&mut S, Option<u64>, &StoredFact) + Send + 'static,
    ) -> Result<(S, Followed), GatesError> {
        owned!(self, |session| {
            let mut state = state;
            let mut visit = visit;
            let followed = session
                .followed_events(&*extract, &*tools, &keys, &mut |entry, fact| {
                    visit(&mut state, entry, fact);
                    ControlFlow::Continue(())
                })
                .await?;
            Ok((state, followed))
        })
    }

    pub(crate) async fn append(
        &self,
        reader: Frontier,
        after: Option<u64>,
        write: FactWrite,
        extract: Arc<dyn Extract>,
        tools: Arc<dyn Tools>,
        keys: Arc<AtomMap<String, Key>>,
    ) -> Result<AppendReceipt, GatesError> {
        published!(self, run_to_completion, |session| session
            .appended(&reader, after, write, &*extract, &*tools, &keys)
            .await)
        .map(|(receipt, _)| receipt)
    }
}
