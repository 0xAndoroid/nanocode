use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::{
        Arc, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};

use nanocode_sync::watch;
use serde::{Deserialize, Serialize};
use serde_json::{Value, value::RawValue};

use nanocode_cell_journal::{JournalEntry, SharedJournal};
use nanocode_sync::{Atom, Inbox, OnceCell, Set, mpsc, oneshot};

use crate::embedded::{HostFuture, NestedToolCall};
use nanocode_tool_contracts::CellGate;

pub const CELL_JOURNAL_VERSION: u32 = 1;

pub const CELL_JOURNAL_DROPPED: u32 = 0;

pub(super) const UNKNOWN_OUTCOME: &str = "This nested call was running when its cell moved to another host; its outcome is unknown. Do not assume it did not run or automatically repeat it.";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellJournal {
    pub version: u32,
    pub cell_id: u64,
    pub session_id: String,
    pub origin_call_id: String,
    #[serde(default)]
    pub observer_call_id: Option<String>,
    #[serde(default)]
    pub observer_yield_ms: Option<u64>,
    #[serde(default)]
    pub observer_since_ms: Option<u64>,
    pub script: String,
    pub tools: Arc<[Value]>,
    #[serde(default)]
    pub stored: BTreeMap<String, Arc<RawValue>>,
    #[serde(default)]
    pub started_at_ms: Option<u64>,
    #[serde(default)]
    pub prelude: bool,
    pub yield_time_ms: u64,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    pub content_returned: u64,
    pub entries: Vec<JournalEntry>,
    #[serde(default)]
    pub calls: Vec<JournaledCall>,
    #[serde(default)]
    pub finished: bool,
    #[serde(skip)]
    pub unloaded: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JournaledCall {
    pub id: u64,
    pub call_id: String,
    pub name: String,
    pub input: Value,
    #[serde(default)]
    pub host: bool,
    pub state: JournaledCallState,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum JournaledCallState {
    Queued,
    Running,
    Completed { encoded: String, success: bool },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellJournalHeader {
    pub version: u32,
    pub origin_call_id: String,
    pub script: String,
    pub tools: Arc<[Value]>,
    #[serde(default)]
    pub stored: BTreeMap<String, Arc<RawValue>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at_ms: Option<u64>,
    #[serde(default)]
    pub prelude: bool,
    pub yield_time_ms: u64,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellJournalUpdate {
    pub session_id: String,
    pub cell_id: u64,
    pub seq: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<CellJournalHeader>,
    pub entries_from: usize,
    #[serde(default)]
    pub entries: Vec<JournalEntry>,
    #[serde(default)]
    pub calls: Vec<Arc<JournaledCall>>,
    #[serde(default)]
    pub observer_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observer_yield_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observer_since_ms: Option<u64>,
    #[serde(default)]
    pub content_returned: u64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub finished: bool,
}

pub trait CellJournalSink: Send + Sync + 'static {
    fn retains_all_dispatched_calls(&self) -> bool {
        false
    }

    fn save(&self, update: CellJournalUpdate) -> HostFuture<'static, Result<(), String>>;

    fn forget(&self, session_id: &str, cell_id: u64) -> HostFuture<'static, ()>;

    fn load(&self, _session_id: &str) -> HostFuture<'static, Result<Vec<CellJournal>, String>> {
        Box::pin(async {
            if crate::sim::mutated(crate::sim::Mutation::WriteOnlySinkClaimsEmpty) {
                return Ok(Vec::new());
            }
            Err("cell journal sink does not support listing".to_owned())
        })
    }

    fn load_for_recovery(
        &self,
        session_id: &str,
    ) -> HostFuture<'static, Result<(Vec<CellJournal>, bool), String>> {
        let complete = self.retains_all_dispatched_calls();
        let loading = self.load(session_id);
        Box::pin(async move { loading.await.map(|cells| (cells, complete)) })
    }

    fn load_cell(
        &self,
        session_id: &str,
        cell_id: u64,
    ) -> HostFuture<'static, Result<Option<CellJournal>, String>> {
        let loading = self.load(session_id);
        Box::pin(async move {
            Ok(loading
                .await?
                .into_iter()
                .find(|journal| journal.cell_id == cell_id && !journal.unloaded))
        })
    }

    fn save_stored(
        &self,
        _session_id: &str,
        _stored: String,
    ) -> HostFuture<'static, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }

    fn load_stored(
        &self,
        _session_id: &str,
    ) -> HostFuture<'static, Result<Option<String>, String>> {
        Box::pin(async { Ok(None) })
    }
}

impl CellJournalHeader {
    #[must_use]
    pub const fn is_dropped(&self) -> bool {
        self.version == CELL_JOURNAL_DROPPED
    }
}

impl CellJournalUpdate {
    #[must_use]
    pub fn is_dropped(&self) -> bool {
        self.header
            .as_ref()
            .is_some_and(CellJournalHeader::is_dropped)
    }
}

impl CellJournal {
    #[must_use]
    pub const fn is_dropped(&self) -> bool {
        self.version == CELL_JOURNAL_DROPPED
    }

    #[must_use]
    pub fn fold(updates: impl IntoIterator<Item = CellJournalUpdate>) -> Option<Self> {
        let mut updates = updates.into_iter().collect::<Vec<_>>();
        updates.sort_by_key(|update| update.seq);
        let start = updates.iter().position(|update| update.header.is_some())?;
        let mut updates = updates.into_iter().skip(start);
        let mut first = updates.next()?;
        let header = first.header.take()?;
        let mut journal = Self {
            version: header.version,
            cell_id: first.cell_id,
            session_id: first.session_id.clone(),
            origin_call_id: header.origin_call_id,
            observer_call_id: None,
            observer_yield_ms: None,
            observer_since_ms: None,
            script: header.script,
            tools: header.tools,
            stored: header.stored,
            started_at_ms: header.started_at_ms,
            prelude: header.prelude,
            yield_time_ms: header.yield_time_ms,
            max_output_tokens: header.max_output_tokens,
            content_returned: 0,
            entries: Vec::new(),
            calls: Vec::new(),
            finished: false,
            unloaded: false,
        };
        if journal.is_dropped() && !crate::sim::mutated(crate::sim::Mutation::DroppedFoldsSuffix) {
            journal.observer_call_id = first.observer_call_id;
            return Some(journal);
        }
        let mut calls = BTreeMap::new();
        let mut seq = first.seq;
        for update in std::iter::once(first).chain(updates) {
            if update.seq != seq
                || update.cell_id != journal.cell_id
                || update.entries_from > journal.entries.len()
            {
                break;
            }
            seq = seq.saturating_add(1);
            let known = journal.entries.len() - update.entries_from;
            journal
                .entries
                .extend(update.entries.into_iter().skip(known));
            for call in update.calls {
                calls.insert(call.id, call);
            }
            if update.observer_call_id.is_some() {
                journal.observer_call_id = update.observer_call_id;
                journal.observer_yield_ms = update.observer_yield_ms;
            }
            if update.observer_since_ms.is_some() {
                journal.observer_since_ms = update.observer_since_ms;
            }
            journal.content_returned = journal.content_returned.max(update.content_returned);
            journal.finished |= update.finished;
        }
        journal.calls = journal.undelivered(calls);
        Some(journal)
    }

    fn undelivered(&self, mut calls: BTreeMap<u64, Arc<JournaledCall>>) -> Vec<JournaledCall> {
        let delivered = self
            .entries
            .iter()
            .filter_map(|entry| match entry {
                JournalEntry::Result { id, .. } => Some(*id),
                _ => None,
            })
            .collect::<HashSet<_>>();
        for entry in &self.entries {
            if let JournalEntry::Call {
                id,
                name,
                input,
                host,
            } = entry
                && !delivered.contains(id)
            {
                calls.entry(*id).or_insert_with(|| {
                    Arc::new(JournaledCall {
                        id: *id,
                        call_id: format!("{}/code-{id}", self.origin_call_id),
                        name: name.clone(),
                        input: input.clone(),
                        host: *host,
                        state: JournaledCallState::Queued,
                    })
                });
            }
        }
        calls
            .into_values()
            .filter(|call| !delivered.contains(&call.id))
            .map(Arc::unwrap_or_clone)
            .collect()
    }

    fn held_bytes(&self) -> usize {
        let whole = json_bytes(self);
        if !crate::sim::mutated(crate::sim::Mutation::HeldSkipsTools) {
            return whole;
        }
        let tools = json_bytes(&self.tools);
        assert!(
            tools <= whole,
            "a journal's tools are part of its serialized form"
        );
        whole - tools
    }

    pub fn unknown_calls(&self) -> impl Iterator<Item = &JournaledCall> {
        self.calls
            .iter()
            .filter(|call| matches!(call.state, JournaledCallState::Running))
    }

    pub(super) fn stored_values(&self) -> HashMap<String, Arc<RawValue>> {
        self.stored
            .iter()
            .map(|(key, value)| (key.clone(), Arc::clone(value)))
            .collect()
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CellJournalState {
    pub cells: usize,
    pub held: usize,
    pub running_calls: usize,
    pub replayable: bool,
}

impl CellJournalState {
    #[must_use]
    pub const fn settled(&self) -> bool {
        self.replayable && self.held == self.cells && self.running_calls == 0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CellHold {
    None,
    Wait,
    Replay,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MovedCells {
    pub turn: String,
    pub run: u32,
    pub cells: Vec<CellJournal>,
}

#[derive(Clone, Default)]
pub struct CellJournals(Arc<Journals>);

type RestoreGate = (watch::Receiver<bool>, Arc<AtomicUsize>);

#[derive(Default)]
struct Journals {
    cells: Atom<Vec<Weak<CellRecord>>>,
    held: Atom<Set<String>>,
    restored: Atom<HashMap<String, Arc<Restored>>>,
    pending: Atom<HashMap<String, RestoreGate>>,
    finished: Atom<Vec<RetiredCell>>,
    dormant: Atom<Vec<(Arc<CellJournal>, Arc<Restored>)>>,
    loading: Atom<nanocode_sync::OrdMap<String, watch::Sender<bool>>>,
    loaded: Atom<Set<String>>,
    listed: Atom<Set<String>>,
    calls: Atom<Set<(String, String)>>,
    next_cells: Atom<nanocode_sync::OrdMap<String, u64>>,
    preempted: Atom<Set<String>>,
    stored: Atom<HashMap<String, HashMap<String, Arc<RawValue>>>>,
    saving_stored: Arc<OnceCell<StoredJobs>>,
    sink: Option<Arc<dyn CellJournalSink>>,
}

pub(super) struct Persistence {
    sink: Arc<dyn CellJournalSink>,
    saving: OnceCell<SavingJobs>,
    saving_stored: Arc<OnceCell<StoredJobs>>,
    queued: Inbox<Arc<JournaledCall>>,
    origin: Origin,
    journals: CellJournals,
}

#[derive(Clone, Copy)]
enum Origin {
    Fresh,
    Restored,
    Finished,
}

struct Loading {
    journals: CellJournals,
    session_id: String,
}

impl Drop for Loading {
    fn drop(&mut self) {
        let done = self
            .journals
            .0
            .loading
            .update(|loading| loading.remove(self.session_id.as_str()));
        if let Some(done) = done {
            done.send_replace(true);
        }
    }
}

#[derive(Clone)]
struct RetiredCell {
    session_id: String,
    cell_id: u64,
    sink: Arc<dyn CellJournalSink>,
    saving: Option<SavingJobs>,
}

impl RetiredCell {
    async fn forget_now(&self) {
        if let Some(jobs) = &self.saving {
            let (reply, stopped) = oneshot::channel();
            let stopped = match jobs.send((SavingJob::Stop, Some(reply))) {
                Ok(()) => stopped.await.is_ok_and(|stopped| stopped.is_ok()),
                Err(_) => false,
            };
            if !stopped {
                unsaved(self.cell_id, &SAVING_STOPPED);
            }
        }
        self.sink.forget(&self.session_id, self.cell_id).await;
    }
}

const SAVING_STOPPED: &str = "the journal's saving task stopped";

const SAVE_FAILED: &str = "an earlier save of the cell's journal failed";

enum SavingJob {
    Persist {
        record: Arc<CellRecord>,
        started: Vec<(u64, u8)>,
    },
    Finish(Arc<CellRecord>),
    Drop(Arc<CellRecord>),
    Stop,
}

type SavingJobs = mpsc::UnboundedSender<(SavingJob, Option<oneshot::Sender<Saved>>)>;

type Saved = Result<(), String>;

type StoredJob = (
    Arc<CellRecord>,
    Arc<Atom<HashMap<String, Arc<RawValue>>>>,
    oneshot::Sender<Result<(), String>>,
);

type StoredJobs = mpsc::UnboundedSender<StoredJob>;

impl Persistence {
    const fn restored(&self) -> bool {
        !matches!(self.origin, Origin::Fresh)
    }

    fn jobs(&self) -> std::io::Result<&SavingJobs> {
        if let Some(jobs) = self.saving.get() {
            return Ok(jobs);
        }
        let _ = self.saving.set(start_saving(self.origin)?);
        Ok(self
            .saving
            .get()
            .expect("the saving task is set before it is read"))
    }

    fn queue(&self, job: SavingJob) -> std::io::Result<()> {
        self.jobs()?
            .send((job, None))
            .map_err(|_| std::io::Error::other(SAVING_STOPPED))
    }

    async fn save(&self, job: SavingJob) -> std::io::Result<Saved> {
        let (reply, saved) = oneshot::channel();
        self.jobs()?
            .send((job, Some(reply)))
            .map_err(|_| std::io::Error::other(SAVING_STOPPED))?;
        saved
            .await
            .map_err(|_| std::io::Error::other(SAVING_STOPPED))
    }

    async fn save_stored(
        &self,
        record: Arc<CellRecord>,
        stored: Arc<Atom<HashMap<String, Arc<RawValue>>>>,
    ) -> Result<(), String> {
        let jobs = self
            .saving_stored
            .get_or_try_init(|| std::future::ready(start_saving_stored()))
            .await
            .map_err(|error| error.to_string())?;
        let (reply, saved) = oneshot::channel();
        jobs.send((record, stored, reply))
            .map_err(|_| SAVING_STOPPED.to_owned())?;
        saved.await.map_err(|_| SAVING_STOPPED.to_owned())?
    }
}

fn start_saving(origin: Origin) -> std::io::Result<SavingJobs> {
    let (jobs, mut received) =
        mpsc::unbounded_channel::<(SavingJob, Option<oneshot::Sender<Saved>>)>();
    super::spawn_owner(async move {
        let mut saving = match origin {
            Origin::Fresh | Origin::Restored => Saving::Unsaved,
            Origin::Finished => Saving::Stopped,
        };
        while let Some((job, reply)) = received.recv().await {
            let saving = &mut saving;
            let work = async move {
                match job {
                    SavingJob::Persist { record, started } => record.save(saving, &started).await,
                    SavingJob::Finish(record) => {
                        record.save_finished(saving).await;
                        Ok(())
                    }
                    SavingJob::Drop(record) => {
                        record.discard(saving).await;
                        Ok(())
                    }
                    SavingJob::Stop => {
                        *saving = Saving::Stopped;
                        Ok(())
                    }
                }
            };
            match reply {
                Some(reply) => super::answer(reply, work).await,
                None => drop(work.await),
            }
        }
    })?;
    Ok(jobs)
}

fn start_saving_stored() -> std::io::Result<StoredJobs> {
    let (jobs, mut received) = mpsc::unbounded_channel::<StoredJob>();
    super::spawn_owner(async move {
        while let Some((record, stored, reply)) = received.recv().await {
            super::answer(reply, async move { record.write_stored(&stored).await }).await;
        }
    })?;
    Ok(jobs)
}

enum Saving {
    Unsaved,
    Saved {
        persisted: usize,
        next_seq: u64,
        calls: nanocode_sync::OrdMap<u64, u8>,
        observer_call_id: Option<String>,
        observer_yield_ms: Option<u64>,
        observer_since_ms: Option<u64>,
        content_returned: u64,
    },
    Dropped {
        observer_call_id: Option<String>,
    },
    Unmarked,
    Stopped,
    Failed {
        observer_call_id: Option<String>,
    },
}

struct Observed {
    call_id: Option<String>,
    yield_ms: Option<u64>,
    since_ms: Option<u64>,
    content_returned: u64,
}

fn changed_marks(
    saving: &Saving,
    entries: &[JournalEntry],
    observed: &Observed,
    calls: &[Arc<JournaledCall>],
) -> Option<nanocode_sync::OrdMap<u64, u8>> {
    let Saving::Saved {
        calls: saved,
        observer_call_id,
        observer_yield_ms,
        observer_since_ms,
        content_returned,
        ..
    } = saving
    else {
        return Some(nanocode_sync::OrdMap::new());
    };
    let unchanged = entries.is_empty()
        && *observer_call_id == observed.call_id
        && *observer_yield_ms == observed.yield_ms
        && *observer_since_ms == observed.since_ms
        && *content_returned == observed.content_returned
        && calls
            .iter()
            .all(|call| saved.get(&call.id) == Some(&call_mark(&call.state)));
    (!unchanged).then(|| saved.clone())
}

const fn call_mark(state: &JournaledCallState) -> u8 {
    match state {
        JournaledCallState::Queued => 0,
        JournaledCallState::Running => 1,
        JournaledCallState::Completed { .. } => 2,
    }
}

#[must_use]
pub struct PendingRestore {
    journals: CellJournals,
    session_id: String,
    ready: watch::Sender<bool>,
    waiting: Arc<AtomicUsize>,
}

impl PendingRestore {
    #[must_use]
    pub fn waiting(&self) -> usize {
        self.waiting.load(Ordering::Acquire)
    }

    pub fn restore(
        self,
        cells: Vec<CellJournal>,
        fallback: Option<String>,
        outcomes: HashMap<String, (Value, bool)>,
    ) {
        self.journals
            .restore(&self.session_id, cells, fallback, outcomes);
    }
}

impl Drop for PendingRestore {
    fn drop(&mut self) {
        let mine = self.ready.subscribe();
        self.journals.0.pending.update(|pending| {
            if pending
                .get(&self.session_id)
                .is_some_and(|(waiting, _)| waiting.same_channel(&mine))
            {
                pending.remove(&self.session_id);
            }
        });
        self.ready.send_replace(true);
    }
}

#[derive(Clone)]
pub(super) struct Restored {
    pub(super) cells: Vec<CellJournal>,
    pub(super) fallback: Option<String>,
    pub(super) outcomes: HashMap<String, (Value, bool)>,
}

impl Restored {
    fn held_bytes(&self) -> usize {
        let cells = self
            .cells
            .iter()
            .map(CellJournal::held_bytes)
            .sum::<usize>();
        let fallback = self.fallback.as_ref().map_or(0, String::len);
        let outcomes = self
            .outcomes
            .iter()
            .map(|(call_id, (outcome, _))| call_id.len() + json_bytes(outcome))
            .sum::<usize>();
        cells + fallback + outcomes
    }
}

struct Counted(usize);

impl std::io::Write for Counted {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 += bytes.len();
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn json_bytes(value: &impl Serialize) -> usize {
    let mut counted = Counted(0);
    serde_json::to_writer(&mut counted, value).expect("a held journal serializes");
    counted.0
}

impl CellJournals {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn held_bytes(&self) -> usize {
        let mut counted = HashSet::new();
        let restored = self.0.restored.read(|restored| {
            restored
                .iter()
                .map(|(session_id, restored)| {
                    counted.insert(Arc::as_ptr(restored));
                    session_id.len() + restored.held_bytes()
                })
                .sum::<usize>()
        });
        let dormant = self.0.dormant.read(|dormant| {
            dormant
                .iter()
                .map(|(journal, restored)| {
                    let shared = if counted.insert(Arc::as_ptr(restored)) {
                        restored.held_bytes()
                    } else {
                        0
                    };
                    journal.held_bytes() + shared
                })
                .sum::<usize>()
        });
        let stored = self.0.stored.read(|stored| {
            stored
                .iter()
                .map(|(session_id, values)| {
                    session_id.len()
                        + values
                            .iter()
                            .map(|(key, value)| key.len() + value.get().len())
                            .sum::<usize>()
                })
                .sum::<usize>()
        });
        restored + dormant + stored
    }

    #[must_use]
    pub fn with_sink(sink: Arc<dyn CellJournalSink>) -> Self {
        Self(Arc::new(Journals {
            sink: Some(sink),
            ..Journals::default()
        }))
    }

    pub(super) fn persistence(&self) -> Option<Persistence> {
        self.0.sink.as_ref().map(|sink| Persistence {
            sink: Arc::clone(sink),
            saving: OnceCell::new(),
            saving_stored: Arc::clone(&self.0.saving_stored),
            queued: Inbox::default(),
            origin: Origin::Fresh,
            journals: self.clone(),
        })
    }

    pub(super) fn restored_persistence(&self, finished: bool) -> Option<Persistence> {
        let origin = if finished {
            Origin::Finished
        } else {
            Origin::Restored
        };
        self.persistence().map(|persistence| Persistence {
            origin,
            ..persistence
        })
    }

    fn seen(&self, session_id: &str, cell_id: u64) {
        let next = cell_id.saturating_add(1);
        self.0.next_cells.update(|cells| {
            if cells.get(session_id).is_none_or(|known| *known < next) {
                cells.insert(session_id.to_owned(), next);
            }
        });
    }

    pub(super) fn reserve_cell_id(&self, session_id: &str, floor: u64) -> u64 {
        self.0.next_cells.update(|cells| {
            let cell_id = cells.get(session_id).copied().unwrap_or(0).max(floor);
            cells.insert(session_id.to_owned(), cell_id.saturating_add(1));
            cell_id
        })
    }

    pub(super) fn retire_dropped(&self, journal: &CellJournal) {
        let Some(sink) = &self.0.sink else {
            return;
        };
        self.retire(&RetiredCell {
            session_id: journal.session_id.clone(),
            cell_id: journal.cell_id,
            sink: Arc::clone(sink),
            saving: None,
        });
    }

    fn retire(&self, retired: &RetiredCell) {
        self.0.finished.update(|finished| {
            let known = finished.iter().any(|cell| {
                cell.cell_id == retired.cell_id && cell.session_id == retired.session_id
            });
            if !known {
                finished.push(retired.clone());
            }
        });
    }

    pub(super) async fn finished(&self, record: &Arc<CellRecord>) {
        let replaying = record.update(|status| {
            let replaying = status.life.replaying();
            status.life = CellLife::Retired;
            replaying
        });
        let Some(persistence) = record.persistence.as_ref().filter(|_| !record.ungated()) else {
            return;
        };
        let retired = RetiredCell {
            session_id: record.session_id.clone(),
            cell_id: record.cell_id,
            sink: Arc::clone(&persistence.sink),
            saving: persistence.saving.get().cloned(),
        };
        if crate::sim::mutated(crate::sim::Mutation::FinishedKeepsCell) {
            std::mem::forget(Arc::clone(record));
        }
        self.retire(&retired);
        record.mark_finished(replaying).await;
    }

    pub(super) async fn release_finished(&self, session_id: &str) {
        self.forget_finished(session_id).await;
        let dormant = self.0.dormant.update(|dormant| {
            let (released, kept): (Vec<_>, Vec<_>) = std::mem::take(dormant)
                .into_iter()
                .partition(|(journal, _)| journal.session_id == session_id);
            *dormant = kept;
            released
        });
        if let Some(sink) = &self.0.sink {
            for (journal, _) in dormant {
                sink.forget(&journal.session_id, journal.cell_id).await;
            }
        }
    }

    fn take_finished(&self, session_id: &str) -> Vec<RetiredCell> {
        self.0.finished.update(|finished| {
            let (released, kept): (Vec<_>, Vec<_>) = std::mem::take(finished)
                .into_iter()
                .partition(|record| record.session_id == session_id);
            *finished = kept;
            released
        })
    }

    pub(super) fn forget_finished(&self, session_id: &str) -> HostFuture<'static, ()> {
        let late = crate::sim::mutated(crate::sim::Mutation::BeginTurnDrainsLate);
        let taken = (!late).then(|| self.take_finished(session_id));
        let journals = self.clone();
        let session_id = session_id.to_owned();
        Box::pin(async move {
            let retired = taken.unwrap_or_else(|| journals.take_finished(&session_id));
            for cell in retired {
                cell.forget_now().await;
            }
        })
    }

    pub(super) async fn load(&self, session_id: &str) {
        let Some(sink) = &self.0.sink else {
            return;
        };
        while !self.0.loaded.read(|loaded| loaded.contains(session_id)) {
            match self.loading(session_id) {
                Ok(loading) => {
                    if !self.0.loaded.read(|loaded| loaded.contains(session_id)) {
                        self.load_now(sink, session_id).await;
                        self.0
                            .loaded
                            .update(|loaded| loaded.insert(session_id.to_owned()));
                    }
                    drop(loading);
                }
                Err(_) if crate::sim::mutated(crate::sim::Mutation::ConcurrentLoadSkipsWait) => {
                    return;
                }
                Err(mut loaded) => drop(loaded.wait_for(|loaded| *loaded).await),
            }
        }
    }

    fn loading(&self, session_id: &str) -> Result<Loading, watch::Receiver<bool>> {
        let done = watch::channel(false).0;
        let loader = self.0.loading.update(|loading| {
            let loader = loading.get(session_id).cloned();
            if loader.is_none() {
                loading.insert(session_id.to_owned(), done.clone());
            }
            loader
        });
        match loader {
            Some(loader) => Err(loader.subscribe()),
            None => Ok(Loading {
                journals: self.clone(),
                session_id: session_id.to_owned(),
            }),
        }
    }

    async fn load_now(&self, sink: &Arc<dyn CellJournalSink>, session_id: &str) {
        match sink.load_for_recovery(session_id).await {
            Ok((cells, complete)) => {
                if complete {
                    self.0.calls.update(|calls| {
                        for cell in &cells {
                            calls.insert((cell.session_id.clone(), cell.origin_call_id.clone()));
                            if let Some(observer) = &cell.observer_call_id {
                                calls.insert((cell.session_id.clone(), observer.clone()));
                            }
                        }
                    });
                    self.0
                        .listed
                        .update(|listed| listed.insert(session_id.to_owned()));
                }
                self.restore(session_id, cells, None, HashMap::new());
            }
            Err(error) => nanocode_trace::warn!(
                target: "nanocode_code_mode",
                %error,
                "stored Code Mode cell journals could not be loaded"
            ),
        }
        let stored = sink.load_stored(session_id).await.and_then(|stored| {
            stored.map_or_else(
                || Ok(HashMap::new()),
                |stored| {
                    serde_json::from_str::<HashMap<String, Box<RawValue>>>(&stored)
                        .map_err(|error| error.to_string())
                },
            )
        });
        match stored {
            Ok(stored) if stored.is_empty() => {}
            Ok(stored) => {
                let stored = stored
                    .into_iter()
                    .map(|(key, value)| (key, Arc::from(value)))
                    .collect::<HashMap<_, _>>();
                self.0.stored.update(|sessions| {
                    sessions.insert(session_id.to_owned(), stored.clone());
                });
            }
            Err(error) => nanocode_trace::warn!(
                target: "nanocode_code_mode",
                %error,
                "stored Code Mode values could not be loaded"
            ),
        }
    }

    pub(super) fn take_stored(&self, session_id: &str) -> Option<HashMap<String, Arc<RawValue>>> {
        self.0
            .stored
            .try_update(|sessions| sessions.remove(session_id))
    }

    pub(super) async fn discard_restored(&self, session_id: &str) {
        let Some(restored) = self.take_restored(session_id) else {
            return;
        };
        if let Some(sink) = &self.0.sink {
            for journal in restored.cells {
                sink.forget(&journal.session_id, journal.cell_id).await;
            }
        }
    }

    pub(super) fn keep_dormant(&self, journal: CellJournal, restored: &Arc<Restored>) {
        let journal = Arc::new(journal);
        self.0
            .dormant
            .update(|dormant| dormant.push((Arc::clone(&journal), Arc::clone(restored))));
    }

    pub(super) async fn whole(&self, journal: Arc<CellJournal>) -> Option<CellJournal> {
        if !journal.unloaded {
            return Some(Arc::unwrap_or_clone(journal));
        }
        let sink = self.0.sink.as_ref()?;
        match sink.load_cell(&journal.session_id, journal.cell_id).await {
            Ok(Some(whole)) => {
                assert!(
                    !whole.unloaded,
                    "a sink loads a cell it was asked for whole"
                );
                Some(whole)
            }
            Ok(None) => None,
            Err(error) => {
                nanocode_trace::warn!(
                    target: "nanocode_code_mode",
                    cell_id = journal.cell_id,
                    %error,
                    "a finished Code Mode cell's journal could not be loaded to revive it"
                );
                None
            }
        }
    }

    pub(super) fn take_dormant(
        &self,
        session_id: &str,
        call_id: &str,
    ) -> Option<(Arc<CellJournal>, Arc<Restored>)> {
        self.0.dormant.update(|dormant| {
            let index = dormant.iter().position(|(journal, _)| {
                journal.session_id == session_id
                    && (journal.origin_call_id == call_id
                        || journal.observer_call_id.as_deref() == Some(call_id))
            })?;
            Some(dormant.swap_remove(index))
        })
    }

    pub(super) fn never_recorded(&self, session_id: &str, call_id: &str) -> bool {
        self.0.listed.read(|listed| listed.contains(session_id))
            && !self
                .0
                .calls
                .read(|calls| calls.contains(&(session_id.to_owned(), call_id.to_owned())))
    }

    pub(super) fn register(&self, record: &Arc<CellRecord>) {
        if self
            .0
            .sink
            .as_ref()
            .is_some_and(|sink| sink.retains_all_dispatched_calls())
        {
            self.0.calls.update(|calls| {
                calls.insert((record.session_id.clone(), record.origin_call_id.clone()))
            });
        } else {
            self.0.listed.update(|listed| listed.remove(&record.session_id));
        }
        let record = Arc::downgrade(record);
        self.0.cells.update(|cells| {
            cells.retain(|cell| cell.strong_count() > 0);
            cells.push(Weak::clone(&record));
        });
    }

    /// Let a steer cut short the call of `session_id` that a move cut and
    /// the runtime recovers (`CodeModeRuntime::recover_with_updates`), as it
    /// cuts any `wait` short. Off by default: a moved subagent's runtime
    /// steers it with its resume note at once, and that note must not cut
    /// its recovered `exec` short.
    pub fn preempt_recovery(&self, session_id: &str) {
        self.0
            .preempted
            .update(|preempted| preempted.insert(session_id.to_owned()));
    }

    /// Whether [`Self::preempt_recovery`] marked `session_id`.
    #[must_use]
    pub fn preempts_recovery(&self, session_id: &str) -> bool {
        self.0
            .preempted
            .read(|preempted| preempted.contains(session_id))
    }

    #[must_use]
    pub fn holding(&self, session_id: &str) -> bool {
        self.0.held.read(|held| held.contains(session_id))
    }

    fn live(&self, session_id: &str) -> Vec<Arc<CellRecord>> {
        self.0.cells.read(|cells| {
            cells
                .iter()
                .filter_map(Weak::upgrade)
                .filter(|record| {
                    record.session_id == session_id
                        && record.status(|status| status.life != CellLife::Retired)
                })
                .collect()
        })
    }

    pub fn hold(&self, session_id: &str) {
        self.0
            .held
            .update(|held| held.insert(session_id.to_owned()));
        for record in self.live(session_id) {
            record.hold.send_replace(true);
        }
    }

    pub fn release(&self, session_id: &str) {
        self.0.held.update(|held| held.remove(session_id));
        for record in self.live(session_id) {
            record.hold.send_replace(false);
        }
    }

    #[must_use]
    pub fn state(&self, session_id: &str) -> CellJournalState {
        let mut state = CellJournalState {
            replayable: true,
            ..CellJournalState::default()
        };
        for record in self.live(session_id) {
            let overflowed = record.journal.overflowed();
            record.status(|status| {
                state.cells += 1;
                if status.life.settled() {
                    state.held += 1;
                }
                state.running_calls += status
                    .calls
                    .values()
                    .filter(|call| matches!(call.state, JournaledCallState::Running))
                    .count();
                state.replayable &= !status.unsupported && !overflowed;
            });
        }
        state
    }

    #[must_use]
    pub fn journals(&self, session_id: &str) -> Option<Vec<CellJournal>> {
        let mut journals = Vec::new();
        for record in self.live(session_id) {
            journals.push(record.snapshot()?);
        }
        journals.sort_by_key(|journal| journal.cell_id);
        Some(journals)
    }

    #[must_use]
    pub fn live_journals(&self, session_id: &str) -> Vec<CellJournal> {
        let mut journals = self
            .live(session_id)
            .iter()
            .filter_map(|record| record.snapshot_live())
            .collect::<Vec<_>>();
        journals.sort_by_key(|journal| journal.cell_id);
        journals
    }

    pub fn restore(
        &self,
        session_id: &str,
        cells: Vec<CellJournal>,
        fallback: Option<String>,
        outcomes: HashMap<String, (Value, bool)>,
    ) {
        if cells.is_empty() {
            return;
        }
        for journal in &cells {
            self.seen(&journal.session_id, journal.cell_id);
        }
        let restored = Arc::new(Restored {
            cells,
            fallback,
            outcomes,
        });
        self.0.restored.update(|map| {
            map.insert(session_id.to_owned(), Arc::clone(&restored));
        });
    }

    pub fn restore_sessions(&self, sessions: impl IntoIterator<Item = (String, Vec<CellJournal>)>) {
        let restored = sessions
            .into_iter()
            .filter(|(_, cells)| !cells.is_empty())
            .map(|(session_id, cells)| {
                for journal in &cells {
                    self.seen(&journal.session_id, journal.cell_id);
                }
                let restored = Restored {
                    cells,
                    fallback: None,
                    outcomes: HashMap::new(),
                };
                (session_id, Arc::new(restored))
            })
            .collect::<Vec<_>>();
        if restored.is_empty() {
            return;
        }
        self.0.restored.update(|map| {
            map.extend(
                restored
                    .iter()
                    .map(|(session_id, restored)| (session_id.clone(), Arc::clone(restored))),
            );
        });
    }

    pub fn expect_restore(&self, session_id: &str) -> PendingRestore {
        let (ready, receiver) = watch::channel(false);
        let waiting = Arc::new(AtomicUsize::new(0));
        self.0.pending.update(|pending| {
            pending.insert(
                session_id.to_owned(),
                (receiver.clone(), Arc::clone(&waiting)),
            );
        });
        PendingRestore {
            journals: self.clone(),
            session_id: session_id.to_owned(),
            ready,
            waiting,
        }
    }

    #[must_use]
    pub fn restore_pending(&self, session_id: &str) -> bool {
        self.0
            .pending
            .read(|pending| pending.contains_key(session_id))
    }

    pub async fn await_restore(&self, session_id: &str) {
        let Some((mut receiver, waiting)) = self
            .0
            .pending
            .read(|pending| pending.get(session_id).cloned())
        else {
            return;
        };
        waiting.fetch_add(1, Ordering::AcqRel);
        drop(receiver.wait_for(|ready| *ready).await);
    }

    #[must_use]
    pub fn has_restored(&self, session_id: &str) -> bool {
        self.0.restored.read(|map| map.contains_key(session_id))
    }

    #[must_use]
    pub fn hold_for_handoff(&self, session_id: &str, replayable: bool, forced: bool) -> CellHold {
        let state = self.state(session_id);
        if !replayable || state.cells == 0 || !state.replayable {
            self.release_held(session_id);
            return CellHold::None;
        }
        if !self.holding(session_id) {
            self.hold(session_id);
        }
        if self.state(session_id).settled() {
            CellHold::Replay
        } else if forced {
            CellHold::None
        } else {
            CellHold::Wait
        }
    }

    pub fn release_held(&self, session_id: &str) {
        if self.holding(session_id) {
            self.release(session_id);
        }
    }

    #[must_use]
    pub fn moved(&self, session_id: &str, request_id: &str, run: u32) -> MovedCells {
        MovedCells {
            turn: request_id.to_owned(),
            run,
            cells: self.journals(session_id).unwrap_or_default(),
        }
    }

    pub fn restore_moved(
        &self,
        session_id: &str,
        moved: MovedCells,
        request_id: &str,
        run: u32,
        fallback: Option<String>,
        outcome: impl Fn(&JournaledCall) -> Option<(Value, bool)>,
    ) -> usize {
        if moved.turn != request_id
            || moved.run.checked_add(1) != Some(run)
            || moved.cells.is_empty()
        {
            return 0;
        }
        let outcomes = moved
            .cells
            .iter()
            .flat_map(CellJournal::unknown_calls)
            .filter_map(|call| Some((call.call_id.clone(), outcome(call)?)))
            .collect();
        let restored = moved.cells.len();
        self.restore(session_id, moved.cells, fallback, outcomes);
        restored
    }

    pub(super) fn take_restored(&self, session_id: &str) -> Option<Restored> {
        self.0
            .restored
            .try_update(|map| map.remove(session_id))
            .map(Arc::unwrap_or_clone)
    }
}

fn journal_tools(tools: &Arc<[Arc<Value>]>) -> Arc<[Value]> {
    type Encoded = (std::sync::Weak<[Arc<Value>]>, std::sync::Weak<[Value]>);
    static LIVE: std::sync::LazyLock<nanocode_sync::Atom<Vec<Encoded>>> =
        std::sync::LazyLock::new(Default::default);
    let live = LIVE.read(|live| {
        live.iter().find_map(|(shared, encoded)| {
            shared
                .upgrade()
                .filter(|shared| Arc::ptr_eq(shared, tools))
                .and_then(|_| encoded.upgrade())
        })
    });
    if let Some(encoded) = live {
        return encoded;
    }
    let encoded: Arc<[Value]> = tools.iter().map(|tool| Value::clone(tool)).collect();
    let entry = (Arc::downgrade(tools), Arc::downgrade(&encoded));
    LIVE.update(|live| {
        live.retain(|(shared, encoded)| shared.strong_count() > 0 && encoded.strong_count() > 0);
        live.push(entry.clone());
    });
    encoded
}

pub(super) struct CellRecord {
    pub(super) cell_id: u64,
    pub(super) session_id: String,
    pub(super) origin_call_id: String,
    pub(super) script: String,
    pub(super) tools: Arc<[Arc<Value>]>,
    pub(super) stored: HashMap<String, Arc<RawValue>>,
    pub(super) started_at_ms: Option<u64>,
    pub(super) prelude: bool,
    pub(super) yield_time_ms: u64,
    pub(super) max_output_tokens: Option<usize>,
    pub(super) journal: SharedJournal,
    pub(super) status: Atom<CellStatus>,
    pub(super) hold: watch::Sender<bool>,
    pub(super) persistence: Option<Persistence>,
    pub(super) gate: Option<Arc<dyn CellGate>>,
}

#[derive(Clone)]
pub(super) struct CellStatus {
    pub(super) observer_call_id: Option<String>,
    pub(super) observer_yield_ms: Option<u64>,
    pub(super) observer_since_ms: Option<u64>,
    pub(super) life: CellLife,
    pub(super) unsupported: bool,
    pub(super) content_returned: u64,
    pub(super) calls: nanocode_sync::OrdMap<u64, Arc<JournaledCall>>,
}

impl CellStatus {
    pub(super) const fn new(life: CellLife) -> Self {
        Self {
            observer_call_id: None,
            observer_yield_ms: None,
            observer_since_ms: None,
            life,
            unsupported: false,
            content_returned: 0,
            calls: nanocode_sync::OrdMap::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CellLife {
    Active { replay: Replay, hold: Hold },
    Finished,
    Retired,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Replay {
    Replaying,
    Live,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Hold {
    Running,
    Held,
}

impl CellLife {
    pub(super) const fn started(replay: Replay) -> Self {
        Self::Active {
            replay,
            hold: Hold::Running,
        }
    }

    #[must_use]
    pub(super) const fn holding(self, hold: Hold) -> Self {
        match self {
            Self::Active { replay, .. } => Self::Active { replay, hold },
            ended => ended,
        }
    }

    #[must_use]
    pub(super) const fn replayed(self) -> Self {
        match self {
            Self::Active { hold, .. } => Self::Active {
                replay: Replay::Live,
                hold,
            },
            ended => ended,
        }
    }

    #[must_use]
    pub(super) const fn finished(self) -> Self {
        match self {
            Self::Active { .. } => Self::Finished,
            ended => ended,
        }
    }

    pub(super) const fn replaying(self) -> bool {
        matches!(
            self,
            Self::Active {
                replay: Replay::Replaying,
                ..
            }
        )
    }

    pub(super) const fn settled(self) -> bool {
        matches!(
            self,
            Self::Active {
                hold: Hold::Held,
                ..
            } | Self::Finished
        )
    }
}

pub(super) struct ReplayPlan {
    pub(super) completed: Vec<NestedToolCall>,
    pub(super) entries: Vec<JournalEntry>,
    pub(super) calls: Vec<JournaledCall>,
    pub(super) fallback: Option<String>,
    pub(super) outcomes: HashMap<String, (Value, bool)>,
    pub(super) content_returned: u64,
}

impl ReplayPlan {
    pub(super) fn outcome(&self, call: &JournaledCall) -> (String, bool) {
        match &call.state {
            JournaledCallState::Completed { encoded, success } => (encoded.clone(), *success),
            JournaledCallState::Running | JournaledCallState::Queued => {
                let (value, success) = self
                    .outcomes
                    .get(&call.call_id)
                    .cloned()
                    .unwrap_or_else(|| (unknown_outcome(), false));
                (value.to_string(), success)
            }
        }
    }

    pub(super) fn divergence(&self, cell_id: u64, reason: &str) -> String {
        divergence_text(self.fallback.as_deref(), cell_id, reason)
    }
}

fn unsaved(cell_id: u64, error: &dyn std::fmt::Display) {
    nanocode_trace::warn!(
        target: "nanocode_code_mode",
        cell_id,
        %error,
        "a Code Mode cell journal could not be saved, so the cell cannot be resumed after a restart"
    );
}

pub(super) fn wall_ms() -> u64 {
    nanocode_platform::system_time()
        .duration_since(nanocode_platform::UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
        })
}

pub(super) fn unknown_outcome() -> Value {
    serde_json::json!({
        "error": UNKNOWN_OUTCOME,
        "code": "CODE_MODE_CALL_INTERRUPTED",
        "outcome": "unknown",
    })
}

pub(super) fn divergence_text(fallback: Option<&str>, cell_id: u64, reason: &str) -> String {
    fallback.map_or_else(
        || {
            format!(
                "This cell moved to another host and could not be resumed ({reason}), so it stopped and its outcome is unknown: nested calls it made may have run. Cell {cell_id} no longer exists: don't wait on it again."
            )
        },
        str::to_owned,
    )
}

impl CellRecord {
    pub(super) fn status<R>(&self, read: impl FnOnce(&CellStatus) -> R) -> R {
        self.status.read(read)
    }

    pub(super) fn update<R>(&self, change: impl FnMut(&mut CellStatus) -> R) -> R {
        self.status.update(change)
    }

    fn stored_json(&self) -> BTreeMap<String, Arc<RawValue>> {
        self.stored
            .iter()
            .map(|(key, value)| (key.clone(), Arc::clone(value)))
            .collect()
    }

    pub(super) fn ungated(&self) -> bool {
        self.gate.as_ref().is_some_and(|gate| !gate.gated())
    }

    pub(super) async fn gate(&self) -> Result<(), String> {
        match &self.gate {
            Some(gate) => gate.gate().await,
            None => Ok(()),
        }
    }

    pub(super) async fn secure(self: &Arc<Self>) {
        if let Err(error) = self.gate().await {
            self.unsaved(&error);
        }
        self.persist(Vec::new()).await;
    }

    pub(super) async fn persist(self: &Arc<Self>, calls: Vec<JournaledCall>) {
        let _: Saved = self.recorded(calls).await;
    }

    pub(super) async fn recorded(self: &Arc<Self>, calls: Vec<JournaledCall>) -> Saved {
        let Some(persistence) = &self.persistence else {
            return Ok(());
        };
        if self.ungated() {
            return Ok(());
        }
        let started = calls
            .iter()
            .map(|call| (call.id, call_mark(&call.state)))
            .collect::<Vec<_>>();
        for call in calls {
            persistence.queued.push(Arc::new(call));
        }
        let saved = persistence
            .save(SavingJob::Persist {
                record: Arc::clone(self),
                started,
            })
            .await;
        saved.unwrap_or_else(|error| {
            self.unsaved(&error);
            Err(error.to_string())
        })
    }

    pub(super) fn queue_persist(self: &Arc<Self>) {
        let Some(persistence) = &self.persistence else {
            return;
        };
        let queued = persistence.queue(SavingJob::Persist {
            record: Arc::clone(self),
            started: Vec::new(),
        });
        if let Err(error) = queued {
            self.unsaved(&error);
        }
    }

    fn unsaved(&self, error: &dyn std::fmt::Display) {
        unsaved(self.cell_id, error);
    }

    fn observer(&self) -> Option<String> {
        self.status(|status| status.observer_call_id.clone())
    }

    fn observed(&self) -> Observed {
        self.status(|status| Observed {
            call_id: status.observer_call_id.clone(),
            yield_ms: status.observer_yield_ms,
            since_ms: status.observer_since_ms,
            content_returned: status.content_returned,
        })
    }

    pub(super) fn register_observer(&self) {
        let Some(persistence) = &self.persistence else {
            return;
        };
        if let Some(observer) = self.observer() {
            persistence
                .journals
                .0
                .calls
                .update(|calls| calls.insert((self.session_id.clone(), observer.clone())));
        }
    }

    fn header(&self) -> CellJournalHeader {
        CellJournalHeader {
            version: CELL_JOURNAL_VERSION,
            origin_call_id: self.origin_call_id.clone(),
            script: self.script.clone(),
            tools: journal_tools(&self.tools),
            stored: self.stored_json(),
            started_at_ms: self.started_at_ms,
            prelude: self.prelude,
            yield_time_ms: self.yield_time_ms,
            max_output_tokens: self.max_output_tokens,
        }
    }

    fn dropped_update(&self, observer_call_id: Option<String>) -> CellJournalUpdate {
        CellJournalUpdate {
            session_id: self.session_id.clone(),
            cell_id: self.cell_id,
            seq: 0,
            header: Some(CellJournalHeader {
                version: CELL_JOURNAL_DROPPED,
                origin_call_id: self.origin_call_id.clone(),
                script: String::new(),
                tools: Arc::from([]),
                stored: BTreeMap::new(),
                started_at_ms: None,
                prelude: false,
                yield_time_ms: 0,
                max_output_tokens: None,
            }),
            entries_from: 0,
            entries: Vec::new(),
            calls: Vec::new(),
            observer_call_id,
            observer_yield_ms: None,
            observer_since_ms: None,
            content_returned: 0,
            finished: false,
        }
    }

    async fn mark(&self, observer_call_id: Option<String>) -> Saved {
        let Some(persistence) = &self.persistence else {
            return Ok(());
        };
        let mut update = self.dropped_update(observer_call_id);
        if crate::sim::mutated(crate::sim::Mutation::DroppedReplayable)
            && let Some(header) = &mut update.header
        {
            header.version = CELL_JOURNAL_VERSION;
        }
        persistence.sink.save(update).await
    }

    async fn save(&self, saving: &mut Saving, started: &[(u64, u8)]) -> Saved {
        let Some(persistence) = &self.persistence else {
            return Ok(());
        };
        if self.ungated() {
            return Ok(());
        }
        if let Saving::Saved { calls: saved, .. } = &*saving
            && !started.is_empty()
            && started
                .iter()
                .all(|(id, mark)| saved.get(id).is_some_and(|saved| saved >= mark))
        {
            return Ok(());
        }
        if self.status(|status| status.life.replaying()) {
            return Ok(());
        }
        let calls = self.queued(persistence, saving);
        match &*saving {
            Saving::Stopped if crate::sim::mutated(crate::sim::Mutation::StoppedSaveAllowsCall) => {
                return Ok(());
            }
            Saving::Stopped => return Err(SAVING_STOPPED.to_owned()),
            Saving::Failed { observer_call_id } if *observer_call_id == self.observer() => {
                return Err(SAVE_FAILED.to_owned());
            }
            Saving::Failed { .. } | Saving::Unmarked => return self.remark(saving).await,
            Saving::Dropped { observer_call_id } => {
                if *observer_call_id == self.observer() {
                    return Ok(());
                }
                return self.drop_journal(saving).await;
            }
            Saving::Unsaved | Saving::Saved { .. } => {}
        }
        self.save_update(persistence, saving, calls).await
    }

    fn queued(&self, persistence: &Persistence, saving: &Saving) -> Vec<Arc<JournaledCall>> {
        let mut latest = match saving {
            Saving::Unsaved => self.status(|status| {
                status
                    .calls
                    .iter()
                    .map(|(id, call)| (*id, Arc::clone(call)))
                    .collect::<BTreeMap<_, _>>()
            }),
            _ => BTreeMap::new(),
        };
        for call in persistence.queued.drain() {
            match latest.get(&call.id) {
                Some(queued) if call_mark(&queued.state) > call_mark(&call.state) => {}
                _ => drop(latest.insert(call.id, call)),
            }
        }
        latest.into_values().collect()
    }

    async fn save_update(
        &self,
        persistence: &Persistence,
        saving: &mut Saving,
        calls: Vec<Arc<JournaledCall>>,
    ) -> Saved {
        let (from, seq) = match &*saving {
            Saving::Saved {
                persisted,
                next_seq,
                ..
            } => (*persisted, *next_seq),
            _ => (0, 0),
        };
        let Some(entries) = self.journal.entries_from(from) else {
            return self.overflowed(persistence, saving).await;
        };
        let observed = self.observed();
        let Some(mut marks) = changed_marks(saving, &entries, &observed, &calls) else {
            return Ok(());
        };
        marks.extend(calls.iter().map(|call| (call.id, call_mark(&call.state))));
        let header = matches!(*saving, Saving::Unsaved).then(|| self.header());
        let persisted = from + entries.len();
        let update = CellJournalUpdate {
            session_id: self.session_id.clone(),
            cell_id: self.cell_id,
            seq,
            header,
            entries_from: from,
            entries,
            calls,
            observer_call_id: observed.call_id.clone(),
            observer_yield_ms: observed.yield_ms,
            observer_since_ms: observed.since_ms,
            content_returned: observed.content_returned,
            finished: false,
        };
        match persistence.sink.save(update).await {
            Ok(()) => {
                *saving = Saving::Saved {
                    persisted,
                    next_seq: seq + 1,
                    calls: marks,
                    observer_call_id: observed.call_id,
                    observer_yield_ms: observed.yield_ms,
                    observer_since_ms: observed.since_ms,
                    content_returned: observed.content_returned,
                };
                Ok(())
            }
            Err(error) => self.save_failed(persistence, saving, error).await,
        }
    }

    async fn overflowed(&self, persistence: &Persistence, saving: &mut Saving) -> Saved {
        if crate::sim::mutated(crate::sim::Mutation::OverflowForgets) {
            *saving = Saving::Stopped;
            persistence
                .sink
                .forget(&self.session_id, self.cell_id)
                .await;
            return Ok(());
        }
        self.drop_journal(saving).await
    }

    async fn drop_journal(&self, saving: &mut Saving) -> Saved {
        let observer_call_id = self.observer();
        match self.mark(observer_call_id.clone()).await {
            Ok(()) => {
                *saving = Saving::Dropped { observer_call_id };
                Ok(())
            }
            Err(error) => {
                self.unsaved(&error);
                *saving = Saving::Unmarked;
                Err(error)
            }
        }
    }

    async fn save_failed(
        &self,
        persistence: &Persistence,
        saving: &mut Saving,
        error: String,
    ) -> Saved {
        self.unsaved(&error);
        let observer_call_id = self.observer();
        if crate::sim::mutated(crate::sim::Mutation::FailedSaveForgets) {
            *saving = Saving::Failed { observer_call_id };
            persistence
                .sink
                .forget(&self.session_id, self.cell_id)
                .await;
            return Err(error);
        }
        *saving = Saving::Unmarked;
        if self.mark(observer_call_id.clone()).await.is_ok() {
            *saving = Saving::Failed { observer_call_id };
        }
        Err(error)
    }

    async fn remark(&self, saving: &mut Saving) -> Saved {
        let skipped = matches!(*saving, Saving::Unmarked)
            && crate::sim::mutated(crate::sim::Mutation::UnmarkedSkipsMarker);
        if !skipped {
            let observer_call_id = self.observer();
            *saving = match self.mark(observer_call_id.clone()).await {
                Ok(()) => Saving::Failed { observer_call_id },
                Err(_) => Saving::Unmarked,
            };
        }
        Err(SAVE_FAILED.to_owned())
    }

    async fn discard(&self, saving: &mut Saving) {
        let Some(persistence) = &self.persistence else {
            return;
        };
        let observer_call_id = self.observer();
        let kept = match &*saving {
            Saving::Unsaved => persistence.restored(),
            Saving::Saved { .. } | Saving::Unmarked => true,
            Saving::Dropped {
                observer_call_id: marked,
            }
            | Saving::Failed {
                observer_call_id: marked,
            } => *marked != observer_call_id,
            Saving::Stopped => return,
        };
        if !kept {
            *saving = Saving::Stopped;
            return;
        }
        if crate::sim::mutated(crate::sim::Mutation::AbandonForgetsJournal) {
            *saving = Saving::Stopped;
            persistence
                .sink
                .forget(&self.session_id, self.cell_id)
                .await;
            return;
        }
        *saving = Saving::Unmarked;
        match self.mark(observer_call_id).await {
            Ok(()) => *saving = Saving::Stopped,
            Err(error) => self.unsaved(&error),
        }
    }

    pub(super) async fn save_stored(
        self: &Arc<Self>,
        stored: &Arc<Atom<HashMap<String, Arc<RawValue>>>>,
    ) {
        let Some(persistence) = &self.persistence else {
            return;
        };
        let saved = match self.gate().await {
            Ok(()) => {
                persistence
                    .save_stored(Arc::clone(self), Arc::clone(stored))
                    .await
            }
            Err(error) => Err(error),
        };
        if let Err(error) = saved {
            nanocode_trace::warn!(
                target: "nanocode_code_mode",
                cell_id = self.cell_id,
                %error,
                "Code Mode stored values could not be saved, so load() after a restart reads the values saved before"
            );
        }
    }

    async fn write_stored(
        &self,
        stored: &Atom<HashMap<String, Arc<RawValue>>>,
    ) -> Result<(), String> {
        let Some(persistence) = &self.persistence else {
            return Ok(());
        };
        let values = stored.get();
        let encoded = serde_json::to_string(
            &values
                .iter()
                .map(|(key, value)| (key.as_str(), &**value))
                .collect::<BTreeMap<_, _>>(),
        );
        match encoded {
            Ok(encoded) => {
                persistence
                    .sink
                    .save_stored(&self.session_id, encoded)
                    .await
            }
            Err(error) => Err(error.to_string()),
        }
    }

    pub(super) fn journal(&self, id: u64) {
        if let Some(persistence) = &self.persistence
            && let Some(call) = self.status(|status| status.calls.get(&id).cloned())
        {
            persistence.queued.push(call);
        }
    }

    pub(super) async fn flush(self: &Arc<Self>) {
        self.persist(Vec::new()).await;
    }

    async fn mark_finished(self: &Arc<Self>, replaying: bool) {
        let Some(persistence) = &self.persistence else {
            return;
        };
        let job = if replaying {
            SavingJob::Drop(Arc::clone(self))
        } else {
            SavingJob::Finish(Arc::clone(self))
        };
        if let Err(error) = persistence.save(job).await {
            self.unfinished(&error);
        }
    }

    fn unfinished(&self, error: &dyn std::fmt::Display) {
        nanocode_trace::warn!(
            target: "nanocode_code_mode",
            cell_id = self.cell_id,
            %error,
            "a finished Code Mode cell's journal could not be marked finished"
        );
    }

    fn finished_update(&self, saving: &Saving, restored: bool) -> Option<CellJournalUpdate> {
        let (from, seq, header, observed) = match saving {
            Saving::Saved {
                persisted,
                next_seq,
                observer_call_id,
                observer_yield_ms,
                observer_since_ms,
                content_returned,
                ..
            } => {
                let observed = Observed {
                    call_id: observer_call_id.clone(),
                    yield_ms: *observer_yield_ms,
                    since_ms: *observer_since_ms,
                    content_returned: *content_returned,
                };
                (*persisted, *next_seq, None, observed)
            }
            Saving::Unsaved if restored => (0, 0, Some(self.header()), self.observed()),
            _ => return None,
        };
        let entries = self.journal.entries_from(from)?;
        Some(CellJournalUpdate {
            session_id: self.session_id.clone(),
            cell_id: self.cell_id,
            seq,
            header,
            entries_from: from,
            entries,
            calls: Vec::new(),
            observer_call_id: observed.call_id,
            observer_yield_ms: observed.yield_ms,
            observer_since_ms: observed.since_ms,
            content_returned: observed.content_returned,
            finished: true,
        })
    }

    async fn save_finished(&self, saving: &mut Saving) {
        let Some(persistence) = &self.persistence else {
            return;
        };
        let observer_call_id = self.observer();
        let dropped = matches!(*saving, Saving::Dropped { .. });
        let stale = match &*saving {
            Saving::Saved { .. } | Saving::Unmarked => true,
            Saving::Unsaved => persistence.restored(),
            Saving::Dropped {
                observer_call_id: marked,
            }
            | Saving::Failed {
                observer_call_id: marked,
            } => *marked != observer_call_id,
            Saving::Stopped => false,
        };
        if !stale {
            if dropped {
                *saving = Saving::Stopped;
            }
            return;
        }
        if let Some(update) = self.finished_update(saving, persistence.restored()) {
            match persistence.sink.save(update).await {
                Ok(()) => {
                    *saving = Saving::Stopped;
                    return;
                }
                Err(error) => self.unfinished(&error),
            }
        }
        match self.mark(observer_call_id).await {
            Ok(()) => *saving = Saving::Stopped,
            Err(error) => {
                self.unfinished(&error);
                *saving = if dropped {
                    Saving::Stopped
                } else {
                    Saving::Unmarked
                };
            }
        }
    }

    pub(super) fn forget(self: &Arc<Self>) -> Option<CellJournals> {
        let persistence = self.persistence.as_ref()?;
        if let Err(error) = persistence.queue(SavingJob::Drop(Arc::clone(self))) {
            self.unsaved(&error);
        }
        if !persistence.restored() && self.ungated() {
            return None;
        }
        persistence.journals.retire(&RetiredCell {
            session_id: self.session_id.clone(),
            cell_id: self.cell_id,
            sink: Arc::clone(&persistence.sink),
            saving: persistence.saving.get().cloned(),
        });
        Some(persistence.journals.clone())
    }

    fn snapshot(&self) -> Option<CellJournal> {
        self.snapshot_when(CellLife::settled)
    }

    fn snapshot_live(&self) -> Option<CellJournal> {
        self.snapshot_when(|life| !life.replaying())
    }

    fn snapshot_when(&self, ready: impl FnOnce(CellLife) -> bool) -> Option<CellJournal> {
        let entries = self.journal.entries()?;
        let status = self.status.get();
        if status.unsupported || !ready(status.life) {
            return None;
        }
        Some(CellJournal {
            version: CELL_JOURNAL_VERSION,
            cell_id: self.cell_id,
            session_id: self.session_id.clone(),
            origin_call_id: self.origin_call_id.clone(),
            observer_call_id: status.observer_call_id.clone(),
            observer_yield_ms: status.observer_yield_ms,
            observer_since_ms: status.observer_since_ms,
            script: self.script.clone(),
            tools: journal_tools(&self.tools),
            stored: self
                .stored
                .iter()
                .filter_map(|(key, value)| {
                    serde_json::from_str(value.get())
                        .ok()
                        .map(|value| (key.clone(), value))
                })
                .collect(),
            started_at_ms: self.started_at_ms,
            prelude: self.prelude,
            yield_time_ms: self.yield_time_ms,
            max_output_tokens: self.max_output_tokens,
            content_returned: status.content_returned,
            entries,
            calls: status
                .calls
                .values()
                .map(|call| JournaledCall::clone(call))
                .collect(),
            finished: false,
            unloaded: false,
        })
    }
}
