use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use nanocode_sync::watch;
use serde::{Deserialize, Serialize};
use serde_json::{Value, value::RawValue};

use nanocode_cell_journal::JournalEntry;
use nanocode_sync::{Atom, Set};

use crate::embedded::HostFuture;

pub const CELL_JOURNAL_VERSION: u32 = 1;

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
    pub stored: BTreeMap<String, Value>,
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
    #[serde(default, deserialize_with = "stored_values")]
    pub stored: BTreeMap<String, Value>,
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
    fn save(&self, update: CellJournalUpdate) -> HostFuture<'static, Result<(), String>>;

    fn forget(&self, session_id: &str, cell_id: u64) -> HostFuture<'static, ()>;

    fn load(&self, _session_id: &str) -> HostFuture<'static, Result<Vec<CellJournal>, String>> {
        Box::pin(async { Ok(Vec::new()) })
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

impl CellJournal {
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
        let delivered = journal
            .entries
            .iter()
            .filter_map(|entry| match entry {
                JournalEntry::Result { id, .. } => Some(*id),
                _ => None,
            })
            .collect::<HashSet<_>>();
        for entry in &journal.entries {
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
                        call_id: format!("{}/code-{id}", journal.origin_call_id),
                        name: name.clone(),
                        input: input.clone(),
                        host: *host,
                        state: JournaledCallState::Queued,
                    })
                });
            }
        }
        journal.calls = calls
            .into_values()
            .filter(|call| !delivered.contains(&call.id))
            .map(Arc::unwrap_or_clone)
            .collect();
        Some(journal)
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
    held: Atom<Set<String>>,
    restored: Atom<HashMap<String, Arc<Restored>>>,
    pending: Atom<HashMap<String, RestoreGate>>,
    preempted: Atom<Set<String>>,
    sink: Option<Arc<dyn CellJournalSink>>,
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
struct Restored {
    cells: Vec<CellJournal>,
    fallback: Option<String>,
    outcomes: HashMap<String, (Value, bool)>,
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
    pub(super) async fn has_legacy_cells(&self, session_id: &str) -> Result<bool, String> {
        self.await_restore(session_id).await;
        if self.state(session_id).cells > 0 {
            return Ok(true);
        }
        match &self.0.sink {
            Some(sink) => Ok(!sink.load(session_id).await?.is_empty()),
            None => Ok(false),
        }
    }

    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn held_bytes(&self) -> usize {
        self.0.restored.read(|restored| {
            restored
                .iter()
                .map(|(session_id, restored)| session_id.len() + restored.held_bytes())
                .sum()
        })
    }

    #[must_use]
    pub fn with_sink(sink: Arc<dyn CellJournalSink>) -> Self {
        Self(Arc::new(Journals {
            sink: Some(sink),
            ..Journals::default()
        }))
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

    pub fn hold(&self, session_id: &str) {
        self.0
            .held
            .update(|held| held.insert(session_id.to_owned()));
    }

    pub fn release(&self, session_id: &str) {
        self.0.held.update(|held| held.remove(session_id));
    }

    #[must_use]
    pub fn state(&self, session_id: &str) -> CellJournalState {
        self.0.restored.read(|restored| {
            let cells = restored
                .get(session_id)
                .map_or(&[][..], |saved| saved.cells.as_slice());
            CellJournalState {
                cells: cells.len(),
                held: cells.iter().filter(|cell| cell.finished).count(),
                running_calls: cells.iter().map(|cell| cell.unknown_calls().count()).sum(),
                replayable: cells.iter().all(|cell| !cell.unloaded),
            }
        })
    }

    #[must_use]
    pub fn journals(&self, session_id: &str) -> Option<Vec<CellJournal>> {
        let mut journals = self.0.restored.read(|restored| {
            let Some(saved) = restored.get(session_id) else {
                return Some(Vec::new());
            };
            saved
                .cells
                .iter()
                .all(|cell| {
                    cell.finished && !cell.unloaded && cell.unknown_calls().next().is_none()
                })
                .then(|| saved.cells.clone())
        })?;
        journals.sort_by_key(|journal| journal.cell_id);
        Some(journals)
    }

    #[must_use]
    pub fn live_journals(&self, session_id: &str) -> Vec<CellJournal> {
        let mut journals = self.0.restored.read(|restored| {
            restored
                .get(session_id)
                .into_iter()
                .flat_map(|saved| &saved.cells)
                .filter(|cell| !cell.unloaded)
                .cloned()
                .collect::<Vec<_>>()
        });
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
}

fn stored_values<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, Value>, D::Error> {
    BTreeMap::<String, Box<RawValue>>::deserialize(deserializer)?
        .into_iter()
        .map(|(key, value)| {
            serde_json::from_str(value.get())
                .map(|value| (key, value))
                .map_err(serde::de::Error::custom)
        })
        .collect()
}
