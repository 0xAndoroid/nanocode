use std::collections::HashMap;
use std::ops::ControlFlow;
use std::sync::Arc;

use nanocode_agent_core::{
    ClaudeModel, ClaudeTokens, EstimatedUsdCost, GeminiTokens, Model, NanocodeError, ReportedCost,
    ServiceTier, UsdAmount, estimate_gemini_cost, estimate_tokens,
};
use nanocode_agent_core::backend::{
    BackendFuture, DurableTurns, TurnAdmission, TurnEnding, TurnMarks,
};
use crate::durability::facts::{
    Decision, EffectResult as FactEffectResult, Fact, FactLog, Input, InputKind, Marker, ModelOut,
    Outcome as FactOutcome, StoredFact, TurnStatus, Value,
};
use nanocode_gatelog::Block;
#[cfg(not(nanocode_gates_only))]
use nanocode_gates::cells::GateCells;
use nanocode_gates::{
    AppendReceipt, Decided, EVENT_SLOTS, Extract, GateFactLog, GatesError, TurnIndex, prompt_id,
    used,
};
use nanocode_sync::{Actor, Atom, OnceCell, Stopped};
#[cfg(not(nanocode_gates_only))]
use nanocode_tool_host::code_mode::CellJournalSink;
use nanocode_tool_host::embedded::HostFuture;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as Json, value::RawValue};

use crate::{
    SessionEvent,
    durability::StoreError,
    events::AgentEventKind,
    gate_events::{Arrival, Cursor as EventCursor, Key, Publishing, RESULT_SLOT, key, run_end},
    input::Prompt,
    log_common::{logged, raw},
    session_log::{
        LogPage, LoggedEvent, Replaced, Started, Submission, Submitted, TurnRecord, TurnState,
        edited, now, submission_digest,
    },
    turn_log::{EventLog, Guarded, Logged, Recording, TurnLog},
};



use nanocode_sync::Slot;

pub trait TurnFacts: Send + Sync + 'static {
    fn put<'a>(&'a self, fact: StoredFact) -> HostFuture<'a, Result<u64, StoreError>>;
    fn put_input(&self, fact: StoredFact) -> HostFuture<'_, Result<AppendReceipt, StoreError>> {
        Box::pin(async move { self.put(fact).await.map(AppendReceipt::settled) })
    }
    fn seen(&self, id: [u8; 16]) -> HostFuture<'_, Result<bool, StoreError>>;
    fn resend_turns(&self) -> Option<u64>;
    fn running<'a>(&'a self, _turn: &'a str) -> HostFuture<'a, Result<bool, StoreError>> {
        Box::pin(async { Ok(false) })
    }
    fn started(&self, _turn: &str) {}
    fn closed(&self, _turn: &str) {}
}

struct GateFactBridge(Arc<GateFactLog>);

impl TurnFacts for GateFactBridge {
    fn put<'a>(&'a self, fact: StoredFact) -> HostFuture<'a, Result<u64, StoreError>> {
        Box::pin(async move {
            self.0
                .append_at_tip(Box::new(move |_unseen, sink| sink.append(fact)))
                .await
        })
    }

    fn seen(&self, id: [u8; 16]) -> HostFuture<'_, Result<bool, StoreError>> {
        Box::pin(async move {
            self.0
                .task()
                .await
                .map_err(refused)?
                .seen(id)
                .await
                .map_err(refused)
        })
    }

    fn resend_turns(&self) -> Option<u64> {
        self.0.resend_turns()
    }

    fn running<'a>(&'a self, turn: &'a str) -> HostFuture<'a, Result<bool, StoreError>> {
        Box::pin(async move { Ok(self.0.running(turn) || self.0.acked_open(turn)) })
    }

    fn started(&self, turn: &str) {
        self.0.note_running(turn);
    }

    fn closed(&self, turn: &str) {
        self.0.note_closed(turn);
    }
}

pub struct SyncTurnFacts {
    facts: nanocode_sync::Atom<Vec<StoredFact>>,
    seq: std::sync::atomic::AtomicU64,
}

impl SyncTurnFacts {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            facts: nanocode_sync::Atom::new(Vec::new()),
            seq: std::sync::atomic::AtomicU64::new(0),
        })
    }

    pub fn snapshot(&self) -> Vec<StoredFact> {
        self.facts.read(Clone::clone)
    }
}

impl TurnFacts for SyncTurnFacts {
    fn put<'a>(&'a self, fact: StoredFact) -> HostFuture<'a, Result<u64, StoreError>> {
        let seq = self.seq.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut held = self.facts.read(Clone::clone); held.push(fact); self.facts.set(held);
        Box::pin(async move { Ok(seq) })
    }

    fn seen(&self, _id: [u8; 16]) -> HostFuture<'_, Result<bool, StoreError>> {
        Box::pin(async { Ok(false) })
    }

    fn resend_turns(&self) -> Option<u64> {
        None
    }
}

pub mod sim {
    use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    pub enum Mutation {
        None,
        TurnsUnhooked,
        EffectsUngated,
        ExtractUnbound,
        RecoveredTurnsDropped,
        TitleValueStale,
        TurnsUnread,
        ResultsUnattributed,
        ArchivedTurnUnread,
        PromptUnacked,
        UnlistedUsesDropped,
        ChildrenExtractDefault,
        SteerUnacked,
        FencedLogReused,
        ResumedTurnMarked,
        ResentTurnMarked,
        RefusedPromptKept,
        StoppedAgentUnhealed,
        ForkTurnsUnhooked,
        PublishedUnplaced,
        InitialThinkingDropped,
    }

    static MUTATION: AtomicU8 = AtomicU8::new(Mutation::None as u8);

    pub fn mutate(mutation: Mutation) {
        MUTATION.store(mutation as u8, Ordering::SeqCst);
    }

    #[must_use]
    pub fn mutated(mutation: Mutation) -> bool {
        MUTATION.load(Ordering::Relaxed) == mutation as u8
    }

    /// Milliseconds an acknowledging `GateLog` sleeps after start() writes
    /// a started turn's prompt, creating a window where the sim's time-based
    /// crash can land between that write and the turn's first gate. Zero
    /// (the default) disables it.
    static CRASH_WINDOW_MS: AtomicU64 = AtomicU64::new(0);

    pub fn set_crash_window(ms: u64) {
        CRASH_WINDOW_MS.store(ms, Ordering::SeqCst);
    }

    pub fn crash_window_ms() -> u64 {
        CRASH_WINDOW_MS.load(Ordering::Relaxed)
    }
}

type Answered = Option<(TurnRecord, Option<LoggedEvent>)>;

#[derive(Serialize)]
struct Lifecycle<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    request_id: &'a str,
}

#[derive(Serialize)]
struct Finished<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    request_id: &'a str,
    status: &'static str,
    #[serde(flatten)]
    fields: &'a Map<String, Json>,
}

enum StartMode {
    Sync,
    Deferred(Arc<GateFactLog>),
    Committed(Arc<GateFactLog>),
}

struct Start {
    started: Started,
    receipt: Option<AppendReceipt>,
}

struct State {
    store: Arc<dyn TurnFacts>,
    turns: Vec<TurnRecord>,
    cursor: Arc<Atom<EventCursor>>,
    edits: HashMap<String, HashMap<String, String>>,
    marks: Marks,
}

type Marks = Arc<Atom<Option<Arc<dyn TurnMarks>>>>;

#[derive(Serialize)]
struct Replacement<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    request_id: &'a str,
    edit_id: &'a str,
    digest: &'a str,
}

/// A session's turn log kept as facts in its gate log.
///
/// Starting a turn appends its prompt as an `Input` fact, which writes
/// nothing by itself: it reaches storage with the next fact that writes a
/// gate (an intent to call an external tool, an at-risk model output, or the
/// turn's end), so the prompt costs no write of its own. Until then a crash
/// loses the turn. A host that tells a caller the turn was accepted or
/// started before it ends, and keeps no durable copy of the prompt itself,
/// opens the log with [`GateLog::acknowledging`], or calls
/// [`GateFactLog::ack`] (or `Agent::acknowledge`) after starting the turn
/// and before it replies; either writes the prompt as one gate.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LogMode {
    Async,
    Sync,
    SyncDurable,
}

pub struct GateLog {
    mode: LogMode,
    state: OnceCell<Actor<State>>,
    sync_state: Option<Arc<Slot<State>>>,
    facts: Arc<GateFactLog>,
    cursor: Arc<Atom<EventCursor>>,
    publishing: OnceCell<Actor<Publishing>>,
    session_id: Arc<str>,
    resumed: bool,
    acknowledges: bool,
    marks: Marks,
    #[cfg(not(nanocode_gates_only))]
    cells: Option<Arc<GateCells>>,
}

fn refused(error: GatesError) -> StoreError {
    match error {
        GatesError::Store(error) => error,
        GatesError::Fenced(_) => StoreError::Fenced,
        GatesError::Stopped => stopped(Stopped),
        error => StoreError::NotCommitted(error.to_string()),
    }
}

fn stopped(_: Stopped) -> StoreError {
    StoreError::Backend("the session's turn log task stopped; reopen to verify the outcome".into())
}

fn invalid(what: &str, error: &serde_json::Error) -> StoreError {
    StoreError::NotCommitted(format!("{what}: {error}"))
}

const fn fact_outcome(state: TurnState) -> Option<FactOutcome> {
    match state {
        TurnState::Completed => Some(FactOutcome::Completed),
        TurnState::Failed => Some(FactOutcome::Failed),
        TurnState::Cancelled => Some(FactOutcome::Cancelled),
        TurnState::Queued | TurnState::Running => None,
    }
}

const fn state_of(outcome: &FactOutcome) -> TurnState {
    match outcome {
        FactOutcome::Completed => TurnState::Completed,
        FactOutcome::Failed => TurnState::Failed,
        FactOutcome::Cancelled => TurnState::Cancelled,
    }
}

fn queued(
    request_id: String,
    prompt: Prompt,
    hand: Option<String>,
    metadata: Box<RawValue>,
    seq: u64,
) -> Result<TurnRecord, StoreError> {
    let digest = submission_digest(&prompt, hand.as_deref())?;
    Ok(TurnRecord {
        request_id,
        state: TurnState::Queued,
        digest,
        prompt: Some(prompt),
        hand,
        metadata,
        cancel_requested: false,
        note: None,
        first_seq: seq,
        last_seq: None,
        result: None,
        retry: None,
    })
}

fn prompt_input<V>(
    record: &TurnRecord,
    encode: fn(Box<RawValue>) -> V,
) -> Result<Input<V>, StoreError> {
    let prompt = record
        .prompt
        .as_ref()
        .ok_or_else(|| StoreError::NotCommitted("a queued turn has no prompt".to_owned()))?;
    Ok(Input {
        turn: record.request_id.clone(),
        kind: InputKind::Prompt,
        value: encode(raw(prompt)?),
        metadata: encode(record.metadata.clone()),
        hand: record.hand.clone(),
        first: None,
        session_id: None,
        item_id: None,
    })
}

fn result_body(
    record: &TurnRecord,
    state: TurnState,
    fields: &Map<String, Json>,
) -> Result<Box<RawValue>, StoreError> {
    raw(&Finished {
        kind: "result",
        request_id: &record.request_id,
        status: state.as_str(),
        fields,
    })
}

fn close(record: &mut TurnRecord, state: TurnState, body: Box<RawValue>, seq: u64) -> LoggedEvent {
    record.state = state;
    record.note = None;
    record.retry = None;
    record.last_seq = Some(seq);
    record.result = Some(body.clone());
    logged(seq, Some(&record.request_id), now(), body)
}



fn retire<T>(turns: &mut Vec<T>, window: Option<u64>, terminal: impl Fn(&T) -> bool) {
    let Some(window) = window else {
        return;
    };
    let closed = turns.iter().filter(|turn| terminal(turn)).count() as u64;
    let mut retired = closed.saturating_sub(window);
    turns.retain(|turn| {
        let retire = retired > 0 && terminal(turn);
        retired -= u64::from(retire);
        !retire
    });
}

fn rebuilt(index: TurnIndex) -> Result<Vec<TurnRecord>, StoreError> {
    let TurnIndex { turns, steers, .. } = index;
    let steered = steers
        .into_iter()
        .map(|steer| {
            let prompt: Prompt = serde_json::from_str(steer.prompt.get())
                .map_err(|error| invalid("decode a steered turn's prompt", &error))?;
            queued(
                steer.request_id,
                prompt,
                None,
                raw(&Map::new())?,
                steer.first_seq,
            )
        });
    turns
        .into_iter()
        .map(|held| {
            let prompt: Prompt = serde_json::from_str(held.prompt.get())
                .map_err(|error| invalid("decode a turn prompt", &error))?;
            let mut record = queued(
                held.request_id,
                prompt,
                held.hand,
                held.metadata,
                held.first_seq,
            )?;
            record.state = held.outcome.as_ref().map_or(TurnState::Running, state_of);
            record.note = held.note;
            if let Some(last) = held.last_seq {
                let mut fields = Map::new();
                if let Some(error) = held.error {
                    fields.insert("error".to_owned(), Json::String(error));
                }
                if held.steered {
                    fields.insert("cancelled".to_owned(), Json::Bool(true));
                    fields.insert("steered".to_owned(), Json::Bool(true));
                }
                let body = result_body(&record, record.state, &fields)?;
                record.last_seq = Some(last);
                record.result = Some(body);
            }
            Ok(record)
        })
        .chain(steered)
        .collect()
}

impl State {
    fn next(&self) -> u64 {
        self.cursor.update(EventCursor::unlogged)
    }

    fn retire(&mut self) {
        retire(&mut self.turns, self.store.resend_turns(), |record| {
            record.state.is_terminal()
        });
    }

    fn position(&self, request_id: &str) -> Option<usize> {
        self.turns
            .iter()
            .position(|record| record.request_id == request_id)
    }

    fn marks(&self) -> Option<Arc<dyn TurnMarks>> {
        Option::clone(&self.marks.get())
    }

    async fn submitted(
        &mut self,
        submission: Submission,
        original_digest: Option<String>,
    ) -> Result<Submitted, StoreError> {
        if let Some(index) = self.position(&submission.request_id) {
            let record = self.turns[index].clone();
            let digest = submission_digest(&submission.prompt, submission.hand.as_deref())?;
            return Ok(
                if record.digest == digest || original_digest.as_ref() == Some(&record.digest) {
                    Submitted::Existing(record)
                } else {
                    Submitted::Conflict(record)
                },
            );
        }
        let seq = self.next();
        let mut record = queued(
            submission.request_id.clone(),
            submission.prompt,
            submission.hand,
            submission.metadata,
            seq,
        )?;
        let seen = self.store.seen(prompt_id(&submission.request_id)).await?;
        let running = self.store.running(&submission.request_id).await?;
        if seen || running {
            if running {
                record.state = TurnState::Running;
                self.store.started(&submission.request_id);
                self.turns.push(record.clone());
            } else {
                record.state = TurnState::Completed;
                record.prompt = None;
            }
            return Ok(Submitted::Existing(record));
        }
        let body = raw(&Lifecycle {
            kind: "queued",
            request_id: &record.request_id,
        })?;
        let event = logged(seq, Some(&record.request_id), now(), body);
        self.turns.push(record.clone());
        Ok(Submitted::Accepted { record, event })
    }

    fn replaced(
        &mut self,
        request_id: &str,
        edit_id: &str,
        text: &str,
        steering: bool,
    ) -> Result<Guarded<Replaced>, StoreError> {
        if edit_id.is_empty() {
            return Err(StoreError::NotCommitted(
                "an edit ID must not be empty".into(),
            ));
        }
        let edit = submission_digest(&Prompt::new(text), None)?;
        let Some(index) = self.position(request_id) else {
            return Ok(Guarded::Ready(Replaced::NotQueued));
        };
        if let Some(applied) = self
            .edits
            .get(request_id)
            .and_then(|edits| edits.get(edit_id))
        {
            return Ok(Guarded::Ready(if *applied == edit {
                Replaced::Applied(None)
            } else {
                Replaced::Conflict
            }));
        }
        if steering {
            return Ok(Guarded::Steering);
        }
        let record = &self.turns[index];
        let Some(prompt) = record
            .prompt
            .as_ref()
            .filter(|_| record.state == TurnState::Queued)
        else {
            return Ok(Guarded::Ready(Replaced::NotQueued));
        };
        let prompt = edited(prompt, text)?;
        let digest = submission_digest(&prompt, record.hand.as_deref())?;
        let body = raw(&Replacement {
            kind: "replaced",
            request_id,
            edit_id,
            digest: &edit,
        })?;
        let seq = self.next();
        let record = &mut self.turns[index];
        record.prompt = Some(prompt);
        record.digest = digest;
        self.edits
            .entry(request_id.to_owned())
            .or_default()
            .insert(edit_id.to_owned(), edit);
        Ok(Guarded::Ready(Replaced::Applied(Some(logged(
            seq,
            Some(request_id),
            now(),
            body,
        )))))
    }

    async fn settle_rejected(
        &mut self,
        facts: &GateFactLog,
        retry: Option<&str>,
    ) -> Result<(), StoreError> {
        if let Some(previous) = facts.rejected_input()
            && Some(previous.as_str()) != retry
        {
            let fields = Map::from_iter([(
                "error".to_owned(),
                Json::String("turn was not committed".into()),
            )]);
            self.finished(&previous, TurnState::Failed, &fields).await?;
        }
        Ok(())
    }

    async fn confirm(&self, facts: &GateFactLog, request_id: &str) -> Result<(), StoreError> {
        if self
            .position(request_id)
            .is_none_or(|i| self.turns[i].state != TurnState::Running)
        {
            return Err(StoreError::NotCommitted("the turn is not running".into()));
        }
        facts.acknowledge_prompt(request_id).await?;
        facts.note_acked(request_id);
        Ok(())
    }

    async fn started(
        &mut self,
        request_id: &str,
        mode: StartMode,
    ) -> Result<Option<Start>, StoreError> {
        if let StartMode::Committed(facts) = &mode
            && facts.rejected_input().is_some()
            && self
                .position(request_id)
                .is_some_and(|i| self.turns[i].state == TurnState::Queued)
        {
            self.settle_rejected(facts, Some(request_id)).await?;
        }
        let Some(index) = self.position(request_id) else {
            return Ok(None);
        };
        let previous = self.turns[index].state;
        if previous.is_terminal() {
            return Ok(None);
        }
        let body = raw(&Lifecycle {
            kind: "running",
            request_id,
        })?;
        let writes =
            previous == TurnState::Queued || sim::mutated(sim::Mutation::ResumedTurnMarked);
        let marks = self.marks().filter(|_| writes);
        if let Some(marks) = &marks {
            marks.writing(request_id.to_owned()).await;
        }
        let written = self.written(index, mode).await;
        if let (Some(marks), Err(_)) = (&marks, &written) {
            marks.closed(request_id);
        }
        let receipt = written?;
        let seq = self.next();
        self.store.started(request_id);
        let record = &mut self.turns[index];
        record.state = TurnState::Running;
        record.note = None;
        record.retry = None;
        let started = Started {
            previous,
            record: record.clone(),
            event: logged(seq, Some(request_id), now(), body),
        };
        Ok(Some(Start { started, receipt }))
    }

    async fn written(
        &self,
        index: usize,
        mode: StartMode,
    ) -> Result<Option<AppendReceipt>, StoreError> {
        let record = &self.turns[index];
        let request_id = record.request_id.as_str();
        Ok(match (record.state, mode) {
            (TurnState::Queued, StartMode::Deferred(facts)) => {
                let input = prompt_input(record, std::convert::identity)?;
                Some(facts.defer_prompt(input).await?)
            }
            (TurnState::Queued, StartMode::Sync) => {
                let input = prompt_input(record, Value::Inline)?;
                Some(self.store.put_input(Fact::Input(input)).await?)
            }
            (TurnState::Queued, StartMode::Committed(facts)) => {
                let input = prompt_input(record, std::convert::identity)?;
                let receipt = facts.commit_prompt(input).await.inspect_err(|error| {
                    if matches!(error, StoreError::NotCommitted(_)) {
                        facts.note_rejected(request_id.to_owned());
                    }
                })?;
                facts.note_acked(request_id);
                Some(receipt)
            }
            (TurnState::Running, StartMode::Committed(facts)) => {
                self.confirm(&facts, request_id).await?;
                None
            }
            _ => None,
        })
    }

    async fn closed(
        &mut self,
        index: usize,
        state: TurnState,
        fields: &Map<String, Json>,
    ) -> Result<(TurnRecord, LoggedEvent), StoreError> {
        let Some(outcome) = fact_outcome(state) else {
            return Err(StoreError::NotCommitted(format!(
                "a turn cannot finish as {}",
                state.as_str()
            )));
        };
        let body = result_body(&self.turns[index], state, fields)?;
        if let Some(marks) = self.marks() {
            marks.closed(&self.turns[index].request_id);
        }
        let seq = self.next();
        if self.turns[index].state == TurnState::Running {
            let cost_usd = finished_cost_usd(fields);
            let fact = Fact::Marker(Marker::Status {
                turn: self.turns[index].request_id.clone(),
                status: TurnStatus::Finished {
                    last: seq,
                    outcome,
                    result: body.clone(),
                    cost_usd,
                },
            });
            self.store.put(fact).await?;
        }
        self.store.closed(&self.turns[index].request_id);
        let record = &mut self.turns[index];
        let event = close(record, state, body, seq);
        let closed = record.clone();
        self.retire();
        Ok((closed, event))
    }

    async fn finished(
        &mut self,
        request_id: &str,
        state: TurnState,
        fields: &Map<String, Json>,
    ) -> Result<Option<(TurnRecord, LoggedEvent)>, StoreError> {
        let Some(index) = self.position(request_id) else {
            return Ok(None);
        };
        if self.turns[index].state.is_terminal() {
            return Ok(None);
        }
        self.closed(index, state, fields).await.map(Some)
    }

    async fn cancelled(
        &mut self,
        request_id: &str,
        fields: &Map<String, Json>,
    ) -> Result<Answered, StoreError> {
        let Some(index) = self.position(request_id) else {
            return Ok(None);
        };
        let record = &mut self.turns[index];
        match record.state {
            TurnState::Queued => {
                let (record, event) = self.closed(index, TurnState::Cancelled, fields).await?;
                Ok(Some((record, Some(event))))
            }
            TurnState::Running => {
                record.cancel_requested = true;
                Ok(Some((record.clone(), None)))
            }
            TurnState::Completed | TurnState::Failed | TurnState::Cancelled => {
                Ok(Some((record.clone(), None)))
            }
        }
    }

    async fn interrupted(&mut self, request_id: &str, note: &str) -> Result<(), StoreError> {
        let Some(index) = self.position(request_id) else {
            return Ok(());
        };
        if self.turns[index].state != TurnState::Running {
            return Ok(());
        }
        let fact = Fact::Marker(Marker::Status {
            turn: request_id.to_owned(),
            status: TurnStatus::Interrupted {
                note: note.to_owned(),
            },
        });
        self.store.put(fact).await?;
        self.turns[index].note = Some(note.to_owned());
        Ok(())
    }

    async fn withdrawn(
        &mut self,
        request_id: &str,
        digest: &str,
    ) -> Result<Option<(TurnRecord, LoggedEvent)>, StoreError> {
        let Some(index) = self.position(request_id) else {
            return Ok(None);
        };
        let record = &self.turns[index];
        if record.state != TurnState::Queued || record.digest != digest {
            return Ok(None);
        }
        let fields = Map::from_iter([
            ("cancelled".to_owned(), Json::Bool(true)),
            ("steered".to_owned(), Json::Bool(true)),
        ]);
        self.closed(index, TurnState::Cancelled, &fields)
            .await
            .map(Some)
    }
}

impl GateLog {
    pub(crate) async fn settle_rejected_input(
        &self,
        retry: Option<&str>,
    ) -> nanocode_agent_core::Result<()> {
        if self.facts.rejected_input().is_none() {
            return Ok(());
        }
        let facts = Arc::clone(&self.facts);
        let retry = retry.map(str::to_owned);
        self.state()
            .await
            .map_err(turn_error)?
            .run_to_completion(move |state| {
                Box::pin(async move { state.settle_rejected(&facts, retry.as_deref()).await })
            })
            .await
            .map_err(|error| turn_error(stopped(error)))?
            .map_err(turn_error)
    }

    pub async fn open(facts: Arc<GateFactLog>, session_id: &str) -> Result<Self, StoreError> {
        Ok(Self {
            mode: LogMode::Async,
            state: OnceCell::new(),
            sync_state: None,
            facts,
            cursor: Arc::default(),
            publishing: OnceCell::new(),
            session_id: Arc::from(session_id),
            resumed: false,
            acknowledges: false,
            marks: Arc::default(),
            #[cfg(not(nanocode_gates_only))]
            cells: None,
        })
    }

    pub async fn open_recovered(
        facts: Arc<GateFactLog>,
        session_id: &str,
        resumable: nanocode_gates::Resumable,
    ) -> Result<Self, StoreError> {
        facts
            .task_resumable(resumable)
            .await
            .map_err(|error| StoreError::NotCommitted(error.to_string()))?;
        if sim::mutated(sim::Mutation::RecoveredTurnsDropped) {
            return Self::open_resumed(facts, session_id);
        }
        Self::open(facts, session_id).await
    }

    pub fn open_resumed(facts: Arc<GateFactLog>, session_id: &str) -> Result<Self, StoreError> {
        Ok(Self {
            mode: LogMode::Async,
            state: OnceCell::new(),
            sync_state: None,
            facts,
            cursor: Arc::default(),
            publishing: OnceCell::new(),
            session_id: Arc::from(session_id),
            resumed: true,
            acknowledges: false,
            marks: Arc::default(),
            #[cfg(not(nanocode_gates_only))]
            cells: None,
        })
    }

    pub fn new_sync(facts: Arc<GateFactLog>, sync_store: Arc<dyn TurnFacts>) -> Self {
        let cursor = Arc::<Atom<EventCursor>>::default();
        let state = State {
            store: sync_store,
            turns: Vec::new(),
            cursor: Arc::clone(&cursor),
            edits: HashMap::new(),
            marks: Arc::default(),
        };
        Self {
            mode: LogMode::Sync,
            state: OnceCell::new(),
            sync_state: Some(Arc::new(Slot::new(Some(state)))),
            facts,
            cursor,
            publishing: OnceCell::new(),
            session_id: Arc::from("sync"),
            resumed: false,
            acknowledges: false,
            marks: Arc::default(),
            #[cfg(not(nanocode_gates_only))]
            cells: None,
        }
    }


    /// Create a durable sync GateLog that writes through to the GateFactLog
    /// and rebuilds its turn state from the store on open, so a reopen on
    /// the same store recovers every committed turn.
    pub async fn new_sync_durable(
        facts: Arc<GateFactLog>,
        session_id: &str,
    ) -> Result<Self, StoreError> {
        let mut log = Self::open(facts, session_id).await?;
        log.mode = LogMode::SyncDurable;
        log.state().await?;

        Ok(log)
    }

    async fn state(&self) -> Result<&Actor<State>, StoreError> {
        self.state
            .get_or_try_init(|| async {
                self.publishing().await?;
                let turns = if self.resumed {
                    Vec::new()
                } else {
                    rebuilt(self.facts.turn_index().await?)?
                };
                let store: Arc<dyn TurnFacts> = Arc::new(GateFactBridge(Arc::clone(&self.facts)));
                for turn in turns.iter().filter(|turn| turn.state == TurnState::Running) {
                    store.started(&turn.request_id);
                }
                let state = State {
                    store,
                    turns,
                    cursor: Arc::clone(&self.cursor),
                    edits: HashMap::new(),
                    marks: Arc::clone(&self.marks),
                };
                Actor::spawn(state)
                    .map_err(|error| StoreError::NotCommitted(error.to_string()))
            })
            .await
    }

    async fn publishing(&self) -> Result<&Actor<Publishing>, StoreError> {
        self.publishing
            .get_or_try_init(|| async {
                let (publishing, cursor) = Publishing::open(&self.facts).await?;
                self.cursor.update(|held| *held = held.later(cursor));
                Actor::spawn(publishing)
                    .map_err(|error| StoreError::NotCommitted(error.to_string()))
            })
            .await
    }

    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    #[must_use]
    pub const fn facts(&self) -> &Arc<GateFactLog> {
        &self.facts
    }

    /// Has [`TurnLog::start`] write each started turn's prompt as a gate
    /// before it returns, for a host that reports a turn accepted or running
    /// before the turn ends and keeps no durable copy of the prompt itself.
    ///
    /// Off by default: a started turn's prompt then reaches storage with the
    /// turn's first gate, so a host with a durable queue of the turns it
    /// accepted pays no write per turn. A host can instead write the prompts
    /// itself with [`GateFactLog::ack`] (or `Agent::acknowledge`).
    #[must_use]
    pub const fn acknowledging(mut self, acknowledges: bool) -> Self {
        self.acknowledges = acknowledges;
        self
    }

    fn start_mode(&self) -> StartMode {
        if self.acknowledges && !sim::mutated(sim::Mutation::PromptUnacked) {
            StartMode::Committed(Arc::clone(&self.facts))
        } else {
            StartMode::Deferred(Arc::clone(&self.facts))
        }
    }

    async fn acknowledged(&self, request_id: &str) -> Result<(), StoreError> {
        if let StartMode::Committed(facts) = self.start_mode() {
            if self.mode == LogMode::Sync {
                facts.ack().await.map_err(refused)?;
                facts.note_acked(request_id);
            } else {
                let id = request_id.to_owned();
                self.state()
                    .await?
                    .run_to_completion(move |state| {
                        Box::pin(async move { state.confirm(&facts, &id).await })
                    })
                    .await
                    .map_err(stopped)??;
            }
        }
        if self.acknowledges {
            Self::crash_window().await;
        }
        Ok(())
    }

    async fn crash_window() {
        let window = sim::crash_window_ms();
        if window > 0 {
            nanocode_platform::sleep(std::time::Duration::from_millis(window)).await;
        }
    }

    /// Attach cell journal support backed by the gate store.
    #[cfg(not(nanocode_gates_only))]
    #[must_use]
    pub fn with_cells(mut self, cells: Arc<GateCells>) -> Self {
        self.cells = Some(cells);
        self
    }

    /// A CellJournalSink backed by the gate store, when the session keeps cells.
    #[cfg(not(nanocode_gates_only))]
    #[must_use]
    pub fn sink(&self) -> Option<Arc<dyn CellJournalSink>> {
        self.cells.as_ref().map(|cells| Arc::clone(cells) as Arc<dyn CellJournalSink>)
    }

    async fn with_sync<R>(&self, op: impl FnOnce(&mut State) -> R) -> R {
        let slot = self.sync_state.as_ref().expect("sync mode has a sync_state");
        let mut state = slot.take().expect("the sync state is available");
        let result = op(&mut state);
        slot.put(state);
        result
    }

    async fn start_turn(
        &self,
        request_id: &str,
        mode: StartMode,
    ) -> Result<Option<Started>, StoreError> {
        let id = request_id.to_owned();
        let start = if let Some(slot) = &self.sync_state {
            let mut state = slot.take().expect("the sync state is available");
            let result = state.started(&id, StartMode::Sync).await;
            slot.put(state);
            result?
        } else {
            self.state()
                .await?
                .run_to_completion(move |state| {
                    Box::pin(async move { state.started(&id, mode).await })
                })
                .await
                .map_err(stopped)??
        };
        let Some(Start { started, receipt }) = start else {
            return Ok(None);
        };
        if let Some(receipt) = receipt
            && let Err(error) = receipt.settle().await
        {
            nanocode_trace::warn!(%error, request_id, "the prompt is admitted but its session summary is stale");
        }
        Ok(Some(started))
    }

    pub async fn submit(&self, submission: &Submission) -> Result<Submitted, StoreError> {
        let mut prepared = submission.clone();
        let had_inline_images =
            nanocode_tool_host::image::prepare_prompt_images(&mut prepared.prompt.instruction)
                .await;
        let original_digest = had_inline_images
            .then(|| submission_digest(&submission.prompt, submission.hand.as_deref()))
            .transpose()?;
        if self.mode == LogMode::Sync {
            let slot = self.sync_state.as_ref().expect("sync mode has a sync_state");
            let mut state = slot.take().expect("the sync state is available");
            let result = state.submitted(prepared, original_digest).await;
            slot.put(state);
            return result;
        }
        self.state()
            .await?
            .run(move |state| {
                Box::pin(async move { state.submitted(prepared, original_digest).await })
            })
            .await
            .map_err(stopped)?
    }

    pub async fn interrupted(&self, request_id: &str, note: &str) -> Result<(), StoreError> {
        if self.mode == LogMode::Sync {
            let slot = self.sync_state.as_ref().expect("sync mode has a sync_state");
            let mut state = slot.take().expect("the sync state is available");
            let id = request_id.to_owned();
            let note = note.to_owned();
            let result = state.interrupted(&id, &note).await;
            slot.put(state);
            return result;
        }
        let id = request_id.to_owned();
        let note = note.to_owned();
        self.state()
            .await?
            .run_to_completion(move |state| {
                Box::pin(async move { state.interrupted(&id, &note).await })
            })
            .await
            .map_err(stopped)?
    }

    async fn recorded(&self, recording: Recording<'_>) -> Result<Vec<LoggedEvent>, String> {
        #[derive(Deserialize)]
        struct RecordedContextNotice {
            role: String,
            text: String,
            #[serde(default)]
            after_model_call_index: Option<u64>,
        }

        let encoded = crate::log_common::encoded_live(&recording)?;
        let mut arrivals = Vec::with_capacity(encoded.len());
        let mut notices = Vec::new();
        for (event, (live, request_id)) in recording.events.iter().zip(encoded) {
            let mut key = key(event, request_id.as_deref());
            if let SessionEvent::Agent { event, .. } = event
                && event.kind == AgentEventKind::ContextNotice
                && let Ok(notice) = event.decode_payload::<RecordedContextNotice>()
            {
                let turn = match request_id.clone() {
                    Some(turn) => Some(turn),
                    None if !event.request_id.is_empty() => Some(event.request_id.to_string()),
                    None => self.running().await.map_err(|error| error.to_string())?,
                };
                if let Some(turn) = turn {
                    key = Some(Key::Notice);
                    notices.push(Fact::Marker(Marker::ContextNotice {
                        turn,
                        role: notice.role,
                        text: notice.text,
                        after_model_call_index: notice.after_model_call_index,
                    }));
                }
            }
            arrivals.push(Arrival::new(key, request_id, live));
        }
        for fact in notices {
            self.facts
                .append_at_tip(Box::new(move |_unseen, sink| sink.append(fact)))
                .await
                .map_err(|error| error.to_string())?;
        }
        let publishing = self.publishing().await.map_err(|error| error.to_string())?;
        let (facts, cursor) = (Arc::clone(&self.facts), Arc::clone(&self.cursor));
        publishing
            .run(move |publishing| {
                Box::pin(async move { publishing.publish(&facts, &cursor, arrivals).await })
            })
            .await
            .map_err(|error| stopped(error).to_string())?
            .map_err(|error| error.to_string())
    }

    async fn running(&self) -> Result<Option<String>, StoreError> {
        self.state()
            .await?
            .run(|state| {
                Box::pin(async move {
                    state
                        .turns
                        .iter()
                        .rev()
                        .find(|turn| turn.state == TurnState::Running)
                        .map(|turn| turn.request_id.clone())
                })
            })
            .await
            .map_err(stopped)
    }
}

impl EventLog for GateLog {
    fn record<'a>(
        &'a self,
        recording: Recording<'a>,
    ) -> HostFuture<'a, Result<Vec<LoggedEvent>, String>> {
        Box::pin(self.recorded(recording))
    }

    fn flush(&self) -> Logged<'_, ()> {
        Box::pin(async { Ok(()) })
    }
}


// ----- Event page derivation from gate entries -----
// Produces the Stored<SessionEvent> wire shape:
//   { source: "agent", event: { type: "...", payload: {...} } }
// with model.call.completed usage parsed from each backend's ModelOut response
// (Claude, Codex/OpenAI Responses, Gemini/Antigravity), and assistant.message
// derived from ModelOut content blocks.

#[derive(Serialize)]
struct StoredAgentEvent<'a, T> {
    source: &'static str,
    event: EventBody<'a, T>,
}

#[derive(Serialize)]
struct EventBody<'a, T> {
    #[serde(rename = "type")]
    kind: &'static str,
    payload: &'a T,
}

#[derive(Serialize)]
struct ModelCallPayload<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    call_index: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<&'a str>,
    usage: ModelCallUsage,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration_ns: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    attempt: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    time_to_first_event_ns: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    time_to_first_output_ns: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timing: Option<TimingPayload>,
}

#[derive(Serialize)]
struct TimingPayload {
    replayed: bool,
}

#[derive(Serialize)]
struct ModelCallUsage {
    input_tokens: u64,
    input_tokens_details: InputTokensDetails,
    output_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_tokens_details: Option<OutputTokensDetails>,
    total_tokens: u64,
}

#[derive(Serialize)]
struct InputTokensDetails {
    cached_tokens: u64,
    cache_write_tokens: u64,
}

#[derive(Serialize)]
struct OutputTokensDetails {
    reasoning_tokens: u64,
}

#[derive(Serialize)]
struct InputAcceptedPayload<'a> {
    kind: &'static str,
    request_id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input: Option<&'a RawValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    item_id: Option<&'a str>,
}

#[derive(Serialize)]
struct RunStartedPayload<'a> {
    request_id: &'a str,
}

#[derive(Serialize)]
struct ToolCallPayload<'a> {
    call_id: &'a str,
    tool: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    arguments: Option<&'a RawValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_call_id: Option<&'a str>,
}

#[derive(Serialize)]
struct ToolResultPayload<'a> {
    call_id: &'a str,
    result: &'a RawValue,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration_ns: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    started_after_ns: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    structured_result: Option<&'a RawValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parent_call_id: Option<&'a str>,
}

#[derive(Deserialize)]
struct OutputCodeMetadata<'a> {
    #[serde(default, borrow)]
    metadata: Option<CodeMetadataField<'a>>,
}

#[derive(Deserialize)]
struct CodeMetadataField<'a> {
    #[serde(default, borrow, rename = "_nanocode_code")]
    code: Option<NestedCodeBlock<'a>>,
}

#[derive(Deserialize)]
struct NestedCodeBlock<'a> {
    #[serde(default)]
    origin_call_id: Option<String>,
    #[serde(default, borrow)]
    calls: Vec<NestedCodeCall<'a>>,
}

#[derive(Deserialize)]
struct NestedCodeCall<'a> {
    call_id: String,
    name: String,
    #[serde(default, borrow)]
    input: Option<&'a RawValue>,
    #[serde(default, borrow)]
    output: Option<&'a RawValue>,
    #[serde(default, borrow)]
    structured_result: Option<&'a RawValue>,
    #[serde(default)]
    success: Option<bool>,
    #[serde(default)]
    started_after_ns: Option<u64>,
    #[serde(default)]
    duration_ns: Option<u64>,
}

#[derive(Serialize)]
struct TextResult<'a> {
    text: Option<&'a RawValue>,
}

#[derive(Serialize)]
struct RunCompletedPayload<'a> {
    request_id: &'a str,
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    cost_usd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Serialize)]
struct ContextNoticePayload<'a> {
    role: &'a str,
    text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    after_model_call_index: Option<u64>,
}

#[derive(Serialize)]
struct AssistantMessagePayload<'a> {
    text: &'a str,
    model_call_index: u64,
}

fn event_body(kind: &'static str, payload: &impl Serialize) -> Result<Box<RawValue>, StoreError> {
    raw(&StoredAgentEvent {
        source: "agent",
        event: EventBody { kind, payload },
    })
}

struct ParsedUsage {
    usage: ModelCallUsage,
    model: Option<String>,
    stop_reason: Option<String>,
}

#[derive(Default, Deserialize)]
struct Responded {
    #[serde(default)]
    id: Option<String>,
}

fn parse_usage(response: &RawValue) -> ParsedUsage {
    let parsed: Result<Json, _> = serde_json::from_str(response.get());
    let obj = match &parsed {
        Ok(Json::Object(obj)) => obj,
        _ => {
            return ParsedUsage {
                usage: ModelCallUsage {
                    input_tokens: 0,
                    input_tokens_details: InputTokensDetails {
                        cached_tokens: 0,
                        cache_write_tokens: 0,
                    },
                    output_tokens: 0,
                    output_tokens_details: None,
                    total_tokens: 0,
                },
                model: None,
                stop_reason: None,
            };
        }
    };

    // Claude: { usage: { input_tokens, output_tokens, cache_read_input_tokens, ... }, model, stop_reason }
    //   where input_tokens excludes cache_read_input_tokens and cache_creation_input_tokens.
    // Codex/OpenAI Responses: { usage: { input_tokens, input_tokens_details: { cached_tokens, ... },
    //   output_tokens, output_tokens_details: { reasoning_tokens }, total_tokens }, model, status }
    //   where input_tokens already includes cached_tokens.
    if let Some(usage) = obj.get("usage") {
        let input = usage
            .get("input_tokens")
            .and_then(Json::as_u64)
            .unwrap_or(0);
        let output = usage
            .get("output_tokens")
            .and_then(Json::as_u64)
            .unwrap_or(0);
        let exclusive_cache = usage.get("cache_read_input_tokens").is_some()
            || usage.get("cache_creation_input_tokens").is_some()
            || usage.get("cached_input_tokens").is_some()
            || usage.get("cache_write_input_tokens").is_some();
        let cached = usage
            .get("cache_read_input_tokens")
            .or_else(|| usage.get("cached_input_tokens"))
            .or_else(|| {
                usage
                    .get("input_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
            })
            .and_then(Json::as_u64)
            .unwrap_or(0);
        let cache_write = usage
            .get("cache_creation_input_tokens")
            .or_else(|| usage.get("cache_write_input_tokens"))
            .or_else(|| {
                usage
                    .get("input_tokens_details")
                    .and_then(|d| d.get("cache_write_tokens"))
            })
            .and_then(Json::as_u64)
            .unwrap_or(0);
        let total_input = if exclusive_cache {
            input.saturating_add(cached).saturating_add(cache_write)
        } else {
            input
        };
        let output_tokens_details = usage
            .get("output_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .or_else(|| usage.get("reasoning_output_tokens"))
            .and_then(Json::as_u64)
            .filter(|tokens| *tokens > 0 || usage.get("output_tokens_details").is_some())
            .map(|reasoning_tokens| OutputTokensDetails { reasoning_tokens });
        let model = model_name(obj).map(str::to_owned);
        let stop = obj
            .get("stop_reason")
            .or_else(|| obj.get("status"))
            .and_then(Json::as_str)
            .map(str::to_owned);
        return ParsedUsage {
            usage: ModelCallUsage {
                input_tokens: total_input,
                input_tokens_details: InputTokensDetails {
                    cached_tokens: cached,
                    cache_write_tokens: cache_write,
                },
                output_tokens: output,
                output_tokens_details,
                total_tokens: total_input.saturating_add(output),
            },
            model,
            stop_reason: stop,
        };
    }

    // Antigravity/Gemini: { counters: { usage: { input, cached, output, reasoning, total } } }
    if let Some(counters) = obj.get("counters") {
        let usage = counters.get("usage");
        let input = usage
            .and_then(|u| u.get("input"))
            .and_then(Json::as_u64)
            .unwrap_or(0);
        let cached = usage
            .and_then(|u| u.get("cached"))
            .and_then(Json::as_u64)
            .unwrap_or(0);
        let output = usage
            .and_then(|u| u.get("output"))
            .and_then(Json::as_u64)
            .unwrap_or(0);
        let reasoning = usage
            .and_then(|u| u.get("reasoning"))
            .and_then(Json::as_u64)
            .unwrap_or(0);
        let total_output = output.saturating_add(reasoning);
        return ParsedUsage {
            usage: ModelCallUsage {
                input_tokens: input,
                input_tokens_details: InputTokensDetails {
                    cached_tokens: cached,
                    cache_write_tokens: 0,
                },
                output_tokens: total_output,
                output_tokens_details: None,
                total_tokens: input.saturating_add(total_output),
            },
            model: counters.as_object().and_then(model_name).map(str::to_owned),
            stop_reason: None,
        };
    }

    ParsedUsage {
        usage: ModelCallUsage {
            input_tokens: 0,
            input_tokens_details: InputTokensDetails {
                cached_tokens: 0,
                cache_write_tokens: 0,
            },
            output_tokens: 0,
            output_tokens_details: None,
            total_tokens: 0,
        },
        model: obj.get("model").and_then(Json::as_str).map(str::to_owned),
        stop_reason: obj.get("status").and_then(Json::as_str).map(str::to_owned),
    }
}

fn extract_backend_decision_model(raw: &RawValue) -> Option<String> {
    let parsed: Json = serde_json::from_str(raw.get()).ok()?;
    let model = parsed.get("settings")?.get("model")?;
    if let Some(name) = model.as_str() {
        return (!name.is_empty()).then(|| name.to_owned());
    }
    let name = model.get("model")?.as_str()?;
    (!name.is_empty()).then(|| name.to_owned())
}

fn model_name(obj: &Map<String, Json>) -> Option<&str> {
    ["reported_model", "model"].into_iter().find_map(|field| {
        obj.get(field)
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
    })
}

fn estimate_model_out_cost(response: &RawValue, fallback_model: Option<&str>) -> Option<UsdAmount> {
    let obj: Json = serde_json::from_str(response.get()).ok()?;
    let model_str = model_name(obj.as_object()?).or(fallback_model);

    if let Some(usage) = obj.get("usage") {
        if let Some(cost) = usage
            .get("estimated_cost")
            .and_then(|v| serde_json::from_value::<EstimatedUsdCost>(v.clone()).ok())
        {
            return Some(cost.amount());
        }
        if let Some(cost) = usage
            .get("reported_cost")
            .and_then(|v| serde_json::from_value::<ReportedCost>(v.clone()).ok())
        {
            return Some(cost.usd);
        }
        if let Some(usd) = usage
            .get("cost")
            .and_then(Json::as_f64)
            .filter(|usd| usd.is_finite() && *usd >= 0.0)
        {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let nano_usd = (usd * 1e9).round() as u64;
            return Some(UsdAmount::from_nano_usd(nano_usd));
        }

        let model_str = model_str?;
        if let Ok(claude_model) = model_str.parse::<ClaudeModel>() {
            let input_tokens = usage.get("input_tokens").and_then(Json::as_u64).unwrap_or(0);
            let cache_read_input_tokens = usage
                .get("cache_read_input_tokens")
                .or_else(|| usage.get("cached_input_tokens"))
                .and_then(Json::as_u64)
                .unwrap_or(0);
            let output_tokens = usage
                .get("output_tokens")
                .and_then(Json::as_u64)
                .unwrap_or(0);
            let (cache_write_5m_input_tokens, cache_write_1h_input_tokens) =
                if let Some(created) = usage.get("cache_creation") {
                    (
                        created
                            .get("ephemeral_5m_input_tokens")
                            .and_then(Json::as_u64)
                            .unwrap_or(0),
                        created
                            .get("ephemeral_1h_input_tokens")
                            .and_then(Json::as_u64)
                            .unwrap_or(0),
                    )
                } else {
                    (
                        usage
                            .get("cache_creation_input_tokens")
                            .or_else(|| usage.get("cache_write_input_tokens"))
                            .and_then(Json::as_u64)
                            .unwrap_or(0),
                        0,
                    )
                };
            let fast_mode = obj.get("service_tier").and_then(Json::as_str) == Some("fast");
            return claude_model
                .estimate_cost(
                    ClaudeTokens {
                        input_tokens,
                        cache_read_input_tokens,
                        cache_write_5m_input_tokens,
                        cache_write_1h_input_tokens,
                        output_tokens,
                    },
                    fast_mode,
                )
                .map(|c| c.amount());
        }

        if let Some(codex_model) = Model::known(model_str) {
            if matches!(
                codex_model,
                Model::Custom(_) | Model::DaybreakBlue | Model::DaybreakRed | Model::Sol60
            ) {
                return None;
            }
            let raw_input = usage.get("input_tokens").and_then(Json::as_u64).unwrap_or(0);
            let output_tokens = usage
                .get("output_tokens")
                .and_then(Json::as_u64)
                .unwrap_or(0);
            let cached_tokens = usage
                .get("input_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .or_else(|| usage.get("cached_input_tokens"))
                .and_then(Json::as_u64)
                .unwrap_or(0);
            let cache_write_tokens = usage
                .get("input_tokens_details")
                .and_then(|d| d.get("cache_write_tokens"))
                .or_else(|| usage.get("cache_write_input_tokens"))
                .and_then(Json::as_u64)
                .unwrap_or(0);
            let exclusive_cache = usage.get("cached_input_tokens").is_some()
                || usage.get("cache_write_input_tokens").is_some();
            let input_tokens = if exclusive_cache {
                raw_input
                    .saturating_add(cached_tokens)
                    .saturating_add(cache_write_tokens)
            } else {
                raw_input
            };
            let service_tier = match obj.get("service_tier").and_then(Json::as_str) {
                Some("priority") => ServiceTier::Priority,
                Some("fast") => ServiceTier::Fast,
                Some("ultrafast") => ServiceTier::Ultrafast,
                _ => ServiceTier::Standard,
            };
            return Some(
                estimate_tokens(
                    input_tokens,
                    cached_tokens,
                    cache_write_tokens,
                    output_tokens,
                    codex_model,
                    service_tier,
                )
                .amount(),
            );
        }

        if let Some(cost) = estimate_gemini_cost(
            model_str,
            GeminiTokens {
                input_tokens: {
                    let raw_input = usage.get("input_tokens").and_then(Json::as_u64).unwrap_or(0);
                    let cached = usage
                        .get("cached_input_tokens")
                        .and_then(Json::as_u64)
                        .unwrap_or(0);
                    if usage.get("cached_input_tokens").is_some() {
                        raw_input.saturating_add(cached)
                    } else {
                        raw_input
                    }
                },
                cached_input_tokens: usage
                    .get("input_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .or_else(|| usage.get("cached_input_tokens"))
                    .and_then(Json::as_u64)
                    .unwrap_or(0),
                output_tokens: usage
                    .get("output_tokens")
                    .and_then(Json::as_u64)
                    .unwrap_or(0),
            },
        ) {
            return Some(cost.amount());
        }
        return None;
    }

    if let Some(counters) = obj.get("counters") {
        if let Some(cost) = counters.get("call_cost") {
            return serde_json::from_value(cost.clone()).ok();
        }
        let usage = counters.get("usage")?;
        let model_str = model_name(counters.as_object()?).or(model_str)?;
        let input = usage.get("input").and_then(Json::as_u64).unwrap_or(0);
        let cached = usage.get("cached").and_then(Json::as_u64).unwrap_or(0);
        let output = usage.get("output").and_then(Json::as_u64).unwrap_or(0);
        let reasoning = usage.get("reasoning").and_then(Json::as_u64).unwrap_or(0);
        return estimate_gemini_cost(
            model_str,
            GeminiTokens {
                input_tokens: input,
                cached_input_tokens: cached,
                output_tokens: output.saturating_add(reasoning),
            },
        )
        .map(|c| c.amount());
    }

    None
}

fn extract_text(response: &RawValue) -> Option<String> {
    let parsed: Json = serde_json::from_str(response.get()).ok()?;

    // Claude: { content: [{ type: "text", text: "..." }, ...] }
    if let Some(content) = parsed.get("content").and_then(Json::as_array) {
        let mut text = String::new();
        for block in content {
            if block.get("type").and_then(Json::as_str) == Some("text") {
                if let Some(t) = block.get("text").and_then(Json::as_str) {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(t);
                }
            }
        }
        if !text.is_empty() {
            return Some(text);
        }
    }

    // Codex/OpenAI Responses: { output: [{ type: "message", content: [{ type: "output_text", text }] }] }
    if let Some(output) = parsed.get("output").and_then(Json::as_array) {
        let mut text = String::new();
        for item in output {
            let kind = item.get("type").and_then(Json::as_str);
            if kind == Some("message") {
                if let Some(content) = item.get("content").and_then(Json::as_array) {
                    for block in content {
                        if block.get("type").and_then(Json::as_str) == Some("output_text") {
                            if let Some(t) = block.get("text").and_then(Json::as_str) {
                                if !text.is_empty() {
                                    text.push('\n');
                                }
                                text.push_str(t);
                            }
                        }
                    }
                }
            }
        }
        if !text.is_empty() {
            return Some(text);
        }
    }

    // Antigravity/Gemini: { parts: [{ text: "..." }, ...] }
    if let Some(parts) = parsed.get("parts").and_then(Json::as_array) {
        let mut text = String::new();
        for part in parts {
            if let Some(t) = part.get("text").and_then(Json::as_str) {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(t);
            }
        }
        if !text.is_empty() {
            return Some(text);
        }
    }

    None
}

#[derive(Deserialize)]
struct Instructed<'a> {
    #[serde(borrow)]
    instruction: &'a RawValue,
}

fn instruction(value: &RawValue) -> Option<&RawValue> {
    serde_json::from_str::<Instructed<'_>>(value.get())
        .ok()
        .map(|prompt| prompt.instruction)
}

struct Use {
    call_id: String,
    tool: String,
    arguments: Option<Box<RawValue>>,
}

fn uses(extract: &dyn Extract, fact: &StoredFact) -> Vec<Use> {
    let Fact::ModelOut(ModelOut {
        response: Value::Inline(response),
        ..
    }) = fact
    else {
        return Vec::new();
    };
    let Ok(extracted) = extract.blocks(response) else {
        return Vec::new();
    };
    let blocks = &extracted.blocks;
    (0..blocks.len())
        .filter_map(|at| {
            let used = used(extract, blocks, at)?;
            let arguments = match &blocks[at] {
                Block::ToolUse { input, .. } => extract
                    .arguments(input)
                    .ok()
                    .and_then(|bytes| String::from_utf8(bytes).ok())
                    .and_then(|json| RawValue::from_string(json).ok()),
                _ => None,
            };
            Some(Use {
                call_id: used.id,
                tool: used.tool,
                arguments,
            })
        })
        .collect()
}

#[derive(Deserialize)]
struct Succeeded {
    success: bool,
}

fn succeeded(output: &RawValue) -> Option<&'static str> {
    serde_json::from_str::<Succeeded>(output.get())
        .ok()
        .map(|output| {
            if output.success {
                "completed"
            } else {
                "failed"
            }
        })
}

fn expand_code_output(output: &RawValue) -> Result<Option<Box<RawValue>>, StoreError> {
    if !output.get().contains("\"output_from_structured\"") {
        return Ok(None);
    }
    let mut value: Json = serde_json::from_str(output.get())
        .map_err(|error| invalid("decode code output", &error))?;
    let Some(calls) = value
        .pointer_mut("/metadata/_nanocode_code/calls")
        .and_then(Json::as_array_mut)
    else {
        return Ok(None);
    };
    let mut expanded = false;
    for call in calls.iter_mut().filter_map(Json::as_object_mut) {
        if call.get("output_from_structured") == Some(&Json::Bool(true))
            && !call.contains_key("output")
            && let Some(result) = call
                .get("structured_result")
                .filter(|value| value.is_object())
        {
            let text = result.to_string();
            call.remove("output_from_structured");
            call.insert("output".into(), Json::String(text));
            expanded = true;
        }
    }
    expanded.then(|| raw(&value)).transpose()
}

fn derive_events(
    entry: u64,
    fact: &StoredFact,
    uses: &[Use],
    paging: &Paging,
) -> Vec<(Key, Result<LoggedEvent, StoreError>)> {
    let at = now();
    let base = entry * EVENT_SLOTS;
    match fact {
        Fact::Input(input @ Input {
            turn,
            kind: InputKind::Prompt,
            ..
        }) => {
            let accepted = event_body("input.accepted", &InputAcceptedPayload {
                kind: "prompt",
                request_id: turn,
                session_id: input.session_id.as_deref(),
                input: match &input.value {
                    Value::Inline(value) => instruction(value),
                    Value::Blob(_) => None,
                },
                item_id: input.item_id.as_deref(),
            });
            let started = event_body("run.started", &RunStartedPayload { request_id: turn });
            vec![
                (
                    Key::Accepted(turn.clone()),
                    accepted.map(|body| logged(base, Some(turn), at, body)),
                ),
                (
                    Key::Started(turn.clone()),
                    started.map(|body| logged(base + RESULT_SLOT, Some(turn), at, body)),
                ),
            ]
        }
        Fact::Input(
            input @ Input {
                turn,
                kind: InputKind::Steer { message_id },
                ..
            },
        ) => {
            let request_id = message_id.as_deref().unwrap_or(turn);
            if let Value::Inline(metadata) = &input.metadata
                && serde_json::from_str::<Json>(metadata.get())
                    .is_ok_and(|meta| meta["staged"] == true)
            {
                return Vec::new();
            }
            let body = event_body(
                "input.accepted",
                &InputAcceptedPayload {
                    kind: "steer",
                    request_id,
                    session_id: input.session_id.as_deref(),
                    input: match &input.value {
                        Value::Inline(value) => instruction(value),
                        Value::Blob(_) => None,
                    },
                    item_id: input.item_id.as_deref(),
                },
            );
            vec![(
                Key::Accepted(request_id.to_owned()),
                body.map(|body| logged(base, Some(turn), at, body)),
            )]
        }
        Fact::ModelOut(model_out @ ModelOut {
            turn, response, ..
        }) => {
            let response_json = match response {
                Value::Inline(v) => v,
                _ => return Vec::new(),
            };
            let stride = RESULT_SLOT / (uses.len() as u64 + 2).next_power_of_two();
            let parsed = parse_usage(response_json);
            let responded: Responded =
                serde_json::from_str(response_json.get()).unwrap_or_default();
            let mut events = Vec::with_capacity(uses.len() + 2);

            let timing = if model_out.replayed {
                Some(TimingPayload { replayed: true })
            } else {
                None
            };
            let payload = ModelCallPayload {
                call_index: Some(entry),
                model: parsed.model.as_deref(),
                status: parsed.stop_reason.as_deref(),
                usage: parsed.usage,
                duration_ns: model_out.duration_ns,
                attempt: model_out.attempt.as_deref(),
                time_to_first_event_ns: model_out.time_to_first_event_ns,
                time_to_first_output_ns: model_out.time_to_first_output_ns,
                timing,
            };
            let body = event_body("model.call.completed", &payload);
            events.push((
                Key::ModelCall(responded.id.filter(|id| !id.is_empty())),
                body.map(|body| logged(base, Some(turn), at, body)),
            ));

            if let Some(text) = extract_text(response_json) {
                let body = event_body("assistant.message", &AssistantMessagePayload {
                    text: &text,
                    model_call_index: entry,
                });
                events.push((
                    Key::message(&text),
                    body.map(|body| logged(base + stride, Some(turn), at, body)),
                ));
            }
            for (slot, called) in (2..).zip(uses) {
                let body = event_body("tool.call", &ToolCallPayload {
                    call_id: &called.call_id,
                    tool: &called.tool,
                    arguments: called.arguments.as_deref(),
                    parent_call_id: None,
                });
                events.push((
                    Key::Call(called.call_id.clone()),
                    body.map(|body| logged(base + slot * stride, Some(turn), at, body)),
                ));
            }
            events
        }
        Fact::EffectResult(FactEffectResult {
            call_id, output, duration_ns, status, tool, structured_result,
        }) => {
            let output_value = match output {
                Value::Inline(v) => v,
                _ => return Vec::new(),
            };
            let called = paging.calls.get(call_id);
            let turn = paging.turn_of(fact);
            let mut events = Vec::new();
            let expanded = match expand_code_output(output_value) {
                Ok(value) => value,
                Err(error) => return vec![(Key::Nested, Err(error))],
            };
            let output_value = expanded.as_deref().unwrap_or(output_value);
            if output_value.get().contains("_nanocode_code")
                && let Ok(parsed) = serde_json::from_str::<OutputCodeMetadata>(output_value.get())
                && let Some(code) = parsed.metadata.and_then(|meta| meta.code)
            {
                let parent_id = code.origin_call_id.as_deref().unwrap_or(call_id.as_str());
                let nested = code
                    .calls
                    .iter()
                    .filter(|nested| !paging.calls.contains_key(nested.call_id.as_str()));
                for (slot, nested) in (base..base + RESULT_SLOT).step_by(2).zip(nested) {
                    let call_body = event_body("tool.call", &ToolCallPayload {
                        call_id: nested.call_id.as_str(),
                        tool: nested.name.as_str(),
                        arguments: nested.input,
                        parent_call_id: Some(parent_id),
                    });
                    events.push((
                        Key::Nested,
                        call_body.map(|body| logged(slot, turn, at, body)),
                    ));
                    let result_body = raw(&TextResult {
                        text: nested.output,
                    })
                    .and_then(|result_raw| {
                        event_body("tool.result", &ToolResultPayload {
                            call_id: nested.call_id.as_str(),
                            result: &result_raw,
                            duration_ns: nested.duration_ns,
                            started_after_ns: nested.started_after_ns,
                            status: nested
                                .success
                                .map(|ok| if ok { "completed" } else { "failed" }),
                            tool: Some(nested.name.as_str()),
                            structured_result: nested
                                .structured_result
                                .filter(|v| v.get() != "null"),
                            parent_call_id: Some(parent_id),
                        })
                    });
                    events.push((
                        Key::Nested,
                        result_body.map(|body| logged(slot + 1, turn, at, body)),
                    ));
                }
            }
            let body = event_body("tool.result", &ToolResultPayload {
                call_id,
                result: output_value,
                duration_ns: *duration_ns,
                started_after_ns: None,
                status: status.as_deref().or_else(|| succeeded(output_value)),
                tool: tool
                    .as_deref()
                    .or_else(|| called.map(|called| called.tool.as_str())),
                structured_result: structured_result.as_deref(),
                parent_call_id: None,
            });
            events.push((
                Key::Result(call_id.clone()),
                body.map(|body| logged(base + RESULT_SLOT, turn, at, body)),
            ));
            events
        }
        Fact::Marker(Marker::Status {
            turn,
            status: TurnStatus::Finished { outcome, result, cost_usd, .. },
        }) => {
            let status_str = match outcome {
                FactOutcome::Completed => "completed",
                FactOutcome::Failed => "failed",
                FactOutcome::Cancelled => "cancelled",
            };
            let failed = matches!(outcome, FactOutcome::Failed);
            let body = event_body(
                if failed { "run.failed" } else { "run.completed" },
                &RunCompletedPayload {
                    request_id: turn,
                    status: status_str,
                    cost_usd: (*cost_usd).or_else(|| paging.estimated_cost(turn)),
                    error: finished_error(result),
                },
            );
            let last = if paging.open.is_some() {
                paging.last
            } else {
                entry
            };
            vec![(
                Key::Ended {
                    turn: turn.clone(),
                    failed,
                },
                body.map(|body| logged(run_end(last), Some(turn), at, body)),
            )]
        }
        Fact::Marker(Marker::ContextNotice {
            turn, role, text, after_model_call_index,
        }) => {
            let mapped_after = after_model_call_index.map(|index| {
                if paging.answering.as_deref() == Some(turn.as_str()) {
                    usize::try_from(index)
                        .ok()
                        .and_then(|ordinal| ordinal.checked_sub(1))
                        .and_then(|ordinal| paging.outputs.get(ordinal))
                        .copied()
                        .unwrap_or(index)
                } else {
                    index
                }
            });
            let body = event_body("context.notice", &ContextNoticePayload {
                role,
                text,
                after_model_call_index: mapped_after,
            });
            vec![(
                Key::Notice,
                body.map(|body| logged(base, Some(turn), at, body)),
            )]
        }
        _ => Vec::new(),
    }
}

pub(crate) async fn paged(
    facts: &GateFactLog,
    request_id: Option<&str>,
    after: u64,
    limit: usize,
    max_bytes: Option<usize>,
) -> Result<LogPage, StoreError> {
    let query = Query {
        wanted: request_id.map(str::to_owned),
        after,
        limit,
        max_bytes,
    };
    let extract = facts.extract();
    let paging = facts
        .events_from(
            after / EVENT_SLOTS,
            request_id,
            Paging::default(),
            move |page, entry, fact| page.visited(&query, &*extract, entry, fact),
        )
        .await?;
    let next_cursor = paging.events.last().map_or(after, |event| event.seq);
    Ok(LogPage {
        events: paging.events,
        next_cursor,
        has_more: paging.has_more,
    })
}

impl GateLog {
    pub async fn page(&self, after: u64, limit: usize) -> Result<LogPage, StoreError> {
        paged(&self.facts, None, after, limit, None).await
    }

    pub async fn page_bounded(
        &self,
        after: u64,
        limit: usize,
        max_bytes: usize,
    ) -> Result<LogPage, StoreError> {
        paged(&self.facts, None, after, limit, Some(max_bytes)).await
    }

    pub async fn compacted_through(&self) -> Result<u64, StoreError> {
        let entries = self.facts.compacted_events().await?;
        Ok(match entries {
            0 => 0,
            entries => (entries + 1) * EVENT_SLOTS - 1,
        })
    }

    pub async fn turn_page(
        &self,
        request_id: &str,
        after: u64,
        limit: usize,
    ) -> Result<LogPage, StoreError> {
        paged(&self.facts, Some(request_id), after, limit, None).await
    }

    pub async fn turn_page_bounded(
        &self,
        request_id: &str,
        after: u64,
        limit: usize,
        max_bytes: usize,
    ) -> Result<LogPage, StoreError> {
        paged(&self.facts, Some(request_id), after, limit, Some(max_bytes)).await
    }

    async fn compacted_away(&self, request_id: &str) -> Result<Option<TurnRecord>, StoreError> {
        let task = self.facts.task().await.map_err(refused)?;
        if !task.seen(prompt_id(request_id)).await.map_err(refused)? {
            return Ok(None);
        }
        Ok(Some(TurnRecord {
            request_id: request_id.to_owned(),
            state: TurnState::Completed,
            digest: String::new(),
            prompt: None,
            hand: None,
            metadata: raw(&Map::new())?,
            cancel_requested: false,
            note: None,
            first_seq: 0,
            last_seq: None,
            result: None,
            retry: None,
        }))
    }

    async fn archived(&self, request_id: &str) -> Result<Option<TurnRecord>, StoreError> {
        let wanted = request_id.to_owned();
        let found = self
            .facts
            .events_from(0, Some(request_id), Archived::default(), move |held, entry, fact| {
                held.visited(&wanted, entry, fact)
            })
            .await?;
        found.record(request_id)
    }
}

struct Prompted {
    prompt: Box<RawValue>,
    metadata: Box<RawValue>,
    hand: Option<String>,
    first: u64,
}

#[derive(Default)]
struct Archived {
    prompt: Option<Prompted>,
    state: Option<TurnState>,
    note: Option<String>,
    last: u64,
    error: Option<String>,
}

impl Archived {
    fn visited(
        &mut self,
        wanted: &str,
        entry: Option<u64>,
        fact: &StoredFact,
    ) -> ControlFlow<()> {
        if let Some(entry) = entry.filter(|_| logs(fact)) {
            self.last = entry;
        }
        match fact {
            Fact::Input(Input {
                turn,
                kind: InputKind::Prompt,
                value: Value::Inline(value),
                metadata: Value::Inline(metadata),
                hand,
                first,
                ..
            }) if turn == wanted && self.prompt.is_none() => {
                self.prompt = Some(Prompted {
                    prompt: value.to_owned(),
                    metadata: metadata.to_owned(),
                    hand: hand.clone(),
                    first: first.or(entry.map(|entry| entry * EVENT_SLOTS)).unwrap_or_default(),
                });
            }
            Fact::Marker(Marker::Status { turn, status })
                if turn == wanted && self.prompt.is_some() =>
            {
                match status {
                    TurnStatus::Finished { outcome, result, .. } => {
                        self.state = Some(state_of(outcome));
                        self.note = None;
                        self.error = finished_error(result);
                        return ControlFlow::Break(());
                    }
                    TurnStatus::Interrupted { note } => self.note = Some(note.clone()),
                    TurnStatus::Running | TurnStatus::Cancelling | TurnStatus::Retrying { .. } => {}
                }
            }
            _ => {}
        }
        ControlFlow::Continue(())
    }

    fn record(self, request_id: &str) -> Result<Option<TurnRecord>, StoreError> {
        let Some(Prompted {
            prompt,
            metadata,
            hand,
            first,
        }) = self.prompt
        else {
            return Ok(None);
        };
        let prompt: Prompt = serde_json::from_str(prompt.get())
            .map_err(|error| invalid("decode a turn prompt", &error))?;
        let mut record = queued(
            request_id.to_owned(),
            prompt,
            hand,
            metadata,
            first,
        )?;
        record.state = self.state.unwrap_or(TurnState::Running);
        record.note = self.note;
        if self.state.is_some() {
            let mut fields = Map::new();
            if let Some(error) = self.error {
                fields.insert("error".to_owned(), Json::String(error));
            }
            let body = result_body(&record, record.state, &fields)?;
            record.last_seq = Some(run_end(self.last));
            record.result = Some(body);
        }
        Ok(Some(record))
    }
}

struct Query {
    wanted: Option<String>,
    after: u64,
    limit: usize,
    max_bytes: Option<usize>,
}

#[derive(Default)]
struct TurnCost {
    nano_usd: u64,
    calls: usize,
    unpriced: bool,
}

#[derive(Default)]
pub(crate) struct Paging {
    events: Vec<LoggedEvent>,
    bytes: usize,
    has_more: bool,
    calls: HashMap<String, Called>,
    outputs: Vec<u64>,
    answering: Option<String>,
    open: Option<String>,
    compacting: bool,
    last: u64,
    session_model: Option<String>,
    turn_models: HashMap<String, String>,
    costs: HashMap<String, TurnCost>,
}

struct Called {
    turn: Option<String>,
    tool: String,
}

impl Paging {
    fn visited(
        &mut self,
        query: &Query,
        extract: &dyn Extract,
        entry: Option<u64>,
        fact: &StoredFact,
    ) -> ControlFlow<()> {
        let wanted = query.wanted.as_deref();
        for (_, event) in self.derived(wanted, query.after, extract, entry, fact) {
            if event.seq <= query.after {
                continue;
            }
            let size = event.event.get().len();
            if self.events.len() == query.limit
                || query
                    .max_bytes
                    .is_some_and(|max| !self.events.is_empty() && self.bytes + size > max)
            {
                self.has_more = true;
                return ControlFlow::Break(());
            }
            self.bytes += size;
            self.events.push(event);
        }
        ControlFlow::Continue(())
    }

    pub(crate) fn derived(
        &mut self,
        wanted: Option<&str>,
        after: u64,
        extract: &dyn Extract,
        entry: Option<u64>,
        fact: &StoredFact,
    ) -> Vec<(Key, LoggedEvent)> {
        self.track_session_model(fact);
        let compacted = matches!(fact, Fact::ModelOut(_)) && std::mem::take(&mut self.compacting);
        self.compacting |= matches!(fact, Fact::Decision(Decision::Backend(body))
            if extract.decided(body) == Decided::Compaction);
        if let Some(entry) = entry.filter(|_| logs(fact)) {
            self.last = entry;
            self.open = self.turn_of(fact).map(str::to_owned).or_else(|| self.open.take());
        }
        if wanted.is_some_and(|wanted| self.turn_of(fact) != Some(wanted)) {
            return Vec::new();
        }
        let uses = if compacted {
            self.calls.clear();
            Vec::new()
        } else {
            uses(extract, fact)
        };
        self.track(entry, fact, &uses);
        let derived = match entry {
            Some(entry) if finishes(fact) || (entry + 1) * EVENT_SLOTS > after => {
                derive_events(entry, fact, &uses, self)
            }
            _ => Vec::new(),
        };
        self.settle(fact);
        derived
            .into_iter()
            .filter(|(key, _)| !compacted || matches!(key, Key::ModelCall(_)))
            .filter_map(|(key, event)| event.ok().map(|event| (key, event)))
            .collect()
    }

    pub(crate) fn open(&self) -> Option<&str> {
        self.open.as_deref()
    }

    pub(crate) const fn last(&self) -> u64 {
        self.last
    }

    pub(crate) fn called(&self, call_id: &str) -> bool {
        self.calls.contains_key(call_id)
    }

    fn track_session_model(&mut self, fact: &StoredFact) {
        match fact {
            Fact::Decision(Decision::Route { model }) => {
                self.session_model = Some(model.clone());
            }
            Fact::Decision(Decision::Backend(raw)) => {
                if let Some(model) = extract_backend_decision_model(raw) {
                    self.session_model = Some(model);
                }
            }
            _ => {}
        }
    }

    fn track(&mut self, entry: Option<u64>, fact: &StoredFact, uses: &[Use]) {
        match fact {
            Fact::Marker(Marker::RunConfig {
                turn,
                model: Some(model),
                ..
            }) => {
                self.turn_models.insert(turn.clone(), model.clone());
            }
            Fact::ModelOut(ModelOut {
                turn,
                response: Value::Inline(response),
                replayed,
                ..
            }) => {
                if self.answering.as_deref() != Some(turn) {
                    self.outputs.clear();
                    self.answering = Some(turn.clone());
                }
                self.outputs.extend(entry);
                for called in uses {
                    self.calls.insert(called.call_id.clone(), Called {
                        turn: Some(turn.clone()),
                        tool: called.tool.clone(),
                    });
                }
                if !*replayed {
                    let entry = self.costs.entry(turn.clone()).or_default();
                    entry.calls += 1;
                    let fallback_model = self
                        .turn_models
                        .get(turn)
                        .or(self.session_model.as_ref())
                        .map(String::as_str);
                    match estimate_model_out_cost(response, fallback_model) {
                        Some(amount) => {
                            entry.nano_usd = entry.nano_usd.saturating_add(amount.nano_usd());
                        }
                        None => entry.unpriced = true,
                    }
                }
            }
            Fact::ModelOut(ModelOut {
                turn,
                replayed: false,
                ..
            }) => {
                let entry = self.costs.entry(turn.clone()).or_default();
                entry.calls += 1;
                entry.unpriced = true;
            }
            Fact::Input(_)
            | Fact::Intent(_)
            | Fact::ModelOut(_)
            | Fact::EffectResult(_)
            | Fact::Decision(_)
            | Fact::Base(_)
            | Fact::Marker(_) => {}
        }
    }

    fn estimated_cost(&self, turn: &str) -> Option<f64> {
        let cost = self.costs.get(turn)?;
        (cost.calls > 0 && !cost.unpriced)
            .then(|| UsdAmount::from_nano_usd(cost.nano_usd).as_f64())
    }

    fn settle(&mut self, fact: &StoredFact) {
        match fact {
            Fact::EffectResult(FactEffectResult { call_id, .. }) => {
                self.calls.remove(call_id);
            }
            Fact::Marker(Marker::Status {
                turn,
                status: TurnStatus::Finished { .. },
            }) => {
                self.costs.remove(turn);
                self.turn_models.remove(turn);
                self.open = None;
            }
            _ => {}
        }
    }

    fn turn_of<'a>(&'a self, fact: &'a StoredFact) -> Option<&'a str> {
        match fact {
            Fact::Input(Input { turn, .. })
            | Fact::ModelOut(ModelOut { turn, .. })
            | Fact::Marker(
                Marker::Status { turn, .. }
                | Marker::ContextNotice { turn, .. }
                | Marker::RunConfig { turn, .. },
            ) => Some(turn),
            Fact::Intent(intent) => intent.turn.as_deref(),
            Fact::EffectResult(FactEffectResult { call_id, .. })
                if !sim::mutated(sim::Mutation::ResultsUnattributed) =>
            {
                self.calls
                    .get(call_id)
                    .and_then(|called| called.turn.as_deref())
            }
            Fact::EffectResult(_) | Fact::Decision(_) | Fact::Base(_) | Fact::Marker(_) => None,
        }
    }
}

const fn logs(fact: &StoredFact) -> bool {
    matches!(
        fact,
        Fact::Input(Input {
            kind: InputKind::Prompt | InputKind::Steer { .. },
            ..
        }) | Fact::ModelOut(_)
            | Fact::EffectResult(_)
            | Fact::Marker(Marker::ContextNotice { .. })
    )
}

const fn finishes(fact: &StoredFact) -> bool {
    matches!(
        fact,
        Fact::Marker(Marker::Status {
            status: TurnStatus::Finished { .. },
            ..
        })
    )
}

impl TurnLog for GateLog {
    fn turn<'a>(&'a self, request_id: &'a str) -> Logged<'a, Option<TurnRecord>> {
        let id = request_id.to_owned();
        Box::pin(async move {
            if self.mode == LogMode::Sync {
                return self.with_sync(|state| {
                    Ok(state.position(&id).map(|index| state.turns[index].clone()))
                }).await;
            }
            let held = self
                .state()
                .await?
                .run(move |state| {
                    Box::pin(
                        async move { state.position(&id).map(|index| state.turns[index].clone()) },
                    )
                })
                .await
                .map_err(stopped)?;
            match held {
                Some(record) => Ok(Some(record)),
                None if self.mode == LogMode::SyncDurable => Ok(None),
                None if sim::mutated(sim::Mutation::ArchivedTurnUnread) => Ok(None),
                None => match self.archived(request_id).await? {
                    Some(record) => Ok(Some(record)),
                    None => self.compacted_away(request_id).await,
                },
            }
        })
    }

    fn pending(&self) -> Logged<'_, Vec<TurnRecord>> {
        Box::pin(async move {
            if self.mode == LogMode::Sync {
                return self.with_sync(|state| {
                    Ok(state.turns.iter().filter(|r| !r.state.is_terminal()).cloned().collect())
                }).await;
            }
            self.state().await?
                .run(|state| {
                    Box::pin(async move {
                        state
                            .turns
                            .iter()
                            .filter(|record| !record.state.is_terminal())
                            .cloned()
                            .collect()
                    })
                })
                .await
                .map_err(stopped)
        })
    }

    fn start<'a>(&'a self, request_id: &'a str) -> Logged<'a, Option<Started>> {
        Box::pin(async move {
            let started = self.start_turn(request_id, self.start_mode()).await?;
            if self.acknowledges && started.is_some() {
                if self.mode == LogMode::Sync {
                    self.acknowledged(request_id).await?;
                } else {
                    Self::crash_window().await;
                }
            }
            Ok(started)
        })
    }

    fn start_unacked<'a>(&'a self, request_id: &'a str) -> Logged<'a, Option<Started>> {
        Box::pin(self.start_turn(request_id, StartMode::Deferred(Arc::clone(&self.facts))))
    }

    fn acknowledge(&self) -> Logged<'_, ()> {
        Box::pin(async move {
            if sim::mutated(sim::Mutation::SteerUnacked) {
                return Ok(());
            }
            self.facts.ack().await.map(drop).map_err(refused)
        })
    }

    fn acknowledge_start<'a>(&'a self, request_id: &'a str) -> Logged<'a, ()> {
        Box::pin(self.acknowledged(request_id))
    }

    fn finish<'a>(
        &'a self,
        request_id: &'a str,
        state: TurnState,
        fields: &'a Map<String, Json>,
    ) -> Logged<'a, Option<(TurnRecord, LoggedEvent)>> {
        let id = request_id.to_owned();
        let fields = fields.clone();
        Box::pin(async move {
            if self.mode == LogMode::Sync {
                let slot = self.sync_state.as_ref().expect("sync mode has a sync_state");
                let mut sh = slot.take().expect("the sync state is available");
                let result = sh.finished(&id, state, &fields).await;
                slot.put(sh);
                return result;
            }
            self.state()
                .await?
                .run_to_completion(move |held| {
                    Box::pin(async move { held.finished(&id, state, &fields).await })
                })
                .await
                .map_err(stopped)?
        })
    }

    fn cancel<'a>(
        &'a self,
        request_id: &'a str,
        fields: &'a Map<String, Json>,
    ) -> Logged<'a, Answered> {
        let id = request_id.to_owned();
        let fields = fields.clone();
        Box::pin(async move {
            if self.mode == LogMode::Sync {
                let slot = self.sync_state.as_ref().expect("sync mode has a sync_state");
                let mut sh = slot.take().expect("the sync state is available");
                let result = sh.cancelled(&id, &fields).await;
                slot.put(sh);
                return result;
            }
            self.state().await?
                .run(move |state| Box::pin(async move { state.cancelled(&id, &fields).await }))
                .await
                .map_err(stopped)?
        })
    }

    fn replace_queued<'a>(
        &'a self,
        request_id: &'a str,
        edit_id: &'a str,
        text: &'a str,
        steering: bool,
    ) -> Logged<'a, Guarded<Replaced>> {
        let (id, edit, text) = (request_id.to_owned(), edit_id.to_owned(), text.to_owned());
        Box::pin(async move {
            if self.mode == LogMode::Sync {
                return self
                    .with_sync(|state| state.replaced(&id, &edit, &text, steering))
                    .await;
            }
            self.state()
                .await?
                .run(move |state| {
                    Box::pin(async move { state.replaced(&id, &edit, &text, steering) })
                })
                .await
                .map_err(stopped)?
        })
    }

    fn withdraw_steered<'a>(
        &'a self,
        request_id: &'a str,
        digest: &'a str,
    ) -> Logged<'a, Option<(TurnRecord, LoggedEvent)>> {
        let id = request_id.to_owned();
        let digest = digest.to_owned();
        Box::pin(async move {
            if self.mode == LogMode::Sync {
                let slot = self.sync_state.as_ref().expect("sync mode has a sync_state");
                let mut sh = slot.take().expect("the sync state is available");
                let result = sh.withdrawn(&id, &digest).await;
                slot.put(sh);
                return result;
            }
            self.state().await?
                .run(move |state| Box::pin(async move { state.withdrawn(&id, &digest).await }))
                .await
                .map_err(stopped)?
        })
    }
}

#[derive(Clone)]
pub struct GateTurns {
    log: Arc<GateLog>,
}

fn turn_error(error: StoreError) -> NanocodeError {
    NanocodeError::Backend {
        backend: "gate log",
        source: Arc::new(error),
    }
}

impl GateTurns {
    pub async fn open(facts: Arc<GateFactLog>, session_id: &str) -> Result<Self, StoreError> {
        Ok(Self {
            log: Arc::new(GateLog::open(facts, session_id).await?),
        })
    }

    #[must_use]
    pub fn log(&self) -> &GateLog {
        &self.log
    }

    /// Has starting a turn write its prompt as a gate before it returns:
    /// see [`GateLog::acknowledging`].
    #[must_use]
    pub fn acknowledging(self, acknowledges: bool) -> Self {
        let log = Arc::try_unwrap(self.log)
            .unwrap_or_else(|_arc| panic!("acknowledging called after the GateLog was shared"))
            .acknowledging(acknowledges);
        Self { log: Arc::new(log) }
    }

    pub async fn interrupted(&self) -> Result<Vec<(String, Prompt)>, StoreError> {
        Ok(TurnLog::pending(&*self.log)
            .await?
            .into_iter()
            .filter(|record| record.state == TurnState::Running)
            .filter_map(|record| record.prompt.map(|prompt| (record.request_id, prompt)))
            .collect())
    }

    /// Attach cell journal support to the underlying gate log.
    #[cfg(not(nanocode_gates_only))]
    #[must_use]
    pub fn with_cells(mut self, cells: Arc<GateCells>) -> Self {
        let log = Arc::try_unwrap(self.log)
            .unwrap_or_else(|_arc| {
                // This should only be called right after open, before any clones.
                panic!("with_cells called after the GateLog was shared");
            })
            .with_cells(cells);
        self.log = Arc::new(log);
        self
    }

    /// A CellJournalSink backed by the gate store.
    #[cfg(not(nanocode_gates_only))]
    #[must_use]
    pub fn sink(&self) -> Option<Arc<dyn CellJournalSink>> {
        self.log.sink()
    }
}

async fn admitted(
    log: &GateLog,
    request_id: String,
    prompt: Prompt,
    start: bool,
) -> nanocode_agent_core::Result<TurnAdmission> {
    log.settle_rejected_input(Some(&request_id)).await?;
    let submission = Submission {
        request_id,
        prompt,
        hand: None,
        metadata: raw(&Map::new()).map_err(turn_error)?,
    };
    match log.submit(&submission).await.map_err(turn_error)? {
        Submitted::Accepted { .. } => {}
        Submitted::Existing(record) if record.state.is_terminal() => {
            if sim::mutated(sim::Mutation::ResentTurnMarked)
                && let Some(marks) = Option::clone(&log.marks.get())
            {
                marks.writing(record.request_id.clone()).await;
            }
            return Ok(TurnAdmission::Finished {
                report: record.report().map_err(turn_error)?,
            });
        }
        Submitted::Existing(_) => {}
        Submitted::Conflict(_) => {
            return Err(NanocodeError::InvalidRequest(format!(
                "request ID `{}` was submitted before with a different prompt",
                submission.request_id
            )));
        }
        Submitted::TooLarge { bytes, limit } => {
            return Err(NanocodeError::InvalidRequest(format!(
                "the prompt takes {bytes} bytes, over the session log's {limit}"
            )));
        }
    }
    if start {
        TurnLog::start(log, &submission.request_id)
            .await
            .map_err(turn_error)?
            .ok_or_else(|| {
                turn_error(StoreError::NotCommitted(
                    "the turn is no longer pending".into(),
                ))
            })?;
    }
    Ok(TurnAdmission::Run)
}

impl DurableTurns for GateTurns {
    fn mark_writes(&self, marks: Arc<dyn TurnMarks>) {
        self.log.marks.set(Some(marks));
    }

    fn begin(
        &self,
        request_id: String,
        prompt: Prompt,
    ) -> BackendFuture<nanocode_agent_core::Result<TurnAdmission>> {
        let log = Arc::clone(&self.log);
        Box::pin(async move { admitted(&log, request_id, prompt, true).await })
    }

    fn queue(
        &self,
        request_id: String,
        prompt: Prompt,
    ) -> BackendFuture<nanocode_agent_core::Result<TurnAdmission>> {
        let log = Arc::clone(&self.log);
        Box::pin(async move { admitted(&log, request_id, prompt, false).await })
    }

    fn start(&self, request_id: String) -> BackendFuture<nanocode_agent_core::Result<()>> {
        let log = Arc::clone(&self.log);
        Box::pin(async move {
            TurnLog::start(&*log, &request_id)
                .await
                .map(drop)
                .map_err(turn_error)
        })
    }

    fn routed(
        &self,
        request_id: String,
        started: bool,
    ) -> BackendFuture<nanocode_agent_core::Result<()>> {
        let log = Arc::clone(&self.log);
        Box::pin(async move {
            if started {
                return TurnLog::start_unacked(&*log, &request_id)
                    .await
                    .map(drop)
                    .map_err(turn_error);
            }
            let fields = Map::from_iter([("steered".to_owned(), Json::Bool(true))]);
            TurnLog::cancel(&*log, &request_id, &fields)
                .await
                .map(drop)
                .map_err(turn_error)
        })
    }

    fn end(
        &self,
        request_id: String,
        ending: TurnEnding,
    ) -> BackendFuture<nanocode_agent_core::Result<()>> {
        let log = Arc::clone(&self.log);
        Box::pin(async move {
            let (state, fields) = match ending {
                TurnEnding::Completed { final_message, usage } => {
                    let mut fields = Map::new();
                    fields.insert("final_message".to_owned(), Json::String(final_message));
                    if let Some(usage) = usage {
                        if let Ok(v) = serde_json::to_value(&usage) {
                            fields.insert("usage".to_owned(), v);
                        }
                    }
                    (TurnState::Completed, fields)
                }
                TurnEnding::Cancelled => (
                    TurnState::Cancelled,
                    Map::from_iter([("cancelled".to_owned(), Json::Bool(true))]),
                ),
                TurnEnding::Failed(error) => (
                    TurnState::Failed,
                    Map::from_iter([("error".to_owned(), Json::String(error))]),
                ),
            };
            TurnLog::finish(&*log, &request_id, state, &fields)
                .await
                .inspect_err(|_| log.facts.note_rejected(request_id))
                .map(drop)
                .map_err(turn_error)
        })
    }

    fn acknowledge(&self) -> BackendFuture<nanocode_agent_core::Result<()>> {
        let log = Arc::clone(&self.log);
        Box::pin(async move {
            log.facts
                .ack()
                .await
                .map(drop)
                .map_err(|error| turn_error(refused(error)))
        })
    }

    fn unanswered(&self) -> BackendFuture<nanocode_agent_core::Result<bool>> {
        let log = Arc::clone(&self.log);
        Box::pin(async move {
            log.facts
                .unanswered()
                .await
                .map_err(|error| turn_error(refused(error)))
        })
    }
}



fn finished_error(result: &RawValue) -> Option<String> {
    #[derive(Deserialize)]
    struct ErrorField {
        error: Option<String>,
    }
    serde_json::from_str::<ErrorField>(result.get())
        .ok()
        .and_then(|field| field.error)
        .filter(|error| !error.is_empty())
}

fn finished_cost_usd(fields: &Map<String, Json>) -> Option<f64> {
    fields
        .get("cost_usd")
        .and_then(Json::as_f64)
        .or_else(|| {
            fields
                .get("ok")
                .and_then(|ok| ok.get("usage"))
                .and_then(|usage| usage.get("estimated_cost"))
                .and_then(|cost| cost.get("usd"))
                .and_then(|usd| usd.as_f64().or_else(|| usd.as_str()?.parse::<f64>().ok()))
        })
}

#[cfg(test)]
mod usage_tests {
    use super::*;

    #[test]
    fn parse_usage_claude_sums_cache_tokens_and_omits_reasoning() {
        let raw = serde_json::value::to_raw_value(&serde_json::json!({
            "model": "claude-sonnet-4-6",
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 60,
                "cache_read_input_tokens": 30,
                "cache_creation_input_tokens": 10,
                "output_tokens": 12
            }
        }))
        .unwrap();
        let parsed = parse_usage(&raw);
        let json = serde_json::to_value(&parsed.usage).unwrap();
        assert_eq!(parsed.model.as_deref(), Some("claude-sonnet-4-6"));
        assert_eq!(parsed.stop_reason.as_deref(), Some("end_turn"));
        assert_eq!(json["input_tokens"], 100);
        assert_eq!(json["input_tokens_details"]["cached_tokens"], 30);
        assert_eq!(json["input_tokens_details"]["cache_write_tokens"], 10);
        assert_eq!(json["output_tokens"], 12);
        assert_eq!(json["total_tokens"], 112);
        assert!(json.get("output_tokens_details").is_none());
    }

    #[test]
    fn parse_usage_codex_keeps_inclusive_input_and_reasoning_tokens() {
        let raw = serde_json::value::to_raw_value(&serde_json::json!({
            "id": "resp_1",
            "model": "gpt-5.4",
            "status": "completed",
            "output": [],
            "usage": {
                "input_tokens": 100,
                "input_tokens_details": { "cached_tokens": 40 },
                "output_tokens": 7,
                "output_tokens_details": { "reasoning_tokens": 3 },
                "total_tokens": 107
            }
        }))
        .unwrap();
        let parsed = parse_usage(&raw);
        let json = serde_json::to_value(&parsed.usage).unwrap();
        assert_eq!(parsed.model.as_deref(), Some("gpt-5.4"));
        assert_eq!(parsed.stop_reason.as_deref(), Some("completed"));
        assert_eq!(json["input_tokens"], 100);
        assert_eq!(json["input_tokens_details"]["cached_tokens"], 40);
        assert_eq!(json["input_tokens_details"]["cache_write_tokens"], 0);
        assert_eq!(json["output_tokens"], 7);
        assert_eq!(json["output_tokens_details"]["reasoning_tokens"], 3);
        assert_eq!(json["total_tokens"], 107);
    }

    #[test]
    fn finished_cost_usd_reads_direct_or_nested_ok_usage_cost() {
        let direct: Map<String, Json> = serde_json::from_value(serde_json::json!({
            "cost_usd": 0.125
        }))
        .unwrap();
        assert_eq!(finished_cost_usd(&direct), Some(0.125));

        let nested_str: Map<String, Json> = serde_json::from_value(serde_json::json!({
            "ok": {
                "usage": {
                    "estimated_cost": { "usd": "0.00001836" }
                }
            }
        }))
        .unwrap();
        assert_eq!(finished_cost_usd(&nested_str), Some(0.00001836));

        let nested_num: Map<String, Json> = serde_json::from_value(serde_json::json!({
            "ok": {
                "usage": {
                    "estimated_cost": { "usd": 0.5 }
                }
            }
        }))
        .unwrap();
        assert_eq!(finished_cost_usd(&nested_num), Some(0.5));
    }

    #[test]
    fn parse_usage_and_cost_support_pi_model_response_shape() {
        let raw = serde_json::value::to_raw_value(&serde_json::json!({
            "content": [{ "type": "text", "text": "done" }],
            "usage": {
                "input_tokens": 100,
                "cached_input_tokens": 50,
                "cache_write_input_tokens": 10,
                "output_tokens": 25,
                "reasoning_output_tokens": 8
            },
            "stop_reason": "end_turn",
            "reported_model": "gpt-6.2-astra"
        }))
        .unwrap();
        let parsed = parse_usage(&raw);
        let json = serde_json::to_value(&parsed.usage).unwrap();
        assert_eq!(parsed.model.as_deref(), Some("gpt-6.2-astra"));
        assert_eq!(parsed.stop_reason.as_deref(), Some("end_turn"));
        assert_eq!(json["input_tokens"], 160);
        assert_eq!(json["input_tokens_details"]["cached_tokens"], 50);
        assert_eq!(json["input_tokens_details"]["cache_write_tokens"], 10);
        assert_eq!(json["output_tokens"], 25);
        assert_eq!(json["output_tokens_details"]["reasoning_tokens"], 8);
        assert_eq!(json["total_tokens"], 185);
        assert!(estimate_model_out_cost(&raw, None).is_some());
    }
}
