use std::sync::{
    Weak,
    atomic::{AtomicU64, Ordering},
};

pub use nanocode_durability_core::{RefusalTrigger, TailTurn, TurnRefusal};
use nanocode_platform::{Instant, MaybeSend};
use nanocode_sync::{Atom, FutureExt, SetOnce, Signal, Slot};
use nanocode_types::events::{
    AgentEventKind, AgentEventPublisher, AttemptGate, BeforeAttempt, EventPayload, RefusalFallback,
};
use serde::{Deserialize, Serialize};

use super::backend::{
    BackendFuture, CompactionContent, CompactionResult, CompactionStatus, LifecycleBackend,
    StagedToolDescription, TurnMarks,
    sim::{Mutation, mutated},
};
use super::instructions::{Answer, Asking};
pub use super::instructions::{InstructionsFor, InstructionsSource, LiveInstructions};
use super::*;
use crate::CompactionRefusal;

#[cfg(not(target_family = "wasm"))]
pub type CompactionFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
#[cfg(target_family = "wasm")]
pub type CompactionFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CompactionId(Arc<str>);

impl CompactionId {
    fn new() -> Self {
        Self(Arc::from(nanocode_platform::uuid_v7().to_string()))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CompactionId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionTrigger {
    Threshold,
    Host,
    Overflow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionTail {
    pub items: u64,
    pub tokens: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SummaryUsage {
    Exact(TurnUsage),
    AtLeast(TurnUsage),
}

impl SummaryUsage {
    #[must_use]
    pub const fn reported(&self) -> &TurnUsage {
        match self {
            Self::Exact(usage) | Self::AtLeast(usage) => usage,
        }
    }

    #[must_use]
    pub const fn is_exact(&self) -> bool {
        matches!(self, Self::Exact(_))
    }

    fn unreported() -> Self {
        Self::AtLeast(TurnUsage::default())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledCompaction {
    pub id: CompactionId,
    pub usage: SummaryUsage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stale {
    History,
    Model,
    Account,
}

impl fmt::Display for Stale {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::History => "the history it summarized changed",
            Self::Model => "the session's model changed",
            Self::Account => "the session's account changed",
        })
    }
}

#[derive(Debug)]
pub enum CompactionFailure {
    Stale(Stale),
    Prepare(NanocodeError),
    Install(NanocodeError),
    Unresolved(String),
}

impl CompactionFailure {
    const fn overtaken(&self) -> bool {
        matches!(
            self,
            Self::Stale(_)
                | Self::Install(NanocodeError::CompactionRefused(
                    CompactionRefusal::UnfinishedTurn
                ))
        )
    }
}

impl fmt::Display for CompactionFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stale(stale) => write!(formatter, "the compaction is stale: {stale}"),
            Self::Prepare(error) => write!(formatter, "the summary failed: {error}"),
            Self::Install(error) => write!(formatter, "the compaction did not install: {error}"),
            Self::Unresolved(error) => {
                write!(formatter, "compaction persistence unresolved: {error}")
            }
        }
    }
}

pub enum CompactionOutcome {
    Installed(CompactionInstalled),
    Failed(CompactionFailure),
    Cancelled,
}

pub struct CompactionInstalled {
    pub tail: CompactionTail,
    pub input_tokens: u64,
    pub content: CompactionContent,
    pub host_binding: Option<StagedToolDescription>,
    pub refusal_fallback: Option<RefusalFallback>,
}

pub struct CompactionReceipt {
    pub id: CompactionId,
    pub trigger: CompactionTrigger,
    pub outcome: CompactionOutcome,
    pub usage: SummaryUsage,
    pub waited_ms: u64,
    pub duration_ms: u64,
    pub render_error: Option<String>,
}

impl CompactionReceipt {
    #[must_use]
    pub const fn installed(&self) -> Option<&CompactionInstalled> {
        match &self.outcome {
            CompactionOutcome::Installed(installed) => Some(installed),
            CompactionOutcome::Failed(_) | CompactionOutcome::Cancelled => None,
        }
    }

    #[must_use]
    pub const fn status(&self) -> &'static str {
        match &self.outcome {
            CompactionOutcome::Installed(_) => "installed",
            CompactionOutcome::Failed(CompactionFailure::Stale(_)) => "stale",
            CompactionOutcome::Failed(CompactionFailure::Unresolved(_)) => "unresolved",
            CompactionOutcome::Failed(_) => "failed",
            CompactionOutcome::Cancelled => "cancelled",
        }
    }
}

#[derive(Serialize)]
struct TicketStarted<'a> {
    compaction_id: &'a CompactionId,
    trigger: CompactionTrigger,
    cut_items: u64,
    active_context_tokens: u64,
}

#[derive(Serialize)]
struct TicketSettled<'a> {
    compaction_id: &'a CompactionId,
    trigger: CompactionTrigger,
    status: &'static str,
    usage: &'a SummaryUsage,
    waited_ms: u64,
    duration_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    tail: Option<CompactionTail>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a CompactionContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    host_binding: Option<&'a StagedToolDescription>,
    #[serde(skip_serializing_if = "Option::is_none")]
    refusal_fallback: Option<&'a RefusalFallback>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    render_error: Option<&'a str>,
}

fn publish<T: Serialize>(events: &AgentEventPublisher, kind: AgentEventKind, payload: &T) {
    if let Ok(payload) = EventPayload::encode(payload) {
        let _ = events.publish_next(kind, payload);
    }
}

fn millis(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

struct Instructions {
    render: Slot<Asking>,
    rendered: Slot<Result<Answer>>,
    ended: Signal,
}

struct TicketState {
    id: CompactionId,
    trigger: CompactionTrigger,
    started: Instant,
    cancel: Signal,
    gate: Option<Arc<AttemptGate>>,
    instructions: Option<Arc<Instructions>>,
    prepared: Signal,
    waiting: Slot<Instant>,
    waited_ms: AtomicU64,
    usage: SetOnce<SummaryUsage>,
    render_error: SetOnce<String>,
    receipt: SetOnce<Arc<CompactionReceipt>>,
}

impl TicketState {
    fn new(
        id: CompactionId,
        trigger: CompactionTrigger,
        gate: Option<Arc<AttemptGate>>,
        render: Option<Asking>,
    ) -> Self {
        Self {
            id,
            trigger,
            started: nanocode_platform::now(),
            cancel: Signal::new(),
            gate,
            instructions: render.map(|render| {
                Arc::new(Instructions {
                    render: Slot::new(Some(render)),
                    rendered: Slot::default(),
                    ended: Signal::new(),
                })
            }),
            prepared: Signal::new(),
            waiting: Slot::default(),
            waited_ms: AtomicU64::new(0),
            usage: SetOnce::new(),
            render_error: SetOnce::new(),
            receipt: SetOnce::new(),
        }
    }

    fn cancel(&self) {
        self.cancel.fire();
        if let Some(gate) = &self.gate {
            gate.invalidate();
        }
    }

    fn stopped(&self) -> bool {
        self.cancel.is_fired()
            || self
                .gate
                .as_ref()
                .is_some_and(|gate| gate.interrupted() || gate.finished().is_some())
    }

    fn waited(&self) {
        if let Some(since) = self.waiting.take() {
            self.waited_ms
                .fetch_add(millis(nanocode_platform::elapsed(since)), Ordering::AcqRel);
        }
    }

    fn leave_preparing(&self) {
        self.waited();
        self.prepared.fire();
    }

    async fn hold_turn(
        &self,
        until: impl Future<Output = ()>,
        cancelled: impl Future<Output = ()>,
    ) {
        self.waiting.put(nanocode_platform::now());
        let _waiting = Waiting(self);
        nanocode_sync::select! {
            () = until => {}
            () = cancelled => {}
        }
    }

    async fn rendered(self: Arc<Self>) {
        let Some(instructions) = &self.instructions else {
            return;
        };
        if let Some(render) = instructions.render.take() {
            let rendering = Rendering(Arc::clone(instructions));
            let state = Arc::clone(&self);
            nanocode_platform::spawn(async move {
                nanocode_sync::select! {
                    rendered = render() => drop(rendering.0.rendered.put(rendered)),
                    () = state.cancel.wait() => {}
                }
            });
        }
        nanocode_sync::select! {
            () = instructions.ended.wait() => {}
            () = self.cancel.wait() => {}
        }
    }

    fn installable(&self) -> bool {
        !self.stopped()
            && self
                .instructions
                .as_ref()
                .is_none_or(|instructions| instructions.ended.is_fired())
    }

    fn instructions(&self) -> Result<Option<Answer>> {
        self.instructions
            .as_ref()
            .map(|instructions| {
                instructions.rendered.take().unwrap_or_else(|| {
                    Err(NanocodeError::InvalidRequest(
                        "the instructions render stopped without a result".into(),
                    ))
                })
            })
            .transpose()
    }

    fn reported_usage(&self) -> SummaryUsage {
        self.usage
            .get()
            .cloned()
            .unwrap_or_else(SummaryUsage::unreported)
    }

    fn settled(&self, outcome: CompactionOutcome) -> Arc<CompactionReceipt> {
        self.waited();
        Arc::new(CompactionReceipt {
            id: self.id.clone(),
            trigger: self.trigger,
            outcome,
            usage: self.reported_usage(),
            waited_ms: self.waited_ms.load(Ordering::Acquire),
            duration_ms: millis(nanocode_platform::elapsed(self.started)),
            render_error: self.render_error.get().cloned(),
        })
    }

    fn settle(&self, receipt: Arc<CompactionReceipt>) {
        self.prepared.fire();
        assert!(
            self.receipt.set(receipt).is_ok(),
            "a compaction ticket settles once"
        );
    }
}

struct Rendering(Arc<Instructions>);

impl Drop for Rendering {
    fn drop(&mut self) {
        self.0.ended.fire();
    }
}

struct Waiting<'a>(&'a TicketState);

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.waited();
    }
}

#[derive(Clone)]
pub struct CompactionTicket(Arc<TicketState>);

impl CompactionTicket {
    #[must_use]
    pub fn id(&self) -> &CompactionId {
        &self.0.id
    }

    #[must_use]
    pub fn trigger(&self) -> CompactionTrigger {
        self.0.trigger
    }

    pub fn cancel(&self) {
        self.0.cancel();
    }

    pub async fn receipt(&self) -> Arc<CompactionReceipt> {
        Arc::clone(self.0.receipt.wait().await)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactionCut<R> {
    pub items: usize,
    pub revision: R,
    pub model: String,
    pub account: Option<String>,
}

impl<R: PartialEq> CompactionCut<R> {
    fn stale(&self, live: Option<&Self>) -> Option<Stale> {
        let Some(live) = live else {
            return Some(Stale::History);
        };
        if live.items != self.items || live.revision != self.revision {
            Some(Stale::History)
        } else if live.model != self.model {
            Some(Stale::Model)
        } else if live.account != self.account {
            Some(Stale::Account)
        } else {
            None
        }
    }
}

pub struct Captured<B: PreparedCompaction> {
    pub cut: CompactionCut<B::Revision>,
    pub snapshot: B::Snapshot,
    pub active_context_tokens: u64,
}

pub struct Preparation<S> {
    pub usage: SummaryUsage,
    pub summary: Result<S>,
}

pub struct CompactionRun {
    pub focus: Option<String>,
    ticket: Arc<TicketState>,
    events: AgentEventPublisher,
    _stream: AgentEvents,
}

impl CompactionRun {
    #[must_use]
    pub fn id(&self) -> &CompactionId {
        &self.ticket.id
    }

    #[must_use]
    pub fn trigger(&self) -> CompactionTrigger {
        self.ticket.trigger
    }

    #[must_use]
    pub const fn events(&self) -> &AgentEventPublisher {
        &self.events
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.ticket.cancel.is_fired()
    }

    pub async fn cancelled(&self) {
        self.ticket.cancel.wait().await;
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnMark {
    pub request_id: String,
    pub start: Option<usize>,
    pub end: Option<usize>,
    pub refusal: Option<TurnRefusal>,
}

impl TurnMark {
    fn follows(&self, cut: usize) -> bool {
        self.start.is_none_or(|start| start >= cut)
    }

    pub fn placed(self, mut place: impl FnMut(usize) -> Result<u32>) -> Result<TailTurn> {
        Ok(TailTurn {
            request_id: self.request_id,
            start: self.start.map(&mut place).transpose()?,
            end: self.end.map(place).transpose()?,
            refusal: self.refusal,
        })
    }
}

pub struct Install<'a, B: PreparedCompaction> {
    pub installed: InstalledCompaction,
    pub trigger: CompactionTrigger,
    pub cut: &'a CompactionCut<B::Revision>,
    pub snapshot: &'a B::Snapshot,
    pub summary: B::Summary,
    pub turns: Vec<TurnMark>,
}

pub trait PreparedCompaction: Send + Sync + Sized + 'static {
    type Revision: Clone + PartialEq + Send + Sync + 'static;
    type Snapshot: Send + Sync + 'static;
    type Summary: Send + 'static;
    type Live<'a>: MaybeSend;

    fn compactor(&self) -> &Compactor<Self>;

    fn cut(&self, live: &Self::Live<'_>, items: usize) -> Option<CompactionCut<Self::Revision>>;

    fn capture(&self, live: &Self::Live<'_>) -> Option<Captured<Self>>;

    fn capture_overflow(&self, live: &Self::Live<'_>) -> Option<Captured<Self>> {
        self.capture(live)
    }

    fn capture_last_boundary(self: Arc<Self>) -> BackendFuture<Result<Option<Captured<Self>>>>;

    fn prepare(
        self: Arc<Self>,
        ticket: Arc<Ticket<Self>>,
        run: CompactionRun,
    ) -> BackendFuture<Preparation<Self::Summary>>;

    fn install<'a>(
        &'a self,
        install: Install<'a, Self>,
        live: &'a mut Self::Live<'_>,
    ) -> CompactionFuture<'a, Result<CompactionInstalled>>;

    fn install_when_idle(self: Arc<Self>) -> BackendFuture<Result<()>>;
}

pub struct Ticket<B: PreparedCompaction> {
    state: Arc<TicketState>,
    cut: CompactionCut<B::Revision>,
    snapshot: B::Snapshot,
}

impl<B: PreparedCompaction> Ticket<B> {
    #[must_use]
    pub const fn snapshot(&self) -> &B::Snapshot {
        &self.snapshot
    }
}

enum Phase<B: PreparedCompaction> {
    Idle,
    Preparing(Arc<Ticket<B>>),
    Ready(Arc<Ticket<B>>, Arc<Slot<B::Summary>>),
    Installing(Arc<Ticket<B>>),
    Foreground,
}

impl<B: PreparedCompaction> Clone for Phase<B> {
    fn clone(&self) -> Self {
        match self {
            Self::Idle => Self::Idle,
            Self::Preparing(ticket) => Self::Preparing(Arc::clone(ticket)),
            Self::Ready(ticket, summary) => Self::Ready(Arc::clone(ticket), Arc::clone(summary)),
            Self::Installing(ticket) => Self::Installing(Arc::clone(ticket)),
            Self::Foreground => Self::Foreground,
        }
    }
}

impl<B: PreparedCompaction> Phase<B> {
    const fn ticket(&self) -> Option<&Arc<Ticket<B>>> {
        match self {
            Self::Preparing(ticket) | Self::Ready(ticket, _) | Self::Installing(ticket) => {
                Some(ticket)
            }
            Self::Idle | Self::Foreground => None,
        }
    }

    fn open(&self) -> Option<CompactionTicket> {
        self.ticket()
            .map(|ticket| CompactionTicket(Arc::clone(&ticket.state)))
    }
}

#[derive(Clone)]
enum Closed {
    Transient,
    Stopped,
    Unresolved(Arc<str>),
}

impl Closed {
    fn refusal(&self) -> NanocodeError {
        match self {
            Self::Transient => {
                NanocodeError::CompactionRefused(CompactionRefusal::TransientSession)
            }
            Self::Stopped => NanocodeError::AgentStopped,
            Self::Unresolved(detail) => NanocodeError::execution_policy_with_disposition(
                "compaction",
                crate::ExecutionPolicyDisposition::Reopen,
                NanocodeError::InvalidRequest(format!(
                    "compaction persistence unresolved: {detail}"
                )),
            ),
        }
    }
}

struct Standing<B: PreparedCompaction> {
    phase: Phase<B>,
    closed: Option<Closed>,
}

impl<B: PreparedCompaction> Clone for Standing<B> {
    fn clone(&self) -> Self {
        Self {
            phase: self.phase.clone(),
            closed: self.closed.clone(),
        }
    }
}

impl<B: PreparedCompaction> Standing<B> {
    fn claim(&mut self, phase: Phase<B>) -> Result<()> {
        if let Some(closed) = &self.closed {
            return Err(closed.refusal());
        }
        match &self.phase {
            Phase::Idle => {
                self.phase = phase;
                Ok(())
            }
            Phase::Foreground => Err(NanocodeError::CompactionRefused(
                CompactionRefusal::ForegroundRunning,
            )),
            Phase::Preparing(_) | Phase::Ready(..) | Phase::Installing(_) => Err(
                NanocodeError::CompactionRefused(CompactionRefusal::TicketOpen),
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextLoad {
    pub input: u64,
    pub window: u64,
    pub trigger: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtBoundary {
    Unchanged,
    Installed,
    Overflow,
}

pub struct Compactor<B: PreparedCompaction> {
    session_id: String,
    events: AgentEventPublisher,
    gate: Atom<Option<BeforeAttempt>>,
    standing: Atom<Standing<B>>,
    attempted: Atom<Option<CompactionCut<B::Revision>>>,
    turns: Atom<Vec<TurnMark>>,
    last: Atom<Option<InstalledCompaction>>,
    instructions: LiveInstructions,
}

impl<B: PreparedCompaction> Compactor<B> {
    #[must_use]
    pub fn new(
        session_id: impl Into<String>,
        events: AgentEventPublisher,
        instructions: LiveInstructions,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            events,
            gate: Atom::new(None),
            standing: Atom::new(Standing {
                phase: Phase::Idle,
                closed: None,
            }),
            attempted: Atom::new(None),
            turns: Atom::new(Vec::new()),
            last: Atom::new(None),
            instructions,
        }
    }

    #[must_use]
    pub fn instructions(&self) -> Option<Arc<str>> {
        self.instructions.text()
    }

    pub async fn ask_instructions(&self, cancelled: impl Future<Output = ()>) -> Result<()> {
        self.instructions.ask_turn(cancelled).await
    }

    pub fn restored(&self, last: Option<InstalledCompaction>) {
        self.last.set(last);
    }

    pub fn last_installed(&self) -> Option<InstalledCompaction> {
        Option::clone(&self.last.get())
    }

    async fn turn_writing(&self, request_id: &str) {
        if mutated(Mutation::AdmittedTurnUnmarked) {
            return;
        }
        self.turns.update(|turns| {
            if !turns.iter().any(|turn| turn.request_id == request_id) {
                turns.push(TurnMark {
                    request_id: request_id.to_owned(),
                    start: None,
                    end: None,
                    refusal: None,
                });
            }
        });
        let installing = self.standing.read(|standing| match &standing.phase {
            Phase::Installing(ticket) => Some(Arc::clone(&ticket.state)),
            _ => None,
        });
        if let Some(installing) = installing {
            installing.receipt.wait().await;
        }
    }

    fn turn_closed(&self, request_id: &str) {
        self.turns.update(|turns| {
            turns.retain(|turn| turn.start.is_some() || turn.request_id != request_id);
        });
    }

    pub fn turn_started(&self, request_id: &str, start: usize) {
        self.turns.update(|turns| {
            let waiting = turns
                .iter()
                .position(|turn| turn.start.is_none() && turn.request_id == request_id);
            let started = TurnMark {
                request_id: request_id.to_owned(),
                start: Some(start),
                end: None,
                refusal: None,
            };
            match waiting {
                Some(at) if mutated(Mutation::StartedTurnMovesLast) => {
                    turns.remove(at);
                    turns.push(started);
                }
                Some(at) => turns[at] = started,
                None => turns.push(started),
            }
        });
    }

    pub fn turn_ended(&self, request_id: &str, end: usize) {
        self.mark(request_id, |turn| turn.end = Some(end));
    }

    pub fn turn_refused(&self, request_id: &str, refusal: &TurnRefusal) {
        self.mark(request_id, |turn| {
            if turn.refusal.as_ref().is_none_or(|held| !held.fallback) {
                turn.refusal = Some(refusal.clone());
            }
        });
    }

    fn mark(&self, request_id: &str, change: impl Fn(&mut TurnMark)) {
        self.turns.update(|turns| {
            if let Some(turn) = turns
                .iter_mut()
                .rev()
                .find(|turn| turn.start.is_some() && turn.request_id == request_id)
            {
                change(turn);
            }
        });
    }

    pub fn is_ready(&self) -> bool {
        self.ready().is_some()
    }

    pub fn never_compacts(&self) -> bool {
        !mutated(Mutation::TransientRefusalEscapes)
            && self
                .standing
                .read(|standing| matches!(standing.closed, Some(Closed::Transient)))
    }

    fn ready(&self) -> Option<Arc<TicketState>> {
        self.standing.read(|standing| match &standing.phase {
            Phase::Ready(ticket, _) if !ticket.state.stopped() => Some(Arc::clone(&ticket.state)),
            _ => None,
        })
    }

    pub async fn rendered(&self) {
        if let Some(ready) = self.ready() {
            ready.rendered().await;
        }
    }

    fn resolved(&self) -> Result<()> {
        self.standing.read(|standing| match &standing.closed {
            Some(closed @ Closed::Unresolved(_)) => Err(closed.refusal()),
            Some(Closed::Transient | Closed::Stopped) | None => Ok(()),
        })
    }

    fn unresolved(&self, detail: &str) {
        if !mutated(Mutation::UnresolvedForgotten) {
            let closed = Closed::Unresolved(Arc::from(detail));
            self.standing
                .update(|standing| standing.closed = Some(closed.clone()));
        }
    }

    pub fn open(&self) -> Option<CompactionTicket> {
        self.standing.read(|standing| standing.phase.open())
    }

    pub fn close(&self) -> Option<CompactionTicket> {
        let open = self.standing.update(|standing| {
            if !matches!(standing.closed, Some(Closed::Unresolved(_)))
                && !mutated(Mutation::CloseForgotten)
            {
                standing.closed = Some(Closed::Stopped);
            }
            standing.phase.open()
        })?;
        open.cancel();
        Some(open)
    }

    fn begin(
        backend: &Arc<B>,
        trigger: CompactionTrigger,
        captured: Captured<B>,
        focus: Option<String>,
    ) -> Result<CompactionTicket> {
        let this = backend.compactor();
        let id = CompactionId::new();
        let render = this
            .instructions
            .asking(InstructionsFor::Install(id.clone()));
        let gate = Option::clone(&this.gate.get()).map(|check| {
            Arc::new(AttemptGate::new(
                this.session_id.clone(),
                id.to_string(),
                id.to_string(),
                check,
            ))
        });
        let (private, _) = AgentEventPublisher::channel(id.to_string());
        let (events, stream) = private.turn_channel(gate.clone());
        let state = Arc::new(TicketState::new(id, trigger, gate, render));
        let Captured {
            cut,
            snapshot,
            active_context_tokens,
        } = captured;
        let started = TicketStarted {
            compaction_id: &state.id,
            trigger,
            cut_items: cut.items as u64,
            active_context_tokens,
        };
        let ticket = Arc::new(Ticket {
            state: Arc::clone(&state),
            cut,
            snapshot,
        });
        this.standing
            .modify(|standing| standing.claim(Phase::Preparing(Arc::clone(&ticket))))?;
        if trigger == CompactionTrigger::Threshold {
            this.attempted.set(Some(ticket.cut.clone()));
        }
        this.turns
            .update(|turns| turns.retain(|turn| turn.follows(ticket.cut.items)));
        publish(&this.events, AgentEventKind::CompactionStarted, &started);
        let run = CompactionRun {
            focus,
            ticket: Arc::clone(&state),
            events: events.with_turn_id(Arc::clone(&state.id.0)),
            _stream: stream,
        };
        let driven = Driven {
            backend: Arc::clone(backend),
            ticket,
        };
        nanocode_platform::spawn(Self::drive(driven, run));
        Ok(CompactionTicket(state))
    }

    async fn drive(driven: Driven<B>, run: CompactionRun) {
        let Driven { backend, ticket } = &driven;
        let state = &ticket.state;
        let Preparation { usage, summary } =
            Arc::clone(backend).prepare(Arc::clone(ticket), run).await;
        if !mutated(Mutation::TicketUsageDropped) {
            assert!(
                state.usage.set(usage).is_ok(),
                "a ticket's usage is recorded once"
            );
        }
        let summary = match summary {
            _ if state.stopped() => {
                driven.settle(CompactionOutcome::Cancelled);
                return;
            }
            Err(error) => {
                let failure = CompactionFailure::Prepare(error);
                driven.settle(CompactionOutcome::Failed(failure));
                return;
            }
            Ok(summary) => Arc::new(Slot::new(Some(summary))),
        };
        backend.compactor().standing.update(|standing| {
            standing.phase = Phase::Ready(Arc::clone(ticket), Arc::clone(&summary));
        });
        state.leave_preparing();
        let mut idle = std::pin::pin!(Arc::clone(backend).install_when_idle());
        let ended = nanocode_sync::select! {
            ended = &mut idle => ended,
            () = state.cancel.wait() => {
                if !driven.settle(CompactionOutcome::Cancelled) {
                    let _ = idle.await;
                }
                return;
            }
        };
        let outcome = match ended {
            _ if state.stopped() || mutated(Mutation::IdleErrorDropped) => {
                CompactionOutcome::Cancelled
            }
            Err(error) => CompactionOutcome::Failed(CompactionFailure::Install(error)),
            Ok(()) => CompactionOutcome::Failed(CompactionFailure::Install(
                NanocodeError::InvalidRequest(
                    "the idle install ended without settling the compaction".into(),
                ),
            )),
        };
        driven.settle(outcome);
    }

    fn withdraw(&self, ticket: &Arc<Ticket<B>>) -> bool {
        self.standing.update(|standing| match &standing.phase {
            Phase::Preparing(open) | Phase::Ready(open, _) if Arc::ptr_eq(open, ticket) => {
                standing.phase = Phase::Installing(Arc::clone(ticket));
                true
            }
            _ => false,
        })
    }

    fn replaced(&self) {
        self.turns
            .update(|turns| turns.retain(|turn| turn.start.is_none()));
        if !mutated(Mutation::AttemptOutlivesInstall) {
            self.attempted.set(None);
        }
    }

    fn finish(&self, ticket: &Arc<Ticket<B>>, outcome: CompactionOutcome) {
        let state = &ticket.state;
        match &outcome {
            CompactionOutcome::Installed(_) => {
                self.last.set(Some(InstalledCompaction {
                    id: state.id.clone(),
                    usage: state.reported_usage(),
                }));
                self.replaced();
            }
            CompactionOutcome::Failed(CompactionFailure::Unresolved(detail)) => {
                self.unresolved(detail);
            }
            CompactionOutcome::Cancelled
                if state.trigger == CompactionTrigger::Threshold
                    && (state.cancel.is_fired() || mutated(Mutation::RefusedUncounted))
                    && !mutated(Mutation::CancelledCounts) =>
            {
                self.attempted.set(None);
            }
            CompactionOutcome::Failed(failure)
                if state.trigger == CompactionTrigger::Threshold
                    && failure.overtaken()
                    && !mutated(Mutation::OvertakenCounts) =>
            {
                self.attempted.set(None);
            }
            CompactionOutcome::Cancelled | CompactionOutcome::Failed(_) => {}
        }
        let receipt = state.settled(outcome);
        let installed = receipt.installed();
        publish(
            &self.events,
            AgentEventKind::CompactionSettled,
            &TicketSettled {
                compaction_id: &receipt.id,
                trigger: receipt.trigger,
                status: receipt.status(),
                usage: &receipt.usage,
                waited_ms: receipt.waited_ms,
                duration_ms: receipt.duration_ms,
                tail: installed.map(|installed| installed.tail),
                content: installed.map(|installed| &installed.content),
                host_binding: installed.and_then(|installed| installed.host_binding.as_ref()),
                refusal_fallback: installed
                    .and_then(|installed| installed.refusal_fallback.as_ref()),
                error: match &receipt.outcome {
                    CompactionOutcome::Failed(failure) => Some(failure.to_string()),
                    CompactionOutcome::Installed(_) | CompactionOutcome::Cancelled => None,
                },
                render_error: receipt.render_error.as_deref(),
            },
        );
        self.standing.update(|standing| {
            assert!(
                standing
                    .phase
                    .ticket()
                    .is_some_and(|open| Arc::ptr_eq(open, ticket)),
                "a compaction ticket settles while it is open"
            );
            standing.phase = Phase::Idle;
        });
        state.settle(receipt);
    }

    pub async fn install_ready(backend: &B, live: &mut B::Live<'_>) -> Result<Option<u64>> {
        backend.compactor().rendered().await;
        let installed = Self::install_rendered(backend, live).await?;
        Ok(installed.map(|(input, _)| input))
    }

    async fn install_in_turn(
        backend: &B,
        live: &mut B::Live<'_>,
        cancelled: impl Future<Output = ()> + MaybeSend,
    ) -> Result<Option<(u64, CompactionTail)>> {
        if let Some(ready) = backend.compactor().ready() {
            let rendered = Arc::clone(&ready).rendered();
            if mutated(Mutation::TurnWaitsForRender) {
                rendered.await;
            } else {
                ready.hold_turn(rendered, cancelled).await;
            }
        }
        Self::install_rendered(backend, live).await
    }

    async fn install_rendered(
        backend: &B,
        live: &mut B::Live<'_>,
    ) -> Result<Option<(u64, CompactionTail)>> {
        let this = backend.compactor();
        this.resolved()?;
        let claimed = this.standing.update(|standing| match &standing.phase {
            Phase::Ready(ticket, summary) if ticket.state.installable() => {
                let claimed = (Arc::clone(ticket), Arc::clone(summary));
                standing.phase = Phase::Installing(Arc::clone(&claimed.0));
                Some(claimed)
            }
            _ => None,
        });
        let Some((ticket, summary)) = claimed else {
            return Ok(None);
        };
        let claim = Claim {
            compactor: this,
            ticket: Some(ticket),
        };
        let ticket = claim.ticket();
        let live_cut = backend.cut(live, ticket.cut.items);
        if let Some(stale) = ticket.cut.stale(live_cut.as_ref())
            && !mutated(Mutation::StaleInstalled)
        {
            claim.finish(CompactionOutcome::Failed(CompactionFailure::Stale(stale)));
            return Ok(None);
        }
        let state = Arc::clone(&ticket.state);
        match state.instructions() {
            Ok(Some(answer)) if !mutated(Mutation::RenderedInstructionsDropped) => {
                this.instructions.accept(answer);
            }
            Ok(_) => {}
            Err(error)
                if state.trigger == CompactionTrigger::Overflow
                    && !mutated(Mutation::OverflowRenderFails) =>
            {
                let _ = state.render_error.set(error.to_string());
            }
            Err(error) => {
                claim.finish(CompactionOutcome::Failed(CompactionFailure::Install(error)));
                return Ok(None);
            }
        }
        let install = Install {
            installed: InstalledCompaction {
                id: state.id.clone(),
                usage: state.reported_usage(),
            },
            trigger: state.trigger,
            cut: &ticket.cut,
            snapshot: &ticket.snapshot,
            summary: summary
                .take()
                .expect("a ready compaction holds its summary until it installs"),
            turns: this.turns.read(|turns| {
                turns
                    .iter()
                    .filter(|turn| turn.follows(ticket.cut.items))
                    .cloned()
                    .collect()
            }),
        };
        match backend.install(install, live).await {
            Ok(installed) => {
                let fit = (installed.input_tokens, installed.tail);
                claim.finish(CompactionOutcome::Installed(installed));
                Ok(Some(fit))
            }
            Err(error) if CompactionStatus::failure(&error) == CompactionStatus::Unresolved => {
                claim.finish(CompactionOutcome::Failed(CompactionFailure::Unresolved(
                    error.to_string(),
                )));
                Err(error)
            }
            Err(error) => {
                claim.finish(CompactionOutcome::Failed(CompactionFailure::Install(error)));
                Ok(None)
            }
        }
    }

    pub async fn at_boundary(
        backend: &Arc<B>,
        live: &mut B::Live<'_>,
        load: ContextLoad,
        cancelled: impl Future<Output = ()> + MaybeSend,
    ) -> Result<AtBoundary> {
        Self::boundary(backend, live, load, None, cancelled.shared()).await
    }

    async fn boundary(
        backend: &Arc<B>,
        live: &mut B::Live<'_>,
        load: ContextLoad,
        round: Option<&mut Round>,
        cancelled: impl Future<Output = ()> + Clone + MaybeSend,
    ) -> Result<AtBoundary> {
        let this = backend.compactor();
        let unfit = |input: u64| input > load.window && load.trigger.is_some();
        let stopped = || cancelled.clone().now_or_never().is_some();
        if let Some((input, tail)) = Self::install_in_turn(backend, live, cancelled.clone()).await?
        {
            return Self::installed(backend, live, (unfit(input), tail), round, cancelled).await;
        }
        if load.trigger.is_some_and(|trigger| load.input >= trigger)
            && this.idle()
            && (!stopped() || mutated(Mutation::StoppedTurnBegins))
            && !this.attempted(backend, live)
            && round.as_ref().is_none_or(|round| !round.summarized)
            && let Some(captured) = backend.capture(live)
        {
            let begun = Self::begin(backend, CompactionTrigger::Threshold, captured, None);
            if let Err(error) = begun
                && error.execution_policy_disposition().is_some()
            {
                return Err(error);
            }
        }
        let over = load.input > load.window;
        if !over && !mutated(Mutation::TurnWaitsForSummary) {
            return Ok(AtBoundary::Unchanged);
        }
        while !stopped() {
            if let Some((input, tail)) =
                Self::install_in_turn(backend, live, cancelled.clone()).await?
            {
                return Self::installed(backend, live, (unfit(input), tail), round, cancelled)
                    .await;
            }
            let Some((open, settling)) = this.settling() else {
                break;
            };
            let until = async {
                match settling {
                    true => drop(open.receipt.wait().await),
                    false => open.prepared.wait().await,
                }
            };
            open.hold_turn(until, cancelled.clone()).await;
        }
        if !(over && load.trigger.is_some() && this.idle() && !stopped()) {
            return Ok(AtBoundary::Unchanged);
        }
        match round {
            None => Ok(AtBoundary::Overflow),
            Some(round) => Ok(
                match Self::overflow(backend, live, round, cancelled).await? {
                    true => AtBoundary::Installed,
                    false => AtBoundary::Unchanged,
                },
            ),
        }
    }

    async fn installed(
        backend: &Arc<B>,
        live: &mut B::Live<'_>,
        (unfit, tail): (bool, CompactionTail),
        round: Option<&mut Round>,
        cancelled: impl Future<Output = ()> + Clone + MaybeSend,
    ) -> Result<AtBoundary> {
        let Some(round) = round else {
            return Ok(match unfit {
                true => AtBoundary::Overflow,
                false => AtBoundary::Installed,
            });
        };
        if unfit {
            if tail.items == 0 && !mutated(Mutation::EmptyTailSummarizedAgain) {
                round.summarized = true;
            }
            Self::overflow(backend, live, round, cancelled).await?;
        }
        Ok(AtBoundary::Installed)
    }

    async fn overflow(
        backend: &Arc<B>,
        live: &mut B::Live<'_>,
        round: &mut Round,
        cancelled: impl Future<Output = ()> + Clone + MaybeSend,
    ) -> Result<bool> {
        if round.summarized && !mutated(Mutation::OverflowRepeats) {
            return Ok(false);
        }
        let this = backend.compactor();
        let stopped = || cancelled.clone().now_or_never().is_some();
        let ticket = loop {
            if stopped() {
                return Ok(false);
            }
            let Some(captured) = backend.capture_overflow(live) else {
                return Ok(false);
            };
            match Self::begin(backend, CompactionTrigger::Overflow, captured, None) {
                Ok(ticket) => break ticket.0,
                Err(NanocodeError::CompactionRefused(CompactionRefusal::TicketOpen))
                    if !mutated(Mutation::OverflowKeepsOpenTicket) =>
                {
                    this.cancel_open().await;
                }
                Err(error)
                    if error.execution_policy_disposition().is_some()
                        || mutated(Mutation::TransientRefusalEscapes) =>
                {
                    return Err(error);
                }
                Err(_) => return Ok(false),
            }
        };
        round.summarized = true;
        let own = Own(Arc::clone(&ticket));
        loop {
            let preparing = !ticket.prepared.is_fired();
            if Self::install_in_turn(backend, live, cancelled.clone())
                .await?
                .is_some()
            {
                return Ok(true);
            }
            if ticket.receipt.get().is_some() {
                return Ok(false);
            }
            if stopped() || ticket.stopped() {
                drop(own);
                if ticket.stopped() {
                    ticket.receipt.wait().await;
                }
                return Ok(false);
            }
            let until = async {
                match preparing {
                    true => ticket.prepared.wait().await,
                    false => drop(ticket.receipt.wait().await),
                }
            };
            ticket.hold_turn(until, cancelled.clone()).await;
        }
    }

    fn settling(&self) -> Option<(Arc<TicketState>, bool)> {
        self.standing.read(|standing| match &standing.phase {
            Phase::Preparing(ticket) => Some((Arc::clone(&ticket.state), false)),
            Phase::Ready(ticket, _) => Some((Arc::clone(&ticket.state), ticket.state.stopped())),
            Phase::Installing(ticket) => Some((Arc::clone(&ticket.state), true)),
            Phase::Idle | Phase::Foreground => None,
        })
    }

    fn idle(&self) -> bool {
        self.standing
            .read(|standing| standing.closed.is_none() && matches!(standing.phase, Phase::Idle))
    }

    fn attempted(&self, backend: &B, live: &B::Live<'_>) -> bool {
        self.attempted.read(|attempted| {
            attempted.as_ref().is_some_and(|attempted| {
                attempted
                    .stale(backend.cut(live, attempted.items).as_ref())
                    .is_none()
            })
        }) && !mutated(Mutation::ThresholdReattempted)
    }

    pub async fn foreground<T>(
        &self,
        replace: impl Future<Output = Result<T>> + MaybeSend,
    ) -> Result<T> {
        let foreground = self.begin_foreground().await?;
        let replaced = replace.await;
        match &replaced {
            Ok(_) => self.replaced(),
            Err(error) if CompactionStatus::failure(error) == CompactionStatus::Unresolved => {
                self.unresolved(&error.to_string());
            }
            Err(_) => {}
        }
        drop(foreground);
        replaced
    }

    async fn begin_foreground(&self) -> Result<Foreground<'_, B>> {
        loop {
            self.cancel_open().await;
            match self
                .standing
                .modify(|standing| standing.claim(Phase::Foreground))
            {
                Err(NanocodeError::CompactionRefused(CompactionRefusal::TicketOpen)) => {}
                claimed => return claimed.map(|()| Foreground(self)),
            }
        }
    }

    pub async fn cancel_open(&self) -> Option<Arc<CompactionReceipt>> {
        let open = self.open()?;
        open.cancel();
        Some(open.receipt().await)
    }
}

struct Foreground<'a, B: PreparedCompaction>(&'a Compactor<B>);

impl<B: PreparedCompaction> Drop for Foreground<'_, B> {
    fn drop(&mut self) {
        self.0
            .standing
            .update(|standing| standing.phase = Phase::Idle);
    }
}

struct Own(Arc<TicketState>);

impl Drop for Own {
    fn drop(&mut self) {
        if self.0.receipt.get().is_none() && !mutated(Mutation::OverflowOutlivesTurn) {
            self.0.cancel();
        }
    }
}

#[derive(Debug, Default)]
pub struct Round {
    summarized: bool,
}

impl Round {
    #[must_use]
    pub const fn resumed(summarized: bool) -> Self {
        Self { summarized }
    }

    #[must_use]
    pub const fn summarized(&self) -> bool {
        self.summarized
    }

    pub const fn accepted(&mut self) {
        self.summarized = false;
    }

    pub async fn at_boundary<B: PreparedCompaction>(
        &mut self,
        backend: &Arc<B>,
        live: &mut B::Live<'_>,
        load: ContextLoad,
        cancelled: impl Future<Output = ()> + MaybeSend,
    ) -> Result<AtBoundary> {
        Compactor::boundary(backend, live, load, Some(self), cancelled.shared()).await
    }

    pub async fn overflow<B: PreparedCompaction>(
        &mut self,
        backend: &Arc<B>,
        live: &mut B::Live<'_>,
        cancelled: impl Future<Output = ()> + MaybeSend,
    ) -> Result<bool> {
        Compactor::overflow(backend, live, self, cancelled.shared()).await
    }
}

struct Driven<B: PreparedCompaction> {
    backend: Arc<B>,
    ticket: Arc<Ticket<B>>,
}

impl<B: PreparedCompaction> Driven<B> {
    fn settle(&self, outcome: CompactionOutcome) -> bool {
        let compactor = self.backend.compactor();
        let withdrawn = compactor.withdraw(&self.ticket);
        if withdrawn {
            compactor.finish(&self.ticket, outcome);
        }
        withdrawn
    }
}

impl<B: PreparedCompaction> Drop for Driven<B> {
    fn drop(&mut self) {
        if mutated(Mutation::LostTicketOpen) {
            return;
        }
        let lost = NanocodeError::InvalidRequest(
            "the compaction task stopped before the ticket settled".into(),
        );
        self.settle(CompactionOutcome::Failed(
            match self.ticket.state.prepared.is_fired() {
                true => CompactionFailure::Install(lost),
                false => CompactionFailure::Prepare(lost),
            },
        ));
    }
}

struct Claim<'a, B: PreparedCompaction> {
    compactor: &'a Compactor<B>,
    ticket: Option<Arc<Ticket<B>>>,
}

impl<B: PreparedCompaction> Claim<'_, B> {
    fn ticket(&self) -> Arc<Ticket<B>> {
        Arc::clone(
            self.ticket
                .as_ref()
                .expect("a claim holds its ticket until it settles"),
        )
    }

    fn finish(mut self, outcome: CompactionOutcome) {
        if let Some(ticket) = self.ticket.take() {
            self.compactor.finish(&ticket, outcome);
        }
    }
}

impl<B: PreparedCompaction> Drop for Claim<'_, B> {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket.take() {
            self.compactor.finish(
                &ticket,
                CompactionOutcome::Failed(CompactionFailure::Unresolved(
                    "the session stopped while the compaction was installing".to_owned(),
                )),
            );
        }
    }
}

#[doc(hidden)]
pub trait Compactions: Send + Sync + 'static {
    fn begin(&self, focus: Option<String>) -> BackendFuture<Result<Option<CompactionTicket>>>;

    fn compact(&self, focus: Option<String>) -> BackendFuture<Result<Option<CompactionResult>>>;

    fn open(&self) -> Option<CompactionTicket>;

    fn last_installed(&self) -> Option<InstalledCompaction>;

    fn attempt_gate(&self) -> Option<BeforeAttempt>;

    fn set_attempt_gate(&self, gate: Option<BeforeAttempt>);

    fn instructions(&self) -> LiveInstructions;

    fn carry_instructions(&self, from: &LiveInstructions);

    fn set_instructions_source(&self, source: Option<InstructionsSource>);

    fn never_compact(&self);

    fn turn_writing<'a>(&'a self, request_id: &'a str) -> CompactionFuture<'a, ()>;

    fn turn_closed(&self, request_id: &str);
}

async fn begin_host<B: PreparedCompaction>(
    backend: &Arc<B>,
    focus: Option<String>,
) -> Result<Option<CompactionTicket>> {
    let Some(captured) = Arc::clone(backend).capture_last_boundary().await? else {
        return Ok(None);
    };
    Compactor::begin(backend, CompactionTrigger::Host, captured, focus).map(Some)
}

async fn compact_with_result<B: PreparedCompaction>(
    backend: Arc<B>,
    focus: Option<String>,
) -> Result<Option<CompactionResult>> {
    let Some(ticket) = begin_host(&backend, focus).await? else {
        return Ok(None);
    };
    drop(backend);
    let receipt = ticket.receipt().await;
    match &receipt.outcome {
        CompactionOutcome::Installed(installed) => Ok(Some(CompactionResult {
            status: CompactionStatus::Completed,
            host_binding: installed.host_binding.clone(),
            usage: receipt.usage.reported().clone(),
            content: installed.content.clone(),
        })),
        CompactionOutcome::Cancelled => Err(NanocodeError::TurnCancelled),
        CompactionOutcome::Failed(CompactionFailure::Unresolved(detail)) => {
            Err(NanocodeError::UnresolvedCompaction {
                usage: Box::new(receipt.usage.reported().clone()),
                source: Box::new(NanocodeError::InvalidRequest(detail.clone())),
            })
        }
        CompactionOutcome::Failed(failure) => Err(NanocodeError::CompactionFailed {
            detail: failure.to_string(),
            requires_session_stop: false,
            recovery: crate::CompactionRecovery::None,
        }),
    }
}

struct Engine<B>(Arc<B>);

impl<B: PreparedCompaction> Compactions for Engine<B> {
    fn begin(&self, focus: Option<String>) -> BackendFuture<Result<Option<CompactionTicket>>> {
        let backend = Arc::clone(&self.0);
        Box::pin(async move { begin_host(&backend, focus).await })
    }

    fn compact(&self, focus: Option<String>) -> BackendFuture<Result<Option<CompactionResult>>> {
        Box::pin(compact_with_result(Arc::clone(&self.0), focus))
    }

    fn open(&self) -> Option<CompactionTicket> {
        self.0.compactor().open()
    }

    fn last_installed(&self) -> Option<InstalledCompaction> {
        self.0.compactor().last_installed()
    }

    fn attempt_gate(&self) -> Option<BeforeAttempt> {
        Option::clone(&self.0.compactor().gate.get())
    }

    fn set_attempt_gate(&self, gate: Option<BeforeAttempt>) {
        self.0.compactor().gate.set(gate);
    }

    fn instructions(&self) -> LiveInstructions {
        self.0.compactor().instructions.clone()
    }

    fn carry_instructions(&self, from: &LiveInstructions) {
        self.0.compactor().instructions.carry(from);
    }

    fn set_instructions_source(&self, source: Option<InstructionsSource>) {
        self.0.compactor().instructions.set_source(source);
    }

    fn never_compact(&self) {
        if !mutated(Mutation::TransientCompacts) {
            let standing = &self.0.compactor().standing;
            standing.update(|standing| {
                standing.closed.get_or_insert(Closed::Transient);
            });
        }
    }

    fn turn_writing<'a>(&'a self, request_id: &'a str) -> CompactionFuture<'a, ()> {
        Box::pin(self.0.compactor().turn_writing(request_id))
    }

    fn turn_closed(&self, request_id: &str) {
        self.0.compactor().turn_closed(request_id);
    }
}

pub(super) struct WrittenTurns(Weak<dyn LifecycleBackend>);

impl WrittenTurns {
    pub(super) fn new(backend: &Arc<dyn LifecycleBackend>) -> Self {
        Self(Arc::downgrade(backend))
    }

    fn engine(&self) -> Option<Box<dyn Compactions>> {
        self.0.upgrade()?.compactions().ok()
    }
}

impl TurnMarks for WrittenTurns {
    fn writing(&self, request_id: String) -> BackendFuture<()> {
        let engine = self.engine();
        Box::pin(async move {
            if let Some(engine) = engine {
                engine.turn_writing(&request_id).await;
            }
        })
    }

    fn closed(&self, request_id: &str) {
        if let Some(engine) = self.engine() {
            engine.turn_closed(request_id);
        }
    }
}

pub struct CompactionOwner<B: PreparedCompaction>(Arc<B>);

impl<B: PreparedCompaction> CompactionOwner<B> {
    #[must_use]
    pub fn new(backend: &Arc<B>) -> Self {
        Self(Arc::clone(backend))
    }
}

impl<B: PreparedCompaction> Drop for CompactionOwner<B> {
    fn drop(&mut self) {
        if !mutated(Mutation::DroppedSessionCompacts) {
            self.0.compactor().close();
        }
    }
}

#[doc(hidden)]
pub fn prepared<B: PreparedCompaction>(backend: &Arc<B>) -> Box<dyn Compactions> {
    Box::new(Engine(Arc::clone(backend)))
}
