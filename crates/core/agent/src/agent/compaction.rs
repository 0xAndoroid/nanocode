use std::sync::atomic::{AtomicU64, Ordering};

use nanocode_platform::{Instant, MaybeSend};
use nanocode_sync::{Atom, SetOnce, Signal, Slot};
use nanocode_types::events::{
    AgentEventKind, AgentEventPublisher, AttemptGate, BeforeAttempt, EventPayload,
};
use serde::{Deserialize, Serialize};

use super::backend::{
    BackendFuture, CompactionContent, CompactionResult, CompactionStatus, LifecycleBackend,
    StagedToolDescription,
    sim::{Mutation, mutated},
};
use super::*;

#[cfg(not(target_family = "wasm"))]
pub type CompactionFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
#[cfg(target_family = "wasm")]
pub type CompactionFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

pub type RenderInstructions = Box<dyn FnOnce() -> BackendFuture<Result<String>> + Send>;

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
}

pub struct CompactionReceipt {
    pub id: CompactionId,
    pub trigger: CompactionTrigger,
    pub outcome: CompactionOutcome,
    pub usage: SummaryUsage,
    pub waited_ms: u64,
    pub duration_ms: u64,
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
    error: Option<String>,
}

fn publish<T: Serialize>(events: &AgentEventPublisher, kind: AgentEventKind, payload: &T) {
    if let Ok(payload) = EventPayload::encode(payload) {
        let _ = events.publish_next(kind, payload);
    }
}

fn millis(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

struct TicketState {
    id: CompactionId,
    trigger: CompactionTrigger,
    started: Instant,
    cancel: Signal,
    gate: Option<Arc<AttemptGate>>,
    render: Slot<RenderInstructions>,
    prepared: Signal,
    waiting: Slot<Instant>,
    waited_ms: AtomicU64,
    usage: SetOnce<SummaryUsage>,
    receipt: SetOnce<Arc<CompactionReceipt>>,
}

impl TicketState {
    fn new(
        id: CompactionId,
        trigger: CompactionTrigger,
        gate: Option<Arc<AttemptGate>>,
        render: Option<RenderInstructions>,
    ) -> Self {
        Self {
            id,
            trigger,
            started: nanocode_platform::now(),
            cancel: Signal::new(),
            gate,
            render: Slot::new(render),
            prepared: Signal::new(),
            waiting: Slot::default(),
            waited_ms: AtomicU64::new(0),
            usage: SetOnce::new(),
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

    async fn wait_prepared(&self, cancelled: impl Future<Output = ()>) {
        self.waiting.put(nanocode_platform::now());
        let _waiting = Waiting(self);
        nanocode_sync::select! {
            () = self.prepared.wait() => {}
            () = cancelled => {}
        }
    }

    fn reported_usage(&self) -> SummaryUsage {
        self.usage
            .get()
            .cloned()
            .unwrap_or_else(SummaryUsage::unreported)
    }

    fn settle(&self, outcome: CompactionOutcome) -> Arc<CompactionReceipt> {
        self.leave_preparing();
        let receipt = Arc::new(CompactionReceipt {
            id: self.id.clone(),
            trigger: self.trigger,
            outcome,
            usage: self.reported_usage(),
            waited_ms: self.waited_ms.load(Ordering::Acquire),
            duration_ms: millis(nanocode_platform::elapsed(self.started)),
        });
        assert!(
            self.receipt.set(Arc::clone(&receipt)).is_ok(),
            "a compaction ticket settles once"
        );
        receipt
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
    pub start: usize,
    pub end: Option<usize>,
}

pub struct Install<'a, B: PreparedCompaction> {
    pub installed: InstalledCompaction,
    pub trigger: CompactionTrigger,
    pub cut: &'a CompactionCut<B::Revision>,
    pub snapshot: &'a B::Snapshot,
    pub summary: B::Summary,
    pub instructions: Option<String>,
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

    fn install_when_idle(self: Arc<Self>) -> BackendFuture<()>;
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
    phase: Atom<Phase<B>>,
    attempted: Atom<Option<CompactionCut<B::Revision>>>,
    turns: Atom<Vec<TurnMark>>,
    last: Atom<Option<InstalledCompaction>>,
}

impl<B: PreparedCompaction> Compactor<B> {
    #[must_use]
    pub fn new(session_id: impl Into<String>, events: AgentEventPublisher) -> Self {
        Self {
            session_id: session_id.into(),
            events,
            gate: Atom::new(None),
            phase: Atom::new(Phase::Idle),
            attempted: Atom::new(None),
            turns: Atom::new(Vec::new()),
            last: Atom::new(None),
        }
    }

    pub fn restored(&self, last: Option<InstalledCompaction>) {
        self.last.set(last);
    }

    pub fn turn_started(&self, request_id: &str, start: usize) {
        self.turns.update(|turns| {
            turns.push(TurnMark {
                request_id: request_id.to_owned(),
                start,
                end: None,
            });
        });
    }

    pub fn turn_ended(&self, request_id: &str, end: usize) {
        self.turns.update(|turns| {
            if let Some(turn) = turns
                .iter_mut()
                .rev()
                .find(|turn| turn.request_id == request_id)
            {
                turn.end = Some(end);
            }
        });
    }

    pub fn is_ready(&self) -> bool {
        self.phase
            .read(|phase| matches!(phase, Phase::Ready(ticket, _) if !ticket.state.stopped()))
    }

    fn open(&self) -> Option<CompactionTicket> {
        self.phase.read(|phase| {
            phase
                .ticket()
                .map(|ticket| CompactionTicket(Arc::clone(&ticket.state)))
        })
    }

    fn begin(
        backend: &Arc<B>,
        trigger: CompactionTrigger,
        captured: Captured<B>,
        focus: Option<String>,
        render: Option<RenderInstructions>,
    ) -> Result<CompactionTicket> {
        let this = backend.compactor();
        let id = CompactionId::new();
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
        this.phase.modify(|phase| match phase {
            Phase::Idle => {
                *phase = Phase::Preparing(Arc::clone(&ticket));
                Ok(())
            }
            Phase::Foreground => Err(NanocodeError::InvalidRequest(
                "a foreground compaction is running".into(),
            )),
            open => Err(NanocodeError::InvalidRequest(format!(
                "compaction {} is already open",
                open.ticket().map_or("", |ticket| ticket.state.id.as_str())
            ))),
        })?;
        this.turns
            .update(|turns| turns.retain(|turn| turn.start >= ticket.cut.items));
        publish(&this.events, AgentEventKind::CompactionStarted, &started);
        let run = CompactionRun {
            focus,
            ticket: Arc::clone(&state),
            events: events.with_turn_id(Arc::clone(&state.id.0)),
            _stream: stream,
        };
        nanocode_platform::spawn(Self::drive(Arc::clone(backend), ticket, run));
        Ok(CompactionTicket(state))
    }

    async fn drive(backend: Arc<B>, ticket: Arc<Ticket<B>>, run: CompactionRun) {
        let Preparation { usage, summary } =
            Arc::clone(&backend).prepare(Arc::clone(&ticket), run).await;
        let state = &ticket.state;
        let this = backend.compactor();
        if !mutated(Mutation::TicketUsageDropped) {
            assert!(
                state.usage.set(usage).is_ok(),
                "a ticket's usage is recorded once"
            );
        }
        let summary = match summary {
            _ if state.stopped() => return this.finish(&ticket, CompactionOutcome::Cancelled),
            Err(error) => {
                let failure = CompactionFailure::Prepare(error);
                return this.finish(&ticket, CompactionOutcome::Failed(failure));
            }
            Ok(summary) => Arc::new(Slot::new(Some(summary))),
        };
        this.phase
            .update(|phase| *phase = Phase::Ready(Arc::clone(&ticket), Arc::clone(&summary)));
        state.leave_preparing();
        let mut idle = std::pin::pin!(Arc::clone(&backend).install_when_idle());
        let installed = nanocode_sync::select! {
            () = &mut idle => true,
            () = state.cancel.wait() => false,
        };
        if this.withdraw(&ticket) {
            this.finish(&ticket, CompactionOutcome::Cancelled);
        } else if !installed {
            idle.await;
        }
    }

    fn withdraw(&self, ticket: &Arc<Ticket<B>>) -> bool {
        self.phase.update(|phase| match phase {
            Phase::Ready(ready, _) if Arc::ptr_eq(ready, ticket) => {
                *phase = Phase::Installing(Arc::clone(ticket));
                true
            }
            _ => false,
        })
    }

    fn replaced(&self) {
        self.turns.set(Vec::new());
        if !mutated(Mutation::AttemptOutlivesInstall) {
            self.attempted.set(None);
        }
    }

    fn finish(&self, ticket: &Arc<Ticket<B>>, outcome: CompactionOutcome) {
        let state = &ticket.state;
        if let CompactionOutcome::Installed(_) = &outcome {
            self.last.set(Some(InstalledCompaction {
                id: state.id.clone(),
                usage: state.reported_usage(),
            }));
            self.replaced();
        }
        self.phase.update(|phase| {
            assert!(
                phase.ticket().is_some_and(|open| Arc::ptr_eq(open, ticket)),
                "a compaction ticket settles while it is open"
            );
            *phase = Phase::Idle;
        });
        let receipt = state.settle(outcome);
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
                error: match &receipt.outcome {
                    CompactionOutcome::Failed(failure) => Some(failure.to_string()),
                    CompactionOutcome::Installed(_) | CompactionOutcome::Cancelled => None,
                },
            },
        );
    }

    pub async fn install_ready(backend: &B, live: &mut B::Live<'_>) -> Result<Option<u64>> {
        let this = backend.compactor();
        let claimed = this.phase.update(|phase| match phase {
            Phase::Ready(ticket, summary) if !ticket.state.stopped() => {
                let claimed = (Arc::clone(ticket), Arc::clone(summary));
                *phase = Phase::Installing(Arc::clone(&claimed.0));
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
        let instructions = match state.render.take() {
            Some(render) => match render().await {
                Ok(instructions) => Some(instructions),
                Err(error) => {
                    claim.finish(CompactionOutcome::Failed(CompactionFailure::Install(error)));
                    return Ok(None);
                }
            },
            None => None,
        };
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
            instructions,
            turns: this.turns.read(|turns| {
                turns
                    .iter()
                    .filter(|turn| turn.start >= ticket.cut.items)
                    .cloned()
                    .collect()
            }),
        };
        match backend.install(install, live).await {
            Ok(installed) => {
                let input = installed.input_tokens;
                claim.finish(CompactionOutcome::Installed(installed));
                Ok(Some(input))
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
        let this = backend.compactor();
        let installed = |input: u64| match input > load.window && load.trigger.is_some() {
            true => AtBoundary::Overflow,
            false => AtBoundary::Installed,
        };
        if let Some(input) = Self::install_ready(backend, live).await? {
            return Ok(installed(input));
        }
        if load.trigger.is_some_and(|trigger| load.input >= trigger)
            && this.phase.read(|phase| matches!(phase, Phase::Idle))
            && !this.attempted(backend, live)
            && let Some(captured) = backend.capture(live)
        {
            let cut = captured.cut.clone();
            let begun = Self::begin(backend, CompactionTrigger::Threshold, captured, None, None);
            if begun.is_ok() {
                this.attempted.set(Some(cut));
            }
        }
        if load.input <= load.window && !mutated(Mutation::TurnWaitsForSummary) {
            return Ok(AtBoundary::Unchanged);
        }
        let running = this.phase.read(|phase| match phase {
            Phase::Preparing(ticket) => Some(Arc::clone(&ticket.state)),
            _ => None,
        });
        if let Some(running) = running {
            running.wait_prepared(cancelled).await;
            if let Some(input) = Self::install_ready(backend, live).await? {
                return Ok(installed(input));
            }
        }
        let idle = this.phase.read(|phase| matches!(phase, Phase::Idle));
        Ok(
            match idle && load.trigger.is_some() && load.input > load.window {
                true => AtBoundary::Overflow,
                false => AtBoundary::Unchanged,
            },
        )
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
        let foreground = self.begin_foreground().await;
        let replaced = replace.await;
        if replaced.is_ok() {
            self.replaced();
        }
        drop(foreground);
        replaced
    }

    async fn begin_foreground(&self) -> Foreground<'_, B> {
        loop {
            let open = self.phase.update(|phase| {
                let open = phase
                    .ticket()
                    .map(|ticket| CompactionTicket(Arc::clone(&ticket.state)));
                if open.is_none() {
                    *phase = Phase::Foreground;
                }
                open
            });
            let Some(open) = open else {
                return Foreground(self);
            };
            open.cancel();
            open.receipt().await;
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
        self.0.phase.set(Phase::Idle);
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
    fn begin(
        &self,
        focus: Option<String>,
        render: Option<RenderInstructions>,
    ) -> BackendFuture<Result<Option<CompactionTicket>>>;

    fn open(&self) -> Option<CompactionTicket>;

    fn last_installed(&self) -> Option<InstalledCompaction>;

    fn attempt_gate(&self) -> Option<BeforeAttempt>;

    fn set_attempt_gate(&self, gate: Option<BeforeAttempt>);
}

async fn begin_host<B: PreparedCompaction>(
    backend: &Arc<B>,
    focus: Option<String>,
    render: Option<RenderInstructions>,
) -> Result<Option<CompactionTicket>> {
    let Some(captured) = Arc::clone(backend).capture_last_boundary().await? else {
        return Ok(None);
    };
    Compactor::begin(backend, CompactionTrigger::Host, captured, focus, render).map(Some)
}

pub async fn compact_with_result<B: PreparedCompaction>(
    backend: Arc<B>,
    focus: Option<String>,
) -> Result<Option<CompactionResult>> {
    let Some(ticket) = begin_host(&backend, focus, None).await? else {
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
    fn begin(
        &self,
        focus: Option<String>,
        render: Option<RenderInstructions>,
    ) -> BackendFuture<Result<Option<CompactionTicket>>> {
        let backend = Arc::clone(&self.0);
        Box::pin(async move { begin_host(&backend, focus, render).await })
    }

    fn open(&self) -> Option<CompactionTicket> {
        self.0.compactor().open()
    }

    fn last_installed(&self) -> Option<InstalledCompaction> {
        Option::clone(&self.0.compactor().last.get())
    }

    fn attempt_gate(&self) -> Option<BeforeAttempt> {
        Option::clone(&self.0.compactor().gate.get())
    }

    fn set_attempt_gate(&self, gate: Option<BeforeAttempt>) {
        self.0.compactor().gate.set(gate);
    }
}

#[doc(hidden)]
pub enum CompactionPath {
    Prepared(Box<dyn Compactions>),
    Blocking,
}

impl CompactionPath {
    pub fn prepared<B: PreparedCompaction>(backend: &Arc<B>) -> Self {
        Self::Prepared(Box::new(Engine(Arc::clone(backend))))
    }
}

pub(super) fn begin_blocking(
    backend: Arc<dyn LifecycleBackend>,
    focus: Option<String>,
    render: Option<RenderInstructions>,
) -> Result<CompactionTicket> {
    if render.is_some() {
        return Err(NanocodeError::UnsupportedCapability {
            capability: "compaction_instructions",
        });
    }
    let state = Arc::new(TicketState::new(
        CompactionId::new(),
        CompactionTrigger::Host,
        None,
        None,
    ));
    let ticket = CompactionTicket(Arc::clone(&state));
    nanocode_platform::spawn(async move {
        let outcome = nanocode_sync::select! {
            () = state.cancel.wait() => None,
            result = backend.compact_with_result(focus.as_deref()) => Some(result),
        };
        let (usage, outcome) = match outcome {
            None => (SummaryUsage::unreported(), CompactionOutcome::Cancelled),
            Some(Ok(result)) => match result {
                Some(result) => (
                    SummaryUsage::Exact(result.usage),
                    CompactionOutcome::Installed(CompactionInstalled {
                        tail: CompactionTail {
                            items: 0,
                            tokens: 0,
                        },
                        input_tokens: 0,
                        content: result.content,
                        host_binding: result.host_binding,
                    }),
                ),
                None => (
                    SummaryUsage::Exact(TurnUsage::default()),
                    CompactionOutcome::Failed(CompactionFailure::Prepare(
                        NanocodeError::InvalidRequest(
                            "the session holds nothing to compact".into(),
                        ),
                    )),
                ),
            },
            Some(Err(NanocodeError::UnresolvedCompaction { usage, source })) => (
                SummaryUsage::Exact(*usage),
                CompactionOutcome::Failed(CompactionFailure::Unresolved(source.to_string())),
            ),
            Some(Err(error)) => (
                SummaryUsage::unreported(),
                CompactionOutcome::Failed(CompactionFailure::Install(error)),
            ),
        };
        let _ = state.usage.set(usage);
        state.settle(outcome);
    });
    Ok(ticket)
}
