use super::backend::{
    BackendPrompt, BackendPromptRoute, BackendTurn, BackendTurnKey, LifecycleBackend,
};
use super::compaction::{CompactionTicket, InstalledCompaction, InstructionsSource};
use super::*;
use nanocode_sync::{Atom, Swap, SwapOption};
use nanocode_types::events::{AttemptGate, BeforeAttempt};
use std::sync::atomic::AtomicBool;

mod resume;

#[cfg(not(target_family = "wasm"))]
type HandleFuture<'a, T> = nanocode_sync::future::BoxFuture<'a, T>;

#[cfg(target_family = "wasm")]
type HandleFuture<'a, T> = nanocode_sync::future::LocalBoxFuture<'a, T>;

pub struct Agent {
    pub(super) hands: Arc<super::owned::Hands>,
    pub(super) backend: Arc<dyn LifecycleBackend>,
    pub(super) owned: Option<Arc<super::owned::Shared>>,
    pub(super) events: nanocode_types::events::AgentEventPublisher,
    pub(super) next_turn: Arc<AtomicU64>,
    pub(super) agent_id: Arc<str>,
    pub(super) session: Arc<SessionInfo>,

    pub(super) driver_turn_ids: bool,

    pub(super) seed: Arc<Swap<SeedState>>,

    pub(super) interrupted: Arc<Interrupted>,

    pub(super) requests: Arc<Requests>,

    pub(super) ownership: Option<OwnershipProbe>,

    pub(super) turns: Option<Turns>,
}

pub(super) type OwnershipProbe = Arc<dyn super::backend::SessionDurability>;

struct Probe<P>(P);

impl<P> super::backend::SessionDurability for Probe<P>
where
    P: Fn() -> super::backend::BackendFuture<Result<bool>> + Send + Sync,
{
    fn owns_session(&self) -> super::backend::BackendFuture<Result<bool>> {
        (self.0)()
    }

    fn title(&self) -> super::backend::BackendFuture<Result<Option<String>>> {
        Box::pin(async {
            Err(NanocodeError::UnsupportedCapability {
                capability: "session_title",
            })
        })
    }

    fn set_title(
        &self,
        _title: SessionTitle,
    ) -> super::backend::BackendFuture<Result<Option<String>>> {
        Box::pin(async {
            Err(NanocodeError::UnsupportedCapability {
                capability: "session_title",
            })
        })
    }
}

#[derive(Default)]
pub(super) struct Interrupted {
    turns: SwapOption<Resumption>,
    host_resumes: AtomicBool,
}

impl Interrupted {
    pub(super) fn replace(&self, turns: Vec<InterruptedTurn>) {
        let turns = self.resumable(turns);
        self.turns
            .store((!turns.is_empty()).then(|| Resumption::new(turns)));
    }

    pub(super) fn take_turns(&self) -> Vec<InterruptedTurn> {
        self.turns
            .swap(None)
            .map(|resumption| resumption.turns.clone())
            .unwrap_or_default()
    }

    pub(super) fn resumable(&self, turns: Vec<InterruptedTurn>) -> Vec<InterruptedTurn> {
        if self.host_resumes.load(Ordering::Acquire) {
            Vec::new()
        } else {
            turns
        }
    }

    fn leave_to_host(&self) {
        self.host_resumes.store(true, Ordering::Release);
        self.turns.store(None);
    }
}

#[derive(Default)]
pub(super) struct Requests {
    active: Swap<std::collections::HashMap<String, Arc<Admitted>>>,
    cancelled: Swap<std::collections::HashSet<String>>,
}

impl Requests {
    pub(super) fn mark_cancelled(&self, id: &str) {
        self.cancelled.rcu(|cancelled| {
            let mut cancelled = std::collections::HashSet::clone(cancelled);
            cancelled.insert(id.to_owned());
            cancelled
        });
    }

    pub(super) fn is_cancelled(&self, id: &str) -> bool {
        !super::backend::sim::mutated(super::backend::sim::Mutation::CancelMarkUnread)
            && self.cancelled.load().contains(id)
    }

    pub(super) fn clear_cancelled(&self, id: &str) {
        if !self.cancelled.load().contains(id) {
            return;
        }
        self.cancelled.rcu(|cancelled| {
            let mut cancelled = std::collections::HashSet::clone(cancelled);
            cancelled.remove(id);
            cancelled
        });
    }
}

pub(super) use nanocode_sync::Signal;

#[derive(Clone, Copy, Eq, PartialEq)]
#[repr(u8)]
enum Settlement {
    Interrupted = 0,
    Terminal = 1,
    Retry = 2,
}

struct Admitted {
    key: BackendTurnKey,
    settled: Signal,
    settlement: std::sync::atomic::AtomicU8,
}

struct RequestClaim {
    requests: Arc<Requests>,
    id: String,
    admitted: Arc<Admitted>,
}

impl Drop for RequestClaim {
    fn drop(&mut self) {
        self.requests.active.rcu(|requests| {
            let mut requests = std::collections::HashMap::clone(requests);
            if requests
                .get(&self.id)
                .is_some_and(|current| Arc::ptr_eq(current, &self.admitted))
            {
                requests.remove(&self.id);
            }
            requests
        });
        if self.admitted.settlement.load(Ordering::Acquire) == Settlement::Terminal as u8 {
            self.requests.clear_cancelled(&self.id);
        }
        self.admitted.settled.fire();
    }
}

type InterruptedTurn = (String, serde_json::Value);

struct Resumption {
    turns: Vec<InterruptedTurn>,
    claimed: AtomicBool,
    done: Arc<Signal>,
}

impl Resumption {
    fn new(turns: Vec<InterruptedTurn>) -> Arc<Self> {
        Arc::new(Self {
            turns,
            claimed: AtomicBool::new(false),
            done: Arc::new(Signal::new()),
        })
    }
}

type Admission<'a> = (
    Option<RequestClaim>,
    BackendTurnKey,
    bool,
    Option<ResumptionClaim<'a>>,
);

struct ResumptionClaim<'a> {
    interrupted: &'a Interrupted,
    resumption: Arc<Resumption>,
    resumed: usize,
    remaining: Option<Vec<InterruptedTurn>>,
}

impl Drop for ResumptionClaim<'_> {
    fn drop(&mut self) {
        let remaining = self
            .remaining
            .take()
            .unwrap_or_else(|| self.resumption.turns[self.resumed..].to_vec());
        let next = (!remaining.is_empty()).then(|| Resumption::new(remaining));
        self.interrupted.turns.rcu(|current| match current {
            Some(current) if Arc::ptr_eq(current, &self.resumption) => next.clone(),
            other => other.clone(),
        });
        self.resumption.done.fire();
    }
}

fn tracked<T: Send + 'static>(
    claim: Option<RequestClaim>,
    cancel: Option<TurnControl>,
    result: super::backend::BackendFuture<Result<T>>,
) -> super::backend::BackendFuture<Result<T>> {
    let Some(claim) = claim else {
        return result;
    };
    let (sender, receiver) = nanocode_sync::oneshot::channel();
    let forward = async move {
        let outcome = match cancel {
            Some(control) => {
                let (outcome, ()) = nanocode_sync::future::join(result, async move {
                    let _ = control.cancel().await;
                })
                .await;
                outcome
            }
            None => result.await,
        };
        let settlement = match &outcome {
            Ok(_) => Settlement::Terminal,
            Err(error)
                if error.execution_policy_disposition()
                    == Some(crate::ExecutionPolicyDisposition::Retry) =>
            {
                Settlement::Retry
            }
            Err(error) if failure(error).is_some() => Settlement::Terminal,
            Err(_) => Settlement::Interrupted,
        };
        claim
            .admitted
            .settlement
            .store(settlement as u8, Ordering::Release);
        drop(claim);
        drop(sender.send(outcome));
    };
    #[cfg(not(target_family = "wasm"))]
    match nanocode_platform::Handle::try_current() {
        Ok(runtime) => runtime.spawn(forward),
        Err(_) => {
            return Box::pin(async move {
                forward.await;
                receiver.await.unwrap_or(Err(NanocodeError::TurnStopped))
            });
        }
    }
    #[cfg(target_family = "wasm")]
    nanocode_platform::spawn_local(forward);
    Box::pin(async move { receiver.await.unwrap_or(Err(NanocodeError::TurnStopped)) })
}

#[derive(Clone, Default)]
pub(super) struct SeedState {
    transcript: Option<Arc<Vec<nanocode_types::PromptMessage>>>,
    in_flight: bool,
}

struct SeedClaim {
    seed: Arc<Swap<SeedState>>,
    completed: bool,
}

impl Drop for SeedClaim {
    fn drop(&mut self) {
        let completed = self.completed;
        self.seed.rcu(|state| SeedState {
            transcript: if completed {
                None
            } else {
                state.transcript.clone()
            },
            in_flight: false,
        });
    }
}

#[derive(Clone)]
pub(super) struct Turns {
    pub(super) log: Arc<dyn super::backend::DurableTurns>,
    open: Arc<Atom<Option<Arc<Signal>>>>,
}

impl Turns {
    pub(super) fn new(log: Arc<dyn super::backend::DurableTurns>) -> Self {
        Self {
            log,
            open: Arc::default(),
        }
    }

    fn pinned(&self, log: Arc<dyn super::backend::DurableTurns>) -> Self {
        Self {
            log,
            open: Arc::clone(&self.open),
        }
    }
}

struct LoggedTurn {
    turns: Turns,
    id: String,
    routed: bool,
    ended: Arc<Signal>,
    gate: Option<Arc<AttemptGate>>,
    backend_close: std::sync::OnceLock<BackendClose>,
}

#[derive(Clone, Copy)]
enum BackendClose {
    Terminal,
    Interrupted,
    Failed,
}

pub struct TurnClose(Arc<LoggedTurn>);

impl TurnClose {
    fn new(turn: &Arc<LoggedTurn>) -> Self {
        Self(Arc::clone(turn))
    }

    pub async fn finish(self, outcome: &mut Result<TurnResult>) -> Result<()> {
        let closed = self.0.settle(outcome).await;
        let state = match &closed {
            Ok(true) => BackendClose::Terminal,
            Ok(false) => BackendClose::Interrupted,
            Err(_) => BackendClose::Failed,
        };
        assert!(self.0.backend_close.set(state).is_ok());
        closed.map(drop)
    }
}

impl LoggedTurn {
    fn begun(self: &Arc<Self>) -> super::backend::TurnBegun {
        let turn = Arc::clone(self);
        Arc::new(move || {
            let turn = Arc::clone(&turn);
            Box::pin(async move { turn.open().await })
        })
    }

    fn running(&self) -> Option<Arc<Signal>> {
        self.turns.open.update(|open| match open {
            Some(running)
                if !Arc::ptr_eq(running, &self.ended)
                    && !running.is_fired()
                    && !super::backend::sim::mutated(
                        super::backend::sim::Mutation::OpenedBeforeEnded,
                    ) =>
            {
                Some(Arc::clone(running))
            }
            _ => {
                *open = Some(Arc::clone(&self.ended));
                None
            }
        })
    }

    async fn open(&self) -> Result<()> {
        while let Some(running) = self.running() {
            running.wait().await;
        }
        let id = self.id.clone();
        match self.routed {
            true => self.turns.log.routed(id, true).await,
            false => self.turns.log.start(id).await,
        }
    }

    async fn settle(&self, outcome: &mut Result<TurnResult>) -> Result<bool> {
        if let Some(state) = self.backend_close.get() {
            return Ok(matches!(state, BackendClose::Terminal));
        }
        if let (Some(gate), Ok(result)) = (&self.gate, &mut *outcome)
            && let Err(error) = check_attempt(gate, result)
        {
            *outcome = Err(error);
        }
        let ending = turn_ending(outcome);
        let terminal = ending.is_some();
        self.end(ending).await?;
        Ok(terminal)
    }

    async fn end(&self, ending: Option<super::backend::TurnEnding>) -> Result<()> {
        super::backend::sim::ending();
        let ended = match ending {
            Some(ending) => self.turns.log.end(self.id.clone(), ending).await,
            None => Ok(()),
        };
        self.ended.fire();
        ended
    }

    async fn steered(&self) -> Result<()> {
        self.turns.log.routed(self.id.clone(), false).await
    }
}

impl Drop for LoggedTurn {
    fn drop(&mut self) {
        self.ended.fire();
    }
}

enum Begun {
    Run(Arc<LoggedTurn>),
    AlreadyFinished {
        stored: Option<TurnResult>,
        steered: bool,
    },
}

async fn begun(
    turns: &Turns,
    id: &str,
    prompt: &Prompt,
    routed: bool,
    gate: Option<Arc<AttemptGate>>,
) -> Result<Begun> {
    let admission = turns.log.queue(id.to_owned(), prompt.clone()).await?;
    Ok(match admission {
        super::backend::TurnAdmission::Run => Begun::Run(Arc::new(LoggedTurn {
            turns: turns.clone(),
            id: id.to_owned(),
            routed,
            ended: Arc::default(),
            gate,
            backend_close: std::sync::OnceLock::new(),
        })),
        super::backend::TurnAdmission::Finished { report } => Begun::AlreadyFinished {
            stored: stored_result(id, &report)?,
            steered: report.get("steered") == Some(&serde_json::Value::Bool(true)),
        },
    })
}

fn stored_result(
    id: &str,
    report: &serde_json::Map<String, serde_json::Value>,
) -> Result<Option<TurnResult>> {
    if report.get("status").and_then(serde_json::Value::as_str) != Some("completed") {
        return Ok(None);
    }
    let Some(final_message) = report.get("final_message") else {
        return Ok(None);
    };
    let final_message = final_message.as_str().ok_or_else(|| {
        NanocodeError::InvalidCheckpoint(format!(
            "request ID `{id}` stored a final message that is not text"
        ))
    })?;
    let usage = report
        .get("usage")
        .map(|usage| serde_json::from_value(usage.clone()))
        .transpose()
        .map_err(|error| {
            NanocodeError::InvalidCheckpoint(format!(
                "request ID `{id}` stored usage that does not decode: {error}"
            ))
        })?;
    Ok(Some(TurnResult {
        request_id: Some(id.to_owned()),
        turn_id: None,
        final_message: final_message.to_owned(),
        usage,
        boundary: None,
    }))
}

fn finished(id: &str) -> NanocodeError {
    NanocodeError::InvalidRequest(format!("request ID `{id}` already finished"))
}

async fn refused(
    durable: Option<&LoggedTurn>,
    requests: &Requests,
    error: NanocodeError,
) -> NanocodeError {
    let (Some(turn), Some(ending)) = (durable, failure(&error)) else {
        return error;
    };
    match turn.end(Some(ending)).await {
        Ok(()) => {
            requests.clear_cancelled(&turn.id);
            error
        }
        Err(ended) => ended,
    }
}

fn failure(error: &NanocodeError) -> Option<super::backend::TurnEnding> {
    match error {
        NanocodeError::TurnCancelled => Some(super::backend::TurnEnding::Cancelled),
        error if error.leaves_turn_open() => None,
        error => Some(super::backend::TurnEnding::Failed(error.to_string())),
    }
}

async fn ended(
    turn: Arc<LoggedTurn>,
    result: super::backend::BackendFuture<Result<TurnResult>>,
) -> Result<TurnResult> {
    let mut result = result.await;
    turn.settle(&mut result).await?;
    result
}

fn check_attempt(gate: &AttemptGate, result: &mut TurnResult) -> Result<()> {
    if !gate.acknowledged() {
        return Err(NanocodeError::InvalidAttemptState {
            detail: "turn has no live attempt acknowledgement",
        });
    }
    if let Some(attempt) = gate.finished() {
        let boundary = result
            .boundary
            .as_mut()
            .ok_or(NanocodeError::InvalidAttemptState {
                detail: "host finish has no resumable boundary",
            })?;
        boundary.finished_before = Some(attempt);
    }
    Ok(())
}

fn gated_result(
    gate: Arc<AttemptGate>,
    result: super::backend::BackendFuture<Result<TurnResult>>,
) -> super::backend::BackendFuture<Result<TurnResult>> {
    Box::pin(async move {
        let mut result = result.await?;
        check_attempt(&gate, &mut result)?;
        Ok(result)
    })
}

fn turn_ending(result: &Result<TurnResult>) -> Option<super::backend::TurnEnding> {
    match result {
        Ok(turn) => Some(super::backend::TurnEnding::Completed {
            final_message: turn.final_message.clone(),
            usage: turn.usage.clone(),
        }),
        Err(error) => failure(error),
    }
}

impl Clone for Agent {
    fn clone(&self) -> Self {
        Self {
            hands: Arc::clone(&self.hands),
            backend: Arc::clone(&self.backend),
            owned: self.owned.clone(),
            events: self.events.clone(),
            next_turn: Arc::clone(&self.next_turn),
            agent_id: Arc::clone(&self.agent_id),
            session: Arc::clone(&self.session),
            driver_turn_ids: self.driver_turn_ids,
            seed: Arc::clone(&self.seed),
            interrupted: Arc::clone(&self.interrupted),
            requests: Arc::clone(&self.requests),
            ownership: self.ownership.clone(),
            turns: self.turns.clone(),
        }
    }
}

#[derive(Clone)]
pub struct WeakAgent {
    closed: super::owned::Closed,
    hands: std::sync::Weak<super::owned::Hands>,
    backend: std::sync::Weak<dyn LifecycleBackend>,
    owned: Option<std::sync::Weak<super::owned::Shared>>,
    events: nanocode_types::events::WeakAgentEventPublisher,
    next_turn: Arc<AtomicU64>,
    agent_id: Arc<str>,
    session: Arc<SessionInfo>,
    driver_turn_ids: bool,
    seed: Arc<Swap<SeedState>>,
    interrupted: Arc<Interrupted>,
    requests: Arc<Requests>,
    ownership: Option<std::sync::Weak<dyn super::backend::SessionDurability>>,
    turns: Option<WeakTurns>,
}

#[derive(Clone)]
struct WeakTurns {
    log: std::sync::Weak<dyn super::backend::DurableTurns>,
    open: Arc<Atom<Option<Arc<Signal>>>>,
}

impl WeakTurns {
    fn upgrade(&self) -> Option<Turns> {
        Some(Turns {
            log: self.log.upgrade()?,
            open: Arc::clone(&self.open),
        })
    }
}

impl WeakAgent {
    #[must_use]
    pub fn is_live(&self) -> bool {
        self.backend.strong_count() > 0
    }

    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session.session_id
    }

    #[must_use]
    pub fn upgrade(&self) -> Option<Agent> {
        let backend = self.backend.upgrade()?;
        let turns = match &self.turns {
            Some(turns) => Some(turns.upgrade()?),
            None => None,
        };
        let ownership = match &self.ownership {
            Some(ownership) => Some(ownership.upgrade()?),
            None => None,
        };
        let events = self.events.upgrade().unwrap_or_else(|| {
            nanocode_types::events::AgentEventPublisher::channel(self.events.request_id()).0
        });
        Some(Agent {
            hands: self.hands.upgrade()?,
            backend,
            owned: self.owned.as_ref().and_then(std::sync::Weak::upgrade),
            events,
            next_turn: Arc::clone(&self.next_turn),
            agent_id: Arc::clone(&self.agent_id),
            session: Arc::clone(&self.session),
            driver_turn_ids: self.driver_turn_ids,
            seed: Arc::clone(&self.seed),
            interrupted: Arc::clone(&self.interrupted),
            requests: Arc::clone(&self.requests),
            ownership,
            turns,
        })
    }

    pub async fn append_developer_message(
        &self,
        text: impl Into<String>,
    ) -> Option<Result<AgentSessionContext>> {
        let backend = self.backend.upgrade()?;
        let text = text.into();
        if text.trim().is_empty() {
            return Some(Err(NanocodeError::InvalidRequest(
                "developer message must not be empty".to_owned(),
            )));
        }
        Some(backend.append_developer_message(text).await)
    }

    pub async fn append_developer_notice(
        &self,
        text: impl Into<String>,
        prefix: Option<String>,
    ) -> Option<Result<bool>> {
        let backend = self.backend.upgrade()?;
        let text = text.into();
        if text.trim().is_empty() {
            return Some(Err(NanocodeError::InvalidRequest(
                "developer message must not be empty".to_owned(),
            )));
        }
        Some(backend.append_developer_notice(text, prefix).await)
    }

    pub async fn shutdown(&self) -> Option<Result<()>> {
        if let Some(agent) = self.upgrade() {
            return Some(agent.shutdown().await);
        }
        self.owned.as_ref()?;
        Some(super::owned::closed(self.closed.clone()).await)
    }
}

impl fmt::Debug for WeakAgent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WeakAgent")
            .field("live", &self.is_live())
            .finish()
    }
}

#[derive(Clone)]
pub struct AgentHandle {
    pub(super) session_id: Arc<str>,
    root_session_id: Arc<str>,
    origin: crate::Origin,
    transient: bool,
    depth: u32,
    pub(super) model: crate::ModelSelection,
    native_model_id: Arc<str>,
    pub(super) native: Arc<dyn super::backend::AgentFactory>,
    pub(super) factory: Option<Arc<dyn super::backend::AgentFactory>>,
    child_journal: Option<super::backend::ChildJournal>,
}

impl AgentHandle {
    pub fn new(
        session_id: impl Into<Arc<str>>,
        model: crate::ModelSelection,
        native: Arc<dyn super::backend::AgentFactory>,
    ) -> Self {
        let session_id: Arc<str> = session_id.into();
        Self {
            root_session_id: Arc::clone(&session_id),
            origin: crate::Origin::Root,
            transient: false,
            depth: 0,
            session_id,
            model: model.clone(),
            native_model_id: Arc::from(model.as_str()),
            native,
            factory: None,
            child_journal: None,
        }
    }

    #[must_use]
    pub fn with_child_journal(mut self, journal: Option<super::backend::ChildJournal>) -> Self {
        self.child_journal = journal;
        self
    }

    pub fn child_journal(&self) -> Option<&super::backend::ChildJournal> {
        self.child_journal
            .as_ref()
            .filter(|journal| journal.claim(&self.session_id))
    }

    #[must_use]
    pub fn with_spawn_factory(mut self, factory: Arc<dyn super::backend::AgentFactory>) -> Self {
        self.factory = Some(factory);
        self
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    #[must_use]
    pub fn with_root_session_id(mut self, root_session_id: impl Into<Arc<str>>) -> Self {
        self.root_session_id = root_session_id.into();
        self
    }

    pub fn root_session_id(&self) -> &str {
        &self.root_session_id
    }

    #[must_use]
    pub const fn with_origin(mut self, origin: crate::Origin) -> Self {
        self.origin = origin;
        self
    }

    #[must_use]
    pub const fn with_transient(mut self, transient: bool) -> Self {
        self.transient = transient;
        self
    }

    pub const fn is_transient(&self) -> bool {
        self.transient
    }

    pub const fn origin(&self) -> crate::Origin {
        self.origin
    }

    #[must_use]
    pub fn with_depth(mut self, depth: u32) -> Self {
        if !super::backend::sim::mutated(super::backend::sim::Mutation::HandleDepthDropped) {
            self.depth = depth;
        }
        self
    }

    pub const fn depth(&self) -> u32 {
        self.depth
    }

    pub fn uses_routed_same_family(&self) -> bool {
        self.native.uses_routed_same_family()
    }

    #[must_use]
    pub fn session_environment(&self) -> nanocode_home::SessionEnvironment {
        nanocode_home::SessionEnvironment::new(&self.session_id, &self.root_session_id)
    }

    #[must_use]
    pub fn with_native_model_id(mut self, model: impl Into<Arc<str>>) -> Self {
        self.native_model_id = model.into();
        self.model = crate::ModelSelection::new(self.model.family(), self.native_model_id.as_ref());
        self
    }

    pub fn native_model_id(&self) -> &str {
        &self.native_model_id
    }

    pub fn catalog_model(&self) -> Option<crate::ModelSelection> {
        (self.model.as_codex().is_some() || self.model.as_claude().is_some())
            .then(|| self.model.clone())
    }

    pub fn harness_model(&self) -> crate::ModelSelection {
        self.model.clone()
    }

    pub async fn settings(&self) -> Result<(crate::ModelSelection, Thinking)> {
        self.native.settings(self.clone()).await
    }

    pub async fn reasoning_mode(&self) -> Result<crate::ReasoningMode> {
        self.native.reasoning_mode(self.clone()).await
    }

    pub fn harness_family(&self) -> crate::HarnessFamily {
        self.model.family()
    }

    pub async fn ensure_available(&self) -> Result<()> {
        self.native.ensure_available(self.clone()).await
    }

    pub async fn spawn(&self) -> Result<(Agent, AgentEvents)> {
        self.spawn_with(SpawnOptions::new()).await
    }

    pub async fn spawn_with(&self, options: SpawnOptions) -> Result<(Agent, AgentEvents)> {
        self.spawn_with_host_context(options, None).await
    }

    pub async fn spawn_with_host_context(
        &self,
        options: SpawnOptions,
        host_context: Option<Arc<str>>,
    ) -> Result<(Agent, AgentEvents)> {
        resume::spawn_with_host_context(self, options, host_context).await
    }

    pub async fn respawn_with_host_context(
        &self,
        options: SpawnOptions,
        host_context: Option<Arc<str>>,
    ) -> Option<Result<(Agent, AgentEvents)>> {
        let respawn = self.factory.as_ref().unwrap_or(&self.native).respawn(
            self.clone(),
            options,
            host_context,
        )?;
        Some(created(respawn.await).await)
    }

    pub async fn spawn_native_with_host_context(
        &self,
        options: SpawnOptions,
        host_context: Option<Arc<str>>,
    ) -> Result<(Agent, AgentEvents)> {
        options.validate_harness()?;
        created(self.native.spawn(self.clone(), options, host_context).await).await
    }

    pub async fn restore_runtime(
        &self,
        checkpoint: SessionCheckpoint,
        host_context: Option<Arc<str>>,
    ) -> Result<(Agent, AgentEvents)> {
        resume::restore_runtime(self, checkpoint, host_context).await
    }

    pub async fn restore_native_runtime(
        &self,
        checkpoint: SessionCheckpoint,
        host_context: Option<Arc<str>>,
    ) -> Result<(Agent, AgentEvents)> {
        created(
            self.native
                .restore(self.clone(), checkpoint, host_context)
                .await,
        )
        .await
    }

    pub async fn spawn_many(&self, count: usize) -> Result<Vec<(Agent, AgentEvents)>> {
        self.spawn_many_observed_with_host_context(count, |_| {}, None)
            .await
    }

    pub async fn spawn_many_observed(
        &self,
        count: usize,
        observer: impl Fn(&str) + Send + Sync + 'static,
    ) -> Result<Vec<(Agent, AgentEvents)>> {
        self.spawn_many_observed_with_host_context(count, observer, None)
            .await
    }

    pub async fn spawn_many_observed_with_host_context(
        &self,
        count: usize,
        observer: impl Fn(&str) + Send + Sync + 'static,
        host_context: Option<Arc<str>>,
    ) -> Result<Vec<(Agent, AgentEvents)>> {
        self.native.ensure_available(self.clone()).await?;

        created_batch(
            self.factory
                .as_ref()
                .unwrap_or(&self.native)
                .spawn_many(self.clone(), count, Arc::new(observer), host_context)
                .await,
        )
        .await
    }

    pub async fn spawn_many_native_with_host_context(
        &self,
        count: usize,
        observer: impl Fn(&str) + Send + Sync + 'static,
        host_context: Option<Arc<str>>,
    ) -> Result<Vec<(Agent, AgentEvents)>> {
        self.native.ensure_available(self.clone()).await?;
        created_batch(
            self.native
                .spawn_many(self.clone(), count, Arc::new(observer), host_context)
                .await,
        )
        .await
    }

    pub async fn fork(&self, request: ForkRequest) -> Result<(Agent, AgentEvents)> {
        self.native.ensure_available(self.clone()).await?;
        let transient = request.is_transient();
        let child = created(self.native.fork(self.clone(), request).await).await?;
        forked(child, transient)
    }
}

fn forked(child: (Agent, AgentEvents), transient: bool) -> Result<(Agent, AgentEvents)> {
    if transient {
        child.0.backend.compactions()?.never_compact();
    }
    Ok(child)
}

pub async fn created(child: Result<(Agent, AgentEvents)>) -> Result<(Agent, AgentEvents)> {
    let child = child?;
    if let Err(error) = child.0.backend.persist_initial().await {
        child.0.abandon_created().await;
        return Err(error);
    }
    Ok(child)
}

pub async fn created_batch(
    children: Result<Vec<(Agent, AgentEvents)>>,
) -> Result<Vec<(Agent, AgentEvents)>> {
    let children = children?;
    let mut failure = None;
    for (child, _) in &children {
        if let Err(error) = child.backend.persist_initial().await {
            failure.get_or_insert(error);
        }
    }
    if let Some(error) = failure {
        for (child, _) in &children {
            child.abandon_created().await;
        }
        return Err(error);
    }
    Ok(children)
}

impl Agent {
    #[must_use]
    pub fn builder<B>(backend: B) -> B::Builder
    where
        B: BuilderBackend,
    {
        backend.into_builder()
    }

    #[must_use]
    pub fn harness_family(&self) -> crate::HarnessFamily {
        self.session.family.clone()
    }

    #[must_use]
    pub fn downgrade(&self) -> WeakAgent {
        WeakAgent {
            closed: self.hands.closed.clone(),
            hands: Arc::downgrade(&self.hands),
            backend: Arc::downgrade(&self.backend),
            owned: self.owned.as_ref().map(Arc::downgrade),
            events: self.events.downgrade(),
            next_turn: Arc::clone(&self.next_turn),
            agent_id: Arc::clone(&self.agent_id),
            session: Arc::clone(&self.session),
            driver_turn_ids: self.driver_turn_ids,
            seed: Arc::clone(&self.seed),
            interrupted: Arc::clone(&self.interrupted),
            requests: Arc::clone(&self.requests),
            ownership: self.ownership.as_ref().map(Arc::downgrade),
            turns: self.turns.as_ref().map(|turns| WeakTurns {
                log: Arc::downgrade(&turns.log),
                open: Arc::clone(&turns.open),
            }),
        }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn with_ownership_probe<P>(mut self, probe: P) -> Self
    where
        P: Fn() -> super::backend::BackendFuture<Result<bool>> + Send + Sync + 'static,
    {
        self.ownership = Some(Arc::new(Probe(probe)));
        self
    }

    #[doc(hidden)]
    #[must_use]
    pub fn with_durability<D>(mut self, durability: D) -> Self
    where
        D: super::backend::SessionDurability + 'static,
    {
        self.ownership = Some(Arc::new(durability));
        self
    }

    #[must_use]
    pub fn with_durable_turns(mut self, turns: Arc<dyn super::backend::DurableTurns>) -> Self {
        turns.mark_writes(Arc::new(super::compaction::WrittenTurns::new(
            &self.backend,
        )));
        self.turns = Some(Turns::new(turns));
        self
    }

    #[doc(hidden)]
    pub async fn reopen(&self) -> Result<()> {
        self.backend.reopen(self.events.clone()).await
    }

    #[doc(hidden)]
    pub async fn reopen_unanswered(&self) -> Result<bool> {
        if !self.requests.active.load().is_empty() {
            return Ok(false);
        }
        self.backend.reopen_unanswered(self.events.clone()).await
    }

    #[doc(hidden)]
    pub async fn owns_session(&self) -> Result<bool> {
        match &self.ownership {
            Some(probe) => probe.owns_session().await,
            None => self.backend.owns_session().await,
        }
    }

    pub async fn title(&self) -> Result<Option<String>> {
        match &self.ownership {
            Some(durability) => durability.title().await,
            None => self.backend.title().await,
        }
    }

    pub async fn set_title(&self, title: SessionTitle) -> Result<Option<String>> {
        let (SessionTitle::Generated(text) | SessionTitle::Chosen(text)) = &title;
        if text.trim().is_empty() || text.chars().any(char::is_control) {
            return Err(NanocodeError::InvalidRequest(
                "a session title must be one non-empty line".to_owned(),
            ));
        }
        match &self.ownership {
            Some(durability) => durability.set_title(title).await,
            None => self.backend.set_title(title).await,
        }
    }

    pub async fn generate_title(&self, prompt: impl Into<String>) -> Result<Option<String>> {
        let prompt = prompt.into();
        if prompt.trim().is_empty() {
            return Err(NanocodeError::InvalidRequest(
                "a title prompt must not be empty".to_owned(),
            ));
        }
        self.backend.generate_title(prompt).await
    }

    pub async fn generate_title_with_model(
        &self,
        content: impl Into<String>,
        model: crate::ModelSelection,
    ) -> Result<Option<String>> {
        let content = content.into();
        if content.trim().is_empty() {
            return Err(NanocodeError::InvalidRequest(
                "a title prompt must not be empty".to_owned(),
            ));
        }
        model.validate()?;
        self.backend.generate_title_with_model(content, model).await
    }

    pub async fn generate_title_with_thinking(
        &self,
        content: impl Into<String>,
        model: crate::ModelSelection,
        thinking: crate::Thinking,
    ) -> Result<Option<String>> {
        let content = content.into();
        if content.trim().is_empty() {
            return Err(NanocodeError::InvalidRequest(
                "a title prompt must not be empty".to_owned(),
            ));
        }
        model.validate()?;
        model
            .capabilities(crate::ModelTransport::Native)
            .check_thinking(thinking)?;
        self.backend
            .generate_title_with_thinking(content, model, thinking)
            .await
    }

    #[doc(hidden)]
    #[must_use]
    pub fn with_interrupted_turns(self, turns: Vec<(String, serde_json::Value)>) -> Self {
        self.interrupted.replace(turns);
        self
    }

    #[doc(hidden)]
    pub fn leave_interrupted_turns_to_host(&self) {
        self.interrupted.leave_to_host();
    }

    #[doc(hidden)]
    #[must_use]
    pub fn interrupted_requests(&self) -> Vec<String> {
        self.interrupted
            .turns
            .load_full()
            .map(|resumption| resumption.turns.iter().map(|(id, _)| id.clone()).collect())
            .unwrap_or_default()
    }

    #[doc(hidden)]
    pub async fn resume_interrupted_turns(&self) -> Result<()> {
        let mut pre_healed = false;
        let mut submit_healed = false;
        loop {
            if let Some(shared) = &self.owned {
                shared.wait_healing().await;
                if shared.stale() && !pre_healed {
                    pre_healed = true;
                    let failed = shared.backend();
                    shared.heal(&failed).await?;
                }
            }
            let failed = self.owned.as_ref().map(|shared| shared.backend());
            match self.resume_interrupted(None, false).await {
                Ok(_) => return Ok(()),
                Err(error)
                    if !submit_healed
                        && let (Some(shared), Some(failed)) = (&self.owned, failed)
                        && shared.heals_error(&error) =>
                {
                    submit_healed = true;
                    shared.heal(&failed).await?;
                }
                Err(error) => return Err(error),
            }
        }
    }

    #[must_use]
    pub fn subscribe(&self) -> AgentEvents {
        self.events.subscribe()
    }

    #[doc(hidden)]
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.backend.is_stopped()
    }

    #[doc(hidden)]
    pub async fn stop_backend(&self) -> Result<()> {
        match &self.owned {
            Some(shared) => shared.backend().shutdown().await,
            None => self.backend.shutdown().await,
        }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn follows_reopen(&self) -> bool {
        self.backend.follows_reopen()
    }

    fn attempt_turns(&self, log: Option<&Arc<dyn super::backend::DurableTurns>>) -> Option<Turns> {
        let turns = self.turns.as_ref()?;
        Some(match log {
            Some(log) => turns.pinned(Arc::clone(log)),
            None => turns.clone(),
        })
    }

    async fn resume_interrupted<'a, 'b>(
        &'a self,
        request_id: Option<&'b str>,
        in_heal: bool,
    ) -> Result<resume::Resumed<'a>>
    where
        'a: 'b,
    {
        resume::resume_interrupted(self, request_id, in_heal).await
    }

    async fn resume_turns(
        &self,
        turns: &[InterruptedTurn],
        request_id: Option<&str>,
        progress: &mut usize,
        in_heal: bool,
    ) -> (Result<()>, Vec<InterruptedTurn>) {
        resume::resume_turns(self, turns, request_id, progress, in_heal).await
    }

    fn next_key(&self) -> BackendTurnKey {
        BackendTurnKey(self.next_turn.fetch_add(1, Ordering::Relaxed))
    }

    async fn admit<'a, 'b>(
        &'a self,
        id: Option<&'b str>,
    ) -> std::result::Result<Admission<'a>, resume::AdmitError>
    where
        'a: 'b,
    {
        resume::admit(self, id).await
    }

    async fn claim_after_resume<'a, 'b>(
        &'a self,
        id: Option<&'b str>,
        interrupted: bool,
        resuming: Option<ResumptionClaim<'a>>,
    ) -> Admission<'a>
    where
        'a: 'b,
    {
        resume::claim_after_resume(self, id, interrupted, resuming).await
    }

    async fn heal_for_prompt<'a, 'b>(
        &'a self,
        shared: &'a Arc<super::owned::Shared>,
        failed: &'b Arc<dyn LifecycleBackend>,
        request_id: &'b mut Option<String>,
        prompt: &'b Prompt,
    ) -> Result<Option<resume::Resumed<'a>>>
    where
        'a: 'b,
    {
        resume::heal_for_prompt(self, shared, failed, request_id, prompt).await
    }

    async fn claim_request(&self, id: &str) -> RequestClaim {
        resume::claim_request(self, id).await
    }

    #[doc(hidden)]
    pub fn requests_settled(&self) -> impl std::future::Future<Output = ()> + Send + 'static {
        let mut admitted: Vec<Arc<Admitted>> =
            self.requests.active.load().values().cloned().collect();
        admitted.sort_by_key(|admitted| admitted.key.0);
        async move {
            for admitted in admitted {
                admitted.settled.wait().await;
            }
        }
    }

    #[doc(hidden)]
    pub fn active_request_settled(
        &self,
        request_id: &str,
    ) -> Option<impl std::future::Future<Output = bool> + Send + 'static> {
        let admitted = self.requests.active.load().get(request_id).cloned()?;
        Some(async move {
            admitted.settled.wait().await;
            admitted.settlement.load(Ordering::Acquire) == Settlement::Retry as u8
        })
    }

    #[doc(hidden)]
    pub async fn cancel_request(&self, request_id: &str) -> Result<bool> {
        if request_id.trim().is_empty() {
            return Err(NanocodeError::InvalidRequest(
                "request ID must not be empty".to_owned(),
            ));
        }
        self.requests.mark_cancelled(request_id);
        let active = self.requests.active.load().get(request_id).cloned();
        let Some(admitted) = active else {
            return Ok(false);
        };
        let control = TurnControl {
            key: admitted.key,
            backend: Arc::clone(&self.backend),
        };
        match control.cancel().await {
            Ok(()) => Ok(true),
            Err(NanocodeError::TurnNotCancellable) => Ok(false),
            Err(error) => Err(error),
        }
    }

    #[doc(hidden)]
    pub fn clear_request_cancelled(&self, request_id: &str) {
        self.requests.clear_cancelled(request_id);
    }

    #[doc(hidden)]
    #[must_use]
    pub fn is_request_cancelled(&self, request_id: &str) -> bool {
        self.requests.is_cancelled(request_id)
    }

    #[must_use]
    pub fn turn_controls(&self) -> Vec<(String, TurnControl)> {
        let mut turns: Vec<_> = self
            .requests
            .active
            .load()
            .iter()
            .map(|(id, admitted)| {
                (
                    id.clone(),
                    TurnControl {
                        key: admitted.key,
                        backend: Arc::clone(&self.backend),
                    },
                )
            })
            .collect();
        turns.sort_by_key(|(_, control)| control.key.0);
        turns
    }

    #[must_use]
    pub fn session(&self) -> &SessionInfo {
        &self.session
    }

    #[must_use]
    pub fn capabilities(&self) -> Capabilities {
        self.backend.capabilities()
    }

    #[must_use]
    pub fn persistence(&self) -> Option<Persistence> {
        self.backend.persistence()
    }

    pub async fn set_harness_model(&self, model: crate::ModelSelection) -> Result<()> {
        if model.family() != self.harness_family() {
            return Err(NanocodeError::InvalidRequest(
                "model belongs to another harness family".into(),
            ));
        }
        self.backend.set_harness_model(model).await
    }

    #[must_use]
    pub fn agent_id(&self) -> &str {
        &self.agent_id
    }

    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session.session_id
    }

    pub async fn flush(&self) -> Result<()> {
        self.backend.flush().await
    }

    pub async fn disconnect(&self) -> Result<()> {
        self.close_agent(true).await
    }

    pub async fn shutdown(&self) -> Result<()> {
        self.close_agent(false).await
    }

    pub async fn snapshot(&self, gates: u64, bytes: u64) -> Result<bool> {
        self.backend.snapshot(gates, bytes).await
    }

    pub fn set_parking(&self, parking: bool) {
        self.backend.set_parking(parking);
    }

    pub async fn parked(&self, after: u64) -> u64 {
        self.backend.parked(after).await
    }

    pub async fn park(&self) -> Result<Option<Arc<dyn super::backend::ParkedCall>>> {
        self.backend.park().await
    }

    pub fn unpark(&self, call: Arc<dyn super::backend::ParkedCall>) {
        self.backend.unpark(call);
    }

    pub fn decode_durable_prompt(&self, input: serde_json::Value) -> Result<Prompt> {
        self.backend.decode_durable_prompt(input)
    }

    pub fn encode_durable_prompt(&self, prompt: &Prompt) -> Result<serde_json::Value> {
        self.backend.encode_durable_prompt(prompt)
    }

    pub async fn prompt(&self, request: impl Into<PromptRequest>) -> Result<Turn> {
        self.prompt_inner(request.into(), None).await
    }

    pub fn require_attempt_gate(&self) -> Result<()> {
        if !self.backend.supports_attempt_gate() {
            return Err(NanocodeError::UnsupportedCapability {
                capability: "before_attempt",
            });
        }
        Ok(())
    }

    pub async fn prompt_gated(&self, request: PromptRequest, check: BeforeAttempt) -> Result<Turn> {
        self.require_attempt_gate()?;
        let id = request
            .request_id
            .as_ref()
            .filter(|id| !id.is_empty())
            .cloned()
            .ok_or_else(|| {
                NanocodeError::InvalidRequest("a gated turn requires a request ID".into())
            })?;
        self.prompt_inner(request, Some((id, check))).await
    }

    async fn prompt_inner(
        &self,
        request: PromptRequest,
        check: Option<(String, BeforeAttempt)>,
    ) -> Result<Turn> {
        let PromptRequest {
            prompt,
            request_id,
            carried_steers,
            cancel_on_admission,
        } = request;
        prompt
            .validate()
            .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
        validate_carried_steers(&carried_steers)?;
        let mut request_id = self.durable_request_id(request_id);
        if request_id.as_deref().is_some_and(|id| id.trim().is_empty()) {
            return Err(NanocodeError::InvalidRequest(
                "request ID must not be empty".to_owned(),
            ));
        }
        let turn_id = nanocode_platform::uuid_v7().to_string();
        let gate = check.map(|(id, check)| {
            Arc::new(AttemptGate::new(
                self.session_id().to_owned(),
                id,
                turn_id.clone(),
                check,
            ))
        });
        let (events, event_stream) = self.events.turn_channel(gate.clone());
        let events = events.with_turn_id(turn_id.clone());
        let mut prompt = prompt;
        let mut healed_from: Option<resume::Resumed<'_>> = None;
        let mut pre_healed = false;
        let mut submit_healed = false;
        loop {
            if healed_from.is_none()
                && let Some(shared) = &self.owned
            {
                shared.wait_healing().await;
                if shared.stale() && !pre_healed {
                    pre_healed = true;
                    let failed = shared.backend();
                    match self
                        .heal_for_prompt(shared, &failed, &mut request_id, &prompt)
                        .await
                    {
                        Ok(Some(resumed)) => healed_from = Some(resumed),
                        Ok(None) => continue,
                        Err(error) => return Err(error),
                    }
                }
            }
            let admitted_id = request_id.clone();
            let (request, key, _, resuming) = match healed_from.take() {
                Some((interrupted, resuming)) => {
                    self.claim_after_resume(admitted_id.as_deref(), interrupted, resuming)
                        .await
                }
                None => match self.admit(admitted_id.as_deref()).await {
                    Ok(admitted) => admitted,
                    Err(resume::AdmitError {
                        error,
                        failed: Some(failed),
                    }) if !submit_healed
                        && let Some(shared) = &self.owned
                        && shared.heals(&error, &events) =>
                    {
                        submit_healed = true;
                        match self
                            .heal_for_prompt(shared, &failed, &mut request_id, &prompt)
                            .await
                        {
                            Ok(resumed) => {
                                healed_from = resumed;
                                continue;
                            }
                            Err(resume_error) => {
                                return Err(resume_error);
                            }
                        }
                    }
                    Err(resume::AdmitError { error, .. }) => return Err(error),
                },
            };
            prompt = self.recordable_prompt(prompt).await?;
            let pinned = self
                .owned
                .as_ref()
                .map(|shared| (shared.backend(), shared.turns()));
            if let (Some(shared), Some((target, _))) = (&self.owned, &pinned)
                && (shared.is_healing()
                    || !Arc::ptr_eq(&shared.backend(), target)
                    || (!pre_healed && shared.stale()))
            {
                drop(resuming);
                drop(request);
                continue;
            }
            let attempt_turns =
                self.attempt_turns(pinned.as_ref().and_then(|(_, turns)| turns.as_ref()));
            let durable = match (&attempt_turns, &request_id) {
                (Some(turns), Some(id)) => {
                    match begun(turns, id, &prompt, false, gate.clone()).await? {
                        Begun::Run(turn) => Some(turn),
                        Begun::AlreadyFinished { stored, .. } => {
                            self.requests.clear_cancelled(id);
                            if gate.is_some() {
                                return Err(finished(id));
                            }
                            let rerun = super::backend::sim::mutated(
                                super::backend::sim::Mutation::FinishedRerun,
                            );
                            match stored {
                                Some(stored) if !rerun => {
                                    let turn_id = nanocode_platform::uuid_v7().to_string();
                                    let (events, event_stream) = self.events.mirrored_channel();
                                    drop(events);
                                    return Ok(Turn {
                                        result: Self::turn_result(
                                            &turn_id,
                                            Box::pin(async move { Ok(stored) }),
                                        ),
                                        turn_id,
                                        control: TurnControl {
                                            key,
                                            backend: Arc::clone(&self.backend),
                                        },
                                        request_id,
                                        events: event_stream,
                                    });
                                }
                                _ if rerun
                                    || pinned
                                        .as_ref()
                                        .map_or(&self.backend, |(target, _)| target)
                                        .finished_request(id.clone())
                                        .await? =>
                                {
                                    None
                                }
                                _ => return Err(finished(id)),
                            }
                        }
                    }
                }
                _ => None,
            };
            let cancel_now = cancel_on_admission
                || request_id
                    .as_deref()
                    .is_some_and(|id| self.is_request_cancelled(id));
            let (seeded_prompt, claimed) = self.claim_seed(prompt.clone()).await?;
            if let (Some(shared), Some((target, _))) = (&self.owned, &pinned)
                && (shared.is_healing()
                    || !Arc::ptr_eq(&shared.backend(), target)
                    || (!pre_healed && shared.stale()))
            {
                drop(resuming);
                drop(claimed);
                drop(durable);
                drop(request);
                continue;
            }
            let begun_hook = durable.as_ref().map(LoggedTurn::begun);
            let backend_prompt = BackendPrompt {
                key,
                prompt: seeded_prompt,
                request_id: request_id.clone(),
                carried_steers: carried_steers.clone(),
                cancel_on_admission: cancel_now,
                events: events.clone(),
                begun: begun_hook,
            };
            let close = durable.as_ref().map(TurnClose::new);
            let submitted = match (&self.owned, &pinned) {
                (Some(shared), Some((target, _))) => {
                    shared.submit_on(target, backend_prompt, close).await
                }
                _ => self.backend.submit_with_close(backend_prompt, close).await,
            };
            match submitted {
                Ok(BackendTurn { request_id, result }) => {
                    drop(resuming);
                    let control = TurnControl {
                        key,
                        backend: Arc::clone(&self.backend),
                    };
                    let late_cancel = (!cancel_now
                        && admitted_id
                            .as_deref()
                            .is_some_and(|id| self.is_request_cancelled(id)))
                    .then(|| TurnControl {
                        key,
                        backend: Arc::clone(&self.backend),
                    });
                    let result = match (gate, &durable) {
                        (Some(gate), None) => gated_result(gate, result),
                        _ => result,
                    };
                    let result = self.finishing(durable, claimed, request, late_cancel, result);
                    let turn_id = self.canonical_turn_id(turn_id, request_id.as_deref());
                    return Ok(Turn {
                        result: Self::turn_result(&turn_id, result),
                        turn_id,
                        control,
                        request_id,
                        events: event_stream,
                    });
                }
                Err(error)
                    if !submit_healed
                        && let (Some(shared), Some((failed, _))) = (&self.owned, &pinned)
                        && shared.heals(&error, &events) =>
                {
                    submit_healed = true;
                    drop(resuming);
                    drop(claimed);
                    drop(durable);
                    drop(request);
                    match self
                        .heal_for_prompt(shared, failed, &mut request_id, &prompt)
                        .await
                    {
                        Ok(resumed) => {
                            healed_from = resumed;
                            continue;
                        }
                        Err(resume_error) => {
                            return Err(resume_error);
                        }
                    }
                }
                Err(error) => {
                    drop(resuming);
                    return Err(refused(durable.as_deref(), &self.requests, error).await);
                }
            }
        }
    }

    async fn recordable_prompt(&self, prompt: Prompt) -> Result<Prompt> {
        if self.turns.is_none() {
            return Ok(prompt);
        }
        let prompt = self.backend.recordable_prompt(prompt).await;
        self.backend.validate_recordable_prompt(&prompt)?;
        Ok(prompt)
    }

    fn durable_request_id(&self, request_id: Option<String>) -> Option<String> {
        match &self.turns {
            Some(_) => Some(request_id.unwrap_or_else(|| nanocode_platform::uuid_v7().to_string())),
            None => request_id,
        }
    }

    fn finishing(
        &self,
        durable: Option<Arc<LoggedTurn>>,
        claimed: Option<SeedClaim>,
        request: Option<RequestClaim>,
        cancel: Option<TurnControl>,
        result: super::backend::BackendFuture<Result<TurnResult>>,
    ) -> super::backend::BackendFuture<Result<TurnResult>> {
        match durable {
            Some(turn)
                if super::backend::sim::mutated(
                    super::backend::sim::Mutation::DroppedUnfinished,
                ) =>
            {
                Box::pin(ended(
                    turn,
                    self.settle_seed(claimed, tracked(request, cancel, result)),
                ))
            }
            Some(turn) => self.settle_seed(
                claimed,
                tracked(request, cancel, Box::pin(ended(turn, result))),
            ),
            None => self.settle_seed(claimed, tracked(request, cancel, result)),
        }
    }

    fn turn_result(
        turn_id: &str,
        result: super::backend::BackendFuture<Result<TurnResult>>,
    ) -> super::backend::BackendFuture<Result<TurnResult>> {
        let turn_id = turn_id.to_owned();
        Box::pin(async move { result.await.map(|result| result.with_turn_id(turn_id)) })
    }

    fn canonical_turn_id(&self, generated: String, request_id: Option<&str>) -> String {
        if self.driver_turn_ids {
            return generated;
        }
        request_id.map(str::to_owned).unwrap_or(generated)
    }

    pub async fn route_prompt(&self, prompt: impl Into<Prompt>) -> Result<PromptRoute> {
        let prompt = prompt.into();
        self.route_prompt_request(PromptRequest::new(prompt)).await
    }

    pub async fn route_prompt_request(
        &self,
        request: impl Into<PromptRequest>,
    ) -> Result<PromptRoute> {
        let PromptRequest {
            prompt,
            request_id,
            carried_steers,
            cancel_on_admission,
        } = request.into();
        prompt
            .validate()
            .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
        if !carried_steers.is_empty() {
            return Err(NanocodeError::InvalidRequest(
                "carried steers start a new turn: submit them with prompt, not route_prompt".into(),
            ));
        }
        let mut request_id = self.durable_request_id(request_id);
        if request_id.as_deref().is_some_and(|id| id.trim().is_empty()) {
            return Err(NanocodeError::InvalidRequest(
                "request ID must not be empty".to_owned(),
            ));
        }
        let (events, event_stream) = self.events.mirrored_channel();
        let turn_id = nanocode_platform::uuid_v7().to_string();
        let events = events.with_turn_id(turn_id.clone());
        let mut prompt = prompt;
        let mut healed_from: Option<resume::Resumed<'_>> = None;
        let mut pre_healed = false;
        let mut submit_healed = false;
        loop {
            if healed_from.is_none()
                && let Some(shared) = &self.owned
            {
                shared.wait_healing().await;
                if shared.stale() && !pre_healed {
                    pre_healed = true;
                    let failed = shared.backend();
                    match self
                        .heal_for_prompt(shared, &failed, &mut request_id, &prompt)
                        .await
                    {
                        Ok(Some(resumed)) => healed_from = Some(resumed),
                        Ok(None) => continue,
                        Err(error) => return Err(error),
                    }
                }
            }
            let admitted_id = request_id.clone();
            let (request, key, interrupted, resuming) = match healed_from.take() {
                Some((interrupted, resuming)) => {
                    self.claim_after_resume(admitted_id.as_deref(), interrupted, resuming)
                        .await
                }
                None => match self.admit(admitted_id.as_deref()).await {
                    Ok(admitted) => admitted,
                    Err(resume::AdmitError {
                        error,
                        failed: Some(failed),
                    }) if !submit_healed
                        && let Some(shared) = &self.owned
                        && shared.heals(&error, &events) =>
                    {
                        submit_healed = true;
                        match self
                            .heal_for_prompt(shared, &failed, &mut request_id, &prompt)
                            .await
                        {
                            Ok(resumed) => {
                                healed_from = resumed;
                                continue;
                            }
                            Err(resume_error) => {
                                return Err(resume_error);
                            }
                        }
                    }
                    Err(resume::AdmitError { error, .. }) => return Err(error),
                },
            };
            prompt = self.recordable_prompt(prompt).await?;
            let pinned = self
                .owned
                .as_ref()
                .map(|shared| (shared.backend(), shared.turns()));
            if let (Some(shared), Some((target, _))) = (&self.owned, &pinned)
                && (shared.is_healing()
                    || !Arc::ptr_eq(&shared.backend(), target)
                    || (!pre_healed && shared.stale()))
            {
                drop(resuming);
                drop(request);
                continue;
            }
            let cancel_now = cancel_on_admission
                || request_id
                    .as_deref()
                    .is_some_and(|id| self.is_request_cancelled(id));
            let submit_directly = interrupted || cancel_now;
            let attempt_turns =
                self.attempt_turns(pinned.as_ref().and_then(|(_, turns)| turns.as_ref()));
            let durable = match (&attempt_turns, &request_id) {
                (Some(_), Some(_))
                    if !submit_directly
                        && super::backend::sim::mutated(
                            super::backend::sim::Mutation::RoutedUnhooked,
                        ) =>
                {
                    None
                }
                (Some(turns), Some(id)) => {
                    let target = pinned.as_ref().map_or(&self.backend, |(target, _)| target);
                    match begun(turns, id, &prompt, !submit_directly, None).await {
                        Ok(Begun::Run(turn)) => Some(turn),
                        Ok(Begun::AlreadyFinished { steered, .. }) => {
                            if !submit_directly && steered {
                                match target.steer_receipt(id.clone(), prompt).await? {
                                    SteerReceiptStatus::Accepted => {
                                        self.requests.clear_cancelled(id);
                                        return Ok(PromptRoute::Steered);
                                    }
                                    SteerReceiptStatus::Different => {
                                        return Err(NanocodeError::InvalidRequest(format!(
                                            "steering message `{id}` already has different input"
                                        )));
                                    }
                                    _ => {}
                                }
                            }
                            self.requests.clear_cancelled(id);
                            return Err(finished(id));
                        }
                        Err(error) => {
                            if !submit_directly
                                && target.steer_receipt(id.clone(), prompt).await?
                                    == SteerReceiptStatus::Accepted
                            {
                                self.requests.clear_cancelled(id);
                                return Ok(PromptRoute::Steered);
                            }
                            return Err(error);
                        }
                    }
                }
                _ => None,
            };
            let (seeded_prompt, claimed) = self.claim_seed(prompt.clone()).await?;
            if let (Some(shared), Some((target, _))) = (&self.owned, &pinned)
                && (shared.is_healing()
                    || !Arc::ptr_eq(&shared.backend(), target)
                    || (!pre_healed && shared.stale()))
            {
                drop(resuming);
                drop(claimed);
                drop(durable);
                drop(request);
                continue;
            }
            let begun_hook = durable.as_ref().map(LoggedTurn::begun);
            let backend_prompt = BackendPrompt {
                key,
                prompt: seeded_prompt,
                request_id: request_id.clone(),
                carried_steers: Vec::new(),
                cancel_on_admission: cancel_now,
                events: events.clone(),
                begun: begun_hook,
            };
            let close = durable.as_ref().map(TurnClose::new);
            let routed = match (&self.owned, &pinned) {
                (Some(shared), Some((target, _))) => {
                    if submit_directly {
                        shared
                            .submit_on(target, backend_prompt, close)
                            .await
                            .map(BackendPromptRoute::Started)
                    } else {
                        shared.route_on(target, backend_prompt, close).await
                    }
                }
                _ => {
                    if submit_directly {
                        self.backend
                            .submit_with_close(backend_prompt, close)
                            .await
                            .map(BackendPromptRoute::Started)
                    } else {
                        self.backend.route_with_close(backend_prompt, close).await
                    }
                }
            };
            match routed {
                Ok(BackendPromptRoute::Started(BackendTurn { request_id, result })) => {
                    drop(resuming);
                    let control = TurnControl {
                        key,
                        backend: Arc::clone(&self.backend),
                    };
                    let late_cancel = (!cancel_now
                        && admitted_id
                            .as_deref()
                            .is_some_and(|id| self.is_request_cancelled(id)))
                    .then(|| TurnControl {
                        key,
                        backend: Arc::clone(&self.backend),
                    });
                    let result = self.finishing(durable, claimed, request, late_cancel, result);
                    let turn_id = self.canonical_turn_id(turn_id, request_id.as_deref());
                    return Ok(PromptRoute::Started(Turn {
                        result: Self::turn_result(&turn_id, result),
                        turn_id,
                        control,
                        request_id,
                        events: event_stream,
                    }));
                }
                Ok(BackendPromptRoute::Steered) => {
                    drop(resuming);
                    if let Some(turn) = &durable {
                        turn.steered().await?;
                    }
                    if let Some(id) = admitted_id.as_deref() {
                        self.requests.clear_cancelled(id);
                    }
                    return Ok(PromptRoute::Steered);
                }
                Err(error)
                    if !submit_healed
                        && let (Some(shared), Some((failed, _))) = (&self.owned, &pinned)
                        && shared.heals(&error, &events) =>
                {
                    submit_healed = true;
                    drop(resuming);
                    drop(claimed);
                    drop(durable);
                    drop(request);
                    match self
                        .heal_for_prompt(shared, failed, &mut request_id, &prompt)
                        .await
                    {
                        Ok(resumed) => {
                            healed_from = resumed;
                            continue;
                        }
                        Err(resume_error) => {
                            return Err(resume_error);
                        }
                    }
                }
                Err(error) => {
                    drop(resuming);
                    return match durable {
                        Some(turn) if turn.routed => {
                            if failure(&error).is_some() {
                                turn.steered().await?;
                            }
                            Err(error)
                        }
                        Some(turn) => Err(refused(Some(&turn), &self.requests, error).await),
                        None => Err(error),
                    };
                }
            }
        }
    }

    pub async fn cancel_active_turn(&self) -> Result<()> {
        self.backend.cancel_active().await
    }

    pub async fn steer_receipt(
        &self,
        id: String,
        prompt: impl Into<Prompt>,
    ) -> Result<SteerReceiptStatus> {
        self.backend.steer_receipt(id, prompt.into()).await
    }

    /// Makes the prompts of the turns this agent has started durable now.
    ///
    /// On a facts-only (gate log) session a started turn's prompt reaches
    /// storage with the turn's first gate, so a crash before then loses the
    /// turn. A host that tells a caller a turn was accepted or started before
    /// it ends, and keeps no durable copy of the prompt itself, calls this
    /// after [`Agent::prompt`] returns and before it replies. A prompt sent
    /// while another turn runs is queued in memory and written when its own
    /// turn starts, so such a host keeps a copy of it. It writes one
    /// gate when the session holds unwritten facts and nothing otherwise, and
    /// does nothing on a session without durable turns.
    pub async fn acknowledge(&self) -> Result<()> {
        match &self.turns {
            Some(turns) => turns.log.acknowledge().await,
            None => Ok(()),
        }
    }

    #[doc(hidden)]
    pub async fn unfinished_request(&self, id: &str) -> Result<bool> {
        self.backend.unfinished_request(id.to_owned()).await
    }

    pub fn prefetch_request(&self, id: &str) -> super::backend::BackendFuture<Result<bool>> {
        self.backend.prefetch_request(id.to_owned())
    }

    /// [`Self::prefetch_request`] with `ahead`, the continuation read
    /// ahead from the durable store: kept, without reading it again, while
    /// the operation's stored continuation has its key.
    pub fn prefetch_request_ahead(
        &self,
        id: &str,
        ahead: super::backend::BackendFuture<Option<super::backend::ContinuationAhead>>,
    ) -> super::backend::BackendFuture<Result<super::backend::Prefetched>> {
        self.backend.prefetch_request_ahead(id.to_owned(), ahead)
    }

    pub async fn set_thinking(&self, thinking: Thinking) -> Result<()> {
        self.backend.set_thinking(thinking).await
    }

    pub async fn set_auto_compact_token_limit(&self, limit: Option<u64>) -> Result<()> {
        self.backend.set_auto_compact_token_limit(limit).await
    }

    pub async fn set_compaction_thinking(&self, thinking: Option<Thinking>) -> Result<()> {
        self.backend.set_compaction_thinking(thinking).await
    }

    pub async fn context_budget(&self) -> Result<backend::ContextBudget> {
        self.backend.context_budget().await
    }

    pub async fn set_fast_mode(&self, enabled: bool) -> Result<()> {
        self.set_service_tier(ServiceTier::from_fast_mode(enabled))
            .await
    }

    pub async fn set_service_tier(&self, service_tier: ServiceTier) -> Result<()> {
        self.backend.set_service_tier(service_tier).await
    }

    pub async fn begin_compaction(
        &self,
        focus: Option<String>,
    ) -> Result<Option<CompactionTicket>> {
        let begun = self.backend.compactions()?.begin(focus);
        begun.await
    }

    pub fn open_compaction(&self) -> Result<Option<CompactionTicket>> {
        Ok(self.backend.compactions()?.open())
    }

    pub fn last_compaction(&self) -> Result<Option<InstalledCompaction>> {
        Ok(self.backend.compactions()?.last_installed())
    }

    pub fn set_compaction_gate(&self, gate: Option<BeforeAttempt>) -> Result<()> {
        self.backend.compactions()?.set_attempt_gate(gate);
        Ok(())
    }

    pub fn set_instructions_source(&self, source: InstructionsSource) -> Result<()> {
        self.backend
            .compactions()?
            .set_instructions_source(Some(source));
        Ok(())
    }

    pub async fn compact(&self) -> Result<()> {
        self.compact_focused(None).await
    }

    pub async fn compact_with(&self, instructions: impl Into<String>) -> Result<()> {
        let instructions = instructions.into();
        if instructions.trim().is_empty() {
            return Err(NanocodeError::InvalidRequest(
                "compaction instructions must not be empty".to_owned(),
            ));
        }
        self.compact_focused(Some(instructions)).await
    }

    async fn compact_focused(&self, focus: Option<String>) -> Result<()> {
        let Some(ticket) = self.begin_compaction(focus).await? else {
            return Ok(());
        };
        match &ticket.receipt().await.outcome {
            compaction::CompactionOutcome::Installed(_) => Ok(()),
            compaction::CompactionOutcome::Cancelled => Err(NanocodeError::TurnCancelled),
            compaction::CompactionOutcome::Failed(compaction::CompactionFailure::Unresolved(
                detail,
            )) => Err(NanocodeError::execution_policy_with_disposition(
                "compaction",
                crate::ExecutionPolicyDisposition::Reopen,
                NanocodeError::InvalidRequest(format!(
                    "compaction persistence unresolved: {detail}"
                )),
            )),
            compaction::CompactionOutcome::Failed(failure) => {
                Err(NanocodeError::CompactionFailed {
                    detail: failure.to_string(),
                })
            }
        }
    }

    pub async fn preconnect(&self) -> Result<()> {
        self.backend.preconnect().await
    }

    pub async fn append_developer_message(
        &self,
        text: impl Into<String>,
    ) -> Result<AgentSessionContext> {
        let text = text.into();
        if text.trim().is_empty() {
            return Err(NanocodeError::InvalidRequest(
                "developer message must not be empty".to_owned(),
            ));
        }
        self.backend.append_developer_message(text).await
    }

    pub async fn context(&self) -> Result<AgentSessionContext> {
        self.backend.context().await
    }

    pub async fn transcript(&self) -> Result<Vec<nanocode_types::PromptMessage>> {
        let seed = self.pending_seed();
        let transcript = self.backend.transcript().await?;
        Ok(match seed {
            Some(seed) if transcript.is_empty() => seed,
            _ => transcript,
        })
    }

    pub fn with_transcript(self, transcript: Vec<nanocode_types::PromptMessage>) -> Result<Self> {
        Prompt::new("transcript")
            .with_transcript(transcript.clone())
            .validate()
            .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
        self.seed.store(Arc::new(SeedState {
            transcript: (!transcript.is_empty()).then(|| Arc::new(transcript)),
            in_flight: false,
        }));
        Ok(self)
    }

    fn pending_seed(&self) -> Option<Vec<nanocode_types::PromptMessage>> {
        self.seed.load().transcript.as_deref().cloned()
    }

    async fn claim_seed(&self, prompt: Prompt) -> Result<(Prompt, Option<SeedClaim>)> {
        resume::claim_seed(self, prompt).await
    }

    fn settle_seed(
        &self,
        claimed: Option<SeedClaim>,
        result: super::backend::BackendFuture<Result<TurnResult>>,
    ) -> super::backend::BackendFuture<Result<TurnResult>> {
        let Some(mut claim) = claimed else {
            return result;
        };
        Box::pin(async move {
            let outcome = result.await;
            claim.completed = outcome.is_ok();
            drop(claim);
            outcome
        })
    }

    pub async fn side_question(&self, question: impl Into<String>) -> Result<SideAnswer> {
        let question = question.into();
        if question.trim().is_empty() {
            return Err(NanocodeError::InvalidRequest(
                "side question must not be empty".to_owned(),
            ));
        }
        self.backend.side_question(question).await
    }

    pub async fn checkpoint(&self) -> Result<SessionCheckpoint> {
        self.backend.checkpoint().await
    }

    pub async fn settings(
        &self,
    ) -> Result<(crate::ModelSelection, Thinking, crate::ReasoningMode)> {
        self.backend.settings().await
    }

    pub async fn spawn(&self) -> Result<(Self, AgentEvents)> {
        self.spawn_with(SpawnOptions::new()).await
    }

    pub async fn spawn_with(&self, options: SpawnOptions) -> Result<(Self, AgentEvents)> {
        self.backend.spawn(options).await
    }

    pub async fn fork(&self, request: ForkRequest) -> Result<(Self, AgentEvents)> {
        let transient = request.is_transient();
        let child = created(self.backend.fork(request).await).await?;
        forked(child, transient)
    }

    #[doc(hidden)]
    pub async fn persist_created(
        child: Result<(Self, AgentEvents)>,
    ) -> Result<(Self, AgentEvents)> {
        created(child).await
    }

    #[doc(hidden)]
    pub async fn abandon_created(&self) {
        resume::abandon_created(self).await
    }
}

fn validate_carried_steers(steers: &[(String, Prompt)]) -> Result<()> {
    for (position, (id, prompt)) in steers.iter().enumerate() {
        if id.is_empty() {
            return Err(NanocodeError::InvalidRequest(
                "steer identity must not be empty".into(),
            ));
        }
        if steers[..position].iter().any(|(earlier, _)| earlier == id) {
            return Err(NanocodeError::InvalidRequest(format!(
                "steering message `{id}` is carried twice"
            )));
        }
        prompt
            .validate()
            .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
    }
    Ok(())
}
