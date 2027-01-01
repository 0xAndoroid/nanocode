use super::backend::{
    BackendFuture, BackendPrompt, BackendPromptRoute, BackendTurn, BackendTurnKey,
    ContinuationAhead, DurableTurns, LifecycleBackend, Prefetched, SteerReceiptStatus,
    TurnAdmission, TurnClose, TurnEnding, TurnMarks,
    sim::{Mutation, mutated},
};
use super::compaction::Compactions;
use super::handle::{Interrupted, OwnershipProbe, Signal, Turns};
use super::*;
use nanocode_sync::{Swap, SwapOption};
use nanocode_tool_contracts::{HandAction, HandCleanup};
use std::sync::atomic::AtomicU8;

type CloseResult = std::result::Result<(), Arc<NanocodeError>>;
pub(super) type Closed =
    nanocode_sync::future::Shared<nanocode_sync::oneshot::Receiver<CloseResult>>;

pub(super) struct Hands {
    cleanup: nanocode_sync::Atom<Vec<HandCleanup>>,
    sender: nanocode_sync::Slot<nanocode_sync::oneshot::Sender<CloseResult>>,
    pub(super) closed: Closed,
    session: Arc<str>,
}

fn hand_error(message: String) -> NanocodeError {
    NanocodeError::Backend {
        backend: "hand",
        source: Arc::new(std::io::Error::other(message)),
    }
}

impl Agent {
    pub fn bind_hand_cleanup(&self, cleanup: Option<HandCleanup>) {
        if let Some(cleanup) = cleanup {
            self.hands.bind(cleanup);
        }
    }

    pub async fn detach_attachment(
        &self,
        detach: BackendFuture<std::result::Result<(), String>>,
    ) -> Result<()> {
        let guard = self.hold_attachment().await?;
        let (send, receive) = nanocode_sync::oneshot::channel();
        let shared = self.owned.clone();
        spawn_detached(async move {
            let result = detach.await.map_err(hand_error);
            if result.is_ok()
                && let Some(shared) = shared
            {
                shared.retirement_error.store(None);
            }
            drop(guard);
            let _ = send.send(result);
        });
        receive.await.map_err(|_| NanocodeError::AgentStopped)?
    }

    async fn hold_attachment(&self) -> Result<Option<Arc<Healing>>> {
        let Some(shared) = &self.owned else {
            return Ok(None);
        };
        loop {
            if shared.life.get() == Life::Closed {
                return Err(NanocodeError::AgentStopped);
            }
            let backend = shared.backend();
            if let HealPermit::Leader(guard) = shared.acquire_heal(&backend).await {
                if shared.life.get() == Life::Closed {
                    return Err(NanocodeError::AgentStopped);
                }
                return Ok(Some(guard));
            }
        }
    }

    pub(super) async fn close_agent(&self, disconnect: bool) -> Result<()> {
        if let Some(shared) = &self.owned {
            shared.close(disconnect, true);
        } else if let Some(sender) = self.hands.sender.take() {
            let backend = Arc::clone(&self.backend);
            let hands = Arc::clone(&self.hands);
            spawn_detached(async move {
                let stopped = if disconnect {
                    backend.disconnect().await
                } else {
                    backend.shutdown().await
                };
                let ended = hands.finish(HandAction::End).await;
                let _ = sender.send(ended.and(stopped).map_err(Arc::new));
            });
        }
        closed(self.hands.closed.clone()).await
    }

    #[must_use]
    pub fn closing(&self) -> bool {
        self.hands.sender.is_empty()
    }
}

pub(super) async fn closed(result: Closed) -> Result<()> {
    result
        .await
        .map_err(|_| NanocodeError::AgentStopped)?
        .map_err(NanocodeError::Shutdown)
}

impl Hands {
    pub(super) fn new(session: Arc<str>) -> Self {
        let (sender, receiver) = nanocode_sync::oneshot::channel();
        Self {
            session,
            cleanup: nanocode_sync::Atom::default(),
            sender: nanocode_sync::Slot::new(Some(sender)),
            closed: nanocode_sync::FutureExt::shared(receiver),
        }
    }

    fn bind(&self, cleanup: HandCleanup) {
        self.cleanup.update(|hosts| {
            if !hosts.iter().any(|(key, _)| *key == cleanup.0) {
                hosts.push(cleanup.clone());
            }
        });
    }

    async fn finish(&self, action: HandAction) -> Result<()> {
        let mut outcome = Ok(());
        for (_, cleanup) in self.cleanup.get().iter() {
            outcome = outcome.and(cleanup(&self.session, action).await.map_err(hand_error));
        }
        outcome
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Life {
    Live,
    Stale,
    Closed,
}

struct Lifecycle(AtomicU8);

impl Lifecycle {
    const fn new() -> Self {
        Self(AtomicU8::new(Life::Live as u8))
    }

    fn get(&self) -> Life {
        match self.0.load(Ordering::Acquire) {
            0 => Life::Live,
            1 => Life::Stale,
            _ => Life::Closed,
        }
    }

    fn turn(&self, from: Life, to: Life) {
        let _ = self
            .0
            .compare_exchange(from as u8, to as u8, Ordering::AcqRel, Ordering::Acquire);
    }

    fn close(&self) {
        self.0.store(Life::Closed as u8, Ordering::Release);
    }
}

#[doc(hidden)]
pub trait AgentOwner: Send + Sync + 'static {
    fn admit(&self) -> Result<()>;

    fn finish(&self);

    fn adopt(&self, key: usize, agent: Agent) -> bool;

    fn release(&self, key: usize);

    fn attach_fork(&self, _parent: &str, agent: Agent) -> BackendFuture<Result<Agent>> {
        Box::pin(async { Ok(agent) })
    }

    fn reopen(&self, _session_id: &str) -> Option<BackendFuture<Result<(Agent, AgentEvents)>>> {
        None
    }
}

#[doc(hidden)]
pub async fn adopt(agent: Agent, owner: &Arc<dyn AgentOwner>) -> Result<Agent> {
    let key = Arc::as_ptr(&agent.backend).cast::<()>() as usize;
    let turns = agent
        .turns
        .as_ref()
        .map(|turns| Arc::new(OwnedTurns(Swap::from_pointee(Arc::clone(&turns.log)))));
    let shared = Arc::new(Shared {
        inner: Swap::from_pointee(Arc::clone(&agent.backend)),
        probe: SwapOption::from(agent.ownership.clone().map(Arc::new)),
        turns: turns.clone(),
        owner: Arc::downgrade(owner),
        key,
        session_id: Arc::from(agent.session_id()),
        events: agent.events.downgrade(),
        interrupted: Arc::clone(&agent.interrupted),
        hands: Arc::clone(&agent.hands),
        retirement_error: SwapOption::empty(),
        healing: Arc::default(),
        life: Lifecycle::new(),
    });
    let backend: Arc<dyn LifecycleBackend> = Arc::new(Owned(Arc::clone(&shared)));
    let owned = Agent {
        backend,
        owned: Some(shared),
        hands: Arc::clone(&agent.hands),
        events: agent.events.clone(),
        next_turn: Arc::clone(&agent.next_turn),
        agent_id: Arc::clone(&agent.agent_id),
        session: Arc::clone(&agent.session),
        driver_turn_ids: agent.driver_turn_ids,
        seed: Arc::clone(&agent.seed),
        interrupted: Arc::clone(&agent.interrupted),
        requests: Arc::clone(&agent.requests),
        ownership: None,
        turns: turns.map(|turns| Turns::new(turns)),
    };
    if owner.adopt(key, owned.clone()) {
        return Ok(owned);
    }

    agent.shutdown().await?;
    Err(NanocodeError::AgentStopped)
}

struct Admitted(Arc<dyn AgentOwner>);

impl Drop for Admitted {
    fn drop(&mut self) {
        self.0.finish();
    }
}

async fn adopt_created(
    owner: std::sync::Weak<dyn AgentOwner>,
    create: impl FnOnce() -> BackendFuture<Result<(Agent, AgentEvents)>>,
    fork_parent: Option<Arc<str>>,
) -> Result<(Agent, AgentEvents)> {
    let Some(owner) = owner.upgrade() else {
        return create().await;
    };
    owner.admit()?;
    let admitted = Admitted(Arc::clone(&owner));
    let (agent, events) = create().await?;
    let agent = match fork_parent {
        Some(parent) => owner.attach_fork(&parent, agent).await?,
        None => agent,
    };
    let agent = adopt(agent, &owner).await?;
    drop(admitted);
    Ok((agent, events))
}

pub(super) struct Shared {
    inner: Swap<Arc<dyn LifecycleBackend>>,
    probe: SwapOption<OwnershipProbe>,
    turns: Option<Arc<OwnedTurns>>,
    owner: std::sync::Weak<dyn AgentOwner>,
    key: usize,
    session_id: Arc<str>,
    events: nanocode_types::events::WeakAgentEventPublisher,
    interrupted: Arc<Interrupted>,
    hands: Arc<Hands>,
    retirement_error: SwapOption<NanocodeError>,
    healing: Arc<SwapOption<Signal>>,
    life: Lifecycle,
}

pub(super) struct Healing {
    healing: Arc<SwapOption<Signal>>,
    signal: Arc<Signal>,
}

impl Drop for Healing {
    fn drop(&mut self) {
        self.healing.rcu(|current| match current {
            Some(current) if Arc::ptr_eq(current, &self.signal) => None,
            other => other.clone(),
        });
        self.signal.fire();
    }
}

pub(super) enum HealPermit {
    Leader(Arc<Healing>),
    Healed,
}

impl Shared {
    pub(super) fn backend(&self) -> Arc<dyn LifecycleBackend> {
        Arc::clone(&self.inner.load())
    }

    pub(super) fn turns(&self) -> Option<Arc<dyn DurableTurns>> {
        self.turns
            .as_ref()
            .map(|turns| Arc::clone(&**turns.0.load()))
    }

    pub(super) fn is_healing(&self) -> bool {
        self.healing.load_full().is_some()
    }

    fn observe_on<T>(&self, target: &Arc<dyn LifecycleBackend>, result: Result<T>) -> Result<T> {
        if let Err(error) = &result
            && requires_reopen(error)
            && Arc::ptr_eq(&self.backend(), target)
        {
            self.life.turn(Life::Live, Life::Stale);
        }
        result
    }

    fn observed_turn(
        self: &Arc<Self>,
        target: Arc<dyn LifecycleBackend>,
        turn: BackendTurn,
    ) -> BackendTurn {
        let shared = Arc::clone(self);
        let result = turn.result;
        BackendTurn {
            request_id: turn.request_id,
            result: Box::pin(async move { shared.observe_on(&target, result.await) }),
        }
    }

    fn admit_on(&self, target: &Arc<dyn LifecycleBackend>) -> bool {
        self.life.get() == Life::Live && Arc::ptr_eq(target, &self.backend())
    }

    pub(super) fn submit_on(
        self: &Arc<Self>,
        target: &Arc<dyn LifecycleBackend>,
        prompt: BackendPrompt,
        close: Option<TurnClose>,
    ) -> BackendFuture<Result<BackendTurn>> {
        let shared = Arc::clone(self);
        let target = Arc::clone(target);
        if !self.admit_on(&target) {
            return Box::pin(async { Err(NanocodeError::AgentStopped) });
        }
        let submitted = target.submit_with_close(prompt, close);
        Box::pin(async move {
            shared
                .observe_on(&target, submitted.await)
                .map(|turn| shared.observed_turn(target, turn))
        })
    }

    pub(super) fn route_on(
        self: &Arc<Self>,
        target: &Arc<dyn LifecycleBackend>,
        prompt: BackendPrompt,
        close: Option<TurnClose>,
    ) -> BackendFuture<Result<BackendPromptRoute>> {
        let shared = Arc::clone(self);
        let target = Arc::clone(target);
        if !self.admit_on(&target) {
            return Box::pin(async { Err(NanocodeError::AgentStopped) });
        }
        let routed = target.route_with_close(prompt, close);
        Box::pin(async move {
            shared
                .observe_on(&target, routed.await)
                .map(|route| match route {
                    BackendPromptRoute::Started(turn) => {
                        BackendPromptRoute::Started(shared.observed_turn(target, turn))
                    }
                    BackendPromptRoute::Steered => BackendPromptRoute::Steered,
                })
        })
    }

    pub(super) fn heals_error(&self, error: &NanocodeError) -> bool {
        requires_reopen(error) && self.life.get() != Life::Closed
    }

    pub(super) fn heals(
        &self,
        error: &NanocodeError,
        events: &nanocode_types::events::AgentEventPublisher,
    ) -> bool {
        self.heals_error(error) && !events.turn_is_terminal()
    }

    pub(super) fn stale(&self) -> bool {
        self.life.get() == Life::Stale
    }

    pub(super) async fn wait_healing(&self) {
        while let Some(running) = self.healing.load_full() {
            running.wait().await;
        }
    }

    pub(super) async fn acquire_heal(&self, failed: &Arc<dyn LifecycleBackend>) -> HealPermit {
        loop {
            if let Some(running) = self.healing.load_full() {
                running.wait().await;
                continue;
            }
            if !Arc::ptr_eq(&self.backend(), failed) {
                return HealPermit::Healed;
            }
            let signal = Arc::new(Signal::new());
            let previous = self
                .healing
                .rcu(|healing| healing.clone().or_else(|| Some(Arc::clone(&signal))));
            if let Some(running) = previous {
                running.wait().await;
                continue;
            }
            let guard = Healing {
                healing: Arc::clone(&self.healing),
                signal,
            };
            if !Arc::ptr_eq(&self.backend(), failed) {
                return HealPermit::Healed;
            }
            return HealPermit::Leader(Arc::new(guard));
        }
    }

    pub(super) async fn heal(
        self: &Arc<Self>,
        failed: &Arc<dyn LifecycleBackend>,
    ) -> Result<Arc<dyn LifecycleBackend>> {
        match self.acquire_heal(failed).await {
            HealPermit::Healed => Ok(self.backend()),
            HealPermit::Leader(guard) => self.reopen(&guard).await,
        }
    }

    pub(super) async fn reopen(
        self: &Arc<Self>,
        guard: &Arc<Healing>,
    ) -> Result<Arc<dyn LifecycleBackend>> {
        let (send, receive) = nanocode_sync::oneshot::channel();
        let shared = Arc::clone(self);
        let guard = Arc::clone(guard);
        spawn_detached(async move {
            let result = shared.replace().await;
            drop(guard);
            let _ = send.send(result);
        });
        receive.await.map_err(|_| NanocodeError::AgentStopped)?
    }

    fn close(self: &Arc<Self>, disconnect: bool, snapshot: bool) {
        let Some(sender) = self.hands.sender.take() else {
            return;
        };
        self.life.close();
        let shared = Arc::clone(self);
        spawn_detached(async move {
            shared.wait_healing().await;
            let backend = shared.backend();
            let stopped = if disconnect {
                backend.disconnect().await
            } else if snapshot {
                backend.shutdown().await
            } else {
                backend.shutdown_for_drop().await
            };
            let ended = shared.hands.finish(HandAction::End).await;
            if let Some(owner) = shared.owner.upgrade() {
                owner.release(shared.key);
            }
            let _ = sender.send(ended.and(stopped).map_err(Arc::new));
        });
    }

    async fn retire(&self) -> Result<()> {
        if let Some(error) = self.retirement_error.load_full() {
            return Err(NanocodeError::Shutdown(error));
        }
        if let Err(error) = self.backend().shutdown().await
            && !requires_reopen(&error)
        {
            return Err(error);
        }
        let action = if mutated(Mutation::ReopenEndsSession) {
            HandAction::End
        } else {
            HandAction::Retire
        };
        if let Err(error) = self.hands.finish(action).await {
            let error = Arc::new(error);
            self.retirement_error.store(Some(Arc::clone(&error)));
            return Err(NanocodeError::Shutdown(error));
        }
        Ok(())
    }

    async fn replace(&self) -> Result<Arc<dyn LifecycleBackend>> {
        self.life.turn(Life::Live, Life::Stale);
        if self.life.get() == Life::Closed {
            return Err(NanocodeError::AgentStopped);
        }
        self.retire().await?;
        if self.life.get() == Life::Closed {
            return Err(NanocodeError::AgentStopped);
        }
        let owner = self.owner.upgrade().ok_or(NanocodeError::AgentStopped)?;
        let reopened = owner
            .reopen(&self.session_id)
            .ok_or(NanocodeError::AgentStopped)?;
        let (agent, agent_events) = reopened.await?;
        for cleanup in agent.hands.cleanup.get().iter() {
            self.hands.bind(cleanup.clone());
        }
        let backend = Arc::clone(&agent.backend);
        if self.life.get() == Life::Closed {
            backend.shutdown().await?;
            return Err(NanocodeError::AgentStopped);
        }
        if let (Some(turns), Some(next)) = (&self.turns, &agent.turns)
            && !mutated(Mutation::ReopenedTurnsKept)
        {
            turns.0.store(Arc::new(Arc::clone(&next.log)));
        }
        if let (Ok(failed), Ok(next)) = (self.backend().compactions(), backend.compactions()) {
            next.set_attempt_gate(failed.attempt_gate());
            if !mutated(Mutation::ReopenForgetsSource) {
                next.carry_instructions(&failed.instructions());
            }
        }
        let turns = self.interrupted.resumable(agent.interrupted.take_turns());
        self.interrupted.replace(turns);
        self.inner.store(Arc::new(Arc::clone(&backend)));
        self.probe.store(agent.ownership.clone().map(Arc::new));
        self.life.turn(Life::Stale, Life::Live);
        forward_events(agent_events, self.events.clone());
        Ok(backend)
    }
}

fn forward_events(
    mut events: AgentEvents,
    publisher: nanocode_types::events::WeakAgentEventPublisher,
) {
    spawn_detached(async move {
        while let Some(event) = events.recv().await {
            let Some(publisher) = publisher.upgrade() else {
                return;
            };
            let _ = publisher.publish_next(event.kind, event.payload);
        }
    });
}

#[cfg(not(target_family = "wasm"))]
fn spawn_detached(future: impl Future<Output = ()> + Send + 'static) {
    if let Ok(runtime) = nanocode_platform::Handle::try_current() {
        runtime.spawn(future);
    }
}

#[cfg(target_family = "wasm")]
fn spawn_detached(future: impl Future<Output = ()> + 'static) {
    nanocode_platform::spawn_local(future);
}

struct Owned(Arc<Shared>);

impl Drop for Owned {
    fn drop(&mut self) {
        if !mutated(Mutation::DroppedSessionCompacts) {
            self.0.close(false, false);
        }
    }
}

struct OwnedTurns(Swap<Arc<dyn DurableTurns>>);

impl OwnedTurns {
    fn current(&self) -> Arc<dyn DurableTurns> {
        Arc::clone(&self.0.load())
    }
}

impl DurableTurns for OwnedTurns {
    fn mark_writes(&self, marks: Arc<dyn TurnMarks>) {
        self.current().mark_writes(marks);
    }
    fn begin(&self, request_id: String, prompt: Prompt) -> BackendFuture<Result<TurnAdmission>> {
        self.current().begin(request_id, prompt)
    }
    fn queue(&self, request_id: String, prompt: Prompt) -> BackendFuture<Result<TurnAdmission>> {
        self.current().queue(request_id, prompt)
    }
    fn start(&self, request_id: String) -> BackendFuture<Result<()>> {
        self.current().start(request_id)
    }
    fn routed(&self, request_id: String, started: bool) -> BackendFuture<Result<()>> {
        self.current().routed(request_id, started)
    }
    fn end(&self, request_id: String, ending: TurnEnding) -> BackendFuture<Result<()>> {
        self.current().end(request_id, ending)
    }
    fn acknowledge(&self) -> BackendFuture<Result<()>> {
        self.current().acknowledge()
    }
    fn unanswered(&self) -> BackendFuture<Result<bool>> {
        self.current().unanswered()
    }
}

fn requires_reopen(error: &NanocodeError) -> bool {
    matches!(
        error,
        NanocodeError::AgentStopped
            | NanocodeError::TurnStopped
            | NanocodeError::ExecutionPolicyOwnerStopped
    ) || error.execution_policy_disposition() == Some(crate::ExecutionPolicyDisposition::Reopen)
}

impl LifecycleBackend for Owned {
    fn decode_durable_prompt(&self, input: serde_json::Value) -> Result<Prompt> {
        self.0.backend().decode_durable_prompt(input)
    }
    fn encode_durable_prompt(&self, prompt: &Prompt) -> Result<serde_json::Value> {
        self.0.backend().encode_durable_prompt(prompt)
    }
    fn recordable_prompt(&self, prompt: Prompt) -> BackendFuture<Prompt> {
        self.0.backend().recordable_prompt(prompt)
    }
    fn validate_recordable_prompt(&self, prompt: &Prompt) -> Result<()> {
        self.0.backend().validate_recordable_prompt(prompt)
    }
    fn harness_family(&self) -> crate::HarnessFamily {
        self.0.backend().harness_family()
    }
    fn capabilities(&self) -> Capabilities {
        self.0.backend().capabilities()
    }
    fn persistence(&self) -> Option<Persistence> {
        self.0.backend().persistence()
    }
    fn supports_attempt_gate(&self) -> bool {
        self.0.backend().supports_attempt_gate()
    }

    fn submit(&self, prompt: BackendPrompt) -> BackendFuture<Result<BackendTurn>> {
        let target = self.0.backend();
        self.0.submit_on(&target, prompt, None)
    }
    fn route(&self, prompt: BackendPrompt) -> BackendFuture<Result<BackendPromptRoute>> {
        let target = self.0.backend();
        self.0.route_on(&target, prompt, None)
    }
    fn is_stopped(&self) -> bool {
        self.0.life.get() != Life::Live || self.0.backend().is_stopped()
    }
    fn follows_reopen(&self) -> bool {
        true
    }
    fn owns_session(&self) -> BackendFuture<Result<bool>> {
        match self.0.probe.load_full() {
            Some(probe) => probe.owns_session(),
            None => self.0.backend().owns_session(),
        }
    }
    fn title(&self) -> BackendFuture<Result<Option<String>>> {
        match self.0.probe.load_full() {
            Some(probe) => probe.title(),
            None => self.0.backend().title(),
        }
    }
    fn set_title(&self, title: crate::SessionTitle) -> BackendFuture<Result<Option<String>>> {
        match self.0.probe.load_full() {
            Some(probe) => probe.set_title(title),
            None => self.0.backend().set_title(title),
        }
    }
    fn generate_title(&self, prompt: String) -> BackendFuture<Result<Option<String>>> {
        self.0.backend().generate_title(prompt)
    }

    fn generate_title_with_model(
        &self,
        content: String,
        model: crate::ModelSelection,
    ) -> BackendFuture<Result<Option<String>>> {
        self.0.backend().generate_title_with_model(content, model)
    }

    fn generate_title_with_thinking(
        &self,
        content: String,
        model: crate::ModelSelection,
        thinking: crate::Thinking,
    ) -> BackendFuture<Result<Option<String>>> {
        self.0
            .backend()
            .generate_title_with_thinking(content, model, thinking)
    }
    fn reopen(
        &self,
        _events: nanocode_types::events::AgentEventPublisher,
    ) -> BackendFuture<Result<()>> {
        let shared = Arc::clone(&self.0);
        Box::pin(async move {
            if shared.life.get() == Life::Closed {
                return Err(NanocodeError::AgentStopped);
            }
            let backend = shared.backend();
            shared.heal(&backend).await.map(drop)
        })
    }
    fn reopen_unanswered(
        &self,
        _events: nanocode_types::events::AgentEventPublisher,
    ) -> BackendFuture<Result<bool>> {
        let shared = Arc::clone(&self.0);
        Box::pin(async move {
            let backend = shared.backend();
            let unanswered = match &shared.turns {
                Some(turns) if !mutated(Mutation::UnansweredTurnsKept) => {
                    let turns = Arc::clone(&turns.0.load());
                    turns.unanswered().await?
                }
                _ => false,
            };
            if !unanswered {
                return Ok(false);
            }
            if shared.life.get() == Life::Closed {
                return Err(NanocodeError::AgentStopped);
            }
            shared.heal(&backend).await.map(|_| true)
        })
    }
    fn steer(&self, key: BackendTurnKey, prompt: Prompt) -> BackendFuture<Result<()>> {
        self.0.backend().steer(key, prompt)
    }
    fn steer_with_id(
        &self,
        key: BackendTurnKey,
        id: String,
        prompt: Prompt,
    ) -> BackendFuture<Result<()>> {
        self.0.backend().steer_with_id(key, id, prompt)
    }
    fn steer_with_priority(
        &self,
        key: BackendTurnKey,
        id: String,
        prompt: Prompt,
        priority: SteerPriority,
    ) -> BackendFuture<Result<()>> {
        self.0
            .backend()
            .steer_with_priority(key, id, prompt, priority)
    }
    fn withdraw_steer(&self, key: BackendTurnKey, id: String) -> BackendFuture<Result<bool>> {
        self.0.backend().withdraw_steer(key, id)
    }
    fn steer_receipt(
        &self,
        id: String,
        prompt: Prompt,
    ) -> BackendFuture<Result<SteerReceiptStatus>> {
        self.0.backend().steer_receipt(id, prompt)
    }
    fn unfinished_request(&self, id: String) -> BackendFuture<Result<bool>> {
        self.0.backend().unfinished_request(id)
    }
    fn finished_request(&self, id: String) -> BackendFuture<Result<bool>> {
        self.0.backend().finished_request(id)
    }
    fn prefetch_request(&self, id: String) -> BackendFuture<Result<bool>> {
        self.0.backend().prefetch_request(id)
    }
    fn prefetch_request_ahead(
        &self,
        id: String,
        ahead: BackendFuture<Option<ContinuationAhead>>,
    ) -> BackendFuture<Result<Prefetched>> {
        self.0.backend().prefetch_request_ahead(id, ahead)
    }
    fn cancel(&self, key: BackendTurnKey) -> BackendFuture<Result<()>> {
        self.0.backend().cancel(key)
    }
    fn end_after_tools(&self, key: BackendTurnKey) -> BackendFuture<Result<()>> {
        self.0.backend().end_after_tools(key)
    }
    fn cancel_active(&self) -> BackendFuture<Result<()>> {
        self.0.backend().cancel_active()
    }
    fn set_harness_model(&self, model: crate::ModelSelection) -> BackendFuture<Result<()>> {
        self.0.backend().set_harness_model(model)
    }
    fn set_thinking(&self, thinking: Thinking) -> BackendFuture<Result<()>> {
        self.0.backend().set_thinking(thinking)
    }
    fn set_fast_mode(&self, enabled: bool) -> BackendFuture<Result<()>> {
        self.0.backend().set_fast_mode(enabled)
    }
    fn set_auto_compact_token_limit(&self, limit: Option<u64>) -> BackendFuture<Result<()>> {
        self.0.backend().set_auto_compact_token_limit(limit)
    }
    fn set_compaction_thinking(&self, thinking: Option<Thinking>) -> BackendFuture<Result<()>> {
        self.0.backend().set_compaction_thinking(thinking)
    }
    fn context_budget(&self) -> BackendFuture<Result<backend::ContextBudget>> {
        self.0.backend().context_budget()
    }
    fn set_service_tier(&self, service_tier: ServiceTier) -> BackendFuture<Result<()>> {
        self.0.backend().set_service_tier(service_tier)
    }
    fn compactions(&self) -> Result<Box<dyn Compactions>> {
        self.0.backend().compactions()
    }
    fn preconnect(&self) -> BackendFuture<Result<()>> {
        self.0.backend().preconnect()
    }
    fn append_developer_message(
        &self,
        text: String,
    ) -> BackendFuture<Result<crate::AgentSessionContext>> {
        self.0.backend().append_developer_message(text)
    }
    fn append_developer_notice(
        &self,
        text: String,
        prefix: Option<String>,
    ) -> BackendFuture<Result<bool>> {
        let shared = Arc::clone(&self.0);
        Box::pin(async move {
            loop {
                shared.wait_healing().await;
                if shared.life.get() == Life::Closed {
                    return Err(NanocodeError::AgentStopped);
                }
                let target = shared.backend();
                match target
                    .append_developer_notice(text.clone(), prefix.clone())
                    .await
                {
                    Ok(appended) => return Ok(appended),
                    Err(error) if shared.heals_error(&error) => {
                        shared.wait_healing().await;
                        if shared.life.get() != Life::Closed
                            && !Arc::ptr_eq(&shared.backend(), &target)
                        {
                            continue;
                        }
                        return shared.observe_on(&target, Err(error));
                    }
                    Err(error) => return Err(error),
                }
            }
        })
    }
    fn context(&self) -> BackendFuture<Result<crate::AgentSessionContext>> {
        self.0.backend().context()
    }
    fn side_question(&self, question: String) -> BackendFuture<Result<crate::SideAnswer>> {
        self.0.backend().side_question(question)
    }
    fn transcript(&self) -> BackendFuture<Result<Vec<nanocode_types::PromptMessage>>> {
        self.0.backend().transcript()
    }
    fn checkpoint(&self) -> BackendFuture<Result<SessionCheckpoint>> {
        self.0.backend().checkpoint()
    }
    fn persist_initial(&self) -> BackendFuture<Result<()>> {
        self.0.backend().persist_initial()
    }
    fn discard_initial(&self) -> BackendFuture<Result<()>> {
        self.0.backend().discard_initial()
    }
    fn spawn(&self, options: SpawnOptions) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        let inner = self.0.backend();
        Box::pin(adopt_created(
            self.0.owner.clone(),
            move || inner.spawn(options),
            None,
        ))
    }
    fn fork(&self, request: ForkRequest) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        let inner = self.0.backend();
        let parent = (!request.is_transient()
            && matches!(
                request.origin(),
                crate::Origin::Fork | crate::Origin::SideConversation
            ))
        .then(|| Arc::clone(&self.0.session_id));
        Box::pin(adopt_created(
            self.0.owner.clone(),
            move || inner.fork(request),
            parent,
        ))
    }
    fn flush(&self) -> BackendFuture<Result<()>> {
        self.0.backend().flush()
    }
    fn disconnect(&self) -> BackendFuture<Result<()>> {
        self.0.close(true, true);
        Box::pin(closed(self.0.hands.closed.clone()))
    }
    fn shutdown(&self) -> BackendFuture<Result<()>> {
        self.0.close(false, true);
        Box::pin(closed(self.0.hands.closed.clone()))
    }
    fn shutdown_for_drop(&self) -> BackendFuture<Result<()>> {
        self.0.close(false, false);
        Box::pin(closed(self.0.hands.closed.clone()))
    }
    fn snapshot(&self, gates: u64, bytes: u64) -> BackendFuture<Result<bool>> {
        self.0.backend().snapshot(gates, bytes)
    }
    fn set_parking(&self, parking: bool) {
        self.0.backend().set_parking(parking);
    }
    fn parked(&self, after: u64) -> BackendFuture<u64> {
        self.0.backend().parked(after)
    }
    fn park(&self) -> BackendFuture<Result<Option<Arc<dyn super::backend::ParkedCall>>>> {
        let shared = Arc::clone(&self.0);
        let parking = shared.backend().park();
        Box::pin(async move {
            let parked = parking.await?;
            if parked.is_some() {
                shared.life.close();
                if let Some(owner) = shared.owner.upgrade() {
                    owner.release(shared.key);
                }
            }
            Ok(parked)
        })
    }
    fn unpark(&self, call: Arc<dyn super::backend::ParkedCall>) {
        self.0.backend().unpark(call);
    }
}
