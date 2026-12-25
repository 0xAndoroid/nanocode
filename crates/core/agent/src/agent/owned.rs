use super::backend::{
    BackendFuture, BackendPrompt, BackendPromptRoute, BackendTurn, BackendTurnKey,
    ContinuationAhead, DurableTurns, LifecycleBackend, Prefetched, SteerReceiptStatus,
    TurnAdmission, TurnEnding, TurnMarks,
    sim::{Mutation, mutated},
};
use super::compaction::Compactions;
use super::handle::{Interrupted, OwnershipProbe, Requests, Signal, Turns};
use super::*;
use nanocode_sync::{Swap, SwapOption};
use std::sync::atomic::AtomicU8;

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
        .map(|turns| Arc::new(Swap::from_pointee(Arc::clone(&turns.log))));
    let queued = Arc::new(Swap::from_pointee(std::collections::HashMap::new()));
    let backend: Arc<dyn LifecycleBackend> = Arc::new(Owned(Arc::new(Shared {
        inner: Swap::from_pointee(Arc::clone(&agent.backend)),
        probe: SwapOption::from(agent.ownership.clone().map(Arc::new)),
        turns: turns.clone(),
        queued: Arc::clone(&queued),
        owner: Arc::downgrade(owner),
        key,
        session_id: Arc::from(agent.session_id()),
        events: agent.events.downgrade(),
        interrupted: Arc::clone(&agent.interrupted),
        requests: Arc::clone(&agent.requests),
        next_turn: Arc::clone(&agent.next_turn),
        healing: SwapOption::empty(),
        life: Lifecycle::new(),
    })));
    let owned = Agent {
        backend,
        events: agent.events.clone(),
        next_turn: Arc::clone(&agent.next_turn),
        agent_id: Arc::clone(&agent.agent_id),
        session: Arc::clone(&agent.session),
        driver_turn_ids: agent.driver_turn_ids,
        seed: Arc::clone(&agent.seed),
        interrupted: Arc::clone(&agent.interrupted),
        requests: Arc::clone(&agent.requests),
        ownership: None,
        turns: turns.map(|turns| Turns::new(Arc::new(OwnedTurns { turns, queued }))),
    };
    if owner.adopt(key, owned.clone()) {
        return Ok(owned);
    }

    agent.backend.shutdown().await?;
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
) -> Result<(Agent, AgentEvents)> {
    let Some(owner) = owner.upgrade() else {
        return create().await;
    };
    owner.admit()?;
    let admitted = Admitted(Arc::clone(&owner));
    let (agent, events) = create().await?;
    let agent = adopt(agent, &owner).await?;
    drop(admitted);
    Ok((agent, events))
}

struct Shared {
    inner: Swap<Arc<dyn LifecycleBackend>>,
    probe: SwapOption<OwnershipProbe>,
    turns: Option<Arc<Swap<Arc<dyn DurableTurns>>>>,
    queued: Arc<Swap<std::collections::HashMap<String, Prompt>>>,
    owner: std::sync::Weak<dyn AgentOwner>,
    key: usize,
    session_id: Arc<str>,
    events: nanocode_types::events::WeakAgentEventPublisher,
    interrupted: Arc<Interrupted>,
    requests: Arc<Requests>,
    next_turn: Arc<AtomicU64>,
    healing: SwapOption<Signal>,
    life: Lifecycle,
}

struct Healing<'a> {
    healing: &'a SwapOption<Signal>,
    signal: Arc<Signal>,
}

impl Drop for Healing<'_> {
    fn drop(&mut self) {
        self.healing.rcu(|current| match current {
            Some(current) if Arc::ptr_eq(current, &self.signal) => None,
            other => other.clone(),
        });
        self.signal.fire();
    }
}

impl Shared {
    fn backend(&self) -> Arc<dyn LifecycleBackend> {
        Arc::clone(&self.inner.load())
    }

    fn observe<T>(&self, result: Result<T>) -> Result<T> {
        if let Err(error) = &result
            && requires_reopen(error)
        {
            self.life.turn(Life::Live, Life::Stale);
        }
        result
    }

    fn observed_turn(self: &Arc<Self>, turn: BackendTurn) -> BackendTurn {
        let shared = Arc::clone(self);
        let result = turn.result;
        BackendTurn {
            request_id: turn.request_id,
            result: Box::pin(async move { shared.observe(result.await) }),
        }
    }

    fn heals(&self, error: &NanocodeError, prompt: &BackendPrompt) -> bool {
        requires_reopen(error)
            && self.life.get() != Life::Closed
            && !prompt.events.turn_is_terminal()
    }

    fn stale(&self) -> bool {
        self.life.get() == Life::Stale
    }

    async fn healed(&self, retry: &mut BackendPrompt) -> Arc<dyn LifecycleBackend> {
        let backend = self.backend();
        let events = retry.events.clone();
        self.heal(&backend, &events, Some(retry))
            .await
            .unwrap_or(backend)
    }

    async fn heal(
        &self,
        failed: &Arc<dyn LifecycleBackend>,
        events: &nanocode_types::events::AgentEventPublisher,
        mut retry: Option<&mut BackendPrompt>,
    ) -> Result<Arc<dyn LifecycleBackend>> {
        loop {
            let current = self.backend();
            if !Arc::ptr_eq(&current, failed) {
                return Ok(current);
            }
            let signal = Arc::new(Signal::new());
            let previous = self
                .healing
                .rcu(|healing| healing.clone().or_else(|| Some(Arc::clone(&signal))));
            if let Some(running) = previous {
                running.wait().await;
                continue;
            }
            let _healing = Healing {
                healing: &self.healing,
                signal,
            };
            return self.reopen(events, retry.take()).await;
        }
    }

    async fn reopen(
        &self,
        events: &nanocode_types::events::AgentEventPublisher,
        retry: Option<&mut BackendPrompt>,
    ) -> Result<Arc<dyn LifecycleBackend>> {
        let owner = self.owner.upgrade().ok_or(NanocodeError::AgentStopped)?;
        let reopened = owner
            .reopen(&self.session_id)
            .ok_or(NanocodeError::AgentStopped)?;
        let (agent, agent_events) = reopened.await?;
        let backend = Arc::clone(&agent.backend);
        if let (Some(turns), Some(next)) = (&self.turns, &agent.turns)
            && !mutated(Mutation::ReopenedTurnsKept)
        {
            turns.store(Arc::new(Arc::clone(&next.log)));
        }
        if let (Ok(failed), Ok(next)) = (self.backend().compactions(), backend.compactions()) {
            next.set_attempt_gate(failed.attempt_gate());
            if !mutated(Mutation::ReopenForgetsSource) {
                next.carry_instructions(&failed.instructions());
            }
        }
        let previous = self.inner.swap(Arc::new(Arc::clone(&backend)));
        self.probe.store(agent.ownership.clone().map(Arc::new));
        self.life.turn(Life::Stale, Life::Live);
        forward_events(agent_events, self.events.clone());
        let (stopped, shutdown) = nanocode_sync::oneshot::channel();
        spawn_detached(async move {
            let _ = previous.shutdown().await;
            let _ = stopped.send(());
        });
        let mut turns = self.interrupted.resumable(agent.interrupted.take_turns());
        let Some(retry) = retry else {
            self.interrupted.replace(turns);
            if !mutated(Mutation::ReopenDetachesShutdown) {
                let _ = shutdown.await;
            }
            return Ok(backend);
        };
        let mut prompts = Vec::with_capacity(turns.len());
        for (_, input) in &turns {
            prompts.push(backend.decode_durable_prompt(input.clone())?);
        }
        let retried = serde_json::to_value(&retry.prompt).ok();
        let matched =
            turns
                .iter()
                .zip(&prompts)
                .position(|((id, _), prompt)| match &retry.request_id {
                    Some(request_id) => request_id == id,
                    None => serde_json::to_value(prompt).ok() == retried,
                });
        let later = match matched {
            Some(position) => {
                let later = turns.split_off(position + 1);
                if let Some((id, _)) = turns.pop() {
                    retry.request_id = Some(id);
                }
                later
            }
            None => Vec::new(),
        };
        for (index, ((id, _), prompt)) in turns.iter().zip(prompts).enumerate() {
            let outcome = async {
                let durable = match &agent.turns {
                    Some(turns) => match super::handle::begun(turns, id, &prompt, false).await? {
                        super::handle::Begun::Run(turn) => Some(turn),
                        super::handle::Begun::AlreadyFinished(_) => return Ok(()),
                    },
                    None => None,
                };
                let (turn_events, _turn) = events.mirrored_channel();
                let begun = durable.as_ref().map(super::handle::LoggedTurn::begun);
                let submitted = backend
                    .submit(BackendPrompt {
                        key: BackendTurnKey(self.next_turn.fetch_add(1, Ordering::Relaxed)),
                        prompt,
                        request_id: Some(id.clone()),
                        carried_steers: Vec::new(),
                        cancel_on_admission: false,
                        events: turn_events.with_turn_id(id.clone()),
                        begun,
                    })
                    .await;
                let turn = match submitted {
                    Ok(turn) => turn,
                    Err(error) => {
                        return Err(super::handle::refused(
                            durable.as_deref(),
                            &self.requests,
                            error,
                        )
                        .await);
                    }
                };
                if let Some(logged) = durable {
                    return finish_resubmitted(
                        logged,
                        Arc::clone(&self.requests),
                        id.clone(),
                        turn.result,
                    )
                    .await;
                }
                Ok(())
            }
            .await;
            if let Err(error) = outcome {
                let mut remaining = turns[index..].to_vec();
                remaining.extend(later);
                self.interrupted.replace(remaining);
                return Err(error);
            }
        }
        self.interrupted.replace(later);
        if matched.is_none()
            && let (Some(next), Some(request_id)) = (&agent.turns, retry.request_id.as_ref())
            && !mutated(Mutation::ReopenedTurnsKept)
        {
            let prompt = self
                .queued
                .load()
                .get(request_id)
                .cloned()
                .unwrap_or_else(|| retry.prompt.clone());
            next.log.queue(request_id.clone(), prompt).await?;
        }
        Ok(backend)
    }

    fn refresh_cancel(&self, prompt: &mut BackendPrompt) {
        if prompt
            .request_id
            .as_deref()
            .is_some_and(|id| self.requests.is_cancelled(id))
        {
            prompt.cancel_on_admission = true;
        }
    }

    async fn route_healed(
        &self,
        backend: &Arc<dyn LifecycleBackend>,
        mut prompt: BackendPrompt,
    ) -> Result<BackendPromptRoute> {
        self.refresh_cancel(&mut prompt);
        if !prompt.cancel_on_admission {
            return backend.route(prompt).await;
        }
        backend
            .submit(prompt)
            .await
            .map(BackendPromptRoute::Started)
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

async fn finish_resubmitted(
    logged: Arc<super::handle::LoggedTurn>,
    requests: Arc<Requests>,
    id: String,
    result: BackendFuture<Result<TurnResult>>,
) -> Result<()> {
    let (sender, receiver) = nanocode_sync::oneshot::channel();
    let forward = async move {
        let result = result.await;
        let ending = super::handle::turn_ending(&result);
        let unfinished = ending.is_none();
        let outcome = match logged.end(ending).await {
            Ok(()) => {
                if !unfinished {
                    requests.clear_cancelled(&id);
                }
                match unfinished {
                    true => result.map(drop),
                    false => Ok(()),
                }
            }
            Err(error) => Err(error),
        };
        drop(sender.send(outcome));
    };
    #[cfg(not(target_family = "wasm"))]
    match nanocode_platform::Handle::try_current() {
        Ok(runtime) => runtime.spawn(forward),
        Err(_) => {
            forward.await;
            return receiver.await.unwrap_or(Err(NanocodeError::TurnStopped));
        }
    }
    #[cfg(target_family = "wasm")]
    nanocode_platform::spawn_local(forward);
    receiver.await.unwrap_or(Err(NanocodeError::TurnStopped))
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

struct OwnedTurns {
    turns: Arc<Swap<Arc<dyn DurableTurns>>>,
    queued: Arc<Swap<std::collections::HashMap<String, Prompt>>>,
}

impl OwnedTurns {
    fn current(&self) -> Arc<dyn DurableTurns> {
        Arc::clone(&self.turns.load())
    }

    fn clear_queued(&self, request_id: &str) {
        if !self.queued.load().contains_key(request_id) {
            return;
        }
        self.queued.rcu(|queued| {
            let mut queued = std::collections::HashMap::clone(queued);
            queued.remove(request_id);
            queued
        });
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
        let turns = self.current();
        let queued = Arc::clone(&self.queued);
        let id = request_id.clone();
        let saved = prompt.clone();
        Box::pin(async move {
            let admission = turns.queue(request_id, prompt).await?;
            if matches!(admission, TurnAdmission::Run) {
                queued.rcu(|map| {
                    let mut map = std::collections::HashMap::clone(map);
                    map.insert(id.clone(), saved.clone());
                    map
                });
            }
            Ok(admission)
        })
    }
    fn start(&self, request_id: String) -> BackendFuture<Result<()>> {
        self.clear_queued(&request_id);
        self.current().start(request_id)
    }
    fn routed(&self, request_id: String, started: bool) -> BackendFuture<Result<()>> {
        self.clear_queued(&request_id);
        self.current().routed(request_id, started)
    }
    fn end(&self, request_id: String, ending: TurnEnding) -> BackendFuture<Result<()>> {
        self.clear_queued(&request_id);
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
        let shared = Arc::clone(&self.0);
        let mut retry = prompt.clone();
        let backend = shared.backend();
        let eager = (!shared.stale()).then(|| backend.submit(prompt));
        Box::pin(async move {
            let (backend, submitted) = match eager {
                Some(submitted) => (backend, submitted.await),
                None => {
                    let backend = shared.healed(&mut retry).await;
                    shared.refresh_cancel(&mut retry);
                    let submitted = backend.submit(retry.clone()).await;
                    (backend, submitted)
                }
            };
            let turn = match submitted {
                Err(error) if shared.heals(&error, &retry) => {
                    let events = retry.events.clone();
                    match shared.heal(&backend, &events, Some(&mut retry)).await {
                        Ok(backend) => {
                            shared.refresh_cancel(&mut retry);
                            backend.submit(retry).await
                        }
                        Err(_) => Err(error),
                    }
                }
                outcome => outcome,
            };
            shared.observe(turn).map(|turn| shared.observed_turn(turn))
        })
    }
    fn route(&self, prompt: BackendPrompt) -> BackendFuture<Result<BackendPromptRoute>> {
        let shared = Arc::clone(&self.0);
        let mut retry = prompt.clone();
        let backend = shared.backend();
        let eager = (!shared.stale()).then(|| backend.route(prompt));
        Box::pin(async move {
            let (backend, routed) = match eager {
                Some(routed) => (backend, routed.await),
                None => {
                    let backend = shared.healed(&mut retry).await;
                    let routed = shared.route_healed(&backend, retry.clone()).await;
                    (backend, routed)
                }
            };
            let route = match routed {
                Err(error) if shared.heals(&error, &retry) => {
                    let events = retry.events.clone();
                    match shared.heal(&backend, &events, Some(&mut retry)).await {
                        Ok(backend) => shared.route_healed(&backend, retry).await,
                        Err(_) => Err(error),
                    }
                }
                outcome => outcome,
            };
            shared.observe(route).map(|route| match route {
                BackendPromptRoute::Started(turn) => {
                    BackendPromptRoute::Started(shared.observed_turn(turn))
                }
                BackendPromptRoute::Steered => BackendPromptRoute::Steered,
            })
        })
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
    fn reopen(
        &self,
        events: nanocode_types::events::AgentEventPublisher,
    ) -> BackendFuture<Result<()>> {
        let shared = Arc::clone(&self.0);
        Box::pin(async move {
            if shared.life.get() == Life::Closed {
                return Err(NanocodeError::AgentStopped);
            }
            let backend = shared.backend();
            shared.heal(&backend, &events, None).await.map(drop)
        })
    }
    fn reopen_unanswered(
        &self,
        events: nanocode_types::events::AgentEventPublisher,
    ) -> BackendFuture<Result<bool>> {
        let shared = Arc::clone(&self.0);
        Box::pin(async move {
            let backend = shared.backend();
            let unanswered = match &shared.turns {
                Some(turns) if !mutated(Mutation::UnansweredTurnsKept) => {
                    let turns = Arc::clone(&turns.load());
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
            shared.heal(&backend, &events, None).await.map(|_| true)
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
        self.0.backend().append_developer_notice(text, prefix)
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
        Box::pin(adopt_created(self.0.owner.clone(), move || {
            inner.spawn(options)
        }))
    }
    fn fork(&self, request: ForkRequest) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        let inner = self.0.backend();
        Box::pin(adopt_created(self.0.owner.clone(), move || {
            inner.fork(request)
        }))
    }
    fn flush(&self) -> BackendFuture<Result<()>> {
        self.0.backend().flush()
    }
    fn disconnect(&self) -> BackendFuture<Result<()>> {
        self.0.life.close();
        let disconnected = self.0.backend().disconnect();
        let owner = self.0.owner.clone();
        let key = self.0.key;
        Box::pin(async move {
            let result = disconnected.await;
            if let Some(owner) = owner.upgrade() {
                owner.release(key);
            }
            result
        })
    }
    fn shutdown(&self) -> BackendFuture<Result<()>> {
        self.0.life.close();
        let stopped = self.0.backend().shutdown();
        let owner = self.0.owner.clone();
        let key = self.0.key;
        Box::pin(async move {
            let result = stopped.await;
            if let Some(owner) = owner.upgrade() {
                owner.release(key);
            }
            result
        })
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
