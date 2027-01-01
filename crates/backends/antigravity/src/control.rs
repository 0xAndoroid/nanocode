use crate::driver::{CLOSING, Inner, OPEN, STOPPED, State, Steer, Turn, emit, prompt_text};
use crate::turn::{effort, is_rate_limited};
use nanocode_agent_config::configuration::run_failure;
use nanocode_agent_core::{
    ExecutionPolicyDisposition, NanocodeError, Result, SteerPriority, TurnResult, TurnUsage,
    backend::{BackendPrompt, BackendPromptRoute, BackendTurn},
    events::{AgentEventKind, AgentEventPublisher},
    input::Prompt,
};
use nanocode_backend_antigravity_client::{Content, Part};
use nanocode_backend_antigravity_tools::system_message;
use nanocode_durability::{
    Admission, DurableOwner, Error as DurableError, OperationStatus, agent_error,
};
use nanocode_sync::future::{Either, select};
use nanocode_sync::{Atom, Signal};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const TRANSPORT: &str = "gemini_sse";
const ORCHESTRATION: &str = "antigravity";

fn trailing_request_present(contents: &[Content], text: &str) -> bool {
    let has_model = contents.iter().any(|content| content.role == "model");
    let tail = match contents.iter().rposition(|content| content.role == "model") {
        Some(last) => &contents[last + 1..],
        None => contents,
    };
    let mut matches = tail
        .iter()
        .filter(|content| content.role == "user")
        .flat_map(|content| content.parts.iter())
        .filter_map(|part| part.text.as_deref())
        .filter_map(crate::durability::requested_text);
    if !has_model {
        let _ = matches.next();
    }
    matches.any(|held| held == text)
}

pub(crate) fn candidate_id(kind: &str) -> String {
    format!("antigravity-{kind}-{}", nanocode_platform::uuid_v4())
}

fn invalid_checkpoint(error: serde_json::Error) -> NanocodeError {
    recovery_error(NanocodeError::InvalidCheckpoint(error.to_string()))
}

fn recovery_error(error: NanocodeError) -> NanocodeError {
    NanocodeError::execution_policy_with_disposition(
        "antigravity recovery",
        ExecutionPolicyDisposition::Reopen,
        error,
    )
}

fn reopen(error: NanocodeError) -> NanocodeError {
    match error.execution_policy_disposition() {
        Some(ExecutionPolicyDisposition::Retry) => recovery_error(error),
        _ => error,
    }
}

#[test]
fn resume_reopens_without_losing_the_durability_reason() {
    use nanocode_durability::{StoreError, agent_store_error};
    let error = agent_store_error(StoreError::NotCommitted("storage detail".into()));
    let error = reopen(error);
    assert_eq!(
        error.execution_policy_disposition(),
        Some(ExecutionPolicyDisposition::Reopen)
    );
    assert_eq!(
        error.failure_reason(),
        nanocode_types::events::RunFailureReason::Durability
    );
}

fn stopped() -> NanocodeError {
    NanocodeError::AgentStopped
}

enum Ended {
    Finished(Result<TurnResult>),
    Cancelled,
    Stopped,
}

enum Noticed {
    Appended(bool),
    Retry,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Output {
    final_message: String,
    #[serde(default)]
    usage: Option<TurnUsage>,
}

impl Inner {
    fn labels(&self) -> (String, String) {
        let profile = self.profile.get();
        (profile.model.clone(), effort(&profile))
    }

    fn emit_finished(
        &self,
        events: &AgentEventPublisher,
        result: &Result<TurnResult>,
        stopped_usage: Option<TurnUsage>,
        replayed: bool,
        nanos: u64,
    ) {
        if let Err(error) = result
            && !replayed
        {
            emit(
                events,
                AgentEventKind::RunError,
                json!({"message": error.to_string()}),
            );
        }
        let (status, kind) = match result {
            Ok(_) => ("completed", AgentEventKind::RunCompleted),
            Err(NanocodeError::TurnCancelled | NanocodeError::TurnStopped) => {
                ("cancelled", AgentEventKind::RunFailed)
            }
            Err(_) => ("failed", AgentEventKind::RunFailed),
        };
        let (model, effort) = self.labels();
        let usage = match result {
            Ok(result) => result.usage(),
            Err(_) => stopped_usage.as_ref(),
        };
        let cost = usage.and_then(TurnUsage::estimated_cost);
        let mut payload = json!({
            "status": status,
            "model": model,
            "reasoning_mode": "standard",
            "effort": effort,
            "transport": TRANSPORT,
            "orchestration": ORCHESTRATION,
            "replayed": replayed,
            "duration_ms": nanos / 1_000_000,
            "duration_ns": nanos,
            "final_message": result.as_ref().ok().map(TurnResult::final_message),
            "usage": usage,
            "error": result.as_ref().err().map(ToString::to_string),
            "estimated_cost": cost,
            "cost_usd": cost.map(|cost| cost.amount().as_f64()),
            "cost_status": usage.map_or(nanocode_agent_core::CostStatus::Other, TurnUsage::cost_status),
        });
        if let Err(error) = result {
            payload["failure"] = json!(run_failure(error));
            payload["reason_code"] = json!(error.failure_reason());
        }
        if result.as_ref().is_err_and(is_rate_limited) {
            payload["rate_limited"] = json!(true);
        }
        emit(events, kind, payload);
    }

    async fn replay(
        &self,
        owner: &DurableOwner,
        id: &str,
        output: Value,
        checkpoint: Option<Value>,
    ) -> Result<TurnResult> {
        let output: Output = serde_json::from_value(output).map_err(invalid_checkpoint)?;
        let boundary = match checkpoint {
            Some(payload) => {
                let (payload, _) = crate::pages::hydrate(
                    nanocode_durability::PayloadReader::from(owner),
                    payload,
                    &mut std::collections::HashSet::new(),
                )
                .await
                .map_err(agent_error)
                .map_err(recovery_error)?;
                let mut state = State::restored(&payload).map_err(recovery_error)?;
                state.settle();
                nanocode_agent_core::backend::TurnBoundary::portable(self.checkpoint_of(&state))
            }
            None => self.boundary(),
        };
        Ok(TurnResult {
            request_id: Some(id.to_owned()),
            turn_id: Some(id.to_owned()),
            final_message: output.final_message,
            usage: output.usage,
            boundary: Some(boundary),
        })
    }

    async fn retire(&self, owner: &DurableOwner, id: &str) {
        if !self.cancel_unstarted(owner, id).await {
            let _ = owner.release_claim(id.to_owned()).await;
        }
        self.persistence_ready.notify_waiters();
    }

    async fn cancel_unstarted(&self, owner: &DurableOwner, id: &str) -> bool {
        match owner.cancel(id.to_owned(), None).await {
            Ok(()) => true,
            Err(DurableError::CancellationCheckpointRequired { .. }) => {
                let settled = self.settled.get();
                matches!(
                    self.write(&settled, |payload| owner
                        .cancel(id.to_owned(), Some(payload)))
                        .await,
                    Ok(Ok(()))
                )
            }
            Err(_) => false,
        }
    }

    pub(crate) async fn admit(self: &Arc<Self>, request: BackendPrompt) -> Result<BackendTurn> {
        let _admitting = match crate::sim::mutated(crate::sim::Mutation::AdmissionUnguarded) {
            true => None,
            false => Some(self.admissions.admit().await),
        };
        if self.life() != OPEN {
            return Err(stopped());
        }
        if !request.carried_steers.is_empty() && self.config.durable.is_none() {
            return Err(NanocodeError::UnsupportedCapability {
                capability: "carried_steers",
            });
        }
        let automatic = request.request_id.is_none();
        let (id, pending) = match &self.config.durable {
            None => (
                request
                    .request_id
                    .clone()
                    .unwrap_or_else(|| format!("{}-{}", self.config.session, request.key.0)),
                false,
            ),
            Some(owner) => {
                let (id, admission) = match &request.request_id {
                    Some(id) => (
                        id.clone(),
                        owner
                            .admit_typed::<_, Value, Value>(id.clone(), &request.prompt)
                            .await
                            .map_err(agent_error)?,
                    ),
                    None => owner
                        .admit_automatic_typed::<_, Value, Value>(
                            candidate_id("turn"),
                            &request.prompt,
                        )
                        .await
                        .map_err(agent_error)?
                        .into_parts(),
                };
                let events = request.events.clone().with_turn_id(id.clone());
                let terminal = match admission {
                    Admission::Accepted if self.resumes(&id).await? => {
                        return self.enqueue(request, id, true, automatic, events).await;
                    }
                    Admission::Accepted => None,
                    Admission::Pending => {
                        return self.enqueue(request, id, true, automatic, events).await;
                    }
                    Admission::Completed { .. }
                        if crate::sim::mutated(crate::sim::Mutation::ReplayReruns) =>
                    {
                        None
                    }
                    Admission::Completed { output, checkpoint } => {
                        let checkpoint = checkpoint.filter(|_| !self.facts_only());
                        Some(self.replay(owner, &id, output, checkpoint).await)
                    }
                    Admission::Failed { error, .. } => {
                        Some(Err(NanocodeError::ReplayedExecutionFailed(error)))
                    }
                    Admission::Cancelled => Some(Err(NanocodeError::TurnCancelled)),
                };
                if let Some(result) = terminal {
                    self.emit_finished(&events, &result, None, true, 0);
                    return Ok(BackendTurn {
                        request_id: Some(id),
                        result: Box::pin(async move { result }),
                    });
                }
                (id, false)
            }
        };
        let events = request.events.clone().with_turn_id(id.clone());
        self.enqueue(request, id, pending, automatic, events).await
    }

    async fn enqueue(
        self: &Arc<Self>,
        request: BackendPrompt,
        id: String,
        pending: bool,
        automatic: bool,
        events: AgentEventPublisher,
    ) -> Result<BackendTurn> {
        let mut carried = Vec::new();
        if let (Some(owner), Some(facts)) = (&self.config.durable, &self.config.facts)
            && facts.keeps_only_facts()
            && !request.carried_steers.is_empty()
        {
            match crate::steers::carried(facts, &request.carried_steers).await {
                Ok(steers) => carried = steers,
                Err(error) => {
                    self.retire(owner, &id).await;
                    return Err(error);
                }
            }
        } else if let Some(owner) = &self.config.durable
            && !request.carried_steers.is_empty()
        {
            if crate::sim::mutated(crate::sim::Mutation::CarryBeforeAttempt) {
                let steers = request
                    .carried_steers
                    .iter()
                    .map(|(message, prompt)| (message.clone(), prompt.clone(), prompt.clone()))
                    .collect::<Vec<_>>();
                if let Err(error) = owner.carry_steers(id.clone(), &steers).await {
                    self.retire(owner, &id).await;
                    return Err(agent_error(error));
                }
            } else {
                carried = request.carried_steers.clone();
            }
        }
        let cancel = Signal::new();
        if request.cancel_on_admission {
            cancel.fire();
        }
        let turn = Arc::new(Turn {
            settling_compaction: AtomicBool::new(false),
            key: request.key.0,
            id: id.clone(),
            host_context: self
                .config
                .host_context
                .clone()
                .unwrap_or_else(|| Arc::from(id.as_str())),
            pending,
            automatic,
            cancel,
            stop: Signal::new(),
            started: AtomicBool::new(false),
            accepting: AtomicBool::new(!request.cancel_on_admission),
            ending: AtomicBool::new(false),
            calls: AtomicU32::new(0),
            steered: AtomicU32::new(0),
            spent: Atom::default(),
            recovered: Atom::default(),
            steers: Atom::default(),
            preempt: nanocode_sync::watch::Sender::new(0),
            cut: nanocode_sync::watch::Sender::new(0),
            carried,
            begun: request.begun,
            opened: Signal::new(),
            settled: Signal::new(),
            events: events.clone(),
        });
        if crate::sim::mutated(crate::sim::Mutation::QueuedPromptWritten) {
            turn.open().await?;
        }
        let queued = self.turns.update(|turns| {
            let queued = !turns.is_empty();
            turns.insert(turn.key, Arc::clone(&turn));
            queued
        });
        self.persistence_ready.notify_waiters();
        emit(
            &events,
            AgentEventKind::InputAccepted,
            json!({
                "session_id": self.config.session,
                "turn_id": id,
                "item_id": format!("{id}:prompt"),
                "kind": "prompt",
                "request_id": request.request_id.as_deref().or(self.config.durable.as_ref().map(|_| id.as_str())),
                "input": request.prompt.instruction,
            }),
        );
        let (sender, receiver) = nanocode_sync::oneshot::channel();
        let inner = Arc::clone(self);
        let job_turn = Arc::clone(&turn);
        let prompt = request.prompt;
        let job: crate::driver::Job = Box::new(move || {
            Box::pin(async move {
                let result = inner.run_turn(&job_turn, &prompt).await;
                inner.turns.update(|turns| {
                    turns.remove(&job_turn.key);
                });
                job_turn.opened.fire();
                job_turn.settled.fire();
                inner.persistence_ready.notify_waiters();
                drop(sender.send(result));
            })
        });
        if self.jobs.send(job).is_err() {
            self.turns.update(|turns| {
                turns.remove(&turn.key);
            });
            if let Some(owner) = &self.config.durable {
                let _ = owner.release_claim(id).await;
            }
            self.persistence_ready.notify_waiters();
            return Err(stopped());
        }
        if !queued {
            turn.opened.wait().await;
        }
        Ok(BackendTurn {
            request_id: Some(id),
            result: Box::pin(
                async move { receiver.await.unwrap_or(Err(NanocodeError::TurnStopped)) },
            ),
        })
    }

    async fn run_turn(self: &Arc<Self>, turn: &Turn, prompt: &Prompt) -> Result<TurnResult> {
        let started = nanocode_platform::now();
        let result = self
            .origin(Some(Arc::clone(&turn.host_context)))
            .scope(self.attempt(turn, prompt))
            .await;
        let nanos =
            u64::try_from(nanocode_platform::elapsed(started).as_nanos()).unwrap_or(u64::MAX);
        let stopped_usage = turn.stopped_usage(&self.profile.get().model);
        self.emit_finished(&turn.events, &result, stopped_usage, false, nanos);
        result
    }

    async fn attempt(self: &Arc<Self>, turn: &Turn, prompt: &Prompt) -> Result<TurnResult> {
        let Some(owner) = &self.config.durable else {
            if turn.cancel.is_fired() {
                return Err(NanocodeError::TurnCancelled);
            }
            if self.life() != OPEN {
                return Err(NanocodeError::TurnStopped);
            }
            turn.open().await?;
            turn.started.store(true, Ordering::SeqCst);
            self.config.nano.begin_turn();
            self.emit_started(turn, prompt);
            let ended = self.run(turn, prompt, self.settled_state()).await;
            return self.settle_local(turn, ended).await;
        };
        if turn.cancel.is_fired() {
            if crate::sim::mutated(crate::sim::Mutation::CancelAdmissionSkipsAttempt) {
                self.retire(owner, &turn.id).await;
                return Err(NanocodeError::TurnCancelled);
            }
            if !(turn.pending && self.facts_only()) && self.cancel_unstarted(owner, &turn.id).await
            {
                return Err(NanocodeError::TurnCancelled);
            }
        }
        if self.life() != OPEN {
            let _ = owner.release_claim(turn.id.clone()).await;
            return Err(match self.life() {
                STOPPED => NanocodeError::ExecutionPolicyOwnerStopped,
                _ => NanocodeError::TurnStopped,
            });
        }
        if let Err(error) = owner.begin_attempt(turn.id.clone()).await {
            let error = agent_error(error);
            match turn.automatic {
                true => self.retire(owner, &turn.id).await,
                false => {
                    let _ = owner.release_claim(turn.id.clone()).await;
                }
            }
            return Err(error);
        }
        if let Err(error) = turn.open().await {
            let _ = owner.release_claim(turn.id.clone()).await;
            return Err(error);
        }
        if !turn.carried.is_empty() && !turn.cancel.is_fired() {
            let accepted = match self.facts_only() {
                true => crate::steers::accept(owner, &turn.id, &turn.carried).await,
                false => {
                    let steers = turn
                        .carried
                        .iter()
                        .map(|(message, prompt)| (message.clone(), prompt.clone(), prompt.clone()))
                        .collect::<Vec<_>>();
                    owner
                        .carry_steers(turn.id.clone(), &steers)
                        .await
                        .map(drop)
                        .map_err(agent_error)
                }
            };
            if let Err(error) = accepted {
                self.stop();
                return Err(recovery_error(error));
            }
        }
        let closed = match turn.pending {
            true => Ok(()),
            false => self.close_folded_round().await,
        };
        if let Err(error) = closed {
            self.stop();
            return Err(recovery_error(error));
        }
        let state = match self.resumed(owner, turn, prompt).await {
            Ok(state) => state,
            Err(error) => {
                self.stop();
                return Err(recovery_error(error));
            }
        };
        if turn.cancel.is_fired() {
            self.save(&state);
            return self.settle(owner, turn, Ended::Cancelled).await;
        }
        if !crate::sim::mutated(crate::sim::Mutation::SteerBoundaryPerProcess) {
            let started = match owner.model_calls_started(turn.id.clone()).await {
                Ok(started) => started,
                Err(error) => {
                    self.stop();
                    return Err(recovery_error(agent_error(error)));
                }
            };
            let calls = match state.operation.as_deref() == Some(turn.id.as_str()) {
                true => state.progress.calls.max(started),
                false => started,
            };
            turn.calls.store(calls, Ordering::SeqCst);
        }
        turn.started.store(true, Ordering::SeqCst);
        self.config.nano.begin_turn();
        self.emit_started(turn, prompt);
        let ended = self.run(turn, prompt, state).await;
        self.settle(owner, turn, ended).await
    }

    pub(crate) fn settled_state(&self) -> State {
        State::clone(&self.settled.get())
    }

    async fn resumed(&self, owner: &DurableOwner, turn: &Turn, prompt: &Prompt) -> Result<State> {
        if !turn.pending {
            return Ok(self.settled_state());
        }
        if self.facts_only() {
            return self.facts_resumed(turn, prompt).await;
        }
        match owner
            .continuation(turn.id.clone())
            .await
            .map_err(agent_error)?
        {
            Some(continuation) => {
                let payload = owner
                    .load_payload(continuation)
                    .await
                    .map_err(agent_error)?
                    .decode::<Value>()
                    .map_err(agent_error)?;
                let (payload, pages) = crate::pages::hydrate(
                    nanocode_durability::PayloadReader::from(owner),
                    payload,
                    &mut std::collections::HashSet::new(),
                )
                .await
                .map_err(agent_error)?;
                let state = self.restore_state(&payload)?;
                self.keep_pages(pages);
                Ok(state)
            }
            None => Ok(self.settled_state()),
        }
    }

    fn emit_started(&self, turn: &Turn, prompt: &Prompt) {
        let (model, effort) = self.labels();
        emit(
            &turn.events,
            AgentEventKind::RunStarted,
            json!({
                "mode": ORCHESTRATION,
                "model": model,
                "reasoning_mode": "standard",
                "effort": effort,
                "transport": TRANSPORT,
                "orchestration": ORCHESTRATION,
                "websocket_url": "",
                "workspace": self.config.workspace,
                "instruction_bytes": prompt.text_bytes(),
            }),
        );
    }

    async fn run(self: &Arc<Self>, turn: &Turn, prompt: &Prompt, state: State) -> Ended {
        let work = Box::pin(self.turn(state, prompt, turn, &turn.id));
        let signals = Box::pin(select(
            Box::pin(turn.cancel.wait()),
            Box::pin(turn.stop.wait()),
        ));
        let ended = if turn.events.attempt_gate().is_some() {
            match select(signals, work).await {
                Either::Left(signal) => Either::Right(signal),
                Either::Right(result) => Either::Left(result),
            }
        } else {
            select(work, signals).await
        };
        match ended {
            Either::Left((Err(NanocodeError::TurnCancelled), _))
                if turn.stop.is_fired() || self.life() != OPEN =>
            {
                Ended::Stopped
            }
            Either::Left((Err(NanocodeError::TurnCancelled), _)) if turn.cancel.is_fired() => {
                Ended::Cancelled
            }
            Either::Left((Err(NanocodeError::InvalidAttemptState { .. }), _))
                if turn.events.attempt_gate().is_some()
                    && (turn.stop.is_fired() || self.life() != OPEN) =>
            {
                Ended::Stopped
            }
            Either::Left((Err(NanocodeError::InvalidAttemptState { .. }), _))
                if turn.events.attempt_gate().is_some() && turn.cancel.is_fired() =>
            {
                Ended::Cancelled
            }
            Either::Left((result, _)) => Ended::Finished(result),
            Either::Right((signal, work)) => {
                if turn.settling_compaction.load(Ordering::Acquire)
                    && let Err(error) = work.await
                    && !matches!(error, NanocodeError::TurnCancelled)
                {
                    return Ended::Finished(Err(error));
                }
                if matches!(signal, Either::Left(_)) && self.life() == OPEN {
                    Ended::Cancelled
                } else {
                    Ended::Stopped
                }
            }
        }
    }

    fn keep_turn(&self, turn: &Turn, state: State) {
        self.compactor
            .turn_ended(&turn.id, crate::compaction::items(&state.contents));
        self.save(&state);
        self.settled.set(state);
    }

    async fn settle_local(&self, turn: &Turn, ended: Ended) -> Result<TurnResult> {
        let mut state = self.load();
        match ended {
            Ended::Finished(Ok(done)) => {
                state.settle();
                self.keep_turn(turn, state);
                Ok(TurnResult {
                    boundary: Some(self.boundary()),
                    ..done
                })
            }
            Ended::Finished(Err(error)) => {
                state.close_calls([]);
                state.settle();
                self.keep_turn(turn, state);
                Err(error)
            }
            Ended::Cancelled | Ended::Stopped => {
                if matches!(ended, Ended::Cancelled) {
                    self.config.nano.cancel_turn().await;
                }
                state.close_calls([]);
                state.settle();
                self.keep_turn(turn, state);
                Err(match ended {
                    Ended::Cancelled => NanocodeError::TurnCancelled,
                    _ => NanocodeError::TurnStopped,
                })
            }
        }
    }

    async fn interrupt_calls(&self, state: &mut State, id: &str) -> Result<()> {
        let results = self
            .abandon_calls(state.open_ids(id))
            .await
            .map_err(|error| {
                self.stop();
                recovery_error(error)
            })?;
        state.close_calls(results);
        state.settle();
        Ok(())
    }

    async fn settle(&self, owner: &DurableOwner, turn: &Turn, ended: Ended) -> Result<TurnResult> {
        let id = turn.id.clone();
        let mut state = self.load();
        let (written, keep) = match ended {
            Ended::Finished(Err(error)) if error.execution_policy_disposition().is_some() => {
                self.stop();
                return Err(reopen(error));
            }
            Ended::Stopped => {
                return match owner.release_claim(id).await {
                    Ok(()) => Err(NanocodeError::TurnStopped),
                    Err(error) => {
                        self.stop();
                        Err(reopen(agent_error(error)))
                    }
                };
            }
            Ended::Finished(Err(NanocodeError::TurnStopped)) => {
                self.save(&self.settled_state());
                let written = owner
                    .fail_attempt(id.clone(), NanocodeError::TurnStopped.to_string())
                    .await;
                (written.map(|()| Err(NanocodeError::TurnStopped)), false)
            }
            Ended::Finished(Err(NanocodeError::Response(error))) if error.retryable() => {
                let message = error.to_string();
                self.save(&self.settled_state());
                let written = owner.fail_attempt(id.clone(), message).await;
                (written.map(|()| Err(NanocodeError::Response(error))), false)
            }
            Ended::Finished(Ok(done)) => {
                state.settle();
                let output = json!({"final_message": done.final_message, "usage": done.usage});
                let written = self
                    .write(&state, |payload| {
                        owner.complete(id.clone(), payload, &output)
                    })
                    .await?;
                (written.map(|()| Ok(done)), true)
            }
            Ended::Cancelled => {
                self.config.nano.cancel_turn().await;
                if let Err(error) = self.bind_placed_steers(owner, &id, &state).await {
                    return Err(self.recover_failure(owner, id, error).await);
                }
                self.interrupt_calls(&mut state, &id).await?;
                if self.facts_only()
                    && turn.steered.load(Ordering::SeqCst) != 0
                    && let Err(error) = self.sync_facts(&id, &state.contents).await
                {
                    return Err(self.recover_failure(owner, id, error).await);
                }
                let written = self
                    .write(&state, |payload| owner.cancel(id.clone(), Some(payload)))
                    .await?;
                (written.map(|()| Err(NanocodeError::TurnCancelled)), true)
            }
            Ended::Finished(Err(error)) => {
                self.interrupt_calls(&mut state, &id).await?;
                let message = error.to_string();
                let written = self
                    .write(&state, |payload| owner.fail(id.clone(), payload, message))
                    .await?;
                (written.map(|()| Err(error)), true)
            }
        };
        match written {
            Ok(result) => {
                if keep {
                    self.keep_turn(turn, state);
                }
                result.map(|done| TurnResult {
                    boundary: Some(self.boundary()),
                    ..done
                })
            }
            Err(error) => Err(self.recover_failure(owner, id, agent_error(error)).await),
        }
    }

    async fn bind_placed_steers(
        &self,
        owner: &DurableOwner,
        id: &str,
        state: &State,
    ) -> Result<()> {
        if state.progress.steers.is_empty() {
            return Ok(());
        }
        let binds_retired = crate::sim::mutated(crate::sim::Mutation::CancelBindsRetiredSteers);
        let unbound: std::collections::HashSet<u32> = owner
            .retained_steers(id.to_owned())
            .await
            .map_err(agent_error)?
            .into_iter()
            .filter(|steer| steer.state.model_call_index.is_none())
            .map(|steer| steer.index)
            .collect();
        for &(index, call) in &state.progress.steers {
            if unbound.contains(&index) || binds_retired {
                owner
                    .bind_steer(id.to_owned(), index, call)
                    .await
                    .map_err(agent_error)?;
            }
        }
        Ok(())
    }

    async fn recover_failure(
        &self,
        owner: &DurableOwner,
        id: String,
        error: NanocodeError,
    ) -> NanocodeError {
        if matches!(
            error.execution_policy_disposition(),
            Some(ExecutionPolicyDisposition::Reopen | ExecutionPolicyDisposition::Fatal)
        ) {
            self.stop();
            return error;
        }
        let recovered = match owner.recover_failure(id).await {
            Ok(Some(OperationStatus::Failed { error, .. })) => {
                NanocodeError::ReplayedExecutionFailed(error)
            }
            Ok(Some(OperationStatus::Cancelled { .. })) => NanocodeError::TurnCancelled,
            Ok(Some(OperationStatus::Pending | OperationStatus::Completed { .. })) => {
                NanocodeError::execution_policy_with_disposition(
                    "durable operation recovery",
                    ExecutionPolicyDisposition::Retry,
                    error,
                )
            }
            Ok(None) => error,
            Err(error) => agent_error(error),
        };
        self.stop();
        reopen(recovered)
    }

    pub(crate) async fn route(
        self: &Arc<Self>,
        request: BackendPrompt,
    ) -> Result<BackendPromptRoute> {
        if self.life() != OPEN {
            return Err(stopped());
        }
        let unfinished = match (&self.config.durable, &request.request_id) {
            (Some(owner), Some(id)) => {
                if owner
                    .identified_steer_accepted(id.clone(), &request.prompt)
                    .await
                    .map_err(agent_error)?
                {
                    return Ok(BackendPromptRoute::Steered);
                }
                owner
                    .unfinished_operation(id.clone())
                    .await
                    .map_err(agent_error)?
            }
            _ => false,
        };
        let running = self
            .turns
            .get()
            .values()
            .find(|turn| {
                turn.accepting.load(Ordering::SeqCst) && turn.started.load(Ordering::SeqCst)
            })
            .map(|turn| turn.key);
        if !unfinished && let Some(key) = running {
            match self
                .steer(
                    key,
                    request.request_id.clone(),
                    request.prompt.clone(),
                    SteerPriority::Next,
                )
                .await
            {
                Ok(()) => return Ok(BackendPromptRoute::Steered),
                Err(NanocodeError::TurnNotSteerable) => {}
                Err(error) => return Err(error),
            }
        }
        let turn = self.admit(request).await?;
        Ok(BackendPromptRoute::Started(turn))
    }

    fn running(&self, key: u64) -> Result<Arc<Turn>> {
        self.turns
            .get()
            .get(&key)
            .filter(|turn| {
                turn.accepting.load(Ordering::SeqCst) && turn.started.load(Ordering::SeqCst)
            })
            .cloned()
            .ok_or(NanocodeError::TurnNotSteerable)
    }

    pub(crate) async fn steer(
        self: &Arc<Self>,
        key: u64,
        id: Option<String>,
        prompt: Prompt,
        priority: SteerPriority,
    ) -> Result<()> {
        if crate::sim::mutated(crate::sim::Mutation::SteerOrderBroken) {
            return self.steer_now(key, id, prompt, priority).await;
        }
        let (sender, receiver) = nanocode_sync::oneshot::channel();
        let inner = Arc::clone(self);
        let job: crate::driver::Job = Box::new(move || {
            Box::pin(async move {
                drop(sender.send(inner.steer_now(key, id, prompt, priority).await));
            })
        });
        if self.steer_jobs.send(job).is_err() {
            return Err(stopped());
        }
        receiver.await.unwrap_or_else(|_| Err(stopped()))
    }

    async fn steer_now(
        &self,
        key: u64,
        id: Option<String>,
        prompt: Prompt,
        priority: SteerPriority,
    ) -> Result<()> {
        let turn = self.running(key)?;
        let priority = match priority {
            SteerPriority::Now if crate::sim::mutated(crate::sim::Mutation::NowWaits) => {
                SteerPriority::Next
            }
            priority => priority,
        };
        let accepted = nanocode_platform::now();
        let (due, cuts) = match priority {
            SteerPriority::Now => (
                Some(accepted),
                !crate::sim::mutated(crate::sim::Mutation::NowKeepsOutput),
            ),
            SteerPriority::NextWithin(after)
                if !crate::sim::mutated(crate::sim::Mutation::SteerDeadlineIgnored) =>
            {
                (accepted.checked_add(after), false)
            }
            SteerPriority::NextWithin(_) | SteerPriority::Next => (None, false),
        };
        let (index, after) = match &self.config.durable {
            Some(owner) => {
                let after = turn.calls.load(Ordering::SeqCst);
                let racy = crate::sim::mutated(crate::sim::Mutation::SteerBoundaryPerProcess)
                    || crate::sim::mutated(crate::sim::Mutation::SteerBoundaryRaces);
                let accepted = match (racy, &id) {
                    (true, Some(message)) => {
                        if crate::sim::mutated(crate::sim::Mutation::SteerBoundaryRaces) {
                            nanocode_platform::sleep(std::time::Duration::from_millis(20)).await;
                        }
                        owner
                            .accept_identified_steer(
                                turn.id.clone(),
                                message.clone(),
                                after,
                                &prompt,
                                &prompt,
                            )
                            .await
                            .map(|index| index.map(|index| (index, after)))
                    }
                    (true, None) => {
                        if crate::sim::mutated(crate::sim::Mutation::SteerBoundaryRaces) {
                            nanocode_platform::sleep(std::time::Duration::from_millis(20)).await;
                        }
                        owner
                            .accept_steer(turn.id.clone(), after, &prompt, None)
                            .await
                            .map(|index| index.map(|index| (index, after)))
                    }
                    (false, Some(message)) => {
                        owner
                            .accept_identified_steer_at(
                                turn.id.clone(),
                                message.clone(),
                                after,
                                &prompt,
                                &prompt,
                            )
                            .await
                    }
                    (false, None) => {
                        owner
                            .accept_steer_at(turn.id.clone(), after, &prompt, None)
                            .await
                    }
                };
                match accepted.map_err(agent_error)? {
                    Some((index, boundary)) => (Some(index), Some(boundary)),
                    None => return Ok(()),
                }
            }
            None => (None, None),
        };
        let steer = Steer {
            index,
            after,
            bound: None,
            id: id.clone(),
            prompt: prompt.clone(),
            due,
            cuts,
        };
        if crate::sim::mutated(crate::sim::Mutation::SteerOrderBroken) && index == Some(1) {
            nanocode_platform::sleep(std::time::Duration::from_millis(20)).await;
        }
        turn.steers.update(|steers| steers.push(steer.clone()));
        std::sync::atomic::fence(Ordering::SeqCst);
        if !turn.accepting.load(Ordering::SeqCst) && self.take_steer(&turn, index, id.as_deref()) {
            if let (Some(owner), Some(index)) = (&self.config.durable, index) {
                owner
                    .withdraw_steer(turn.id.clone(), index)
                    .await
                    .map_err(agent_error)?;
            }
            return Err(NanocodeError::TurnNotSteerable);
        }
        turn.preempt
            .send_modify(|generation| *generation = generation.wrapping_add(1));
        if cuts {
            turn.cut
                .send_modify(|generation| *generation = generation.wrapping_add(1));
        }
        let item = id
            .clone()
            .unwrap_or_else(|| nanocode_platform::uuid_v7().to_string());
        emit(
            &turn.events,
            AgentEventKind::InputAccepted,
            json!({
                "session_id": self.config.session,
                "turn_id": turn.id,
                "item_id": format!("{}:steer:{item}", turn.id),
                "kind": "steer",
                "request_id": id,
                "input": prompt.instruction,
            }),
        );
        Ok(())
    }

    fn take_steer(&self, turn: &Turn, index: Option<u32>, id: Option<&str>) -> bool {
        turn.steers.update(|steers| {
            let found = steers
                .iter()
                .position(|steer| steer.index == index && steer.id.as_deref() == id);
            found.map(|position| steers.remove(position)).is_some()
        })
    }

    pub(crate) async fn withdraw_steer(self: &Arc<Self>, key: u64, id: &str) -> Result<bool> {
        if crate::sim::mutated(crate::sim::Mutation::SteerOrderBroken) {
            return self.withdraw_steer_now(key, id).await;
        }
        let (sender, receiver) = nanocode_sync::oneshot::channel();
        let inner = Arc::clone(self);
        let id = id.to_owned();
        let job: crate::driver::Job = Box::new(move || {
            Box::pin(async move {
                drop(sender.send(inner.withdraw_steer_now(key, &id).await));
            })
        });
        if self.steer_jobs.send(job).is_err() {
            return Err(stopped());
        }
        receiver.await.unwrap_or(Ok(false))
    }

    async fn withdraw_steer_now(&self, key: u64, id: &str) -> Result<bool> {
        let Some(turn) = self.turns.get().get(&key).cloned() else {
            return Ok(false);
        };
        let removed = turn.steers.try_update(|steers| {
            let position = steers
                .iter()
                .position(|steer| steer.id.as_deref() == Some(id))?;
            let steer = &steers[position];
            if steer.bound.is_some()
                || (steer.index.is_some() && steers.iter().any(|other| other.index > steer.index))
            {
                return None;
            }
            Some(steers.remove(position))
        });
        let Some(steer) = removed else {
            return Ok(false);
        };
        if let (Some(owner), Some(index)) = (&self.config.durable, steer.index) {
            owner
                .withdraw_steer(turn.id.clone(), index)
                .await
                .map_err(agent_error)?;
        }
        Ok(true)
    }

    pub(crate) async fn retain_steers(&self, state: &mut State, turn: &Turn) -> Result<()> {
        let unplaced = self.unplaced.take().unwrap_or_default();
        let Some(owner) = &self.config.durable else {
            for (id, input) in unplaced {
                let prompt: Prompt = serde_json::from_str(&input).map_err(invalid_checkpoint)?;
                turn.steers.update(|steers| {
                    steers.push(Steer {
                        index: None,
                        after: None,
                        bound: None,
                        id: Some(id.clone()),
                        prompt: prompt.clone(),
                        due: None,
                        cuts: false,
                    });
                });
            }
            return Ok(());
        };
        let retained = owner
            .retained_steers(turn.id.clone())
            .await
            .map_err(agent_error)?;
        let retained_ids: std::collections::HashSet<&str> = retained
            .iter()
            .filter_map(|steer| steer.state.message_id.as_deref())
            .collect();
        for (id, input) in &unplaced {
            if retained_ids.contains(id.as_str()) {
                continue;
            }
            let prompt: Prompt = serde_json::from_str(input).map_err(invalid_checkpoint)?;
            turn.steers.update(|steers| {
                steers.push(Steer {
                    index: None,
                    after: None,
                    bound: None,
                    id: Some(id.clone()),
                    prompt: prompt.clone(),
                    due: None,
                    cuts: false,
                });
            });
        }
        let allow_duplicates = crate::sim::mutated(crate::sim::Mutation::SteerRetainDuplicates);
        for steer in retained {
            if let Some((index, call)) = state
                .progress
                .steers
                .iter()
                .copied()
                .find(|(index, _)| *index == steer.index)
            {
                if steer.state.model_call_index.is_none() {
                    owner
                        .bind_steer(turn.id.clone(), index, call)
                        .await
                        .map_err(agent_error)?;
                }
                continue;
            }
            if let Some(bound) = steer.state.model_call_index {
                if bound <= state.progress.calls {
                    continue;
                }
                if let Some(facts) = self
                    .config
                    .facts
                    .as_ref()
                    .filter(|facts| facts.keeps_only_facts())
                    && let Some(id) = &steer.state.message_id
                    && matches!(
                        crate::steers::held(facts, id).await?,
                        Some(crate::steers::Held::Placed(_))
                    )
                {
                    continue;
                }
            }
            let prompt: Prompt = owner
                .load_payload(steer.state.input.clone())
                .await
                .map_err(agent_error)?
                .decode()
                .map_err(agent_error)
                .map_err(recovery_error)?;
            if steer.state.model_call_index.is_some()
                && steer.state.message_id.is_none()
                && self.facts_only()
                && trailing_request_present(&state.contents, &prompt_text(&prompt.instruction))
            {
                continue;
            }
            turn.steers.update(|steers| {
                if !allow_duplicates
                    && steers
                        .iter()
                        .any(|existing| existing.index == Some(steer.index))
                {
                    return;
                }
                steers.push(Steer {
                    index: Some(steer.index),
                    after: Some(steer.state.accepted_after_model_call_index),
                    bound: steer.state.model_call_index,
                    id: steer.state.message_id.clone(),
                    prompt: prompt.clone(),
                    due: None,
                    cuts: false,
                });
            });
        }
        Ok(())
    }

    pub(crate) async fn inject_steers(
        &self,
        state: &mut State,
        turn: &Turn,
        call: u32,
        only_bound: bool,
    ) -> Result<Vec<Steer>> {
        let ordered = !crate::sim::mutated(crate::sim::Mutation::SteerOrderBroken);
        let steers = turn.steers.update(|pending| {
            if ordered {
                pending.sort_by_key(|steer| steer.index.unwrap_or(u32::MAX));
            }
            let mut ready = Vec::new();
            let mut deferred = Vec::new();
            let mut blocked = false;
            for steer in std::mem::take(pending) {
                if steer.index.is_none() {
                    if !only_bound && steer.after.is_none_or(|after| after < call) {
                        ready.push(steer);
                    } else {
                        deferred.push(steer);
                    }
                    continue;
                }
                if blocked && ordered {
                    deferred.push(steer);
                    continue;
                }
                let eligible = match steer.bound {
                    Some(bound) => bound == call,
                    None => !only_bound && steer.after.is_none_or(|after| after < call),
                };
                if eligible {
                    ready.push(steer);
                } else {
                    blocked = true;
                    deferred.push(steer);
                }
            }
            *pending = deferred;
            ready
        });
        let notices = match only_bound {
            true => Vec::new(),
            false => self.notices.update(std::mem::take),
        };
        if steers.is_empty() && notices.is_empty() {
            return Ok(Vec::new());
        }
        struct Restore<'a> {
            turn: &'a Turn,
            notices_queue: &'a nanocode_sync::Atom<Vec<String>>,
            pending: Option<(Vec<Steer>, Vec<String>)>,
        }
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                let Some((steers, notices)) = self.pending.take() else {
                    return;
                };
                if !steers.is_empty() {
                    let mut restored = Some(steers);
                    self.turn.steers.update(|queue| {
                        if let Some(mut prefix) = restored.take() {
                            prefix.append(queue);
                            *queue = prefix;
                        }
                    });
                }
                if !notices.is_empty() {
                    let mut restored = Some(notices);
                    self.notices_queue.update(|queue| {
                        if let Some(mut prefix) = restored.take() {
                            prefix.append(queue);
                            *queue = prefix;
                        }
                    });
                }
            }
        }
        let mut guard = Restore {
            turn,
            notices_queue: &self.notices,
            pending: Some((steers, notices)),
        };
        let mut prepared =
            Vec::with_capacity(guard.pending.as_ref().map_or(0, |(steers, _)| steers.len()));
        if let Some((steers, _)) = guard.pending.as_ref() {
            for steer in steers {
                prepared.push(
                    crate::images::store_prompt_parts(
                        &self.config.images,
                        &steer.prompt.instruction,
                    )
                    .await?,
                );
            }
        }
        if self.facts_only()
            && let Some((steers, _)) = &guard.pending
        {
            for steer in steers {
                if let Some(id) = &steer.id {
                    self.fact_steer(
                        &turn.id,
                        id,
                        steer.after.unwrap_or(state.progress.calls),
                        &steer.prompt,
                    )
                    .await?;
                }
            }
        }
        let (steers, notices) = guard.pending.take().unwrap_or_default();
        if !steers.is_empty() {
            self.config.nano.settle_preempt();
        }
        let mut parts = notices.into_iter().map(Part::text).collect::<Vec<_>>();
        for (steer, (text, attachments)) in steers.iter().zip(prepared) {
            if let Some(revision) = steer.prompt.instruction_revision()
                && !crate::sim::mutated(crate::sim::Mutation::SteerRevisionIgnored)
            {
                state.progress.instruction_revision = Some(revision);
            }
            if let Some(notice) = steer.prompt.words_before_tools() {
                state.progress.words_before_tools = Some(notice.to_owned());
            }
            state.requests.push(text.clone());
            parts.push(Part::text(crate::prompts::user_request(
                &text,
                &nanocode_backend_antigravity_tools::local_timestamp(Self::now()),
                None,
            )));
            parts.extend(attachments);
            if let Some(index) = steer.index {
                state.progress.steers.push((index, call));
            }
        }
        state.step += 1;
        match Arc::make_mut(&mut state.contents).last_mut() {
            Some(last)
                if last.role == "user"
                    && (last
                        .parts
                        .iter()
                        .all(|part| part.function_response.is_none())
                        || crate::sim::mutated(crate::sim::Mutation::SteerJoinsResponses)) =>
            {
                if let Some(transcript) = state.transcript.as_mut() {
                    transcript.push(Content::user(parts.clone()));
                }
                last.parts_mut().extend(parts);
            }
            _ => state.push(Content::user(parts)),
        }
        self.save(state);
        for _ in &steers {
            turn.steered.fetch_add(1, Ordering::SeqCst);
        }
        if self.facts_only() {
            self.bind_steers(turn, &steers, call).await?;
        }
        Ok(steers)
    }

    pub(crate) fn report_steers(turn: &Turn, steers: &[Steer]) {
        let placed = turn.steered.load(Ordering::SeqCst);
        let before = steers.iter().fold(placed, |placed, _| placed - 1);
        for (steer, steered) in steers.iter().zip(before + 1..) {
            let mut data = json!({
                "steer_index": steer.index.unwrap_or(steered),
                "instruction_bytes": steer.prompt.text_bytes(),
            });
            if let Some(id) = &steer.id {
                data["message_id"] = json!(id);
            }
            if !crate::sim::mutated(crate::sim::Mutation::RunSteeredMissing) {
                emit(&turn.events, AgentEventKind::RunSteered, data);
            }
        }
    }

    pub(crate) async fn bind_steers(&self, turn: &Turn, steers: &[Steer], call: u32) -> Result<()> {
        let Some(owner) = &self.config.durable else {
            return Ok(());
        };
        let mut range: Option<(u32, u32)> = None;
        for steer in steers {
            let Some(index) = steer.index.filter(|_| steer.bound != Some(call)) else {
                continue;
            };
            match &mut range {
                Some((_, end)) if index == *end + 1 => *end = index,
                Some((start, end)) => {
                    owner
                        .bind_steers(turn.id.clone(), *start..=*end, call)
                        .await
                        .map_err(agent_error)?;
                    range = Some((index, index));
                }
                None => range = Some((index, index)),
            }
        }
        if let Some((start, end)) = range {
            owner
                .bind_steers(turn.id.clone(), start..=end, call)
                .await
                .map_err(agent_error)?;
        }
        Ok(())
    }

    pub(crate) async fn cancel(&self, key: u64) -> Result<()> {
        let turn = self
            .turns
            .get()
            .get(&key)
            .cloned()
            .ok_or(NanocodeError::TurnNotCancellable)?;
        turn.accepting.store(false, Ordering::SeqCst);
        turn.cancel.fire();
        if let Some(gate) = turn.events.attempt_gate() {
            gate.invalidate();
        }
        if self.config.durable.is_some() {
            turn.settled.wait().await;
            if self.life() == STOPPED {
                return Err(NanocodeError::ExecutionPolicyOwnerStopped);
            }
        }
        Ok(())
    }

    pub(crate) fn end_after_tools(&self, key: u64) {
        if let Some(turn) = self.turns.get().get(&key) {
            turn.accepting.store(false, Ordering::SeqCst);
            turn.ending.store(true, Ordering::SeqCst);
        }
    }

    pub(crate) fn ends_after_tools(state: &State, turn: &Turn) -> bool {
        state.progress.calls != 0
            && turn.ending.load(Ordering::SeqCst)
            && !crate::sim::mutated(crate::sim::Mutation::EndAfterToolsIgnored)
            && !(crate::sim::mutated(crate::sim::Mutation::EndAfterToolsKeepsSteers)
                && !turn.steers.get().is_empty())
    }

    async fn between_steers<T: Send + 'static>(
        &self,
        turn: &Turn,
        look: impl FnOnce(&Turn) -> T + Send + 'static,
    ) -> Result<T> {
        let active = self
            .turns
            .get()
            .get(&turn.key)
            .cloned()
            .ok_or_else(stopped)?;
        let (sender, receiver) = nanocode_sync::oneshot::channel();
        let job: crate::driver::Job = Box::new(move || {
            Box::pin(async move {
                drop(sender.send(look(&active)));
            })
        });
        self.steer_jobs.send(job).map_err(|_| stopped())?;
        receiver.await.map_err(|_| stopped())
    }

    pub(crate) async fn end_when_read(&self, turn: &Turn) -> Result<bool> {
        let end = |turn: &Turn| {
            let read = turn.steers.get().is_empty();
            if read {
                turn.accepting.store(false, Ordering::SeqCst);
            }
            read
        };
        match crate::sim::mutated(crate::sim::Mutation::EndLeavesSteerUnsettled) {
            true => Ok(end(turn)),
            false => self.between_steers(turn, end).await,
        }
    }

    pub(crate) async fn close_after_tools(
        &self,
        state: &mut State,
        turn: &Turn,
        batched: bool,
    ) -> Result<()> {
        let pending = self
            .between_steers(turn, |turn| turn.steers.set(Vec::new()))
            .await?;
        if let Some(owner) = &self.config.durable {
            let mut indices: Vec<_> = pending.iter().filter_map(|steer| steer.index).collect();
            indices.sort_unstable();
            for index in indices.into_iter().rev() {
                owner
                    .withdraw_steer(turn.id.clone(), index)
                    .await
                    .map_err(agent_error)?;
            }
        }
        if batched {
            state.progress.message.clear();
        }
        Ok(())
    }

    pub(crate) async fn cancel_active(&self) -> Result<()> {
        let active = self
            .turns
            .get()
            .values()
            .find(|turn| turn.started.load(Ordering::SeqCst))
            .map(|turn| turn.key);
        match active {
            Some(key) => self.cancel(key).await,
            None => Ok(()),
        }
    }

    pub(crate) async fn shutdown(self: &Arc<Self>) -> Result<()> {
        if self
            .life
            .compare_exchange(OPEN, CLOSING, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
            && self.life() == CLOSING
        {
            return Ok(());
        }
        self.persistence_ready.notify_waiters();
        let compaction = match crate::sim::mutated(crate::sim::Mutation::ShutdownKeepsTicket) {
            true => None,
            false => self.compactor.close(),
        };
        for turn in self.turns.get().values() {
            turn.accepting.store(false, Ordering::SeqCst);
            turn.stop.fire();
            if let Some(gate) = turn.events.attempt_gate() {
                gate.invalidate();
            }
        }
        if let Some(compaction) = compaction {
            compaction.receipt().await;
        }
        let (sender, receiver) = nanocode_sync::oneshot::channel();
        let job: crate::driver::Job = Box::new(move || {
            Box::pin(async move {
                let _ = sender.send(());
            })
        });
        if self.jobs.send(job).is_ok() {
            let _ = receiver.await;
        }
        self.config.nano.shutdown().await;
        if let Some(facts) = &self.config.facts {
            facts.close().await?;
        }
        match &self.config.durable {
            Some(owner) => owner.shutdown().await.map_err(agent_error),
            None => Ok(()),
        }
    }

    pub(crate) async fn persist_initial(&self) -> Result<()> {
        let Some(owner) = &self.config.durable else {
            return Ok(());
        };
        if self.config.committed || self.initialized.load(Ordering::SeqCst) {
            return Ok(());
        }
        let settled = self.settled.get();
        self.write(&settled, |payload| owner.commit_checkpoint(payload))
            .await?
            .map_err(agent_error)?;
        self.initialized.store(true, Ordering::SeqCst);
        Ok(())
    }

    pub(crate) async fn discard_initial(&self) -> Result<()> {
        let Some(owner) = &self.config.durable else {
            return Ok(());
        };
        if !self.initialized.load(Ordering::SeqCst) {
            return Ok(());
        }
        owner.discard_unused().await.map_err(agent_error)
    }

    pub(crate) async fn append_notice(
        self: &Arc<Self>,
        text: String,
        prefix: Option<String>,
    ) -> Result<bool> {
        let notice = system_message(&text);
        loop {
            if self.life() != OPEN {
                return Err(stopped());
            }
            if !self.turns.get().is_empty() {
                self.notices.update(|notices| notices.push(notice.clone()));
                return Ok(true);
            }
            let notified = self.persistence_ready.notified();
            let mut notified = std::pin::pin!(notified);
            notified.as_mut().enable();
            let (sender, receiver) = nanocode_sync::oneshot::channel();
            let inner = Arc::clone(self);
            let pending_notice = notice.clone();
            let pending_prefix = prefix.clone();
            let job: crate::driver::Job = Box::new(move || {
                Box::pin(async move {
                    drop(sender.send(inner.commit_notice(pending_notice, pending_prefix).await))
                })
            });
            if self.jobs.send(job).is_err() {
                return Err(stopped());
            }
            match receiver.await.unwrap_or_else(|_| Err(stopped()))? {
                Noticed::Appended(appended) => return Ok(appended),
                Noticed::Retry => {
                    if self.life() != OPEN {
                        return Err(stopped());
                    }
                    notified.await;
                }
            }
        }
    }

    async fn commit_notice(&self, notice: String, prefix: Option<String>) -> Result<Noticed> {
        if self.life() != OPEN {
            return Err(stopped());
        }
        if !self.turns.get().is_empty() {
            self.notices.update(|notices| notices.push(notice.clone()));
            return Ok(Noticed::Appended(true));
        }
        let mut state = self.settled_state();
        let repeated = prefix.as_deref().is_some_and(|prefix| {
            state
                .contents
                .iter()
                .rev()
                .filter(|content| content.role == "user")
                .flat_map(|content| content.parts.iter().rev())
                .filter_map(|part| part.text.as_deref())
                .find(|text| text.contains(prefix))
                .is_some_and(|latest| latest.trim_end().ends_with(notice.trim_end()))
        });
        if repeated {
            return Ok(Noticed::Appended(false));
        }
        state.step += 1;
        state.push(Content::user(vec![Part::text(notice)]));
        if let Some(owner) = &self.config.durable {
            match self
                .write(&state, |payload| owner.commit_checkpoint(payload))
                .await?
            {
                Ok(()) => {}
                Err(DurableError::OperationBlocked { .. }) => return Ok(Noticed::Retry),
                Err(error) => return Err(agent_error(error)),
            }
        }
        if self.facts_only() {
            self.sync_facts(&candidate_id("notice"), &state.contents)
                .await?;
        }
        self.save(&state);
        self.settled.set(state);
        Ok(Noticed::Appended(true))
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod notice_tests {
    use super::*;
    use crate::driver::{Config, Driver};
    use crate::fold::PinnedTemplate;
    use crate::nanotools::NanoTools;
    use crate::profile::Profile;
    use crate::prompts::Layout;
    use crate::request::Ids;
    use nanocode_agent_core::{
        Agent, AgentHandle, Lineage, SpawnOptions, Thinking,
        backend::{AgentFactory, BackendFuture, BackendRuntime, BackendTurnKey},
        events::AgentEvents,
    };
    use nanocode_backend_antigravity_client::{Auth, Client, Endpoint, Route};
    use nanocode_durability::{DurableSession, MemoryStore};
    use nanocode_http::layer::{
        BoxFuture, Error as HttpError, Request as HttpRequest, Response as HttpResponse, Sender,
    };
    use nanocode_tool_host::{Tools, runtime::ToolRuntime};
    use std::time::Duration;

    fn test_runtime() -> nanocode_executor::Runtime {
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime")
    }

    struct DummyFactory;
    impl AgentFactory for DummyFactory {
        fn spawn(
            &self,
            _parent: AgentHandle,
            _options: SpawnOptions,
            _host_context: Option<Arc<str>>,
        ) -> BackendFuture<Result<(Agent, AgentEvents)>> {
            Box::pin(async {
                Err(NanocodeError::UnsupportedCapability {
                    capability: "spawn",
                })
            })
        }
    }

    struct ParkingSender {
        release: Arc<Signal>,
    }

    impl Sender for ParkingSender {
        fn send(
            &self,
            _request: HttpRequest,
        ) -> BoxFuture<'_, std::result::Result<HttpResponse, HttpError>> {
            let release = Arc::clone(&self.release);
            Box::pin(async move {
                release.wait().await;
                Err(HttpError::new("test sender closed"))
            })
        }
    }

    async fn durable_driver(release: Arc<Signal>) -> (Driver, DurableSession) {
        let store = MemoryStore::owned().expect("memory store");
        let session = DurableSession::open_scratch(store, "ag-notice-test".to_owned(), None)
            .await
            .expect("durable session");
        let (owner, _) = session.acquire_agent().await.expect("acquire agent");
        let dir = std::env::temp_dir();
        let session_context = Arc::new(nanocode_home::SessionContext::new(
            dir.clone(),
            nanocode_home::SessionSettings::default(),
            Vec::new(),
            nanocode_home::SessionShell::Disabled,
            None,
        ));
        let tools = Tools::builder()
            .without_defaults()
            .build()
            .expect("empty tools");
        let runtime =
            ToolRuntime::new_with_tools(&dir, Vec::new(), &tools, Arc::clone(&session_context));
        let nano = NanoTools::new(
            runtime,
            &tools,
            "ag-notice-test",
            false,
            nanocode_home::ShellCommands::default(),
        );
        let model = crate::harness::AntigravityHarness::selection("gemini-4-neon");
        let (backend_runtime, _events) = BackendRuntime::new("ag-notice-test");
        let handle = AgentHandle::new(
            "ag-notice-test".to_owned(),
            model.clone(),
            Arc::new(DummyFactory),
        );
        let template = PinnedTemplate {
            host_binding: None,
            system: String::new(),
            declarations: Vec::new(),
            clearing: None,
            settings: None,
        };
        let client = Client::new(
            Endpoint {
                base_url: "http://127.0.0.1:1".to_owned(),
                auth: Auth::ApiKey("test".to_owned()),
                user_agent: "test".to_owned(),
                route: Route::GeminiApi,
                notice: None,
            },
            Arc::new(ParkingSender { release }),
        );
        let driver = Driver::new(Config {
            transient: false,
            client,
            profile: Profile::for_model("gemini-4-neon"),
            ids: Ids {
                cascade: "cascade".to_owned(),
                trajectory: "trajectory".to_owned(),
            },
            nano,
            model,
            thinking: Thinking::High,
            session: "ag-notice-test".to_owned(),
            host_context: None,
            logs: None,
            notice: None,
            durable: Some(owner),
            lineage: Lineage::root("ag-notice-test"),
            workspace: dir.display().to_string(),
            events: backend_runtime.events(),
            keep: Some(session.clone()),
            handle,
            committed: false,
            facts: None,
            host_reinvokes_root: false,
            steer_preempts_model: false,
            images: nanocode_tool_host::image::ImageHistory::default(),
            pinned_template: template.clone(),
            replaced_template: None,
            live: template,
            system: Layout::Exact,
            instructions: None,
            session_context,
            compaction_hooks: crate::harness::CompactionHooks::default(),
        });
        (driver, session)
    }

    #[test]
    fn append_notice_waits_for_blocked_durable_operation_to_settle() {
        test_runtime().block_on(async {
            let release = Arc::new(Signal::new());
            let (driver, session) = durable_driver(Arc::clone(&release)).await;
            let owner = driver.inner.config.durable.as_ref().expect("durable owner");
            let admission = owner
                .admit_typed::<_, Value, Value>("op-1".to_owned(), &Prompt::new("hello"))
                .await
                .expect("admit pending op");
            assert!(matches!(admission, Admission::Accepted));

            let inner = Arc::clone(&driver.inner);
            let mut notice_task = nanocode_platform::spawn_task(async move {
                inner
                    .append_notice(
                        "Runner hand h1 status: Disconnected.".to_owned(),
                        Some("Runner ".to_owned()),
                    )
                    .await
            });

            let early =
                nanocode_platform::timeout(Duration::from_millis(50), &mut notice_task).await;
            assert!(
                early.is_err(),
                "append_notice should wait for pending op instead of returning early: {early:?}"
            );

            driver.inner.retire(owner, "op-1").await;

            let appended = nanocode_platform::timeout(Duration::from_secs(5), notice_task)
                .await
                .expect("append_notice timed out after pending op settled")
                .expect("notice task join")
                .expect("append_notice should succeed once pending op settles");
            assert!(appended);

            let settled = driver.inner.settled_state();
            assert!(
                settled.contents.iter().any(|content| {
                    content.parts.iter().any(|part| {
                        part.text.as_deref().is_some_and(|text| {
                            text.contains("Runner hand h1 status: Disconnected.")
                        })
                    })
                }),
                "notice should be committed to settled contents"
            );
            assert!(
                session
                    .state()
                    .await
                    .expect("session state")
                    .latest_checkpoint()
                    .is_some(),
                "notice should be persisted as a durable checkpoint"
            );

            driver.inner.shutdown().await.expect("shutdown");
        });
    }

    #[test]
    fn append_notice_stops_cleanly_while_waiting_on_blocked_operation() {
        test_runtime().block_on(async {
            let release = Arc::new(Signal::new());
            let (driver, _session) = durable_driver(Arc::clone(&release)).await;
            let owner = driver.inner.config.durable.as_ref().expect("durable owner");
            let admission = owner
                .admit_typed::<_, Value, Value>("op-1".to_owned(), &Prompt::new("hello"))
                .await
                .expect("admit pending op");
            assert!(matches!(admission, Admission::Accepted));

            let inner = Arc::clone(&driver.inner);
            let mut notice_task = nanocode_platform::spawn_task(async move {
                inner
                    .append_notice(
                        "Runner hand h1 status: Disconnected.".to_owned(),
                        Some("Runner ".to_owned()),
                    )
                    .await
            });

            let early =
                nanocode_platform::timeout(Duration::from_millis(50), &mut notice_task).await;
            assert!(
                early.is_err(),
                "append_notice should wait while pending op is active: {early:?}"
            );

            driver.inner.shutdown().await.expect("shutdown");

            let result = nanocode_platform::timeout(Duration::from_secs(5), notice_task)
                .await
                .expect("append_notice hung across shutdown")
                .expect("notice task join");
            assert!(
                matches!(result, Err(NanocodeError::AgentStopped)),
                "expected AgentStopped on shutdown, got {result:?}"
            );
        });
    }

    #[test]
    fn append_notice_queues_into_turn_opened_while_waiting() {
        test_runtime().block_on(async {
            let release = Arc::new(Signal::new());
            let (driver, _session) = durable_driver(Arc::clone(&release)).await;
            let owner = driver.inner.config.durable.as_ref().expect("durable owner");
            let admission = owner
                .admit_typed::<_, Value, Value>("op-1".to_owned(), &Prompt::new("hello"))
                .await
                .expect("admit pending op");
            assert!(matches!(admission, Admission::Accepted));
            owner
                .release_claim("op-1".to_owned())
                .await
                .expect("release claim");

            let inner = Arc::clone(&driver.inner);
            let mut notice_task = nanocode_platform::spawn_task(async move {
                inner
                    .append_notice(
                        "Runner hand h1 status: Disconnected.".to_owned(),
                        Some("Runner ".to_owned()),
                    )
                    .await
            });

            let early =
                nanocode_platform::timeout(Duration::from_millis(50), &mut notice_task).await;
            assert!(
                early.is_err(),
                "append_notice should wait while pending op is active: {early:?}"
            );

            let (backend_runtime, _events) = BackendRuntime::new("ag-notice-test");
            let turn = driver
                .inner
                .admit(BackendPrompt {
                    key: BackendTurnKey(1),
                    request_id: Some("op-1".to_owned()),
                    prompt: Prompt::new("hello"),
                    events: backend_runtime.events(),
                    cancel_on_admission: false,
                    carried_steers: Vec::new(),
                    begun: None,
                })
                .await
                .expect("admit pending turn");

            let appended = nanocode_platform::timeout(Duration::from_secs(5), notice_task)
                .await
                .expect("append_notice timed out after turn opened")
                .expect("notice task join")
                .expect("append_notice should succeed when turn opens");
            assert!(appended);
            let queued = driver
                .inner
                .notices
                .get()
                .iter()
                .any(|text| text.contains("Runner hand h1 status: Disconnected."));
            let injected = driver.inner.load().contents.iter().any(|content| {
                content.parts.iter().any(|part| {
                    part.text
                        .as_deref()
                        .is_some_and(|text| text.contains("Runner hand h1 status: Disconnected."))
                })
            });
            assert!(
                queued || injected,
                "notice should be queued or injected into the opened turn"
            );

            release.fire();
            driver.inner.shutdown().await.expect("shutdown");
            let _ = turn.result.await;
        });
    }
}
