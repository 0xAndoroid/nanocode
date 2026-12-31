use super::*;
use serde_json::json;

pub(super) fn submit(
    this: &Driver,
    mut request: BackendPrompt,
) -> BackendFuture<Result<BackendTurn>> {
    let state = this.state.clone();
    let parent = nanocode_trace::Span::current();
    Box::pin(async move {
        state.store_prompt_images(&mut request.prompt).await?;
        if !request.carried_steers.is_empty()
            && !state
                .policy
                .as_ref()
                .is_some_and(|policy| policy.supports_steering())
        {
            return Err(unsupported(
                "Claude carried steers require an execution policy with steering receipts",
            ));
        }
        for (_, prompt) in &mut request.carried_steers {
            state.store_prompt_images(prompt).await?;
        }
        let (accepted, receipt) = oneshot::channel();
        let task = async move {
            let admitted = Arc::clone(&state);
            let result = state
                .session()
                .admit(move || Box::pin(admit_prompt(admitted, request)))
                .await
                .and_then(std::convert::identity)
                .map(AdmittedTurn::turn);
            let _ = accepted.send(result);
        }
        .instrument(parent);
        spawn_task(Box::pin(task));
        receipt.await.unwrap_or(Err(NanocodeError::TurnStopped))
    })
}

async fn admit_prompt(state: Arc<State>, mut request: BackendPrompt) -> Result<AdmittedTurn> {
    if state.life.stopped() {
        return Err(NanocodeError::AgentStopped);
    }
    let resolution = crate::prompt::ImageResolution::of(&state.model());
    let Some(policy) = state.policy.clone() else {
        if request.request_id.is_some()
            && crate::sim::mutated(crate::sim::Mutation::IdentifiedRefused)
        {
            return Err(unsupported(
                "Claude request_id requires an attached durability policy",
            ));
        }
        request.prompt = crate::prompt::freeze(request.prompt, resolution, &state.images).await?;
        let cancellation = Arc::new(Cancellation::for_turn(&request.events));
        return Ok(start_turn(&state, request, resolution, None, cancellation).await);
    };
    let automatic = request.request_id.is_none();
    let candidate = request
        .request_id
        .clone()
        .unwrap_or_else(|| durable::candidate_id("turn"));
    let input = json!({"provider":"claude","kind":"prompt","prompt":request.prompt});
    let (id, admission) = policy.admit(candidate, input, automatic).await?;

    let order = state.admission_order.fetch_add(1, Ordering::SeqCst);
    request.request_id = Some(id.clone());
    request.events = request.events.with_turn_id(id.clone());
    let mut terminal = match admission {
        Admission::Completed { output, checkpoint } => Some(
            durable::replay(id.clone(), output)
                .map(|completed| state.replayed_boundary(completed, checkpoint)),
        ),
        Admission::Failed { error, .. } => Some(Err(NanocodeError::ReplayedExecutionFailed(error))),
        Admission::Cancelled => Some(Err(NanocodeError::TurnCancelled)),
        Admission::Execute | Admission::Resume => None,
    };
    let mut attempt = None;
    if terminal.is_none() {
        match policy.begin_attempt(id.clone()).await {
            Ok(()) => attempt = Some(AttemptGuard::begin(state.clone())),
            Err(error) => {
                let blocked = error.execution_policy_disposition()
                    == Some(nanocode_agent_core::ExecutionPolicyDisposition::Retry);

                if blocked
                    && request.cancel_on_admission
                    && policy.cancel_unstarted(id.clone()).await.unwrap_or(false)
                {
                    terminal = Some(Err(NanocodeError::TurnCancelled));
                } else if blocked && state.local_blocker(order) {
                    if crate::sim::mutated(crate::sim::Mutation::QueuedPromptWritten)
                        && let Some(begun) = request.begun.take()
                        && let Err(error) = begun().await
                    {
                        if automatic {
                            retire_unstarted(policy.as_ref(), id).await;
                        } else {
                            let _ = policy.release(id).await;
                        }
                        return Err(error);
                    }
                    return Ok(defer_turn(
                        state.clone(),
                        policy,
                        request,
                        resolution,
                        id,
                        order,
                        automatic,
                    )
                    .await);
                } else {
                    if automatic {
                        retire_unstarted(policy.as_ref(), id).await;
                    } else {
                        let _ = policy.release(id).await;
                    }
                    if blocked && state.life.stopped() {
                        return Err(NanocodeError::AgentStopped);
                    }
                    return Err(error);
                }
            }
        }
    }
    if let Some(result) = terminal {
        state.accepted_turns.fetch_add(1, Ordering::SeqCst);
        let (status, kind) = match &result {
            Ok(_) => ("completed", AgentEventKind::RunCompleted),
            Err(NanocodeError::TurnCancelled) => ("cancelled", AgentEventKind::RunFailed),
            Err(_) => ("failed", AgentEventKind::RunFailed),
        };

        let usage = result.as_ref().ok().and_then(TurnResult::usage);
        let cost = usage.and_then(TurnUsage::estimated_cost);
        let mut payload = json!({
            "status":status,"model":state.model(),
            "effort":state.thinking().as_str(),
            "transport":"messages_sse","orchestration":"claude",
            "replayed":true,"model_calls":0,"tool_calls":0,
            "duration_ms":0,"duration_ns":0,
            "final_message":result.as_ref().ok().map(TurnResult::final_message),
            "usage":usage.unwrap_or(&TurnUsage::default()),
            "error":result.as_ref().err().map(ToString::to_string),
            "estimated_cost":cost,
            "cost_usd":cost.map(|cost| cost.amount().as_f64()),
            "cost_status":usage.map_or(CostStatus::Other, TurnUsage::cost_status)
        });
        if let Err(error) = &result {
            payload["reason_code"] = json!(error.failure_reason());
            payload["failure"] = json!(run_failure(error));
        }
        state.emit(&request.events, kind, payload);
        return Ok(AdmittedTurn {
            request_id: Some(id),
            result: TurnSettled::Ready(result),
        });
    }
    if let Some(begun) = request.begun.take()
        && let Err(error) = begun().await
    {
        fail_begun(&state, policy.as_ref(), id, &error).await;
        return Err(error);
    }
    let (prompt, resolution) = match crate::prompt::freeze_admitted(
        request.prompt,
        policy.as_ref(),
        &id,
        resolution,
        &state.images,
    )
    .await
    {
        Ok(admitted) => admitted,
        Err(error) => {
            fail_begun(&state, policy.as_ref(), id, &error).await;
            return Err(error);
        }
    };
    request.prompt = prompt;
    let cancellation = Arc::new(Cancellation::for_turn(&request.events));
    Ok(start_turn(&state, request, resolution, attempt, cancellation).await)
}

pub(super) fn shutdown(this: &Driver) -> BackendFuture<Result<()>> {
    shutdown_inner(this, false)
}

pub(super) fn shutdown_for_drop(this: &Driver) -> BackendFuture<Result<()>> {
    shutdown_inner(this, true)
}

fn shutdown_inner(this: &Driver, skip_close_snapshot: bool) -> BackendFuture<Result<()>> {
    let state = this.state.clone();
    Box::pin(async move {
        let first_shutdown = state.life.close();
        state.kept.set(None);
        state.kept_changed.notify_waiters();
        let ticket = state.compactor.close();
        for cancel in state.cancellations.get().values() {
            cancel.stop();
        }
        if let Some(ticket) = ticket {
            ticket.receipt().await;
        }
        let admitted = Arc::clone(&state);
        let stopped = state
            .session()
            .admit(move || {
                Box::pin(async move {
                    let state = admitted;
                    loop {
                        let notified = state.idle.notified();
                        let mut notified = std::pin::pin!(notified);
                        notified.as_mut().enable();
                        let cancels = state.cancellations.get();
                        if cancels.is_empty() {
                            break;
                        }
                        for cancel in cancels.values() {
                            cancel.stop();
                        }
                        drop(cancels);
                        notified.await;
                    }
                    let end_event = crate::ClaudeLifecycleEvent::SessionEnd {
                        reason: "other".into(),
                    };
                    if first_shutdown
                        && state
                            .tool_hooks
                            .iter()
                            .any(|hook| hook.handles_lifecycle(&end_event))
                    {
                        let mut conversation = state.lend_conversation().await?;
                        end_session(Arc::clone(&state), &mut conversation).await?;
                    }
                    state.release_local(skip_close_snapshot).await
                })
            })
            .await
            .and_then(std::convert::identity);
        for cancel in &state.shutdown_cancel {
            cancel().await;
        }
        stopped
    })
}

pub(super) fn route(
    this: &Driver,
    request: BackendPrompt,
) -> BackendFuture<Result<BackendPromptRoute>> {
    let state = this.state.clone();
    let mut prompt = request.prompt.clone();
    let request_id = request.request_id.clone();
    let start = submit(this, request);
    Box::pin(async move {
        state.store_prompt_images(&mut prompt).await?;
        if state.life.stopped() {
            return Err(NanocodeError::AgentStopped);
        }
        let owner = Arc::clone(&state);
        let accepted = state
            .steering()
            .run(move |turns| {
                Box::pin(async move {
                    if let (Some(policy), Some(id)) = (&owner.policy, &request_id) {
                        let (identity, frozen) = owner.steer_identities(&prompt).await?;
                        if policy
                            .identified_steer_accepted(id.clone(), identity, frozen)
                            .await?
                        {
                            return Ok::<bool, NanocodeError>(true);
                        }
                    }
                    let unfinished = match (&owner.policy, &request_id) {
                        (Some(policy), Some(id)) => policy.unfinished_operation(id.clone()).await?,
                        _ => false,
                    };
                    if !unfinished
                        && let Some((key, turn)) = turns
                            .iter_mut()
                            .filter(|(_, turn)| turn.accepting)
                            .min_by_key(|(key, _)| key.0)
                    {
                        owner
                            .steer_turn(turn, *key, request_id, prompt, SteerPriority::Next)
                            .await?;
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                })
            })
            .await??;
        if accepted {
            Ok(BackendPromptRoute::Steered)
        } else {
            start.await.map(BackendPromptRoute::Started)
        }
    })
}

pub(super) fn cancel(this: &Driver, key: BackendTurnKey) -> BackendFuture<Result<()>> {
    let state = this.state.clone();
    Box::pin(async move {
        {
            let cancels = state.cancellations.get();
            cancels
                .get(&key)
                .ok_or(NanocodeError::TurnNotCancellable)?
                .cancel();
        }
        state
            .steering()
            .call(move |turns| {
                if let Some(turn) = turns.get_mut(&key) {
                    turn.accepting = false;
                }
            })
            .await?;
        if state.policy.is_some() {
            loop {
                let notified = state.idle.notified();
                let mut notified = std::pin::pin!(notified);
                notified.as_mut().enable();
                if !state.cancellations.get().contains_key(&key) {
                    break;
                }
                notified.await;
            }
            if state.life.stopped() {
                return Err(NanocodeError::ExecutionPolicyOwnerStopped);
            }
        }
        Ok(())
    })
}

fn end_session(state: Arc<State>, context: &mut Conversation) -> AgentFuture<'_, Result<()>> {
    Box::pin(async move {
        if let Some(opened) = Option::clone(&state.lifecycle_opened.get()) {
            let mut operation = None;
            let mut deliver = true;
            if let Some(policy) = &state.policy {
                let (id, admission) = policy
                    .admit(
                        format!("claude-session-end-{opened}"),
                        json!({"provider":"claude","kind":"session_end"}),
                        false,
                    )
                    .await?;
                deliver = matches!(admission, Admission::Execute | Admission::Resume);
                if deliver {
                    policy.begin_attempt(id.clone()).await?;
                }
                operation = Some(id);
            }
            if deliver {
                let invocation = crate::ClaudeLifecycleInvocation {
                    session_id: state.session_id.clone(),
                    root_session_id: state.lineage.root_session_id.clone(),
                    turn_id: operation
                        .clone()
                        .unwrap_or_else(|| durable::candidate_id("session-end")),
                    event_id: format!("{opened}:session-end"),
                    model: state.model(),
                    instruction_revision: None,
                    event: crate::ClaudeLifecycleEvent::SessionEnd {
                        reason: "other".into(),
                    },
                };
                let outcome = crate::hooks::run_lifecycle_hooks(
                    &state.tool_hooks,
                    &invocation,
                    state.policy.as_deref(),
                )
                .await?;
                State::hook_context(context, &outcome);
                if let (Some(policy), Some(operation)) = (&state.policy, operation) {
                    policy
                        .complete(
                            operation,
                            serde_json::to_value(state.snapshot(context).await?)
                                .map_err(provider_error)?,
                            Value::Null,
                        )
                        .await?;
                }
            }
        }
        Ok(())
    })
}
