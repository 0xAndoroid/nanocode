mod branch;
mod control;
mod telemetry;

use super::compactions::{Compactions, IdleInstall};
use super::execution::{
    AdmittedExecution, ExecutionFuture, ExecutionTurn, SteerDelivery, SteerQueue, SteerReceipt,
    SteerSender,
};
use super::spawn::{validate_model_reasoning_mode, validate_model_thinking};
use super::*;
pub(super) use branch::{AgentOrigin, BranchSpawner, PromptCacheKeyMode};
pub(super) use control::DriverShutdown;
use control::{
    TurnDefaults, begin_shutdown, cancel_queued_turn, handle_idle_command, model_change_locked,
    queued_execution_operation, queued_prompt, spawn_summary,
};
use nanocode_agent_config::configuration::run_failure;
use nanocode_agent_core::{
    CompactionRefusal,
    backend::TurnBegun,
    compaction::{Captured, OverflowPhase, PreparedCompaction as _},
};
use nanocode_durability::StoreError;
use nanocode_sync::future::Either;
use std::task::Poll;
use telemetry::{ReasoningSettings, agent_turn_span, emit_replayed_terminal};

pub(super) struct AgentDriver {
    pub(super) shutdown: DriverShutdown,
    pub(super) commands: mpsc::Receiver<Command>,
    pub(super) events: EventSink,
    pub(super) client: ResponsesClientBox,
    pub(super) transport_stats: Arc<TransportStats>,
    pub(super) tools: SessionTools,
    pub(super) workspace: Option<Arc<str>>,
    pub(super) spawner: BranchSpawner,
    pub(super) initial_model: Option<PreparedCheckpoint>,
    pub(super) origin: AgentOrigin,
    pub(super) checkpoints: Arc<CheckpointSource>,
    pub(super) execution: Execution,

    pub(super) initial_persisted: Option<oneshot::Sender<Result<()>>>,
    pub(super) ending_turn: Arc<nanocode_sync::Atom<Option<u64>>>,
    pub(super) compactions: Arc<Compactions>,
}

impl AgentDriver {
    #[allow(clippy::too_many_lines)]
    pub(super) async fn run(mut self: Box<Self>) -> Result<()> {
        let session_id = self.events.request_id().to_owned();
        let thread_model = self.spawner.config.model;
        let mut default_thinking = self.spawner.config.thinking;
        let mut default_service_tier = self.spawner.config.service_tier;
        let inherited_checkpoint = self.initial_model.as_ref().map(|initial| {
            Arc::new(
                CommittedSession::new(
                    Arc::clone(&self.spawner.lineage_id),
                    thread_model,
                    default_thinking,
                    default_service_tier,
                    self.spawner.config.reasoning_mode,
                    initial.checkpoint.clone(),
                )
                .with_retained_snapshot(self.spawner.restored_snapshot.take()),
            )
        });
        let prompt_cache = ModelPromptCache::new(
            self.spawner.prompt_cache_key.clone(),
            Arc::clone(&self.spawner.lineage_id),
            self.spawner.shared_prompt_cache.clone(),
        );
        let mut model = Box::new(if let Some(initial) = self.initial_model.take() {
            ModelRun::from_checkpoint(
                self.events.clone(),
                Arc::clone(&self.spawner.config),
                self.client,
                Arc::clone(&self.transport_stats),
                self.tools.clone(),
                prompt_cache.clone(),
                initial,
                self.spawner.host_context.as_ref().map(Arc::clone),
                Arc::clone(&self.compactions),
            )
        } else {
            ModelRun::new(
                self.events.clone(),
                Arc::clone(&self.spawner.provider_session_id),
                Arc::clone(&self.spawner.config),
                self.client,
                Arc::clone(&self.transport_stats),
                self.tools.clone(),
                prompt_cache.clone(),
                self.spawner.context_source.clone(),
                self.spawner.host_context.as_ref().map(Arc::clone),
                Arc::clone(&self.compactions),
            )
        });
        model.set_after_compaction(self.spawner.after_compaction.clone());
        model.set_before_tool_call(self.spawner.before_tool_call.clone());
        model.set_deadline(
            self.spawner.deadline,
            self.spawner.lineage.parent_session_id.is_none(),
        );
        model.set_persistence_nudge(self.spawner.persistence_nudge.clone());
        model.set_images(self.spawner.images.clone());
        if let Some(connect) = model.preconnect() {
            super::executor::spawn_driver(connect)?;
        }
        let mut turn_index = 0_u64;
        let logical_seed = self.execution.logical_turn();
        let (mut logical_turn_index, mut logical_owner) = logical_seed.unwrap_or_default();
        let mut latest_fork_checkpoint = inherited_checkpoint;
        let mut queued_turns = VecDeque::new();
        let mut pending_install: Option<(_, oneshot::Sender<Result<()>>)> = None;
        let mut pending_developer_messages: Vec<(String, super::turn::DeveloperMessageResult)> =
            Vec::new();
        let mut developer_checkpoint_ready = true;
        let mut intake = Intake::Open;
        let mut shutdown_failures = Vec::new();
        let mut initial_notices = Ok(());
        for text in std::mem::take(&mut self.spawner.initial_developer_messages) {
            match model.append_developer_message(text, None, self.workspace.as_deref()) {
                Ok(snapshot) => {
                    latest_fork_checkpoint = Some(Arc::new(CommittedSession::new(
                        Arc::clone(&self.spawner.lineage_id),
                        thread_model,
                        default_thinking,
                        default_service_tier,
                        self.spawner.config.reasoning_mode,
                        snapshot,
                    )));
                }
                Err(error) => {
                    initial_notices = Err(error);
                    break;
                }
            }
        }
        if let Some(persisted) = self.initial_persisted.take() {
            let child = match self.origin.start {
                crate::session::SessionStart::New(origin) => !matches!(origin, crate::Origin::Root),
                crate::session::SessionStart::Restore => true,
                crate::session::SessionStart::Resume => false,
            };
            let outcome = if let Err(error) = initial_notices {
                Err(error)
            } else if (child || self.execution.commits_initial()) && self.execution.has_policy() {
                #[cfg(not(target_family = "wasm"))]
                let host_binding = self
                    .tools
                    .selected
                    .providers()
                    .iter()
                    .find_map(|provider| provider.current_host_binding(&session_id));
                self.execution
                    .commit_initial_checkpoint(
                        latest_fork_checkpoint.as_deref(),
                        crate::execution::InitialSettings {
                            #[cfg(not(target_family = "wasm"))]
                            host_binding,
                            #[cfg(target_family = "wasm")]
                            host_binding: None,
                            model: thread_model,
                            thinking: default_thinking,
                            service_tier: default_service_tier,
                        },
                    )
                    .await
            } else {
                Ok(())
            };
            drop(persisted.send(outcome));
        }
        loop {
            let command = loop {
                if intake.is_open()
                    && let Some((ticket, result)) = pending_install.take()
                    && self
                        .compactions
                        .compactor()
                        .open()
                        .is_some_and(|open| *open.id() == ticket)
                {
                    if !developer_checkpoint_ready
                        && !crate::sim::mutated(crate::sim::Mutation::InstallBehindFailedTurn)
                    {
                        drop(result.send(Err(unfinished_turn())));
                        continue;
                    }
                    let install: ExecutionFuture<'_, Result<()>> = Box::pin(async {
                        let settings = crate::durability::Settings::new(
                            default_thinking,
                            default_service_tier,
                            self.spawner.config.reasoning_mode,
                        );
                        model.set_defaults(settings);
                        let idle = IdleInstall {
                            execution: &self.execution,
                            lineage_id: &self.spawner.lineage_id,
                            model: thread_model,
                            thinking: default_thinking,
                            service_tier: default_service_tier,
                            reasoning_mode: self.spawner.config.reasoning_mode,
                            logical_turn: logical_turn_index,
                        };
                        if let Some(checkpoint) = model.install_when_idle(&idle).await? {
                            latest_fork_checkpoint = Some(Arc::new(idle.session(checkpoint)));
                        }
                        Ok(())
                    });
                    let installed = install.await;
                    let reopen = outcome_requires_reopen(&installed);
                    drop(result.send(installed));
                    if reopen && !crate::sim::mutated(crate::sim::Mutation::UnresolvedKeepsDriver) {
                        begin_shutdown(
                            &mut self.commands,
                            &mut queued_turns,
                            default_thinking,
                            default_service_tier,
                        )
                        .await;
                        intake.close();
                    }
                }
                if let Some(queued) = queued_turns.pop_front() {
                    match queued {
                        QueuedTurn::Pending {
                            key,
                            prompt,
                            carried_steers,
                            execution_operation,
                            thinking,
                            service_tier,
                            parent,
                            events,
                            begun,
                            result,
                        } => {
                            break Command::Prompt {
                                key,
                                prompt,
                                carried_steers,
                                execution_operation,
                                accepted: None,
                                cancel_on_admission: false,
                                thinking: Some(thinking),
                                service_tier: Some(service_tier),
                                parent,
                                events,
                                begun,
                                result,
                            };
                        }
                        QueuedTurn::Cancelled {
                            key,
                            prompt,
                            execution_operation,
                            cancellation_committed,
                            thinking,
                            service_tier,
                            parent,
                            events,
                            begun,
                            result,
                        } => {
                            if execution_operation
                                .as_ref()
                                .is_some_and(ExecutionOperation::is_recovered)
                            {
                                break Command::Prompt {
                                    key,
                                    prompt,
                                    carried_steers: Vec::new(),
                                    execution_operation,
                                    accepted: None,
                                    cancel_on_admission: true,
                                    thinking: Some(thinking),
                                    service_tier: Some(service_tier),
                                    parent,
                                    events,
                                    begun,
                                    result,
                                };
                            }
                            let cancelled: ExecutionFuture<'_, ()> = Box::pin(async {
                                turn_index += 1;
                                let prompt_content = nanocode_trace::enabled!(
                                    target: "nanocode",
                                    nanocode_trace::Level::INFO
                                )
                                .then(|| serde_json::to_string(&prompt).ok())
                                .flatten();
                                let turn_span = agent_turn_span(
                                    parent.as_ref(),
                                    session_id.as_str(),
                                    self.spawner.lineage_id.as_ref(),
                                    &self.origin,
                                    ReasoningSettings {
                                        model: thread_model,
                                        mode: self.spawner.config.reasoning_mode,
                                        effort: thinking,
                                    },
                                    turn_index,
                                    prompt.text_bytes(),
                                );
                                drop(parent);
                                turn_span.record("status", "cancelled");
                                turn_span.record("otel.status_code", "ERROR");
                                if let Some(prompt_content) = &prompt_content {
                                    turn_span.in_scope(|| {
                                        info!(
                                            target: "nanocode",
                                            content_kind = "prompt",
                                            content = prompt_content.as_str(),
                                            "turn content"
                                        );
                                    });
                                }
                                let _guard = turn_span.enter();
                                let persisted = if cancellation_committed {
                                    Ok(())
                                } else if let Some(operation) = &execution_operation {
                                    Box::pin(
                                        self.execution.cancel_operation(operation.id(), &prompt),
                                    )
                                    .await
                                } else {
                                    Ok(())
                                };
                                developer_checkpoint_ready &= persisted.is_ok();
                                let outcome = match persisted {
                                    Ok(()) => {
                                        model.set_events(events);
                                        let emitted = model.emit_cancelled_before_start(
                                            &prompt,
                                            self.workspace.as_deref(),
                                            thinking,
                                            service_tier,
                                            &NanocodeError::TurnCancelled,
                                        );
                                        model.set_events(self.events.clone());
                                        emitted.and(Err(NanocodeError::TurnCancelled))
                                    }
                                    Err(error) => {
                                        model.set_events(events);
                                        let emitted = model.emit_failed_before_start(
                                            &prompt,
                                            self.workspace.as_deref(),
                                            thinking,
                                            service_tier,
                                            &error,
                                        );
                                        model.set_events(self.events.clone());
                                        emitted.and(Err(error))
                                    }
                                };
                                let outcome = self
                                    .execution
                                    .recover_failure(
                                        execution_operation.as_ref().map(ExecutionOperation::id),
                                        outcome,
                                    )
                                    .await;
                                if !intake.is_open()
                                    && let Err(error) = &outcome
                                    && !matches!(error, NanocodeError::TurnCancelled)
                                {
                                    shutdown_failures.push(error.to_string());
                                }
                                if intake.is_open() && outcome_requires_reopen(&outcome) {
                                    begin_shutdown(
                                        &mut self.commands,
                                        &mut queued_turns,
                                        default_thinking,
                                        default_service_tier,
                                    )
                                    .await;
                                    intake.close();
                                }
                                drop(_guard);
                                drop(result.send(outcome));
                            });
                            cancelled.await;
                            continue;
                        }
                        QueuedTurn::Stopped {
                            prompt,
                            operation_id,
                            thinking,
                            service_tier,
                            events,
                            result,
                        } => {
                            self.execution.release_claim(&operation_id).await;
                            model.set_events(events);
                            let emitted = model.emit_cancelled_before_start(
                                &prompt,
                                self.workspace.as_deref(),
                                thinking,
                                service_tier,
                                &NanocodeError::TurnStopped,
                            );
                            model.set_events(self.events.clone());
                            drop(result.send(emitted.and(Err(NanocodeError::TurnStopped))));
                            continue;
                        }
                    }
                }

                if developer_checkpoint_ready && !pending_developer_messages.is_empty() {
                    let delivered: ExecutionFuture<'_, ()> = Box::pin(async {
                        let mut developer_messages = pending_developer_messages.drain(..);
                        while let Some((text, message_result)) = developer_messages.next() {
                            if message_result
                                .prefix()
                                .is_some_and(|prefix| model.developer_notice_current(prefix, &text))
                            {
                                message_result.skip();
                                continue;
                            }
                            let committed = commit_developer_message(
                                &mut model,
                                &self.execution,
                                Arc::clone(&self.spawner.lineage_id),
                                (
                                    thread_model,
                                    default_thinking,
                                    default_service_tier,
                                    self.spawner.config.reasoning_mode,
                                ),
                                (text, message_result.prefix()),
                                self.workspace.as_deref(),
                            )
                            .await;
                            let committed = match committed {
                                Ok(checkpoint) => {
                                    if let Some(checkpoint) = checkpoint {
                                        latest_fork_checkpoint = Some(checkpoint);
                                    }
                                    Ok(())
                                }
                                Err(error) => {
                                    *model = model_from_checkpoint(
                                        &self.events,
                                        &self.transport_stats,
                                        &self.tools,
                                        &self.spawner,
                                        &prompt_cache,
                                        latest_fork_checkpoint.as_deref(),
                                        &self.compactions,
                                    );
                                    Err(error)
                                }
                            };
                            let message_reopens =
                                complete_developer_message(message_result, committed, || {
                                    agent_session_context(
                                        latest_fork_checkpoint.as_deref(),
                                        self.workspace.as_deref(),
                                        &self.spawner.context_source,
                                    )
                                });
                            if message_reopens {
                                begin_shutdown(
                                    &mut self.commands,
                                    &mut queued_turns,
                                    default_thinking,
                                    default_service_tier,
                                )
                                .await;
                                intake.close();
                                for (_, pending_result) in developer_messages {
                                    pending_result.fail(NanocodeError::AgentStopped);
                                }
                                break;
                            }
                        }
                    });
                    delivered.await;
                }
                if intake.is_open() {
                    let Some(command) = self.commands.recv().await else {
                        intake.close();
                        continue;
                    };
                    let mut reopen = false;
                    let Some(command) = Box::pin(accept_execution_command(
                        Admitting {
                            execution: &self.execution,
                            checkpoints: &self.checkpoints,
                            live: latest_fork_checkpoint.as_ref(),
                            config: &self.spawner.config,
                            default_thinking,
                            opens: Opens::Now,
                        },
                        command,
                        &mut reopen,
                    ))
                    .await
                    else {
                        if reopen {
                            begin_shutdown(
                                &mut self.commands,
                                &mut queued_turns,
                                default_thinking,
                                default_service_tier,
                            )
                            .await;
                            intake.close();
                        }
                        continue;
                    };
                    if let Command::Shutdown = command {
                        begin_shutdown(
                            &mut self.commands,
                            &mut queued_turns,
                            default_thinking,
                            default_service_tier,
                        )
                        .await;
                        intake.close();
                        continue;
                    }
                    break command;
                }
                model.shutdown().await;
                return if shutdown_failures.is_empty() {
                    Ok(())
                } else {
                    Err(NanocodeError::InvalidExecutionPolicy(format!(
                        "shutdown could not durably settle accepted work: {}",
                        shutdown_failures.join("; ")
                    )))
                };
            };
            let command = if matches!(command, Command::RoutePrompt { .. }) {
                let mut reopen = false;
                let Some(command) = Box::pin(accept_idle_route(
                    Admitting {
                        execution: &self.execution,
                        checkpoints: &self.checkpoints,
                        live: latest_fork_checkpoint.as_ref(),
                        config: &self.spawner.config,
                        default_thinking,
                        opens: Opens::Now,
                    },
                    command,
                    &mut reopen,
                ))
                .await
                else {
                    if reopen {
                        begin_shutdown(
                            &mut self.commands,
                            &mut queued_turns,
                            default_thinking,
                            default_service_tier,
                        )
                        .await;
                        intake.close();
                    }
                    continue;
                };
                command
            } else {
                command
            };
            let Command::Prompt {
                key,
                prompt,
                carried_steers,
                execution_operation,
                accepted,
                cancel_on_admission,
                thinking,
                service_tier,
                parent,
                events,
                begun,
                result,
            } = command
            else {
                if let Command::SetModel {
                    model: requested_model,
                    result,
                } = command
                {
                    let outcome = if requested_model == thread_model {
                        Ok(())
                    } else {
                        Err(model_change_locked())
                    };
                    drop(result.send(outcome));
                    continue;
                }
                if let Command::SetThinking { thinking, result } = command {
                    let outcome = validate_model_thinking(thread_model, thinking).map(|()| {
                        default_thinking = thinking;
                    });
                    drop(result.send(outcome));
                    continue;
                }
                if let Command::SetAutoCompactTokenLimit { limit, result } = command {
                    drop(result.send(crate::model::run::set_compaction_trigger(
                        &mut self.spawner.config,
                        limit,
                    )));
                    continue;
                }
                if let Command::SetCompactionThinking { thinking, result } = command {
                    let outcome =
                        set_compaction_thinking(&mut self.spawner.config, thread_model, thinking);
                    drop(result.send(outcome));
                    continue;
                }
                if let Command::SetServiceTier {
                    service_tier,
                    result,
                } = command
                {
                    let outcome = crate::ModelSelection::Codex(thread_model)
                        .capabilities(crate::ModelTransport::Native)
                        .check_service_tier(service_tier)
                        .map(|()| default_service_tier = service_tier);
                    drop(result.send(outcome));
                    continue;
                }
                if let Command::Preconnect { result } = command {
                    let outcome = model
                        .preconnect()
                        .map_or(Ok(()), super::executor::spawn_driver);
                    drop(result.send(outcome));
                    continue;
                }
                if let Command::AppendDeveloperMessage { text, result } = command {
                    let appended: ExecutionFuture<'_, ()> = Box::pin(async {
                        if !pending_developer_messages.is_empty() {
                            pending_developer_messages.push((text, result));
                            return;
                        }
                        if result
                            .prefix()
                            .is_some_and(|prefix| model.developer_notice_current(prefix, &text))
                        {
                            result.skip();
                            return;
                        }
                        let committed = match model.append_developer_message(
                            text,
                            result.prefix(),
                            self.workspace.as_deref(),
                        ) {
                            Ok(snapshot) => {
                                let checkpoint = Arc::new(CommittedSession::new(
                                    Arc::clone(&self.spawner.lineage_id),
                                    thread_model,
                                    default_thinking,
                                    default_service_tier,
                                    self.spawner.config.reasoning_mode,
                                    snapshot,
                                ));
                                match self.execution.commit_checkpoint(&checkpoint).await {
                                    Ok(()) => {
                                        latest_fork_checkpoint = Some(checkpoint);
                                        Ok(())
                                    }
                                    Err(error) => {
                                        *model = model_from_checkpoint(
                                            &self.events,
                                            &self.transport_stats,
                                            &self.tools,
                                            &self.spawner,
                                            &prompt_cache,
                                            latest_fork_checkpoint.as_deref(),
                                            &self.compactions,
                                        );
                                        Err(error)
                                    }
                                }
                            }
                            Err(error) => Err(error),
                        };
                        let reopen = complete_developer_message(result, committed, || {
                            agent_session_context(
                                latest_fork_checkpoint.as_deref(),
                                self.workspace.as_deref(),
                                &self.spawner.context_source,
                            )
                        });
                        if reopen {
                            begin_shutdown(
                                &mut self.commands,
                                &mut queued_turns,
                                default_thinking,
                                default_service_tier,
                            )
                            .await;
                            intake.close();
                        }
                    });
                    appended.await;
                    continue;
                }
                if let Command::Context { result } = command {
                    drop(result.send(agent_session_context(
                        latest_fork_checkpoint.as_deref(),
                        self.workspace.as_deref(),
                        &self.spawner.context_source,
                    )));
                    continue;
                }
                if let Command::SideQuestion { question, result } = command {
                    let checkpoint = match latest_fork_checkpoint.clone() {
                        Some(checkpoint) => Ok(checkpoint),
                        None => model
                            .side_checkpoint(self.workspace.as_deref())
                            .map(|snapshot| {
                                Arc::new(CommittedSession::new(
                                    Arc::clone(&self.spawner.lineage_id),
                                    thread_model,
                                    default_thinking,
                                    default_service_tier,
                                    self.spawner.config.reasoning_mode,
                                    snapshot,
                                ))
                            }),
                    };
                    match checkpoint {
                        Ok(checkpoint) => handle_idle_command(
                            Command::SideQuestion { question, result },
                            Some(&checkpoint),
                            &self.spawner,
                            TurnDefaults {
                                model: thread_model,
                                thinking: default_thinking,
                                service_tier: default_service_tier,
                            }
                            .latest_request(&prompt_cache),
                            session_id.as_str(),
                            self.workspace.clone(),
                            &self.execution,
                        ),
                        Err(error) => drop(result.send(Err(error))),
                    }
                    continue;
                }
                if let Command::InstallCompaction { ticket, result } = command {
                    pending_install = Some((ticket, result));
                    continue;
                }
                if let Command::CaptureCompaction { result } = command {
                    let requested = TurnDefaults {
                        model: thread_model,
                        thinking: default_thinking,
                        service_tier: default_service_tier,
                    }
                    .latest_request(&prompt_cache);
                    let captured = match developer_checkpoint_ready
                        || crate::sim::mutated(crate::sim::Mutation::CaptureBehindFailedTurn)
                    {
                        true => {
                            captured(
                                &self.execution,
                                latest_fork_checkpoint
                                    .as_ref()
                                    .map(|checkpoint| checkpoint.model().clone()),
                                &self.spawner.config,
                                requested,
                                logical_turn_index,
                            )
                            .await
                        }
                        false => Err(unfinished_turn()),
                    };
                    drop(result.send(captured));
                    continue;
                }
                handle_idle_command(
                    command,
                    latest_fork_checkpoint.as_ref(),
                    &self.spawner,
                    TurnDefaults {
                        model: thread_model,
                        thinking: default_thinking,
                        service_tier: default_service_tier,
                    },
                    session_id.as_str(),
                    self.workspace.clone(),
                    &self.execution,
                );
                continue;
            };
            let recovered_operation = execution_operation
                .as_ref()
                .is_some_and(ExecutionOperation::is_recovered);
            let execution_operation = execution_operation.map(ExecutionOperation::into_id);
            let thinking = thinking.unwrap_or(default_thinking);
            let service_tier = service_tier.unwrap_or(default_service_tier);
            if let Err(error) = validate_model_thinking(thread_model, thinking) {
                if let Some(accepted) = accepted {
                    accepted.reply(Ok(execution_operation.clone()));
                }
                if let Some(operation_id) = &execution_operation {
                    self.execution.release_failed(operation_id, &error).await;
                }
                let outcome = self
                    .execution
                    .recover_failure(execution_operation.as_deref(), Err(error))
                    .await;
                drop(result.send(outcome));
                continue;
            }
            if cancel_on_admission && !recovered_operation {
                if let Some(accepted) = accepted {
                    accepted.reply(Ok(execution_operation.clone()));
                }
                queued_turns.push_front(queued_prompt(
                    key,
                    prompt,
                    carried_steers,
                    execution_operation.map(ExecutionOperation::Admitted),
                    true,
                    thinking,
                    service_tier,
                    parent,
                    events,
                    begun,
                    result,
                ));
                continue;
            }
            model.set_host_context(
                self.spawner
                    .host_context
                    .as_ref()
                    .map(Arc::clone)
                    .or_else(|| execution_operation.as_deref().map(Arc::from)),
            );
            turn_index += 1;
            let prompt_content = nanocode_trace::enabled!(
                target: "nanocode",
                nanocode_trace::Level::INFO
            )
            .then(|| serde_json::to_string(&prompt).ok())
            .flatten();
            let turn_span = agent_turn_span(
                parent.as_ref(),
                session_id.as_str(),
                self.spawner.lineage_id.as_ref(),
                &self.origin,
                ReasoningSettings {
                    model: thread_model,
                    mode: self.spawner.config.reasoning_mode,
                    effort: thinking,
                },
                turn_index,
                prompt.text_bytes(),
            );
            drop(parent);
            if let Some(prompt_content) = &prompt_content {
                turn_span.in_scope(|| {
                    info!(
                        target: "nanocode",
                        content_kind = "prompt",
                        content = prompt_content.as_str(),
                        "turn content"
                    );
                });
            }
            let execution_turn = self.execution.start_turn(
                &prompt,
                thinking,
                execution_operation.clone(),
                events.turn_id(),
            );
            let opened = execution_turn.begin(begun, &carried_steers).await;
            if let Some(accepted) = accepted {
                accepted.reply(Ok(execution_operation.clone()));
            }
            let begun = match opened {
                Ok((steers, carried)) => {
                    let mut announced = Ok(steers);
                    for (id, prompt) in &carried_steers {
                        if carried.contains(id)
                            && let Err(error) = self
                                .execution
                                .accepted_input(&events, prompt, "steer", Some(id))
                                .await
                        {
                            announced = Err(error);
                            break;
                        }
                    }
                    announced
                }
                Err(error) => Err(error),
            };
            let retained_steers = match begun {
                Ok(steers) => steers,
                Err(error) => {
                    if crate::sim::mutated(crate::sim::Mutation::RefusedTurnCounted) {
                        logical_owner.clone_from(&execution_operation);
                    }
                    let ended = match &execution_operation {
                        Some(operation_id) => {
                            self.execution.release_failed(operation_id, &error).await
                        }
                        None => false,
                    };
                    let unwritten = match &error {
                        NanocodeError::Backend { source, .. } => source.downcast_ref(),
                        _ => None,
                    };
                    developer_checkpoint_ready &= match unwritten {
                        Some(StoreError::NotCommitted(_)) => {
                            !crate::sim::mutated(crate::sim::Mutation::RejectedStartBlocksInstall)
                        }
                        Some(_) => false,
                        None => {
                            ended
                                && !crate::sim::mutated(
                                    crate::sim::Mutation::RefusedStartBlocksInstall,
                                )
                        }
                    };
                    model.set_events(events);
                    let outcome = self
                        .execution
                        .recover_failure(execution_operation.as_deref(), Err(error))
                        .await;
                    let emitted = match &outcome {
                        Err(error) => model.emit_failed_before_start(
                            &prompt,
                            self.workspace.as_deref(),
                            thinking,
                            service_tier,
                            error,
                        ),
                        Ok(_) => Ok(()),
                    };
                    model.set_events(self.events.clone());
                    let outcome = emitted.and(outcome);
                    let reopen = outcome.as_ref().is_err_and(|error| {
                        error.execution_policy_disposition()
                            == Some(crate::ExecutionPolicyDisposition::Reopen)
                    });
                    drop(result.send(outcome));
                    if reopen {
                        begin_shutdown(
                            &mut self.commands,
                            &mut queued_turns,
                            default_thinking,
                            default_service_tier,
                        )
                        .await;
                        intake.close();
                    }
                    continue;
                }
            };
            let continued = recovered_operation
                && !crate::sim::mutated(crate::sim::Mutation::RetriedTurnCounted)
                && logical_owner
                    .as_deref()
                    .is_some_and(|owner| execution_operation.as_deref() == Some(owner));
            if !continued {
                logical_turn_index = logical_turn_index.saturating_add(1);
            }
            logical_owner = execution_operation.as_deref().map(str::to_owned);
            let execution_base_checkpoint = execution_operation
                .as_ref()
                .map(|_| latest_fork_checkpoint.clone());
            let execution_steps = execution_turn.steps();
            let (steer_preempt, steer_preempt_rx) = watch::channel(0_u64);
            let steer_rx: SteerQueue = Arc::default();
            let steers = Arc::downgrade(&steer_rx);
            let mut accepted_steers = retained_steers
                .iter()
                .filter(|steer| steer.model_call_index.is_none())
                .map(|steer| {
                    (
                        steer.message_id.clone(),
                        SteerReceipt {
                            durable_index: steer.durable_index,
                            delivery: Arc::clone(&steer.delivery),
                        },
                    )
                })
                .collect();
            let mut steer_ids = std::collections::HashMap::<String, (String, bool)>::new();
            let model_call_index = Arc::new(std::sync::atomic::AtomicU32::new(1));
            let (cancel, cancel_rx) = oneshot::channel();
            let (fork_snapshots, mut fork_snapshot_rx) = watch::channel(None);
            let mut fork_snapshots_open = true;
            let mut cancel = Some(cancel);
            if cancel_on_admission && let Some(cancel) = cancel.take() {
                let _ = cancel.send(());
            }
            let mut cancel_result = None;
            if events.gated() {
                self.shutdown.bind_gate(Some((key, events.clone())));
            }
            let input_events = events.clone();
            model.set_events(events);
            model.set_compaction_thinking(self.spawner.config.compaction_thinking);
            model.set_compaction_trigger(self.spawner.config.auto_compact_token_limit);
            model.set_defaults(crate::durability::Settings::new(
                default_thinking,
                default_service_tier,
                self.spawner.config.reasoning_mode,
            ));
            let mut execution: ExecutionFuture<'_, Result<ModelTurnEnd>> = Box::pin(
                model
                    .execute(
                        prompt,
                        self.workspace.clone(),
                        thinking,
                        service_tier,
                        logical_turn_index,
                        TurnSteering {
                            preempt: steer_preempt_rx,
                            receiver: steer_rx,
                            retained: retained_steers,
                            model_call_index: Arc::clone(&model_call_index),
                            ending: TurnEnding {
                                requested: Arc::clone(&self.ending_turn),
                                key: key.0,
                            },
                        },
                        cancel_rx,
                        fork_snapshots,
                        execution_steps,
                    )
                    .instrument(turn_span.clone()),
            );
            let mut before_install = None;
            let completed = loop {
                if !intake.is_open() {
                    break (&mut execution).await;
                }
                let gated = input_events.gated();
                let wait_for_command = gated && !self.commands.is_empty();
                let next = std::future::poll_fn(|cx| {
                    if !gated
                        && !self.commands.is_empty()
                        && !crate::sim::mutated(crate::sim::Mutation::OverflowPassesCancel)
                        && let Some(phase) = self.compactions.compactor().overflow_phase()
                    {
                        let OverflowPhase::Installable(id) = phase else {
                            before_install = None;
                            return self.commands.poll_recv(cx).map(Either::Right);
                        };
                        if before_install
                            .as_ref()
                            .is_none_or(|(ticket, _)| *ticket != id)
                            || crate::sim::mutated(crate::sim::Mutation::OverflowDrainsRefills)
                        {
                            before_install = Some((id, self.commands.len()));
                        }
                        if let Some((_, remaining)) = &mut before_install
                            && *remaining > 0
                        {
                            let command = std::task::ready!(self.commands.poll_recv(cx));
                            *remaining -= 1;
                            return Poll::Ready(Either::Right(command));
                        }
                    }
                    before_install = None;
                    if !wait_for_command && let Poll::Ready(outcome) = execution.as_mut().poll(cx) {
                        return Poll::Ready(Either::Left(outcome));
                    }
                    self.commands.poll_recv(cx).map(Either::Right)
                });
                nanocode_sync::select! {
                    changed = fork_snapshot_rx.changed(), if fork_snapshots_open => {
                        if changed.is_err() {
                            fork_snapshots_open = false;
                            continue;
                        }
                        let snapshot = fork_snapshot_rx.borrow_and_update().clone();
                        if let Some(snapshot) = snapshot {
                            latest_fork_checkpoint = Some(Arc::new(CommittedSession::new(
                                Arc::clone(&self.spawner.lineage_id),
                                thread_model,
                                default_thinking,
                                default_service_tier,
                    self.spawner.config.reasoning_mode,
                                snapshot,
                            )));
                        }
                    }
                    event = next => {
                        let command = match event {
                            Either::Left(outcome) => break outcome,
                            Either::Right(command) => command,
                        };
                        let mut reopen = false;
                        let command = match command {
                            Some(command) => match Box::pin(accept_execution_command(
                                Admitting {
                                    execution: &self.execution,
                                    checkpoints: &self.checkpoints,
                                    live: latest_fork_checkpoint.as_ref(),
                                    config: &self.spawner.config,
                                    default_thinking,
                                    opens: Opens::Queued,
                                },
                                command,
                                &mut reopen,
                            )).await {
                                Some(command) => Some(command),
                                None if reopen => None,
                                None => continue,
                            },
                            None => None,
                        };
                        if reopen {
                            if let Some(cancel) = cancel.take() {
                                let _ = cancel.send(());
                            }
                            begin_shutdown(
                                &mut self.commands,
                                &mut queued_turns,
                                default_thinking,
                                default_service_tier,
                            )
                            .await;
                            intake.close();
                            break (&mut execution).await;
                        }
                        match command {
                            Some(Command::Prompt {
                                key,
                                prompt,
                                carried_steers,
                                execution_operation,
                                accepted: _,
                                cancel_on_admission,
                                thinking: _,
                                service_tier: _,
                                parent,
                                events,
                                begun,
                                result,
                            }) => {
                                queued_turns.push_back(queued_prompt(
                                    key,
                                    prompt,
                                    carried_steers,
                                    execution_operation,
                                    cancel_on_admission,
                                    default_thinking,
                                    default_service_tier,
                                    parent,
                                    events,
                                    begun,
                                    result,
                                ));
                            }
                            Some(Command::Steer { key: target, prompt, result }) => {
                                if target != key {
                                    drop(result.send(Err(NanocodeError::TurnNotSteerable)));
                                    continue;
                                }
                                let outcome = accept_turn_steer(
                                    self.ending_turn.read(|turn| *turn == Some(key.0)),
                                    &self.execution,
                                    &input_events,
                                    &steers,
                                    &steer_preempt,
                                    &mut accepted_steers,
                                    None,
                                    &execution_turn,
                                    &model_call_index,
                                    prompt,
                                    SteerPriority::Next,
                                )
                                .await;
                                let reopen = outcome_requires_reopen(&outcome);
                                drop(result.send(outcome));
                                if reopen {
                                    if let Some(cancel) = cancel.take() {
                                        let _ = cancel.send(());
                                    }
                                    begin_shutdown(
                                        &mut self.commands,
                                        &mut queued_turns,
                                        default_thinking,
                                        default_service_tier,
                                    )
                                    .await;
                                    intake.close();
                                    break (&mut execution).await;
                                }
                            }
                            Some(Command::SteerWithId { key: target, id, prompt, priority, result }) => {
                                if target != key {
                                    drop(result.send(Err(NanocodeError::TurnNotSteerable)));
                                    continue;
                                }
                                let receipt = match (!execution_turn.supports_steer_receipts()).then(|| serde_json::to_string(&prompt)).transpose() {
                                    Ok(receipt) => receipt,
                                    Err(error) => {
                                        drop(result.send(Err(NanocodeError::InvalidRequest(error.to_string()))));
                                        continue;
                                    }
                                };
                                if let Some(input) = &receipt && let Some((known, withdrawn)) = steer_ids.get(&id) {
                                    drop(result.send(if known != input {
                                        Err(NanocodeError::InvalidRequest(format!("steering message `{id}` already has different input")))
                                    } else if *withdrawn {
                                        Err(NanocodeError::InvalidRequest(format!("steering message `{id}` was withdrawn")))
                                    } else {
                                        Ok(())
                                    }));
                                    continue;
                                }
                                let outcome = accept_turn_steer(self.ending_turn.read(|turn| *turn == Some(key.0)), &self.execution, &input_events, &steers, &steer_preempt, &mut accepted_steers, Some(id.clone()), &execution_turn, &model_call_index, prompt, priority).await;
                                if let Some(input) = receipt && outcome.is_ok() {
                                    steer_ids.insert(id, (input, false));
                                }
                                let reopen = outcome_requires_reopen(&outcome);
                                drop(result.send(outcome));
                                if reopen {
                                    if let Some(cancel) = cancel.take() { let _ = cancel.send(()); }
                                    begin_shutdown(&mut self.commands, &mut queued_turns, default_thinking, default_service_tier).await;
                                    intake.close();
                                    break (&mut execution).await;
                                }
                            }
                            Some(Command::WithdrawSteer { key: target, id, result }) => {
                                let outcome = if target == key {
                                    match accepted_steers.last() {
                                        Some((Some(retained_id), steer)) if *retained_id == id => execution_turn.withdraw_steer(steer).await,
                                        _ => Ok(false),
                                    }
                                } else { Ok(false) };
                                if matches!(outcome, Ok(true)) {
                                    if let Some((_, withdrawn)) = steer_ids.get_mut(&id) {
                                        *withdrawn = true;
                                    }
                                    accepted_steers.pop();
                                }
                                let reopen = outcome_requires_reopen(&outcome);
                                drop(result.send(outcome));
                                if reopen {
                                    if let Some(cancel) = cancel.take() { let _ = cancel.send(()); }
                                    begin_shutdown(&mut self.commands, &mut queued_turns, default_thinking, default_service_tier).await;
                                    intake.close();
                                    break (&mut execution).await;
                                }
                            }
                            Some(Command::RoutePrompt {
                                key: route_key,
                                prompt,
                                request_id,
                                cancel_on_admission,
                                parent,
                                events,
                                begun,
                                turn_result,
                                route_result,
                            }) => {
                                if let Some(id) = &request_id {
                                    match self.execution.identified_steer_accepted(id.clone(), &prompt).await {
                                        Ok(true) => {
                                            drop(route_result.send(Ok(PromptRouteKind::Steered)));
                                            continue;
                                        }
                                        Ok(false) => {}
                                        Err(error) => {
                                            drop(route_result.send(Err(error)));
                                            continue;
                                        }
                                    }
                                }
                                let unfinished = match &request_id {
                                    Some(id) => self.execution.unfinished_operation(id.clone()).await,
                                    None => Ok(false),
                                };
                                let outcome = match unfinished {
                                    Ok(true) => Err(NanocodeError::TurnNotSteerable),
                                    Ok(false) => accept_turn_steer(
                                        self.ending_turn.read(|turn| *turn == Some(key.0)),
                                        &self.execution,
                                        &input_events,
                                        &steers,
                                        &steer_preempt,
                                        &mut accepted_steers,
                                        request_id.clone(),
                                        &execution_turn,
                                        &model_call_index,
                                        prompt.clone(),
                                        SteerPriority::Next,
                                    )
                                    .await
                                    .map(|()| PromptRouteKind::Steered),
                                    Err(error) => Err(error),
                                };
                                if matches!(outcome, Err(NanocodeError::TurnNotSteerable)) {
                                    let mut reopen = false;
                                    let routed = Box::pin(accept_idle_route(
                                        Admitting {
                                            execution: &self.execution,
                                            checkpoints: &self.checkpoints,
                                            live: latest_fork_checkpoint.as_ref(),
                                            config: &self.spawner.config,
                                            default_thinking,
                                            opens: Opens::Queued,
                                        },
                                        Command::RoutePrompt { key: route_key, prompt, request_id, cancel_on_admission, parent, events, begun, turn_result, route_result },
                                        &mut reopen,
                                    ))
                                    .await;
                                    if let Some(Command::Prompt { key, prompt, execution_operation, cancel_on_admission, parent, events, begun, result, .. }) = routed {
                                        queued_turns.push_back(queued_prompt(
                                            key,
                                            prompt,
                                            Vec::new(),
                                            execution_operation,
                                            cancel_on_admission,
                                            default_thinking,
                                            default_service_tier,
                                            parent,
                                            events,
                                            begun,
                                            result,
                                        ));
                                    }
                                    if reopen {
                                        if let Some(cancel) = cancel.take() {
                                            let _ = cancel.send(());
                                        }
                                        begin_shutdown(
                                            &mut self.commands,
                                            &mut queued_turns,
                                            default_thinking,
                                            default_service_tier,
                                        )
                                        .await;
                                        intake.close();
                                        break (&mut execution).await;
                                    }
                                    continue;
                                }
                                let reopen = outcome_requires_reopen(&outcome);
                                drop(route_result.send(outcome));
                                if reopen {
                                    if let Some(cancel) = cancel.take() {
                                        let _ = cancel.send(());
                                    }
                                    begin_shutdown(
                                        &mut self.commands,
                                        &mut queued_turns,
                                        default_thinking,
                                        default_service_tier,
                                    )
                                    .await;
                                    intake.close();
                                    break (&mut execution).await;
                                }
                            }
                            Some(Command::Cancel { key: target, result: cancellation }) => {
                                if target != key {
                                    let outcome = match queued_execution_operation(
                                        &queued_turns,
                                        target,
                                    ) {
                                        Some((operation, prompt)) => {
                                            let recovered = operation
                                                .as_ref()
                                                .is_some_and(ExecutionOperation::is_recovered);
                                            let (persisted, committed) = match operation.as_ref() {
                                                Some(operation) if !recovered => (
                                                    Box::pin(self.execution.cancel_operation(operation.id(), &prompt)).await,
                                                    true,
                                                ),

                                                Some(operation) => (
                                                    Ok(()),
                                                    self.execution
                                                        .cancel_unstarted(operation.id())
                                                        .await,
                                                ),
                                                None => (Ok(()), false),
                                            };
                                            persisted.and_then(|()| {
                                                if settle_cancelled_queued_turn(
                                                    &mut queued_turns,
                                                    target,
                                                    recovered,
                                                    committed,
                                                    &self.spawner.config,
                                                ) {
                                                    Ok(())
                                                } else {
                                                    Err(NanocodeError::TurnNotCancellable)
                                                }
                                            })
                                        }
                                        None => Err(NanocodeError::TurnNotCancellable),
                                    };
                                    let reopen = outcome_requires_reopen(&outcome);
                                    drop(cancellation.send(outcome));
                                    if reopen {
                                        if let Some(cancel) = cancel.take() {
                                            let _ = cancel.send(());
                                        }
                                        begin_shutdown(
                                            &mut self.commands,
                                            &mut queued_turns,
                                            default_thinking,
                                            default_service_tier,
                                        )
                                        .await;
                                        intake.close();
                                        break (&mut execution).await;
                                    }
                                    continue;
                                }
                                let Some(cancel) = cancel.take() else {
                                    drop(cancellation.send(Err(
                                        NanocodeError::TurnNotCancellable,
                                    )));
                                    continue;
                                };
                                let _ = cancel.send(());
                                cancel_result = Some(cancellation);
                                break (&mut execution).await;
                            }
                            Some(Command::CancelActive { result: cancellation }) => {
                                let Some(cancel) = cancel.take() else {
                                    drop(cancellation.send(Err(
                                        NanocodeError::TurnNotCancellable,
                                    )));
                                    continue;
                                };
                                let _ = cancel.send(());
                                cancel_result = Some(cancellation);
                                break (&mut execution).await;
                            }
                            Some(Command::SideQuestion { question, result }) => {
                                let side_checkpoint = prompt_cache
                                    .live()
                                    .or_else(|| fork_snapshot_rx.borrow().clone())
                                    .map(|snapshot| {
                                        Arc::new(CommittedSession::new(
                                            Arc::clone(&self.spawner.lineage_id),
                                            thread_model,
                                            default_thinking,
                                            default_service_tier,
                    self.spawner.config.reasoning_mode,
                                            snapshot,
                                        ))
                                    })
                                    .or_else(|| latest_fork_checkpoint.clone());
                                handle_idle_command(
                                    Command::SideQuestion { question, result },
                                    side_checkpoint.as_ref(),
                                    &self.spawner,
                                    TurnDefaults {
                                        model: thread_model,
                                        thinking: default_thinking,
                                        service_tier: default_service_tier,
                                    }
                                    .latest_request(&prompt_cache),
                                    session_id.as_str(),
                                    self.workspace.clone(),
                                    &self.execution,
                                );
                            }
                            Some(command @ (Command::ChildSnapshot { .. } | Command::Fork { .. } | Command::Spawn { .. } | Command::SpawnBatch { .. } | Command::GenerateTitle { .. })) => {
                                if let Some(snapshot) =
                                    fork_snapshot_rx.borrow_and_update().clone()
                                {
                                    latest_fork_checkpoint =
                                        Some(Arc::new(CommittedSession::new(
                                            Arc::clone(&self.spawner.lineage_id),
                                            thread_model,
                                            default_thinking,
                                            default_service_tier,
                    self.spawner.config.reasoning_mode,
                                            snapshot,
                                        )));
                                }
                                handle_idle_command(
                                    command,
                                    latest_fork_checkpoint.as_ref(),
                                    &self.spawner,
                                    TurnDefaults {
                                        model: thread_model,
                                        thinking: default_thinking,
                                        service_tier: default_service_tier,
                                    },
                                    session_id.as_str(),
                                    self.workspace.clone(),
                                    &self.execution,
                                );
                            }
                            Some(Command::SetThinking { thinking, result }) => {
                                let outcome = validate_model_thinking(
                                    thread_model,
                                    thinking,
                                )
                                .map(|()| {
                                    default_thinking = thinking;
                                });
                                drop(result.send(outcome));
                            }
                            Some(Command::Preconnect { result }) => {
                                drop(result.send(Ok(())));
                            }
                            Some(Command::SetAutoCompactTokenLimit { limit, result }) => {
                                drop(result.send(crate::model::run::set_compaction_trigger(&mut self.spawner.config, limit)));
                            }
                            Some(Command::SetCompactionThinking { thinking, result }) => {
                                let outcome = set_compaction_thinking(&mut self.spawner.config, thread_model, thinking);
                                drop(result.send(outcome));
                            }
                            Some(Command::SetServiceTier { service_tier, result }) => {
                                let outcome = crate::ModelSelection::Codex(thread_model)
                                    .capabilities(crate::ModelTransport::Native)
                                    .check_service_tier(service_tier)
                                    .map(|()| default_service_tier = service_tier);
                                drop(result.send(outcome));
                            }
                            Some(Command::SetModel { result, .. }) => {
                                drop(result.send(Err(model_change_locked())));
                            }
                            Some(Command::AppendDeveloperMessage { text, result }) => {
                                pending_developer_messages.push((text, result));
                            }
                            Some(Command::Context { result }) => {
                                let checkpoint = fork_snapshot_rx
                                    .borrow_and_update()
                                    .clone()
                                    .map(|checkpoint| {
                                        Arc::new(CommittedSession::new(
                                            Arc::clone(&self.spawner.lineage_id),
                                            thread_model,
                                            default_thinking,
                                            default_service_tier,
                    self.spawner.config.reasoning_mode,
                                            checkpoint,
                                        ))
                                    })
                                    .or_else(|| latest_fork_checkpoint.clone());
                                drop(result.send(agent_session_context(
                                    checkpoint.as_deref(),
                                    self.workspace.as_deref(),
                                    &self.spawner.context_source,
                                )));
                            }
                            Some(Command::ContextBudget { result }) => {
                                let estimated_input = fork_snapshot_rx
                                    .borrow()
                                    .as_ref()
                                    .map(|checkpoint| checkpoint.active_context_tokens())
                                    .or_else(|| {
                                        latest_fork_checkpoint
                                            .as_ref()
                                            .map(|checkpoint| checkpoint.model().active_context_tokens())
                                    })
                                    .unwrap_or(0);
                                drop(result.send(Ok(crate::model::run::context_budget(
                                    &self.spawner.config,
                                    thread_model,
                                    &self.spawner.context_source.session_context().settings,
                                    estimated_input,
                                ))));
                            }
                            Some(Command::PrepareCompaction { source, run, result }) => {
                                spawn_summary(&self.spawner, &session_id, source, run, result);
                            }
                            Some(Command::InstallCompaction { ticket, result }) => {
                                pending_install = Some((ticket, result));
                            }
                            Some(Command::CaptureCompaction { result }) => {
                                let requested = TurnDefaults {
                                    model: thread_model,
                                    thinking,
                                    service_tier,
                                };
                                let checkpoint = fork_snapshot_rx.borrow().clone().or_else(|| {
                                    latest_fork_checkpoint
                                        .as_ref()
                                        .map(|checkpoint| checkpoint.model().clone())
                                });
                                drop(result.send(captured(
                                    &self.execution,
                                    checkpoint,
                                    &self.spawner.config,
                                    requested,
                                    logical_turn_index,
                                ).await));
                            }
                            Some(Command::Shutdown) => {
                                if let Some(cancel) = cancel.take() {
                                    let _ = cancel.send(());
                                }
                                begin_shutdown(
                                    &mut self.commands,
                                    &mut queued_turns,
                                    default_thinking,
                                    default_service_tier,
                                )
                                .await;
                                intake.close();
                            }
                            None => {
                                intake = Intake::Detached;
                            }
                        }
                    }
                }
            };
            drop(execution);
            if input_events.gated() {
                self.shutdown.bind_gate(None);
            }
            let completed = match completed {
                Ok(ended) => {
                    model
                        .settle(ended, matches!(intake, Intake::Closed))
                        .instrument(turn_span.clone())
                        .await
                }
                Err(error) => Err(error),
            };
            let mut terminal_failure_committed = false;
            let mut provider_requires_stop = false;
            let mut failed_unsaved = false;
            let (outcome, was_cancelled, cancellation_persisted): (
                Result<TurnResult>,
                bool,
                Option<Result<()>>,
            ) = match completed {
                Ok(ModelTurnOutcome::Completed(completed)) => {
                    let CompletedModelTurn {
                        final_message,
                        usage,
                        checkpoint,
                    } = completed;
                    let checkpoint = Arc::new(CommittedSession::new(
                        Arc::clone(&self.spawner.lineage_id),
                        thread_model,
                        default_thinking,
                        default_service_tier,
                        self.spawner.config.reasoning_mode,
                        checkpoint,
                    ));
                    let execution_turn =
                        execution_turn.completed(final_message.clone(), usage.clone());
                    let committed = Box::pin(
                        self.execution
                            .persist(&checkpoint, execution_turn)
                            .instrument(turn_span.clone()),
                    )
                    .await;
                    if committed.is_ok() {
                        terminal_failure_committed = true;
                        latest_fork_checkpoint = Some(Arc::clone(&checkpoint));
                    }
                    let persisted = committed;
                    (
                        persisted.map(|()| TurnResult {
                            request_id: execution_operation.clone(),
                            turn_id: None,
                            final_message,
                            usage: Some(usage),
                            boundary: Some(self.checkpoints.live(
                                checkpoint,
                                thinking,
                                service_tier,
                            )),
                        }),
                        false,
                        None,
                    )
                }
                Ok(ModelTurnOutcome::Cancelled(_)) if matches!(intake, Intake::Closed) => {
                    if let Some(operation_id) = &execution_operation {
                        self.execution.release_claim(operation_id).await;
                    }
                    model.replace_client((self.spawner.service_factory)(Arc::clone(
                        &self.spawner.config,
                    )));
                    (Err(NanocodeError::TurnStopped), true, None)
                }
                Ok(ModelTurnOutcome::Cancelled(checkpoint)) => {
                    let checkpoint = Arc::new(CommittedSession::new(
                        Arc::clone(&self.spawner.lineage_id),
                        thread_model,
                        default_thinking,
                        default_service_tier,
                        self.spawner.config.reasoning_mode,
                        checkpoint,
                    ));
                    let execution_turn = execution_turn.interrupted();
                    let committed = Box::pin(
                        self.execution
                            .persist(&checkpoint, execution_turn)
                            .instrument(turn_span.clone()),
                    )
                    .await;
                    if committed.is_ok() {
                        terminal_failure_committed = true;
                        latest_fork_checkpoint = Some(Arc::clone(&checkpoint));
                    }
                    let (persisted, cancellation_persisted) = match committed {
                        Ok(()) => (Ok(()), Ok(())),
                        Err(error) => (Err(duplicate_policy_error(&error)), Err(error)),
                    };
                    model.replace_client((self.spawner.service_factory)(Arc::clone(
                        &self.spawner.config,
                    )));
                    (
                        persisted.and(Err(NanocodeError::TurnCancelled)),
                        true,
                        Some(cancellation_persisted),
                    )
                }
                Ok(ModelTurnOutcome::Failed { error, checkpoint }) => {
                    provider_requires_stop = error_requires_stop(&error);
                    let checkpoint = Arc::new(CommittedSession::new(
                        Arc::clone(&self.spawner.lineage_id),
                        thread_model,
                        default_thinking,
                        default_service_tier,
                        self.spawner.config.reasoning_mode,
                        checkpoint,
                    ));
                    match error.execution_policy_disposition() {
                        Some(crate::ExecutionPolicyDisposition::Reopen) => {
                            (Err(error), false, None)
                        }
                        _ => {
                            let retryable = error.leaves_turn_open()
                                && (error.responses_error().is_some()
                                    || !crate::sim::mutated(
                                        crate::sim::Mutation::RetryableFailureEnded,
                                    ));
                            let execution_turn =
                                execution_turn.failed(error.to_string(), retryable);
                            let committed = Box::pin(
                                self.execution
                                    .persist(&checkpoint, execution_turn)
                                    .instrument(turn_span.clone()),
                            )
                            .await;
                            if committed.is_ok() && !retryable {
                                latest_fork_checkpoint = Some(checkpoint);
                                terminal_failure_committed = true;
                            }
                            let persisted = committed;
                            (persisted.and(Err(error)), false, None)
                        }
                    }
                }
                Err(error) => {
                    provider_requires_stop = error_requires_stop(&error);
                    match error.execution_policy_disposition() {
                        Some(crate::ExecutionPolicyDisposition::Reopen) => {
                            (Err(error), false, None)
                        }
                        _ => {
                            let persisted = self
                                .execution
                                .fail_without_checkpoint(execution_turn, &error)
                                .instrument(turn_span.clone())
                                .await;
                            failed_unsaved = matches!(persisted, Ok(true));
                            (persisted.and(Err(error)), false, None)
                        }
                    }
                }
            };
            let committed_failure = match &outcome {
                Err(error) if terminal_failure_committed && execution_operation.is_some() => {
                    Some(run_failure(error))
                }
                _ => None,
            };
            let outcome = match outcome {
                Err(NanocodeError::TurnStopped) => Err(NanocodeError::TurnStopped),
                outcome => {
                    self.execution
                        .recover_failure(execution_operation.as_deref(), outcome)
                        .await
                }
            };

            if terminal_failure_committed
                && let (Some(operation), Some(checkpoint)) =
                    (&execution_operation, &latest_fork_checkpoint)
            {
                self.compactions
                    .compactor()
                    .turn_ended(operation, checkpoint.model().history().len());
            }

            let terminal = match &outcome {
                Ok(_) => "completed",
                Err(NanocodeError::TurnCancelled | NanocodeError::TurnStopped) => "cancelled",
                Err(_) => "failed",
            };
            let emitted =
                model.emit_terminal_with_error(terminal, outcome.as_ref().err(), committed_failure);
            let outcome = match outcome {
                Err(error)
                    if matches!(
                        error.execution_policy_disposition(),
                        Some(
                            crate::ExecutionPolicyDisposition::Retry
                                | crate::ExecutionPolicyDisposition::Reopen
                        )
                    ) =>
                {
                    Err(error)
                }
                outcome => emitted.and(outcome),
            };
            if !intake.is_open()
                && !terminal_failure_committed
                && let Err(error) = &outcome
                && !matches!(
                    error,
                    NanocodeError::TurnCancelled | NanocodeError::TurnStopped
                )
            {
                shutdown_failures.push(error.to_string());
            }
            let mut reopen_after_turn =
                requires_reopen_after_turn(provider_requires_stop, &outcome);
            if outcome.is_err()
                && !terminal_failure_committed
                && let (Some(base_checkpoint), Some(operation)) =
                    (execution_base_checkpoint, &execution_operation)
            {
                let refolded = match intake.is_open() && !reopen_after_turn {
                    true => {
                        refolded(
                            &self.execution,
                            operation,
                            &self.spawner,
                            &self.tools,
                            &session_id,
                            model.history_revision(),
                        )
                        .await
                    }
                    false => Ok(None),
                };
                let prepared = refolded.unwrap_or_else(|error| {
                    nanocode_trace::error!(%error, "a failed Codex turn did not fold");
                    reopen_after_turn = true;
                    None
                });
                latest_fork_checkpoint = match &prepared {
                    Some(prepared) => Some(Arc::new(CommittedSession::new(
                        Arc::clone(&self.spawner.lineage_id),
                        thread_model,
                        default_thinking,
                        default_service_tier,
                        self.spawner.config.reasoning_mode,
                        prepared.checkpoint.clone(),
                    ))),
                    None => base_checkpoint,
                };
                *model = model_from_prepared(
                    &self.events,
                    &self.transport_stats,
                    &self.tools,
                    &self.spawner,
                    &prompt_cache,
                    prepared.or_else(|| {
                        prepared_base(
                            latest_fork_checkpoint.as_deref(),
                            &self.spawner,
                            &self.tools,
                        )
                    }),
                    &self.compactions,
                );
                if failed_unsaved && let Some(checkpoint) = &latest_fork_checkpoint {
                    self.compactions
                        .compactor()
                        .turn_ended(operation, checkpoint.model().history().len());
                }
            }
            model.set_events(self.events.clone());
            turn_span.record(
                "status",
                if was_cancelled {
                    "cancelled"
                } else if outcome.is_ok() {
                    "completed"
                } else {
                    "failed"
                },
            );
            turn_span.record(
                "otel.status_code",
                if outcome.is_ok() { "OK" } else { "ERROR" },
            );
            if intake.is_open() && reopen_after_turn {
                begin_shutdown(
                    &mut self.commands,
                    &mut queued_turns,
                    default_thinking,
                    default_service_tier,
                )
                .await;
                intake.close();
            }
            drop(result.send(outcome));
            if reopen_after_turn {
                for (_, message_result) in pending_developer_messages.drain(..) {
                    message_result.fail(NanocodeError::AgentStopped);
                }
            }
            developer_checkpoint_ready = !reopen_after_turn
                && (terminal_failure_committed || failed_unsaved || execution_operation.is_none());
            if intake.is_open() && reopen_after_turn {
                begin_shutdown(
                    &mut self.commands,
                    &mut queued_turns,
                    default_thinking,
                    default_service_tier,
                )
                .await;
                intake.close();
            }
            if let Some(cancel_result) = cancel_result {
                let outcome = cancellation_persisted.unwrap_or_else(|| {
                    if was_cancelled {
                        Ok(())
                    } else {
                        Err(NanocodeError::TurnNotCancellable)
                    }
                });
                drop(cancel_result.send(outcome));
            }
        }
    }
}

struct Admitting<'a> {
    execution: &'a Execution,
    checkpoints: &'a Arc<CheckpointSource>,
    live: Option<&'a Arc<CommittedSession>>,
    config: &'a ModelConfig,
    default_thinking: Thinking,
    opens: Opens,
}

#[derive(Clone, Copy)]
enum Opens {
    Now,
    Queued,
}

impl Opens {
    async fn accepted(
        self,
        accepted: Acceptance,
        begun: Option<&TurnBegun>,
        operation: &str,
    ) -> Option<Acceptance> {
        match self {
            Self::Now => Some(accepted),
            Self::Queued => {
                if let Some(begun) = begun
                    && crate::sim::mutated(crate::sim::Mutation::QueuedPromptWritten)
                {
                    drop(begun().await);
                }
                accepted.reply(Ok(Some(operation.to_owned())));
                None
            }
        }
    }
}

enum Intake {
    Open,
    Closed,
    Detached,
}

impl Intake {
    const fn is_open(&self) -> bool {
        matches!(self, Self::Open)
    }

    const fn close(&mut self) {
        if self.is_open() {
            *self = Self::Closed;
        }
    }
}

fn duplicate_policy_error(error: &NanocodeError) -> NanocodeError {
    match error {
        NanocodeError::ExecutionPolicy {
            layer,
            disposition,
            source,
        } => NanocodeError::ExecutionPolicy {
            layer,
            disposition: *disposition,
            source: Arc::clone(source),
        },
        error => NanocodeError::InvalidExecutionPolicy(error.to_string()),
    }
}

fn complete_developer_message(
    result: super::turn::DeveloperMessageResult,
    committed: Result<()>,
    context: impl FnOnce() -> Result<AgentSessionContext>,
) -> bool {
    match result {
        super::turn::DeveloperMessageResult::Context(result) => {
            let outcome = committed.and_then(|()| context());
            let reopen = outcome_requires_reopen(&outcome);
            drop(result.send(outcome));
            reopen
        }
        super::turn::DeveloperMessageResult::Notice { result, .. } => {
            let outcome = committed.map(|()| true);
            let reopen = outcome_requires_reopen(&outcome);
            drop(result.send(outcome));
            reopen
        }
    }
}

fn outcome_requires_reopen<T>(outcome: &Result<T>) -> bool {
    outcome.as_ref().is_err_and(|error| {
        matches!(
            error.execution_policy_disposition(),
            Some(crate::ExecutionPolicyDisposition::Reopen)
        ) || error_requires_stop(error)
    })
}

fn requires_reopen_after_turn<T>(provider_requires_stop: bool, outcome: &Result<T>) -> bool {
    provider_requires_stop || outcome_requires_reopen(outcome)
}

pub(super) fn error_requires_stop(error: &NanocodeError) -> bool {
    match error {
        NanocodeError::Shutdown(source) => error_requires_stop(source),
        _ => error
            .responses_error()
            .is_some_and(|source| source.is_misalignment_policy_violation()),
    }
}

#[allow(clippy::too_many_arguments)]
async fn accept_turn_steer(
    ending: bool,
    execution: &Execution,
    events: &EventSink,
    steers: &SteerSender,
    preempt: &watch::Sender<u64>,
    accepted: &mut Vec<(Option<String>, SteerReceipt)>,
    id: Option<String>,
    execution_turn: &ExecutionTurn,
    model_call_index: &std::sync::atomic::AtomicU32,
    prompt: Prompt,
    priority: SteerPriority,
) -> Result<()> {
    if ending {
        return Err(NanocodeError::TurnNotSteerable);
    }
    let accepted_at = nanocode_platform::now();
    let steers = steers.upgrade().ok_or(NanocodeError::TurnNotSteerable)?;
    accepted.retain(|receipt| receipt.1.delivery.get() == SteerDelivery::Pending);

    let call_index = model_call_index.load(std::sync::atomic::Ordering::Acquire);
    let Some(mut steer) = execution_turn
        .accept_steer(prompt.clone(), id.clone(), call_index)
        .await?
    else {
        return Ok(());
    };
    steer.due = match priority {
        _ if crate::sim::mutated(crate::sim::Mutation::NowWaits)
            && priority == SteerPriority::Now =>
        {
            None
        }
        SteerPriority::Now => Some(accepted_at),
        SteerPriority::NextWithin(_)
            if crate::sim::mutated(crate::sim::Mutation::SteerDeadlineIgnored) =>
        {
            None
        }
        SteerPriority::NextWithin(after) => accepted_at.checked_add(after),
        SteerPriority::Next => None,
    };
    steer.cuts = priority == SteerPriority::Now
        && !crate::sim::mutated(crate::sim::Mutation::NowWaits)
        && !crate::sim::mutated(crate::sim::Mutation::NowKeepsOutput);
    execution
        .accepted_input(events, &prompt, "steer", id.as_deref())
        .await?;
    accepted.push((
        id,
        SteerReceipt {
            durable_index: steer.durable_index,
            delivery: Arc::clone(&steer.delivery),
        },
    ));
    steers.push(steer);
    preempt.send_modify(|generation| *generation = generation.wrapping_add(1));
    Ok(())
}

pub(super) const fn unfinished_turn() -> NanocodeError {
    NanocodeError::CompactionRefused(CompactionRefusal::UnfinishedTurn)
}

async fn captured(
    execution: &Execution,
    checkpoint: Option<ModelCheckpoint>,
    config: &Arc<ModelConfig>,
    requested: TurnDefaults,
    logical_turn: u64,
) -> Result<Option<Captured<Compactions>>> {
    let Some(checkpoint) = checkpoint else {
        return Ok(None);
    };
    let captured = checkpoint.captured(
        Arc::clone(config),
        requested.model,
        requested.thinking,
        requested.service_tier,
        config.compaction_thinking,
        logical_turn,
    );
    if captured.is_some() {
        execution.validate_compaction().await?;
    }
    Ok(captured)
}

async fn commit_developer_message(
    model: &mut ModelRun,
    execution: &Execution,
    lineage_id: Arc<str>,
    (model_name, thinking, service_tier, reasoning_mode): (
        Model,
        Thinking,
        ServiceTier,
        ReasoningMode,
    ),
    (text, prefix): (String, Option<&str>),
    workspace: Option<&str>,
) -> Result<Option<Arc<CommittedSession>>> {
    let snapshot = model.append_developer_message(text, prefix, workspace)?;
    let checkpoint = Arc::new(CommittedSession::new(
        lineage_id,
        model_name,
        thinking,
        service_tier,
        reasoning_mode,
        snapshot,
    ));
    execution.commit_checkpoint(&checkpoint).await?;
    Ok(Some(checkpoint))
}

async fn refolded(
    execution: &Execution,
    operation: &str,
    spawner: &BranchSpawner,
    tools: &SessionTools,
    session_id: &str,
    revision: Option<u64>,
) -> Result<Option<PreparedCheckpoint>> {
    let snapshot = execution.refold(operation).await?;
    let Some(snapshot) =
        snapshot.filter(|_| !crate::sim::mutated(crate::sim::Mutation::FailedTurnKeepsHistory))
    else {
        return Ok(None);
    };
    let mut prepared = InitialResume::from_resume(snapshot.into_resume()?).prepared(
        &spawner.config,
        tools,
        session_id,
        spawner.context_source.clone(),
    )?;
    if let Some(revision) =
        revision.filter(|_| !crate::sim::mutated(crate::sim::Mutation::RefoldedHistoryRevised))
    {
        prepared.checkpoint.continue_revision(revision);
    }
    Ok(Some(prepared))
}

fn prepared_base(
    checkpoint: Option<&CommittedSession>,
    spawner: &BranchSpawner,
    tools: &SessionTools,
) -> Option<PreparedCheckpoint> {
    Some(prepare_checkpoint(
        checkpoint?.model().clone(),
        &spawner.config,
        tools,
        spawner.context_source.clone(),
    ))
}

fn model_from_checkpoint(
    events: &EventSink,
    transport_stats: &Arc<TransportStats>,
    tools: &SessionTools,
    spawner: &BranchSpawner,
    prompt_cache: &ModelPromptCache,
    checkpoint: Option<&CommittedSession>,
    compactions: &Arc<Compactions>,
) -> ModelRun {
    model_from_prepared(
        events,
        transport_stats,
        tools,
        spawner,
        prompt_cache,
        prepared_base(checkpoint, spawner, tools),
        compactions,
    )
}

fn model_from_prepared(
    events: &EventSink,
    transport_stats: &Arc<TransportStats>,
    tools: &SessionTools,
    spawner: &BranchSpawner,
    prompt_cache: &ModelPromptCache,
    prepared: Option<PreparedCheckpoint>,
    compactions: &Arc<Compactions>,
) -> ModelRun {
    let client = (spawner.service_factory)(Arc::clone(&spawner.config));
    let mut model = if let Some(prepared) = prepared {
        ModelRun::from_checkpoint(
            events.clone(),
            Arc::clone(&spawner.config),
            client,
            Arc::clone(transport_stats),
            tools.clone(),
            prompt_cache.clone(),
            prepared,
            spawner.host_context.as_ref().map(Arc::clone),
            Arc::clone(compactions),
        )
    } else {
        ModelRun::new(
            events.clone(),
            Arc::clone(&spawner.provider_session_id),
            Arc::clone(&spawner.config),
            client,
            Arc::clone(transport_stats),
            tools.clone(),
            prompt_cache.clone(),
            spawner.context_source.clone(),
            spawner.host_context.as_ref().map(Arc::clone),
            Arc::clone(compactions),
        )
    };
    model.set_after_compaction(spawner.after_compaction.clone());
    model.set_before_tool_call(spawner.before_tool_call.clone());
    model.set_deadline(
        spawner.deadline,
        spawner.lineage.parent_session_id.is_none(),
    );
    model.set_persistence_nudge(spawner.persistence_nudge.clone());
    model.set_images(spawner.images.clone());
    model
}

fn settle_cancelled_queued_turn(
    queued_turns: &mut VecDeque<QueuedTurn>,
    target: TurnKey,
    recovered: bool,
    committed: bool,
    config: &ModelConfig,
) -> bool {
    let durable = queued_turns.iter().position(|queued| {
        matches!(
            queued,
            QueuedTurn::Pending { key, execution_operation: Some(_), .. } if *key == target
        )
    });
    match durable {
        Some(position) if committed => {
            let Some(QueuedTurn::Pending {
                thinking,
                events,
                result,
                ..
            }) = queued_turns.remove(position)
            else {
                return false;
            };
            let outcome = emit_replayed_terminal(
                &events,
                config,
                thinking,
                "cancelled",
                &TurnUsage::default(),
            )
            .and(Err(NanocodeError::TurnCancelled));
            drop(result.send(outcome));
            true
        }
        _ => cancel_queued_turn(queued_turns, target, !recovered),
    }
}

/// The boundary of a replayed turn: decoded from its checkpoint, or, when the
/// turn wrote the durable head, the live committed session (shared history).
fn replayed_boundary(
    checkpoints: &Arc<CheckpointSource>,
    snapshot: Option<SessionSnapshot>,
    live: Option<&Arc<CommittedSession>>,
    model: Model,
    thinking: Thinking,
    service_tier: ServiceTier,
) -> Option<TurnBoundary> {
    match snapshot {
        Some(snapshot) => Some(checkpoints.replayed(snapshot, model, thinking, service_tier)),
        None => {
            live.map(|committed| checkpoints.live(Arc::clone(committed), thinking, service_tier))
        }
    }
}

async fn accept_execution_command(
    admitting: Admitting<'_>,
    command: Command,
    reopen: &mut bool,
) -> Option<Command> {
    let Admitting {
        execution,
        checkpoints,
        live,
        config,
        default_thinking,
        opens,
    } = admitting;
    if let Command::Prompt {
        prompt,
        events,
        execution_operation: None,
        ..
    } = &command
    {
        if let Err(error) = execution
            .accepted_input(events, prompt, "prompt", None)
            .await
        {
            if let Command::Prompt { result, .. } = command {
                drop(result.send(Err(error)));
            }
            return None;
        }
        return Some(command);
    }
    let Command::Prompt {
        key,
        prompt,
        carried_steers,
        execution_operation: Some(operation),
        accepted: Some(accepted),
        cancel_on_admission,
        thinking,
        service_tier,
        parent,
        events,
        begun,
        result,
    } = command
    else {
        return Some(command);
    };
    let replay_thinking = thinking.unwrap_or(default_thinking);
    let caller = matches!(
        operation,
        ExecutionOperation::Caller(_) | ExecutionOperation::AdmittedCaller(_)
    );
    let admission = match operation {
        ExecutionOperation::Caller(operation_id) => execution
            .admit(&operation_id, &prompt)
            .await
            .map(|admission| (operation_id, admission)),
        ExecutionOperation::Automatic(candidate_operation_id) => {
            execution
                .admit_automatic(candidate_operation_id, &prompt)
                .await
        }
        ExecutionOperation::Admitted(operation_id)
        | ExecutionOperation::AdmittedCaller(operation_id) => {
            Ok((operation_id, AdmittedExecution::Execute))
        }
        ExecutionOperation::Recovered(operation_id) => {
            Ok((operation_id, AdmittedExecution::Resume))
        }
    };
    match admission {
        Ok((operation_id, AdmittedExecution::Execute)) => {
            if let Err(error) = execution
                .accepted_input(&events, &prompt, "prompt", Some(&operation_id))
                .await
            {
                execution.release_failed(&operation_id, &error).await;
                accepted.reply(Err(error));
                return None;
            }
            let accepted = opens
                .accepted(accepted, begun.as_ref(), &operation_id)
                .await;
            Some(Command::Prompt {
                key,
                prompt,
                carried_steers,
                execution_operation: Some(if caller {
                    ExecutionOperation::AdmittedCaller(operation_id)
                } else {
                    ExecutionOperation::Admitted(operation_id)
                }),
                accepted,
                cancel_on_admission,
                thinking,
                service_tier,
                parent,
                events,
                begun,
                result,
            })
        }
        Ok((operation_id, AdmittedExecution::Resume)) => {
            if let Err(error) = execution
                .accepted_input(&events, &prompt, "prompt", Some(&operation_id))
                .await
            {
                execution.release_failed(&operation_id, &error).await;
                accepted.reply(Err(error));
                return None;
            }
            let accepted = opens
                .accepted(accepted, begun.as_ref(), &operation_id)
                .await;
            Some(Command::Prompt {
                key,
                prompt,
                carried_steers,
                execution_operation: Some(ExecutionOperation::Recovered(operation_id)),
                accepted,
                cancel_on_admission,
                thinking,
                service_tier,
                parent,
                events,
                begun,
                result,
            })
        }
        Ok((operation_id, AdmittedExecution::Completed { output, snapshot })) => {
            if !accepted.reply(Ok(Some(operation_id.clone()))) {
                return None;
            }
            if let Err(error) =
                emit_replayed_terminal(&events, config, replay_thinking, "completed", &output.usage)
            {
                drop(result.send(Err(error)));
                return None;
            }
            drop(result.send(Ok(TurnResult {
                request_id: Some(operation_id),
                turn_id: None,
                final_message: output.final_message,
                usage: Some(output.usage),
                boundary: replayed_boundary(
                    checkpoints,
                    snapshot,
                    live,
                    config.model,
                    replay_thinking,
                    service_tier.unwrap_or(config.service_tier),
                ),
            })));
            None
        }
        Ok((operation_id, AdmittedExecution::Failed { error })) => {
            if !accepted.reply(Ok(Some(operation_id))) {
                return None;
            }
            if let Err(event_error) = emit_replayed_terminal(
                &events,
                config,
                replay_thinking,
                "failed",
                &TurnUsage::default(),
            ) {
                drop(result.send(Err(event_error)));
                return None;
            }
            drop(result.send(Err(NanocodeError::ReplayedExecutionFailed(error))));
            None
        }
        Ok((operation_id, AdmittedExecution::Cancelled)) => {
            if !accepted.reply(Ok(Some(operation_id))) {
                return None;
            }
            if let Err(error) = emit_replayed_terminal(
                &events,
                config,
                replay_thinking,
                "cancelled",
                &TurnUsage::default(),
            ) {
                drop(result.send(Err(error)));
                return None;
            }
            drop(result.send(Err(NanocodeError::TurnCancelled)));
            None
        }
        Err(error) => {
            *reopen = matches!(
                error.execution_policy_disposition(),
                Some(crate::ExecutionPolicyDisposition::Reopen)
            );
            accepted.reply(Err(error));
            None
        }
    }
}

async fn accept_idle_route(
    admitting: Admitting<'_>,
    command: Command,
    reopen: &mut bool,
) -> Option<Command> {
    let Admitting {
        execution,
        checkpoints,
        live,
        config,
        default_thinking,
        opens,
    } = admitting;
    let Command::RoutePrompt {
        key,
        prompt,
        request_id,
        cancel_on_admission,
        parent,
        events,
        begun,
        turn_result,
        route_result,
    } = command
    else {
        return Some(command);
    };
    if let Some(id) = &request_id {
        match execution
            .identified_steer_accepted(id.clone(), &prompt)
            .await
        {
            Ok(true) => {
                drop(route_result.send(Ok(PromptRouteKind::Steered)));
                return None;
            }
            Ok(false) => {}
            Err(error) => {
                drop(route_result.send(Err(error)));
                return None;
            }
        }
    }
    if !execution.identifies_prompts() && request_id.is_none() {
        if let Err(error) = execution
            .accepted_input(&events, &prompt, "prompt", None)
            .await
        {
            drop(route_result.send(Err(error)));
            return None;
        }
        drop(route_result.send(Ok(PromptRouteKind::Started { request_id: None })));
        return Some(Command::Prompt {
            key,
            prompt,
            carried_steers: Vec::new(),
            execution_operation: None,
            accepted: None,
            cancel_on_admission,
            thinking: None,
            service_tier: None,
            parent,
            events,
            begun,
            result: turn_result,
        });
    }

    let caller = request_id.is_some();
    let admission = execution
        .admit_automatic(
            request_id.unwrap_or_else(|| SessionId::new().to_string()),
            &prompt,
        )
        .await;
    match admission {
        Ok((operation_id, AdmittedExecution::Execute)) => {
            if let Err(error) = execution
                .accepted_input(&events, &prompt, "prompt", Some(&operation_id))
                .await
            {
                execution.release_failed(&operation_id, &error).await;
                drop(route_result.send(Err(error)));
                return None;
            }
            let accepted = opens
                .accepted(
                    Acceptance::Route(route_result),
                    begun.as_ref(),
                    &operation_id,
                )
                .await;
            Some(Command::Prompt {
                key,
                prompt,
                carried_steers: Vec::new(),
                execution_operation: Some(if caller {
                    ExecutionOperation::AdmittedCaller(operation_id)
                } else {
                    ExecutionOperation::Admitted(operation_id)
                }),
                accepted,
                cancel_on_admission,
                thinking: None,
                service_tier: None,
                parent,
                events,
                begun,
                result: turn_result,
            })
        }
        Ok((operation_id, AdmittedExecution::Resume)) => {
            if let Err(error) = execution
                .accepted_input(&events, &prompt, "prompt", Some(&operation_id))
                .await
            {
                execution.release_failed(&operation_id, &error).await;
                drop(route_result.send(Err(error)));
                return None;
            }
            let accepted = opens
                .accepted(
                    Acceptance::Route(route_result),
                    begun.as_ref(),
                    &operation_id,
                )
                .await;
            Some(Command::Prompt {
                key,
                prompt,
                carried_steers: Vec::new(),
                execution_operation: Some(ExecutionOperation::Recovered(operation_id)),
                accepted,
                cancel_on_admission,
                thinking: None,
                service_tier: None,
                parent,
                events,
                begun,
                result: turn_result,
            })
        }
        Ok((operation_id, AdmittedExecution::Completed { output, snapshot })) => {
            if route_result
                .send(Ok(PromptRouteKind::Started {
                    request_id: Some(operation_id.clone()),
                }))
                .is_err()
            {
                return None;
            }
            if let Err(error) = emit_replayed_terminal(
                &events,
                config,
                default_thinking,
                "completed",
                &output.usage,
            ) {
                drop(turn_result.send(Err(error)));
                return None;
            }
            drop(turn_result.send(Ok(TurnResult {
                request_id: Some(operation_id),
                turn_id: None,
                final_message: output.final_message,
                usage: Some(output.usage),
                boundary: replayed_boundary(
                    checkpoints,
                    snapshot,
                    live,
                    config.model,
                    default_thinking,
                    config.service_tier,
                ),
            })));
            None
        }
        Ok((operation_id, AdmittedExecution::Failed { error })) => {
            if route_result
                .send(Ok(PromptRouteKind::Started {
                    request_id: Some(operation_id),
                }))
                .is_err()
            {
                return None;
            }
            if let Err(event_error) = emit_replayed_terminal(
                &events,
                config,
                default_thinking,
                "failed",
                &TurnUsage::default(),
            ) {
                drop(turn_result.send(Err(event_error)));
                return None;
            }
            drop(turn_result.send(Err(NanocodeError::ReplayedExecutionFailed(error))));
            None
        }
        Ok((operation_id, AdmittedExecution::Cancelled)) => {
            if route_result
                .send(Ok(PromptRouteKind::Started {
                    request_id: Some(operation_id),
                }))
                .is_err()
            {
                return None;
            }
            if let Err(error) = emit_replayed_terminal(
                &events,
                config,
                default_thinking,
                "cancelled",
                &TurnUsage::default(),
            ) {
                drop(turn_result.send(Err(error)));
                return None;
            }
            drop(turn_result.send(Err(NanocodeError::TurnCancelled)));
            None
        }
        Err(error) => {
            *reopen = matches!(
                error.execution_policy_disposition(),
                Some(crate::ExecutionPolicyDisposition::Reopen)
            );
            drop(route_result.send(Err(error)));
            None
        }
    }
}

pub(super) fn agent_session_context(
    checkpoint: Option<&CommittedSession>,
    configured_workspace: Option<&str>,
    context_source: &ContextSource,
) -> Result<AgentSessionContext> {
    let workspace = checkpoint
        .map(|checkpoint| checkpoint.model().workspace().to_owned())
        .or_else(|| configured_workspace.map(str::to_owned))
        .map_or_else(|| context_source.resolve_workspace(None), Ok)?;
    let workspace = context_source
        .working_directory()
        .map_or(workspace, str::to_owned);
    Ok(AgentSessionContext::from_backend(
        workspace,
        checkpoint.map_or_else(Vec::new, |checkpoint| checkpoint.model().snapshot_history()),
    ))
}

fn set_compaction_thinking(
    config: &mut Arc<ModelConfig>,
    model: Model,
    thinking: Option<Thinking>,
) -> Result<()> {
    if let Some(thinking) = thinking {
        validate_model_thinking(model, thinking)?;
    }
    if config.compaction_thinking != thinking {
        Arc::make_mut(config).compaction_thinking = thinking;
    }
    Ok(())
}

use crate::ErrorExt as _;
