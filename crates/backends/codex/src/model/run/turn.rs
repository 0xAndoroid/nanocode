use super::facts::StoppedCall;
use super::*;
use crate::agent::execution::ExecutionFuture;
use crate::client::events::RunFailure;
use crate::client::transport::layer::origin;
use nanocode_agent_core::compaction::{PreparedCompaction as _, Round};

async fn interruptible<T>(
    events: EventSink,
    cancel: &mut nanocode_sync::oneshot::Receiver<()>,
    interrupt: Arc<nanocode_sync::Atom<Interrupt>>,
    work: impl Future<Output = Result<T>>,
) -> Option<Result<T>> {
    let mut work = std::pin::pin!(work);
    let result = std::future::poll_fn(|cx| {
        let phase = *interrupt.get();
        if phase != Interrupt::Latched && std::pin::Pin::new(&mut *cancel).poll(cx).is_ready() {
            if phase == Interrupt::Enabled {
                return std::task::Poll::Ready(None);
            }
            interrupt.set(Interrupt::Latched);
        }
        work.as_mut().poll(cx).map(Some)
    })
    .await;
    let phase = interrupt.set(Interrupt::Enabled);
    if *phase == Interrupt::Enabled
        && matches!(&result, Some(Err(_)))
        && events
            .publisher()
            .attempt_gate()
            .is_some_and(|gate| gate.interrupted())
    {
        let _ = cancel.await;
        return None;
    }
    match result {
        Some(Err(NanocodeError::TurnCancelled)) if *phase == Interrupt::Latched => None,
        other => other,
    }
}

async fn settling<T>(
    interrupt: &nanocode_sync::Atom<Interrupt>,
    work: impl Future<Output = T>,
) -> T {
    let entered = *interrupt.get() == Interrupt::Enabled;
    if entered {
        interrupt.set(Interrupt::Settling);
    }
    let output = work.await;
    if entered && *interrupt.get() == Interrupt::Settling {
        interrupt.set(Interrupt::Enabled);
    }
    output
}

impl ModelRun {
    fn start_timing(&mut self) {
        self.started_at = Instant::now();
        self.operation_started_at = nanocode_platform::system_time()
            .duration_since(UNIX_EPOCH)
            .ok();
        self.elapsed_before_attempt = Duration::ZERO;
    }

    pub(crate) fn emit_cancelled_before_start(
        &mut self,
        task: &Prompt,
        workspace: Option<&str>,
        thinking: Thinking,
        service_tier: ServiceTier,
        error: &NanocodeError,
    ) -> Result<()> {
        self.thinking = thinking;
        self.service_tier = service_tier;
        self.start_timing();
        self.stats = RunStats::default();
        self.events.emit(
            AgentEventKind::RunStarted,
            RunStarted {
                mode: "openai_model",
                model: self.model.as_str(),
                reasoning_mode: self.config.reasoning_mode.as_str(),
                effort: self.thinking.as_str(),
                transport: self.config.responses_transport.as_str(),
                orchestration: ModelConfig::orchestration(),
                websocket_url: display_endpoint(self.responses_endpoint()),
                workspace: self.context_source.working_directory().or(workspace),
                instruction_bytes: task.text_bytes(),
            },
        )?;
        self.emit_run_error(error)?;
        let usage = self.stats.turn_usage();
        record_turn_usage(&nanocode_trace::Span::current(), &usage);
        self.emit_prestart_failure("cancelled", error, &usage)
    }

    fn emit_run_error(&self, error: &NanocodeError) -> Result<()> {
        let message = error.to_string();
        self.events
            .emit(AgentEventKind::RunError, RunError { message: &message })?;
        Ok(())
    }

    fn emit_prestart_failure(
        &self,
        status: &'static str,
        error: &NanocodeError,
        usage: &crate::usage::TurnUsage,
    ) -> Result<()> {
        self.events.emit(
            AgentEventKind::RunFailed,
            terminal_payload(
                (status, Some(error)),
                self.started_at.elapsed(),
                &self.config,
                self.model,
                self.thinking,
                &self.stats,
                usage,
            ),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_failed_before_start(
        &mut self,
        task: &Prompt,
        workspace: Option<&str>,
        thinking: Thinking,
        service_tier: ServiceTier,
        error: &NanocodeError,
    ) -> Result<()> {
        if matches!(
            error.execution_policy_disposition(),
            Some(
                crate::ExecutionPolicyDisposition::Retry
                    | crate::ExecutionPolicyDisposition::Reopen
            )
        ) {
            return Ok(());
        }
        self.thinking = thinking;
        self.service_tier = service_tier;
        self.start_timing();
        self.stats = RunStats::default();
        self.events.emit(
            AgentEventKind::RunStarted,
            RunStarted {
                mode: "openai_model",
                model: self.model.as_str(),
                reasoning_mode: self.config.reasoning_mode.as_str(),
                effort: self.thinking.as_str(),
                transport: self.config.responses_transport.as_str(),
                orchestration: ModelConfig::orchestration(),
                websocket_url: display_endpoint(self.responses_endpoint()),
                workspace: self.context_source.working_directory().or(workspace),
                instruction_bytes: task.text_bytes(),
            },
        )?;
        self.emit_run_error(error)?;
        self.emit_prestart_failure("failed", error, &self.stats.turn_usage())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn execute(
        &mut self,
        task: Prompt,
        workspace: Option<Arc<str>>,
        thinking: Thinking,
        service_tier: ServiceTier,
        logical_turn: u64,
        steering: TurnSteering,
        mut cancel: nanocode_sync::oneshot::Receiver<()>,
        fork_snapshots: watch::Sender<Option<ModelCheckpoint>>,
        execution_steps: Option<ExecutionSteps>,
    ) -> Result<ModelTurnEnd> {
        self.execution_steps = execution_steps;
        self.instruction_revision = task.instruction_revision();
        self.words_before_tools = task.words_before_tools().map(str::to_owned);
        self.thinking = thinking;
        self.service_tier = service_tier;
        self.start_timing();
        self.stats = RunStats::default();
        self.turn_compaction = TurnCompaction::default();
        if let Some(tools) = &self.active_tools {
            tools.begin_turn();
        }
        self.transport_baseline = self.transport_stats.snapshot();
        self.events.emit(
            AgentEventKind::RunStarted,
            RunStarted {
                mode: "openai_model",
                model: self.model.as_str(),
                reasoning_mode: self.config.reasoning_mode.as_str(),
                effort: self.thinking.as_str(),
                transport: self.config.responses_transport.as_str(),
                orchestration: ModelConfig::orchestration(),
                websocket_url: display_endpoint(self.responses_endpoint()),
                workspace: self
                    .context_source
                    .working_directory()
                    .or(workspace.as_deref()),
                instruction_bytes: task.text_bytes(),
            },
        )?;

        let configured = (Arc::clone(&self.config), self.model);
        let origin = origin::Origin {
            context: self.host_context.clone(),
            session: Some(Arc::from(self.events.request_id())),
        };
        let execution: ExecutionFuture<'_, Result<ModelTaskOutcome>> = Box::pin(self.execute_task(
            task,
            workspace,
            logical_turn,
            steering,
            &mut cancel,
            &fork_snapshots,
        ));
        let outcome = origin.scope(execution).await;
        self.restore_runtime(configured, logical_turn)?;
        match outcome {
            Ok(ModelTaskOutcome::Completed(message)) => {
                self.terminate_turn_cells().await;
                self.record_transport();
                let usage = self.stats.turn_usage();
                record_turn_usage(&nanocode_trace::Span::current(), &usage);
                let checkpoint = self.commit_checkpoint()?;
                Ok(ModelTurnEnd::Completed(CompletedModelTurn {
                    final_message: message,
                    usage,
                    checkpoint,
                }))
            }
            Ok(ModelTaskOutcome::Cancelled) => {
                self.terminate_turn_cells().await;
                let stopped = self.stop_open_calls().await?;
                self.emit_run_error(&NanocodeError::TurnCancelled)?;
                self.record_transport();
                let usage = self.stats.turn_usage();
                record_turn_usage(&nanocode_trace::Span::current(), &usage);
                Ok(ModelTurnEnd::Cancelled(stopped))
            }
            Err(error) => {
                let error = if error
                    .responses_error()
                    .is_some_and(ResponsesError::is_interrupted)
                {
                    NanocodeError::TurnStopped
                } else {
                    error
                };
                if self.execution_steps.is_some()
                    && error.execution_policy_disposition()
                        == Some(crate::ExecutionPolicyDisposition::Reopen)
                {
                    if let Some(tools) = &self.active_tools {
                        tools.cancel_turn().await;
                    }
                    if !crate::sim::mutated(crate::sim::Mutation::ReopenErrorDropped) {
                        let _ = self.emit_run_error(&error);
                    }
                    return Err(error);
                }
                let context_overflow = error
                    .responses_error()
                    .is_some_and(ResponsesError::is_context_window_exceeded);
                if context_overflow && let Some(session) = &mut self.session {
                    session.conversation.force_compaction = true;
                }
                let stopped = if self.active_tool_calls.is_empty() {
                    self.detach_turn_cells().await;
                    self.finish_active_tool_batch_wall();

                    if let Some(session) = &mut self.session {
                        session
                            .conversation
                            .managed
                            .repair_rejected_request(error.rejected_request_repair());
                        session.conversation.commit_interrupted();
                    }
                    Vec::new()
                } else {
                    self.terminate_turn_cells().await;
                    self.stop_open_calls().await?
                };
                if context_overflow && self.session.is_some() {
                    super::facts::fact_context_overflow(
                        self.execution_steps.as_ref(),
                        self.defaults,
                    )
                    .await?;
                }
                self.emit_run_error(&error)?;
                self.record_transport();
                let usage = self.stats.turn_usage();
                record_turn_usage(&nanocode_trace::Span::current(), &usage);
                Ok(ModelTurnEnd::Failed { error, stopped })
            }
        }
    }

    pub(crate) async fn settle(
        &mut self,
        ended: ModelTurnEnd,
        shutting_down: bool,
    ) -> Result<ModelTurnOutcome> {
        Ok(match ended {
            ModelTurnEnd::Completed(completed) => ModelTurnOutcome::Completed(completed),
            ModelTurnEnd::Cancelled(stopped) => {
                ModelTurnOutcome::Cancelled(self.interrupt(stopped, shutting_down).await?)
            }
            ModelTurnEnd::Failed { error, stopped } if stopped.is_empty() => {
                let Some(session) = &self.session else {
                    return Err(error);
                };
                ModelTurnOutcome::Failed {
                    error,
                    checkpoint: Self::checkpoint_from_session(
                        session,
                        self.global_instructions.clone(),
                    ),
                }
            }
            ModelTurnEnd::Failed { error, stopped } => {
                let checkpoint = self.interrupt(stopped, error.leaves_turn_open()).await?;
                ModelTurnOutcome::Failed { error, checkpoint }
            }
        })
    }

    async fn detach_turn_cells(&mut self) {
        let Some(tools) = &self.active_tools else {
            return;
        };
        let events = self.events.clone();
        let indices = self.tool_call_indices.clone();
        tools
            .detach_turn_with_updates(&mut |origin| {
                Box::new(DetachedNestedToolEvents::new(
                    events.clone(),
                    indices.clone(),
                    origin,
                ))
            })
            .await;
    }

    async fn terminate_turn_cells(&mut self) {
        let Some(tools) = &self.active_tools else {
            return;
        };
        let mut observer = TurnTeardownEvents::new(
            &self.events,
            &self.tool_call_indices,
            &self.active_tool_calls,
        );
        tools.cancel_turn_with_updates(&mut observer).await;
        let terminated = std::mem::take(&mut observer.terminated);
        drop(observer);
        self.terminated_cell_output.extend(terminated);
    }

    fn append_notice(
        &self,
        conversation: &mut ConversationState,
        call_index: u32,
        text: &str,
    ) -> Result<()> {
        self.events.emit(
            AgentEventKind::ContextNotice,
            ContextNotice {
                after_model_call_index: call_index,
                role: "user",
                text,
            },
        )?;
        conversation.append([context_notice(text)]);
        Ok(())
    }

    pub(crate) fn emit_terminal_with_error(
        &self,
        status: &'static str,
        error: Option<&NanocodeError>,
        committed_failure: Option<RunFailure>,
    ) -> Result<()> {
        let usage = self.stats.turn_usage();
        let kind = if status == "completed" {
            AgentEventKind::RunCompleted
        } else {
            AgentEventKind::RunFailed
        };
        let mut payload = terminal_payload(
            (status, error),
            self.elapsed_before_attempt
                .saturating_add(self.started_at.elapsed()),
            &self.config,
            self.model,
            self.thinking,
            &self.stats,
            &usage,
        );
        if matches!(error, Some(NanocodeError::ReplayedExecutionFailed(_)))
            && let Some(failure) = committed_failure
        {
            payload.failure = Some(failure);
        }
        if let Some(error) = error.and_then(crate::error::ErrorExt::responses_error)
            && error.is_rate_limited()
        {
            payload.rate_limited = Some(true);
            payload.reset_at = error.rate_limit_reset_unix_secs();
        }
        self.events.emit(kind, payload)?;
        Ok(())
    }

    pub(super) async fn prepare_follow_on_turn(
        &mut self,
        session: &mut ModelSessionState,
        task: &Prompt,
    ) -> Result<()> {
        if crate::sim::mutated(crate::sim::Mutation::UnsentDeltaCleared) {
            session.conversation.managed.clear_delta();
        }
        if !self.tools.transient {
            self.update_context(session);
        }
        let user_content = self
            .images
            .prepare_user_input(&task.instruction)
            .await
            .map_err(nanocode_durability::agent_store_error)?;
        session
            .conversation
            .append(prompt_messages(task, user_content));
        Ok(())
    }

    fn update_context(&self, session: &mut ModelSessionState) {
        let current_context = session.context.capture(
            &session.tools.context_directory(),
            &session.tools.context_shell(),
            self.context_source.execution_environment(),
        );
        let canonical_context = current_context.full_item();
        let host_instructions = self.config.host_instructions();
        if self
            .context_source
            .session_context()
            .settings
            .exact_instructions
        {
            session.context.establish(current_context);
            session
                .conversation
                .set_canonical_context(canonical_context);
        } else if let Some(update) = session.context.update(current_context) {
            if update.full {
                session.conversation.append_canonical_context(
                    developer_context(
                        &self.config,
                        self.thinking,
                        session.tools.contains("spawn_agent"),
                    ),
                    update.item,
                );
                session
                    .context
                    .observe_host_instructions(&host_instructions);
                session
                    .context
                    .observe_persistent_mode(persistent_mode_instructions(
                        &self.config,
                        self.thinking,
                    ));
            } else {
                session.conversation.append([update.item]);
                if session
                    .context
                    .observe_host_instructions(&host_instructions)
                    && !host_instructions.is_empty()
                {
                    session
                        .conversation
                        .append([host_context(host_instructions)]);
                }
                session
                    .conversation
                    .set_canonical_context(canonical_context);
            }
        } else {
            session
                .conversation
                .set_canonical_context(canonical_context);
            if session
                .context
                .observe_host_instructions(&host_instructions)
                && !host_instructions.is_empty()
            {
                session
                    .conversation
                    .append([host_context(host_instructions)]);
            }
        }
    }

    fn mark_turn(&self, start: usize) {
        if let Some(steps) = &self.execution_steps {
            self.compactions
                .compactor()
                .turn_started(steps.operation_id(), start);
        }
    }

    pub(super) async fn execute_task(
        &mut self,
        task: Prompt,
        requested_workspace: Option<Arc<str>>,
        logical_turn: u64,
        steering: TurnSteering,
        cancel: &mut nanocode_sync::oneshot::Receiver<()>,
        fork_snapshots: &watch::Sender<Option<ModelCheckpoint>>,
    ) -> Result<ModelTaskOutcome> {
        let restored = self
            .restore_execution(requested_workspace.as_deref(), logical_turn)
            .await?;
        let resumed = restored.is_some();
        if resumed {
            self.words_before_tools = None;
        }
        if !matches!(restored, Some((_, ExecutionPhase::Generate))) {
            let compactions = Arc::clone(&self.compactions);
            let cancelled = async { drop((&mut *cancel).await) };
            match compactions.compactor().ask_instructions(cancelled).await {
                Ok(()) => {}
                Err(NanocodeError::TurnCancelled) => {
                    let (fired, latched) = nanocode_sync::oneshot::channel();
                    let _ = fired.send(());
                    *cancel = latched;
                }
                Err(error) => {
                    if let Some((session, _)) = restored {
                        self.session = Some(session);
                    }
                    return Err(error);
                }
            }
        }
        let phase;
        let mut session = if let Some((session, saved_phase)) = restored {
            phase = saved_phase;
            self.session = None;
            session
        } else if let Some(mut session) = self.session.take() {
            session.factory = session.factory.for_logical_turn(logical_turn);
            if let Err(error) = session.validate_workspace(requested_workspace.as_deref()) {
                self.session = Some(session);
                return Err(error);
            }
            session
                .conversation
                .prepare_request_policy(self.continuation_policy());
            phase = ExecutionPhase::PrepareTurn;
            session
        } else {
            let workspace = requested_workspace.map_or_else(
                || self.context_source.resolve_workspace(None),
                |workspace| Ok(workspace.to_string()),
            )?;
            let selected_agents_md = self
                .context_source
                .project_instructions(&workspace)
                .map(Arc::<str>::from);
            let (tools, factory) = self.session_tools(&workspace)?;
            let tool_control = tools.control();
            tool_control.begin_turn();
            self.active_tools = Some(tool_control);
            let factory = factory.for_logical_turn(logical_turn);
            let user_content = self
                .images
                .prepare_user_input(&task.instruction)
                .await
                .map_err(nanocode_durability::agent_store_error)?;
            let mut context = ContextState::new(selected_agents_md, ContextBaseline::Missing);
            context.observe_host_instructions(&self.config.host_instructions());
            context
                .observe_persistent_mode(persistent_mode_instructions(&self.config, self.thinking));
            let context_snapshot = context.capture(
                &tools.context_directory(),
                &tools.context_shell(),
                self.context_source.execution_environment(),
            );
            let mut pending = std::mem::take(&mut self.pending_developer_messages);
            for item in &mut pending {
                assign_missing_response_item_id(item);
            }
            let client_authored = pending
                .iter()
                .filter_map(|item| item.id().map(ToString::to_string))
                .collect();
            let canonical = context_snapshot.full_item();
            let include_context = !self
                .context_source
                .session_context()
                .settings
                .exact_instructions;
            let history = task_input(
                &self.config,
                self.thinking,
                &task,
                user_content,
                include_context.then_some(&canonical),
                tools.contains("spawn_agent"),
                pending,
            );
            context.establish(context_snapshot);
            let mut conversation = ConversationState::new(canonical, history);
            conversation
                .managed
                .restore_client_authored(client_authored);
            let mut session = ModelSessionState {
                workspace,
                host_binding: tools.current_host_binding(self.events.request_id()),
                tools: Arc::new(tools),
                factory,
                prefix_settings: super::live_prefix_settings(
                    &self.config,
                    &self.context_source.session_context().settings,
                ),
                conversation,
                context,
                sent_prefix: None,
            };
            session
                .conversation
                .prepare_request_policy(self.continuation_policy());
            Self::publish_fork_snapshot(
                &mut session,
                fork_snapshots,
                self.global_instructions.as_ref(),
            );
            phase = ExecutionPhase::Warmup;
            session
        };

        if !resumed {
            if phase == ExecutionPhase::Warmup && !self.sends_warmup() {
                session.conversation.commit_tail();
            } else {
                self.retain_execution(&mut session, phase).await?;
            }
        }
        match phase {
            ExecutionPhase::PrepareTurn => {
                self.mark_turn(session.conversation.managed.history_len());
                if let Err(error) = self.prepare_follow_on_turn(&mut session, &task).await {
                    self.session = Some(session);
                    return Err(error);
                }
            }
            ExecutionPhase::Warmup => {
                if !crate::sim::mutated(crate::sim::Mutation::FirstTurnUnmarked) {
                    self.mark_turn(0);
                }
                let request_effort = session.conversation.reasoning.request_effort(
                    self.model,
                    self.thinking,
                    self.config.supports_reasoning_effort_updates(self.model),
                );
                let warmup = {
                    let warmup = self.perform_warmup(&session.factory, request_effort);
                    let mut warmup = std::pin::pin!(warmup);
                    nanocode_sync::select! {
                        _ = &mut *cancel => None,
                        outcome = &mut warmup => Some(outcome),
                    }
                };
                let Some(warmup) = warmup else {
                    self.session = Some(session);
                    return Ok(ModelTaskOutcome::Cancelled);
                };
                match warmup {
                    Ok(outcome) => {
                        if outcome.baseline_established {
                            session.conversation.reasoning.pin(
                                self.model,
                                self.thinking,
                                self.config.supports_reasoning_effort_updates(self.model),
                            );
                        }
                        session
                            .conversation
                            .observe_server_reasoning(outcome.server_reasoning_included);
                        if let Some(response_id) = outcome.response_id {
                            session.conversation.set_previous_response_id(response_id);
                        } else {
                            session.conversation.reset_for_full_request();
                            self.stats.last_response_id = None;
                        }
                    }
                    Err(error)
                        if error
                            .responses_error()
                            .is_some_and(|source| source.is_misalignment_policy_violation()) =>
                    {
                        self.session = Some(session);
                        return Err(error);
                    }
                    Err(error) if error.responses_error().is_some() => {
                        session.conversation.reset_for_full_request();
                        self.stats.last_response_id = None;
                    }
                    Err(error) => {
                        self.session = Some(session);
                        return Err(error);
                    }
                }
            }
            ExecutionPhase::Generate => {}
        }

        let outcome = interruptible(
            self.events.clone(),
            cancel,
            Arc::clone(&self.interrupt),
            self.drive_session(
                &mut session,
                steering,
                resumed && phase == ExecutionPhase::Generate,
                fork_snapshots,
            ),
        )
        .await;
        self.session = Some(session);
        match outcome {
            Some(outcome) => outcome.map(ModelTaskOutcome::Completed),
            None => Ok(ModelTaskOutcome::Cancelled),
        }
    }

    pub(super) fn continuation_policy(&self) -> ContinuationPolicy {
        ContinuationPolicy {
            model: self.model,
            thinking: self.thinking,
            service_tier: self.service_tier,
            reasoning_effort_updates: self.config.supports_reasoning_effort_updates(self.model),
        }
    }

    pub(super) fn commit_checkpoint(&mut self) -> Result<ModelCheckpoint> {
        let policy = self.continuation_policy();
        let session = self
            .session
            .as_mut()
            .ok_or(NanocodeError::InvalidAttemptState {
                detail: "completed turn did not have a model session",
            })?;
        if self.stats.last_response_id.is_some() {
            session.conversation.commit()?;
        } else {
            session.conversation.commit_tail();
        }
        if self.context_source.session_context().settings.python_only == Some(true) {
            session.conversation.prepare_request_policy(policy);
        }
        Ok(Self::checkpoint_from_session(
            session,
            self.global_instructions.clone(),
        ))
    }

    async fn stop_open_calls(&mut self) -> Result<Vec<StoppedCall>> {
        if !crate::sim::mutated(crate::sim::Mutation::CancelLeavesToolUnsettled) {
            self.abandon_open_calls().await?;
        }
        let mut stopped = Vec::with_capacity(self.active_tool_calls.len());
        let mut terminated = std::mem::take(&mut self.terminated_cell_output);
        for call in std::mem::take(&mut self.active_tool_calls) {
            let completed = call.completion.take();
            if let Some(completed) = completed {
                stopped.push(StoppedCall::Completed {
                    items: self.finish_completed_tool_call(completed, &call.progress)?,
                    call_id: call.call_id,
                });
                continue;
            }
            let active_nested_tool_calls = self.finish_active_tool_progress(&call.progress);
            for nested_call in active_nested_tool_calls {
                let started_after_ns = nested_call.started_after_ns(call.started_at);
                self.emit_cancelled_tool_result(
                    &nested_call.call_id,
                    &nested_call.tool,
                    nested_call.started_at,
                    Some(started_after_ns),
                    false,
                    None,
                    None,
                )?;
            }
            let dispatched = call.execution_started_at.load().is_some();
            self.finish_cancelled_tool_work(&call);
            let partial = match terminated
                .iter()
                .position(|(origin, _)| *origin == call.call_id)
            {
                Some(index) => Some(terminated.remove(index).1),
                None if call.name == "wait" && !terminated.is_empty() => {
                    Some(terminated.remove(0).1)
                }
                None => None,
            };
            let mut output = self.emit_cancelled_tool_result(
                &call.call_id,
                &call.name,
                call.started_at,
                None,
                call.shell_abort_format,
                Some(&call.span),
                partial.as_deref(),
            )?;
            if dispatched && let ToolOutputBody::Text(text) = &mut output {
                text.push('\n');
                text.push_str(crate::model::CANCELLED_UNKNOWN);
            }
            stopped.push(StoppedCall::Aborted {
                call_id: call.call_id,
                tool: call.name,
                kind: call.kind,
                output,
                duration_ns: elapsed_ns(call.started_at),
            });
        }
        self.finish_active_tool_batch_wall();
        Ok(stopped)
    }

    async fn interrupt(
        &mut self,
        stopped: Vec<StoppedCall>,
        resumes: bool,
    ) -> Result<ModelCheckpoint> {
        let resumes = resumes && !crate::sim::mutated(crate::sim::Mutation::StoppedTurnInterrupted);
        let session = self
            .session
            .as_mut()
            .ok_or(NanocodeError::InvalidAttemptState {
                detail: "interrupted turn did not have a model session",
            })?;
        let conversation = &mut session.conversation;
        let recording = self
            .execution_steps
            .as_ref()
            .and_then(|steps| Some((steps.facts()?, steps.operation_id())))
            .filter(|_| {
                !resumes && !crate::sim::mutated(crate::sim::Mutation::InterruptedResultDropped)
            });
        match recording {
            Some((facts, turn)) => {
                let history = conversation.shared_history();
                let client_authored = conversation.managed.client_authored().clone();
                let recorded =
                    super::facts::fact_interrupted(facts, turn, history, client_authored, stopped)
                        .await?;
                conversation.managed.append_rendered(recorded);
            }
            None => {
                conversation.append(stopped.into_iter().flat_map(StoppedCall::into_items));
                conversation.append([turn_aborted()]);
            }
        }
        conversation.commit_interrupted();
        Ok(Self::checkpoint_from_session(
            session,
            self.global_instructions.clone(),
        ))
    }

    async fn abandon_open_calls(&mut self) -> Result<()> {
        let open = self
            .active_tool_calls
            .iter()
            .map(|call| call.call_id.clone())
            .collect::<Vec<_>>();
        let Some(steps) = &self.execution_steps else {
            return Ok(());
        };
        let tools = self.session.as_ref().map(|session| session.tools.as_ref());
        super::facts::abandon_open_calls(steps, tools, open).await
    }

    pub(super) fn checkpoint_from_session(
        session: &ModelSessionState,
        global_instructions: Option<Arc<str>>,
    ) -> ModelCheckpoint {
        ModelCheckpoint {
            workspace: session.workspace.clone(),
            provider_session_id: Arc::from(session.factory.profile().session_id()),
            conversation: session.conversation.clone(),
            request_prefix: session.factory.profile().shared_prefix(),
            sent_prefix: session.sent_prefix.clone(),
            host_binding: session.host_binding.clone(),
            prefix_settings: session.prefix_settings.clone(),
            prompt_cache_key: Arc::from(session.factory.profile().prompt_cache_key()),
            global_instructions,
            context_baseline: session.context.baseline(),
        }
    }

    pub(super) fn publish_fork_snapshot(
        session: &mut ModelSessionState,
        snapshots: &watch::Sender<Option<ModelCheckpoint>>,
        global_instructions: Option<&Arc<str>>,
    ) {
        session.conversation.commit_tail();
        snapshots.send_replace(Some(Self::checkpoint_from_session(
            session,
            global_instructions.cloned(),
        )));
    }

    fn append_persistent_context(
        &self,
        session: &mut ModelSessionState,
        new_turn: bool,
    ) -> Result<()> {
        if self
            .context_source
            .session_context()
            .settings
            .exact_instructions
        {
            return Ok(());
        }
        let current = persistent_mode_instructions(&self.config, self.thinking);
        let previous = session.context.observe_persistent_mode(current.clone());
        if let Some(item) = persistent_mode_update(previous.as_deref(), current.as_deref()) {
            session.conversation.append([item]);
        }
        let phase = if new_turn {
            BudgetPhase::Start
        } else {
            BudgetPhase::Continue
        };
        if let Some(item) = self.turn_budget(&session.conversation, phase)? {
            session.conversation.append([item]);
        }
        Ok(())
    }

    pub(super) fn turn_budget(
        &self,
        conversation: &ConversationState,
        phase: BudgetPhase,
    ) -> Result<Option<ResponseItem>> {
        let Some(budget) = ModelConfig::persistent_turn_budget(self.model).filter(|_| self.root)
        else {
            return Ok(None);
        };
        persistent_budget_update(
            budget,
            self.thinking == Thinking::Persistent,
            conversation.managed.history(),
            phase,
            nanocode_platform::system_time(),
        )
    }

    pub(super) async fn drive_session(
        &mut self,
        session: &mut ModelSessionState,
        steering: TurnSteering,
        resumed: bool,
        fork_snapshots: &watch::Sender<Option<ModelCheckpoint>>,
    ) -> Result<String> {
        let TurnSteering {
            receiver: steers,
            retained: retained_steers,
            mut preempt,
            model_call_index,
            ending,
        } = steering;

        let next_call = self.stats.model_calls + 1;
        let mut pending_steers = retained_steers
            .into_iter()
            .filter(|steer| {
                !resumed
                    || !steer
                        .model_call_index
                        .is_some_and(|index| index <= next_call)
            })
            .collect::<VecDeque<_>>();
        model_call_index.store(next_call, std::sync::atomic::Ordering::Release);
        self.prompt_cache.publish_live(None);
        let mut first_batch = true;
        let mut reprompted = false;
        let mut refusal_nudged = false;
        let mut incomplete_nudged = false;
        let mut finish_check = FinishCheck::Due;
        let mut persistence_final = None;
        let mut commentary_only_loops = 0_usize;
        let mut acted = resumed;
        let mut round = Round::default();
        loop {
            if self.events.attempt_finished() {
                pending_steers.extend(steers.drain());
                withdraw_unread(self.execution_steps.as_ref(), &mut pending_steers).await?;
                return Ok(String::new());
            }
            let call_index = self.stats.model_calls + 1;
            if !first_batch || !resumed {
                let delivered = self.stats.steers;
                model_call_index.store(call_index, std::sync::atomic::Ordering::Release);
                pending_steers.extend(steers.drain());
                self.drain_steers(&mut session.conversation, &mut pending_steers, call_index)
                    .await?;
                if self.stats.steers != delivered {
                    persistence_final = None;
                    session.tools.control().settle_preempt();
                }
                self.at_request_boundary(session, &mut round).await?;
                if first_batch && !crate::sim::mutated(crate::sim::Mutation::TurnUnchecked) {
                    self.tell_instructions(session);
                }
            }

            if first_batch && resumed {
                session.conversation.reasoning.pin(
                    self.model,
                    self.thinking,
                    self.config.supports_reasoning_effort_updates(self.model),
                );
            }
            let mut admitted = None;
            if !first_batch || !resumed {
                let history_len = session.conversation.managed.history().len();
                let update = session.conversation.reasoning.sampling_update(
                    self.model,
                    self.thinking,
                    self.config.supports_reasoning_effort_updates(self.model),
                    history_len,
                );
                if let Some(update) = update {
                    session.conversation.append([update]);
                }
                self.append_persistent_context(session, first_batch && !resumed)?;
                admitted = self.retain_before_model_call(session, call_index).await?;
            }
            first_batch = false;
            try_model_tool_contract(&session.tools, self.events.request_id())
                .map_err(NanocodeError::InvalidRequest)?;
            session.sent_prefix = None;
            Self::publish_fork_snapshot(session, fork_snapshots, self.global_instructions.as_ref());
            let called = {
                let steered = std::pin::pin!(steered(&pending_steers, &steers, &mut preempt));
                self.perform_model_call(
                    call_index,
                    (
                        &session.workspace,
                        &session.conversation,
                        &session.factory,
                        session.prefix_settings.as_deref(),
                        session.host_binding.as_ref(),
                    ),
                    admitted,
                    &mut refusal_nudged,
                    steered,
                )
                .await
            };
            let ModelCallOutcome {
                replayed,
                request,
                response,
                transport_continuation_valid,
                server_reasoning_included,
            } = match called {
                Ok(Some(outcome)) => {
                    round.accepted();
                    outcome
                }
                Ok(None) => continue,
                Err(error)
                    if error
                        .responses_error()
                        .is_some_and(ResponsesError::is_context_window_exceeded)
                        && self.auto_compact_token_limit().is_some() =>
                {
                    nanocode_trace::warn!(
                        target: "nanocode",
                        model_call_index = call_index,
                        "model call exceeded context window mid-turn; compacting and retrying"
                    );
                    let installed = self
                        .compact_refused(call_index, session, &mut round)
                        .await?;
                    if !installed && !self.events.attempt_finished() {
                        return Err(error);
                    }
                    continue;
                }
                Err(error) => return Err(error),
            };
            let TurnResult {
                id,
                end_turn,
                final_message,
                code_calls,
                output_items,
                usage,
                ..
            } = response;
            let has_refusal = output_items.iter().any(|item| {
                matches!(
                    item,
                    ResponseItem::Message {
                        role: MessageRole::Assistant,
                        content,
                        ..
                    } if content.iter().any(|part| matches!(part, ContentItem::Refusal { .. }))
                )
            });
            let has_commentary = output_items.iter().any(|item| {
                matches!(
                    item,
                    ResponseItem::Message {
                        role: MessageRole::Assistant,
                        phase: Some(crate::client::MessagePhase::Commentary),
                        ..
                    }
                )
            });
            let has_words = final_message
                .as_deref()
                .is_some_and(|message| !message.trim().is_empty())
                || output_items.iter().any(|item| {
                    matches!(
                        item,
                        ResponseItem::Message {
                            role: MessageRole::Assistant,
                            content,
                            ..
                        } if content.iter().any(|part| matches!(
                            part,
                            ContentItem::OutputText { text, .. } if !text.trim().is_empty()
                        ))
                    )
                });
            let refuse_before_words = if has_words {
                self.words_before_tools = None;
                None
            } else if !code_calls.is_empty() {
                self.words_before_tools.take()
            } else {
                None
            };
            let end_turn = resolve_commentary_end_turn(
                end_turn,
                !code_calls.is_empty(),
                final_message.is_some(),
                has_commentary,
                &mut commentary_only_loops,
            );
            let previous_history = session.conversation.shared_history();
            let delta_start = session.conversation.managed.delta_start();
            session
                .conversation
                .managed
                .complete_generation(
                    request,
                    transport_continuation_valid.then_some(id),
                    output_items,
                    usage.as_ref(),
                    server_reasoning_included,
                )
                .map_err(|_| NanocodeError::MalformedResponse {
                    detail: "completed turn did not have a response ID",
                })?;
            if resumed
                && crate::sim::mutated(crate::sim::Mutation::ResumedDeltaReplayed)
                && let Some(id) = &self.stats.last_response_id
            {
                session
                    .conversation
                    .managed
                    .resume_continuation(id, delta_start)
                    .map_err(|error| NanocodeError::InvalidExecutionPolicy(error.to_string()))?;
            }
            session.conversation.reasoning.reconcile_history_repair(
                previous_history.iter(),
                session.conversation.managed.history(),
            );
            if self.turn_compaction == TurnCompaction::AwaitingRelief
                && self
                    .auto_compact_token_limit()
                    .is_some_and(|limit| session.conversation.active_context_tokens() < limit)
            {
                self.turn_compaction = TurnCompaction::Ready;
            }
            let checked_final = if code_calls.is_empty() && end_turn == Some(false) {
                None
            } else {
                finish_check.answer()
            };
            let nudged_final = if code_calls.is_empty() && end_turn == Some(false) {
                None
            } else {
                persistence_final.take()
            };
            acted |= !code_calls.is_empty();

            if code_calls.is_empty() {
                if ending.requested()
                    && !crate::sim::mutated(crate::sim::Mutation::EndAfterToolsKeepsSteers)
                {
                    pending_steers.extend(steers.drain());
                    withdraw_unread(self.execution_steps.as_ref(), &mut pending_steers).await?;
                    return Ok(nudged_final
                        .or(final_message.filter(|message| !message.trim().is_empty()))
                        .or(checked_final)
                        .unwrap_or_default());
                }
                if end_turn == Some(false) {
                    continue;
                }
                loop {
                    let mut live_steers = VecDeque::new();
                    while let Some(steer) = pending_steers.pop_front() {
                        if steer.delivery.get() != crate::agent::execution::SteerDelivery::Withdrawn
                        {
                            live_steers.push_back(steer);
                        }
                    }
                    pending_steers = live_steers;
                    let queued = steers.drain();
                    if queued.is_empty() {
                        break;
                    }
                    pending_steers.extend(queued);
                }
                if !pending_steers.is_empty() {
                    persistence_final = None;
                    continue;
                }
                let message = final_message.filter(|message| !message.trim().is_empty());
                let nudged_final = match nudged_final {
                    Some(nudged_final)
                        if !crate::sim::mutated(crate::sim::Mutation::NudgeReplyReplacesFinal) =>
                    {
                        nanocode_trace::info!(
                            target: "nanocode",
                            model_call_index = call_index,
                            "persistence notice answered without further work; keeping the final message before it"
                        );
                        return Ok(nudged_final);
                    }
                    nudged_final => nudged_final,
                };
                if message.is_none()
                    && let Some(checked_final) = checked_final.or(nudged_final)
                {
                    nanocode_trace::info!(
                        target: "nanocode",
                        model_call_index = call_index,
                        "completion notice answered with an empty reply; keeping the final message before it"
                    );
                    return Ok(checked_final);
                }
                if self.config.headless_tuning()
                    && !self
                        .context_source
                        .session_context()
                        .settings
                        .exact_instructions
                    && !refusal_nudged
                    && (has_refusal
                        || message
                            .as_deref()
                            .is_some_and(nanocode_tool_host::deadline::is_soft_refusal))
                {
                    refusal_nudged = true;
                    persistence_final = message;
                    nanocode_trace::info!(
                        target: "nanocode",
                        model_call_index = call_index,
                        has_refusal,
                        "headless turn ended with a refusal in an authorized sandbox; continuing once"
                    );
                    self.append_notice(
                        &mut session.conversation,
                        call_index,
                        nanocode_tool_host::deadline::REFUSAL_RECOVERY_NUDGE,
                    )?;
                    continue;
                }
                let persistence_nudge = self
                    .context_source
                    .session_context()
                    .settings
                    .persistence_nudge
                    != Some(false);
                if message.is_none() && !persistence_nudge {
                    return Ok(String::new());
                }
                if self.config.headless_tuning()
                    && persistence_nudge
                    && !incomplete_nudged
                    && message
                        .as_deref()
                        .is_some_and(|message| self.persistence_nudge.matches(message))
                {
                    incomplete_nudged = true;
                    persistence_final = message;
                    nanocode_trace::info!(
                        target: "nanocode",
                        model_call_index = call_index,
                        "headless turn ended with a message that admits incomplete work; continuing once"
                    );
                    self.append_notice(
                        &mut session.conversation,
                        call_index,
                        nanocode_tool_host::deadline::PERSISTENCE_NUDGE,
                    )?;
                    continue;
                }
                if message.is_none() && !reprompted {
                    reprompted = true;
                    self.append_notice(
                        &mut session.conversation,
                        call_index,
                        empty_response(&self.tools.selected),
                    )?;
                    continue;
                }
                if self.config.headless_tuning()
                    && self.config.finish_check
                    && self.finish_check
                    && acted
                    && matches!(finish_check, FinishCheck::Due)
                    && self
                        .deadline
                        .as_ref()
                        .is_some_and(|reminders| !reminders.last_passed())
                {
                    finish_check = FinishCheck::Asked(message);
                    self.append_notice(
                        &mut session.conversation,
                        call_index,
                        &if self.config.persist_finish {
                            nanocode_tool_host::deadline::persisting_finish_notice(
                                self.deadline.as_ref(),
                                false,
                            )
                        } else {
                            nanocode_tool_host::deadline::finish_notice(
                                self.deadline.as_ref(),
                                false,
                            )
                        },
                    )?;
                    continue;
                }
                if message.is_none() {
                    nanocode_trace::warn!(
                        target: "nanocode",
                        model_call_index = call_index,
                        "turn ended without a final message or exec call after the empty-response reprompt"
                    );
                }
                return Ok(message.unwrap_or_default());
            }

            self.prompt_cache
                .publish_live(Some(Self::checkpoint_from_session(
                    session,
                    self.global_instructions.clone(),
                )));
            let context = if replayed {
                self.context_source
                    .session_context()
                    .settings
                    .context_steps
                    .is_some()
                    .then_some(ResultContext::Replay)
            } else {
                usage
                    .as_ref()
                    .and_then(|usage| {
                        nanocode_tool_host::context_steps::for_session(
                            &self.context_source.session_context().settings,
                            session.conversation.context_step,
                            usage.input_tokens,
                            self.config.context_window_tokens,
                        )
                    })
                    .map(ResultContext::Fresh)
            };
            let history = code_calls
                .iter()
                .any(|call| call.name == nanocode_tool_host::code_mode::PYTHON_TOOL_NAME)
                .then(|| session.exec_history());
            {
                let tools = self.execute_model_tools(
                    &session.tools,
                    &mut session.conversation,
                    call_index,
                    ToolBatch {
                        calls: code_calls,
                        history,
                        turn_id: session.factory.profile().turn_id(),
                        context,
                        refuse_before_words,
                    },
                );
                let tool_control = session.tools.control();
                let mut preempted = false;
                let mut tools = std::pin::pin!(tools);
                loop {
                    let mut due = None;
                    let mut steer_due = |steer: &crate::agent::execution::QueuedSteer| {
                        if steer.delivery.get() == crate::agent::execution::SteerDelivery::Pending {
                            let at = if crate::sim::mutated(crate::sim::Mutation::SteerPreemptsCell)
                            {
                                Some(nanocode_platform::now())
                            } else {
                                steer.due
                            };
                            due = match (due, at) {
                                (Some(earlier), Some(at)) => Some(std::cmp::min(earlier, at)),
                                (earlier, at) => earlier.or(at),
                            };
                        }
                        false
                    };
                    pending_steers.iter().for_each(|steer| {
                        steer_due(steer);
                    });
                    steers.any(steer_due);
                    if !preempted && due.is_some_and(|at| at <= nanocode_platform::now()) {
                        preempted = true;
                        tool_control.preempt_turn().await;
                    }
                    let expired = async {
                        match due.filter(|_| !preempted) {
                            Some(at) => nanocode_platform::sleep_until(at).await,
                            None => std::future::pending().await,
                        }
                    };
                    nanocode_sync::select! {
                        outcome = &mut tools => { outcome?; break; }
                        changed = preempt.changed() => {
                            if changed.is_err() { break tools.await?; }
                        }
                        () = expired => {}
                    }
                }
            }
            self.prompt_cache.publish_live(None);
            if ending.requested()
                && !(crate::sim::mutated(crate::sim::Mutation::EndAfterToolsKeepsSteers)
                    && (!pending_steers.is_empty()
                        || steers.any(|steer| {
                            steer.delivery.get()
                                != crate::agent::execution::SteerDelivery::Withdrawn
                        })))
            {
                pending_steers.extend(steers.drain());
                withdraw_unread(self.execution_steps.as_ref(), &mut pending_steers).await?;
                nanocode_trace::info!(
                    target: "nanocode",
                    model_call_index = call_index,
                    "turn ended after its tool batch at its owner's request"
                );
                if crate::sim::mutated(crate::sim::Mutation::SubmitDropsPendingOutput) {
                    session.conversation.managed.clear_delta();
                }
                return Ok(String::new());
            }
            if let Some(notice) = self
                .deadline
                .as_ref()
                .and_then(nanocode_tool_host::deadline::Reminders::notice)
            {
                self.append_notice(&mut session.conversation, call_index, &notice)?;
            }
        }
    }

    pub(super) async fn drain_steers(
        &mut self,
        conversation: &mut ConversationState,
        pending_steers: &mut VecDeque<QueuedSteer>,
        model_call_index: u32,
    ) -> Result<()> {
        if let Some(bound) = pending_steers
            .front()
            .and_then(|steer| steer.model_call_index)
            && bound < model_call_index
        {
            return Err(NanocodeError::InvalidExecutionPolicy(format!(
                "retained steer was bound to model call {bound}, reached {model_call_index}"
            )));
        }
        while pending_steers.front().is_some_and(|steer| {
            steer.model_call_index == Some(model_call_index)
                || (steer.model_call_index.is_none()
                    && steer.accepted_after_model_call_index < model_call_index)
        }) {
            let steer = pending_steers
                .pop_front()
                .expect("eligible steering input disappeared");
            if !steer.delivery.consume().await {
                continue;
            }
            let instruction_bytes = steer.prompt.text_bytes();
            let user_content = self
                .images
                .prepare_user_input(&steer.prompt.instruction)
                .await
                .map_err(nanocode_durability::agent_store_error)?;
            if steer.model_call_index.is_none()
                && let (Some(steps), Some(index)) = (&self.execution_steps, steer.durable_index)
            {
                settling(&self.interrupt, steps.bind_steer(index, model_call_index)).await?;
            }
            if trace_content_enabled()
                && let Ok(content) = serde_json::to_string(&steer.prompt)
            {
                info!(
                    target: "nanocode",
                    content_kind = "steer",
                    content = content.as_str(),
                    "turn content"
                );
            }
            if let Some(revision) = steer.prompt.instruction_revision() {
                self.instruction_revision = Some(revision);
            }
            if let Some(notice) = steer.prompt.words_before_tools() {
                self.words_before_tools = Some(notice.to_owned());
            }
            conversation.append(prompt_messages(&steer.prompt, user_content));
            self.stats.steers += 1;
            self.events.emit(
                AgentEventKind::RunSteered,
                RunSteered {
                    steer_index: self.stats.steers,
                    instruction_bytes,
                    message_id: steer.message_id.as_deref(),
                },
            )?;
            self.check_interrupt()?;
        }
        Ok(())
    }
}

use crate::ErrorExt as _;

enum FinishCheck {
    Due,
    Asked(Option<String>),
    Settled,
}

impl FinishCheck {
    fn answer(&mut self) -> Option<String> {
        match std::mem::replace(self, Self::Settled) {
            Self::Asked(message) => message,
            Self::Due => {
                *self = Self::Due;
                None
            }
            Self::Settled => None,
        }
    }
}

const MAX_CONSECUTIVE_COMMENTARY_LOOPS: usize = 4;

const fn resolve_commentary_end_turn(
    end_turn: Option<bool>,
    has_code_calls: bool,
    has_final_message: bool,
    has_commentary: bool,
    commentary_only_loops: &mut usize,
) -> Option<bool> {
    if !has_code_calls && !has_final_message && has_commentary {
        if *commentary_only_loops < MAX_CONSECUTIVE_COMMENTARY_LOOPS {
            *commentary_only_loops += 1;
            return Some(false);
        }
        return match end_turn {
            Some(false) => None,
            other => other,
        };
    }
    *commentary_only_loops = 0;
    end_turn
}

async fn steered(
    pending: &VecDeque<crate::agent::execution::QueuedSteer>,
    steers: &nanocode_sync::Inbox<crate::agent::execution::QueuedSteer>,
    preempt: &mut watch::Receiver<u64>,
) {
    let cuts = |steer: &crate::agent::execution::QueuedSteer| {
        steer.cuts && steer.delivery.get() == crate::agent::execution::SteerDelivery::Pending
    };
    loop {
        if pending.iter().any(cuts) || steers.any(cuts) {
            return;
        }
        if preempt.changed().await.is_err() {
            return std::future::pending().await;
        }
    }
}

async fn withdraw_unread(
    steps: Option<&ExecutionSteps>,
    pending: &mut VecDeque<crate::agent::execution::QueuedSteer>,
) -> Result<()> {
    for steer in pending.drain(..).rev() {
        match steps {
            Some(steps) => steps.withdraw_unread(&steer).await?,
            None => steer.delivery.withdraw_local(),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_terminal_identifies_durability_without_its_source()
    -> std::result::Result<(), serde_json::Error> {
        let config = ModelConfig::for_sim(Model::default());
        let stats = RunStats::default();
        let error = NanocodeError::execution_policy_with_disposition(
            "durability",
            crate::ExecutionPolicyDisposition::Reopen,
            std::io::Error::other("private storage detail"),
        );
        let payload = serde_json::to_value(terminal_payload(
            ("failed", Some(&error)),
            Duration::ZERO,
            &config,
            config.model,
            config.thinking,
            &stats,
            &stats.turn_usage(),
        ))?;
        assert_eq!(payload["reason_code"], "durability");
        assert!(!payload.to_string().contains("private storage detail"));
        let decoded: nanocode_types::events::RunTerminal = serde_json::from_value(payload)?;
        assert_eq!(
            decoded.reason_code,
            nanocode_types::events::RunFailureReason::Durability
        );
        Ok(())
    }

    #[test]
    fn commentary_only_loop_is_capped_at_four_and_resets_on_progress() {
        let mut loops = 0;
        for expected in 1..=4 {
            assert_eq!(
                resolve_commentary_end_turn(None, false, false, true, &mut loops),
                Some(false)
            );
            assert_eq!(loops, expected);
        }
        assert_eq!(
            resolve_commentary_end_turn(None, false, false, true, &mut loops),
            None
        );
        assert_eq!(
            resolve_commentary_end_turn(Some(false), false, false, true, &mut loops),
            None
        );
        assert_eq!(loops, 4);

        assert_eq!(
            resolve_commentary_end_turn(None, true, false, true, &mut loops),
            None
        );
        assert_eq!(loops, 0);
        assert_eq!(
            resolve_commentary_end_turn(None, false, false, true, &mut loops),
            Some(false)
        );
        assert_eq!(loops, 1);
    }
}
