use super::*;
use crate::agent::compactions::{Compactions, IdleInstall};
use nanocode_agent_core::compaction::{
    AtBoundary, CompactionInstalled, CompactionTail, Compactor, ContextLoad, Install,
    InstalledCompaction, PreparedCompaction as _,
};
use nanocode_durability_core::TailTurn;

#[derive(Deserialize, Serialize)]
pub(super) struct WarmupExecution {
    pub(super) response_id: String,
    pub(super) attempt: u32,
    pub(super) connection_generation: u32,
    pub(super) usage: Option<Usage>,
    pub(super) server_reasoning_included: bool,

    #[serde(skip)]
    transport_continuation_valid: bool,
}

pub(super) struct WarmupOutcome {
    pub(super) baseline_established: bool,
    pub(super) response_id: Option<String>,
    pub(super) server_reasoning_included: bool,
}

struct CompactionLifecycle<'a> {
    events: &'a EventSink,
    stats: &'a mut RunStats,
    span: nanocode_trace::Span,
    after_model_call_index: u32,
    started_at: Instant,
    finished: bool,
}

impl CompactionLifecycle<'_> {
    fn fail(&mut self, error: &str) -> Result<()> {
        self.finished = true;
        let duration_ns = elapsed_ns(self.started_at);
        self.span.record("status", "failed");
        self.span.record("otel.status_code", "ERROR");
        self.span.record("duration_ns", duration_ns);
        self.stats.model_duration_ns += duration_ns;
        self.stats.compaction_duration_ns += duration_ns;
        self.events.emit(
            AgentEventKind::ModelCompactionFailed,
            CompactionFailed {
                after_model_call_index: self.after_model_call_index,
                duration_ns,
                error,
            },
        )?;
        Ok(())
    }
}

impl Drop for CompactionLifecycle<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.fail("compaction cancelled");
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(untagged)]
enum RecordedCompactionOutcome {
    Success(RecordedCompactionResult),
    Failure {
        compaction_error: String,
        #[serde(default)]
        requires_session_stop: bool,
        #[serde(default)]
        recovery: crate::error::CompactionRecovery,
    },
}

#[derive(Deserialize, Serialize)]
struct RecordedCompactionResult {
    response_id: String,
    status: String,
    item: ResponseItem,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    summary: Option<String>,
    usage: Option<Usage>,
    attempt: u32,
    connection_generation: u32,
    server_reasoning_included: bool,
    duration_ns: u64,
    time_to_first_event_ns: u64,
    time_to_first_output_ns: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    service_tier: Option<ServiceTier>,
}

pub(super) enum ModelTaskOutcome {
    Completed(String),
    Cancelled,
}

#[derive(Clone, Copy)]
pub(super) struct CompactionEffort {
    pub(super) request: Thinking,
    pub(super) effort: Thinking,
    pub(super) update: bool,
}

impl CompactionEffort {
    pub(super) fn resolve(
        config: &ModelConfig,
        model: Model,
        thinking: Thinking,
        chosen: Option<Thinking>,
        reasoning: &crate::reasoning::ReasoningState,
    ) -> Self {
        let supported = config.supports_reasoning_effort_updates(model);
        let request = reasoning.request_effort(model, thinking, supported);
        let current = reasoning.effective_effort(model, thinking, supported);
        let effort = chosen
            .filter(|effort| supported && model.supports_thinking(*effort))
            .unwrap_or(current);
        Self {
            request,
            effort,
            update: effort != current,
        }
    }
}

pub(super) struct AcceptedCompact {
    index: u32,
    response: RecordedCompactionResult,
    content: CompactionContent,
    usage: TurnUsage,
}

impl AcceptedCompact {
    fn publish(
        &self,
        events: &EventSink,
        status: CompactionStatus,
        host_binding: Option<&StagedToolDescription>,
    ) {
        let response = &self.response;
        let _ = events.emit(
            AgentEventKind::ModelCompactionCompleted,
            CompactionCompleted {
                content: &self.content,
                after_model_call_index: self.index,
                response_id: &response.response_id,
                attempt: response.attempt,
                connection_generation: response.connection_generation,
                status: match status {
                    CompactionStatus::Completed => "completed",
                    CompactionStatus::Failed => "failed",
                    CompactionStatus::Unresolved => "unresolved",
                },
                host_binding,
                duration_ns: response.duration_ns,
                time_to_first_event_ns: response.time_to_first_event_ns,
                time_to_first_output_ns: response.time_to_first_output_ns,
                usage: response.usage.as_ref(),
            },
        );
    }

    pub(super) fn reject(self, events: &EventSink, error: NanocodeError) -> NanocodeError {
        self.publish(events, CompactionStatus::failure(&error), None);
        CompactionStatus::settlement_error(error, self.usage)
    }
}

pub(crate) fn compaction_trigger(
    config: &ModelConfig,
    model: Model,
    settings: &nanocode_home::SessionSettings,
) -> Option<u64> {
    if settings.auto_compact == Some(false) {
        return None;
    }
    match config.auto_compact_token_limit {
        Some(trigger) if !crate::sim::mutated(crate::sim::Mutation::TriggerIgnored) => {
            Some(trigger)
        }
        _ => Some(compaction::default_auto_compact_token_limit(
            model.as_str(),
            config.context_window_tokens,
        )),
    }
}

pub(crate) fn set_compaction_trigger(
    config: &mut Arc<ModelConfig>,
    trigger: Option<u64>,
) -> Result<()> {
    if let Some(trigger) = trigger {
        ContextBudget::check_trigger(trigger, config.context_window_tokens)?;
    }
    Arc::make_mut(config).auto_compact_token_limit = trigger;
    Ok(())
}

pub(crate) fn context_budget(
    config: &ModelConfig,
    model: Model,
    settings: &nanocode_home::SessionSettings,
    estimated_input: u64,
) -> ContextBudget {
    ContextBudget {
        window: config.context_window_tokens,
        trigger: compaction_trigger(config, model, settings),
        estimated_input,
    }
}

impl ModelRun {
    pub(super) fn auto_compact_token_limit(&self) -> Option<u64> {
        compaction_trigger(
            &self.config,
            self.model,
            &self.context_source.session_context().settings,
        )
    }

    pub(super) async fn at_request_boundary(
        &mut self,
        index: u32,
        session: &mut ModelSessionState,
        replaced: &mut bool,
    ) -> Result<()> {
        if let Some(policy) = self.config.working_state {
            session.conversation.managed.apply_working_state(policy);
        }
        let load = ContextLoad {
            input: session.conversation.active_context_tokens(),
            window: self.config.context_window_tokens,
            trigger: self.auto_compact_token_limit(),
        };
        let at = if self.force_compaction && load.trigger.is_some() {
            AtBoundary::Overflow
        } else {
            let compactions = Arc::clone(&self.compactions);
            let stopped = self.stopped();
            let mut live = LiveHistory {
                run: self,
                session,
                idle: None,
                replaced: false,
            };
            let at = Compactor::at_boundary(&compactions, &mut live, load, stopped).await?;
            *replaced |= live.replaced;
            self.release_interrupt()?;
            at
        };
        if at == AtBoundary::Overflow && !*replaced {
            *replaced = self.compact_in_foreground(index, session, false).await?;
        }
        Ok(())
    }

    fn stopped(&self) -> impl Future<Output = ()> + Send + use<> {
        let interrupt = Arc::clone(&self.interrupt);
        std::future::poll_fn(move |_| match *interrupt.get() {
            Interrupt::Latched => std::task::Poll::Ready(()),
            Interrupt::Enabled | Interrupt::Settling => std::task::Poll::Pending,
        })
    }

    fn release_interrupt(&self) -> Result<()> {
        if *self.interrupt.get() == Interrupt::Latched {
            return Err(NanocodeError::TurnCancelled);
        }
        self.interrupt.set(Interrupt::Enabled);
        Ok(())
    }

    pub(super) async fn compact_in_foreground(
        &mut self,
        index: u32,
        session: &mut ModelSessionState,
        refused: bool,
    ) -> Result<bool> {
        let compactions = Arc::clone(&self.compactions);
        let replaced = compactions
            .compactor()
            .foreground(self.replace_history(index, session, refused))
            .await;
        match replaced {
            Ok(()) => {
                self.release_interrupt()?;
                Ok(true)
            }
            Err(NanocodeError::CompactionFailed { .. }) if self.events.attempt_finished() => {
                Ok(false)
            }
            Err(NanocodeError::CompactionRefused(_))
                if !crate::sim::mutated(crate::sim::Mutation::RefusedCompactionEndsTurn) =>
            {
                Ok(false)
            }
            Err(error) => Err(error),
        }
    }

    async fn replace_history(
        &mut self,
        index: u32,
        session: &mut ModelSessionState,
        refused: bool,
    ) -> Result<()> {
        let receipt = self
            .perform_compaction(
                index,
                session.conversation.managed.compaction_request(),
                session.conversation.active_context_tokens(),
                self.auto_compact_token_limit(),
                &session.factory,
                CompactionEffort::resolve(
                    &self.config,
                    self.model,
                    self.thinking,
                    self.compaction_thinking,
                    &session.conversation.reasoning,
                ),
            )
            .await?;
        match self.foreground_cut(session, &receipt, refused).await {
            Ok((candidate, staged)) => {
                *session = candidate;
                self.publish_compaction(session, &receipt, staged.as_ref());
                Ok(())
            }
            Err(error) => Err(receipt.reject(&self.events, error)),
        }
    }

    async fn repinned(
        &mut self,
        session: &ModelSessionState,
        instructions: Option<&str>,
    ) -> Result<(ModelSessionState, Option<StagedToolDescription>)> {
        let tools = &session.tools;
        let profile = session.factory.profile();
        let settings = &self.context_source.session_context().settings;
        let candidate = tools
            .compaction_model_specs(self.events.request_id(), self.transient)
            .await
            .map_err(NanocodeError::InvalidRequest)?;
        let mut specs = candidate.specs;
        crate::__private::sort_definitions(&mut specs);
        append_web_search(tools, &self.config, self.model, settings, &mut specs);
        let prefix = if crate::sim::mutated(crate::sim::Mutation::CompactionKeepsPin) {
            profile.shared_prefix()
        } else {
            request_profile(
                profile.session_id(),
                profile.prompt_cache_key(),
                specs,
                instructions
                    .filter(|_| {
                        !crate::sim::mutated(crate::sim::Mutation::RenderedInstructionsDropped)
                    })
                    .unwrap_or(&self.live_config().base_system_prompt()),
                self.model,
                self.config.lean_custom_tool_arguments,
                self.config.headless_tuning(),
            )?
            .shared_prefix()
        };
        let next = ModelSessionState {
            workspace: session.workspace.clone(),
            tools: Arc::clone(tools),
            factory: session.factory.with_prefix(prefix),
            prefix_settings: super::live_prefix_settings(&self.config, settings),
            host_binding: candidate
                .staged
                .clone()
                .or_else(|| session.host_binding.clone()),
            conversation: session.conversation.clone(),
            context: session.context.clone(),
            preserve_inherited_delta: false,
            sent_prefix: None,
        };
        Ok((next, candidate.staged))
    }

    fn initial_context(
        &self,
        thinking: Thinking,
        context: Option<&crate::session::ContextSnapshot>,
        tools: &ToolRuntime,
    ) -> Option<[ResponseItem; 2]> {
        let settings = &self.context_source.session_context().settings;
        let context = context.filter(|_| !settings.exact_instructions)?;
        Some([
            developer_context(&self.config, thinking, tools.contains("spawn_agent")),
            context.full_item(),
        ])
    }

    async fn foreground_cut(
        &mut self,
        session: &ModelSessionState,
        receipt: &AcceptedCompact,
        refused: bool,
    ) -> Result<(ModelSessionState, Option<StagedToolDescription>)> {
        let (mut next, staged) = self.repinned(session, None).await?;
        let context = self.initial_context(self.thinking, next.context.snapshot(), &next.tools);
        let conversation = &mut next.conversation;
        conversation.observe_server_reasoning(receipt.response.server_reasoning_included);
        let budget = match &context {
            Some(_) => self.turn_budget(conversation, BudgetPhase::Compact)?,
            None => None,
        };
        conversation.install_compaction(
            receipt.response.item.clone(),
            context,
            next.factory.profile().prefix(),
        );
        conversation.append(budget);
        conversation.commit_tail();
        self.stats.last_response_id = None;
        let rejected = refused.then(|| model_step_id(receipt.index));
        if self.facts_authoritative()
            && let (Some(steps), Some(step)) = (&self.execution_steps, &rejected)
        {
            steps
                .complete_model(
                    step.clone(),
                    &serde_json::json!({"refused": "context overflow"}),
                )
                .await?;
        }
        self.persist_cut(&mut next, rejected, None, Vec::new(), None)
            .await?;
        Ok((next, staged))
    }

    async fn persist_cut(
        &mut self,
        next: &mut ModelSessionState,
        rejected: Option<String>,
        installed: Option<InstalledCompaction>,
        tail_turns: Vec<TailTurn>,
        idle: Option<(&IdleInstall<'_>, ResponseHistory)>,
    ) -> Result<()> {
        let authoritative = self.facts_authoritative();
        if !authoritative {
            match &idle {
                Some((idle, _)) => {
                    idle.commit(Self::checkpoint_from_session(
                        next,
                        false,
                        self.global_instructions.clone(),
                    ))
                    .await?;
                }
                None => {
                    self.retain_cut(next, ExecutionPhase::Generate, rejected)
                        .await?;
                }
            }
        }
        let cut = self
            .cut_facts(next, installed, tail_turns, idle.map(|(_, live)| live))
            .await;
        match cut {
            Err(error) if !authoritative => {
                nanocode_trace::warn!(%error, "Codex derivative fact write failed");
                Ok(())
            }
            cut => {
                self.wrote_cut |= authoritative && cut.is_ok();
                cut
            }
        }
    }

    pub(super) async fn install_prepared(
        &mut self,
        session: &mut ModelSessionState,
        install: Install<'_, Compactions>,
        idle: Option<&IdleInstall<'_>>,
    ) -> Result<CompactionInstalled> {
        let Install {
            installed,
            cut,
            snapshot,
            summary,
            instructions,
            turns,
            ..
        } = install;
        self.interrupt.set(Interrupt::Settling);
        if let Some(idle) = idle {
            self.execution_steps = idle.execution.steps(installed.id.as_str());
            session.factory = session.factory.for_logical_turn(idle.logical_turn);
        }
        let open = match (idle, &self.execution_steps) {
            (None, Some(steps)) => Some(steps.operation_id().to_owned()),
            _ => None,
        };
        let (mut next, staged) = self.repinned(session, instructions.as_deref()).await?;
        let context = self.initial_context(snapshot.thinking, snapshot.context(), &next.tools);
        let conversation = &mut next.conversation;
        conversation.observe_server_reasoning(summary.server_reasoning_included);
        let tail = conversation.install_prepared(
            cut.items,
            summary.item,
            context.as_ref().map_or(&[], |context| &context[..]),
            next.factory.profile().prefix(),
        );
        conversation.commit_tail();
        next.context
            .restore_host_instructions(&next.conversation.managed, &self.config);
        self.stats.last_response_id = None;
        let kept = next.conversation.managed.history().skip(tail.start());
        let kept = CompactionTail {
            items: kept.len() as u64,
            tokens: kept
                .map(crate::client::session::estimate_item_tokens)
                .fold(0, u64::saturating_add),
        };
        if idle.is_none()
            && context.is_some()
            && !crate::sim::mutated(crate::sim::Mutation::InstallMovesDeadline)
            && self
                .turn_budget(&next.conversation, BudgetPhase::Continue)?
                .is_some()
        {
            let budget = self.turn_budget(&session.conversation, BudgetPhase::Compact)?;
            next.conversation.append(budget);
            next.conversation.commit_tail();
        }
        let tail_turns = turns
            .into_iter()
            .filter(|turn| {
                turn.start.is_none()
                    || turn.end.is_some()
                    || open.as_ref() == Some(&turn.request_id)
            })
            .map(|turn| turn.placed(|at| super::facts::index(tail.moved(at))))
            .collect::<Result<Vec<_>>>()?;
        let idle = idle.map(|idle| (idle, session.conversation.shared_history()));
        self.persist_cut(&mut next, None, Some(installed), tail_turns, idle)
            .await?;
        *session = next;
        if !crate::sim::mutated(crate::sim::Mutation::InstallKeepsForce) {
            self.force_compaction = false;
        }
        if let Some(instructions) = instructions {
            self.compactions.instructions.set(instructions.into());
        }
        if let Some(description) = &staged {
            session
                .tools
                .commit_compaction_mcp_description(self.events.request_id(), description);
        }
        Ok(CompactionInstalled {
            tail: kept,
            input_tokens: session.conversation.active_context_tokens(),
            content: summary.content,
            host_binding: staged,
            refusal_fallback: None,
        })
    }

    pub(crate) fn facts_authoritative(&self) -> bool {
        self.execution_steps
            .as_ref()
            .and_then(ExecutionSteps::facts)
            .is_some_and(|f| f.keeps_only_facts())
    }

    async fn cut_facts(
        &mut self,
        session: &ModelSessionState,
        installed: Option<InstalledCompaction>,
        tail_turns: Vec<TailTurn>,
        idle: Option<ResponseHistory>,
    ) -> Result<()> {
        if self
            .execution_steps
            .as_ref()
            .and_then(ExecutionSteps::facts)
            .is_none()
        {
            return Ok(());
        }
        let profile = session.factory.profile();
        let render = RenderTemplate::resolve(
            &self.config,
            self.model,
            self.thinking,
            self.service_tier,
            profile,
        )
        .map_err(|e| NanocodeError::InvalidExecutionPolicy(e.to_string()))?;
        super::facts::fact_compaction(
            self.execution_steps.as_ref(),
            profile.logical_turn(),
            self.defaults,
            &sent_history(
                &self.images,
                &session.conversation.managed.generation_request(),
                self.model,
                &self.config,
            )
            .await?,
            idle,
            crate::durability::CutTemplate {
                snapshot: Self::checkpoint_from_session(
                    session,
                    false,
                    self.global_instructions.clone(),
                ),
                render,
                request: serde_json::Map::from_iter([
                    ("model".into(), Value::from(self.model.as_str())),
                    (
                        "service_tier".into(),
                        Value::from(self.service_tier.as_str()),
                    ),
                ]),
                tool_output_tokens: self.fact_tool_tokens(),
                installed,
                tail_turns,
            },
        )
        .await
    }

    fn publish_compaction(
        &mut self,
        session: &ModelSessionState,
        receipt: &AcceptedCompact,
        staged: Option<&StagedToolDescription>,
    ) {
        self.force_compaction = false;
        if let Some(description) = staged {
            session
                .tools
                .commit_compaction_mcp_description(self.events.request_id(), description);
        }
        receipt.publish(&self.events, CompactionStatus::Completed, staged);
    }

    pub(super) fn sends_warmup(&self) -> bool {
        !matches!(self.config.responses_transport, ResponsesTransport::Https)
            && self.config.websocket_warmup
            && !self.events.gated()
    }

    pub(super) async fn perform_warmup(
        &mut self,
        factory: &ResponsesAttemptFactory,
        request_effort: Thinking,
    ) -> Result<WarmupOutcome> {
        if !self.sends_warmup() {
            return Ok(WarmupOutcome {
                baseline_established: false,
                response_id: None,
                server_reasoning_included: false,
            });
        }
        let started_at = Instant::now();
        self.events.emit(
            AgentEventKind::ModelWarmupStarted,
            WarmupStarted {
                model: self.model.as_str(),
                prompt_cache_key: factory.profile().prompt_cache_key(),
            },
        )?;
        let span = warmup_span(&self.config, self.model);
        if let Some(content) = serialize_trace_content(factory.profile().prefix()) {
            record_span_content(&span, "model.input", &content);
        }

        let shared_prompt_cache = self
            .execution_steps
            .is_none()
            .then(|| self.prompt_cache.shared().cloned())
            .flatten();
        let mut shared_prefix_warmed = false;
        let outcome = if let Some(cache) = shared_prompt_cache {
            match cache.entry(self.model, factory.profile()).await {
                Ok(entry) => {
                    let mut execution = None;
                    let initialized = entry
                        .get_or_try_init(|| async {
                            let completed =
                                self.execute_warmup(factory, &span, request_effort).await?;
                            execution = Some(completed);
                            Ok(())
                        })
                        .await;
                    initialized.map(|()| {
                        shared_prefix_warmed = execution.is_none();
                        execution.flatten()
                    })
                }
                Err(error) => Err(error),
            }
        } else {
            self.execute_warmup(factory, &span, request_effort).await
        };
        let execution = match outcome {
            Ok(outcome) => outcome,
            Err(error) => {
                span.record("status", "failed");
                span.record("otel.status_code", "ERROR");
                span.record("duration_ns", elapsed_ns(started_at));
                return self.warmup_failed(started_at, error);
            }
        };
        let duration_ns = elapsed_ns(started_at);
        if execution.is_none() && !shared_prefix_warmed {
            span.record("status", "failed");
            span.record("otel.status_code", "ERROR");
            span.record("duration_ns", duration_ns);
            self.stats.warmup_duration_ns += duration_ns;
            self.events.emit(
                AgentEventKind::ModelWarmupFailed,
                WarmupFailed {
                    duration_ns,
                    error: "replayed a failed warmup",
                },
            )?;
            return Ok(WarmupOutcome {
                baseline_established: false,
                response_id: None,
                server_reasoning_included: false,
            });
        }
        let (response_id, source, attempt, connection_generation, usage, server_reasoning_included) =
            if let Some(execution) = execution {
                if let Some(usage) = &execution.usage {
                    self.stats
                        .warmup_usage
                        .add(usage, self.model, self.service_tier);
                }
                (
                    execution
                        .transport_continuation_valid
                        .then_some(execution.response_id),
                    "response",
                    Some(execution.attempt),
                    Some(execution.connection_generation),
                    execution.usage,
                    execution.server_reasoning_included,
                )
            } else {
                (None, "shared_prefix", None, None, None, false)
            };
        span.record("warmup.source", source);
        if let Some(usage) = &usage {
            record_usage(&span, usage, self.model, self.service_tier);
        }
        span.record("status", "completed");
        span.record("otel.status_code", "OK");
        span.record("duration_ns", duration_ns);
        self.stats.warmup_duration_ns += duration_ns;
        self.stats.last_response_id.clone_from(&response_id);
        self.events.emit(
            AgentEventKind::ModelWarmupCompleted,
            WarmupCompleted {
                response_id: response_id.as_deref(),
                source,
                attempt,
                connection_generation,
                duration_ns,
                usage: usage.as_ref(),
            },
        )?;
        Ok(WarmupOutcome {
            baseline_established: true,
            response_id,
            server_reasoning_included,
        })
    }

    pub(super) async fn execute_warmup(
        &mut self,
        factory: &ResponsesAttemptFactory,
        span: &nanocode_trace::Span,
        request_effort: Thinking,
    ) -> Result<Option<WarmupExecution>> {
        if let Some(steps) = &self.execution_steps
            && let crate::agent::ExecutionStep::Replay(output) = steps
                .begin::<_, Option<WarmupExecution>>("warmup", "warmup", &())
                .await?
        {
            return Ok(output);
        }
        let success = match self
            .client
            .execute(factory.warmup(self.model, request_effort, self.service_tier))
            .instrument(span.clone())
            .await
        {
            Ok(success) => success,
            Err(error) => {
                let error = NanocodeError::from(error);
                if !error
                    .responses_error()
                    .is_some_and(|source| source.is_misalignment_policy_violation())
                    && let Some(steps) = &self.execution_steps
                {
                    steps.complete("warmup", &None::<WarmupExecution>).await?;
                }
                return Err(error);
            }
        };
        let attempt = success.attempt();
        let connection_generation = success.connection_generation();
        let server_reasoning_included = success.server_reasoning_included();
        let ResponsesOutput::Warmup(response) = success.into_output() else {
            span.record("status", "failed");
            span.record("otel.status_code", "ERROR");
            return Err(NanocodeError::InvalidAttemptState {
                detail: "warmup returned a non-warmup response",
            });
        };
        let output = WarmupExecution {
            response_id: response.id,
            attempt,
            connection_generation,
            usage: response.usage,
            server_reasoning_included,
            transport_continuation_valid: true,
        };
        if let Some(steps) = &self.execution_steps {
            steps.complete("warmup", &Some(&output)).await?;
        }
        Ok(Some(output))
    }

    pub(super) fn warmup_failed<T>(
        &mut self,
        started_at: Instant,
        error: NanocodeError,
    ) -> Result<T> {
        let duration_ns = elapsed_ns(started_at);
        self.stats.warmup_duration_ns += duration_ns;
        let message = error.to_string();
        self.events.emit(
            AgentEventKind::ModelWarmupFailed,
            WarmupFailed {
                duration_ns,
                error: &message,
            },
        )?;
        Err(error)
    }

    pub(super) async fn perform_compaction(
        &mut self,
        after_model_call_index: u32,
        mut history: RequestHistory,
        active_context_tokens: u64,
        auto_compact_token_limit: Option<u64>,
        factory: &ResponsesAttemptFactory,
        effort: CompactionEffort,
    ) -> Result<AcceptedCompact> {
        let step_id = format!("compaction-{after_model_call_index}");
        let model = self.model;
        let service_tier = self.service_tier;

        if let Some(hook) = &self.before_compaction {
            use crate::execution::{BeforeCompactionRequest, CompactionReceipt};
            let preservation_step = format!("before-{step_id}");
            let operation = self.execution_steps.as_ref().map_or_else(
                || factory.profile().turn_id(),
                |steps| steps.operation_id().to_owned(),
            );
            let boundary_id = format!(
                "{}:{operation}:{preservation_step}",
                self.events.request_id()
            );
            let request = BeforeCompactionRequest::from_history(
                boundary_id,
                self.events.request_id().to_owned(),
                self.provider_session_id.to_string(),
                history.full(),
            );
            let recovered = if let Some(steps) = &self.execution_steps {
                match steps
                    .begin::<_, CompactionReceipt>(
                        &preservation_step,
                        "before_compaction",
                        &request,
                    )
                    .await?
                {
                    crate::agent::ExecutionStep::Replay(receipt) => {
                        receipt.validate()?;
                        true
                    }
                    crate::agent::ExecutionStep::Interrupted => {
                        return Err(NanocodeError::InvalidExecutionPolicy(
                            "non-tool step was admitted with an interrupted tool outcome".into(),
                        ));
                    }
                    crate::agent::ExecutionStep::Execute => false,
                }
            } else {
                false
            };
            if !recovered {
                let receipt = hook.preserve(request).await?;
                receipt.validate()?;
                if let Some(steps) = &self.execution_steps {
                    steps.complete(&preservation_step, &receipt).await?;
                }
            }
        }
        history.fit_context_window(
            factory.profile().prefix(),
            self.config.context_window_tokens,
        );
        if effort.update {
            history.push(ResponseItem::configuration_update(
                model.wire_thinking(effort.effort),
            ));
        }
        let history = sent_history(&self.images, &history, model, &self.config).await?;
        let started_at = Instant::now();
        self.stats.compactions += 1;
        self.events.emit(
            AgentEventKind::ModelCompactionStarted,
            CompactionStarted {
                after_model_call_index,
                active_context_tokens,
                auto_compact_token_limit,
                previous_response_id: history.previous_response_id(),
            },
        )?;
        let request = SummaryRequest {
            factory,
            images: &self.images,
            call_index: after_model_call_index,
            model,
            effort: effort.request,
            service_tier,
        };
        let span = compaction_span(
            after_model_call_index,
            request
                .attempt(&history, !compaction::remote_compaction(model.as_str()))
                .input_item_count(),
            effort.effort,
        );
        let trace = trace_content_enabled().then(|| span.clone());
        let mut lifecycle = CompactionLifecycle {
            events: &self.events,
            stats: &mut self.stats,
            span: span.clone(),
            after_model_call_index,
            started_at,
            finished: false,
        };
        let result = async {
            let execution_steps = self.execution_steps.clone();
            let recovered = if let Some(steps) = &execution_steps {
                match steps
                    .begin::<_, RecordedCompactionOutcome>(&step_id, "compaction", &())
                    .await?
                {
                    crate::agent::ExecutionStep::Interrupted => {
                        return Err(NanocodeError::InvalidExecutionPolicy(
                            "non-tool step was admitted with an interrupted tool outcome".into(),
                        ));
                    }
                    crate::agent::ExecutionStep::Execute => None,
                    crate::agent::ExecutionStep::Replay(output) => Some(output),
                }
            } else {
                None
            };
            let replayed = recovered.is_some();
            let recorded_result = if let Some(output) = recovered {
                output
            } else {
                let success = match request.send(&mut self.client, history, &span, trace).await {
                    Ok(success) => success,
                    Err(error) => {
                        let Some(source) = error
                            .responses_error()
                            .filter(|source| source.retry_advice().is_none())
                        else {
                            return Err(error);
                        };
                        let requires_session_stop = source.is_misalignment_policy_violation();
                        let recovery = if error.requires_image_repair() {
                            crate::error::CompactionRecovery::ReplaceRejectedImages
                        } else {
                            crate::error::CompactionRecovery::None
                        };
                        let compaction_error = error.to_string();
                        if let Some(steps) = &execution_steps {
                            steps
                                .complete(
                                    &step_id,
                                    &RecordedCompactionOutcome::Failure {
                                        compaction_error: compaction_error.clone(),
                                        requires_session_stop,
                                        recovery,
                                    },
                                )
                                .await?;
                        }
                        return Err(NanocodeError::CompactionFailed {
                            detail: compaction_error,
                            requires_session_stop,
                            recovery,
                        });
                    }
                };
                let attempt = success.attempt();
                let connection_generation = success.connection_generation();
                let server_reasoning_included = success.server_reasoning_included();
                let ResponsesOutput::Compaction(response) = success.into_output() else {
                    let error = NanocodeError::InvalidAttemptState {
                        detail: "compaction returned a non-compaction response",
                    };
                    return Err(error);
                };
                let output = RecordedCompactionResult {
                    response_id: response.id,
                    status: response.status,
                    item: response.item,
                    summary: response.summary,
                    usage: response.usage,
                    attempt,
                    connection_generation,
                    server_reasoning_included,
                    duration_ns: elapsed_ns(started_at),
                    time_to_first_event_ns: response.time_to_first_event_ns,
                    time_to_first_output_ns: response.time_to_first_output_ns,
                    service_tier: response.service_tier,
                };
                RecordedCompactionOutcome::Success(output)
            };
            let recorded_result = match recorded_result {
                RecordedCompactionOutcome::Success(output) => output,
                RecordedCompactionOutcome::Failure {
                    compaction_error,
                    requires_session_stop,
                    recovery,
                } => {
                    return Err(NanocodeError::CompactionFailed {
                        detail: compaction_error,
                        requires_session_stop,
                        recovery,
                    });
                }
            };
            self.interrupt.set(Interrupt::Settling);
            let served = self.service_tier.served(recorded_result.service_tier);
            let mut billed = RunStats::default();
            if let Some(usage) = &recorded_result.usage {
                record_usage(&span, usage, model, served);
                lifecycle.stats.usage.add(usage, model, served);
                billed.usage.add(usage, model, served);
            }
            lifecycle.finished = true;
            lifecycle.stats.model_duration_ns += recorded_result.duration_ns;
            lifecycle.stats.compaction_duration_ns += recorded_result.duration_ns;
            span.record("model.response.id", recorded_result.response_id.as_str());
            if let Some(content) = serialize_trace_content(&recorded_result.item) {
                record_span_content(&span, "model.output_item", &content);
            }
            let content =
                compaction_content(&recorded_result.item, recorded_result.summary.as_ref());
            let persisted = async {
                validate_provider_response_id(&recorded_result.response_id)?;
                if !replayed && let Some(steps) = &execution_steps {
                    steps.complete(&step_id, &recorded_result).await?;
                }
                Ok(())
            }
            .await;
            let accepted = AcceptedCompact {
                index: after_model_call_index,
                response: recorded_result,
                content,
                usage: billed.turn_usage(),
            };
            if let Err(error) = persisted {
                return Err(accepted.reject(&self.events, error));
            }
            Ok(accepted)
        }
        .await;
        if let Err(error) = &result
            && !lifecycle.finished
        {
            lifecycle.fail(&error.to_string())?;
        }
        result
    }
}

use crate::ErrorExt as _;
