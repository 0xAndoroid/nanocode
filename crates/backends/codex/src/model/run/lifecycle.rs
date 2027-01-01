use super::*;
use crate::agent::compactions::{Compactions, IdleInstall};
use crate::execution::{AfterCompaction, AfterCompactionRequest};
use nanocode_agent_core::compaction::{
    CompactionInstalled, CompactionTail, CompactionTrigger, ContextLoad, Install,
    InstalledCompaction, Round,
};
use nanocode_durability_core::TailTurn;

struct PostCompaction<'a> {
    hook: &'a dyn AfterCompaction,
    steps: Option<&'a ExecutionSteps>,
    step_id: String,
    request: AfterCompactionRequest,
}

impl PostCompaction<'_> {
    async fn context(self) -> Result<Option<ResponseItem>> {
        if let Some(steps) = self.steps {
            match steps
                .begin::<_, Option<String>>(&self.step_id, "after_compaction", &self.request)
                .await?
            {
                crate::agent::ExecutionStep::Replay(context) => {
                    return Ok(post_compaction_item(context));
                }
                crate::agent::ExecutionStep::Interrupted => {
                    return Err(NanocodeError::InvalidExecutionPolicy(
                        "non-tool step was admitted with an interrupted tool outcome".into(),
                    ));
                }
                crate::agent::ExecutionStep::Execute => {}
            }
        }
        let context = self.hook.additional_context(self.request).await?;
        if let Some(steps) = self.steps {
            steps.complete(&self.step_id, &context).await?;
        }
        Ok(post_compaction_item(context))
    }
}

fn post_compaction_item(context: Option<String>) -> Option<ResponseItem> {
    if crate::sim::mutated(crate::sim::Mutation::PostCompactionContextDropped) {
        return None;
    }
    context
        .as_deref()
        .filter(|text| !text.is_empty())
        .map(context_notice)
}

pub(super) async fn cut_history(
    images: &ImageHistory,
    managed: &ManagedSessionState,
    model: Model,
    config: &ModelConfig,
) -> Result<ResponseHistory> {
    if request_images(model) == nanocode_image::ImageWindow::CODEX {
        return Ok(managed.shared_history());
    }
    let sent = sent_history(images, &managed.generation_request(), model, config).await?;
    Ok(sent.full().clone())
}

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
        session: &mut ModelSessionState,
        round: &mut Round,
    ) -> Result<()> {
        if let Some(policy) = self.config.working_state {
            session.conversation.managed.apply_working_state(policy);
        }
        let load = ContextLoad {
            input: session.conversation.active_context_tokens(),
            window: self.config.context_window_tokens,
            trigger: self.auto_compact_token_limit(),
        };
        let forced = session.conversation.force_compaction && load.trigger.is_some();
        if !forced
            && self.turn_compaction == TurnCompaction::AwaitingRelief
            && load.trigger.is_some_and(|limit| load.input >= limit)
            && load.input <= load.window
            && !crate::sim::mutated(crate::sim::Mutation::CompactionUnbounded)
        {
            return Err(crate::error::CompactionStalled.into_error());
        }
        let compactions = Arc::clone(&self.compactions);
        let stopped = self.stopped();
        let mut live = LiveHistory {
            run: self,
            session,
            idle: None,
            refused: None,
        };
        match forced {
            true => drop(round.overflow(&compactions, &mut live, stopped).await?),
            false => drop(
                round
                    .at_boundary(&compactions, &mut live, load, stopped)
                    .await?,
            ),
        }
        self.check_interrupt()
    }

    pub(super) async fn compact_refused(
        &mut self,
        index: u32,
        session: &mut ModelSessionState,
        round: &mut Round,
    ) -> Result<bool> {
        let compactions = Arc::clone(&self.compactions);
        let stopped = self.stopped();
        let mut live = LiveHistory {
            run: self,
            session,
            idle: None,
            refused: Some(index),
        };
        let installed = round.overflow(&compactions, &mut live, stopped).await?;
        self.check_interrupt()?;
        Ok(installed)
    }

    fn stopped(&self) -> impl Future<Output = ()> + Send + use<> {
        let interrupt = Arc::clone(&self.interrupt);
        std::future::poll_fn(move |_| match *interrupt.get() {
            Interrupt::Latched => std::task::Poll::Ready(()),
            Interrupt::Enabled | Interrupt::Settling => std::task::Poll::Pending,
        })
    }

    pub(super) fn check_interrupt(&self) -> Result<()> {
        if *self.interrupt.get() == Interrupt::Latched {
            return Err(NanocodeError::TurnCancelled);
        }
        Ok(())
    }

    async fn repinned(
        &mut self,
        session: &ModelSessionState,
    ) -> Result<(ModelSessionState, Option<StagedToolDescription>)> {
        let tools = &session.tools;
        let profile = session.factory.profile();
        let settings = &self.context_source.session_context().settings;
        let candidate = tools
            .compaction_model_specs(self.events.request_id(), self.tools.transient)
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
                &self.live_config().base_system_prompt(),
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

    async fn persist_cut(
        &mut self,
        next: &mut ModelSessionState,
        rejected: Option<String>,
        installed: InstalledCompaction,
        meta: super::facts::CompactionFact,
        tail_turns: Vec<TailTurn>,
        idle: Option<&IdleInstall<'_>>,
    ) -> Result<()> {
        let authoritative = self.facts_authoritative();
        if !authoritative {
            match idle {
                Some(idle) => {
                    idle.commit(Self::checkpoint_from_session(
                        next,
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
            .cut_facts(next, installed, meta, tail_turns, idle.is_some())
            .await;
        match cut {
            Err(error) if !authoritative => {
                nanocode_trace::warn!(%error, "Codex derivative fact write failed");
                Ok(())
            }
            cut => cut,
        }
    }

    pub(super) async fn install_prepared(
        &mut self,
        session: &mut ModelSessionState,
        install: Install<'_, Compactions>,
        idle: Option<&IdleInstall<'_>>,
        refused: Option<u32>,
    ) -> Result<CompactionInstalled> {
        let Install {
            installed,
            trigger,
            cut,
            snapshot,
            summary,
            turns,
            ..
        } = install;
        if let Some(idle) = idle {
            self.execution_steps = idle.execution.steps(installed.id.as_str());
            session.factory = session.factory.for_logical_turn(idle.logical_turn);
        }
        let open = match (idle, &self.execution_steps) {
            (None, Some(steps)) => Some(steps.operation_id().to_owned()),
            _ => None,
        };
        let (mut next, staged) = self.repinned(session).await?;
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
        if let Some(hook) = self.after_compaction.as_deref() {
            let session_id = self.events.request_id().to_owned();
            let post = PostCompaction {
                hook,
                steps: self.execution_steps.as_ref().filter(|_| idle.is_none()),
                step_id: format!("after-compaction-{}", installed.id),
                request: AfterCompactionRequest {
                    boundary_id: format!("{session_id}:{}:after-compaction", installed.id),
                    session_id,
                    root_session_id: self.provider_session_id.to_string(),
                },
            };
            if let Some(item) = post.context().await? {
                next.conversation.append([item]);
                next.conversation.commit_tail();
            }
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
        let rejected = refused.map(model_step_id);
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
        self.turn_compaction = match trigger {
            CompactionTrigger::Threshold if idle.is_none() => TurnCompaction::AwaitingRelief,
            _ => TurnCompaction::Ready,
        };
        if !crate::sim::mutated(crate::sim::Mutation::InstallKeepsForce) {
            next.conversation.force_compaction = false;
        }
        self.persist_cut(
            &mut next,
            rejected,
            installed,
            summary.fact,
            tail_turns,
            idle,
        )
        .await?;
        *session = next;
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
        installed: InstalledCompaction,
        meta: super::facts::CompactionFact,
        tail_turns: Vec<TailTurn>,
        idle: bool,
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
            &cut_history(
                &self.images,
                &session.conversation.managed,
                self.model,
                &self.config,
            )
            .await?,
            crate::durability::CutTemplate {
                snapshot: Self::checkpoint_from_session(session, self.global_instructions.clone()),
                render,
                request: serde_json::Map::from_iter([
                    ("model".into(), Value::from(self.model.as_str())),
                    (
                        "service_tier".into(),
                        Value::from(self.service_tier.as_str()),
                    ),
                ]),
                tool_output_tokens: self.fact_tool_tokens(),
                installed: Some(installed),
                tail_turns,
                idle,
            },
            meta,
        )
        .await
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
}

use crate::ErrorExt as _;
