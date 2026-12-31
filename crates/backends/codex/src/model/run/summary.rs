use super::*;
use crate::agent::compactions::{Compactions, IdleInstall, SummarySource};
use crate::client::{
    __private::HistoryBoundary, ResponsesServiceResponse, tower::ResponsesAttempt,
};
use nanocode_agent_core::compaction::{
    Captured, CompactionCut, CompactionInstalled, CompactionRun, Compactor, Install, Preparation,
    SummaryUsage,
};

pub(super) struct SummaryRequest<'a> {
    pub(super) instructions: Option<&'a str>,
    pub(super) factory: &'a ResponsesAttemptFactory,
    pub(super) images: &'a ImageHistory,
    pub(super) call_index: u32,
    pub(super) model: Model,
    pub(super) effort: Thinking,
    pub(super) service_tier: ServiceTier,
}

impl SummaryRequest<'_> {
    fn local(&self) -> bool {
        self.instructions.is_some() || !compaction::remote_compaction(self.model.as_str())
    }

    pub(super) fn attempt(&self, history: &RequestHistory, local: bool) -> ResponsesAttempt {
        self.factory.compaction(
            self.call_index,
            history,
            if local {
                self.instructions
                    .map_or_else(compaction::local_trigger, |text| {
                        ResponseItem::message(
                            MessageRole::User,
                            [
                                ContentItem::input_text(compaction::SUMMARIZATION_PROMPT),
                                ContentItem::input_text(format!("## Compact Instructions\n{text}")),
                            ],
                        )
                    })
            } else {
                compaction::trigger()
            },
            self.model,
            self.effort,
            self.service_tier,
        )
    }

    pub(super) async fn send(
        &self,
        client: &mut ResponsesClientBox,
        mut history: RequestHistory,
        span: &nanocode_trace::Span,
        trace: Option<nanocode_trace::Span>,
    ) -> Result<ResponsesServiceResponse> {
        let mut local = self.local();
        loop {
            let sent = inline_images(self.images, history.clone(), self.model).await?;
            let request = self.attempt(&sent, local).with_input_trace(trace.clone());
            let error = match client.execute(request).instrument(span.clone()).await {
                Ok(success) => return Ok(success),
                Err(error) => NanocodeError::from(error),
            };
            let Some(source) = error.responses_error() else {
                return Err(error);
            };
            if source.is_context_window_exceeded() && history.remove_first_item() {
                continue;
            }
            if error.requires_image_repair()
                && !crate::sim::mutated(crate::sim::Mutation::SummaryKeepsRejectedImage)
                && let Some(omitted) = omit_images(&history)
            {
                history = omitted;
                continue;
            }
            if source.retry_advice().is_none()
                && !local
                && !source.is_misalignment_policy_violation()
                && !error.requires_image_repair()
                && matches!(
                    source,
                    ResponsesError::HttpRejected {
                        status: 400 | 404 | 405 | 422 | 501,
                        ..
                    } | ResponsesError::GatewayUnsupported { .. }
                )
            {
                nanocode_trace::warn!(
                    target: "nanocode",
                    after_model_call_index = self.call_index,
                    error = %source,
                    "remote compaction endpoint rejected request; falling back to local compaction"
                );
                local = true;
                continue;
            }
            return Err(error);
        }
    }
}

pub(super) fn compaction_content(
    item: &ResponseItem,
    summary: Option<&String>,
) -> CompactionContent {
    match item {
        ResponseItem::Compaction {
            encrypted_content, ..
        }
        | ResponseItem::ContextCompaction {
            encrypted_content: Some(encrypted_content),
            ..
        } => CompactionContent::EncryptedCompaction(EncryptedCompaction {
            provider: "openai",
            byte_len: encrypted_content.len(),
        }),
        _ => CompactionContent::Summary(summary.cloned()),
    }
}

fn is_empty(content: &CompactionContent) -> bool {
    match content {
        CompactionContent::EncryptedCompaction(encrypted) => encrypted.byte_len == 0,
        CompactionContent::Summary(summary) => summary
            .as_ref()
            .is_none_or(|summary| summary.trim().is_empty()),
    }
}

pub(crate) struct Summary {
    pub(super) fact: super::facts::CompactionFact,
    pub(super) item: ResponseItem,
    pub(super) content: CompactionContent,
    pub(super) server_reasoning_included: bool,
}

pub(crate) struct CompactionSnapshot {
    checkpoint: ModelCheckpoint,
    pub(crate) config: Arc<ModelConfig>,
    model: Model,
    pub(crate) thinking: Thinking,
    pub(crate) service_tier: ServiceTier,
    effort: CompactionEffort,
    logical_turn: u64,
}

pub(crate) struct SummaryPlace<'a> {
    pub(crate) source: &'a SummarySource,
    pub(crate) images: &'a ImageHistory,
    pub(crate) before_compaction: Option<&'a dyn crate::execution::BeforeCompaction>,
    pub(crate) session_id: &'a str,
}

pub(crate) struct LiveHistory<'a> {
    pub(super) run: &'a mut ModelRun,
    pub(super) session: &'a mut ModelSessionState,
    pub(super) idle: Option<&'a IdleInstall<'a>>,
    pub(super) refused: Option<u32>,
}

impl LiveHistory<'_> {
    pub(crate) fn cut(&self, items: usize) -> Option<CompactionCut<HistoryBoundary>> {
        compaction_cut(&self.session.conversation.managed, items, self.run.model)
    }

    pub(crate) fn capture(&self) -> Option<Captured<Compactions>> {
        ModelRun::checkpoint_from_session(self.session, self.run.global_instructions.clone())
            .captured(
                Arc::clone(&self.run.config),
                self.run.model,
                self.run.thinking,
                self.run.service_tier,
                self.run.compaction_thinking,
                self.session.factory.profile().logical_turn(),
            )
    }

    pub(crate) async fn install(
        &mut self,
        install: Install<'_, Compactions>,
    ) -> Result<CompactionInstalled> {
        self.run.interrupt.set(Interrupt::Settling);
        let result = self
            .run
            .install_prepared(self.session, install, self.idle, self.refused)
            .await;
        if *self.run.interrupt.get() == Interrupt::Settling
            && !crate::sim::mutated(crate::sim::Mutation::InstallKeepsSettling)
        {
            self.run.interrupt.set(Interrupt::Enabled);
        }
        result
    }
}

impl ModelRun {
    pub(crate) async fn install_when_idle(
        &mut self,
        idle: &IdleInstall<'_>,
    ) -> Result<Option<ModelCheckpoint>> {
        let Some(mut session) = self.session.take() else {
            return Ok(None);
        };
        let compactions = Arc::clone(&self.compactions);
        let installed = Compactor::install_ready(
            &*compactions,
            &mut LiveHistory {
                run: self,
                session: &mut session,
                idle: Some(idle),
                refused: None,
            },
        )
        .await;
        let checkpoint = installed
            .as_ref()
            .is_ok_and(Option::is_some)
            .then(|| Self::checkpoint_from_session(&session, self.global_instructions.clone()));
        self.session = Some(session);
        installed.map(|_| checkpoint)
    }
}

fn compaction_cut(
    managed: &ManagedSessionState,
    items: usize,
    model: Model,
) -> Option<CompactionCut<HistoryBoundary>> {
    Some(CompactionCut {
        items,
        revision: managed.boundary(items)?,
        model: model.as_str().to_owned(),
        account: None,
    })
}

impl ModelCheckpoint {
    pub(crate) fn captured(
        self,
        config: Arc<ModelConfig>,
        model: Model,
        thinking: Thinking,
        service_tier: ServiceTier,
        compaction_thinking: Option<Thinking>,
        logical_turn: u64,
    ) -> Option<Captured<Compactions>> {
        let managed = &self.conversation.managed;
        if managed.history_is_empty() {
            return None;
        }
        let (sent, service_tier) = self
            .conversation
            .continuation_policy
            .filter(|_| !crate::sim::mutated(crate::sim::Mutation::SummaryUsesOpenedEffort))
            .map_or((thinking, service_tier), |policy| {
                (policy.thinking, policy.service_tier)
            });
        Some(Captured {
            cut: compaction_cut(managed, managed.history_len(), model)?,
            active_context_tokens: managed.active_context_tokens(),
            snapshot: CompactionSnapshot {
                effort: CompactionEffort::resolve(
                    &config,
                    model,
                    sent,
                    compaction_thinking,
                    &self.conversation.reasoning,
                ),
                checkpoint: self,
                config,
                model,
                thinking,
                service_tier,
                logical_turn,
            },
        })
    }
}

impl CompactionSnapshot {
    pub(crate) fn committed(&self, lineage: &str) -> Arc<crate::session::CommittedSession> {
        Arc::new(crate::session::CommittedSession::new(
            Arc::from(lineage),
            self.model,
            self.thinking,
            self.service_tier,
            self.config.reasoning_mode,
            self.checkpoint.clone(),
        ))
    }

    pub(super) const fn context(&self) -> Option<&crate::session::ContextSnapshot> {
        match &self.checkpoint.context_baseline {
            ContextBaseline::Known(snapshot) => Some(snapshot),
            ContextBaseline::Missing => None,
        }
    }

    pub(crate) async fn summarize(
        &self,
        place: SummaryPlace<'_>,
        mut client: ResponsesClientBox,
        run: &CompactionRun,
    ) -> Preparation<Summary> {
        let events = if crate::sim::mutated(crate::sim::Mutation::SummaryUngated) {
            EventSink::channel(run.id().to_string()).0
        } else {
            EventSink::from_publisher(run.events().clone())
        };
        let factory = ResponsesAttemptFactory::new(
            RequestProfile::new(
                self.checkpoint.provider_session_id.to_string(),
                self.checkpoint.prompt_cache_key.to_string(),
                Arc::clone(
                    self.checkpoint
                        .sent_prefix
                        .as_ref()
                        .unwrap_or(&self.checkpoint.request_prefix),
                ),
            )
            .with_thread_id(place.session_id),
            events,
            Arc::new(TransportStats::default()),
        )
        .for_logical_turn(self.logical_turn);
        let model = self.model;
        let history = match self.request_history(&place, &factory, run).await {
            Ok(history) => history,
            Err(error) => {
                return Preparation {
                    usage: SummaryUsage::Exact(TurnUsage::default()),
                    summary: Err(error),
                };
            }
        };
        let request = SummaryRequest {
            instructions: run.focus.as_deref(),
            factory: &factory,
            images: place.images,
            call_index: 1,
            model,
            effort: self.effort.request,
            service_tier: self.service_tier,
        };
        let span = compaction_span(
            1,
            request
                .attempt(&history, request.local())
                .input_item_count(),
            self.effort.effort,
        );
        let trace = trace_content_enabled().then(|| span.clone());
        let success = match request.send(&mut client, history, &span, trace).await {
            Ok(success) => success,
            Err(error) => {
                let unsent = run
                    .events()
                    .attempt_gate()
                    .and_then(|gate| gate.finished())
                    .is_some_and(|boundary| boundary.attempt == 1);
                return Preparation {
                    usage: if unsent {
                        SummaryUsage::Exact(TurnUsage::default())
                    } else {
                        SummaryUsage::AtLeast(TurnUsage::default())
                    },
                    summary: Err(error),
                };
            }
        };
        let server_reasoning_included = success.server_reasoning_included();
        let ResponsesOutput::Compaction(response) = success.into_output() else {
            return Preparation {
                usage: SummaryUsage::AtLeast(TurnUsage::default()),
                summary: Err(NanocodeError::InvalidAttemptState {
                    detail: "compaction returned a non-compaction response",
                }),
            };
        };
        let mut billed = RunStats::default();
        let usage = match &response.usage {
            Some(usage) => {
                let served = self.service_tier.served(response.service_tier);
                record_usage(&span, usage, model, served);
                billed.usage.add(usage, model, served);
                SummaryUsage::Exact(billed.turn_usage())
            }
            None => SummaryUsage::AtLeast(billed.turn_usage()),
        };
        span.record("model.response.id", response.id.as_str());
        if let Some(content) = serialize_trace_content(&response.item) {
            record_span_content(&span, "model.output_item", &content);
        }
        let content = compaction_content(&response.item, response.summary.as_ref());
        let summary = if is_empty(&content)
            && !crate::sim::mutated(crate::sim::Mutation::EmptySummaryInstalled)
        {
            Err(NanocodeError::MalformedResponse {
                detail: "the compaction returned an empty summary",
            })
        } else {
            validate_provider_response_id(&response.id).map(|_| Summary {
                fact: super::facts::CompactionFact {
                    model,
                    status: response.status,
                    usage: response.usage,
                },
                item: response.item,
                content,
                server_reasoning_included,
            })
        };
        Preparation { usage, summary }
    }

    async fn request_history(
        &self,
        place: &SummaryPlace<'_>,
        factory: &ResponsesAttemptFactory,
        run: &CompactionRun,
    ) -> Result<RequestHistory> {
        let mut history = self.checkpoint.conversation.managed.compaction_request();
        history.clear_continuation();
        if let Some(hook) = place.before_compaction {
            let request = crate::execution::BeforeCompactionRequest::from_history(
                format!("{}:{}:before-compaction", place.session_id, run.id()),
                place.session_id.to_owned(),
                self.checkpoint.provider_session_id.to_string(),
                history.full(),
            );
            let preserve = async move { hook.preserve(request).await };
            let receipt = if crate::sim::mutated(crate::sim::Mutation::PreCompactionSnapshotStale) {
                preserve.await?
            } else {
                nanocode_sys::Scoped::new(preserve, place.source.clone()).await?
            };
            receipt.validate()?;
        }
        history.fit_context_window(
            factory.profile().prefix(),
            self.config.context_window_tokens,
        );
        if self.effort.update {
            history.push(ResponseItem::configuration_update(
                self.model.wire_thinking(self.effort.effort),
            ));
        }
        sent_history(place.images, &history, self.model, &self.config).await
    }
}

use crate::ErrorExt as _;
