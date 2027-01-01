use crate::__private::model_contract as model_tool_contract;
use crate::__private::try_model_contract as try_model_tool_contract;
mod audio;
mod continuation;
pub(crate) mod facts;
mod images;
mod lifecycle;
mod pdf;
pub(crate) mod responses;
mod side;
mod state;
mod summary;
mod title;
mod tool_calls;
mod turn;

use audio::*;
use continuation::ExecutionPhase;
use images::*;
use lifecycle::*;
pub(crate) use lifecycle::{context_budget, set_compaction_trigger};
use pdf::*;
use responses::*;
pub(crate) use state::ContinuationPolicy;
use state::*;
pub(crate) use summary::{CompactionSnapshot, LiveHistory, Summary, SummaryPlace};
pub(crate) use title::generate_title;
use tool_calls::*;

use std::{any::Any, collections::VecDeque, panic::AssertUnwindSafe, sync::Arc};

use crate::client::{
    __private::{
        EventSink, InstalledTail, ManagedSessionState, ModelConfig, RequestHistory,
        ResponsesAttemptFactory, TransportFallback, assign_missing_response_item_id, compaction,
        shared_request_prefix,
    },
    Model, Prompt, Thinking,
    events::AgentEventKind,
    pricing::{ServiceTier, estimate_response},
    responses::{
        ContentItem, FunctionOutputBody, MessageRole, RenderTemplate, RequestProfile,
        ResponseHistory, ResponseItem, ToolDefinition, Usage,
    },
    tower::{
        CodeCall, CodeCallKind, GenerationOutput as TurnResult, ResponsesOutput,
        STREAM_MAX_RETRIES, ServiceTierLabels,
    },
    transport::{ResponsesError, ResponsesTransport, TransportStats, TransportStatsSnapshot},
};
use nanocode_agent_core::compaction::PreparedCompaction as _;
use nanocode_platform::{Duration, Instant, UNIX_EPOCH};
use nanocode_sync::watch;
use nanocode_sync::{FutureExt, StreamExt, stream::FuturesOrdered};
use nanocode_trace::{Instrument, info, info_span};
use serde::{Deserialize, Serialize};
use serde_json::{Value, value::RawValue};

use super::{
    ContextNotice, ModelCallCompleted, ModelCallFailed, ModelCallStarted, ModelCallTiming,
    RunError, RunStarted, RunStats, RunSteered, ToolCallArguments, ToolCallEvent,
    ToolNotificationEvent, ToolResultEvent, WarmupCompleted, WarmupFailed, WarmupStarted,
    context::{ContextBaseline, ContextState},
    display_endpoint, elapsed_ns,
    input::{
        BudgetPhase, context_notice, custom_tool_notification, custom_tool_output,
        developer_context, empty_response, function_tool_output, host_context,
        persistent_budget_update, persistent_mode_instructions, persistent_mode_update,
        prompt_messages, task_input, tool_search_output, turn_aborted,
    },
    terminal_payload,
};
use crate::{
    NanocodeError, Result,
    agent::{ContextSource, ExecutionSteps, ResponsesClientBox, execution::QueuedSteer},
    prompt_cache::ModelPromptCache,
    usage::TurnUsage,
};
use nanocode_agent_core::backend::{
    CompactionContent, ContextBudget, EncryptedCompaction, StagedToolDescription,
};
use nanocode_code_mode::contract::{HistorySource, SharedHistory};
use nanocode_tool_host::{
    ToolContext,
    code_mode::{CodeModeExecution, CodeModeObserver, CodeModeUpdate},
    contract::{DEFAULT_TOOL_OUTPUT_TOKENS, ToolInput, ToolOutput, ToolOutputBody},
    image::{ImageHistory, prepare_output_images},
    runtime::{OwnedToolContext, ToolRuntime, ToolRuntimeControl},
};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Interrupt {
    #[default]
    Enabled,
    Settling,
    Latched,
}

#[derive(Clone, Copy, Default, Deserialize, Eq, PartialEq, Serialize)]
enum TurnCompaction {
    #[default]
    Ready,
    AwaitingRelief,
}

impl TurnCompaction {
    fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

pub(crate) struct ModelRun {
    pub(crate) compactions: Arc<crate::agent::compactions::Compactions>,
    interrupt: Arc<nanocode_sync::Atom<Interrupt>>,
    events: EventSink,
    provider_session_id: Arc<str>,
    config: Arc<ModelConfig>,
    model: Model,
    thinking: Thinking,
    service_tier: ServiceTier,
    client: ResponsesClientBox,
    transport_stats: Arc<TransportStats>,
    transport_fallback: TransportFallback,
    started_at: Instant,
    operation_started_at: Option<Duration>,
    elapsed_before_attempt: Duration,
    stats: RunStats,
    transport_baseline: TransportStatsSnapshot,
    session: Option<ModelSessionState>,
    prepared: Option<PreparedSession>,
    active_tools: Option<ToolRuntimeControl>,
    active_tool_calls: Vec<ActiveToolCall>,
    terminated_cell_output: Vec<(String, String)>,
    active_tool_batch_started_at: Option<Instant>,
    tool_call_indices: std::collections::BTreeMap<Box<str>, u32>,
    tools: SessionTools,
    prompt_cache: ModelPromptCache,
    context_source: ContextSource,
    host_context: Option<Arc<str>>,

    instruction_revision: Option<u64>,
    words_before_tools: Option<String>,
    global_instructions: Option<Arc<str>>,
    turn_compaction: TurnCompaction,
    pending_developer_messages: Vec<ResponseItem>,
    execution_steps: Option<ExecutionSteps>,
    after_compaction: Option<Arc<dyn crate::execution::AfterCompaction>>,
    before_tool_call: Option<Arc<dyn crate::execution::BeforeToolCall>>,
    deadline: Option<nanocode_tool_host::deadline::Reminders>,
    persistence_nudge: nanocode_tool_host::deadline::PersistenceNudge,
    finish_check: bool,
    root: bool,
    images: ImageHistory,
    compaction_thinking: Option<Thinking>,
    defaults: Option<crate::durability::Settings>,
}

pub(crate) struct TurnSteering {
    pub(crate) preempt: watch::Receiver<u64>,
    pub(crate) receiver: crate::agent::execution::SteerQueue,
    pub(crate) retained: Vec<QueuedSteer>,
    pub(crate) model_call_index: Arc<std::sync::atomic::AtomicU32>,
    pub(crate) ending: TurnEnding,
}

pub(crate) struct TurnEnding {
    pub(crate) requested: Arc<nanocode_sync::Atom<Option<u64>>>,
    pub(crate) key: u64,
}

impl TurnEnding {
    fn requested(&self) -> bool {
        self.requested.read(|key| *key == Some(self.key))
    }
}

pub(crate) enum ModelTurnEnd {
    Completed(CompletedModelTurn),
    Cancelled(Vec<facts::StoppedCall>),
    Failed {
        error: NanocodeError,
        stopped: Vec<facts::StoppedCall>,
    },
}

pub(crate) enum ModelTurnOutcome {
    Completed(CompletedModelTurn),
    Cancelled(ModelCheckpoint),
    Failed {
        error: NanocodeError,
        checkpoint: ModelCheckpoint,
    },
}

pub(crate) struct CompletedModelTurn {
    pub(crate) final_message: String,
    pub(crate) usage: TurnUsage,
    pub(crate) checkpoint: ModelCheckpoint,
}

#[derive(Clone)]
pub(crate) struct ModelCheckpoint {
    pub(crate) host_binding: Option<StagedToolDescription>,
    workspace: String,
    provider_session_id: Arc<str>,
    conversation: ConversationState,
    request_prefix: Arc<[ResponseItem]>,
    sent_prefix: Option<Arc<[ResponseItem]>>,
    prefix_settings: Option<Arc<str>>,
    prompt_cache_key: Arc<str>,
    global_instructions: Option<Arc<str>>,
    context_baseline: ContextBaseline,
}

pub(crate) struct PreparedCheckpoint {
    pub(crate) checkpoint: ModelCheckpoint,
    pub(crate) runtime: ToolRuntime,
    pub(crate) context_source: ContextSource,
    selected_agents_md: Option<Arc<str>>,
}

pub(crate) struct HistoryCheckpoint {
    pub(crate) workspace: String,
    pub(crate) provider_session_id: Arc<str>,
    pub(crate) canonical_context: ResponseItem,
    pub(crate) history: Vec<ResponseItem>,
    pub(crate) client_authored: std::collections::BTreeSet<String>,
    pub(crate) prompt_cache_key: Arc<str>,
    pub(crate) context_baseline: Option<ContextBaseline>,
    pub(crate) reasoning: crate::reasoning::ReasoningState,
    pub(crate) context_step: u8,
    pub(crate) force_compaction: bool,
}

impl ModelCheckpoint {
    pub(crate) fn adopt_provider_session(&mut self, provider_session_id: Arc<str>) {
        self.provider_session_id = provider_session_id;
    }

    pub(crate) const fn continue_revision(&mut self, revision: u64) {
        self.conversation.managed.continue_revision(revision);
    }

    pub(crate) fn workspace(&self) -> &str {
        &self.workspace
    }
    pub(crate) fn history(&self) -> crate::client::responses::ResponseHistory {
        self.conversation.shared_history()
    }

    pub(crate) const fn shared_request_prefix(&self) -> &Arc<[ResponseItem]> {
        &self.request_prefix
    }

    pub(crate) fn prefix_settings(&self) -> Option<&str> {
        self.prefix_settings.as_deref()
    }

    pub(crate) fn restore_prefix_settings(&mut self, settings: Option<Arc<str>>) {
        self.prefix_settings = settings;
    }

    pub(crate) fn prompt_cache_key(&self) -> &str {
        &self.prompt_cache_key
    }

    pub(crate) fn canonical_context(&self) -> &ResponseItem {
        &self.conversation.canonical_context
    }

    pub(crate) const fn client_authored(&self) -> &std::collections::BTreeSet<String> {
        self.conversation.managed.client_authored()
    }

    pub(crate) const fn context_step(&self) -> u8 {
        self.conversation.context_step
    }

    pub(crate) const fn reasoning(&self) -> &crate::reasoning::ReasoningState {
        &self.conversation.reasoning
    }

    pub(crate) fn restore_reasoning(&mut self, reasoning: crate::reasoning::ReasoningState) {
        self.conversation.reasoning = reasoning;
    }

    pub(crate) fn active_context_tokens(&self) -> u64 {
        self.conversation.active_context_tokens()
    }

    pub(crate) fn context_usage(&self) -> crate::session::ContextUsage {
        let (usage, server_reasoning_included) = self.conversation.managed.context_usage();
        crate::session::ContextUsage {
            usage: usage.cloned(),
            server_reasoning_included,
            is_estimate: self.conversation.managed.context_usage_is_estimate(),
        }
    }

    pub(crate) fn restore_context_usage(&mut self, usage: &crate::session::ContextUsage) {
        self.conversation.managed.restore_context_usage(
            usage.usage.as_ref(),
            usage.server_reasoning_included,
            usage.is_estimate,
        );
    }

    pub(crate) const fn force_compaction(&self) -> bool {
        self.conversation.force_compaction
    }

    pub(crate) const fn restore_force_compaction(&mut self, force_compaction: bool) {
        self.conversation.force_compaction = force_compaction;
    }

    pub(crate) fn snapshot_history(&self) -> Vec<ResponseItem> {
        self.conversation.flattened_history()
    }

    pub(crate) const fn context_baseline(&self) -> &ContextBaseline {
        &self.context_baseline
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "checkpoint restoration keeps each retained boundary explicit"
    )]
    pub(crate) fn resume(
        workspace: String,
        provider_session_id: Arc<str>,
        request_prefix: Arc<[ResponseItem]>,
        prompt_cache_key: Arc<str>,
        canonical_context: ResponseItem,
        history: Vec<ResponseItem>,
        loaded: Option<ResponseHistory>,
        client_authored: std::collections::BTreeSet<String>,
        global_instructions: Option<Arc<str>>,
        context_baseline: Option<ContextBaseline>,
        continuation: Option<(&str, usize)>,
        continuation_policy: Option<ContinuationPolicy>,
        context_step: u8,
    ) -> Result<Self> {
        let context_baseline =
            context_baseline.unwrap_or_else(|| ContextBaseline::reconstruct(&history));
        let mut conversation = ConversationState::resume(
            canonical_context,
            history,
            loaded,
            continuation,
            continuation_policy,
            context_step,
        )?;
        conversation
            .managed
            .restore_client_authored(client_authored);
        Ok(Self {
            workspace,
            provider_session_id,
            conversation,
            request_prefix,
            sent_prefix: None,
            host_binding: None,
            prefix_settings: None,
            prompt_cache_key,
            global_instructions,
            context_baseline,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "checkpoint restoration keeps each retained boundary explicit"
    )]
    pub(crate) fn resume_history(
        workspace: String,
        provider_session_id: Arc<str>,
        mut request_prefix: Arc<[ResponseItem]>,
        prompt_cache_key: Arc<str>,
        canonical_context: ResponseItem,
        loaded: ResponseHistory,
        client_authored: std::collections::BTreeSet<String>,
        global_instructions: Option<Arc<str>>,
        context_baseline: Option<ContextBaseline>,
        continuation: Option<(&str, usize)>,
        continuation_policy: Option<ContinuationPolicy>,
        context_step: u8,
    ) -> Result<Self> {
        let context_baseline =
            context_baseline.unwrap_or_else(|| ContextBaseline::reconstruct_iter(&loaded));
        let mut conversation = ConversationState::resume_history(
            canonical_context,
            loaded,
            continuation,
            continuation_policy,
            context_step,
        )?;
        conversation.restore_tool_prefix(Arc::make_mut(&mut request_prefix));
        conversation
            .managed
            .restore_client_authored(client_authored);
        Ok(Self {
            workspace,
            provider_session_id,
            conversation,
            request_prefix,
            sent_prefix: None,
            host_binding: None,
            prefix_settings: None,
            prompt_cache_key,
            global_instructions,
            context_baseline,
        })
    }
}

impl ModelRun {
    #[allow(
        clippy::too_many_arguments,
        reason = "the private run owns each injected lifecycle component directly"
    )]
    pub(crate) fn new(
        events: EventSink,
        provider_session_id: Arc<str>,
        config: Arc<ModelConfig>,
        client: ResponsesClientBox,
        transport_stats: Arc<TransportStats>,
        tools: SessionTools,
        prompt_cache: ModelPromptCache,
        context_source: ContextSource,
        host_context: Option<Arc<str>>,
        compactions: Arc<crate::agent::compactions::Compactions>,
    ) -> Self {
        let model = config.model;
        let thinking = config.thinking;
        let service_tier = config.service_tier;
        let global_instructions = context_source.global_instructions();
        Self {
            events,
            provider_session_id,
            config,
            model,
            thinking,
            service_tier,
            client,
            transport_stats,
            transport_fallback: TransportFallback::default(),
            started_at: Instant::now(),
            operation_started_at: None,
            elapsed_before_attempt: Duration::ZERO,
            stats: RunStats::default(),
            transport_baseline: TransportStatsSnapshot::default(),
            session: None,
            prepared: None,
            active_tools: None,
            active_tool_calls: Vec::new(),
            terminated_cell_output: Vec::new(),
            active_tool_batch_started_at: None,
            tool_call_indices: std::collections::BTreeMap::new(),
            tools,
            prompt_cache,
            context_source,
            host_context,
            instruction_revision: None,
            words_before_tools: None,
            global_instructions,
            turn_compaction: TurnCompaction::default(),
            pending_developer_messages: Vec::new(),
            execution_steps: None,
            after_compaction: None,
            before_tool_call: None,
            deadline: None,
            persistence_nudge: nanocode_tool_host::deadline::PersistenceNudge::default(),
            finish_check: false,
            root: false,
            compactions,
            interrupt: Arc::default(),
            images: ImageHistory::default(),
            compaction_thinking: None,
            defaults: None,
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the private run owns each injected lifecycle component directly"
    )]
    pub(crate) fn from_checkpoint(
        events: EventSink,
        config: Arc<ModelConfig>,
        client: ResponsesClientBox,
        transport_stats: Arc<TransportStats>,
        tools: SessionTools,
        prompt_cache: ModelPromptCache,
        prepared: PreparedCheckpoint,
        host_context: Option<Arc<str>>,
        compactions: Arc<crate::agent::compactions::Compactions>,
    ) -> Self {
        let PreparedCheckpoint {
            checkpoint,
            runtime,
            context_source,
            selected_agents_md,
        } = prepared;
        let provider_session_id = Arc::clone(&checkpoint.provider_session_id);
        let active_tools = runtime.control();
        let transport_fallback = TransportFallback::default();
        let factory = ResponsesAttemptFactory::new(
            RequestProfile::new(
                checkpoint.provider_session_id.to_string(),
                checkpoint.prompt_cache_key.to_string(),
                Arc::clone(&checkpoint.request_prefix),
            )
            .with_thread_id(events.request_id()),
            events.clone(),
            Arc::clone(&transport_stats),
        )
        .with_transport_fallback(&transport_fallback);
        let model = config.model;
        let thinking = config.thinking;
        let service_tier = config.service_tier;
        let context_source =
            context_source.with_fallback_global(checkpoint.global_instructions.clone());
        let global_instructions = context_source.global_instructions();
        let mut context = ContextState::new(selected_agents_md, checkpoint.context_baseline);
        context.restore_host_instructions(&checkpoint.conversation.managed, &config);
        Self {
            events,
            provider_session_id,
            config,
            model,
            thinking,
            service_tier,
            client,
            transport_stats,
            transport_fallback,
            started_at: Instant::now(),
            operation_started_at: None,
            elapsed_before_attempt: Duration::ZERO,
            stats: RunStats::default(),
            transport_baseline: TransportStatsSnapshot::default(),
            session: Some(ModelSessionState {
                workspace: checkpoint.workspace,
                tools: Arc::new(runtime),
                host_binding: checkpoint.host_binding,
                factory,
                prefix_settings: checkpoint.prefix_settings,
                conversation: checkpoint.conversation,
                context,
                sent_prefix: checkpoint.sent_prefix,
            }),
            prepared: None,
            active_tools: Some(active_tools),
            active_tool_calls: Vec::new(),
            terminated_cell_output: Vec::new(),
            active_tool_batch_started_at: None,
            tool_call_indices: std::collections::BTreeMap::new(),
            tools,
            prompt_cache,
            context_source,
            host_context,
            instruction_revision: None,
            words_before_tools: None,
            global_instructions,
            turn_compaction: TurnCompaction::default(),
            pending_developer_messages: Vec::new(),
            execution_steps: None,
            after_compaction: None,
            before_tool_call: None,
            deadline: None,
            persistence_nudge: nanocode_tool_host::deadline::PersistenceNudge::default(),
            finish_check: false,
            root: false,
            compactions,
            interrupt: Arc::default(),
            images: ImageHistory::default(),
            compaction_thinking: None,
            defaults: None,
        }
    }

    pub(crate) fn set_after_compaction(
        &mut self,
        after: Option<Arc<dyn crate::execution::AfterCompaction>>,
    ) {
        self.after_compaction = after;
    }

    pub(crate) fn set_before_tool_call(
        &mut self,
        hook: Option<Arc<dyn crate::execution::BeforeToolCall>>,
    ) {
        self.before_tool_call = hook;
    }

    pub(crate) fn set_deadline(&mut self, deadline: Option<crate::Deadline>, root: bool) {
        self.finish_check = root && deadline.is_some();
        self.root = root;
        self.deadline = deadline.map(nanocode_tool_host::deadline::Reminders::new);
    }

    pub(crate) fn set_persistence_nudge(
        &mut self,
        policy: nanocode_tool_host::deadline::PersistenceNudge,
    ) {
        self.persistence_nudge = policy;
    }

    pub(crate) fn set_images(&mut self, images: ImageHistory) {
        self.images = images;
    }

    pub(crate) const fn set_compaction_thinking(&mut self, thinking: Option<Thinking>) {
        self.compaction_thinking = thinking;
    }

    pub(crate) fn set_compaction_trigger(&mut self, trigger: Option<u64>) {
        if self.config.auto_compact_token_limit != trigger {
            Arc::make_mut(&mut self.config).auto_compact_token_limit = trigger;
        }
    }

    pub(crate) const fn set_defaults(&mut self, defaults: crate::durability::Settings) {
        self.defaults = Some(defaults);
    }

    pub(crate) fn set_host_context(&mut self, host_context: Option<Arc<str>>) {
        self.host_context = host_context;
    }

    pub(crate) fn history_revision(&self) -> Option<u64> {
        let session = self.session.as_ref()?;
        Some(session.conversation.managed.history_revision())
    }

    pub(crate) fn set_events(&mut self, events: EventSink) {
        if let Some(session) = &mut self.session {
            session.factory.set_events(events.clone());
        }
        self.events = events;
    }

    pub(crate) fn replace_client(&mut self, client: ResponsesClientBox) {
        self.client = client;
    }

    pub(crate) fn preconnect(
        &mut self,
    ) -> Option<crate::agent::execution::ExecutionFuture<'static, ()>> {
        self.prepare_session();
        let factory = ResponsesAttemptFactory::new(
            RequestProfile::new(
                self.provider_session_id.to_string(),
                String::new(),
                Arc::from([]),
            )
            .with_thread_id(self.events.request_id()),
            self.events.clone(),
            Arc::clone(&self.transport_stats),
        )
        .with_transport_fallback(&self.transport_fallback);
        crate::sim::preconnected(self.service_tier);
        self.client
            .preconnect(factory.connect(self.model, self.thinking, self.service_tier))
    }

    pub(crate) async fn shutdown(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if let Some(tools) = &self.active_tools {
            tools.release_local().await;
        }
    }

    fn tell_instructions(&self, session: &mut ModelSessionState) {
        if self.tools.transient {
            return;
        }
        let Some(pinned) = prefix_instructions(session.factory.profile().prefix()) else {
            return;
        };
        let conversation = &session.conversation.managed;
        let told = conversation
            .history()
            .filter_map(|item| notice(item, nanocode_agent_core::INSTRUCTIONS_CHANGED))
            .last()
            .filter(|_| !crate::sim::mutated(crate::sim::Mutation::DriftNoticeRepeats));
        let changed = nanocode_agent_core::instructions_changed(
            (pinned, &self.live_config().base_system_prompt()),
            self.compactions.compactor().instructions().as_deref(),
            told,
        );
        if let Some(changed) = changed {
            session.conversation.append_client([ResponseItem::message(
                MessageRole::Developer,
                [ContentItem::InputText {
                    text: changed.into_boxed_str(),
                }],
            )]);
        }
    }

    pub(crate) fn developer_notice_current(&self, prefix: &str, text: &str) -> bool {
        self.session
            .as_ref()
            .and_then(|session| {
                session
                    .conversation
                    .managed
                    .history()
                    .filter_map(|item| notice(item, prefix))
                    .last()
            })
            .is_some_and(|latest| latest.ends_with(text))
    }

    pub(crate) fn append_developer_message(
        &mut self,
        text: String,
        supersede: Option<&str>,
        requested_workspace: Option<&str>,
    ) -> Result<ModelCheckpoint> {
        let item = ResponseItem::message(
            MessageRole::Developer,
            [ContentItem::InputText {
                text: text.into_boxed_str(),
            }],
        );
        if self.session.is_none() {
            self.session = Some(self.empty_session(requested_workspace)?);
        }
        let session = self.session.as_mut().ok_or_else(|| {
            NanocodeError::InvalidCheckpoint(
                "developer context did not establish a model session".to_owned(),
            )
        })?;
        if !self.pending_developer_messages.is_empty() {
            session
                .conversation
                .append_client(self.pending_developer_messages.drain(..));
        }
        if let Some(prefix) = supersede {
            session
                .conversation
                .managed
                .supersede_client_authored(|item| notice(item, prefix).is_some());
        }
        session.conversation.append_client([item]);
        session.conversation.commit_tail();
        Ok(ModelCheckpoint {
            workspace: session.workspace.clone(),
            provider_session_id: Arc::from(session.factory.profile().session_id()),
            conversation: session.conversation.clone(),
            request_prefix: session.factory.profile().shared_prefix(),
            sent_prefix: session.sent_prefix.clone(),
            host_binding: session.host_binding.clone(),
            prefix_settings: session.prefix_settings.clone(),
            prompt_cache_key: Arc::from(session.factory.profile().prompt_cache_key()),
            global_instructions: self.global_instructions.clone(),
            context_baseline: session.context.baseline(),
        })
    }

    fn prepared_matches(&self, prepared: &PreparedSession, workspace: &str) -> bool {
        prepared.workspace == workspace
            && Arc::ptr_eq(&prepared.config, &self.config)
            && (prepared.instructions == self.compactions.compactor().instructions()
                || crate::sim::mutated(crate::sim::Mutation::UnsentPromptKept))
            && prepared.model == self.model
            && prepared.request_id == self.events.request_id()
            && self.tools.selected.catalog_revision().as_ref() == Some(&prepared.catalog)
    }

    fn prepare_session(&mut self) {
        if self.session.is_some() {
            self.prepared = None;
            return;
        }
        let Ok(workspace) = self.context_source.resolve_workspace(None) else {
            return;
        };
        if self
            .prepared
            .as_ref()
            .is_some_and(|prepared| self.prepared_matches(prepared, &workspace))
        {
            return;
        }
        self.prepared = None;
        let catalog = self.tools.selected.catalog_revision();
        let tools = self
            .tools
            .runtime(&workspace, &self.config, &self.context_source);
        let Ok(factory) = self.attempt_factory(&tools) else {
            return;
        };
        if let Some(catalog) = catalog
            .filter(|catalog| self.tools.selected.catalog_revision().as_ref() == Some(catalog))
        {
            self.prepared = Some(PreparedSession {
                workspace,
                config: Arc::clone(&self.config),
                instructions: self.compactions.compactor().instructions(),
                model: self.model,
                request_id: self.events.request_id().to_owned(),
                catalog,
                tools,
                factory,
            });
        }
    }

    fn session_tools(&mut self, workspace: &str) -> Result<(ToolRuntime, ResponsesAttemptFactory)> {
        if let Some(PreparedSession {
            tools, mut factory, ..
        }) = self
            .prepared
            .take()
            .filter(|prepared| self.prepared_matches(prepared, workspace))
        {
            factory.set_events(self.events.clone());
            return Ok((tools, factory));
        }
        let tools = self
            .tools
            .runtime(workspace, &self.config, &self.context_source);
        let factory = self.attempt_factory(&tools)?;
        Ok((tools, factory))
    }

    fn empty_session(&mut self, requested_workspace: Option<&str>) -> Result<ModelSessionState> {
        let session = self.fresh_session(requested_workspace)?;
        self.active_tools = Some(session.tools.control());
        Ok(session)
    }

    pub(crate) fn side_checkpoint(
        &self,
        requested_workspace: Option<&str>,
    ) -> Result<ModelCheckpoint> {
        let fresh;
        let session = match &self.session {
            Some(session) => session,
            None => {
                fresh = self.fresh_session(requested_workspace)?;
                &fresh
            }
        };
        Ok(ModelCheckpoint {
            workspace: session.workspace.clone(),
            provider_session_id: Arc::from(session.factory.profile().session_id()),
            conversation: session.conversation.clone(),
            request_prefix: session.factory.profile().shared_prefix(),
            sent_prefix: session.sent_prefix.clone(),
            host_binding: session.host_binding.clone(),
            prefix_settings: session.prefix_settings.clone(),
            prompt_cache_key: Arc::from(session.factory.profile().prompt_cache_key()),
            global_instructions: self.global_instructions.clone(),
            context_baseline: session.context.baseline(),
        })
    }

    fn fresh_session(&self, requested_workspace: Option<&str>) -> Result<ModelSessionState> {
        let workspace = requested_workspace.map_or_else(
            || self.context_source.resolve_workspace(None),
            |workspace| Ok(workspace.to_owned()),
        )?;
        let selected_agents_md = self
            .context_source
            .project_instructions(&workspace)
            .map(Arc::<str>::from);
        let tools = self
            .tools
            .runtime(&workspace, &self.config, &self.context_source);
        let factory = self.attempt_factory(&tools)?;
        let context = ContextState::new(selected_agents_md, ContextBaseline::Missing);
        let canonical_context = context
            .capture(
                &tools.context_directory(),
                &tools.context_shell(),
                self.context_source.execution_environment(),
            )
            .full_item();
        Ok(ModelSessionState {
            workspace,
            host_binding: tools.current_host_binding(self.events.request_id()),
            tools: Arc::new(tools),
            factory,
            prefix_settings: live_prefix_settings(
                &self.config,
                &self.context_source.session_context().settings,
            ),
            conversation: ConversationState::empty(canonical_context),
            context,
            sent_prefix: None,
        })
    }

    fn live_config(&self) -> Arc<ModelConfig> {
        crate::agent::compactions::configured(
            &self.config,
            self.compactions.compactor().instructions(),
        )
    }

    fn attempt_factory(&self, tools: &ToolRuntime) -> Result<ResponsesAttemptFactory> {
        attempt_factory(
            &self.events,
            &self.transport_stats,
            &self.provider_session_id,
            &self.prompt_cache,
            self.model,
            tools,
            (
                &self.live_config(),
                &self.context_source.session_context().settings,
            ),
        )
        .map(|factory| factory.with_transport_fallback(&self.transport_fallback))
    }

    fn responses_endpoint(&self) -> &str {
        match self.config.responses_transport {
            ResponsesTransport::WebSocket => &self.config.websocket_url,
            ResponsesTransport::Https => &self.config.api_base_url,
        }
    }
}

pub(super) fn live_prefix_settings(
    config: &ModelConfig,
    settings: &nanocode_home::SessionSettings,
) -> Option<Arc<str>> {
    use crate::builtin_tools::codex_web_mode;
    let pinned = nanocode_agent_core::pinned_settings(settings)?;
    if settings.python_only != Some(true) {
        return Some(pinned.into());
    }
    let web = codex_web_mode(true, config, config.model, settings);
    let web = serde_json::to_string(&web).expect("web mode serializes");
    Some(format!("{pinned}:{web}").into())
}

pub(crate) fn spawned_tool_output_tokens(model: Model) -> usize {
    history_tool_output_tokens(model, tool_output_tokens(model, None), None)
}

fn code_only_checkpoint(mut checkpoint: ModelCheckpoint, runtime: &ToolRuntime) -> ModelCheckpoint {
    if !runtime.is_code_only() {
        return checkpoint;
    }
    let has_schemas = checkpoint
        .conversation
        .managed
        .history()
        .any(|item| match item {
            ResponseItem::ToolSearchOutput { tools, .. } => !tools.is_empty(),
            ResponseItem::AdditionalTools { tools, .. } => !tools.is_empty(),
            _ => false,
        });
    if has_schemas {
        let mut history = checkpoint.conversation.flattened_history();
        clear_code_only_schemas(&mut history);
        checkpoint
            .conversation
            .managed
            .replace_prepared_history(history);
    }
    checkpoint
}

fn clear_code_only_schemas(history: &mut [ResponseItem]) -> bool {
    let mut changed = false;
    for item in history {
        match item {
            ResponseItem::ToolSearchOutput { tools, .. } if !tools.is_empty() => {
                tools.clear();
                changed = true;
            }
            ResponseItem::AdditionalTools { tools, .. } if !tools.is_empty() => {
                tools.clear();
                changed = true;
            }
            _ => {}
        }
    }
    changed
}

pub(crate) fn prepare_checkpoint(
    checkpoint: ModelCheckpoint,
    config: &ModelConfig,
    tools: &SessionTools,
    context_source: ContextSource,
) -> PreparedCheckpoint {
    let runtime = tools.runtime(checkpoint.workspace(), config, &context_source);
    let selected_agents_md = context_source
        .project_instructions(checkpoint.workspace())
        .map(Arc::from);
    let checkpoint = code_only_checkpoint(checkpoint, &runtime);
    PreparedCheckpoint {
        checkpoint,
        runtime,
        context_source,
        selected_agents_md,
    }
}

pub(crate) fn prepare_resumed_checkpoint(
    mut checkpoint: ModelCheckpoint,
    config: &ModelConfig,
    tools: &SessionTools,
    session_id: &str,
    context_source: ContextSource,
) -> Result<PreparedCheckpoint> {
    checkpoint.conversation.prepare_replay_images();

    let replaced = tools.selected.replacement_workspace().is_some();
    if replaced && let ContextBaseline::Known(snapshot) = &mut checkpoint.context_baseline {
        snapshot.environment = None;
    }
    let live_settings = live_prefix_settings(config, &context_source.session_context().settings);
    let repin = !crate::sim::mutated(crate::sim::Mutation::SettingsChangeKeepsPin)
        && nanocode_agent_core::settings_repin(
            checkpoint.prefix_settings.as_deref(),
            live_settings.as_deref(),
        );
    let refresh = repin
        || (crate::sim::mutated(crate::sim::Mutation::PinDropsOnSettings)
            && (replaced || context_source.session_context().settings.overrides_prefix()));
    if refresh || !config.store_responses {
        checkpoint.conversation.reset_for_full_request();
    }
    checkpoint.global_instructions = context_source.global_instructions().or({
        if replaced {
            None
        } else {
            checkpoint.global_instructions
        }
    });
    let runtime = tools.runtime(checkpoint.workspace(), config, &context_source);
    if refresh || checkpoint.request_prefix.is_empty() {
        let tool_specs = model_tools(
            &runtime,
            config,
            config.model,
            session_id,
            &context_source.session_context().settings,
        );
        checkpoint.sent_prefix = (!checkpoint.request_prefix.is_empty()
            && !crate::sim::mutated(crate::sim::Mutation::SummaryUsesOpenedPrefix))
        .then(|| Arc::clone(&checkpoint.request_prefix));
        checkpoint.request_prefix = request_profile(
            session_id,
            checkpoint.prompt_cache_key(),
            tool_specs,
            &config.base_system_prompt(),
            config.model,
            config.lean_custom_tool_arguments,
            config.headless_tuning(),
        )?
        .shared_prefix();
        checkpoint.prefix_settings = live_settings;
    }
    let selected_agents_md = context_source
        .project_instructions(checkpoint.workspace())
        .map(Arc::from);
    let checkpoint = code_only_checkpoint(checkpoint, &runtime);
    Ok(PreparedCheckpoint {
        checkpoint,
        runtime,
        context_source,
        selected_agents_md,
    })
}

pub(crate) fn notice<'a>(item: &'a ResponseItem, prefix: &str) -> Option<&'a str> {
    match item {
        ResponseItem::Message {
            role: MessageRole::Developer,
            content,
            ..
        } => match content.as_slice() {
            [ContentItem::InputText { text }] if text.starts_with(prefix) => Some(text),
            _ => None,
        },
        _ => None,
    }
}

fn prefix_instructions(prefix: &[ResponseItem]) -> Option<&str> {
    prefix.iter().find_map(|item| match item {
        ResponseItem::Message {
            role: MessageRole::Developer,
            content,
            ..
        } => match content.as_slice() {
            [ContentItem::InputText { text }] => Some(&**text),
            _ => None,
        },
        _ => None,
    })
}

pub(crate) fn prepare_history_checkpoint(
    resume: HistoryCheckpoint,
    config: &ModelConfig,
    tools: &SessionTools,
    session_id: &str,
    context_source: ContextSource,
) -> Result<PreparedCheckpoint> {
    let HistoryCheckpoint {
        workspace,
        provider_session_id,
        canonical_context,
        history,
        client_authored,
        prompt_cache_key,
        context_baseline,
        reasoning,
        context_step,
        force_compaction,
    } = resume;
    let selected_agents_md = context_source
        .project_instructions(&workspace)
        .map(Arc::from);
    let runtime = tools.runtime(&workspace, config, &context_source);
    let tool_specs = model_tools(
        &runtime,
        config,
        config.model,
        session_id,
        &context_source.session_context().settings,
    );
    let request_prefix = request_profile(
        session_id,
        prompt_cache_key.as_ref(),
        tool_specs,
        &config.base_system_prompt(),
        config.model,
        config.lean_custom_tool_arguments,
        config.headless_tuning(),
    )?
    .shared_prefix();
    let mut checkpoint = ModelCheckpoint::resume(
        workspace,
        provider_session_id,
        request_prefix,
        prompt_cache_key,
        canonical_context,
        history,
        None,
        client_authored,
        context_source.global_instructions(),
        context_baseline,
        None,
        None,
        context_step,
    )?;
    checkpoint.restore_prefix_settings(live_prefix_settings(
        config,
        &context_source.session_context().settings,
    ));
    checkpoint.restore_reasoning(reasoning);
    checkpoint.restore_force_compaction(force_compaction);
    let checkpoint = code_only_checkpoint(checkpoint, &runtime);
    Ok(PreparedCheckpoint {
        checkpoint,
        runtime,
        context_source,
        selected_agents_md,
    })
}

use crate::builtin_tools::SessionTools;
#[cfg(all(test, not(target_family = "wasm")))]
use crate::builtin_tools::tool_runtime;
#[cfg(all(test, not(target_family = "wasm")))]
use nanocode_tool_host::Tools;
