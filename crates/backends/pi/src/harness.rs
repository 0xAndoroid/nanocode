use crate::anthropic::AnthropicEndpoint;
#[cfg(not(target_family = "wasm"))]
use crate::anthropic::DEFAULT_ANTHROPIC_BASE_URL;
use crate::driver::{Driver, DriverConfig, Inner};
use crate::durability::{FAMILY, PiCheckpointFormat, PiCheckpointPayload};
use crate::extract::PiExtract;
use crate::fold::PiFold;
use crate::google::GoogleEndpoint;
#[cfg(not(target_family = "wasm"))]
use crate::openai::DEFAULT_OPENAI_BASE_URL;
use crate::openai::OpenAiEndpoint;
use crate::prompts::ContextFile;
use crate::tools::local_tools;
use crate::types::CacheRetention;
use nanocode_agent_config::configuration::{
    AgentResult, BuiltinFormats, DelegationAuthority, DelegationTools, HostServices,
    RuntimeBackend, RuntimeRequest, Settings, child_lineage,
};
use nanocode_agent_core::{
    Agent, AgentHandle, BackendId, ForkPoint, ForkRequest, HarnessFamily, Lineage, ModelSelection,
    NanocodeError, Origin, Result, SpawnOptions, Thinking,
    backend::{AgentFactory, BackendFuture, BackendRuntime, RoutedNative},
    events::AgentEvents,
};
use nanocode_durability::{
    CheckpointFormat, DurableSession, SessionRecord, SharedStore, agent_error, facts::fold_facts,
};
use nanocode_http::layer::Sender;
use nanocode_process_contracts::ShellExecutor;
use nanocode_sync::Atom;
use nanocode_tool_contracts::ToolCollection as _;
use nanocode_tool_host::Tools;
use nanocode_tool_host::deadline::Deadline;
use nanocode_tool_host::runtime::ToolRuntime;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

pub const DEFAULT_MODEL: &str = "claude-opus-5-5";

struct PiFactory {
    owner: std::sync::OnceLock<std::sync::Weak<Inner>>,
    harness: PiHarness,
    settings: Settings,
    services: Arc<dyn HostServices>,
    workspace: Arc<std::path::Path>,
    store: Option<SharedStore>,
    router: Arc<dyn AgentFactory>,
    routed: RoutedNative,
    subagents: Option<Arc<dyn DelegationTools>>,
}

impl AgentFactory for PiFactory {
    fn uses_routed_same_family(&self) -> bool {
        self.routed.uses_routed_same_family()
    }

    fn ensure_available(&self, parent: AgentHandle) -> BackendFuture<Result<()>> {
        self.routed.ensure_available(parent)
    }

    fn settings(&self, parent: AgentHandle) -> BackendFuture<Result<(ModelSelection, Thinking)>> {
        self.routed.settings(parent)
    }

    fn spawn(
        &self,
        parent: AgentHandle,
        options: SpawnOptions,
        host_context: Option<Arc<str>>,
    ) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        self.routed.spawn(parent, options, host_context)
    }

    fn fork(&self, parent: AgentHandle, request: ForkRequest) -> BackendFuture<AgentResult> {
        let owner = self.owner.get().and_then(std::sync::Weak::upgrade);
        let mut harness = self.harness.clone();
        let settings = self.settings.clone();
        let services = Arc::clone(&self.services);
        let workspace = Arc::clone(&self.workspace);
        let store = self.store.clone();
        let spawn_factory = Arc::clone(&self.router);
        let subagents = self.subagents.clone().filter(|_| {
            !request.is_transient()
                && !crate::sim::mutated(crate::sim::Mutation::ForkDropsDelegates)
        });
        Box::pin(async move {
            if !matches!(request.point(), ForkPoint::Latest) || request.origin() != Origin::Fork {
                return Err(NanocodeError::UnsupportedCapability {
                    capability: "fork_at",
                });
            }
            let transient = request.is_transient();
            harness.transient = transient;
            let owner = owner.ok_or(NanocodeError::AgentStopped)?;
            if !crate::sim::mutated(crate::sim::Mutation::ForkForgetsInstructions) {
                harness.instructions = owner.instructions();
            }
            let snapshot = owner.fork_point(transient).await?;
            let session_id = request.requested_session_id().map_or_else(
                || format!("pi-{}", nanocode_platform::uuid_v7()),
                str::to_owned,
            );
            let lineage = Lineage::child_of(snapshot.lineage(), parent.session_id(), Origin::Fork);
            let checkpoint = snapshot.with_identity(session_id.clone(), lineage.clone());
            checkpoint.validate()?;
            let model = checkpoint.model();
            let stored =
                !transient || crate::sim::mutated(crate::sim::Mutation::TransientForkPersists);
            let durable_state = if let Some(store) = store.filter(|_| stored) {
                let record =
                    SessionRecord::root(&session_id, model.clone(), Some(workspace.to_path_buf()))
                        .with_lineage(lineage);
                Some(
                    DurableSession::open_shared_described(
                        store,
                        session_id.clone(),
                        None,
                        Some(record),
                    )
                    .await
                    .map_err(agent_error)?,
                )
            } else {
                None
            };
            harness
                .build(RuntimeRequest {
                    request: nanocode_agent_config::HarnessRequest {
                        model,
                        thinking: checkpoint.thinking(),
                        options: SpawnOptions::new().session_id(session_id),
                        parent: Some(parent),
                        host_context: None,
                        checkpoint: Some(checkpoint),
                        durable_state,
                        spawn_factory,
                    },
                    workspace,
                    settings,
                    services,
                    defaults: Settings::default(),
                    subagents,
                })
                .await
        })
    }
}

#[cfg(not(target_family = "wasm"))]
struct NativeSender(nanocode_http::Client);

#[cfg(not(target_family = "wasm"))]
impl Sender for NativeSender {
    fn send(
        &self,
        request: nanocode_http::layer::Request,
    ) -> nanocode_http::layer::BoxFuture<
        '_,
        std::result::Result<nanocode_http::layer::Response, nanocode_http::layer::Error>,
    > {
        Box::pin(async move {
            nanocode_http::ClientSender::new(&self.0)
                .send(request)
                .await
        })
    }
}

#[cfg(not(target_family = "wasm"))]
pub fn native_sender() -> Result<Arc<dyn Sender>> {
    nanocode_tls::install_default_rustls_crypto_provider();
    let http = nanocode_http::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .read_timeout(std::time::Duration::from_secs(600))
        .build()
        .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
    Ok(Arc::new(NativeSender(http)))
}

#[cfg(target_family = "wasm")]
pub fn native_sender() -> Result<Arc<dyn Sender>> {
    Err(NanocodeError::InvalidRequest(
        "the pi harness on wasm needs a host sender: PiHarness::sender".into(),
    ))
}

#[cfg(not(target_family = "wasm"))]
fn default_anthropic_endpoint() -> Option<AnthropicEndpoint> {
    let key = std::env::var("ANTHROPIC_API_KEY")
        .ok()
        .filter(|val| !val.trim().is_empty())?;
    let base_url = std::env::var("ANTHROPIC_BASE_URL")
        .ok()
        .filter(|val| !val.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_ANTHROPIC_BASE_URL.to_owned());
    Some(AnthropicEndpoint {
        base_url,
        api_key: Some(key),
        subscription: false,
    })
}

#[cfg(target_family = "wasm")]
fn default_anthropic_endpoint() -> Option<AnthropicEndpoint> {
    None
}

#[cfg(not(target_family = "wasm"))]
fn default_openai_endpoint() -> Option<OpenAiEndpoint> {
    let key = std::env::var("OPENAI_API_KEY")
        .ok()
        .filter(|val| !val.trim().is_empty())?;
    let base_url = std::env::var("OPENAI_BASE_URL")
        .ok()
        .filter(|val| !val.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_OPENAI_BASE_URL.to_owned());
    Some(OpenAiEndpoint {
        base_url,
        api_key: Some(key),
        subscription: false,
        model_prefix: None,
        provider_routing: None,
    })
}

#[cfg(target_family = "wasm")]
fn default_openai_endpoint() -> Option<OpenAiEndpoint> {
    None
}

#[cfg(not(target_family = "wasm"))]
fn default_google_endpoint() -> Option<GoogleEndpoint> {
    GoogleEndpoint::from_env()
}

#[cfg(target_family = "wasm")]
fn default_google_endpoint() -> Option<GoogleEndpoint> {
    None
}

#[cfg(not(target_family = "wasm"))]
fn default_shell(
    services: &dyn nanocode_agent_config::configuration::HostServices,
) -> Result<Arc<dyn ShellExecutor>> {
    Ok(services.process_executors().shell(Vec::new()))
}

#[cfg(target_family = "wasm")]
fn default_shell(
    _services: &dyn nanocode_agent_config::configuration::HostServices,
) -> Result<Arc<dyn ShellExecutor>> {
    Err(NanocodeError::InvalidRequest(
        "the pi harness on wasm needs its tools from the host: pi::host_tools".into(),
    ))
}

#[derive(Clone, Default)]
pub struct PiHarness {
    transient: bool,
    explicit_credentials: bool,
    anthropic: Option<AnthropicEndpoint>,
    anthropic_sender: Option<Arc<dyn Sender>>,
    openai: Option<OpenAiEndpoint>,
    google: Option<GoogleEndpoint>,
    google_sender: Option<Arc<dyn Sender>>,
    provider_override: Option<crate::types::ProviderKind>,
    sender: Option<Arc<dyn Sender>>,
    workspace: Option<Arc<std::path::Path>>,
    tools: Option<Tools>,
    instructions: Option<String>,
    context_files: Vec<ContextFile>,
    max_output_tokens: Option<u32>,
    context_window_tokens: Option<u64>,
    auto_compact_window_tokens: Option<u64>,
    headless: bool,
    cache_retention: Option<CacheRetention>,
    deadline: Option<Deadline>,
}

impl PiHarness {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn require_explicit_api_key(mut self) -> Result<Self> {
        use crate::types::ProviderKind;
        let key = match self.provider_override {
            Some(ProviderKind::Anthropic) => {
                self.anthropic.as_ref().and_then(|e| e.api_key.as_deref())
            }
            Some(ProviderKind::OpenAi) => self.openai.as_ref().and_then(|e| e.api_key.as_deref()),
            Some(ProviderKind::Google) => self.google.as_ref().and_then(|e| e.api_key.as_deref()),
            None => None,
        };
        if key.is_none_or(|value| value.trim().is_empty()) {
            return Err(NanocodeError::InvalidRequest(
                "the selected Pi provider requires an explicit API key".into(),
            ));
        }
        self.explicit_credentials = true;
        Ok(self)
    }

    #[must_use]
    pub fn selection(model: impl Into<String>) -> ModelSelection {
        ModelSelection::new(HarnessFamily::new(FAMILY), model)
    }

    #[must_use]
    pub fn anthropic(mut self, endpoint: AnthropicEndpoint) -> Self {
        self.anthropic = Some(endpoint);
        self
    }

    #[must_use]
    pub fn anthropic_sender(mut self, sender: Arc<dyn Sender>) -> Self {
        self.anthropic_sender = Some(sender);
        self
    }

    #[must_use]
    pub fn openai(mut self, endpoint: OpenAiEndpoint) -> Self {
        self.openai = Some(endpoint);
        self
    }

    #[must_use]
    pub fn google(mut self, endpoint: GoogleEndpoint) -> Self {
        self.google = Some(endpoint);
        self
    }

    #[must_use]
    pub fn google_sender(mut self, sender: Arc<dyn Sender>) -> Self {
        self.google_sender = Some(sender);
        self
    }

    #[must_use]
    pub const fn provider_kind(mut self, provider: crate::types::ProviderKind) -> Self {
        self.provider_override = Some(provider);
        self
    }

    #[must_use]
    pub fn context_files(mut self, files: Vec<ContextFile>) -> Self {
        self.context_files = files;
        self
    }

    #[must_use]
    pub fn sender(mut self, sender: Arc<dyn Sender>) -> Self {
        self.sender = Some(sender);
        self
    }

    #[must_use]
    pub fn workspace(mut self, workspace: impl Into<PathBuf>) -> Self {
        self.workspace = Some(Arc::from(workspace.into()));
        self
    }

    #[must_use]
    pub fn tools(mut self, tools: Tools) -> Self {
        self.tools = Some(tools);
        self
    }

    #[must_use]
    pub fn instructions(mut self, instructions: impl Into<String>) -> Self {
        let text = instructions.into();
        if !text.trim().is_empty() {
            self.instructions = Some(text);
        }
        self
    }

    #[must_use]
    pub const fn max_output_tokens(mut self, tokens: u32) -> Self {
        self.max_output_tokens = Some(tokens);
        self
    }

    #[must_use]
    pub const fn cache_retention(mut self, retention: CacheRetention) -> Self {
        self.cache_retention = Some(retention);
        self
    }

    #[must_use]
    pub const fn context_window_tokens(mut self, tokens: u64) -> Self {
        self.context_window_tokens = Some(tokens);
        self
    }

    #[must_use]
    pub const fn auto_compact_window_tokens(mut self, tokens: Option<u64>) -> Self {
        self.auto_compact_window_tokens = tokens;
        self
    }

    #[must_use]
    pub const fn headless(mut self, headless: bool) -> Self {
        self.headless = headless;
        self
    }

    #[must_use]
    pub const fn deadline(mut self, deadline: Deadline) -> Self {
        self.deadline = Some(deadline);
        self
    }
}

impl BuiltinFormats for PiHarness {
    fn builtin_formats() -> Vec<Arc<dyn CheckpointFormat>> {
        vec![Arc::new(PiCheckpointFormat)]
    }

    fn gate_extracts() -> Vec<(BackendId, Arc<dyn nanocode_gates::Extract>)> {
        vec![(
            BackendId::new(FAMILY),
            Arc::new(PiExtract::new(
                crate::tools::HAND_TOOLS
                    .iter()
                    .map(|name| (*name).to_owned())
                    .collect(),
            )),
        )]
    }
}

impl RuntimeBackend for PiHarness {
    fn id(&self) -> BackendId {
        BackendId::new(FAMILY)
    }

    fn is_harness(&self) -> bool {
        true
    }

    fn default_model(&self) -> ModelSelection {
        Self::selection(DEFAULT_MODEL)
    }

    fn default_thinking(&self) -> Option<Thinking> {
        None
    }

    fn validate_model(&self, model: &str) -> Result<()> {
        if model.trim().is_empty() {
            return Err(NanocodeError::InvalidRequest(
                "Pi model identifier must not be empty".into(),
            ));
        }
        Ok(())
    }

    fn checkpoint_format(&self) -> Option<Arc<dyn CheckpointFormat>> {
        Some(Arc::new(PiCheckpointFormat))
    }

    fn gate_extract(&self, tools: Vec<String>) -> Option<Arc<dyn nanocode_gates::Extract>> {
        let harness = self
            .tools
            .iter()
            .filter(|_| !crate::sim::mutated(crate::sim::Mutation::HarnessToolsUnlisted))
            .flat_map(Tools::registered_tools)
            .map(|tool| tool.definition().name().to_owned());
        Some(Arc::new(PiExtract::new(tools).offering(harness)))
    }

    fn build(&self, request: RuntimeRequest) -> BackendFuture<AgentResult> {
        let harness = self.clone();
        Box::pin(async move {
            let RuntimeRequest {
                request: mut spec,
                settings,
                defaults,
                workspace,
                subagents,
                services,
            } = request;

            let workspace = harness.workspace.clone().unwrap_or(workspace);
            let settings = settings.or(&defaults);
            let model = spec.model.clone();
            let session_id = spec
                .durable_state
                .as_ref()
                .map(|state| state.state_id().to_owned())
                .or_else(|| spec.options.session_id.clone())
                .unwrap_or_else(|| format!("pi-{}", nanocode_platform::uuid_v4()));

            let workspace = spec
                .spawn_factory
                .working_directory(&session_id)?
                .map_or(workspace, Arc::from);

            let (
                durable,
                durable_journal,
                durable_store,
                fact_log,
                initial_fold,
                stored_messages,
                durable_payload,
            ) = match spec.durable_state.take() {
                Some(state) => {
                    let journal = state.child_journal();
                    let store = state.shared_store();
                    let facts = state.facts();
                    let initial_fold = match &facts {
                        Some(log) => {
                            let folded = fold_facts::<PiFold>(log.as_ref())
                                .await
                                .map_err(|error| agent_error(error.into()))?;
                            if folded.seq() != 0 && !folded.state().format_ready() {
                                return Err(NanocodeError::InvalidCheckpoint(
                                    "Pi session has no current tool-log format".into(),
                                ));
                            }
                            Some(folded)
                        }
                        None => None,
                    };
                    if state.facts_only() && facts.is_some() {
                        let msgs = initial_fold
                            .as_ref()
                            .map(|folded| folded.state().messages.clone())
                            .unwrap_or_default();
                        (
                            None,
                            Some(journal),
                            Some(store),
                            facts,
                            initial_fold,
                            msgs,
                            None,
                        )
                    } else {
                        let (owner, checkpoint) =
                            state.acquire_agent().await.map_err(agent_error)?;
                        let checkpoint_payload = checkpoint
                            .as_ref()
                            .map(PiCheckpointPayload::decode)
                            .transpose()?;
                        let checkpoint_msgs = checkpoint_payload
                            .as_ref()
                            .map(|payload| payload.messages.clone())
                            .unwrap_or_default();
                        let fold_msgs = initial_fold
                            .as_ref()
                            .map(|folded| folded.state().messages.clone())
                            .unwrap_or_default();
                        let msgs = if !fold_msgs.is_empty() {
                            fold_msgs
                        } else {
                            checkpoint_msgs
                        };
                        (
                            Some(Arc::new(owner)),
                            Some(journal),
                            Some(store),
                            facts,
                            initial_fold,
                            msgs,
                            checkpoint_payload,
                        )
                    }
                }
                None => (None, None, None, None, None, Vec::new(), None),
            };

            let has_stored_checkpoint = durable_payload.is_some();
            let checkpoint_payload = match durable_payload {
                Some(payload) => Some(payload),
                None => spec
                    .checkpoint
                    .as_ref()
                    .map(|checkpoint| {
                        let value = checkpoint.payload().decode::<serde_json::Value>().map_err(
                            |error| {
                                NanocodeError::InvalidCheckpoint(format!(
                                    "Pi checkpoint does not decode: {error}"
                                ))
                            },
                        )?;
                        PiCheckpointPayload::from_value(value)
                            .map_err(NanocodeError::InvalidCheckpoint)
                    })
                    .transpose()?,
            };

            let initial_messages = if !stored_messages.is_empty() {
                stored_messages
            } else {
                checkpoint_payload
                    .as_ref()
                    .map(|payload| payload.messages.clone())
                    .unwrap_or_default()
            };

            let lineage = child_lineage(&spec, &session_id);
            let restored_thinking =
                (!crate::sim::mutated(crate::sim::Mutation::ResumeDropsThinking))
                    .then(|| {
                        initial_fold
                            .as_ref()
                            .and_then(|folded| folded.state().thinking)
                            .or_else(|| {
                                checkpoint_payload.as_ref().and_then(|payload| {
                                    crate::durability::parse_thinking(&payload.thinking)
                                })
                            })
                    })
                    .flatten();
            let thinking = Arc::new(Atom::new(restored_thinking.unwrap_or(spec.thinking)));
            let stopped = Arc::new(AtomicBool::new(false));

            let forking = spec.parent.is_some() && lineage.origin == Origin::Fork;
            if forking
                && (has_stored_checkpoint
                    || initial_fold.as_ref().is_some_and(|fold| fold.seq() != 0))
            {
                return Err(NanocodeError::InvalidCheckpoint(
                    "Pi fork destination already holds history".into(),
                ));
            }
            let model = match initial_messages
                .iter()
                .rev()
                .find_map(|message| match message {
                    crate::types::PiMessage::Assistant {
                        model: Some(recorded),
                        ..
                    } => Some(recorded.clone()),
                    _ => None,
                })
                .filter(|_| crate::sim::mutated(crate::sim::Mutation::ReopenKeepsRecordedModel))
            {
                Some(recorded) => Self::selection(recorded),
                None => model,
            };
            let factory = Arc::new(PiFactory {
                owner: std::sync::OnceLock::new(),
                harness: harness.clone(),
                settings: settings.clone(),
                services: Arc::clone(&services),
                workspace: Arc::clone(&workspace),
                store: durable_store.clone(),
                router: Arc::clone(&spec.spawn_factory),
                routed: RoutedNative::new(Arc::clone(&thinking), Arc::clone(&stopped)),
                subagents: subagents.clone(),
            });
            let (backend_runtime, events) = BackendRuntime::new(session_id.clone());
            let handle = AgentHandle::new(session_id.clone(), model.clone(), factory.clone())
                .with_root_session_id(lineage.root_session_id.clone())
                .with_transient(harness.transient)
                .with_origin(lineage.origin)
                .with_depth(lineage.depth)
                .with_spawn_factory(spec.spawn_factory.clone())
                .with_child_journal(durable_journal);

            let session_context = services.session_context();
            let selected_tools = if let Some(tools) = harness.tools.clone() {
                tools
            } else if let Some(tools) = settings.tools.as_ref() {
                tools
                    .materialize(handle.clone())
                    .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?
            } else {
                let shell = default_shell(services.as_ref())?;
                local_tools(workspace.to_path_buf(), shell, Arc::clone(&session_context))
                    .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?
            };

            let selected_tools = services
                .prepare_tools(&handle, selected_tools, durable_store)
                .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;

            let builder = selected_tools.into_builder();
            #[cfg(not(target_family = "wasm"))]
            let builder = if crate::sim::mutated(crate::sim::Mutation::ConfiguredProvidersMissing) {
                builder
            } else {
                settings
                    .providers
                    .iter()
                    .fold(builder, |builder, provider| {
                        builder.shared_provider(Arc::clone(provider))
                    })
            };
            let selected_tools = builder
                .build()
                .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
            let mut shared = if session_context.settings.python_only == Some(true)
                && !crate::sim::mutated(crate::sim::Mutation::PythonOnlyNoShared)
            {
                services
                    .shared_tools(selected_tools.has_code_mode_host())
                    .await?
            } else {
                Vec::new()
            };
            if let Some(subagents) = &subagents {
                shared.extend(subagents.direct_tools(handle.clone(), DelegationAuthority::Turn));
            }
            let selected_tools = selected_tools
                .add_shared_tools(shared)
                .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?
                .for_session(&handle.session_environment())
                .for_backend(handle.session_id(), FAMILY);

            let tool_runtime = ToolRuntime::new_with_tools(
                workspace.to_path_buf(),
                Vec::new(),
                &selected_tools,
                Arc::clone(&session_context),
            );
            #[cfg(not(target_family = "wasm"))]
            let tool_runtime = tool_runtime.with_execution_denied(handle.is_transient());

            let mut anthropic = harness.anthropic.clone();
            let mut openai = harness.openai.clone();
            let mut google = harness.google.clone();
            if !harness.explicit_credentials {
                anthropic = anthropic.or_else(default_anthropic_endpoint);
                openai = openai.or_else(default_openai_endpoint);
                google = google.or_else(default_google_endpoint);
            }
            let sender = match harness.sender.clone() {
                Some(sender) => Some(sender),
                None => native_sender().ok(),
            };
            let anthropic_sender = harness.anthropic_sender.clone().or_else(|| sender.clone());
            let google_sender = harness.google_sender.clone().or_else(|| sender.clone());

            let append_system_prompt = harness
                .instructions
                .clone()
                .or_else(|| settings.instructions.as_deref().map(str::to_owned));
            let initial_template =
                (!crate::sim::mutated(crate::sim::Mutation::ResumeRebuildsPrefix))
                    .then(|| {
                        initial_fold
                            .as_ref()
                            .and_then(|folded| folded.state().template.clone())
                            .or_else(|| {
                                checkpoint_payload
                                    .as_ref()
                                    .and_then(|payload| payload.template.clone())
                            })
                    })
                    .flatten();
            let (restored_cache_retention, initial_last_request_unix_ms) =
                if crate::sim::mutated(crate::sim::Mutation::ResumeDropsOneHourCache) {
                    (None, 0)
                } else if let Some(folded) = initial_fold.as_ref().filter(|fold| fold.seq() != 0) {
                    (
                        folded.state().resolved_cache_retention(),
                        folded.state().last_request_unix_ms,
                    )
                } else if let Some(payload) = checkpoint_payload.as_ref() {
                    (
                        payload.resolved_cache_retention(),
                        payload.last_request_unix_ms,
                    )
                } else {
                    (None, 0)
                };
            let is_subagent = lineage.depth > 0 && lineage.origin == Origin::Subagent;
            let cache_retention = if is_subagent {
                if crate::sim::mutated(crate::sim::Mutation::SubagentPromotesOneHourCache) {
                    CacheRetention::Long
                } else {
                    restored_cache_retention.unwrap_or(CacheRetention::Short)
                }
            } else {
                harness
                    .cache_retention
                    .or(restored_cache_retention)
                    .unwrap_or(CacheRetention::Short)
            };
            let (initial_last_input_tokens, initial_last_est_tokens) =
                if let Some(folded) = initial_fold.as_ref().filter(|fold| fold.seq() != 0) {
                    (
                        folded.state().last_input_tokens,
                        folded.state().last_est_tokens,
                    )
                } else if let Some(payload) = checkpoint_payload.as_ref() {
                    (payload.last_input_tokens, payload.last_est_tokens)
                } else {
                    (0, 0)
                };
            let initial_steps = initial_fold
                .as_ref()
                .filter(|fold| fold.seq() != 0)
                .map(|fold| fold.state().steps)
                .or_else(|| checkpoint_payload.as_ref().map(|payload| payload.steps))
                .unwrap_or_default();
            let initial_completed = checkpoint_payload
                .as_ref()
                .filter(|_| fact_log.is_none())
                .and_then(|payload| payload.completed.clone());
            let empty_fact_log =
                fact_log.is_some() && initial_fold.as_ref().is_some_and(|fold| fold.seq() == 0);
            let driver = Driver::new(DriverConfig {
                transient: harness.transient,
                session_context,
                initial_completed,
                initial_steps,
                session_id,
                lineage: lineage.clone(),
                events: backend_runtime.events(),
                workspace: selected_tools.replacement_workspace().map_or_else(
                    || workspace.to_path_buf(),
                    |(directory, _)| PathBuf::from(directory),
                ),
                model,
                thinking,
                stopped,
                max_output_tokens: harness.max_output_tokens,
                context_window: harness.context_window_tokens,
                auto_compact_window: harness.auto_compact_window_tokens,
                headless: harness.headless,
                deadline: harness.deadline,
                append_system_prompt,
                context_files: harness.context_files.clone(),
                anthropic,
                anthropic_sender,
                openai,
                google,
                google_sender,
                provider_override: harness.provider_override,
                sender,
                runtime: tool_runtime,
                handle,
                durable,
                fact_log,
                initial_fold,
                initial_messages,
                initial_template,
                cache_retention,
                initial_last_request_unix_ms,
                initial_last_input_tokens,
                initial_last_est_tokens,
            });

            if empty_fact_log {
                driver.inner.start_history(checkpoint_payload).await?;
            }
            factory
                .owner
                .set(Arc::downgrade(&driver.inner))
                .map_err(|_| NanocodeError::AgentStopped)?;
            if forking && !empty_fact_log {
                driver.inner.persist_checkpoint().await?;
            }
            let agent = backend_runtime.with_lineage(lineage).bind(driver);
            Ok((agent, events))
        })
    }
}
