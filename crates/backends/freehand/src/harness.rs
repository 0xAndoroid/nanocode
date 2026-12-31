use crate::driver::{DriverConfig, Inner};
use crate::durability::{FAMILY, FreehandCheckpoint, FreehandCheckpointFormat};
use crate::extract::FreehandExtract;
use crate::fold::FreehandFold;
use crate::lifecycle::Driver;
use crate::meter::Spend;
use crate::tools::{HAND_TOOLS, local_tools};
use crate::wire::{Endpoints, Wire};
use nanocode_agent_config::HarnessRequest;
use nanocode_agent_config::configuration::{
    AgentResult, BuiltinFormats, HostServices, RuntimeBackend, RuntimeRequest, Settings,
};
use nanocode_agent_core::{
    Agent, AgentHandle, BackendId, ForkRequest, HarnessFamily, Lineage, ModelSelection,
    NanocodeError, Origin, Result, SessionCheckpoint, SpawnOptions, Thinking, UsdAmount,
    backend::{AgentFactory, BackendFuture, BackendRuntime, ChildJournal},
    events::AgentEvents,
};
use nanocode_durability::facts::{FactLog, Folded, fold_facts};
use nanocode_durability::{
    CheckpointFormat, DurableOwner, DurableSession, SharedStore, agent_error,
};
use nanocode_http::layer::Sender;
use nanocode_model_wire::anthropic::AnthropicEndpoint;
use nanocode_model_wire::google::GoogleEndpoint;
use nanocode_model_wire::openai::OpenAiEndpoint;
use nanocode_model_wire::types::CacheRetention;
use nanocode_process_contracts::ShellExecutor;
use nanocode_tool_host::deadline::Deadline;
use nanocode_tool_host::runtime::ToolRuntime;
use nanocode_tool_host::{ToolExposure, Tools};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const DEFAULT_MODEL: &str = "gpt-6-astra";
const DIRECTORY: &str = "/tmp/freehand";
#[cfg(not(target_family = "wasm"))]
const CONNECT_TIMEOUT_SECS: u64 = 30;
#[cfg(not(target_family = "wasm"))]
const READ_TIMEOUT_SECS: u64 = 600;

struct UnsupportedFactory;

impl AgentFactory for UnsupportedFactory {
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

    fn fork(
        &self,
        _parent: AgentHandle,
        _request: ForkRequest,
    ) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        Box::pin(async { Err(NanocodeError::UnsupportedCapability { capability: "fork" }) })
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
        .connect_timeout(std::time::Duration::from_secs(CONNECT_TIMEOUT_SECS))
        .read_timeout(std::time::Duration::from_secs(READ_TIMEOUT_SECS))
        .build()
        .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
    Ok(Arc::new(NativeSender(http)))
}

#[cfg(target_family = "wasm")]
pub fn native_sender() -> Result<Arc<dyn Sender>> {
    Err(NanocodeError::InvalidRequest(
        "the freehand harness on wasm needs a host sender: FreehandHarness::sender".into(),
    ))
}

#[cfg(not(target_family = "wasm"))]
fn variable(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
}

#[cfg(not(target_family = "wasm"))]
fn environment_endpoints() -> Endpoints {
    let anthropic = variable("ANTHROPIC_API_KEY").map(|key| {
        let endpoint = AnthropicEndpoint::default();
        AnthropicEndpoint {
            base_url: variable("ANTHROPIC_BASE_URL").unwrap_or(endpoint.base_url),
            api_key: Some(key),
            subscription: false,
        }
    });
    let openai = variable("OPENAI_API_KEY").map(|key| {
        let endpoint = OpenAiEndpoint::default();
        OpenAiEndpoint {
            base_url: variable("OPENAI_BASE_URL").unwrap_or(endpoint.base_url),
            api_key: Some(key),
            subscription: false,
            model_prefix: None,
            provider_routing: None,
        }
    });
    Endpoints {
        anthropic,
        openai,
        google: GoogleEndpoint::from_env(),
        ..Endpoints::default()
    }
}

#[cfg(target_family = "wasm")]
fn environment_endpoints() -> Endpoints {
    Endpoints::default()
}

#[cfg(not(target_family = "wasm"))]
fn default_shell(services: &dyn HostServices) -> Result<Arc<dyn ShellExecutor>> {
    Ok(services.process_executors().shell(Vec::new()))
}

#[cfg(target_family = "wasm")]
fn default_shell(_services: &dyn HostServices) -> Result<Arc<dyn ShellExecutor>> {
    Err(NanocodeError::InvalidRequest(
        "the freehand harness on wasm needs its tools from the host: freehand::host_tools".into(),
    ))
}

type Route = Arc<dyn Fn(&HarnessRequest) -> Result<Option<FreehandHarness>> + Send + Sync>;

#[derive(Clone, Default)]
pub struct FreehandHarness {
    endpoints: Endpoints,
    route: Option<Route>,
    workspace: Option<Arc<Path>>,
    directory: Option<Arc<Path>>,
    tools: Option<Tools>,
    instructions: Option<String>,
    max_output_tokens: Option<u32>,
    context_window_tokens: Option<u64>,
    auto_compact_window_tokens: Option<u64>,
    headless: bool,
    cache_retention: Option<CacheRetention>,
    deadline: Option<Deadline>,
    spend: Option<Arc<dyn Spend>>,
    spend_cap: Option<UsdAmount>,
}

impl FreehandHarness {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn selection(model: impl Into<String>) -> ModelSelection {
        ModelSelection::new(HarnessFamily::new(FAMILY), model)
    }

    #[must_use]
    pub fn anthropic(mut self, endpoint: AnthropicEndpoint) -> Self {
        self.endpoints.anthropic = Some(endpoint);
        self
    }

    #[must_use]
    pub fn anthropic_sender(mut self, sender: Arc<dyn Sender>) -> Self {
        self.endpoints.anthropic_sender = Some(sender);
        self
    }

    #[must_use]
    pub fn openai(mut self, endpoint: OpenAiEndpoint) -> Self {
        self.endpoints.openai = Some(endpoint);
        self
    }

    #[must_use]
    pub fn google(mut self, endpoint: GoogleEndpoint) -> Self {
        self.endpoints.google = Some(endpoint);
        self
    }

    #[must_use]
    pub fn google_sender(mut self, sender: Arc<dyn Sender>) -> Self {
        self.endpoints.google_sender = Some(sender);
        self
    }

    #[must_use]
    pub fn sender(mut self, sender: Arc<dyn Sender>) -> Self {
        self.endpoints.sender = Some(sender);
        self
    }

    #[must_use]
    pub fn route(
        mut self,
        route: impl Fn(&HarnessRequest) -> Result<Option<Self>> + Send + Sync + 'static,
    ) -> Self {
        self.route = Some(Arc::new(route));
        self
    }

    #[must_use]
    pub fn workspace(mut self, workspace: impl Into<PathBuf>) -> Self {
        self.workspace = Some(Arc::from(workspace.into()));
        self
    }

    #[must_use]
    pub fn directory(mut self, directory: impl Into<PathBuf>) -> Self {
        self.directory = Some(Arc::from(directory.into()));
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

    #[must_use]
    pub fn spend(mut self, spend: Arc<dyn Spend>) -> Self {
        self.spend = Some(spend);
        self
    }

    #[must_use]
    pub const fn spend_cap(mut self, cap: UsdAmount) -> Self {
        self.spend_cap = Some(cap);
        self
    }

    fn resolved_endpoints(&self) -> Endpoints {
        let configured = &self.endpoints;
        let explicit = configured.anthropic.is_some()
            || configured.openai.is_some()
            || configured.google.is_some();
        let mut endpoints = if explicit {
            configured.clone()
        } else {
            let found = environment_endpoints();
            Endpoints {
                anthropic: found.anthropic,
                openai: found.openai,
                google: found.google,
                ..configured.clone()
            }
        };
        if endpoints.sender.is_none() {
            endpoints.sender = native_sender().ok();
        }
        endpoints
    }

    fn selected_tools(
        &self,
        settings: &Settings,
        services: &dyn HostServices,
        handle: &AgentHandle,
        workspace: &Path,
    ) -> Result<Tools> {
        let invalid = |error: nanocode_tool_host::ToolsBuildError| {
            NanocodeError::InvalidRequest(error.to_string())
        };
        if let Some(tools) = &self.tools {
            return Ok(tools.clone());
        }
        if let Some(tools) = settings.tools.as_ref() {
            return tools.materialize(handle.clone()).map_err(invalid);
        }
        local_tools(workspace.to_path_buf(), default_shell(services)?).map_err(invalid)
    }

    async fn driver(self, request: RuntimeRequest) -> AgentResult {
        let RuntimeRequest {
            request: mut spec,
            settings,
            defaults,
            workspace,
            services,
            ..
        } = request;
        let settings = settings.or(&defaults);
        let model = spec.model.clone();
        let session_id = spec
            .durable_state
            .as_ref()
            .map(|state| state.state_id().to_owned())
            .or_else(|| spec.options.session_id.clone())
            .unwrap_or_else(|| format!("{FAMILY}-{}", nanocode_platform::uuid_v4()));
        let workspace = self.workspace.clone().unwrap_or(workspace);
        let workspace = spec
            .spawn_factory
            .working_directory(&session_id)?
            .map_or(workspace, Arc::from);
        let endpoints = self.resolved_endpoints();
        let wire = Wire::choose(model.as_str(), &endpoints)?;

        let mut opened = Opened::open(spec.durable_state.take()).await?;
        opened.restore(spec.checkpoint.as_ref())?;

        let lineage = lineage(&spec, &session_id);
        let (backend_runtime, events) = BackendRuntime::new(session_id.clone());
        let handle = AgentHandle::new(
            session_id.clone(),
            model.clone(),
            Arc::new(UnsupportedFactory),
        )
        .with_root_session_id(lineage.root_session_id.clone())
        .with_origin(lineage.origin)
        .with_spawn_factory(spec.spawn_factory.clone())
        .with_child_journal(opened.journal);
        let selected = self.selected_tools(&settings, services.as_ref(), &handle, &workspace)?;
        let selected = prepared(services.as_ref(), &handle, selected, opened.store)?;
        let runtime = ToolRuntime::new_with_tools(
            workspace.to_path_buf(),
            Vec::new(),
            &selected,
            services.session_context(),
        );
        let folded = opened.initial.state();
        let wire = folded
            .template
            .as_ref()
            .map_or(wire, |template| template.wire.clone());
        let thinking = folded.thinking.unwrap_or(spec.thinking);
        let directory = session_directory(self.directory.as_deref(), &session_id);
        let driver = Driver::new(Inner::new(DriverConfig {
            directory,
            session_id,
            lineage: lineage.clone(),
            workspace: workspace.to_path_buf(),
            model,
            thinking,
            endpoints,
            wire,
            instructions: self
                .instructions
                .or_else(|| settings.instructions.as_deref().map(str::to_owned)),
            max_output_tokens: self.max_output_tokens,
            window: self
                .auto_compact_window_tokens
                .or(self.context_window_tokens),
            cache_retention: self.cache_retention.unwrap_or_default(),
            headless: self.headless,
            deadline: self.deadline,
            spend: self.spend,
            spend_cap: self.spend_cap,
            runtime,
            handle,
            durable: opened.owner,
            fact_log: opened.log,
            initial: opened.initial,
        }));
        Ok((backend_runtime.with_lineage(lineage).bind(driver), events))
    }
}

fn session_directory(base: Option<&Path>, session_id: &str) -> String {
    let name: String = session_id
        .chars()
        .map(|character| match character {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '_' => character,
            _ => '_',
        })
        .collect();
    base.unwrap_or_else(|| Path::new(DIRECTORY))
        .join(name)
        .to_string_lossy()
        .into_owned()
}

fn prepared(
    services: &dyn HostServices,
    handle: &AgentHandle,
    tools: Tools,
    store: Option<SharedStore>,
) -> Result<Tools> {
    let tools = services
        .prepare_tools(handle, tools, store)
        .and_then(|tools| {
            tools
                .into_builder()
                .exposure(ToolExposure::DirectOnly)
                .build()
        })
        .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
    Ok(tools
        .for_session(&handle.session_environment())
        .for_backend(handle.session_id(), FAMILY))
}

#[derive(Default)]
struct Opened {
    owner: Option<Arc<DurableOwner>>,
    journal: Option<ChildJournal>,
    store: Option<SharedStore>,
    log: Option<Arc<dyn FactLog>>,
    initial: Folded<FreehandFold>,
}

impl Opened {
    async fn open(state: Option<DurableSession>) -> Result<Self> {
        let Some(state) = state else {
            return Ok(Self::default());
        };
        let mut opened = Self {
            journal: Some(state.child_journal()),
            store: Some(state.shared_store()),
            log: state.facts(),
            ..Self::default()
        };
        if let Some(log) = &opened.log {
            opened.initial = fold_facts::<FreehandFold>(log.as_ref())
                .await
                .map_err(|error| agent_error(error.into()))?;
            if state.facts_only() {
                return Ok(opened);
            }
        }
        let (owner, checkpoint) = state.acquire_agent().await.map_err(agent_error)?;
        opened.owner = Some(Arc::new(owner));
        if let Some(checkpoint) = checkpoint
            && opened.is_fresh()
        {
            let checkpoint = checkpoint
                .decode::<FreehandCheckpoint>()
                .map_err(agent_error)?;
            *opened.initial.state_mut() = checkpoint.state;
        }
        Ok(opened)
    }

    const fn is_fresh(&self) -> bool {
        self.initial.state().template.is_none()
    }

    fn restore(&mut self, checkpoint: Option<&SessionCheckpoint>) -> Result<()> {
        let Some(checkpoint) = checkpoint.filter(|_| self.is_fresh()) else {
            return Ok(());
        };
        let checkpoint = checkpoint
            .payload()
            .decode::<FreehandCheckpoint>()
            .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))?;
        *self.initial.state_mut() = checkpoint.state;
        Ok(())
    }
}

fn lineage(spec: &HarnessRequest, session_id: &str) -> Lineage {
    if let Some(checkpoint) = &spec.checkpoint {
        return checkpoint.lineage().clone();
    }
    match &spec.parent {
        Some(parent) => Lineage::new(
            parent.root_session_id(),
            Some(parent.session_id().to_owned()),
            Origin::Subagent,
            1,
        ),
        None => Lineage::root(session_id.to_owned()),
    }
}

impl BuiltinFormats for FreehandHarness {
    fn builtin_formats() -> Vec<Arc<dyn CheckpointFormat>> {
        vec![Arc::new(FreehandCheckpointFormat)]
    }

    fn gate_extracts() -> Vec<(BackendId, Arc<dyn nanocode_gates::Extract>)> {
        vec![(
            BackendId::new(FAMILY),
            Arc::new(FreehandExtract::new(
                HAND_TOOLS.iter().map(|name| (*name).to_owned()).collect(),
            )),
        )]
    }
}

impl RuntimeBackend for FreehandHarness {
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
                "a freehand model identifier must not be empty".into(),
            ));
        }
        Ok(())
    }

    fn checkpoint_format(&self) -> Option<Arc<dyn CheckpointFormat>> {
        Some(Arc::new(FreehandCheckpointFormat))
    }

    fn gate_extract(&self, tools: Vec<String>) -> Option<Arc<dyn nanocode_gates::Extract>> {
        Some(Arc::new(FreehandExtract::new(tools)))
    }

    fn build(&self, request: RuntimeRequest) -> BackendFuture<AgentResult> {
        let harness = self.clone();
        Box::pin(async move {
            let routed = match &harness.route {
                Some(route) => route(&request.request)?,
                None => None,
            };
            routed.unwrap_or(harness).driver(request).await
        })
    }
}
