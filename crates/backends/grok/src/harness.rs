use crate::compaction::CompactionStrategy;
use crate::driver::{DriverConfig, Inner};
use crate::durability::{FAMILY, GrokCheckpoint, GrokCheckpointFormat};
use crate::extract::GrokExtract;
use crate::fold::GrokFold;
use crate::lifecycle::Driver;
use crate::nanotools::NanoTools;
use crate::sim::{Mutation, mutated};
use crate::tools::{ClientMedia, HAND_TOOLS, local_tools};
use nanocode_agent_config::HarnessRequest;
use nanocode_agent_config::configuration::{
    AgentResult, AssembleTools, BuiltinFormats, HostServices, RuntimeBackend, RuntimeRequest,
    Settings, assemble_tools, child_lineage, routed_handle,
};
use nanocode_agent_core::{
    AgentHandle, BackendId, HarnessFamily, ModelSelection, NanocodeError, Result,
    SessionCheckpoint, Thinking,
    backend::{BackendFuture, BackendRuntime, ChildJournal},
};
use nanocode_backend_grok_client::{
    Client, DEFAULT_BASE_URL, Endpoint, HostedTool, RetryPolicy, model_spec, normalize_model_id,
};
use nanocode_backend_grok_tools::{Engine, LocalFiles};
use nanocode_durability::facts::{FactLog, Folded, fold_facts};
use nanocode_durability::{
    CheckpointFormat, DurableOwner, DurableSession, SharedStore, agent_error,
};
use nanocode_http::layer::Sender;
use nanocode_process_contracts::{FileHost, ShellExecutor};
use nanocode_sync::Atom;
use nanocode_tool_host::Tools;
use nanocode_tool_host::deadline::Deadline;
use nanocode_tool_host::embedded::CodeModeHost;
use nanocode_tool_host::runtime::ToolRuntime;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

pub const DEFAULT_MODEL: &str = nanocode_backend_grok_client::DEFAULT_MODEL;

pub fn native_sender() -> Result<Arc<dyn Sender>> {
    nanocode_backend_grok_client::native_sender()
        .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))
}

#[cfg(not(target_family = "wasm"))]
fn variable(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
}

#[cfg(not(target_family = "wasm"))]
fn environment_endpoint() -> Endpoint {
    let base_url = variable("XAI_BASE_URL")
        .or_else(|| variable("GROK_BASE_URL"))
        .or_else(|| variable("XAI_RESPONSES_URL"))
        .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned());
    let api_key = variable("XAI_API_KEY").or_else(|| variable("GROK_API_KEY"));
    Endpoint { base_url, api_key }
}

#[cfg(target_family = "wasm")]
fn environment_endpoint() -> Endpoint {
    Endpoint::default()
}

#[cfg(not(target_family = "wasm"))]
fn default_shell(services: &dyn HostServices) -> Result<Arc<dyn ShellExecutor>> {
    Ok(services.process_executors().shell(Vec::new()))
}

#[cfg(target_family = "wasm")]
fn default_shell(_services: &dyn HostServices) -> Result<Arc<dyn ShellExecutor>> {
    Err(NanocodeError::InvalidRequest(
        "the grok harness on wasm needs its tools from the host: grok::host_tools".into(),
    ))
}

type Route = Arc<dyn Fn(&HarnessRequest) -> Result<Option<GrokHarness>> + Send + Sync>;
type Direct = Arc<dyn Fn(&HarnessRequest) -> bool + Send + Sync>;

#[derive(Clone)]
pub struct GrokHarness {
    endpoint: Option<Endpoint>,
    sender: Option<Arc<dyn Sender>>,
    retry: Option<RetryPolicy>,
    route: Option<Route>,
    workspace: Option<Arc<Path>>,
    files: Option<Arc<dyn FileHost>>,
    shell: Option<Arc<dyn ShellExecutor>>,
    code_mode_host: Option<Arc<dyn CodeModeHost>>,
    tools: Option<Tools>,
    instructions: Option<String>,
    max_output_tokens: Option<u32>,
    context_window_tokens: Option<u64>,
    auto_compact_token_limit: Option<u64>,
    compaction_strategy: CompactionStrategy,
    hosted_tools: Vec<HostedTool>,
    headless: bool,
    deadline: Option<Deadline>,
    direct_tools_for: Option<Direct>,
    direct_subagents: bool,
    media_tools: bool,
}

impl Default for GrokHarness {
    fn default() -> Self {
        Self {
            endpoint: None,
            sender: None,
            retry: None,
            route: None,
            workspace: None,
            files: None,
            shell: None,
            code_mode_host: None,
            tools: None,
            instructions: None,
            max_output_tokens: None,
            context_window_tokens: None,
            auto_compact_token_limit: None,
            compaction_strategy: CompactionStrategy::default(),
            hosted_tools: Vec::new(),
            headless: false,
            deadline: None,
            direct_tools_for: None,
            direct_subagents: false,
            media_tools: true,
        }
    }
}

impl GrokHarness {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn selection(model: impl Into<String>) -> ModelSelection {
        let normalized = normalize_model_id(&model.into());
        ModelSelection::new(HarnessFamily::new(FAMILY), normalized)
    }

    #[must_use]
    pub fn endpoint(mut self, endpoint: Endpoint) -> Self {
        self.endpoint = Some(endpoint);
        self
    }

    #[must_use]
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        let mut endpoint = self.endpoint.unwrap_or_else(environment_endpoint);
        endpoint.base_url = base_url.into();
        self.endpoint = Some(endpoint);
        self
    }

    #[must_use]
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        let mut endpoint = self.endpoint.unwrap_or_else(environment_endpoint);
        endpoint.api_key = Some(api_key.into());
        self.endpoint = Some(endpoint);
        self
    }

    #[must_use]
    pub fn sender(mut self, sender: Arc<dyn Sender>) -> Self {
        self.sender = Some(sender);
        self
    }

    #[must_use]
    pub const fn retry(mut self, retry: RetryPolicy) -> Self {
        self.retry = Some(retry);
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
    pub fn files(mut self, files: Arc<dyn FileHost>) -> Self {
        self.files = Some(files);
        self
    }

    #[must_use]
    pub fn shell(mut self, shell: Arc<dyn ShellExecutor>) -> Self {
        self.shell = Some(shell);
        self
    }

    #[must_use]
    pub fn code_mode_host(mut self, host: Arc<dyn CodeModeHost>) -> Self {
        self.code_mode_host = Some(host);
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
    pub const fn context_window_tokens(mut self, tokens: u64) -> Self {
        self.context_window_tokens = Some(tokens);
        self
    }

    #[must_use]
    pub const fn auto_compact_token_limit(mut self, tokens: Option<u64>) -> Self {
        self.auto_compact_token_limit = tokens;
        self
    }

    #[must_use]
    pub const fn compaction_strategy(mut self, strategy: CompactionStrategy) -> Self {
        self.compaction_strategy = strategy;
        self
    }

    #[must_use]
    pub fn hosted_tools(mut self, tools: Vec<HostedTool>) -> Self {
        self.hosted_tools = tools;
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
    pub fn direct_tools_for<F>(mut self, direct_tools_for: F) -> Self
    where
        F: Fn(&HarnessRequest) -> bool + Send + Sync + 'static,
    {
        self.direct_tools_for = Some(Arc::new(direct_tools_for));
        self
    }

    #[must_use]
    pub const fn direct_subagents(mut self, enabled: bool) -> Self {
        self.direct_subagents = enabled;
        self
    }

    #[must_use]
    pub const fn media_tools(mut self, enabled: bool) -> Self {
        self.media_tools = enabled;
        self
    }

    fn resolved_client(&self) -> Result<Client> {
        let endpoint = self.endpoint.clone().unwrap_or_else(environment_endpoint);
        let sender = match &self.sender {
            Some(sender) => Arc::clone(sender),
            None => native_sender()?,
        };
        let mut client = Client::new(endpoint, sender);
        if let Some(retry) = self.retry {
            client = client.with_retry(retry);
        }
        Ok(client)
    }

    fn selected_tools(
        &self,
        settings: &Settings,
        handle: &AgentHandle,
        engine: &Engine,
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
        let tools = local_tools(engine.clone()).map_err(invalid)?;
        Ok(match &self.code_mode_host {
            Some(host) => tools.code_mode_host(Arc::clone(host)),
            None => tools,
        })
    }

    async fn driver(self, request: RuntimeRequest) -> AgentResult {
        let RuntimeRequest {
            request: mut spec,
            settings,
            defaults,
            workspace,
            subagents,
            services,
        } = request;
        let settings = settings.or(&defaults);
        let model = Self::selection(spec.model.as_str());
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
        let client = self.resolved_client()?;

        let lineage = child_lineage(&spec, &session_id);
        let mut opened = Opened::open(spec.durable_state.take()).await?;
        opened.restore(spec.checkpoint.as_ref())?;

        let folded_thinking = opened.initial.state().thinking.unwrap_or(spec.thinking);
        let thinking = Arc::new(Atom::new(folded_thinking));
        let stopped = Arc::new(AtomicBool::new(false));
        let (backend_runtime, events) = BackendRuntime::new(session_id.clone());
        let handle = routed_handle(
            &spec,
            session_id.clone(),
            model.clone(),
            &lineage,
            Arc::clone(&thinking),
            Arc::clone(&stopped),
            opened.journal,
        );

        let shell = match &self.shell {
            Some(shell) => Arc::clone(shell),
            None => default_shell(services.as_ref())?,
        };
        let files = self.files.clone().unwrap_or_else(|| Arc::new(LocalFiles));
        let mut engine = Engine::new(shell, files, workspace.to_path_buf())
            .with_todos(opened.initial.state().todos.clone());
        if self.media_tools {
            engine = engine.with_media(Arc::new(ClientMedia::new(
                client.clone(),
                session_id.clone(),
            )));
        }
        let direct = self
            .direct_tools_for
            .as_ref()
            .is_some_and(|direct_tools_for| direct_tools_for(&spec))
            || mutated(Mutation::CodeModeDisabled);
        let selected = self.selected_tools(&settings, &handle, &engine)?;
        let selected = assemble_tools(AssembleTools {
            family: FAMILY,
            handle: &handle,
            spec: &spec,
            settings: &settings,
            services: services.as_ref(),
            subagents: subagents.as_ref(),
            store: opened.store,
            tools: selected,
            direct,
            direct_subagents: self.direct_subagents,
            include_providers: true,
        })
        .await?;
        let runtime = ToolRuntime::new_with_tools(
            workspace.to_path_buf(),
            Vec::new(),
            &selected,
            services.session_context(),
        );
        let nano = NanoTools::new(runtime, &selected, &session_id);

        let driver = Driver::new(Inner::new(DriverConfig {
            session_id,
            lineage: lineage.clone(),
            workspace: workspace.to_path_buf(),
            model,
            thinking,
            stopped,
            client,
            instructions: self
                .instructions
                .or_else(|| settings.instructions.as_deref().map(str::to_owned)),
            max_output_tokens: self.max_output_tokens,
            context_window_tokens: self.context_window_tokens,
            auto_compact_token_limit: self.auto_compact_token_limit,
            compaction_strategy: self.compaction_strategy,
            hosted_tools: self.hosted_tools,
            headless: self.headless,
            deadline: self.deadline,
            engine,
            nano,
            handle,
            durable: opened.owner,
            fact_log: opened.log,
            initial: opened.initial,
        }));
        Ok((backend_runtime.with_lineage(lineage).bind(driver), events))
    }
}

#[derive(Default)]
struct Opened {
    owner: Option<Arc<DurableOwner>>,
    journal: Option<ChildJournal>,
    store: Option<SharedStore>,
    log: Option<Arc<dyn FactLog>>,
    initial: Folded<GrokFold>,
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
            opened.initial = fold_facts::<GrokFold>(log.as_ref())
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
            let checkpoint = checkpoint.decode::<GrokCheckpoint>().map_err(agent_error)?;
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
            .decode::<GrokCheckpoint>()
            .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))?;
        *self.initial.state_mut() = checkpoint.state;
        Ok(())
    }
}

impl BuiltinFormats for GrokHarness {
    fn builtin_formats() -> Vec<Arc<dyn CheckpointFormat>> {
        vec![Arc::new(GrokCheckpointFormat)]
    }

    fn gate_extracts() -> Vec<(BackendId, Arc<dyn nanocode_gates::Extract>)> {
        vec![(
            BackendId::new(FAMILY),
            Arc::new(GrokExtract::new(
                HAND_TOOLS.iter().map(|name| (*name).to_owned()).collect(),
            )),
        )]
    }
}

impl RuntimeBackend for GrokHarness {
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
        Some(model_spec(DEFAULT_MODEL).default_thinking)
    }

    fn validate_model(&self, model: &str) -> Result<()> {
        if model.trim().is_empty() {
            return Err(NanocodeError::InvalidRequest(
                "a grok model identifier must not be empty".into(),
            ));
        }
        Ok(())
    }

    fn checkpoint_format(&self) -> Option<Arc<dyn CheckpointFormat>> {
        Some(Arc::new(GrokCheckpointFormat))
    }

    fn gate_extract(&self, tools: Vec<String>) -> Option<Arc<dyn nanocode_gates::Extract>> {
        Some(Arc::new(GrokExtract::new(tools)))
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
