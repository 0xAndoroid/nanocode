use crate::claude_tools::ToolSurface;
use crate::{ClaudeBuilder, ClaudeClient};
use nanocode_agent_config::{
    HarnessRequest,
    configuration::{AgentResult, AgentTools, RuntimeBackend, RuntimeRequest, Settings},
};
use nanocode_agent_core::{
    AgentHandle, BackendId, HarnessFamily, ModelSelection, NanocodeError, Result,
    backend::BackendFuture,
};
#[cfg(target_family = "wasm")]
use std::path::PathBuf;
use std::sync::Arc;
type Hook = Arc<dyn Fn(&HarnessRequest, ClaudeBuilder) -> Result<ClaudeBuilder> + Send + Sync>;
type Route = Arc<dyn Fn(&HarnessRequest) -> Option<ClaudeClient> + Send + Sync>;
type Direct = Arc<dyn Fn(&HarnessRequest) -> bool + Send + Sync>;

#[derive(Clone)]
pub struct ClaudeHarness {
    client: ClaudeClient,
    settings: Settings,
    configure: Option<Hook>,
    client_for: Option<Route>,
    direct_tools_for: Option<(Direct, ToolSurface)>,
    direct_subagents: bool,
    headless: bool,
    host_reinvokes_root: bool,
    codesign: bool,
    deadline: Option<crate::Deadline>,
}
impl ClaudeHarness {
    #[must_use]
    pub fn new(client: ClaudeClient) -> Self {
        Self {
            client,
            settings: Settings::default(),
            configure: None,
            client_for: None,
            direct_tools_for: None,
            direct_subagents: false,
            headless: false,
            host_reinvokes_root: false,
            codesign: true,
            deadline: None,
        }
    }

    #[must_use]
    pub const fn headless(mut self, headless: bool) -> Self {
        self.headless = headless;
        self
    }

    #[must_use]
    pub const fn host_reinvokes_root(mut self, reinvokes: bool) -> Self {
        self.host_reinvokes_root = reinvokes;
        self
    }

    #[must_use]
    pub const fn codesign(mut self, codesign: bool) -> Self {
        self.codesign = codesign;
        self
    }

    #[must_use]
    pub fn instructions(mut self, instructions: impl Into<Arc<str>>) -> Self {
        self.settings.instructions = Some(instructions.into());
        self
    }

    #[must_use]
    pub fn tools(mut self, tools: nanocode_tool_host::Tools) -> Self {
        self.settings.tools = Some(AgentTools::Shared(tools));
        self
    }
    #[must_use]
    pub fn tools_factory<F>(mut self, factory: F) -> Self
    where
        F: Fn(
                AgentHandle,
            ) -> std::result::Result<
                nanocode_tool_host::Tools,
                nanocode_tool_host::ToolsBuildError,
            > + Send
            + Sync
            + 'static,
    {
        self.settings.tools = Some(AgentTools::PerAgent(Arc::new(factory)));
        self
    }

    #[must_use]
    pub fn configure<F>(self, configure: F) -> Self
    where
        F: Fn(ClaudeBuilder) -> Result<ClaudeBuilder> + Send + Sync + 'static,
    {
        self.configure_for(move |_, builder| configure(builder))
    }

    #[must_use]
    pub fn configure_for<F>(mut self, configure: F) -> Self
    where
        F: Fn(&HarnessRequest, ClaudeBuilder) -> Result<ClaudeBuilder> + Send + Sync + 'static,
    {
        self.configure = Some(Arc::new(configure));
        self
    }

    #[must_use]
    pub fn client_for<F>(mut self, client_for: F) -> Self
    where
        F: Fn(&HarnessRequest) -> Option<ClaudeClient> + Send + Sync + 'static,
    {
        self.client_for = Some(Arc::new(client_for));
        self
    }

    #[must_use]
    pub fn direct_tools_for<F>(mut self, direct_tools_for: F) -> Self
    where
        F: Fn(&HarnessRequest) -> bool + Send + Sync + 'static,
    {
        self.direct_tools_for = Some((Arc::new(direct_tools_for), ToolSurface::Direct));
        self
    }

    #[must_use]
    pub fn direct_tools_with_code_fallback_for<F>(mut self, direct_tools_for: F) -> Self
    where
        F: Fn(&HarnessRequest) -> bool + Send + Sync + 'static,
    {
        self.direct_tools_for = Some((
            Arc::new(direct_tools_for),
            ToolSurface::DirectWithCodeFallback,
        ));
        self
    }

    #[must_use]
    pub const fn direct_subagents(mut self, enabled: bool) -> Self {
        self.direct_subagents = enabled;
        self
    }

    #[must_use]
    pub const fn deadline(mut self, deadline: crate::Deadline) -> Self {
        self.deadline = Some(deadline);
        self
    }
}
impl From<ClaudeClient> for ClaudeHarness {
    fn from(client: ClaudeClient) -> Self {
        Self::new(client)
    }
}

impl RuntimeBackend for ClaudeHarness {
    fn is_harness(&self) -> bool {
        true
    }
    fn id(&self) -> BackendId {
        BackendId::new("claude")
    }
    fn default_model(&self) -> ModelSelection {
        HarnessFamily::Claude.default_model()
    }
    fn validate_model(&self, model: &str) -> Result<()> {
        ModelSelection::new(self.id(), model).validate()
    }
    fn checkpoint_format(&self) -> Option<Arc<dyn crate::durability_rt::CheckpointFormat>> {
        Some(Arc::new(crate::durability::ClaudeCheckpointFormat))
    }
    fn gate_extract(&self, tools: Vec<String>) -> Option<Arc<dyn nanocode_gates::Extract>> {
        Some(Arc::new(crate::durability::ClaudeExtract::new(tools)))
    }
    fn build(&self, request: RuntimeRequest) -> BackendFuture<AgentResult> {
        let RuntimeRequest {
            request: spec,
            settings,
            defaults,
            workspace,
            subagents,
            services,
        } = request;
        let client = self
            .client_for
            .as_ref()
            .and_then(|client_for| client_for(&spec))
            .unwrap_or_else(|| self.client.clone());
        let settings = settings.or(&self.settings.clone().or(&defaults));
        let configure = self.configure.clone();
        let python_only = services.session_context().settings.python_only == Some(true)
            && !crate::sim::mutated(crate::sim::Mutation::PythonOnlyOffersDirect);
        let surface = self
            .direct_tools_for
            .as_ref()
            .filter(|(route, _)| !python_only && route(&spec))
            .map_or(ToolSurface::CodeMode, |(_, surface)| *surface);
        let direct = surface == ToolSurface::Direct;
        let direct_subagents = self.direct_subagents;
        let deadline = self.deadline;
        let headless = self.headless;
        let mode = crate::claude_tools::InstallMode {
            headless,
            host_reinvokes_root: self.host_reinvokes_root,
        };
        let codesign = self.codesign;
        Box::pin(async move {
            let remote = settings
                .tools
                .as_ref()
                .is_some_and(AgentTools::has_code_mode_host);
            let subagents = subagents
                .filter(|_| !direct || remote || direct_subagents || spec.parent.is_some());
            let surface = if direct && remote && cfg!(not(target_family = "wasm")) {
                ToolSurface::CodeMode
            } else {
                surface
            };
            let direct = surface == ToolSurface::Direct;
            #[cfg(not(nanocode_gates_only))]
            let fold_notice = !remote
                && configure.is_none()
                && spec.checkpoint.is_none()
                && !matches!(settings.tools, Some(AgentTools::PerAgent(_)));
            #[cfg(not(nanocode_gates_only))]
            let host = services.clone();
            let shared = services.shared_tools(remote).await?;
            if spec.model.family() != HarnessFamily::Claude {
                return Err(NanocodeError::InvalidRequest(
                    "the Claude harness requires a Claude model".into(),
                ));
            }
            let placement = Arc::clone(&spec.spawn_factory);
            let mut builder = nanocode_agent_core::Agent::builder(crate::Claude::new(
                client,
                spec.model.as_str(),
                services.session_context(),
            ))
            .thinking(spec.thinking)?
            .spawn_factory(Arc::clone(&spec.spawn_factory))
            .host_context(spec.host_context.clone())
            .workspace(workspace.to_string_lossy().into_owned());
            if spec.parent.is_none() && spec.checkpoint.is_none() {
                builder = builder.model_requested();
            }
            if let Some(instructions) = settings.instructions {
                builder = builder.system(instructions.to_string());
            }
            for (model, instructions) in &settings.model_instructions {
                if model.family() == HarnessFamily::Claude {
                    builder = builder.model_instructions(model.as_str(), Arc::clone(instructions));
                }
            }
            if let Some(images) = settings.images {
                builder = builder.images(images);
            }
            if let Some(configure) = configure {
                builder =
                    configure(&spec, builder)?.workspace(workspace.to_string_lossy().into_owned());
            }
            if let Some(deadline) = deadline {
                builder = builder.deadline(deadline);
            }
            builder = builder.headless(headless).codesign(codesign);
            #[cfg(not(target_family = "wasm"))]
            let mut builder = match services.runner_routing().and_then(|pool| {
                let executors = pool.code_mode_executors()?;
                Some((executors.default_executor()?, executors.clone()))
            }) {
                Some((name, executors)) => {
                    let advertised = executors.hand_description(&name);
                    let bound = executors.required_executor().is_some();
                    if bound {
                        let described = executors.clone();
                        builder = builder.hand_environment(move |_| {
                            let hand = described.required_hand()?;
                            Some(crate::ClaudeEnvironment::of_hand(
                                hand.workspace?,
                                hand.environment,
                            ))
                        });
                        let described = executors.clone();
                        builder = builder.offered_tools(move |tool| {
                            !matches!(tool, "WebFetch" | "WebSearch")
                                || described
                                    .required_hand()
                                    .is_some_and(|hand| hand.tools.iter().any(|name| name == tool))
                        });
                    }
                    let context = services.session_context();
                    for (tool, command) in [
                        ("WebFetch", &context.settings.web_fetch_command),
                        ("WebSearch", &context.settings.web_search_command),
                    ] {
                        if !context.settings.is_tool_hidden(tool)
                            && (!python_only
                                || command.as_ref().is_some_and(|argv| !argv.is_empty()))
                            && (bound
                                || advertised
                                    .as_ref()
                                    .is_some_and(|hand| hand.tools.iter().any(|t| t == tool)))
                            && let Some(definition) = crate::upstream::tool_definition(tool)
                        {
                            let name = name.clone();
                            let executors = executors.clone();
                            builder = builder.tool_with_context(
                                definition.clone(),
                                move |input, invocation| {
                                    let name = executors
                                        .required_executor()
                                        .unwrap_or_else(|| name.clone());
                                    let executors = executors.clone();
                                    async move {
                                        let context =
                                            crate::claude_tools::tool_context(&invocation);
                                        crate::claude_tools::prepared_tool_reply(
                                            executors.call_on(&name, tool, input, context).await,
                                        )
                                        .await
                                    }
                                },
                            );
                        }
                    }
                    builder
                }
                None => builder.web_tools(surface != ToolSurface::CodeMode),
            };
            if surface != ToolSurface::CodeMode {
                builder = builder.upstream_context();
            }
            if remote && let Some(AgentTools::Shared(hand)) = settings.tools.clone() {
                let described = hand.clone();
                builder = builder.hand_environment(move |session_id| {
                    described
                        .hand_working_directory(session_id)
                        .map(|directory| {
                            crate::ClaudeEnvironment::of_hand(
                                directory,
                                described.hand_environment(session_id),
                            )
                        })
                });
                let fallback = workspace.to_string_lossy().into_owned();
                builder = builder.workspace_resolver(move |session_id| {
                    hand.hand_working_directory(session_id)
                        .unwrap_or_else(|| fallback.clone())
                });
            }
            #[cfg(not(target_family = "wasm"))]
            let native_web = python_only.then(|| builder.native_web_tools());
            let tools = settings.tools;
            #[cfg(not(target_family = "wasm"))]
            let providers = settings.providers;
            let root = workspace.to_path_buf();
            let process_store = spec
                .durable_state
                .as_ref()
                .map(|state| state.shared_store());
            builder = builder.tools_factory(move |handle| {
                let root = placement
                    .working_directory(handle.session_id())?
                    .unwrap_or_else(|| root.clone());
                let selected = tools
                    .as_ref()
                    .map(|tools| tools.materialize(handle.clone()))
                    .transpose()
                    .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
                let prepare = |tools| {
                    services
                        .prepare_tools(&handle, tools, process_store.clone())
                        .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))
                };
                let mut additive = if selected
                    .as_ref()
                    .is_some_and(nanocode_tool_host::Tools::has_code_mode_host)
                {
                    Vec::new()
                } else {
                    shared.clone()
                };
                if let Some(subagents) = &subagents {
                    let authority = nanocode_agent_config::configuration::DelegationAuthority::Turn;
                    additive.extend(match direct {
                        true => subagents.direct_tools(handle.clone(), authority),
                        false => subagents.tools(handle.clone(), authority),
                    });
                }
                #[cfg(not(target_family = "wasm"))]
                {
                    if let Some(web) = &native_web {
                        additive.extend(web.iter().cloned());
                    }
                    crate::defaults::install_default_tools_with_providers(
                        root.clone(),
                        &handle,
                        selected,
                        prepare,
                        additive,
                        process_store
                            .clone()
                            .map(|store| services.process_routes(store)),
                        services.runner_routing(),
                        services.process_executors().foreground(),
                        &providers,
                        mode,
                        surface,
                        services.session_context(),
                    )
                }
                #[cfg(target_family = "wasm")]
                {
                    claude_tools(
                        root.clone(),
                        &handle,
                        selected.map(prepare).transpose()?,
                        additive,
                        surface,
                        mode,
                        services.session_context(),
                    )
                }
            });
            builder = builder.code_only(python_only);
            if let Some(checkpoint) = spec.checkpoint {
                builder = builder.resume(checkpoint)?;
            }

            if let Some(state) = spec.durable_state {
                use crate::durability_rt::DurableAgentExt as _;
                #[cfg(not(nanocode_gates_only))]
                if fold_notice
                    && let Some(record) = state
                        .described_record()
                        .filter(|record| record.initial.is_none())
                        .cloned()
                    && let Some(text) = host.initial_notice(
                        state.state_id(),
                        spec.parent.as_ref().map(AgentHandle::session_id),
                    )
                {
                    let (deferred, existing, _seed) = builder
                        .clone()
                        .deferred_durability(&state, record, text.clone())
                        .await?;
                    let deferred = if spec.parent.is_some() {
                        deferred.subagent_defaults()
                    } else {
                        deferred
                    };
                    match nanocode_agent_core::Agent::persist_created(deferred.build()).await {
                        Ok((agent, events)) => {
                            host.initial_notice_committed(&agent, text);
                            return Ok((agent, events));
                        }
                        Err(_) if existing.load(std::sync::atomic::Ordering::SeqCst) => {
                            builder = crate::sim::reopened(builder, &text);
                        }
                        Err(error) => return Err(error),
                    }
                }
                builder = nanocode_trace::Instrument::instrument(
                    builder.durability(state),
                    nanocode_trace::info_span!(target: "nanocode", "claude.open.durability"),
                )
                .await?;
            } else if let Some(session_id) = spec.options.session_id.clone() {
                builder = builder.session_id(session_id);
            }
            if spec.parent.is_some() {
                builder = builder.subagent_defaults();
            }
            nanocode_trace::info_span!(target: "nanocode", "claude.open.build")
                .in_scope(|| builder.build())
        })
    }
}
#[cfg(target_family = "wasm")]
fn claude_tools(
    workspace: PathBuf,
    handle: &AgentHandle,
    selected: Option<nanocode_tool_host::Tools>,
    additive: Vec<Arc<dyn nanocode_tool_contracts::Tool>>,
    surface: ToolSurface,
    mode: crate::claude_tools::InstallMode,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<crate::ClaudeTools> {
    use nanocode_tool_contracts::ToolCollection as _;
    if let Some(selected) = selected {
        let selected = selected.add_shared_tools(additive)?;
        let selected = surface
            .configure_tools(selected)
            .build()
            .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
        return crate::claude_tools::install(&selected, workspace, handle, mode, context);
    }
    crate::ClaudeTools::new().add_shared_tools(additive)
}

impl nanocode_agent_config::configuration::DefaultRuntimeBackend for ClaudeHarness {
    fn backend_id() -> BackendId {
        BackendId::new("claude")
    }
    fn native_default(context: &Arc<nanocode_home::SessionContext>) -> Option<Self> {
        #[cfg(not(target_family = "wasm"))]
        {
            Some(Self::new(ClaudeClient::signed_in(Arc::clone(context))))
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = context;
            None
        }
    }
    fn builtin_format() -> Arc<dyn crate::durability_rt::CheckpointFormat> {
        Arc::new(crate::durability::ClaudeCheckpointFormat)
    }
}
