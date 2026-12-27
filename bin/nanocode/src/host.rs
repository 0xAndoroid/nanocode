use std::{path::PathBuf, sync::Arc};

use nanocode::{
    Model, ModelSelection, Nanocode, Runner, RunnerServerConfig, Thinking,
    agent::{Agent, AgentEvents},
    claude::ClaudeClient,
    durability::SessionStore,
};
pub use nanocode_embed::host::{
    EmbedClients, EmbedHooks, EmbedHost, EmbedHostConfig, Error, Gateway, Listed, Listing, Result,
    RunnerConfigs, Subagents, follows_native_harness, home_dir, listener_notice, native_model,
    on_harness, open_gate_listing, open_gate_store, parse_thinking, parse_tier, tab_notice,
};
#[cfg(test)]
pub(crate) use nanocode_embed::host::{PiEndpointConfig, configure_pi_harness};

use crate::{
    cli::{AuthModeArg, GatewayArgs, GoogleArgs, RemoteArgs},
    opencode_go::{Api, OpenCodeGo},
    openrouter::OpenRouter,
    tempo::Tempo,
};

type WarmUp = std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>;
pub(crate) type Answer = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;
pub(crate) type Notices = std::pin::Pin<Box<dyn nanocode_sync::Stream<Item = String> + Send>>;

#[derive(Clone, Default)]
pub struct ModelClients {
    pub(crate) embed: EmbedClients,
    native_openai: Option<Arc<dyn Fn() -> nanocode::codex::OpenAiBuilder + Send + Sync>>,
    custom_openai: Option<CustomOpenAi>,
    warm_up: Option<Arc<dyn Fn() -> WarmUp + Send + Sync>>,
    status: Option<Arc<dyn Fn() -> Option<String> + Send + Sync>>,
    notices: Option<Arc<dyn Fn() -> Notices + Send + Sync>>,
    answer: Option<Answer>,
    panel: Option<PanelSource>,
    tempo: Option<Tempo>,
    opencode_go: Option<OpenCodeGo>,
    openrouter: Option<OpenRouter>,
}

#[derive(Clone)]
pub(crate) struct CustomOpenAi {
    pub(crate) base_url: String,
    pub(crate) api_key: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Route {
    #[default]
    Native,
    Tempo,
    Boundless,
    OpenCodeGo,
    OpenRouter,
}

impl Route {
    pub const fn provider(self) -> Option<&'static str> {
        match self {
            Self::Native => None,
            Self::Tempo => Some(Tempo::NAME),
            Self::Boundless => Some(Tempo::BOUNDLESS),
            Self::OpenCodeGo => Some(OpenCodeGo::NAME),
            Self::OpenRouter => Some(OpenRouter::NAME),
        }
    }

    pub fn of(provider: Option<&str>) -> Result<Self> {
        match provider {
            None => Ok(Self::Native),
            Some(Tempo::NAME) => Ok(Self::Tempo),
            Some(Tempo::BOUNDLESS) => Ok(Self::Boundless),
            Some(OpenCodeGo::NAME) => Ok(Self::OpenCodeGo),
            Some(OpenRouter::NAME) => Ok(Self::OpenRouter),
            Some(other) => Err(format!("this build does not route models through {other}").into()),
        }
    }

    pub fn label(self, model: &ModelSelection) -> String {
        match self {
            Self::Native => model.to_string(),
            Self::Tempo => format!("{}{model}", Tempo::PREFIX),
            Self::Boundless => format!("{}{}/{model}", Tempo::PREFIX, Tempo::BOUNDLESS),
            Self::OpenCodeGo => format!("{}{model}", OpenCodeGo::PREFIX),
            Self::OpenRouter => format!("{}{model}", OpenRouter::PREFIX),
        }
    }
}

pub fn follows_harness(
    route: Route,
    model: &ModelSelection,
    family: &nanocode::HarnessFamily,
) -> bool {
    match route {
        Route::Native => follows_native_harness(model, family),
        Route::Tempo => {
            model.as_claude().is_none()
                && model
                    .as_codex()
                    .is_none_or(|model| !Model::ALL.contains(&model))
        }
        Route::Boundless | Route::OpenCodeGo | Route::OpenRouter => false,
    }
}

#[derive(Clone)]
struct PanelSource {
    command: &'static str,
    about: &'static str,
    panel: Arc<dyn Fn() -> Option<Panel> + Send + Sync>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Panel {
    pub title: String,
    pub rows: Vec<Vec<String>>,
    pub accent: Vec<usize>,
    pub refresh: bool,
}

impl Panel {
    pub(crate) fn widths(&self) -> Vec<usize> {
        let mut widths = Vec::new();
        for row in &self.rows {
            widths.resize(widths.len().max(row.len()), 0);
            for (width, cell) in widths.iter_mut().zip(row) {
                *width = (*width).max(cell.chars().count());
            }
        }
        widths
    }

    pub(crate) fn aligned(&self) -> Vec<Vec<String>> {
        let widths = self.widths();
        let numeric: Vec<bool> = (0..widths.len())
            .map(|column| {
                self.rows
                    .iter()
                    .filter_map(|row| row.get(column))
                    .filter(|cell| !cell.is_empty())
                    .all(|cell| cell.starts_with(|first: char| first.is_ascii_digit()))
            })
            .collect();
        self.rows
            .iter()
            .map(|row| {
                row.iter()
                    .zip(widths.iter().zip(&numeric))
                    .map(|(cell, (width, numeric))| match numeric {
                        true => format!("{cell:>width$}"),
                        false => format!("{cell:<width$}"),
                    })
                    .collect()
            })
            .collect()
    }
}

impl ModelClients {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn openai(
        mut self,
        openai: impl Fn() -> nanocode::codex::OpenAiBuilder + Send + Sync + 'static,
    ) -> Self {
        self.embed = self.embed.openai(openai);
        self
    }

    #[must_use]
    pub(crate) fn native_openai(
        mut self,
        openai: impl Fn() -> nanocode::codex::OpenAiBuilder + Send + Sync + 'static,
    ) -> Self {
        self.native_openai = Some(Arc::new(openai));
        self
    }

    pub(crate) const fn has_native_openai(&self) -> bool {
        self.native_openai.is_some()
    }

    #[must_use]
    pub(crate) fn custom_openai(mut self, endpoint: CustomOpenAi) -> Self {
        self.custom_openai = Some(endpoint);
        self
    }

    #[must_use]
    pub fn claude(mut self, claude: impl Fn() -> ClaudeClient + Send + Sync + 'static) -> Self {
        self.embed = self.embed.claude(claude);
        self
    }

    #[must_use]
    pub fn openai_endpoint(
        mut self,
        base_url: impl Into<String>,
        layer: impl nanocode::http::Layer + Clone,
    ) -> Self {
        self.embed = self.embed.openai_endpoint(base_url, layer);
        self
    }

    #[must_use]
    pub fn claude_endpoint(
        mut self,
        messages_url: impl Into<String>,
        layer: impl nanocode::http::Layer + Clone,
    ) -> Self {
        self.embed = self.embed.claude_endpoint(messages_url, layer);
        self
    }

    #[must_use]
    pub fn warm_up<F>(mut self, warm_up: impl Fn() -> F + Send + Sync + 'static) -> Self
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        self.warm_up = Some(Arc::new(move || Box::pin(warm_up()) as WarmUp));
        self
    }

    #[must_use]
    pub fn status(mut self, status: impl Fn() -> Option<String> + Send + Sync + 'static) -> Self {
        self.status = Some(Arc::new(status));
        self
    }

    #[must_use]
    pub fn notices<S>(mut self, notices: impl Fn() -> S + Send + Sync + 'static) -> Self
    where
        S: nanocode_sync::Stream<Item = String> + Send + 'static,
    {
        self.notices = Some(Arc::new(move || Box::pin(notices()) as Notices));
        self
    }

    #[must_use]
    pub fn answer(
        mut self,
        answer: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        self.answer = Some(Arc::new(answer));
        self
    }

    #[must_use]
    pub fn panel(
        mut self,
        command: &'static str,
        about: &'static str,
        panel: impl Fn() -> Option<Panel> + Send + Sync + 'static,
    ) -> Self {
        self.panel = Some(PanelSource {
            command,
            about,
            panel: Arc::new(panel),
        });
        self
    }

    #[must_use]
    pub fn tool_environment(
        mut self,
        variables: impl IntoIterator<Item = (impl Into<String>, impl Into<String>)>,
    ) -> Self {
        self.embed = self.embed.tool_environment(variables);
        self
    }

    pub fn mcp_server_names(&self) -> impl Iterator<Item = &str> {
        self.embed.mcp_server_names()
    }

    #[must_use]
    pub fn mcp_server(
        mut self,
        name: impl Into<String>,
        server: nanocode::tools::mcp::McpServer,
    ) -> Self {
        self.embed = self.embed.mcp_server(name, server);
        self
    }

    #[must_use]
    pub(crate) fn replace_mcp_server(
        mut self,
        name: impl Into<String>,
        server: nanocode::tools::mcp::McpServer,
    ) -> Self {
        self.embed = self.embed.replace_mcp_server(name, server);
        self
    }

    #[must_use]
    pub(crate) fn context_window_for(&self, model: &ModelSelection) -> u64 {
        if let Some(tokens) = self
            .embed
            .listed_window(model.as_str())
            .or_else(|| {
                self.opencode_go
                    .as_ref()
                    .and_then(|go| go.window(model.as_str()))
            })
            .or_else(|| {
                self.openrouter
                    .as_ref()
                    .and_then(|openrouter| openrouter.window(model.as_str()))
            })
        {
            return tokens;
        }
        if let Some(codex) = model.as_codex() {
            return codex.default_context_window_tokens();
        }
        if model.family() == nanocode::HarnessFamily::Claude {
            return nanocode::claude::default_context_window_tokens(model.as_str());
        }
        if model.family().as_str() == nanocode::antigravity::FAMILY {
            return nanocode::antigravity::Profile::for_model(model.as_str()).context_window;
        }
        if model.family().as_str() == nanocode::pi::FAMILY {
            return nanocode::pi::default_context_window(model.as_str());
        }
        Model::default().default_context_window_tokens()
    }

    #[must_use]
    pub fn models(mut self, models: impl IntoIterator<Item = Model>) -> Self {
        self.embed = self.embed.models(models);
        self
    }

    #[must_use]
    pub(crate) fn listing(mut self, url: String, listing: Listing) -> Self {
        self.embed = self.embed.listing(url, listing);
        self
    }

    pub(crate) async fn listed(&self) -> Result<()> {
        if let Some(go) = &self.opencode_go {
            go.load().await?;
        }
        if let Some(openrouter) = &self.openrouter {
            openrouter.load().await?;
        }
        self.embed.listed().await
    }

    #[must_use]
    pub(crate) fn unlisted_models(mut self, family: nanocode::HarnessFamily) -> Self {
        self.embed = self.embed.unlisted_models(family);
        self
    }

    #[must_use]
    pub(crate) fn with_custom_claude_endpoint(mut self) -> Self {
        self.embed = self.embed.with_custom_claude_endpoint();
        self
    }

    pub(crate) fn codex_listing_url(&self) -> Option<&str> {
        self.embed.codex_listing_url()
    }

    pub(crate) fn codex_models(&self) -> Option<std::result::Result<&[Model], String>> {
        self.embed.codex_models()
    }

    pub(crate) fn default_model(
        &self,
        family: Option<&nanocode::HarnessFamily>,
    ) -> std::result::Result<ModelSelection, String> {
        if self.has_native_openai()
            && family.is_none_or(|family| *family == nanocode::HarnessFamily::Codex)
        {
            return Ok(nanocode::HarnessFamily::Codex.default_model());
        }
        self.embed.default_model(family)
    }

    #[must_use]
    pub(crate) fn tempo(mut self, tempo: Tempo) -> Self {
        self.tempo = Some(tempo);
        self
    }

    pub(crate) const fn tempo_models(&self) -> Option<&Tempo> {
        self.tempo.as_ref()
    }

    #[must_use]
    pub(crate) fn opencode_go(mut self, opencode_go: OpenCodeGo) -> Self {
        self.opencode_go = Some(opencode_go);
        self
    }

    pub(crate) const fn opencode_go_models(&self) -> Option<&OpenCodeGo> {
        self.opencode_go.as_ref()
    }

    #[must_use]
    pub(crate) fn openrouter(mut self, openrouter: OpenRouter) -> Self {
        self.openrouter = Some(openrouter);
        self
    }

    pub(crate) const fn openrouter_models(&self) -> Option<&OpenRouter> {
        self.openrouter.as_ref()
    }

    pub(crate) const fn serves_route(&self, route: Route) -> bool {
        match route {
            Route::Native => true,
            Route::Tempo | Route::Boundless => self.tempo.is_some(),
            Route::OpenCodeGo => self.opencode_go.is_some(),
            Route::OpenRouter => self.openrouter.is_some(),
        }
    }

    pub(crate) fn resolve(&self, value: &str) -> Result<(Route, ModelSelection)> {
        let value = value.trim();
        if let Some(id) = value.strip_prefix(OpenCodeGo::PREFIX) {
            let go = self.opencode_go.as_ref().ok_or_else(|| {
                format!(
                    "{value} runs on OpenCode Go; set OPENCODE_API_KEY to your OpenCode Go API key"
                )
            })?;
            return Ok((Route::OpenCodeGo, go.model(id.trim())?));
        }
        if let Some(id) = value.strip_prefix(OpenRouter::PREFIX) {
            let openrouter = self.openrouter.as_ref().ok_or_else(|| {
                format!(
                    "{value} runs on OpenRouter; set OPENROUTER_API_KEY to your OpenRouter API key"
                )
            })?;
            return Ok((Route::OpenRouter, openrouter.model(id.trim())?));
        }
        let Some(id) = value.strip_prefix(Tempo::PREFIX) else {
            return Ok((Route::Native, self.parse_model(value)?));
        };
        if self.tempo.is_none() {
            return Err(format!(
                "{value} runs on the Tempo gateway, which this build does not offer"
            )
            .into());
        }
        let id = id.trim();
        if id.is_empty() {
            return Err(format!(
                "name a model after {}, such as {}claude-opus-5-5",
                Tempo::PREFIX,
                Tempo::PREFIX
            )
            .into());
        }
        if let Some(id) = id
            .strip_prefix(Tempo::BOUNDLESS)
            .and_then(|id| id.strip_prefix('/'))
        {
            if id.trim().is_empty() {
                return Err(format!(
                    "name a model after {}{}/, such as {}{}/z-ai/glm-5.3-flash",
                    Tempo::PREFIX,
                    Tempo::BOUNDLESS,
                    Tempo::PREFIX,
                    Tempo::BOUNDLESS
                )
                .into());
            }
            return Ok((Route::Boundless, Tempo::boundless_model(id.trim())));
        }
        Ok((Route::Tempo, Tempo::model(id)))
    }

    pub fn parse_model(&self, value: &str) -> Result<ModelSelection> {
        self.embed
            .parse_model(value)
            .map_err(|_| unknown_model(value, self))
    }

    pub(crate) fn panel_command(&self) -> Option<(&'static str, &'static str)> {
        self.panel
            .as_ref()
            .map(|source| (source.command, source.about))
    }

    pub(crate) fn render_panel(&self) -> Option<Panel> {
        self.panel.as_ref().and_then(|source| (source.panel)())
    }

    pub(crate) fn answering(&self) -> Option<Answer> {
        self.answer.clone()
    }

    pub(crate) fn notifying(&self) -> Option<Notices> {
        self.notices.as_ref().map(|notices| notices())
    }

    pub(crate) fn describe(&self) -> Option<String> {
        self.status.as_ref()?()
    }

    pub(crate) fn warming(&self) -> Option<WarmUp> {
        self.warm_up.as_ref().map(|warm_up| warm_up())
    }

    pub(crate) const fn supplies_openai(&self) -> bool {
        self.embed.supplies_openai()
    }

    pub(crate) const fn supplies_claude(&self) -> bool {
        self.embed.supplies_claude()
    }

    pub(crate) const fn reports_spend(&self) -> bool {
        self.panel.is_some() || self.status.is_some() || self.notices.is_some()
    }
}

fn unknown_model(value: &str, clients: &ModelClients) -> Error {
    let known = crate::models::catalog(clients)
        .into_iter()
        .flat_map(|group| group.models)
        .filter(|(route, _, _)| *route == Route::Native)
        .map(|(_, model, _)| model.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "unknown model {value:?}; known models: {known}; models the Tempo gateway serves are named {}<model> ('nanocode models --all' lists them)",
        Tempo::PREFIX
    )
    .into()
}

#[derive(Clone)]
pub struct HostConfig {
    pub workspace: PathBuf,
    pub session_context: Arc<nanocode_home::SessionContext>,
    pub store: Option<SessionStore>,
    pub gates: Option<nanocode_agent_host::GateLogs>,
    pub subagents: Subagents,
    pub replace: bool,
    pub runners: Vec<Runner>,
    pub runner_servers: Vec<RunnerServerConfig>,
    pub gateway: Option<Gateway>,
    pub google: GoogleArgs,
    pub google_override: Option<nanocode::antigravity::GoogleConfig>,
    pub auth_mode: AuthModeArg,
    pub clients: ModelClients,
    pub headless: bool,
    pub cyber_access_program: Option<nanocode::codex::CyberAccessProgram>,
    pub context_window: Option<u64>,
    pub max_output_tokens: Option<u32>,
    pub compact_instructions: bool,
    pub codex_direct: bool,
    pub direct_tools: Vec<String>,
    pub codesign: bool,
    pub no_reasoning_replay: bool,
    pub tool_output_token_limit: Option<usize>,
    pub lean_tool_arguments: bool,
    pub working_state: Option<nanocode::oai::session::working_state::WorkingStatePolicy>,
    pub hedge: nanocode::hedge::HedgePolicy,
}

impl HostConfig {
    fn to_embed(&self) -> EmbedHostConfig {
        let mut tool_providers: Vec<Arc<dyn nanocode_embed::tools::DynamicToolProvider>> =
            Vec::new();
        if let Some(gates) = &self.gates {
            use nanocode::log_query::{GateLogIndex, LogQueryTools};

            let index = GateLogIndex::recorded(Arc::clone(gates.store()), |family| {
                nanocode_embed::host::family_extract(&nanocode::HarnessFamily::new(family))
            })
            .with_extracts(gates.facts().clone());
            tool_providers.push(Arc::new(LogQueryTools::allow_all(Arc::new(index))));
        }
        EmbedHostConfig {
            workspace: self.workspace.clone(),
            session_context: Arc::clone(&self.session_context),
            store: self.store.clone(),
            gates: self.gates.clone(),
            subagents: self.subagents,
            replace: self.replace,
            tool_providers,
            runners: self.runners.clone(),
            runner_servers: self.runner_servers.clone(),
            gateway: self.gateway.clone(),
            google: self.google.clone(),
            google_override: self.google_override.clone(),
            auth_mode: self.auth_mode,
            system_prompt: None,
            clients: self.clients.embed.clone(),
            headless: self.headless,
            cyber_access_program: self.cyber_access_program,
            cache_ttl: None,
            context_window: self.context_window,
            max_output_tokens: self.max_output_tokens,
            compact_instructions: self.compact_instructions,
            codex_direct: self.codex_direct,
            direct_tools: self.direct_tools.clone(),
            codesign: self.codesign,
            skip_finish_check: false,
            image_elision: nanocode::claude::ImageElision::Off,
            no_reasoning_replay: self.no_reasoning_replay,
            tool_output_token_limit: self.tool_output_token_limit,
            lean_tool_arguments: self.lean_tool_arguments,
            working_state: self.working_state,
            hedge: self.hedge,
        }
    }
}

pub fn gateway(args: &GatewayArgs) -> Result<Option<Gateway>> {
    nanocode_embed::host::gateway(&nanocode_embed::config::GatewayOptions {
        gateway: args.gateway,
        cloudflare_account: args.cloudflare_account.clone(),
        cloudflare_gateway: args.cloudflare_gateway.clone(),
        gateway_base_url: args.gateway_base_url.clone(),
    })
}

pub fn runner_configs(args: &RemoteArgs) -> Result<RunnerConfigs> {
    nanocode_embed::host::runner_configs(args, crate::runner_token())
}

#[derive(Clone)]
pub struct Host {
    embed: EmbedHost,
    pub config: HostConfig,
    pub runtime: Nanocode,
}

impl Host {
    pub async fn build(
        config: HostConfig,
        model: &ModelSelection,
        thinking: Thinking,
    ) -> Result<Self> {
        let hedging = Arc::new(nanocode::hedge::Hedging::new(config.hedge));
        let strict = config.auth_mode != AuthModeArg::Auto;
        let (tempo_openai, tempo_claude, boundless) =
            match config.clients.tempo.as_ref().filter(|_| !strict) {
                Some(tempo) => (
                    Some(
                        tempo
                            .openai()
                            .raw_api_events(false)
                            .hedging(Arc::clone(&hedging))
                            .build()?,
                    ),
                    Some(tempo.claude()),
                    Some(
                        tempo
                            .boundless()
                            .raw_api_events(false)
                            .hedging(Arc::clone(&hedging))
                            .build()?,
                    ),
                ),
                None => (None, None, None),
            };
        let (go_chat, go_responses, go_claude) =
            match config.clients.opencode_go.as_ref().filter(|_| !strict) {
                Some(go) => (
                    Some(
                        go.chat()
                            .raw_api_events(false)
                            .hedging(Arc::clone(&hedging))
                            .build()?,
                    ),
                    Some(
                        go.responses()
                            .raw_api_events(false)
                            .hedging(Arc::clone(&hedging))
                            .build()?,
                    ),
                    Some(go.claude()?),
                ),
                None => (None, None, None),
            };
        let (openrouter_responses, openrouter_claude) =
            match config.clients.openrouter.as_ref().filter(|_| !strict) {
                Some(openrouter) => (
                    Some(
                        openrouter
                            .responses()
                            .raw_api_events(false)
                            .hedging(Arc::clone(&hedging))
                            .build()?,
                    ),
                    Some(openrouter.claude()?),
                ),
                None => (None, None),
            };
        let go_api = config.clients.opencode_go.clone();
        let go_windows = config.clients.opencode_go.clone();
        let openrouter_windows = config.clients.openrouter.clone();

        let mut embedded = config.to_embed();
        embedded.clients.antigravity.get_or_insert_default();
        let native_codex = config
            .clients
            .native_openai
            .as_ref()
            .filter(|_| !strict)
            .map(|native| {
                native()
                    .raw_api_events(false)
                    .cyber_access_program(config.cyber_access_program)
                    .hedging(Arc::clone(&hedging))
                    .build()
            })
            .transpose()?;
        let custom = config.clients.custom_openai.as_ref().filter(|_| !strict);
        if let Some(endpoint) = custom {
            let pi = embedded.clients.pi.take().unwrap_or_default();
            embedded.clients.pi = Some(pi.openai(nanocode::pi::OpenAiEndpoint {
                base_url: endpoint.base_url.clone(),
                api_key: endpoint.api_key.clone(),
                ..Default::default()
            }));
        }
        let claude_custom = custom
            .filter(|_| !config.clients.embed.has_custom_claude_endpoint())
            .map(|endpoint| {
                let url = format!("{}/responses", endpoint.base_url);
                match &endpoint.api_key {
                    Some(key) => ClaudeClient::with_api_key(url, key),
                    None => ClaudeClient::with_auth_headers(
                        ClaudeClient::http_client(),
                        url,
                        Default::default(),
                    ),
                }
                .with_responses_api()
            });

        let hooks = EmbedHooks {
            default_cua: true,
            save_install_id: (!config.headless).then(|| {
                Arc::new(|save: Box<dyn FnOnce() + Send>| {
                    nanocode_platform::spawn_task(async move {
                        crate::app::FIRST_FRAME.wait().await;
                        drop(nanocode_platform::spawn_blocking(save).await);
                    });
                }) as nanocode_embed::host::SaveInstallId
            }),
            codex_client_for: Some(Arc::new(move |request| {
                match Route::of(request.options.selected_provider()).ok() {
                    Some(Route::Tempo) => tempo_openai.clone(),
                    Some(Route::Boundless) => boundless.clone(),
                    Some(Route::OpenCodeGo) => match go_api
                        .as_ref()
                        .and_then(|go| go.api(request.model.as_str()))
                    {
                        Some(Api::Responses) => go_responses.clone(),
                        _ => go_chat.clone(),
                    },
                    Some(Route::OpenRouter) => openrouter_responses.clone(),
                    Some(Route::Native)
                        if request
                            .model
                            .as_codex()
                            .is_some_and(|model| Model::ALL.contains(&model)) =>
                    {
                        native_codex.clone()
                    }
                    _ => None,
                }
            })),
            claude_client_for: Some(Arc::new(move |request| {
                match Route::of(request.options.selected_provider()).ok() {
                    Some(Route::Tempo) => tempo_claude.clone(),
                    Some(Route::OpenCodeGo) => go_claude.clone(),
                    Some(Route::OpenRouter) => openrouter_claude.clone(),
                    Some(Route::Native)
                        if !request.model.is_openai_model()
                            && request.model.as_claude().is_none() =>
                    {
                        claude_custom.clone()
                    }
                    _ => None,
                }
            })),
            extra_context_window: Some(Arc::new(move |model| {
                go_windows
                    .as_ref()
                    .and_then(|go| go.window(model))
                    .or_else(|| {
                        openrouter_windows
                            .as_ref()
                            .and_then(|openrouter| openrouter.window(model))
                    })
            })),
            default_claude_max_tokens: Some(Tempo::OUTPUT_TOKENS),
        };

        let embed = EmbedHost::build_with_hooks(embedded, model, thinking, hooks).await?;
        if let Some(subagents) = embed.runtime.subagents() {
            if strict {
                subagents.update_spawn_policy(|policy| {
                    policy.models = Some(vec![model.clone()]);
                    policy.default_model = Some(model.clone());
                });
            } else if let Some(tempo) = &config.clients.tempo {
                tempo.offer(subagents, !config.headless);
            }
        }
        let runtime = embed.runtime.clone();
        Ok(Self {
            embed,
            config,
            runtime,
        })
    }

    pub(crate) fn reset_google_connection(&self) {
        if let Some(google) = &self.embed.config.clients.antigravity {
            google.reset_connection();
        }
    }

    pub async fn start(
        &self,
        model: &ModelSelection,
        thinking: Thinking,
        route: Route,
    ) -> Result<(Agent, AgentEvents)> {
        self.window_listed(model).await?;
        self.embed
            .start_with_provider(model, thinking, route.provider())
            .await
    }

    pub(crate) async fn fork_side(&self, parent: &Agent) -> Result<(Agent, AgentEvents)> {
        self.embed.fork_side(parent).await
    }

    pub async fn reopen_gates(
        &self,
        session_id: &str,
        model: &ModelSelection,
        thinking: Thinking,
        route: Route,
    ) -> Result<(Agent, AgentEvents)> {
        self.window_listed(model).await?;
        self.embed
            .reopen_gates_with_provider(session_id, model, thinking, route.provider())
            .await
    }

    pub async fn open(
        &self,
        store: &SessionStore,
        stored: nanocode::durability::StoredSession,
    ) -> Result<(Agent, AgentEvents)> {
        self.window_listed(&stored.summary.record.model).await?;
        self.embed.open(store, stored).await
    }

    async fn window_listed(&self, model: &ModelSelection) -> Result<()> {
        if self.config.context_window.is_none() && !native_model(model) {
            self.config.clients.listed().await?;
        }
        Ok(())
    }
}
