use std::path::{Path, PathBuf};

use nanocode::antigravity::{AntigravityHarness, DEFAULT_MODEL, FAMILY, GoogleBuilder};
use nanocode::pi::PiBuilder;
use nanocode::{
    ClaudeHarness, ClaudeModel, CodexHarness, Model, ModelSelection, Nanocode, OpenAi, Runner,
    RunnerServerConfig, ServiceTier, Thinking,
    agent::{Agent, AgentEvents},
    claude::ClaudeClient,
    durability::SessionStore,
};

use crate::{
    cli::{GatewayArg, GatewayArgs, RemoteArgs, RunnerModeArg},
    opencode_go::{Api, OpenCodeGo},
    openrouter::OpenRouter,
    tempo::Tempo,
};

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;

type WarmUp = std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>;
pub(crate) type Answer = std::sync::Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;
pub(crate) type Notices = std::pin::Pin<Box<dyn nanocode_sync::Stream<Item = String> + Send>>;
pub(crate) type Listing =
    std::sync::Arc<nanocode_sync::SetOnce<std::result::Result<Listed, String>>>;

pub(crate) struct Listed {
    pub(crate) models: Vec<Model>,
    pub(crate) windows: Vec<(Model, u64)>,
}

#[derive(Clone)]
enum Served {
    Fixed(std::sync::Arc<[Model]>),
    Listed(String, Listing),
}

#[derive(Clone, Default)]
pub struct ModelClients {
    pub(crate) antigravity: Option<AntigravityHarness>,
    pub(crate) pi: Option<nanocode::pi::PiHarness>,
    openai: Option<std::sync::Arc<dyn Fn() -> nanocode::codex::OpenAiBuilder + Send + Sync>>,
    claude: Option<std::sync::Arc<dyn Fn() -> ClaudeClient + Send + Sync>>,
    warm_up: Option<std::sync::Arc<dyn Fn() -> WarmUp + Send + Sync>>,
    status: Option<std::sync::Arc<dyn Fn() -> Option<String> + Send + Sync>>,
    notices: Option<std::sync::Arc<dyn Fn() -> Notices + Send + Sync>>,
    answer: Option<Answer>,
    panel: Option<PanelSource>,
    tool_environment: Vec<(String, String)>,
    mcp_servers: Vec<(String, nanocode::tools::mcp::McpServer)>,
    mcp_dispatch: Option<nanocode::tools::mcp::McpDispatch>,
    models: Option<Served>,
    custom_claude_endpoint: bool,
    unlisted: Option<nanocode::HarnessFamily>,
    tempo: Option<Tempo>,
    opencode_go: Option<OpenCodeGo>,
    openrouter: Option<OpenRouter>,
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
        Route::Native if model.family().as_str() == FAMILY || family.as_str() == FAMILY => false,
        Route::Native if family.as_str() == nanocode::pi::FAMILY => true,
        Route::Native if *family == nanocode::HarnessFamily::Claude && model.is_openai_model() => {
            CrossProvider::openai().is_some()
        }
        Route::Native
            if *family == nanocode::HarnessFamily::Codex && model.is_anthropic_model() =>
        {
            CrossProvider::anthropic().is_some()
        }
        Route::Native => true,
        Route::Tempo => {
            model.as_claude().is_none()
                && model
                    .as_codex()
                    .is_none_or(|model| !Model::ALL.contains(&model))
        }
        Route::Boundless | Route::OpenCodeGo | Route::OpenRouter => false,
    }
}

fn native_model(model: &ModelSelection) -> bool {
    model.family().as_str() == FAMILY
        || model.as_str().parse::<ClaudeModel>().is_ok()
        || Model::known(model.as_str()).is_some_and(|known| Model::ALL.contains(&known))
}

pub fn on_harness(model: &ModelSelection, family: &nanocode::HarnessFamily) -> ModelSelection {
    let moved = ModelSelection::new(family.clone(), model.as_str());
    match (
        moved.as_codex().filter(|known| !known.is_custom()),
        moved.as_claude(),
    ) {
        (Some(model), _) => ModelSelection::Codex(model),
        (_, Some(model)) => ModelSelection::Claude(model),
        _ => moved,
    }
}

#[derive(Clone)]
struct PanelSource {
    command: &'static str,
    about: &'static str,
    panel: std::sync::Arc<dyn Fn() -> Option<Panel> + Send + Sync>,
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
        self.openai = Some(std::sync::Arc::new(openai));
        self
    }

    #[must_use]
    pub fn claude(mut self, claude: impl Fn() -> ClaudeClient + Send + Sync + 'static) -> Self {
        self.claude = Some(std::sync::Arc::new(claude));
        self
    }

    #[must_use]
    pub fn openai_endpoint(
        self,
        base_url: impl Into<String>,
        layer: impl nanocode::http::Layer + Clone,
    ) -> Self {
        let base_url = base_url.into();
        self.openai(move || {
            OpenAi::builder(nanocode::codex::OpenAiAuth::gateway_managed())
                .api_base_url(base_url.clone())
                .transport(nanocode::codex::transport::ResponsesTransport::Https)
                .http_layer(layer.clone())
        })
    }

    #[must_use]
    pub fn claude_endpoint(
        self,
        messages_url: impl Into<String>,
        layer: impl nanocode::http::Layer + Clone,
    ) -> Self {
        let messages_url = messages_url.into();
        self.claude(move || {
            ClaudeClient::with_auth_headers(
                Default::default(),
                messages_url.clone(),
                Default::default(),
            )
            .with_http_layer(layer.clone())
        })
    }

    #[must_use]
    pub fn warm_up<F>(mut self, warm_up: impl Fn() -> F + Send + Sync + 'static) -> Self
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        self.warm_up = Some(std::sync::Arc::new(move || Box::pin(warm_up()) as WarmUp));
        self
    }

    #[must_use]
    pub fn status(mut self, status: impl Fn() -> Option<String> + Send + Sync + 'static) -> Self {
        self.status = Some(std::sync::Arc::new(status));
        self
    }

    #[must_use]
    pub fn notices<S>(mut self, notices: impl Fn() -> S + Send + Sync + 'static) -> Self
    where
        S: nanocode_sync::Stream<Item = String> + Send + 'static,
    {
        self.notices = Some(std::sync::Arc::new(move || Box::pin(notices()) as Notices));
        self
    }

    #[must_use]
    pub fn answer(
        mut self,
        answer: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        self.answer = Some(std::sync::Arc::new(answer));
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
            panel: std::sync::Arc::new(panel),
        });
        self
    }

    #[must_use]
    pub fn tool_environment(
        mut self,
        variables: impl IntoIterator<Item = (impl Into<String>, impl Into<String>)>,
    ) -> Self {
        self.tool_environment.extend(
            variables
                .into_iter()
                .map(|(name, value)| (name.into(), value.into())),
        );
        self
    }

    pub fn mcp_server_names(&self) -> impl Iterator<Item = &str> {
        self.mcp_servers.iter().map(|(name, _)| name.as_str())
    }

    #[must_use]
    pub fn mcp_server(
        mut self,
        name: impl Into<String>,
        server: nanocode::tools::mcp::McpServer,
    ) -> Self {
        self.mcp_servers.push((name.into(), server));
        self
    }

    #[must_use]
    pub fn mcp_dispatch(mut self, dispatch: nanocode::tools::mcp::McpDispatch) -> Self {
        self.mcp_dispatch = Some(dispatch);
        self
    }

    pub(crate) const fn mcp(&self) -> Option<&nanocode::tools::mcp::McpDispatch> {
        self.mcp_dispatch.as_ref()
    }

    #[must_use]
    pub fn models(mut self, models: impl IntoIterator<Item = Model>) -> Self {
        self.models = Some(Served::Fixed(models.into_iter().collect()));
        self
    }

    #[must_use]
    pub(crate) fn listing(mut self, url: String, listing: Listing) -> Self {
        self.models = Some(Served::Listed(url, listing));
        self
    }

    pub(crate) async fn listed(&self) -> Result<()> {
        if let Some(go) = &self.opencode_go {
            go.load().await?;
        }
        if let Some(openrouter) = &self.openrouter {
            openrouter.load().await?;
        }
        match &self.models {
            Some(Served::Listed(_, listing)) => listing
                .wait()
                .await
                .as_ref()
                .map(drop)
                .map_err(|error| error.clone().into()),
            _ => Ok(()),
        }
    }

    #[must_use]
    pub(crate) fn unlisted_models(mut self, family: nanocode::HarnessFamily) -> Self {
        self.unlisted = Some(family);
        self
    }

    #[must_use]
    pub(crate) const fn with_custom_claude_endpoint(mut self) -> Self {
        self.custom_claude_endpoint = true;
        self
    }

    pub(crate) const fn has_custom_claude_endpoint(&self) -> bool {
        self.custom_claude_endpoint
    }

    pub(crate) fn codex_listing_url(&self) -> Option<&str> {
        match &self.models {
            Some(Served::Listed(url, _)) => Some(url),
            _ => None,
        }
    }

    pub(crate) fn codex_models(&self) -> Option<std::result::Result<&[Model], String>> {
        Some(match self.models.as_ref()? {
            Served::Fixed(models) => Ok(models),
            Served::Listed(url, listing) => match listing.get() {
                None => Err(format!("listing models from {url}…")),
                Some(Err(error)) => Err(error.clone()),
                Some(Ok(listed)) => Ok(&listed.models),
            },
        })
    }

    fn listing_windows(&self) -> Option<Listing> {
        match &self.models {
            Some(Served::Listed(_, listing)) => Some(std::sync::Arc::clone(listing)),
            _ => None,
        }
    }

    pub(crate) fn default_model(
        &self,
        family: Option<&nanocode::HarnessFamily>,
    ) -> std::result::Result<ModelSelection, String> {
        let models = self
            .codex_models()
            .filter(|_| family.is_none_or(|family| *family == nanocode::HarnessFamily::Codex))
            .transpose()?;
        Ok(match (&self.models, models) {
            (Some(Served::Listed(url, _)), Some(models)) => {
                let default = nanocode::HarnessFamily::Codex.default_model();
                match models {
                    [model] => ModelSelection::Codex(*model),
                    _ if models
                        .iter()
                        .any(|model| model.as_str() == default.as_str()) =>
                    {
                        default
                    }
                    _ => {
                        return Err(format!(
                            "cannot choose a default model from {url}; use -m <model> or 'nanocode default model <model>'"
                        ));
                    }
                }
            }
            (_, Some([model, ..])) => ModelSelection::Codex(*model),
            _ => family
                .unwrap_or(&nanocode::HarnessFamily::Claude)
                .default_model(),
        })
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

    pub(crate) fn serves_route(&self, route: Route) -> bool {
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
        if value.trim().eq_ignore_ascii_case(DEFAULT_MODEL) {
            return Ok(AntigravityHarness::selection(DEFAULT_MODEL));
        }
        let listed = self.listed_model(value);
        let decided = self.codex_models().is_none_or(|served| served.is_ok())
            || (self.unlisted == Some(nanocode::HarnessFamily::Codex)
                && value.trim().parse::<ClaudeModel>().is_err());
        match &self.unlisted {
            Some(family) if listed.is_err() && decided && !value.trim().is_empty() => {
                Ok(ModelSelection::new(family.clone(), value.trim()))
            }
            _ => listed,
        }
    }

    fn listed_model(&self, value: &str) -> Result<ModelSelection> {
        let served = match self.codex_models() {
            None => return parse_model(value),
            Some(served) => served?,
        };
        let value = value.trim();
        if let Some(model) = served
            .iter()
            .find(|model| model.as_str() == value || Model::known(value) == Some(**model))
        {
            return Ok(ModelSelection::Codex(*model));
        }
        if let Some(model) = claude_model(value) {
            return Ok(ModelSelection::Claude(model));
        }
        Err(unknown_model(value, self))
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
        self.openai.is_some()
    }

    pub(crate) const fn supplies_claude(&self) -> bool {
        self.claude.is_some()
    }

    pub(crate) const fn reports_spend(&self) -> bool {
        self.panel.is_some() || self.status.is_some() || self.notices.is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subagents {
    Off,
    NativeModels,
    AllModels,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PiEndpointConfig {
    pub provider: Option<String>,
    pub base_url: Option<String>,
}

pub fn configure_pi_harness(
    mut pi: nanocode::pi::PiHarness,
    endpoint: Option<&PiEndpointConfig>,
    env: &[(String, String)],
) -> Result<nanocode::pi::PiHarness> {
    let lookup = |name: &str| -> Option<String> {
        env.iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    };
    let Some(cfg) = endpoint else {
        return Ok(pi);
    };
    let provider = cfg
        .provider
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_ascii_lowercase);
    let base_url = cfg
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);

    if provider.is_none() && base_url.is_none() {
        return Ok(pi);
    }

    match provider.as_deref() {
        Some("anthropic" | "claude") => {
            let url = base_url
                .or_else(|| lookup("ANTHROPIC_BASE_URL"))
                .unwrap_or_else(|| nanocode::pi::DEFAULT_ANTHROPIC_BASE_URL.to_owned());
            let api_key = lookup("ANTHROPIC_API_KEY");
            pi = pi
                .provider_kind(nanocode::pi::ProviderKind::Anthropic)
                .anthropic(nanocode::pi::AnthropicEndpoint {
                    base_url: url,
                    api_key,
                    subscription: false,
                });
        }
        Some("google" | "gemini") => {
            let url = base_url
                .or_else(|| lookup("GEMINI_BASE_URL"))
                .unwrap_or_else(|| nanocode::pi::DEFAULT_GOOGLE_BASE_URL.to_owned());
            let api_key = lookup("GEMINI_API_KEY").or_else(|| lookup("GOOGLE_API_KEY"));
            pi = pi.provider_kind(nanocode::pi::ProviderKind::Google).google(
                nanocode::pi::GoogleEndpoint {
                    base_url: url,
                    api_key,
                },
            );
        }
        Some("openrouter") => {
            let url = base_url
                .or_else(|| lookup("OPENROUTER_BASE_URL"))
                .unwrap_or_else(|| "https://openrouter.ai/api/v1".to_owned());
            let api_key = lookup("OPENROUTER_API_KEY").or_else(|| lookup("OPENAI_API_KEY"));
            pi = pi.provider_kind(nanocode::pi::ProviderKind::OpenAi).openai(
                nanocode::pi::OpenAiEndpoint {
                    base_url: url,
                    api_key,
                    subscription: false,
                    model_prefix: None,
                },
            );
        }
        Some("openai") => {
            let url = base_url
                .or_else(|| lookup("OPENAI_BASE_URL"))
                .unwrap_or_else(|| nanocode::pi::DEFAULT_OPENAI_BASE_URL.to_owned());
            let api_key = lookup("OPENAI_API_KEY");
            pi = pi.provider_kind(nanocode::pi::ProviderKind::OpenAi).openai(
                nanocode::pi::OpenAiEndpoint {
                    base_url: url,
                    api_key,
                    subscription: false,
                    model_prefix: None,
                },
            );
        }
        Some(custom) => {
            let env_prefix = custom
                .chars()
                .map(|ch| {
                    if ch.is_ascii_alphanumeric() {
                        ch.to_ascii_uppercase()
                    } else {
                        '_'
                    }
                })
                .collect::<String>();
            let url = base_url
                .or_else(|| lookup(&format!("{env_prefix}_BASE_URL")))
                .or_else(|| lookup("OPENAI_BASE_URL"))
                .ok_or_else(|| {
                    format!(
                        "Pi custom provider {custom:?} requires base_url (or {env_prefix}_BASE_URL)"
                    )
                })?;
            let api_key = lookup(&format!("{env_prefix}_API_KEY"))
                .or_else(|| lookup("OPENROUTER_API_KEY").filter(|_| url.contains("openrouter.ai")))
                .or_else(|| lookup("OPENAI_API_KEY"));
            pi = pi.provider_kind(nanocode::pi::ProviderKind::OpenAi).openai(
                nanocode::pi::OpenAiEndpoint {
                    base_url: url,
                    api_key,
                    subscription: false,
                    model_prefix: None,
                },
            );
        }
        None => {
            if let Some(url) = base_url {
                let api_key = lookup("OPENROUTER_API_KEY")
                    .filter(|_| url.contains("openrouter.ai"))
                    .or_else(|| lookup("OPENAI_API_KEY"));
                pi = pi.provider_kind(nanocode::pi::ProviderKind::OpenAi).openai(
                    nanocode::pi::OpenAiEndpoint {
                        base_url: url,
                        api_key,
                        subscription: false,
                        model_prefix: None,
                    },
                );
            }
        }
    }
    Ok(pi)
}

#[derive(Clone, Debug)]
pub enum CuaMode {
    Cli,
    Disabled,
    Driver {
        path: PathBuf,
        home: PathBuf,
        nanocode_home: PathBuf,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CacheTtlConfig {
    Claude(nanocode::claude::CacheTtl),
    Codex(nanocode::codex::PromptCacheTtl),
}

#[derive(Clone)]
pub struct HostConfig {
    pub workspace: PathBuf,
    pub session_context: std::sync::Arc<nanocode_home::SessionContext>,
    pub store: Option<SessionStore>,
    pub gates: Option<nanocode_agent_host::GateLogs>,
    pub subagents: Subagents,
    pub replace: bool,
    pub cua: CuaMode,
    pub runners: Vec<Runner>,
    pub runner_servers: Vec<RunnerServerConfig>,
    pub gateway: Option<Gateway>,
    pub google: crate::cli::GoogleArgs,
    pub google_override: Option<nanocode::antigravity::GoogleConfig>,
    pub auth_mode: crate::cli::AuthModeArg,
    pub system_prompt: Option<String>,
    pub clients: ModelClients,
    pub headless: bool,
    pub cyber_access_program: Option<nanocode::codex::CyberAccessProgram>,
    pub cache_ttl: Option<CacheTtlConfig>,
    pub pi_endpoint: Option<PiEndpointConfig>,
    pub context_window: Option<u64>,
    pub max_output_tokens: Option<u32>,
    pub compact_instructions: bool,
    pub codex_direct: bool,
    pub direct_tools: Vec<String>,
    pub codesign: bool,
    pub skip_finish_check: bool,
    pub no_reasoning_replay: bool,
    pub tool_output_token_limit: Option<usize>,
    pub lean_tool_arguments: bool,
    pub working_state: Option<nanocode::oai::session::working_state::WorkingStatePolicy>,
    pub hedge: nanocode::hedge::HedgePolicy,
}

#[derive(Clone)]
pub struct Gateway {
    route: nanocode::codex::transport::ResponsesGateway,
    auth: nanocode::codex::OpenAiAuth,
    credential: &'static str,
    base_url: String,
}

impl Gateway {
    pub fn serves(&self, model: &ModelSelection) -> bool {
        model
            .as_codex()
            .is_none_or(|model| self.route.serves(model))
    }

    pub fn check(&self, model: &ModelSelection) -> Result<()> {
        if self.serves(model) {
            return Ok(());
        }
        let served = ModelSelection::for_family(nanocode::HarnessFamily::Codex)
            .filter(|candidate| self.serves(candidate))
            .map(|candidate| candidate.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        Err(format!(
            "{model} is not available through the {} gateway; choose one of {served} or a Claude model",
            self.route.name()
        )
        .into())
    }

    pub const fn name(&self) -> &'static str {
        self.route.name()
    }

    pub fn compacts(&self, model: &ModelSelection) -> bool {
        model.as_codex().is_none() || self.route.supports_inline_compaction()
    }

    pub fn describe(&self) -> String {
        format!(
            "Codex via {} {} · credential {}",
            self.route.name(),
            self.base_url,
            self.credential
        )
    }
}

fn env_secret(name: &'static str) -> Option<(&'static str, String)> {
    std::env::var(name)
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map(|value| (name, value))
}

enum CrossProvider {
    ApiKey(String),
    Endpoint,
}

impl CrossProvider {
    fn from_env(keys: [&'static str; 2], bases: [&'static str; 2]) -> Option<Self> {
        match keys.into_iter().find_map(env_secret) {
            Some((_, key)) => Some(Self::ApiKey(key.trim().to_owned())),
            None => bases
                .into_iter()
                .find_map(env_secret)
                .map(|_| Self::Endpoint),
        }
    }

    fn openai() -> Option<Self> {
        Self::from_env(
            ["OPENAI_API_KEY", "NANOCODE_OPENAI_API_KEY"],
            ["OPENAI_BASE_URL", "NANOCODE_OPENAI_BASE_URL"],
        )
    }

    fn anthropic() -> Option<Self> {
        Self::from_env(
            ["ANTHROPIC_API_KEY", "NANOCODE_ANTHROPIC_API_KEY"],
            ["ANTHROPIC_BASE_URL", "NANOCODE_ANTHROPIC_BASE_URL"],
        )
    }
}

fn native_openai_responses_endpoint() -> String {
    match env_secret("OPENAI_BASE_URL").or_else(|| env_secret("NANOCODE_OPENAI_BASE_URL")) {
        Some((_, base)) => {
            let trimmed = base.trim().trim_end_matches('/');
            if trimmed.ends_with("/responses") {
                trimmed.to_owned()
            } else {
                format!("{trimmed}/responses")
            }
        }
        None => "https://api.openai.com/v1/responses".to_owned(),
    }
}

fn native_anthropic_base_url() -> String {
    match env_secret("ANTHROPIC_BASE_URL").or_else(|| env_secret("NANOCODE_ANTHROPIC_BASE_URL")) {
        Some((_, base)) => {
            let trimmed = base.trim().trim_end_matches('/');
            if let Some(stripped) = trimmed.strip_suffix("/messages") {
                stripped.to_owned()
            } else {
                trimmed.to_owned()
            }
        }
        None => "https://api.anthropic.com/v1".to_owned(),
    }
}

pub fn gateway(args: &GatewayArgs) -> Result<Option<Gateway>> {
    use nanocode::codex::{OpenAiAuth, transport::ResponsesGateway};
    let Some(kind) = args.gateway else {
        return Ok(None);
    };
    let account = || {
        args.cloudflare_account
            .clone()
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| {
                format!(
                    "--gateway {} needs --cloudflare-account or CLOUDFLARE_ACCOUNT_ID",
                    kind_name(kind)
                )
            })
    };
    let missing = |names: &str| -> Error {
        format!(
            "--gateway {} needs {names} in the environment",
            kind_name(kind)
        )
        .into()
    };
    let (mut route, auth, credential) = match kind {
        GatewayArg::Openrouter => {
            let (name, key) =
                env_secret("OPENROUTER_API_KEY").ok_or_else(|| missing("OPENROUTER_API_KEY"))?;
            (
                ResponsesGateway::openrouter(),
                OpenAiAuth::api_key(key),
                name,
            )
        }
        GatewayArg::Vercel => {
            let (name, key) = env_secret("AI_GATEWAY_API_KEY")
                .or_else(|| env_secret("VERCEL_OIDC_TOKEN"))
                .ok_or_else(|| missing("AI_GATEWAY_API_KEY or VERCEL_OIDC_TOKEN"))?;
            (ResponsesGateway::vercel(), OpenAiAuth::api_key(key), name)
        }
        GatewayArg::Cloudflare => {
            let (name, key) = env_secret("CLOUDFLARE_API_TOKEN")
                .ok_or_else(|| missing("CLOUDFLARE_API_TOKEN"))?;
            let mut route = ResponsesGateway::cloudflare(account()?);
            if let Some(gateway) = args
                .cloudflare_gateway
                .clone()
                .filter(|value| !value.trim().is_empty())
            {
                route = route.gateway_id(gateway);
            }
            (route, OpenAiAuth::api_key(key), name)
        }
        GatewayArg::CloudflareGateway => {
            let gateway = args
                .cloudflare_gateway
                .clone()
                .filter(|value| !value.trim().is_empty())
                .ok_or("--gateway cloudflare-gateway needs --cloudflare-gateway or CLOUDFLARE_GATEWAY_ID")?;
            let mut route = ResponsesGateway::cloudflare_gateway(account()?, gateway);
            let gateway_token = env_secret("CF_AIG_TOKEN");
            if let Some((_, token)) = &gateway_token {
                route = route.gateway_token(token.clone());
            }
            match (
                env_secret("OPENAI_API_KEY"),
                gateway_token,
                env_secret("CLOUDFLARE_API_TOKEN"),
            ) {
                (Some((name, key)), _, _) => (route, OpenAiAuth::api_key(key), name),
                (None, Some(_), _) => (route, OpenAiAuth::gateway_managed(), "CF_AIG_TOKEN"),
                (None, None, Some((name, key))) => (route, OpenAiAuth::api_key(key), name),
                (None, None, None) => {
                    return Err(missing(
                        "OPENAI_API_KEY, CF_AIG_TOKEN or CLOUDFLARE_API_TOKEN",
                    ));
                }
            }
        }
    };
    if let Some(url) = &args.gateway_base_url {
        route = route.base_url(url.clone());
    }
    let base_url = route.api_base_url().to_owned();
    Ok(Some(Gateway {
        route,
        auth,
        credential,
        base_url,
    }))
}

const fn kind_name(kind: GatewayArg) -> &'static str {
    match kind {
        GatewayArg::Openrouter => "openrouter",
        GatewayArg::Vercel => "vercel",
        GatewayArg::Cloudflare => "cloudflare",
        GatewayArg::CloudflareGateway => "cloudflare-gateway",
    }
}

#[derive(Clone)]
pub struct Host {
    pub config: HostConfig,
    pub runtime: Nanocode,
    pub cua_unavailable: Option<String>,
    hand: std::sync::Arc<nanocode_sync::Atom<Option<nanocode::HandDescription>>>,
}

#[derive(Clone)]
pub(crate) struct TurnSettings {
    pub(crate) thinking: Thinking,
    pub(crate) tier: ServiceTier,
    pub(crate) compaction_trigger: Option<u64>,
}

impl TurnSettings {
    pub(crate) async fn prepare(
        &mut self,
        host: &Host,
        agent: &Agent,
        model: &ModelSelection,
        durable_id: &str,
        thinking: Option<Thinking>,
    ) -> Result<()> {
        let reopened = host
            .runtime
            .prepare_serial_turn_with_status(agent, durable_id)
            .await?;
        self.apply(agent, model, thinking, reopened).await
    }

    pub(crate) async fn apply(
        &mut self,
        agent: &Agent,
        model: &ModelSelection,
        thinking: Option<Thinking>,
        reopened: bool,
    ) -> Result<()> {
        if reopened {
            crate::app::apply_tier(agent, model, self.tier).await?;
            if let Some(trigger) = self.compaction_trigger {
                agent.set_auto_compact_token_limit(Some(trigger)).await?;
            }
        }
        if let Some(level) = thinking.or(reopened.then_some(self.thinking)) {
            agent.set_thinking(level).await?;
            self.thinking = level;
        }
        Ok(())
    }
}

pub fn listener_notice(server: &nanocode::RunnerServer) -> String {
    let endpoint = server.endpoint();
    if server.token_supplied() {
        return format!(
            "listening {endpoint} · token from NANOCODE_RUNNER_TOKEN or --runner-token\nStart a hand: NANOCODE_RUNNER_TOKEN=… nc hand {endpoint}"
        );
    }
    let token = server.token();
    format!(
        "listening {endpoint} · token {token}\nStart a hand: NANOCODE_RUNNER_TOKEN={token} nc hand {endpoint}"
    )
}

fn claude_environment(hand: &nanocode::HandDescription) -> nanocode::claude::ClaudeEnvironment {
    let mut environment = nanocode::claude::ClaudeEnvironment::new();
    if let Some(directory) = &hand.workspace {
        environment = environment.working_directory(directory.as_str());
    }
    if let Some(described) = &hand.environment {
        if let Some(platform) = &described.platform {
            environment = environment.platform(platform.as_str());
        }
        if let Some(shell) = &described.shell {
            environment = environment.shell(shell.as_str());
        }
        if let Some(version) = &described.os_version {
            environment = environment.os_version(version.as_str());
        }
    }
    environment
}

fn codex_environment(hand: &nanocode::HandDescription) -> nanocode::agent::ExecutionEnvironment {
    let mut environment = nanocode::agent::ExecutionEnvironment::local();
    if let Some(directory) = &hand.workspace {
        environment = environment.working_directory(directory.as_str());
    }
    if let Some(shell) = hand
        .environment
        .as_ref()
        .and_then(|described| described.shell.as_deref())
    {
        environment = environment.shell(shell);
    }
    environment
}

impl Host {
    pub async fn build(
        config: HostConfig,
        model: &ModelSelection,
        thinking: Thinking,
    ) -> Result<Self> {
        let hedging = std::sync::Arc::new(nanocode::hedge::Hedging::new(config.hedge));
        let strict = config.auth_mode != crate::cli::AuthModeArg::Auto;
        let family = model.family();
        let mut builder = Nanocode::builder(std::sync::Arc::clone(&config.session_context))
            .without_default_backends();
        let mut cua_unavailable = None;
        let install = install_id(!config.headless, &config.session_context.nanocode_home);
        let identified = |client: ClaudeClient| {
            if client.uses_subscription() {
                client
            } else {
                client.with_install_id(install.clone())
            }
        };
        let (tempo_openai, tempo_claude, boundless) =
            match config.clients.tempo.as_ref().filter(|_| !strict) {
                Some(tempo) => (
                    Some(
                        tempo
                            .openai()
                            .raw_api_events(false)
                            .hedging(std::sync::Arc::clone(&hedging))
                            .build()?,
                    ),
                    Some(identified(tempo.claude())),
                    Some(
                        tempo
                            .boundless()
                            .raw_api_events(false)
                            .hedging(std::sync::Arc::clone(&hedging))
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
                            .hedging(std::sync::Arc::clone(&hedging))
                            .build()?,
                    ),
                    Some(
                        go.responses()
                            .raw_api_events(false)
                            .hedging(std::sync::Arc::clone(&hedging))
                            .build()?,
                    ),
                    Some(identified(go.claude()?)),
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
                            .hedging(std::sync::Arc::clone(&hedging))
                            .build()?,
                    ),
                    Some(identified(openrouter.claude()?)),
                ),
                None => (None, None),
            };
        let go_api = config.clients.opencode_go.clone();
        let route = |request: &nanocode::HarnessRequest| {
            Route::of(request.options.selected_provider()).ok()
        };
        let context_window = config.context_window;
        let listed = config.clients.listing_windows();
        let max_output = config.max_output_tokens;
        let compact_instructions = config.compact_instructions;
        let working_state = config.working_state;
        if let (Some(tokens), Some(maximum)) = (
            context_window,
            model
                .as_codex()
                .and_then(|model| model.context_window_limit()),
        ) && tokens > maximum
        {
            return Err(format!(
                "--context-window {tokens} is over {}'s window of {maximum} tokens",
                model.as_str()
            )
            .into());
        }
        let hand = std::sync::Arc::new(nanocode_sync::Atom::new(None::<nanocode::HandDescription>));
        let described = std::sync::Arc::clone(&hand);
        let codex_direct = config.codex_direct;
        let skip_finish_check = config.skip_finish_check;
        let no_reasoning_replay = config.no_reasoning_replay;
        let tool_output_token_limit = config.tool_output_token_limit;
        let lean_tool_arguments = config.lean_tool_arguments;
        let go_windows = config.clients.opencode_go.clone();
        let claude_go_windows = config.clients.opencode_go.clone();
        let openrouter_windows = config.clients.openrouter.clone();
        let claude_openrouter_windows = config.clients.openrouter.clone();
        let codex_anthropic = if !strict {
            CrossProvider::anthropic()
                .map(|credential| {
                    OpenAi::builder(match credential {
                        CrossProvider::ApiKey(key) => nanocode::codex::OpenAiAuth::api_key(key),
                        CrossProvider::Endpoint => nanocode::codex::OpenAiAuth::gateway_managed(),
                    })
                    .api_base_url(native_anthropic_base_url())
                    .transport(nanocode::codex::transport::ResponsesTransport::Https)
                    .history(nanocode::codex::transport::ResponsesHistory::FullReplay)
                    .store(false)
                    .raw_api_events(false)
                    .hedging(std::sync::Arc::clone(&hedging))
                    .build()
                })
                .transpose()?
        } else {
            None
        };
        let claude_openai = if !strict {
            CrossProvider::openai().map(|credential| match credential {
                CrossProvider::ApiKey(key) => {
                    ClaudeClient::with_api_key(native_openai_responses_endpoint(), key)
                }
                CrossProvider::Endpoint => ClaudeClient::with_auth_headers(
                    ClaudeClient::http_client(),
                    native_openai_responses_endpoint(),
                    Default::default(),
                ),
            })
        } else {
            None
        };
        if !strict || family == nanocode::HarnessFamily::Codex {
            let codex_cache_ttl = match config.cache_ttl {
                Some(CacheTtlConfig::Codex(ttl)) => Some(ttl),
                _ => None,
            };
            let openai = match (&config.clients.openai, &config.gateway) {
                (Some(openai), _) => openai(),
                (None, Some(gateway)) => {
                    gateway.check(model)?;
                    OpenAi::builder(gateway.auth.clone()).responses_gateway(gateway.route.clone())
                }
                (None, None) => OpenAi::builder(nanocode::codex::OpenAiAuth::managed_chatgpt(
                    std::sync::Arc::new(HomeChatGpt {
                        home: config.session_context.nanocode_home.clone(),
                        loaded: nanocode_sync::OnceCell::new(),
                    }),
                )),
            }
            .raw_api_events(false)
            .cyber_access_program(config.cyber_access_program)
            .prompt_cache_ttl(codex_cache_ttl)
            .hedging(std::sync::Arc::clone(&hedging))
            .build()?;
            let codex = CodexHarness::new(openai)
                .client_for(move |request| match route(request) {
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
                    Some(Route::Native) | None if request.model.is_anthropic_model() => {
                        codex_anthropic.clone()
                    }
                    _ => None,
                })
                .direct_tools_for(move |_| codex_direct)
                .direct_subagents(config.subagents == Subagents::AllModels)
                .headless(config.headless)
                .codesign(config.codesign)
                .configure(move |builder| {
                    let window = context_window
                        .or_else(|| {
                            listed_window(listed.as_ref(), builder.selected_model().as_str())
                        })
                        .or_else(|| {
                            go_windows
                                .as_ref()
                                .and_then(|go| go.window(builder.selected_model().as_str()))
                        })
                        .or_else(|| {
                            openrouter_windows.as_ref().and_then(|openrouter| {
                                openrouter.window(builder.selected_model().as_str())
                            })
                        });
                    let builder = match window {
                        Some(tokens) => builder.context_window_tokens(tokens),
                        None => builder,
                    };
                    let builder = match max_output {
                        Some(tokens) if !Model::ALL.contains(&builder.selected_model()) => {
                            builder.max_output_tokens(u64::from(tokens))
                        }
                        _ => builder,
                    };
                    let builder = if compact_instructions
                        && !Model::ALL.contains(&builder.selected_model())
                    {
                        builder.compact_instructions()
                    } else {
                        builder
                    };
                    let builder = match working_state {
                        Some(policy) => builder.working_state(policy),
                        None => builder,
                    };
                    let builder = builder
                        .omit_custom_model_reasoning(no_reasoning_replay)
                        .lean_custom_tool_arguments(lean_tool_arguments);
                    let builder = match tool_output_token_limit {
                        Some(tokens) => builder.custom_tool_output_tokens(tokens),
                        None => builder,
                    };
                    let builder = if skip_finish_check {
                        builder.finish_check(false)
                    } else {
                        builder
                    };
                    Ok(match &*described.get() {
                        Some(hand) => builder.execution_environment(codex_environment(hand)),
                        None => builder,
                    })
                });
            builder = builder.openai(codex);
        }
        if !strict || family == nanocode::HarnessFamily::Claude {
            let described = std::sync::Arc::clone(&hand);
            let listed = config.clients.listing_windows();
            let claude_cache_ttl = match config.cache_ttl {
                Some(CacheTtlConfig::Claude(ttl)) => Some(ttl),
                _ => None,
            };
            let claude = ClaudeHarness::new(identified(
                config.clients.claude.as_ref().map_or_else(
                    || ClaudeClient::signed_in(std::sync::Arc::clone(&config.session_context)),
                    |claude| claude(),
                ),
            ))
            .client_for(move |request| match route(request) {
                Some(Route::Tempo) => tempo_claude.clone(),
                Some(Route::OpenCodeGo) => go_claude.clone(),
                Some(Route::OpenRouter) => openrouter_claude.clone(),
                Some(Route::Native) | None if request.model.is_openai_model() => {
                    claude_openai.clone()
                }
                _ => None,
            })
            .direct_subagents(config.subagents == Subagents::AllModels)
            .headless(config.headless)
            .codesign(config.codesign)
            .configure(move |builder| {
                let builder = builder
                    .hedging(std::sync::Arc::clone(&hedging))
                    .omit_custom_model_thinking(no_reasoning_replay);
                let builder = match claude_cache_ttl {
                    Some(nanocode::claude::CacheTtl::OneHour) => builder.cache_one_hour(),
                    Some(nanocode::claude::CacheTtl::FiveMinutes) => builder.cache_five_minutes(),
                    None => builder,
                };
                let builder = if skip_finish_check {
                    builder.skip_finish_check(true).finish_check(false)
                } else {
                    builder
                };
                let builder = match max_output {
                    Some(tokens) => builder.max_tokens(tokens),
                    None if builder.knows_max_tokens() => builder,
                    None => builder.max_tokens(Tempo::OUTPUT_TOKENS),
                };
                let window = context_window
                    .or_else(|| listed_window(listed.as_ref(), builder.selected_model()))
                    .or_else(|| {
                        claude_go_windows
                            .as_ref()
                            .and_then(|go| go.window(builder.selected_model()))
                    })
                    .or_else(|| {
                        claude_openrouter_windows
                            .as_ref()
                            .and_then(|openrouter| openrouter.window(builder.selected_model()))
                    });
                let builder = match window {
                    Some(tokens) => builder.context_window_tokens(tokens),
                    None => builder,
                };
                Ok(match &*described.get() {
                    Some(hand) => builder.environment(claude_environment(hand)),
                    None => builder,
                })
            });
            builder = builder.claude(claude);
        }
        if !strict || family.as_str() == nanocode::pi::FAMILY {
            let mut pi = config
                .clients
                .pi
                .clone()
                .unwrap_or_default()
                .headless(config.headless);
            if !config.replace {
                let files = config
                    .session_context
                    .project_instructions_cached(&config.workspace);
                pi = pi.context_files(
                    files
                        .sources
                        .iter()
                        .map(|source| nanocode::pi::ContextFile {
                            path: source.path.display().to_string(),
                            content: source.text.clone(),
                        })
                        .collect(),
                );
            }
            if let Some(tokens) = config.max_output_tokens {
                pi = pi.max_output_tokens(tokens);
            }
            if let Some(tokens) = config.context_window {
                pi = pi.context_window_tokens(tokens);
            }
            if config.clients.pi.is_none() {
                let process_env: Vec<(String, String)> = std::env::vars().collect();
                pi = configure_pi_harness(pi, config.pi_endpoint.as_ref(), &process_env)?;
            }
            builder = builder.pi(pi);
        }
        if !strict || family.as_str() == FAMILY {
            let google_args = config.google.clone();
            let google_override = config.google_override.clone();
            let google_home = config.session_context.nanocode_home.clone();
            let google = config
                .clients
                .antigravity
                .clone()
                .unwrap_or_default()
                .resolve_google(move || {
                    let args = google_args.clone();
                    let pinned = google_override.clone();
                    let home = google_home.clone();
                    Box::pin(async move {
                        if let Some(config) = pinned {
                            return Ok(config);
                        }
                        args.resolved_config(&home)
                            .await
                            .map_err(nanocode::NanocodeError::InvalidRequest)
                    })
                })
                .direct_subagents(config.subagents == Subagents::AllModels)
                .context_window_tokens(config.context_window);
            builder = builder.google(google);
        }
        builder = builder
            .workspace(config.workspace.clone())
            .tool_environment(config.clients.tool_environment.clone())
            .direct_code_tools(config.direct_tools.clone());
        if let Some(instructions) = &config.system_prompt {
            builder = builder.instructions(instructions.as_str());
        }
        if config.replace {
            builder = builder.without_cua().runner_management(false);
        } else {
            match &config.cua {
                CuaMode::Disabled => {
                    builder = builder.without_cua();
                }
                CuaMode::Driver {
                    path,
                    home,
                    nanocode_home,
                } => {
                    let result = match nanocode_computer_repl::driver::ComputerConfig::cua_driver_at(
                        path,
                        home,
                        nanocode_home,
                    ) {
                        Ok(cua_config) => {
                            nanocode_computer_repl::driver::ComputerTools::connect(cua_config).await
                        }
                        Err(error) => Err(error),
                    };
                    let computer = match result {
                        Ok(computer) => computer,
                        Err(error) => nanocode_computer_repl::driver::ComputerTools::unavailable(
                            error.to_string(),
                        ),
                    };
                    cua_unavailable = computer.unavailable_reason().map(str::to_owned);
                    builder = builder.without_cua().tool_provider(computer);
                }
                CuaMode::Cli => {}
            }
            if !config.clients.mcp_servers.is_empty() {
                let mcp = config
                    .clients
                    .mcp_servers
                    .iter()
                    .fold(
                        match config.headless {
                            true => nanocode::tools::mcp::Mcp::builder().on_demand(),
                            false => nanocode::tools::mcp::Mcp::builder(),
                        },
                        |mcp, (name, server)| mcp.server(name, server.clone()),
                    )
                    .build()?;
                builder = builder.tool_provider(mcp);
            }
        }
        if let Some(dispatch) = config.clients.mcp() {
            builder = builder.tool_provider(dispatch.clone());
        }
        for runner in &config.runners {
            builder = builder.runner(runner.clone());
        }
        for server in &config.runner_servers {
            builder = builder.runner_server(server.clone());
        }
        builder = match &config.store {
            Some(store) => builder.durability(store.clone()),
            None => builder.durability(nanocode::durability::MemoryStore::new()?),
        };
        if let Some(gates) = &config.gates {
            builder = builder.gate_turns(std::sync::Arc::clone(gates.facts()));
        }
        if config.subagents == Subagents::Off {
            builder = builder.without_subagents();
        }
        let builder = builder.harness_model(model.clone()).thinking(thinking);
        let runtime = builder.build()?;
        if let Some(subagents) = runtime.subagents() {
            if strict {
                subagents.update_spawn_policy(|policy| {
                    policy.models = Some(vec![model.clone()]);
                    policy.default_model = Some(model.clone());
                });
            } else if let Some(tempo) = &config.clients.tempo {
                tempo.offer(subagents, !config.headless);
            }
        }
        Ok(Self {
            config,
            runtime,
            cua_unavailable,
            hand,
        })
    }

    pub(crate) async fn replacement_hand(&self) -> Result<()> {
        let pool = self.runtime.runner_pool();
        if self.config.replace {
            let hand = pool.code_mode_executors().require_replacement().await?;
            self.hand.set(Some(hand));
        } else if let Some((_, description)) = pool.replacement_hand().await {
            self.hand
                .set(description.filter(|description| !description.tools_only));
        }
        Ok(())
    }

    pub async fn start(
        &self,
        model: &ModelSelection,
        thinking: Thinking,
        route: Route,
    ) -> Result<(Agent, AgentEvents)> {
        self.window_listed(model).await?;
        self.replacement_hand().await?;
        let spawn = match route.provider() {
            Some(provider) => self.runtime.spawn().provider(provider),
            None => self.runtime.spawn(),
        };
        Ok(spawn
            .harness_model(model.clone())
            .thinking(thinking)
            .build()
            .await?)
    }

    pub(crate) async fn fork_side(&self, parent: &Agent) -> Result<(Agent, AgentEvents)> {
        let request = nanocode::ForkRequest::latest().side_conversation();
        let Some(gates) = &self.config.gates else {
            return Ok(parent.fork(request).await?);
        };
        let id = nanocode::platform::uuid_v7().to_string();
        let facts = gates.facts();
        facts.bind(&id, &facts.log(parent.session_id()).extract())?;
        let turns = nanocode_agent::GateTurns::open(facts.log(&id), &id).await?;
        let (side, events) = parent.fork(request.session_id(id)).await?;
        Ok((side.with_durable_turns(std::sync::Arc::new(turns)), events))
    }

    pub async fn reopen_gates(
        &self,
        session_id: &str,
        model: &ModelSelection,
        thinking: Thinking,
        route: Route,
    ) -> Result<(Agent, AgentEvents)> {
        self.window_listed(model).await?;
        self.replacement_hand().await?;
        let spawn = match route.provider() {
            Some(provider) => self.runtime.spawn().provider(provider),
            None => self.runtime.spawn(),
        };
        Ok(spawn
            .session_id(session_id)
            .harness_model(model.clone())
            .thinking(thinking)
            .build()
            .await?)
    }

    pub async fn open(
        &self,
        store: &SessionStore,
        stored: nanocode::durability::StoredSession,
    ) -> Result<(Agent, AgentEvents)> {
        self.window_listed(&stored.summary.record.model).await?;
        self.replacement_hand().await?;
        Ok(self.runtime.open_loaded_owned(store, stored).await?)
    }

    async fn window_listed(&self, model: &ModelSelection) -> Result<()> {
        if self.config.context_window.is_none() && !native_model(model) {
            self.config.clients.listed().await?;
        }
        Ok(())
    }
}

fn listed_window(listing: Option<&Listing>, model: &str) -> Option<u64> {
    listing?
        .get()?
        .as_ref()
        .ok()?
        .windows
        .iter()
        .find(|(listed, _)| listed.as_str() == model)
        .map(|(_, tokens)| *tokens)
}

pub fn parse_model(value: &str) -> Result<ModelSelection> {
    let value = value.trim();
    if let Some(model) = Model::known(value) {
        return Ok(ModelSelection::Codex(model));
    }
    if let Some(model) = claude_model(value) {
        return Ok(ModelSelection::Claude(model));
    }
    Err(unknown_model(value, &ModelClients::default()))
}

fn claude_model(value: &str) -> Option<ClaudeModel> {
    let lower = value.to_ascii_lowercase();
    lower.parse().ok().or_else(|| {
        let name = lower.strip_prefix("claude-").unwrap_or(&lower);
        format!("claude-{}", name.replace('.', "-")).parse().ok()
    })
}

fn unknown_model(value: &str, clients: &ModelClients) -> Error {
    let known = crate::models::catalog(clients)
        .into_iter()
        .flat_map(|group| group.models)
        .filter(|(route, _, _)| *route == Route::Native)
        .map(|(_, model, _)| model.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!("unknown model {value:?}; known models: {known}; models the Tempo gateway serves are named {}<model> ('nanocode models' lists them)", Tempo::PREFIX).into()
}

pub fn parse_thinking(value: &str) -> Result<Thinking> {
    Thinking::ALL
        .into_iter()
        .find(|thinking| thinking.as_str().eq_ignore_ascii_case(value.trim()))
        .ok_or_else(|| {
            let known = Thinking::ALL.map(Thinking::as_str).join(", ");
            format!("unknown thinking level {value:?}; expected one of {known}").into()
        })
}

pub fn parse_tier(value: &str) -> Result<ServiceTier> {
    match value {
        "standard" => Ok(ServiceTier::Standard),
        "fast" => Ok(ServiceTier::Fast),
        "ultrafast" => Ok(ServiceTier::Ultrafast),
        other => Err(format!("unknown service tier {other:?}").into()),
    }
}

fn install_id(drawn: bool, home: &Path) -> String {
    let path = home.join("install_id");
    if let Ok(id) = std::fs::read_to_string(&path)
        && nanocode_platform::Uuid::parse_str(&id).is_ok()
    {
        return id;
    }
    let id = nanocode_platform::uuid_v4().to_string();
    let saved = id.clone();
    let save = move || {
        let _ = path
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&path, &saved));
    };
    if drawn {
        nanocode_platform::spawn_task(async move {
            crate::app::FIRST_FRAME.wait().await;
            drop(nanocode_platform::spawn_blocking(save).await);
        });
    } else {
        save();
    }
    id
}

struct HomeChatGpt {
    home: PathBuf,
    loaded: nanocode_sync::OnceCell<nanocode::codex::OpenAiAuth>,
}

impl HomeChatGpt {
    async fn load(
        &self,
    ) -> std::result::Result<&nanocode::codex::OpenAiAuth, nanocode::codex::OpenAiAuthError> {
        self.loaded
            .get_or_try_init(|| async {
                let home = self.home.clone();
                nanocode_platform::spawn_blocking(move || {
                    nanocode::codex::auth::load_chatgpt_home_account_from(&home, None)
                })
                .await
                .map_err(|error| {
                    nanocode::codex::OpenAiAuthError::Unavailable(error.to_string().into())
                })?
            })
            .await
    }
}

impl nanocode::codex::auth::OpenAiAuthSource for HomeChatGpt {
    fn validate(&self) -> std::result::Result<(), nanocode::codex::OpenAiAuthError> {
        Ok(())
    }

    fn snapshot(
        &self,
    ) -> nanocode::codex::auth::OpenAiAuthFuture<
        '_,
        std::result::Result<nanocode::codex::OpenAiAuthSnapshot, nanocode::codex::OpenAiAuthError>,
    > {
        Box::pin(async move { self.load().await?.snapshot().await })
    }

    fn recover_unauthorized(
        &self,
        rejected: &nanocode::codex::OpenAiAuthSnapshot,
    ) -> nanocode::codex::auth::OpenAiAuthFuture<
        '_,
        std::result::Result<(), nanocode::codex::OpenAiAuthError>,
    > {
        let rejected = rejected.clone();
        Box::pin(async move { self.load().await?.recover_unauthorized(&rejected).await })
    }

    fn recover_throttled(
        &self,
        rejected: &nanocode::codex::OpenAiAuthSnapshot,
        wait: Option<std::time::Duration>,
    ) -> nanocode::codex::auth::OpenAiAuthFuture<
        '_,
        std::result::Result<bool, nanocode::codex::OpenAiAuthError>,
    > {
        let rejected = rejected.clone();
        Box::pin(async move { self.load().await?.recover_throttled(&rejected, wait).await })
    }
}

pub fn home_dir(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(home) = explicit {
        return Ok(home.to_path_buf());
    }
    let home = nanocode_home::AgentHome::from_env()?;
    Ok(home.nanocode_home().to_path_buf())
}

async fn home_gates(home: &Path) -> Result<nanocode::gates::SharedGates> {
    Ok(nanocode_store_sqlite::home_gates(home).await?)
}

pub async fn open_gate_listing(
    home: &Path,
    model: Option<&ModelSelection>,
) -> Result<SessionStore> {
    let extract: std::sync::Arc<dyn nanocode::gates::Extract> = match model {
        Some(model) => gate_extract(model)?,
        None => std::sync::Arc::new(nanocode::gates::ClaudeExtract::new(Vec::new())),
    };
    let (store, _) = nanocode_agent_host::gate_sessions(home_gates(home).await?, extract);
    Ok(nanocode::session_store(store)?)
}

fn gate_extract(model: &ModelSelection) -> Result<std::sync::Arc<dyn nanocode::gates::Extract>> {
    let family = model.family();
    family_extract(&family).ok_or_else(|| {
        format!(
            "sessions keep a gate log for Codex, Claude and Antigravity, and {} runs on {family}",
            model.as_str()
        )
        .into()
    })
}

pub async fn open_gate_store(
    home: &Path,
    model: &ModelSelection,
    headless: bool,
) -> Result<(SessionStore, nanocode_agent_host::GateLogs)> {
    let extract = gate_extract(model)?;
    let (store, gates) = nanocode_agent_host::gate_sessions(home_gates(home).await?, extract);
    let store = nanocode::session_store(store)?;
    let store = if headless {
        store.with_deferred_start()
    } else {
        store
    };
    Ok((store, gates))
}

fn family_extract(
    family: &nanocode::HarnessFamily,
) -> Option<std::sync::Arc<dyn nanocode::gates::Extract>> {
    match family {
        family if *family == nanocode::HarnessFamily::Codex => Some(std::sync::Arc::new(
            nanocode::gates::CodexExtract::new(false, Vec::new()),
        )),
        family if *family == nanocode::HarnessFamily::Claude => Some(std::sync::Arc::new(
            nanocode::gates::ClaudeExtract::new(Vec::new()),
        )),
        family if family.as_str() == FAMILY => Some(std::sync::Arc::new(
            nanocode::gates::AntigravityExtract::new(Vec::new()),
        )),
        family if family.as_str() == nanocode::pi::FAMILY => {
            Some(std::sync::Arc::new(nanocode::pi::PiExtract::new(vec![
                "exec".into(),
                "wait".into(),
            ])))
        }
        _ => None,
    }
}

const HAND_RELAY: &str = "wss://nanocode.xyz/api/hands";
const HAND_PAGE: &str = "https://nanocode.xyz/hand";

pub fn tab_notice(link: &str) -> String {
    format!(
        "Make a browser tab this session's hand. Open the link and click Attach. \
         The session starts once the tab attaches.\n{link}"
    )
}

pub struct RunnerConfigs {
    pub runners: Vec<Runner>,
    pub servers: Vec<RunnerServerConfig>,
    pub tab: Option<String>,
}

pub fn runner_configs(args: &RemoteArgs) -> Result<RunnerConfigs> {
    let mut runners = Vec::new();
    let mut servers = Vec::new();
    if args.tab {
        let mut bytes = [0u8; 32];
        nanocode_platform::fill_random(&mut bytes)?;
        let token = bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        let mut runner = Runner::connect(format!("{HAND_RELAY}?role=brain&wait"))
            .token(&token)
            .replace();
        if let Some(name) = &args.runner_name {
            runner = runner.name(name);
        }
        if let Some(ms) = args.runner_call_timeout_ms {
            runner = runner.call_timeout(std::time::Duration::from_millis(ms));
        }
        runners.push(runner);
        return Ok(RunnerConfigs {
            runners,
            servers,
            tab: Some(format!("{HAND_PAGE}#url={HAND_RELAY}&token={token}")),
        });
    }
    let token = args.runner_token.as_deref().or(crate::runner_token());
    match (&args.runner_connect, args.runner_host) {
        (Some(url), _) => {
            let token =
                token.ok_or("--runner-connect requires --runner-token or NANOCODE_RUNNER_TOKEN")?;
            let mut runner = Runner::connect(url).token(token);
            if let Some(name) = &args.runner_name {
                runner = runner.name(name);
            }
            runner = match args.runner_mode.unwrap_or_default() {
                RunnerModeArg::Alongside => runner.alongside(),
                RunnerModeArg::Replace => runner.replace(),
            };
            if let Some(workspace) = &args.runner_workspace {
                runner = runner.workspace(workspace.clone());
            }
            if let Some(ms) = args.runner_call_timeout_ms {
                runner = runner.call_timeout(std::time::Duration::from_millis(ms));
            }
            if let Some(ms) = args.runner_connect_timeout_ms {
                runner = runner.connect_within(std::time::Duration::from_millis(ms));
            }
            runners.push(runner);
        }
        (None, Some(address)) => {
            let mut server = RunnerServerConfig::listen(address.to_string());
            if let Some(token) = token {
                server = server.token(token);
            }
            server = match args.runner_mode.unwrap_or_default() {
                RunnerModeArg::Alongside => server.alongside(),
                RunnerModeArg::Replace => server.replace(),
            };
            if let Some(workspace) = &args.runner_workspace {
                server = server.workspace(workspace.clone());
            }
            if let Some(ms) = args.runner_call_timeout_ms {
                server = server.call_timeout(std::time::Duration::from_millis(ms));
            }
            servers.push(server);
        }
        (None, None) if args.runner_mode == Some(RunnerModeArg::Replace) => {
            return Err("replace mode requires --runner-connect or --runner-host".into());
        }
        (None, None) => {}
    }
    Ok(RunnerConfigs {
        runners,
        servers,
        tab: None,
    })
}
