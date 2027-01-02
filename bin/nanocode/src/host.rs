use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use nanocode::{
    ClaudeHarness, ClaudeModel, CodexHarness, HarnessFamily, Model, ModelSelection, Nanocode,
    OpenAi, Runner, RunnerServerConfig, Thinking,
    agent::{Agent, AgentEvents},
    antigravity::{AntigravityHarness, FAMILY, GoogleBuilder},
    claude::ClaudeClient,
    codex::transport::ApiFormat,
    durability::SessionStore,
    freehand::FreehandBuilder,
    grok::GrokBuilder,
    pi::PiBuilder,
};
pub use nanocode_embed::host::{
    EmbedClients, Error, Result, claude_model, parse_model, parse_thinking, parse_tier,
};
#[cfg(test)]
pub(crate) use nanocode_embed::host::{PiEndpointConfig, configure_pi_harness};

use crate::{
    cli::{AuthModeArg, GatewayArg, GatewayArgs, GoogleArgs, RemoteArgs, RunnerModeArg},
    custom_endpoint::{
        self,
        resolve::{AnthropicEndpoint, OpenAiEndpoint},
    },
    offline::OfflineModel,
    opencode_go::{Api, OpenCodeGo},
    openrouter::OpenRouter,
    tempo::Tempo,
};

type WarmUp = std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>;
pub(crate) type Answer = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;
pub(crate) type Notices = std::pin::Pin<Box<dyn nanocode_sync::Stream<Item = String> + Send>>;

pub(crate) type Listing = Arc<nanocode_sync::SetOnce<std::result::Result<Listed, String>>>;

pub(crate) struct Listed {
    pub(crate) models: Vec<Model>,
    pub(crate) windows: Vec<(Model, u64)>,
}

#[derive(Clone)]
enum Served {
    Fixed(Arc<[Model]>),
    Listed(String, Listing),
}

#[derive(Clone, Default)]
pub struct ModelClients {
    pub(crate) embed: EmbedClients,
    native_openai: Option<Arc<dyn Fn() -> nanocode::codex::OpenAiBuilder + Send + Sync>>,
    custom_openai: Option<OpenAiEndpoint>,
    session_endpoint: bool,
    tool_environment: Vec<(String, String)>,
    mcp_servers: Vec<(String, nanocode::tools::mcp::McpServer)>,
    models: Option<Served>,
    custom_claude_endpoint: Option<AnthropicEndpoint>,
    subscriptions_only: bool,
    unlisted: Option<HarnessFamily>,
    warm_up: Option<Arc<dyn Fn() -> WarmUp + Send + Sync>>,
    status: Option<Arc<dyn Fn() -> Option<String> + Send + Sync>>,
    notices: Option<Arc<dyn Fn() -> Notices + Send + Sync>>,
    answer: Option<Answer>,
    panel: Option<PanelSource>,
    tempo: Option<Tempo>,
    opencode_go: Option<OpenCodeGo>,
    openrouter: Option<OpenRouter>,
    offline: Option<crate::offline::OfflineServer>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Route {
    #[default]
    Native,
    Tempo,
    Boundless,
    OpenCodeGo,
    OpenRouter,
    Offline,
}

impl Route {
    pub const fn provider(self) -> Option<&'static str> {
        match self {
            Self::Native => None,
            Self::Tempo => Some(Tempo::NAME),
            Self::Boundless => Some(Tempo::BOUNDLESS),
            Self::OpenCodeGo => Some(OpenCodeGo::NAME),
            Self::OpenRouter => Some(OpenRouter::NAME),
            Self::Offline => Some(crate::offline::PROVIDER_NAME),
        }
    }

    pub fn of(provider: Option<&str>) -> Result<Self> {
        match provider {
            None => Ok(Self::Native),
            Some(Tempo::NAME) => Ok(Self::Tempo),
            Some(Tempo::BOUNDLESS) => Ok(Self::Boundless),
            Some(OpenCodeGo::NAME) => Ok(Self::OpenCodeGo),
            Some(OpenRouter::NAME) => Ok(Self::OpenRouter),
            Some(crate::offline::PROVIDER_NAME) => Ok(Self::Offline),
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
            Self::Offline => model.as_str().to_owned(),
        }
    }
}

pub fn follows_harness(
    clients: &ModelClients,
    route: Route,
    model: &ModelSelection,
    family: &HarnessFamily,
) -> bool {
    match route {
        Route::Native if model.family().as_str() == FAMILY || family.as_str() == FAMILY => false,
        Route::Native
            if model.family().as_str() == nanocode::grok::FAMILY
                || family.as_str() == nanocode::grok::FAMILY =>
        {
            model.family().as_str() == nanocode::grok::FAMILY
                && family.as_str() == nanocode::grok::FAMILY
        }
        Route::Tempo | Route::Boundless if family.as_str() == nanocode::freehand::FAMILY => true,
        _ if family.as_str() == nanocode::freehand::FAMILY => false,
        Route::Native if family.as_str() == nanocode::pi::FAMILY => true,
        Route::Native if *family == HarnessFamily::Claude && model.is_openai_model() => {
            matches!(custom_endpoint::claude_openai(clients), Ok(Some(_)))
        }
        Route::Native if *family == HarnessFamily::Codex && model.is_anthropic_model() => {
            matches!(custom_endpoint::codex_anthropic(clients), Ok(Some(_)))
        }
        Route::Native => true,
        Route::Tempo => {
            model.as_claude().is_none()
                && model
                    .as_codex()
                    .is_none_or(|model| !Model::ALL.contains(&model))
        }
        Route::Offline => *family == HarnessFamily::Codex || *family == HarnessFamily::Claude,
        Route::Boundless | Route::OpenCodeGo | Route::OpenRouter => false,
    }
}

fn native_model(model: &ModelSelection) -> bool {
    model.family().as_str() == FAMILY
        || model.family().as_str() == nanocode::grok::FAMILY
        || model.as_str().parse::<ClaudeModel>().is_ok()
        || Model::known(model.as_str()).is_some_and(|known| Model::ALL.contains(&known))
}

pub fn on_harness(model: &ModelSelection, family: &HarnessFamily) -> ModelSelection {
    let moved = ModelSelection::new(family.clone(), model.as_str());
    if family.as_str() == nanocode::freehand::FAMILY {
        return moved;
    }
    match (
        moved.as_codex().filter(|known| !known.is_custom()),
        moved.as_claude(),
    ) {
        (Some(model), _) => ModelSelection::Codex(model),
        (_, Some(model)) => ModelSelection::Claude(model),
        _ => moved,
    }
}

pub(crate) fn harness_mismatch(
    route: Route,
    model: &ModelSelection,
    family: &HarnessFamily,
) -> String {
    if family.as_str() == nanocode::freehand::FAMILY {
        return format!(
            "the freehand harness runs only on Tempo models and {} is not one; choose a {}<model>, such as {}gpt-6.2-sol",
            route.label(model),
            Tempo::PREFIX,
            Tempo::PREFIX
        );
    }
    format!(
        "model {} does not belong to the {family} harness",
        route.label(model)
    )
}

pub(crate) fn spend_cap(
    value: Option<&str>,
    model: &ModelSelection,
) -> Result<Option<nanocode::UsdAmount>> {
    let Some(value) = value else {
        return Ok(None);
    };
    if model.family().as_str() != nanocode::freehand::FAMILY {
        return Err("--spend-cap applies to the freehand harness".into());
    }
    serde_json::from_value(serde_json::Value::from(value.trim_start_matches('$')))
        .map(Some)
        .map_err(|error| format!("--spend-cap: {error}").into())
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
    pub fn claude(mut self, claude: impl Fn() -> ClaudeClient + Send + Sync + 'static) -> Self {
        self.embed = self.embed.claude(claude);
        self
    }

    pub(crate) fn subscriptions(mut self, directory: PathBuf) -> Self {
        self.subscriptions_only = true;
        let auth = nanocode::codex::OpenAiAuth::chatgpt_in(directory.clone());
        self.openai(move || OpenAi::builder(auth.clone()))
            .claude(move || ClaudeClient::subscription_in(directory.clone()))
    }

    pub(crate) fn check_auth_model(&self, route: Route, model: &ModelSelection) -> Result<()> {
        if self.subscriptions_only
            && !(route == Route::Native
                && (model.as_claude().is_some()
                    || model.as_codex().is_some_and(|model| !model.is_custom())))
        {
            return Err(
                "--auth-home requires a native Codex or Claude model on its own harness".into(),
            );
        }
        self.check_offline_model(route, model)?;
        if route == Route::Native
            && model.family() == HarnessFamily::Codex
            && model.is_anthropic_model()
            && let Some(source) = custom_endpoint::anthropic_bearer_source(self)
        {
            return Err(format!(
                "{source} uses Bearer authentication, which the Codex harness cannot send to an Anthropic endpoint; use --harness claude or set an Anthropic API key"
            )
            .into());
        }
        if self.session_endpoint {
            if route != Route::Native {
                return Err(format!(
                    "model {} does not use the configured --base-url endpoint",
                    route.label(model)
                )
                .into());
            }
            if self.custom_claude_endpoint.is_some() {
                let allowed = model.family() == HarnessFamily::Claude
                    || (model.family() == HarnessFamily::Codex && model.is_anthropic_model());
                if !allowed {
                    return Err(format!(
                        "model {} on the {} harness cannot use --base-url with --api-format anthropic; use --harness claude",
                        model,
                        model.family()
                    )
                    .into());
                }
            } else if let Some(endpoint) = &self.custom_openai {
                let allowed = match endpoint.format {
                    ApiFormat::OpenAiChat => model.family() == HarnessFamily::Codex,
                    ApiFormat::OpenAiResponses => {
                        (model.family() == HarnessFamily::Codex && !model.is_anthropic_model())
                            || (model.family() == HarnessFamily::Claude
                                && model.as_claude().is_none())
                            || (model.family().as_str() == nanocode::pi::FAMILY
                                && nanocode::pi::ProviderKind::for_model(model.as_str())
                                    == nanocode::pi::ProviderKind::OpenAi)
                    }
                    ApiFormat::Anthropic => false,
                };
                if !allowed {
                    return Err(format!(
                        "model {} on the {} harness cannot use --base-url with --api-format {}; choose a compatible model or harness",
                        model,
                        model.family(),
                        endpoint.format
                    )
                    .into());
                }
            }
        }
        Ok(())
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
    pub(crate) fn replace_mcp_server(
        mut self,
        name: impl Into<String>,
        server: nanocode::tools::mcp::McpServer,
    ) -> Self {
        let name = name.into();
        self.mcp_servers.retain(|(existing, _)| existing != &name);
        self.mcp_servers.push((name, server));
        self
    }

    #[must_use]
    pub(crate) fn context_window_for(&self, model: &ModelSelection) -> u64 {
        if let Some(tokens) = listed_window(self.listing_windows().as_ref(), model.as_str())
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
        if model.family() == HarnessFamily::Claude {
            return nanocode::claude::default_context_window_tokens(model.as_str());
        }
        if model.family().as_str() == FAMILY {
            return nanocode::antigravity::Profile::for_model(model.as_str()).context_window;
        }
        if model.family().as_str() == nanocode::pi::FAMILY {
            return nanocode::pi::default_context_window(model.as_str());
        }
        if model.family().as_str() == nanocode::freehand::FAMILY {
            return nanocode::freehand::default_context_window(model.as_str());
        }
        if model.family().as_str() == nanocode::grok::FAMILY {
            return nanocode::grok::default_context_window(model.as_str());
        }
        Model::default().default_context_window_tokens()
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
    pub(crate) fn unlisted_models(mut self, family: HarnessFamily) -> Self {
        self.unlisted = Some(family);
        self
    }

    #[must_use]
    pub(crate) fn with_custom_claude_endpoint(mut self, endpoint: AnthropicEndpoint) -> Self {
        self.custom_claude_endpoint = Some(endpoint);
        self
    }

    pub(crate) const fn custom_claude_endpoint(&self) -> Option<&AnthropicEndpoint> {
        self.custom_claude_endpoint.as_ref()
    }

    #[must_use]
    pub(crate) const fn for_session_endpoint(mut self) -> Self {
        self.session_endpoint = true;
        self
    }

    pub(crate) const fn has_session_endpoint(&self) -> bool {
        self.session_endpoint
    }

    #[must_use]
    pub(crate) fn custom_openai(mut self, endpoint: OpenAiEndpoint) -> Self {
        self.custom_openai = Some(endpoint);
        self
    }

    pub(crate) const fn custom_openai_endpoint(&self) -> Option<&OpenAiEndpoint> {
        self.custom_openai.as_ref()
    }

    pub(crate) const fn has_custom_claude_endpoint(&self) -> bool {
        self.custom_claude_endpoint.is_some()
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
            Some(Served::Listed(_, listing)) => Some(Arc::clone(listing)),
            _ => None,
        }
    }

    pub(crate) fn default_model(
        &self,
        family: Option<&HarnessFamily>,
    ) -> std::result::Result<ModelSelection, String> {
        if family.is_some_and(|family| family.as_str() == nanocode::grok::FAMILY) {
            return Ok(nanocode::grok::GrokHarness::selection(
                nanocode::grok::DEFAULT_MODEL,
            ));
        }
        if family.is_some_and(|family| family.as_str() == nanocode::freehand::FAMILY) {
            return Err(format!(
                "the freehand harness runs only on Tempo models; name one with --model {}<model>, such as {}gpt-6.2-sol",
                Tempo::PREFIX,
                Tempo::PREFIX
            ));
        }
        if self.has_native_openai() && family.is_none_or(|family| *family == HarnessFamily::Codex) {
            return Ok(HarnessFamily::Codex.default_model());
        }
        let models = self
            .codex_models()
            .filter(|_| family.is_none_or(|family| *family == HarnessFamily::Codex))
            .transpose()?;
        Ok(match (&self.models, models) {
            (Some(Served::Listed(url, _)), Some(models)) => {
                let default = HarnessFamily::Codex.default_model();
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
            _ => family.unwrap_or(&HarnessFamily::Claude).default_model(),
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

    #[must_use]
    pub(crate) fn offline(mut self, server: crate::offline::OfflineServer) -> Self {
        self.offline = Some(server);
        self
    }

    pub(crate) fn check_offline_model(&self, route: Route, model: &ModelSelection) -> Result<()> {
        match &self.offline {
            Some(server) if route == Route::Offline && !server.serves(model) => Err(format!(
                "the local engine runs {}; start nanocode with --model {} to use that model",
                server.model().title(),
                model.as_str()
            )
            .into()),
            _ => Ok(()),
        }
    }

    pub(crate) fn serves_route(&self, route: Route, model: &ModelSelection) -> bool {
        match route {
            Route::Native => true,
            Route::Tempo | Route::Boundless => self.tempo.is_some(),
            Route::OpenCodeGo => self.opencode_go.is_some(),
            Route::OpenRouter => self.openrouter.is_some(),
            Route::Offline => self
                .offline
                .as_ref()
                .is_some_and(|server| server.serves(model)),
        }
    }

    pub(crate) fn resolve(&self, value: &str) -> Result<(Route, ModelSelection)> {
        let value = value.trim();
        if let Some(model) = OfflineModel::named(value) {
            return Ok((Route::Offline, model.selection()));
        }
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
        let trimmed = value.trim();
        if self.session_endpoint && !trimmed.is_empty() {
            if self.custom_claude_endpoint.is_some() {
                return Ok(match claude_model(trimmed) {
                    Some(model) => ModelSelection::Claude(model),
                    None => ModelSelection::new(HarnessFamily::Claude, trimmed),
                });
            }
            if self.custom_openai.is_some() {
                return Ok(match Model::known(trimmed) {
                    Some(model) => ModelSelection::Codex(model),
                    None => ModelSelection::new(HarnessFamily::Codex, trimmed),
                });
            }
        }
        if let Some(family) = nanocode::HarnessFamily::infer_for_model(trimmed)
            && family != nanocode::HarnessFamily::Codex
            && family != nanocode::HarnessFamily::Claude
        {
            return Ok(ModelSelection::new(family, trimmed.to_ascii_lowercase()));
        }
        let listed = self.listed_model(value);
        let decided = self.codex_models().is_none_or(|served| served.is_ok())
            || (self.unlisted == Some(HarnessFamily::Codex)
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
            None => return parse_model(value).map_err(|_| unknown_model(value, self)),
            Some(served) => served?,
        };
        let value = value.trim();
        if let Some(model) = served
            .iter()
            .find(|model| model.as_str() == value || Model::known(value) == Some(**model))
        {
            return Ok(ModelSelection::Codex(*model));
        }
        if self.has_native_openai()
            && let Some(model) = Model::known(value)
        {
            return Ok(ModelSelection::Codex(model));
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subagents {
    Off,
    NativeModels,
    AllModels,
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
    pub spend_cap: Option<nanocode::UsdAmount>,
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
        let served = ModelSelection::for_family(HarnessFamily::Codex)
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
                    kind.as_str()
                )
            })
    };
    let missing = |names: &str| -> Error {
        format!(
            "--gateway {} needs {names} in the environment",
            kind.as_str()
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

fn codex_environment(
    hand: &nanocode::HandDescription,
    bound: bool,
) -> nanocode::agent::ExecutionEnvironment {
    let mut environment = nanocode::agent::ExecutionEnvironment::local();
    if let Some(directory) = &hand.workspace {
        environment = environment.working_directory(directory.as_str());
    }
    if !bound
        && let Some(shell) = hand
            .environment
            .as_ref()
            .and_then(|described| described.shell.as_deref())
    {
        environment = environment.shell(shell);
    }
    environment
}

#[derive(Clone)]
pub struct Host {
    pub config: HostConfig,
    pub runtime: Nanocode,
    google: Option<AntigravityHarness>,
    hand: Arc<nanocode_sync::Atom<Option<nanocode::HandDescription>>>,
}

impl Host {
    pub async fn build(
        config: HostConfig,
        model: &ModelSelection,
        thinking: Thinking,
    ) -> Result<Self> {
        let hedging = Arc::new(nanocode::hedge::Hedging::new(config.hedge));
        let strict = config.auth_mode != AuthModeArg::Auto || config.clients.subscriptions_only;
        let family = model.family();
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
        let (offline_openai, offline_claude, offline_window) = match &config.clients.offline {
            Some(offline) => (
                Some(
                    offline
                        .openai()
                        .raw_api_events(false)
                        .hedging(Arc::clone(&hedging))
                        .build()?,
                ),
                Some(offline.claude()),
                offline.context_window(),
            ),
            None => (None, None, None),
        };
        let go_api = config.clients.opencode_go.clone();
        let codex_go_windows = config.clients.opencode_go.clone();
        let codex_openrouter_windows = config.clients.openrouter.clone();
        let claude_go_windows = config.clients.opencode_go.clone();
        let claude_openrouter_windows = config.clients.openrouter.clone();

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
        let custom = config
            .clients
            .custom_openai_endpoint()
            .filter(|endpoint| !strict && endpoint.format == ApiFormat::OpenAiResponses);
        let mut builder =
            Nanocode::builder(Arc::clone(&config.session_context)).without_default_backends();
        let install = install_id(&config.session_context.nanocode_home, !config.headless);
        let identified = |client: ClaudeClient| {
            if client.uses_subscription() {
                client
            } else {
                client.with_install_id(install.clone())
            }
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
        let hand = Arc::new(nanocode_sync::Atom::new(None::<nanocode::HandDescription>));
        let described = Arc::clone(&hand);
        let bound = config.replace;
        let codex_direct = config.codex_direct;
        let no_reasoning_replay = config.no_reasoning_replay;
        let tool_output_token_limit = config.tool_output_token_limit;
        let lean_tool_arguments = config.lean_tool_arguments;
        let codex_anthropic = if strict {
            None
        } else {
            let codex_anthropic_http = config
                .clients
                .has_custom_claude_endpoint()
                .then(custom_endpoint::no_redirect_http_client)
                .transpose()?;
            custom_endpoint::codex_anthropic(&config.clients)?
                .map(|(url, key)| {
                    let mut builder = OpenAi::builder(match key {
                        Some(key) => nanocode::codex::OpenAiAuth::api_key(key),
                        None => nanocode::codex::OpenAiAuth::gateway_managed(),
                    })
                    .api_base_url(url)
                    .transport(nanocode::codex::transport::ResponsesTransport::Https)
                    .history(nanocode::codex::transport::ResponsesHistory::FullReplay)
                    .store(false)
                    .raw_api_events(false)
                    .hedging(Arc::clone(&hedging));
                    if let Some(http) = &codex_anthropic_http {
                        builder = builder.http_client(http.clone());
                    }
                    builder.build()
                })
                .transpose()?
        };
        let claude_openai = if strict {
            None
        } else {
            custom_endpoint::claude_openai(&config.clients)?.map(|(url, key)| {
                let http = ClaudeClient::custom_endpoint_http_client();
                match key {
                    Some(key) => ClaudeClient::new(http, url, key),
                    None => ClaudeClient::with_auth_headers(http, url, Default::default()),
                }
                .with_responses_api()
            })
        };
        let claude_custom = custom.is_some() && !config.clients.has_custom_claude_endpoint();
        if !strict || family == HarnessFamily::Codex {
            let openai = match (config.clients.embed.build_openai(), &config.gateway) {
                (Some(openai), _) => openai,
                (None, Some(gateway)) => {
                    gateway.check(model)?;
                    OpenAi::builder(gateway.auth.clone()).responses_gateway(gateway.route.clone())
                }
                (None, None) => OpenAi::builder(nanocode::codex::OpenAiAuth::managed_chatgpt(
                    Arc::new(HomeChatGpt {
                        home: config.session_context.nanocode_home.clone(),
                        loaded: nanocode_sync::OnceCell::new(),
                    }),
                )),
            }
            .raw_api_events(false)
            .cyber_access_program(config.cyber_access_program)
            .hedging(Arc::clone(&hedging))
            .build()?;
            let codex = CodexHarness::new(openai)
                .client_for(move |request| {
                    match Route::of(request.options.selected_provider()).ok() {
                        Some(Route::Tempo) => return tempo_openai.clone(),
                        Some(Route::Boundless) => return boundless.clone(),
                        Some(Route::OpenCodeGo) => {
                            return match go_api
                                .as_ref()
                                .and_then(|go| go.api(request.model.as_str()))
                            {
                                Some(Api::Responses) => go_responses.clone(),
                                _ => go_chat.clone(),
                            };
                        }
                        Some(Route::OpenRouter) => return openrouter_responses.clone(),
                        Some(Route::Offline) => return offline_openai.clone(),
                        _ if OfflineModel::named(request.model.as_str()).is_some() => {
                            return offline_openai.clone();
                        }
                        Some(Route::Native)
                            if request
                                .model
                                .as_codex()
                                .is_some_and(|model| Model::ALL.contains(&model)) =>
                        {
                            if let Some(client) = native_codex.clone() {
                                return Some(client);
                            }
                        }
                        _ => {}
                    }
                    if request.options.selected_provider().is_none()
                        && request.model.is_anthropic_model()
                    {
                        return codex_anthropic.clone();
                    }
                    None
                })
                .direct_tools_for(move |_| codex_direct)
                .direct_subagents(config.subagents == Subagents::AllModels)
                .headless(config.headless)
                .codesign(config.codesign)
                .configure(move |builder| {
                    let window = context_window
                        .or_else(|| {
                            OfflineModel::named(builder.selected_model().as_str())
                                .and(offline_window)
                        })
                        .or_else(|| {
                            listed_window(listed.as_ref(), builder.selected_model().as_str())
                        })
                        .or_else(|| {
                            codex_go_windows
                                .as_ref()
                                .and_then(|go| go.window(builder.selected_model().as_str()))
                        })
                        .or_else(|| {
                            codex_openrouter_windows.as_ref().and_then(|openrouter| {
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
                    Ok(match &*described.get() {
                        Some(hand) => builder.execution_environment(codex_environment(hand, bound)),
                        None => builder,
                    })
                });
            builder = builder.openai(codex);
        }
        if !strict || family == HarnessFamily::Claude {
            let described = Arc::clone(&hand);
            let listed = config.clients.listing_windows();
            let install_for_hook = install.clone();
            let claude = ClaudeHarness::new(identified(
                config.clients.embed.build_claude().unwrap_or_else(|| {
                    ClaudeClient::signed_in(Arc::clone(&config.session_context))
                }),
            ))
            .client_for(move |request| {
                let hooked = match Route::of(request.options.selected_provider()).ok() {
                    Some(Route::Tempo) => tempo_claude.clone(),
                    Some(Route::OpenCodeGo) => go_claude.clone(),
                    Some(Route::OpenRouter) => openrouter_claude.clone(),
                    Some(Route::Offline) => offline_claude.clone(),
                    _ if OfflineModel::named(request.model.as_str()).is_some() => {
                        offline_claude.clone()
                    }
                    Some(Route::Native)
                        if claude_custom
                            && !request.model.is_openai_model()
                            && request.model.as_claude().is_none() =>
                    {
                        claude_openai.clone()
                    }
                    _ => None,
                };
                if let Some(client) = hooked {
                    return Some(if client.uses_subscription() {
                        client
                    } else {
                        client.with_install_id(install_for_hook.clone())
                    });
                }
                if request.options.selected_provider().is_none() && request.model.is_openai_model()
                {
                    return claude_openai.clone();
                }
                None
            })
            .direct_subagents(config.subagents == Subagents::AllModels)
            .headless(config.headless)
            .codesign(config.codesign)
            .configure(move |builder| {
                let builder = builder
                    .hedging(Arc::clone(&hedging))
                    .omit_custom_model_thinking(no_reasoning_replay);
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
        let unrestricted = !strict && !config.clients.has_session_endpoint();
        if unrestricted || custom.is_some() || family.as_str() == nanocode::pi::FAMILY {
            let mut pi = config
                .clients
                .embed
                .pi
                .clone()
                .unwrap_or_default()
                .headless(config.headless);
            if let Some(endpoint) = custom {
                pi = pi.openai(nanocode::pi::OpenAiEndpoint {
                    base_url: endpoint.url.clone(),
                    api_key: endpoint.key.as_ref().map(|key| key.secret.clone()),
                    ..Default::default()
                });
            }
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
            builder = builder.pi(pi);
        }
        if unrestricted {
            let tempo = config.clients.tempo.clone();
            let headless = config.headless;
            let spend_cap = config.spend_cap;
            let freehand = nanocode::freehand::FreehandHarness::new().route(move |request| {
                let route = Route::of(request.options.selected_provider()).ok();
                let refused = || {
                    nanocode::NanocodeError::InvalidRequest(harness_mismatch(
                        route.unwrap_or(Route::Native),
                        &request.model,
                        &request.model.family(),
                    ))
                };
                let tempo = tempo.as_ref().ok_or_else(refused)?;
                let mut harness = match route {
                    Some(Route::Tempo) => tempo.freehand(),
                    Some(Route::Boundless) => tempo.freehand_boundless(),
                    _ => return Err(refused()),
                }
                .headless(headless);
                if let Some(tokens) = max_output {
                    harness = harness.max_output_tokens(tokens);
                }
                if let Some(tokens) = context_window {
                    harness = harness.context_window_tokens(tokens);
                }
                if let Some(cap) = spend_cap {
                    harness = harness.spend_cap(cap);
                }
                Ok(Some(harness))
            });
            let mut grok = nanocode::grok::GrokHarness::new()
                .headless(config.headless)
                .direct_subagents(config.subagents == Subagents::AllModels);
            if let Some(tokens) = max_output {
                grok = grok.max_output_tokens(tokens);
            }
            if let Some(tokens) = context_window {
                grok = grok.context_window_tokens(tokens);
            }
            builder = builder.freehand(freehand).grok(grok);
        }
        let google_harness = if unrestricted || family.as_str() == FAMILY {
            let google_args = config.google.clone();
            let google_override = config.google_override.clone();
            let google_home = config.session_context.nanocode_home.clone();
            let google = config
                .clients
                .embed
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
                .headless(config.headless)
                .context_window_tokens(config.context_window);
            builder = builder.google(google.clone());
            Some(google)
        } else {
            None
        };
        builder = builder
            .workspace(config.workspace.clone())
            .tool_environment(config.clients.tool_environment.clone())
            .direct_code_tools(config.direct_tools.clone());
        if config.replace {
            builder = builder.without_cua().runner_management(false);
        } else {
            if let Some(gates) = &config.gates {
                use nanocode::log_query::{GateLogIndex, LogQueryTools};

                let index = GateLogIndex::recorded(Arc::clone(gates.store()), |family| {
                    family_extract(&HarnessFamily::new(family))
                })
                .with_extracts(gates.facts().clone());
                builder = builder.tool_provider(LogQueryTools::allow_all(Arc::new(index)));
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
            builder = builder.gate_turns(Arc::clone(gates.facts()));
        }
        if config.subagents == Subagents::Off {
            builder = builder.without_subagents();
        }
        let runtime = builder
            .harness_model(model.clone())
            .thinking(thinking)
            .build()?;
        if let Some(subagents) = runtime.subagents() {
            if config.clients.offline.is_some() {
                subagents.set_spawn_policy(nanocode::subagents::SpawnPolicy {
                    models: Some(vec![model.clone()]),
                    default_model: Some(model.clone()),
                    min_thinking: Some(Thinking::None),
                    ..nanocode::subagents::SpawnPolicy::default()
                });
            } else if strict || config.clients.has_session_endpoint() {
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
            google: google_harness,
            hand,
        })
    }

    pub(crate) fn reset_google_connection(&self) {
        if let Some(google) = &self.google {
            google.reset_connection();
        }
    }

    async fn replacement_hand(&self) -> Result<()> {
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
        Ok((side.with_durable_turns(Arc::new(turns)), events))
    }

    pub async fn reopen_gates(
        &self,
        session_id: &str,
        model: &ModelSelection,
        thinking: Thinking,
        route: Route,
    ) -> Result<(Agent, AgentEvents)> {
        self.config.clients.check_auth_model(route, model)?;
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
        if self.config.context_window.is_none()
            && !native_model(model)
            && OfflineModel::named(model.as_str()).is_none()
        {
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

fn install_id(home: &Path, deferred: bool) -> String {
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
    if deferred {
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

pub async fn open_gate_listing(
    home: &Path,
    model: Option<&ModelSelection>,
) -> Result<SessionStore> {
    let (store, _) = open_gate_store(home, model, false).await?;
    Ok(store)
}

pub async fn open_gate_store(
    home: &Path,
    model: Option<&ModelSelection>,
    headless: bool,
) -> Result<(SessionStore, nanocode_agent_host::GateLogs)> {
    let extract: Arc<dyn nanocode::gates::Extract> = match model {
        Some(model) => {
            let family = model.family();
            family_extract(&family).ok_or_else(|| {
                format!(
                    "sessions keep a gate log for Codex, Claude, Antigravity, Pi and Freehand, and {} runs on {family}",
                    model.as_str()
                )
            })?
        }
        None => Arc::new(nanocode::gates::ClaudeExtract::new(Vec::new())),
    };
    let store = nanocode_store_sqlite::home_gates(home).await?;
    let (store, gates) = nanocode_agent_host::gate_sessions(store, extract);
    for family in [
        HarnessFamily::Codex,
        HarnessFamily::Claude,
        HarnessFamily::new(FAMILY),
        HarnessFamily::new(nanocode::pi::FAMILY),
        HarnessFamily::new(nanocode::freehand::FAMILY),
    ] {
        if let Some(extract) = family_extract(&family) {
            gates.facts().register_family(family.as_str(), extract);
        }
    }
    let store = nanocode::session_store(store)?;
    let store = if headless {
        store.with_deferred_start()
    } else {
        store
    };
    Ok((store, gates))
}

fn family_extract(family: &HarnessFamily) -> Option<Arc<dyn nanocode::gates::Extract>> {
    if family.as_str() == nanocode::freehand::FAMILY {
        Some(Arc::new(nanocode::gates::FreehandExtract::new(Vec::new())))
    } else if family.as_str() == nanocode::grok::FAMILY {
        Some(Arc::new(nanocode::gates::GrokExtract::new(Vec::new())))
    } else {
        nanocode_embed::host::family_extract(family)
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
    let env_token = crate::runner_token();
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
    let token = args.runner_token.as_deref().or(env_token);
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
