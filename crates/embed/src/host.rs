use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use nanocode::{
    ClaudeHarness, ClaudeModel, CodexHarness, HarnessFamily, Model, ModelSelection, Nanocode,
    OpenAi, Runner, RunnerServerConfig, ServiceTier, Thinking,
    agent::{Agent, AgentEvents},
    antigravity::{AntigravityHarness, DEFAULT_MODEL, FAMILY, GoogleBuilder},
    claude::ClaudeClient,
    durability::SessionStore,
    pi::PiBuilder,
};

use crate::config::{
    AuthMode, GatewayKind, GatewayOptions, GoogleOptions, RemoteOptions, RunnerMode,
};

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;

pub type Listing = Arc<nanocode_sync::SetOnce<std::result::Result<Listed, String>>>;

pub struct Listed {
    pub models: Vec<Model>,
    pub windows: Vec<(Model, u64)>,
}

#[derive(Clone)]
enum Served {
    Fixed(Arc<[Model]>),
    Listed(String, Listing),
}

#[derive(Clone, Default)]
pub struct EmbedClients {
    pub antigravity: Option<AntigravityHarness>,
    pub pi: Option<nanocode::pi::PiHarness>,
    openai: Option<Arc<dyn Fn() -> nanocode::codex::OpenAiBuilder + Send + Sync>>,
    claude: Option<Arc<dyn Fn() -> ClaudeClient + Send + Sync>>,
    tool_environment: Vec<(String, String)>,
    mcp_servers: Vec<(String, nanocode::tools::mcp::McpServer)>,
    mcp_dispatch: Option<nanocode::tools::mcp::McpDispatch>,
    models: Option<Served>,
    custom_claude_endpoint: bool,
    unlisted: Option<HarnessFamily>,
}

impl EmbedClients {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn openai(
        mut self,
        openai: impl Fn() -> nanocode::codex::OpenAiBuilder + Send + Sync + 'static,
    ) -> Self {
        self.openai = Some(Arc::new(openai));
        self
    }

    #[must_use]
    pub fn claude(mut self, claude: impl Fn() -> ClaudeClient + Send + Sync + 'static) -> Self {
        self.claude = Some(Arc::new(claude));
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
    pub fn replace_mcp_server(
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
    pub fn listed_window(&self, model: &str) -> Option<u64> {
        listed_window(self.listing_windows().as_ref(), model)
    }

    #[must_use]
    pub fn mcp_dispatch(mut self, dispatch: nanocode::tools::mcp::McpDispatch) -> Self {
        self.mcp_dispatch = Some(dispatch);
        self
    }

    pub const fn mcp(&self) -> Option<&nanocode::tools::mcp::McpDispatch> {
        self.mcp_dispatch.as_ref()
    }

    #[must_use]
    pub fn models(mut self, models: impl IntoIterator<Item = Model>) -> Self {
        self.models = Some(Served::Fixed(models.into_iter().collect()));
        self
    }

    #[must_use]
    pub fn listing(mut self, url: String, listing: Listing) -> Self {
        self.models = Some(Served::Listed(url, listing));
        self
    }

    pub async fn listed(&self) -> Result<()> {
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
    pub fn unlisted_models(mut self, family: HarnessFamily) -> Self {
        self.unlisted = Some(family);
        self
    }

    #[must_use]
    pub const fn with_custom_claude_endpoint(mut self) -> Self {
        self.custom_claude_endpoint = true;
        self
    }

    pub const fn has_custom_claude_endpoint(&self) -> bool {
        self.custom_claude_endpoint
    }

    pub fn codex_listing_url(&self) -> Option<&str> {
        match &self.models {
            Some(Served::Listed(url, _)) => Some(url),
            _ => None,
        }
    }

    pub fn codex_models(&self) -> Option<std::result::Result<&[Model], String>> {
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

    pub fn default_model(
        &self,
        family: Option<&HarnessFamily>,
    ) -> std::result::Result<ModelSelection, String> {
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

    pub fn parse_model(&self, value: &str) -> Result<ModelSelection> {
        if value.trim().eq_ignore_ascii_case(DEFAULT_MODEL) {
            return Ok(AntigravityHarness::selection(DEFAULT_MODEL));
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

    pub const fn supplies_openai(&self) -> bool {
        self.openai.is_some()
    }

    pub const fn supplies_claude(&self) -> bool {
        self.claude.is_some()
    }
}

pub type SaveInstallId = Arc<dyn Fn(Box<dyn FnOnce() + Send>) + Send + Sync>;
pub type CodexClientFor = Arc<dyn Fn(&nanocode::HarnessRequest) -> Option<OpenAi> + Send + Sync>;
pub type ClaudeClientFor =
    Arc<dyn Fn(&nanocode::HarnessRequest) -> Option<ClaudeClient> + Send + Sync>;
pub type ContextWindowLookup = Arc<dyn Fn(&str) -> Option<u64> + Send + Sync>;

#[derive(Clone, Default)]
pub struct EmbedHooks {
    pub default_cua: bool,
    pub save_install_id: Option<SaveInstallId>,
    pub codex_client_for: Option<CodexClientFor>,
    pub claude_client_for: Option<ClaudeClientFor>,
    pub extra_context_window: Option<ContextWindowLookup>,
    pub default_claude_max_tokens: Option<u32>,
}

pub fn follows_native_harness(model: &ModelSelection, family: &HarnessFamily) -> bool {
    if model.family().as_str() == FAMILY || family.as_str() == FAMILY {
        return false;
    }
    if family.as_str() == nanocode::pi::FAMILY {
        return true;
    }
    if *family == HarnessFamily::Claude && model.is_openai_model() {
        return CrossProvider::openai().is_some();
    }
    if *family == HarnessFamily::Codex && model.is_anthropic_model() {
        return CrossProvider::anthropic().is_some();
    }
    true
}

pub fn native_model(model: &ModelSelection) -> bool {
    model.family().as_str() == FAMILY
        || model.as_str().parse::<ClaudeModel>().is_ok()
        || Model::known(model.as_str()).is_some_and(|known| Model::ALL.contains(&known))
}

pub fn on_harness(model: &ModelSelection, family: &HarnessFamily) -> ModelSelection {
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
    pub provider_routing: Option<serde_json::Value>,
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

    if let Some(routing) = &cfg.provider_routing {
        if provider.as_deref() != Some("openrouter") {
            return Err("provider_routing requires the openrouter provider".into());
        }
        if !routing.is_object() {
            return Err("provider_routing must be a JSON object".into());
        }
    }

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
                    provider_routing: cfg.provider_routing.clone(),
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
                    provider_routing: None,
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
                    provider_routing: None,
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
                        provider_routing: None,
                    },
                );
            }
        }
    }
    Ok(pi)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CacheTtlConfig {
    Claude(nanocode::claude::CacheTtl),
    Codex(nanocode::codex::PromptCacheTtl),
}

#[derive(Clone)]
pub struct EmbedHostConfig {
    pub workspace: PathBuf,
    pub session_context: Arc<nanocode_home::SessionContext>,
    pub store: Option<SessionStore>,
    pub gates: Option<nanocode_agent_host::GateLogs>,
    pub subagents: Subagents,
    pub replace: bool,
    pub tool_providers: Vec<Arc<dyn crate::tools::DynamicToolProvider>>,
    pub runners: Vec<Runner>,
    pub runner_servers: Vec<RunnerServerConfig>,
    pub gateway: Option<Gateway>,
    pub google: GoogleOptions,
    pub google_override: Option<nanocode::antigravity::GoogleConfig>,
    pub auth_mode: AuthMode,
    pub system_prompt: Option<String>,
    pub clients: EmbedClients,
    pub headless: bool,
    pub cyber_access_program: Option<nanocode::codex::CyberAccessProgram>,
    pub cache_ttl: Option<CacheTtlConfig>,
    pub context_window: Option<u64>,
    pub max_output_tokens: Option<u32>,
    pub compact_instructions: bool,
    pub codex_direct: bool,
    pub direct_tools: Vec<String>,
    pub codesign: bool,
    pub skip_finish_check: bool,
    pub image_elision: nanocode::claude::ImageElision,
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

pub fn gateway(args: &GatewayOptions) -> Result<Option<Gateway>> {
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
        GatewayKind::Openrouter => {
            let (name, key) =
                env_secret("OPENROUTER_API_KEY").ok_or_else(|| missing("OPENROUTER_API_KEY"))?;
            (
                ResponsesGateway::openrouter(),
                OpenAiAuth::api_key(key),
                name,
            )
        }
        GatewayKind::Vercel => {
            let (name, key) = env_secret("AI_GATEWAY_API_KEY")
                .or_else(|| env_secret("VERCEL_OIDC_TOKEN"))
                .ok_or_else(|| missing("AI_GATEWAY_API_KEY or VERCEL_OIDC_TOKEN"))?;
            (ResponsesGateway::vercel(), OpenAiAuth::api_key(key), name)
        }
        GatewayKind::Cloudflare => {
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
        GatewayKind::CloudflareGateway => {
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

pub async fn apply_tier(agent: &Agent, model: &ModelSelection, tier: ServiceTier) -> Result<()> {
    if tier != ServiceTier::Standard || model.supports_fast_mode() {
        agent.set_service_tier(tier).await?;
    }
    Ok(())
}

#[derive(Clone)]
pub struct EmbedHost {
    pub config: EmbedHostConfig,
    pub runtime: Nanocode,
    hand: Arc<nanocode_sync::Atom<Option<nanocode::HandDescription>>>,
}

#[derive(Clone)]
pub struct TurnSettings {
    pub thinking: Thinking,
    pub tier: ServiceTier,
    pub compaction_trigger: Option<u64>,
}

impl TurnSettings {
    pub async fn prepare(
        &mut self,
        host: &EmbedHost,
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

    pub async fn apply(
        &mut self,
        agent: &Agent,
        model: &ModelSelection,
        thinking: Option<Thinking>,
        reopened: bool,
    ) -> Result<()> {
        if reopened {
            apply_tier(agent, model, self.tier).await?;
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

impl EmbedHost {
    pub async fn build_with_hooks(
        config: EmbedHostConfig,
        model: &ModelSelection,
        thinking: Thinking,
        hooks: EmbedHooks,
    ) -> Result<Self> {
        Self::build_inner(config, model, thinking, hooks, false, false).await
    }

    pub(crate) async fn build_inner(
        config: EmbedHostConfig,
        model: &ModelSelection,
        thinking: Thinking,
        hooks: EmbedHooks,
        acknowledge_started_turns: bool,
        no_tools: bool,
    ) -> Result<Self> {
        let no_tools = no_tools
            .then(|| {
                nanocode::Tools::builder()
                    .without_defaults()
                    .exposure(crate::tools::ToolExposure::DirectOnly)
                    .build()
            })
            .transpose()?;
        let subagents = match no_tools {
            Some(_) => Subagents::Off,
            None => config.subagents,
        };
        let hedging = Arc::new(nanocode::hedge::Hedging::new(config.hedge));
        let strict = config.auth_mode != AuthMode::Auto;
        let family = model.family();
        let mut builder =
            Nanocode::builder(Arc::clone(&config.session_context)).without_default_backends();
        let install = install_id(
            &config.session_context.nanocode_home,
            hooks.save_install_id.as_ref(),
        );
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
        let codex_direct = config.codex_direct && no_tools.is_none();
        let skip_finish_check = config.skip_finish_check;
        let no_reasoning_replay = config.no_reasoning_replay;
        let tool_output_token_limit = config.tool_output_token_limit;
        let lean_tool_arguments = config.lean_tool_arguments;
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
                    .hedging(Arc::clone(&hedging))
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
        if !strict || family == HarnessFamily::Codex {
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
                    Arc::new(HomeChatGpt {
                        home: config.session_context.nanocode_home.clone(),
                        loaded: nanocode_sync::OnceCell::new(),
                    }),
                )),
            }
            .raw_api_events(false)
            .cyber_access_program(config.cyber_access_program)
            .prompt_cache_ttl(codex_cache_ttl)
            .hedging(Arc::clone(&hedging))
            .build()?;
            let hook_client = hooks.codex_client_for.clone();
            let hook_window = hooks.extra_context_window.clone();
            let codex = CodexHarness::new(openai)
                .client_for(move |request| {
                    if let Some(client) = hook_client.as_ref().and_then(|hook| hook(request)) {
                        return Some(client);
                    }
                    if request.options.selected_provider().is_none()
                        && request.model.is_anthropic_model()
                    {
                        return codex_anthropic.clone();
                    }
                    None
                })
                .direct_tools_for(move |_| codex_direct)
                .direct_subagents(subagents == Subagents::AllModels)
                .headless(config.headless)
                .codesign(config.codesign)
                .configure(move |builder| {
                    let window = context_window
                        .or_else(|| {
                            listed_window(listed.as_ref(), builder.selected_model().as_str())
                        })
                        .or_else(|| {
                            hook_window
                                .as_ref()
                                .and_then(|hook| hook(builder.selected_model().as_str()))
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
                        Some(hand) => builder.execution_environment(codex_environment(hand, bound)),
                        None => builder,
                    })
                });
            builder = builder.openai(codex);
        }
        if !strict || family == HarnessFamily::Claude {
            let described = Arc::clone(&hand);
            let listed = config.clients.listing_windows();
            let claude_cache_ttl = match config.cache_ttl {
                Some(CacheTtlConfig::Claude(ttl)) => Some(ttl),
                _ => None,
            };
            let image_elision = config.image_elision;
            let hook_client = hooks.claude_client_for.clone();
            let hook_window = hooks.extra_context_window.clone();
            let default_max_tokens = hooks.default_claude_max_tokens;
            let install_for_hook = install.clone();
            let claude = ClaudeHarness::new(identified(
                config.clients.claude.as_ref().map_or_else(
                    || ClaudeClient::signed_in(Arc::clone(&config.session_context)),
                    |claude| claude(),
                ),
            ))
            .client_for(move |request| {
                if let Some(client) = hook_client.as_ref().and_then(|hook| hook(request)) {
                    let client = if client.uses_subscription() {
                        client
                    } else {
                        client.with_install_id(install_for_hook.clone())
                    };
                    return Some(client);
                }
                if request.options.selected_provider().is_none() && request.model.is_openai_model()
                {
                    return claude_openai.clone();
                }
                None
            })
            .direct_subagents(subagents == Subagents::AllModels)
            .headless(config.headless)
            .codesign(config.codesign)
            .configure(move |builder| {
                let builder = builder
                    .hedging(Arc::clone(&hedging))
                    .omit_custom_model_thinking(no_reasoning_replay)
                    .image_elision(image_elision);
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
                    None => match default_max_tokens {
                        Some(tokens) => builder.max_tokens(tokens),
                        None => builder,
                    },
                };
                let window = context_window
                    .or_else(|| listed_window(listed.as_ref(), builder.selected_model()))
                    .or_else(|| {
                        hook_window
                            .as_ref()
                            .and_then(|hook| hook(builder.selected_model()))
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
            if let Some(tools) = &no_tools {
                pi = pi.tools(tools.clone());
            }
            if let Some(tokens) = config.max_output_tokens {
                pi = pi.max_output_tokens(tokens);
            }
            if let Some(tokens) = config.context_window {
                pi = pi.context_window_tokens(tokens);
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
                .direct_subagents(subagents == Subagents::AllModels)
                .headless(config.headless)
                .context_window_tokens(config.context_window);
            builder = builder.google(google);
        }
        builder = builder
            .workspace(config.workspace.clone())
            .tool_environment(config.clients.tool_environment.clone())
            .direct_code_tools(match no_tools {
                Some(_) => Vec::new(),
                None => config.direct_tools.clone(),
            });
        if let Some(instructions) = &config.system_prompt {
            builder = builder.instructions(instructions.as_str());
        }
        if no_tools.is_some() || config.replace || !hooks.default_cua {
            builder = builder.without_cua();
        }
        if let Some(tools) = &no_tools {
            builder = builder
                .tools(tools.clone())
                .runner_management(false)
                .without_runners();
        } else if config.replace {
            builder = builder.runner_management(false);
        } else {
            for provider in &config.tool_providers {
                builder = builder.tool_provider_shared(Arc::clone(provider));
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
        if no_tools.is_none() {
            if let Some(dispatch) = config.clients.mcp() {
                builder = builder.tool_provider(dispatch.clone());
            }
            for runner in &config.runners {
                builder = builder.runner(runner.clone());
            }
            for server in &config.runner_servers {
                builder = builder.runner_server(server.clone());
            }
        }
        builder = match &config.store {
            Some(store) => builder.durability(store.clone()),
            None => builder.durability(nanocode::durability::MemoryStore::new()?),
        };
        if let Some(gates) = &config.gates {
            builder = builder.gate_turns(Arc::clone(gates.facts()));
            if acknowledge_started_turns {
                builder = builder.acknowledge_started_turns();
            }
        }
        if subagents == Subagents::Off {
            builder = builder.without_subagents();
        }
        let builder = builder.harness_model(model.clone()).thinking(thinking);
        let runtime = builder.build()?;
        Ok(Self {
            config,
            runtime,
            hand,
        })
    }

    pub async fn replacement_hand(&self) -> Result<()> {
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

    pub(crate) fn bound_hand(&self) {
        let executors = self.runtime.runner_pool().code_mode_executors();
        if let Some(hand) = executors.required_hand() {
            self.hand.set(Some(hand));
        }
    }

    pub async fn start(
        &self,
        model: &ModelSelection,
        thinking: Thinking,
    ) -> Result<(Agent, AgentEvents)> {
        self.start_with_provider(model, thinking, None).await
    }

    pub async fn start_with_provider(
        &self,
        model: &ModelSelection,
        thinking: Thinking,
        provider: Option<&str>,
    ) -> Result<(Agent, AgentEvents)> {
        self.started(model, thinking, provider, None).await
    }

    pub async fn start_at_tier(
        &self,
        model: &ModelSelection,
        thinking: Thinking,
        tier: ServiceTier,
    ) -> Result<(Agent, AgentEvents)> {
        let launch = (tier != ServiceTier::Standard).then_some(tier);
        self.started(model, thinking, None, launch).await
    }

    async fn started(
        &self,
        model: &ModelSelection,
        thinking: Thinking,
        provider: Option<&str>,
        tier: Option<ServiceTier>,
    ) -> Result<(Agent, AgentEvents)> {
        self.window_listed(model).await?;
        self.replacement_hand().await?;
        let spawn = match provider {
            Some(provider) => self.runtime.spawn().provider(provider),
            None => self.runtime.spawn(),
        };
        let spawn = spawn.harness_model(model.clone()).thinking(thinking);
        let spawn = match tier {
            Some(tier) => spawn.service_tier(tier),
            None => spawn,
        };
        Ok(spawn.build().await?)
    }

    pub async fn fork_side(&self, parent: &Agent) -> Result<(Agent, AgentEvents)> {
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
    ) -> Result<(Agent, AgentEvents)> {
        self.reopen_gates_with_provider(session_id, model, thinking, None)
            .await
    }

    pub async fn reopen_gates_with_provider(
        &self,
        session_id: &str,
        model: &ModelSelection,
        thinking: Thinking,
        provider: Option<&str>,
    ) -> Result<(Agent, AgentEvents)> {
        self.window_listed(model).await?;
        self.replacement_hand().await?;
        let spawn = match provider {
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
    Err(unknown_model(value, &EmbedClients::default()))
}

pub fn claude_model(value: &str) -> Option<ClaudeModel> {
    let lower = value.to_ascii_lowercase();
    lower.parse().ok().or_else(|| {
        let name = lower.strip_prefix("claude-").unwrap_or(&lower);
        format!("claude-{}", name.replace('.', "-")).parse().ok()
    })
}

pub fn unknown_model(value: &str, clients: &EmbedClients) -> Error {
    let known = crate::models::catalog(clients)
        .into_iter()
        .flat_map(|group| group.models)
        .map(|(model, _)| model.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!("unknown model {value:?}; known models: {known}").into()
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

fn install_id(home: &Path, save_hook: Option<&SaveInstallId>) -> String {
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
    match save_hook {
        Some(hook) => hook(Box::new(save)),
        None => save(),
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

pub async fn read_committed_host_binding(
    home: &Path,
    session_id: &str,
) -> Result<Option<crate::StagedToolDescription>> {
    use nanocode::durability::facts::fold_facts;
    use nanocode::gates::{AntigravityFold, ClaudeFold, CodexFold, PiFold};
    let store = home_gates(home).await?;
    let (_, gates) = nanocode_agent_host::gate_sessions(
        store,
        Arc::new(nanocode::gates::ClaudeExtract::new(Vec::new())),
    );
    let Some(family) = gates
        .facts()
        .identify_template(session_id, |decision| {
            let decision = decision.get("compacting").unwrap_or(decision);
            if decision.get("rendering").is_some() {
                return Some(HarnessFamily::Claude);
            }
            if decision.get("render").is_some() {
                return Some(HarnessFamily::Codex);
            }
            let template = decision.get("template")?;
            if template.get("tool_output_tokens").is_some() {
                Some(HarnessFamily::Codex)
            } else if template.get("tool_result_tokens").is_some() {
                Some(HarnessFamily::Claude)
            } else if template.get("system_prompt").is_some() {
                Some(HarnessFamily::new(nanocode::pi::FAMILY))
            } else if template.get("declarations").is_some() {
                Some(HarnessFamily::new(FAMILY))
            } else {
                None
            }
        })
        .await?
    else {
        return Ok(None);
    };
    let extract = family_extract(&family).ok_or_else(|| format!("no gate decoder for {family}"))?;
    gates.facts().bind(session_id, &extract)?;
    let log = gates.facts().log(session_id);
    let binding = if family == HarnessFamily::Claude {
        fold_facts::<ClaudeFold>(&*log)
            .await?
            .state()
            .host_binding()
            .cloned()
    } else if family == HarnessFamily::Codex {
        fold_facts::<CodexFold>(&*log)
            .await?
            .state()
            .host_binding()
            .cloned()
    } else if family.as_str() == nanocode::pi::FAMILY {
        fold_facts::<PiFold>(&*log)
            .await?
            .state()
            .template
            .as_ref()
            .and_then(|pin| pin.host_binding.clone())
    } else {
        fold_facts::<AntigravityFold>(&*log)
            .await?
            .state()
            .template()
            .and_then(|pin| pin.host_binding.clone())
    };
    Ok(binding)
}

pub async fn open_gate_listing(
    home: &Path,
    model: Option<&ModelSelection>,
) -> Result<SessionStore> {
    let extract: Arc<dyn nanocode::gates::Extract> = match model {
        Some(model) => gate_extract(model)?,
        None => Arc::new(nanocode::gates::ClaudeExtract::new(Vec::new())),
    };
    let (store, gates) = nanocode_agent_host::gate_sessions(home_gates(home).await?, extract);
    register_family_extracts(gates.facts());
    Ok(nanocode::session_store(store)?)
}

fn gate_extract(model: &ModelSelection) -> Result<Arc<dyn nanocode::gates::Extract>> {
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
    gate_store(home_gates(home).await?, model, headless)
}

pub(crate) fn gate_store(
    source: nanocode::gates::SharedGates,
    model: &ModelSelection,
    headless: bool,
) -> Result<(SessionStore, nanocode_agent_host::GateLogs)> {
    let extract = gate_extract(model)?;
    let (store, gates) = nanocode_agent_host::gate_sessions(source, extract);
    register_family_extracts(gates.facts());
    let store = nanocode::session_store(store)?;
    let store = if headless {
        store.with_deferred_start()
    } else {
        store
    };
    Ok((store, gates))
}

fn register_family_extracts(facts: &nanocode::gates::GateFacts) {
    let families = [
        HarnessFamily::Codex,
        HarnessFamily::Claude,
        HarnessFamily::new(FAMILY),
        HarnessFamily::new(nanocode::pi::FAMILY),
    ];
    for family in &families {
        if let Some(extract) = family_extract(family) {
            facts.register_family(family.as_str(), extract);
        }
    }
}

#[must_use]
pub fn family_extract(family: &HarnessFamily) -> Option<Arc<dyn nanocode::gates::Extract>> {
    match family {
        family if *family == HarnessFamily::Codex => Some(Arc::new(
            nanocode::gates::CodexExtract::new(false, Vec::new()),
        )),
        family if *family == HarnessFamily::Claude => {
            Some(Arc::new(nanocode::gates::ClaudeExtract::new(Vec::new())))
        }
        family if family.as_str() == FAMILY => Some(Arc::new(
            nanocode::gates::AntigravityExtract::new(Vec::new()),
        )),
        family if family.as_str() == nanocode::pi::FAMILY => {
            Some(Arc::new(nanocode::pi::PiExtract::new(vec![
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

pub fn runner_configs(args: &RemoteOptions, env_token: Option<&str>) -> Result<RunnerConfigs> {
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
                RunnerMode::Alongside => runner.alongside(),
                RunnerMode::Replace => runner.replace(),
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
                RunnerMode::Alongside => server.alongside(),
                RunnerMode::Replace => server.replace(),
            };
            if let Some(workspace) = &args.runner_workspace {
                server = server.workspace(workspace.clone());
            }
            if let Some(ms) = args.runner_call_timeout_ms {
                server = server.call_timeout(std::time::Duration::from_millis(ms));
            }
            servers.push(server);
        }
        (None, None) if args.runner_mode == Some(RunnerMode::Replace) => {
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn pi_openrouter_accepts_provider_routing_and_rejects_other_providers() {
        let routing = json!({
            "order": ["fireworks/ultrafast", "baseten/fast"],
            "only": ["fireworks/ultrafast", "baseten/fast"],
            "allow_fallbacks": false,
            "zdr": true
        });
        let env = vec![("OPENROUTER_API_KEY".to_owned(), "or-test".to_owned())];
        let ok = configure_pi_harness(
            nanocode::pi::PiHarness::new(),
            Some(&PiEndpointConfig {
                provider: Some("openrouter".to_owned()),
                base_url: None,
                provider_routing: Some(routing.clone()),
            }),
            &env,
        );
        assert!(
            ok.is_ok(),
            "openrouter should accept object provider_routing: {:?}",
            ok.err()
        );

        let bad_provider = configure_pi_harness(
            nanocode::pi::PiHarness::new(),
            Some(&PiEndpointConfig {
                provider: Some("openai".to_owned()),
                base_url: None,
                provider_routing: Some(routing),
            }),
            &[("OPENAI_API_KEY".to_owned(), "sk-test".to_owned())],
        );
        assert!(
            bad_provider.is_err(),
            "non-openrouter must reject provider_routing"
        );

        let bad_shape = configure_pi_harness(
            nanocode::pi::PiHarness::new(),
            Some(&PiEndpointConfig {
                provider: Some("openrouter".to_owned()),
                base_url: None,
                provider_routing: Some(json!(["fireworks/ultrafast"])),
            }),
            &env,
        );
        assert!(
            bad_shape.is_err(),
            "non-object provider_routing must be rejected"
        );
    }

    #[test]
    fn antigravity_slash_commands_follow_embed_host_headless_mode() -> Result<()> {
        use nanocode_http::layer::{BoxFuture, Error as HttpError, Request, Response, Sender};
        use nanocode_sync::Atom;

        #[derive(Default)]
        struct CaptureSender(Atom<Vec<String>>);

        impl Sender for CaptureSender {
            fn send(
                &self,
                request: Request,
            ) -> BoxFuture<'_, std::result::Result<Response, HttpError>> {
                Box::pin(async move {
                    let body: serde_json::Value =
                        serde_json::from_slice(&request.body.collect().await?)
                            .map_err(|error| HttpError::new(error.to_string()))?;
                    let system = body["systemInstruction"]["parts"][0]["text"]
                        .as_str()
                        .ok_or_else(|| HttpError::new("missing systemInstruction text"))?
                        .to_owned();
                    self.0.update(|seen| seen.push(system.clone()));
                    let payload = format!(
                        "data: {}\n\n",
                        json!({
                            "candidates": [{
                                "content": {"role": "model", "parts": [{"text": "ok"}]},
                                "finishReason": "STOP"
                            }]
                        })
                    );
                    let mut headers = nanocode_http::types::HeaderMap::new();
                    headers.insert(
                        nanocode_http::types::header::CONTENT_TYPE,
                        nanocode_http::types::HeaderValue::from_static("text/event-stream"),
                    );
                    Ok(Response::new(
                        nanocode_http::types::StatusCode::OK,
                        headers,
                        Box::pin(nanocode_sync::stream::once(async move {
                            Ok(payload.into_bytes())
                        })),
                    ))
                })
            }
        }

        let runtime = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            for headless in [false, true] {
                let sender = Arc::new(CaptureSender::default());
                let workspace = std::env::temp_dir();
                let mut clients = EmbedClients::new();
                clients.antigravity = Some(
                    AntigravityHarness::new()
                        .endpoint(nanocode::antigravity::Endpoint {
                            base_url: "http://model.test".to_owned(),
                            auth: nanocode::antigravity::Auth::ApiKey("test".to_owned()),
                            user_agent: "test".to_owned(),
                            route: nanocode::antigravity::Route::GeminiApi,
                            notice: None,
                        })
                        .sender(Arc::clone(&sender) as Arc<dyn Sender>),
                );
                let config = EmbedHostConfig {
                    workspace: workspace.clone(),
                    session_context: Arc::new(nanocode_home::SessionContext::new(
                        workspace.clone(),
                        Default::default(),
                        Vec::new(),
                        nanocode_home::SessionShell::Disabled,
                        None,
                    )),
                    store: None,
                    gates: None,
                    subagents: Subagents::Off,
                    replace: false,
                    tool_providers: Vec::new(),
                    runners: Vec::new(),
                    runner_servers: Vec::new(),
                    gateway: None,
                    google: GoogleOptions::default(),
                    google_override: None,
                    auth_mode: AuthMode::ApiKey,
                    system_prompt: None,
                    clients,
                    headless,
                    cyber_access_program: None,
                    cache_ttl: None,
                    context_window: None,
                    max_output_tokens: None,
                    compact_instructions: false,
                    codex_direct: false,
                    direct_tools: Vec::new(),
                    codesign: true,
                    skip_finish_check: true,
                    image_elision: nanocode::claude::ImageElision::Off,
                    no_reasoning_replay: false,
                    tool_output_token_limit: None,
                    lean_tool_arguments: false,
                    working_state: None,
                    hedge: nanocode::hedge::HedgePolicy::DEFAULT,
                };
                let model = AntigravityHarness::selection(DEFAULT_MODEL);
                let host = EmbedHost::build_with_hooks(
                    config,
                    &model,
                    Thinking::Low,
                    EmbedHooks::default(),
                )
                .await?;
                let (agent, events) = host.runtime.spawn().build().await?;
                drop(events);
                agent.prompt("hi").await?.result().await?;
                agent.shutdown().await?;
                let system = sender
                    .0
                    .read(|seen| seen.last().cloned())
                    .ok_or("no model request recorded")?;
                assert_eq!(
                    system.contains("<slash_commands>"),
                    !headless,
                    "headless={headless} slash_commands mismatch"
                );
            }
            Ok(())
        })
    }
}
