use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use nanocode::{
    ClaudeHarness, ClaudeModel, CodexHarness, HarnessFamily, Model, ModelSelection, Nanocode,
    ServiceTier, Thinking,
    agent::{Agent, AgentEvents},
    antigravity::{AntigravityHarness, DEFAULT_MODEL, FAMILY, GoogleBuilder},
    claude::ClaudeClient,
    durability::SessionStore,
    pi::PiBuilder,
};

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Default)]
pub struct EmbedClients {
    pub antigravity: Option<AntigravityHarness>,
    pub pi: Option<nanocode::pi::PiHarness>,
    openai: Option<Arc<dyn Fn() -> nanocode::codex::OpenAiBuilder + Send + Sync>>,
    claude: Option<Arc<dyn Fn() -> ClaudeClient + Send + Sync>>,
    mcp_dispatch: Option<nanocode::tools::mcp::McpDispatch>,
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
    pub fn mcp_dispatch(mut self, dispatch: nanocode::tools::mcp::McpDispatch) -> Self {
        self.mcp_dispatch = Some(dispatch);
        self
    }

    pub const fn mcp(&self) -> Option<&nanocode::tools::mcp::McpDispatch> {
        self.mcp_dispatch.as_ref()
    }

    pub const fn supplies_openai(&self) -> bool {
        self.openai.is_some()
    }

    pub const fn supplies_claude(&self) -> bool {
        self.claude.is_some()
    }

    pub fn build_openai(&self) -> Option<nanocode::codex::OpenAiBuilder> {
        self.openai.as_ref().map(|openai| openai())
    }

    pub fn build_claude(&self) -> Option<ClaudeClient> {
        self.claude.as_ref().map(|claude| claude())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Subagents {
    Off,
    NativeModels,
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
pub(crate) enum CacheTtlConfig {
    Claude(nanocode::claude::CacheTtl),
    Codex(nanocode::codex::PromptCacheTtl),
}

#[derive(Clone)]
pub(crate) struct EmbedHostConfig {
    pub(crate) workspace: PathBuf,
    pub(crate) session_context: Arc<nanocode_home::SessionContext>,
    pub(crate) store: Option<SessionStore>,
    pub(crate) gates: Option<nanocode_agent_host::GateLogs>,
    pub(crate) subagents: Subagents,
    pub(crate) replace: bool,
    pub(crate) tool_providers: Vec<Arc<dyn crate::tools::DynamicToolProvider>>,
    pub(crate) google_override: Option<nanocode::antigravity::GoogleConfig>,
    pub(crate) system_prompt: Option<String>,
    pub(crate) clients: EmbedClients,
    pub(crate) headless: bool,
    pub(crate) cyber_access_program: Option<nanocode::codex::CyberAccessProgram>,
    pub(crate) cache_ttl: Option<CacheTtlConfig>,
    pub(crate) context_window: Option<u64>,
    pub(crate) image_elision: nanocode::claude::ImageElision,
    pub(crate) before_tool: Option<nanocode::BeforeTool>,
}

pub async fn apply_tier(agent: &Agent, model: &ModelSelection, tier: ServiceTier) -> Result<()> {
    if tier != ServiceTier::Standard || model.supports_fast_mode() {
        agent.set_service_tier(tier).await?;
    }
    Ok(())
}

#[derive(Clone)]
pub(crate) struct EmbedHost {
    pub(crate) config: EmbedHostConfig,
    pub(crate) runtime: Nanocode,
    hand: Arc<nanocode_sync::Atom<Option<nanocode::HandDescription>>>,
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

    pub(crate) async fn apply(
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
    pub(crate) async fn build_inner(
        config: EmbedHostConfig,
        model: &ModelSelection,
        thinking: Thinking,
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
        let hedging = Arc::new(nanocode::hedge::Hedging::new(
            nanocode::hedge::HedgePolicy::DEFAULT,
        ));
        let family = model.family();
        let mut builder =
            Nanocode::builder(Arc::clone(&config.session_context)).without_default_backends();
        let install = install_id(&config.session_context.nanocode_home);
        let identified = |client: ClaudeClient| {
            if client.uses_subscription() {
                client
            } else {
                client.with_install_id(install.clone())
            }
        };
        let context_window = config.context_window;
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
        if family == HarnessFamily::Codex {
            let codex_cache_ttl = match config.cache_ttl {
                Some(CacheTtlConfig::Codex(ttl)) => Some(ttl),
                _ => None,
            };
            let openai = config
                .clients
                .build_openai()
                .ok_or("Codex embedded session requires an explicit OpenAI client")?
                .raw_api_events(false)
                .cyber_access_program(config.cyber_access_program)
                .prompt_cache_ttl(codex_cache_ttl)
                .hedging(Arc::clone(&hedging))
                .build()?;
            let codex = CodexHarness::new(openai)
                .direct_tools_for(|_| false)
                .direct_subagents(false)
                .headless(config.headless)
                .codesign(true)
                .configure(move |builder| {
                    let builder = match context_window {
                        Some(tokens) => builder.context_window_tokens(tokens),
                        None => builder,
                    };
                    let builder = builder
                        .omit_custom_model_reasoning(false)
                        .lean_custom_tool_arguments(false)
                        .finish_check(false);
                    Ok(match &*described.get() {
                        Some(hand) => builder.execution_environment(codex_environment(hand, bound)),
                        None => builder,
                    })
                });
            builder = builder.openai(codex);
        }
        if family == HarnessFamily::Claude {
            let described = Arc::clone(&hand);
            let claude_cache_ttl = match config.cache_ttl {
                Some(CacheTtlConfig::Claude(ttl)) => Some(ttl),
                _ => None,
            };
            let image_elision = config.image_elision;
            let claude = ClaudeHarness::new(identified(
                config.clients.build_claude().unwrap_or_else(|| {
                    ClaudeClient::signed_in(Arc::clone(&config.session_context))
                }),
            ))
            .direct_subagents(false)
            .headless(config.headless)
            .codesign(true)
            .configure(move |builder| {
                let builder = builder
                    .hedging(Arc::clone(&hedging))
                    .omit_custom_model_thinking(false)
                    .image_elision(image_elision)
                    .skip_finish_check(true)
                    .finish_check(false);
                let builder = match claude_cache_ttl {
                    Some(nanocode::claude::CacheTtl::OneHour) => builder.cache_one_hour(),
                    Some(nanocode::claude::CacheTtl::FiveMinutes) => builder.cache_five_minutes(),
                    None => builder,
                };
                let builder = match context_window {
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
        if family.as_str() == nanocode::pi::FAMILY {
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
            if let Some(tokens) = config.context_window {
                pi = pi.context_window_tokens(tokens);
            }
            builder = builder.pi(pi);
        }
        if family.as_str() == FAMILY {
            let mut google = config
                .clients
                .antigravity
                .clone()
                .unwrap_or_default()
                .direct_subagents(false)
                .headless(config.headless)
                .context_window_tokens(config.context_window);
            if let Some(pinned) = config.google_override.clone() {
                google = google.resolve_google(move || {
                    let pinned = pinned.clone();
                    Box::pin(async move { Ok(pinned) })
                });
            }
            builder = builder.google(google);
        }
        builder = builder
            .workspace(config.workspace.clone())
            .direct_code_tools(Vec::<String>::new())
            .without_cua();
        if let Some(instructions) = &config.system_prompt {
            builder = builder.instructions(instructions.as_str());
        }
        if let Some(before_tool) = &config.before_tool {
            builder = builder.before_tool(Arc::clone(before_tool));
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
        }
        if no_tools.is_none()
            && let Some(dispatch) = config.clients.mcp()
        {
            builder = builder.tool_provider(dispatch.clone());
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

    pub(crate) fn bound_hand(&self) {
        let executors = self.runtime.runner_pool().code_mode_executors();
        if let Some(hand) = executors.required_hand() {
            self.hand.set(Some(hand));
        }
    }

    pub(crate) async fn start(
        &self,
        model: &ModelSelection,
        thinking: Thinking,
    ) -> Result<(Agent, AgentEvents)> {
        self.start_at_tier(model, thinking, ServiceTier::Standard)
            .await
    }

    pub(crate) async fn start_at_tier(
        &self,
        model: &ModelSelection,
        thinking: Thinking,
        tier: ServiceTier,
    ) -> Result<(Agent, AgentEvents)> {
        self.replacement_hand().await?;
        let spawn = self
            .runtime
            .spawn()
            .harness_model(model.clone())
            .thinking(thinking);
        let spawn = if tier != ServiceTier::Standard {
            spawn.service_tier(tier)
        } else {
            spawn
        };
        Ok(spawn.build().await?)
    }

    pub(crate) async fn reopen_gates(
        &self,
        session_id: &str,
        model: &ModelSelection,
        thinking: Thinking,
    ) -> Result<(Agent, AgentEvents)> {
        self.replacement_hand().await?;
        Ok(self
            .runtime
            .spawn()
            .session_id(session_id)
            .harness_model(model.clone())
            .thinking(thinking)
            .build()
            .await?)
    }
}

pub fn parse_model(value: &str) -> Result<ModelSelection> {
    let value = value.trim();
    if let Some(model) = Model::known(value) {
        return Ok(ModelSelection::Codex(model));
    }
    if let Some(model) = claude_model(value) {
        return Ok(ModelSelection::Claude(model));
    }
    Err(unknown_model(value))
}

pub fn claude_model(value: &str) -> Option<ClaudeModel> {
    let lower = value.to_ascii_lowercase();
    lower.parse().ok().or_else(|| {
        let name = lower.strip_prefix("claude-").unwrap_or(&lower);
        format!("claude-{}", name.replace('.', "-")).parse().ok()
    })
}

pub(crate) fn unknown_model(value: &str) -> Error {
    let known = HarnessFamily::builtin()
        .into_iter()
        .flat_map(|family| family.models())
        .chain(std::iter::once(AntigravityHarness::selection(
            DEFAULT_MODEL,
        )))
        .map(|model| model.to_string())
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

fn install_id(home: &Path) -> String {
    let path = home.join("install_id");
    if let Ok(id) = std::fs::read_to_string(&path)
        && nanocode_platform::Uuid::parse_str(&id).is_ok()
    {
        return id;
    }
    let id = nanocode_platform::uuid_v4().to_string();
    let _ = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(&path, &id));
    id
}

async fn home_gates(home: &Path) -> Result<nanocode::gates::SharedGates> {
    Ok(nanocode_store_sqlite::home_gates(home).await?)
}

pub async fn read_committed_host_binding(
    home: &Path,
    session_id: &str,
) -> Result<Option<crate::StagedToolDescription>> {
    let sqlite = Arc::new(nanocode_store_sqlite::home_sqlite(home).await?);
    let binding = async {
        let store = nanocode::gates::log::SqlGates::sole(Arc::clone(&sqlite)).await?;
        committed_host_binding(Arc::new(store), session_id).await
    }
    .await;
    let closed = sqlite.close().await;
    let binding = binding?;
    closed?;
    Ok(binding)
}

async fn committed_host_binding(
    store: nanocode::gates::SharedGates,
    session_id: &str,
) -> Result<Option<crate::StagedToolDescription>> {
    use nanocode::durability::facts::fold_facts;
    use nanocode::gates::{AntigravityFold, ClaudeFold, CodexFold, PiFold};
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
                    google_override: None,
                    system_prompt: None,
                    clients,
                    headless,
                    cyber_access_program: None,
                    cache_ttl: None,
                    context_window: None,
                    image_elision: nanocode::claude::ImageElision::Off,
                    before_tool: None,
                };
                let model = AntigravityHarness::selection(DEFAULT_MODEL);
                let host =
                    EmbedHost::build_inner(config, &model, Thinking::Low, false, false).await?;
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
