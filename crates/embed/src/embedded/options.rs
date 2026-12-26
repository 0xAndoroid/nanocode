use std::{
    collections::HashMap,
    ffi::OsString,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use nanocode::{
    CacheTtlOption, ModelSelection, ModelTransport, ServiceTier, Thinking,
    durability::SessionStore,
    pi::{PiHarness, ProviderKind},
    tools::attachment::is_absolute_remote_workspace,
};
use nanocode_agent_host::GateLogs;

use super::{CommandPolicy, SessionContext, SessionSettings};
use crate::{
    auth_mode,
    config::{AuthMode, GoogleOptions, Harness},
    host::{self, EmbedClients, EmbedHostConfig, PiEndpointConfig, Result, Subagents},
};

pub struct Hand {
    pub endpoint: String,
    pub name: String,
    pub token: String,
    pub connect_timeout: Duration,
    pub call_timeout: Duration,
    pub reconnect_within: Option<Duration>,
}

#[derive(Default)]
pub struct OpenOptions {
    pub home: PathBuf,
    pub cwd: String,
    pub harness: String,
    pub model: String,
    pub thinking: Option<String>,
    pub tier: Option<String>,
    pub cyber_access_program: Option<nanocode::codex::CyberAccessProgram>,
    pub cache_ttl: Option<CacheTtlOption>,
    pub provider: Option<String>,
    pub base_url: Option<String>,
    pub provider_routing: Option<serde_json::Value>,
    pub auth_mode: Option<String>,
    pub account: Option<String>,
    pub identity: Option<crate::identity::SlotIdentity>,
    pub resume_session_id: Option<String>,
    pub instructions: Option<String>,
    pub context_window: Option<u64>,
    pub compaction_trigger: Option<u64>,
    pub before_compaction_attempt: Option<super::BeforeAttempt>,
    pub instructions_source: Option<super::InstructionsSource>,
    pub settings: SessionSettings,
    pub image_elision: nanocode::claude::ImageElision,
    pub env: HashMap<String, String>,
    pub environment: Vec<(OsString, OsString)>,
    pub pass_env: Vec<(OsString, OsString)>,
    pub pyrepl: Option<nanocode_home::PythonWorker>,
    pub policy: Option<CommandPolicy>,
    pub hand: Option<Hand>,
    pub tool_providers: Vec<Arc<dyn crate::tools::DynamicToolProvider>>,
    pub mcp: Option<nanocode::tools::mcp::McpDispatch>,
    pub no_tools: bool,
}

pub(super) struct Plan {
    pub(super) config: EmbedHostConfig,
    pub(super) model: ModelSelection,
    pub(super) launch: Launch,
    pub(super) no_tools: bool,
}

pub(super) struct Launch {
    pub(super) resume: Option<String>,
    pub(super) thinking: Thinking,
    pub(super) tier: ServiceTier,
    pub(super) compaction_trigger: Option<u64>,
    pub(super) before_compaction_attempt: Option<super::BeforeAttempt>,
    pub(super) instructions_source: Option<super::InstructionsSource>,
    pub(super) hand: Option<(Hand, PathBuf)>,
}

impl OpenOptions {
    pub(super) fn transient_context(&mut self) -> Result<Arc<SessionContext>> {
        if self.resume_session_id.is_none() {
            return Err("a transient fork requires a stored session ID".into());
        }
        if self.hand.is_some()
            || self.mcp.is_some()
            || self.pyrepl.is_some()
            || !self.tool_providers.is_empty()
            || self.no_tools
        {
            return Err("a transient fork inherits its source's tools without execution".into());
        }
        if !self.home.is_absolute() || !is_absolute_remote_workspace(Path::new(&self.cwd)) {
            return Err("session home and cwd must be absolute paths".into());
        }
        if let Some(policy) = &mut self.settings.context_steps {
            policy.validate_and_normalize()?;
        }
        Ok(Arc::new(SessionContext::transient_fork(
            self.home.clone(),
            std::mem::take(&mut self.settings),
        )))
    }

    pub(super) fn take_context(&mut self) -> Result<Arc<SessionContext>> {
        if let Some(policy) = &mut self.settings.context_steps {
            policy.validate_and_normalize()?;
        }
        if self.no_tools {
            if self.resume_session_id.is_some() {
                return Err("no_tools sessions cannot resume an existing session".into());
            }
            if self.hand.is_some() {
                return Err("no_tools sessions cannot use a replacement hand".into());
            }
            self.pyrepl = None;
            self.environment.clear();
            self.pass_env.clear();
            self.tool_providers.clear();
            self.mcp = None;
            let settings = &mut self.settings;
            settings.python_only = None;
            settings.web_fetch_command = Some(Vec::new());
            settings.web_search_command = Some(Vec::new());
            settings.no_subagents = Some(true);
            if !settings
                .hidden_tools
                .iter()
                .any(|name| name == "update_up_next")
            {
                settings.hidden_tools.push("update_up_next".into());
            }
        }
        let cwd = Path::new(&self.cwd);
        let cwd_is_absolute = if self.hand.is_some() {
            is_absolute_remote_workspace(cwd)
        } else {
            cwd.is_absolute()
        };
        if !self.home.is_absolute() || !cwd_is_absolute {
            return Err("session home and cwd must be absolute paths".into());
        }
        if self
            .pyrepl
            .as_ref()
            .is_some_and(|worker| !worker.absolute_paths())
        {
            return Err("Python worker and lease paths must be absolute".into());
        }
        let shell = if self.no_tools {
            nanocode_home::SessionShell::Disabled
        } else if let Some(hand) = &self.hand {
            if hand.name.trim().is_empty()
                || hand.token.trim().is_empty()
                || hand.endpoint.trim().is_empty()
            {
                return Err("a replacement hand requires a name, endpoint and token".into());
            }
            if self.pyrepl.is_some()
                || self.policy.is_some()
                || !self.tool_providers.is_empty()
                || !self.environment.is_empty()
                || !self.pass_env.is_empty()
            {
                return Err("configure tool execution on the replacement hand".into());
            }
            self.settings.load_project_instructions = Some(false);
            self.settings.load_user_settings = Some(false);
            nanocode_home::SessionShell::Disabled
        } else {
            if self.policy.is_none() {
                return Err("local session requires a command policy".into());
            }
            if !self.environment.iter().any(|(key, _)| key == "SHELL") {
                self.environment.push((
                    "SHELL".into(),
                    nanocode_home::shell::default_shell_path().into(),
                ));
            }
            let shell = self.check_environment()?;
            nanocode_home::SessionShell::System(shell)
        };
        let mut context = SessionContext::new(
            self.home.clone(),
            std::mem::take(&mut self.settings),
            std::mem::take(&mut self.environment),
            shell,
            self.policy.take(),
        );
        context.pass_env = std::mem::take(&mut self.pass_env);
        if let Some(worker) = self.pyrepl.take() {
            context.pyrepl = Ok(nanocode_home::Python {
                worker,
                host: Arc::new(nanocode_process::NativePythonHost),
            });
        }
        Ok(Arc::new(context))
    }

    fn check_environment(&self) -> Result<PathBuf> {
        let (_, shell) =
            SessionContext::validate_tool_environment(&self.environment, &self.pass_env)?;
        for (name, value) in self.environment.iter().chain(&self.pass_env) {
            if [
                "NANOCODE_RUNNER_TOKEN",
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "GEMINI_API_KEY",
                "GOOGLE_API_KEY",
                "OPENROUTER_API_KEY",
            ]
            .iter()
            .any(|key| name.eq_ignore_ascii_case(key))
                || nanocode_home::SessionEnvironment::controls(name)
                || self.env.iter().any(|(key, credential)| {
                    name.eq_ignore_ascii_case(key)
                        || (!credential.is_empty() && value == credential.as_str())
                })
            {
                return Err(
                    "reserved session and provider variables cannot be passed to tools".into(),
                );
            }
        }
        Ok(shell)
    }

    pub(super) fn selection(&self) -> Result<ModelSelection> {
        let harness = Harness::named(&self.harness).ok_or("unknown session harness")?;
        let model = self.model.trim();
        if model.is_empty() {
            return Err("a session requires a non-empty model".into());
        }
        let selected = match harness {
            Harness::Pi => PiHarness::selection(model),
            Harness::Antigravity => nanocode::antigravity::AntigravityHarness::selection(model),
            Harness::Claude | Harness::Codex => host::parse_model(model)?,
        };
        if selected.family() != harness.family() {
            return Err(format!(
                "model {model} does not belong to the {} harness",
                self.harness
            )
            .into());
        }
        Ok(selected)
    }

    pub(super) fn prepare(
        self,
        session_context: Arc<SessionContext>,
        model: ModelSelection,
        store: SessionStore,
        gates: GateLogs,
    ) -> Result<Plan> {
        let thinking = self
            .thinking
            .as_deref()
            .map(host::parse_thinking)
            .transpose()?
            .unwrap_or_else(|| model.default_thinking());
        let tier = self
            .tier
            .as_deref()
            .map(host::parse_tier)
            .transpose()?
            .unwrap_or(ServiceTier::Standard);
        let capabilities = model.capabilities(ModelTransport::Native);
        capabilities.check_thinking(thinking)?;
        capabilities.check_service_tier(tier)?;
        let workspace = match &self.hand {
            None if session_context.uses_stored_workspace() => PathBuf::from(&self.cwd),
            Some(_) => self.home.clone(),
            None if self.no_tools => std::fs::canonicalize(&self.cwd)?,
            None => {
                let shell = session_context
                    .chosen_shell()
                    .ok_or("local tools require an absolute SHELL")?;
                let file = std::fs::metadata(shell.path())?;
                if !file.is_file() {
                    return Err("local SHELL must be a file".into());
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    if file.permissions().mode() & 0o111 == 0 {
                        return Err("local SHELL must be executable".into());
                    }
                }
                std::fs::canonicalize(&self.cwd)?
            }
        };
        if !session_context.uses_stored_workspace() && !workspace.is_dir() {
            return Err("session workspace must be a directory".into());
        }
        let config = self.config(session_context, &model, workspace, store, gates)?;
        Ok(Plan {
            config,
            model,
            no_tools: self.no_tools,
            launch: Launch {
                resume: self.resume_session_id,
                thinking,
                tier,
                compaction_trigger: self.compaction_trigger,
                before_compaction_attempt: self.before_compaction_attempt,
                instructions_source: self.instructions_source,
                hand: self.hand.map(|hand| (hand, self.cwd.into())),
            },
        })
    }

    fn instructions(&self, settings: &SessionSettings) -> Option<String> {
        match &self.instructions {
            None if settings.exact_instructions => Some(String::new()),
            text => text.clone(),
        }
    }

    fn config(
        &self,
        session_context: Arc<SessionContext>,
        model: &ModelSelection,
        workspace: PathBuf,
        store: SessionStore,
        gates: GateLogs,
    ) -> Result<EmbedHostConfig> {
        let settings = &session_context.settings;
        let system_prompt = self.instructions(settings);
        let auth_mode = match self.auth_mode.as_deref() {
            Some("api-key" | "api_key") => AuthMode::ApiKey,
            Some("plan") => AuthMode::Plan,
            _ => return Err("select plan or api-key authentication".into()),
        };
        let cache_ttl = resolve_cache_ttl(self.cache_ttl, model, auth_mode)?;
        let google = GoogleOptions::default();
        let (clients, google_override) = self.clients(auth_mode, model, &google)?;
        Ok(EmbedHostConfig {
            subagents: if settings.no_subagents == Some(true) {
                Subagents::Off
            } else {
                Subagents::NativeModels
            },
            workspace,
            session_context,
            store: Some(store),
            gates: Some(gates),
            replace: self.hand.is_some(),
            tool_providers: self.tool_providers.clone(),
            runners: Vec::new(),
            runner_servers: Vec::new(),
            gateway: None,
            google,
            google_override,
            auth_mode,
            system_prompt,
            clients,
            headless: true,
            cyber_access_program: self.cyber_access_program,
            cache_ttl,
            context_window: self.context_window,
            max_output_tokens: None,
            compact_instructions: false,
            codex_direct: false,
            direct_tools: Vec::new(),
            codesign: true,
            skip_finish_check: true,
            image_elision: self.image_elision,
            no_reasoning_replay: false,
            tool_output_token_limit: None,
            lean_tool_arguments: false,
            working_state: None,
            hedge: nanocode::hedge::HedgePolicy::DEFAULT,
        })
    }

    fn clients(
        &self,
        mode: AuthMode,
        model: &ModelSelection,
        google: &GoogleOptions,
    ) -> Result<(EmbedClients, Option<nanocode::antigravity::GoogleConfig>)> {
        let antigravity = model.family().as_str() == nanocode::antigravity::FAMILY;
        let pi = model.family().as_str() == nanocode::pi::FAMILY;
        if self.base_url.is_some() && (!pi || mode == AuthMode::Plan) {
            return Err(
                "a custom base URL requires the Pi harness and API key authentication".into(),
            );
        }
        if self.provider_routing.is_some() && !pi {
            return Err("provider_routing requires the Pi harness".into());
        }
        let mut env: Vec<_> = self
            .env
            .iter()
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect();
        env.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let resolved = auth_mode::validate_and_resolve(
            mode,
            model,
            true,
            self.account.as_deref(),
            google,
            &self.home,
            &env,
        )?;
        let mut clients = EmbedClients::default();
        if pi {
            let provider = match &self.provider {
                Some(name) if name.trim().is_empty() => return Err("empty Pi provider".into()),
                None if self.base_url.is_none() => Some(
                    match ProviderKind::for_model(model.as_str()) {
                        ProviderKind::Anthropic => "anthropic",
                        ProviderKind::OpenAi => "openai",
                        ProviderKind::Google => "google",
                    }
                    .to_owned(),
                ),
                name => name.clone(),
            };
            let endpoint = PiEndpointConfig {
                provider,
                base_url: self.base_url.clone(),
                provider_routing: self.provider_routing.clone(),
            };
            clients.pi = Some(
                host::configure_pi_harness(PiHarness::new(), Some(&endpoint), &env)?
                    .require_explicit_api_key()?,
            );
        } else if antigravity {
            clients.antigravity = Some(
                nanocode::antigravity::AntigravityHarness::new()
                    .app_data(self.home.join("antigravity")),
            );
        }
        if let Some(dispatch) = &self.mcp {
            clients = clients.mcp_dispatch(dispatch.clone());
        }
        auth_mode::apply_held(resolved, self.identity.as_ref(), &self.home, clients)
    }
}

const fn claude_cache_ttl(ttl: CacheTtlOption) -> Option<nanocode::claude::CacheTtl> {
    match ttl {
        CacheTtlOption::FiveMinutes => Some(nanocode::claude::CacheTtl::FiveMinutes),
        CacheTtlOption::OneHour => Some(nanocode::claude::CacheTtl::OneHour),
        CacheTtlOption::ThirtyMinutes | CacheTtlOption::TwelveHours => None,
    }
}

const fn codex_cache_ttl(ttl: CacheTtlOption) -> Option<nanocode::codex::PromptCacheTtl> {
    match ttl {
        CacheTtlOption::ThirtyMinutes => Some(nanocode::codex::PromptCacheTtl::ThirtyMinutes),
        CacheTtlOption::TwelveHours => Some(nanocode::codex::PromptCacheTtl::TwelveHours),
        CacheTtlOption::FiveMinutes | CacheTtlOption::OneHour => None,
    }
}

fn resolve_cache_ttl(
    requested: Option<CacheTtlOption>,
    model: &ModelSelection,
    auth_mode: AuthMode,
) -> Result<Option<host::CacheTtlConfig>> {
    let Some(ttl) = requested else {
        return Ok(
            (model.family() == nanocode::HarnessFamily::Claude).then_some(
                host::CacheTtlConfig::Claude(nanocode::claude::CacheTtl::OneHour),
            ),
        );
    };
    model
        .capabilities(ModelTransport::Native)
        .check_cache_ttl(ttl)?;
    if model.family() == nanocode::HarnessFamily::Codex {
        if auth_mode == AuthMode::Plan {
            return Err(
                "cache_ttl for Codex requires OpenAI API-key authentication and is not supported with plan auth"
                    .into(),
            );
        }
        let codex_ttl = codex_cache_ttl(ttl)
            .ok_or_else(|| format!("cache_ttl {:?} is not supported for Codex", ttl.as_str()))?;
        return Ok(Some(host::CacheTtlConfig::Codex(codex_ttl)));
    }
    let claude_ttl = claude_cache_ttl(ttl)
        .ok_or_else(|| format!("cache_ttl {:?} is not supported for Claude", ttl.as_str()))?;
    Ok(Some(host::CacheTtlConfig::Claude(claude_ttl)))
}

#[cfg(test)]
pub(super) mod tests {
    use std::{future::Future, path::PathBuf, sync::Arc, time::Duration};

    use nanocode::{Model, codex::CyberAccessProgram};
    use nanocode_executor::{Builder, JoinHandle, TcpListener};
    use nanocode_sync::{SinkExt, StreamExt};
    use nanocode_websocket::{Message, server::Request};
    use serde_json::json;

    use super::{Hand, OpenOptions, Result};
    use crate::embedded::Session;

    const UNIX: &str = "/remote/work space";
    const WINDOWS: &str = r"C:\Users\user\work space";
    const VERBATIM: &str = r"\\?\C:\Users\user\work space";
    const FOREIGN: &str = if cfg!(windows) { UNIX } else { VERBATIM };
    const TOKEN: &str = "fixture-only";
    const NAME: &str = "loopback";
    const DEADLINE: Duration = Duration::from_secs(30);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Result<Self> {
            let path = std::env::temp_dir().join(format!(
                "nanocode-{label}-{}-{}",
                std::process::id(),
                nanocode_platform::uuid_v4()
            ));
            std::fs::create_dir(&path)?;
            Ok(Self(path))
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn run(future: impl Future<Output = Result<()>>) -> Result<()> {
        let runtime = Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async { nanocode_executor::timeout(DEADLINE, future).await? })
    }

    pub(in crate::embedded) async fn advertise(
        name: &str,
        workspace: &str,
    ) -> Result<(String, JoinHandle<Result<()>>)> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("ws://{}", listener.local_addr()?);
        let catalog =
            json!({"type": "catalog", "name": name, "workspace": workspace, "definitions": []})
                .to_string();
        let served = nanocode_executor::spawn(async move {
            let (stream, _) = listener.accept().await?;
            let mut ws =
                nanocode_websocket::accept_hdr_async(stream, |request: &Request, response| {
                    assert_eq!(
                        request
                            .headers()
                            .get("authorization")
                            .and_then(|value| value.to_str().ok()),
                        Some("Bearer fixture-only")
                    );
                    Ok(response)
                })
                .await?;
            ws.send(Message::text(catalog)).await?;
            while let Some(Ok(message)) = ws.next().await {
                if matches!(message, Message::Close(_)) {
                    break;
                }
                if let Message::Text(text) = message {
                    let request: serde_json::Value = serde_json::from_str(&text)?;
                    if request["type"] == "request" {
                        let operation = &request["operation"];
                        assert!(
                            operation.get("Execute").is_none() && operation.get("Call").is_none(),
                            "{operation}"
                        );
                        let reply = json!({"type":"reply","id":request["id"],"result":{"Ok":null}});
                        ws.send(Message::text(reply.to_string())).await?;
                    }
                }
            }
            Ok(())
        });
        Ok((url, served))
    }

    pub(in crate::embedded) fn hand(endpoint: String) -> Hand {
        Hand {
            endpoint,
            name: NAME.into(),
            token: TOKEN.into(),
            connect_timeout: DEADLINE,
            call_timeout: DEADLINE,
            reconnect_within: None,
        }
    }

    #[test]
    fn codex_app_server_daybreak_profile_selects_gpt_6_sol_with_daybreak_blue() -> Result<()> {
        let options = OpenOptions {
            harness: "codex".into(),
            model: "gpt-6-sol".into(),
            cyber_access_program: Some(CyberAccessProgram::DaybreakBlue),
            ..OpenOptions::default()
        };
        let selected = options.selection()?;
        assert_eq!(
            selected
                .as_codex()
                .filter(|model| !model.is_custom())
                .map(Model::as_str),
            Some("gpt-6-sol")
        );
        Ok(())
    }
    #[test]
    fn local_session_without_policy_is_refused() {
        let mut options = OpenOptions {
            home: std::env::temp_dir(),
            cwd: std::env::temp_dir().to_string_lossy().into_owned(),
            environment: vec![("HOME".into(), std::env::temp_dir().into_os_string())],
            policy: None,
            ..OpenOptions::default()
        };
        let error = options
            .take_context()
            .expect_err("local session without policy must fail");
        assert!(
            error.to_string().contains("command policy"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn embedded_open_binds_exact_cwd_across_platforms() -> Result<()> {
        run(async {
            for cwd in [
                UNIX,
                WINDOWS,
                VERBATIM,
                r"\\?\UNC\server\share\work space",
                "C:/work",
                "//remote/./space/../work space/",
            ] {
                let (endpoint, served) = advertise(NAME, cwd).await?;
                let home = TempDir::new("cross-os-hand")?;
                let options = OpenOptions {
                    home: home.0.clone(),
                    cwd: cwd.into(),
                    hand: Some(hand(endpoint)),
                    harness: "pi".into(),
                    model: "claude-sonnet-4-6".into(),
                    provider: Some("anthropic".into()),
                    base_url: Some("http://127.0.0.1:0".into()),
                    auth_mode: Some("api-key".into()),
                    env: [("ANTHROPIC_API_KEY".into(), "local-fixture".into())].into(),
                    ..OpenOptions::default()
                };
                let opened = Session::open(options).await;
                let closed = match opened {
                    Ok(session) => {
                        session
                            .close(false, crate::embedded::CloseCompaction::Cancel)
                            .await
                    }
                    Err(error) => Err(error),
                };
                drop(home);
                closed?;
                served.await??;
            }
            Ok(())
        })
    }

    #[test]
    fn embedded_local_cwd_and_session_home_are_host_native() -> Result<()> {
        run(async {
            let native = std::env::temp_dir();
            let foreign = if cfg!(windows) { UNIX } else { WINDOWS };
            for (home, cwd, replaced) in [
                (native.clone(), foreign, false),
                (foreign.into(), FOREIGN, true),
                (native.clone(), "C:work", true),
            ] {
                let mut options = OpenOptions {
                    home,
                    cwd: cwd.into(),
                    ..OpenOptions::default()
                };
                if replaced {
                    options.hand = Some(hand("ws://127.0.0.1:0".into()));
                } else {
                    options.policy = Some(Arc::new(|_, _| Ok(())));
                    options.environment = vec![("HOME".into(), native.clone().into())];
                }
                let Err(error) = Session::open(options).await else {
                    return Err("accepted an invalid workspace".into());
                };
                assert_eq!(
                    error.to_string(),
                    "session home and cwd must be absolute paths"
                );
            }
            Ok(())
        })
    }

    #[test]
    fn replacement_hand_rejects_local_tool_providers() {
        struct LocalProvider;
        impl crate::tools::DynamicToolProvider for LocalProvider {}

        let mut options = OpenOptions {
            home: std::env::temp_dir(),
            cwd: FOREIGN.into(),
            hand: Some(hand("ws://127.0.0.1:0".into())),
            tool_providers: vec![Arc::new(LocalProvider)],
            ..OpenOptions::default()
        };
        let error = options
            .take_context()
            .expect_err("local provider on a Hand");
        assert_eq!(
            error.to_string(),
            "configure tool execution on the replacement hand"
        );
    }

    #[cfg(unix)]
    #[test]
    fn concurrent_embedded_sessions_isolate_homes_and_settings() {
        use std::{collections::HashMap, sync::Arc};

        let root = std::env::temp_dir().join(format!(
            "nanocode-embedded-isolation-{}",
            nanocode_platform::uuid_v4()
        ));
        let home_a = root.join("nc-a");
        let home_b = root.join("nc-b");
        let user_a = root.join("user-a");
        let user_b = root.join("user-b");
        let ws_a = root.join("ws-a");
        let ws_b = root.join("ws-b");
        for dir in [&home_a, &home_b, &user_a, &user_b, &ws_a, &ws_b] {
            std::fs::create_dir_all(dir).expect("create test dir");
        }

        let make_options = |harness: &str,
                            model: &str,
                            api_env_key: &str,
                            home: &std::path::Path,
                            user_home: &std::path::Path,
                            ws: &std::path::Path,
                            settings: nanocode_home::SessionSettings| {
            let mut env = HashMap::new();
            env.insert(api_env_key.to_owned(), "sk-test-fake-key-123456".to_owned());
            OpenOptions {
                home: home.to_path_buf(),
                cwd: ws.to_string_lossy().into_owned(),
                harness: harness.to_owned(),
                model: model.to_owned(),
                auth_mode: Some("api-key".to_owned()),
                env,
                environment: vec![
                    ("HOME".into(), user_home.as_os_str().to_owned()),
                    ("SHELL".into(), "/bin/bash".into()),
                    ("PATH".into(), "/usr/bin:/bin".into()),
                ],
                settings,
                policy: Some(Arc::new(|_, _| Ok(()))),
                ..OpenOptions::default()
            }
        };

        let opts_a = make_options(
            "claude",
            "claude-sonnet-4-6",
            "ANTHROPIC_API_KEY",
            &home_a,
            &user_a,
            &ws_a,
            nanocode_home::SessionSettings {
                load_user_settings: Some(false),
                no_subagents: Some(true),
                tool_timeout_max_ms: Some(1500),
                ..nanocode_home::SessionSettings::default()
            },
        );
        let opts_b = make_options(
            "codex",
            "gpt-6.3-astra",
            "OPENAI_API_KEY",
            &home_b,
            &user_b,
            &ws_b,
            nanocode_home::SessionSettings {
                load_user_settings: Some(true),
                tool_timeout_max_ms: Some(9000),
                ..nanocode_home::SessionSettings::default()
            },
        );

        let runtime = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        runtime.block_on(async {
            let (res_a, res_b) = nanocode_sync::future::join(
                super::super::Session::open(opts_a),
                super::super::Session::open(opts_b),
            )
            .await;
            let session_a = res_a.expect("open session A");
            let session_b = res_b.expect("open session B");

            assert_eq!(session_a.host.config.subagents, super::Subagents::Off);
            assert_eq!(
                session_b.host.config.subagents,
                super::Subagents::NativeModels
            );
            let ctx_a = Arc::clone(&session_a.context);
            let ctx_b = Arc::clone(&session_b.context);
            assert_eq!(ctx_a.nanocode_home, home_a);
            assert_eq!(ctx_b.nanocode_home, home_b);
            assert_eq!(ctx_a.bash_timeout_ms(), Some(1500));
            assert_eq!(ctx_b.bash_timeout_ms(), Some(9000));
            assert_eq!(
                ctx_a.agent_home().expect("home A").claude_home(),
                home_a.join("claude")
            );
            assert_eq!(
                ctx_b.agent_home().expect("home B").claude_home(),
                user_b.join(".claude")
            );

            session_a
                .close(false, crate::embedded::CloseCompaction::Cancel)
                .await
                .expect("close A");
            session_b
                .close(false, crate::embedded::CloseCompaction::Cancel)
                .await
                .expect("close B");
        });

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn antigravity_tools_follow_each_session_context() {
        use std::sync::Arc;

        let root = std::env::temp_dir().join(format!(
            "nanocode-per-backend-ctx-{}",
            nanocode_platform::uuid_v4()
        ));
        let ws = root.join("ws");
        std::fs::create_dir_all(&ws).expect("ws");
        let context = |home: &str, background: bool| {
            Arc::new(nanocode_home::SessionContext::new(
                root.join(home),
                nanocode_home::SessionSettings {
                    disable_background_tasks_tool: Some(!background),
                    ..nanocode_home::SessionSettings::default()
                },
                Vec::new(),
                nanocode_home::SessionShell::System("/bin/bash".into()),
                Some(Arc::new(|_, _| Ok(()))),
            ))
        };
        let agy_minimal = context("agy-a", false);
        let agy_full = context("agy-b", true);

        let tools_min = nanocode::antigravity::host_tools(
            ws.clone(),
            root.join("agy-a/antigravity"),
            Arc::new(nanocode::antigravity::LocalFiles),
            Arc::new(nanocode_process::ShellSessions::with_environment(
                Arc::clone(&agy_minimal),
                Default::default(),
            )),
            Arc::clone(&agy_minimal),
        )
        .expect("agy minimal tools");
        let tools_full = nanocode::antigravity::host_tools(
            ws,
            root.join("agy-b/antigravity"),
            Arc::new(nanocode::antigravity::LocalFiles),
            Arc::new(nanocode_process::ShellSessions::with_environment(
                Arc::clone(&agy_full),
                Default::default(),
            )),
            Arc::clone(&agy_full),
        )
        .expect("agy full tools");

        let min_names: Vec<_> = tools_min
            .registered_tools()
            .map(|tool| tool.definition().name().to_owned())
            .collect();
        let full_names: Vec<_> = tools_full
            .registered_tools()
            .map(|tool| tool.definition().name().to_owned())
            .collect();
        assert!(!min_names.iter().any(|name| name == "manage_task"));
        assert!(!min_names.iter().any(|name| name == "search_web"));
        assert!(full_names.iter().any(|name| name == "manage_task"));
        assert!(!full_names.iter().any(|name| name == "search_web"));

        let _ = std::fs::remove_dir_all(&root);
    }
}
