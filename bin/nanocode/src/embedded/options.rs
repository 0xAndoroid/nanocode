use std::{
    collections::HashMap,
    ffi::OsString,
    num::NonZeroU32,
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

use super::{CommandPolicy, SessionScope, SessionSettings};
use crate::{
    auth_mode,
    cli::{AuthModeArg, CyberAccessProgramArg, GoogleArgs, HarnessArg},
    host::{self, HostConfig, ModelClients, PiEndpointConfig, Result, Subagents},
};

pub struct Hand {
    pub endpoint: String,
    pub name: String,
    pub token: String,
    pub connect_timeout: Duration,
    pub call_timeout: Duration,
    pub reconnect_within: Option<Duration>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Cua {
    /// Local embedded sessions reject this default instead of assuming `current_exe()`
    /// is the `nanocode` CLI.
    #[default]
    Unconfigured,
    Disabled,
    Driver(PathBuf),
}

#[derive(Default)]
pub struct OpenOptions {
    pub home: PathBuf,
    pub cwd: String,
    pub harness: String,
    pub model: String,
    pub thinking: Option<String>,
    pub tier: Option<String>,
    pub cyber_access_program: Option<String>,
    pub cache_ttl: Option<String>,
    pub provider: Option<String>,
    pub base_url: Option<String>,
    pub auth_mode: Option<String>,
    pub account: Option<String>,
    pub resume_session_id: Option<String>,
    pub instructions: Option<String>,
    pub instructions_file: Option<String>,
    pub context_window: Option<u64>,
    pub compaction_trigger: Option<u64>,
    pub max_model_requests: Option<NonZeroU32>,
    pub settings: SessionSettings,
    pub finish_check: Option<bool>,
    pub image_elision: nanocode::claude::ImageElision,
    pub env: HashMap<String, String>,
    pub environment: Vec<(OsString, OsString)>,
    pub pass_env: Vec<(OsString, OsString)>,
    pub pyrepl: Option<nanocode_home::PythonWorker>,
    pub policy: Option<CommandPolicy>,
    pub hand: Option<Hand>,
    pub mcp: Option<nanocode::tools::mcp::McpDispatch>,
    pub cua: Cua,
}

pub(super) struct Plan {
    pub(super) config: HostConfig,
    pub(super) model: ModelSelection,
    pub(super) launch: Launch,
}

pub(super) struct Launch {
    pub(super) resume: Option<String>,
    pub(super) thinking: Thinking,
    pub(super) tier: ServiceTier,
    pub(super) compaction_trigger: Option<u64>,
    pub(super) hand: Option<(Hand, PathBuf)>,
}

impl OpenOptions {
    pub(super) fn take_scope(&mut self) -> Result<(Arc<SessionScope>, host::CuaMode)> {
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
        let cua = if let Some(hand) = &self.hand {
            if hand.name.trim().is_empty()
                || hand.token.trim().is_empty()
                || hand.endpoint.trim().is_empty()
            {
                return Err("a replacement hand requires a name, endpoint and token".into());
            }
            if self.pyrepl.is_some()
                || self.policy.is_some()
                || matches!(self.cua, Cua::Driver(_))
                || !self.environment.is_empty()
                || !self.pass_env.is_empty()
            {
                return Err("configure tool execution on the replacement hand".into());
            }
            self.settings.load_project_instructions = Some(false);
            self.settings.load_user_settings = Some(false);
            host::CuaMode::Disabled
        } else {
            if self.policy.is_none() {
                return Err("local session requires a command policy".into());
            }
            let cua_config = match std::mem::replace(&mut self.cua, Cua::Disabled) {
                Cua::Unconfigured => {
                    return Err(
                        "local session requires an explicit cua configuration: set OpenOptions::cua to Cua::Driver(path) or Cua::Disabled"
                            .into(),
                    );
                }
                Cua::Driver(path) if !path.is_absolute() => {
                    return Err("cua-driver path must be absolute".into());
                }
                Cua::Disabled => None,
                Cua::Driver(path) => Some(path),
            };
            if !self.environment.iter().any(|(key, _)| key == "SHELL") {
                self.environment.push((
                    "SHELL".into(),
                    nanocode_home::shell::default_shell_path().into(),
                ));
            }
            let tool_home = self.check_environment()?;
            match cua_config {
                None => host::CuaMode::Disabled,
                Some(path) => host::CuaMode::Driver {
                    path,
                    home: tool_home,
                    nanocode_home: self.home.clone(),
                },
            }
        };
        Ok((
            Arc::new(SessionScope {
                settings: Arc::new(std::mem::take(&mut self.settings)),
                nanocode_home: self.home.clone(),
                environment: std::mem::take(&mut self.environment),
                pass_env: std::mem::take(&mut self.pass_env),
                pyrepl_bin: self.pyrepl.take(),
                pre_tool_hook: self.policy.take(),
            }),
            cua,
        ))
    }

    fn check_environment(&self) -> Result<PathBuf> {
        let Some((_, home)) = self.environment.iter().rev().find(|(key, _)| key == "HOME") else {
            return Err("local tools require an absolute HOME".into());
        };
        let home = PathBuf::from(home);
        if !home.is_absolute() {
            return Err("local tools require an absolute HOME".into());
        }
        if self.pass_env.iter().any(|(key, _)| {
            ["HOME", "NANOCODE_HOME", "PATH", "SHELL"]
                .iter()
                .any(|name| key.eq_ignore_ascii_case(name))
        }) {
            return Err("pass_env cannot override the home or shell environment".into());
        }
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
        Ok(home)
    }

    pub(super) fn selection(&self) -> Result<ModelSelection> {
        let harness = HarnessArg::named(&self.harness).ok_or("unknown session harness")?;
        let model = self.model.trim();
        if model.is_empty() {
            return Err("a session requires a non-empty model".into());
        }
        let selected = match harness {
            HarnessArg::Pi => PiHarness::selection(model),
            HarnessArg::Antigravity => nanocode::antigravity::AntigravityHarness::selection(model),
            HarnessArg::Claude | HarnessArg::Codex => host::parse_model(model)?,
        };
        if selected.family() != crate::family(harness) {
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
        model: ModelSelection,
        store: SessionStore,
        gates: GateLogs,
        cua: host::CuaMode,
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
            Some(_) => self.home.clone(),
            None => {
                let shell = nanocode_home::shell::chosen()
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
        if !workspace.is_dir() {
            return Err("session workspace must be a directory".into());
        }
        let config = self.config(&model, workspace, store, gates, cua)?;
        Ok(Plan {
            config,
            model,
            launch: Launch {
                resume: self.resume_session_id,
                thinking,
                tier,
                compaction_trigger: self.compaction_trigger,
                hand: self.hand.map(|hand| (hand, self.cwd.into())),
            },
        })
    }

    fn instructions(&self) -> Result<Option<String>> {
        match (&self.instructions, &self.instructions_file) {
            (Some(_), Some(_)) => Err("choose instructions or instructions_file, not both".into()),
            (None, Some(_)) if self.hand.is_some() => {
                Err("supply the hand's instructions as text".into())
            }
            (None, Some(path)) if !Path::new(path).is_absolute() => {
                Err("instructions_file must be absolute".into())
            }
            (None, Some(path)) => Ok(Some(std::fs::read_to_string(path)?)),
            (None, None) if nanocode_home::session_settings().exact_instructions => {
                Ok(Some(String::new()))
            }
            (text, None) => Ok(text.clone()),
        }
    }

    fn config(
        &self,
        model: &ModelSelection,
        workspace: PathBuf,
        store: SessionStore,
        gates: GateLogs,
        cua: host::CuaMode,
    ) -> Result<HostConfig> {
        let settings = nanocode_home::session_settings();
        let system_prompt = self.instructions()?;
        let requested_cache_ttl = self.cache_ttl.as_deref().map(parse_cache_ttl).transpose()?;
        let auth_mode = match self.auth_mode.as_deref() {
            Some("api-key" | "api_key") => AuthModeArg::ApiKey,
            Some("plan") => AuthModeArg::Plan,
            _ => return Err("select plan or api-key authentication".into()),
        };
        let cache_ttl = resolve_cache_ttl(requested_cache_ttl, model, auth_mode)?;
        let google = GoogleArgs::default();
        let (clients, google_override) = self.clients(auth_mode, model, &google)?;
        Ok(HostConfig {
            workspace,
            store: Some(store),
            gates: Some(gates),
            subagents: if settings.no_subagents == Some(true) {
                Subagents::Off
            } else {
                Subagents::NativeModels
            },
            replace: self.hand.is_some(),
            cua,
            runners: Vec::new(),
            runner_servers: Vec::new(),
            gateway: None,
            google,
            google_override,
            auth_mode,
            system_prompt,
            clients,
            headless: true,
            cyber_access_program: self
                .cyber_access_program
                .as_deref()
                .map(CyberAccessProgramArg::parse)
                .transpose()?
                .map(Into::into),
            cache_ttl,
            pi_endpoint: None,
            context_window: self.context_window,
            max_output_tokens: None,
            compact_instructions: false,
            codex_direct: false,
            direct_tools: Vec::new(),
            codesign: true,
            skip_finish_check: !self.finish_check.unwrap_or(false),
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
        mode: AuthModeArg,
        model: &ModelSelection,
        google: &GoogleArgs,
    ) -> Result<(ModelClients, Option<nanocode::antigravity::GoogleConfig>)> {
        let antigravity = model.family().as_str() == nanocode::antigravity::FAMILY;
        if self.max_model_requests.is_some() && !(antigravity && mode == AuthModeArg::ApiKey) {
            return Err(
                "max_model_requests requires antigravity with api-key authentication".into(),
            );
        }
        let pi = model.family().as_str() == nanocode::pi::FAMILY;
        if self.base_url.is_some() && (!pi || mode == AuthModeArg::Plan) {
            return Err(
                "a custom base URL requires the Pi harness and API key authentication".into(),
            );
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
        let mut clients = ModelClients::default();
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
            };
            clients.pi = Some(
                host::configure_pi_harness(PiHarness::new(), Some(&endpoint), &env)?
                    .require_explicit_api_key()?,
            );
        } else if antigravity {
            let mut harness = nanocode::antigravity::AntigravityHarness::new()
                .app_data(self.home.join("antigravity"));
            if let Some(limit) = self.max_model_requests {
                harness = harness.max_requests(limit);
            }
            clients.antigravity = Some(harness);
        }
        if let Some(dispatch) = &self.mcp {
            clients = clients.mcp_dispatch(dispatch.clone());
        }
        auth_mode::apply(resolved, &self.home, clients)
    }
}

fn parse_cache_ttl(value: &str) -> Result<CacheTtlOption> {
    match value.trim().to_ascii_lowercase().as_str() {
        "5m" => Ok(CacheTtlOption::FiveMinutes),
        "30m" => Ok(CacheTtlOption::ThirtyMinutes),
        "1h" => Ok(CacheTtlOption::OneHour),
        "12h" => Ok(CacheTtlOption::TwelveHours),
        other => Err(format!("unknown cache_ttl {other:?}; expected 5m, 30m, 1h, or 12h").into()),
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
    auth_mode: AuthModeArg,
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
        if auth_mode == AuthModeArg::Plan {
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
mod tests {
    use std::{
        future::Future,
        path::{Path, PathBuf},
        sync::Arc,
        time::Duration,
    };

    use nanocode::{Model, codex::CyberAccessProgram};
    use nanocode_executor::{Builder, JoinHandle, TcpListener};
    use nanocode_sync::{SinkExt, StreamExt};
    use nanocode_websocket::{Message, server::Request};
    use serde_json::json;

    use super::{CyberAccessProgramArg, Hand, OpenOptions, Result};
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

    async fn advertise(name: &str, workspace: &str) -> Result<(String, JoinHandle<Result<()>>)> {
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
            }
            Ok(())
        });
        Ok((url, served))
    }

    fn hand(endpoint: String) -> Hand {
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
            cyber_access_program: Some("daybreakBlue".into()),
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
        assert_eq!(
            CyberAccessProgramArg::parse("daybreakBlue").map(CyberAccessProgram::from),
            Ok(CyberAccessProgram::DaybreakBlue)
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
            .take_scope()
            .err()
            .expect("local session without policy must fail");
        assert!(
            error.to_string().contains("command policy"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn listen_configured_refuses_missing_command_policy() {
        let runtime = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let result = runtime.block_on(nanocode::hand::listen_configured(
            "127.0.0.1:0".parse().expect("socket addr"),
            "test-token".to_owned(),
            nanocode::hand::HandConfig {
                name: "test-hand".to_owned(),
                directory: std::env::temp_dir(),
                nanocode_home: std::env::temp_dir(),
                environment: vec![
                    ("HOME".into(), std::env::temp_dir().into_os_string()),
                    ("SHELL".into(), "/bin/sh".into()),
                ],
                pass_env: Vec::new(),
                pyrepl: nanocode_home::PythonWorker {
                    executable: std::path::PathBuf::from("/usr/bin/true"),
                    lease: nanocode_home::PythonLease::Session,
                },
                settings: nanocode_home::SessionSettings::default(),
                pre_tool_hook: None,
            },
        ));
        let Err(error) = result else {
            panic!("expected refusal error");
        };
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
                    Ok(session) => session.close(false).await,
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
                    options.policy = Some(Arc::new(|_: &str, _: &Path| Ok(())));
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
    fn embedded_cua_validation_rejects_relative_driver_and_hand_driver() {
        let temp = std::env::temp_dir();
        let mut relative = OpenOptions {
            home: temp.clone(),
            cwd: temp.display().to_string(),
            environment: vec![("HOME".into(), temp.clone().into_os_string())],
            policy: Some(std::sync::Arc::new(|_: &str, _: &std::path::Path| Ok(()))),
            cua: super::Cua::Driver("relative/cua-driver".into()),
            ..OpenOptions::default()
        };
        let err = relative
            .take_scope()
            .err()
            .expect("relative cua-driver must be rejected");
        assert!(err.to_string().contains("absolute"), "unexpected: {err}");

        let mut hand_driver = OpenOptions {
            home: temp.clone(),
            cwd: temp.display().to_string(),
            hand: Some(super::Hand {
                endpoint: "ws://127.0.0.1:9".into(),
                name: "hand".into(),
                token: "tok".into(),
                connect_timeout: std::time::Duration::from_secs(1),
                call_timeout: std::time::Duration::from_secs(1),
                reconnect_within: None,
            }),
            cua: super::Cua::Driver(temp.join("cua-driver")),
            ..OpenOptions::default()
        };
        let err = hand_driver
            .take_scope()
            .err()
            .expect("replacement hand must reject local cua-driver");
        assert!(
            err.to_string().contains("replacement hand"),
            "unexpected: {err}"
        );
    }
}
