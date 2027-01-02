use std::{
    collections::BTreeSet,
    io::{BufRead, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use nanocode::{HarnessFamily, ModelSelection, ModelTransport, ServiceTier, Thinking};
use nanocode_agent_host::acp::{
    AcpBackend, AcpServer, ActiveSession, AgentInfo, ConfigOption, ConfigOptionValue, HostFuture,
    InitialConfigOption, LoadSessionRequest, LoadedSession, McpCapabilities, McpServerConfig,
    NewSessionRequest, PromptCapabilities, RpcError, SESSION_LIST_PAGE_SIZE, SelectOption,
    ServerCapabilities, SessionInfo, SessionListPage, decode_cursor, encode_cursor,
    format_unix_ms_iso8601,
};
use nanocode_sync::mpsc;

use crate::{
    app,
    cli::{CodexOrchestrationArg, HarnessArg, SessionArgs},
    defaults, family, hedge_policy,
    host::{
        self, Gateway, Host, HostConfig, ModelClients, Result, Route, RunnerConfigs, Subagents,
    },
    models, prepare, runner_failure, sessions, working_state_policy,
};

const INBOUND_CHANNEL_CAPACITY: usize = 64;
const OUTBOUND_CHANNEL_CAPACITY: usize = 256;

struct CliSessionState {
    shutdown: Box<dyn FnOnce() -> HostFuture<'static, ()> + Send>,
    route: Route,
    model: ModelSelection,
    thinking: Thinking,
    tier: ServiceTier,
}

struct CliAcpBackend {
    args: SessionArgs,
    home: PathBuf,
    clients: ModelClients,
    gateway: Option<Gateway>,
    runners: RunnerConfigs,
    working_state: Option<nanocode::oai::session::working_state::WorkingStatePolicy>,
    hedge: nanocode::hedge::HedgePolicy,
    default_route: Route,
    default_model: ModelSelection,
    default_thinking: Thinking,
    default_tier: ServiceTier,
    default_workspace: PathBuf,
}

#[inline(never)]
pub(super) fn acp(
    args: Box<SessionArgs>,
    clients: ModelClients,
) -> nanocode_sync::future::BoxFuture<'static, Result<ExitCode>> {
    Box::pin(async move {
        let backend = CliAcpBackend::init(*args, clients).await?;
        let (inbound_tx, inbound_rx) = mpsc::channel::<String>(INBOUND_CHANNEL_CAPACITY);
        let (outbound_tx, mut outbound_rx) = mpsc::channel::<String>(OUTBOUND_CHANNEL_CAPACITY);
        let (shutdown_tx, mut shutdown_rx) = mpsc::channel::<()>(1);
        let reader_thread = std::thread::Builder::new()
            .name("nanocode-acp-stdin".to_owned())
            .spawn(move || read_stdin_lines(inbound_tx))?;
        let writer_thread = std::thread::Builder::new()
            .name("nanocode-acp-stdout".to_owned())
            .spawn(move || write_stdout_lines(&mut outbound_rx))?;
        let mut signals = Signals::listen()?;
        let server = AcpServer::new(backend);
        let mut run = Box::pin(server.run_until(
            inbound_rx,
            outbound_tx,
            Box::pin(async move {
                let _ = shutdown_rx.recv().await;
            }),
        ));
        let outcome = nanocode_sync::select! {
            result = &mut run => match result {
                Ok(()) => Ok(ExitCode::SUCCESS),
                Err(error) => Err(error.message.into()),
            },
            status = signals.recv() => {
                drop(shutdown_tx);
                let _ = run.await;
                Ok(status)
            }
        };
        drop(reader_thread);
        let _ = writer_thread.join();
        outcome
    })
}

fn read_stdin_lines(sender: mpsc::Sender<String>) {
    let mut stdin = std::io::stdin().lock();
    let mut raw = Vec::new();
    loop {
        raw.clear();
        match stdin.read_until(b'\n', &mut raw) {
            Ok(0) => return,
            Ok(_) => {
                while matches!(raw.last(), Some(b'\n' | b'\r')) {
                    raw.pop();
                }
                let line = match String::from_utf8(std::mem::take(&mut raw)) {
                    Ok(line) => line,
                    Err(_) => "\u{FFFD}".to_owned(),
                };
                if sender.blocking_send(line).is_err() {
                    return;
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => {
                let _ = writeln!(std::io::stderr(), "nanocode acp: stdin read error: {error}");
                return;
            }
        }
    }
}

fn write_stdout_lines(receiver: &mut mpsc::Receiver<String>) {
    let mut stdout = std::io::stdout().lock();
    while let Some(line) = receiver.blocking_recv() {
        if stdout.write_all(line.as_bytes()).is_err()
            || stdout.write_all(b"\n").is_err()
            || stdout.flush().is_err()
        {
            return;
        }
    }
}

impl CliAcpBackend {
    async fn init(args: SessionArgs, clients: ModelClients) -> Result<Self> {
        let default_workspace = match &args.workspace {
            Some(path) => {
                let owned = path.clone();
                let display = owned.display().to_string();
                nanocode_platform::spawn_blocking(move || std::fs::canonicalize(&owned))
                    .await?
                    .map_err(|error| format!("workspace {display}: {error}"))?
            }
            None => std::env::current_dir()?,
        };
        let home = host::home_dir(args.home.as_deref())?;
        let gateway = host::gateway(&args.gateway)?;
        if args.cyber_access_program.is_some() && gateway.is_some() {
            return Err(
                "--cyber-access-program needs OpenAI itself; it is unavailable with --gateway"
                    .into(),
            );
        }
        if gateway.is_some() && clients.supplies_openai() {
            return Err(
                "this binary supplies its own Codex client; --gateway is unavailable".into(),
            );
        }
        let saved = defaults::load(&home).await?;
        let saved_harness = saved.harness()?;
        let saved_model = saved.model.clone().filter(|_| {
            !clients.has_session_endpoint()
                && args.model.is_none()
                && args
                    .harness
                    .is_none_or(|harness| Some(harness) == saved_harness)
        });
        let requested_model = args.model.clone().or_else(|| saved_model.clone());
        let requested_harness = args.harness.or_else(|| {
            saved_harness.filter(|_| !clients.has_session_endpoint() && args.model.is_none())
        });
        let pi = requested_harness == Some(HarnessArg::Pi);
        let inferred = requested_harness
            .is_none()
            .then(|| {
                (!clients.has_session_endpoint())
                    .then(|| {
                        requested_model
                            .as_deref()
                            .and_then(nanocode::HarnessFamily::infer_for_model)
                    })
                    .flatten()
            })
            .flatten();
        let antigravity = match requested_harness {
            Some(harness) => harness == HarnessArg::Antigravity,
            None => {
                inferred.as_ref().map(nanocode::HarnessFamily::as_str)
                    == Some(nanocode::antigravity::FAMILY)
            }
        };
        let grok = match requested_harness {
            Some(harness) => harness == HarnessArg::Grok,
            None => {
                inferred.as_ref().map(nanocode::HarnessFamily::as_str)
                    == Some(nanocode::grok::FAMILY)
            }
        };
        if !antigravity
            && !grok
            && !pi
            && requested_model
                .as_deref()
                .is_none_or(|model| clients.resolve(model).is_err())
        {
            clients.listed().await?;
        }
        let (default_route, default_model) = resolve_selection(
            &clients,
            requested_model.as_deref(),
            requested_harness,
            &home,
            saved_model.is_some(),
        )?;
        if let Some(gateway) = &gateway
            && default_route == Route::Native
        {
            gateway.check(&default_model)?;
        }
        let defaulted = requested_model.is_none()
            && requested_harness.is_none()
            && clients.codex_models().is_none();
        let capabilities = default_model.capabilities(ModelTransport::Native);
        let saved_thinking = saved
            .thinking()?
            .filter(|thinking| capabilities.supports_thinking(*thinking));
        let saved_tier = saved
            .tier()?
            .filter(|tier| capabilities.supports_service_tier(*tier));
        let default_thinking = match (&args.thinking, saved_thinking) {
            (Some(value), _) => host::parse_thinking(value)?,
            (None, Some(thinking)) => thinking,
            (None, None) if defaulted && capabilities.supports_thinking(Thinking::Xhigh) => {
                Thinking::Xhigh
            }
            (None, None) => default_model.default_thinking(),
        };
        capabilities.check_thinking(default_thinking)?;
        let default_tier = match &args.tier {
            Some(value) => host::parse_tier(value)?,
            None => saved_tier.unwrap_or(ServiceTier::Standard),
        };
        capabilities.check_service_tier(default_tier)?;
        nanocode::codex_tools::apply_patch::set_lenient_matching(args.lenient_patches);
        if let Some(min_wait_ms) = args.min_wait_ms {
            nanocode_process::set_min_wait_ms(min_wait_ms);
        }
        if let Some(time_limit) = args.time_limit {
            nanocode_process::set_time_limit(std::time::Duration::from_secs(time_limit));
        }
        let runners = host::runner_configs(&args.remote)?;
        let working_state = working_state_policy(&args)?;
        let hedge = hedge_policy(&args)?;
        Ok(Self {
            args,
            home,
            clients,
            gateway,
            runners,
            working_state,
            hedge,
            default_route,
            default_model,
            default_thinking,
            default_tier,
            default_workspace,
        })
    }

    async fn build_host(
        &self,
        cwd: &Path,
        mcp_servers: &[McpServerConfig],
        route: Route,
        model: &ModelSelection,
        thinking: Thinking,
    ) -> std::result::Result<Host, RpcError> {
        let workspace = resolve_directory(cwd).await?;
        let mut clients = apply_session_mcp(self.clients.clone(), &workspace, mcp_servers)?;
        let args = self.args.clone();
        let home = self.home.clone();
        let gateway = self.gateway.clone();
        let selected = model.clone();
        let (session_context, (embed, google_override)) =
            nanocode_platform::spawn_blocking(move || -> Result<_> {
                let auth = prepare::resolve_auth(&args, &home, &selected, route, gateway.as_ref())?;
                let applied = crate::auth_mode::apply(auth, &home, clients.embed)?;
                let context = prepare::build_session_context(
                    home,
                    &args,
                    nanocode_home::SessionSettings::default(),
                    crate::runner_token(),
                )?;
                Ok((context, applied))
            })
            .await
            .map_err(|error| RpcError::internal(error.to_string()))?
            .map_err(|error| RpcError::invalid_params(error.to_string()))?;
        clients.embed = embed;
        let max_output_tokens = self
            .args
            .max_output_tokens
            .map(u32::try_from)
            .transpose()
            .map_err(|error| RpcError::invalid_params(format!("--max-output-tokens: {error}")))?;
        let tool_output_token_limit = self
            .args
            .tool_output_token_limit
            .map(usize::try_from)
            .transpose()
            .map_err(|error| {
                RpcError::invalid_params(format!("--tool-output-token-limit: {error}"))
            })?;
        let (store, gates) = if self.args.ephemeral {
            (None, None)
        } else {
            let (store, gates) = host::open_gate_store(&self.home, Some(model), true)
                .await
                .map_err(|error| RpcError::internal(error.to_string()))?;
            (Some(store), Some(gates))
        };
        let config = HostConfig {
            workspace,
            session_context,
            store,
            gates,
            subagents: match (self.args.no_subagents, self.args.subagents) {
                (true, _) => Subagents::Off,
                (false, false) => Subagents::NativeModels,
                (false, true) => Subagents::AllModels,
            },
            replace: self.args.remote.replaces_workspace(),
            runners: self.runners.runners.clone(),
            runner_servers: self.runners.servers.clone(),
            gateway: self.gateway.clone(),
            google: self.args.google.clone(),
            google_override,
            auth_mode: self.args.effective_auth_mode(),
            clients,
            headless: true,
            cyber_access_program: self.args.cyber_access_program.map(Into::into),
            context_window: self.args.context_window,
            max_output_tokens,
            spend_cap: host::spend_cap(self.args.spend_cap.as_deref(), model)
                .map_err(|error| RpcError::invalid_params(error.to_string()))?,
            compact_instructions: self.args.compact_instructions,
            codex_direct: self.args.codex_orchestration == Some(CodexOrchestrationArg::Direct),
            direct_tools: self
                .args
                .direct_tools
                .iter()
                .flat_map(|names| names.split(','))
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .collect(),
            codesign: !self.args.no_codesign,
            no_reasoning_replay: self.args.no_reasoning_replay,
            tool_output_token_limit,
            lean_tool_arguments: self.args.lean_tool_arguments,
            working_state: self.working_state,
            hedge: self.hedge,
        };
        let host = Host::build(config, model, thinking)
            .await
            .map_err(|error| RpcError::internal(error.to_string()))?;
        let mut runner_events = host.runtime.runner_events();
        if let Err(error) = host.runtime.initialize_runners().await {
            let mut failures = Vec::new();
            while let Ok(event) = runner_events.try_recv() {
                failures.extend(runner_failure(&event));
            }
            let message = match failures.is_empty() {
                true => error.to_string(),
                false => failures.join("; "),
            };
            let _ = host.runtime.shutdown().await;
            return Err(RpcError::internal(message));
        }
        nanocode_platform::spawn_task(async move {
            while let Some(event) = runner_events.recv().await {
                if let Some(failure) = runner_failure(&event) {
                    let _ = writeln!(std::io::stderr(), "nanocode acp: {failure}");
                }
            }
        });
        Ok(host)
    }

    fn new_session_config_options(
        &self,
        route: Route,
        model: &ModelSelection,
        thinking: Thinking,
        tier: ServiceTier,
    ) -> Vec<ConfigOption> {
        let mut options = Vec::with_capacity(4);
        options.push(harness_config_option(&model.family()));
        options.push(self.model_config_option(route, model, true));
        options.push(thinking_config_option(model, thinking));
        options.push(tier_config_option(model, tier));
        options
    }

    fn active_config_options(
        &self,
        route: Route,
        model: &ModelSelection,
        thinking: Thinking,
        tier: ServiceTier,
        mutable_model: bool,
    ) -> Vec<ConfigOption> {
        vec![
            self.model_config_option(route, model, mutable_model),
            thinking_config_option(model, thinking),
            tier_config_option(model, tier),
        ]
    }

    fn model_config_option(
        &self,
        route: Route,
        current: &ModelSelection,
        mutable: bool,
    ) -> ConfigOption {
        let current_value = route.label(current);
        let mut choices = Vec::new();
        let mut seen = BTreeSet::new();
        if mutable {
            for group in models::catalog(&self.clients) {
                for (offered, candidate, about) in group.models {
                    if offered != route
                        || candidate.family() != current.family()
                        || !self.gateway_allows(offered, &candidate)
                    {
                        continue;
                    }
                    let value = offered.label(&candidate);
                    if seen.insert(value.clone()) {
                        choices.push(SelectOption {
                            name: model_picker_label(&candidate),
                            description: about,
                            value,
                        });
                    }
                }
            }
        }
        if seen.insert(current_value.clone()) {
            choices.insert(
                0,
                SelectOption {
                    name: model_picker_label(current),
                    description: None,
                    value: current_value.clone(),
                },
            );
        }
        ConfigOption {
            id: "model".to_owned(),
            name: "Model".to_owned(),
            description: Some("Model used for this session".to_owned()),
            category: Some("model".to_owned()),
            kind: "select".to_owned(),
            current_value,
            options: choices,
        }
    }

    fn resolve_config_model(
        &self,
        selected: &str,
        current_family: &HarnessFamily,
    ) -> std::result::Result<(Route, ModelSelection), RpcError> {
        let trimmed = selected.trim();
        if trimmed.is_empty() {
            return Err(RpcError::invalid_params("model value must not be empty"));
        }
        if current_family.as_str() == nanocode::pi::FAMILY {
            return Ok((
                Route::Native,
                nanocode::pi::PiHarness::selection(trimmed.to_owned()),
            ));
        }
        if current_family.as_str() == nanocode::antigravity::FAMILY {
            return Ok((
                Route::Native,
                nanocode::antigravity::AntigravityHarness::selection(trimmed.to_owned()),
            ));
        }
        if current_family.as_str() == nanocode::grok::FAMILY {
            return Ok((
                Route::Native,
                nanocode::grok::GrokHarness::selection(trimmed.to_owned()),
            ));
        }
        if let Some(family) = nanocode::HarnessFamily::infer_for_model(trimmed)
            && family != nanocode::HarnessFamily::Codex
            && family != nanocode::HarnessFamily::Claude
        {
            return Ok((
                Route::Native,
                ModelSelection::new(family, trimmed.to_owned()),
            ));
        }
        self.clients
            .resolve(trimmed)
            .map_err(|error| RpcError::invalid_params(error.to_string()))
    }

    fn apply_initial_options(
        &self,
        entries: &[InitialConfigOption],
        route: &mut Route,
        model: &mut ModelSelection,
        thinking: &mut Thinking,
        tier: &mut ServiceTier,
        allow_harness_change: bool,
        allow_model_change: bool,
    ) {
        if allow_harness_change {
            for entry in entries {
                if entry.config_id != "harness" {
                    continue;
                }
                let ConfigOptionValue::Select(selected) = &entry.value else {
                    continue;
                };
                if let Some(harness) = HarnessArg::named(selected) {
                    let next_family = family(harness);
                    if let Ok(next_model) = self.default_model_for_harness(harness)
                        && self.gateway_allows(Route::Native, &next_model)
                    {
                        *route = Route::Native;
                        *model = next_model;
                        clamp_model_settings(model, thinking, tier);
                    } else if host::follows_harness(&self.clients, *route, model, &next_family) {
                        let next_model = host::on_harness(model, &next_family);
                        if self.gateway_allows(*route, &next_model) {
                            *model = next_model;
                            clamp_model_settings(model, thinking, tier);
                        }
                    }
                }
            }
        }
        if allow_harness_change || allow_model_change {
            for entry in entries {
                if entry.config_id != "model" {
                    continue;
                }
                let ConfigOptionValue::Select(selected) = &entry.value else {
                    continue;
                };
                if let Ok((next_route, next_model)) =
                    self.resolve_config_model(selected, &model.family())
                {
                    let same_family = next_model.family() == model.family();
                    let allowed = (allow_harness_change
                        || (allow_model_change && same_family && next_route == *route))
                        && self.gateway_allows(next_route, &next_model);
                    if allowed {
                        *route = next_route;
                        *model = next_model;
                        clamp_model_settings(model, thinking, tier);
                    }
                }
            }
        }
        for entry in entries {
            let ConfigOptionValue::Select(selected) = &entry.value else {
                continue;
            };
            match entry.config_id.as_str() {
                "thinking" => {
                    if let Ok(next_thinking) = host::parse_thinking(selected)
                        && model
                            .capabilities(ModelTransport::Native)
                            .supports_thinking(next_thinking)
                    {
                        *thinking = next_thinking;
                    }
                }
                "tier" => {
                    if let Ok(next_tier) = host::parse_tier(selected)
                        && model
                            .capabilities(ModelTransport::Native)
                            .supports_service_tier(next_tier)
                    {
                        *tier = next_tier;
                    }
                }
                _ => {}
            }
        }
    }

    fn gateway_allows(&self, route: Route, model: &ModelSelection) -> bool {
        self.clients.check_auth_model(route, model).is_ok()
            && self
                .gateway
                .as_ref()
                .is_none_or(|gateway| route != Route::Native || gateway.check(model).is_ok())
    }

    fn default_model_for_harness(&self, harness: HarnessArg) -> Result<ModelSelection> {
        match harness {
            HarnessArg::Pi => Ok(nanocode::pi::PiHarness::selection(
                nanocode::pi::DEFAULT_MODEL.to_owned(),
            )),
            HarnessArg::Antigravity => Ok(nanocode::antigravity::AntigravityHarness::selection(
                nanocode::antigravity::DEFAULT_MODEL.to_owned(),
            )),
            HarnessArg::Grok => Ok(nanocode::grok::GrokHarness::selection(
                nanocode::grok::DEFAULT_MODEL.to_owned(),
            )),
            HarnessArg::Codex | HarnessArg::Claude | HarnessArg::Freehand => self
                .clients
                .default_model(Some(&family(harness)))
                .map_err(Into::into),
        }
    }

    fn context_window_tokens(&self, model: &ModelSelection) -> u64 {
        self.args
            .context_window
            .unwrap_or_else(|| self.clients.context_window_for(model))
    }
}

impl AcpBackend for CliAcpBackend {
    type SessionState = CliSessionState;

    fn capabilities(&self) -> ServerCapabilities {
        ServerCapabilities {
            load_session: !self.args.ephemeral,
            list_sessions: !self.args.ephemeral,
            session_options: true,
            prompt: PromptCapabilities {
                image: true,
                audio: false,
                embedded_context: true,
            },
            mcp: McpCapabilities {
                http: true,
                sse: false,
            },
        }
    }

    fn agent_info(&self) -> AgentInfo {
        AgentInfo {
            name: "nanocode".to_owned(),
            title: "Nanocode".to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    fn session_options<'a>(
        &'a self,
        cwd: &'a Path,
        session_id: Option<&'a str>,
    ) -> HostFuture<'a, std::result::Result<Vec<ConfigOption>, RpcError>> {
        Box::pin(async move {
            let _ = resolve_directory(cwd).await?;
            let Some(session_id) = session_id else {
                return Ok(self.new_session_config_options(
                    self.default_route,
                    &self.default_model,
                    self.default_thinking,
                    self.default_tier,
                ));
            };
            if self.args.ephemeral {
                return Err(RpcError::method_not_found("session/options"));
            }
            let (store, _gates) =
                host::open_gate_store(&self.home, Some(&self.default_model), true)
                    .await
                    .map_err(|error| RpcError::internal(error.to_string()))?;
            let stored = match store.load(session_id).await {
                Ok(stored) => stored,
                Err(nanocode::durability::Error::SessionNotFound { .. }) => {
                    return Err(RpcError::session_not_found(session_id));
                }
                Err(error) => return Err(RpcError::internal(error.to_string())),
            };
            let record = &stored.summary.record;
            let route = Route::of(record.provider.as_deref())
                .map_err(|error| RpcError::internal(error.to_string()))?;
            let thinking = record.initial.map_or_else(
                || record.model.default_thinking(),
                |initial| initial.thinking,
            );
            let tier = record
                .initial
                .map_or(ServiceTier::Standard, |initial| initial.service_tier);
            Ok(self.active_config_options(route, &record.model, thinking, tier, false))
        })
    }

    fn new_session<'a>(
        &'a self,
        request: NewSessionRequest,
    ) -> HostFuture<'a, std::result::Result<ActiveSession<Self::SessionState>, RpcError>> {
        Box::pin(async move {
            let mut route = self.default_route;
            let mut model = self.default_model.clone();
            let mut thinking = self.default_thinking;
            let mut tier = self.default_tier;
            self.apply_initial_options(
                &request.config_options,
                &mut route,
                &mut model,
                &mut thinking,
                &mut tier,
                true,
                true,
            );
            let host = self
                .build_host(&request.cwd, &request.mcp_servers, route, &model, thinking)
                .await?;
            let (agent, events) = match host.start(&model, thinking, route).await {
                Ok(started) => started,
                Err(error) => {
                    let _ = host.runtime.shutdown().await;
                    return Err(RpcError::internal(error.to_string()));
                }
            };
            drop(events);
            if let Err(error) = app::apply_tier(&agent, &model, tier).await {
                let _ = agent.shutdown().await;
                let _ = host.runtime.shutdown().await;
                return Err(RpcError::internal(error.to_string()));
            }
            let session_id = agent.session_id().to_owned();
            let mutable_model = agent.capabilities().model != nanocode::Mutability::Fixed;
            let config_options =
                self.active_config_options(route, &model, thinking, tier, mutable_model);
            let context_window_tokens = self.context_window_tokens(&model);
            let shutdown = shutdown_host(host);
            Ok(ActiveSession {
                session_id,
                agent,
                context_window_tokens,
                config_options,
                state: CliSessionState {
                    shutdown,
                    route,
                    model,
                    thinking,
                    tier,
                },
            })
        })
    }

    fn prepare_load_session<'a>(
        &'a self,
        request: &'a LoadSessionRequest,
    ) -> HostFuture<'a, std::result::Result<(), RpcError>> {
        Box::pin(async move {
            if self.args.ephemeral {
                return Err(RpcError::method_not_found("session/load"));
            }
            let workspace = resolve_directory(&request.cwd).await?;
            let (store, _gates) =
                host::open_gate_store(&self.home, Some(&self.default_model), true)
                    .await
                    .map_err(|error| RpcError::internal(error.to_string()))?;
            let stored = match store.load(&request.session_id).await {
                Ok(stored) => stored,
                Err(nanocode::durability::Error::SessionNotFound { .. }) => {
                    return Err(RpcError::session_not_found(&request.session_id));
                }
                Err(error) => return Err(RpcError::internal(error.to_string())),
            };
            if let Some(recorded) = stored.summary.record.workspace.as_deref()
                && recorded != workspace.as_path()
            {
                return Err(RpcError::invalid_params(format!(
                    "session {} belongs to workspace {}, not {}",
                    request.session_id,
                    recorded.display(),
                    workspace.display()
                )));
            }
            let route = Route::of(stored.summary.record.provider.as_deref())
                .map_err(|error| RpcError::internal(error.to_string()))?;
            if !self
                .clients
                .serves_route(route, &stored.summary.record.model)
            {
                return Err(RpcError::internal(format!(
                    "session {} runs {}, which this build does not offer",
                    request.session_id,
                    route.label(&stored.summary.record.model)
                )));
            }
            Ok(())
        })
    }

    fn load_session<'a>(
        &'a self,
        request: LoadSessionRequest,
    ) -> HostFuture<'a, std::result::Result<LoadedSession<Self::SessionState>, RpcError>> {
        Box::pin(async move {
            if self.args.ephemeral {
                return Err(RpcError::method_not_found("session/load"));
            }
            let _ = resolve_directory(&request.cwd).await?;
            let (load_store, load_gates) =
                host::open_gate_store(&self.home, Some(&self.default_model), true)
                    .await
                    .map_err(|error| RpcError::internal(error.to_string()))?;
            let mut stored = match load_store.load(&request.session_id).await {
                Ok(stored) => stored,
                Err(nanocode::durability::Error::SessionNotFound { .. }) => {
                    return Err(RpcError::session_not_found(&request.session_id));
                }
                Err(error) => return Err(RpcError::internal(error.to_string())),
            };
            let mut model = stored.summary.record.model.clone();
            let mut route = Route::of(stored.summary.record.provider.as_deref())
                .map_err(|error| RpcError::internal(error.to_string()))?;
            if !self.clients.serves_route(route, &model) {
                return Err(RpcError::internal(format!(
                    "session {} runs {}, which this build does not offer",
                    request.session_id,
                    route.label(&model)
                )));
            }
            let checkpoint_thinking = stored
                .checkpoint_thinking()
                .map_err(|error| RpcError::internal(error.to_string()))?;
            let mut thinking = checkpoint_thinking
                .or_else(|| {
                    stored
                        .summary
                        .record
                        .initial
                        .map(|initial| initial.thinking)
                })
                .unwrap_or_else(|| model.default_thinking());
            let mut tier = stored
                .checkpoint_service_tier()
                .map_err(|error| RpcError::internal(error.to_string()))?
                .or_else(|| {
                    stored
                        .summary
                        .record
                        .initial
                        .map(|initial| initial.service_tier)
                })
                .unwrap_or(ServiceTier::Standard);
            let history = stored
                .take_transcript()
                .map_err(|error| RpcError::internal(error.to_string()))?;
            drop(stored);
            drop(load_store);
            drop(load_gates);
            let host = self
                .build_host(&request.cwd, &request.mcp_servers, route, &model, thinking)
                .await?;
            let opened = host
                .reopen_gates(&request.session_id, &model, thinking, route)
                .await;
            let (agent, events) = match opened {
                Ok(opened) => opened,
                Err(error) => {
                    let _ = host.runtime.shutdown().await;
                    return Err(RpcError::internal(error.to_string()));
                }
            };
            drop(events);
            let mutable_model = agent.capabilities().model != nanocode::Mutability::Fixed;
            let previous_model = model.clone();
            let previous_thinking = thinking;
            let previous_tier = tier;
            self.apply_initial_options(
                &request.config_options,
                &mut route,
                &mut model,
                &mut thinking,
                &mut tier,
                false,
                mutable_model,
            );
            if model != previous_model
                && let Err(error) = agent.set_harness_model(model.clone()).await
            {
                let _ = agent.shutdown().await;
                let _ = host.runtime.shutdown().await;
                return Err(RpcError::internal(error.to_string()));
            }
            if thinking != previous_thinking
                && let Err(error) = agent.set_thinking(thinking).await
            {
                let _ = agent.shutdown().await;
                let _ = host.runtime.shutdown().await;
                return Err(RpcError::internal(error.to_string()));
            }
            if (tier != previous_tier || tier != ServiceTier::Standard)
                && let Err(error) = app::apply_tier(&agent, &model, tier).await
            {
                let _ = agent.shutdown().await;
                let _ = host.runtime.shutdown().await;
                return Err(RpcError::internal(error.to_string()));
            }
            let session_id = agent.session_id().to_owned();
            let config_options =
                self.active_config_options(route, &model, thinking, tier, mutable_model);
            let context_window_tokens = self.context_window_tokens(&model);
            let shutdown = shutdown_host(host);
            Ok(LoadedSession {
                session: ActiveSession {
                    session_id,
                    agent,
                    context_window_tokens,
                    config_options,
                    state: CliSessionState {
                        shutdown,
                        route,
                        model,
                        thinking,
                        tier,
                    },
                },
                history,
            })
        })
    }

    fn list_sessions<'a>(
        &'a self,
        cwd: Option<&'a Path>,
        cursor: Option<&'a str>,
    ) -> HostFuture<'a, std::result::Result<SessionListPage, RpcError>> {
        Box::pin(async move {
            if self.args.ephemeral {
                return Err(RpcError::method_not_found("session/list"));
            }
            let store = host::open_gate_listing(&self.home, Some(&self.default_model))
                .await
                .map_err(|error| RpcError::internal(error.to_string()))?;
            let offset = match cursor {
                Some(token) => decode_cursor(token)?,
                None => 0,
            };
            let workspace_filter = match cwd {
                Some(path) => Some(canonicalize_or_keep(path).await),
                None => None,
            };
            let page_end = offset.saturating_add(SESSION_LIST_PAGE_SIZE);
            let fetch_limit = page_end.saturating_add(1);
            let all = store
                .list_page(workspace_filter.as_deref(), fetch_limit, |record| {
                    sessions::user_facing(record.lineage.origin)
                })
                .await
                .map_err(|error| RpcError::internal(error.to_string()))?;
            let total = all.len();
            let end = page_end.min(total);
            let slice = if offset < total {
                &all[offset..end]
            } else {
                &[]
            };
            let next_cursor = (total > page_end).then(|| encode_cursor(page_end));
            let listed = slice
                .iter()
                .map(|summary| {
                    let record = &summary.record;
                    let cwd = record
                        .workspace
                        .as_deref()
                        .unwrap_or(self.default_workspace.as_path())
                        .display()
                        .to_string();
                    let title = record
                        .title
                        .clone()
                        .or_else(|| summary.preview.clone())
                        .map(|text| text.lines().next().unwrap_or_default().to_owned())
                        .filter(|text| !text.trim().is_empty());
                    SessionInfo {
                        session_id: record.session_id.clone(),
                        cwd,
                        title,
                        updated_at: Some(format_unix_ms_iso8601(record.updated_at_ms)),
                    }
                })
                .collect();
            Ok(SessionListPage {
                sessions: listed,
                next_cursor,
            })
        })
    }

    fn set_config_option<'a>(
        &'a self,
        session: &'a mut ActiveSession<Self::SessionState>,
        config_id: &'a str,
        value: &'a ConfigOptionValue,
    ) -> HostFuture<'a, std::result::Result<Vec<ConfigOption>, RpcError>> {
        Box::pin(async move {
            let ConfigOptionValue::Select(selected) = value else {
                return Err(RpcError::invalid_params(format!(
                    "config option {config_id} requires a string value"
                )));
            };
            match config_id {
                "thinking" => {
                    let thinking = host::parse_thinking(selected)
                        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
                    session
                        .state
                        .model
                        .capabilities(ModelTransport::Native)
                        .check_thinking(thinking)
                        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
                    session
                        .agent
                        .set_thinking(thinking)
                        .await
                        .map_err(|error| RpcError::internal(error.to_string()))?;
                    session.state.thinking = thinking;
                }
                "tier" => {
                    let tier = host::parse_tier(selected)
                        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
                    session
                        .state
                        .model
                        .capabilities(ModelTransport::Native)
                        .check_service_tier(tier)
                        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
                    app::apply_tier(&session.agent, &session.state.model, tier)
                        .await
                        .map_err(|error| RpcError::internal(error.to_string()))?;
                    session.state.tier = tier;
                }
                "model" => {
                    let mutable_model =
                        session.agent.capabilities().model != nanocode::Mutability::Fixed;
                    let (route, model) =
                        self.resolve_config_model(selected, &session.state.model.family())?;
                    if route == session.state.route && model == session.state.model {
                        return Ok(self.active_config_options(
                            session.state.route,
                            &session.state.model,
                            session.state.thinking,
                            session.state.tier,
                            mutable_model,
                        ));
                    }
                    if !mutable_model {
                        return Err(RpcError::invalid_params(
                            "model is fixed for this session; start a new session to change models",
                        ));
                    }
                    if model.family() != session.state.model.family()
                        || route != session.state.route
                        || !self.gateway_allows(route, &model)
                    {
                        return Err(RpcError::invalid_params(
                            "switching to a different harness, route, or disallowed model is not supported mid-session",
                        ));
                    }
                    session
                        .agent
                        .set_harness_model(model.clone())
                        .await
                        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
                    let mut thinking = session.state.thinking;
                    let mut tier = session.state.tier;
                    clamp_model_settings(&model, &mut thinking, &mut tier);
                    if thinking != session.state.thinking {
                        session
                            .agent
                            .set_thinking(thinking)
                            .await
                            .map_err(|error| RpcError::internal(error.to_string()))?;
                    }
                    if tier != session.state.tier {
                        app::apply_tier(&session.agent, &model, tier)
                            .await
                            .map_err(|error| RpcError::internal(error.to_string()))?;
                    }
                    session.state.model = model;
                    session.state.thinking = thinking;
                    session.state.tier = tier;
                    session.context_window_tokens =
                        self.context_window_tokens(&session.state.model);
                }
                other => {
                    return Err(RpcError::invalid_params(format!(
                        "unknown config option: {other}"
                    )));
                }
            }
            let mutable_model = session.agent.capabilities().model != nanocode::Mutability::Fixed;
            Ok(self.active_config_options(
                session.state.route,
                &session.state.model,
                session.state.thinking,
                session.state.tier,
                mutable_model,
            ))
        })
    }

    fn close_session<'a>(
        &'a self,
        session: ActiveSession<Self::SessionState>,
    ) -> HostFuture<'a, std::result::Result<(), RpcError>> {
        Box::pin(async move {
            let _ = session.agent.flush().await;
            let _ = session.agent.shutdown().await;
            (session.state.shutdown)().await;
            Ok(())
        })
    }

    fn shutdown<'a>(&'a self) -> HostFuture<'a, std::result::Result<(), RpcError>> {
        Box::pin(async move { Ok(()) })
    }
}

fn resolve_selection(
    clients: &ModelClients,
    requested_model: Option<&str>,
    requested_harness: Option<HarnessArg>,
    home: &Path,
    from_saved: bool,
) -> Result<(Route, ModelSelection)> {
    let pi = requested_harness == Some(HarnessArg::Pi);
    let inferred = requested_harness
        .is_none()
        .then(|| {
            (!clients.has_session_endpoint())
                .then(|| requested_model.and_then(nanocode::HarnessFamily::infer_for_model))
                .flatten()
        })
        .flatten();
    let antigravity = match requested_harness {
        Some(harness) => harness == HarnessArg::Antigravity,
        None => {
            inferred.as_ref().map(nanocode::HarnessFamily::as_str)
                == Some(nanocode::antigravity::FAMILY)
        }
    };
    let grok = match requested_harness {
        Some(harness) => harness == HarnessArg::Grok,
        None => {
            inferred.as_ref().map(nanocode::HarnessFamily::as_str) == Some(nanocode::grok::FAMILY)
        }
    };
    let (route, model) = match (requested_model, requested_harness) {
        (model, _) if pi => (
            Route::Native,
            nanocode::pi::PiHarness::selection(
                model
                    .map(str::to_owned)
                    .unwrap_or_else(|| nanocode::pi::DEFAULT_MODEL.to_owned()),
            ),
        ),
        (model, _) if antigravity => (
            Route::Native,
            nanocode::antigravity::AntigravityHarness::selection(
                model
                    .map(str::to_owned)
                    .unwrap_or_else(|| nanocode::antigravity::DEFAULT_MODEL.to_owned()),
            ),
        ),
        (model, _) if grok => (
            Route::Native,
            nanocode::grok::GrokHarness::selection(
                model
                    .map(str::to_owned)
                    .unwrap_or_else(|| nanocode::grok::DEFAULT_MODEL.to_owned()),
            ),
        ),
        (Some(model), harness) => {
            let (route, model) = clients.resolve(model).map_err(|error| match from_saved {
                true => format!(
                    "the default model saved in {}: {error}; change it with nc default",
                    defaults::path(home).display()
                )
                .into(),
                false => error,
            })?;
            let model = match harness {
                Some(harness)
                    if host::follows_harness(clients, route, &model, &family(harness)) =>
                {
                    host::on_harness(&model, &family(harness))
                }
                _ => model,
            };
            if let Some(harness) = harness
                && family(harness) != model.family()
            {
                return Err(format!(
                    "model {} does not belong to the {} harness",
                    route.label(&model),
                    family(harness)
                )
                .into());
            }
            (route, model)
        }
        (None, harness) => {
            let requested = harness.map(family);
            (Route::Native, clients.default_model(requested.as_ref())?)
        }
    };
    clients.check_auth_model(route, &model)?;
    Ok((route, model))
}

async fn resolve_directory(cwd: &Path) -> std::result::Result<PathBuf, RpcError> {
    if !cwd.is_absolute() {
        return Err(RpcError::invalid_params(format!(
            "cwd must be an absolute path: {}",
            cwd.display()
        )));
    }
    let owned = cwd.to_path_buf();
    let display = owned.display().to_string();
    let (canonical, is_dir) = nanocode_platform::spawn_blocking(move || {
        let canonical = std::fs::canonicalize(&owned)?;
        let is_dir = canonical.is_dir();
        Ok::<_, std::io::Error>((canonical, is_dir))
    })
    .await
    .map_err(|error| RpcError::internal(format!("cwd {display}: {error}")))?
    .map_err(|error| RpcError::invalid_params(format!("cwd {display}: {error}")))?;
    if !is_dir {
        return Err(RpcError::invalid_params(format!(
            "cwd is not a directory: {}",
            canonical.display()
        )));
    }
    Ok(canonical)
}

async fn canonicalize_or_keep(cwd: &Path) -> PathBuf {
    let owned = cwd.to_path_buf();
    let fallback = owned.clone();
    nanocode_platform::spawn_blocking(move || std::fs::canonicalize(&owned).unwrap_or(owned))
        .await
        .unwrap_or(fallback)
}

fn apply_session_mcp(
    mut clients: ModelClients,
    cwd: &Path,
    servers: &[McpServerConfig],
) -> std::result::Result<ModelClients, RpcError> {
    use nanocode::tools::mcp::McpServer;

    for server in servers {
        match server {
            McpServerConfig::Stdio {
                name,
                command,
                args,
                env,
            } => {
                let mut built = McpServer::stdio(command.clone())
                    .args(args.clone())
                    .cwd(cwd.to_path_buf());
                for variable in env {
                    built = built.env(variable.name.clone(), variable.value.clone());
                }
                clients = clients.replace_mcp_server(name.clone(), built);
            }
            McpServerConfig::Http { name, url, headers } => {
                let mut built = McpServer::http(url.clone());
                for header in headers {
                    built = built.header(header.name.clone(), header.value.clone());
                }
                clients = clients.replace_mcp_server(name.clone(), built);
            }
            McpServerConfig::Sse { name, .. } => {
                return Err(RpcError::invalid_params(format!(
                    "SSE MCP transport is not supported for server {name}"
                )));
            }
        }
    }
    Ok(clients)
}

fn model_picker_label(model: &ModelSelection) -> String {
    let label = model.display_name();
    if label == "The selected model" && !model.model.is_empty() {
        model.model.clone()
    } else {
        label.to_owned()
    }
}

fn shutdown_host(host: Host) -> Box<dyn FnOnce() -> HostFuture<'static, ()> + Send> {
    Box::new(move || {
        Box::pin(async move {
            let _ = host.runtime.shutdown().await;
        })
    })
}

fn clamp_model_settings(model: &ModelSelection, thinking: &mut Thinking, tier: &mut ServiceTier) {
    let caps = model.capabilities(ModelTransport::Native);
    if !caps.supports_thinking(*thinking) {
        *thinking = model.default_thinking();
    }
    if !caps.supports_service_tier(*tier) {
        *tier = ServiceTier::Standard;
    }
}

fn harness_config_option(current: &HarnessFamily) -> ConfigOption {
    let current_value = if *current == HarnessFamily::Claude {
        "claude"
    } else if current.as_str() == nanocode::antigravity::FAMILY {
        "antigravity"
    } else if current.as_str() == nanocode::grok::FAMILY {
        "grok"
    } else if current.as_str() == nanocode::pi::FAMILY {
        "pi"
    } else if current.as_str() == nanocode::freehand::FAMILY {
        "freehand"
    } else {
        "codex"
    };
    ConfigOption {
        id: "harness".to_owned(),
        name: "Harness".to_owned(),
        description: Some("Agent harness used for new sessions".to_owned()),
        category: Some("_harness".to_owned()),
        kind: "select".to_owned(),
        current_value: current_value.to_owned(),
        options: vec![
            SelectOption {
                value: "codex".to_owned(),
                name: "Codex".to_owned(),
                description: None,
            },
            SelectOption {
                value: "claude".to_owned(),
                name: "Claude".to_owned(),
                description: None,
            },
            SelectOption {
                value: "antigravity".to_owned(),
                name: "Antigravity".to_owned(),
                description: None,
            },
            SelectOption {
                value: "grok".to_owned(),
                name: "Grok".to_owned(),
                description: None,
            },
            SelectOption {
                value: "pi".to_owned(),
                name: "Pi".to_owned(),
                description: None,
            },
            SelectOption {
                value: "freehand".to_owned(),
                name: "Freehand".to_owned(),
                description: None,
            },
        ],
    }
}

fn thinking_config_option(model: &ModelSelection, current: Thinking) -> ConfigOption {
    let caps = model.capabilities(ModelTransport::Native);
    let options = caps
        .thinking()
        .map(|level| SelectOption {
            value: level.as_str().to_owned(),
            name: level.as_str().to_owned(),
            description: None,
        })
        .collect();
    ConfigOption {
        id: "thinking".to_owned(),
        name: "Thinking".to_owned(),
        description: Some("Reasoning effort level".to_owned()),
        category: Some("thought_level".to_owned()),
        kind: "select".to_owned(),
        current_value: current.as_str().to_owned(),
        options,
    }
}

fn tier_config_option(model: &ModelSelection, current: ServiceTier) -> ConfigOption {
    let caps = model.capabilities(ModelTransport::Native);
    let mut options = Vec::new();
    for tier in [
        ServiceTier::Standard,
        ServiceTier::Fast,
        ServiceTier::Ultrafast,
    ] {
        if caps.supports_service_tier(tier) {
            options.push(SelectOption {
                value: tier.as_str().to_owned(),
                name: tier.as_str().to_owned(),
                description: None,
            });
        }
    }
    ConfigOption {
        id: "tier".to_owned(),
        name: "Speed".to_owned(),
        description: Some("Service speed tier".to_owned()),
        category: Some("speed".to_owned()),
        kind: "select".to_owned(),
        current_value: current.as_str().to_owned(),
        options,
    }
}

struct Signals {
    #[cfg(unix)]
    terminate: nanocode_executor::signal::unix::Signal,
    #[cfg(unix)]
    interrupt: nanocode_executor::signal::unix::Signal,
    #[cfg(unix)]
    hangup: nanocode_executor::signal::unix::Signal,
}

impl Signals {
    fn listen() -> std::io::Result<Self> {
        #[cfg(unix)]
        use nanocode_executor::signal::unix::{SignalKind, signal};

        Ok(Self {
            #[cfg(unix)]
            terminate: signal(SignalKind::terminate())?,
            #[cfg(unix)]
            interrupt: signal(SignalKind::interrupt())?,
            #[cfg(unix)]
            hangup: signal(SignalKind::hangup())?,
        })
    }

    async fn recv(&mut self) -> ExitCode {
        #[cfg(unix)]
        {
            use nanocode_sys::libc::{SIGHUP, SIGINT, SIGTERM};

            nanocode_sync::select! {
                _ = self.terminate.recv() => ExitCode::from(128 + SIGTERM as u8),
                _ = self.interrupt.recv() => ExitCode::from(128 + SIGINT as u8),
                _ = self.hangup.recv() => ExitCode::from(128 + SIGHUP as u8),
            }
        }
        #[cfg(not(unix))]
        std::future::pending().await
    }
}
