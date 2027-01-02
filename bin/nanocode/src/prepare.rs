use super::*;

#[inline(never)]
pub(super) fn prepare<'a>(
    args: &'a SessionArgs,
    clients: ModelClients,
    notify: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
    headless: bool,
    session_context: std::sync::Arc<nanocode_home::SessionContext>,
) -> nanocode_sync::future::BoxFuture<'a, Result<Prepared>> {
    Box::pin(async move {
        let workspace = match &args.workspace {
            Some(path) => std::fs::canonicalize(path)
                .map_err(|error| format!("workspace {}: {error}", path.display()))?,
            None => std::env::current_dir()?,
        };
        let home = session_context.nanocode_home.clone();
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
        let saved = if session_context.settings.load_user_settings == Some(false) {
            defaults::Defaults::default()
        } else {
            defaults::load(&home).await?
        };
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
        let pi = requested_harness == Some(crate::HarnessArg::Pi);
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
            Some(harness) => harness == crate::HarnessArg::Antigravity,
            None => {
                inferred.as_ref().map(nanocode::HarnessFamily::as_str)
                    == Some(nanocode::antigravity::FAMILY)
            }
        };
        let grok = match requested_harness {
            Some(harness) => harness == crate::HarnessArg::Grok,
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
        let (route, model) = match (&requested_model, requested_harness) {
            (model, _) if pi => (
                host::Route::Native,
                nanocode::pi::PiHarness::selection(
                    model
                        .clone()
                        .unwrap_or_else(|| nanocode::pi::DEFAULT_MODEL.to_owned()),
                ),
            ),
            (model, _) if antigravity => (
                host::Route::Native,
                nanocode::antigravity::AntigravityHarness::selection(
                    model
                        .clone()
                        .unwrap_or_else(|| nanocode::antigravity::DEFAULT_MODEL.to_owned()),
                ),
            ),
            (model, _) if grok => (
                host::Route::Native,
                nanocode::grok::GrokHarness::selection(
                    model
                        .clone()
                        .unwrap_or_else(|| nanocode::grok::DEFAULT_MODEL.to_owned()),
                ),
            ),
            (Some(model), harness) => {
                let (route, model) =
                    clients.resolve(model).map_err(|error| match &saved_model {
                        Some(_) => format!(
                            "the default model saved in {}: {error}; change it with nc default",
                            defaults::path(&home).display()
                        )
                        .into(),
                        None => error,
                    })?;
                let model = match harness {
                    Some(harness)
                        if host::follows_harness(&clients, route, &model, &family(harness)) =>
                    {
                        host::on_harness(&model, &family(harness))
                    }
                    _ => model,
                };
                if let Some(harness) = harness
                    && family(harness) != model.family()
                {
                    return Err(host::harness_mismatch(route, &model, &family(harness)).into());
                }
                (route, model)
            }
            (None, harness) => {
                let requested = harness.map(family);
                (
                    host::Route::Native,
                    clients.default_model(requested.as_ref())?,
                )
            }
        };
        clients.check_auth_model(route, &model)?;
        if let Some(gateway) = &gateway
            && route == host::Route::Native
        {
            gateway.check(&model)?;
        }
        let auth_home = args.auth_home.as_deref().unwrap_or(&home);
        let resolved_auth = resolve_auth(args, auth_home, &model, route, gateway.as_ref())?;
        let mut clients = clients;
        let (embed, google_override) = auth_mode::apply(resolved_auth, auth_home, clients.embed)?;
        clients.embed = embed;
        let defaulted = requested_model.is_none()
            && requested_harness.is_none()
            && clients.codex_models().is_none();
        let capabilities = model.capabilities(nanocode::ModelTransport::Native);
        let saved_thinking = saved
            .thinking()?
            .filter(|thinking| capabilities.supports_thinking(*thinking));
        let saved_tier = saved
            .tier()?
            .filter(|tier| capabilities.supports_service_tier(*tier));
        let thinking = match (&args.thinking, saved_thinking) {
            (Some(value), _) => host::parse_thinking(value)?,
            (None, Some(thinking)) => thinking,
            (None, None) if defaulted && capabilities.supports_thinking(Thinking::Xhigh) => {
                Thinking::Xhigh
            }
            (None, None) => model.default_thinking(),
        };
        model
            .capabilities(nanocode::ModelTransport::Native)
            .check_thinking(thinking)?;
        let tier = match &args.tier {
            Some(value) => host::parse_tier(value)?,
            None => saved_tier.unwrap_or(ServiceTier::Standard),
        };
        model
            .capabilities(nanocode::ModelTransport::Native)
            .check_service_tier(tier)?;
        let clients = if route == host::Route::Offline {
            let server = crate::offline::ensure_ready(&model, notify).await?;
            clients.offline(server)
        } else {
            clients
        };
        let (store, gates) = if args.ephemeral {
            (None, None)
        } else {
            let (store, gates) = host::open_gate_store(&home, Some(&model), headless).await?;
            (Some(store), Some(gates))
        };
        nanocode::codex_tools::apply_patch::set_lenient_matching(args.lenient_patches);
        if let Some(min_wait_ms) = args.min_wait_ms {
            nanocode_process::set_min_wait_ms(min_wait_ms);
        }
        if let Some(time_limit) = args.time_limit {
            nanocode_process::set_time_limit(std::time::Duration::from_secs(time_limit));
        }
        let runner_configs = host::runner_configs(&args.remote)?;
        let tab_notice = runner_configs.tab.as_deref().map(host::tab_notice);
        if let Some(message) = &tab_notice {
            notify(message)?;
        }
        let config = HostConfig {
            workspace,
            session_context,
            store,
            gates,
            subagents: match (
                args.no_subagents,
                args.subagents || route == host::Route::Offline,
            ) {
                (true, _) => host::Subagents::Off,
                (false, false) => host::Subagents::NativeModels,
                (false, true) => host::Subagents::AllModels,
            },
            replace: args.remote.replaces_workspace(),
            runners: runner_configs.runners,
            runner_servers: runner_configs.servers,
            gateway,
            google: args.google.clone(),
            google_override,
            auth_mode: args.effective_auth_mode(),
            clients,
            headless,
            cyber_access_program: args.cyber_access_program.map(Into::into),
            context_window: args.context_window,
            max_output_tokens: args
                .max_output_tokens
                .map(u32::try_from)
                .transpose()
                .map_err(|error| format!("--max-output-tokens: {error}"))?,
            spend_cap: host::spend_cap(args.spend_cap.as_deref(), &model)?,
            compact_instructions: args.compact_instructions,
            codex_direct: match args.codex_orchestration {
                Some(cli::CodexOrchestrationArg::Direct) => true,
                Some(cli::CodexOrchestrationArg::CodeMode) => false,
                None => route == host::Route::Offline,
            },
            direct_tools: args
                .direct_tools
                .iter()
                .flat_map(|names| names.split(','))
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .collect(),
            codesign: !args.no_codesign,
            no_reasoning_replay: args.no_reasoning_replay,
            tool_output_token_limit: args
                .tool_output_token_limit
                .map(usize::try_from)
                .transpose()
                .map_err(|error| format!("--tool-output-token-limit: {error}"))?,
            lean_tool_arguments: args.lean_tool_arguments,
            working_state: working_state_policy(args)?,
            hedge: {
                let mut policy = hedge_policy(args)?;
                if route == host::Route::Offline && args.hedge_cap_percent.is_none() {
                    policy.cap_percent = 0;
                }
                policy
            },
        };
        let host = nanocode_trace::Instrument::instrument(
            Host::build(config, &model, thinking),
            nanocode_trace::info_span!(target: "nanocode", "nc.host.build"),
        )
        .await?;
        let mut runner_events = host.runtime.runner_events();
        let initialized = nanocode_trace::Instrument::instrument(
            host.runtime.initialize_runners(),
            nanocode_trace::info_span!(target: "nanocode", "nc.runners.initialize"),
        )
        .await;
        if let Err(error) = initialized {
            let mut failures = Vec::new();
            while let Ok(event) = runner_events.try_recv() {
                failures.extend(runner_failure(&event));
            }
            return Err(match failures.is_empty() {
                true => error.into(),
                false => failures.join("; ").into(),
            });
        }
        if headless {
            for server in host.runtime.runner_servers() {
                notify(&host::listener_notice(&server))?;
            }
        }
        Ok(Prepared {
            host,
            model,
            route,
            thinking,
            tier,
            home,
            runner_events,
            tab_notice,
        })
    })
}

pub(super) fn resolve_auth(
    args: &SessionArgs,
    home: &Path,
    model: &ModelSelection,
    route: host::Route,
    gateway: Option<&host::Gateway>,
) -> Result<auth_mode::ResolvedAuth> {
    auth_mode::validate_and_resolve(
        args.effective_auth_mode(),
        model,
        route == host::Route::Native && gateway.is_none(),
        args.account.as_deref(),
        args.google.auth.and_then(cli::GoogleAuthArg::method),
        home,
        &std::env::vars().collect::<Vec<_>>(),
    )
    .map_err(login::name_command)
}

pub(super) fn build_session_context(
    home: PathBuf,
    args: &SessionArgs,
    settings: nanocode_home::SessionSettings,
    runner_token: Option<&str>,
) -> Result<std::sync::Arc<nanocode_home::SessionContext>> {
    let shell = nanocode_home::shell::chosen().ok_or("psh is not the chosen shell")?;
    let mut context = nanocode_home::SessionContext::from_process_env(
        home,
        settings,
        nanocode_home::SessionShell::Bundled(shell),
        Some(std::sync::Arc::new(|_, _| Ok(()))),
    );
    if args.home.is_some() {
        context.environment.push((
            nanocode_home::NANOCODE_HOME_ENV.into(),
            context.nanocode_home.clone().into_os_string(),
        ));
    }
    context.pyrepl =
        nanocode::code_mode::pyrepl::discover_pyrepl_bin(&context.environment).map(|executable| {
            nanocode_home::Python {
                worker: nanocode_home::PythonWorker {
                    executable,
                    arguments: Vec::new(),
                    lease: nanocode_home::PythonLease::Session,
                },
                host: std::sync::Arc::new(nanocode_process::NativePythonHost),
            }
        });
    if let Some(token) = runner_token {
        context.register_output_secret(token);
    }
    Ok(std::sync::Arc::new(context))
}

#[cfg(test)]
pub(crate) fn choose_test_shell() {
    let shell = nanocode_home::shell::Shell::psh("/bin/sh".into(), Vec::new());
    if nanocode_home::shell::choose(shell.clone()).is_err() {
        assert_eq!(nanocode_home::shell::chosen(), Some(shell));
    }
}
