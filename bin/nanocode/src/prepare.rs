use super::*;

#[inline(never)]
pub(super) fn prepare<'a>(
    args: &'a SessionArgs,
    clients: ModelClients,
    notify: &'a mut (dyn FnMut(&str) -> Result<()> + Send),
    headless: bool,
    injected: Option<injected_auth::InjectedAuth>,
) -> nanocode_sync::future::BoxFuture<'a, Result<Prepared>> {
    Box::pin(async move {
        let workspace = match &args.workspace {
            Some(path) => std::fs::canonicalize(path)
                .map_err(|error| format!("workspace {}: {error}", path.display()))?,
            None => std::env::current_dir()?,
        };
        let home = host::home_dir(args.home.as_deref())?;
        let auth_mode = match (args.auth_mode.unwrap_or_default(), &args.account) {
            (AuthModeArg::Auto, Some(_)) => AuthModeArg::Plan,
            (mode, _) => mode,
        };
        let system_prompt = match (&args.system_prompt, &args.system_prompt_file) {
            (Some(text), _) => Some(text.clone()),
            (None, Some(path)) => Some(
                std::fs::read_to_string(path)
                    .map_err(|error| format!("--system-prompt-file {}: {error}", path.display()))?,
            ),
            (None, None) if nanocode_home::session_settings().exact_instructions => {
                Some(String::new())
            }
            (None, None) => None,
        };
        let clients = clients.tool_environment(tool_environment(args)?);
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
        let saved = if nanocode_home::session_settings().load_user_settings == Some(false) {
            defaults::Defaults::default()
        } else {
            defaults::load(&home).await?
        };
        let saved_harness = saved.harness()?;
        let saved_model = saved.model.clone().filter(|_| {
            args.model.is_none()
                && args
                    .harness
                    .is_none_or(|harness| Some(harness) == saved_harness)
        });
        let requested_model = args.model.clone().or_else(|| saved_model.clone());
        let requested_harness = args
            .harness
            .or_else(|| saved_harness.filter(|_| args.model.is_none()));
        let pi = requested_harness == Some(crate::HarnessArg::Pi);
        let antigravity = match requested_harness {
            Some(harness) => harness == crate::HarnessArg::Antigravity,
            None => requested_model
                .as_deref()
                .is_some_and(|model| model.starts_with("gemini-")),
        };
        if !antigravity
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
                    Some(harness) if host::follows_harness(route, &model, &family(harness)) => {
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
                let model = match clients.codex_models().transpose()?.and_then(<[_]>::first) {
                    Some(model)
                        if requested
                            .as_ref()
                            .is_none_or(|family| *family == nanocode::HarnessFamily::Codex) =>
                    {
                        nanocode::ModelSelection::Codex(*model)
                    }
                    _ => requested
                        .unwrap_or(nanocode::HarnessFamily::Claude)
                        .default_model(),
                };
                (host::Route::Native, model)
            }
        };
        if let Some(gateway) = &gateway
            && route == host::Route::Native
        {
            gateway.check(&model)?;
        }
        let has_custom_base_url = args
            .pi_base_url
            .as_deref()
            .is_some_and(|url| !url.trim().is_empty());
        if !pi && has_custom_base_url && auth_mode == AuthModeArg::ApiKey {
            return Err(
                "--auth-mode api-key forbids custom base_url; use first-party endpoints only"
                    .into(),
            );
        }
        if has_custom_base_url && auth_mode == AuthModeArg::Plan {
            return Err(
                "--auth-mode plan forbids custom base_url; use $NANOCODE_HOME subscription credentials only"
                    .into(),
            );
        }
        let direct_native = route == host::Route::Native && gateway.is_none();
        let (clients, google_override) = if let Some(injected) = injected {
            if auth_mode != AuthModeArg::Plan {
                return Err("injected_auth requires auth_mode plan".into());
            }
            auth_mode::validate_plan_route(&model, direct_native)?;
            (injected.apply(clients, args.account.as_deref())?, None)
        } else {
            let resolved_auth = auth_mode::validate_and_resolve(
                auth_mode,
                &model,
                direct_native,
                args.account.as_deref(),
                &args.google,
                &home,
                &std::env::vars().collect::<Vec<_>>(),
            )?;
            auth_mode::apply(resolved_auth, &home, clients)?
        };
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
        let (store, gates) = if args.ephemeral {
            (None, None)
        } else {
            let (store, gates) = host::open_gate_store(&home, &model, headless).await?;
            (Some(store), Some(gates))
        };
        nanocode::codex_tools::apply_patch::set_lenient_matching(args.lenient_patches);
        if let Some(min_wait_ms) = args.min_wait_ms {
            nanocode_process::set_min_wait_ms(min_wait_ms);
        }
        if let Some(time_limit) = args.time_limit {
            nanocode_process::set_time_limit(std::time::Duration::from_secs(time_limit));
        }
        let mut runner_configs = host::runner_configs(&args.remote)?;
        let once = if args.remote.connect_once {
            Some(
                runner_configs
                    .runners
                    .pop()
                    .ok_or("missing RPC runner")?
                    .require_advertised_name(),
            )
        } else {
            None
        };
        let tab_notice = runner_configs.tab.as_deref().map(host::tab_notice);
        if let Some(message) = &tab_notice {
            notify(message)?;
        }
        let config = HostConfig {
            workspace,
            store,
            gates,
            subagents: match (args.no_subagents, args.subagents) {
                (true, _) => host::Subagents::Off,
                (false, false) => host::Subagents::NativeModels,
                (false, true) => host::Subagents::AllModels,
            },
            replace: args.remote.replaces_workspace(),
            cua: host::CuaMode::Cli,
            runners: runner_configs.runners,
            runner_servers: runner_configs.servers,
            gateway,
            google: args.google.clone(),
            google_override,
            auth_mode,
            system_prompt,
            clients,
            headless,
            cyber_access_program: args.cyber_access_program.map(Into::into),
            cache_ttl: args.cache_ttl.map(Into::into),
            pi_endpoint: if args.pi_provider.is_some() || args.pi_base_url.is_some() {
                Some(host::PiEndpointConfig {
                    provider: args.pi_provider.clone(),
                    base_url: args.pi_base_url.clone(),
                })
            } else {
                None
            },
            context_window: args.context_window,
            max_output_tokens: args
                .max_output_tokens
                .map(u32::try_from)
                .transpose()
                .map_err(|error| format!("--max-output-tokens: {error}"))?,
            compact_instructions: args.compact_instructions,
            codex_direct: args.codex_orchestration == Some(cli::CodexOrchestrationArg::Direct),
            direct_tools: args
                .direct_tools
                .iter()
                .flat_map(|names| names.split(','))
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .collect(),
            codesign: !args.no_codesign,
            skip_finish_check: args.skip_finish_check,
            no_reasoning_replay: args.no_reasoning_replay,
            tool_output_token_limit: args
                .tool_output_token_limit
                .map(usize::try_from)
                .transpose()
                .map_err(|error| format!("--tool-output-token-limit: {error}"))?,
            lean_tool_arguments: args.lean_tool_arguments,
            working_state: working_state_policy(args)?,
            hedge: hedge_policy(args)?,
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
        if let Some(runner) = once {
            let connect = host.runtime.connect_runner(runner);
            if let Some(ms) = args.remote.runner_connect_timeout_ms {
                nanocode_platform::timeout(std::time::Duration::from_millis(ms), connect)
                    .await
                    .map_err(|error| {
                        format!("runner connection timed out after {ms} ms: {error}")
                    })??;
            } else {
                connect.await?;
            }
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

pub(super) fn tool_environment(args: &SessionArgs) -> Result<Vec<(String, String)>> {
    let mut passed = Vec::new();
    for name in &args.pass_env {
        if name.eq_ignore_ascii_case(RUNNER_TOKEN) {
            return Err("cannot pass runner credentials to tools".into());
        }
        if let Ok(value) = std::env::var(name) {
            passed.push((name.clone(), value));
        }
    }
    register_pass_env(args.pass_env.iter());
    nanocode_process::set_command_environment(
        passed
            .iter()
            .map(|(name, value)| (name.into(), value.into()))
            .collect(),
    );
    match &args.pre_tool_hook {
        Some(hook) => nanocode_process::set_pre_tool_hook(Some(hook.clone())),
        None => nanocode_process::set_allow_all_commands(),
    }
    Ok(passed)
}

pub(super) fn session_settings(settings: nanocode_home::SessionSettings) -> Result<()> {
    if let Some(lease) = &settings.python_lease
        && !Path::new(lease).is_absolute()
    {
        return Err("python_lease must be an absolute path".into());
    }
    nanocode_home::set_session_settings(settings);
    Ok(())
}
