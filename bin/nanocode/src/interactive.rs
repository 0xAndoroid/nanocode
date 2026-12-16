use nanocode_tui::ui::widgets::{Paragraph, Widget, Wrap};

use super::*;

#[inline(never)]
pub(super) fn interactive(
    mut args: SessionArgs,
    clients: ModelClients,
) -> nanocode_sync::future::LocalBoxFuture<'static, Result<()>> {
    Box::pin(async move {
        let name = crate::naming::chosen_title(&args)?;
        let reload = match &args.reload_state {
            Some(path) => Some(app::reload::read(path).await?),
            None => None,
        };
        if let Some(state) = &reload {
            args.resume = if state.moved {
                Some(String::new())
            } else {
                state.session.clone()
            };
            args.prompt = None;
            args.continue_last = false;
            args.model = Some(host::Route::of(state.provider.as_deref())?.label(&state.model));
            args.harness = None;
            args.thinking = Some(state.thinking.to_string());
            args.tier = Some(state.tier.as_str().to_owned());
        }
        if !std::io::stdout().is_terminal() || !std::io::stdin().is_terminal() {
            return Err(
                "the interactive interface needs a terminal; use `nanocode exec <prompt>` for scripts"
                    .into(),
            );
        }
        let mut terminal = nanocode_tui::terminal::TerminalSession::enter(
            nanocode_tui::terminal::TerminalOptions {
                mouse_capture: !args.no_mouse,
                keyboard_enhancement: true,
                alternate_screen: !args.no_alt_screen,
                notifications: match args.notify {
                    None | Some(cli::NotifyArg::Auto) => {
                        nanocode_tui::terminal::Notifications::Auto
                    }
                    Some(cli::NotifyArg::Osc9) => nanocode_tui::terminal::Notifications::Osc9,
                    Some(cli::NotifyArg::Osc777) => nanocode_tui::terminal::Notifications::Osc777,
                    Some(cli::NotifyArg::Bell) => nanocode_tui::terminal::Notifications::Bell,
                    Some(cli::NotifyArg::Off) => nanocode_tui::terminal::Notifications::Off,
                },
            },
        )?;
        let prepared = prepare(
            &args,
            clients,
            &mut |message| {
                terminal.draw(|frame| {
                    Paragraph::new(message)
                        .wrap(Wrap::default())
                        .render(frame.area(), frame.buffer_mut());
                })?;
                Ok(())
            },
            false,
        )
        .await?;
        let (resume, pick_session) = match args.resume.as_deref() {
            Some("") => Ok((None, true)),
            Some(wanted) => resumed_session(&prepared.host, wanted)
                .await
                .map(|id| (Some(id), false)),
            None if args.continue_last => latest_session(&prepared.host)
                .await
                .map(|id| (Some(id), false)),
            None => Ok((None, false)),
        }?;
        if (resume.is_some() || pick_session) && prepared.host.config.store.is_none() {
            drop(terminal);
            return Err("--resume and --continue require durability; remove --ephemeral".into());
        }
        if reload.is_none()
            && let (Some(block), Some(session_id)) = (crate::rex::current_block(), &resume)
            && let Some(window) = crate::rex::focus_live_session(&block, session_id).await?
        {
            drop(terminal);
            writeln!(std::io::stdout().lock(), "focused Rex tab {window:?}")?;
            return Ok(());
        }
        let last_session = match resume.is_none() && !pick_session && reload.is_none() {
            true => crate::slash::last_session(&prepared.host).await,
            false => crate::slash::LastSession::NotChecked,
        };
        app::run(
            app::Launch {
                host: prepared.host,
                model: prepared.model,
                route: prepared.route,
                thinking: prepared.thinking,
                tier: prepared.tier,
                resume,
                pick_session,
                name,
                prompt: args.prompt,
                history_path: Some(prepared.home.join("history.jsonl")),
                home: prepared.home.clone(),
                thinking_override: args
                    .thinking
                    .as_deref()
                    .map(host::parse_thinking)
                    .transpose()?,
                tier_override: args.tier.as_deref().map(host::parse_tier).transpose()?,
                reload,
                reload_path: args.reload_state,
                runner_events: prepared.runner_events,
                tab_notice: prepared.tab_notice,
                last_session,
                style: crate::slash::style(&prepared.home).await?,
            },
            terminal,
        )
        .await
    })
}

#[inline(never)]
pub(super) fn list_sessions(
    args: SessionsArgs,
) -> nanocode_sync::future::BoxFuture<'static, Result<()>> {
    Box::pin(async move {
        let home = host::home_dir(args.home.as_deref())?;
        let listing = host::open_gate_listing(&home, None).await?;
        let model = match &args.session {
            Some(id) => listing
                .summary(id)
                .await?
                .map(|summary| summary.record.model),
            None => None,
        };
        let store = match model {
            Some(model) => {
                drop(listing);
                host::open_gate_listing(&home, Some(&model)).await?
            }
            None => listing,
        };
        if let Some(id) = &args.session {
            let transcript = store.load(id).await?.into_transcript()?;
            let printed = print_transcript(&transcript);
            store.flush().await?;
            return Ok(unless_closed(printed)?);
        }
        let workspace = std::env::current_dir()?;
        let limit = args.limit.map_or(Ok(sessions::PAGE), usize::try_from)?;
        let mut page = if args.all {
            store
                .list_page(None, limit.saturating_add(1), |record| {
                    sessions::user_facing(record.lineage.origin)
                })
                .await?
        } else {
            store
                .newest_page(workspace.as_path(), limit.saturating_add(1), |record| {
                    sessions::user_facing(record.lineage.origin)
                })
                .await?
        };
        let more = page.len() > limit;
        page.truncate(limit);
        let elsewhere = page.is_empty()
            && !args.all
            && !store
                .list_page(None, 1, |record| {
                    sessions::user_facing(record.lineage.origin)
                })
                .await?
                .is_empty();
        let live = match crate::rex::live_sessions().await {
            Ok(live) => live,
            Err(error) => {
                let _ = writeln!(std::io::stderr().lock(), "nanocode: {error}");
                crate::rex::LiveSessions::default()
            }
        };
        let printed = print_sessions(&page, &live);
        if more && printed.is_ok() {
            eprintln!("nanocode: more sessions than the {limit} shown; --limit <n> lists more");
        }
        if elsewhere {
            eprintln!(
                "nanocode: no saved sessions in {}; nanocode sessions --all lists every workspace's",
                workspace.display()
            );
        }
        store.flush().await?;
        Ok(unless_closed(printed)?)
    })
}

pub(super) fn configure_hand(args: &HandArgs, session: &SessionArgs) -> Result<()> {
    let token = args
        .token
        .as_deref()
        .or(runner_token())
        .filter(|token| !token.trim().is_empty())
        .ok_or("hand requires --token or NANOCODE_RUNNER_TOKEN")?;
    nanocode_process::register_output_secret(token);
    if args.session_settings_stdin {
        if session.remote.runner_token.is_some() || args.listen.is_none() {
            return Err(
                "--session-settings-stdin requires --listen and NANOCODE_RUNNER_TOKEN".into(),
            );
        }
        let value: serde_json::Value = serde_json::from_reader(std::io::stdin().lock())?;
        if !value.is_object() {
            return Err("expected a session settings object".into());
        }
        prepare::session_settings(serde_json::from_value(value)?)?;
    }
    prepare::tool_environment(session)?;
    if args.session_settings_stdin {
        nanocode_process::restrict_child_environment();
    }
    Ok(())
}

fn report_hand(endpoint: &str, name: &str, directory: &Path) -> Result<()> {
    let project_instructions = (nanocode_home::session_settings().load_project_instructions
        != Some(false))
    .then(|| {
        nanocode_home::ProjectHome::discover(directory)
            .read_instructions()
            .combined()
    })
    .flatten();
    let record = serde_json::json!({
        "endpoint": endpoint,
        "name": name,
        "cwd": directory.to_str().ok_or("hand directory must be UTF-8")?,
        "project_instructions": project_instructions,
    });
    let mut out = std::io::stdout().lock();
    writeln!(out, "{record}")?;
    out.flush()?;
    Ok(())
}

fn hand_tools(directory: &Path, configured: bool) -> Result<nanocode::Tools> {
    use nanocode::tool_contract::ToolCollection as _;
    let tools = nanocode::hand::tools(directory)?;
    if !configured {
        return Ok(tools);
    }
    let home = nanocode_home::AgentHome::from_env()?;
    let agy = nanocode::antigravity::host_tools(
        directory.to_owned(),
        home.nanocode_home().join("antigravity"),
        std::sync::Arc::new(nanocode::antigravity::LocalFiles),
        std::sync::Arc::new(nanocode_process::ShellSessions::with_environment(
            Default::default(),
        )),
    )?;
    let mut tools = tools.add_shared_tools(agy.registered_tools().cloned())?;
    for policy in agy.code_mode_policies() {
        tools = tools.with_code_mode_policy(policy);
    }
    let settings = nanocode_home::session_settings();
    if [&settings.web_search_command, &settings.web_fetch_command]
        .into_iter()
        .flatten()
        .any(|argv| !argv.is_empty())
    {
        tools = tools
            .into_builder()
            .tool(nanocode::codex_tools::web_search::command_tool(
                directory.to_owned(),
            ))
            .build()?;
    }
    Ok(tools)
}

#[inline(never)]
pub(super) fn hand(args: HandArgs) -> nanocode_sync::future::BoxFuture<'static, Result<()>> {
    Box::pin(async move {
        use nanocode::hand::{Hand, HandEvent};
        let directory = nanocode_executor::fs::canonicalize(
            args.directory.as_deref().unwrap_or(Path::new(".")),
        )
        .await?;
        let mut tools = hand_tools(&directory, args.session_settings_stdin)?.into_builder();
        if args.cua {
            let computer = nanocode_computer_repl::ComputerTools::connect(
                nanocode_computer_repl::ComputerConfig::detect()?,
            )
            .await?;
            tools = tools.tool(computer.js()).tool(computer.reset());
        }
        if let Some(after) = args.cell_yield_ms {
            tools = tools.cell_yield(std::time::Duration::from_millis(after));
        }
        let tools = tools.build()?;
        let name = match args.name {
            Some(name) => name,
            None => Hand::machine_name()?,
        };
        let token = args
            .token
            .or_else(|| runner_token().map(str::to_owned))
            .ok_or("missing runner credential")?;
        let hand = match (args.url, args.listen) {
            (Some(url), _) => Hand::connect(url, token, tools),
            (None, Some(address)) => Hand::listen(address, token, tools),
            (None, None) => return Err("pass the brain URL or --listen <ADDR>".into()),
        }
        .name(&name)
        .directory(directory.clone());
        let hand = match &args.pricing {
            Some(path) => hand.pricing(nanocode::hand::HandPricing::rules(
                &std::fs::read_to_string(path)?,
            )?),
            None => hand,
        };
        let hand = if args.tools_only {
            hand.tools_only()
        } else {
            hand
        };
        eprintln!("nanocode hand {name} in {}", directory.display());
        if let Some(after) = args.cell_yield_ms {
            eprintln!(
                "hand: a cell whose call names no yield_time_ms yields after {after} ms; a brain that names none and gives up on an operation sooner takes the cell for lost: set the brain's cell yield instead"
            );
        }
        let (ready, listening) = nanocode_sync::oneshot::channel();
        let mut ready = Some(ready);
        let run = hand.run(move |event| match event {
            HandEvent::Connecting { endpoint } => eprintln!("hand: connecting {endpoint}"),
            HandEvent::Connected { endpoint, .. } => eprintln!("hand: connected to {endpoint}"),
            HandEvent::Listening { endpoint } => {
                eprintln!("hand: listening {endpoint}");
                if let Some(ready) = ready.take() {
                    let _ = ready.send(endpoint);
                }
            }
            HandEvent::BrainConnected { peer } => eprintln!("hand: brain connected from {peer}"),
            HandEvent::Disconnected { reason } => eprintln!("hand: disconnected ({reason})"),
            HandEvent::Retrying { delay } => eprintln!("hand: retrying in {}ms", delay.as_millis()),
            HandEvent::Revoked => eprintln!("hand: the brain disconnected this hand; stopping"),
            HandEvent::Replaced => {
                eprintln!("hand: another hand attached under this name; stopping")
            }
            other => eprintln!("hand: {other:?}"),
        });
        let mut run = std::pin::pin!(run);
        if args.session_settings_stdin {
            let endpoint = nanocode_sync::select! {
                result = &mut run => return Ok(result?),
                endpoint = listening => endpoint?,
            };
            nanocode_platform::spawn_blocking(move || report_hand(&endpoint, &name, &directory))
                .await??;
        }
        nanocode_sync::select! {
            result = &mut run => {
                let left = leave_reader();
                result?;
                left?;
            }
            signal = nanocode_executor::signal::ctrl_c() => {
                signal?;
                leave_reader()?;
            }
            signal = terminated() => {
                signal?;
                leave_reader()?;
            }
        }
        Ok(())
    })
}
