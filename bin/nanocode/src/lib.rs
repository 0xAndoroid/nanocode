#![cfg(not(target_family = "wasm"))]

mod actions;
mod app;
#[cfg(target_os = "linux")]
mod arguments;
mod attempts;
pub(crate) use nanocode_embed::auth_mode;
mod cells;
mod cli;
mod commands;
pub use nanocode_embed::continuation;
#[cfg(unix)]
mod cua;
mod custom_endpoint;
mod defaults;
pub use nanocode_embed::embedded;
mod events;
mod exec;
mod extras;
mod focus;
mod help;
mod history;
mod host;
mod interactive;
pub mod login;
mod mcp_config;
mod models;
mod naming;
mod nvim;
mod opencode_console;
mod opencode_go;
mod openrouter;
mod patch;
mod prepare;
mod python;
pub use nanocode_embed::quota;
mod rewind;
mod rex;
mod rex_mentions;
mod sessions;
mod setup;
mod side;
mod slash;
mod split;
mod stream;
mod telemetry;
mod tempo;
mod update;
mod vertex_claude;
mod view;

use std::{
    io::{IsTerminal, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use nanocode::{
    ModelSelection, ServiceTier, Thinking, agent::events::SharedTextDelta,
    durability::TranscriptItem,
};
use nanocode_sync::{FutureExt, StreamExt};

use crate::{
    cli::{
        AuthModeArg, Cli, Command, GatewayArgs, HandArgs, HarnessArg, LogArgs, LogCommand,
        LoginCommand, SessionArgs, SessionsArgs,
    },
    host::{Host, HostConfig, Result},
};

pub use host::{ModelClients, Panel};

const PIPED_PROMPT_WAIT: std::time::Duration = std::time::Duration::from_secs(3);
const PIPED_PROMPT_LIMIT: usize = 10 * 1024 * 1024;
const ESCALATION_PROMPT: &str = "Continue.";
const EDIT_TOOLS: [&str; 5] = ["Edit", "MultiEdit", "NotebookEdit", "Write", "apply_patch"];
const WRITE_MARKS: [&str; 12] = [
    "> ",
    ">>",
    "<<",
    "tee ",
    "sed -i",
    "apply_patch",
    "write",
    "mv ",
    "cp ",
    "rm ",
    "mkdir ",
    "touch ",
];
const TELEMETRY_SHUTDOWN: std::time::Duration = std::time::Duration::from_millis(500);

fn session_gateway(cli: &Cli) -> Option<GatewayArgs> {
    match &cli.command {
        None | Some(Command::Models | Command::Resume { .. } | Command::Default { .. }) => {
            Some(cli.session.gateway.clone())
        }
        Some(Command::Exec(args)) => Some(args.clone().or(cli.session.clone()).gateway),
        _ => None,
    }
}

fn session_auth_mode(cli: &Cli) -> AuthModeArg {
    match &cli.command {
        Some(Command::Exec(args)) => args.auth_mode.or(cli.session.auth_mode).unwrap_or_default(),
        _ => cli.session.auth_mode.unwrap_or_default(),
    }
}

fn wants_tempo_model(cli: &Cli) -> bool {
    let model = match &cli.command {
        Some(Command::Exec(args)) => args.model.as_deref().or(cli.session.model.as_deref()),
        _ => cli.session.model.as_deref(),
    };
    model.is_some_and(|name| name.trim().starts_with(tempo::Tempo::PREFIX))
}

fn explicit_home(cli: &Cli) -> Option<&Path> {
    match &cli.command {
        Some(Command::Exec(args)) => args.home.as_deref(),
        Some(Command::Sessions(args)) => args.home.as_deref(),
        Some(Command::Log(args)) => match &args.command {
            LogCommand::Dump(dump) => dump.home.as_deref(),
            LogCommand::Import { home, .. } | LogCommand::Export { home, .. } => home.as_deref(),
        },
        Some(Command::Login(args)) => args.home.as_deref(),
        Some(Command::Quota(args)) => args.home.as_deref(),
        _ => None,
    }
    .or(cli.session.home.as_deref())
}

fn cli_home(cli: &Cli) -> Result<PathBuf> {
    host::home_dir(explicit_home(cli))
}

fn install_telemetry(
    cli: &Cli,
    home: &Path,
    redaction: &nanocode_home::SessionContext,
) -> Result<nanocode_observability::ObservabilityGuard> {
    install_local(telemetry(cli, home, true), home, redaction, || {
        telemetry(cli, home, false)
    })
}

fn install_local(
    local: nanocode_observability::ObservabilityBuilder,
    home: &Path,
    redaction: &nanocode_home::SessionContext,
    fallback: impl FnOnce() -> nanocode_observability::ObservabilityBuilder,
) -> Result<nanocode_observability::ObservabilityGuard> {
    match local.install() {
        Err(nanocode_observability::ObservabilityError::LocalFile(path, error))
            if path.starts_with(home) =>
        {
            report_error_in(
                redaction,
                format_args!(
                    "running without local logs and telemetry: cannot write {}: {error}; set --home or NANOCODE_HOME to a writable directory to keep them",
                    path.display()
                ),
            );
            Ok(fallback().install()?)
        }
        installed => Ok(installed?),
    }
}

fn telemetry(
    cli: &Cli,
    home: &Path,
    local_files: bool,
) -> nanocode_observability::ObservabilityBuilder {
    let args = &cli.observability;
    let interactive = !matches!(
        cli.command,
        Some(
            Command::Exec(_)
                | Command::Hand(_)
                | Command::Sessions(_)
                | Command::Log(_)
                | Command::Models
                | Command::Default { .. }
                | Command::Login(_)
                | Command::Quota(_)
        )
    ) && !is_cua(cli);
    let output = match (args.log_filter().is_some(), interactive, local_files) {
        (false, _, _) | (true, true, false) => nanocode_observability::LogOutput::Disabled,
        (true, false, _) => nanocode_observability::LogOutput::Stderr,
        (true, true, true) => {
            nanocode_observability::LogOutput::File(home.join("log").join("nanocode.log"))
        }
    };
    let builder = args
        .builder(
            "nanocode",
            env!("CARGO_PKG_VERSION"),
            output,
            if matches!(
                cli.command,
                Some(
                    Command::Hand(_)
                        | Command::Sessions(_)
                        | Command::Log(_)
                        | Command::Login(_)
                        | Command::Quota(_)
                )
            ) {
                nanocode_observability::Telemetry::Off
            } else {
                nanocode_observability::Telemetry::Agent
            },
        )
        .shutdown_timeout(TELEMETRY_SHUTDOWN);
    if local_files {
        builder.otlp_directory(home.join("log").join("otel"))
    } else {
        builder
    }
}

const SHELL_UTILITIES: &[psh_engine::util::UtilEntry] = &[patch::UTILITY, python::UTILITY];

#[cfg(unix)]
fn embedded(cli: &Cli) -> bool {
    matches!(&cli.command, Some(cli::Command::Hand(args)) if args.own_processes)
        || nanocode_psh_embedded::embed().is_ok()
}

#[cfg(not(unix))]
const fn embedded(_: &Cli) -> bool {
    true
}

#[cfg(unix)]
const fn is_cua(cli: &Cli) -> bool {
    matches!(cli.command, Some(Command::Cua(_)))
}

#[cfg(not(unix))]
const fn is_cua(_: &Cli) -> bool {
    false
}

pub const RESUME_TOKEN: &str = "OSC7577_TOKEN";
pub const RUNNER_TOKEN: &str = "NANOCODE_RUNNER_TOKEN";

fn runner_token() -> Option<&'static str> {
    nanocode_sys::environment::taken(RUNNER_TOKEN)?.to_str()
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn split_read_only_segments() {
    if nanocode_sys::entry::first_argument_is(c"exec") {
        nanocode_sys::entry::split_read_only_segments();
    } else {
        nanocode_sys::entry::split_read_only_segments_in_background();
    }
}

pub fn run() -> ExitCode {
    run_with(ModelClients::default())
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn version_requested() -> Option<ExitCode> {
    nanocode_sys::entry::only_argument_in(nanocode_sys::entry::VERSION_ARGUMENTS).then(|| {
        let _ = nanocode_sys::entry::print(
            concat!("nanocode ", env!("CARGO_PKG_VERSION"), "\n").as_bytes(),
        );
        ExitCode::SUCCESS
    })
}

pub fn run_with(clients: ModelClients) -> ExitCode {
    start::<false>(clients)
}

pub fn run_exec() -> ExitCode {
    start::<true>(ModelClients::default())
}

fn fast_command(
    cli: &Cli,
    clients: &ModelClients,
    redaction: &nanocode_home::SessionContext,
) -> Option<ExitCode> {
    match &cli.command {
        Some(Command::Default { words })
            if words.is_empty()
                && session_gateway(cli).is_none_or(|args| args.gateway.is_none()) =>
        {
            let home = match host::home_dir(cli.session.home.as_deref()) {
                Ok(home) => home,
                Err(error) => {
                    report_error_in(
                        redaction,
                        format_args!("failed to resolve the home directory: {error}"),
                    );
                    return Some(ExitCode::FAILURE);
                }
            };
            if custom_endpoint::may_list_models(clients, &home) {
                return None;
            }
            match defaults::show_local(&home, clients) {
                Ok(Some(report)) => {
                    print!("{report}");
                    Some(ExitCode::SUCCESS)
                }
                Ok(None) => None,
                Err(error) => {
                    report_error_in(redaction, error);
                    Some(ExitCode::FAILURE)
                }
            }
        }
        Some(Command::Sessions(args)) => {
            let mut args = args.clone();
            args.home = args.home.or_else(|| cli.session.home.clone());
            let runtime = match nanocode_executor::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    report_error_in(redaction, format_args!("failed to start runtime: {error}"));
                    return Some(ExitCode::FAILURE);
                }
            };
            Some(match runtime.block_on(interactive::list_sessions(args)) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    report_error_in(redaction, error);
                    ExitCode::FAILURE
                }
            })
        }
        _ => None,
    }
}

fn report_error_in(context: &nanocode_home::SessionContext, error: impl std::fmt::Display) {
    eprintln!(
        "nanocode: {}",
        nanocode_process::redact_output(context, error.to_string())
    );
}

fn cli_redaction_context<'a>(
    pass_env: impl Iterator<Item = &'a String>,
) -> nanocode_home::SessionContext {
    let mut context = nanocode_home::SessionContext::from_process_env(
        PathBuf::new(),
        nanocode_home::SessionSettings::default(),
        nanocode_home::SessionShell::Disabled,
        None,
    );
    context.pass_env = pass_env
        .filter_map(|name| std::env::var_os(name).map(|value| (name.into(), value)))
        .collect();
    if let Some(token) = runner_token() {
        context.register_output_secret(token);
    }
    context
}

fn start<const EXEC: bool>(clients: ModelClients) -> ExitCode {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if let Some(code) = version_requested() {
        return code;
    }
    if let Some(code) =
        nanocode_psh::serve_if_requested(|arguments| psh::run_with(arguments, SHELL_UTILITIES))
    {
        return code;
    }
    #[cfg(unix)]
    if let Some(code) = nanocode_process::read_outputs_if_requested() {
        return code;
    }
    let entered = std::time::Instant::now();
    let cli = Cli::parse();
    let extra = match &cli.command {
        Some(Command::Exec(args)) => args.pass_env.as_slice(),
        _ => &[],
    };
    let redaction = cli_redaction_context(cli.session.pass_env.iter().chain(extra));
    let hand_settings = if let Some(Command::Hand(args)) = &cli.command {
        match interactive::configure_hand(args, &cli.session, &redaction) {
            Ok(settings) => Some(settings),
            Err(error) => {
                report_error_in(&redaction, error);
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    if let Some(code) = fast_command(&cli, &clients, &redaction) {
        return code;
    }
    let shell = nanocode_psh::shell();
    #[cfg(target_os = "linux")]
    if (cli.session.prompt.is_some()
        || matches!(&cli.command, Some(cli::Command::Exec(args)) if args.prompt.is_some()))
        && let Err(error) = arguments::hide()
    {
        report_error_in(
            &redaction,
            format_args!("the prompt stays visible in this process's arguments: {error}"),
        );
    }
    let parsed = entered.elapsed();
    let chosen = shell.map(nanocode_home::shell::choose);
    if !matches!(chosen, Ok(Ok(()))) || !embedded(&cli) {
        report_error_in(
            &redaction,
            format_args!("failed to make psh the shell: {chosen:?}"),
        );
        return ExitCode::FAILURE;
    }
    if let Err(error) = cells::apply() {
        report_error_in(&redaction, error);
        return ExitCode::FAILURE;
    }
    let home = match cli_home(&cli) {
        Ok(home) => home,
        Err(error) => {
            report_error_in(
                &redaction,
                format_args!("failed to resolve the home directory: {error}"),
            );
            return ExitCode::FAILURE;
        }
    };
    let gateway = session_gateway(&cli);
    let auth_mode = session_auth_mode(&cli);
    let requested = gateway.as_ref().is_some_and(|args| args.gateway.is_some());
    let clients = if auth_mode == AuthModeArg::Auto
        && !matches!(cli.command, Some(Command::Hand(_) | Command::Quota(_)))
    {
        match custom_endpoint::apply(clients, requested, &home)
            .and_then(|clients| opencode_go::apply(clients, &home))
            .and_then(|clients| openrouter::apply(clients, &home))
        {
            Ok(clients) => clients,
            Err(error) => {
                report_error_in(&redaction, error);
                return ExitCode::FAILURE;
            }
        }
    } else {
        clients
    };
    let tempo_disabled = gateway
        .as_ref()
        .is_some_and(|args| args.no_tempo_tools && !wants_tempo_model(&cli));
    let (clients, mut closing) = match (&gateway, auth_mode, tempo_disabled) {
        (Some(gateway), AuthModeArg::Auto, false) => match tempo::apply(
            clients,
            gateway,
            matches!(cli.command, Some(Command::Exec(_))),
        ) {
            Ok(applied) => applied,
            Err(error) => {
                report_error_in(&redaction, error);
                return ExitCode::FAILURE;
            }
        },
        _ => (clients, None),
    };
    let clients = if matches!(cli.command, Some(Command::Hand(_))) {
        clients
    } else {
        match mcp_config::apply(clients, &home) {
            Ok(clients) => clients,
            Err(error) => {
                report_error_in(&redaction, error);
                return ExitCode::FAILURE;
            }
        }
    };
    let telemetry_started = std::time::Instant::now();
    let telemetry = match install_telemetry(&cli, &home, &redaction) {
        Ok(telemetry) => telemetry,
        Err(error) => {
            report_error_in(
                &redaction,
                format_args!("failed to start telemetry: {error}"),
            );
            return ExitCode::FAILURE;
        }
    };
    let startup = nanocode_trace::info_span!(
        target: "nanocode",
        "nc.startup",
        process.pid = std::process::id(),
        cli.duration_ms = parsed.as_secs_f64() * 1_000.0,
        telemetry.duration_ms = telemetry_started.elapsed().as_secs_f64() * 1_000.0,
        main_to_span.duration_ms = entered.elapsed().as_secs_f64() * 1_000.0,
        runtime.duration_ms = nanocode_trace::field::Empty
    );
    let one_shot = matches!(cli.command, Some(Command::Exec(_)));
    let runtime_started = std::time::Instant::now();
    let runtime = match startup.in_scope(|| {
        if one_shot {
            nanocode_executor::Builder::new_current_thread()
                .enable_all()
                .build()
        } else {
            nanocode_executor::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
        }
    }) {
        Ok(runtime) => runtime,
        Err(error) => {
            report_error_in(
                &redaction,
                format_args!("failed to start the async runtime: {error}"),
            );
            return ExitCode::FAILURE;
        }
    };
    startup.record(
        "runtime.duration_ms",
        runtime_started.elapsed().as_secs_f64() * 1_000.0,
    );
    drop(startup);
    let warming = matches!(
        cli.command,
        None | Some(Command::Exec(_) | Command::Resume { .. })
    )
    .then(|| clients.warming())
    .flatten();
    if one_shot {
        drop(nanocode::durability::drive_on(runtime.handle().clone()));
    }
    let paying = match closing.as_mut().and_then(tempo::Closing::take_start) {
        #[cfg(unix)]
        Some(start) => {
            nanocode_process::prepare_commands(start);
            None
        }
        paying => paying,
    };
    let drawn = matches!(cli.command, None | Some(Command::Resume { .. }));
    let threads = telemetry.exporter_threads();
    if !drawn {
        threads.start();
    }
    if warming.is_some() || paying.is_some() || drawn {
        nanocode_platform::spawn_on(runtime.handle(), async move {
            if drawn {
                app::FIRST_FRAME.wait().await;
                threads.start();
            }
            if let Some(start) = paying {
                tempo::apart(start);
            }
            if let Some(warming) = warming {
                warming.await;
            }
        });
    }
    let outcome = runtime.block_on(async move {
        match cli.command {
            Some(Command::Exec(args)) => {
                return on_worker(exec(Box::new(args.or(cli.session)), clients)).await;
            }
            _ if EXEC => Err("this executable runs only nanocode exec".into()),
            Some(Command::Hand(args)) => {
                let (context, _) = prepare::build_session_context(
                    home,
                    &cli.session,
                    hand_settings.expect("hand settings are read before the runtime starts"),
                    runner_token(),
                )?;
                if let Some(token) = &args.token {
                    context.register_output_secret(token);
                }
                hand(args, context).await
            }
            #[cfg(unix)]
            Some(Command::Cua(args)) => cua::cua(args, &home).await,
            #[cfg(unix)]
            Some(Command::Update) => update::update().await,
            Some(Command::Setup(args)) => setup::setup(args, &home).await,
            Some(Command::Quota(args)) => {
                quota::run(
                    args.harness,
                    args.account.as_deref().or(cli.session.account.as_deref()),
                    &home,
                    args.json,
                )
                .await
            }
            Some(Command::Login(args)) => match args.command {
                LoginCommand::Claude {
                    account,
                    no_browser,
                } => login::cli_claude(&home, account, no_browser).await,
                LoginCommand::Codex {
                    account,
                    no_browser,
                } => login::cli_codex(&home, account, no_browser).await,
                LoginCommand::Status { json } => login::cli_status(&home, json).await,
                LoginCommand::OpenCode => opencode_login(&home).await,
                LoginCommand::Google {
                    google,
                    account,
                    no_browser,
                } => setup::login(&home, google.or(cli.session.google), account, no_browser).await,
            },
            Some(Command::Sessions(mut args)) => {
                args.home = args.home.or(cli.session.home);
                on_worker(list_sessions(args)).await
            }
            Some(Command::Log(args)) => on_worker(run_log(args, cli.session.home)).await,
            Some(Command::Models) => print_models(&clients).await,
            Some(Command::Default { words }) => match host::home_dir(cli.session.home.as_deref()) {
                Ok(home) => defaults::command(words, clients, home).await,
                Err(error) => Err(error),
            },
            Some(Command::Resume { id }) => {
                let mut args = cli.session;
                args.resume = Some(id.unwrap_or_default());
                interactive(args, clients).await
            }
            None => interactive(cli.session, clients).await,
        }
        .map(|()| ExitCode::SUCCESS)
    });
    if let Some(closing) = closing {
        runtime.block_on(tempo::close(closing));
    }
    if one_shot {
        runtime.shutdown_background();
    } else {
        runtime.shutdown_timeout(std::time::Duration::from_secs(1));
    }
    drop(telemetry);
    match outcome {
        Ok(status) => status,
        Err(error) => {
            report_error_in(&redaction, error);
            ExitCode::FAILURE
        }
    }
}

async fn opencode_login(home: &Path) -> Result<()> {
    let login = opencode_console::DeviceLogin::start().await?;
    eprintln!(
        "{}\nCheck that it shows {}",
        login::browse("OpenCode sign-in", login.url()),
        login.user_code()
    );
    let path = login.complete(home).await?;
    eprintln!(
        "signed in to OpenCode; saved to {}; opencode-go/<model> now runs on your OpenCode Go subscription ('nanocode models' lists them)",
        path.display()
    );
    Ok(())
}

async fn on_worker<T: Send + 'static>(
    work: impl Future<Output = Result<T>> + Send + 'static,
) -> Result<T> {
    nanocode_platform::spawn_task(work).await?
}

struct Prepared {
    host: Host,
    model: ModelSelection,
    route: host::Route,
    thinking: Thinking,
    tier: ServiceTier,
    home: PathBuf,
    runner_events: nanocode_sync::mpsc::UnboundedReceiver<nanocode::RunnerEvent>,
    tab_notice: Option<String>,
}

async fn prepare(
    args: &SessionArgs,
    clients: ModelClients,
    notify: &mut (dyn FnMut(&str) -> Result<()> + Send),
    headless: bool,
) -> Result<Prepared> {
    let home = host::home_dir(args.home.as_deref())?;
    let (session_context, passed_env) = prepare::build_session_context(
        home,
        args,
        nanocode_home::SessionSettings::default(),
        runner_token(),
    )?;
    prepare::prepare(args, clients, notify, headless, session_context, passed_env).await
}

fn working_state_policy(
    args: &SessionArgs,
) -> Result<Option<nanocode::oai::session::working_state::WorkingStatePolicy>> {
    let Some(budget) = args.working_state_budget else {
        return match args.working_state_retain {
            Some(_) => Err("--working-state-retain needs --working-state-budget".into()),
            None => Ok(None),
        };
    };
    let retain = args.working_state_retain.unwrap_or(budget / 2);
    nanocode::oai::session::working_state::WorkingStatePolicy::new(budget, retain)
        .map(Some)
        .map_err(|error| format!("--working-state-budget: {error}").into())
}

fn hedge_policy(args: &SessionArgs) -> Result<nanocode::hedge::HedgePolicy> {
    let default = nanocode::hedge::HedgePolicy::DEFAULT;
    let cap_percent = match args.hedge_cap_percent {
        Some(percent) => u8::try_from(percent)
            .ok()
            .filter(|percent| *percent <= 100)
            .ok_or_else(|| format!("--hedge-cap-percent {percent} is not between 0 and 100"))?,
        None => default.cap_percent,
    };
    let window = match args.hedge_window {
        Some(requests) => usize::try_from(requests)
            .ok()
            .and_then(std::num::NonZeroUsize::new)
            .ok_or_else(|| format!("--hedge-window {requests} is not a positive request count"))?,
        None => default.window,
    };
    Ok(nanocode::hedge::HedgePolicy {
        cap_percent,
        floor: args
            .hedge_floor_ms
            .map_or(default.floor, std::time::Duration::from_millis),
        window,
        ..default
    })
}

fn runner_failure(event: &nanocode::RunnerEvent) -> Option<String> {
    match event {
        nanocode::RunnerEvent::Failed { name, error } => Some(format!("runner {name}: {error}")),
        nanocode::RunnerEvent::StatusChanged { .. } => None,
    }
}

fn family(harness: HarnessArg) -> nanocode::HarnessFamily {
    harness.family()
}

async fn interactive(args: SessionArgs, clients: ModelClients) -> Result<()> {
    interactive::interactive(args, clients).await
}

async fn latest_session(host: &Host) -> Result<String> {
    let store = host
        .config
        .store
        .as_ref()
        .ok_or("--continue requires durability")?;
    store
        .brief_page(
            Some(host.config.workspace.as_path()),
            1,
            sessions::user_facing,
        )
        .await?
        .into_iter()
        .next()
        .map(|session| session.session_id)
        .ok_or_else(|| "no saved session for this workspace".into())
}

async fn resumed_session(host: &Host, wanted: &str) -> Result<String> {
    let store = host
        .config
        .store
        .as_ref()
        .ok_or("--resume requires durability; remove --ephemeral")?;
    let held = match &host.config.gates {
        Some(gates) => gates.holds(wanted).await?,
        None => store.resumable(wanted).await?.is_some(),
    };
    if held {
        return Ok(wanted.to_owned());
    }
    let name = wanted.trim().to_lowercase();
    let named = store
        .list_page(
            Some(host.config.workspace.as_path()),
            usize::MAX,
            |record| {
                sessions::user_facing(record.lineage.origin)
                    && record
                        .title
                        .as_deref()
                        .is_some_and(|title| title.trim().to_lowercase() == name)
            },
        )
        .await?;
    match named.as_slice() {
        [session] => Ok(session.record.session_id.clone()),
        [] => Err(format!(
            "no session in this workspace has the id or name {wanted:?}; `nc sessions --all` lists every workspace's sessions"
        )
        .into()),
        named => {
            let candidates: Vec<String> = named
                .iter()
                .map(|session| {
                    format!(
                        "{}  {:>8}  {}",
                        session.record.session_id,
                        sessions::age(session.record.updated_at_ms),
                        sessions::title(session)
                    )
                })
                .collect();
            Err(format!(
                "{} sessions in this workspace are named {wanted:?}; resume one by id:\n{}",
                named.len(),
                candidates.join("\n")
            )
            .into())
        }
    }
}

async fn exec(args: Box<SessionArgs>, clients: ModelClients) -> Result<ExitCode> {
    exec::exec(args, clients).await
}

async fn unanswered(host: &Host, session: &str) -> bool {
    let Some(store) = host.config.store.as_ref() else {
        return false;
    };
    store.load(session).await.is_ok_and(|stored| {
        stored.into_transcript().is_ok_and(|transcript| {
            transcript
                .iter()
                .all(|item| matches!(item, TranscriptItem::User(_)))
        })
    })
}

async fn piped_prompt() -> Result<Option<String>> {
    use std::io::BufRead;
    if std::io::stdin().is_terminal() {
        return Ok(None);
    }
    #[cfg(unix)]
    {
        use std::os::fd::AsFd;
        let stdin = std::io::stdin();
        if nanocode_sys::unix::readable_now(stdin.as_fd())? && stdin.lock().fill_buf()?.is_empty() {
            return Ok(Some(String::new()));
        }
    }
    let (chunks, mut received) = nanocode_sync::mpsc::unbounded_channel();
    std::thread::Builder::new()
        .name("nanocode-stdin".to_owned())
        .spawn(move || {
            let mut stdin = std::io::stdin().lock();
            loop {
                let chunk = match stdin.fill_buf() {
                    Ok([]) => return,
                    Ok(bytes) => Ok(bytes.to_vec()),
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(error) => Err(error),
                };
                let length = chunk.as_ref().map_or(0, Vec::len);
                let failed = chunk.is_err();
                if chunks.send(chunk).is_err() || failed {
                    return;
                }
                stdin.consume(length);
            }
        })?;
    let first = nanocode_sync::select! {
        chunk = received.recv() => chunk,
        () = nanocode_platform::sleep(PIPED_PROMPT_WAIT) => {
            eprintln!(
                "nanocode: no stdin data received in {}s, proceeding without it; redirect stdin from /dev/null to skip the wait",
                PIPED_PROMPT_WAIT.as_secs()
            );
            return Ok(None);
        }
    };
    let mut bytes = Vec::new();
    let mut chunk = first;
    while let Some(next) = chunk {
        bytes.extend_from_slice(&next?);
        if bytes.len() > PIPED_PROMPT_LIMIT {
            return Err(format!(
                "piped stdin input exceeds {} MiB; pass large content as a file path in the prompt instead",
                PIPED_PROMPT_LIMIT / (1024 * 1024)
            )
            .into());
        }
        chunk = received.recv().await;
    }
    Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
}

async fn escalation_model(
    host: &Host,
    name: &str,
    route: host::Route,
    session: &ModelSelection,
) -> Result<ModelSelection> {
    if host.config.clients.resolve(name).is_err() {
        host.config.clients.listed().await?;
    }
    let (escalated, model) = host.config.clients.resolve(name)?;
    let family = session.family();
    let model = match host::follows_harness(escalated, &model, &family) {
        true => host::on_harness(&model, &family),
        false => model,
    };
    if escalated != route || model.family() != session.family() {
        return Err(format!(
            "--escalate-model {} must share the route and harness of {}",
            escalated.label(&model),
            route.label(session)
        )
        .into());
    }
    Ok(model)
}

struct Stall {
    after: u64,
    idle: u64,
    cancelled: bool,
}

impl Stall {
    fn cancels(&mut self, event: &nanocode::agent::events::AgentEvent) -> bool {
        use nanocode::agent::events::AgentEventKind;
        match event.kind {
            AgentEventKind::ToolCall => {
                let call = serde_json::from_str::<serde_json::Value>(event.payload.get())
                    .unwrap_or_default();
                if call
                    .get("parent_call_id")
                    .is_some_and(|parent| !parent.is_null())
                {
                    return false;
                }
                let tool = call
                    .get("tool")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default();
                let arguments = call
                    .get("arguments")
                    .map(ToString::to_string)
                    .unwrap_or_default();
                self.idle = match EDIT_TOOLS.contains(&tool)
                    || WRITE_MARKS.iter().any(|mark| arguments.contains(mark))
                {
                    true => 0,
                    false => self.idle + 1,
                };
                false
            }
            AgentEventKind::ModelCallStarted if !self.cancelled && self.idle >= self.after => {
                self.cancelled = true;
                true
            }
            _ => false,
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
static MODEL_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn model_call_started() {
    if (MODEL_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1).is_power_of_two() {
        nanocode_sys::entry::release_file_pages();
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
static NESTED_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn tool_call_started(event: &nanocode::agent::events::AgentEvent) {
    #[derive(serde::Deserialize)]
    struct Call {
        parent_call_id: Option<serde::de::IgnoredAny>,
    }
    if serde_json::from_str::<Call>(event.payload.get())
        .is_ok_and(|call| call.parent_call_id.is_some())
        && (NESTED_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1).is_power_of_two()
    {
        nanocode_sys::entry::release_file_pages();
    }
}

async fn stream_turn(
    mut turn: nanocode::agent::Turn,
    answers: impl Write,
    terminal: bool,
    stall: Option<u64>,
    json: bool,
) -> Result<bool> {
    let mut printer = stream::Printer::new(std::io::BufWriter::new(answers), terminal);
    let control = turn.control();
    let mut stall = stall.map(|after| Stall {
        after,
        idle: 0,
        cancelled: false,
    });
    loop {
        let event = match turn.events.try_recv_timed() {
            Some(event) => event,
            None => {
                printer.flush()?;
                let Some(event) = turn.events.recv_timed().await else {
                    break;
                };
                event
            }
        };
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        match event.event.kind {
            nanocode::agent::events::AgentEventKind::ModelCallStarted => model_call_started(),
            nanocode::agent::events::AgentEventKind::ToolCall => tool_call_started(&event.event),
            _ => {}
        }
        if json {
            printer.json(&event.event)?;
        } else {
            printer.event(
                &event.event,
                event.delta.as_ref().map(SharedTextDelta::borrowed),
            )?;
        }
        if stall
            .as_mut()
            .is_some_and(|stall| stall.cancels(&event.event))
        {
            control.cancel().await?;
        }
    }
    let stalled = stall.is_some_and(|stall| stall.cancelled);
    match turn.await {
        Ok(_) if json => {
            printer.flush()?;
            Ok(false)
        }
        Ok(result) => {
            printer.finish(result.final_message())?;
            Ok(false)
        }
        Err(nanocode::NanocodeError::TurnCancelled) if stalled => {
            printer.flush()?;
            Ok(true)
        }
        Err(error) => Err(error.into()),
    }
}

async fn list_sessions(args: SessionsArgs) -> Result<()> {
    interactive::list_sessions(args).await
}

async fn run_log(args: LogArgs, fallback_home: Option<PathBuf>) -> Result<()> {
    match args.command {
        LogCommand::Export { home, session, out } => {
            let home = host::home_dir(home.or(fallback_home).as_deref())?;
            nanocode_platform::spawn_blocking(move || {
                nanocode_store_sqlite::export_session(&home, &session, &out)
            })
            .await?
        }
        LogCommand::Import { home, path } => {
            let home = host::home_dir(home.or(fallback_home).as_deref())?;
            nanocode_platform::spawn_blocking(move || {
                nanocode_store_sqlite::import_session(&home, &path)
            })
            .await?
        }
        LogCommand::Dump(mut dump) => {
            let _ = dump.jsonl;
            dump.home = dump.home.or(fallback_home);
            let home = host::home_dir(dump.home.as_deref())?;
            let options = nanocode_store_sqlite::resolve_db_and_session(
                &home,
                dump.target.as_deref(),
                dump.session,
            );
            let mut out = std::io::BufWriter::new(std::io::stdout());
            nanocode_store_sqlite::dump_jsonl(&options, &mut out).await?;
            Ok(())
        }
    }
}

fn print_transcript(transcript: &[TranscriptItem]) -> std::io::Result<()> {
    let mut out = std::io::stdout().lock();
    for item in transcript {
        match item {
            TranscriptItem::User(text) => writeln!(out, "## user\n{text}\n")?,
            TranscriptItem::Assistant(text) => writeln!(out, "## assistant\n{text}\n")?,
            _ => {}
        }
    }
    out.flush()
}

fn print_sessions(
    page: &[nanocode::durability::SessionSummary],
    live: &rex::LiveSessions,
) -> std::io::Result<()> {
    let mut out = std::io::stdout().lock();
    for session in page {
        let record = &session.record;
        write!(
            out,
            "{}  {:>8}  {:<20}  {}",
            record.session_id,
            sessions::age(record.updated_at_ms),
            sessions::model(record),
            sessions::title(session)
        )?;
        for window in live.windows(&record.session_id) {
            write!(out, " · Rex tab {window:?}")?;
        }
        writeln!(out)?;
    }
    out.flush()
}

fn unless_closed(printed: std::io::Result<()>) -> std::io::Result<()> {
    match printed {
        Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        printed => printed,
    }
}

async fn print_models(clients: &ModelClients) -> Result<()> {
    if let Some(tempo) = clients.tempo_models() {
        tempo.load().await;
    }
    let listed = clients.listed().await;
    let groups = models::catalog(clients);
    let width = groups
        .iter()
        .flat_map(|group| &group.models)
        .map(|(route, model, _)| route.label(model).chars().count())
        .max()
        .unwrap_or_default();
    let mut out = std::io::stdout().lock();
    let printed = groups.iter().try_for_each(|group| {
        writeln!(out, "{}", group.title)?;
        if let Some(note) = &group.note {
            writeln!(out, "  {note}")?;
        }
        for (route, model, about) in &group.models {
            let capabilities = model.capabilities(nanocode::ModelTransport::Native);
            let thinking = capabilities
                .thinking()
                .map(Thinking::as_str)
                .collect::<Vec<_>>()
                .join("/");
            let features = models::features(model);
            let detail = [features.as_str(), about.as_deref().unwrap_or_default()]
                .into_iter()
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join(" · ");
            writeln!(
                out,
                "  {:<width$} thinking {:<30} default {:<7} {}",
                route.label(model),
                thinking,
                capabilities.default_thinking().as_str(),
                detail
            )?;
        }
        Ok(())
    });
    unless_closed(printed.and_then(|()| out.flush()))?;
    listed
}

async fn hand(
    args: HandArgs,
    session_context: std::sync::Arc<nanocode_home::SessionContext>,
) -> Result<()> {
    interactive::hand(args, session_context).await
}

#[cfg(unix)]
async fn terminated() -> std::io::Result<()> {
    nanocode_executor::signal::unix::signal(
        nanocode_executor::signal::unix::SignalKind::terminate(),
    )?
    .recv()
    .await;
    Ok(())
}

#[cfg(not(unix))]
async fn terminated() -> std::io::Result<()> {
    std::future::pending().await
}

#[cfg(unix)]
fn reader() -> std::io::Result<std::process::Command> {
    let (program, arguments) = nanocode_psh::program()?;
    let mut command = std::process::Command::new(program);
    command.args(arguments);
    Ok(command)
}

#[cfg(unix)]
fn leave_reader() -> std::io::Result<()> {
    if nanocode_process::leave_reader(reader()?)? {
        eprintln!(
            "hand: ended; what its commands left running is read by a process of its own until it ends"
        );
    }
    Ok(())
}

#[cfg(not(unix))]
const fn leave_reader() -> std::io::Result<()> {
    Ok(())
}

#[cfg(unix)]
pub(crate) fn leave_commands() -> std::io::Result<bool> {
    nanocode_process::leave_reader(reader()?)
}

#[cfg(not(unix))]
pub(crate) const fn leave_commands() -> std::io::Result<bool> {
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Cli {
        let matches = cli::COMMAND
            .parse_from(args.iter().copied())
            .expect("cli should parse");
        Cli::from_matches(&matches)
    }

    #[test]
    fn cli_parses_exec_flags_login_commands_and_tempo_disable() {
        let cli = parse(&[
            "nc",
            "exec",
            "--home",
            "/tmp/fixture-home",
            "--system-prompt-file",
            "/tmp/sys.md",
            "--pass-env",
            "FIXTURE_CLI_TOKEN",
            "--pass-env",
            "CUSTOM_SECRET",
            "--auth-mode",
            "api-key",
            "--account",
            "work",
            "--no-tempo-tools",
            "--json",
            "-m",
            "claude-sonnet-4-6",
            "hello",
        ]);
        assert_eq!(explicit_home(&cli), Some(Path::new("/tmp/fixture-home")));
        assert_eq!(session_auth_mode(&cli), AuthModeArg::ApiKey);
        assert!(!wants_tempo_model(&cli));
        let Some(Command::Exec(args)) = &cli.command else {
            panic!("expected exec subcommand");
        };
        assert_eq!(
            args.system_prompt_file.as_deref(),
            Some(Path::new("/tmp/sys.md"))
        );
        assert_eq!(args.pass_env, vec!["FIXTURE_CLI_TOKEN", "CUSTOM_SECRET"]);
        assert_eq!(args.auth_mode, Some(AuthModeArg::ApiKey));
        assert_eq!(args.account.as_deref(), Some("work"));
        assert!(args.gateway.no_tempo_tools);
        assert!(args.json);

        let login_claude = parse(&[
            "nc",
            "login",
            "claude",
            "--account",
            "work",
            "--no-browser",
            "--home",
            "/tmp/h",
        ]);
        assert_eq!(explicit_home(&login_claude), Some(Path::new("/tmp/h")));
        assert!(matches!(
            login_claude.command,
            Some(Command::Login(cli::LoginArgs {
                command: LoginCommand::Claude {
                    account: Some(ref name),
                    no_browser: true,
                },
                ..
            })) if name == "work"
        ));

        let login_codex = parse(&["nc", "login", "codex", "--account", "team", "--no-browser"]);
        assert!(matches!(
            login_codex.command,
            Some(Command::Login(cli::LoginArgs {
                command: LoginCommand::Codex {
                    account: Some(ref name),
                    no_browser: true,
                },
                ..
            })) if name == "team"
        ));

        let login_status = parse(&["nc", "login", "status", "--json", "--home", "/tmp/h2"]);
        assert_eq!(explicit_home(&login_status), Some(Path::new("/tmp/h2")));
        assert!(matches!(
            login_status.command,
            Some(Command::Login(cli::LoginArgs {
                command: LoginCommand::Status { json: true },
                ..
            }))
        ));
    }

    #[test]
    fn session_started_jsonl_matches_wire_contract() {
        let mut out = Vec::new();
        stream::write_session_started(&mut out, "sess_abc123").expect("write session.started");
        let line = String::from_utf8(out).expect("utf8");
        assert!(line.ends_with('\n'));
        let parsed: serde_json::Value = serde_json::from_str(line.trim()).expect("valid json");
        assert_eq!(parsed["protocol_version"], 1);
        assert_eq!(parsed["request_id"], "");
        assert_eq!(parsed["seq"], 0);
        assert_eq!(parsed["type"], "session.started");
        assert_eq!(parsed["payload"]["session_id"], "sess_abc123");
    }

    #[test]
    fn login_status_reports_accounts_without_leaking_secrets() {
        let dir = std::env::temp_dir().join(format!(
            "nanocode-login-status-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let secret = "SUPER_SECRET_OAUTH_TOKEN_NEVER_PRINT";
        let payload = serde_json::json!({
            "version": 1,
            "binding": "test",
            "state": {
                "kind": "Ready",
                "token": {
                    "access": secret,
                    "refresh": format!("refresh-{secret}"),
                    "expires_at": 9_999_999_999_000u64,
                    "scopes": ["user:inference"]
                },
                "identity": {
                    "account": "acct-1",
                    "organization": "org-1"
                }
            }
        })
        .to_string();
        let entries = serde_json::json!({
            "claude": {"revision": 1, "payload": payload},
            "claude/work": {"revision": 1, "payload": payload}
        });
        std::fs::write(
            dir.join("claude.json"),
            serde_json::to_vec(&entries).expect("encode"),
        )
        .expect("write claude.json");

        let runtime = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let report = runtime
            .block_on(login::collect_status(&dir))
            .expect("collect status");
        assert!(report.providers.claude.signed_in);
        assert_eq!(report.providers.claude.accounts, vec!["default", "work"]);
        assert!(!report.providers.codex.signed_in);
        assert!(!report.providers.antigravity.signed_in);
        assert!(!report.providers.google_ai_plan.signed_in);

        let encoded = serde_json::to_string(&report).expect("json");
        assert!(!encoded.contains(secret));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn system_prompt_file_reads_over_32kib_without_truncation() {
        crate::prepare::choose_test_shell();
        let dir = std::env::temp_dir().join(format!(
            "nanocode-sysprompt-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let file = dir.join("prompt.md");
        let large = "A".repeat(48 * 1024);
        std::fs::write(&file, &large).expect("write prompt");

        let runtime = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let cli = parse(&[
            "nc",
            "exec",
            "--ephemeral",
            "--home",
            dir.to_str().expect("utf8 path"),
            "--system-prompt-file",
            file.to_str().expect("utf8 path"),
            "-m",
            "claude-sonnet-4-6",
            "hi",
        ]);
        let Some(Command::Exec(args)) = cli.command else {
            panic!("expected exec");
        };
        let prepared = runtime
            .block_on(prepare(
                &args,
                ModelClients::default(),
                &mut |_| Ok(()),
                true,
            ))
            .expect("prepare should succeed");
        assert_eq!(
            prepared.host.config.system_prompt.as_deref().map(str::len),
            Some(48 * 1024)
        );

        let missing = dir.join("does-not-exist.md");
        let mut missing_args = args;
        missing_args.system_prompt_file = Some(missing);
        let err = runtime
            .block_on(prepare(
                &missing_args,
                ModelClients::default(),
                &mut |_| Ok(()),
                true,
            ))
            .err()
            .expect("missing file should fail");
        assert!(err.to_string().contains("--system-prompt-file"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cli_parses_quota_cache_ttl_cyber_access_and_antigravity_account() {
        let quota = parse(&[
            "nc",
            "quota",
            "--harness",
            "antigravity",
            "--account",
            "gemini2",
            "--home",
            "/tmp/q-home",
            "--json",
        ]);
        assert_eq!(explicit_home(&quota), Some(Path::new("/tmp/q-home")));
        let Some(Command::Quota(quota_args)) = quota.command else {
            panic!("expected quota command");
        };
        assert_eq!(quota_args.harness, quota::QuotaHarness::Antigravity);
        assert_eq!(quota_args.account.as_deref(), Some("gemini2"));
        assert!(quota_args.json);

        let login_agy = parse(&[
            "nc",
            "login",
            "antigravity",
            "--account",
            "gemini3",
            "--no-browser",
            "--home",
            "/tmp/agy-home",
        ]);
        assert!(matches!(
            login_agy.command,
            Some(Command::Login(cli::LoginArgs {
                command: LoginCommand::Google {
                    account: Some(ref name),
                    no_browser: true,
                    ..
                },
                ..
            })) if name == "gemini3"
        ));

        let exec_flags = parse(&[
            "nc",
            "exec",
            "--cache-ttl",
            "1h",
            "--cyber-access-program",
            "daybreak_blue",
            "--tier",
            "ultrafast",
            "-m",
            "gpt-6-astra",
            "hello",
        ]);
        let Some(Command::Exec(exec_args)) = exec_flags.command else {
            panic!("expected exec");
        };
        assert_eq!(exec_args.cache_ttl, Some(cli::CacheTtlArg::OneHour));
        assert_eq!(
            exec_args.cyber_access_program,
            Some(cli::CyberAccessProgramArg::DaybreakBlue)
        );
        assert_eq!(exec_args.tier.as_deref(), Some("ultrafast"));
    }

    #[test]
    fn login_status_lists_multiple_antigravity_accounts() {
        let dir = std::env::temp_dir().join(format!(
            "nanocode-agy-status-{}",
            nanocode_platform::uuid_v4()
        ));
        let accounts_dir = dir.join(nanocode::antigravity::SUBSCRIPTION_ACCOUNTS_DIR);
        std::fs::create_dir_all(&accounts_dir).expect("accounts dir");
        for name in ["gemini0", "gemini1", "gemini2", "gemini3"] {
            let creds = nanocode::antigravity::SubscriptionCredentials {
                access_token: format!("secret-token-{name}"),
                refresh_token: format!("secret-refresh-{name}"),
                expires_at: 9_999_999_999,
                project: format!("proj-{name}"),
            };
            std::fs::write(
                accounts_dir.join(format!("{name}.json")),
                serde_json::to_vec(&creds).unwrap(),
            )
            .unwrap();
        }
        let runtime = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let report = runtime
            .block_on(login::collect_status(&dir))
            .expect("collect status");
        assert!(report.providers.antigravity.signed_in);
        assert_eq!(
            report.providers.antigravity.accounts,
            vec!["gemini0", "gemini1", "gemini2", "gemini3"]
        );
        let encoded = serde_json::to_string(&report).unwrap();
        assert!(!encoded.contains("secret-token"));
        assert!(!encoded.contains("secret-refresh"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pi_custom_provider_requires_a_destination() {
        assert!(
            host::configure_pi_harness(
                nanocode::pi::PiHarness::new(),
                Some(&host::PiEndpointConfig {
                    provider: Some("sparks".to_owned()),
                    base_url: None,
                }),
                &[],
            )
            .is_err()
        );
    }

    #[test]
    fn strict_hosts_reject_unconfigured_families_and_pin_child_admission() {
        use nanocode::HarnessFamily;
        use nanocode::claude::ANTHROPIC_MESSAGES_URL;

        let home = std::env::temp_dir().join(format!(
            "nanocode-auth-mode-strict-host-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir_all(&home).expect("temp home");
        let payload = serde_json::json!({
            "version": 1,
            "binding": "test",
            "state": {
                "kind": "Ready",
                "token": {
                    "access": "fixture",
                    "refresh": "refresh-fixture",
                    "expires_at": 9_999_999_999_000u64,
                    "scopes": ["user:inference"]
                },
                "identity": {
                    "account": "acct-1",
                    "organization": "org-1"
                }
            }
        })
        .to_string();
        let entries = serde_json::json!({
            "claude/work": {"revision": 1, "payload": payload}
        });
        std::fs::write(
            home.join("claude.json"),
            serde_json::to_vec(&entries).unwrap(),
        )
        .unwrap();
        crate::prepare::choose_test_shell();
        let rt = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let args = SessionArgs {
                home: Some(home.clone()),
                workspace: Some(home.clone()),
                ephemeral: true,
                account: Some("work".into()),
                harness: Some(HarnessArg::Claude),
                auth_mode: Some(AuthModeArg::Plan),
                model: Some("claude-sonnet-4-6".into()),
                ..SessionArgs::default()
            };
            let mut prepared =
                crate::prepare(&args, ModelClients::default(), &mut |_| Ok(()), true)
                    .await
                    .unwrap();
            for mode in [AuthModeArg::Plan, AuthModeArg::ApiKey] {
                if mode == AuthModeArg::ApiKey {
                    let mut config = prepared.host.config.clone();
                    config.auth_mode = mode;
                    let (embed, google_override) = auth_mode::apply(
                        auth_mode::ResolvedAuth::ClaudeApiKey {
                            api_key: "fixture".into(),
                            endpoint: ANTHROPIC_MESSAGES_URL,
                        },
                        &home,
                        nanocode_embed::host::EmbedClients::default(),
                    )
                    .unwrap();
                    config.clients = ModelClients::default();
                    config.clients.embed = embed;
                    config.google_override = google_override;
                    prepared.host = Host::build(config, &prepared.model, prepared.thinking)
                        .await
                        .unwrap();
                }
                let runtime = &prepared.host.runtime;
                let policy = runtime.subagents().unwrap().spawn_policy();
                assert!(policy.admit_model(&prepared.model).is_ok());
                let (parent, _) = runtime
                    .spawn()
                    .harness_model(prepared.model.clone())
                    .build()
                    .await
                    .unwrap();
                let (child, _) = parent.spawn().await.unwrap();
                let (grandchild, _) = child.spawn().await.unwrap();
                assert_eq!(grandchild.settings().await.unwrap().0, prepared.model);
                for other in [
                    HarnessFamily::Codex.default_model(),
                    nanocode::pi::PiHarness::selection("gpt-5.4"),
                    HarnessFamily::new(nanocode::antigravity::FAMILY).default_model(),
                ] {
                    assert!(
                        runtime
                            .spawn()
                            .harness_model(other.clone())
                            .build()
                            .await
                            .is_err(),
                        "{mode:?}: {other}"
                    );
                    assert!(policy.admit_model(&other).is_err(), "{mode:?}: {other}");
                    let options = nanocode::agent::SpawnOptions::new().harness_model(other.clone());
                    assert!(
                        grandchild.spawn_with(options).await.is_err(),
                        "{mode:?}: {other}"
                    );
                }
                runtime.shutdown().await.unwrap();
            }
        });
        std::fs::remove_dir_all(home).unwrap();
    }
}
