use std::{collections::HashSet, io::Write, path::PathBuf, process::ExitCode};

use nanocode::{
    ForkRequest, PromptRequest,
    agent::{
        Agent, TurnControl,
        events::{AGENT_EVENT_PROTOCOL_VERSION, AgentEvent, AgentEventKind},
    },
};
use nanocode_sync::{FutureExt, mpsc, oneshot};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    app,
    cli::{
        AuthModeArg, CacheTtlArg, CyberAccessProgramArg, HarnessArg, RemoteArgs, RpcArgs,
        SessionArgs,
    },
    host::{Host, ModelClients, Result, Route},
    injected_auth::{InjectedAuth, InjectedAuthState},
    prepare,
};

#[derive(Deserialize)]
pub struct RpcRequest {
    pub id: String,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

#[derive(Debug, Serialize)]
struct RpcOkResponse<'a> {
    id: &'a str,
    ok: bool,
    result: Value,
}

#[derive(Debug, Serialize)]
struct RpcErrResponse<'a> {
    id: &'a str,
    ok: bool,
    error: Value,
}

#[derive(Debug, Serialize)]
struct WireEvent<'a, K, P> {
    protocol_version: u32,
    request_id: &'a str,
    seq: u64,
    #[serde(rename = "type")]
    kind: K,
    payload: P,
}

fn redact_diagnostics(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            for (key, field) in fields {
                if let Value::String(text) = field
                    && matches!(
                        key.as_str(),
                        "message" | "error" | "reason" | "detail" | "diagnostic"
                    )
                {
                    *text = nanocode_process::redact_output(std::mem::take(text));
                } else {
                    redact_diagnostics(field);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(redact_diagnostics),
        _ => {}
    }
}

#[derive(Debug, Deserialize)]
pub struct TurnStartParams {
    pub prompt: String,
    #[serde(default)]
    pub input_id: Option<String>,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub instructions: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct TurnSteerParams {
    pub steer_id: String,
    pub text: String,
}

#[derive(Debug, Deserialize)]
pub struct TurnCancelParams {
    pub mode: String,
}

#[derive(Debug, Deserialize, Default)]
pub struct SessionCompactParams {
    #[serde(default)]
    pub instructions: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
pub struct SessionForkParams {
    #[serde(default)]
    pub source_session_id: Option<String>,
}

enum SteerTrack {
    Queued(String),
    Failed(String),
}

struct ActiveTurn {
    turn_id: String,
    control: TurnControl,
    steer_tx: mpsc::UnboundedSender<SteerTrack>,
    done_rx: oneshot::Receiver<()>,
}

struct OpenSession {
    runner: Option<String>,
    injected_auth: Option<InjectedAuth>,
    host: Host,
    agent: Agent,
    model: nanocode::ModelSelection,
    settings: crate::host::TurnSettings,
    route: Route,
    active_turn: Option<ActiveTurn>,
}

#[derive(Clone)]
pub struct Outbound {
    tx: mpsc::UnboundedSender<String>,
}

impl Outbound {
    pub const fn new(tx: mpsc::UnboundedSender<String>) -> Self {
        Self { tx }
    }

    fn send_line(&self, line: String) {
        let line = crate::stream::single_line_json(line.into());
        let _ = self.tx.send(line.into_owned());
    }

    fn ok(&self, id: &str, result: Value) {
        if let Ok(line) = serde_json::to_string(&RpcOkResponse {
            id,
            ok: true,
            result,
        }) {
            self.send_line(line);
        }
    }

    fn err(&self, id: &str, error: impl Into<String>) {
        self.error(
            id,
            Value::String(nanocode_process::redact_output(error.into())),
        );
    }

    fn error(&self, id: &str, error: Value) {
        if let Ok(line) = serde_json::to_string(&RpcErrResponse {
            id,
            ok: false,
            error,
        }) {
            self.send_line(line);
        }
    }

    fn event(&self, request_id: &str, seq: u64, kind: impl Serialize, payload: impl Serialize) {
        if let Ok(line) = serde_json::to_string(&WireEvent {
            protocol_version: AGENT_EVENT_PROTOCOL_VERSION,
            request_id,
            seq,
            kind,
            payload,
        }) {
            self.send_line(line);
        }
    }

    fn agent_event(&self, request_id: &str, seq: u64, event: &AgentEvent) {
        if matches!(
            event.kind,
            AgentEventKind::RunError
                | AgentEventKind::RunFailed
                | AgentEventKind::ModelCallFailed
                | AgentEventKind::ModelWarmupFailed
                | AgentEventKind::ModelCompactionFailed
                | AgentEventKind::ModelAttemptFailed
                | AgentEventKind::ModelAttemptRetrying
                | AgentEventKind::ModelConnectionFailed
        ) {
            let mut payload = serde_json::from_str(event.payload.get())
                .unwrap_or_else(|_| json!({"error":"invalid diagnostic event payload"}));
            redact_diagnostics(&mut payload);
            self.event(request_id, seq, event.kind, payload);
        } else {
            self.event(request_id, seq, event.kind, event.payload.as_ref());
        }
    }
}

mod session;
pub(crate) use session::inherit_root;
use session::{SessionOpenParams, build_session_args};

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

    async fn recv(&mut self) {
        #[cfg(unix)]
        {
            nanocode_sync::select! {
                _ = self.terminate.recv() => {}
                _ = self.interrupt.recv() => {}
                _ = self.hangup.recv() => {}
            }
        }
        #[cfg(not(unix))]
        std::future::pending::<()>().await;
    }
}

pub fn rpc(
    args: RpcArgs,
    remote: RemoteArgs,
    clients: ModelClients,
    telemetry: Option<nanocode_observability::ObservabilityBuilder>,
) -> nanocode_sync::future::BoxFuture<'static, Result<ExitCode>> {
    Box::pin(async move {
        let (in_tx, in_rx) = mpsc::unbounded_channel::<String>();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel::<String>();

        let writer = std::thread::Builder::new()
            .name("nanocode-rpc-stdout".to_owned())
            .spawn(move || {
                let stdout = std::io::stdout();
                let mut lock = stdout.lock();
                while let Some(line) = out_rx.blocking_recv() {
                    if lock.write_all(line.as_bytes()).is_err()
                        || lock.write_all(b"\n").is_err()
                        || lock.flush().is_err()
                    {
                        break;
                    }
                }
                let _ = lock.flush();
            })?;

        std::thread::Builder::new()
            .name("nanocode-rpc-stdin".to_owned())
            .spawn(move || {
                use std::io::BufRead as _;
                let stdin = std::io::stdin();
                let mut reader = stdin.lock();
                let mut line = String::new();
                loop {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) => return,
                        Ok(_) => {
                            let trimmed = line.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            if in_tx.send(trimmed.to_owned()).is_err() {
                                return;
                            }
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => return,
                    }
                }
            })?;

        let mut signals = Signals::listen()?;
        let outbound = Outbound::new(out_tx.clone());
        let outcome = run_loop(
            args,
            remote,
            clients,
            in_rx,
            outbound,
            Some(&mut signals),
            telemetry,
        )
        .await;
        drop(out_tx);
        let _ = nanocode_platform::spawn_blocking(move || {
            let _ = writer.join();
        })
        .await;
        outcome.map(|()| ExitCode::SUCCESS)
    })
}

#[cfg(test)]
pub async fn run_io(
    args: RpcArgs,
    clients: ModelClients,
    lines_rx: mpsc::UnboundedReceiver<String>,
    out_tx: mpsc::UnboundedSender<String>,
) -> Result<()> {
    let outbound = Outbound::new(out_tx);
    run_loop(
        args,
        RemoteArgs::default(),
        clients,
        lines_rx,
        outbound,
        None,
        None,
    )
    .await
}

async fn run_loop(
    args: RpcArgs,
    remote: RemoteArgs,
    base_clients: ModelClients,
    mut lines_rx: mpsc::UnboundedReceiver<String>,
    outbound: Outbound,
    mut signals: Option<&mut Signals>,
    mut telemetry: Option<nanocode_observability::ObservabilityBuilder>,
) -> Result<()> {
    let mut session: Option<OpenSession> = None;
    let mut first_turn_id = None;
    let mut guard = None;
    let mut start_telemetry = |home: &std::path::Path| {
        if let Some(builder) = telemetry.take() {
            let local = builder
                .clone()
                .otlp_directory(home.join("log").join("otel"));
            let installed = crate::install_local(local, home, || builder)?;
            installed.exporter_threads().start();
            guard = Some(installed);
        }
        Ok(())
    };

    loop {
        if let Some(open) = session.as_mut()
            && let Some(active) = open.active_turn.as_mut()
            && active.done_rx.try_recv().is_ok()
        {
            open.active_turn = None;
        }

        let next_line = match signals.as_mut() {
            Some(sig) => nanocode_sync::select! {
                _ = sig.recv() => None,
                line = lines_rx.recv() => line,
            },
            None => lines_rx.recv().await,
        };

        let Some(raw_line) = next_line else {
            break;
        };

        let request: RpcRequest = match serde_json::from_str(&raw_line) {
            Ok(req) => req,
            Err(error) => {
                outbound.err("", format!("invalid JSON request: {error}"));
                continue;
            }
        };

        if let Some(open) = session.as_mut()
            && let Some(active) = open.active_turn.as_mut()
            && active.done_rx.try_recv().is_ok()
        {
            open.active_turn = None;
        }

        let control_target = |idle_error: &str| {
            let Some(open) = session.as_ref() else {
                outbound.err(&request.id, "no session is open");
                return None;
            };
            let Some(active) = open.active_turn.as_ref() else {
                outbound.err(&request.id, idle_error);
                return None;
            };
            let target = match request.params.get("turn_id") {
                Some(id) => id.as_str(),
                None => first_turn_id.as_deref(),
            };
            if target != Some(active.turn_id.as_str()) {
                outbound.err(&request.id, "turn_id must match the active turn");
                return None;
            }
            Some(active)
        };

        match request.method.as_str() {
            "session.open" => {
                if session.is_some() {
                    outbound.err(
                        &request.id,
                        "a session is already open; call session.close first",
                    );
                    continue;
                }
                let selection = match session::runner(&remote, &request.params) {
                    Ok(selection) => selection,
                    Err(error) => {
                        outbound.err(&request.id, error.to_string());
                        continue;
                    }
                };
                let params: SessionOpenParams = match serde_json::from_value(request.params) {
                    Ok(params) => params,
                    Err(error) => {
                        outbound.err(&request.id, format!("invalid session.open params: {error}"));
                        continue;
                    }
                };
                match handle_session_open(
                    &args,
                    selection,
                    &base_clients,
                    params,
                    &mut start_telemetry,
                )
                .await
                {
                    Ok(open) => {
                        let session_id = open.agent.session_id().to_owned();
                        outbound.event(
                            "",
                            0,
                            "session.started",
                            json!({ "session_id": session_id }),
                        );
                        let mut result = json!({ "session_id": session_id });
                        if let Some(name) = &open.runner {
                            result["runner_mode"] = json!("replace");
                            result["runner_name"] = json!(name);
                        }
                        outbound.ok(&request.id, result);
                        session = Some(open);
                    }
                    Err(error) if error.is::<SessionNotFound>() => outbound.error(
                        &request.id,
                        json!({
                            "code": "session_not_found",
                            "message": nanocode_process::redact_output(error.to_string())
                        }),
                    ),
                    Err(error) => outbound.err(&request.id, error.to_string()),
                }
            }
            "session.update_auth_token" => {
                let Some(auth) = session
                    .as_ref()
                    .and_then(|open| open.injected_auth.as_ref())
                else {
                    outbound.err(&request.id, "session was not opened with injected_auth");
                    continue;
                };
                let update = serde_json::from_value(request.params)
                    .map_err(|_| "invalid session.update_auth_token params")
                    .and_then(|state| auth.update(state));
                match update {
                    Ok(()) => outbound.ok(&request.id, json!({ "updated": true })),
                    Err(error) => outbound.err(&request.id, error),
                }
            }
            "turn.start" => {
                let Some(open) = session.as_mut() else {
                    outbound.err(&request.id, "no session is open; call session.open first");
                    continue;
                };
                if open.active_turn.is_some() {
                    outbound.err(&request.id, "a turn is already running on this session");
                    continue;
                }
                let params: TurnStartParams = match serde_json::from_value(request.params) {
                    Ok(params) => params,
                    Err(error) => {
                        outbound.err(&request.id, format!("invalid turn.start params: {error}"));
                        continue;
                    }
                };
                let thinking = match validate_turn(open, &params) {
                    Ok(thinking) => thinking,
                    Err(error) => {
                        outbound.err(&request.id, error.to_string());
                        continue;
                    }
                };
                let durable_id = params
                    .input_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .unwrap_or(&request.id);
                if let Err(error) = open
                    .settings
                    .prepare(&open.host, &open.agent, &open.model, durable_id, thinking)
                    .await
                {
                    outbound.err(&request.id, error.to_string());
                    break;
                }
                let prompt = PromptRequest::new(params.prompt).request_id(durable_id);
                match handle_turn_start(
                    open,
                    &request.id,
                    prompt,
                    params.instructions,
                    outbound.clone(),
                )
                .await
                {
                    Ok(active) => {
                        first_turn_id.get_or_insert_with(|| active.turn_id.clone());
                        let result = json!({ "accepted": true, "turn_id": active.turn_id });
                        open.active_turn = Some(active);
                        outbound.ok(&request.id, result);
                    }
                    Err(error) => {
                        outbound.err(&request.id, error.to_string());
                    }
                }
            }
            "turn.steer" => {
                let Some(active) = control_target("no active turn to steer") else {
                    continue;
                };
                let params: TurnSteerParams = match serde_json::from_value(request.params) {
                    Ok(params) => params,
                    Err(error) => {
                        outbound.err(&request.id, format!("invalid turn.steer params: {error}"));
                        continue;
                    }
                };
                if params.steer_id.trim().is_empty() {
                    outbound.err(&request.id, "steer_id must not be empty");
                    continue;
                }
                if params.text.trim().is_empty() {
                    outbound.err(&request.id, "steer text must not be empty");
                    continue;
                }
                let steer_id = params.steer_id.clone();
                let _ = active.steer_tx.send(SteerTrack::Queued(steer_id.clone()));
                match active
                    .control
                    .steer_with_id(params.steer_id, params.text)
                    .await
                {
                    Ok(()) => {
                        outbound.ok(&request.id, json!({ "queued": true }));
                    }
                    Err(error) => {
                        let _ = active.steer_tx.send(SteerTrack::Failed(steer_id));
                        outbound.err(&request.id, error.to_string());
                    }
                }
            }
            "turn.cancel" => {
                let Some(active) = control_target("no active turn to cancel") else {
                    continue;
                };
                let params: TurnCancelParams = match serde_json::from_value(request.params) {
                    Ok(params) => params,
                    Err(error) => {
                        outbound.err(&request.id, format!("invalid turn.cancel params: {error}"));
                        continue;
                    }
                };
                let res = match params.mode.as_str() {
                    "immediate" => active.control.cancel().await,
                    "after_tools" => active.control.end_after_tools().await,
                    other => {
                        outbound.err(
                            &request.id,
                            format!(
                                "invalid turn.cancel mode {other:?}; expected immediate or after_tools"
                            ),
                        );
                        continue;
                    }
                };
                match res {
                    Ok(()) => outbound.ok(&request.id, json!({ "cancelled": true })),
                    Err(error) => outbound.err(&request.id, error.to_string()),
                }
            }
            "session.compact" => {
                let Some(open) = session.as_mut() else {
                    outbound.err(&request.id, "no session is open");
                    continue;
                };
                if open.active_turn.is_some() {
                    outbound.err(&request.id, "cannot compact while a turn is active");
                    continue;
                }
                let params: SessionCompactParams = if request.params.is_null() {
                    SessionCompactParams::default()
                } else {
                    match serde_json::from_value(request.params) {
                        Ok(params) => params,
                        Err(error) => {
                            outbound.err(
                                &request.id,
                                format!("invalid session.compact params: {error}"),
                            );
                            continue;
                        }
                    }
                };
                let result: Result<_> = async {
                    if let Some(instructions) = params
                        .instructions
                        .as_deref()
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                    {
                        open.agent.append_developer_message(instructions).await?;
                    }
                    Ok(open.agent.compact_with_result().await?)
                }
                .await;
                match result {
                    Ok(compaction) => {
                        let mut payload = compaction
                            .as_ref()
                            .map_or_else(|| json!({}), |result| json!(result.content));
                        payload["session_id"] = json!(open.agent.session_id());
                        payload["compacted"] = Value::Bool(compaction.is_some());
                        payload["model"] = json!(open.model.as_str());
                        if let Some(compaction) = compaction {
                            let usage = compaction.usage;
                            payload["usage"] = json!({
                                "input_tokens": usage.input_tokens(),
                                "output_tokens": usage.output_tokens(),
                                "cache_read_input_tokens": usage.cached_input_tokens(),
                                "cache_creation_input_tokens": usage.cache_write_input_tokens(),
                            });
                            payload["cost_usd"] =
                                json!(usage.estimated_cost().map(|cost| cost.amount().as_f64()));
                        }
                        outbound.ok(&request.id, payload);
                    }
                    Err(error) => outbound.err(&request.id, error.to_string()),
                }
            }
            "session.fork" => {
                let Some(open) = session.as_mut() else {
                    outbound.err(&request.id, "no session is open");
                    continue;
                };
                if open.active_turn.is_some() {
                    outbound.err(&request.id, "cannot fork while a turn is active");
                    continue;
                }
                let params: SessionForkParams = if request.params.is_null() {
                    SessionForkParams::default()
                } else {
                    match serde_json::from_value(request.params) {
                        Ok(params) => params,
                        Err(error) => {
                            outbound
                                .err(&request.id, format!("invalid session.fork params: {error}"));
                            continue;
                        }
                    }
                };
                match handle_session_fork(open, params).await {
                    Ok(new_session_id) => {
                        outbound.ok(&request.id, json!({ "session_id": new_session_id }));
                    }
                    Err(error) => {
                        outbound.err(&request.id, error.to_string());
                    }
                }
            }
            "session.close" => {
                #[derive(Deserialize, Default)]
                #[serde(default, deny_unknown_fields)]
                struct Close {
                    retire_pyrepl: bool,
                }
                let close = match serde_json::from_value::<Option<Close>>(request.params) {
                    Ok(params) => params.unwrap_or_default(),
                    Err(error) => {
                        outbound.err(
                            &request.id,
                            format!("invalid session.close params: {error}"),
                        );
                        continue;
                    }
                };
                if let Some(open) = session.take() {
                    let id = open.agent.session_id().to_owned();
                    let local = open.runner.is_none();
                    if let Err(error) = shutdown_session(open).await {
                        outbound.err(&request.id, error.to_string());
                        return Err(error);
                    }
                    if local
                        && close.retire_pyrepl
                        && let Err(error) = nanocode::code_mode::pyrepl::retire_lease(&id)
                    {
                        outbound.err(&request.id, error);
                        return Ok(());
                    }
                }
                outbound.ok(&request.id, json!({ "closed": true }));
                return Ok(());
            }
            other => {
                outbound.err(&request.id, format!("unknown RPC method {other:?}"));
            }
        }
    }

    if let Some(open) = session.take() {
        shutdown_session(open).await?;
    }
    Ok(())
}

#[derive(Debug)]
struct SessionNotFound(String);

impl std::fmt::Display for SessionNotFound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "session not found: {}", self.0)
    }
}

impl std::error::Error for SessionNotFound {}

async fn handle_session_open(
    rpc_args: &RpcArgs,
    mut remote: RemoteArgs,
    base_clients: &ModelClients,
    params: SessionOpenParams,
    start_telemetry: &mut (dyn FnMut(&std::path::Path) -> Result<()> + Send),
) -> Result<OpenSession> {
    crate::register_pass_env(rpc_args.pass_env.iter().chain(&params.pass_env));
    let (mut session_args, auth_mode) = build_session_args(rpc_args, &params)?;
    let expected_name = remote.runner_name.take();
    session_args.remote = remote;
    let mut settings = params.settings;
    if rpc_args.no_subagents {
        settings.no_subagents = Some(true);
    }
    nanocode_home::set_session_settings(settings);
    let home = crate::host::home_dir(session_args.home.as_deref())?;
    if let Some(id) = &session_args.resume {
        let home = home.clone();
        let session = id.clone();
        if !nanocode_platform::spawn_blocking(move || {
            nanocode_store_sqlite::has_session(&home, &session)
        })
        .await??
        {
            return Err(SessionNotFound(id.clone()).into());
        }
    }
    let clients = if session_args.remote.connect_once
        || nanocode_home::session_settings().load_user_settings == Some(false)
    {
        base_clients.clone()
    } else {
        crate::mcp_config::apply(base_clients.clone(), &home)?
    };
    start_telemetry(&home)?;
    let injected_auth = params
        .injected_auth
        .map(|state| {
            let harness = session_args
                .harness
                .ok_or("missing injected_auth harness")?;
            InjectedAuth::new(harness, state)
        })
        .transpose()?;
    let clients = if auth_mode == AuthModeArg::Auto
        && injected_auth.is_none()
        && session_args.account.is_none()
        && session_args.harness != Some(HarnessArg::Pi)
    {
        crate::custom_endpoint::apply(clients, false).and_then(crate::opencode_go::apply)?
    } else {
        clients
    };

    let prepared = prepare::prepare(
        &session_args,
        clients,
        &mut |_| Ok(()),
        true,
        injected_auth.clone(),
    )
    .boxed()
    .await?;

    let mut runner_events = prepared.runner_events;
    nanocode_platform::spawn_task(async move { while runner_events.recv().await.is_some() {} });

    let host = prepared.host;
    let runner = if session_args.remote.connect_once {
        Some(session::connected_hand(&host, expected_name.as_deref())?)
    } else {
        None
    };
    let resume_id = session_args.resume.clone();
    let (agent, events) = match resume_id {
        Some(id) if host.config.gates.is_some() => {
            let (agent, events) = host
                .reopen_gates(&id, &prepared.model, prepared.thinking, prepared.route)
                .boxed()
                .await?;
            app::apply_tier(&agent, &prepared.model, prepared.tier).await?;
            (agent, events)
        }
        Some(id) => {
            let ready = app::open_session(&host, &id, Some(prepared.thinking), Some(prepared.tier))
                .boxed()
                .await?;
            (ready.agent, ready.events)
        }
        None => {
            let (agent, events) = host
                .start(&prepared.model, prepared.thinking, prepared.route)
                .boxed()
                .await?;
            app::apply_tier(&agent, &prepared.model, prepared.tier).await?;
            if let Some(gates) = &host.config.gates {
                gates.facts().log(agent.session_id()).claim().await?;
            }
            (agent, events)
        }
    };
    drop(events);
    if let Some(limit) = params.auto_compact_token_limit {
        agent.set_auto_compact_token_limit(Some(limit)).await?;
    }
    if let Some(name) = &runner {
        session::connected_hand(&host, Some(name))?;
    }
    Ok(OpenSession {
        runner,
        injected_auth,
        host,
        agent,
        model: prepared.model,
        settings: crate::host::TurnSettings {
            thinking: prepared.thinking,
            tier: prepared.tier,
            auto_compact_token_limit: params.auto_compact_token_limit,
        },
        route: prepared.route,
        active_turn: None,
    })
}

fn validate_turn(
    open: &OpenSession,
    params: &TurnStartParams,
) -> Result<Option<nanocode::Thinking>> {
    if params.prompt.trim().is_empty() {
        return Err("turn.start requires a non-empty prompt".into());
    }
    let thinking = params
        .thinking
        .as_deref()
        .map(crate::host::parse_thinking)
        .transpose()?;
    if let Some(thinking) = thinking {
        open.model
            .capabilities(nanocode::ModelTransport::Native)
            .check_thinking(thinking)?;
    }
    Ok(thinking)
}

async fn handle_turn_start(
    open: &mut OpenSession,
    turn_req_id: &str,
    prompt: PromptRequest,
    instructions: Option<String>,
    outbound: Outbound,
) -> Result<ActiveTurn> {
    if let Some(instructions) = instructions
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        open.agent.append_developer_message(instructions).await?;
    }
    let mut turn = open.agent.prompt(prompt).await?;
    if let Err(error) = open.agent.acknowledge().await {
        let _ = turn.control().cancel().await;
        let _ = turn.result().await;
        return Err(error.into());
    }

    let control = turn.control();
    let (steer_tx, mut steer_rx) = mpsc::unbounded_channel::<SteerTrack>();
    let (done_tx, done_rx) = oneshot::channel::<()>();
    let req_id = turn_req_id.to_owned();

    nanocode_platform::spawn_task(async move {
        let mut seq: u64 = 0;
        let mut pending_steers: Vec<String> = Vec::new();
        let mut consumed_steers: HashSet<String> = HashSet::new();
        let mut terminal_event: Option<AgentEvent> = None;

        let drain_steers = |rx: &mut mpsc::UnboundedReceiver<SteerTrack>,
                            pending: &mut Vec<String>,
                            consumed: &HashSet<String>| {
            while let Ok(item) = rx.try_recv() {
                match item {
                    SteerTrack::Queued(id) => {
                        if !consumed.contains(&id) && !pending.contains(&id) {
                            pending.push(id);
                        }
                    }
                    SteerTrack::Failed(id) => {
                        pending.retain(|existing| existing != &id);
                    }
                }
            }
        };

        while let Some(timed) = turn.events.recv_timed().await {
            drain_steers(&mut steer_rx, &mut pending_steers, &consumed_steers);
            let event = timed.event;
            if event.kind.is_terminal() {
                terminal_event = Some(event);
                continue;
            }
            seq = seq.saturating_add(1);
            outbound.agent_event(&req_id, seq, &event);
            if event.kind == AgentEventKind::RunSteered
                && let Ok(payload) = serde_json::from_str::<Value>(event.payload.get())
                && let Some(steer_id) = payload
                    .get("message_id")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty())
                && consumed_steers.insert(steer_id.to_owned())
            {
                pending_steers.retain(|existing| existing != steer_id);
                seq = seq.saturating_add(1);
                outbound.event(
                    &req_id,
                    seq,
                    "steer.consumed",
                    json!({
                        "steer_id": steer_id,
                        "recorded": true,
                    }),
                );
            }
        }

        let outcome = turn.await;
        drain_steers(&mut steer_rx, &mut pending_steers, &consumed_steers);

        for steer_id in pending_steers {
            if consumed_steers.insert(steer_id.clone()) {
                seq = seq.saturating_add(1);
                outbound.event(
                    &req_id,
                    seq,
                    "steer.consumed",
                    json!({
                        "steer_id": steer_id,
                        "recorded": false,
                    }),
                );
            }
        }

        let _ = done_tx.send(());

        seq = seq.saturating_add(1);
        if let Some(event) = terminal_event
            && (outcome.is_ok() || event.kind == AgentEventKind::RunFailed)
        {
            outbound.agent_event(&req_id, seq, &event);
        } else {
            match outcome {
                Ok(result) => {
                    outbound.event(
                        &req_id,
                        seq,
                        "run.completed",
                        json!({
                            "status": "completed",
                            "final_message": result.final_message(),
                        }),
                    );
                }
                Err(
                    nanocode::NanocodeError::TurnCancelled | nanocode::NanocodeError::TurnStopped,
                ) => {
                    outbound.event(
                        &req_id,
                        seq,
                        "run.failed",
                        json!({
                            "status": "cancelled",
                            "error": "turn cancelled",
                        }),
                    );
                }
                Err(error) => {
                    outbound.event(
                        &req_id,
                        seq,
                        "run.failed",
                        json!({
                            "status": "failed",
                            "error": nanocode_process::redact_output(error.to_string()),
                        }),
                    );
                }
            }
        }
    });

    Ok(ActiveTurn {
        turn_id: nanocode_platform::uuid_v4().to_string(),
        control,
        steer_tx,
        done_rx,
    })
}

async fn handle_session_fork(open: &OpenSession, params: SessionForkParams) -> Result<String> {
    let target = params
        .source_session_id
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());

    let (forked, events) = match target {
        None => open.agent.fork(ForkRequest::latest()).await?,
        Some(source_id) if source_id == open.agent.session_id() => {
            open.agent.fork(ForkRequest::latest()).await?
        }
        Some(source_id) => {
            let (source_agent, source_events) = if open.host.config.gates.is_some() {
                let (agent, events) = open
                    .host
                    .reopen_gates(source_id, &open.model, open.settings.thinking, open.route)
                    .boxed()
                    .await?;
                app::apply_tier(&agent, &open.model, open.settings.tier).await?;
                (agent, events)
            } else {
                let ready = app::open_session(
                    &open.host,
                    source_id,
                    Some(open.settings.thinking),
                    Some(open.settings.tier),
                )
                .boxed()
                .await?;
                (ready.agent, ready.events)
            };
            drop(source_events);
            let forked = source_agent.fork(ForkRequest::latest()).await;
            let _ = source_agent.flush().await;
            let _ = source_agent.shutdown().await;
            forked?
        }
    };
    drop(events);
    let new_id = forked.session_id().to_owned();
    forked.flush().await?;
    if let Some(gates) = &open.host.config.gates {
        gates.facts().log(&new_id).ack().await?;
    }
    let _ = forked.shutdown().await;
    Ok(new_id)
}

async fn shutdown_session(mut open: OpenSession) -> Result<()> {
    if let Some(active) = open.active_turn.take() {
        let _ = active.control.cancel().await;
        let _ = active.done_rx.await;
    }
    let flushed = open.agent.flush().await;
    let agent_shutdown = open.agent.shutdown().await;
    let runtime_shutdown = open.host.runtime.shutdown().await;
    flushed?;
    agent_shutdown?;
    runtime_shutdown?;
    Ok(())
}

#[cfg(test)]
mod tests;
