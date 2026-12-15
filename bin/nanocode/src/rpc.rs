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
    cli::{AuthModeArg, CacheTtlArg, CyberAccessProgramArg, HarnessArg, RpcArgs, SessionArgs},
    host::{Host, ModelClients, Result, Route},
    prepare,
};

#[derive(Debug, Deserialize)]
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
    error: String,
}

#[derive(Debug, Serialize)]
struct WireEvent<'a> {
    protocol_version: u32,
    request_id: &'a str,
    seq: u64,
    #[serde(rename = "type")]
    kind: &'a str,
    payload: Value,
}

#[derive(Debug, Serialize)]
struct RawWireEvent<'a> {
    protocol_version: u32,
    request_id: &'a str,
    seq: u64,
    #[serde(rename = "type")]
    kind: AgentEventKind,
    payload: &'a serde_json::value::RawValue,
}

#[derive(Debug, Deserialize)]
pub struct SessionOpenParams {
    pub harness: String,
    pub model: String,
    #[serde(default)]
    pub thinking: Option<String>,
    #[serde(default)]
    pub tier: Option<String>,
    #[serde(default)]
    pub cyber_access_program: Option<String>,
    #[serde(default)]
    pub cache_ttl: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub auth_mode: Option<String>,
    #[serde(default)]
    pub account: Option<String>,
    pub cwd: String,
    #[serde(default)]
    pub resume_session_id: Option<String>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub instructions_file: Option<String>,
    #[serde(default)]
    pub context_window: Option<u64>,
    #[serde(default)]
    pub no_subagents: Option<bool>,
    #[serde(default)]
    pub finish_check: Option<bool>,
    #[serde(default)]
    pub pass_env: Vec<String>,
    #[serde(default)]
    pub pre_tool_hook: Option<String>,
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
    control: TurnControl,
    steer_tx: mpsc::UnboundedSender<SteerTrack>,
    done_rx: oneshot::Receiver<()>,
}

struct OpenSession {
    host: Host,
    agent: Agent,
    model: nanocode::ModelSelection,
    thinking: nanocode::Thinking,
    tier: nanocode::ServiceTier,
    route: Route,
    active_turn: Option<ActiveTurn>,
}

#[derive(Clone)]
pub struct Outbound {
    tx: mpsc::UnboundedSender<String>,
}

impl Outbound {
    pub fn new(tx: mpsc::UnboundedSender<String>) -> Self {
        Self { tx }
    }

    fn send_line(&self, line: String) {
        let _ = self.tx.send(line);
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
        if let Ok(line) = serde_json::to_string(&RpcErrResponse {
            id,
            ok: false,
            error: error.into(),
        }) {
            self.send_line(line);
        }
    }

    fn event(&self, request_id: &str, seq: u64, kind: &str, payload: Value) {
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
        if let Ok(line) = serde_json::to_string(&RawWireEvent {
            protocol_version: AGENT_EVENT_PROTOCOL_VERSION,
            request_id,
            seq,
            kind: event.kind,
            payload: &event.payload,
        }) {
            self.send_line(line);
        }
    }
}

pub fn parse_auth_mode(value: Option<&str>) -> std::result::Result<AuthModeArg, String> {
    match value.map(str::trim).filter(|value| !value.is_empty()) {
        None | Some("auto") => Ok(AuthModeArg::Auto),
        Some("plan") => Ok(AuthModeArg::Plan),
        Some("api-key" | "api_key") => Ok(AuthModeArg::ApiKey),
        Some(other) => Err(format!(
            "unknown auth_mode {other:?}; expected auto, plan, or api-key"
        )),
    }
}

pub fn build_session_args(
    rpc_args: &RpcArgs,
    params: &SessionOpenParams,
) -> std::result::Result<(SessionArgs, AuthModeArg), String> {
    let harness = HarnessArg::named(&params.harness).ok_or_else(|| {
        format!(
            "unknown harness {:?}; expected claude, codex, antigravity, or pi",
            params.harness
        )
    })?;
    if params.model.trim().is_empty() {
        return Err("session.open requires a non-empty model".to_owned());
    }
    if params.cwd.trim().is_empty() {
        return Err("session.open requires a non-empty cwd".to_owned());
    }
    if params.instructions.is_some() && params.instructions_file.is_some() {
        return Err(
            "session.open accepts either instructions or instructions_file, not both".to_owned(),
        );
    }
    let auth_mode = parse_auth_mode(params.auth_mode.as_deref())?;
    let cyber_access_program = params
        .cyber_access_program
        .as_deref()
        .map(CyberAccessProgramArg::parse)
        .transpose()?;
    let cache_ttl = match params.cache_ttl.as_deref() {
        Some(value) => Some(CacheTtlArg::parse(value)?),
        None if harness == HarnessArg::Claude => Some(CacheTtlArg::OneHour),
        None => None,
    };

    let mut pass_env = rpc_args.pass_env.clone();
    for var in &params.pass_env {
        let trimmed = var.trim();
        if !trimmed.is_empty() && !pass_env.iter().any(|existing| existing == trimmed) {
            pass_env.push(trimmed.to_owned());
        }
    }
    let pre_tool_hook = params
        .pre_tool_hook
        .clone()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| rpc_args.pre_tool_hook.clone());

    let mut args = SessionArgs {
        harness: Some(harness),
        model: Some(params.model.clone()),
        thinking: params.thinking.clone(),
        tier: params.tier.clone(),
        cyber_access_program,
        cache_ttl,
        pi_provider: params.provider.clone(),
        pi_base_url: params.base_url.clone(),
        workspace: Some(PathBuf::from(&params.cwd)),
        home: rpc_args.home.clone(),
        resume: params
            .resume_session_id
            .clone()
            .filter(|value| !value.trim().is_empty()),
        system_prompt: params.instructions.clone(),
        system_prompt_file: params.instructions_file.as_ref().map(PathBuf::from),
        context_window: params.context_window,
        no_subagents: params.no_subagents.unwrap_or(false),
        skip_finish_check: !params.finish_check.unwrap_or(false),
        pass_env,
        pre_tool_hook,
        auth_mode: Some(auth_mode),
        account: params
            .account
            .clone()
            .filter(|value| !value.trim().is_empty()),
        ..SessionArgs::default()
    };
    let _ = rpc_args.no_tempo_tools;
    args.gateway.no_tempo_tools = true;
    Ok((args, auth_mode))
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
    clients: ModelClients,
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
        let outcome = run_loop(args, clients, in_rx, outbound, Some(&mut signals)).await;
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
    run_loop(args, clients, lines_rx, outbound, None).await
}

async fn run_loop(
    args: RpcArgs,
    base_clients: ModelClients,
    mut lines_rx: mpsc::UnboundedReceiver<String>,
    outbound: Outbound,
    mut signals: Option<&mut Signals>,
) -> Result<()> {
    let mut session: Option<OpenSession> = None;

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

        match request.method.as_str() {
            "session.open" => {
                if session.is_some() {
                    outbound.err(
                        &request.id,
                        "a session is already open; call session.close first",
                    );
                    continue;
                }
                let params: SessionOpenParams = match serde_json::from_value(request.params) {
                    Ok(params) => params,
                    Err(error) => {
                        outbound.err(&request.id, format!("invalid session.open params: {error}"));
                        continue;
                    }
                };
                match handle_session_open(&args, &base_clients, params, &outbound).await {
                    Ok(open) => {
                        let session_id = open.agent.session_id().to_owned();
                        outbound.event(
                            "",
                            0,
                            "session.started",
                            json!({ "session_id": session_id }),
                        );
                        outbound.ok(&request.id, json!({ "session_id": session_id }));
                        session = Some(open);
                    }
                    Err(error) => {
                        outbound.err(&request.id, error.to_string());
                    }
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
                match handle_turn_start(open, &request.id, params, outbound.clone()).await {
                    Ok(active) => {
                        open.active_turn = Some(active);
                        outbound.ok(&request.id, json!({ "accepted": true }));
                    }
                    Err(error) => {
                        outbound.err(&request.id, error.to_string());
                    }
                }
            }
            "turn.steer" => {
                let Some(open) = session.as_mut() else {
                    outbound.err(&request.id, "no session is open");
                    continue;
                };
                let Some(active) = open.active_turn.as_ref() else {
                    outbound.err(&request.id, "no active turn to steer");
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
                let Some(open) = session.as_mut() else {
                    outbound.err(&request.id, "no session is open");
                    continue;
                };
                let Some(active) = open.active_turn.as_ref() else {
                    outbound.err(&request.id, "no active turn to cancel");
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
                let result: Result<()> = async {
                    if let Some(instructions) = params
                        .instructions
                        .as_deref()
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                    {
                        open.agent.append_developer_message(instructions).await?;
                    }
                    open.agent.compact().await?;
                    Ok(())
                }
                .await;
                match result {
                    Ok(()) => outbound.ok(&request.id, json!({ "compacted": true })),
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
                if let Some(open) = session.take() {
                    shutdown_session(open).await?;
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

async fn handle_session_open(
    rpc_args: &RpcArgs,
    base_clients: &ModelClients,
    params: SessionOpenParams,
    _outbound: &Outbound,
) -> Result<OpenSession> {
    let (session_args, auth_mode) = build_session_args(rpc_args, &params)?;
    let clients = if auth_mode == AuthModeArg::Auto && session_args.harness != Some(HarnessArg::Pi)
    {
        crate::custom_endpoint::apply(base_clients.clone(), false)
            .and_then(crate::opencode_go::apply)?
    } else {
        base_clients.clone()
    };

    let prepared = prepare(&session_args, clients, &mut |_| Ok(()), true)
        .boxed()
        .await?;

    let mut runner_events = prepared.runner_events;
    nanocode_platform::spawn_task(async move { while runner_events.recv().await.is_some() {} });

    let host = prepared.host;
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
            (agent, events)
        }
    };
    drop(events);
    Ok(OpenSession {
        host,
        agent,
        model: prepared.model,
        thinking: prepared.thinking,
        tier: prepared.tier,
        route: prepared.route,
        active_turn: None,
    })
}

async fn handle_turn_start(
    open: &mut OpenSession,
    turn_req_id: &str,
    params: TurnStartParams,
    outbound: Outbound,
) -> Result<ActiveTurn> {
    if params.prompt.trim().is_empty() {
        return Err("turn.start requires a non-empty prompt".into());
    }
    if let Some(thinking_str) = params.thinking.as_deref() {
        let thinking = crate::host::parse_thinking(thinking_str)?;
        open.model
            .capabilities(nanocode::ModelTransport::Native)
            .check_thinking(thinking)?;
        open.agent.set_thinking(thinking).await?;
        open.thinking = thinking;
    }
    if let Some(instructions) = params
        .instructions
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        open.agent.append_developer_message(instructions).await?;
    }
    let durable_req_id = params
        .input_id
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(turn_req_id);
    let mut turn = open
        .agent
        .prompt(PromptRequest::new(params.prompt).request_id(durable_req_id))
        .await?;
    open.agent.acknowledge().await?;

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
            {
                if consumed_steers.insert(steer_id.to_owned()) {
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

        if let Some(event) = terminal_event {
            seq = seq.saturating_add(1);
            outbound.agent_event(&req_id, seq, &event);
        } else {
            seq = seq.saturating_add(1);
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
                            "error": error.to_string(),
                        }),
                    );
                }
            }
        }
    });

    Ok(ActiveTurn {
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
                    .reopen_gates(source_id, &open.model, open.thinking, open.route)
                    .boxed()
                    .await?;
                app::apply_tier(&agent, &open.model, open.tier).await?;
                (agent, events)
            } else {
                let ready =
                    app::open_session(&open.host, source_id, Some(open.thinking), Some(open.tier))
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
    let _ = forked.shutdown().await;
    Ok(new_id)
}

async fn shutdown_session(mut open: OpenSession) -> Result<()> {
    if let Some(active) = open.active_turn.take() {
        let _ = active.control.cancel().await;
        let _ = nanocode_platform::timeout(std::time::Duration::from_secs(5), active.done_rx).await;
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
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "nanocode-rpc-{label}-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn rpc_session_open_enforces_zdr_and_handles_compact_fork_close() {
        let home = temp_dir("home");
        let work = temp_dir("work");
        let runtime = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");

        let rpc_args = RpcArgs {
            home: Some(home.clone()),
            no_tempo_tools: true,
            pre_tool_hook: None,
            pass_env: Vec::new(),
        };

        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();

        // 1. ZDR api-key refusal on antigravity
        in_tx
            .send(
                json!({
                    "id": "req-zdr-agy",
                    "method": "session.open",
                    "params": {
                        "harness": "antigravity",
                        "model": "gemini-4-neon",
                        "auth_mode": "api-key",
                        "cwd": work.to_str().unwrap()
                    }
                })
                .to_string(),
            )
            .unwrap();

        // 2. ZDR api-key refusal on custom base_url
        in_tx
            .send(
                json!({
                    "id": "req-zdr-url",
                    "method": "session.open",
                    "params": {
                        "harness": "claude",
                        "model": "claude-sonnet-4-6",
                        "auth_mode": "api-key",
                        "base_url": "https://proxy.example.com",
                        "cwd": work.to_str().unwrap()
                    }
                })
                .to_string(),
            )
            .unwrap();

        // 3. Plan mode refusal when no Claude login exists in home
        in_tx
            .send(
                json!({
                    "id": "req-plan-missing",
                    "method": "session.open",
                    "params": {
                        "harness": "claude",
                        "model": "claude-sonnet-4-6",
                        "auth_mode": "plan",
                        "cwd": work.to_str().unwrap()
                    }
                })
                .to_string(),
            )
            .unwrap();

        // 4. Open valid session in auto mode with Claude + default 1h cache_ttl
        in_tx
            .send(
                json!({
                    "id": "req-open",
                    "method": "session.open",
                    "params": {
                        "harness": "claude",
                        "model": "claude-sonnet-4-6",
                        "thinking": "medium",
                        "auth_mode": "auto",
                        "cwd": work.to_str().unwrap(),
                        "no_subagents": true
                    }
                })
                .to_string(),
            )
            .unwrap();

        // 5. turn.steer without active turn -> error
        in_tx
            .send(
                json!({
                    "id": "req-steer-idle",
                    "method": "turn.steer",
                    "params": { "steer_id": "s1", "text": "hello" }
                })
                .to_string(),
            )
            .unwrap();

        // 6. turn.cancel without active turn -> error
        in_tx
            .send(
                json!({
                    "id": "req-cancel-idle",
                    "method": "turn.cancel",
                    "params": { "mode": "immediate" }
                })
                .to_string(),
            )
            .unwrap();

        // 7. session.fork on open GateLog session -> returns new durable session ID
        in_tx
            .send(
                json!({
                    "id": "req-fork",
                    "method": "session.fork",
                    "params": {}
                })
                .to_string(),
            )
            .unwrap();

        // 8. session.close -> flushes GateLog and exits cleanly
        in_tx
            .send(
                json!({
                    "id": "req-close",
                    "method": "session.close",
                    "params": {}
                })
                .to_string(),
            )
            .unwrap();

        drop(in_tx);

        runtime
            .block_on(run_io(rpc_args, ModelClients::default(), in_rx, out_tx))
            .expect("rpc loop should complete cleanly");

        let mut messages = Vec::new();
        while let Ok(line) = out_rx.try_recv() {
            messages.push(serde_json::from_str::<Value>(&line).expect("valid JSONL line"));
        }

        let by_id = |id: &str| -> &Value {
            messages
                .iter()
                .find(|msg| msg.get("id").and_then(Value::as_str) == Some(id))
                .unwrap_or_else(|| panic!("missing response for {id}; all={messages:?}"))
        };

        assert_eq!(by_id("req-zdr-agy")["ok"], false);
        assert_eq!(by_id("req-zdr-url")["ok"], false);
        assert!(
            by_id("req-zdr-url")["error"]
                .as_str()
                .unwrap()
                .contains("base_url")
        );
        assert_eq!(by_id("req-plan-missing")["ok"], false);

        let started = messages
            .iter()
            .find(|msg| msg.get("type").and_then(Value::as_str) == Some("session.started"))
            .expect("session.started event");
        assert_eq!(started["protocol_version"], 1);
        let opened_id = by_id("req-open")["result"]["session_id"]
            .as_str()
            .expect("session_id");
        assert_eq!(started["payload"]["session_id"], opened_id);
        assert_eq!(by_id("req-open")["ok"], true);

        assert_eq!(by_id("req-steer-idle")["ok"], false);
        assert_eq!(by_id("req-cancel-idle")["ok"], false);

        let fork_resp = by_id("req-fork");
        assert_eq!(fork_resp["ok"], false);
        assert!(fork_resp["error"].as_str().unwrap().contains("boundary"));

        assert_eq!(by_id("req-close")["ok"], true);
        assert_eq!(by_id("req-close")["result"]["closed"], true);
        assert!(home.join("gates.sqlite").exists());

        let _ = std::fs::remove_dir_all(&home);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn build_session_args_wires_claude_1h_default_and_codex_daybreak_and_pi_endpoint() {
        let rpc_args = RpcArgs {
            home: Some(PathBuf::from("/tmp/h")),
            no_tempo_tools: true,
            pre_tool_hook: Some("/hook.py".to_owned()),
            pass_env: vec!["BASE_SECRET".to_owned()],
        };

        let claude_params: SessionOpenParams = serde_json::from_value(json!({
            "harness": "claude",
            "model": "claude-sonnet-4-6",
            "cwd": "/tmp",
            "pass_env": ["EXTRA_SECRET"]
        }))
        .unwrap();
        let (claude_args, mode) = build_session_args(&rpc_args, &claude_params).unwrap();
        assert_eq!(mode, AuthModeArg::Auto);
        assert_eq!(claude_args.cache_ttl, Some(CacheTtlArg::OneHour));
        assert_eq!(claude_args.pass_env, vec!["BASE_SECRET", "EXTRA_SECRET"]);
        assert_eq!(claude_args.pre_tool_hook.as_deref(), Some("/hook.py"));
        assert!(claude_args.gateway.no_tempo_tools);

        let claude_5m: SessionOpenParams = serde_json::from_value(json!({
            "harness": "claude",
            "model": "claude-sonnet-4-6",
            "cache_ttl": "5m",
            "cwd": "/tmp"
        }))
        .unwrap();
        let (claude_5m_args, _) = build_session_args(&rpc_args, &claude_5m).unwrap();
        assert_eq!(claude_5m_args.cache_ttl, Some(CacheTtlArg::FiveMinutes));

        let codex_params: SessionOpenParams = serde_json::from_value(json!({
            "harness": "codex",
            "model": "gpt-6-astra",
            "tier": "ultrafast",
            "cyber_access_program": "daybreak_red",
            "cwd": "/tmp"
        }))
        .unwrap();
        let (codex_args, _) = build_session_args(&rpc_args, &codex_params).unwrap();
        assert_eq!(codex_args.tier.as_deref(), Some("ultrafast"));
        assert_eq!(
            codex_args.cyber_access_program,
            Some(CyberAccessProgramArg::DaybreakRed)
        );

        let pi_params: SessionOpenParams = serde_json::from_value(json!({
            "harness": "pi",
            "model": "deepseek/deepseek-r1",
            "provider": "sparks",
            "base_url": "http://127.0.0.1:8000/v1",
            "cwd": "/tmp"
        }))
        .unwrap();
        let (pi_args, _) = build_session_args(&rpc_args, &pi_params).unwrap();
        assert_eq!(pi_args.pi_provider.as_deref(), Some("sparks"));
        assert_eq!(
            pi_args.pi_base_url.as_deref(),
            Some("http://127.0.0.1:8000/v1")
        );
    }

    #[derive(Clone)]
    struct MockClaudeLayer {
        mode: std::sync::Arc<std::sync::atomic::AtomicU8>,
    }

    impl nanocode::http::Layer for MockClaudeLayer {
        fn send<'a>(
            &'a self,
            _request: nanocode::http::Request,
            _next: nanocode::http::Next<'a>,
        ) -> nanocode::http::BoxFuture<
            'a,
            std::result::Result<nanocode::http::Response, nanocode::http::Error>,
        > {
            let mode = self.mode.load(std::sync::atomic::Ordering::Acquire);
            Box::pin(async move {
                use nanocode_http::header::{HeaderMap, HeaderName, HeaderValue};
                let mut headers = HeaderMap::new();
                headers.insert(
                    HeaderName::from_static("content-type"),
                    HeaderValue::from_static("text/event-stream"),
                );
                headers.insert(
                    HeaderName::from_static("anthropic-ratelimit-unified-status"),
                    HeaderValue::from_static(if mode == 1 { "rejected" } else { "allowed" }),
                );
                headers.insert(
                    HeaderName::from_static("anthropic-ratelimit-unified-5h-utilization"),
                    HeaderValue::from_static(if mode == 1 { "1.0" } else { "0.25" }),
                );
                headers.insert(
                    HeaderName::from_static("anthropic-ratelimit-unified-5h-reset"),
                    HeaderValue::from_static("1797400000"),
                );
                headers.insert(
                    HeaderName::from_static("anthropic-ratelimit-unified-5h-status"),
                    HeaderValue::from_static(if mode == 1 { "rejected" } else { "allowed" }),
                );

                if mode == 1 {
                    headers.insert(
                        HeaderName::from_static("x-should-retry"),
                        HeaderValue::from_static("false"),
                    );
                    let body_bytes = br#"{"type":"error","error":{"type":"rate_limit_error","message":"rate limited"}}"#.to_vec();
                    let body = Box::pin(nanocode_sync::stream::once(async move { Ok(body_bytes) }));
                    return Ok(nanocode::http::Response::new(
                        nanocode_http::StatusCode::TOO_MANY_REQUESTS,
                        headers,
                        body,
                    ));
                }

                let sse = concat!(
                    "event: message_start\n",
                    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_rpc_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-sonnet-4-6\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n",
                    "event: content_block_start\n",
                    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                    "event: content_block_delta\n",
                    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello from RPC!\"}}\n\n",
                    "event: content_block_stop\n",
                    "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                    "event: message_delta\n",
                    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":4}}\n\n",
                    "event: message_stop\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )
                .as_bytes()
                .to_vec();
                if mode == 2 {
                    let body = Box::pin(nanocode_sync::stream::once(async move {
                        nanocode_platform::sleep(std::time::Duration::from_millis(80)).await;
                        Ok(sse)
                    }));
                    return Ok(nanocode::http::Response::new(
                        nanocode_http::StatusCode::OK,
                        headers,
                        body,
                    ));
                }
                let body = Box::pin(nanocode_sync::stream::once(async move { Ok(sse) }));
                Ok(nanocode::http::Response::new(
                    nanocode_http::StatusCode::OK,
                    headers,
                    body,
                ))
            })
        }
    }

    #[test]
    fn rpc_streams_events_rate_limits_steer_unconsumed_and_cancel() {
        let home = temp_dir("stream-home");
        let work = temp_dir("stream-work");
        let runtime = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");

        let mode = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0));
        let clients = ModelClients::default().claude_endpoint(
            "http://mock.invalid/v1/messages",
            MockClaudeLayer {
                mode: std::sync::Arc::clone(&mode),
            },
        );
        let rpc_args = RpcArgs {
            home: Some(home.clone()),
            no_tempo_tools: true,
            pre_tool_hook: None,
            pass_env: Vec::new(),
        };

        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();

        runtime.block_on(async {
            let server = nanocode_platform::spawn_task(run_io(rpc_args, clients, in_rx, out_tx));

            in_tx
                .send(
                    json!({
                        "id": "open-1",
                        "method": "session.open",
                        "params": {
                            "harness": "claude",
                            "model": "claude-sonnet-4-6",
                            "auth_mode": "auto",
                            "cwd": work.to_str().unwrap(),
                            "no_subagents": true
                        }
                    })
                    .to_string(),
                )
                .unwrap();

            // Wait for open-1 response
            let mut open_events = Vec::new();
            loop {
                let line = out_rx.recv().await.expect("open response");
                let msg: Value = serde_json::from_str(&line).unwrap();
                let done = msg.get("id").and_then(Value::as_str) == Some("open-1");
                open_events.push(msg);
                if done {
                    break;
                }
            }
            assert!(
                open_events
                    .iter()
                    .any(|m| m.get("type").and_then(Value::as_str) == Some("session.started"))
            );
            let opened_id = open_events
                .iter()
                .find(|m| m.get("id").and_then(Value::as_str) == Some("open-1"))
                .unwrap()["result"]["session_id"]
                .as_str()
                .unwrap()
                .to_owned();

            // Turn 1: 1-sentence turn without steer makes exactly 1 model call (zero finish-check context.notice)
            mode.store(0, std::sync::atomic::Ordering::Release);
            in_tx
                .send(
                    json!({
                        "id": "turn-single",
                        "method": "turn.start",
                        "params": { "prompt": "Say hello in one sentence" }
                    })
                    .to_string(),
                )
                .unwrap();
            let mut single_events = Vec::new();
            loop {
                let line = out_rx.recv().await.expect("turn-single event");
                let msg: Value = serde_json::from_str(&line).unwrap();
                let is_terminal = msg.get("type").and_then(Value::as_str) == Some("run.completed");
                single_events.push(msg);
                if is_terminal {
                    break;
                }
            }
            let single_calls = single_events
                .iter()
                .filter(|m| m.get("type").and_then(Value::as_str) == Some("model.call.completed"))
                .count();
            assert_eq!(
                single_calls, 1,
                "1-sentence RPC turn must make exactly 1 model call without spurious finish check"
            );
            assert!(
                !single_events
                    .iter()
                    .any(|m| m.get("type").and_then(Value::as_str) == Some("context.notice")),
                "RPC turn must not trigger headless finish-check context.notice by default"
            );

            // Turn 1b: streaming + rate_limit.observed + absorbed steer
            mode.store(2, std::sync::atomic::Ordering::Release);
            in_tx
                .send(
                    json!({
                        "id": "turn-1",
                        "method": "turn.start",
                        "params": { "prompt": "Say hello" }
                    })
                    .to_string(),
                )
                .unwrap();
            // Wait for turn-1 accepted reply
            loop {
                let line = out_rx.recv().await.expect("turn-1 accept");
                let msg: Value = serde_json::from_str(&line).unwrap();
                if msg.get("id").and_then(Value::as_str) == Some("turn-1") {
                    assert_eq!(msg["ok"], true);
                    assert_eq!(msg["result"]["accepted"], true);
                    break;
                }
            }
            // Queue steer while turn is streaming
            in_tx
                .send(
                    json!({
                        "id": "steer-1",
                        "method": "turn.steer",
                        "params": { "steer_id": "st-absorbed", "text": "follow up" }
                    })
                    .to_string(),
                )
                .unwrap();

            let mut turn1_events = Vec::new();
            loop {
                let line = out_rx.recv().await.expect("turn-1 event");
                let msg: Value = serde_json::from_str(&line).unwrap();
                let is_terminal = msg.get("type").and_then(Value::as_str) == Some("run.completed");
                turn1_events.push(msg);
                if is_terminal {
                    break;
                }
            }
            nanocode_platform::sleep(std::time::Duration::from_millis(30)).await;
            while let Ok(line) = out_rx.try_recv() {
                turn1_events.push(serde_json::from_str(&line).unwrap());
            }

            let rl = turn1_events
                .iter()
                .find(|m| m.get("type").and_then(Value::as_str) == Some("rate_limit.observed"))
                .expect("rate_limit.observed event");
            assert_eq!(rl["request_id"], "turn-1");
            assert_eq!(rl["payload"]["provider"], "claude");
            assert_eq!(rl["payload"]["buckets"][0]["bucket_id"], "five_hour");
            assert_eq!(rl["payload"]["buckets"][0]["remaining_fraction"], 0.75);

            assert!(
                turn1_events
                    .iter()
                    .any(|m| m.get("type").and_then(Value::as_str) == Some("assistant.delta"))
            );
            assert!(
                turn1_events
                    .iter()
                    .any(
                        |m| m.get("type").and_then(Value::as_str) == Some("steer.consumed")
                            && m["payload"]["steer_id"] == "st-absorbed"
                            && m["payload"]["recorded"] == true
                    )
            );

            // session.fork after completed turn produces a new durable session_id
            in_tx
                .send(
                    json!({
                        "id": "fork-1",
                        "method": "session.fork",
                        "params": {}
                    })
                    .to_string(),
                )
                .unwrap();
            loop {
                let line = out_rx.recv().await.expect("fork-1 response");
                let msg: Value = serde_json::from_str(&line).unwrap();
                if msg.get("id").and_then(Value::as_str) == Some("fork-1") {
                    assert_eq!(msg["ok"], true, "fork-1 failed: {msg}");
                    let forked_id = msg["result"]["session_id"].as_str().unwrap();
                    assert_ne!(forked_id, opened_id);
                    break;
                }
            }

            // session.compact after completed turn
            mode.store(0, std::sync::atomic::Ordering::Release);
            in_tx
                .send(
                    json!({
                        "id": "compact-1",
                        "method": "session.compact",
                        "params": {}
                    })
                    .to_string(),
                )
                .unwrap();
            loop {
                let line = out_rx.recv().await.expect("compact-1 response");
                let msg: Value = serde_json::from_str(&line).unwrap();
                if msg.get("id").and_then(Value::as_str) == Some("compact-1") {
                    assert_eq!(msg["ok"], true, "compact-1 failed: {msg}");
                    assert_eq!(msg["result"]["compacted"], true);
                    break;
                }
            }

            // Turn 2: cancel immediate during slow stream
            mode.store(2, std::sync::atomic::Ordering::Release);
            in_tx
                .send(
                    json!({
                        "id": "turn-2",
                        "method": "turn.start",
                        "params": { "prompt": "Cancel me" }
                    })
                    .to_string(),
                )
                .unwrap();
            loop {
                let line = out_rx.recv().await.expect("turn-2 accept");
                let msg: Value = serde_json::from_str(&line).unwrap();
                if msg.get("id").and_then(Value::as_str) == Some("turn-2") {
                    assert_eq!(msg["ok"], true);
                    break;
                }
            }
            in_tx
                .send(
                    json!({
                        "id": "cancel-2",
                        "method": "turn.cancel",
                        "params": { "mode": "immediate" }
                    })
                    .to_string(),
                )
                .unwrap();

            let mut saw_cancel_ok = false;
            let mut saw_failed = false;
            while !(saw_cancel_ok && saw_failed) {
                let line = out_rx.recv().await.expect("turn-2 cancel");
                let msg: Value = serde_json::from_str(&line).unwrap();
                if msg.get("id").and_then(Value::as_str) == Some("cancel-2") {
                    assert_eq!(msg["ok"], true);
                    assert_eq!(msg["result"]["cancelled"], true);
                    saw_cancel_ok = true;
                }
                if msg.get("type").and_then(Value::as_str) == Some("run.failed") {
                    assert_eq!(msg["payload"]["status"], "cancelled");
                    saw_failed = true;
                }
            }

            // Turn 3: HTTP 429 emits rate_limit.observed and run.failed with rate_limited + reset_at
            nanocode_platform::sleep(std::time::Duration::from_millis(20)).await;
            mode.store(1, std::sync::atomic::Ordering::Release);
            in_tx
                .send(
                    json!({
                        "id": "turn-429",
                        "method": "turn.start",
                        "params": { "prompt": "Trigger 429" }
                    })
                    .to_string(),
                )
                .unwrap();
            let mut turn429_events = Vec::new();
            loop {
                let line = out_rx.recv().await.expect("turn-429 event");
                let msg: Value = serde_json::from_str(&line).unwrap();
                let is_failed = msg.get("type").and_then(Value::as_str) == Some("run.failed");
                turn429_events.push(msg);
                if is_failed {
                    break;
                }
            }
            let rl_429 = turn429_events
                .iter()
                .find(|m| m.get("type").and_then(Value::as_str) == Some("rate_limit.observed"))
                .expect("429 rate_limit.observed");
            assert_eq!(rl_429["payload"]["status"], "rejected");
            assert_eq!(rl_429["payload"]["buckets"][0]["remaining_fraction"], 0.0);
            let failed_429 = turn429_events
                .iter()
                .find(|m| m.get("type").and_then(Value::as_str) == Some("run.failed"))
                .expect("429 run.failed");
            assert_eq!(failed_429["payload"]["rate_limited"], true);
            assert_eq!(failed_429["payload"]["reset_at"], 1797400000);

            // Close cleanly
            in_tx
                .send(
                    json!({
                        "id": "close-1",
                        "method": "session.close",
                        "params": {}
                    })
                    .to_string(),
                )
                .unwrap();
            loop {
                let line = out_rx.recv().await.expect("close-1");
                let msg: Value = serde_json::from_str(&line).unwrap();
                if msg.get("id").and_then(Value::as_str) == Some("close-1") {
                    assert_eq!(msg["ok"], true);
                    assert_eq!(msg["result"]["closed"], true);
                    break;
                }
            }
            drop(in_tx);
            server.await.unwrap().expect("server exited ok");
        });

        let _ = std::fs::remove_dir_all(&home);
        let _ = std::fs::remove_dir_all(&work);
    }
}
