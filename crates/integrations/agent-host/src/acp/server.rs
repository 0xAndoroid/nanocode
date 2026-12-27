use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    pin::Pin,
    task::{Context, Poll},
};

use nanocode_agent_core::{
    Agent, NanocodeError, PromptRequest, Turn, TurnControl, TurnResult, events::AgentEvent,
    session::TranscriptItem,
};
use nanocode_sync::{Stream, mpsc};
use nanocode_tool_host::embedded::HostFuture;
use serde_json::{Value, json};

use crate::acp::{
    mapping::{TurnStreamMapper, prompt_from_blocks, usage_meta, usage_update},
    protocol::{
        AgentCapabilities, AgentInfo, CancelRequestParams, ClientCapabilities, ConfigOption,
        ConfigOptionValue, EmptyCapability, InboundMessage, InitialConfigOption, InitializeParams,
        InitializeResult, ListSessionsParams, ListSessionsResult, LoadSessionParams,
        LoadSessionResult, McpCapabilities, McpServerConfig, NewSessionParams, NewSessionResult,
        PromptCapabilities, PromptParams, PromptResponse, RequestId, RpcError, RpcNotification,
        RpcResponse, SUPPORTED_PROTOCOL_VERSION, SessionCancelParams, SessionCapabilities,
        SessionCloseParams, SessionInfo, SessionOptionsParams, SessionOptionsResult, SessionUpdate,
        SessionUpdateNotification, SetConfigOptionParams, SetConfigOptionResult, StopReason,
        parse_config_value, parse_inbound, parse_initial_config_options, parse_mcp_servers,
    },
};

pub const SESSION_LIST_PAGE_SIZE: usize = 50;

#[derive(Clone, Debug)]
pub struct ServerCapabilities {
    pub load_session: bool,
    pub list_sessions: bool,
    pub session_options: bool,
    pub prompt: PromptCapabilities,
    pub mcp: McpCapabilities,
}

impl ServerCapabilities {
    #[must_use]
    pub fn to_wire(&self) -> AgentCapabilities {
        AgentCapabilities {
            load_session: self.load_session,
            prompt_capabilities: self.prompt.clone(),
            mcp_capabilities: self.mcp.clone(),
            session_capabilities: SessionCapabilities {
                list: self.list_sessions.then_some(EmptyCapability {}),
                close: Some(EmptyCapability {}),
                options: self.session_options.then_some(EmptyCapability {}),
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct NewSessionRequest {
    pub cwd: PathBuf,
    pub mcp_servers: Vec<McpServerConfig>,
    pub config_options: Vec<InitialConfigOption>,
}

#[derive(Clone, Debug)]
pub struct LoadSessionRequest {
    pub session_id: String,
    pub cwd: PathBuf,
    pub mcp_servers: Vec<McpServerConfig>,
    pub config_options: Vec<InitialConfigOption>,
}

pub struct ActiveSession<S> {
    pub session_id: String,
    pub agent: Agent,
    pub context_window_tokens: u64,
    pub config_options: Vec<ConfigOption>,
    pub state: S,
}

pub struct LoadedSession<S> {
    pub session: ActiveSession<S>,
    pub history: Vec<TranscriptItem>,
}

#[derive(Clone, Debug)]
pub struct SessionListPage {
    pub sessions: Vec<SessionInfo>,
    pub next_cursor: Option<String>,
}

pub trait AcpBackend: Send + Sync + 'static {
    type SessionState: Send + 'static;

    fn capabilities(&self) -> ServerCapabilities;

    fn agent_info(&self) -> AgentInfo;

    fn session_options<'a>(
        &'a self,
        cwd: &'a Path,
        session_id: Option<&'a str>,
    ) -> HostFuture<'a, Result<Vec<ConfigOption>, RpcError>>;

    fn new_session<'a>(
        &'a self,
        request: NewSessionRequest,
    ) -> HostFuture<'a, Result<ActiveSession<Self::SessionState>, RpcError>>;

    fn prepare_load_session<'a>(
        &'a self,
        _request: &'a LoadSessionRequest,
    ) -> HostFuture<'a, Result<(), RpcError>> {
        Box::pin(async { Ok(()) })
    }

    fn load_session<'a>(
        &'a self,
        request: LoadSessionRequest,
    ) -> HostFuture<'a, Result<LoadedSession<Self::SessionState>, RpcError>>;

    fn list_sessions<'a>(
        &'a self,
        cwd: Option<&'a Path>,
        cursor: Option<&'a str>,
    ) -> HostFuture<'a, Result<SessionListPage, RpcError>>;

    fn set_config_option<'a>(
        &'a self,
        session: &'a mut ActiveSession<Self::SessionState>,
        config_id: &'a str,
        value: &'a ConfigOptionValue,
    ) -> HostFuture<'a, Result<Vec<ConfigOption>, RpcError>>;

    fn close_session<'a>(
        &'a self,
        session: ActiveSession<Self::SessionState>,
    ) -> HostFuture<'a, Result<(), RpcError>>;

    fn shutdown<'a>(&'a self) -> HostFuture<'a, Result<(), RpcError>>;
}

enum ConnectionPhase {
    Uninitialized,
    Initialized {
        client_capabilities: ClientCapabilities,
    },
}

struct ActivePrompt {
    request_id: RequestId,
    control: TurnControl,
    cancelled: bool,
    turn: Turn,
    events_open: bool,
}

enum SessionPhase {
    Idle,
    Prompting(Box<ActivePrompt>),
}

struct ManagedSession<S> {
    active: ActiveSession<S>,
    phase: SessionPhase,
    mapper: TurnStreamMapper,
    cumulative_nano_usd: Option<u64>,
}

enum TurnStep {
    Event {
        session_id: String,
        event: AgentEvent,
    },
    Finished {
        session_id: String,
        result: nanocode_agent_core::Result<TurnResult>,
    },
}

pub struct AcpServer<B: AcpBackend> {
    backend: B,
    phase: ConnectionPhase,
    sessions: BTreeMap<String, ManagedSession<B::SessionState>>,
    outbound_closed: bool,
}

impl<B: AcpBackend> AcpServer<B> {
    #[must_use]
    pub const fn new(backend: B) -> Self {
        Self {
            backend,
            phase: ConnectionPhase::Uninitialized,
            sessions: BTreeMap::new(),
            outbound_closed: false,
        }
    }

    pub async fn run(
        self,
        inbound: mpsc::Receiver<String>,
        outbound: mpsc::Sender<String>,
    ) -> Result<(), RpcError> {
        self.run_until(inbound, outbound, Box::pin(std::future::pending()))
            .await
    }

    pub async fn run_until(
        mut self,
        mut inbound: mpsc::Receiver<String>,
        outbound: mpsc::Sender<String>,
        mut shutdown: HostFuture<'static, ()>,
    ) -> Result<(), RpcError> {
        loop {
            if self.outbound_closed {
                break;
            }
            let has_prompting = self
                .sessions
                .values()
                .any(|session| matches!(session.phase, SessionPhase::Prompting(_)));
            if has_prompting {
                nanocode_sync::select! {
                    () = &mut shutdown => {
                        break;
                    }
                    line = inbound.recv() => {
                        let Some(line) = line else {
                            break;
                        };
                        self.handle_line(&line, &outbound).await;
                    }
                    step = next_turn_step(&mut self.sessions) => {
                        self.handle_turn_step(step, &outbound).await;
                    }
                }
            } else {
                nanocode_sync::select! {
                    () = &mut shutdown => {
                        break;
                    }
                    line = inbound.recv() => {
                        let Some(line) = line else {
                            break;
                        };
                        self.handle_line(&line, &outbound).await;
                    }
                }
            }
        }
        self.shutdown_all().await
    }

    async fn handle_line(&mut self, line: &str, outbound: &mpsc::Sender<String>) {
        if line.trim().is_empty() {
            return;
        }
        match parse_inbound(line) {
            InboundMessage::Invalid { id, error } => {
                self.send_error(outbound, id.as_ref(), error).await;
            }
            InboundMessage::Notification { method, params } => {
                self.handle_notification(&method, params).await;
            }
            InboundMessage::Request { id, method, params } => {
                self.handle_request(id, &method, params, outbound).await;
            }
        }
    }

    async fn handle_notification(&mut self, method: &str, params: Value) {
        if matches!(self.phase, ConnectionPhase::Uninitialized) {
            return;
        }
        match method {
            "session/cancel" => {
                if let Ok(params) = serde_json::from_value::<SessionCancelParams>(params) {
                    self.cancel_session(&params.session_id).await;
                }
            }
            "$/cancel_request" => {
                if let Ok(params) = serde_json::from_value::<CancelRequestParams>(params) {
                    let target = self.sessions.iter().find_map(|(session_id, session)| {
                        match &session.phase {
                            SessionPhase::Prompting(prompt)
                                if prompt.request_id == params.request_id =>
                            {
                                Some(session_id.clone())
                            }
                            _ => None,
                        }
                    });
                    if let Some(session_id) = target {
                        self.cancel_session(&session_id).await;
                    }
                }
            }
            _ => {}
        }
    }

    async fn handle_request(
        &mut self,
        id: RequestId,
        method: &str,
        params: Value,
        outbound: &mpsc::Sender<String>,
    ) {
        if method == "initialize" {
            let outcome = self.handle_initialize(params);
            self.send_outcome(outbound, &id, outcome).await;
            return;
        }
        if matches!(self.phase, ConnectionPhase::Uninitialized)
            && !crate::sim::mutated(crate::sim::Mutation::AcpAllowsPreInitRequest)
        {
            self.send_error(
                outbound,
                Some(&id),
                RpcError::invalid_request("connection is not initialized; call initialize first"),
            )
            .await;
            return;
        }
        match method {
            "session/new" => {
                let outcome = self.handle_new_session(params).await;
                self.send_outcome(outbound, &id, outcome).await;
            }
            "session/load" => {
                let outcome = self.handle_load_session(params, outbound).await;
                self.send_outcome(outbound, &id, outcome).await;
            }
            "session/list" => {
                let outcome = Self::handle_list_sessions(&self.backend, params).await;
                self.send_outcome(outbound, &id, outcome).await;
            }
            "session/close" => {
                let outcome = self.handle_close_session(params, outbound).await;
                self.send_outcome(outbound, &id, outcome).await;
            }
            "session/options" => {
                let outcome = Self::handle_session_options(&self.backend, params).await;
                self.send_outcome(outbound, &id, outcome).await;
            }
            "session/set_config_option" => {
                let outcome = self.handle_set_config_option(params).await;
                self.send_outcome(outbound, &id, outcome).await;
            }
            "session/prompt" => {
                if let Err(error) = self.handle_prompt_start(id.clone(), params).await {
                    self.send_error(outbound, Some(&id), error).await;
                }
            }
            _ => {
                self.send_error(outbound, Some(&id), RpcError::method_not_found(method))
                    .await;
            }
        }
    }

    fn handle_initialize(&mut self, params: Value) -> Result<Value, RpcError> {
        let params: InitializeParams = serde_json::from_value(params).map_err(|error| {
            RpcError::invalid_params(format!("invalid initialize params: {error}"))
        })?;
        if params.protocol_version == 0 {
            return Err(RpcError::invalid_params(
                "protocolVersion must be a positive integer",
            ));
        }
        self.phase = ConnectionPhase::Initialized {
            client_capabilities: params.client_capabilities,
        };
        let result = InitializeResult {
            protocol_version: SUPPORTED_PROTOCOL_VERSION,
            agent_capabilities: self.backend.capabilities().to_wire(),
            agent_info: self.backend.agent_info(),
            auth_methods: Vec::new(),
        };
        serde_json::to_value(result).map_err(|error| RpcError::internal(error.to_string()))
    }

    async fn handle_new_session(&mut self, params: Value) -> Result<Value, RpcError> {
        let params: NewSessionParams = serde_json::from_value(params).map_err(|error| {
            RpcError::invalid_params(format!("invalid session/new params: {error}"))
        })?;
        let cwd = validate_absolute_path(&params.cwd, "cwd")?;
        let mcp_servers = parse_mcp_servers(&params.mcp_servers)?;
        self.validate_mcp_support(&mcp_servers)?;
        let config_options = parse_initial_config_options(params.config_options.as_deref())?;
        let session = self
            .backend
            .new_session(NewSessionRequest {
                cwd: cwd.clone(),
                mcp_servers,
                config_options,
            })
            .await?;
        let result = NewSessionResult {
            session_id: session.session_id.clone(),
            config_options: session.config_options.clone(),
        };
        let terminal_output = self.terminal_output();
        self.sessions.insert(
            session.session_id.clone(),
            ManagedSession {
                active: session,
                phase: SessionPhase::Idle,
                mapper: TurnStreamMapper::with_context(&cwd, terminal_output),
                cumulative_nano_usd: None,
            },
        );
        serde_json::to_value(result).map_err(|error| RpcError::internal(error.to_string()))
    }

    async fn handle_load_session(
        &mut self,
        params: Value,
        outbound: &mpsc::Sender<String>,
    ) -> Result<Value, RpcError> {
        if !self.backend.capabilities().load_session {
            return Err(RpcError::method_not_found("session/load"));
        }
        let params: LoadSessionParams = serde_json::from_value(params).map_err(|error| {
            RpcError::invalid_params(format!("invalid session/load params: {error}"))
        })?;
        if params.session_id.trim().is_empty() {
            return Err(RpcError::invalid_params("sessionId must not be empty"));
        }
        let cwd = validate_absolute_path(&params.cwd, "cwd")?;
        let mcp_servers = parse_mcp_servers(&params.mcp_servers)?;
        self.validate_mcp_support(&mcp_servers)?;
        let config_options = parse_initial_config_options(params.config_options.as_deref())?;
        if let Some(existing) = self.sessions.get(&params.session_id)
            && matches!(existing.phase, SessionPhase::Prompting(_))
        {
            return Err(RpcError::invalid_request(
                "session is already active with an in-flight prompt",
            ));
        }
        let request = LoadSessionRequest {
            session_id: params.session_id,
            cwd: cwd.clone(),
            mcp_servers,
            config_options,
        };
        self.backend.prepare_load_session(&request).await?;
        if let Some(previous) = self.sessions.remove(&request.session_id) {
            let _ = self.backend.close_session(previous.active).await;
        }
        let loaded = self.backend.load_session(request).await?;
        if !crate::sim::mutated(crate::sim::Mutation::AcpReplaysInterruptedOnLoad) {
            loaded.session.agent.leave_interrupted_turns_to_host();
        }
        let session_id = loaded.session.session_id.clone();
        let result = LoadSessionResult {
            config_options: loaded.session.config_options.clone(),
        };
        let terminal_output = self.terminal_output();
        let mut mapper = TurnStreamMapper::for_replay(&cwd, terminal_output);
        let updates = mapper.replay_items(&loaded.history);
        self.sessions.insert(
            session_id.clone(),
            ManagedSession {
                active: loaded.session,
                phase: SessionPhase::Idle,
                mapper,
                cumulative_nano_usd: None,
            },
        );
        for update in updates {
            if !self.send_update(outbound, &session_id, update).await {
                break;
            }
        }
        serde_json::to_value(result).map_err(|error| RpcError::internal(error.to_string()))
    }

    async fn handle_list_sessions(backend: &B, params: Value) -> Result<Value, RpcError> {
        if !backend.capabilities().list_sessions {
            return Err(RpcError::method_not_found("session/list"));
        }
        let params: ListSessionsParams = serde_json::from_value(params).map_err(|error| {
            RpcError::invalid_params(format!("invalid session/list params: {error}"))
        })?;
        let cwd = match params.cwd.as_deref() {
            Some(path) => Some(validate_absolute_path(path, "cwd")?),
            None => None,
        };
        let page = backend
            .list_sessions(cwd.as_deref(), params.cursor.as_deref())
            .await?;
        let result = ListSessionsResult {
            sessions: page.sessions,
            next_cursor: page.next_cursor,
        };
        serde_json::to_value(result).map_err(|error| RpcError::internal(error.to_string()))
    }

    async fn handle_close_session(
        &mut self,
        params: Value,
        outbound: &mpsc::Sender<String>,
    ) -> Result<Value, RpcError> {
        let params: SessionCloseParams = serde_json::from_value(params).map_err(|error| {
            RpcError::invalid_params(format!("invalid session/close params: {error}"))
        })?;
        let Some(mut session) = self.sessions.remove(&params.session_id) else {
            return Ok(json!({}));
        };
        if let SessionPhase::Prompting(mut prompt) =
            std::mem::replace(&mut session.phase, SessionPhase::Idle)
        {
            prompt.cancelled = true;
            let _ = prompt.control.cancel().await;
            while prompt.events_open {
                match poll_next_event(&mut prompt.turn).await {
                    Some(event) => {
                        for update in session.mapper.map_event(&event) {
                            if !self.send_update(outbound, &params.session_id, update).await {
                                break;
                            }
                        }
                    }
                    None => prompt.events_open = false,
                }
            }
            for update in session.mapper.finish_turn(true) {
                if !self.send_update(outbound, &params.session_id, update).await {
                    break;
                }
            }
            let _ = prompt.turn.await;
            let response = PromptResponse {
                stop_reason: StopReason::Cancelled,
                meta: None,
            };
            if let Ok(value) = serde_json::to_value(response) {
                self.send_ok(outbound, &prompt.request_id, value).await;
            }
        }
        self.backend.close_session(session.active).await?;
        Ok(json!({}))
    }

    async fn handle_session_options(backend: &B, params: Value) -> Result<Value, RpcError> {
        if !backend.capabilities().session_options {
            return Err(RpcError::method_not_found("session/options"));
        }
        let params: SessionOptionsParams = serde_json::from_value(params).map_err(|error| {
            RpcError::invalid_params(format!("invalid session/options params: {error}"))
        })?;
        let cwd = validate_absolute_path(&params.cwd, "cwd")?;
        if params.session_id.is_some() && !backend.capabilities().load_session {
            return Err(RpcError::invalid_params(
                "sessionId in session/options requires loadSession capability",
            ));
        }
        let config_options = backend
            .session_options(&cwd, params.session_id.as_deref())
            .await?;
        serde_json::to_value(SessionOptionsResult { config_options })
            .map_err(|error| RpcError::internal(error.to_string()))
    }

    async fn handle_set_config_option(&mut self, params: Value) -> Result<Value, RpcError> {
        let params: SetConfigOptionParams = serde_json::from_value(params).map_err(|error| {
            RpcError::invalid_params(format!("invalid session/set_config_option params: {error}"))
        })?;
        let value = parse_config_value(params.kind.as_deref(), &params.value)?;
        let Some(session) = self.sessions.get_mut(&params.session_id) else {
            return Err(RpcError::session_not_found(&params.session_id));
        };
        let config_options = self
            .backend
            .set_config_option(&mut session.active, &params.config_id, &value)
            .await?;
        session.active.config_options = config_options.clone();
        serde_json::to_value(SetConfigOptionResult { config_options })
            .map_err(|error| RpcError::internal(error.to_string()))
    }

    async fn handle_prompt_start(
        &mut self,
        request_id: RequestId,
        params: Value,
    ) -> Result<(), RpcError> {
        let params: PromptParams = serde_json::from_value(params).map_err(|error| {
            RpcError::invalid_params(format!("invalid session/prompt params: {error}"))
        })?;
        let capabilities = self.backend.capabilities().prompt;
        let prompt = prompt_from_blocks(&params.prompt, &capabilities)?;
        let Some(session) = self.sessions.get_mut(&params.session_id) else {
            return Err(RpcError::session_not_found(&params.session_id));
        };
        if matches!(session.phase, SessionPhase::Prompting(_)) {
            return Err(RpcError::invalid_request(
                "session already has an active prompt turn",
            ));
        }
        let turn = session
            .active
            .agent
            .prompt(PromptRequest::new(prompt))
            .await
            .map_err(|error| RpcError::internal(error.to_string()))?;
        if let Err(error) = session.active.agent.acknowledge().await {
            let _ = turn.control().cancel().await;
            let _ = turn.result().await;
            return Err(RpcError::internal(error.to_string()));
        }
        let control = turn.control();
        session.phase = SessionPhase::Prompting(Box::new(ActivePrompt {
            request_id,
            control,
            cancelled: false,
            turn,
            events_open: true,
        }));
        let terminal_output = self.terminal_output();
        if let Some(session) = self.sessions.get_mut(&params.session_id) {
            session.mapper.begin_turn(terminal_output);
        }
        Ok(())
    }

    async fn handle_turn_step(&mut self, step: TurnStep, outbound: &mpsc::Sender<String>) {
        match step {
            TurnStep::Event { session_id, event } => {
                let updates = match self.sessions.get_mut(&session_id) {
                    Some(session) if matches!(session.phase, SessionPhase::Prompting(_)) => {
                        session.mapper.map_event(&event)
                    }
                    _ => Vec::new(),
                };
                for update in updates {
                    if !self.send_update(outbound, &session_id, update).await {
                        break;
                    }
                }
            }
            TurnStep::Finished { session_id, result } => {
                let (prompt, context_window_tokens, finish_updates) = {
                    let Some(session) = self.sessions.get_mut(&session_id) else {
                        return;
                    };
                    let SessionPhase::Prompting(prompt) =
                        std::mem::replace(&mut session.phase, SessionPhase::Idle)
                    else {
                        return;
                    };
                    let cancelled =
                        prompt.cancelled || matches!(result, Err(NanocodeError::TurnCancelled));
                    let finish_updates = session.mapper.finish_turn(cancelled);
                    (prompt, session.active.context_window_tokens, finish_updates)
                };
                let cancelled = prompt.cancelled;
                for update in finish_updates {
                    if !self.send_update(outbound, &session_id, update).await {
                        break;
                    }
                }
                match result {
                    Ok(turn_result) => {
                        let fallback = self.sessions.get(&session_id).and_then(|session| {
                            session
                                .mapper
                                .fallback_final_message(turn_result.final_message())
                        });
                        if let Some(fallback) = fallback {
                            self.send_update(outbound, &session_id, fallback).await;
                        }
                        let meta = turn_result.usage().map(usage_meta);
                        if let Some(usage) = turn_result.usage() {
                            let (cumulative_nano_usd, last_context_tokens) =
                                if let Some(session) = self.sessions.get_mut(&session_id) {
                                    if let Some(cost) = usage.estimated_cost() {
                                        let total = session
                                            .cumulative_nano_usd
                                            .unwrap_or(0)
                                            .saturating_add(cost.amount().nano_usd());
                                        session.cumulative_nano_usd = Some(total);
                                    }
                                    (
                                        session.cumulative_nano_usd,
                                        session.mapper.last_context_tokens(),
                                    )
                                } else {
                                    (None, None)
                                };
                            let used = last_context_tokens
                                .unwrap_or_else(|| usage.input_tokens())
                                .min(context_window_tokens);
                            if let Some(update) =
                                usage_update(used, context_window_tokens, cumulative_nano_usd)
                            {
                                self.send_update(outbound, &session_id, update).await;
                            }
                        }
                        let stop_reason = if cancelled
                            && !crate::sim::mutated(
                                crate::sim::Mutation::AcpDropsCancelledStopReason,
                            ) {
                            StopReason::Cancelled
                        } else {
                            StopReason::EndTurn
                        };
                        let response = PromptResponse { stop_reason, meta };
                        if let Ok(value) = serde_json::to_value(response) {
                            self.send_ok(outbound, &prompt.request_id, value).await;
                        }
                    }
                    Err(NanocodeError::TurnCancelled) => {
                        if crate::sim::mutated(crate::sim::Mutation::AcpDropsCancelledStopReason) {
                            self.send_error(
                                outbound,
                                Some(&prompt.request_id),
                                RpcError::internal("turn cancelled"),
                            )
                            .await;
                        } else {
                            let response = PromptResponse {
                                stop_reason: StopReason::Cancelled,
                                meta: None,
                            };
                            if let Ok(value) = serde_json::to_value(response) {
                                self.send_ok(outbound, &prompt.request_id, value).await;
                            }
                        }
                    }
                    Err(error) if cancelled => {
                        if crate::sim::mutated(crate::sim::Mutation::AcpDropsCancelledStopReason) {
                            self.send_error(
                                outbound,
                                Some(&prompt.request_id),
                                RpcError::internal(error.to_string()),
                            )
                            .await;
                        } else {
                            let response = PromptResponse {
                                stop_reason: StopReason::Cancelled,
                                meta: None,
                            };
                            if let Ok(value) = serde_json::to_value(response) {
                                self.send_ok(outbound, &prompt.request_id, value).await;
                            }
                        }
                    }
                    Err(error) => {
                        self.send_error(
                            outbound,
                            Some(&prompt.request_id),
                            RpcError::internal(error.to_string()),
                        )
                        .await;
                    }
                }
            }
        }
    }

    async fn cancel_session(&mut self, session_id: &str) {
        let control = match self.sessions.get_mut(session_id) {
            Some(ManagedSession {
                phase: SessionPhase::Prompting(prompt),
                ..
            }) => {
                prompt.cancelled = true;
                Some(prompt.control.clone())
            }
            _ => None,
        };
        if let Some(control) = control {
            let _ = control.cancel().await;
        }
    }

    async fn shutdown_all(&mut self) -> Result<(), RpcError> {
        let sessions = std::mem::take(&mut self.sessions);
        for (_, mut session) in sessions {
            if let SessionPhase::Prompting(prompt) =
                std::mem::replace(&mut session.phase, SessionPhase::Idle)
            {
                let _ = prompt.control.cancel().await;
                let _ = prompt.turn.result().await;
            }
            let _ = self.backend.close_session(session.active).await;
        }
        self.backend.shutdown().await
    }

    async fn send_line(&mut self, outbound: &mpsc::Sender<String>, line: String) -> bool {
        if self.outbound_closed {
            return false;
        }
        if outbound.send(line).await.is_err() {
            self.outbound_closed = true;
            return false;
        }
        true
    }

    async fn send_outcome(
        &mut self,
        outbound: &mpsc::Sender<String>,
        id: &RequestId,
        outcome: Result<Value, RpcError>,
    ) -> bool {
        match outcome {
            Ok(value) => self.send_ok(outbound, id, value).await,
            Err(error) => self.send_error(outbound, Some(id), error).await,
        }
    }

    async fn send_ok(
        &mut self,
        outbound: &mpsc::Sender<String>,
        id: &RequestId,
        result: Value,
    ) -> bool {
        if let Ok(line) = serde_json::to_string(&RpcResponse::ok(id, result)) {
            return self.send_line(outbound, line).await;
        }
        !self.outbound_closed
    }

    async fn send_error(
        &mut self,
        outbound: &mpsc::Sender<String>,
        id: Option<&RequestId>,
        error: RpcError,
    ) -> bool {
        if let Ok(line) = serde_json::to_string(&RpcResponse::err(id, error)) {
            return self.send_line(outbound, line).await;
        }
        !self.outbound_closed
    }

    async fn send_update(
        &mut self,
        outbound: &mpsc::Sender<String>,
        session_id: &str,
        update: SessionUpdate,
    ) -> bool {
        let notification = SessionUpdateNotification {
            session_id: session_id.to_owned(),
            update,
        };
        if let Ok(params) = serde_json::to_value(notification)
            && let Ok(line) = serde_json::to_string(&RpcNotification::new("session/update", params))
        {
            return self.send_line(outbound, line).await;
        }
        !self.outbound_closed
    }

    fn terminal_output(&self) -> bool {
        matches!(
            &self.phase,
            ConnectionPhase::Initialized { client_capabilities }
                if client_capabilities.supports_terminal_output()
        )
    }

    fn validate_mcp_support(&self, servers: &[McpServerConfig]) -> Result<(), RpcError> {
        let caps = self.backend.capabilities().mcp;
        for server in servers {
            match server {
                McpServerConfig::Stdio { .. } => {}
                McpServerConfig::Http { name, .. } if !caps.http => {
                    return Err(RpcError::invalid_params(format!(
                        "HTTP MCP transport is not supported for server {name}"
                    )));
                }
                McpServerConfig::Http { .. } => {}
                McpServerConfig::Sse { name, .. } if !caps.sse => {
                    return Err(RpcError::invalid_params(format!(
                        "SSE MCP transport is not supported for server {name}"
                    )));
                }
                McpServerConfig::Sse { .. } => {}
            }
        }
        Ok(())
    }
}

fn validate_absolute_path(raw: &str, field: &str) -> Result<PathBuf, RpcError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(RpcError::invalid_params(format!(
            "{field} must not be empty"
        )));
    }
    let path = PathBuf::from(trimmed);
    if !path.is_absolute() {
        return Err(RpcError::invalid_params(format!(
            "{field} must be an absolute path: {raw}"
        )));
    }
    Ok(path)
}

async fn next_turn_step<S>(sessions: &mut BTreeMap<String, ManagedSession<S>>) -> TurnStep {
    std::future::poll_fn(|context: &mut Context<'_>| {
        for (session_id, session) in sessions.iter_mut() {
            let SessionPhase::Prompting(prompt) = &mut session.phase else {
                continue;
            };
            if prompt.events_open {
                match Pin::new(&mut prompt.turn.events).poll_next(context) {
                    Poll::Ready(Some(event)) => {
                        return Poll::Ready(TurnStep::Event {
                            session_id: session_id.clone(),
                            event,
                        });
                    }
                    Poll::Ready(None) => {
                        prompt.events_open = false;
                    }
                    Poll::Pending => continue,
                }
            }
            if let Poll::Ready(result) = prompt.turn.result.as_mut().poll(context) {
                return Poll::Ready(TurnStep::Finished {
                    session_id: session_id.clone(),
                    result,
                });
            }
        }
        Poll::Pending
    })
    .await
}

async fn poll_next_event(turn: &mut Turn) -> Option<AgentEvent> {
    std::future::poll_fn(|context| Pin::new(&mut turn.events).poll_next(context)).await
}
