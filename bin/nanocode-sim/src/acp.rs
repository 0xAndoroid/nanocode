use std::{
    ops::Range,
    path::Path,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    ClaudeClient, ClaudeModel, ModelSelection, ModelTransport, Nanocode, Thinking, Tools,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
};
use nanocode_agent_host::acp::{
    AcpBackend, AcpServer, ActiveSession, AgentInfo, ConfigOption, ConfigOptionValue, HostFuture,
    LoadSessionRequest, LoadedSession, McpCapabilities, McpServerConfig, NewSessionRequest,
    PromptCapabilities, RpcError, SESSION_LIST_PAGE_SIZE, SelectOption, ServerCapabilities,
    SessionInfo, SessionListPage, decode_cursor, encode_cursor, format_unix_ms_iso8601,
};
use nanocode_durability::SessionStore;
use nanocode_sync::mpsc;
use nanocode_tool_host::effects::EffectClass;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended, Executor, Task},
    rng::{FNV_OFFSET, Rng, fnv},
    steercarry::{CRASH_AFTER, event_stream},
};

const CLAUDE_MODEL: &str = "claude-opus-5-5";
const BASE_URL: &str = "http://acp.sim/v1";
const WORKSPACE_A: &str = "/sim/workspace-a";
const WORKSPACE_B: &str = "/sim/workspace-b";
const CHANNEL_CAPACITY: usize = 64;
const CONTEXT_WINDOW_TOKENS: u64 = 200_000;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AcpMutation {
    #[default]
    None,
    PreInitAllowed,
    ReplaysInterruptedOnLoad,
    DropsCancelledStopReason,
    DropsUnknownSessionCode,
    SharesGateFactsAcrossHosts,
    AdvertisesFixedModelMutable,
    ExposesNestedCodeCell,
    DropsCommandTerminalMeta,
    ShowsFailedPatchDiff,
    MarksNonZeroExitCompleted,
}

impl AcpMutation {
    const ALL: [Self; 11] = [
        Self::None,
        Self::PreInitAllowed,
        Self::ReplaysInterruptedOnLoad,
        Self::DropsCancelledStopReason,
        Self::DropsUnknownSessionCode,
        Self::SharesGateFactsAcrossHosts,
        Self::AdvertisesFixedModelMutable,
        Self::ExposesNestedCodeCell,
        Self::DropsCommandTerminalMeta,
        Self::ShowsFailedPatchDiff,
        Self::MarksNonZeroExitCompleted,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::PreInitAllowed => "pre_init_allowed",
            Self::ReplaysInterruptedOnLoad => "replays_interrupted_on_load",
            Self::DropsCancelledStopReason => "drops_cancelled_stop_reason",
            Self::DropsUnknownSessionCode => "drops_unknown_session_code",
            Self::SharesGateFactsAcrossHosts => "shares_gate_facts_across_hosts",
            Self::AdvertisesFixedModelMutable => "advertises_fixed_model_mutable",
            Self::ExposesNestedCodeCell => "exposes_nested_code_cell",
            Self::DropsCommandTerminalMeta => "drops_command_terminal_meta",
            Self::ShowsFailedPatchDiff => "shows_failed_patch_diff",
            Self::MarksNonZeroExitCompleted => "marks_non_zero_exit_completed",
        }
    }

    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|mutation| mutation.name() == name)
    }

    #[must_use]
    pub fn names() -> String {
        Self::ALL
            .into_iter()
            .filter(|mutation| *mutation != Self::None)
            .map(Self::name)
            .collect::<Vec<_>>()
            .join("|")
    }

    fn apply(self) {
        use nanocode_agent_host::sim::Mutation;

        nanocode_agent_host::sim::mutate(match self {
            Self::None => Mutation::None,
            Self::PreInitAllowed => Mutation::AcpAllowsPreInitRequest,
            Self::ReplaysInterruptedOnLoad => Mutation::AcpReplaysInterruptedOnLoad,
            Self::DropsCancelledStopReason => Mutation::AcpDropsCancelledStopReason,
            Self::DropsUnknownSessionCode => Mutation::AcpDropsUnknownSessionCode,
            Self::SharesGateFactsAcrossHosts => Mutation::AcpSharesGateFactsAcrossHosts,
            Self::AdvertisesFixedModelMutable => Mutation::AcpAdvertisesFixedModelMutable,
            Self::ExposesNestedCodeCell => Mutation::AcpExposesNestedCodeCell,
            Self::DropsCommandTerminalMeta => Mutation::AcpDropsCommandTerminalMeta,
            Self::ShowsFailedPatchDiff => Mutation::AcpShowsFailedPatchDiff,
            Self::MarksNonZeroExitCompleted => Mutation::AcpMarksNonZeroExitCompleted,
        });
    }
}

#[derive(Clone, Debug, Default)]
pub struct AcpStats {
    pub seeds: u64,
    pub responses: u64,
    pub updates: u64,
}

impl AcpStats {
    pub const fn add(&mut self, other: &Self) {
        self.seeds += other.seeds;
        self.responses += other.responses;
        self.updates += other.updates;
    }
}

pub struct AcpOutcome {
    pub digest: u64,
    pub wrong: Option<String>,
    pub stats: AcpStats,
    pub shape: String,
}

struct Wire {
    hang: AtomicBool,
    calls: AtomicU64,
    delay_ms: u64,
}

struct SimWire(Arc<Wire>);

impl HttpTransport for SimWire {
    fn post(&self, _request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let number = self.0.calls.fetch_add(1, Ordering::AcqRel) + 1;
            if self.0.hang.load(Ordering::Acquire) {
                nanocode_platform::sleep(CRASH_AFTER * 2).await;
            } else if self.0.delay_ms > 0 {
                nanocode_platform::sleep(Duration::from_millis(self.0.delay_ms)).await;
            }
            let sse = crate::server::events(
                CLAUDE_MODEL,
                &format!("acp-{number}"),
                &json!({"type": "text", "text": ""}),
                Some(json!({"type": "text_delta", "text": format!("acp-reply-{number}")})),
                "end_turn",
            );
            Ok(HttpResponse::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

struct NoEffects;

impl nanocode_gates::Tools for NoEffects {
    fn effect(&self, _tool: &str) -> EffectClass {
        EffectClass::External
    }
}

struct SimSessionState {
    thinking: Thinking,
    _mcp_names: Vec<String>,
    shutdown: Box<dyn FnOnce() -> HostFuture<'static, ()> + Send>,
}

struct SimAcpBackend {
    wire: Arc<Wire>,
    gates: Arc<nanocode_gatelog::MemoryGates>,
    shared: Option<(SessionStore, Arc<nanocode_gates::GateFacts>)>,
}

impl SimAcpBackend {
    fn new(wire: Arc<Wire>, gates: Arc<nanocode_gatelog::MemoryGates>) -> Result<Self, String> {
        let shared = if nanocode_agent_host::sim::mutated(
            nanocode_agent_host::sim::Mutation::AcpSharesGateFactsAcrossHosts,
        ) {
            Some(Self::fresh_store(&gates)?)
        } else {
            None
        };
        Ok(Self {
            wire,
            gates,
            shared,
        })
    }

    fn fresh_store(
        gates: &Arc<nanocode_gatelog::MemoryGates>,
    ) -> Result<(SessionStore, Arc<nanocode_gates::GateFacts>), String> {
        let facts = Arc::new(nanocode_gates::GateFacts::new(nanocode_gates::GateConfig {
            store: Arc::clone(gates) as nanocode_gates::SharedGates,
            policy: nanocode_gates::Policy {
                codec: nanocode_gatelog::Codec::Plain,
                at_risk: nanocode_gatelog::AtRisk { max: None },
                seen: nanocode_gates::Window::Turns(2),
                thinking: nanocode_gatelog::ThinkingRetention::Session,
            },
            extract: Arc::new(nanocode::claude::durability::ClaudeExtract::new(Vec::new())),
            tools: Arc::new(NoEffects),
            workspace: None,
        }));
        let store =
            nanocode::session_store(nanocode_gates::GateStateStore::new(Arc::clone(&facts)))
                .map_err(|error| format!("session store: {error}"))?;
        Ok((store, facts))
    }

    fn open_store(&self) -> Result<(SessionStore, Arc<nanocode_gates::GateFacts>), RpcError> {
        if let Some((store, facts)) = &self.shared {
            return Ok((store.clone(), Arc::clone(facts)));
        }
        Self::fresh_store(&self.gates).map_err(RpcError::internal)
    }

    fn build_runtime(&self, cwd: &Path) -> Result<Nanocode, RpcError> {
        let (store, facts) = self.open_store()?;
        let client = ClaudeClient::messages_api(
            BASE_URL,
            "sk-sim",
            Duration::from_secs(10),
            CRASH_AFTER * 2,
        )
        .map_err(|error| RpcError::internal(error.to_string()))?
        .with_transport(SimWire(Arc::clone(&self.wire)));
        Nanocode::builder(crate::context())
            .tools_factory(|_| Tools::builder().without_defaults().build())
            .runner_management(false)
            .workspace(cwd.to_path_buf())
            .durability(store)
            .gate_turns(facts)
            .claude(nanocode::ClaudeHarness::new(client))
            .build()
            .map_err(|error| RpcError::internal(error.to_string()))
    }

    fn active_options(current: Thinking, mutable_model: bool) -> Vec<ConfigOption> {
        let model = ModelSelection::Claude(ClaudeModel::Opus55);
        let advertise_mutable = mutable_model
            || nanocode_agent_host::sim::mutated(
                nanocode_agent_host::sim::Mutation::AcpAdvertisesFixedModelMutable,
            );
        let mut model_options = vec![SelectOption {
            value: CLAUDE_MODEL.to_owned(),
            name: CLAUDE_MODEL.to_owned(),
            description: None,
        }];
        if advertise_mutable {
            model_options.push(SelectOption {
                value: ClaudeModel::Sonnet55.as_str().to_owned(),
                name: ClaudeModel::Sonnet55.as_str().to_owned(),
                description: None,
            });
        }
        let thinking_options = model
            .capabilities(ModelTransport::Native)
            .thinking()
            .map(|level| SelectOption {
                value: level.as_str().to_owned(),
                name: level.as_str().to_owned(),
                description: None,
            })
            .collect();
        vec![
            ConfigOption {
                id: "model".to_owned(),
                name: "Model".to_owned(),
                description: Some("Model used for this session".to_owned()),
                category: Some("model".to_owned()),
                kind: "select".to_owned(),
                current_value: CLAUDE_MODEL.to_owned(),
                options: model_options,
            },
            ConfigOption {
                id: "thinking".to_owned(),
                name: "Thinking".to_owned(),
                description: Some("Reasoning effort".to_owned()),
                category: Some("thought_level".to_owned()),
                kind: "select".to_owned(),
                current_value: current.as_str().to_owned(),
                options: thinking_options,
            },
        ]
    }
}

impl AcpBackend for SimAcpBackend {
    type SessionState = SimSessionState;

    fn capabilities(&self) -> ServerCapabilities {
        ServerCapabilities {
            load_session: true,
            list_sessions: true,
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
            version: "1.0.0".to_owned(),
        }
    }

    fn session_options<'a>(
        &'a self,
        _cwd: &'a Path,
        session_id: Option<&'a str>,
    ) -> HostFuture<'a, Result<Vec<ConfigOption>, RpcError>> {
        Box::pin(async move {
            if let Some(session_id) = session_id {
                let (store, _) = Self::fresh_store(&self.gates).map_err(RpcError::internal)?;
                let stored = match store.load(session_id).await {
                    Ok(stored) => stored,
                    Err(nanocode_durability::Error::SessionNotFound { .. }) => {
                        return Err(RpcError::session_not_found(session_id));
                    }
                    Err(error) => return Err(RpcError::internal(error.to_string())),
                };
                let thinking = stored
                    .summary
                    .record
                    .initial
                    .map_or(Thinking::Medium, |initial| initial.thinking);
                return Ok(Self::active_options(thinking, false));
            }
            Ok(Self::active_options(Thinking::Medium, true))
        })
    }

    fn new_session<'a>(
        &'a self,
        request: NewSessionRequest,
    ) -> HostFuture<'a, Result<ActiveSession<Self::SessionState>, RpcError>> {
        Box::pin(async move {
            let mut thinking = Thinking::Medium;
            for option in &request.config_options {
                if option.config_id == "thinking"
                    && let ConfigOptionValue::Select(level) = &option.value
                    && let Some(parsed) = parse_thinking(level)
                {
                    thinking = parsed;
                }
            }
            let runtime = self.build_runtime(&request.cwd)?;
            let (agent, events) = runtime
                .spawn()
                .backend::<nanocode::Claude>()
                .model(ClaudeModel::Opus55)
                .thinking(thinking)
                .build()
                .await
                .map_err(|error| RpcError::internal(error.to_string()))?;
            drop(events);
            let session_id = agent.session_id().to_owned();
            let mutable_model = agent.capabilities().model != nanocode::Mutability::Fixed;
            let mcp_names = request
                .mcp_servers
                .iter()
                .map(McpServerConfig::name)
                .map(str::to_owned)
                .collect();
            Ok(ActiveSession {
                session_id,
                agent,
                context_window_tokens: CONTEXT_WINDOW_TOKENS,
                config_options: Self::active_options(thinking, mutable_model),
                state: SimSessionState {
                    thinking,
                    _mcp_names: mcp_names,
                    shutdown: Box::new(move || {
                        Box::pin(async move {
                            let _ = runtime.shutdown().await;
                        })
                    }),
                },
            })
        })
    }

    fn prepare_load_session<'a>(
        &'a self,
        request: &'a LoadSessionRequest,
    ) -> HostFuture<'a, Result<(), RpcError>> {
        Box::pin(async move {
            if request.cwd == Path::new("/sim/missing") {
                return Err(RpcError::invalid_params("cwd does not exist: /sim/missing"));
            }
            let (store, _) = Self::fresh_store(&self.gates).map_err(RpcError::internal)?;
            match store.load(&request.session_id).await {
                Ok(_) => Ok(()),
                Err(nanocode_durability::Error::SessionNotFound { .. }) => {
                    Err(RpcError::session_not_found(&request.session_id))
                }
                Err(error) => Err(RpcError::internal(error.to_string())),
            }
        })
    }

    fn load_session<'a>(
        &'a self,
        request: LoadSessionRequest,
    ) -> HostFuture<'a, Result<LoadedSession<Self::SessionState>, RpcError>> {
        Box::pin(async move {
            if request.cwd == Path::new("/sim/missing") {
                return Err(RpcError::invalid_params("cwd does not exist: /sim/missing"));
            }
            let (load_store, _load_facts) = self.open_store()?;
            let mut stored = match load_store.load(&request.session_id).await {
                Ok(stored) => stored,
                Err(nanocode_durability::Error::SessionNotFound { .. }) => {
                    return Err(RpcError::session_not_found(&request.session_id));
                }
                Err(error) => return Err(RpcError::internal(error.to_string())),
            };
            let thinking = stored
                .checkpoint_thinking()
                .map_err(|error| RpcError::internal(error.to_string()))?
                .unwrap_or(Thinking::Medium);
            let history = stored
                .take_transcript()
                .map_err(|error| RpcError::internal(error.to_string()))?;
            drop(stored);
            drop(load_store);
            drop(_load_facts);
            let runtime = self.build_runtime(&request.cwd)?;
            let (agent, events) = runtime
                .spawn()
                .session_id(&request.session_id)
                .backend::<nanocode::Claude>()
                .model(ClaudeModel::Opus55)
                .thinking(thinking)
                .build()
                .await
                .map_err(|error| RpcError::internal(error.to_string()))?;
            drop(events);
            let mutable_model = agent.capabilities().model != nanocode::Mutability::Fixed;
            let mcp_names = request
                .mcp_servers
                .iter()
                .map(McpServerConfig::name)
                .map(str::to_owned)
                .collect();
            Ok(LoadedSession {
                session: ActiveSession {
                    session_id: request.session_id,
                    agent,
                    context_window_tokens: CONTEXT_WINDOW_TOKENS,
                    config_options: Self::active_options(thinking, mutable_model),
                    state: SimSessionState {
                        thinking,
                        _mcp_names: mcp_names,
                        shutdown: Box::new(move || {
                            Box::pin(async move {
                                let _ = runtime.shutdown().await;
                            })
                        }),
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
    ) -> HostFuture<'a, Result<SessionListPage, RpcError>> {
        Box::pin(async move {
            let offset = match cursor {
                Some(token) => decode_cursor(token)?,
                None => 0,
            };
            let page_end = offset.saturating_add(SESSION_LIST_PAGE_SIZE);
            let fetch_limit = page_end.saturating_add(1);
            let (store, _) = self.open_store()?;
            let all = store
                .list_page(cwd, fetch_limit, |_| true)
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
            let sessions = slice
                .iter()
                .map(|summary| SessionInfo {
                    session_id: summary.record.session_id.clone(),
                    cwd: summary
                        .record
                        .workspace
                        .as_deref()
                        .unwrap_or_else(|| Path::new(WORKSPACE_A))
                        .display()
                        .to_string(),
                    title: summary
                        .record
                        .title
                        .clone()
                        .or_else(|| summary.preview.clone()),
                    updated_at: Some(format_unix_ms_iso8601(summary.record.updated_at_ms)),
                })
                .collect();
            Ok(SessionListPage {
                sessions,
                next_cursor,
            })
        })
    }

    fn set_config_option<'a>(
        &'a self,
        session: &'a mut ActiveSession<Self::SessionState>,
        config_id: &'a str,
        value: &'a ConfigOptionValue,
    ) -> HostFuture<'a, Result<Vec<ConfigOption>, RpcError>> {
        Box::pin(async move {
            let ConfigOptionValue::Select(selected) = value else {
                return Err(RpcError::invalid_params(format!(
                    "{config_id} requires a string value"
                )));
            };
            let mutable_model = session.agent.capabilities().model != nanocode::Mutability::Fixed;
            match config_id {
                "thinking" => {
                    let thinking = parse_thinking(selected).ok_or_else(|| {
                        RpcError::invalid_params(format!("invalid thinking: {selected}"))
                    })?;
                    session
                        .agent
                        .set_thinking(thinking)
                        .await
                        .map_err(|error| RpcError::internal(error.to_string()))?;
                    session.state.thinking = thinking;
                }
                "model" => {
                    if selected == CLAUDE_MODEL {
                        return Ok(Self::active_options(session.state.thinking, mutable_model));
                    }
                    if !mutable_model {
                        return Err(RpcError::invalid_params(
                            "model is fixed for this session; start a new session to change models",
                        ));
                    }
                    return Err(RpcError::invalid_params(format!(
                        "unsupported model: {selected}"
                    )));
                }
                _ => {
                    return Err(RpcError::invalid_params(format!(
                        "unknown config option: {config_id}"
                    )));
                }
            }
            Ok(Self::active_options(session.state.thinking, mutable_model))
        })
    }

    fn close_session<'a>(
        &'a self,
        session: ActiveSession<Self::SessionState>,
    ) -> HostFuture<'a, Result<(), RpcError>> {
        Box::pin(async move {
            let _ = session.agent.flush().await;
            let _ = session.agent.shutdown().await;
            (session.state.shutdown)().await;
            Ok(())
        })
    }

    fn shutdown<'a>(&'a self) -> HostFuture<'a, Result<(), RpcError>> {
        Box::pin(async move {
            if let Some((store, _)) = &self.shared {
                let _ = store.flush().await;
            }
            let _ = &self.gates;
            Ok(())
        })
    }
}

fn parse_thinking(value: &str) -> Option<Thinking> {
    Thinking::ALL
        .into_iter()
        .find(|level| level.as_str().eq_ignore_ascii_case(value.trim()))
}

async fn send_json(tx: &mpsc::Sender<String>, value: &Value) -> Result<(), String> {
    let encoded = serde_json::to_string(value).map_err(|error| format!("encode: {error}"))?;
    tx.send(encoded)
        .await
        .map_err(|_| "server inbound closed".to_owned())
}

async fn recv_until_id(
    rx: &mut mpsc::Receiver<String>,
    expected_id: i64,
    updates: &mut Vec<Value>,
) -> Result<Value, String> {
    while let Some(line) = rx.recv().await {
        let parsed: Value =
            serde_json::from_str(&line).map_err(|error| format!("decode outbound: {error}"))?;
        if parsed.get("method").and_then(Value::as_str) == Some("session/update") {
            updates.push(parsed);
            continue;
        }
        if parsed.get("id").and_then(Value::as_i64) == Some(expected_id) {
            return Ok(parsed);
        }
        return Err(format!(
            "unexpected outbound message while waiting for id {expected_id}: {parsed}"
        ));
    }
    Err(format!("outbound closed before response id {expected_id}"))
}

async fn drive_phase_one(
    wire: Arc<Wire>,
    gates: Arc<nanocode_gatelog::MemoryGates>,
    stats: Arc<std::sync::atomic::AtomicU64>,
    update_counter: Arc<std::sync::atomic::AtomicU64>,
    session_out: Arc<nanocode_sync::Atom<String>>,
) -> Result<(), String> {
    let backend = SimAcpBackend::new(Arc::clone(&wire), Arc::clone(&gates))?;
    let (in_tx, in_rx) = mpsc::channel::<String>(CHANNEL_CAPACITY);
    let (out_tx, mut out_rx) = mpsc::channel::<String>(CHANNEL_CAPACITY);
    let server = AcpServer::new(backend);
    let server_task = nanocode_platform::spawn_task(async move { server.run(in_rx, out_tx).await });

    let mut updates = Vec::new();
    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session/new",
            "params": { "cwd": WORKSPACE_A, "mcpServers": [] }
        }),
    )
    .await?;
    let pre_init = recv_until_id(&mut out_rx, 1, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    if pre_init["error"]["code"].as_i64() != Some(-32600) {
        return Err(format!(
            "pre-init request did not return -32600: {pre_init}"
        ));
    }

    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "initialize",
            "params": { "protocolVersion": 1, "clientCapabilities": {} }
        }),
    )
    .await?;
    let init = recv_until_id(&mut out_rx, 2, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    if init["result"]["protocolVersion"].as_i64() != Some(1)
        || init["result"]["agentCapabilities"]["loadSession"].as_bool() != Some(true)
        || init["result"]["agentCapabilities"]["mcpCapabilities"]["sse"].as_bool() != Some(false)
    {
        return Err(format!("bad initialize result: {init}"));
    }

    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {
                "sessionId": "missing-session",
                "prompt": [{ "type": "text", "text": "hello" }]
            }
        }),
    )
    .await?;
    let unknown = recv_until_id(&mut out_rx, 3, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    if unknown["error"]["code"].as_i64() != Some(-32002)
        || unknown["error"]["data"]["sessionId"].as_str() != Some("missing-session")
    {
        return Err(format!("unknown session did not return -32002: {unknown}"));
    }

    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/new",
            "params": {
                "cwd": WORKSPACE_A,
                "mcpServers": [{ "type": "sse", "name": "bad", "url": "http://127.0.0.1/sse", "headers": [] }]
            }
        }),
    )
    .await?;
    let sse_rejected = recv_until_id(&mut out_rx, 4, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    if sse_rejected["error"]["code"].as_i64() != Some(-32602) {
        return Err(format!(
            "sse mcp server not rejected with -32602: {sse_rejected}"
        ));
    }

    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/new",
            "params": {
                "cwd": WORKSPACE_A,
                "mcpServers": [{ "name": "local", "command": "/bin/true", "args": [], "env": [] }],
                "configOptions": [{ "configId": "thinking", "value": "high" }]
            }
        }),
    )
    .await?;
    let created = recv_until_id(&mut out_rx, 5, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    let session_id = created["result"]["sessionId"]
        .as_str()
        .ok_or_else(|| format!("missing sessionId: {created}"))?
        .to_owned();
    session_out.set(session_id.clone());

    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "session/set_config_option",
            "params": { "sessionId": session_id, "configId": "thinking", "value": "low" }
        }),
    )
    .await?;
    let set_cfg = recv_until_id(&mut out_rx, 6, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    let thinking_updated = set_cfg["result"]["configOptions"]
        .as_array()
        .is_some_and(|opts| {
            opts.iter().any(|opt| {
                opt["id"].as_str() == Some("thinking")
                    && opt["currentValue"].as_str() == Some("low")
            })
        });
    if !thinking_updated {
        return Err(format!("config option did not update: {set_cfg}"));
    }

    let advertised_models: Vec<String> = created["result"]["configOptions"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|opt| opt["id"].as_str() == Some("model"))
        .and_then(|opt| opt["options"].as_array())
        .into_iter()
        .flatten()
        .filter_map(|choice| choice["value"].as_str().map(str::to_owned))
        .collect();
    if advertised_models.is_empty() {
        return Err(format!(
            "missing model configOption on session/new: {created}"
        ));
    }
    for (idx, model_value) in advertised_models.iter().enumerate() {
        let req_id = 600 + i64::try_from(idx).unwrap_or(0);
        send_json(
            &in_tx,
            &json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "session/set_config_option",
                "params": {
                    "sessionId": session_id,
                    "configId": "model",
                    "value": model_value
                }
            }),
        )
        .await?;
        let model_resp = recv_until_id(&mut out_rx, req_id, &mut updates).await?;
        stats.fetch_add(1, Ordering::Relaxed);
        if model_resp.get("error").is_some() {
            return Err(format!(
                "advertised model option {model_value} failed set_config_option: {model_resp}"
            ));
        }
    }
    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 650,
            "method": "session/set_config_option",
            "params": {
                "sessionId": session_id,
                "configId": "model",
                "value": ClaudeModel::Sonnet55.as_str()
            }
        }),
    )
    .await?;
    let fixed_model_err = recv_until_id(&mut out_rx, 650, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    if fixed_model_err["error"]["code"].as_i64() != Some(-32602) {
        return Err(format!(
            "changing fixed model did not return -32602: {fixed_model_err}"
        ));
    }

    in_tx
        .send("\u{FFFD}".to_owned())
        .await
        .map_err(|_| "server inbound closed".to_owned())?;
    let parse_err_line = out_rx
        .recv()
        .await
        .ok_or_else(|| "outbound closed before parse error".to_owned())?;
    let parse_err: Value = serde_json::from_str(&parse_err_line)
        .map_err(|error| format!("decode parse err: {error}"))?;
    if parse_err["error"]["code"].as_i64() != Some(-32700) {
        return Err(format!("malformed line did not return -32700: {parse_err}"));
    }

    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 60,
            "method": "session/load",
            "params": { "sessionId": session_id, "cwd": "/sim/missing", "mcpServers": [] }
        }),
    )
    .await?;
    let failed_reload = recv_until_id(&mut out_rx, 60, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    if failed_reload["error"]["code"].as_i64() != Some(-32602) {
        return Err(format!(
            "failed reload on active session did not return -32602: {failed_reload}"
        ));
    }

    updates.clear();
    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [
                    { "type": "text", "text": "hello acp" },
                    { "type": "resource_link", "uri": "file:///a.rs", "name": "a.rs" }
                ]
            }
        }),
    )
    .await?;
    let prompt_resp = recv_until_id(&mut out_rx, 7, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    update_counter.fetch_add(updates.len() as u64, Ordering::Relaxed);
    if prompt_resp["result"]["stopReason"].as_str() != Some("end_turn") {
        return Err(format!("prompt did not end_turn: {prompt_resp}"));
    }
    let saw_chunk = updates.iter().any(|u| {
        u["params"]["update"]["sessionUpdate"].as_str() == Some("agent_message_chunk")
            && u["params"]["update"]["content"]["text"]
                .as_str()
                .is_some_and(|text| text.contains("acp-reply-1"))
    });
    if !saw_chunk {
        return Err(format!("missing streamed agent_message_chunk: {updates:?}"));
    }
    for update in &updates {
        if update["params"]["update"]["sessionUpdate"].as_str() == Some("usage_update") {
            let used = update["params"]["update"]["used"]
                .as_u64()
                .unwrap_or(u64::MAX);
            let size = update["params"]["update"]["size"].as_u64().unwrap_or(0);
            if used > size {
                return Err(format!(
                    "usage_update used {used} exceeded size {size}: {update}"
                ));
            }
        }
    }

    updates.clear();
    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 70,
            "method": "session/load",
            "params": {
                "sessionId": session_id,
                "cwd": WORKSPACE_B,
                "mcpServers": []
            }
        }),
    )
    .await?;
    let idle_reloaded = recv_until_id(&mut out_rx, 70, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    update_counter.fetch_add(updates.len() as u64, Ordering::Relaxed);
    if idle_reloaded.get("error").is_some() {
        return Err(format!(
            "same-process idle session/load failed: {idle_reloaded}"
        ));
    }
    let replayed_idle = updates.iter().any(|u| {
        u["params"]["update"]["sessionUpdate"].as_str() == Some("agent_message_chunk")
            && u["params"]["update"]["content"]["text"]
                .as_str()
                .is_some_and(|text| text.contains("acp-reply-1"))
    });
    if !replayed_idle {
        return Err(format!(
            "same-process idle session/load did not replay history: {updates:?}"
        ));
    }

    updates.clear();
    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 71,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "after same-process idle reload" }]
            }
        }),
    )
    .await?;
    let after_idle_reload = recv_until_id(&mut out_rx, 71, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    update_counter.fetch_add(updates.len() as u64, Ordering::Relaxed);
    if after_idle_reload["result"]["stopReason"].as_str() != Some("end_turn") {
        return Err(format!(
            "prompt after idle reload failed: {after_idle_reload}"
        ));
    }

    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 72,
            "method": "session/close",
            "params": { "sessionId": session_id }
        }),
    )
    .await?;
    let closed_same = recv_until_id(&mut out_rx, 72, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    if closed_same.get("error").is_some() {
        return Err(format!("same-process session/close failed: {closed_same}"));
    }

    updates.clear();
    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 73,
            "method": "session/load",
            "params": {
                "sessionId": session_id,
                "cwd": WORKSPACE_A,
                "mcpServers": []
            }
        }),
    )
    .await?;
    let reopened_same = recv_until_id(&mut out_rx, 73, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    update_counter.fetch_add(updates.len() as u64, Ordering::Relaxed);
    if reopened_same.get("error").is_some() {
        return Err(format!(
            "same-process close then session/load failed: {reopened_same}"
        ));
    }
    let replayed_reopen = updates.iter().any(|u| {
        u["params"]["update"]["sessionUpdate"].as_str() == Some("agent_message_chunk")
            && u["params"]["update"]["content"]["text"]
                .as_str()
                .is_some_and(|text| text.contains("acp-reply-2"))
    });
    if !replayed_reopen {
        return Err(format!(
            "same-process close then load did not replay latest turn: {updates:?}"
        ));
    }

    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "session/list",
            "params": { "cwd": WORKSPACE_A }
        }),
    )
    .await?;
    let listed = recv_until_id(&mut out_rx, 8, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    let found = listed["result"]["sessions"]
        .as_array()
        .is_some_and(|items| {
            items
                .iter()
                .any(|item| item["sessionId"].as_str() == Some(session_id.as_str()))
        });
    if !found {
        return Err(format!(
            "session/list did not include {session_id}: {listed}"
        ));
    }

    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "session/list",
            "params": { "cwd": WORKSPACE_B }
        }),
    )
    .await?;
    let other_ws = recv_until_id(&mut out_rx, 9, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    if !other_ws["result"]["sessions"]
        .as_array()
        .is_some_and(Vec::is_empty)
    {
        return Err(format!("workspace B filter leaked workspace A: {other_ws}"));
    }

    wire.hang.store(true, Ordering::Release);
    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "slow turn to cancel" }]
            }
        }),
    )
    .await?;
    nanocode_platform::sleep(Duration::from_millis(50)).await;
    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": { "sessionId": session_id }
        }),
    )
    .await?;
    let cancelled_resp = recv_until_id(&mut out_rx, 10, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    if cancelled_resp["result"]["stopReason"].as_str() != Some("cancelled") {
        return Err(format!(
            "cancelled turn did not return stopReason cancelled: {cancelled_resp}"
        ));
    }

    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "turn interrupted by crash" }]
            }
        }),
    )
    .await?;
    nanocode_platform::sleep(CRASH_AFTER).await;
    drop(in_tx);
    drop(server_task);
    Ok(())
}

async fn drive_phase_two(
    wire: Arc<Wire>,
    gates: Arc<nanocode_gatelog::MemoryGates>,
    session_id: String,
    stats: Arc<std::sync::atomic::AtomicU64>,
    update_counter: Arc<std::sync::atomic::AtomicU64>,
) -> Result<(), String> {
    let calls_before_load = wire.calls.load(Ordering::Acquire);
    let backend = SimAcpBackend::new(Arc::clone(&wire), Arc::clone(&gates))?;
    let (in_tx, in_rx) = mpsc::channel::<String>(CHANNEL_CAPACITY);
    let (out_tx, mut out_rx) = mpsc::channel::<String>(CHANNEL_CAPACITY);
    let server = AcpServer::new(backend);
    let server_task = nanocode_platform::spawn_task(async move { server.run(in_rx, out_tx).await });

    let mut updates = Vec::new();
    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": 1, "clientCapabilities": {} }
        }),
    )
    .await?;
    let _ = recv_until_id(&mut out_rx, 1, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);

    updates.clear();
    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/load",
            "params": {
                "sessionId": session_id,
                "cwd": WORKSPACE_A,
                "mcpServers": []
            }
        }),
    )
    .await?;
    let loaded = recv_until_id(&mut out_rx, 2, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    update_counter.fetch_add(updates.len() as u64, Ordering::Relaxed);
    if loaded.get("error").is_some() {
        return Err(format!("session/load failed: {loaded}"));
    }
    let replayed_assistant = updates.iter().any(|u| {
        u["params"]["update"]["sessionUpdate"].as_str() == Some("agent_message_chunk")
            && u["params"]["update"]["content"]["text"]
                .as_str()
                .is_some_and(|text| text.contains("acp-reply-1"))
    });
    if !replayed_assistant {
        return Err(format!("session/load did not replay history: {updates:?}"));
    }

    updates.clear();
    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{ "type": "text", "text": "fresh prompt after load" }]
            }
        }),
    )
    .await?;
    let after_load = recv_until_id(&mut out_rx, 3, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    update_counter.fetch_add(updates.len() as u64, Ordering::Relaxed);
    if after_load["result"]["stopReason"].as_str() != Some("end_turn") {
        return Err(format!("prompt after load failed: {after_load}"));
    }
    let calls_after = wire.calls.load(Ordering::Acquire);
    if calls_after != calls_before_load + 1 {
        return Err(format!(
            "interrupted turn was silently replayed on session/load: calls went from {calls_before_load} to {calls_after}"
        ));
    }

    send_json(
        &in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/close",
            "params": { "sessionId": session_id }
        }),
    )
    .await?;
    let closed = recv_until_id(&mut out_rx, 4, &mut updates).await?;
    stats.fetch_add(1, Ordering::Relaxed);
    if closed.get("error").is_some() {
        return Err(format!("session/close failed: {closed}"));
    }

    drop(in_tx);
    let _ = server_task.await;

    let backend_pipe = SimAcpBackend::new(Arc::clone(&wire), Arc::clone(&gates))?;
    let (pipe_in_tx, pipe_in_rx) = mpsc::channel::<String>(CHANNEL_CAPACITY);
    let (pipe_out_tx, pipe_out_rx) = mpsc::channel::<String>(CHANNEL_CAPACITY);
    let pipe_server = AcpServer::new(backend_pipe);
    let pipe_task =
        nanocode_platform::spawn_task(
            async move { pipe_server.run(pipe_in_rx, pipe_out_tx).await },
        );
    drop(pipe_out_rx);
    send_json(
        &pipe_in_tx,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": 1, "clientCapabilities": {} }
        }),
    )
    .await?;
    let _ = pipe_task.await;
    drop(pipe_in_tx);
    Ok(())
}

fn make_agent_event(
    kind: nanocode::agent::events::AgentEventKind,
    payload: Value,
) -> Result<nanocode::agent::events::AgentEvent, String> {
    let encoded = nanocode::agent::events::EventPayload::encode(&payload)
        .map_err(|error| format!("encode event: {error}"))?;
    Ok(nanocode::agent::events::AgentEvent {
        protocol_version: 1,
        request_id: Arc::from("sim-req"),
        seq: 1,
        kind,
        payload: encoded,
    })
}

fn verify_tool_cards() -> Result<(), String> {
    use nanocode::agent::events::AgentEventKind::{ToolCall, ToolResult};
    use nanocode::agent::session::{ToolOutcome, TranscriptItem};
    use nanocode_agent_host::acp::{
        ToolKind, TurnStreamMapper, classify_tool_kind, replay_transcript_with,
    };
    use nanocode_agent_host::tool_display::{describe_tool, resolve_path};

    fn get<'a>(v: &'a [Value], id: &str, su: &str) -> Result<&'a Value, String> {
        v.iter()
            .find(|u| u["toolCallId"] == id && u["sessionUpdate"] == su)
            .ok_or_else(|| format!("missing {id} {su}"))
    }
    let chk = |ok: bool, msg: &str| if ok { Ok(()) } else { Err(msg.to_owned()) };
    let call = |id: &str, tool: &str, a: Value| {
        make_agent_event(
            ToolCall,
            json!({"call_id": id, "tool": tool, "arguments": a, "model_call_index": 0}),
        )
    };
    let res = |id: &str, tool: &str, st: &str, r: Value, s: Value| {
        make_agent_event(
            ToolResult,
            json!({"call_id": id, "tool": tool, "status": st, "duration_ns": 100, "result": r, "structured_result": s}),
        )
    };
    let to_j = |v: &[nanocode_agent_host::acp::SessionUpdate]| {
        v.iter()
            .map(|u| serde_json::to_value(u).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()
    };
    let cwd = Path::new(WORKSPACE_A);
    let mut live = TurnStreamMapper::for_replay(cwd, true);
    let mut out = Vec::new();
    let cmd = "set -e\necho \"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\"\nprintf \"%s\\n\" done";
    let ok_p = "*** Begin Patch\n*** Update File: invoice.py\n@@\n-old1\n+new1\n@@\n-old2\n+new2\n*** Add File: extra.py\n+x = 1\n*** Delete File: dead.py\n*** Update File: old.py\n*** Move to: moved.py\n@@\n-a\n+b\n*** End Patch";
    let bad_p = "*** Begin Patch\n*** Update File: invoice.py\n@@\n-nope\n+bad\n*** End Patch";
    let blk = |t: &str| json!({"content_blocks": [{"type": "text", "text": t}]});
    let cl = format!("{WORKSPACE_A}/CHANGELOG.md");
    for ev in &[
        call(
            "c1",
            "exec",
            json!(
                "const r = await tools.exec_command({cmd}); text('--- sec ---'); text('exit_code=' + r.exit_code);"
            ),
        )?,
        call("c1/code-1", "exec_command", json!({"cmd": cmd}))?,
        res(
            "c1/code-1",
            "exec_command",
            "completed",
            json!("Chunk ID: a\nWall time: 0.1s\nProcess exited with code 1\nOutput:\nFAILED\n"),
            json!({"exit_code": 1, "output": "FAILED\n"}),
        )?,
        call("c1/code-2", "apply_patch", json!(ok_p))?,
        res(
            "c1/code-2",
            "apply_patch",
            "completed",
            json!("Success (verification failed test)"),
            json!({}),
        )?,
        call("c1/code-3", "apply_patch", json!(bad_p))?,
        res(
            "c1/code-3",
            "apply_patch",
            "failed",
            json!("apply_patch verification failed: context not found"),
            Value::Null,
        )?,
        res(
            "c1",
            "exec",
            "completed",
            json!(
                "Script completed\nWall time 0.1s\nOutput:\n--- sec ---\nexit_code=1\nError: caught\n"
            ),
            Value::Null,
        )?,
        call("solo", "exec", json!({"code": "text(6 * 7);"}))?,
        res(
            "solo",
            "exec",
            "completed",
            blk("Script completed\nWall time 0.0s\nOutput:\n42"),
            Value::Null,
        )?,
        call("thr", "exec", json!({"code": "throw new Error('boom');"}))?,
        res(
            "thr",
            "exec",
            "failed",
            blk("Script failed\nWall time 0.0s\nOutput:\nScript error:\nError: boom"),
            Value::Null,
        )?,
        call("yc", "exec", json!({"code": "text('before');"}))?,
        res(
            "yc",
            "exec",
            "completed",
            json!("Script running with cell ID 7\nWall time 0.1s\nOutput:\nbefore"),
            Value::Null,
        )?,
        call("yw", "wait", json!({"cell_id": "7"}))?,
        res(
            "yw",
            "wait",
            "completed",
            json!("Script completed\nWall time 0.2s\nOutput:\nafter"),
            Value::Null,
        )?,
        call("cb", "Bash", json!({"command": "echo ok"}))?,
        res(
            "cb",
            "Bash",
            "completed",
            blk("ok\n"),
            json!({"stdout": "ok\n", "stderr": "", "exit_code": 0}),
        )?,
        call(
            "bg",
            "Bash",
            json!({"command": "sleep 9", "run_in_background": true}),
        )?,
        res(
            "bg",
            "Bash",
            "completed",
            json!("{\"background\":true,\"task_id\":\"t1\",\"stdout\":\"started\"}"),
            Value::Null,
        )?,
        call("w1", "Write", json!({"file_path": cl, "content": "v1\n"}))?,
        res("w1", "Write", "completed", json!("Wrote"), Value::Null)?,
        call("w2", "Write", json!({"file_path": cl, "content": "v2\n"}))?,
        res(
            "w2",
            "Write",
            "completed",
            json!("Wrote"),
            json!({"originalFile": "v1\n"}),
        )?,
        res(
            "orphan-1",
            "Bash",
            "unknown",
            json!("HOST_CRASHED"),
            Value::Null,
        )?,
    ] {
        out.extend(live.map_event(ev));
    }
    out.extend(live.finish_turn(false));
    live.begin_turn(true);
    for ev in &[
        call(
            "stale-stdin",
            "write_stdin",
            json!({"session_id": 42, "chars": ""}),
        )?,
        res(
            "stale-stdin",
            "write_stdin",
            "completed",
            json!("Chunk ID: z\nWall time: 0.1s\nProcess exited with code 1\nOutput:\nbroke\n"),
            json!({"exit_code": 1, "output": "broke\n"}),
        )?,
        call("hang", "bash", json!({"command": "sleep 25"}))?,
    ] {
        out.extend(live.map_event(ev));
    }
    out.extend(live.finish_turn(true));
    let lj = to_j(&out)?;
    chk(
        !lj.iter().any(|u| u["toolCallId"] == "c1"),
        "leaked outer c1",
    )?;
    let cmd_c = get(&lj, "c1/code-1", "tool_call")?;
    chk(
        cmd_c["title"] == cmd
            && cmd_c["name"] == "exec_command"
            && cmd_c["content"][0]["type"] == "terminal"
            && cmd_c["_meta"]["terminal_info"]["terminal_id"] == "c1/code-1",
        "bad terminal call",
    )?;
    chk(
        lj.iter().any(|u| {
            u["toolCallId"] == "c1/code-1" && u["_meta"]["terminal_output"]["data"] == "FAILED\n"
        }),
        "bad terminal_output",
    )?;
    chk(
        lj.iter().any(|u| {
            u["toolCallId"] == "c1/code-1"
                && u["status"] == "failed"
                && u["_meta"]["terminal_exit"]["exit_code"] == 1
        }),
        "bad terminal_exit",
    )?;
    chk(
        lj.iter().any(|u| {
            u["toolCallId"] == "cb"
                && u["status"] == "completed"
                && u["_meta"]["terminal_exit"]["exit_code"] == 0
        }),
        "claude Bash missing exit_code 0",
    )?;
    chk(
        lj.iter()
            .any(|u| u["toolCallId"] == "bg" && u["_meta"]["terminal_exit"]["exit_code"].is_null()),
        "background Bash got synthetic exit_code 0",
    )?;
    chk(
        lj.iter().any(|u| {
            u["toolCallId"] == "hang"
                && u["status"] == "failed"
                && u["_meta"]["terminal_exit"]["terminal_id"] == "hang"
        }),
        "cancelled command stuck in_progress",
    )?;
    let ok_u = get(&lj, "c1/code-2", "tool_call_update")?;
    let diffs = ok_u["content"].as_array().ok_or("no diffs")?;
    let inv_n = diffs
        .iter()
        .filter(|d| d["type"] == "diff" && d["path"] == format!("{WORKSPACE_A}/invoice.py"))
        .count();
    let add_ok = diffs
        .iter()
        .any(|d| d["path"] == format!("{WORKSPACE_A}/extra.py") && d["oldText"].is_null());
    let mv_ok = diffs
        .iter()
        .any(|d| d["path"] == format!("{WORKSPACE_A}/moved.py"));
    let fake = diffs.iter().any(|d| {
        d["oldText"]
            .as_str()
            .is_some_and(|s| s.contains("[file deleted]") || s.contains("[moved"))
    });
    chk(
        ok_u["status"] == "completed" && inv_n == 2 && add_ok && mv_ok && !fake,
        "bad multi-file diffs or false-positive failure",
    )?;
    let bad_u = get(&lj, "c1/code-3", "tool_call_update")?;
    chk(
        bad_u["status"] == "failed"
            && !bad_u["content"]
                .as_array()
                .is_some_and(|a| a.iter().any(|i| i["type"] == "diff"))
            && bad_u["title"]
                .as_str()
                .is_some_and(|t| t.contains("context not found")),
        "bad fail patch",
    )?;
    let solo_c = get(&lj, "solo", "tool_call")?;
    chk(
        solo_c["kind"] == "other"
            && solo_c.get("rawInput").is_none()
            && get(&lj, "solo", "tool_call_update")?["content"][0]["content"]["text"]
                .as_str()
                .is_some_and(|t| t.contains("42")),
        "bad solo script card",
    )?;
    let thr_u = get(&lj, "thr", "tool_call_update")?;
    let thr_t = thr_u["content"][0]["content"]["text"]
        .as_str()
        .unwrap_or_default();
    chk(
        thr_u["status"] == "failed"
            && thr_t.contains("Error: boom")
            && !thr_t.contains("Script error:"),
        "bad throw card",
    )?;
    let yc_t = get(&lj, "yc", "tool_call_update")?["content"][0]["content"]["text"]
        .as_str()
        .unwrap_or_default();
    chk(
        yc_t.contains("before") && yc_t.contains("after"),
        "yielded cell dropped pre-yield output",
    )?;
    let w1_u = get(&lj, "w1", "tool_call_update")?;
    chk(
        w1_u["content"][0]["type"] == "content"
            && w1_u["content"][0]["content"]["text"]
                .as_str()
                .is_some_and(|t| t.contains("v1")),
        "whole-file write must emit code block not fake diff",
    )?;
    chk(
        get(&lj, "w2", "tool_call_update")?["content"][0]["oldText"] == "v1\n",
        "write with originalFile did not emit diff",
    )?;
    chk(
        get(&lj, "orphan-1", "tool_call").is_ok()
            && get(&lj, "orphan-1", "tool_call_update")?["status"] == "failed",
        "orphan ToolResult missing ToolCall",
    )?;
    chk(
        get(&lj, "stale-stdin", "tool_call").is_ok()
            && get(&lj, "stale-stdin", "tool_call_update")?["status"] == "failed",
        "untracked write_stdin failure dropped",
    )?;
    let tr = |id: &str, n: &str, a: Value| TranscriptItem::Tool {
        call_id: id.into(),
        name: n.into(),
        arguments: a.to_string(),
        parent_call_id: None,
    };
    let tr_r = |id: &str, o: Value, outcome: ToolOutcome| TranscriptItem::ToolResult {
        call_id: id.into(),
        output: o.to_string(),
        outcome,
    };
    let codex_gate = json!({"output": [{"type": "input_text", "text": "Script completed\nWall time 0.0 seconds\nOutput:\n"}, {"type": "input_text", "text": "hello-codex"}], "success": true, "structured_result": null});
    let pi_read_gate = json!({"tool_name": "read", "content": [{"type": "text", "text": "__pycache__/\n"}], "is_error": false, "success": true});
    let pi_fail_gate = json!({"tool_name": "bash", "content": [{"type": "text", "text": "FAIL\n\nCommand exited with code 1"}], "is_error": true, "success": false});
    let pi_ok_gate = json!({"tool_name": "bash", "content": [{"type": "text", "text": "OK\n"}], "is_error": false, "success": true});
    let hist = [
        tr(
            "cs",
            "exec",
            json!({"type": "tool_use", "id": "cs", "name": "exec", "input": {"code": "text('hello-codex');"}}),
        ),
        tr_r("cs", codex_gate, ToolOutcome::Completed),
        tr(
            "pr",
            "read",
            json!({"path": format!("{WORKSPACE_A}/.gitignore")}),
        ),
        tr_r("pr", pi_read_gate, ToolOutcome::Completed),
        tr("pb1", "bash", json!({"command": "false"})),
        tr_r("pb1", pi_fail_gate, ToolOutcome::Failed),
        tr("pb2", "bash", json!({"command": "echo OK"})),
        tr_r("pb2", pi_ok_gate, ToolOutcome::Completed),
        tr("g1", "Glob", json!({"pattern": "**/*"})),
        TranscriptItem::ToolResult {
            call_id: "g1".into(),
            output: "invoice.py".into(),
            outcome: ToolOutcome::Completed,
        },
    ];
    let rep = to_j(&replay_transcript_with(&hist, cwd, true))?;
    let cs_t = get(&rep, "cs", "tool_call_update")?["content"][0]["content"]["text"]
        .as_str()
        .unwrap_or_default();
    chk(
        get(&rep, "cs", "tool_call")?["kind"] == "other"
            && cs_t.contains("hello-codex")
            && !cs_t.contains("input_text")
            && !cs_t.contains("Script completed"),
        "gate envelope leaked in replay",
    )?;
    chk(
        get(&rep, "pr", "tool_call_update")?["content"][0]["content"]["text"] == "__pycache__/\n",
        "pi read gate envelope leaked",
    )?;
    chk(
        rep.iter()
            .any(|u| u["toolCallId"] == "pb1" && u["_meta"]["terminal_output"]["data"] == "FAIL")
            && rep.iter().any(|u| {
                u["toolCallId"] == "pb1"
                    && u["status"] == "failed"
                    && u["_meta"]["terminal_exit"]["exit_code"] == 1
            }),
        "pi failing bash replay broken",
    )?;
    chk(
        rep.iter()
            .any(|u| u["toolCallId"] == "pb2" && u["_meta"]["terminal_output"]["data"] == "OK\n")
            && rep.iter().any(|u| {
                u["toolCallId"] == "pb2"
                    && u["status"] == "completed"
                    && u["_meta"]["terminal_exit"]["exit_code"] == 0
            }),
        "pi clean bash replay broken",
    )?;
    let bt = char::from(b'`');
    chk(
        get(&rep, "g1", "tool_call")?["title"] == format!("Find {bt}**/*{bt}"),
        "glob not backticked",
    )?;
    chk(
        resolve_path(Path::new("/work"), "../../etc/passwd") == Path::new("/etc/passwd")
            && resolve_path(Path::new(""), "../../a") == Path::new("../../a"),
        "resolve_path excess .. broken",
    )?;
    chk(
        classify_tool_kind("cat") == ToolKind::Read
            && classify_tool_kind("rg") == ToolKind::Search
            && classify_tool_kind("http_get") == ToolKind::Fetch,
        "classify_tool_kind fallback broken",
    )?;
    chk(
        describe_tool(
            "write_stdin",
            &json!({"session_id": 1, "chars": "a\n\u{1b}\u{03}"}),
        )
        .input
            == "a⏎\n⎋^C",
        "TUI visible_input regression",
    )?;
    chk(
        describe_tool(
            "Edit",
            &json!({"file_path": "a.py", "old_string": "x", "new_string": "y"}),
        )
        .input
            == "*** Update File: a.py\n@@\n-x\n+y\n",
        "TUI lines_patch regression",
    )?;
    chk(describe_tool("update_plan", &json!({"plan": [{"step": "a", "status": "completed"}, {"step": "b", "status": "in_progress"}, {"step": "c", "status": "pending"}]})).input == "✓ a\n▸ b\n○ c", "TUI steps regression")?;
    Ok(())
}

fn run_epoch<F>(
    seed: u64,
    clock: &Arc<Clock>,
    label: &str,
    crash_after: Option<Duration>,
    work: F,
) -> (Ended, Option<Result<(), String>>)
where
    F: std::future::Future<Output = Result<(), String>> + Send + 'static,
{
    let outcome = Arc::new(nanocode_sync::Atom::new(None::<Result<(), String>>));
    let slot = Arc::clone(&outcome);
    let task: Task<'_> = Box::pin(async move {
        slot.set(Some(work.await));
    });
    let crash_at = crash_after
        .map(|duration| clock.now_ns() + u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX));
    let ended =
        Executor::new(Arc::clone(clock), Rng::derive(seed, label)).run(vec![task], crash_at);
    let result = outcome.get();
    (ended, (*result).clone())
}

fn simulate(seed: u64, mutation: AcpMutation) -> AcpOutcome {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut rng = Rng::derive(seed, "acp");
    let delay_ms = rng.range(1, 25);
    let shape = format!("acp-delay-{delay_ms}ms");
    let wire = Arc::new(Wire {
        hang: AtomicBool::new(false),
        calls: AtomicU64::new(0),
        delay_ms,
    });
    let gates = Arc::new(nanocode_gatelog::MemoryGates::new());
    let responses = Arc::new(AtomicU64::new(0));
    let updates = Arc::new(AtomicU64::new(0));
    let session_id = Arc::new(nanocode_sync::Atom::new(String::new()));

    let (ended1, res1) = run_epoch(
        seed,
        &clock,
        "acp-phase-1",
        Some(CRASH_AFTER),
        drive_phase_one(
            Arc::clone(&wire),
            Arc::clone(&gates),
            Arc::clone(&responses),
            Arc::clone(&updates),
            Arc::clone(&session_id),
        ),
    );
    let wrong = match (ended1, res1) {
        (Ended::Crashed, None) => {
            wire.hang.store(false, Ordering::Release);
            let sid = (*session_id.get()).clone();
            if sid.is_empty() {
                Some("phase 1 crashed before creating a session".to_owned())
            } else {
                let (ended2, res2) = run_epoch(
                    seed,
                    &clock,
                    "acp-phase-2",
                    None,
                    drive_phase_two(
                        Arc::clone(&wire),
                        Arc::clone(&gates),
                        sid,
                        Arc::clone(&responses),
                        Arc::clone(&updates),
                    ),
                );
                match (ended2, res2) {
                    (Ended::Finished, Some(Ok(()))) => verify_tool_cards().err(),
                    (Ended::Finished, Some(Err(error))) => Some(error),
                    (ended, other) => Some(format!("phase 2 ended {ended:?} with {other:?}")),
                }
            }
        }
        (Ended::Finished, Some(Err(error))) => Some(error),
        (ended, other) => Some(format!("phase 1 ended {ended:?} with {other:?}")),
    };
    nanocode_agent_host::sim::mutate(nanocode_agent_host::sim::Mutation::None);
    let resp_count = responses.load(Ordering::Relaxed);
    let upd_count = updates.load(Ordering::Relaxed);
    let mut digest = fnv(FNV_OFFSET, shape.as_bytes());
    digest = fnv(digest, &resp_count.to_le_bytes());
    digest = fnv(digest, &upd_count.to_le_bytes());
    digest = fnv(digest, &wire.calls.load(Ordering::Relaxed).to_le_bytes());
    AcpOutcome {
        digest,
        wrong,
        stats: AcpStats {
            seeds: 1,
            responses: resp_count,
            updates: upd_count,
        },
        shape,
    }
}

pub fn run_seed(seed: u64, mutation: AcpMutation) -> AcpOutcome {
    let outcome = std::panic::catch_unwind(|| simulate(seed, mutation)).unwrap_or_else(|panic| {
        nanocode_agent_host::sim::mutate(nanocode_agent_host::sim::Mutation::None);
        let message = panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|text| (*text).to_owned()))
            .unwrap_or_default();
        AcpOutcome {
            digest: 0,
            wrong: Some(format!("panic: {message}")),
            stats: AcpStats::default(),
            shape: String::new(),
        }
    });
    while !crate::host::spawned().is_empty() {}
    outcome
}

pub fn judge(
    seed: u64,
    mutation: AcpMutation,
    twice: bool,
    verbose: bool,
    totals: &mut AcpStats,
) -> Option<String> {
    let first = run_seed(seed, mutation);
    totals.add(&first.stats);
    if verbose {
        println!("seed {seed} digest {:016x} {}", first.digest, first.shape);
    }
    if first.wrong.is_some() || !twice {
        return first
            .wrong
            .map(|message| format!("{} :: {message}", first.shape));
    }
    let second = crate::host::second_pass(|| run_seed(seed, mutation));
    (second.digest != first.digest || second.wrong.is_some()).then(|| {
        format!(
            "{} :: nondeterminism: trace digest {:016x} then {:016x}",
            first.shape, first.digest, second.digest
        )
    })
}

pub fn replay(seed: u64, mutation: AcpMutation) -> String {
    let mut command = format!("nanocode-sim --scenario acp --seed {seed}");
    if mutation != AcpMutation::None {
        command.push_str(" --mutation ");
        command.push_str(mutation.name());
    }
    command
}

pub fn report(
    seeds: &Range<u64>,
    passed: u64,
    failed: u64,
    twice: bool,
    mutation: AcpMutation,
    totals: &AcpStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=acp mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        AcpMutation::None if failed == 0 => ExitCode::SUCCESS,
        AcpMutation::None => ExitCode::FAILURE,
        _ if failed > 0 => {
            println!("MUTATION {} caught by {failed} seeds", mutation.name());
            ExitCode::SUCCESS
        }
        _ => {
            println!("MUTATION {} NOT caught", mutation.name());
            ExitCode::FAILURE
        }
    }
}
