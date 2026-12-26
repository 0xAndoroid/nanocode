use super::*;
use nanocode_durability::facts::fold_facts;
use nanocode_tool_host::{
    ToolContext, ToolDefinition, ToolExposure, ToolInput, ToolOutput,
    embedded::{CodeModeExecution, CodeModeHost, CodeModeHostError, EmbeddedToolMode, HostFuture},
};

struct ToggleRemoteHost {
    connected: Arc<AtomicBool>,
}

impl CodeModeHost for ToggleRemoteHost {
    fn tool_mode(&self) -> EmbeddedToolMode {
        EmbeddedToolMode::Direct
    }

    fn requires_hand(&self, session_id: &str) -> bool {
        session_id == SESSION
    }

    fn tool_definitions(&self, session_id: &str) -> Result<Vec<ToolDefinition>, CodeModeHostError> {
        if session_id != SESSION {
            return Ok(Vec::new());
        }
        if !self.connected.load(Ordering::Acquire) {
            return Err(CodeModeHostError::new(
                "hand `sandbox` selected for this session is not connected; nothing was dispatched",
            ));
        }
        Ok(vec![ToolDefinition::function(
            TOOL,
            "Probe the ledger",
            json!({"type": "object", "properties": {}}),
        )])
    }

    fn execute<'a>(
        &'a self,
        _source: &'a str,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async { Err(CodeModeHostError::new("unused")) })
    }

    fn execute_tool<'a>(
        &'a self,
        _name: &'a str,
        _input: ToolInput,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<ToolOutput, CodeModeHostError>> {
        Box::pin(async move {
            self.connected.store(false, Ordering::Release);
            Ok(ToolOutput::text(RESULT))
        })
    }
}

async fn hand_disconnect_between_rounds() -> Result<(), String> {
    let connected = Arc::new(AtomicBool::new(true));
    let host = Arc::new(ToggleRemoteHost {
        connected: Arc::clone(&connected),
    });
    let gates = Arc::new(MemoryGates::new());
    let facts = gate_facts(Arc::clone(&gates) as SharedGates);
    let wire = Wire::new(false);
    let tools = Tools::builder()
        .without_defaults()
        .code_mode_host(host)
        .exposure(ToolExposure::DirectOnly)
        .build()
        .map_err(failed("tools"))?;
    let harness = PiHarness::new()
        .anthropic(AnthropicEndpoint {
            base_url: "https://api.anthropic.com".to_owned(),
            api_key: Some("sim-key".to_owned()),
            subscription: false,
        })
        .sender(Arc::new(Sender(Arc::clone(&wire))))
        .workspace(std::env::temp_dir());
    let runtime = Nanocode::builder(crate::context())
        .gates(Arc::clone(&facts))
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .tools(tools)
        .pi(harness)
        .for_backend::<Pi>()
        .model(CLAUDE_MODEL.to_owned())
        .build()
        .map_err(failed("runtime build"))?;
    let (agent, session_events) = runtime
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(failed("open"))?;
    drop(session_events);
    facts.log(SESSION).claim().await.map_err(failed("claim"))?;

    let mut turn = agent
        .prompt(PromptRequest::new("mark-drop TOOLS").request_id("mark-drop"))
        .await
        .map_err(failed("prompt"))?;
    let mut events = Vec::new();
    while let Some(event) = nanocode_sync::StreamExt::next(&mut turn).await {
        events.push(event);
    }
    let result = turn.await;
    match &result {
        Err(NanocodeError::InvalidRequest(message)) if message.contains("not connected") => {}
        other => {
            return Err(format!(
                "hand disconnect between rounds ended {other:?}, not disconnected InvalidRequest"
            ));
        }
    }
    if wire.requests() != 1 {
        return Err(format!(
            "hand disconnect between rounds sent {} model requests, not 1",
            wire.requests()
        ));
    }
    let ends = (
        count(&events, AgentEventKind::RunError),
        count(&events, AgentEventKind::RunFailed),
    );
    let kinds: Vec<_> = events.iter().map(|event| event.kind).collect();
    if ends != (1, 1) || !kinds.ends_with(&[AgentEventKind::RunError, AgentEventKind::RunFailed]) {
        return Err(format!(
            "hand disconnect between rounds emitted terminal events {ends:?} (tail {:?})",
            &kinds[kinds.len().saturating_sub(4)..]
        ));
    }
    let folded = fold_facts::<PiFold>(&*facts.log(SESSION))
        .await
        .map_err(failed("fold"))?;
    let results = folded
        .state()
        .messages
        .iter()
        .filter(|message| matches!(message, nanocode_backend_pi::PiMessage::ToolResult { .. }))
        .count();
    if results != 2 {
        return Err(format!(
            "hand disconnect between rounds left {results} tool results in log, not 2"
        ));
    }
    agent.shutdown().await.map_err(failed("shutdown"))?;
    runtime.shutdown().await.map_err(failed("runtime shutdown"))
}

async fn store_refusal_in_turn_loop() -> Result<(), String> {
    let store = Arc::new(Store::default());
    let session = Session::on_store(&store).await?;
    session.wire.hold_tool.store(true, Ordering::Release);
    let mut turn = session
        .prompt("mark-refused-store TOOLS", "mark-refused-store")
        .await?;
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    store.refusals.store(1, Ordering::Release);
    session.wire.hold_tool.store(false, Ordering::Release);

    let mut events = Vec::new();
    while let Some(event) = nanocode_sync::StreamExt::next(&mut turn).await {
        events.push(event);
    }
    if turn.await.is_ok() {
        return Err("turn succeeded despite store refusal in turn loop".to_owned());
    }
    let ends = (
        count(&events, AgentEventKind::RunError),
        count(&events, AgentEventKind::RunFailed),
    );
    let kinds: Vec<_> = events.iter().map(|event| event.kind).collect();
    if ends != (1, 1) || !kinds.ends_with(&[AgentEventKind::RunError, AgentEventKind::RunFailed]) {
        return Err(format!(
            "store refusal in turn loop emitted terminal events {ends:?} (tail {:?})",
            &kinds[kinds.len().saturating_sub(4)..]
        ));
    }
    session.close().await
}

pub(super) const CASES: &[Case] = &[
    ("hand disconnect between rounds emits RunFailed", || {
        Box::pin(hand_disconnect_between_rounds())
    }),
    ("store refusal in turn loop emits RunFailed", || {
        Box::pin(store_refusal_in_turn_loop())
    }),
];
