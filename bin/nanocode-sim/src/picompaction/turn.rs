use super::*;
use nanocode_agent_core::input::PromptMessage;
use nanocode_backend_pi::durability::prompt_messages;
use nanocode_durability::{
    Committed, MemoryStore, OwnedState, OwnerId, OwnerToken, StateCommit, StateStore, StoreRecord,
    StoredState, facts::fold_facts,
};
use nanocode_tool_host::{
    ToolContext, ToolDefinition, ToolExposure, ToolInput, ToolOutput,
    embedded::{CodeModeExecution, CodeModeHost, CodeModeHostError, EmbeddedToolMode, HostFuture},
};

const RUNNER_PREFIX: &str = "Runner ";
const RUNNER_NOTICE: &str = "Runner hand linux connected";

async fn transcript_notices(agent: &Agent) -> Result<usize, String> {
    let transcript = agent.transcript().await.map_err(failed("transcript"))?;
    Ok(transcript
        .iter()
        .filter(|message| message.content() == RUNNER_NOTICE)
        .count())
}

async fn folded_notices(session: &Session) -> Result<(usize, Vec<PromptMessage>), String> {
    let folded = fold_facts::<PiFold>(&*session.facts.log(SESSION))
        .await
        .map_err(failed("fold"))?;
    let messages = prompt_messages(&folded.state().messages);
    let count = messages
        .iter()
        .filter(|message| message.content() == RUNNER_NOTICE)
        .count();
    Ok((count, messages))
}

async fn append_runner_notice(agent: &Agent) -> Result<bool, String> {
    agent
        .downgrade()
        .append_developer_notice(RUNNER_NOTICE, Some(RUNNER_PREFIX.to_owned()))
        .await
        .ok_or_else(|| "the agent is gone".to_owned())?
        .map_err(failed("runner notice"))
}

async fn notice_during_model_call(multi_round: bool) -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.wire.hold_turn.store(true, Ordering::Release);
    let prompt = if multi_round {
        "mark-turn TOOLS"
    } else {
        "mark-turn"
    };
    let turn = session.prompt(prompt, "mark-turn").await?;
    until(|| session.wire.turn_held.load(Ordering::Acquire)).await;

    let first = append_runner_notice(&session.agent).await?;
    if !first {
        return Err("first notice during model call was ignored".to_owned());
    }
    let live_during = transcript_notices(&session.agent).await?;
    if live_during != 1 {
        return Err(format!(
            "live transcript during model call holds {live_during} notices, not 1"
        ));
    }
    let repeat_during = append_runner_notice(&session.agent).await?;
    if repeat_during {
        return Err("duplicate notice during model call was appended".to_owned());
    }

    session.wire.hold_turn.store(false, Ordering::Release);
    turn.result().await.map_err(failed("turn"))?;

    if multi_round {
        let second = session.wire.conversation(&session.wire.last_turn());
        if !second.contains(RUNNER_NOTICE) {
            return Err(format!(
                "round 2 missed the notice that arrived during round 1: {}",
                shown(&second)
            ));
        }
    }

    let live_after = transcript_notices(&session.agent).await?;
    let live_transcript = session
        .agent
        .transcript()
        .await
        .map_err(failed("transcript"))?;
    let (log_after, folded_transcript) = folded_notices(&session).await?;
    if live_after != 1 || log_after != 1 || live_transcript != folded_transcript {
        return Err(format!(
            "after turn: live notices={live_after} (len {}), log notices={log_after} (len {})",
            live_transcript.len(),
            folded_transcript.len()
        ));
    }

    let repeat_idle = append_runner_notice(&session.agent).await?;
    if repeat_idle {
        return Err("idle repeat after turn duplicated the notice".to_owned());
    }
    let (log_final, _) = folded_notices(&session).await?;
    if log_final != 1 {
        return Err(format!("log holds {log_final} notices after idle repeat"));
    }
    session.close().await
}

async fn cancelled_after_replay() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.ask("mark-first").await?;
    let render = Render::held(RENDERED);
    session.host.answer_turn(&render);
    let turn = session.prompt("mark-cancel", "mark-cancel").await?;
    render.asked().await;
    let (one, two) = both(
        append_runner_notice(&session.agent),
        append_runner_notice(&session.agent),
    )
    .await;
    if one? == two? {
        return Err(
            "concurrent copies of the same runner notice did not publish exactly once".into(),
        );
    }
    turn.cancel().await.map_err(failed("cancel before ready"))?;
    let result = turn.result().await;
    render.answer();
    if !matches!(result, Err(NanocodeError::TurnCancelled)) {
        return Err(format!("turn cancelled before ready returned {result:?}"));
    }
    let (logged, transcript) = folded_notices(&session).await?;
    if logged != 1
        || transcript
            != session
                .agent
                .transcript()
                .await
                .map_err(failed("live after cancel"))?
        || append_runner_notice(&session.agent).await?
    {
        return Err(
            "startup replay lost or duplicated the acknowledged notice on cancellation".into(),
        );
    }
    session.close().await
}

#[derive(Default)]
struct HeldCheckpointControl {
    hold: AtomicBool,
    held: AtomicBool,
    release: AtomicBool,
}

struct HeldStateStore {
    inner: MemoryStore,
    control: Arc<HeldCheckpointControl>,
}

impl StateStore for HeldStateStore {
    fn owned_by_caller(&self) -> bool {
        self.inner.owned_by_caller()
    }

    fn read_record<'a>(
        &'a mut self,
        state_id: &'a str,
        key: &'a str,
    ) -> StoreFuture<'a, Result<Option<String>, StoreError>> {
        self.inner.read_record(state_id, key)
    }

    fn acquire<'a>(
        &'a mut self,
        state_id: &'a str,
        owner_id: OwnerId,
    ) -> StoreFuture<'a, Result<OwnedState, StoreError>> {
        self.inner.acquire(state_id, owner_id)
    }

    fn replace<'a>(
        &'a mut self,
        state_id: &'a str,
        owner: &'a OwnerToken,
        expected_revision: u64,
        payload: &'a str,
        records: &'a [StoreRecord],
    ) -> StoreFuture<'a, Result<u64, StoreError>> {
        let should_hold = self.control.hold.swap(false, Ordering::AcqRel);
        let control = Arc::clone(&self.control);
        Box::pin(async move {
            if should_hold {
                control.held.store(true, Ordering::Release);
                until(|| control.release.load(Ordering::Acquire)).await;
                control.held.store(false, Ordering::Release);
            }
            self.inner
                .replace(state_id, owner, expected_revision, payload, records)
                .await
        })
    }

    fn supports_events(&self) -> bool {
        self.inner.supports_events()
    }

    fn supports_summaries(&self) -> bool {
        self.inner.supports_summaries()
    }

    fn commit<'a>(
        &'a mut self,
        state_id: &'a str,
        owner: &'a OwnerToken,
        expected_revision: u64,
        commit: StateCommit<'a>,
    ) -> StoreFuture<'a, Result<Committed, StoreError>> {
        let should_hold = self.control.hold.swap(false, Ordering::AcqRel);
        let control = Arc::clone(&self.control);
        Box::pin(async move {
            if should_hold {
                control.held.store(true, Ordering::Release);
                until(|| control.release.load(Ordering::Acquire)).await;
                control.held.store(false, Ordering::Release);
            }
            self.inner
                .commit(state_id, owner, expected_revision, commit)
                .await
        })
    }

    fn peek<'a>(
        &'a mut self,
        state_id: &'a str,
    ) -> StoreFuture<'a, Result<StoredState, StoreError>> {
        self.inner.peek(state_id)
    }

    fn list_states<'a>(
        &'a mut self,
        limit: usize,
    ) -> StoreFuture<'a, Result<Vec<String>, StoreError>> {
        self.inner.list_states(limit)
    }

    fn owner<'a>(
        &'a mut self,
        state_id: &'a str,
    ) -> StoreFuture<'a, Result<Option<OwnerToken>, StoreError>> {
        self.inner.owner(state_id)
    }
}

struct CheckpointSession {
    runtime: Nanocode,
    agent: Agent,
    wire: Arc<Wire>,
    control: Arc<HeldCheckpointControl>,
    store: nanocode_durability::SessionStore,
}

impl CheckpointSession {
    async fn new() -> Result<Self, String> {
        let control = Arc::new(HeldCheckpointControl::default());
        let store = HeldStateStore {
            inner: MemoryStore::new().map_err(failed("memory store"))?,
            control: Arc::clone(&control),
        };
        let store = nanocode::session_store(store).map_err(failed("session store"))?;
        let wire = Wire::new(false);
        let tools = Tools::builder()
            .without_defaults()
            .tool(nanocode::FunctionTool::new(
                TOOL,
                "Probe the ledger",
                json!({"type": "object", "properties": {}}),
                Arc::new(Probe(Arc::clone(&wire))),
            ))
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
            .durability(store.clone())
            .runner_management(false)
            .workspace(std::env::temp_dir())
            .tools(tools)
            .tool_provider(Specs(Arc::clone(&wire)))
            .pi(harness)
            .for_backend::<Pi>()
            .model(CLAUDE_MODEL.to_owned())
            .build()
            .map_err(failed("runtime build"))?;
        let (agent, events) = runtime
            .spawn()
            .session_id(SESSION)
            .build()
            .await
            .map_err(failed("open"))?;
        drop(events);

        Ok(Self {
            runtime,
            agent,
            wire,
            control,
            store,
        })
    }

    async fn stored_notices(&self) -> Result<usize, String> {
        let stored = self
            .store
            .load(SESSION)
            .await
            .map_err(failed("read stored session"))?;
        let checkpoint = stored
            .session_checkpoint()
            .map_err(failed("read stored checkpoint"))?
            .ok_or_else(|| "the store has no checkpoint".to_owned())?;
        let decoded: Value = checkpoint
            .payload()
            .decode()
            .map_err(failed("decode stored checkpoint"))?;
        Ok(decoded["messages"]
            .to_string()
            .matches(RUNNER_NOTICE)
            .count())
    }

    async fn check_notice(&self) -> Result<(), String> {
        let live = transcript_notices(&self.agent).await?;
        let stored = self.stored_notices().await?;
        if (live, stored) != (1, 1) || append_runner_notice(&self.agent).await? {
            return Err(format!(
                "expected one notice in live and stored history without a duplicate, saw {live} live and {stored} stored"
            ));
        }
        Ok(())
    }

    async fn close(&self) -> Result<(), String> {
        self.agent.shutdown().await.map_err(failed("shutdown"))?;
        self.runtime
            .shutdown()
            .await
            .map_err(failed("runtime shutdown"))
    }
}

async fn paused_note_at_cancel(drop_receipt: bool) -> Result<(), String> {
    let session = CheckpointSession::new().await?;
    session.wire.hold_turn.store(true, Ordering::Release);
    let turn = session
        .agent
        .prompt(PromptRequest::new("mark-held").request_id("mark-held"))
        .await
        .map_err(failed("held turn"))?;
    until(|| session.wire.turn_held.load(Ordering::Acquire)).await;
    session.control.hold.store(true, Ordering::Release);
    let mut receipt = Box::pin(append_runner_notice(&session.agent));
    nanocode_sync::select! {
        result = &mut receipt => return Err(format!("held note finished early: {result:?}")),
        () = until(|| session.control.held.load(Ordering::Acquire)) => {}
    }
    let kept = (!drop_receipt).then_some(receipt);
    turn.cancel().await.map_err(failed("cancel turn"))?;
    session.control.release.store(true, Ordering::Release);
    if !matches!(turn.result().await, Err(NanocodeError::TurnCancelled)) {
        return Err("a held note changed the cancellation outcome".into());
    }
    session.check_notice().await?;
    if let Some(receipt) = kept
        && !receipt.await?
    {
        return Err("the retained receipt reported no write".into());
    }
    session.close().await
}

async fn checkpoint_during_note(shutdown: bool) -> Result<(), String> {
    let session = CheckpointSession::new().await?;
    session.control.hold.store(true, Ordering::Release);
    let mut first = Box::pin(append_runner_notice(&session.agent));
    nanocode_sync::select! {
        result = &mut first => return Err(format!("first note finished early: {result:?}")),
        () = until(|| session.control.held.load(Ordering::Acquire)) => {}
    }
    let mut queued = Box::pin(session.agent.append_developer_message("queued-note"));
    if std::future::poll_fn(|cx| std::task::Poll::Ready(queued.as_mut().poll(cx)))
        .await
        .is_ready()
    {
        return Err("the second note passed a held first note".into());
    }
    drop(queued);
    let save = async {
        if shutdown {
            session.agent.shutdown().await
        } else {
            session.agent.flush().await
        }
    };
    let release = async {
        nanocode_platform::sleep(SETTLED).await;
        session.control.release.store(true, Ordering::Release);
    };
    let (result, ()) = both(save, release).await;
    result.map_err(failed("save during note"))?;
    if !first.await? || session.stored_notices().await? != 1 {
        return Err("flush or shutdown overwrote a pending note".into());
    }
    let transcript = session
        .agent
        .transcript()
        .await
        .map_err(failed("transcript after save"))?;
    if !transcript
        .iter()
        .any(|message| message.content() == "queued-note")
    {
        return Err("a queued note was abandoned with its receipt".into());
    }
    if shutdown {
        session
            .runtime
            .shutdown()
            .await
            .map_err(failed("runtime shutdown"))
    } else {
        session.close().await
    }
}

async fn note_at_next_install(shutdown: bool) -> Result<(), String> {
    let session = CheckpointSession::new().await?;
    let agent = &session.agent;
    let wire = &session.wire;
    for name in ["mark-old", "mark-edge"] {
        agent
            .prompt(
                PromptRequest::new(format!("{name} {}", "x".repeat(FILLER_CHARS))).request_id(name),
            )
            .await
            .map_err(failed("prompt"))?
            .result()
            .await
            .map_err(failed("turn"))?;
    }

    let asked = wire.asked_summaries();
    wire.hold_summary(asked);
    let ticket = agent
        .begin_compaction(None)
        .await
        .map_err(failed("begin"))?
        .ok_or_else(|| "begin found nothing to compact".to_owned())?;
    until(|| wire.asked_summaries() > asked).await;

    wire.hold_tool.store(true, Ordering::Release);
    let turn = agent
        .prompt(PromptRequest::new("mark-next-install TOOLS").request_id("mark-install"))
        .await
        .map_err(failed("next turn"))?;
    until(|| wire.tool_held.load(Ordering::Acquire)).await;
    wire.hold_specs.store(true, Ordering::Release);
    wire.release_summary();
    nanocode_platform::sleep(SETTLED).await;
    wire.hold_tool.store(false, Ordering::Release);
    until(|| wire.specs_held.load(Ordering::Acquire)).await;
    if !append_runner_notice(agent).await? {
        return Err("notice while staging an install was ignored".into());
    }
    if shutdown {
        let release = async {
            nanocode_platform::sleep(SETTLED).await;
            wire.hold_specs.store(false, Ordering::Release);
        };
        let (stopped, ()) = both(agent.shutdown(), release).await;
        stopped.map_err(failed("shutdown during install"))?;
        if !matches!(turn.result().await, Err(NanocodeError::TurnCancelled)) {
            return Err("shutdown did not cancel the turn installing a summary".into());
        }
    } else {
        wire.hold_specs.store(false, Ordering::Release);
        turn.result().await.map_err(failed("turn during install"))?;
    }
    installed(&*ticket.receipt().await)?;
    if shutdown {
        if session.stored_notices().await? != 1 {
            return Err("shutdown omitted the notice in the installed tail".into());
        }
        session
            .runtime
            .shutdown()
            .await
            .map_err(failed("runtime shutdown"))
    } else {
        session.check_notice().await?;
        session.close().await
    }
}

async fn current_fork() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    for prompt in ["mark-first", "mark-second"] {
        session.ask(prompt).await?;
        let (fork, events) = session
            .agent
            .fork(ForkRequest::latest().transient())
            .await
            .map_err(failed("fork immediately after turn"))?;
        drop(events);
        if fork.transcript().await.map_err(failed("child"))?
            != session.agent.transcript().await.map_err(failed("parent"))?
        {
            return Err(format!("latest fork missed {prompt}"));
        }
        fork.shutdown().await.map_err(failed("close fork"))?;
    }
    session.close().await
}

async fn import_checkpoint(
    boundary: Option<Value>,
    uncertain_seed: Option<bool>,
) -> Result<(), String> {
    use nanocode_agent_core::{HarnessFamily, Lineage, ModelSelection, SessionCheckpoint};
    use nanocode_backend_pi::{PiCheckpointPayload, PiMessage};
    let mut value = PiCheckpointPayload::new(
        CLAUDE_MODEL.to_owned(),
        Thinking::Low,
        vec![PiMessage::user_text("imported")],
    )
    .to_value();
    if let Some(boundary) = &boundary {
        value["completed"] = boundary.clone();
    }
    let checkpoint = SessionCheckpoint::native(
        SESSION.to_owned(),
        ModelSelection::new(HarnessFamily::new("pi"), CLAUDE_MODEL),
        Thinking::Low,
        Lineage::root(SESSION),
        SESSION.to_owned(),
        None,
        true,
        value,
    );
    let store = Arc::new(Store {
        uncertain_seed,
        ..Store::default()
    });
    store.capture_first.store(true, Ordering::Release);
    let facts = gate_facts(Arc::clone(&store) as SharedGates);
    let wire = Wire::new(false);
    let tools = Tools::builder()
        .without_defaults()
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
        .map_err(failed("runtime"))?;
    let resumed = runtime.resume(checkpoint).await;
    if let Some(unreadable) = uncertain_seed {
        let expected = if unreadable {
            ExecutionPolicyDisposition::Reopen
        } else {
            ExecutionPolicyDisposition::Retry
        };
        match resumed {
            Err(error) if error.execution_policy_disposition() == Some(expected) => {}
            Err(error) => return Err(format!("seed expected {expected:?} but reported {error}")),
            Ok(_) => return Err("a rejected seed opened a session".into()),
        }
        return runtime.shutdown().await.map_err(failed("runtime shutdown"));
    }
    let (agent, events) = resumed.map_err(failed("import"))?;
    drop(events);
    let first = store
        .first
        .take()
        .ok_or_else(|| "import wrote no durable seed".to_owned())?;
    let cold = Session::open(Arc::new(first), Wire::new(false)).await?;
    for restored in [&agent, &cold.agent] {
        let transcript = restored
            .transcript()
            .await
            .map_err(failed("imported history"))?;
        if transcript.len() != 1 || transcript[0].content() != "imported" {
            return Err(format!(
                "checkpoint import lost the first durable history: {transcript:?}"
            ));
        }
        let checkpoint = restored
            .checkpoint()
            .await
            .map_err(failed("imported checkpoint"))?;
        let decoded: Value = checkpoint.payload().decode().map_err(failed("decode"))?;
        if decoded.get("completed") != boundary.as_ref() {
            return Err(format!(
                "seed changed fork boundary from {boundary:?} to {:?}",
                decoded.get("completed")
            ));
        }
    }
    cold.close().await?;
    agent
        .prompt(PromptRequest::new("mark-after").request_id("mark-after"))
        .await
        .map_err(failed("after import"))?
        .result()
        .await
        .map_err(failed("turn after import"))?;
    ordered(
        &wire.conversation(&wire.last_turn()),
        &["imported", "mark-after"],
        &[],
    )?;
    let copied = gate_facts(Arc::new(store.gates.copied()));
    let log = copied.log(SESSION);
    log.claim().await.map_err(failed("claim copy"))?;
    let (folded, dropped) = Folded::<PiFold>::rewind(&*log, "mark-after", PiFold::rewound)
        .await
        .map_err(failed("rewind after seed"))?;
    if dropped != ["mark-after"] || folded.state().messages != [PiMessage::user_text("imported")] {
        return Err(format!("rewind cut through the imported seed: {dropped:?}"));
    }
    agent.shutdown().await.map_err(failed("shutdown"))?;
    runtime.shutdown().await.map_err(failed("runtime shutdown"))
}

#[derive(Default)]
struct ReasoningOnly(Atom<Vec<Value>>);

impl nanocode::http::Sender for ReasoningOnly {
    fn send(
        &self,
        request: nanocode::http::Request,
    ) -> nanocode::http::BoxFuture<'_, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let body: Value = serde_json::from_slice(&body).unwrap_or_default();
            let first = self.0.update(|requests| {
                requests.push(body.clone());
                requests.len() == 1
            });
            let item = if first {
                json!({"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"r","summary":[],"encrypted_content":"hidden-reasoning"}})
            } else {
                json!({"type":"response.output_text.delta","delta":"Recovered."})
            };
            let end = json!({"type":"response.completed","response":{"status":"completed"}});
            Ok(response(
                nanocode_http::types::StatusCode::OK,
                format!("data: {item}\n\ndata: {end}\n\n"),
            ))
        })
    }
}

async fn invisible_answer() -> Result<(), String> {
    let wire = Arc::new(ReasoningOnly::default());
    let tools = Tools::builder()
        .without_defaults()
        .build()
        .map_err(failed("tools"))?;
    let harness = PiHarness::new()
        .openai(nanocode_backend_pi::OpenAiEndpoint {
            api_key: Some("sim-key".to_owned()),
            ..Default::default()
        })
        .sender(wire.clone())
        .workspace(std::env::temp_dir());
    let runtime = Nanocode::builder(crate::context())
        .gates(gate_facts(Arc::new(MemoryGates::new())))
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .tools(tools)
        .pi(harness)
        .for_backend::<Pi>()
        .model("gpt-6.2".to_owned())
        .build()
        .map_err(failed("runtime"))?;
    let (agent, events) = runtime
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(failed("open"))?;
    drop(events);
    agent
        .prompt(PromptRequest::new("mark-reasoning").request_id("mark-reasoning"))
        .await
        .map_err(failed("prompt"))?
        .result()
        .await
        .map_err(failed("recover"))?;
    let requests = wire.0.get();
    if requests.len() != 2
        || requests[1]["input"]
            .to_string()
            .contains("hidden-reasoning")
    {
        return Err(format!(
            "recovery sent {} requests or included the completed reasoning-only answer",
            requests.len()
        ));
    }
    agent.shutdown().await.map_err(failed("shutdown"))?;
    runtime.shutdown().await.map_err(failed("runtime shutdown"))
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pending {
    Prompt,
    NoticeOnly,
    Answer,
    ToolCalls,
}

async fn rejected_notice(pending: Pending) -> Result<(), String> {
    let store = Arc::new(Store::default());
    let session = Session::on_store(&store).await?;
    session.ask("mark-old").await?;
    session.flushed().await?;
    session.wire.hold_turn.store(true, Ordering::Release);
    let prompt = if pending == Pending::ToolCalls {
        "mark-turn TOOLS"
    } else {
        "mark-turn"
    };
    let mut turn = session.prompt(prompt, "mark-turn").await?;
    until(|| session.wire.turn_held.load(Ordering::Acquire)).await;
    if pending != Pending::Prompt {
        session
            .agent
            .acknowledge()
            .await
            .map_err(failed("ack prompt"))?;
    }
    let release = if matches!(pending, Pending::Answer | Pending::ToolCalls) {
        let (published, release) = nanocode_backend_pi::sim::hold_next_output();
        session.wire.hold_turn.store(false, Ordering::Release);
        published.wait().await;
        let (_, messages) = folded_notices(&session).await?;
        if pending == Pending::Answer
            && messages
                .last()
                .is_none_or(|msg| msg.content() != "answer-2.")
        {
            return Err(format!(
                "output hold missed the pending answer: {messages:?}"
            ));
        }
        Some(release)
    } else {
        None
    };
    store.refusals.store(1, Ordering::Release);
    let note = session
        .agent
        .downgrade()
        .append_developer_notice(RUNNER_NOTICE, Some(RUNNER_PREFIX.to_owned()))
        .await;
    session.wire.hold_turn.store(false, Ordering::Release);
    if let Some(release) = release {
        release.fire();
    }
    if !matches!(&note, Some(Err(error)) if error.execution_policy_disposition() == Some(ExecutionPolicyDisposition::Retry))
    {
        return Err(format!("{pending:?}: rejected notice returned {note:?}"));
    }
    let mut events = Vec::new();
    while let Some(event) = nanocode_sync::StreamExt::next(&mut turn).await {
        events.push(event);
    }
    let result = turn.await;
    let kept = pending == Pending::NoticeOnly;
    let valid = match &result {
        Ok(answer) => kept && answer.final_message() == "answer-2.",
        Err(error) => {
            !kept && error.execution_policy_disposition() == Some(ExecutionPolicyDisposition::Retry)
        }
    };
    if !valid
        || count(&events, AgentEventKind::ToolCall) != 0
        || count(&events, AgentEventKind::RunCompleted) != usize::from(kept)
        || count(&events, AgentEventKind::RunFailed) != usize::from(!kept)
        || session.wire.requests() != 2
    {
        return Err(format!(
            "{pending:?}: turn after rejected notice returned {result:?}, events {:?}",
            events.iter().map(|event| event.kind).collect::<Vec<_>>()
        ));
    }
    check_rollback(&session, pending, prompt).await?;
    session.close().await
}

async fn check_rollback(session: &Session, pending: Pending, prompt: &str) -> Result<(), String> {
    let mut expected = vec!["mark-old", "answer-1."];
    let mut absent = vec![RUNNER_NOTICE];
    if pending == Pending::Prompt {
        absent.push(prompt);
    } else {
        expected.push(prompt);
    }
    if pending == Pending::NoticeOnly {
        expected.push("answer-2.");
    } else {
        absent.push("answer-2.");
    }
    let live = session
        .agent
        .transcript()
        .await
        .map_err(failed("after rollback"))?;
    let (notices, logged) = folded_notices(session).await?;
    let cold = session.copied().await?;
    let copied = cold
        .agent
        .transcript()
        .await
        .map_err(failed("cold after rollback"))?;
    cold.close().await?;
    if notices != 0
        || live != logged
        || live != copied
        || !live
            .iter()
            .map(PromptMessage::content)
            .eq(expected.iter().copied())
    {
        return Err(format!(
            "{pending:?}: rollback expected {expected:?}, live {live:?}, log {logged:?}, cold {copied:?}"
        ));
    }
    session.ask(NEXT).await?;
    expected.push(NEXT);
    ordered(
        &session.wire.conversation(&session.wire.last_turn()),
        &expected,
        &absent,
    )
}

async fn rollback_during_turn() -> Result<(), String> {
    for pending in [
        Pending::Prompt,
        Pending::NoticeOnly,
        Pending::Answer,
        Pending::ToolCalls,
    ] {
        rejected_notice(pending).await?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NoticeTime {
    Before,
    During,
    After,
}

async fn notice_budget() -> Result<(), String> {
    use nanocode_backend_pi::{PiMessage, estimate_model_messages_tokens};
    let prompt = "mark-turn";
    let mut full = vec![
        PiMessage::user_text(prompt),
        PiMessage::Assistant {
            content: vec![nanocode_backend_pi::PiContent::Text {
                text: "answer-1.".to_owned(),
            }],
            model: Some(CLAUDE_MODEL.to_owned()),
            provider: Some(nanocode_backend_pi::ProviderKind::Anthropic),
        },
    ];
    let estimate = estimate_model_messages_tokens(CLAUDE_MODEL, &full);
    full.push(PiMessage::user_text(RUNNER_NOTICE));
    let total = estimate_model_messages_tokens(CLAUDE_MODEL, &full);
    for at in [NoticeTime::Before, NoticeTime::During, NoticeTime::After] {
        let session = Session::fresh(Wire::new(false), None).await?;
        if at == NoticeTime::Before {
            append_runner_notice(&session.agent).await?;
        }
        session.wire.hold_turn.store(true, Ordering::Release);
        let turn = session.prompt(prompt, prompt).await?;
        until(|| session.wire.turn_held.load(Ordering::Acquire)).await;
        let request = session.wire.conversation(&session.wire.last_turn());
        if request.contains(RUNNER_NOTICE) != (at == NoticeTime::Before) {
            return Err(format!("{at:?}: unexpected request: {request}"));
        }
        if at == NoticeTime::During {
            append_runner_notice(&session.agent).await?;
        }
        session.wire.hold_turn.store(false, Ordering::Release);
        turn.result().await.map_err(failed("budget turn"))?;
        if at == NoticeTime::After {
            append_runner_notice(&session.agent).await?;
        }
        session.flushed().await?;
        let cold = session.copied().await?;
        let baseline = if at == NoticeTime::Before {
            total
        } else {
            estimate
        };
        let expected = TURN_INPUT + OUTPUT + total - baseline;
        for observed in [&session, &cold] {
            let budget = observed
                .agent
                .context_budget()
                .await
                .map_err(failed("budget"))?
                .estimated_input;
            let folded = fold_facts::<PiFold>(&*observed.facts.log(SESSION))
                .await
                .map_err(failed("budget fold"))?;
            let logged = folded.state().last_est_tokens;
            if budget != expected
                || logged != baseline
                || transcript_notices(&observed.agent).await? != 1
            {
                return Err(format!(
                    "{at:?}: budget {budget}, baseline {logged}, expected {expected} and {baseline} with one notice"
                ));
            }
        }
        cold.close().await?;
        session.close().await?;
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct CloseGate {
    pub(super) ready: nanocode_sync::Signal,
    pub(super) release: nanocode_sync::Signal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CloseWindow {
    PendingAnswer,
    RefusedClose,
    QueuedNotice,
    RunCompleted,
    BeforeDelivery,
    AfterResult,
}

async fn pending<F: Future>(mut future: std::pin::Pin<&mut F>) -> bool {
    std::future::poll_fn(|cx| std::task::Poll::Ready(future.as_mut().poll(cx).is_pending())).await
}

async fn at_close(window: CloseWindow, ack: bool, tools: bool) -> Result<(), String> {
    use CloseWindow::*;
    use nanocode_agent_core::backend::sim::{count_ends, take_ends};
    use nanocode_backend_pi::{PiContent, PiMessage, ProviderKind};

    let store = Arc::new(Store::default());
    let session = Session::on_store(&store).await?;
    session.ask("mark-old").await?;
    session.flushed().await?;
    let prior = fold_facts::<PiFold>(&*session.facts.log(SESSION))
        .await
        .map_err(failed("prior"))?;
    let wire = &session.wire;
    wire.hold_turn.store(true, Ordering::Release);
    let prompt = if tools {
        "mark-turn TOOLS"
    } else {
        "mark-turn"
    };
    count_ends();
    let mut turn = if window == QueuedNotice {
        let routed = session
            .agent
            .route_prompt_request(PromptRequest::new(prompt).request_id("mark-turn"))
            .await
            .map_err(failed("route"))?;
        let nanocode::PromptRoute::Started(turn) = routed else {
            return Err("idle route became a steer".into());
        };
        turn
    } else {
        session.prompt(prompt, "mark-turn").await?
    };
    until(|| wire.turn_held.load(Ordering::Acquire)).await;
    if ack {
        session
            .agent
            .acknowledge()
            .await
            .map_err(failed("ack prompt"))?;
    }
    if tools {
        wire.hold_tool.store(true, Ordering::Release);
        wire.hold_turn.store(false, Ordering::Release);
        until(|| wire.tool_held.load(Ordering::Acquire)).await;
        wire.hold_turn.store(true, Ordering::Release);
        wire.hold_tool.store(false, Ordering::Release);
        until(|| wire.turn_held.load(Ordering::Acquire)).await;
    }
    let before = fold_facts::<PiFold>(&*session.facts.log(SESSION))
        .await
        .map_err(failed("before answer"))?;
    let messages = &before.state().messages;
    if prompt_messages(messages)
        != [
            PromptMessage::user("mark-old"),
            PromptMessage::assistant("answer-1."),
            PromptMessage::user(prompt),
        ]
        || messages
            .iter()
            .filter(|m| matches!(m, PiMessage::ToolResult { .. }))
            .count()
            != if tools { 2 } else { 0 }
    {
        return Err(format!("wrong history at last model request: {messages:?}"));
    }
    let answer = if tools { "answer-3." } else { "answer-2." };
    let held = match window {
        PendingAnswer => Some(nanocode_backend_pi::sim::hold_next_output()),
        BeforeDelivery => Some(nanocode_backend_pi::sim::hold_next_delivery()),
        _ => None,
    };
    let gate = matches!(window, RefusedClose | QueuedNotice).then(|| {
        let gate = Arc::new(CloseGate::default());
        store.hold_close.put(Arc::clone(&gate));
        gate
    });
    if window == RefusedClose {
        store.refusals.store(1, Ordering::Release);
    }
    wire.hold_turn.store(false, Ordering::Release);
    let mut events = Vec::new();
    if let Some((ready, _)) = &held {
        ready.wait().await;
    }
    if let Some(gate) = &gate {
        gate.ready.wait().await;
    }
    if window == RunCompleted {
        while let Some(event) = turn.events.recv().await {
            let completed = event.kind == AgentEventKind::RunCompleted;
            events.push(event);
            if completed {
                break;
            }
        }
    }
    let early = if window == AfterResult {
        Some((&mut turn).await)
    } else {
        None
    };
    if window != RefusedClose {
        store.refusals.store(1, Ordering::Release);
    }
    let agent = session.agent.downgrade();
    let mut note =
        Box::pin(agent.append_developer_notice(RUNNER_NOTICE, Some(RUNNER_PREFIX.to_owned())));
    if let Some(gate) = gate {
        if !pending(note.as_mut()).await || !pending(std::pin::Pin::new(&mut turn)).await {
            return Err("notice or turn result escaped the held close gate".into());
        }
        let steer = turn.steer("late-steer").await;
        if !matches!(steer, Err(NanocodeError::TurnNotSteerable)) {
            return Err(format!("steer while close was held: {steer:?}"));
        }
        events.extend(std::iter::from_fn(|| turn.events.try_recv()));
        if events.iter().any(|event| {
            matches!(
                event.kind,
                AgentEventKind::RunCompleted | AgentEventKind::RunFailed | AgentEventKind::RunError
            )
        }) {
            return Err("terminal event escaped before the close gate committed".into());
        }
        gate.release.fire();
    }
    let note = note.await;
    if let Some((_, release)) = held {
        release.fire();
    }
    while let Some(event) = turn.events.recv().await {
        events.push(event);
    }
    let result = match early {
        Some(result) => result,
        None => turn.await,
    };
    let calls = take_ends();
    let kept = !matches!(window, PendingAnswer | RefusedClose);
    let valid_note = match &note {
        Some(Ok(true)) => window == RefusedClose,
        Some(Err(error)) => {
            window != RefusedClose
                && error.execution_policy_disposition() == Some(ExecutionPolicyDisposition::Retry)
        }
        _ => false,
    };
    let valid_result = match &result {
        Ok(result) => kept && result.final_message() == answer,
        Err(error) => {
            !kept && error.execution_policy_disposition() == Some(ExecutionPolicyDisposition::Retry)
        }
    };
    if !valid_note
        || !valid_result
        || calls != Some(1)
        || count(&events, AgentEventKind::RunCompleted) != usize::from(kept)
        || count(&events, AgentEventKind::RunFailed) != usize::from(!kept)
        || count(&events, AgentEventKind::RunError) != usize::from(!kept)
        || store.refusals.load(Ordering::Acquire) != 0
    {
        return Err(format!(
            "notice {note:?}, result {result:?}, end calls {calls:?}, events {:?}",
            events.iter().map(|e| e.kind).collect::<Vec<_>>()
        ));
    }
    let mut expected = if kept || ack || tools {
        messages.clone()
    } else {
        prior.state().messages.clone()
    };
    if kept {
        expected.push(PiMessage::Assistant {
            content: vec![PiContent::Text {
                text: answer.to_owned(),
            }],
            model: Some(CLAUDE_MODEL.to_owned()),
            provider: Some(ProviderKind::Anthropic),
        });
    }
    if window == RefusedClose {
        expected.push(PiMessage::user_text(RUNNER_NOTICE));
    }
    check_close_history(&session, expected, kept).await?;
    session.close().await
}

async fn check_close_history(
    session: &Session,
    mut expected: Vec<nanocode_backend_pi::PiMessage>,
    kept: bool,
) -> Result<(), String> {
    use nanocode_durability_core::{Fact, Marker, TurnStatus};
    let cold = session.copied().await?;
    for observed in [session, &cold] {
        let live = observed
            .agent
            .transcript()
            .await
            .map_err(failed("transcript after close"))?;
        let log = observed.facts.log(SESSION);
        let folded = fold_facts::<PiFold>(&*log)
            .await
            .map_err(failed("fold after close"))?;
        let replay = log.replay().await.map_err(failed("replay after close"))?;
        let finished = replay.facts.iter().filter(|(_, fact)| matches!(fact,
            Fact::Marker(Marker::Status { turn, status: TurnStatus::Finished { .. } }) if turn == "mark-turn"
        )).count();
        if finished != usize::from(kept)
            || live != prompt_messages(&expected)
            || folded.state().messages != expected
        {
            return Err(format!(
                "expected {expected:?}, got {live:?}, folded {:?}, Finished markers {finished}",
                folded.state().messages
            ));
        }
    }
    cold.close().await?;
    expected.push(nanocode_backend_pi::PiMessage::user_text(NEXT));
    let request = nanocode_backend_pi::anthropic::build_request(
        CLAUDE_MODEL,
        "",
        &expected,
        &[],
        Thinking::None,
        nanocode_backend_pi::default_max_output_tokens(CLAUDE_MODEL),
        false,
    );
    let before = session.wire.requests();
    session.ask(NEXT).await?;
    let sent = session.wire.last_turn();
    if session.wire.requests() != before + 1 || sent["messages"] != request["messages"] {
        return Err(format!(
            "after close expected {}, sent {}",
            request["messages"], sent["messages"]
        ));
    }
    Ok(())
}

async fn close_windows(tools: bool) -> Result<(), String> {
    for ack in [false, true] {
        for window in [
            CloseWindow::PendingAnswer,
            CloseWindow::RefusedClose,
            CloseWindow::QueuedNotice,
            CloseWindow::RunCompleted,
            CloseWindow::BeforeDelivery,
            CloseWindow::AfterResult,
        ] {
            at_close(window, ack, tools)
                .await
                .map_err(|error| format!("{window:?}, ack={ack}, tools={tools}: {error}"))?;
        }
    }
    Ok(())
}

async fn resumed_close() -> Result<(), String> {
    use nanocode_agent_core::backend::sim::{count_ends, take_ends};
    let session = Session::fresh(Wire::new(false), None).await?;
    session.wire.hold_turn.store(true, Ordering::Release);
    let turn = session.prompt("mark-resume", "mark-resume").await?;
    until(|| session.wire.turn_held.load(Ordering::Acquire)).await;
    session.flushed().await?;
    let saved = session.gates.copied();
    session.wire.hold_turn.store(false, Ordering::Release);
    turn.await.map_err(failed("original turn"))?;
    session.close().await?;
    for (provider, close) in [(false, false), (true, false), (false, true)] {
        let store = Arc::new(Store {
            gates: Arc::new(saved.copied()),
            ..Store::default()
        });
        let reopened = Session::on_store(&store).await?;
        if reopened.agent.interrupted_requests() != ["mark-resume"] {
            return Err("the copy lost its interrupted turn".into());
        }
        let mut stream = reopened.agent.subscribe();
        reopened
            .wire
            .refuse_turns
            .store(provider, Ordering::Release);
        store.refusals.store(u64::from(close), Ordering::Release);
        count_ends();
        let result = reopened.agent.resume_interrupted_turns().await;
        let calls = take_ends();
        let events = std::iter::from_fn(|| stream.try_recv()).collect::<Vec<_>>();
        let valid = match &result {
            Ok(()) => !close,
            Err(error) => {
                close
                    && error.execution_policy_disposition()
                        == Some(ExecutionPolicyDisposition::Retry)
            }
        };
        if !valid
            || calls != Some(1)
            || reopened.wire.requests() != 1
            || count(&events, AgentEventKind::RunCompleted) != usize::from(!provider && !close)
            || count(&events, AgentEventKind::RunFailed) != usize::from(provider || close)
            || reopened.agent.interrupted_requests().is_empty() == close
        {
            return Err(format!(
                "resume provider refusal {provider}, close refusal {close}: {result:?}, calls {calls:?}, events {:?}, remaining {:?}",
                events.iter().map(|e| e.kind).collect::<Vec<_>>(),
                reopened.agent.interrupted_requests()
            ));
        }
        reopened.close().await?;
    }
    Ok(())
}

async fn admitted_close() -> Result<(), String> {
    use nanocode_agent_core::backend::sim::{count_ends, take_ends};
    let session = Session::fresh(Wire::new(false), None).await?;
    session.wire.hold_turn.store(true, Ordering::Release);
    let turn = session.prompt("mark-active", "mark-active").await?;
    until(|| session.wire.turn_held.load(Ordering::Acquire)).await;
    count_ends();
    let busy = session
        .agent
        .prompt(
            PromptRequest::new("mark-busy")
                .request_id("mark-busy")
                .cancel_on_admission(),
        )
        .await
        .map_err(failed("busy cancel"))?;
    if !matches!(busy.await, Err(NanocodeError::TurnCancelled)) || take_ends() != Some(1) {
        return Err("busy cancellation did not settle once".into());
    }
    count_ends();
    let steer = session
        .agent
        .route_prompt_request(PromptRequest::new("mark-steer").request_id("mark-steer"))
        .await
        .map_err(failed("route steer"))?;
    if !matches!(steer, nanocode::PromptRoute::Steered) || take_ends() != Some(0) {
        return Err("steering closed the active turn".into());
    }
    drop(turn);
    count_ends();
    session.wire.hold_turn.store(false, Ordering::Release);
    session.agent.requests_settled().await;
    if take_ends() != Some(1) || session.wire.requests() != 2 {
        return Err("a dropped active turn did not settle once after the steer".into());
    }
    let cold = session.copied().await?;
    if !cold.agent.interrupted_requests().is_empty() {
        return Err("dropping the turn left an open request in the store".into());
    }
    cold.close().await?;
    session.close().await
}

async fn install_after_answer() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let (published, release) = nanocode_backend_pi::sim::hold_next_output();
    let last = session.prompt("mark-last", "mark-last").await?;
    published.wait().await;
    session
        .agent
        .acknowledge()
        .await
        .map_err(failed("ack answer"))?;
    let copy = session.copied().await?;
    release.fire();
    let answer = last.await.map_err(failed("original answer"))?;
    session.close().await?;
    if copy.agent.interrupted_requests() != ["mark-last"] {
        return Err("the acknowledged answer did not leave an open turn".into());
    }
    let ticket = copy.begin(None).await?;
    installed(&*ticket.receipt().await)?;
    let calls = copy.wire.requests();
    let resumed = copy.ask("mark-last").await?;
    if resumed != answer.final_message() || copy.wire.requests() != calls {
        return Err(format!(
            "compaction replayed a completed model call: {} became {resumed}",
            answer.final_message()
        ));
    }
    copy.close().await
}

async fn rewind_at_install() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let removed = session.ask("mark-remove").await?;
    session.wire.hold_specs.store(true, Ordering::Release);
    let ticket = session.begin(None).await?;
    until(|| session.wire.specs_held.load(Ordering::Acquire)).await;
    let log = session.facts.log(SESSION);
    let (_, dropped) = Folded::<PiFold>::rewind(&*log, "mark-remove", PiFold::rewound)
        .await
        .map_err(failed("rewind during install"))?;
    session.wire.hold_specs.store(false, Ordering::Release);
    installed(&*ticket.receipt().await)?;
    if dropped != ["mark-remove"] {
        return Err(format!("rewind during install dropped {dropped:?}"));
    }
    session.same_when_reopened().await?;
    ordered(
        &session.wire.conversation(&session.wire.last_turn()),
        &[SUMMARY_FIRST, "answer-2.", NEXT],
        &["mark-remove", &removed],
    )?;
    session.close().await
}

pub(super) const CASES: &[Case] = &[
    ("compact an acknowledged answer before resuming", || {
        Box::pin(install_after_answer())
    }),
    ("rewind the tail while staging an install", || {
        Box::pin(rewind_at_install())
    }),
    ("notices across the durable close", || {
        Box::pin(close_windows(false))
    }),
    ("notices across the durable close after tools", || {
        Box::pin(close_windows(true))
    }),
    ("resume waits for exactly one durable close", || {
        Box::pin(resumed_close())
    }),
    ("admission, steering and dropped handles close once", || {
        Box::pin(admitted_close())
    }),
    ("notice rollback during a turn", || {
        Box::pin(rollback_during_turn())
    }),
    ("notice calibration across the request boundary", || {
        Box::pin(notice_budget())
    }),
    ("notice during model call (single round)", || {
        Box::pin(notice_during_model_call(false))
    }),
    ("notice during model call (multi round)", || {
        Box::pin(notice_during_model_call(true))
    }),
    ("notice between replay and cancellation", || {
        Box::pin(cancelled_after_replay())
    }),
    ("unpolled receipt at cancellation", || {
        Box::pin(paused_note_at_cancel(false))
    }),
    ("dropped receipt at cancellation", || {
        Box::pin(paused_note_at_cancel(true))
    }),
    ("flush behind queued notes", || {
        Box::pin(checkpoint_during_note(false))
    }),
    ("shutdown behind queued notes", || {
        Box::pin(checkpoint_during_note(true))
    }),
    ("notice during next turn install", || {
        Box::pin(note_at_next_install(false))
    }),
    ("shutdown during next turn install", || {
        Box::pin(note_at_next_install(true))
    }),
    ("fork immediately after each turn", || {
        Box::pin(current_fork())
    }),
    ("import without a fork point", || {
        Box::pin(import_checkpoint(None, None))
    }),
    ("uncertain seed with no tip", || {
        Box::pin(import_checkpoint(None, Some(false)))
    }),
    ("uncertain seed with an unreadable tip", || {
        Box::pin(import_checkpoint(None, Some(true)))
    }),
    ("import with a saved fork point", || {
        Box::pin(import_checkpoint(
            Some(
                json!({"before_compaction": [nanocode_backend_pi::PiMessage::user_text("older")]}),
            ),
            None,
        ))
    }),
    ("completed reasoning-only answer", || {
        Box::pin(invisible_answer())
    }),
    ("hand disconnect between rounds emits RunFailed", || {
        Box::pin(hand_disconnect_between_rounds())
    }),
    ("store refusal in turn loop emits RunFailed", || {
        Box::pin(store_refusal_in_turn_loop())
    }),
];
