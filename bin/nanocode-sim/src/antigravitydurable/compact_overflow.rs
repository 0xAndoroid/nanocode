use super::*;
use nanocode_agent_core::events::AgentEventKind;
use nanocode_http::layer::{self, Response};
use nanocode_http::types::StatusCode;
use nanocode_types_core::events::{AgentEvent, AgentEventData, ContextEvent, ModelEvent};

const OVERFLOW_TURN: &str = "antigravity-compact-overflow";
const DIRECT_COMPACT_TURN: &str = "antigravity-direct-compact-overflow";
const REJECTED_COMPACT_TURN: &str = "antigravity-rejected-compact";
const TOOL: &str = "big_step";
const SUMMARY: &str = "Compacted summary after overflow recovery";
const CONTEXT: &str = "Host checkpoint retained for the next model call";
const MANUAL_CONTEXT: &str = "Host checkpoint retained after manual compaction";
const CLEARED: &str = "[Old tool result content cleared]";
const ROUNDS: u64 = 5;
const LOW_LIMIT: u64 = 1_000;
const HIGH_TOKENS: u64 = 2_000;
const WINDOW: u64 = 1_500;

fn overflow_response() -> Response {
    let body = json!({
        "error": {
            "code": 400,
            "message": "The input token count exceeds the maximum number of tokens allowed (1048576); input token count: 1148539."
        }
    })
    .to_string();
    Response::new(
        StatusCode::BAD_REQUEST,
        nanocode_http::types::HeaderMap::new(),
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(body.into_bytes()) },
        )),
    )
}

fn response_with_tokens(parts: Vec<Value>, prompt_tokens: u64) -> Response {
    let chunk = json!({
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": 10,
            "totalTokenCount": prompt_tokens + 10
        },
        "modelVersion": MODEL,
    });
    let body = format!("data: {chunk}\n\n");
    Response::new(
        StatusCode::OK,
        event_stream(),
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(body.into_bytes()) },
        )),
    )
}

fn compaction_usage() -> Value {
    json!({
        "promptTokenCount": 900,
        "cachedContentTokenCount": 600,
        "candidatesTokenCount": 30,
        "thoughtsTokenCount": 10,
        "totalTokenCount": 940,
    })
}

fn truncated_summary() -> Response {
    let chunk = json!({
        "candidates": [{"content": {"role": "model", "parts": [{"text": SUMMARY}]}, "finishReason": "MAX_TOKENS"}],
        "usageMetadata": compaction_usage(),
        "modelVersion": MODEL,
    });
    let body = format!("data: {chunk}\n\n");
    Response::new(
        StatusCode::OK,
        event_stream(),
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(body.into_bytes()) },
        )),
    )
}

struct BigTool;

impl nanocode::FunctionHandler for BigTool {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            let n = input["n"].as_u64().unwrap_or(0);
            let pad = "x".repeat(600);
            Ok(Value::String(format!("OVERFLOW_BLOB_{n:02}_{pad}")))
        })
    }
}

fn big_tools() -> Result<Tools, String> {
    Tools::builder()
        .without_defaults()
        .tool(nanocode::FunctionTool::new(
            TOOL,
            "Return a large simulated tool output",
            json!({"type": "object", "properties": {"n": {"type": "integer"}}}),
            Arc::new(BigTool),
        ))
        .build()
        .map_err(|error| error.to_string())
}

#[derive(Default)]
struct OverflowWire {
    calls: AtomicU64,
    tool_calls: AtomicU64,
    rejected_overflow: AtomicU64,
    saw_cleared_compact: AtomicBool,
    saw_dropped_compact: AtomicBool,
    saw_summary: AtomicBool,
    require_drop: AtomicBool,
    truncate_summary: AtomicBool,
    report_tokens: AtomicU64,
    agent: Atom<Option<std::sync::Weak<nanocode::Agent>>>,
    boundary: Atom<Option<Result<(), String>>>,
    summary_returned: AtomicBool,
    post_finished: AtomicBool,
    bad_order: AtomicBool,
}

async fn check_boundary(agent: &nanocode::Agent) -> Result<(), String> {
    let checkpoint = agent
        .checkpoint()
        .await
        .map_err(|error| error.to_string())?;
    let fork = agent.fork(nanocode::ForkRequest::latest()).await;
    let (fork, events) = fork.map_err(|error| format!("pre-compaction fork: {error}"))?;
    drop(events);
    let forked = fork.checkpoint().await.map_err(|error| error.to_string())?;
    fork.shutdown().await.map_err(|error| error.to_string())?;
    for checkpoint in [checkpoint, forked] {
        let value: Value = checkpoint
            .payload()
            .decode()
            .map_err(|error| error.to_string())?;
        let history = value["contents"].to_string();
        if !history.contains("functionCall") || !history.contains("OVERFLOW_BLOB_00_") {
            return Err(
                "pre-compaction checkpoint or fork missed current-turn tool history".into(),
            );
        }
    }
    Ok(())
}

struct OverflowSender(Arc<OverflowWire>);

impl layer::Sender for OverflowSender {
    fn send(
        &self,
        request: layer::Request,
    ) -> layer::BoxFuture<'_, Result<Response, layer::Error>> {
        Box::pin(async move {
            let wire = &self.0;
            wire.calls.fetch_add(1, Ordering::AcqRel);
            let body = String::from_utf8_lossy(&request.body.collect().await?).into_owned();
            if body.contains("Write a continuation summary") {
                if wire.boundary.get().is_none() {
                    wire.bad_order.store(true, Ordering::Release);
                }
                let has_raw_blob = body.contains("OVERFLOW_BLOB_");
                let has_early_arg = body.contains("LONG_CALL_MARKER_00_");
                if has_raw_blob {
                    wire.rejected_overflow.fetch_add(1, Ordering::AcqRel);
                    return Ok(overflow_response());
                }
                if body.contains(CLEARED) {
                    wire.saw_cleared_compact.store(true, Ordering::Release);
                }
                if wire.require_drop.load(Ordering::Acquire) && has_early_arg {
                    wire.rejected_overflow.fetch_add(1, Ordering::AcqRel);
                    return Ok(overflow_response());
                }
                if !has_early_arg {
                    wire.saw_dropped_compact.store(true, Ordering::Release);
                }
                if wire.truncate_summary.load(Ordering::Acquire) {
                    return Ok(truncated_summary());
                }
                wire.summary_returned.store(true, Ordering::Release);
                return Ok(model_response_usage(
                    vec![json!({"text": SUMMARY})],
                    true,
                    compaction_usage(),
                ));
            }
            if let Some((_, after_summary)) = body.split_once(SUMMARY) {
                if !wire.post_finished.load(Ordering::Acquire) || !after_summary.contains(CONTEXT) {
                    wire.bad_order.store(true, Ordering::Release);
                }
                wire.saw_summary.store(true, Ordering::Release);
                return Ok(model_response(vec![json!({"text": DONE})], true));
            }
            let step = wire.tool_calls.fetch_add(1, Ordering::AcqRel);
            if step < ROUNDS {
                let note = format!("LONG_CALL_MARKER_{step:02}_{}", "a".repeat(200));
                let parts = vec![
                    json!({"thought": true, "text": ""}),
                    json!({"text": note}),
                    json!({"functionCall": {"name": TOOL, "args": {"n": step}}}),
                ];
                let tokens = match step + 1 == ROUNDS {
                    true => wire.report_tokens.load(Ordering::Acquire),
                    false => 50,
                };
                return Ok(response_with_tokens(parts, tokens));
            }
            wire.rejected_overflow.fetch_add(1, Ordering::AcqRel);
            Ok(overflow_response())
        })
    }
}

async fn check_context(agent: &nanocode::Agent, expected: &str) -> Result<(), String> {
    let checkpoint = agent
        .checkpoint()
        .await
        .map_err(|error| error.to_string())?;
    let value: Value = checkpoint
        .payload()
        .decode()
        .map_err(|error| error.to_string())?;
    let contents = value["contents"].to_string();
    if !contents
        .split_once(SUMMARY)
        .is_some_and(|(_, tail)| tail.contains(expected))
    {
        return Err("post-compaction context did not follow the summary in the checkpoint".into());
    }
    Ok(())
}

fn hooks(wire: &Arc<OverflowWire>, session: &str) -> AntigravityHarness {
    let pre = Arc::clone(wire);
    let post = Arc::clone(wire);
    let expected = session.to_owned();
    let expected_post = expected.clone();
    harness(Arc::new(OverflowSender(Arc::clone(wire))), true)
        .before_compaction(move |session| {
            let wire = Arc::clone(&pre);
            let session_matches = session == expected;
            Box::pin(async move {
                let agent = wire
                    .agent
                    .get()
                    .as_ref()
                    .as_ref()
                    .and_then(std::sync::Weak::upgrade);
                let result = match agent {
                    Some(agent) if session_matches && wire.saw_summary.load(Ordering::Acquire) => {
                        check_context(&agent, CONTEXT).await
                    }
                    Some(agent) if session_matches => check_boundary(&agent).await,
                    _ => Err("pre-compaction hook did not receive the active session ID".into()),
                };
                wire.boundary.set(Some(result));
            })
        })
        .after_compaction(move |session| {
            let wire = Arc::clone(&post);
            let session_matches = session == expected_post;
            Box::pin(async move {
                nanocode_platform::sleep(POLL).await;
                if !session_matches || !wire.summary_returned.load(Ordering::Acquire) {
                    wire.bad_order.store(true, Ordering::Release);
                }
                wire.post_finished.store(true, Ordering::Release);
                let context = if wire.saw_summary.load(Ordering::Acquire) {
                    MANUAL_CONTEXT
                } else {
                    CONTEXT
                };
                Some(context.to_owned())
            })
        })
}

impl OverflowWire {
    fn check_hooks(&self) -> Result<(), String> {
        self.boundary
            .get()
            .as_ref()
            .as_ref()
            .ok_or("pre-compaction hook did not run")?
            .clone()?;
        if self.bad_order.load(Ordering::Acquire) || !self.post_finished.load(Ordering::Acquire) {
            return Err(
                "compaction did not await both hooks in order with the correct session".into(),
            );
        }
        Ok(())
    }
}

async fn run_overflow(
    wire: Arc<OverflowWire>,
    media: &Media,
    store: Store,
    session: &str,
    proactive: bool,
) -> Result<(), String> {
    let (session_store, facts) = media.open(store).await?;
    let harness = hooks(&wire, session).context_window_tokens(proactive.then_some(WINDOW));
    let rt = runtime_on(harness, session_store, facts, big_tools()?, true)?;
    let (agent, mut events) = rt
        .spawn()
        .session_id(session)
        .build()
        .await
        .map_err(|error| format!("spawn overflow: {error}"))?;
    let agent = Arc::new(agent);
    wire.agent.set(Some(Arc::downgrade(&agent)));
    if proactive {
        agent
            .set_auto_compact_token_limit(Some(LOW_LIMIT))
            .await
            .map_err(|error| format!("set compact limit: {error}"))?;
    }
    let (prompt, turn, invariant) = if proactive {
        (
            "Run direct compact overflow",
            DIRECT_COMPACT_TURN,
            "antigravity_compaction_overflow_not_recovered",
        )
    } else {
        (
            "Run overflow recovery",
            OVERFLOW_TURN,
            "antigravity_overflow_compaction_skipped",
        )
    };
    let done = agent
        .prompt(PromptRequest::new(prompt).request_id(turn))
        .await
        .map_err(|error| format!("admit overflow: {error}"))?
        .result()
        .await
        .map_err(|error| format!("{invariant}: {error}"))?;
    let mut seen = Vec::new();
    while let Some(event) = events.try_recv() {
        seen.push(event);
    }
    let mut before_tool = Vec::new();
    for event in &seen {
        if before_tool.last() != Some(&AgentEventKind::ToolCall)
            && matches!(
                event.kind,
                AgentEventKind::ModelResponseStarted
                    | AgentEventKind::ReasoningStarted
                    | AgentEventKind::AssistantDelta
                    | AgentEventKind::AssistantTextBlockEnd
                    | AgentEventKind::ModelCallCompleted
                    | AgentEventKind::ToolCall
            )
        {
            before_tool.push(event.kind);
        }
    }
    if before_tool
        != [
            AgentEventKind::ModelResponseStarted,
            AgentEventKind::ReasoningStarted,
            AgentEventKind::AssistantDelta,
            AgentEventKind::AssistantTextBlockEnd,
            AgentEventKind::ModelCallCompleted,
            AgentEventKind::ToolCall,
        ]
    {
        return Err(format!("unexpected Gemini text boundary: {before_tool:?}"));
    }
    let compacted = seen.iter().any(|event| {
        matches!(
            event.data(),
            Ok(AgentEventData::Context(ContextEvent::TicketSettled(settled)))
                if settled.status == "installed"
        )
    });
    check_compaction_counted(&seen, done.usage())?;
    if proactive {
        let installed = agent
            .last_compaction()
            .map_err(|error| format!("last direct compact: {error}"))?
            .ok_or("direct compaction overflow installed nothing")?;
        let usage = installed.usage.reported();
        let reported = (
            usage.input_tokens(),
            usage.cached_input_tokens(),
            usage.output_tokens(),
        );
        if reported != (900, 600, 40) {
            return Err(format!(
                "a prepared compaction reported (input, cached, output) = {reported:?}"
            ));
        }
    } else {
        crate::prompt_cache::check_compaction_usage(
            "antigravity reply overflow",
            &seen,
            &crate::prompt_cache::CompactionTokens {
                input: 900,
                cached: 600,
                cache_write: 0,
                output: 40,
            },
        )?;
    }
    wire.check_hooks()?;
    if done.final_message != DONE || !compacted || !wire.saw_summary.load(Ordering::Acquire) {
        return Err("overflow did not compact and retry with summary".to_owned());
    }
    if !(if proactive {
        &wire.saw_dropped_compact
    } else {
        &wire.saw_cleared_compact
    })
    .load(Ordering::Acquire)
    {
        return Err("compaction overflow did not trim history before retrying".into());
    }
    check_context(&agent, CONTEXT).await?;
    agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown overflow: {error}"))?;
    drop(agent);
    drop(events);
    drop(rt);
    if !proactive {
        manual_after_reopen(wire, media, store, session).await?;
    }
    Ok(())
}

fn check_compaction_counted(
    events: &[AgentEvent],
    usage: Option<&nanocode::TurnUsage>,
) -> Result<(), String> {
    let (mut input, mut output) = (0, 0);
    for event in events {
        if let Ok(AgentEventData::Model(ModelEvent::CallCompleted(call))) = event.data()
            && let Some(called) = call.usage
        {
            input += called.input_tokens;
            output += called.output_tokens;
        }
    }
    let usage = usage.ok_or("the overflow turn reported no usage")?;
    let reported = (usage.input_tokens(), usage.output_tokens());
    if reported != (input, output) {
        return Err(format!(
            "antigravity_ticket_usage_in_turn: the turn reported (input, output) = {reported:?}, its model calls used {:?}",
            (input, output)
        ));
    }
    Ok(())
}

async fn manual_after_reopen(
    wire: Arc<OverflowWire>,
    media: &Media,
    store: Store,
    session: &str,
) -> Result<(), String> {
    let (session_store, facts) = media.open(store).await?;
    let rt = runtime_on(
        hooks(&wire, session),
        session_store,
        facts,
        big_tools()?,
        true,
    )?;
    let (agent, events) = rt
        .open_session(session)
        .await
        .map_err(|error| error.to_string())?;
    check_context(&agent, CONTEXT).await?;
    let agent = Arc::new(agent);
    wire.agent.set(Some(Arc::downgrade(&agent)));
    wire.boundary.set(None);
    wire.summary_returned.store(false, Ordering::Release);
    wire.post_finished.store(false, Ordering::Release);
    agent
        .compact()
        .await
        .map_err(|error| format!("manual compact: {error}"))?;
    wire.check_hooks()?;
    check_context(&agent, MANUAL_CONTEXT).await?;
    drop(events);
    agent.shutdown().await.map_err(|error| error.to_string())?;
    drop((agent, rt));
    let (session_store, facts) = media.open(store).await?;
    let rt = runtime_on(
        hooks(&wire, session),
        session_store,
        facts,
        big_tools()?,
        true,
    )?;
    let (agent, events) = rt
        .open_session(session)
        .await
        .map_err(|error| error.to_string())?;
    check_context(&agent, MANUAL_CONTEXT).await?;
    drop(events);
    agent.shutdown().await.map_err(|error| error.to_string())
}

async fn run_rejected_compaction(
    wire: Arc<OverflowWire>,
    media: &Media,
    store: Store,
    session: &str,
) -> Result<(), String> {
    let (session_store, facts) = media.open(store).await?;
    let rt = runtime(
        Arc::new(OverflowSender(Arc::clone(&wire))),
        session_store,
        facts,
        big_tools()?,
        true,
    )?;
    let (agent, mut events) = rt
        .spawn()
        .session_id(session)
        .build()
        .await
        .map_err(|error| format!("spawn rejected compact: {error}"))?;
    let result = agent
        .prompt(PromptRequest::new("Run rejected compaction").request_id(REJECTED_COMPACT_TURN))
        .await
        .map_err(|error| format!("admit rejected compact: {error}"))?
        .result()
        .await;
    let mut seen = Vec::new();
    while let Some(event) = events.try_recv() {
        seen.push(event);
    }
    agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown rejected compact: {error}"))?;
    if result.is_ok() {
        return Err("a compaction truncated by MAX_TOKENS was applied".to_owned());
    }
    let mut receipts = Vec::new();
    for event in &seen {
        if let Ok(AgentEventData::Context(ContextEvent::TicketSettled(settled))) = event.data() {
            receipts.push(settled.status);
        }
    }
    if receipts != ["failed"] {
        return Err(format!(
            "a truncated overflow summary ended with {receipts:?}, not one failed ticket with its usage"
        ));
    }
    crate::prompt_cache::check_compaction_usage(
        "antigravity rejected overflow summary",
        &seen,
        &crate::prompt_cache::CompactionTokens {
            input: 900,
            cached: 600,
            cache_write: 0,
            output: 40,
        },
    )
}

pub(super) fn simulate(seed: u64) -> (u64, Vec<String>) {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut wrong = Vec::new();
    let mut calls = 0;

    for (store, session) in [
        (Store::Kv, "0190f5a2-7c1e-7000-8000-0000000a6d40"),
        (Store::GateLog, "0190f5a2-7c1e-7000-8000-0000000a6d41"),
    ] {
        let wire = Arc::new(OverflowWire::default());
        wire.report_tokens.store(50, Ordering::Release);
        wire.require_drop.store(true, Ordering::Release);
        let media = media(seed, &clock);
        let (ended, result) = epoch(
            seed,
            &clock,
            "antigravity reply overflow recovery",
            run_overflow(Arc::clone(&wire), &media, store, session, false),
        );
        calls += wire.calls.load(Ordering::Acquire);
        match (ended, result) {
            (Ended::Finished, Some(Ok(()))) => {}
            (Ended::Finished, Some(Err(error))) => wrong.push(error),
            (ended, _) => wrong.push(format!("reply overflow ({store:?}) ended {ended:?}")),
        }
    }

    let wire = Arc::new(OverflowWire::default());
    wire.report_tokens.store(HIGH_TOKENS, Ordering::Release);
    wire.require_drop.store(true, Ordering::Release);
    let media = media(seed, &clock);
    let (ended, result) = epoch(
        seed,
        &clock,
        "antigravity direct compaction overflow recovery",
        run_overflow(
            Arc::clone(&wire),
            &media,
            Store::GateLog,
            "0190f5a2-7c1e-7000-8000-0000000a6d42",
            true,
        ),
    );
    calls += wire.calls.load(Ordering::Acquire);
    match (ended, result) {
        (Ended::Finished, Some(Ok(()))) => {}
        (Ended::Finished, Some(Err(error))) => wrong.push(error),
        (ended, _) => wrong.push(format!("direct compaction overflow ended {ended:?}")),
    }

    let wire = Arc::new(OverflowWire::default());
    wire.truncate_summary.store(true, Ordering::Release);
    let media = super::media(seed, &clock);
    let (ended, result) = epoch(
        seed,
        &clock,
        "antigravity rejected compaction",
        run_rejected_compaction(
            Arc::clone(&wire),
            &media,
            Store::GateLog,
            "0190f5a2-7c1e-7000-8000-0000000a6d43",
        ),
    );
    calls += wire.calls.load(Ordering::Acquire);
    match (ended, result) {
        (Ended::Finished, Some(Ok(()))) => {}
        (Ended::Finished, Some(Err(error))) => wrong.push(error),
        (ended, _) => wrong.push(format!("rejected compaction ended {ended:?}")),
    }

    (calls, wrong)
}
