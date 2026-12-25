use super::*;
use nanocode::claude::Deadline;
use nanocode_durability_core::{EffectResult, Fact};
use nanocode_sync::Signal;
use std::path::PathBuf;

const SESSION: &str = "round-notice";
const TOOL: &str = "change_directory";
const INITIAL: &str = "/workspace";
const CHANGED: &str = "/workspace/subdir";
const CALL: &str = "cd";
const SECOND: &str = "cd2";
const NEXT: &str = "next prompt";
const KEEP: &str = "keepalive prompt";
const INTERRUPTED: &str = concat!(
    "Tool execution interrupted; outcome unknown. ",
    "Do not assume it did not run or automatically repeat it."
);

struct Fixture {
    gates: Arc<MemoryGates>,
    transport: Arc<MockTransport>,
    directory: Arc<Atom<PathBuf>>,
    started: Arc<Signal>,
    finish: Arc<Signal>,
    deadline: Deadline,
}

impl Fixture {
    async fn open(&self) -> Result<(Agent, Arc<GateFacts>), String> {
        let facts = gate_facts(&self.gates, vec![TOOL.into()]);
        let state = DurableSession::open(GateStateStore::new(Arc::clone(&facts)), SESSION)
            .await
            .map_err(|err| format!("open round notice: {err}"))?;
        let directory = Arc::clone(&self.directory);
        let started = Arc::clone(&self.started);
        let finish = Arc::clone(&self.finish);
        let (agent, _) = Claude::builder(
            sim_client(Arc::clone(&self.transport), "http://claude.sim")?,
            MODEL_SONNET,
            crate::context(),
        )
        .session_id(SESSION)
        .workspace(INITIAL)
        .upstream_context()
        .deadline(self.deadline)
        .tools_factory(move |_| {
            let started = Arc::clone(&started);
            let finish = Arc::clone(&finish);
            let cwd = Arc::clone(&directory);
            let def = ToolDefinition {
                name: TOOL.into(),
                description: "Change the working directory".into(),
                input_schema: json!({"type":"object", "properties":{}}).into(),
                strict: None,
                defer_loading: false,
                cache_control: None,
            };
            let tools = ClaudeTools::new().tool_with_context(def, move |_, _| {
                cwd.set(CHANGED.into());
                started.fire();
                let finish = Arc::clone(&finish);
                async move {
                    finish.wait().await;
                    Ok(ClaudeToolReply::success(ToolResultContent::Text(
                        "moved".into(),
                    )))
                }
            });
            Ok(nanocode::claude::sim::with_working_directory(
                tools,
                Arc::clone(&directory),
            ))
        })
        .durability(state)
        .await
        .map_err(|err| format!("round notice durability: {err}"))?
        .build()
        .map_err(|err| format!("build round notice: {err}"))?;
        Ok((agent, facts))
    }
}

enum Stop {
    EndAfterTools,
    CancelPending,
    CancelCommitted,
    Continue,
}

async fn commit_host_result(facts: &GateFacts) -> Result<(), String> {
    let output = serde_json::value::to_raw_value(&json!({"output":"moved", "success":true}))
        .map_err(|err| err.to_string())?;
    facts
        .log(SESSION)
        .append_at_tip(Box::new(move |_, sink| {
            sink.append(Fact::EffectResult(EffectResult {
                call_id: CALL.into(),
                output: nanocode_durability_core::Value::Inline(output),
                duration_ns: None,
                status: Some("completed".into()),
                tool: Some(TOOL.into()),
                structured_result: None,
            }))
        }))
        .await
        .map_err(|err| err.to_string())?;
    Ok(())
}

async fn session(
    clock: &Arc<Clock>,
    reopen: bool,
    stop: Stop,
) -> Result<Vec<CapturedRequest>, String> {
    let mut calls = vec![(CALL, TOOL, json!({}))];
    if matches!(stop, Stop::CancelPending) {
        calls.push((SECOND, TOOL, json!({})));
    }
    let mut fixture = Fixture {
        gates: Arc::new(MemoryGates::new()),
        transport: MockTransport::scripted(
            clock,
            vec![ScriptedReply::Sse {
                status: 200,
                body: sse_tool_uses("msg_cd", MODEL_SONNET, None, &calls),
            }],
        ),
        directory: Arc::new(Atom::new(INITIAL.into())),
        started: Arc::new(Signal::new()),
        finish: Arc::new(Signal::new()),
        deadline: Deadline::new(
            nanocode_platform::unix_millis() + 120_000,
            Duration::from_secs(120),
        ),
    };
    let (agent, facts) = fixture.open().await?;
    let turn = agent
        .prompt(PromptRequest::new("change directory"))
        .await
        .map_err(|e| e.to_string())?;
    fixture.started.wait().await;
    clock.skip(Duration::from_secs(65));
    if matches!(stop, Stop::Continue) {
        fixture.finish.fire();
        turn.result().await.map_err(|e| e.to_string())?;
        return Ok(fixture.transport.captured());
    }
    if matches!(stop, Stop::EndAfterTools) {
        turn.control()
            .end_after_tools()
            .await
            .map_err(|e| e.to_string())?;
        fixture.finish.fire();
        turn.result().await.map_err(|e| e.to_string())?;
    } else {
        if matches!(stop, Stop::CancelCommitted) {
            commit_host_result(&facts).await?;
        }
        turn.cancel().await.map_err(|e| e.to_string())?;
        if !matches!(
            turn.result().await,
            Err(nanocode::NanocodeError::TurnCancelled)
        ) {
            return Err("round notice: expected cancellation during tool".into());
        }
    }
    agent.flush().await.map_err(|e| e.to_string())?;
    facts.log(SESSION).ack().await.map_err(|e| e.to_string())?;
    clock.skip(Duration::from_secs(5));
    let agent = if reopen {
        agent.shutdown().await.map_err(|e| e.to_string())?;
        fixture.directory = Arc::new(Atom::new(INITIAL.into()));
        let (reopened, _) = fixture.open().await?;
        reopened
    } else {
        let request = if matches!(stop, Stop::EndAfterTools) {
            ForkRequest::latest()
        } else {
            ForkRequest::at(agent.checkpoint().await.map_err(|e| e.to_string())?)
        };
        let (child, _) = agent.fork(request).await.map_err(|e| e.to_string())?;
        run_prompt(&child, PromptRequest::new(KEEP)).await?;
        agent
    };
    fixture.directory.set("/workspace/final".into());
    run_prompt(&agent, PromptRequest::new(NEXT)).await?;
    Ok(fixture.transport.captured())
}

pub(super) fn check(
    seed: u64,
    stats: &mut PromptCacheStats,
    digest: &mut u64,
) -> Result<(), String> {
    let run = |reopen, stop| {
        let clock = Clock::new();
        run_sync(
            seed,
            "claude_round_notice",
            &clock,
            session(&clock, reopen, stop),
        )
    };
    let ended = run(false, Stop::EndAfterTools)?;
    let closed = run(true, Stop::EndAfterTools)?;
    check_prefix(&ended, &closed, &[CALL], "moved")?;
    record_wires(digest, &ended);
    record_wires(digest, &closed);
    let live = run(false, Stop::CancelCommitted)?;
    let reopened = run(true, Stop::CancelCommitted)?;
    check_prefix(&live, &reopened, &[CALL], "moved")?;
    let pending = run(false, Stop::CancelPending)?;
    let restored = run(true, Stop::CancelPending)?;
    check_prefix(&pending, &restored, &[CALL, SECOND], INTERRUPTED)?;
    let continued = run(false, Stop::Continue)?;
    let [_, sent] = continued.as_slice() else {
        return Err("round notice: expected a second model call after tools".into());
    };
    let body = &sent.body;
    if body
        .matches("<total_tokens>14999788 tokens left</total_tokens>")
        .count()
        != 1
        || !body.contains("Primary working directory: /workspace/subdir (was /workspace)")
        || !body.contains("Time limit: 55 s of this task's 2 min remain.")
    {
        return Err("round notice: missing or repeated notice after tools".into());
    }
    record_wires(digest, &live);
    record_wires(digest, &reopened);
    record_wires(digest, &pending);
    record_wires(digest, &restored);
    record_wires(digest, &continued);
    stats.claude_checks += 3;
    stats.cache_hits += 3;
    Ok(())
}

fn check_prefix(
    live: &[CapturedRequest],
    reopened: &[CapturedRequest],
    calls: &[&str],
    expected: &str,
) -> Result<(), String> {
    let ([_, child, parent], [_, restored]) = (live, reopened) else {
        return Err(format!(
            "round notice: unexpected call counts {}, {}",
            live.len(),
            reopened.len()
        ));
    };
    let parent = parse_wire(&parent.body, "live")?;
    let restored = parse_wire(&restored.body, "reopened")?;
    let child = parse_wire(&child.body, "fork")?;
    if parent["messages"] != restored["messages"] {
        return Err(format!(
            "round notice: live {} != reopened {}",
            parent["messages"], restored["messages"]
        ));
    }
    let history = restored["messages"].to_string();
    let (prefix, notices) = history
        .split_once(NEXT)
        .ok_or("round notice: missing next prompt")?;
    let mut results = restored["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| message["content"].as_array())
        .flatten()
        .filter(|block| block["type"] == "tool_result");
    for &call in calls {
        let result = results.next().ok_or("round notice: missing tool result")?;
        if result["tool_use_id"] != call
            || result["content"] != expected
            || (expected == INTERRUPTED && result["is_error"] != true)
        {
            return Err(format!("round notice: wrong result for {call}: {result}"));
        }
    }
    if results.next().is_some()
        || !prefix.contains("tool_result")
        || prefix.matches("<total_tokens>").count() != 1
        || notices.matches("<total_tokens>").count() != 1
        || !notices.contains("<total_tokens>15000000 tokens left</total_tokens>")
        || !notices.contains("Primary working directory: /workspace/final (was /workspace)")
        || !notices.contains("Time limit: 50 s of this task's 2 min remain.")
        || !notices.contains("Keep working until then.")
    {
        return Err(format!("round notice: wrong history {history}"));
    }
    if history.matches("# Environment update").count() != 1
        || history.matches("Time limit: ").count() != 1
    {
        return Err("round notice: repeated directory or deadline".into());
    }
    if !child["messages"]
        .to_string()
        .starts_with(&format!("{prefix}{KEEP}"))
        || child["system"] != restored["system"]
        || child["tools"] != restored["tools"]
    {
        return Err("round notice: keepalive cache prefix differs from reopened parent".into());
    }
    Ok(())
}
