use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use nanocode::{
    ClaudeModel, FunctionHandler, FunctionTool, HostFuture, PromptRequest, SteerPriority, Tools,
    agent::input::Prompt, tools::ToolContext,
};
use nanocode_agent_core::events::AgentEventKind;
use nanocode_durability_core::StoreError;
use nanocode_gatelog::{GateStore, Head, LiveSink, MemoryGates, Session};
use nanocode_gates::{GateEffects, SharedGates};
use nanocode_sync::{Atom, Signal};
use nanocode_tool_host::effects::EffectGate;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    host,
    mocks::{Backend, WireResponse, claude_client, gate_facts, gate_facts_with, scripted},
    rng::{FNV_OFFSET, fnv},
    steercarry::epoch,
};

const MODEL: &str = "claude-haiku-5-5";
const PROBE_TOOL: &str = "probe";
const PROMPT_NOTICE: &str =
    "Say a few words to the caller before running tools. Tool was not executed.";
const STEER_NOTICE: &str = "Acknowledge the new request aloud first. Tool was not executed.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WordsBeforeToolsMutation {
    None,
    WordsBeforeToolsSkipped,
}

impl WordsBeforeToolsMutation {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "none" => Some(Self::None),
            "words_before_tools_skipped" => Some(Self::WordsBeforeToolsSkipped),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::WordsBeforeToolsSkipped => "words_before_tools_skipped",
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WordsBeforeToolsStats {
    pub prompt_refusals: u64,
    pub steer_refusals: u64,
    pub allowed_runs: u64,
    pub resume_runs: u64,
}

impl WordsBeforeToolsStats {
    pub const fn add(&mut self, other: &Self) {
        self.prompt_refusals += other.prompt_refusals;
        self.steer_refusals += other.steer_refusals;
        self.allowed_runs += other.allowed_runs;
        self.resume_runs += other.resume_runs;
    }
}

fn apply_mutation(mutation: WordsBeforeToolsMutation) {
    nanocode::claude::sim::mutate(match mutation {
        WordsBeforeToolsMutation::None => nanocode::claude::sim::Mutation::None,
        WordsBeforeToolsMutation::WordsBeforeToolsSkipped => {
            nanocode::claude::sim::Mutation::WordsBeforeToolsSkipped
        }
    });
}

fn clear_mutations() {
    apply_mutation(WordsBeforeToolsMutation::None);
}

struct ProbeTool {
    runs: Arc<AtomicU64>,
    hold_first: Option<(Arc<Signal>, Arc<Signal>)>,
}

impl FunctionHandler for ProbeTool {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _arguments: Value,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            let run = self.runs.fetch_add(1, Ordering::SeqCst);
            if run == 0
                && let Some((started, release)) = &self.hold_first
            {
                started.fire();
                release.wait().await;
            }
            Ok(Value::String(format!("probe-ok-{}", run + 1)))
        })
    }
}

struct GateBytes(Vec<Vec<u8>>);

impl LiveSink for GateBytes {
    fn head(&mut self, _head: Head) -> Result<(), StoreError> {
        Ok(())
    }

    fn gate(&mut self, _seq: u64, record: &[u8]) -> Result<(), StoreError> {
        self.0.push(record.to_vec());
        Ok(())
    }
}

fn result_text(payload: &Value) -> Option<&str> {
    payload["result"]["text"]
        .as_str()
        .or_else(|| payload["result"].as_str())
}

fn claude_sse_blocks(id: &str, blocks: &[Value], stop_reason: &str) -> String {
    let mut out = format!(
        "event: message_start\ndata: {}\n\n",
        json!({
            "type": "message_start",
            "message": {
                "id": id,
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {"input_tokens": 100, "output_tokens": 1}
            }
        })
    );
    for (index, block) in blocks.iter().enumerate() {
        let (start, delta) = match block["type"].as_str() {
            Some("thinking") => (
                json!({"type": "thinking", "thinking": "", "signature": "sig"}),
                json!({"type": "thinking_delta", "thinking": block["thinking"].as_str().unwrap_or_default()}),
            ),
            Some("text") => (
                json!({"type": "text", "text": ""}),
                json!({"type": "text_delta", "text": block["text"].as_str().unwrap_or_default()}),
            ),
            Some("tool_use") => (
                json!({
                    "type": "tool_use",
                    "id": block["id"],
                    "name": block["name"],
                    "input": {},
                }),
                json!({"type": "input_json_delta", "partial_json": "{}"}),
            ),
            _ => unreachable!("unsupported test block"),
        };
        out.push_str(&format!(
            "event: content_block_start\ndata: {}\n\nevent: content_block_delta\ndata: {}\n\nevent: content_block_stop\ndata: {}\n\n",
            json!({"type": "content_block_start", "index": index, "content_block": start}),
            json!({"type": "content_block_delta", "index": index, "delta": delta}),
            json!({"type": "content_block_stop", "index": index}),
        ));
    }
    out.push_str(&format!(
        "event: message_delta\ndata: {}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": null},
            "usage": {"output_tokens": 10}
        })
    ));
    out
}

async fn open_claude_with_store(
    session_id: &str,
    fresh: bool,
    store: SharedGates,
    runs: Arc<AtomicU64>,
    hold_first: Option<(Arc<Signal>, Arc<Signal>)>,
    responder: impl Fn(usize, &Value) -> WireResponse + Send + Sync + 'static,
) -> Result<(nanocode::Nanocode, nanocode::Agent, Arc<Atom<Vec<Value>>>), String> {
    let requests = Arc::new(Atom::new(Vec::<Value>::new()));
    let recorded = Arc::clone(&requests);
    let calls = Arc::new(AtomicU64::new(0));
    let responder = Arc::new(responder);
    let transport = scripted(move |_url, body| {
        let call = calls.fetch_add(1, Ordering::SeqCst) as usize;
        let recorded = Arc::clone(&recorded);
        let responder = Arc::clone(&responder);
        async move {
            let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            recorded.update(|all| all.push(parsed.clone()));
            responder(call, &parsed)
        }
    });
    let facts = gate_facts_with(
        Backend::Claude,
        store,
        Arc::new(crate::mocks::ExternalEffects),
        Vec::new(),
    );
    let gate: Arc<dyn EffectGate> = Arc::new(GateEffects::new(facts.log(session_id)));
    let client = claude_client(transport)?;
    let tools = Tools::builder()
        .effect_gate(gate)
        .without_defaults()
        .tool(FunctionTool::new(
            PROBE_TOOL,
            "probe external effect",
            json!({"type": "object"}),
            Arc::new(ProbeTool { runs, hold_first }),
        ))
        .build()
        .map_err(|e| format!("tools: {e}"))?;
    let harness = nanocode::ClaudeHarness::new(client).direct_tools_for(|_| true);
    let runtime = nanocode::Nanocode::builder(crate::context())
        .runner_management(false)
        .tools(tools)
        .gates(Arc::clone(&facts))
        .claude(harness)
        .build()
        .map_err(|e| format!("runtime: {e}"))?;
    let model: ClaudeModel = MODEL.parse().map_err(|e| format!("model: {e}"))?;
    let (agent, _events) = if fresh {
        runtime
            .spawn()
            .session_id(session_id)
            .backend::<nanocode::Claude>()
            .model(model)
            .build()
            .await
            .map_err(|e| format!("spawn: {e}"))?
    } else {
        runtime
            .open_session(session_id)
            .await
            .map_err(|e| format!("open: {e}"))?
    };
    if fresh {
        facts
            .log(session_id)
            .claim()
            .await
            .map_err(|e| format!("claim: {e}"))?;
    }
    Ok((runtime, agent, requests))
}

async fn open_claude(
    session_id: &str,
    runs: Arc<AtomicU64>,
    hold_first: Option<(Arc<Signal>, Arc<Signal>)>,
    responder: impl Fn(usize, &Value) -> WireResponse + Send + Sync + 'static,
) -> Result<(nanocode::Nanocode, nanocode::Agent, Arc<Atom<Vec<Value>>>), String> {
    let gates = Arc::new(MemoryGates::new());
    let _ = gate_facts(Backend::Claude, &gates);
    open_claude_with_store(
        session_id,
        true,
        gates as SharedGates,
        runs,
        hold_first,
        responder,
    )
    .await
}

async fn collect_tool_results(mut turn: nanocode::Turn) -> Result<Vec<Value>, String> {
    let _ = (&mut turn).await.map_err(|e| format!("turn: {e}"))?;
    let mut results = Vec::new();
    while let Some(event) = turn.try_next() {
        if event.kind == AgentEventKind::ToolResult {
            results.push(
                event
                    .decode_payload::<Value>()
                    .map_err(|e| format!("payload: {e}"))?,
            );
        }
    }
    Ok(results)
}

fn find_tool_result_block<'a>(request: &'a Value, call_id: &str) -> Option<&'a Value> {
    request["messages"]
        .as_array()?
        .iter()
        .filter_map(|msg| msg["content"].as_array())
        .flatten()
        .find(|block| {
            block["type"] == "tool_result" && block["tool_use_id"].as_str() == Some(call_id)
        })
}

async fn check_marked_prompt_refuses_once_then_allows(
    seed: u64,
    stats: &mut WordsBeforeToolsStats,
) -> Result<u64, String> {
    let runs = Arc::new(AtomicU64::new(0));
    let (_runtime, agent, requests) = open_claude(
        &format!("wbt-prompt-{seed}"),
        Arc::clone(&runs),
        None,
        |call, _body| match call {
            0 => WireResponse::Sse(claude_sse_blocks(
                "msg-1",
                &[
                    json!({"type": "thinking", "thinking": "checking quietly"}),
                    json!({"type": "tool_use", "id": "call-1", "name": PROBE_TOOL}),
                ],
                "tool_use",
            )),
            1 => WireResponse::Sse(claude_sse_blocks(
                "msg-2",
                &[json!({"type": "tool_use", "id": "call-2", "name": PROBE_TOOL})],
                "tool_use",
            )),
            _ => WireResponse::Sse(claude_sse_blocks(
                "msg-3",
                &[json!({"type": "text", "text": "done"})],
                "end_turn",
            )),
        },
    )
    .await?;

    let turn = agent
        .prompt(
            PromptRequest::new("Check status")
                .request_id("req-1")
                .words_before_tools(PROMPT_NOTICE),
        )
        .await
        .map_err(|e| format!("prompt: {e}"))?;
    let results = collect_tool_results(turn).await?;

    let ran = runs.load(Ordering::SeqCst);
    if ran != 1 {
        return Err(format!("expected 1 probe run (call-2 only), got {ran}"));
    }
    let first = results
        .iter()
        .find(|r| r["call_id"].as_str() == Some("call-1"))
        .ok_or("missing tool.result for call-1")?;
    if first["status"].as_str() != Some("failed")
        || first["refused_before_words"].as_bool() != Some(true)
    {
        return Err(format!(
            "call-1 should be refused_before_words failed, got {first}"
        ));
    }
    if result_text(first) != Some(PROMPT_NOTICE) {
        return Err(format!("unexpected refusal text: {:?}", result_text(first)));
    }
    let second = results
        .iter()
        .find(|r| r["call_id"].as_str() == Some("call-2"))
        .ok_or("missing tool.result for call-2")?;
    if second["status"].as_str() != Some("completed")
        || second["refused_before_words"].as_bool() == Some(true)
    {
        return Err(format!(
            "call-2 should run normally after one refusal, got {second}"
        ));
    }
    let reqs = requests.get();
    let second_req = reqs.get(1).ok_or("missing second model request")?;
    let block = find_tool_result_block(second_req, "call-1")
        .ok_or("second request missing refused tool_result for call-1")?;
    if block["is_error"] != Value::Bool(true)
        || block["content"] != Value::String(PROMPT_NOTICE.into())
    {
        return Err(format!("unexpected wire tool_result block: {block}"));
    }
    stats.prompt_refusals += 1;
    stats.allowed_runs += ran;
    Ok(fnv(FNV_OFFSET, &ran.to_le_bytes()))
}

async fn check_words_with_tool_and_unmarked_run_immediately(
    seed: u64,
    stats: &mut WordsBeforeToolsStats,
) -> Result<u64, String> {
    let runs = Arc::new(AtomicU64::new(0));
    let (_runtime, agent, _requests) = open_claude(
        &format!("wbt-words-{seed}"),
        Arc::clone(&runs),
        None,
        |call, _body| match call {
            0 => WireResponse::Sse(claude_sse_blocks(
                "msg-w1",
                &[
                    json!({"type": "text", "text": "Let me check that."}),
                    json!({"type": "tool_use", "id": "call-w1", "name": PROBE_TOOL}),
                ],
                "tool_use",
            )),
            1 => WireResponse::Sse(claude_sse_blocks(
                "msg-w2",
                &[json!({"type": "tool_use", "id": "call-w2", "name": PROBE_TOOL})],
                "tool_use",
            )),
            2 => WireResponse::Sse(claude_sse_blocks(
                "msg-w3",
                &[json!({"type": "text", "text": "all set"})],
                "end_turn",
            )),
            3 => WireResponse::Sse(claude_sse_blocks(
                "msg-u1",
                &[
                    json!({"type": "thinking", "thinking": "unmarked turn"}),
                    json!({"type": "tool_use", "id": "call-u1", "name": PROBE_TOOL}),
                ],
                "tool_use",
            )),
            _ => WireResponse::Sse(claude_sse_blocks(
                "msg-u2",
                &[json!({"type": "text", "text": "ok"})],
                "end_turn",
            )),
        },
    )
    .await?;

    let turn1 = agent
        .prompt(
            PromptRequest::new("Check with words")
                .request_id("req-w1")
                .words_before_tools(PROMPT_NOTICE),
        )
        .await
        .map_err(|e| format!("prompt 1: {e}"))?;
    let r1 = collect_tool_results(turn1).await?;
    if r1
        .iter()
        .any(|r| r["refused_before_words"].as_bool() == Some(true))
    {
        return Err("reply with words should not refuse tools".into());
    }

    let turn2 = agent
        .prompt(PromptRequest::new("Unmarked check").request_id("req-u1"))
        .await
        .map_err(|e| format!("prompt 2: {e}"))?;
    let r2 = collect_tool_results(turn2).await?;
    if r2
        .iter()
        .any(|r| r["refused_before_words"].as_bool() == Some(true))
    {
        return Err("unmarked prompt should not refuse tools".into());
    }

    let ran = runs.load(Ordering::SeqCst);
    if ran != 3 {
        return Err(format!("expected 3 probe runs, got {ran}"));
    }
    stats.allowed_runs += ran;
    Ok(fnv(FNV_OFFSET, &ran.to_le_bytes()))
}

async fn check_marked_steer_rearms(
    seed: u64,
    stats: &mut WordsBeforeToolsStats,
) -> Result<u64, String> {
    let runs = Arc::new(AtomicU64::new(0));
    let started = Arc::new(Signal::new());
    let release = Arc::new(Signal::new());
    let (_runtime, agent, _requests) = open_claude(
        &format!("wbt-steer-{seed}"),
        Arc::clone(&runs),
        Some((Arc::clone(&started), Arc::clone(&release))),
        |call, _body| match call {
            0 => WireResponse::Sse(claude_sse_blocks(
                "msg-s1",
                &[json!({"type": "tool_use", "id": "call-s1", "name": PROBE_TOOL})],
                "tool_use",
            )),
            1 => WireResponse::Sse(claude_sse_blocks(
                "msg-s2",
                &[
                    json!({"type": "thinking", "thinking": "silent after steer"}),
                    json!({"type": "tool_use", "id": "call-s2", "name": PROBE_TOOL}),
                ],
                "tool_use",
            )),
            2 => WireResponse::Sse(claude_sse_blocks(
                "msg-s3",
                &[
                    json!({"type": "text", "text": "Checking that too."}),
                    json!({"type": "tool_use", "id": "call-s3", "name": PROBE_TOOL}),
                ],
                "tool_use",
            )),
            _ => WireResponse::Sse(claude_sse_blocks(
                "msg-s4",
                &[json!({"type": "text", "text": "steer done"})],
                "end_turn",
            )),
        },
    )
    .await?;

    let mut turn = agent
        .prompt(PromptRequest::new("Start work").request_id("req-s1"))
        .await
        .map_err(|e| format!("prompt: {e}"))?;
    let control = turn.control();
    let steer_fut = async move {
        started.wait().await;
        let _ = control
            .steer_with_priority(
                "steer-1".to_owned(),
                Prompt::new("Also check B").with_words_before_tools(STEER_NOTICE),
                SteerPriority::Next,
            )
            .await;
        release.fire();
    };
    let collect_fut = async move {
        let _ = (&mut turn).await.map_err(|e| format!("turn: {e}"))?;
        let mut results = Vec::new();
        while let Some(event) = turn.try_next() {
            if event.kind == AgentEventKind::ToolResult {
                results.push(
                    event
                        .decode_payload::<Value>()
                        .map_err(|e| format!("payload: {e}"))?,
                );
            }
        }
        Ok::<_, String>(results)
    };
    let ((), results) = nanocode_sync::join!(steer_fut, collect_fut);
    let results = results?;

    let ran = runs.load(Ordering::SeqCst);
    if ran != 2 {
        return Err(format!(
            "expected 2 probe runs (call-s1 and call-s3), got {ran}"
        ));
    }
    let s2 = results
        .iter()
        .find(|r| r["call_id"].as_str() == Some("call-s2"))
        .ok_or("missing tool.result for call-s2")?;
    if s2["status"].as_str() != Some("failed")
        || s2["refused_before_words"].as_bool() != Some(true)
        || result_text(s2) != Some(STEER_NOTICE)
    {
        return Err(format!(
            "call-s2 should be refused with STEER_NOTICE, got {s2}"
        ));
    }
    stats.steer_refusals += 1;
    stats.allowed_runs += ran;
    Ok(fnv(FNV_OFFSET, &ran.to_le_bytes()))
}

fn persisted_bytes_for(seed: u64, marked: bool) -> Result<Vec<Vec<u8>>, String> {
    let clock = Arc::new(Clock::new());
    let session = format!("wbt-bytes-{seed}");
    host::entered(seed, &clock, || {
        let (ended, out) = epoch(seed, &clock, "words_before_tools_bytes", async {
            let gates = Arc::new(MemoryGates::new());
            let runs = Arc::new(AtomicU64::new(0));
            let (_runtime, agent, _requests) = open_claude_with_store(
                &session,
                true,
                Arc::clone(&gates) as SharedGates,
                runs,
                None,
                |call, _body| match call {
                    0 => WireResponse::Sse(claude_sse_blocks(
                        "msg-b1",
                        &[
                            json!({"type": "text", "text": "Checking."}),
                            json!({"type": "tool_use", "id": "call-b1", "name": PROBE_TOOL}),
                        ],
                        "tool_use",
                    )),
                    _ => WireResponse::Sse(claude_sse_blocks(
                        "msg-b2",
                        &[json!({"type": "text", "text": "done"})],
                        "end_turn",
                    )),
                },
            )
            .await?;
            let mut request = PromptRequest::new("Check status").request_id("req-b1");
            if marked {
                request = request.words_before_tools(PROMPT_NOTICE);
            }
            let turn = agent
                .prompt(request)
                .await
                .map_err(|e| format!("prompt: {e}"))?;
            let _ = collect_tool_results(turn).await?;
            let mut sink = GateBytes(Vec::new());
            gates
                .live(&Session::new(session.as_str()), &mut sink)
                .await
                .map_err(|e| format!("live: {e}"))?;
            Ok(sink.0)
        });
        match out {
            Some(Ok(bytes)) => Ok(bytes),
            other => Err(format!(
                "persisted_bytes_for(marked={marked}) failed (ended={ended:?}, out={other:?})"
            )),
        }
    })
}

fn check_persisted_bytes_identical(seed: u64) -> Result<u64, String> {
    let unmarked = persisted_bytes_for(seed, false)?;
    let marked = persisted_bytes_for(seed, true)?;
    if unmarked.is_empty() {
        return Err("expected persisted gate bytes".into());
    }
    if marked != unmarked {
        return Err(format!(
            "marked prompt persisted bytes differ from unmarked ({} vs {} gates)",
            marked.len(),
            unmarked.len()
        ));
    }
    if marked.iter().any(|gate| {
        gate.windows(br#""words_before_tools""#.len())
            .any(|w| w == br#""words_before_tools""#)
            || gate
                .windows(PROMPT_NOTICE.len())
                .any(|w| w == PROMPT_NOTICE.as_bytes())
    }) {
        return Err("persisted gate bytes must not contain words_before_tools or notice".into());
    }
    Ok(fnv(FNV_OFFSET, &(marked.len() as u64).to_le_bytes()))
}

fn check_resume_after_refusal_does_not_refuse_again(
    seed: u64,
    clock: &Arc<Clock>,
    stats: &mut WordsBeforeToolsStats,
) -> Result<u64, String> {
    let session = format!("wbt-resume-{seed}");
    let gates = Arc::new(MemoryGates::new());
    let reached_round_two = Arc::new(AtomicBool::new(false));
    let round_two_sig = Arc::new(Signal::new());
    let runs = Arc::new(AtomicU64::new(0));

    let reached = Arc::clone(&reached_round_two);
    let sig = Arc::clone(&round_two_sig);
    let (ended, first_out) = epoch(seed, clock, "words_before_tools_crash", async {
        let (_runtime, agent, _requests) = open_claude_with_store(
            &session,
            true,
            Arc::clone(&gates) as SharedGates,
            Arc::clone(&runs),
            None,
            move |call, body| match call {
                0 => WireResponse::Sse(claude_sse_blocks(
                    "msg-r1",
                    &[
                        json!({"type": "thinking", "thinking": "silent before crash"}),
                        json!({"type": "tool_use", "id": "call-r1", "name": PROBE_TOOL}),
                    ],
                    "tool_use",
                )),
                _ => {
                    if find_tool_result_block(body, "call-r1").is_some() {
                        reached.store(true, Ordering::Release);
                        sig.fire();
                    }
                    WireResponse::Split {
                        head: String::new(),
                        on_head: Box::new(|| {}),
                        tail: Box::pin(std::future::pending()),
                    }
                }
            },
        )
        .await?;
        let turn = agent
            .prompt(
                PromptRequest::new("Check status")
                    .request_id("req-r1")
                    .words_before_tools(PROMPT_NOTICE),
            )
            .await
            .map_err(|e| format!("prompt: {e}"))?;
        let ack_fut = async {
            round_two_sig.wait().await;
            agent.acknowledge().await.map_err(|e| format!("ack: {e}"))
        };
        let (ack_res, turn_res) = nanocode_sync::join!(ack_fut, collect_tool_results(turn));
        ack_res?;
        let _ = turn_res?;
        Ok(())
    });
    if !reached_round_two.load(Ordering::Acquire) {
        return Err(format!(
            "crash epoch never reached round 2 after refusal (ended={ended:?}, out={first_out:?})"
        ));
    }
    if !matches!(ended, Ended::Stuck | Ended::Crashed) {
        return Err(format!("expected crashed/stuck epoch, got {ended:?}"));
    }
    if runs.load(Ordering::SeqCst) != 0 {
        return Err(format!(
            "probe must not run before crash, got {}",
            runs.load(Ordering::SeqCst)
        ));
    }

    let (reopen_ended, reopen_out) = epoch(seed, clock, "words_before_tools_reopen", async {
        let (_runtime, agent, requests) = open_claude_with_store(
            &session,
            true,
            Arc::clone(&gates) as SharedGates,
            Arc::clone(&runs),
            None,
            |call, _body| match call {
                0 => WireResponse::Sse(claude_sse_blocks(
                    "msg-r2",
                    &[json!({"type": "tool_use", "id": "call-r2", "name": PROBE_TOOL})],
                    "tool_use",
                )),
                _ => WireResponse::Sse(claude_sse_blocks(
                    "msg-r3",
                    &[json!({"type": "text", "text": "resumed done"})],
                    "end_turn",
                )),
            },
        )
        .await?;
        let turn = agent
            .prompt(
                PromptRequest::new("Check status")
                    .request_id("req-r1")
                    .words_before_tools(PROMPT_NOTICE),
            )
            .await
            .map_err(|e| format!("reopen prompt: {e}"))?;
        let results = collect_tool_results(turn).await?;
        Ok((results, requests.get().len()))
    });
    let (results, req_count) = match reopen_out {
        Some(Ok(out)) => out,
        other => {
            return Err(format!(
                "reopen epoch failed (ended={reopen_ended:?}, out={other:?})"
            ));
        }
    };
    let ran = runs.load(Ordering::SeqCst);
    if ran != 1 {
        return Err(format!(
            "expected 1 probe run on resume (call-r2), got {ran} (reqs={req_count}, results={results:?})"
        ));
    }
    let r2 = results
        .iter()
        .find(|r| r["call_id"].as_str() == Some("call-r2"))
        .ok_or("missing tool.result for call-r2 on resume")?;
    if r2["status"].as_str() != Some("completed")
        || r2["refused_before_words"].as_bool() == Some(true)
    {
        return Err(format!("call-r2 must not be refused on resume, got {r2}"));
    }
    stats.resume_runs += ran;
    Ok(fnv(FNV_OFFSET, &ran.to_le_bytes()))
}

pub(crate) fn run_seed(
    seed: u64,
    mutation: WordsBeforeToolsMutation,
) -> Result<(u64, WordsBeforeToolsStats), String> {
    let d_bytes = check_persisted_bytes_identical(seed)?;
    let clock = Arc::new(Clock::new());
    host::entered(seed, &clock, || {
        apply_mutation(mutation);
        let mut stats = WordsBeforeToolsStats::default();
        let mut digest = fnv(FNV_OFFSET, &seed.to_le_bytes());
        digest = fnv(digest, &d_bytes.to_le_bytes());

        let result: Result<(), String> = (|| {
            let (ended, out) = epoch(
                seed,
                &clock,
                "words_before_tools_prompt",
                check_marked_prompt_refuses_once_then_allows(seed, &mut stats),
            );
            let d0 = match out {
                Some(Ok(d)) => d,
                other => {
                    return Err(format!(
                        "words_before_tools_prompt failed (ended={ended:?}, out={other:?})"
                    ));
                }
            };
            digest = fnv(digest, &d0.to_le_bytes());

            let (ended, out) = epoch(
                seed,
                &clock,
                "words_before_tools_allowed",
                check_words_with_tool_and_unmarked_run_immediately(seed, &mut stats),
            );
            let d1 = match out {
                Some(Ok(d)) => d,
                other => {
                    return Err(format!(
                        "words_before_tools_allowed failed (ended={ended:?}, out={other:?})"
                    ));
                }
            };
            digest = fnv(digest, &d1.to_le_bytes());

            let (ended, out) = epoch(
                seed,
                &clock,
                "words_before_tools_steer",
                check_marked_steer_rearms(seed, &mut stats),
            );
            let d2 = match out {
                Some(Ok(d)) => d,
                other => {
                    return Err(format!(
                        "words_before_tools_steer failed (ended={ended:?}, out={other:?})"
                    ));
                }
            };
            digest = fnv(digest, &d2.to_le_bytes());

            let d3 = check_resume_after_refusal_does_not_refuse_again(seed, &clock, &mut stats)?;
            digest = fnv(digest, &d3.to_le_bytes());
            Ok(())
        })();

        clear_mutations();
        result.map(|()| (digest, stats))
    })
}
