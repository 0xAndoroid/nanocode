use super::*;
use nanocode_durability::facts::{BlockRef, EffectResult, Intent, IntentTarget, Value as Stored};
use nanocode_sync::Signal;

const TOOL: &str = "hold";
const FINISHED: &str = "call_finished";
const HELD: &str = "call_held";
const DONE: &str = "done";
const HOSTED: &str = "hosted";
const FIRST: &str = "hold the line";
const NEXT: &str = "next prompt";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Host {
    Silent,
    Answered,
}

#[derive(Clone, Copy, Debug)]
struct Stop {
    host: Host,
    from_store: bool,
    expected: &'static str,
}

const STOPS: [Stop; 4] = [
    Stop {
        host: Host::Silent,
        from_store: false,
        expected: DONE,
    },
    Stop {
        host: Host::Answered,
        from_store: false,
        expected: HOSTED,
    },
    Stop {
        host: Host::Answered,
        from_store: true,
        expected: HOSTED,
    },
    Stop {
        host: Host::Silent,
        from_store: true,
        expected: "Tool execution interrupted by a host crash; outcome unknown.",
    },
];

struct Hold {
    calls: AtomicUsize,
    held: Arc<Signal>,
}

impl nanocode::FunctionHandler for Hold {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            if self.calls.fetch_add(1, Ordering::AcqRel) > 0 {
                self.held.fire();
                std::future::pending::<()>().await;
            }
            Ok(DONE.into())
        })
    }
}

async fn append(
    facts: &GateFacts,
    state_id: &str,
    fact: Fact<Stored, Box<RawValue>>,
) -> Result<(), String> {
    facts
        .log(state_id)
        .append_at_tip(Box::new(move |_, sink| sink.append(fact)))
        .await
        .map(drop)
        .map_err(|err| format!("append host fact: {err}"))
}

fn hosted() -> Result<Fact<Stored, Box<RawValue>>, String> {
    Ok(Fact::EffectResult(EffectResult {
        call_id: HELD.into(),
        output: Stored::Inline(raw_json(&json!({ "output": HOSTED, "success": true }))?),
        duration_ns: None,
        status: Some("completed".into()),
        tool: Some(TOOL.into()),
        structured_result: None,
    }))
}

fn build(
    wire: &Arc<SimWire>,
    durable: DurableSession,
    held: &Arc<Signal>,
) -> impl Future<Output = Result<Agent, String>> {
    let openai = base_openai_https(wire, Model::Sol62, false);
    let tools = Tools::builder()
        .without_defaults()
        .exposure(nanocode_tool_host::ToolExposure::DirectOnly)
        .tool(FunctionTool::new(
            TOOL,
            "Hold until released",
            json!({ "type": "object", "properties": {} }),
            Arc::new(Hold {
                calls: AtomicUsize::new(0),
                held: Arc::clone(held),
            }),
        ))
        .build();
    async move {
        let (agent, _events) = CodexBuilder::new(openai?, crate::context())
            .workspace(sim_workspace())
            .tools(tools.map_err(|err| format!("hold tools: {err}"))?)
            .durability(durable)
            .await
            .map_err(|err| format!("interrupted durability: {err}"))?
            .build()
            .map_err(|err| format!("interrupted build: {err}"))?;
        Ok(agent)
    }
}

fn session(seed: u64, host: Host) -> Result<[Vec<Value>; 2], String> {
    let clock = Clock::new();
    let wire = SimWire::new(Arc::clone(&clock));
    wire.push_http(HttpPlan::ResponsesFunctionCalls {
        response_id: format!("resp_held_{seed}"),
        call_ids: vec![FINISHED.into(), HELD.into()],
        tool_name: TOOL.into(),
    });
    for next in ["live", "reopened"] {
        wire.push_http(HttpPlan::ResponsesText {
            response_id: format!("resp_{next}_{seed}"),
            text: "ok".into(),
        });
    }
    let state_id = format!("codex-interrupted-{seed}");
    let target = Arc::clone(&wire);
    run_to_completion(seed ^ 0x1a7e, &clock, async move {
        let env = SimGateEnv::new(&state_id)?;
        let held = Arc::new(Signal::new());
        let agent = build(&target, env.open_durable(&state_id).await?, &held).await?;
        let turn = agent
            .prompt(PromptRequest::new(FIRST).request_id("held"))
            .await
            .map_err(|err| format!("prompt held: {err}"))?;
        held.wait().await;
        if host == Host::Answered {
            append(&env.facts, &state_id, hosted()?).await?;
        }
        turn.cancel()
            .await
            .map_err(|err| format!("cancel held: {err}"))?;
        if !matches!(
            turn.result().await,
            Err(nanocode::NanocodeError::TurnCancelled)
        ) {
            return Err("the held turn did not end cancelled".into());
        }
        agent.flush().await.map_err(|err| err.to_string())?;
        env.facts
            .log(&state_id)
            .ack()
            .await
            .map_err(|err| format!("ack held: {err}"))?;
        let checkpoint = agent.checkpoint().await.map_err(|err| err.to_string())?;
        let (live, _events) = agent
            .fork(ForkRequest::at(checkpoint))
            .await
            .map_err(|err| format!("fork the cancelled session: {err}"))?;
        run_turn(&live, NEXT, "live").await?;
        agent.shutdown().await.map_err(|err| err.to_string())?;
        let reopened = build(&target, env.reopen_durable(&state_id).await?, &held).await?;
        run_turn(&reopened, NEXT, "reopened").await.map(drop)
    })?;
    let requests = wire.http_requests();
    let [_, live, reopened] = requests.as_slice() else {
        return Err(format!(
            "interrupted: expected 3 requests, got {}",
            requests.len()
        ));
    };
    let history = |request| {
        let input = input_items(request);
        input
            .iter()
            .position(|item| has_text(item.get("content"), NEXT))
            .map(|end| input[..end].to_vec())
            .ok_or("interrupted: the next prompt is missing")
    };
    Ok([history(live)?, history(reopened)?])
}

fn check_history(seed: u64, digest: &mut u64, host: Host) -> Result<(), String> {
    let [live, reopened] = session(seed, host)?;
    if live != reopened {
        return Err(format!(
            "interrupted (codex_interrupted_result_dropped): live {} != reopened {}",
            Value::from(live),
            Value::from(reopened)
        ));
    }
    let output = |id: &str| {
        live.iter()
            .find(|item| item["type"] == "function_call_output" && item["call_id"] == id)
            .and_then(|item| item["output"].as_str())
            .ok_or_else(|| format!("interrupted: {id} has no output in {live:?}"))
    };
    let held = output(HELD)?;
    let settled = match host {
        Host::Silent => held.starts_with("aborted by user after "),
        Host::Answered => held == HOSTED,
    };
    if output(FINISHED)? != DONE || !settled {
        return Err(format!("interrupted: wrong tool outputs in {live:?}"));
    }
    let history = Value::from(live).to_string();
    if history.matches("<turn_aborted>").count() != 1 {
        return Err(format!("interrupted: wrong turn marker in {history}"));
    }
    if host == Host::Answered {
        feed_bytes(digest, history.as_bytes());
    }
    Ok(())
}

fn check_stopped(seed: u64, stop: Stop) -> Result<(), String> {
    let clock = Clock::new();
    let wire = SimWire::new(Arc::clone(&clock));
    wire.push_http(HttpPlan::ResponsesFunctionCalls {
        response_id: format!("resp_held_{seed}"),
        call_ids: vec![FINISHED.into(), HELD.into()],
        tool_name: TOOL.into(),
    });
    wire.push_http(HttpPlan::ResponsesText {
        response_id: format!("resp_resumed_{seed}"),
        text: "ok".into(),
    });
    let state_id = format!("codex-stopped-{seed}");
    let target = Arc::clone(&wire);
    run_to_completion(seed ^ 0x1a80, &clock, async move {
        let env = SimGateEnv::new(&state_id)?;
        let held = Arc::new(Signal::new());
        let agent = build(&target, env.open_durable(&state_id).await?, &held).await?;
        let turn = agent
            .prompt(PromptRequest::new(FIRST).request_id("held"))
            .await
            .map_err(|err| format!("prompt held: {err}"))?;
        held.wait().await;
        agent.shutdown().await.map_err(|err| err.to_string())?;
        if !matches!(
            turn.result().await,
            Err(nanocode::NanocodeError::TurnStopped)
        ) {
            return Err("the held turn did not end stopped".into());
        }
        drop(agent);
        if stop.host == Host::Answered {
            append(&env.facts, &state_id, hosted()?).await?;
        }
        let durable = if stop.from_store {
            env.facts
                .log(&state_id)
                .ack()
                .await
                .map_err(|err| format!("ack stopped: {err}"))?;
            env.reopen_durable(&state_id).await?
        } else {
            env.open_durable(&state_id).await?
        };
        let resumed = build(&target, durable, &held).await?;
        run_turn(&resumed, FIRST, "held").await.map(drop)
    })?;
    let requests = wire.http_requests();
    let [_, resumed] = requests.as_slice() else {
        return Err(format!(
            "stopped: expected 2 requests, got {}",
            requests.len()
        ));
    };
    let input = input_items(resumed);
    let held = input
        .iter()
        .find(|item| item["type"] == "function_call_output" && item["call_id"] == HELD)
        .and_then(|item| item["output"].as_str())
        .ok_or("stopped: the held call has no output")?;
    let marked = input
        .iter()
        .any(|item| item.to_string().contains("<turn_aborted>"));
    if marked || !held.starts_with(stop.expected) {
        return Err(format!(
            "stopped (codex_stopped_turn_interrupted): {stop:?} resumed with {held:?}, marker={marked}"
        ));
    }
    Ok(())
}

struct Ungated;

impl nanocode_gates::Tools for Ungated {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::None
    }
}

fn check_late_result(seed: u64) -> Result<(), String> {
    let clock = Clock::new();
    let state_id = format!("codex-late-{seed}");
    run_to_completion(seed ^ 0x1a7f, &clock, async move {
        let gates = Arc::new(MemoryGates::new());
        let open = || {
            let facts = Arc::new(GateFacts::new(GateConfig {
                store: Arc::clone(&gates) as SharedGates,
                policy: Policy {
                    codec: Codec::Plain,
                    at_risk: AtRisk { max: Some(0) },
                    seen: Window::Turns(16),
                    thinking: ThinkingRetention::Session,
                },
                extract: Arc::new(CodexExtract::new(false, Vec::new())),
                tools: Arc::new(Ungated),
                workspace: None,
            }));
            let log: Arc<dyn nanocode_durability::FactLog> = facts.log(&state_id);
            CodexFacts::open(log)
                .map(|codex| (facts, codex.keeping_only_facts(true)))
                .map_err(|err| format!("open late facts: {err}"))
        };
        let (facts, codex) = open()?;
        let turn = "late".to_owned();
        let model_out = codex
            .commit(Fact::ModelOut(ModelOut {
                turn: turn.clone(),
                response: raw_json(&json!({
                    "id": "resp_late",
                    "output": [{
                        "type": "function_call",
                        "id": "fc_late",
                        "call_id": HELD,
                        "name": TOOL,
                        "arguments": "{}"
                    }]
                }))?,
                content: None,
                duration_ns: None,
                attempt: None,
                time_to_first_event_ns: None,
                time_to_first_output_ns: None,
                replayed: false,
            }))
            .await
            .map_err(|err| format!("late model output: {err}"))?;
        for fact in [
            Fact::Intent(Intent {
                turn: Some(turn.clone()),
                call_id: HELD.into(),
                tool: TOOL.into(),
                target: IntentTarget::ToolUse(BlockRef {
                    model_out,
                    block: 0,
                }),
                cell: false,
            }),
            harness_fact(
                &turn,
                CodexDecision::Splice {
                    from: 1,
                    to: 1,
                    items: vec![ResponseItem::function_call_output(
                        HELD.to_owned(),
                        FunctionOutputBody::Text("aborted".into()),
                    )],
                },
            )?,
        ] {
            codex
                .commit(fact)
                .await
                .map_err(|err| format!("late interruption: {err}"))?;
        }
        append(&facts, &state_id, hosted()?).await?;
        facts
            .log(&state_id)
            .ack()
            .await
            .map_err(|err| format!("late ack: {err}"))?;
        let live = codex
            .read(|fold| fold.request())
            .await
            .map_err(|err| format!("late live read: {err}"))?
            .map_err(|err| err.to_string())?;
        let (_, reopened) = open()?;
        let reopened = reopened
            .read(|fold| fold.request())
            .await
            .map_err(|err| format!("interrupted (codex_splice_keeps_round): {err}"))?
            .map_err(|err| err.to_string())?;
        if live != reopened {
            return Err("interrupted: a late host result changed the reopened history".into());
        }
        Ok(())
    })
}

pub(super) fn check(
    seed: u64,
    digest: &mut u64,
    stats: &mut PromptCacheStats,
) -> Result<(), String> {
    check_history(seed, digest, Host::Silent)?;
    check_history(seed, digest, Host::Answered)?;
    check_late_result(seed)?;
    for stop in STOPS {
        check_stopped(seed, stop)?;
    }
    stats.codex_checks += 7;
    stats.cold_resumes += 6;
    stats.cache_hits += 2;
    Ok(())
}
