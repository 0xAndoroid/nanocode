use super::*;
use crate::mocks::{
    WireResponse, codex_function_call, codex_message, codex_output_sse, scripted_sync,
};
use nanocode::pi::{OpenAiEndpoint, OpenAiWire};
use nanocode_http::StatusCode;

fn response(wire: OpenAiWire, tool: bool) -> String {
    let call = codex_function_call("fc_1", "call_1", TOOL, "{}");
    if wire == OpenAiWire::Responses {
        let item = if tool {
            call
        } else {
            codex_message("msg", "done")
        };
        return codex_output_sse("resp", item, TURN_INPUT);
    }
    let (delta, reason) = if tool {
        (
            json!({"tool_calls":[{"index":0,"id":"call_1","type":"function",
            "function":{"name":TOOL,"arguments":"{}"}}]}),
            "tool_calls",
        )
    } else {
        (json!({"content":"done"}), "stop")
    };
    let chunk = json!({"choices":[{"delta":delta,"finish_reason":reason}],
        "usage":{"prompt_tokens":TURN_INPUT,"completion_tokens":1}});
    format!("data: {chunk}\n\ndata: [DONE]\n\n")
}

#[derive(Clone, Copy, Debug)]
enum HostReply {
    Continue,
    Finish(u64),
    Stale,
    Lost,
    Cancel,
}

async fn check(wire: OpenAiWire, reply: HostReply) -> Result<(), String> {
    let sent = Arc::new(AtomicU64::new(0));
    let count = Arc::clone(&sent);
    let sender = scripted_sync(move |_, _| match count.fetch_add(1, Ordering::Relaxed) {
        0 => WireResponse::Status(StatusCode::SERVICE_UNAVAILABLE, json!({"message":"busy"})),
        n => WireResponse::Sse(response(wire, n == 1)),
    });
    let harness = PiHarness::new()
        .openai(OpenAiEndpoint {
            base_url: "https://pi.invalid/v1".into(),
            api_key: Some("fixture".into()),
            wire,
            ..Default::default()
        })
        .sender(Arc::new(sender));
    let tools = Tools::builder()
        .without_defaults()
        .tool(nanocode::FunctionTool::new(
            TOOL,
            "Probe",
            json!({"type":"object", "properties":{}}),
            Arc::new(Probe(Wire::new(false))),
        ))
        .build()
        .map_err(failed("tools"))?;
    let facts = gate_facts(Arc::new(MemoryGates::new()));
    let builder = Nanocode::builder(crate::context());
    let builder = match wire {
        OpenAiWire::Responses => builder.gates(Arc::clone(&facts)),
        OpenAiWire::ChatCompletions => {
            builder.durability(MemoryStore::new().map_err(failed("store"))?)
        }
    };
    let runtime = builder
        .runner_management(false)
        .workspace("/workspace")
        .tools(tools)
        .pi(harness)
        .for_backend::<Pi>()
        .model("gpt-6.2-astra".to_owned())
        .build()
        .map_err(failed("runtime"))?;
    let (agent, _events) = runtime
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(failed("spawn"))?;
    if wire == OpenAiWire::Responses {
        facts.log(SESSION).claim().await.map_err(failed("claim"))?;
    }
    let asked = Arc::new(Atom::new(Vec::new()));
    let log = Arc::clone(&asked);
    let check: BeforeAttempt = Arc::new(move |mut boundary| {
        log.update(|seen| seen.push(boundary.clone()));
        Box::pin(async move {
            let decision = match reply {
                HostReply::Finish(at) if at == boundary.attempt => AttemptDecision::Finish,
                HostReply::Lost => return None,
                HostReply::Stale => {
                    boundary.through += 1;
                    AttemptDecision::Continue
                }
                HostReply::Cancel => return std::future::pending().await,
                _ => AttemptDecision::Continue,
            };
            Some((boundary, decision))
        })
    });
    let mut turn = agent
        .prompt_gated(PromptRequest::new("probe").request_id("gate"), check)
        .await
        .map_err(failed("gated turn"))?;
    if matches!(reply, HostReply::Cancel) {
        until(|| !asked.get().is_empty()).await;
        turn.cancel().await.map_err(failed("cancel"))?;
    }
    let result = (&mut turn).await;
    let observed = std::iter::from_fn(|| turn.try_next()).collect::<Vec<_>>();
    let attempts = asked.get();
    let expected = match reply {
        HostReply::Continue => 3,
        HostReply::Finish(at) => at,
        _ => 1,
    };
    let dispatched = sent.load(Ordering::Relaxed);
    if attempts.len() as u64 != expected
        || dispatched != expected - u64::from(!matches!(reply, HostReply::Continue))
        || attempts.iter().zip(1..).any(|(boundary, n)| {
            let kind = if n == 2 {
                AgentEventKind::ModelAttemptRetrying
            } else {
                AgentEventKind::ModelCallStarted
            };
            boundary.attempt != n
                || boundary.session_id != SESSION
                || boundary.request_id != "gate"
                || boundary.turn_id != attempts[0].turn_id
                || !observed
                    .iter()
                    .any(|e| e.seq == boundary.through && e.kind == kind)
        })
    {
        return Err(format!(
            "{dispatched} sends, boundaries {attempts:?}, result {result:?}"
        ));
    }
    match reply {
        HostReply::Cancel if matches!(result, Err(NanocodeError::TurnCancelled)) => {}
        HostReply::Lost | HostReply::Stale
            if matches!(result, Err(NanocodeError::InvalidAttemptState { .. })) => {}
        HostReply::Continue | HostReply::Finish(_) => {
            let result = result.map_err(failed("gate result"))?;
            let finish = matches!(reply, HostReply::Finish(_));
            let expected_usage = dispatched.saturating_sub(1) * TURN_INPUT;
            if result.final_message() != if finish { "" } else { "done" }
                || result.usage().map(|usage| usage.input_tokens()) != Some(expected_usage)
                || result.finished_before_attempt() != attempts.last().filter(|_| finish)
                || observed.last().map(|event| event.kind) != Some(AgentEventKind::RunCompleted)
            {
                return Err(format!("unexpected gate outcome: {result:?}"));
            }
            if finish {
                let checkpoint = result
                    .try_checkpoint()
                    .map_err(failed("checkpoint"))?
                    .ok_or("missing boundary")?;
                let live = agent
                    .checkpoint()
                    .await
                    .map_err(failed("live checkpoint"))?;
                if checkpoint.payload() != live.payload()
                    || (dispatched == 2
                        && !checkpoint
                            .to_json()
                            .map_err(failed("encode"))?
                            .contains(RESULT))
                {
                    return Err("Finish did not preserve the completed history".into());
                }
            }
        }
        _ => return Err(format!("unexpected gate failure: {result:?}")),
    }
    agent.shutdown().await.map_err(failed("shutdown"))
}

pub(super) async fn turns() -> Result<(), String> {
    for wire in [OpenAiWire::Responses, OpenAiWire::ChatCompletions] {
        for reply in [
            HostReply::Continue,
            HostReply::Finish(1),
            HostReply::Finish(2),
            HostReply::Finish(3),
            HostReply::Stale,
            HostReply::Lost,
            HostReply::Cancel,
        ] {
            check(wire, reply)
                .await
                .map_err(|error| format!("{wire:?} {reply:?}: {error}"))?;
        }
    }
    Ok(())
}
