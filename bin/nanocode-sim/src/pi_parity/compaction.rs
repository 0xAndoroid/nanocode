use std::{cell::RefCell, sync::Arc};

use nanocode::pi::{
    DEFAULT_KEEP_RECENT_TOKENS, DEFAULT_RESERVE_TOKENS, OpenAiEndpoint, Pi, PiBuilder, PiHarness,
};
use nanocode_agent_core::events::AgentEventKind;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Executor, Task},
    rng::Rng,
    sqlstore::SimSql,
};

use super::ScriptedOpenAiSender;

const FINAL: &str = "All done!";
const HISTORY: &str = "Recorded history summary";
const PREFIX: &str = "Recorded prefix summary";

#[derive(Clone, Copy, Debug)]
enum Case {
    Threshold,
    Overflow,
    RejectedSummary,
}

fn reply(text: &str, input: u64, output: u64, truncated: bool) -> String {
    let (event, status) = if truncated {
        ("response.incomplete", "incomplete")
    } else {
        ("response.completed", "completed")
    };
    [
        json!({"type": "response.output_text.delta", "delta": text}),
        json!({"type": "response.output_item.done", "item": {
            "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": text}]
        }}),
        json!({"type": event, "response": {
            "model": "gpt-6.2-astra", "status": status,
            "incomplete_details": truncated.then(|| json!({"reason": "max_output_tokens"})),
            "usage": {"input_tokens": input, "output_tokens": output}
        }}),
    ]
    .into_iter()
    .map(|value| format!("data: {value}\n\n"))
    .collect()
}

fn scripted(case: Case) -> Arc<ScriptedOpenAiSender> {
    let mut replies = vec![reply(FINAL, 20, 5, false), reply(FINAL, 25_000, 5, false)];
    if matches!(case, Case::Overflow) {
        replies.push(
            "data: {\"type\":\"error\",\"message\":\"context_length_exceeded\"}\n\n".to_owned(),
        );
    }
    replies.extend([
        reply(HISTORY, 110, 11, false),
        reply(PREFIX, 220, 22, matches!(case, Case::RejectedSummary)),
        reply(FINAL, 40, 4, false),
    ]);
    Arc::new(ScriptedOpenAiSender::new(replies))
}

async fn run(seed: u64, clock: &Arc<Clock>, case: Case) -> Result<(), String> {
    let sender = scripted(case);
    let harness = PiHarness::new()
        .openai(OpenAiEndpoint {
            base_url: "https://pi.invalid/v1".to_owned(),
            api_key: Some("test-key".to_owned()),
            subscription: false,
            model_prefix: None,
        })
        .sender(sender.clone());
    let kv = SimSql::open(seed, clock);
    let store = nanocode::session_store(kv.store()).map_err(|error| error.to_string())?;
    let runtime = nanocode::Nanocode::builder()
        .runner_management(false)
        .durability(store)
        .pi(harness)
        .for_backend::<Pi>()
        .model("gpt-6.2-astra".to_owned())
        .workspace("/workspace")
        .build()
        .map_err(|error| error.to_string())?;
    let (agent, mut events) = runtime
        .spawn()
        .build()
        .await
        .map_err(|error| error.to_string())?;
    for prompt in ["Start".to_owned(), " fixture".repeat(25_000)] {
        let turn = agent
            .prompt(prompt)
            .await
            .map_err(|error| error.to_string())?;
        turn.result().await.map_err(|error| error.to_string())?;
    }
    while events.try_recv().is_some() {}
    if !matches!(case, Case::Overflow) {
        agent
            .set_auto_compact_token_limit(Some(DEFAULT_RESERVE_TOKENS + DEFAULT_KEEP_RECENT_TOKENS))
            .await
            .map_err(|error| error.to_string())?;
    }
    let turn = agent
        .prompt("Finish")
        .await
        .map_err(|error| error.to_string())?;
    let result = turn.result().await.map_err(|error| error.to_string())?;
    let visible = assistant_text(&mut events)?;
    let _ = agent.shutdown().await;
    let usage = result
        .usage
        .ok_or_else(|| format!("{case:?}: turn omitted usage"))?;
    check_history(case, &sender.captured())?;
    let tokens = (usage.input_tokens(), usage.output_tokens());
    if visible != [json!(FINAL)] || tokens != (370, 37) || result.final_message != FINAL {
        return Err(format!(
            "{case:?}: visible deltas {visible:?}, tokens {tokens:?}, final {:?}",
            result.final_message
        ));
    }
    Ok(())
}

fn check_history(case: Case, bodies: &[Value]) -> Result<(), String> {
    let expected_calls = if matches!(case, Case::Overflow) { 6 } else { 5 };
    if bodies.len() != expected_calls {
        return Err(format!(
            "{case:?}: expected {expected_calls} model calls, got {}",
            bodies.len()
        ));
    }
    let main_request = bodies.last().ok_or("no main request")?.to_string();
    let inserted = main_request.contains(HISTORY) && main_request.contains(PREFIX);
    if inserted == matches!(case, Case::RejectedSummary) {
        return Err(format!("{case:?}: wrong compaction state in main request"));
    }
    Ok(())
}

fn assistant_text(
    events: &mut nanocode_agent_core::events::AgentEvents,
) -> Result<Vec<Value>, String> {
    let mut visible = Vec::new();
    while let Some(event) = events.try_recv() {
        if event.kind == AgentEventKind::AssistantDelta {
            let payload: Value =
                serde_json::from_str(event.payload.get()).map_err(|error| error.to_string())?;
            visible.push(payload["text"].clone());
        }
    }
    Ok(visible)
}

pub(super) fn check(seed: u64, clock: &Arc<Clock>) -> Result<(), String> {
    let result = RefCell::new(None);
    let mut executor = Executor::new(Arc::clone(clock), Rng::derive(seed, "pi_compaction"));
    let task: Task<'_> = Box::pin(async {
        let mut failures = Vec::new();
        for case in [Case::Threshold, Case::Overflow, Case::RejectedSummary] {
            if let Err(error) = run(seed, clock, case).await {
                failures.push(error);
            }
        }
        result.replace(Some(failures));
    });
    let ended = executor.run(vec![task], Some(clock.now_ns() + 30_000_000_000));
    let failures = result
        .into_inner()
        .ok_or_else(|| format!("Pi compaction task did not complete (ended={ended:?})"))?;
    if !failures.is_empty() {
        return Err(failures.join("; "));
    }
    Ok(())
}
