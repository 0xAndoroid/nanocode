use nanocode_durability_core::{Fact, FactLog};
use serde_json::Value;

use super::{FIRST_REQUEST, LONG_RESULT, LONG_RESULT_REPEATS, SESSION, Wire};

pub(super) async fn check(facts: &nanocode_gates::GateFacts, wire: &Wire) -> Result<(), String> {
    let replay = facts
        .log(SESSION)
        .replay()
        .await
        .map_err(|error| format!("Codex replay: {error}"))?;
    let mut responses = Vec::new();
    let mut results = Vec::new();
    replay
        .visit(|_, fact| match fact {
            Fact::ModelOut(out) if out.turn == FIRST_REQUEST => {
                responses.push(serde_json::from_str::<Value>(out.response.get()));
            }
            Fact::EffectResult(result) if result.call_id == "call_carry1" => {
                results.push(serde_json::from_str::<Value>(result.output.get()));
            }
            _ => {}
        })
        .map_err(|error| format!("Codex replay facts: {error}"))?;
    if responses.len() != 2 || results.len() != 1 {
        return Err(format!(
            "Codex recovered {} model responses and {} hold results, expected 2 and 1",
            responses.len(),
            results.len()
        ));
    }
    for response in responses {
        let response = response.map_err(|error| format!("Codex model response: {error}"))?;
        if response["status"] != "completed" || response["usage"]["total_tokens"] != 2 {
            return Err(format!(
                "Codex recovered {} with status {} and usage {} instead of completed and 2 tokens",
                response["id"], response["status"], response["usage"]
            ));
        }
    }
    let bodies = wire.bodies.get();
    let (body, _) = bodies.get(1).ok_or("missing Codex tool follow-up")?;
    let request: Value =
        serde_json::from_str(body).map_err(|error| format!("Codex tool follow-up: {error}"))?;
    let sent = request["input"]
        .as_array()
        .and_then(|items| {
            items.iter().find(|item| {
                item["type"] == "function_call_output" && item["call_id"] == "call_carry1"
            })
        })
        .and_then(|item| item["output"].as_str())
        .ok_or("Codex sent no text for the held call")?;
    if !sent.contains(LONG_RESULT) || sent.len() >= LONG_RESULT.len() * LONG_RESULT_REPEATS {
        return Err(format!(
            "Codex sent {} bytes, expected the truncated ledger",
            sent.len()
        ));
    }
    for result in results {
        let result = result.map_err(|error| format!("Codex hold result: {error}"))?;
        let text = result["output"]
            .as_str()
            .ok_or("Codex recovered no hold result text")?;
        if text != sent {
            return Err(format!(
                "Codex recovered a {} byte hold result instead of the {} byte truncated result sent to the model",
                text.len(),
                sent.len()
            ));
        }
    }
    Ok(())
}
