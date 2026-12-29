use nanocode_durability_core::{Fact, FactLog};
use serde_json::Value;

use super::{FIRST_REQUEST, LONG_RESULT, LONG_RESULT_REPEATS, SESSION, Wire};

pub(super) async fn check(
    facts: &nanocode_gates::GateFacts,
    wire: &Wire,
    stored: bool,
) -> Result<(), String> {
    use nanocode_backend_codex::client::{FunctionOutputBody, session::truncated_output};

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
    use nanocode_gates::Extract;
    let extract =
        nanocode_backend_codex::durability::CodexExtract::new(stored, vec![super::TOOL.to_owned()]);
    let mut held = Vec::new();
    for response in responses {
        let response = response.map_err(|error| format!("Codex model response: {error}"))?;
        let raw = serde_json::value::to_raw_value(&response).map_err(|error| error.to_string())?;
        let blocks = extract.blocks(&raw)?.blocks;
        held.extend(
            (0..blocks.len()).filter_map(|at| extract.intended(&blocks, at).map(|call| call.block)),
        );
        if response["status"] != "completed" || response["usage"]["total_tokens"] != 2 {
            return Err(format!(
                "Codex recovered {} with status {} and usage {} instead of completed and 2 tokens",
                response["id"], response["status"], response["usage"]
            ));
        }
    }
    if held != [0] {
        return Err(format!(
            "Codex hold targets provider blocks {held:?}, expected [0]"
        ));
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
    let original = FunctionOutputBody::Text(LONG_RESULT.repeat(LONG_RESULT_REPEATS).into());
    let model = super::codex_model(stored);
    let budget = model.tool_output_token_budget();
    let limit = if model.truncates_tool_output_by_bytes() {
        nanocode_backend_codex::client::session::with_serialization_allowance(budget)
    } else {
        nanocode_backend_codex::client::session::TOOL_OUTPUT_TOKEN_LIMIT
    };
    let Some(FunctionOutputBody::Text(expected)) = truncated_output(&original, limit) else {
        return Err("the held Codex tool result did not exceed the token budget".to_owned());
    };
    if sent != expected.as_ref() {
        return Err("the Codex tool result did not match the model's token budget".to_owned());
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
