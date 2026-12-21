use nanocode_backend_codex::durability::CodexFold;
use nanocode_durability_core::{Fact, FactLog, FoldError, Folded, Replay, referenced};
use serde_json::{Value, value::RawValue};

use super::{FIRST_REQUEST, LONG_RESULT, LONG_RESULT_REPEATS, SESSION, Wire};

pub(super) const RESPONSE_PREFIX: &str = "resp_carry";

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

fn request_index(response: &RawValue) -> Option<usize> {
    let response: Value = serde_json::from_str(response.get()).ok()?;
    response
        .get("id")?
        .as_str()?
        .strip_prefix(RESPONSE_PREFIX)?
        .parse::<usize>()
        .ok()?
        .checked_sub(1)
}

pub(super) fn matched(replay: &Replay, wire: &Wire) -> u64 {
    let bodies = wire.bodies.get();
    let digests = referenced(replay.facts.iter().map(|(_, fact)| fact));
    let mut matched = std::collections::BTreeSet::new();
    for (at, (_, fact)) in replay.facts.iter().enumerate() {
        let Fact::ModelOut(out) = fact else {
            continue;
        };
        let Some(index) = crate::claudefacts::json(&out.response, &digests, &replay.blobs)
            .and_then(request_index)
        else {
            continue;
        };
        let Some((body, true)) = bodies.get(index) else {
            continue;
        };
        let prefix = replay.facts.iter().take(at).cloned();
        let rendered = Folded::<CodexFold>::open(None, prefix, |digest| {
            replay
                .blobs
                .get(digest)
                .map(AsRef::as_ref)
                .ok_or(FoldError::MissingBlob { digest: *digest })
        })
        .and_then(|(folded, _)| folded.request());
        if rendered.is_ok_and(|bytes| bytes == body.as_bytes()) {
            matched.insert(index);
        }
    }
    matched.len() as u64
}
