//! Claude histories written before the 5 MiB image limit still reopen.
//!
//! A prompt whose image passed an older admission check is refused live, but a
//! history that finished that turn, or reseeded it with a closed transcript,
//! still folds: the archived prompt stays in the log and never reaches a wire.
//! Anything less certain keeps failing with the live refusal.

use nanocode::gates::ClaudeFold;
use nanocode_durability_core::{
    Decision, Fact, FoldError, Folded, Input, InputKind, Marker, ModelOut, Outcome, StoredFact,
    TurnStatus, Value,
};
use serde_json::{Value as Json, json, value::to_raw_value};

use super::FormatsStats;

const LIMIT: &str = "Claude image exceeds 5 MiB";
const SMALL: &str = "iVBORw0KGgo=";

fn raw(value: &Json) -> Box<serde_json::value::RawValue> {
    to_raw_value(value).expect("JSON encodes")
}

fn input(turn: &str, kind: InputKind, value: &Json, first: Option<u64>) -> StoredFact {
    Fact::Input(Input {
        turn: turn.to_owned(),
        kind,
        value: Value::Inline(raw(value)),
        metadata: Value::Inline(raw(&json!({}))),
        hand: None,
        first,
        session_id: None,
        item_id: None,
    })
}

fn prompt(turn: &str, value: &Json) -> StoredFact {
    input(turn, InputKind::Prompt, value, Some(1))
}

fn harness(turn: &str, value: &Json) -> StoredFact {
    input(turn, InputKind::Harness, value, None)
}

fn backend(value: &Json) -> StoredFact {
    Fact::Decision(Decision::Backend(raw(value)))
}

fn template() -> StoredFact {
    backend(&json!({"template": {
        "request": {"model": "claude-sonnet-4-6", "max_tokens": 1024, "messages": []},
        "tool_result_tokens": 4000
    }}))
}

fn admitted() -> StoredFact {
    backend(&json!({"admitted": {"input": 0}}))
}

fn finished(turn: &str, last: u64, outcome: Outcome) -> StoredFact {
    Fact::Marker(Marker::Status {
        turn: turn.to_owned(),
        status: TurnStatus::Finished {
            last,
            outcome,
            result: raw(&json!({})),
            cost_usd: None,
        },
    })
}

fn done(turn: &str, last: u64) -> StoredFact {
    finished(turn, last, Outcome::Completed)
}

// A PNG of 5 MiB plus a few hundred bytes: nine header bytes ("iVBORw0KGgoA")
// then zero triples ("AAAA"), so the base64 needs no padding.
fn oversized(seed: u64) -> String {
    let triples = (5 * 1024 * 1024 + 120) / 3 + usize::try_from(seed % 64).expect("small");
    format!(
        "data:image/png;base64,iVBORw0KGgoA{}",
        "AAAA".repeat(triples)
    )
}

fn open(facts: Vec<StoredFact>) -> Result<Folded<ClaudeFold>, FoldError> {
    open_at((1..).zip(facts).collect())
}

fn open_at(facts: Vec<(u64, StoredFact)>) -> Result<Folded<ClaudeFold>, FoldError> {
    Folded::<ClaudeFold>::open(None, facts, |digest| {
        Err(FoldError::MissingBlob { digest: *digest })
    })
    .map(|(folded, _)| folded)
}

fn messages(folded: &Folded<ClaudeFold>) -> Result<Vec<Json>, String> {
    let request = folded
        .request()
        .map_err(|error| format!("archival_request_unencodable: {error}"))?;
    let parsed: Json = serde_json::from_slice(&request)
        .map_err(|error| format!("archival_request_unreadable: {error}"))?;
    parsed["messages"]
        .as_array()
        .cloned()
        .ok_or_else(|| "archival_request_without_messages".to_owned())
}

fn refused(case: &str, facts: Vec<StoredFact>) -> Result<(), String> {
    match open(facts) {
        Ok(_) => Err(format!(
            "claude_archival_accepted: {case} reopened an oversized image it cannot prove settled"
        )),
        Err(error) if error.to_string().contains(LIMIT) => Ok(()),
        Err(error) => Err(format!(
            "claude_archival_refusal_changed: {case} failed with '{error}', not the live image limit"
        )),
    }
}

pub(super) fn check(seed: u64, stats: &mut FormatsStats) -> Result<(), String> {
    let image = oversized(seed);
    let archived = prompt(
        "t",
        &json!({"instruction": [{"type": "image", "image_url": image}]}),
    );

    // A completed turn reopens without the archived prompt on the wire, and the
    // next prompt folds after it, both from the log and from a snapshot.
    let completed = open(vec![archived.clone(), template(), done("t", 3)]).map_err(|error| {
        format!("claude_archival_refused: a completed turn with an archived image failed to reopen: {error}")
    })?;
    if completed.applied() != 3 || !messages(&completed)?.is_empty() {
        return Err(
            "claude_archival_exposed: the archived prompt reached the reopened request".to_owned(),
        );
    }
    let next = prompt(
        "next",
        &json!({"instruction": format!("next message {seed}")}),
    );
    let continued = open(vec![
        archived.clone(),
        template(),
        done("t", 3),
        next.clone(),
        admitted(),
    ])
    .map_err(|error| {
        format!("claude_archival_refused: the turn after an archived image failed: {error}")
    })?;
    let after = messages(&continued)?;
    if after.len() != 1
        || !after[0]
            .to_string()
            .contains(&format!("next message {seed}"))
    {
        return Err(format!(
            "claude_archival_exposed: the turn after an archived image sent {} messages",
            after.len()
        ));
    }
    for snapshot in [completed.snapshot(), completed.packed()] {
        let snapshot = snapshot.map_err(|error| format!("archival_snapshot_failed: {error}"))?;
        let (restored, _) = Folded::<ClaudeFold>::open(
            Some(snapshot),
            [(4, next.clone()), (5, admitted())],
            |digest| Err(FoldError::MissingBlob { digest: *digest }),
        )
        .map_err(|error| {
            format!("claude_archival_refused: the snapshot after an archived image failed: {error}")
        })?;
        if messages(&restored)? != after {
            return Err(
                "claude_archival_snapshot_differs: a snapshot continues to a different request"
                    .to_owned(),
            );
        }
    }

    // The same turn reseeded with a closed transcript and carried forward.
    let mut request = json!({"instruction": [
        {"type": "image", "image_url": image},
        {"type": "image", "image_url": format!("data:image/png;base64,{SMALL}")}
    ]});
    let pair = prompt("t", &request);
    let block = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": SMALL}});
    let mut seed_splice = json!({"splice": {"from": 0, "to": 0, "messages": [
        {"role": "user", "content": [block, block]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "call", "name": "lookup", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call", "content": "ok"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "complete"}]}
    ]}});
    let carried = harness(
        "t",
        &json!({"carried": {"container": null, "previous_message_id": "previous"}}),
    );
    let seeded = open(vec![
        pair.clone(),
        harness("t", &seed_splice),
        carried,
        done("t", 4),
    ])
    .map_err(|error| format!("claude_seeded_refused: a reseeded turn with an archived image failed to reopen: {error}"))?;
    if seeded.applied() != 4 {
        return Err(format!(
            "claude_seeded_partial: the reseeded turn applied {} of 4 facts",
            seeded.applied()
        ));
    }

    // Everything that does not prove the turn settled keeps the live refusal.
    for body in [
        json!({"admit": {"input": 0, "before": [], "after": []}}),
        json!({"admitted": {"input": 0}}),
    ] {
        refused(
            "an admission as harness",
            vec![
                archived.clone(),
                template(),
                harness("t", &body),
                done("t", 4),
            ],
        )?;
        refused(
            "an admission as decision",
            vec![archived.clone(), template(), backend(&body), done("t", 4)],
        )?;
    }
    let mut edit = prompt("t", &json!({"instruction": "replacement"}));
    if let Fact::Input(input) = &mut edit {
        input.kind = InputKind::Edit {
            edit_id: "edit".into(),
        };
    }
    let model = Fact::ModelOut(ModelOut {
        turn: "t".to_owned(),
        response: Value::Inline(raw(&json!({}))),
        content: None,
        duration_ns: None,
        attempt: None,
        time_to_first_event_ns: None,
        time_to_first_output_ns: None,
        replayed: false,
    });
    for (case, tail) in [
        ("an unfinished turn", vec![]),
        ("another turn finishing", vec![done("other", 2)]),
        (
            "a cancelled turn",
            vec![finished("t", 2, Outcome::Cancelled)],
        ),
        ("an edit", vec![edit, done("t", 3)]),
        (
            "another prompt",
            vec![prompt("other", &json!({"instruction": ""})), done("t", 3)],
        ),
        ("a model call", vec![model, done("t", 3)]),
        (
            "an empty seed",
            vec![
                harness(
                    "t",
                    &json!({"splice": {"from": 0, "to": 0, "messages": []}}),
                ),
                done("t", 3),
            ],
        ),
    ] {
        refused(case, [vec![archived.clone()], tail].concat())?;
    }
    if open_at(vec![(1, archived.clone()), (3, done("t", 3))]).is_ok() {
        return Err(
            "claude_archival_accepted: a gap after the archived prompt was accepted".to_owned(),
        );
    }
    if open(vec![archived.clone(), done("t", 2), admitted()]).is_ok() {
        return Err(
            "claude_archival_accepted: an admission after the finish was accepted".to_owned(),
        );
    }
    if open(vec![
        prompt("other", &json!({"instruction": "queued"})),
        archived.clone(),
        done("t", 3),
    ])
    .is_ok()
    {
        return Err(
            "claude_archival_accepted: an archived prompt behind a queued one was accepted"
                .to_owned(),
        );
    }
    if open(vec![
        pair.clone(),
        harness("other", &seed_splice),
        done("t", 3),
    ])
    .is_ok()
    {
        return Err("claude_seeded_accepted: another turn's seed was accepted".to_owned());
    }
    if open(vec![
        pair.clone(),
        harness("t", &seed_splice),
        admitted(),
        done("t", 4),
    ])
    .is_ok()
    {
        return Err(
            "claude_seeded_accepted: a seed followed by an admission was accepted".to_owned(),
        );
    }
    seed_splice["splice"]["messages"][2]["content"][0]["tool_use_id"] = json!("wrong");
    if open(vec![pair, harness("t", &seed_splice), done("t", 3)]).is_ok() {
        return Err(
            "claude_seeded_accepted: a seed with an unmatched tool result was accepted".to_owned(),
        );
    }
    request["instruction"][0]["image_url"] =
        json!(format!("data:image/png;base64,{}", "!".repeat(7_000_000)));
    if open(vec![prompt("t", &request), done("t", 2)]).is_ok() {
        return Err(
            "claude_archival_accepted: a malformed oversized image was accepted".to_owned(),
        );
    }
    stats.archival_histories += 1;
    Ok(())
}
