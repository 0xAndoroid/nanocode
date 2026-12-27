use std::sync::Arc;

use nanocode_durability_core::{Sql, SqlStatement};
use nanocode_gatelog::{self as gatelog, Codec, Entry, GateStore, InputClass, Kind};

use super::{Collect, bytes};
use crate::rng::Rng;

const WINDOW_BYTES: usize = 64 * 1024;
const PREVIOUS_DELTA_MARK: u8 = 0x44;
const DICTIONARY: gatelog::Dictionary = gatelog::Dictionary::GATELOG_V1;

pub(super) async fn check(seed: u64) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "sqlite_large_delta_predecessor");
    let shared = bytes(&mut rng, 512);
    let mut large = vec![b'x'; WINDOW_BYTES];
    large.extend_from_slice(&shared);
    let small = [DICTIONARY.bytes(), shared.as_slice()].concat();
    check_sqlite(&[&large, &small]).await?;
    check_sqlite(&[&large, &large, &small]).await?;
    check_legacy(&large, &small)
}

fn encoded(key: u64, epoch: u64, seq: u64, body: &[u8]) -> Result<gatelog::Encoded, String> {
    let codec = Codec::Zstd {
        level: gatelog::Level::new(3).expect("zstd level"),
        dictionary: DICTIONARY,
    };
    gatelog::encode(
        key,
        gatelog::Header {
            kind: Kind::Effect,
            epoch,
            seq,
            turn: seq,
        },
        &[Entry::Input {
            class: InputClass::Prompt,
            id: [0; gatelog::ID_BYTES],
            content: gatelog::Content::Inline(body.to_vec()),
        }],
        Vec::new(),
        codec,
    )
    .map_err(|error| error.to_string())
}

async fn check_sqlite(bodies: &[&[u8]]) -> Result<(), String> {
    let sql = super::super::Lite::open()?;
    let gates = gatelog::SqlGates::sole(Arc::clone(&sql))
        .await
        .map_err(|error| error.to_string())?;
    let session = gatelog::Session::new("sqlite_large_delta_predecessor");
    let mut head = gates
        .claim(&session)
        .await
        .map_err(|error| error.to_string())?;
    let mut expected = Vec::new();
    for body in bodies {
        let seq = head.next();
        let gate = encoded(session.key(), head.epoch, seq, body)?;
        head = gates
            .append(&session, head, &gate)
            .await
            .map_err(|error| format!("append gate {seq}: {error:?}"))?;
        expected.push((seq, gate.bytes));
    }
    drop(gates);
    let marks = sql
        .transaction(
            "sqlite_legacy_delta_marks",
            &[SqlStatement {
                sql: "UPDATE mws_gate SET body = CAST(x'44' || substr(body, 2) AS BLOB)
                      WHERE substr(body, 1, 1) = x'45' RETURNING hex(substr(body, 1, 1))",
                params: Vec::new(),
            }],
        )
        .await
        .map_err(|error| error.to_string())?;
    let marks: Vec<_> = marks
        .iter()
        .flatten()
        .filter_map(|row| row.first()?.as_deref())
        .collect();
    let delta_mark = format!("{PREVIOUS_DELTA_MARK:02X}");
    if marks.len() + 1 != bodies.len() || marks.iter().any(|mark| *mark != delta_mark) {
        return Err(format!(
            "expected to relabel every window delta after the first record, got {marks:?}"
        ));
    }
    let reopened = gatelog::SqlGates::sole(sql)
        .await
        .map_err(|error| error.to_string())?;
    let mut read = Collect(Vec::new(), None);
    reopened
        .live(&session, &mut read)
        .await
        .map_err(|error| error.to_string())?;
    if read.0 != expected {
        return Err("large delta predecessor changed a reopened gate".to_owned());
    }
    Ok(())
}

fn check_legacy(large: &[u8], small: &[u8]) -> Result<(), String> {
    let key = gatelog::Session::new("sqlite_full_delta_predecessor").key();
    let first = encoded(key, 1, 1, large)?;
    let last = encoded(key, 1, 2, small)?;
    let Some((_, previous)) = first.plain_bytes.as_ref() else {
        return Err("large legacy predecessor did not use its dictionary".to_owned());
    };
    let row = gatelog::delta::encode(key, &last.bytes, None, Some((previous, previous)))
        .row
        .filter(|row| row.first() == Some(&PREVIOUS_DELTA_MARK))
        .ok_or_else(|| "legacy gate did not store as a previous-gate delta".to_owned())?;
    let mut read = gatelog::rebuild_gate_rows(key, &[(1, &first.bytes), (2, &row)]);
    let last_read = read.pop().transpose().map_err(|error| error.to_string())?;
    if last_read.as_ref() != Some(&last.bytes) {
        return Err("full legacy predecessor changed a reopened gate".to_owned());
    }
    Ok(())
}
