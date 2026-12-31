use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use nanocode_durability_core::{
    Settle, Sql, SqlAccess, SqlOperation, SqlParam, SqlQuery, SqlSink, SqlStatement, StateSummary,
    StoreError,
};

use crate::delta::{Undelta, Undone, is_delta, keyframe_floor, keyframed};
use crate::dictionary::Level;
use crate::sql::{Rows, SqlGates, invalid, present, signed, unhex, unsigned};
use crate::store::{
    CELLS_PREFIX, ChunkKey, ChunkSink, GateError, Head, JOURNAL_CELLS_SESSION_PREFIX, LiveSink,
    OpenedLive, PruneOutcome, RECORD_END, RECORD_PREFIX, Resolution, STORED_CELLS_SESSION_PREFIX,
    Session, SnapshotRows, SnapshotSink, Tip, cells_key, check, fork_cut_key, record_id,
    record_key, resolve, snapshot_chunks_range, snapshot_key, snapshot_rows_range,
};
use crate::wire::{
    CHECK_BYTES, Encoded, GateChunks, Hash, Kind, open_template, pack_chunks, seal_template,
    unpack_chunks,
};

macro_rules! carried_root {
    () => {
        "coalesce((SELECT t.root FROM mws_gate t WHERE t.id >= m.slot * CAST(?2 AS INTEGER) AND t.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY t.id DESC LIMIT 1), m.root)"
    };
}

pub(crate) const CREATE_SPILL: &str = "CREATE TABLE IF NOT EXISTS mws_spill (gate INTEGER NOT NULL, piece INTEGER NOT NULL, body BLOB NOT NULL, PRIMARY KEY (gate, piece)) WITHOUT ROWID";

const PRUNE_CURSOR_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS mws_prune_cursor (session INTEGER NOT NULL, table_name TEXT NOT NULL, last_gate INTEGER NOT NULL, last_piece INTEGER NOT NULL, last_digest BLOB, generation INTEGER NOT NULL, PRIMARY KEY (session, table_name)) WITHOUT ROWID";

const SPILL_PRESENT: &str =
    "SELECT CAST(count(*) AS TEXT) FROM sqlite_master WHERE type = 'table' AND name = 'mws_spill'";

const PRUNE_BYTES: i64 = 256 * 1024;
const PRUNE_ROWS: i64 = 32;

macro_rules! prune_range {
    ($table:literal, $key:literal, $bytes:literal, $range:expr) => {
        concat!(
            "DELETE FROM ",
            $table,
            " WHERE (",
            $key,
            ") IN (",
            "SELECT ",
            $key,
            " FROM (SELECT ",
            $key,
            ", ",
            "row_number() OVER batch AS n, sum(",
            $bytes,
            ") OVER batch AS bytes ",
            "FROM ",
            $table,
            " WHERE ",
            $range,
            " WINDOW batch AS (ORDER BY ",
            $key,
            " ROWS UNBOUNDED PRECEDING) ",
            "ORDER BY ",
            $key,
            " LIMIT CAST(?2 AS INTEGER)) ",
            "WHERE n = 1 OR bytes <= CAST(?1 AS INTEGER))"
        )
    };
}

macro_rules! gate_range {
    ($column:literal, $table:literal) => {
        concat!(
            $column,
            " >= (SELECT slot * CAST(?5 AS INTEGER) FROM mws_root ",
            "WHERE session = CAST(?3 AS INTEGER) AND id = ?4 AND root = -1) AND ",
            $column,
            " < (SELECT (slot + 1) * CAST(?5 AS INTEGER) FROM mws_root ",
            "WHERE session = CAST(?3 AS INTEGER) AND id = ?4 AND root = -1) AND ",
            $column,
            " >= (SELECT last_gate FROM mws_prune_cursor WHERE session = CAST(?3 AS INTEGER) AND table_name = '",
            $table,
            "')"
        )
    };
}

const PRUNE_SPILL: &str = concat!(
    "DELETE FROM mws_spill WHERE (gate, piece) IN (SELECT gate, piece FROM (",
    "SELECT gate, piece, row_number() OVER batch AS n, sum(length(body)) OVER batch AS bytes ",
    "FROM mws_spill WHERE gate >= (SELECT slot * CAST(?5 AS INTEGER) FROM mws_root WHERE session = CAST(?3 AS INTEGER) AND id = ?4 AND root = -1) ",
    "AND gate < (SELECT (slot + 1) * CAST(?5 AS INTEGER) FROM mws_root WHERE session = CAST(?3 AS INTEGER) AND id = ?4 AND root = -1) ",
    "AND (gate, piece) >= (SELECT last_gate, last_piece FROM mws_prune_cursor WHERE session = CAST(?3 AS INTEGER) AND table_name = 'mws_spill') ",
    "WINDOW batch AS (ORDER BY gate, piece ROWS UNBOUNDED PRECEDING) ORDER BY gate, piece LIMIT CAST(?2 AS INTEGER)) ",
    "WHERE n = 1 OR bytes <= CAST(?1 AS INTEGER))"
);
const PRUNE_GATES: &str = prune_range!(
    "mws_gate",
    "id",
    "length(body) + coalesce(length(chunks), 0)",
    gate_range!("id", "mws_gate")
);
const PRUNE_TEMPLATES_BINARY: &str = prune_range!(
    "mws_template",
    "digest",
    "length(digest) + length(body)",
    "digest >= ?3 AND digest < ?4 AND digest >= (SELECT last_digest FROM mws_prune_cursor WHERE session = CAST(?5 AS INTEGER) AND table_name = 'mws_template')"
);
const PRUNE_TEMPLATES_TEXT: &str = prune_range!(
    "mws_template",
    "digest",
    "length(digest) + length(body)",
    "digest >= unhex(?3) AND digest < unhex(?4) AND digest >= (SELECT last_digest FROM mws_prune_cursor WHERE session = CAST(?5 AS INTEGER) AND table_name = 'mws_template')"
);

const ADVANCE_SPILL: &str = concat!(
    "UPDATE mws_prune_cursor AS c SET last_gate = coalesce((SELECT min(s.gate) FROM mws_spill s ",
    "WHERE s.gate >= (SELECT slot * CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root = -1) ",
    "AND s.gate < (SELECT (slot + 1) * CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root = -1) ",
    "AND (s.gate > c.last_gate OR (s.gate = c.last_gate AND s.piece >= c.last_piece))), ",
    "(SELECT (slot + 1) * CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root = -1)), ",
    "last_piece = coalesce((SELECT min(s.piece) FROM mws_spill s WHERE s.gate = coalesce((SELECT min(s2.gate) FROM mws_spill s2 ",
    "WHERE s2.gate >= (SELECT slot * CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root = -1) ",
    "AND s2.gate < (SELECT (slot + 1) * CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root = -1) ",
    "AND (s2.gate > c.last_gate OR (s2.gate = c.last_gate AND s2.piece >= c.last_piece))), -1)), 0) ",
    "WHERE c.session = CAST(?1 AS INTEGER) AND c.table_name = 'mws_spill'"
);
const ADVANCE_EMPTY_SPILL: &str = "UPDATE mws_prune_cursor SET last_gate = (SELECT (slot + 1) * CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root = -1), last_piece = 0 WHERE session = CAST(?1 AS INTEGER) AND table_name = 'mws_spill'";
const ADVANCE_GATES: &str = concat!(
    "UPDATE mws_prune_cursor AS c SET last_gate = coalesce((SELECT min(g.id) FROM mws_gate g ",
    "WHERE g.id >= (SELECT slot * CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root = -1) ",
    "AND g.id < (SELECT (slot + 1) * CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root = -1) ",
    "AND g.id >= c.last_gate), (SELECT (slot + 1) * CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root = -1)) ",
    "WHERE c.session = CAST(?1 AS INTEGER) AND c.table_name = 'mws_gate'"
);
const ADVANCE_TEMPLATES_BINARY: &str = "UPDATE mws_prune_cursor SET last_digest = coalesce((SELECT min(digest) FROM mws_template WHERE digest >= last_digest AND digest < ?2), ?2) WHERE session = CAST(?1 AS INTEGER) AND table_name = 'mws_template'";
const ADVANCE_TEMPLATES_TEXT: &str = "UPDATE mws_prune_cursor SET last_digest = coalesce((SELECT min(digest) FROM mws_template WHERE digest >= last_digest AND digest < unhex(?2)), unhex(?2)) WHERE session = CAST(?1 AS INTEGER) AND table_name = 'mws_template'";

const RESERVE_ROOT: &str = "INSERT INTO mws_root (session, slot, root, id) VALUES (CAST(?1 AS INTEGER), 0, -2, ?2) ON CONFLICT(session) DO UPDATE SET root = -1 WHERE id = excluded.id AND root >= 0";
const INIT_GATE_CURSOR: &str = "INSERT OR IGNORE INTO mws_prune_cursor (session, table_name, last_gate, last_piece, last_digest, generation) SELECT CAST(?1 AS INTEGER), 'mws_gate', slot * CAST(?3 AS INTEGER), 0, NULL, slot FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root = -1";
const INIT_SPILL_CURSOR: &str = "INSERT OR IGNORE INTO mws_prune_cursor (session, table_name, last_gate, last_piece, last_digest, generation) SELECT CAST(?1 AS INTEGER), 'mws_spill', slot * CAST(?3 AS INTEGER), 0, NULL, slot FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root = -1";
const INIT_TEMPLATE_CURSOR_BINARY: &str = "INSERT OR REPLACE INTO mws_prune_cursor (session, table_name, last_gate, last_piece, last_digest, generation) VALUES (CAST(?1 AS INTEGER), 'mws_template', 0, 0, ?2, 0)";
const INIT_TEMPLATE_CURSOR_TEXT: &str = "INSERT OR REPLACE INTO mws_prune_cursor (session, table_name, last_gate, last_piece, last_digest, generation) VALUES (CAST(?1 AS INTEGER), 'mws_template', 0, 0, unhex(?2), 0)";
const PRUNE_ROOT_BINARY: &str = "DELETE FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root < 0 AND NOT EXISTS (SELECT 1 FROM mws_prune_cursor c WHERE c.session = CAST(?1 AS INTEGER) AND c.table_name IN ('mws_gate', 'mws_spill') AND c.last_gate < (SELECT (slot + 1) * CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2)) AND NOT EXISTS (SELECT 1 FROM mws_gate g JOIN mws_root m ON g.id >= m.slot * CAST(?3 AS INTEGER) AND g.id < (m.slot + 1) * CAST(?3 AS INTEGER) WHERE m.session = CAST(?1 AS INTEGER) AND m.id = ?2) AND NOT EXISTS (SELECT 1 FROM mws_template t WHERE t.digest >= (SELECT last_digest FROM mws_prune_cursor WHERE session = CAST(?1 AS INTEGER) AND table_name = 'mws_template') AND t.digest < ?4) RETURNING CAST(root = -1 AS TEXT)";
const PRUNE_ROOT_TEXT: &str = "DELETE FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root < 0 AND NOT EXISTS (SELECT 1 FROM mws_prune_cursor c WHERE c.session = CAST(?1 AS INTEGER) AND c.table_name IN ('mws_gate', 'mws_spill') AND c.last_gate < (SELECT (slot + 1) * CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2)) AND NOT EXISTS (SELECT 1 FROM mws_gate g JOIN mws_root m ON g.id >= m.slot * CAST(?3 AS INTEGER) AND g.id < (m.slot + 1) * CAST(?3 AS INTEGER) WHERE m.session = CAST(?1 AS INTEGER) AND m.id = ?2) AND NOT EXISTS (SELECT 1 FROM mws_template t WHERE t.digest >= (SELECT last_digest FROM mws_prune_cursor WHERE session = CAST(?1 AS INTEGER) AND table_name = 'mws_template') AND t.digest < unhex(?4)) RETURNING CAST(root = -1 AS TEXT)";
const DROP_PRUNE_CURSORS: &str = "DELETE FROM mws_prune_cursor WHERE session = CAST(?1 AS INTEGER) AND NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?1 AS INTEGER))";
const PRUNE_ELIGIBLE_BINARY: &str = "SELECT CAST((EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2) OR EXISTS (SELECT 1 FROM mws_template WHERE digest IN (?3, ?4, ?5) OR (digest >= ?6 AND digest < ?7))) AS TEXT)";
const PRUNE_ELIGIBLE_TEXT: &str = "SELECT CAST((EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2) OR EXISTS (SELECT 1 FROM mws_template WHERE digest IN (unhex(?3), unhex(?4), unhex(?5)) OR (digest >= unhex(?6) AND digest < unhex(?7)))) AS TEXT)";

pub const SESSION_IDS: &str = "SELECT id FROM mws_root WHERE root >= 0 ORDER BY id";

const ROOT_PRESENT: &str = "SELECT CAST(count(*) AS TEXT) FROM sqlite_master WHERE type = 'table' AND name = 'mws_gate' AND instr(sql, ' root INTEGER') > 0";

pub const ADD_ROOT: &str = "ALTER TABLE mws_gate ADD COLUMN root INTEGER";

pub(crate) async fn carry_roots<H: Sql + ?Sized>(host: &H) -> Result<(), StoreError> {
    let present = || async {
        let probe = [SqlStatement {
            sql: ROOT_PRESENT,
            params: Vec::new(),
        }];
        let rows = host.run(SqlAccess::Read, "mws_root_column", &probe).await?;
        Ok::<bool, StoreError>(
            rows.first()
                .and_then(|rows| rows.first())
                .and_then(|row| row.first())
                .and_then(Option::as_deref)
                .is_some_and(|count| count != "0"),
        )
    };
    if present().await? {
        return Ok(());
    }
    let add = [SqlStatement {
        sql: ADD_ROOT,
        params: Vec::new(),
    }];
    if let Err(error) = host.run(SqlAccess::Schema, "mws_root_column", &add).await
        && !present().await?
    {
        return Err(error);
    }
    Ok(())
}

macro_rules! facing_records {
    () => {
        concat!(
            "CASE WHEN digest>=x'006e616e6f636f64652d73657373696f6e00' ",
            "AND digest<x'006e616e6f636f64652d73657373696f6e01' ",
            "THEN CASE WHEN instr(body,x'00')=0 AND json_valid(body||'') THEN ",
            "json_type(body||'','$.attributes')='object' ",
            "AND json_type(body||'','$.value')='text' ",
            "AND json_type(body||'','$.updated_at_ms')='integer' ",
            "AND body||''->'updated_at_ms'>='0' ",
            "AND(length(body||''->'updated_at_ms'),body||''->'updated_at_ms')<=(20,'18446744073709551615') ",
            "AND(body||''->>'$.attributes.origin' IN('root','fork','branch') ",
            "OR(body||''->'$.attributes.origin' IS NULL AND body||''->>'parent' IS NULL)) END END"
        )
    };
}

macro_rules! facing_order {
    () => {
        "length(body||''->'updated_at_ms') DESC,body||''->'updated_at_ms' DESC,digest"
    };
}

pub(crate) async fn sole_indexes<H: Sql + ?Sized>(host: &H) -> Result<(), StoreError> {
    let indexes = [
        "CREATE INDEX IF NOT EXISTS mws_root_slot ON mws_root(slot)",
        concat!(
            "CREATE INDEX IF NOT EXISTS mws_facing ON mws_template(",
            facing_order!(),
            ") WHERE ",
            facing_records!()
        ),
    ];
    let probe = [SqlStatement {
        sql: "SELECT name FROM sqlite_master WHERE type = 'index' AND name IN ('mws_root_slot', 'mws_facing')",
        params: Vec::new(),
    }];
    let rows = host
        .run(SqlAccess::Read, "mws_sole_indexes", &probe)
        .await?;
    if rows.first().is_some_and(|rows| rows.len() == indexes.len()) {
        return Ok(());
    }
    let create = indexes.map(|sql| SqlStatement {
        sql,
        params: Vec::new(),
    });
    host.run(SqlAccess::Schema, "mws_sole_indexes", &create)
        .await?;
    Ok(())
}

pub(crate) const LAZY_SCHEMA: &[&str] = &[
    "CREATE TABLE IF NOT EXISTS mws_root (session INTEGER PRIMARY KEY, slot INTEGER NOT NULL, root INTEGER NOT NULL, id TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS mws_gate (id INTEGER PRIMARY KEY, body BLOB NOT NULL, chunks BLOB)",
    "CREATE TABLE IF NOT EXISTS mws_template (digest BLOB PRIMARY KEY, body BLOB NOT NULL)",
];

pub const SCHEMA: &[&str] = &[
    "CREATE TABLE IF NOT EXISTS mws_root (session INTEGER PRIMARY KEY, slot INTEGER NOT NULL, root INTEGER NOT NULL, id TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS mws_gate (id INTEGER PRIMARY KEY, body BLOB NOT NULL, chunks BLOB)",
    "CREATE TABLE IF NOT EXISTS mws_spill (gate INTEGER NOT NULL, piece INTEGER NOT NULL, body BLOB NOT NULL, PRIMARY KEY (gate, piece)) WITHOUT ROWID",
    "CREATE TABLE IF NOT EXISTS mws_template (digest BLOB PRIMARY KEY, body BLOB NOT NULL) WITHOUT ROWID",
];

const ENROL: &str = "INSERT INTO mws_root (session, slot, root, id) VALUES (CAST(?1 AS INTEGER), (SELECT coalesce(max(slot), 0) + 1 FROM mws_root), 0, ?2) ON CONFLICT (session) DO NOTHING";

const ENROL_RETURNING: &str = "INSERT INTO mws_root (session, slot, root, id) VALUES (CAST(?1 AS INTEGER), (SELECT coalesce(max(slot), 0) + 1 FROM mws_root), 0, ?2) ON CONFLICT (session) DO NOTHING RETURNING CAST(slot AS TEXT)";

macro_rules! forget_range {
    ($table:literal, $column:literal) => {
        concat!(
            "DELETE FROM ", $table, " WHERE ", $column,
            " >= (SELECT slot * CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root >= 0)",
            " AND ", $column,
            " < (SELECT (slot + 1) * CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root >= 0)"
        )
    };
}

const FORGET_GATES: &str = forget_range!("mws_gate", "id");
const FORGET_SPILL: &str = forget_range!("mws_spill", "gate");
const FORGET_ROOT: &str =
    "DELETE FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND id = ?2 AND root >= 0";

macro_rules! forget_journals {
    ($args:literal) => {
        concat!(
            "WITH args(lo,hi,id,head) AS (VALUES ", $args, "), lanes AS (",
            "SELECT digest, substr(digest,length(lo)+1) AS lane FROM args JOIN mws_template ",
            "ON digest >= lo AND digest < hi WHERE EXISTS (SELECT 1 FROM mws_template WHERE digest = head)",
            "), offsets AS (SELECT digest, substr(lane,instr(lane,x'00')+1) AS tail FROM lanes ",
            "WHERE instr(lane,x'00') > 0) DELETE FROM mws_template WHERE digest IN (",
            "SELECT digest FROM offsets CROSS JOIN args WHERE instr(tail,x'00') > 0 ",
            "AND substr(tail,instr(tail,x'00')+1) = id) ",
            "AND NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?5 AS INTEGER) AND root < 0)"
        )
    };
}

const CHANGES: &str = "SELECT CAST(changes() AS TEXT)";

pub const RETIRED_GATE_BYTES: i64 = 4096;

const RETIRE_SPILLED: &str = concat!(
    "DELETE FROM mws_gate WHERE id IN (SELECT s.gate FROM mws_root m CROSS JOIN mws_spill s JOIN mws_gate g ON g.id = s.gate WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND s.gate >= m.slot * CAST(?2 AS INTEGER) + CAST(?3 AS INTEGER) AND s.gate < m.slot * CAST(?2 AS INTEGER) + ",
    carried_root!(),
    " GROUP BY s.gate HAVING max(length(g.body) + coalesce(length(g.chunks), 0)) + sum(length(s.body)) >= CAST(?4 AS INTEGER) * (count(*) + 1))"
);

const RETIRE_SPILL: &str = concat!(
    "DELETE FROM mws_spill WHERE gate >= (SELECT slot * CAST(?2 AS INTEGER) + CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND root >= 0) AND gate < (SELECT m.slot * CAST(?2 AS INTEGER) + ",
    carried_root!(),
    " FROM mws_root m WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0) AND NOT EXISTS (SELECT 1 FROM mws_gate g WHERE g.id = mws_spill.gate)"
);

const RETIRE_GATES: &str = concat!(
    "DELETE FROM mws_gate WHERE id >= (SELECT slot * CAST(?2 AS INTEGER) + CAST(?3 AS INTEGER) FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND root >= 0) AND id < (SELECT m.slot * CAST(?2 AS INTEGER) + ",
    carried_root!(),
    " FROM mws_root m WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0) AND length(body) + coalesce(length(chunks), 0) >= CAST(?4 AS INTEGER) AND NOT EXISTS (SELECT 1 FROM mws_spill s WHERE s.gate = mws_gate.id)"
);

const RETIRE_SPILLED_BELOW: &str = "DELETE FROM mws_gate WHERE id IN (SELECT s.gate FROM mws_spill s JOIN mws_gate g ON g.id = s.gate WHERE s.gate >= CAST(?1 AS INTEGER) AND s.gate < CAST(?2 AS INTEGER) GROUP BY s.gate HAVING max(length(g.body) + coalesce(length(g.chunks), 0)) + sum(length(s.body)) >= CAST(?3 AS INTEGER) * (count(*) + 1))";

const RETIRE_SPILL_BELOW: &str = "DELETE FROM mws_spill WHERE gate >= CAST(?1 AS INTEGER) AND gate < CAST(?2 AS INTEGER) AND NOT EXISTS (SELECT 1 FROM mws_gate g WHERE g.id = mws_spill.gate)";

const RETIRE_GATES_BELOW: &str = "DELETE FROM mws_gate WHERE id >= CAST(?1 AS INTEGER) AND id < CAST(?2 AS INTEGER) AND length(body) + coalesce(length(chunks), 0) >= CAST(?3 AS INTEGER) AND NOT EXISTS (SELECT 1 FROM mws_spill s WHERE s.gate = mws_gate.id)";

fn retired<'a>(key: i64, from: u64, root: Option<i64>) -> impl Iterator<Item = SqlQuery<'a>> {
    let kept = crate::sim::mutated(crate::sim::Mutation::CompactionRowsKept);
    let from = i64::try_from(from).unwrap_or(i64::MAX);
    let statements = match root {
        Some(id) => {
            let at = id - (id & (SPAN - 1)) + from;
            [
                (RETIRE_SPILLED_BELOW, vec![at, id, RETIRED_GATE_BYTES]),
                (RETIRE_SPILL_BELOW, vec![at, id]),
                (RETIRE_GATES_BELOW, vec![at, id, RETIRED_GATE_BYTES]),
            ]
        }
        None => [
            (RETIRE_SPILLED, vec![key, SPAN, from, RETIRED_GATE_BYTES]),
            (RETIRE_SPILL, vec![key, SPAN, from]),
            (RETIRE_GATES, vec![key, SPAN, from, RETIRED_GATE_BYTES]),
        ],
    };
    statements
        .into_iter()
        .filter(move |_| !kept)
        .map(|(sql, params)| SqlQuery {
            sql,
            params: params.into_iter().map(SqlParam::Int).collect(),
        })
}

enum Again {
    No,
    Chain,
    Root(u64),
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Statements {
    chunked: &'static str,
    gate: &'static str,
    gates_after: &'static str,
    head: &'static str,
    live: &'static str,
    live_if_no_snap: &'static str,
    live_if_no_snap_chunks: &'static str,
    live_after: &'static str,
    live_range: &'static str,
    live_tip: &'static str,
    put_template: &'static str,
    put_record: &'static str,
    insert_record: &'static str,
    replace_record: &'static str,
    put_snapshot: &'static str,
    forget_metadata: &'static str,
    forget_journals: &'static str,
    drop_record: &'static str,
    drop_records: &'static str,
    records: &'static str,
    session_value: &'static str,
    session_rows: &'static str,
    records_page: &'static str,
    sole_gate: &'static str,
    sole_spill: &'static str,
    spill: &'static str,
    spilled: &'static str,
    spilled_live: &'static str,
    pub(crate) template: &'static str,
    per_byte: u64,
}

pub(crate) const HEX: Statements = Statements {
    chunked: "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), hex(g.chunks) FROM mws_root m CROSS JOIN json_each(?3) j CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND g.id = m.slot * CAST(?2 AS INTEGER) + j.value AND g.chunks IS NOT NULL ORDER BY g.id",
    gate: "INSERT INTO mws_gate (id, body, chunks, root) SELECT m.slot * CAST(?2 AS INTEGER) + CAST(?3 AS INTEGER), unhex(?4), nullif(unhex(?5), x''), CAST(?6 AS INTEGER) FROM mws_root m WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND coalesce((SELECT g.id FROM mws_gate g WHERE g.id >= m.slot * CAST(?2 AS INTEGER) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id DESC LIMIT 1), m.slot * CAST(?2 AS INTEGER)) = m.slot * CAST(?2 AS INTEGER) + CAST(?3 AS INTEGER) - 1 RETURNING CAST(id AS TEXT)",
    gates_after: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), hex(g.body) FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", CAST(?3 AS INTEGER) + 1) AND g.id <= m.slot * CAST(?2 AS INTEGER) + CAST(?4 AS INTEGER) ORDER BY g.id"
    ),
    head: "SELECT CAST(coalesce(g.root, m.root) AS TEXT), CAST(coalesce(g.id - m.slot * CAST(?2 AS INTEGER), 0) AS TEXT), hex(substr(g.body, CAST(?3 AS INTEGER))), m.id, CAST(m.slot AS TEXT) FROM mws_root m LEFT JOIN mws_gate g ON g.id = (SELECT g2.id FROM mws_gate g2 WHERE g2.id >= m.slot * CAST(?2 AS INTEGER) AND g2.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g2.id DESC LIMIT 1) WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0",
    live: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), hex(g.body) FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", 1) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id"
    ),
    live_if_no_snap: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), hex(g.body) FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND NOT EXISTS (SELECT 1 FROM mws_template WHERE digest = unhex(?3)) AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", 1) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id"
    ),
    live_if_no_snap_chunks: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), hex(g.body), hex(g.chunks) FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND NOT EXISTS (SELECT 1 FROM mws_template WHERE digest = unhex(?3)) AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", 1) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id"
    ),
    live_after: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), hex(g.body) FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", CAST(?3 AS INTEGER) + 1) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id"
    ),
    live_range: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), hex(g.body) FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", CAST(?3 AS INTEGER) + 1) AND g.id <= m.slot * CAST(?2 AS INTEGER) + CAST(?4 AS INTEGER) ORDER BY g.id"
    ),
    live_tip: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), hex(g.body) FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", 1) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id DESC LIMIT 1"
    ),
    put_template: "INSERT INTO mws_template (digest, body) VALUES (unhex(?1), unhex(?2)) ON CONFLICT (digest) DO NOTHING",
    put_record: "INSERT INTO mws_template (digest, body) VALUES (unhex(?1), CASE WHEN EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?3 AS INTEGER) AND root < 0) THEN NULL ELSE unhex(?2) END) ON CONFLICT (digest) DO UPDATE SET body = excluded.body",
    insert_record: "INSERT INTO mws_template (digest, body) SELECT unhex(?1), unhex(?2) WHERE NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?3 AS INTEGER) AND root < 0) ON CONFLICT (digest) DO NOTHING RETURNING '1'",
    replace_record: "UPDATE mws_template SET body = unhex(?2) WHERE digest = unhex(?1) AND body = unhex(?3) RETURNING '1'",
    put_snapshot: "INSERT OR REPLACE INTO mws_template (digest, body) VALUES (unhex(?1), unhex(?2))",
    forget_metadata: "DELETE FROM mws_template WHERE (digest IN (unhex(?1), unhex(?2)) OR (digest >= unhex(?3) AND digest < unhex(?4)) OR (digest >= unhex(?5) AND digest < unhex(?6))) AND NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?7 AS INTEGER) AND root < 0)",
    forget_journals: forget_journals!("(unhex(?1), unhex(?2), unhex(?3), unhex(?4))"),
    drop_record: "DELETE FROM mws_template WHERE digest = unhex(?1)",
    drop_records: "DELETE FROM mws_template WHERE digest >= unhex(?1) AND digest < unhex(?2)",
    records: "SELECT hex(digest), hex(body) FROM mws_template WHERE digest >= unhex(?1) AND digest < unhex(?2) ORDER BY digest",
    session_value: "SELECT hex(body) FROM mws_template WHERE digest = unhex(?1) AND NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?2 AS INTEGER) AND root < 0)",
    session_rows: "SELECT hex(digest), hex(body) FROM mws_template WHERE digest >= unhex(?1) AND digest < unhex(?2) AND NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?3 AS INTEGER) AND root < 0) ORDER BY digest",
    records_page: "SELECT hex(digest), hex(body) FROM mws_template WHERE digest >= unhex(?1) AND digest < unhex(?2) AND NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?4 AS INTEGER) AND root < 0) ORDER BY digest LIMIT CAST(?3 AS INTEGER)",
    sole_gate: "INSERT INTO mws_gate (id, body, chunks, root) VALUES (CAST(?1 AS INTEGER), CASE WHEN NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?5 AS INTEGER) AND slot = CAST(?1 AS INTEGER) / 4294967296 AND root >= 0) OR EXISTS (SELECT 1 FROM mws_gate WHERE id > CAST(?1 AS INTEGER) AND id < (CAST(?1 AS INTEGER) / 4294967296 + 1) * 4294967296) THEN NULL ELSE unhex(?2) END, nullif(unhex(?3), x''), CAST(?4 AS INTEGER))",
    sole_spill: "INSERT INTO mws_spill (gate, piece, body) VALUES (CAST(?1 AS INTEGER), CAST(?2 AS INTEGER), unhex(?3))",
    spill: "INSERT INTO mws_spill (gate, piece, body) SELECT m.slot * CAST(?2 AS INTEGER) + CAST(?3 AS INTEGER), CAST(?4 AS INTEGER), unhex(?5) FROM mws_root m WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND coalesce((SELECT g.id FROM mws_gate g WHERE g.id >= m.slot * CAST(?2 AS INTEGER) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id DESC LIMIT 1), m.slot * CAST(?2 AS INTEGER)) = m.slot * CAST(?2 AS INTEGER) + CAST(?3 AS INTEGER) - 1",
    spilled: "SELECT CAST(s.gate - m.slot * CAST(?2 AS INTEGER) AS TEXT), hex(s.body) FROM mws_root m CROSS JOIN json_each(?3) j CROSS JOIN mws_spill s WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND s.gate = m.slot * CAST(?2 AS INTEGER) + j.value ORDER BY s.gate, s.piece",
    spilled_live: concat!(
        "SELECT CAST(s.gate - m.slot * CAST(?2 AS INTEGER) AS TEXT), hex(s.body) FROM mws_root m CROSS JOIN mws_spill s WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND NOT EXISTS (SELECT 1 FROM mws_template WHERE digest = unhex(?3)) AND s.gate >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", 1) AND s.gate < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY s.gate, s.piece"
    ),
    template: "SELECT hex(body) FROM mws_template WHERE digest = unhex(?1)",
    per_byte: HEX_DIGITS,
};

pub(crate) const RAW: Statements = Statements {
    chunked: "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), g.chunks FROM mws_root m CROSS JOIN json_each(?3) j CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND g.id = m.slot * CAST(?2 AS INTEGER) + j.value AND g.chunks IS NOT NULL ORDER BY g.id",
    gate: "INSERT INTO mws_gate (id, body, chunks, root) SELECT m.slot * CAST(?2 AS INTEGER) + CAST(?3 AS INTEGER), ?4, nullif(?5, x''), CAST(?6 AS INTEGER) FROM mws_root m WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND coalesce((SELECT g.id FROM mws_gate g WHERE g.id >= m.slot * CAST(?2 AS INTEGER) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id DESC LIMIT 1), m.slot * CAST(?2 AS INTEGER)) = m.slot * CAST(?2 AS INTEGER) + CAST(?3 AS INTEGER) - 1 RETURNING CAST(id AS TEXT)",
    gates_after: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), g.body FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", CAST(?3 AS INTEGER) + 1) AND g.id <= m.slot * CAST(?2 AS INTEGER) + CAST(?4 AS INTEGER) ORDER BY g.id"
    ),
    head: "SELECT CAST(coalesce(g.root, m.root) AS TEXT), CAST(coalesce(g.id - m.slot * CAST(?2 AS INTEGER), 0) AS TEXT), substr(g.body, CAST(?3 AS INTEGER)), m.id, CAST(m.slot AS TEXT) FROM mws_root m LEFT JOIN mws_gate g ON g.id = (SELECT g2.id FROM mws_gate g2 WHERE g2.id >= m.slot * CAST(?2 AS INTEGER) AND g2.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g2.id DESC LIMIT 1) WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0",
    live: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), g.body FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", 1) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id"
    ),
    live_if_no_snap: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), g.body FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND NOT EXISTS (SELECT 1 FROM mws_template WHERE digest = ?3) AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", 1) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id"
    ),
    live_if_no_snap_chunks: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), g.body, g.chunks FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND NOT EXISTS (SELECT 1 FROM mws_template WHERE digest = ?3) AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", 1) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id"
    ),
    live_after: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), g.body FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", CAST(?3 AS INTEGER) + 1) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id"
    ),
    live_range: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), g.body FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", CAST(?3 AS INTEGER) + 1) AND g.id <= m.slot * CAST(?2 AS INTEGER) + CAST(?4 AS INTEGER) ORDER BY g.id"
    ),
    live_tip: concat!(
        "SELECT CAST(g.id - m.slot * CAST(?2 AS INTEGER) AS TEXT), g.body FROM mws_root m CROSS JOIN mws_gate g WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND g.id >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", 1) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id DESC LIMIT 1"
    ),
    put_template: "INSERT INTO mws_template (digest, body) VALUES (?1, ?2) ON CONFLICT (digest) DO NOTHING",
    put_record: "INSERT INTO mws_template (digest, body) VALUES (?1, CASE WHEN EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?3 AS INTEGER) AND root < 0) THEN NULL ELSE ?2 END) ON CONFLICT (digest) DO UPDATE SET body = excluded.body",
    insert_record: "INSERT INTO mws_template (digest, body) SELECT ?1, ?2 WHERE NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?3 AS INTEGER) AND root < 0) ON CONFLICT (digest) DO NOTHING RETURNING '1'",
    replace_record: "UPDATE mws_template SET body = ?2 WHERE digest = ?1 AND body = ?3 RETURNING '1'",
    put_snapshot: "INSERT OR REPLACE INTO mws_template (digest, body) VALUES (?1, ?2)",
    forget_metadata: "DELETE FROM mws_template WHERE (digest IN (?1, ?2) OR (digest >= ?3 AND digest < ?4) OR (digest >= ?5 AND digest < ?6)) AND NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?7 AS INTEGER) AND root < 0)",
    forget_journals: forget_journals!("(?1, ?2, ?3, ?4)"),
    drop_record: "DELETE FROM mws_template WHERE digest = ?1",
    drop_records: "DELETE FROM mws_template WHERE digest >= ?1 AND digest < ?2",
    records: "SELECT digest, body FROM mws_template WHERE digest >= ?1 AND digest < ?2 ORDER BY digest",
    session_value: "SELECT body FROM mws_template WHERE digest = ?1 AND NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?2 AS INTEGER) AND root < 0)",
    session_rows: "SELECT digest, body FROM mws_template WHERE digest >= ?1 AND digest < ?2 AND NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?3 AS INTEGER) AND root < 0) ORDER BY digest",
    records_page: "SELECT digest, body FROM mws_template WHERE digest >= ?1 AND digest < ?2 AND NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?4 AS INTEGER) AND root < 0) ORDER BY digest LIMIT CAST(?3 AS INTEGER)",
    sole_gate: "INSERT INTO mws_gate (id, body, chunks, root) VALUES (CAST(?1 AS INTEGER), CASE WHEN NOT EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?5 AS INTEGER) AND slot = CAST(?1 AS INTEGER) / 4294967296 AND root >= 0) OR EXISTS (SELECT 1 FROM mws_gate WHERE id > CAST(?1 AS INTEGER) AND id < (CAST(?1 AS INTEGER) / 4294967296 + 1) * 4294967296) THEN NULL ELSE ?2 END, nullif(?3, x''), CAST(?4 AS INTEGER))",
    sole_spill: "INSERT INTO mws_spill (gate, piece, body) VALUES (CAST(?1 AS INTEGER), CAST(?2 AS INTEGER), ?3)",
    spill: "INSERT INTO mws_spill (gate, piece, body) SELECT m.slot * CAST(?2 AS INTEGER) + CAST(?3 AS INTEGER), CAST(?4 AS INTEGER), ?5 FROM mws_root m WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND coalesce((SELECT g.id FROM mws_gate g WHERE g.id >= m.slot * CAST(?2 AS INTEGER) AND g.id < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY g.id DESC LIMIT 1), m.slot * CAST(?2 AS INTEGER)) = m.slot * CAST(?2 AS INTEGER) + CAST(?3 AS INTEGER) - 1",
    spilled: "SELECT CAST(s.gate - m.slot * CAST(?2 AS INTEGER) AS TEXT), s.body FROM mws_root m CROSS JOIN json_each(?3) j CROSS JOIN mws_spill s WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND s.gate = m.slot * CAST(?2 AS INTEGER) + j.value ORDER BY s.gate, s.piece",
    spilled_live: concat!(
        "SELECT CAST(s.gate - m.slot * CAST(?2 AS INTEGER) AS TEXT), s.body FROM mws_root m CROSS JOIN mws_spill s WHERE m.session = CAST(?1 AS INTEGER) AND m.root >= 0 AND NOT EXISTS (SELECT 1 FROM mws_template WHERE digest = ?3) AND s.gate >= m.slot * CAST(?2 AS INTEGER) + max(",
        carried_root!(),
        ", 1) AND s.gate < (m.slot + 1) * CAST(?2 AS INTEGER) ORDER BY s.gate, s.piece"
    ),
    template: "SELECT body FROM mws_template WHERE digest = ?1",
    per_byte: 1,
};

const _: () = assert!(crate::delta::DELTA_MARK == 0x44 && crate::delta::DELTA_WINDOW_MARK == 0x45);

const SEQ_BITS: u32 = u32::BITS;

const SESSION_TIPS_SQLITE: &str = "SELECT m.id, CAST(coalesce((SELECT g.id - m.slot * CAST(?1 AS INTEGER) FROM mws_gate g WHERE g.id >= m.slot * CAST(?1 AS INTEGER) AND g.id < (m.slot + 1) * CAST(?1 AS INTEGER) ORDER BY g.id DESC LIMIT 1), 0) AS TEXT) FROM mws_root m WHERE m.root >= 0 ORDER BY m.id";

pub const SPAN: i64 = 1 << SEQ_BITS;

const SEQ_MAX: u64 = (1 << SEQ_BITS) - 1;

const EPOCH: u64 = 1;

const HEX_DIGITS: u64 = 2;

const TAIL: i64 = -(CHECK_BYTES as i64);

fn parse_i64(bytes: &[u8]) -> Option<i64> {
    let (negative, digits) = match bytes.split_first() {
        Some((b'-', rest)) => (true, rest),
        Some(_) => (false, bytes),
        None => return None,
    };
    if digits.is_empty() {
        return None;
    }
    let mut value = 0_i64;
    if negative {
        for &byte in digits {
            if !byte.is_ascii_digit() {
                return None;
            }
            let digit = i64::from(byte - b'0');
            value = value.checked_mul(10)?.checked_sub(digit)?;
        }
    } else {
        for &byte in digits {
            if !byte.is_ascii_digit() {
                return None;
            }
            let digit = i64::from(byte - b'0');
            value = value.checked_mul(10)?.checked_add(digit)?;
        }
    }
    Some(value)
}

fn decode_packed_chunks(
    packed: BTreeMap<u64, Vec<u8>>,
    tolerant: bool,
) -> Result<BTreeMap<u64, Vec<(Hash, Vec<u8>)>>, StoreError> {
    #[cfg(not(target_family = "wasm"))]
    if packed.len() >= 16 {
        let workers = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(8)
            .min(packed.len());
        if workers > 1 {
            let mut buckets: Vec<Vec<(u64, Vec<u8>)>> = (0..workers)
                .map(|_| Vec::with_capacity(packed.len().div_ceil(workers)))
                .collect();
            for (index, item) in packed.into_iter().enumerate() {
                buckets[index % workers].push(item);
            }
            let mut parts: Vec<Result<Vec<(u64, Vec<(Hash, Vec<u8>)>)>, StoreError>> =
                Vec::with_capacity(workers);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for bucket in buckets {
                    if bucket.is_empty() {
                        continue;
                    }
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::with_capacity(bucket.len());
                        for (seq, bytes) in bucket {
                            match unpack_chunks(&bytes).and_then(GateChunks::open) {
                                Ok(opened) => local.push((seq, opened.into_owned_chunks())),
                                Err(_) if tolerant => {}
                                Err(error) => return Err(invalid(error.to_string())),
                            }
                        }
                        Ok(local)
                    }));
                }
                for handle in handles {
                    parts.push(handle.join().expect("sqlite chunk unpack worker panicked"));
                }
            });
            let mut gates = BTreeMap::new();
            for part in parts {
                for (seq, chunks) in part? {
                    gates.insert(seq, chunks);
                }
            }
            return Ok(gates);
        }
    }
    let mut gates = BTreeMap::new();
    for (seq, bytes) in packed {
        match unpack_chunks(&bytes).and_then(GateChunks::open) {
            Ok(opened) => {
                gates.insert(seq, opened.into_owned_chunks());
            }
            Err(_) if tolerant => {}
            Err(error) => return Err(invalid(error.to_string())),
        }
    }
    Ok(gates)
}

pub(crate) fn int(columns: &[Option<&[u8]>], at: usize) -> Result<i64, StoreError> {
    parse_i64(present(columns, at)?)
        .ok_or_else(|| invalid(format!("a mws row's column {at} is not an integer")))
}

pub(crate) fn blob<'c>(
    rows: Rows,
    columns: &[Option<&'c [u8]>],
    at: usize,
) -> Result<Cow<'c, [u8]>, StoreError> {
    let bytes = present(columns, at)?;
    match rows {
        Rows::Text => unhex(bytes).map(Cow::Owned),
        Rows::Binary => Ok(Cow::Borrowed(bytes)),
    }
}

struct ForgetMetadata {
    record: Vec<u8>,
    cells: Vec<u8>,
    snap: Vec<u8>,
    snap_end: Vec<u8>,
    stored: Vec<u8>,
    stored_end: Vec<u8>,
    journal: Vec<u8>,
    journal_end: Vec<u8>,
}

impl ForgetMetadata {
    fn new(session: &Session) -> Self {
        let (snap, snap_end) = snapshot_rows_range(session);
        let stored = [
            CELLS_PREFIX,
            STORED_CELLS_SESSION_PREFIX.as_bytes(),
            session.id().as_bytes(),
        ]
        .concat();
        let stored_end = [stored.as_slice(), &[1]].concat();
        let prefix = JOURNAL_CELLS_SESSION_PREFIX.as_bytes();
        let journal = [CELLS_PREFIX, prefix].concat();
        let journal_end = [CELLS_PREFIX, &prefix[..prefix.len() - 1], &[1]].concat();
        Self {
            record: record_key(session),
            cells: cells_key(session),
            snap,
            snap_end,
            stored,
            stored_end,
            journal,
            journal_end,
        }
    }

    fn delete(&self, rows: Rows, session: &Session) -> SqlQuery<'_> {
        SqlQuery {
            sql: statements(rows).forget_metadata,
            params: [
                &self.record,
                &self.cells,
                &self.snap,
                &self.snap_end,
                &self.stored,
                &self.stored_end,
            ]
            .into_iter()
            .map(|key| SqlParam::Bytes(key))
            .chain([SqlParam::Int(signed(session.key()))])
            .collect(),
        }
    }

    fn journals<'a>(&'a self, rows: Rows, session: &'a Session) -> SqlQuery<'a> {
        SqlQuery {
            sql: statements(rows).forget_journals,
            params: vec![
                SqlParam::Bytes(&self.journal),
                SqlParam::Bytes(&self.journal_end),
                SqlParam::Bytes(session.id().as_bytes()),
                SqlParam::Bytes(&self.cells),
                SqlParam::Int(signed(session.key())),
            ],
        }
    }
}

pub(crate) struct SnapshotSql {
    pub(crate) put: &'static str,
    pub(crate) drop_one: &'static str,
    pub(crate) drop_range: &'static str,
}

pub(crate) struct SnapshotKeys {
    key: Vec<u8>,
    start: Vec<u8>,
    end: Vec<u8>,
    dropped: Vec<Vec<u8>>,
    rows: Vec<Vec<u8>>,
}

impl SnapshotKeys {
    pub(crate) fn new(session: &Session, write: &SnapshotRows<'_>) -> Self {
        let key = snapshot_key(session);
        let (start, end) = snapshot_chunks_range(session);
        let dropped = write
            .dropped
            .iter()
            .map(|suffix| [key.as_slice(), suffix].concat())
            .collect();
        let rows = write
            .rows
            .iter()
            .map(|(suffix, _)| [key.as_slice(), suffix].concat())
            .collect();
        Self {
            key,
            start,
            end,
            dropped,
            rows,
        }
    }

    pub(crate) fn key(&self) -> &[u8] {
        &self.key
    }

    pub(crate) fn queries<'q>(
        &'q self,
        write: SnapshotRows<'q>,
        bodies: &'q [std::borrow::Cow<'q, [u8]>],
        sql: &SnapshotSql,
    ) -> Vec<SqlQuery<'q>> {
        let mut queries = Vec::with_capacity(2 + self.dropped.len() + bodies.len());
        if write.cleared {
            queries.push(SqlQuery {
                sql: sql.drop_range,
                params: vec![SqlParam::Bytes(&self.start), SqlParam::Bytes(&self.end)],
            });
        }
        queries.extend(self.dropped.iter().map(|key| SqlQuery {
            sql: sql.drop_one,
            params: vec![SqlParam::Bytes(key)],
        }));
        queries.push(SqlQuery {
            sql: sql.put,
            params: vec![SqlParam::Bytes(&self.key), SqlParam::Bytes(write.head)],
        });
        queries.extend(self.rows.iter().zip(bodies).map(|(key, body)| SqlQuery {
            sql: sql.put,
            params: vec![SqlParam::Bytes(key), SqlParam::Bytes(body.as_ref())],
        }));
        queries
    }
}

const SNAPSHOT_PAGE_ROWS: i64 = 16;
const SNAPSHOT_ROW_PAGE_ROWS: i64 = 4;
const SNAPSHOT_WRITE_BATCH_BYTES: usize = 4 * 1024 * 1024;

pub(crate) fn snapshot_row(
    rows: Rows,
    prefix: usize,
    columns: &[Option<&[u8]>],
    sink: &mut dyn SnapshotSink,
) -> Result<(), StoreError> {
    let digest = blob(rows, columns, 0)?;
    let suffix = digest
        .get(prefix..)
        .ok_or_else(|| invalid("a snapshot row's key is shorter than its session's"))?;
    sink.row(suffix, &blob(rows, columns, 1)?)
}

const fn statements(rows: Rows) -> &'static Statements {
    match rows {
        Rows::Text => &HEX,
        Rows::Binary => &RAW,
    }
}

fn carried(kind: Kind, at: i64, root: u64) -> i64 {
    if kind == Kind::Compaction {
        at
    } else {
        i64::try_from(root).unwrap_or(i64::MAX)
    }
}

const fn digits(value: i64) -> u64 {
    let mut n = value.unsigned_abs();
    let mut count = if value < 0 { 2 } else { 1 };
    while n >= 10 {
        n /= 10;
        count += 1;
    }
    count
}

struct Row {
    root: u64,
    last: u64,
    check: Option<u64>,
    id: String,
    slot: i64,
}

impl Row {
    fn read(rows: Rows, columns: &[Option<&[u8]>]) -> Result<Self, StoreError> {
        let check = match columns.get(2).copied().flatten() {
            Some(_) => check(&blob(rows, columns, 2)?),
            None => None,
        };
        Ok(Self {
            root: unsigned(int(columns, 0)?),
            last: unsigned(int(columns, 1)?),
            check,
            id: std::str::from_utf8(present(columns, 3)?)
                .map_err(|_| invalid("a session id is not UTF-8"))?
                .to_owned(),
            slot: int(columns, 4)?,
        })
    }

    const fn head(&self) -> Head {
        Head {
            epoch: EPOCH,
            last: self.last,
            root: self.root,
            deferred_base: 0,
        }
    }
}

fn hex_digest(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

fn gate_idempotency_key(
    operation: &str,
    session_id: &str,
    seq: u64,
    canonical: &[u8],
    stored: &[u8],
) -> String {
    let canonical_hex = hex_digest(&crate::hash(canonical));
    if stored == canonical {
        format!("{operation}:{session_id}:{seq}:{canonical_hex}")
    } else {
        format!(
            "{operation}:{session_id}:{seq}:{canonical_hex}:{}",
            hex_digest(&crate::hash(stored))
        )
    }
}

impl<H: Sql + ?Sized> SqlGates<H> {
    async fn batch_identified(
        &self,
        access: SqlAccess,
        settle: Settle,
        identity: SqlOperation<'_>,
        statements: &[SqlQuery<'_>],
        sink: &mut dyn SqlSink,
    ) -> Result<(), StoreError> {
        self.host
            .stream_identified(access, settle, identity, statements, sink)
            .await
    }

    async fn batch_settled(
        &self,
        access: SqlAccess,
        settle: Settle,
        operation: &'static str,
        statements: &[SqlQuery<'_>],
        sink: &mut dyn SqlSink,
    ) -> Result<(), StoreError> {
        self.host
            .stream(access, settle, operation, statements, sink)
            .await
    }

    async fn batch(
        &self,
        access: SqlAccess,
        operation: &'static str,
        statements: &[SqlQuery<'_>],
        sink: &mut dyn SqlSink,
    ) -> Result<(), StoreError> {
        self.batch_settled(access, Settle::Durable, operation, statements, sink)
            .await
    }

    async fn row_identified(
        &self,
        access: SqlAccess,
        settle: Settle,
        identity: SqlOperation<'_>,
        statements: &[SqlQuery<'_>],
    ) -> Result<Option<Row>, StoreError> {
        let head = statements.len() - 1;
        let mut read = None;
        let mut sink = |statement: usize, columns: &[Option<&[u8]>]| {
            if statement != head {
                return Ok(());
            }
            if read.is_some() {
                return Err(invalid(format!(
                    "{} answered more than one head",
                    identity.operation
                )));
            }
            read = Some(Row::read(self.sqlite_rows(), columns)?);
            Ok(())
        };
        self.batch_identified(access, settle, identity, statements, &mut sink)
            .await?;
        Ok(read)
    }

    async fn row(
        &self,
        access: SqlAccess,
        settle: Settle,
        operation: &'static str,
        statements: &[SqlQuery<'_>],
    ) -> Result<Option<Row>, StoreError> {
        self.row_identified(
            access,
            settle,
            SqlOperation {
                operation,
                session: None,
                idempotency_key: None,
            },
            statements,
        )
        .await
    }

    fn head_query(&self, session: &Session) -> SqlQuery<'static> {
        SqlQuery {
            sql: statements(self.sqlite_rows()).head,
            params: vec![
                SqlParam::Int(signed(session.key())),
                SqlParam::Int(SPAN),
                SqlParam::Int(TAIL),
            ],
        }
    }

    fn owned(session: &Session, row: Row) -> Result<Row, StoreError> {
        if row.id == session.id() {
            return Ok(row);
        }
        Err(StoreError::NotCommitted(format!(
            "session {} shares its key with another session",
            session.id()
        )))
    }

    async fn spill_forget_present(&self) -> Result<bool, StoreError> {
        if self.spill.load(Ordering::Acquire) {
            return Ok(true);
        }
        let mut present = false;
        let mut sink = |_: usize, row: &[Option<&[u8]>]| {
            present = int(row, 0)? != 0;
            Ok(())
        };
        let query = SqlQuery {
            sql: SPILL_PRESENT,
            params: Vec::new(),
        };
        self.batch(SqlAccess::Read, "mws_spill_present", &[query], &mut sink)
            .await?;
        if present {
            self.spill.store(true, Ordering::Release);
        }
        Ok(present)
    }

    pub(crate) async fn forget_sqlite(&self, session: &Session) -> Result<bool, StoreError> {
        let key = session.key();
        let owner = || vec![SqlParam::Int(signed(key)), SqlParam::Text(session.id())];
        let range = |sql| {
            let mut params = owner();
            params.push(SqlParam::Int(SPAN));
            SqlQuery { sql, params }
        };
        let changed = || SqlQuery {
            sql: CHANGES,
            params: Vec::new(),
        };
        let metadata = ForgetMetadata::new(session);
        self.retire_store_rows(
            &metadata.snap,
            &SnapshotRows {
                head: &[],
                rows: &[],
                dropped: &[],
                cleared: true,
            },
        );
        let mut queries = Vec::new();
        if self.spill_forget_present().await? {
            queries.push(range(FORGET_SPILL));
        }
        if !crate::sim::mutated(crate::sim::Mutation::SqliteForgottenGatesKept) {
            queries.push(range(FORGET_GATES));
        }
        queries.extend([
            SqlQuery {
                sql: FORGET_ROOT,
                params: owner(),
            },
            changed(),
            metadata.journals(self.sqlite_rows(), session),
            metadata.delete(self.sqlite_rows(), session),
            changed(),
            SqlQuery {
                sql: "SELECT CAST(EXISTS (SELECT 1 FROM mws_root WHERE session = CAST(?1 AS INTEGER) AND root < 0) AS TEXT)",
                params: vec![SqlParam::Int(signed(key))],
            },
        ]);
        let mut counts = Vec::new();
        let mut sink = |_: usize, row: &[Option<&[u8]>]| {
            counts.push(int(row, 0)?);
            Ok(())
        };
        self.batch(SqlAccess::Write, "mws_forget", &queries, &mut sink)
            .await?;
        let [roots, metadata, retiring] = counts.as_slice() else {
            return Err(invalid(
                "mws_forget did not answer with row counts and retirement state",
            ));
        };
        if *retiring != 0 {
            return Err(StoreError::NotCommitted(format!(
                "session {} is retiring",
                session.id()
            )));
        }
        if *roots != 0 {
            self.slots.remove_if(&key, |_| true);
            self.last_stored.remove_if(&key, |_| true);
            self.deltas.remove_if(&key, |_| true);
        }
        Ok(*roots != 0 || *metadata != 0)
    }

    pub(crate) async fn claim_sqlite(&self, session: &Session) -> Result<Head, StoreError> {
        let statements = [
            SqlQuery {
                sql: ENROL,
                params: vec![
                    SqlParam::Int(signed(session.key())),
                    SqlParam::Text(session.id()),
                ],
            },
            self.head_query(session),
        ];
        let settle = if self.sole_writer() {
            Settle::Ordered
        } else {
            Settle::Durable
        };
        let idempotency = format!("mws_claim:{}", session.id());
        let row = self
            .row_identified(
                SqlAccess::Write,
                settle,
                SqlOperation {
                    operation: "mws_claim",
                    session: Some(session.id()),
                    idempotency_key: Some(&idempotency),
                },
                &statements,
            )
            .await?
            .ok_or_else(|| {
                StoreError::NotCommitted(format!("session {} is retiring", session.id()))
            })?;
        let row = Self::owned(session, row)?;
        if self.sole_writer() {
            self.slots.insert(session.key(), row.slot);
        }
        Ok(row.head())
    }

    pub(crate) async fn tip_sqlite(&self, session: &Session) -> Result<Option<Tip>, StoreError> {
        let Some(row) = self
            .row(
                SqlAccess::Read,
                Settle::Durable,
                "mws_tip",
                &[self.head_query(session)],
            )
            .await?
        else {
            return Ok(None);
        };
        let row = Self::owned(session, row)?;
        let check = if row.last > 0 { row.check } else { None };
        Ok(Some(Tip {
            head: row.head(),
            check,
        }))
    }

    async fn fenced_sqlite(&self, session: &Session) -> GateError {
        match self.tip_sqlite(session).await {
            Ok(Some(tip)) => GateError::Fenced { head: tip.head },
            Ok(None) => GateError::Backend(StoreError::NotCommitted(
                "the session was never claimed".to_owned(),
            )),
            Err(error) => GateError::Backend(error),
        }
    }

    pub(crate) async fn append_sqlite(
        &self,
        session: &Session,
        head: Head,
        gate: &Encoded,
        templates: &[(&Hash, Vec<u8>)],
    ) -> Result<Head, GateError> {
        let seq = gate.header.seq;
        if gate.header.epoch != head.epoch || seq != head.next() {
            return Err(self.fenced_sqlite(session).await);
        }
        let at = i64::try_from(seq)
            .ok()
            .filter(|&at| at < SPAN)
            .ok_or_else(|| {
                GateError::Backend(invalid(format!(
                    "gate {seq} is past the {SEQ_BITS}-bit sequence of the SQLite layout"
                )))
            })?;
        let key = signed(session.key());
        let carried = carried(gate.header.kind, at, head.root);
        let sole = if self.sole_writer() {
            let slot = self.slots.get(&session.key()).ok_or_else(|| {
                GateError::Backend(StoreError::NotCommitted(
                    "a sole writer appends only to a session it claimed".to_owned(),
                ))
            })?;
            Some(slot * SPAN + at)
        } else {
            None
        };
        let packed = pack_chunks(&gate.chunks);
        let fixed = digits(key) + digits(SPAN) + digits(at) + digits(carried);
        let limit = self.host.row_bytes_max();
        let rows = self.sqlite_rows();
        let sql = statements(rows);
        let bound = |bytes: usize| fixed + sql.per_byte * bytes as u64;
        let whole = bound(gate.bytes.len() + packed.len());
        let spilled = limit.is_some_and(|limit| whole > limit);
        if let Some(limit) = limit
            && bound(gate.bytes.len()) > limit
        {
            return Err(GateError::Backend(invalid(format!(
                "gate {seq} of {} bytes exceeds the host's {limit}-byte row limit",
                gate.bytes.len()
            ))));
        }
        let pieces: Vec<&[u8]> = match limit {
            Some(limit) if spilled => {
                let room = limit
                    .checked_sub(fixed + digits(i64::try_from(packed.len()).unwrap_or(i64::MAX)))
                    .map(|room| room / sql.per_byte)
                    .and_then(|room| usize::try_from(room).ok())
                    .filter(|&room| room > 0)
                    .ok_or_else(|| {
                        GateError::Backend(invalid(format!(
                            "the host's {limit}-byte row limit leaves no room for a chunk piece"
                        )))
                    })?;
                packed.chunks(room).collect()
            }
            _ => Vec::new(),
        };
        let inline: &[u8] = if spilled { &[] } else { &packed };
        let delta = (sole.is_some() && crate::formats::gate_deltas_written()).then(|| {
            let whole = (keyframed(seq)
                && !crate::sim::mutated(crate::sim::Mutation::DeltaKeyframeSkipped))
                || (gate.header.kind == Kind::Compaction
                    && !crate::sim::mutated(crate::sim::Mutation::DeltaCompactionChained));
            crate::delta::encode_next(
                &self.deltas,
                session.key(),
                seq,
                whole,
                &gate.bytes,
                gate.plain_bytes
                    .as_ref()
                    .map(|(lvl, buf)| (*lvl, buf.as_slice())),
            )
        });
        let stored: &[u8] = delta
            .as_ref()
            .and_then(|delta| delta.row.as_deref())
            .unwrap_or(&gate.bytes);
        let stored_len = stored.len() as u64;
        let gate_query = match sole {
            Some(id) => SqlQuery {
                sql: sql.sole_gate,
                params: vec![
                    SqlParam::Int(id),
                    SqlParam::Bytes(stored),
                    SqlParam::Bytes(inline),
                    SqlParam::Int(carried),
                    SqlParam::Int(key),
                ],
            },
            None => SqlQuery {
                sql: sql.gate,
                params: vec![
                    SqlParam::Int(key),
                    SqlParam::Int(SPAN),
                    SqlParam::Int(at),
                    SqlParam::Bytes(&gate.bytes),
                    SqlParam::Bytes(inline),
                    SqlParam::Int(carried),
                ],
            },
        };
        let mut landed = 0_u64;
        let outcome =
            if templates.is_empty() && pieces.is_empty() && gate.header.kind != Kind::Compaction {
                let statements = [gate_query];
                let mut sink = |statement: usize, _: &[Option<&[u8]>]| {
                    if statement == 0 {
                        landed += 1;
                    }
                    Ok(())
                };
                let written_body = if sole.is_some() { stored } else { &gate.bytes };
                let idempotency =
                    gate_idempotency_key("mws_gate", session.id(), seq, &gate.bytes, written_body);
                self.batch_identified(
                    SqlAccess::Write,
                    Settle::Durable,
                    SqlOperation {
                        operation: "mws_gate",
                        session: Some(session.id()),
                        idempotency_key: Some(&idempotency),
                    },
                    &statements,
                    &mut sink,
                )
                .await
            } else {
                let mut statements = Vec::with_capacity(templates.len() + pieces.len() + 2);
                for (digest, body) in templates {
                    statements.push(SqlQuery {
                        sql: sql.put_template,
                        params: vec![SqlParam::Bytes(digest.as_slice()), SqlParam::Bytes(body)],
                    });
                }
                let creates = (!pieces.is_empty() || gate.header.kind == Kind::Compaction)
                    && !self.spill.load(std::sync::atomic::Ordering::Acquire)
                    && !crate::sim::mutated(crate::sim::Mutation::SpillUnprobed);
                if creates {
                    statements.push(SqlQuery {
                        sql: CREATE_SPILL,
                        params: Vec::new(),
                    });
                }
                for (index, piece) in pieces.iter().enumerate() {
                    let number = i64::try_from(index).unwrap_or(i64::MAX);
                    statements.push(match sole {
                        Some(id) => SqlQuery {
                            sql: sql.sole_spill,
                            params: vec![
                                SqlParam::Int(id),
                                SqlParam::Int(number),
                                SqlParam::Bytes(piece),
                            ],
                        },
                        None => SqlQuery {
                            sql: sql.spill,
                            params: vec![
                                SqlParam::Int(key),
                                SqlParam::Int(SPAN),
                                SqlParam::Int(at),
                                SqlParam::Int(number),
                                SqlParam::Bytes(piece),
                            ],
                        },
                    });
                }
                statements.push(gate_query);
                let last = statements.len() - 1;
                if gate.header.kind == Kind::Compaction {
                    statements.extend(retired(key, head.root, sole));
                }
                let mut sink = |statement: usize, _: &[Option<&[u8]>]| {
                    if statement == last {
                        landed += 1;
                    }
                    Ok(())
                };
                let written_body = if sole.is_some() { stored } else { &gate.bytes };
                let idempotency =
                    gate_idempotency_key("mws_gate", session.id(), seq, &gate.bytes, written_body);
                let written = self
                    .batch_identified(
                        SqlAccess::Write,
                        Settle::Durable,
                        SqlOperation {
                            operation: "mws_gate",
                            session: Some(session.id()),
                            idempotency_key: Some(&idempotency),
                        },
                        &statements,
                        &mut sink,
                    )
                    .await;
                if written.is_ok() && (creates || !pieces.is_empty()) {
                    self.spill.store(true, std::sync::atomic::Ordering::Release);
                }
                written
            };
        match (&outcome, delta) {
            (
                Ok(()),
                Some(crate::delta::Delta {
                    row,
                    plain: Some(plain),
                }),
            ) => {
                crate::delta::remember(&self.deltas, session.key(), seq, row.is_some(), &plain);
            }
            (Ok(()), None) => {}
            _ => {
                self.deltas.remove_if(&session.key(), |_| true);
            }
        }
        if outcome.is_ok() {
            self.last_stored.insert(session.key(), stored_len);
        }
        match outcome {
            Ok(()) => {}
            Err(StoreError::Unadmitted { .. } | StoreError::Queued { .. }) => {
                return Err(GateError::Backend(StoreError::NotCommitted(
                    "the gate was never sent".to_owned(),
                )));
            }
            Err(_) if crate::sim::mutated(crate::sim::Mutation::SqliteUncertainRetried) => {
                return Err(GateError::Backend(StoreError::NotCommitted(
                    "the gate failed".to_owned(),
                )));
            }
            Err(_)
                if sole.is_some()
                    && crate::sim::mutated(crate::sim::Mutation::SqliteDuplicateCommitted) =>
            {
                return Ok(head.after(gate.header.kind, seq));
            }
            Err(error @ StoreError::PendingMetadataUnavailable(_)) => {
                return Err(GateError::Backend(error));
            }
            Err(_) => return Err(GateError::Uncertain),
        }
        match (sole, landed) {
            (Some(_), _) | (None, 1) => Ok(head.after(gate.header.kind, seq)),
            (None, 0) => {
                let tip = self
                    .tip_sqlite(session)
                    .await
                    .map_err(|_| GateError::Uncertain)?
                    .ok_or_else(|| {
                        GateError::Backend(StoreError::NotCommitted(
                            "the session was never claimed".to_owned(),
                        ))
                    })?;
                match resolve(gate, head, tip) {
                    Resolution::Committed(head) => Ok(head),
                    Resolution::Retry | Resolution::Fenced(_) => {
                        Err(GateError::Fenced { head: tip.head })
                    }
                }
            }
            (None, landed) => Err(GateError::Backend(invalid(format!(
                "gate {seq} landed {landed} gate rows"
            )))),
        }
    }

    pub(crate) async fn claim_and_append_sqlite(
        &self,
        session: &Session,
        expected: Head,
        gate: &Encoded,
        templates: &[(&Hash, Vec<u8>)],
    ) -> Result<Head, GateError> {
        let head = Head {
            epoch: EPOCH,
            ..expected
        };
        let seq = gate.header.seq;
        if gate.header.epoch != head.epoch || seq != head.next() {
            return Err(self.fenced_sqlite(session).await);
        }
        if expected.epoch > 0 {
            if self.slots.get(&session.key()).is_none() {
                let claimed = self
                    .claim_sqlite(session)
                    .await
                    .map_err(GateError::Backend)?;
                if claimed.last != expected.last || claimed.root != expected.root {
                    return Err(GateError::Fenced { head: claimed });
                }
            }
            return self.append_sqlite(session, head, gate, templates).await;
        }
        let at = i64::try_from(seq)
            .ok()
            .filter(|&at| at < SPAN)
            .ok_or_else(|| {
                GateError::Backend(invalid(format!(
                    "gate {seq} is past the {SEQ_BITS}-bit sequence of the SQLite layout"
                )))
            })?;
        let key = signed(session.key());
        let carried = carried(gate.header.kind, at, head.root);
        let packed = pack_chunks(&gate.chunks);
        let fixed = digits(key) + digits(SPAN) + digits(at) + digits(carried);
        let limit = self.host.row_bytes_max();
        let rows = self.sqlite_rows();
        let sql = statements(rows);
        let bound = |bytes: usize| fixed + sql.per_byte * bytes as u64;
        let whole = bound(gate.bytes.len() + packed.len());
        let spilled = limit.is_some_and(|limit| whole > limit);
        if let Some(limit) = limit
            && bound(gate.bytes.len()) > limit
        {
            return Err(GateError::Backend(invalid(format!(
                "gate {seq} of {} bytes exceeds the host's {limit}-byte row limit",
                gate.bytes.len()
            ))));
        }
        let pieces: Vec<&[u8]> = match limit {
            Some(limit) if spilled => {
                let room = limit
                    .checked_sub(fixed + digits(i64::try_from(packed.len()).unwrap_or(i64::MAX)))
                    .map(|room| room / sql.per_byte)
                    .and_then(|room| usize::try_from(room).ok())
                    .filter(|&room| room > 0)
                    .ok_or_else(|| {
                        GateError::Backend(invalid(
                            "the host's {limit}-byte row limit leaves no room for a chunk piece",
                        ))
                    })?;
                packed.chunks(room).collect()
            }
            _ => Vec::new(),
        };
        let inline: &[u8] = if spilled { &[] } else { &packed };
        let delta = crate::formats::gate_deltas_written().then(|| {
            let whole = (keyframed(seq)
                && !crate::sim::mutated(crate::sim::Mutation::DeltaKeyframeSkipped))
                || (gate.header.kind == Kind::Compaction
                    && !crate::sim::mutated(crate::sim::Mutation::DeltaCompactionChained));
            crate::delta::encode_next(
                &self.deltas,
                session.key(),
                seq,
                whole,
                &gate.bytes,
                gate.plain_bytes
                    .as_ref()
                    .map(|(lvl, buf)| (*lvl, buf.as_slice())),
            )
        });
        let stored: &[u8] = delta
            .as_ref()
            .and_then(|delta| delta.row.as_deref())
            .unwrap_or(&gate.bytes);
        let stored_len = stored.len() as u64;
        let mut stmts = Vec::with_capacity(templates.len() + pieces.len() + 3);
        stmts.push(SqlQuery {
            sql: ENROL_RETURNING,
            params: vec![SqlParam::Int(key), SqlParam::Text(session.id())],
        });
        for (digest, body) in templates {
            stmts.push(SqlQuery {
                sql: sql.put_template,
                params: vec![SqlParam::Bytes(digest.as_slice()), SqlParam::Bytes(body)],
            });
        }
        let creates = (!pieces.is_empty() || gate.header.kind == Kind::Compaction)
            && !self.spill.load(std::sync::atomic::Ordering::Acquire)
            && !crate::sim::mutated(crate::sim::Mutation::SpillUnprobed);
        if creates {
            stmts.push(SqlQuery {
                sql: CREATE_SPILL,
                params: Vec::new(),
            });
        }
        for (index, piece) in pieces.iter().enumerate() {
            let number = i64::try_from(index).unwrap_or(i64::MAX);
            stmts.push(SqlQuery {
                sql: sql.spill,
                params: vec![
                    SqlParam::Int(key),
                    SqlParam::Int(SPAN),
                    SqlParam::Int(at),
                    SqlParam::Int(number),
                    SqlParam::Bytes(piece),
                ],
            });
        }
        let gate_idx = stmts.len();
        stmts.push(SqlQuery {
            sql: sql.gate,
            params: vec![
                SqlParam::Int(key),
                SqlParam::Int(SPAN),
                SqlParam::Int(at),
                SqlParam::Bytes(stored),
                SqlParam::Bytes(inline),
                SqlParam::Int(carried),
            ],
        });
        if gate.header.kind == Kind::Compaction {
            stmts.extend(retired(key, head.root, None));
        }
        let mut landed = 0_u64;
        let mut slot: Option<i64> = None;
        let mut sink = |statement: usize, columns: &[Option<&[u8]>]| {
            if statement == gate_idx {
                landed += 1;
            } else if statement == 0 {
                slot = Some(int(columns, 0)?);
            }
            Ok(())
        };
        let idempotency =
            gate_idempotency_key("mws_claim_gate", session.id(), seq, &gate.bytes, stored);
        let outcome = self
            .batch_identified(
                SqlAccess::Write,
                Settle::Durable,
                SqlOperation {
                    operation: "mws_claim_gate",
                    session: Some(session.id()),
                    idempotency_key: Some(&idempotency),
                },
                &stmts,
                &mut sink,
            )
            .await;
        if outcome.is_ok() && (creates || !pieces.is_empty()) {
            self.spill.store(true, std::sync::atomic::Ordering::Release);
        }
        match (&outcome, landed, delta) {
            (
                Ok(()),
                1,
                Some(crate::delta::Delta {
                    row,
                    plain: Some(plain),
                }),
            ) => {
                crate::delta::remember(&self.deltas, session.key(), seq, row.is_some(), &plain);
                self.last_stored.insert(session.key(), stored_len);
            }
            (Ok(()), 1, None) => {
                self.last_stored.insert(session.key(), stored_len);
            }
            _ => {
                self.deltas.remove_if(&session.key(), |_| true);
            }
        }
        match outcome {
            Ok(()) => {}
            Err(StoreError::Unadmitted { .. } | StoreError::Queued { .. }) => {
                return Err(GateError::Backend(StoreError::NotCommitted(
                    "the gate was never sent".to_owned(),
                )));
            }
            Err(error @ StoreError::PendingMetadataUnavailable(_)) => {
                return Err(GateError::Backend(error));
            }
            Err(_) => return Err(GateError::Uncertain),
        }
        if let Some(slot) = slot {
            self.slots.insert(session.key(), slot);
        }
        match landed {
            1 => Ok(head.after(gate.header.kind, seq)),
            0 => {
                let tip = self
                    .tip_sqlite(session)
                    .await
                    .map_err(|_| GateError::Uncertain)?
                    .ok_or_else(|| {
                        GateError::Backend(StoreError::NotCommitted(
                            "the session was never claimed".to_owned(),
                        ))
                    })?;
                match resolve(gate, head, tip) {
                    Resolution::Committed(head) => Ok(head),
                    Resolution::Retry | Resolution::Fenced(_) => {
                        Err(GateError::Fenced { head: tip.head })
                    }
                }
            }
            landed => Err(GateError::Backend(invalid(format!(
                "gate {seq} landed {landed} gate rows"
            )))),
        }
    }

    pub(crate) async fn open_live_sqlite(
        &self,
        session: &Session,
        snapshot: &mut dyn SnapshotSink,
        live_sink: &mut dyn LiveSink,
    ) -> Result<OpenedLive, StoreError> {
        let rows = self.sqlite_rows();
        let sql = statements(rows);
        let (start, end) = snapshot_rows_range(session);
        let prefix = start.len();
        let key = signed(session.key());
        let source = self.row_source();
        if let Some(ref source) = source {
            snapshot.rows(source, &start);
        }
        let wants_chunks = live_sink.wants_chunks();
        let known_spill = wants_chunks
            && (self.spill.load(std::sync::atomic::Ordering::Acquire)
                || crate::sim::mutated(crate::sim::Mutation::SpillUnprobed));
        let mut spill_present = known_spill;
        let mut packed: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        let mut found_snap = false;
        let mut head_row: Option<Row> = None;
        let mut expected_seq = 0_u64;
        let mut saw_gates = false;
        let mut undelta = Undelta::new(session.key());
        let mut gate_error: Option<StoreError> = None;
        let mut orphaned = false;
        {
            let mut queries = vec![
                SqlQuery {
                    sql: sql.session_value,
                    params: vec![
                        SqlParam::Bytes(&start),
                        SqlParam::Int(signed(session.key())),
                    ],
                },
                self.head_query(session),
                SqlQuery {
                    sql: if wants_chunks {
                        sql.live_if_no_snap_chunks
                    } else {
                        sql.live_if_no_snap
                    },
                    params: vec![
                        SqlParam::Int(key),
                        SqlParam::Int(SPAN),
                        SqlParam::Bytes(&start),
                    ],
                },
            ];
            if wants_chunks {
                if known_spill {
                    queries.push(SqlQuery {
                        sql: sql.spilled_live,
                        params: vec![
                            SqlParam::Int(key),
                            SqlParam::Int(SPAN),
                            SqlParam::Bytes(&start),
                        ],
                    });
                } else {
                    queries.push(SqlQuery {
                        sql: SPILL_PRESENT,
                        params: Vec::new(),
                    });
                }
            }
            let mut each = |statement: usize, columns: &[Option<&[u8]>]| match statement {
                0 => {
                    found_snap = true;
                    snapshot.row(&[], &blob(rows, columns, 0)?)
                }
                1 => {
                    if head_row.is_some() {
                        return Err(invalid("mws_tip answered more than one row"));
                    }
                    let row = Self::owned(session, Row::read(rows, columns)?)?;
                    if self.sole_writer() {
                        self.slots.insert(session.key(), row.slot);
                    }
                    let head = row.head();
                    expected_seq = head.root.max(1);
                    if !found_snap && head.last > 0 {
                        live_sink.head(head)?;
                    }
                    head_row = Some(row);
                    Ok(())
                }
                2 => {
                    if found_snap || gate_error.is_some() || orphaned {
                        return Ok(());
                    }
                    let Some(ref row) = head_row else {
                        gate_error = Some(invalid("the live gates arrived before the head"));
                        return Ok(());
                    };
                    let head = row.head();
                    let seq = unsigned(int(columns, 0)?);
                    if seq != expected_seq {
                        return Err(invalid(format!(
                            "the live gates skip from {expected_seq} to {seq}"
                        )));
                    }
                    let raw = blob(rows, columns, 1)?;
                    match undelta.gate(seq, raw.as_ref()) {
                        Ok(Undone::Record(record)) => {
                            if seq == head.last && check(record) != row.check {
                                return Err(invalid(
                                    "the last gate's check disagrees with the head",
                                ));
                            }
                            live_sink.gate(seq, record)?;
                        }
                        Ok(Undone::Plain(plain)) => {
                            if seq == head.last && check(raw.as_ref()) != row.check {
                                return Err(invalid(
                                    "the last gate's check disagrees with the head",
                                ));
                            }
                            live_sink.gate_plain(seq, plain)?;
                        }
                        Err(error) => {
                            if undelta.orphaned() {
                                orphaned = true;
                                return Ok(());
                            }
                            return Err(error);
                        }
                    }
                    if wants_chunks && columns.get(2).and_then(|c| *c).is_some() {
                        let chunk_raw = blob(rows, columns, 2)?;
                        if !chunk_raw.is_empty() {
                            packed.entry(seq).or_default().extend_from_slice(&chunk_raw);
                        }
                    }
                    expected_seq = seq.saturating_add(1);
                    saw_gates = true;
                    Ok(())
                }
                3 if wants_chunks => {
                    if !known_spill {
                        spill_present = int(columns, 0)? > 0;
                        return Ok(());
                    }
                    if found_snap || gate_error.is_some() || orphaned {
                        return Ok(());
                    }
                    let seq = unsigned(int(columns, 0)?);
                    packed
                        .entry(seq)
                        .or_default()
                        .extend_from_slice(&blob(rows, columns, 1)?);
                    Ok(())
                }
                _ => Ok(()),
            };
            self.batch(SqlAccess::Read, "mws_open_live", &queries, &mut each)
                .await?;
        }
        if let Some(error) = gate_error {
            return Err(error);
        }
        let Some(row) = head_row else {
            return Ok(OpenedLive::Absent);
        };
        let head = row.head();
        let tip = Tip {
            head,
            check: if row.last > 0 { row.check } else { None },
        };
        if found_snap {
            if let Some(ref source) = source
                && let Some(missing) = snapshot.lazy_rows(source, &start)
            {
                if !missing.is_empty() {
                    let queries: Vec<SqlQuery<'_>> = missing
                        .iter()
                        .map(|k| SqlQuery {
                            sql: sql.session_value,
                            params: vec![SqlParam::Bytes(k), SqlParam::Int(signed(session.key()))],
                        })
                        .collect();
                    let mut each = |statement: usize, columns: &[Option<&[u8]>]| {
                        let suffix = missing[statement].get(prefix..).ok_or_else(|| {
                            invalid("a snapshot row's key is shorter than its session's")
                        })?;
                        snapshot.row(suffix, &blob(rows, columns, 0)?)
                    };
                    self.batch(SqlAccess::Read, "mws_snapshot_missing", &queries, &mut each)
                        .await?;
                }
                return Ok(OpenedLive::Snapshot(tip));
            }
            let mut from = start;
            from.push(0);
            loop {
                let mut seen = 0_i64;
                let mut last: Option<Vec<u8>> = None;
                let queries = [SqlQuery {
                    sql: sql.records_page,
                    params: vec![
                        SqlParam::Bytes(&from),
                        SqlParam::Bytes(&end),
                        SqlParam::Int(SNAPSHOT_PAGE_ROWS),
                        SqlParam::Int(signed(session.key())),
                    ],
                }];
                let mut each = |_: usize, columns: &[Option<&[u8]>]| {
                    seen += 1;
                    last = Some(blob(rows, columns, 0)?.into_owned());
                    snapshot_row(rows, prefix, columns, snapshot)
                };
                self.batch(SqlAccess::Read, "mws_snapshot_page", &queries, &mut each)
                    .await?;
                match last {
                    Some(mut k) if seen == SNAPSHOT_PAGE_ROWS => {
                        k.push(0);
                        from = k;
                    }
                    _ => break,
                }
            }
            return Ok(OpenedLive::Snapshot(tip));
        }
        if head.last == 0 {
            return Ok(OpenedLive::Live(head, None));
        }
        if orphaned {
            let head = self.live_sqlite(session, live_sink).await?;
            return Ok(OpenedLive::Live(head, tip.check));
        }
        if !saw_gates || expected_seq != head.last.saturating_add(1) {
            return Err(invalid(format!(
                "the live gates ended at {} before head {}",
                expected_seq.saturating_sub(1),
                head.last
            )));
        }
        if wants_chunks {
            if spill_present && !known_spill {
                self.spill.store(true, std::sync::atomic::Ordering::Release);
                let spilled = SqlQuery {
                    sql: sql.spilled_live,
                    params: vec![
                        SqlParam::Int(key),
                        SqlParam::Int(SPAN),
                        SqlParam::Bytes(&start),
                    ],
                };
                let mut spilled_rows = |_: usize, columns: &[Option<&[u8]>]| {
                    let seq = unsigned(int(columns, 0)?);
                    packed
                        .entry(seq)
                        .or_default()
                        .extend_from_slice(&blob(rows, columns, 1)?);
                    Ok(())
                };
                self.batch(
                    SqlAccess::Read,
                    "mws_open_live_spill",
                    std::slice::from_ref(&spilled),
                    &mut spilled_rows,
                )
                .await?;
            }
            if !packed.is_empty() {
                for (seq, chunks) in decode_packed_chunks(packed, true)? {
                    for (ord, (hash, body)) in chunks.into_iter().enumerate() {
                        let Ok(ord) = u32::try_from(ord) else {
                            break;
                        };
                        live_sink.chunk_owned(ChunkKey { seq, ord, hash }, body)?;
                    }
                }
            }
        }
        Ok(OpenedLive::Live(head, tip.check))
    }

    pub(crate) async fn live_sqlite(
        &self,
        session: &Session,
        sink: &mut dyn LiveSink,
    ) -> Result<Head, StoreError> {
        self.live_after_sqlite(session, 0, sink).await
    }

    pub(crate) async fn live_after_sqlite(
        &self,
        session: &Session,
        after: u64,
        sink: &mut dyn LiveSink,
    ) -> Result<Head, StoreError> {
        self.live_range_sqlite(session, after, None, sink).await
    }

    pub(crate) async fn gates_after_sqlite(
        &self,
        session: &Session,
        after: u64,
        limit: u64,
        sink: &mut dyn LiveSink,
    ) -> Result<Head, StoreError> {
        let read = match self
            .gates_after_from(session, after, limit, after, sink)
            .await
        {
            (_, Again::Chain) => {
                let from = keyframe_floor(after.saturating_add(1)).saturating_sub(1);
                self.gates_after_from(session, after, limit, from, sink)
                    .await
            }
            read => read,
        };
        match read {
            (_, Again::Root(root)) => {
                let after = root.saturating_sub(1);
                self.gates_after_from(session, after, limit, after, sink)
                    .await
                    .0
            }
            (read, _) => read,
        }
    }

    async fn gates_after_from(
        &self,
        session: &Session,
        after: u64,
        limit: u64,
        from: u64,
        sink: &mut dyn LiveSink,
    ) -> (Result<Head, StoreError>, Again) {
        let key = signed(session.key());
        let until = after.saturating_add(limit).min(SEQ_MAX);
        let rows = self.sqlite_rows();
        let query = SqlQuery {
            sql: self::statements(rows).gates_after,
            params: vec![
                SqlParam::Int(key),
                SqlParam::Int(SPAN),
                SqlParam::Int(signed(from)),
                SqlParam::Int(signed(until)),
            ],
        };
        let statements = [self.head_query(session), query];
        let mut read: Option<(Head, u64)> = None;
        let mut failed = None;
        let mut undelta = Undelta::new(session.key());
        let mut on_row = |statement: usize, columns: &[Option<&[u8]>]| {
            if statement == 0 {
                let row = Self::owned(session, Row::read(rows, columns)?)?;
                let head = row.head();
                if from == after {
                    sink.head(head)?;
                }
                read = Some((head, from.saturating_add(1)));
                return Ok(());
            }
            let Some((head, expected)) = read.as_mut() else {
                failed = Some(invalid("the history gates arrived before the head"));
                return Ok(());
            };
            let seq = unsigned(int(columns, 0)?);
            if seq != *expected && *expected < head.root && seq == head.root {
                *expected = seq;
            }
            if seq != *expected {
                return Err(invalid(format!(
                    "the history gates skip from {expected} to {seq}"
                )));
            }
            let body = blob(rows, columns, 1)?;
            let undone = undelta.gate(seq, &body)?;
            if seq > after {
                match undone {
                    Undone::Record(record) => sink.gate(seq, record)?,
                    Undone::Plain(gate) => sink.gate_plain(seq, gate)?,
                }
            }
            *expected += 1;
            Ok(())
        };
        let ran = self
            .batch(SqlAccess::Read, "mws_gates_after", &statements, &mut on_row)
            .await;
        if let Err(error) = ran {
            let again = if undelta.orphaned() && from == after {
                Again::Chain
            } else {
                Again::No
            };
            return (Err(error), again);
        }
        if let Some(error) = failed {
            return (Err(error), Again::No);
        }
        let Some((head, expected)) = read else {
            return (
                Err(StoreError::NotCommitted(
                    "the session was never claimed".to_owned(),
                )),
                Again::No,
            );
        };
        let end = until.min(head.last);
        if head.last > 0 && expected <= end {
            let again = if end < head.root && after < head.root {
                Again::Root(head.root)
            } else {
                Again::No
            };
            return (
                Err(invalid(format!(
                    "the history gates end at {} below {end}",
                    expected - 1
                ))),
                again,
            );
        }
        (Ok(head), Again::No)
    }

    pub(crate) async fn session_tips_sqlite(&self) -> Result<Vec<(String, u64)>, StoreError> {
        let statements = [SqlQuery {
            sql: SESSION_TIPS_SQLITE,
            params: vec![SqlParam::Int(SPAN)],
        }];
        let mut tips = Vec::new();
        let mut on_row = |_: usize, columns: &[Option<&[u8]>]| {
            let id_bytes = columns
                .first()
                .copied()
                .flatten()
                .ok_or_else(|| invalid("mws_root session id is null"))?;
            let id = String::from_utf8(id_bytes.to_vec())
                .map_err(|_| invalid("mws_root session id is not utf-8"))?;
            let last = unsigned(int(columns, 1)?);
            tips.push((id, last));
            Ok(())
        };
        self.batch(
            SqlAccess::Read,
            "mws_session_tips",
            &statements,
            &mut on_row,
        )
        .await?;
        Ok(tips)
    }

    pub(crate) async fn live_range_sqlite(
        &self,
        session: &Session,
        after: u64,
        until: Option<u64>,
        sink: &mut dyn LiveSink,
    ) -> Result<Head, StoreError> {
        match self
            .live_range_from(session, after, until, after, sink)
            .await
        {
            (_, true) => {
                let from = keyframe_floor(after.saturating_add(1)).saturating_sub(1);
                self.live_range_from(session, after, until, from, sink)
                    .await
                    .0
            }
            (read, false) => read,
        }
    }

    async fn live_range_from(
        &self,
        session: &Session,
        after: u64,
        until: Option<u64>,
        from: u64,
        sink: &mut dyn LiveSink,
    ) -> (Result<Head, StoreError>, bool) {
        let key = signed(session.key());
        let rows = self.sqlite_rows();
        let query = match until {
            Some(until) => SqlQuery {
                sql: self::statements(rows).live_range,
                params: vec![
                    SqlParam::Int(key),
                    SqlParam::Int(SPAN),
                    SqlParam::Int(signed(from)),
                    SqlParam::Int(signed(until.min(SEQ_MAX))),
                ],
            },
            None if after == 0 => SqlQuery {
                sql: self::statements(rows).live,
                params: vec![SqlParam::Int(key), SqlParam::Int(SPAN)],
            },
            None => SqlQuery {
                sql: self::statements(rows).live_after,
                params: vec![
                    SqlParam::Int(key),
                    SqlParam::Int(SPAN),
                    SqlParam::Int(signed(from)),
                ],
            },
        };
        let statements = [self.head_query(session), query];
        let mut read: Option<(Head, u64)> = None;
        let mut failed = None;
        let mut undelta = Undelta::new(session.key());
        let mut rows = |statement: usize, columns: &[Option<&[u8]>]| {
            if statement == 0 {
                let row = Self::owned(session, Row::read(rows, columns)?)?;
                let head = row.head();
                if from == after {
                    sink.head(head)?;
                }
                read = Some((head, head.first().max(from.saturating_add(1))));
                return Ok(());
            }
            let Some((_, expected)) = read.as_mut() else {
                failed = Some(invalid("the live gates arrived before the head"));
                return Ok(());
            };
            let seq = unsigned(int(columns, 0)?);
            if seq != *expected {
                return Err(invalid(format!(
                    "the live gates skip from {expected} to {seq}"
                )));
            }
            let body = blob(rows, columns, 1)?;
            let undone = undelta.gate(seq, &body)?;
            if seq > after {
                match undone {
                    Undone::Record(record) => sink.gate(seq, record)?,
                    Undone::Plain(gate) => sink.gate_plain(seq, gate)?,
                }
            }
            *expected += 1;
            Ok(())
        };
        let ran = self
            .batch(SqlAccess::Read, "mws_live", &statements, &mut rows)
            .await;
        if let Err(error) = ran {
            return (Err(error), undelta.orphaned() && from == after);
        }
        if let Some(error) = failed {
            return (Err(error), false);
        }
        let Some((head, expected)) = read else {
            return (
                Err(StoreError::NotCommitted(
                    "the session was never claimed".to_owned(),
                )),
                false,
            );
        };
        let end = until.map_or(head.last, |until| until.min(head.last));
        if head.last > 0 && expected <= end {
            return (
                Err(invalid(format!(
                    "the live gates end at {} below {end}",
                    expected - 1
                ))),
                false,
            );
        }
        (Ok(head), false)
    }

    pub(crate) async fn live_tip_sqlite(
        &self,
        session: &Session,
        sink: &mut dyn LiveSink,
    ) -> Result<Head, StoreError> {
        let key = signed(session.key());
        let rows = self.sqlite_rows();
        let statements = [
            self.head_query(session),
            SqlQuery {
                sql: self::statements(rows).live_tip,
                params: vec![SqlParam::Int(key), SqlParam::Int(SPAN)],
            },
        ];
        let mut read: Option<Head> = None;
        let mut chained = None;
        let mut rows = |statement: usize, columns: &[Option<&[u8]>]| {
            if statement == 0 {
                let row = Self::owned(session, Row::read(rows, columns)?)?;
                let head = row.head();
                sink.head(Head {
                    root: if head.last > 0 { head.last } else { head.root },
                    ..head
                })?;
                read = Some(head);
                return Ok(());
            }
            if read.is_none() {
                return Err(invalid("the tip gate arrived before the head"));
            }
            let seq = unsigned(int(columns, 0)?);
            let body = blob(rows, columns, 1)?;
            if is_delta(&body) {
                chained = Some(seq);
                return Ok(());
            }
            sink.gate(seq, &body)?;
            Ok(())
        };
        self.batch(SqlAccess::Read, "mws_live_tip", &statements, &mut rows)
            .await?;
        let Some(head) = read else {
            return Err(StoreError::NotCommitted(
                "the session was never claimed".to_owned(),
            ));
        };
        if let Some(seq) = chained {
            self.chained_sqlite(session, seq, sink).await?;
        }
        Ok(head)
    }

    async fn chained_sqlite(
        &self,
        session: &Session,
        seq: u64,
        sink: &mut dyn LiveSink,
    ) -> Result<(), StoreError> {
        let rows = self.sqlite_rows();
        let from = keyframe_floor(seq).saturating_sub(1);
        let statements = [SqlQuery {
            sql: self::statements(rows).gates_after,
            params: vec![
                SqlParam::Int(signed(session.key())),
                SqlParam::Int(SPAN),
                SqlParam::Int(signed(from)),
                SqlParam::Int(signed(seq)),
            ],
        }];
        let mut undelta = Undelta::new(session.key());
        let mut delivered = false;
        let mut on_row = |_: usize, columns: &[Option<&[u8]>]| {
            let at = unsigned(int(columns, 0)?);
            let body = blob(rows, columns, 1)?;
            let undone = undelta.gate(at, &body)?;
            if at == seq {
                delivered = true;
                match undone {
                    Undone::Record(record) => sink.gate(seq, record)?,
                    Undone::Plain(gate) => sink.gate_plain(seq, gate)?,
                }
            }
            Ok(())
        };
        self.batch(SqlAccess::Read, "mws_gate_chain", &statements, &mut on_row)
            .await?;
        if delivered {
            Ok(())
        } else {
            Err(invalid(format!(
                "delta gate {seq} has no chain to its keyframe"
            )))
        }
    }

    pub(crate) async fn chunks_sqlite(
        &self,
        session: &Session,
        keys: &[ChunkKey],
        sink: &mut dyn ChunkSink,
    ) -> Result<(), StoreError> {
        if keys.is_empty() {
            return Ok(());
        }
        let mut seqs: Vec<u64> = keys.iter().map(|chunk| chunk.seq).collect();
        seqs.sort_unstable();
        seqs.dedup();
        let mut list = String::from("[");
        for (at, seq) in seqs.iter().enumerate() {
            if at > 0 {
                list.push(',');
            }
            list.push_str(&seq.to_string());
        }
        list.push(']');
        let key = signed(session.key());
        let rows = self.sqlite_rows();
        let sql = statements(rows);
        let spilled = SqlQuery {
            sql: sql.spilled,
            params: vec![
                SqlParam::Int(key),
                SqlParam::Int(SPAN),
                SqlParam::Text(&list),
            ],
        };
        let known = self.spill.load(std::sync::atomic::Ordering::Acquire)
            || crate::sim::mutated(crate::sim::Mutation::SpillUnprobed);
        let statements = [
            SqlQuery {
                sql: sql.chunked,
                params: vec![
                    SqlParam::Int(key),
                    SqlParam::Int(SPAN),
                    SqlParam::Text(&list),
                ],
            },
            if known {
                spilled.clone()
            } else {
                SqlQuery {
                    sql: SPILL_PRESENT,
                    params: Vec::new(),
                }
            },
        ];
        let rows_kind = self.sqlite_rows();
        let mut present = known;
        let mut packed: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        let mut rows = |statement: usize, columns: &[Option<&[u8]>]| {
            if statement == 1 && !known {
                present = int(columns, 0)? > 0;
                return Ok(());
            }
            let seq = unsigned(int(columns, 0)?);
            packed
                .entry(seq)
                .or_default()
                .extend_from_slice(&blob(rows, columns, 1)?);
            Ok(())
        };
        self.batch(SqlAccess::Read, "mws_chunks", &statements, &mut rows)
            .await?;
        if present && !known {
            self.spill.store(true, std::sync::atomic::Ordering::Release);
            let mut spilled_rows = |_: usize, columns: &[Option<&[u8]>]| {
                let seq = unsigned(int(columns, 0)?);
                packed
                    .entry(seq)
                    .or_default()
                    .extend_from_slice(&blob(rows_kind, columns, 1)?);
                Ok(())
            };
            self.batch(
                SqlAccess::Read,
                "mws_chunks",
                std::slice::from_ref(&spilled),
                &mut spilled_rows,
            )
            .await?;
        }
        let mut gates = decode_packed_chunks(packed, false)?;
        let mut counts: std::collections::HashMap<(u64, u32), usize> =
            std::collections::HashMap::with_capacity(keys.len());
        for chunk in keys {
            *counts.entry((chunk.seq, chunk.ord)).or_default() += 1;
        }
        for chunk in keys {
            let (hash, body) = gates
                .get_mut(&chunk.seq)
                .and_then(|gate| gate.get_mut(usize::try_from(chunk.ord).ok()?))
                .ok_or_else(|| StoreError::NotCommitted("a chunk row is missing".to_owned()))?;
            if *hash != chunk.hash {
                return Err(invalid("a chunk row holds another hash"));
            }
            let remaining = counts
                .get_mut(&(chunk.seq, chunk.ord))
                .expect("chunk key counted");
            if *remaining == 1 {
                *remaining = 0;
                sink.chunk_owned(*chunk, std::mem::take(body))?;
            } else {
                *remaining -= 1;
                sink.chunk(*chunk, body)?;
            }
        }
        Ok(())
    }

    pub(crate) async fn template_sqlite(
        &self,
        digest: &Hash,
    ) -> Result<Option<Vec<u8>>, StoreError> {
        let rows = self.sqlite_rows();
        let mut body = None;
        let mut sink = |_: usize, columns: &[Option<&[u8]>]| {
            if body.is_some() {
                return Err(invalid("mws_template answered more than one row"));
            }
            body = Some(blob(rows, columns, 0)?.into_owned());
            Ok(())
        };
        let statements = [SqlQuery {
            sql: statements(rows).template,
            params: vec![SqlParam::Bytes(digest)],
        }];
        self.batch(SqlAccess::Read, "mws_template", &statements, &mut sink)
            .await?;
        body.map(|stored| open_template(digest, stored).map_err(|error| invalid(error.to_string())))
            .transpose()
    }

    pub(crate) fn sealed_template(body: &[u8]) -> Result<Vec<u8>, StoreError> {
        let sealed = seal_template(body, Level::MIN).map_err(|error| invalid(error.to_string()))?;
        Ok(sealed.unwrap_or_else(|| body.to_vec()))
    }

    pub(crate) async fn put_template_sqlite(
        &self,
        digest: &Hash,
        body: &[u8],
    ) -> Result<(), StoreError> {
        let stored = Self::sealed_template(body)?;
        let mut sink = |_: usize, _: &[Option<&[u8]>]| Ok(());
        let statements = [SqlQuery {
            sql: statements(self.sqlite_rows()).put_template,
            params: vec![SqlParam::Bytes(digest), SqlParam::Bytes(&stored)],
        }];
        let settle = if self.sole_writer() {
            Settle::Ordered
        } else {
            Settle::Durable
        };
        let idempotency = format!("mws_put_template:{}", hex_digest(digest));
        self.batch_identified(
            SqlAccess::Write,
            settle,
            SqlOperation {
                operation: "mws_put_template",
                session: None,
                idempotency_key: Some(&idempotency),
            },
            &statements,
            &mut sink,
        )
        .await
    }

    pub(crate) async fn compare_record_sqlite(
        &self,
        session: &Session,
        expected: Option<&[u8]>,
        body: &[u8],
    ) -> Result<bool, StoreError> {
        let key = record_key(session);
        let queries = statements(self.sqlite_rows());
        let mut params = vec![SqlParam::Bytes(&key), SqlParam::Bytes(body)];
        let sql = if let Some(previous) = expected {
            params.push(SqlParam::Bytes(previous));
            queries.replace_record
        } else {
            params.push(SqlParam::Int(signed(session.key())));
            queries.insert_record
        };
        let mut written = false;
        let mut sink = |_: usize, _: &[Option<&[u8]>]| {
            written = true;
            Ok(())
        };
        let query = [SqlQuery { sql, params }];
        let idempotency = format!(
            "mws_put_record:{}:{}",
            session.id(),
            hex_digest(&crate::hash(body))
        );
        self.batch_identified(
            SqlAccess::Write,
            Settle::Durable,
            SqlOperation {
                operation: "mws_put_record",
                session: Some(session.id()),
                idempotency_key: Some(&idempotency),
            },
            &query,
            &mut sink,
        )
        .await?;
        Ok(written)
    }

    pub(crate) async fn put_snapshot_sqlite(
        &self,
        session: &Session,
        body: &[u8],
    ) -> Result<(), StoreError> {
        let key = snapshot_key(session);
        if let Some(limit) = self.host.row_bytes_max()
            && statements(self.sqlite_rows()).per_byte * (key.len() + body.len()) as u64 + 64
                >= limit
        {
            return Ok(());
        }
        let mut sink = |_: usize, _: &[Option<&[u8]>]| Ok(());
        let statements = [SqlQuery {
            sql: statements(self.sqlite_rows()).put_snapshot,
            params: vec![SqlParam::Bytes(&key), SqlParam::Bytes(body)],
        }];
        let idempotency = format!(
            "mws_put_snapshot:{}:{}",
            session.id(),
            hex_digest(&crate::hash(body))
        );
        self.batch_identified(
            SqlAccess::Write,
            Settle::Ordered,
            SqlOperation {
                operation: "mws_put_snapshot",
                session: Some(session.id()),
                idempotency_key: Some(&idempotency),
            },
            &statements,
            &mut sink,
        )
        .await
    }

    pub(crate) async fn put_keyed_sqlite(
        &self,
        session: &Session,
        key: &[u8],
        body: &[u8],
        name: &'static str,
    ) -> Result<(), StoreError> {
        let mut sink = |_: usize, _: &[Option<&[u8]>]| Ok(());
        let statements = [SqlQuery {
            sql: statements(self.sqlite_rows()).put_record,
            params: vec![
                SqlParam::Bytes(key),
                SqlParam::Bytes(body),
                SqlParam::Int(signed(session.key())),
            ],
        }];
        let idempotency = format!("{name}:{}:{}", session.id(), hex_digest(&crate::hash(body)));
        self.batch_identified(
            SqlAccess::Write,
            Settle::Durable,
            SqlOperation {
                operation: name,
                session: Some(session.id()),
                idempotency_key: Some(&idempotency),
            },
            &statements,
            &mut sink,
        )
        .await
    }

    pub(crate) async fn put_keyed_many_sqlite(
        &self,
        entries: &[(u64, Vec<u8>, &[u8])],
        name: &'static str,
    ) -> Result<(), StoreError> {
        if entries.is_empty() {
            return Ok(());
        }
        let sql = statements(self.sqlite_rows()).put_record;
        let statements: Vec<SqlQuery<'_>> = entries
            .iter()
            .map(|(session, key, body)| SqlQuery {
                sql,
                params: vec![
                    SqlParam::Bytes(key),
                    SqlParam::Bytes(body),
                    SqlParam::Int(signed(*session)),
                ],
            })
            .collect();
        let mut sink = |_: usize, _: &[Option<&[u8]>]| Ok(());
        self.batch(SqlAccess::Write, name, &statements, &mut sink)
            .await
    }

    pub(crate) async fn keyed_sqlite(
        &self,
        session: &Session,
        key: &[u8],
        name: &'static str,
    ) -> Result<Option<Vec<u8>>, StoreError> {
        let rows = self.sqlite_rows();
        let mut body = None;
        let mut sink = |_: usize, columns: &[Option<&[u8]>]| {
            body = Some(blob(rows, columns, 0)?.into_owned());
            Ok(())
        };
        let statements = [SqlQuery {
            sql: statements(rows).session_value,
            params: vec![SqlParam::Bytes(key), SqlParam::Int(signed(session.key()))],
        }];
        self.batch(SqlAccess::Read, name, &statements, &mut sink)
            .await?;
        Ok(body)
    }

    pub(crate) async fn keyed_many_sqlite(
        &self,
        keys: &[(u64, Vec<u8>)],
        name: &'static str,
    ) -> Result<Vec<Option<Vec<u8>>>, StoreError> {
        let rows = self.sqlite_rows();
        let mut bodies: Vec<Option<Vec<u8>>> = vec![None; keys.len()];
        if keys.is_empty() {
            return Ok(bodies);
        }
        let statements: Vec<SqlQuery<'_>> = keys
            .iter()
            .map(|(session, key)| SqlQuery {
                sql: statements(rows).session_value,
                params: vec![SqlParam::Bytes(key), SqlParam::Int(signed(*session))],
            })
            .collect();
        {
            let mut sink = |statement: usize, columns: &[Option<&[u8]>]| {
                let total = bodies.len();
                let body = bodies.get_mut(statement).ok_or_else(|| {
                    invalid(format!("{name} answered statement {statement} of {total}"))
                })?;
                *body = Some(blob(rows, columns, 0)?.into_owned());
                Ok(())
            };
            self.batch(SqlAccess::Read, name, &statements, &mut sink)
                .await?;
        }
        Ok(bodies)
    }

    pub(crate) async fn snapshot_sqlite(
        &self,
        session: &Session,
    ) -> Result<Option<Vec<u8>>, StoreError> {
        let rows = self.sqlite_rows();
        let key = snapshot_key(session);
        let mut body = None;
        let mut sink = |_: usize, columns: &[Option<&[u8]>]| {
            body = Some(blob(rows, columns, 0)?.into_owned());
            Ok(())
        };
        let statements = [SqlQuery {
            sql: statements(rows).session_value,
            params: vec![SqlParam::Bytes(&key), SqlParam::Int(signed(session.key()))],
        }];
        self.batch(SqlAccess::Read, "mws_snapshot", &statements, &mut sink)
            .await?;
        Ok(body)
    }

    pub(crate) async fn put_snapshot_rows_sqlite(
        &self,
        session: &Session,
        write: SnapshotRows<'_>,
    ) -> Result<bool, StoreError> {
        let key = snapshot_key(session);
        if !write.fits(&key, 1, self.host.row_bytes_max()) {
            return Ok(false);
        }
        self.retire_store_rows(&key, &write);
        let rows = self.sqlite_rows();
        let statements = statements(rows);
        let sql = SnapshotSql {
            put: statements.put_snapshot,
            drop_one: statements.drop_record,
            drop_range: statements.drop_records,
        };
        let snapshot_idempotency = format!(
            "mws_put_snapshot:{}:{}",
            session.id(),
            hex_digest(&crate::hash(write.head))
        );
        let snapshot_identity = SqlOperation {
            operation: "mws_put_snapshot",
            session: Some(session.id()),
            idempotency_key: Some(&snapshot_idempotency),
        };
        let total_row_bytes: usize = write.rows.iter().map(|(_, body)| body.len()).sum();
        if total_row_bytes <= SNAPSHOT_WRITE_BATCH_BYTES || write.rows.len() <= 1 {
            let keys = SnapshotKeys::new(session, &write);
            let bodies: Vec<_> = write.rows.iter().map(|(_, body)| body.read()).collect();
            let queries = keys.queries(write, &bodies, &sql);
            let mut sink = |_: usize, _: &[Option<&[u8]>]| Ok(());
            self.batch_identified(
                SqlAccess::Write,
                Settle::Ordered,
                snapshot_identity,
                &queries,
                &mut sink,
            )
            .await?;
            return Ok(true);
        }
        let mut start_idx = 0;
        let mut generation: Option<[u8; 4]> = None;
        while start_idx < write.rows.len() {
            let mut batch_bytes = 0usize;
            let mut end_idx = start_idx;
            while end_idx < write.rows.len()
                && (end_idx == start_idx
                    || batch_bytes + write.rows[end_idx].1.len() <= SNAPSHOT_WRITE_BATCH_BYTES)
            {
                if generation.is_none()
                    && write.rows[end_idx].0.len() >= 6
                    && write.rows[end_idx].0[0] == 0
                {
                    generation = write.rows[end_idx].0[2..6].try_into().ok();
                }
                batch_bytes += write.rows[end_idx].1.len();
                end_idx += 1;
            }
            let batch_keys: Vec<Vec<u8>> = write.rows[start_idx..end_idx]
                .iter()
                .map(|(suffix, _)| [key.as_slice(), suffix].concat())
                .collect();
            let batch_bodies: Vec<_> = write.rows[start_idx..end_idx]
                .iter()
                .map(|(_, body)| body.read())
                .collect();
            let queries: Vec<SqlQuery<'_>> = batch_keys
                .iter()
                .zip(&batch_bodies)
                .map(|(k, body)| SqlQuery {
                    sql: sql.put,
                    params: vec![SqlParam::Bytes(k), SqlParam::Bytes(body.as_ref())],
                })
                .collect();
            let mut sink = |_: usize, _: &[Option<&[u8]>]| Ok(());
            self.batch_identified(
                SqlAccess::Write,
                Settle::Ordered,
                snapshot_identity,
                &queries,
                &mut sink,
            )
            .await?;
            start_idx = end_idx;
        }
        let (range_start, range_end) = snapshot_chunks_range(session);
        let dropped: Vec<Vec<u8>> = write
            .dropped
            .iter()
            .map(|suffix| [key.as_slice(), suffix].concat())
            .collect();
        let mut final_queries = Vec::with_capacity(dropped.len() + 2);
        if write.cleared {
            if let Some(gen_bytes) = generation.as_ref() {
                final_queries.push(SqlQuery {
                    sql: "DELETE FROM mws_template WHERE digest >= ?1 AND digest < ?2 AND substr(digest, ?3, 4) != ?4",
                    params: vec![
                        SqlParam::Bytes(&range_start),
                        SqlParam::Bytes(&range_end),
                        SqlParam::Int((key.len() + 3) as i64),
                        SqlParam::Bytes(gen_bytes),
                    ],
                });
            } else {
                final_queries.push(SqlQuery {
                    sql: sql.drop_range,
                    params: vec![SqlParam::Bytes(&range_start), SqlParam::Bytes(&range_end)],
                });
            }
        } else {
            for k in &dropped {
                final_queries.push(SqlQuery {
                    sql: sql.drop_one,
                    params: vec![SqlParam::Bytes(k)],
                });
            }
        }
        final_queries.push(SqlQuery {
            sql: sql.put,
            params: vec![SqlParam::Bytes(&key), SqlParam::Bytes(write.head)],
        });
        let mut sink = |_: usize, _: &[Option<&[u8]>]| Ok(());
        self.batch_identified(
            SqlAccess::Write,
            Settle::Ordered,
            snapshot_identity,
            &final_queries,
            &mut sink,
        )
        .await?;
        Ok(true)
    }

    async fn snapshot_pages(
        &self,
        session: &Session,
        sink: &mut dyn SnapshotSink,
        tip: bool,
    ) -> Result<Option<Row>, StoreError> {
        let rows = self.sqlite_rows();
        let (start, end) = snapshot_rows_range(session);
        let prefix = start.len();
        let mut page_rows = SNAPSHOT_PAGE_ROWS;
        let mut from = start.clone();
        let mut head_row: Option<Row> = None;
        let mut first = true;
        if let Some(source) = self.row_source() {
            sink.rows(&source, &start);
            page_rows = SNAPSHOT_ROW_PAGE_ROWS;
            let mut found_head = false;
            {
                let mut statements_now = vec![SqlQuery {
                    sql: statements(rows).session_value,
                    params: vec![
                        SqlParam::Bytes(&start),
                        SqlParam::Int(signed(session.key())),
                    ],
                }];
                if tip {
                    statements_now.push(self.head_query(session));
                }
                let mut each = |statement: usize, columns: &[Option<&[u8]>]| match statement {
                    0 => {
                        found_head = true;
                        sink.row(&[], &blob(rows, columns, 0)?)
                    }
                    1 => {
                        if head_row.is_some() {
                            return Err(invalid("mws_tip answered more than one row"));
                        }
                        head_row = Some(Row::read(rows, columns)?);
                        Ok(())
                    }
                    _ => Ok(()),
                };
                self.batch(
                    SqlAccess::Read,
                    "mws_snapshot_head",
                    &statements_now,
                    &mut each,
                )
                .await?;
            }
            if !found_head {
                return Ok(head_row);
            }
            if let Some(missing) = sink.lazy_rows(&source, &start) {
                if !missing.is_empty() {
                    let statements_now: Vec<SqlQuery<'_>> = missing
                        .iter()
                        .map(|key| SqlQuery {
                            sql: statements(rows).session_value,
                            params: vec![
                                SqlParam::Bytes(key),
                                SqlParam::Int(signed(session.key())),
                            ],
                        })
                        .collect();
                    let mut each = |statement: usize, columns: &[Option<&[u8]>]| {
                        let suffix = missing[statement].get(prefix..).ok_or_else(|| {
                            invalid("a snapshot row's key is shorter than its session's")
                        })?;
                        sink.row(suffix, &blob(rows, columns, 0)?)
                    };
                    self.batch(
                        SqlAccess::Read,
                        "mws_snapshot_missing",
                        &statements_now,
                        &mut each,
                    )
                    .await?;
                }
                return Ok(head_row);
            }
            from.push(0);
            first = false;
        }
        loop {
            let mut seen = 0_i64;
            let mut last: Option<Vec<u8>> = None;
            {
                let mut statements_now = vec![SqlQuery {
                    sql: statements(rows).records_page,
                    params: vec![
                        SqlParam::Bytes(&from),
                        SqlParam::Bytes(&end),
                        SqlParam::Int(page_rows),
                        SqlParam::Int(signed(session.key())),
                    ],
                }];
                if first && tip {
                    statements_now.push(self.head_query(session));
                }
                let mut each = |statement: usize, columns: &[Option<&[u8]>]| match statement {
                    0 => {
                        seen += 1;
                        last = Some(blob(rows, columns, 0)?.into_owned());
                        snapshot_row(rows, prefix, columns, sink)
                    }
                    1 => {
                        if head_row.is_some() {
                            return Err(invalid("mws_tip answered more than one row"));
                        }
                        head_row = Some(Row::read(rows, columns)?);
                        Ok(())
                    }
                    _ => Ok(()),
                };
                self.batch(
                    SqlAccess::Read,
                    "mws_snapshot_page",
                    &statements_now,
                    &mut each,
                )
                .await?;
            }
            first = false;
            match last {
                Some(mut key) if seen == page_rows => {
                    key.push(0);
                    from = key;
                }
                _ => return Ok(head_row),
            }
        }
    }

    pub(crate) async fn snapshot_rows_sqlite(
        &self,
        session: &Session,
        sink: &mut dyn SnapshotSink,
    ) -> Result<(), StoreError> {
        if crate::sections::pages_sections() {
            self.snapshot_pages(session, sink, false).await?;
            return Ok(());
        }
        let rows = self.sqlite_rows();
        let (start, end) = snapshot_rows_range(session);
        let prefix = start.len();
        let mut each =
            |_: usize, columns: &[Option<&[u8]>]| snapshot_row(rows, prefix, columns, sink);
        let statements = [SqlQuery {
            sql: statements(rows).session_rows,
            params: vec![
                SqlParam::Bytes(&start),
                SqlParam::Bytes(&end),
                SqlParam::Int(signed(session.key())),
            ],
        }];
        self.batch(SqlAccess::Read, "mws_snapshot", &statements, &mut each)
            .await
    }

    pub(crate) async fn snapshot_rows_and_tip_sqlite(
        &self,
        session: &Session,
        sink: &mut dyn SnapshotSink,
    ) -> Result<Option<Tip>, StoreError> {
        if crate::sections::pages_sections() {
            let Some(row) = self.snapshot_pages(session, sink, true).await? else {
                return Ok(None);
            };
            let row = Self::owned(session, row)?;
            let check = if row.last > 0 { row.check } else { None };
            return Ok(Some(Tip {
                head: row.head(),
                check,
            }));
        }
        let rows = self.sqlite_rows();
        let (start, end) = snapshot_rows_range(session);
        let prefix = start.len();
        let statements = [
            SqlQuery {
                sql: statements(rows).session_rows,
                params: vec![
                    SqlParam::Bytes(&start),
                    SqlParam::Bytes(&end),
                    SqlParam::Int(signed(session.key())),
                ],
            },
            self.head_query(session),
        ];
        let mut head_row: Option<Row> = None;
        let mut each = |statement: usize, columns: &[Option<&[u8]>]| match statement {
            0 => snapshot_row(rows, prefix, columns, sink),
            1 => {
                if head_row.is_some() {
                    return Err(invalid("mws_tip answered more than one row"));
                }
                head_row = Some(Row::read(rows, columns)?);
                Ok(())
            }
            _ => Ok(()),
        };
        self.batch(SqlAccess::Read, "mws_snapshot_tip", &statements, &mut each)
            .await?;
        let Some(row) = head_row else {
            return Ok(None);
        };
        let row = Self::owned(session, row)?;
        let check = if row.last > 0 { row.check } else { None };
        Ok(Some(Tip {
            head: row.head(),
            check,
        }))
    }

    pub(crate) async fn newest_facing_sqlite(
        &self,
    ) -> Result<Option<(String, Vec<u8>)>, StoreError> {
        const PAGE: usize = 16;
        macro_rules! newest {
            ($columns:literal) => {
                concat!(
                    "SELECT ",
                    $columns,
                    " FROM mws_template WHERE ",
                    facing_records!(),
                    " ORDER BY ",
                    facing_order!(),
                    " LIMIT 1"
                )
            };
        }
        macro_rules! newest_after {
            ($columns:literal, $digest:literal) => {
                concat!(
                    "SELECT ",
                    $columns,
                    " FROM mws_template WHERE ",
                    facing_records!(),
                    " AND length(body||''->'updated_at_ms')<=length(?1)",
                    " AND (length(body||''->'updated_at_ms')<length(?1)",
                    " OR body||''->'updated_at_ms'<?1",
                    " OR (body||''->'updated_at_ms'=?1 AND digest>",
                    $digest,
                    ")) ORDER BY ",
                    facing_order!(),
                    " LIMIT 16"
                )
            };
        }
        let rows = self.sqlite_rows();
        let (initial, after) = match rows {
            Rows::Binary => (
                newest!("digest, body, body||''->'updated_at_ms'"),
                newest_after!("digest, body, body||''->'updated_at_ms'", "?2"),
            ),
            Rows::Text => (
                newest!("hex(digest), hex(body), body||''->'updated_at_ms'"),
                newest_after!(
                    "hex(digest), hex(body), body||''->'updated_at_ms'",
                    "unhex(?2)"
                ),
            ),
        };
        let mut newest = None;
        let mut cursor: Option<(String, Vec<u8>)> = None;
        let statements = [SqlQuery {
            sql: initial,
            params: Vec::new(),
        }];
        let mut sink = |_: usize, columns: &[Option<&[u8]>]| {
            let digest = blob(rows, columns, 0)?;
            let body = blob(rows, columns, 1)?;
            if StateSummary::facing_time(&body).is_some() {
                newest = Some((record_id(&digest)?, body.into_owned()));
            } else {
                let at = std::str::from_utf8(present(columns, 2)?)
                    .map_err(|_| invalid("a facing timestamp is not UTF-8"))?
                    .to_owned();
                cursor = Some((at, digest.into_owned()));
            }
            Ok(())
        };
        self.batch(SqlAccess::Read, "mws_newest_facing", &statements, &mut sink)
            .await?;
        if newest.is_some() {
            return Ok(newest);
        }
        while let Some((at, digest)) = cursor.take() {
            let mut seen = 0_usize;
            let statements = [SqlQuery {
                sql: after,
                params: vec![SqlParam::Text(&at), SqlParam::Bytes(&digest)],
            }];
            let mut sink = |_: usize, columns: &[Option<&[u8]>]| {
                seen += 1;
                if newest.is_some() {
                    return Ok(());
                }
                let digest = blob(rows, columns, 0)?;
                let body = blob(rows, columns, 1)?;
                if StateSummary::facing_time(&body).is_some() {
                    newest = Some((record_id(&digest)?, body.into_owned()));
                } else {
                    let at = std::str::from_utf8(present(columns, 2)?)
                        .map_err(|_| invalid("a facing timestamp is not UTF-8"))?
                        .to_owned();
                    cursor = Some((at, digest.into_owned()));
                }
                Ok(())
            };
            self.batch(SqlAccess::Read, "mws_newest_facing", &statements, &mut sink)
                .await?;
            if newest.is_some() {
                return Ok(newest);
            }
            if seen < PAGE {
                return Ok(None);
            }
        }
        Ok(None)
    }

    pub(crate) async fn records_sqlite(&self) -> Result<Vec<(String, Vec<u8>)>, StoreError> {
        let rows = self.sqlite_rows();
        let mut records = Vec::new();
        let mut sink = |_: usize, columns: &[Option<&[u8]>]| {
            records.push((
                record_id(&blob(rows, columns, 0)?)?,
                blob(rows, columns, 1)?.into_owned(),
            ));
            Ok(())
        };
        let statements = [SqlQuery {
            sql: statements(rows).records,
            params: vec![SqlParam::Bytes(RECORD_PREFIX), SqlParam::Bytes(RECORD_END)],
        }];
        self.batch(SqlAccess::Read, "mws_records", &statements, &mut sink)
            .await?;
        Ok(records)
    }

    async fn prune_count(
        &self,
        session: &Session,
        idempotency_key: &str,
        queries: &[SqlQuery<'_>],
    ) -> Result<u64, StoreError> {
        let mut changed = None;
        let mut sink = |_: usize, columns: &[Option<&[u8]>]| {
            changed =
                Some(u64::try_from(int(columns, 0)?).map_err(|_| invalid("negative prune count"))?);
            Ok(())
        };
        self.batch_identified(
            SqlAccess::Write,
            Settle::Durable,
            SqlOperation {
                operation: "mws_prune_session",
                session: Some(session.id()),
                idempotency_key: Some(idempotency_key),
            },
            queries,
            &mut sink,
        )
        .await?;
        changed.ok_or_else(|| invalid("missing prune count"))
    }

    async fn prune_cursor_batch(
        &self,
        session: &Session,
        idempotency_key: &str,
        delete: SqlQuery<'_>,
        advance: SqlQuery<'_>,
    ) -> Result<u64, StoreError> {
        self.prune_count(
            session,
            idempotency_key,
            &[
                delete,
                SqlQuery {
                    sql: CHANGES,
                    params: Vec::new(),
                },
                advance,
            ],
        )
        .await
    }

    pub(crate) async fn prune_session_sqlite(
        &self,
        session: &Session,
    ) -> Result<PruneOutcome, StoreError> {
        let key = signed(session.key());
        let id = session.id();
        let record_k = record_key(session);
        let cells_k = cells_key(session);
        let fork_cut_k = fork_cut_key(id);
        let (snap_start, snap_end) = snapshot_rows_range(session);
        let (prune_eligible, init_template_cursor, snapshots, advance_templates, prune_root) =
            match self.sqlite_rows() {
                Rows::Binary => (
                    PRUNE_ELIGIBLE_BINARY,
                    INIT_TEMPLATE_CURSOR_BINARY,
                    PRUNE_TEMPLATES_BINARY,
                    ADVANCE_TEMPLATES_BINARY,
                    PRUNE_ROOT_BINARY,
                ),
                Rows::Text => (
                    PRUNE_ELIGIBLE_TEXT,
                    INIT_TEMPLATE_CURSOR_TEXT,
                    PRUNE_TEMPLATES_TEXT,
                    ADVANCE_TEMPLATES_TEXT,
                    PRUNE_ROOT_TEXT,
                ),
            };
        let mut eligible = false;
        let mut sink = |_: usize, columns: &[Option<&[u8]>]| {
            eligible = int(columns, 0)? != 0;
            Ok(())
        };
        self.batch(
            SqlAccess::Read,
            "mws_prune_eligible",
            &[SqlQuery {
                sql: prune_eligible,
                params: vec![
                    SqlParam::Int(key),
                    SqlParam::Text(id),
                    SqlParam::Bytes(&record_k),
                    SqlParam::Bytes(&cells_k),
                    SqlParam::Bytes(&fork_cut_k),
                    SqlParam::Bytes(&snap_start),
                    SqlParam::Bytes(&snap_end),
                ],
            }],
            &mut sink,
        )
        .await?;
        if !eligible {
            let probe = [SqlStatement {
                sql: "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'mws_prune_cursor'",
                params: Vec::new(),
            }];
            let rows = self
                .host
                .run(SqlAccess::Read, "mws_prune_cursor_probe", &probe)
                .await?;
            if rows.first().is_some_and(|rows| !rows.is_empty()) {
                let prune_key = format!("mws_prune_session:{id}");
                let _ = self
                    .prune_count(
                        session,
                        &prune_key,
                        &[
                            SqlQuery {
                                sql: DROP_PRUNE_CURSORS,
                                params: vec![SqlParam::Int(key)],
                            },
                            SqlQuery {
                                sql: CHANGES,
                                params: Vec::new(),
                            },
                        ],
                    )
                    .await?;
            }
            return Ok(PruneOutcome::default());
        }
        let has_spill = self.spill_forget_present().await?;
        let sql = statements(self.sqlite_rows());
        let root = |sql| SqlQuery {
            sql,
            params: vec![SqlParam::Int(key), SqlParam::Text(id), SqlParam::Int(SPAN)],
        };
        let root_without_span = |sql| SqlQuery {
            sql,
            params: vec![SqlParam::Int(key), SqlParam::Text(id)],
        };

        if crate::sim::retires_rows() {
            let chunks_prefix = snapshot_chunks_range(session).0;
            let retire_one = |source: &nanocode_sync::Rows| {
                source.retire(&snap_start);
                source.retire_prefix(&chunks_prefix);
            };
            if let Some(global) = nanocode_sync::row_source() {
                retire_one(global);
            }
            #[cfg(not(target_family = "wasm"))]
            if let Some(local) = &self.row_reader {
                retire_one(local);
            }
        }

        let session_key = session.key();
        self.slots.remove_if(&session_key, |_| true);
        self.deltas.remove_if(&session_key, |_| true);
        self.last_stored.remove_if(&session_key, |_| true);
        let init = [
            SqlQuery {
                sql: PRUNE_CURSOR_SCHEMA,
                params: Vec::new(),
            },
            root_without_span(RESERVE_ROOT),
            SqlQuery {
                sql: sql.drop_record,
                params: vec![SqlParam::Bytes(&record_k)],
            },
            SqlQuery {
                sql: CHANGES,
                params: Vec::new(),
            },
            SqlQuery {
                sql: INIT_GATE_CURSOR,
                params: vec![SqlParam::Int(key), SqlParam::Text(id), SqlParam::Int(SPAN)],
            },
            SqlQuery {
                sql: INIT_SPILL_CURSOR,
                params: vec![SqlParam::Int(key), SqlParam::Text(id), SqlParam::Int(SPAN)],
            },
            SqlQuery {
                sql: init_template_cursor,
                params: vec![SqlParam::Int(key), SqlParam::Bytes(&snap_start)],
            },
        ];
        let prune_key = format!("mws_prune_session:{id}");
        let mut templates_deleted = self.prune_count(session, &prune_key, &init).await?;
        let slot = |sql| SqlQuery {
            sql,
            params: vec![
                SqlParam::Int(PRUNE_BYTES),
                SqlParam::Int(PRUNE_ROWS),
                SqlParam::Int(key),
                SqlParam::Text(id),
                SqlParam::Int(SPAN),
            ],
        };
        let mut spill_deleted = 0_u64;
        if has_spill {
            loop {
                let deleted = self
                    .prune_cursor_batch(session, &prune_key, slot(PRUNE_SPILL), root(ADVANCE_SPILL))
                    .await?;
                spill_deleted = spill_deleted.saturating_add(deleted);
                if deleted == 0 {
                    break;
                }
            }
        } else {
            let _ = self
                .prune_count(
                    session,
                    &prune_key,
                    &[
                        root(ADVANCE_EMPTY_SPILL),
                        SqlQuery {
                            sql: CHANGES,
                            params: Vec::new(),
                        },
                    ],
                )
                .await?;
        }
        let mut gates_deleted = 0_u64;
        loop {
            let deleted = self
                .prune_cursor_batch(session, &prune_key, slot(PRUNE_GATES), root(ADVANCE_GATES))
                .await?;
            gates_deleted = gates_deleted.saturating_add(deleted);
            if deleted == 0 {
                break;
            }
        }
        for digest in [&cells_k, &fork_cut_k] {
            templates_deleted = templates_deleted.saturating_add(
                self.prune_count(
                    session,
                    &prune_key,
                    &[
                        SqlQuery {
                            sql: sql.drop_record,
                            params: vec![SqlParam::Bytes(digest)],
                        },
                        SqlQuery {
                            sql: CHANGES,
                            params: Vec::new(),
                        },
                    ],
                )
                .await?,
            );
        }
        loop {
            let deleted = self
                .prune_cursor_batch(
                    session,
                    &prune_key,
                    SqlQuery {
                        sql: snapshots,
                        params: vec![
                            SqlParam::Int(PRUNE_BYTES),
                            SqlParam::Int(PRUNE_ROWS),
                            SqlParam::Bytes(&snap_start),
                            SqlParam::Bytes(&snap_end),
                            SqlParam::Int(key),
                        ],
                    },
                    SqlQuery {
                        sql: advance_templates,
                        params: vec![SqlParam::Int(key), SqlParam::Bytes(&snap_end)],
                    },
                )
                .await?;
            templates_deleted = templates_deleted.saturating_add(deleted);
            if deleted == 0 {
                break;
            }
        }
        let root_deleted = self
            .prune_count(
                session,
                &prune_key,
                &[
                    SqlQuery {
                        sql: prune_root,
                        params: vec![
                            SqlParam::Int(key),
                            SqlParam::Text(id),
                            SqlParam::Int(SPAN),
                            SqlParam::Bytes(&snap_end),
                        ],
                    },
                    SqlQuery {
                        sql: CHANGES,
                        params: Vec::new(),
                    },
                    SqlQuery {
                        sql: DROP_PRUNE_CURSORS,
                        params: vec![SqlParam::Int(key)],
                    },
                ],
            )
            .await?
            > 0;

        Ok(PruneOutcome {
            deleted: root_deleted
                || spill_deleted > 0
                || gates_deleted > 0
                || templates_deleted > 0,
        })
    }
}
