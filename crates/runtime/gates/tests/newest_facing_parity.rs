#![cfg(not(target_family = "wasm"))]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use nanocode_durability_core::{
    Fact, FactLogs, Input, InputKind, Sql, SqlAccess, SqlRow, SqlStatement, StateStore,
    StateSummary, StoreError, StoreFuture, Value,
};
use nanocode_gatelog::{
    AtRisk, ChunkKey, ChunkSink, Codec, Encoded, GateError, GateStore, Hash, Head, LiveSink,
    MemoryGates, Session, SqlGates, ThinkingRetention, Tip,
};
use nanocode_gates::{
    GateConfig, GateFacts, GateStateStore, Messages, Policy, SharedGates, Tools, Window,
};
use nanocode_store_sqlite::{Sqlite, Synchronous};
use nanocode_tool_host::effects::EffectClass;
use serde_json::json;

struct RecordsOnly(MemoryGates);

impl GateStore for RecordsOnly {
    fn keeps_records(&self) -> bool {
        true
    }

    fn put_record<'a>(
        &'a self,
        session: &'a Session,
        body: &'a [u8],
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.0.put_record(session, body)
    }

    fn records(&self) -> StoreFuture<'_, Result<Vec<(String, Vec<u8>)>, StoreError>> {
        self.0.records()
    }

    fn claim<'a>(&'a self, session: &'a Session) -> StoreFuture<'a, Result<Head, StoreError>> {
        self.0.claim(session)
    }

    fn tip<'a>(&'a self, session: &'a Session) -> StoreFuture<'a, Result<Option<Tip>, StoreError>> {
        self.0.tip(session)
    }

    fn append<'a>(
        &'a self,
        session: &'a Session,
        expected: Head,
        gate: &'a Encoded,
    ) -> StoreFuture<'a, Result<Head, GateError>> {
        self.0.append(session, expected, gate)
    }

    fn live<'a>(
        &'a self,
        session: &'a Session,
        sink: &'a mut dyn LiveSink,
    ) -> StoreFuture<'a, Result<Head, StoreError>> {
        self.0.live(session, sink)
    }

    fn chunks<'a>(
        &'a self,
        session: &'a Session,
        keys: &'a [ChunkKey],
        sink: &'a mut dyn ChunkSink,
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.0.chunks(session, keys, sink)
    }

    fn template<'a>(
        &'a self,
        key: &'a Hash,
    ) -> StoreFuture<'a, Result<Option<Vec<u8>>, StoreError>> {
        self.0.template(key)
    }

    fn put_template<'a>(
        &'a self,
        key: &'a Hash,
        body: &'a [u8],
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.0.put_template(key, body)
    }
}

struct TextSql(Arc<Sqlite>);

impl Sql for TextSql {
    fn transaction<'a>(
        &'a self,
        operation: &'static str,
        statements: &'a [SqlStatement<'a>],
    ) -> StoreFuture<'a, Result<Vec<Vec<SqlRow>>, StoreError>> {
        self.0.transaction(operation, statements)
    }

    fn call_bound(&self) -> Option<Duration> {
        None
    }

    fn run<'a>(
        &'a self,
        access: SqlAccess,
        operation: &'static str,
        statements: &'a [SqlStatement<'a>],
    ) -> StoreFuture<'a, Result<Vec<Vec<SqlRow>>, StoreError>> {
        self.0.run(access, operation, statements)
    }
}

struct EmptyTools;

impl Tools for EmptyTools {
    fn effect(&self, _: &str) -> EffectClass {
        EffectClass::None
    }
}

struct TempDb {
    path: PathBuf,
    sql: Option<Arc<Sqlite>>,
}

impl TempDb {
    fn open(tag: &str) -> (Self, Arc<Sqlite>) {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "nanocode-newest-facing-{tag}-{}-{id}.db",
            std::process::id()
        ));
        let sql = Arc::new(Sqlite::open(&path, Synchronous::Normal).expect("open sqlite"));
        (
            Self {
                path,
                sql: Some(Arc::clone(&sql)),
            },
            sql,
        )
    }

    async fn close(mut self) {
        if let Some(sql) = self.sql.take() {
            sql.close().await.expect("close sqlite");
        }
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_file(self.path.with_extension("db-wal"));
        let _ = std::fs::remove_file(self.path.with_extension("db-shm"));
    }
}

fn open_gates(store: SharedGates) -> (Arc<GateFacts>, GateStateStore) {
    let facts = Arc::new(GateFacts::new(GateConfig {
        store,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: AtRisk { max: None },
            seen: Window::Turns(8),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(Messages::new(vec![])),
        tools: Arc::new(EmptyTools),
        workspace: None,
    }));
    let state = GateStateStore::new(Arc::clone(&facts));
    (facts, state)
}

fn summary(at: u64) -> StateSummary {
    StateSummary {
        updated_at_ms: at,
        value: format!("{{\"updated_at_ms\":{at}}}"),
        scope: Some("test".into()),
        ..Default::default()
    }
}

async fn touch(facts: &GateFacts, id: &str, text: &str) -> Result<u64, StoreError> {
    let raw = |value| Value::Inline(serde_json::value::to_raw_value(&value).unwrap());
    let item = Fact::Input(Input {
        turn: text.into(),
        kind: InputKind::Prompt,
        value: raw(json!({"text": text})),
        metadata: raw(json!({})),
        hand: None,
        first: None,
        session_id: None,
        item_id: None,
    });
    facts
        .log(id)
        .append_at_tip(Box::new(move |_, sink| sink.append(item)))
        .await
}

async fn make_store(tag: &str, mode: &str) -> (SharedGates, Option<TempDb>) {
    match mode {
        "mem" => (Arc::new(MemoryGates::new()), None),
        "default" => (Arc::new(RecordsOnly(MemoryGates::new())), None),
        "binary" => {
            let (db, sql) = TempDb::open(&format!("{tag}-binary"));
            let store: SharedGates = Arc::new(SqlGates::sole(sql).await.expect("sole binary"));
            (store, Some(db))
        }
        "hex" => {
            let (db, sql) = TempDb::open(&format!("{tag}-hex"));
            let store: SharedGates = Arc::new(
                SqlGates::sole(Arc::new(TextSql(sql)))
                    .await
                    .expect("sole hex"),
            );
            (store, Some(db))
        }
        _ => unreachable!(),
    }
}

fn runtime() -> nanocode_executor::Runtime {
    nanocode_executor::Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("runtime")
}

#[test]
fn newest_facing_candidate_parity() {
    runtime().block_on(async {
        let invalid_utf8 =
            b"{\"attributes\":{},\"updated_at_ms\":2,\"value\":\"{}\",\"title\":\"\xff\"}";
        let surrogate_key =
            br#"{"attributes":{"origin":"root","\udc00":"x"},"updated_at_ms":2,"value":"{}"}"#;
        let wrong_type = br#"{"attributes":{},"updated_at_ms":2,"value":"{}","title":false}"#;

        let cases: [(&str, &[u8], &str, bool); 3] = [
            ("invalid-utf8", invalid_utf8, "good", true),
            ("surrogate-key", surrogate_key, "good", true),
            ("wrong-type-control", wrong_type, "bad", false),
        ];

        for (label, raw, expected_winner, expect_touch_ok) in cases {
            for mode in ["binary", "hex", "mem", "default"] {
                let (store, db) = make_store(label, mode).await;
                let good = Session::new("good");
                let bad = Session::new("bad");
                store
                    .put_record(&good, &serde_json::to_vec(&summary(1)).unwrap())
                    .await
                    .unwrap();
                store.put_record(&bad, raw).await.unwrap();
                assert_eq!(store.record(&bad).await.unwrap().unwrap(), raw);

                let (facts, mut state) = open_gates(Arc::clone(&store));
                assert!(
                    state.read_summary("bad").await.is_err(),
                    "{label} {mode}: bad summary must fail decode"
                );
                let winner = store
                    .newest_facing()
                    .await
                    .unwrap()
                    .expect("expected a facing winner")
                    .0;
                assert_eq!(winner, expected_winner, "{label} {mode}: winner mismatch");

                let log = facts.log("good");
                log.task().await.unwrap();
                let reader = facts.scoped("good", true);
                assert!(reader.replay().await.unwrap().facts.is_empty());

                let result = touch(&facts, "good", "FIRST").await;
                let replay = reader.replay().await.unwrap();
                let accepted = replay
                    .facts
                    .iter()
                    .filter(|(_, fact)| matches!(fact, Fact::Input(input) if input.turn == "FIRST"))
                    .count();
                let preview =
                    StateSummary::from_record(&store.record(&good).await.unwrap().unwrap())
                        .unwrap()
                        .unwrap()
                        .preview;

                assert_eq!(accepted, 1, "{label} {mode}: accepted FIRST count");
                assert_eq!(log.last(), 1, "{label} {mode}: tip");
                if expect_touch_ok {
                    assert_eq!(result.unwrap(), 1, "{label} {mode}: touch ok");
                    assert_eq!(preview.as_deref(), Some("FIRST"), "{label} {mode}: preview");
                } else {
                    assert!(
                        result.is_err(),
                        "{label} {mode}: touch must propagate decode error"
                    );
                    assert_eq!(preview, None, "{label} {mode}: preview must stay None");
                }

                if let Some(db) = db {
                    db.close().await;
                }
            }
        }
    });
}

#[test]
fn newest_facing_cursor_skips_runs_of_malformed_rows() {
    runtime().block_on(async {
        let malformed = |at: u64, kind: usize| -> Vec<u8> {
            if kind.is_multiple_of(2) {
                let mut bytes = format!(
                    "{{\"attributes\":{{}},\"updated_at_ms\":{at},\"value\":\"{{}}\",\"title\":\""
                )
                .into_bytes();
                bytes.push(0xff);
                bytes.extend_from_slice(b"\"}");
                bytes
            } else {
                format!(
                    "{{\"attributes\":{{\"origin\":\"root\",\"\\udc00\":\"x\"}},\"updated_at_ms\":{at},\"value\":\"{{}}\"}}"
                )
                .into_bytes()
            }
        };

        for mode in ["binary", "hex", "mem", "default"] {
            let (store, db) = make_store("cursor-run", mode).await;
            for i in 0..8_usize {
                let id = Session::new(format!("bad-100-{i:02}"));
                store.put_record(&id, &malformed(100, i)).await.unwrap();
            }
            for i in 0..10_usize {
                let id = Session::new(format!("bad-10-{i:02}"));
                store.put_record(&id, &malformed(10, i)).await.unwrap();
            }
            for i in 0..4_usize {
                let id = Session::new(format!("bad-09-a-{i:02}"));
                store.put_record(&id, &malformed(9, i)).await.unwrap();
            }
            let good = Session::new("good-09-m");
            store
                .put_record(&good, &serde_json::to_vec(&summary(9)).unwrap())
                .await
                .unwrap();
            let older = Session::new("older-08");
            store
                .put_record(&older, &serde_json::to_vec(&summary(8)).unwrap())
                .await
                .unwrap();

            let winner = store
                .newest_facing()
                .await
                .unwrap()
                .expect("expected valid winner after 22 malformed rows");
            assert_eq!(winner.0, "good-09-m", "{mode}: winner mismatch");

            if let Some(db) = db {
                db.close().await;
            }
        }

        for mode in ["binary", "hex"] {
            let (store, db) = make_store("cursor-all-bad", mode).await;
            for i in 0..20_usize {
                let id = Session::new(format!("only-bad-{i:02}"));
                store
                    .put_record(&id, &malformed(1000 - (i as u64 / 3), i))
                    .await
                    .unwrap();
            }
            assert!(
                store.newest_facing().await.unwrap().is_none(),
                "{mode}: all-malformed store must return None"
            );
            if let Some(db) = db {
                db.close().await;
            }
        }
    });
}

#[test]
fn newest_facing_queries_use_mws_facing_index() {
    runtime().block_on(async {
        let (db, sql) = TempDb::open("eqp");
        let _store = SqlGates::sole(Arc::clone(&sql)).await.expect("sole");
        macro_rules! facing_where {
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
        const INITIAL_BIN: &str = concat!(
            "EXPLAIN QUERY PLAN SELECT digest, body, body||''->'updated_at_ms' FROM mws_template WHERE ",
            facing_where!(),
            " ORDER BY ",
            facing_order!(),
            " LIMIT 1"
        );
        const CURSOR_BIN: &str = concat!(
            "EXPLAIN QUERY PLAN SELECT digest, body, body||''->'updated_at_ms' FROM mws_template WHERE ",
            facing_where!(),
            " AND length(body||''->'updated_at_ms')<=length(?1)",
            " AND (length(body||''->'updated_at_ms')<length(?1)",
            " OR body||''->'updated_at_ms'<?1",
            " OR (body||''->'updated_at_ms'=?1 AND digest>?2)) ORDER BY ",
            facing_order!(),
            " LIMIT 16"
        );
        const CURSOR_HEX: &str = concat!(
            "EXPLAIN QUERY PLAN SELECT hex(digest), hex(body), body||''->'updated_at_ms' FROM mws_template WHERE ",
            facing_where!(),
            " AND length(body||''->'updated_at_ms')<=length(?1)",
            " AND (length(body||''->'updated_at_ms')<length(?1)",
            " OR body||''->'updated_at_ms'<?1",
            " OR (body||''->'updated_at_ms'=?1 AND digest>unhex(?2))) ORDER BY ",
            facing_order!(),
            " LIMIT 16"
        );

        let version = sql
            .run(
                SqlAccess::Read,
                "sqlite_version",
                &[SqlStatement {
                    sql: "SELECT sqlite_version()",
                    params: Vec::new(),
                }],
            )
            .await
            .unwrap();
        println!("SQLite {}", version[0][0][0].as_deref().unwrap_or("?"));

        for (label, query, params) in [
            ("initial_bin", INITIAL_BIN, Vec::<&str>::new()),
            ("cursor_bin", CURSOR_BIN, vec!["1050", "616263"]),
            ("cursor_hex", CURSOR_HEX, vec!["1050", "616263"]),
        ] {
            let rows = sql
                .run(
                    SqlAccess::Read,
                    "eqp",
                    &[SqlStatement { sql: query, params }],
                )
                .await
                .unwrap();
            let details: Vec<&str> = rows[0]
                .iter()
                .filter_map(|row| row.get(3).and_then(Option::as_deref))
                .collect();
            println!("EQP {label}: {details:?}");
            assert!(
                details.iter().any(|d| d.contains("USING INDEX mws_facing")),
                "{label} did not use mws_facing: {details:?}"
            );
            assert!(
                !details.iter().any(|d| d.contains("TEMP B-TREE")),
                "{label} used temp B-tree: {details:?}"
            );
        }

        db.close().await;
    });
}
