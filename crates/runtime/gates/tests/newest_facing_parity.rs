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
use nanocode_sync::Atom;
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

type RecordedQuery = (&'static str, Vec<String>);

struct TextSql {
    sql: Arc<Sqlite>,
    newest_facing: Atom<Vec<RecordedQuery>>,
}

impl TextSql {
    fn new(sql: Arc<Sqlite>) -> Self {
        Self {
            sql,
            newest_facing: Atom::default(),
        }
    }
}

impl Sql for TextSql {
    fn transaction<'a>(
        &'a self,
        operation: &'static str,
        statements: &'a [SqlStatement<'a>],
    ) -> StoreFuture<'a, Result<Vec<Vec<SqlRow>>, StoreError>> {
        self.sql.transaction(operation, statements)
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
        if operation == "mws_newest_facing" {
            self.newest_facing.update(|queries| {
                queries.extend(statements.iter().map(|statement| {
                    let params = statement.params.iter().map(|param| (*param).to_owned());
                    (statement.sql, params.collect())
                }));
            });
        }
        self.sql.run(access, operation, statements)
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
                SqlGates::sole(Arc::new(TextSql::new(sql)))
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
        let recorder = Arc::new(TextSql::new(Arc::clone(&sql)));
        let store = SqlGates::sole(Arc::clone(&recorder)).await.expect("sole");
        let malformed =
            b"{\"attributes\":{},\"updated_at_ms\":2,\"value\":\"{}\",\"title\":\"\xff\"}";
        store
            .put_record(&Session::new("bad"), malformed)
            .await
            .unwrap();
        assert!(store.newest_facing().await.unwrap().is_none());

        let queries = recorder.newest_facing.get();
        assert_eq!(queries.len(), 2, "{queries:?}");
        for (query, params) in queries.iter() {
            let rows = sql
                .run(
                    SqlAccess::Read,
                    "eqp",
                    &[SqlStatement {
                        sql: format!("EXPLAIN QUERY PLAN {query}").leak(),
                        params: params.iter().map(String::as_str).collect(),
                    }],
                )
                .await
                .unwrap();
            let details: Vec<&str> = rows[0]
                .iter()
                .filter_map(|row| row.get(3).and_then(Option::as_deref))
                .collect();
            assert!(
                details.iter().any(|d| d.contains("USING INDEX mws_facing")),
                "{query} did not use mws_facing: {details:?}"
            );
            assert!(
                !details.iter().any(|d| d.contains("TEMP B-TREE")),
                "{query} used temp B-tree: {details:?}"
            );
        }

        db.close().await;
    });
}
