#![cfg(not(target_family = "wasm"))]

use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use nanocode_durability_core::{Sql, SqlAccess, SqlStatement, StoreError};
use nanocode_gatelog::{
    ChunkRow, Codec, Content, Entry, GateError, GateStore, Header, InputClass, Kind, SQLITE_SPAN,
    Session, SnapshotBytes, SnapshotRows, SqlGates, encode, fork_cut_key, hash,
};
use nanocode_store_sqlite::{CommitState, Sqlite, Synchronous};
use nanocode_sync::block_on;

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "nanocode-stage3a-{label}-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn encode_gate(session: &Session, seq: u64, payload: &[u8]) -> nanocode_gatelog::Encoded {
    let header = Header {
        kind: Kind::Reply,
        epoch: 1,
        seq,
        turn: seq,
    };
    let entry = Entry::Input {
        class: InputClass::Prompt,
        id: [seq as u8; 16],
        content: Content::Inline(payload.to_vec()),
    };
    encode(session.key(), header, &[entry], Vec::new(), Codec::Plain).expect("encode gate")
}

fn encode_chunked_gate(
    session: &Session,
    seq: u64,
    payload: Vec<u8>,
    chunk: Vec<u8>,
) -> nanocode_gatelog::Encoded {
    let header = Header {
        kind: Kind::Reply,
        epoch: 1,
        seq,
        turn: seq,
    };
    let entry = Entry::Input {
        class: InputClass::Prompt,
        id: [seq as u8; 16],
        content: Content::Inline(payload),
    };
    let digest = hash(&chunk);
    encode(
        session.key(),
        header,
        &[entry],
        vec![ChunkRow {
            hash: digest,
            body: chunk,
        }],
        Codec::Plain,
    )
    .expect("encode chunked gate")
}

fn count_rows(path: &Path, sql: &str) -> i64 {
    let conn = rusqlite::Connection::open(path).expect("open inspect connection");
    conn.query_row(sql, [], |row| row.get(0))
        .expect("count rows")
}

#[test]
fn prune_session_without_spill_preserves_other_sessions_and_shared_templates_and_evicts_caches() {
    block_on(async {
        let dir = TempDir::new("prune-no-spill");
        let db_path = dir.join("gates.sqlite");
        let db = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open sqlite"));
        let store = SqlGates::sole(Arc::clone(&db)).await.expect("sole store");

        let keep = Session::new("session-target-2");
        let target = Session::new("session-target");

        let keep_head = store.claim(&keep).await.expect("claim keep");
        store
            .append(&keep, keep_head, &encode_gate(&keep, 1, b"keep-gate-1"))
            .await
            .expect("append keep gate");
        store
            .put_record(&keep, b"{\"id\":\"session-keep\"}")
            .await
            .expect("put keep record");
        store
            .put_cells(&keep, b"keep-cells")
            .await
            .expect("put keep cells");
        let keep_snap_rows = [(
            b"\x00k".to_vec(),
            SnapshotBytes::from_vec(b"keep-row".to_vec()),
        )];
        store
            .put_snapshot_rows(
                &keep,
                SnapshotRows {
                    head: b"keep-snap",
                    rows: &keep_snap_rows,
                    dropped: &[],
                    cleared: false,
                },
            )
            .await
            .expect("put keep snapshot rows");

        let target_head = store.claim(&target).await.expect("claim target");
        let g1 = encode_gate(&target, 1, b"target-gate-1");
        let g2 = encode_gate(&target, 2, b"target-gate-2");
        let head_after_1 = store
            .append(&target, target_head, &g1)
            .await
            .expect("append target g1");
        store
            .append(&target, head_after_1, &g2)
            .await
            .expect("append target g2");
        store
            .put_record(&target, b"{\"id\":\"session-target\"}")
            .await
            .expect("put target record");
        store
            .put_cells(&target, b"target-cells")
            .await
            .expect("put target cells");
        let snap_rows = [
            (
                b"\x00a".to_vec(),
                SnapshotBytes::from_vec(b"row-a".to_vec()),
            ),
            (
                b"\x00b".to_vec(),
                SnapshotBytes::from_vec(b"row-b".to_vec()),
            ),
        ];
        store
            .put_snapshot_rows(
                &target,
                SnapshotRows {
                    head: b"target-snap-head",
                    rows: &snap_rows,
                    dropped: &[],
                    cleared: false,
                },
            )
            .await
            .expect("put target snapshot rows");

        let keep_fork_key = String::from_utf8(fork_cut_key(keep.id())).expect("utf8");
        let target_fork_key = String::from_utf8(fork_cut_key(target.id())).expect("utf8");
        db.run(
            SqlAccess::Write,
            "seed fork cuts",
            &[
                SqlStatement {
                    sql: "INSERT INTO mws_template(digest, body) VALUES (CAST(?1 AS BLOB), CAST(?2 AS BLOB))",
                    params: vec![&keep_fork_key, "keep-cut"],
                },
                SqlStatement {
                    sql: "INSERT INTO mws_template(digest, body) VALUES (CAST(?1 AS BLOB), CAST(?2 AS BLOB))",
                    params: vec![&target_fork_key, "target-cut"],
                },
            ],
        )
        .await
        .expect("seed fork cuts");

        let shared_body = b"shared-content-chunk-template";
        let shared_digest = hash(shared_body);
        store
            .put_template(&shared_digest, shared_body)
            .await
            .expect("put shared template");

        assert_eq!(
            count_rows(
                &db_path,
                "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='mws_spill'"
            ),
            0
        );

        let outcome = store.prune_session(&target).await.expect("prune target");
        assert!(outcome.deleted);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_gate"), 1);

        assert!(store.tip(&target).await.expect("tip target").is_none());
        assert!(
            store
                .record(&target)
                .await
                .expect("record target")
                .is_none()
        );
        assert!(store.cells(&target).await.expect("cells target").is_none());
        assert!(
            store
                .snapshot(&target)
                .await
                .expect("snap target")
                .is_none()
        );
        assert_eq!(
            count_rows(
                &db_path,
                "SELECT count(*) FROM mws_root WHERE id = 'session-target'"
            ),
            0
        );
        assert_eq!(
            count_rows(
                &db_path,
                "SELECT count(*) FROM mws_template WHERE digest = CAST(x'006e616e6f636f64652d666f726b2d6375740073657373696f6e2d746172676574' AS BLOB)"
            ),
            0
        );

        assert_eq!(
            store
                .tip(&keep)
                .await
                .expect("tip keep")
                .map(|t| t.head.last),
            Some(1)
        );
        assert_eq!(
            store.record(&keep).await.expect("record keep").as_deref(),
            Some(b"{\"id\":\"session-keep\"}".as_slice())
        );
        assert_eq!(
            store.cells(&keep).await.expect("cells keep").as_deref(),
            Some(b"keep-cells".as_slice())
        );
        assert_eq!(
            store.snapshot(&keep).await.expect("snap keep").as_deref(),
            Some(b"keep-snap".as_slice())
        );
        assert_eq!(
            store
                .template(&shared_digest)
                .await
                .expect("read shared template")
                .as_deref(),
            Some(shared_body.as_slice())
        );

        let missing = store
            .prune_session(&Session::new("never-existed"))
            .await
            .expect("prune missing");
        assert!(!missing.deleted);

        let templates = count_rows(&db_path, "SELECT count(*) FROM mws_template");
        let orphan = Session::new("orphan-templates-only");
        store
            .put_record(&orphan, b"{\"id\":\"orphan\"}")
            .await
            .expect("put orphan record");
        let orphan_fork = String::from_utf8(fork_cut_key(orphan.id())).expect("utf8");
        db.run(
            SqlAccess::Write,
            "seed orphan fork cut",
            &[SqlStatement {
                sql: "INSERT INTO mws_template(digest, body) VALUES (CAST(?1 AS BLOB), CAST(?2 AS BLOB))",
                params: vec![&orphan_fork, "orphan-cut"],
            }],
        )
        .await
        .expect("seed orphan fork");
        let orphan_out = store.prune_session(&orphan).await.expect("prune orphan");
        assert!(orphan_out.deleted);
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_template"),
            templates
        );

        let reused = Session::new("session-reused");
        let reused_head = store.claim(&reused).await.expect("claim reused");
        assert_eq!(reused_head.last, 0);
        store
            .append(
                &reused,
                reused_head,
                &encode_gate(&reused, 1, b"reused-gate-1"),
            )
            .await
            .expect("append on reused slot");

        let reenrolled_head = store.claim(&target).await.expect("re-claim target");
        assert_eq!(reenrolled_head.last, 0);
        store
            .append(
                &target,
                reenrolled_head,
                &encode_gate(&target, 1, b"target-again"),
            )
            .await
            .expect("append on re-claimed target");

        db.close().await.expect("close db");
    });
}

#[test]
fn prune_session_with_spill_removes_target_spills_after_reopen() {
    block_on(async {
        let dir = TempDir::new("prune-with-spill");
        let db_path = dir.join("gates.sqlite");
        let keep = Session::new("spill-keep");
        let target = Session::new("spill-target");

        {
            let db = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open sqlite"));
            let store = SqlGates::sole(Arc::clone(&db)).await.expect("sole store");

            let kh = store.claim(&keep).await.expect("claim keep");
            store
                .append(&keep, kh, &encode_gate(&keep, 1, b"keep-1"))
                .await
                .expect("append keep");

            let th = store.claim(&target).await.expect("claim target");
            store
                .append(&target, th, &encode_gate(&target, 1, b"target-1"))
                .await
                .expect("append target");

            db.run(
                SqlAccess::Schema,
                "create spill table",
                &[SqlStatement {
                    sql: "CREATE TABLE IF NOT EXISTS mws_spill (gate INTEGER NOT NULL, piece INTEGER NOT NULL, body BLOB NOT NULL, PRIMARY KEY (gate, piece)) WITHOUT ROWID",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("create mws_spill");

            let keep_slot: i64 = {
                let conn = rusqlite::Connection::open(&db_path).expect("open");
                conn.query_row(
                    "SELECT slot FROM mws_root WHERE id = 'spill-keep'",
                    [],
                    |r| r.get(0),
                )
                .expect("keep slot")
            };
            let target_slot: i64 = {
                let conn = rusqlite::Connection::open(&db_path).expect("open");
                conn.query_row(
                    "SELECT slot FROM mws_root WHERE id = 'spill-target'",
                    [],
                    |r| r.get(0),
                )
                .expect("target slot")
            };

            let keep_gate = (keep_slot * SQLITE_SPAN + 1).to_string();
            let target_gate = (target_slot * SQLITE_SPAN + 1).to_string();
            db.run(
                SqlAccess::Write,
                "seed spill rows",
                &[
                    SqlStatement {
                        sql: "INSERT INTO mws_spill(gate, piece, body) VALUES (CAST(?1 AS INTEGER), 0, x'aa')",
                        params: vec![&keep_gate],
                    },
                    SqlStatement {
                        sql: "INSERT INTO mws_spill(gate, piece, body) VALUES (CAST(?1 AS INTEGER), 0, x'bb')",
                        params: vec![&target_gate],
                    },
                    SqlStatement {
                        sql: "INSERT INTO mws_spill(gate, piece, body) VALUES (CAST(?1 AS INTEGER), 1, x'cc')",
                        params: vec![&target_gate],
                    },
                ],
            )
            .await
            .expect("seed spill rows");
            db.close().await.expect("close db");
        }

        let db = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("reopen sqlite"));
        let store = SqlGates::sole(Arc::clone(&db)).await.expect("reopen sole");

        let outcome = store.prune_session(&target).await.expect("prune target");
        assert!(outcome.deleted);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_gate"), 1);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_spill"), 1);
        assert_eq!(
            store
                .tip(&keep)
                .await
                .expect("tip keep")
                .map(|t| t.head.last),
            Some(1)
        );

        db.close().await.expect("close db");
    });
}

#[test]
fn incremental_vacuum_shrinks_fresh_db_and_rejects_active_txn() {
    block_on(async {
        let dir = TempDir::new("vacuum-fresh");
        let db_path = dir.join("gates.sqlite");
        let db = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open sqlite"));
        let store = SqlGates::sole(Arc::clone(&db)).await.expect("sole");

        let keep = Session::new("vac-keep");
        let kh = store.claim(&keep).await.expect("claim keep");
        store
            .append(&keep, kh, &encode_gate(&keep, 1, b"small-survivor"))
            .await
            .expect("append keep");

        let big = Session::new("vac-big");
        let mut head = store.claim(&big).await.expect("claim big");
        for seq in 1..=24u64 {
            let mut body = vec![(seq as u8).wrapping_mul(31); 8 * 1024];
            for (i, b) in body.iter_mut().enumerate() {
                *b ^= (i as u8).wrapping_mul(17);
            }
            let chunk = vec![(seq as u8).wrapping_mul(13); 8 * 1024];
            let encoded = encode_chunked_gate(&big, seq, body, chunk);
            head = store
                .append(&big, head, &encoded)
                .await
                .expect("append big gate");
        }

        db.run(
            SqlAccess::Autocommit,
            "baseline checkpoint",
            &[SqlStatement {
                sql: "PRAGMA wal_checkpoint(TRUNCATE)",
                params: Vec::new(),
            }],
        )
        .await
        .expect("baseline checkpoint");
        let size_before = std::fs::metadata(&db_path).expect("size before").len();

        let pruned = store.prune_session(&big).await.expect("prune big");
        assert!(pruned.deleted);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_gate"), 1);

        db.run(
            SqlAccess::Autocommit,
            "begin txn",
            &[SqlStatement {
                sql: "BEGIN IMMEDIATE",
                params: Vec::new(),
            }],
        )
        .await
        .expect("begin txn");
        assert!(db.incremental_vacuum(100).await.is_err());
        db.run(
            SqlAccess::Autocommit,
            "rollback txn",
            &[SqlStatement {
                sql: "ROLLBACK",
                params: Vec::new(),
            }],
        )
        .await
        .expect("rollback txn");

        let vac = db
            .incremental_vacuum(10_000)
            .await
            .expect("incremental vacuum");
        assert!(vac.pages_freed > 0, "expected freed pages, got {vac:?}");
        assert_eq!(vac.remaining_freelist, 0);

        let size_after = std::fs::metadata(&db_path).expect("size after").len();
        assert!(
            size_after < size_before,
            "expected on-disk DB shrinkage: before={size_before}, after={size_after}"
        );
        assert_eq!(
            store
                .tip(&keep)
                .await
                .expect("keep survives")
                .map(|t| t.head.last),
            Some(1)
        );

        db.close().await.expect("close db");
    });
}

#[test]
fn incremental_vacuum_is_clean_noop_on_legacy_auto_vacuum_none_db() {
    block_on(async {
        let dir = TempDir::new("vacuum-legacy");
        let db_path = dir.join("legacy.sqlite");
        {
            let conn = rusqlite::Connection::open(&db_path).expect("create legacy db");
            conn.execute_batch(
                "PRAGMA auto_vacuum = NONE;
                 PRAGMA journal_mode = WAL;
                 CREATE TABLE t (id INTEGER PRIMARY KEY, body BLOB);
                 INSERT INTO t VALUES (1, zeroblob(16384));
                 DELETE FROM t WHERE id = 1;",
            )
            .expect("init legacy db");
        }

        let db = Sqlite::open(&db_path, Synchronous::Full).expect("open legacy db");
        let vac = db
            .incremental_vacuum(100)
            .await
            .expect("legacy incremental_vacuum succeeds cleanly");
        assert_eq!(vac.pages_freed, 0);
        db.close().await.expect("close legacy db");
    });
}

fn pragma_i64(path: &Path, pragma: &str) -> i64 {
    let conn = rusqlite::Connection::open(path).expect("open inspect connection");
    conn.query_row(pragma, [], |row| row.get(0))
        .expect("query pragma")
}

fn pragma_string(path: &Path, pragma: &str) -> String {
    let conn = rusqlite::Connection::open(path).expect("open inspect connection");
    conn.query_row(pragma, [], |row| row.get(0))
        .expect("query pragma")
}

#[test]
fn fresh_db_uses_4096_byte_pages_and_vacuums_across_batches() {
    block_on(async {
        let dir = TempDir::new("fresh-4096");
        let db_path = dir.join("gates.sqlite");
        let db = Sqlite::open(&db_path, Synchronous::Full).expect("open fresh db");

        assert_eq!(pragma_i64(&db_path, "PRAGMA page_size"), 4096);
        assert_eq!(pragma_i64(&db_path, "PRAGMA auto_vacuum"), 2);
        assert_eq!(pragma_string(&db_path, "PRAGMA journal_mode"), "wal");

        db.run(
            SqlAccess::Write,
            "seed 4096 churn",
            &[
                SqlStatement {
                    sql: "CREATE TABLE churn(id INTEGER PRIMARY KEY, body BLOB)",
                    params: Vec::new(),
                },
                SqlStatement {
                    sql: "INSERT INTO churn VALUES (1, zeroblob(524288))",
                    params: Vec::new(),
                },
                SqlStatement {
                    sql: "INSERT INTO churn VALUES (2, x'deadbeef')",
                    params: Vec::new(),
                },
            ],
        )
        .await
        .expect("seed");
        db.run(
            SqlAccess::Autocommit,
            "baseline checkpoint",
            &[SqlStatement {
                sql: "PRAGMA wal_checkpoint(TRUNCATE)",
                params: Vec::new(),
            }],
        )
        .await
        .expect("checkpoint");
        let size_before = std::fs::metadata(&db_path).expect("size before").len();

        db.run(
            SqlAccess::Write,
            "delete big row",
            &[SqlStatement {
                sql: "DELETE FROM churn WHERE id = 1",
                params: Vec::new(),
            }],
        )
        .await
        .expect("delete");

        let mut total_freed = 0;
        let mut batches = 0;
        loop {
            let out = db.incremental_vacuum(16).await.expect("vacuum batch");
            total_freed += out.pages_freed;
            batches += 1;
            if out.remaining_freelist == 0 {
                break;
            }
            assert!(out.pages_freed > 0, "vacuum stalled with {out:?}");
            assert!(batches < 64, "too many vacuum batches");
        }
        assert!(batches > 1, "expected multiple batches, got {batches}");
        assert!(
            total_freed >= 100,
            "expected >= 100 4 KiB pages freed, got {total_freed}"
        );

        let size_after = std::fs::metadata(&db_path).expect("size after").len();
        assert!(
            size_after < size_before,
            "expected 4096 B DB shrinkage: before={size_before}, after={size_after}"
        );
        assert_eq!(pragma_i64(&db_path, "PRAGMA page_size"), 4096);
        assert_eq!(pragma_string(&db_path, "PRAGMA integrity_check"), "ok");
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM churn"), 1);

        db.close().await.expect("close");
    });
}

#[test]
fn existing_512_byte_page_db_opens_and_vacuums_cleanly() {
    block_on(async {
        let dir = TempDir::new("legacy-512");
        let db_path = dir.join("gates.sqlite");
        {
            let conn = rusqlite::Connection::open(&db_path).expect("create 512 B db");
            conn.execute_batch(
                "PRAGMA page_size = 512;
                 PRAGMA auto_vacuum = INCREMENTAL;
                 PRAGMA journal_mode = WAL;
                 CREATE TABLE churn(id INTEGER PRIMARY KEY, body BLOB);
                 INSERT INTO churn VALUES (1, zeroblob(131072));
                 INSERT INTO churn VALUES (2, x'cafe');
                 PRAGMA wal_checkpoint(TRUNCATE);",
            )
            .expect("init 512 B db");
        }
        assert_eq!(pragma_i64(&db_path, "PRAGMA page_size"), 512);
        let size_before = std::fs::metadata(&db_path).expect("size before").len();

        let db = Sqlite::open(&db_path, Synchronous::Full).expect("open 512 B db");
        assert_eq!(pragma_i64(&db_path, "PRAGMA page_size"), 512);

        db.run(
            SqlAccess::Write,
            "delete big row",
            &[SqlStatement {
                sql: "DELETE FROM churn WHERE id = 1",
                params: Vec::new(),
            }],
        )
        .await
        .expect("delete");

        let first = db.incremental_vacuum(32).await.expect("first 512 B batch");
        assert_eq!(first.pages_freed, 32);
        assert!(first.remaining_freelist > 0);

        let rest = db
            .incremental_vacuum(10_000)
            .await
            .expect("drain 512 B freelist");
        assert!(rest.pages_freed > 0);
        assert_eq!(rest.remaining_freelist, 0);

        let size_after = std::fs::metadata(&db_path).expect("size after").len();
        assert!(
            size_after < size_before,
            "expected 512 B DB shrinkage: before={size_before}, after={size_after}"
        );
        assert_eq!(pragma_i64(&db_path, "PRAGMA page_size"), 512);
        assert_eq!(pragma_string(&db_path, "PRAGMA integrity_check"), "ok");
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM churn"), 1);

        db.close().await.expect("close");
    });
}

#[test]
fn prune_session_resumes_from_durable_cursor_after_interruption() {
    block_on(async {
        let dir = TempDir::new("prune-continuation");
        let db_path = dir.join("gates.sqlite");
        let db = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open sqlite"));
        let store = SqlGates::sole(Arc::clone(&db)).await.expect("sole store");
        let session = Session::new("bounded-prune");
        let mut head = store.claim(&session).await.expect("claim");
        for seq in 1..=40 {
            head = store
                .append(&session, head, &encode_gate(&session, seq, b"gate"))
                .await
                .expect("append");
        }
        store
            .put_record(&session, b"{\"id\":\"bounded-prune\"}")
            .await
            .expect("record");
        db.run(
            SqlAccess::Write,
            "interrupt after first batch",
            &[SqlStatement {
                sql: "CREATE TRIGGER stop_after_first_batch BEFORE DELETE ON mws_gate WHEN (SELECT count(*) FROM mws_gate) = 8 BEGIN SELECT RAISE(ABORT, 'interrupted'); END",
                params: Vec::new(),
            }],
        )
        .await
        .expect("create interrupt trigger");
        let interrupted = store.prune_session(&session).await;
        assert!(interrupted.is_err());
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_gate"), 8);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_root"), 1);
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_prune_cursor"),
            3
        );
        db.run(
            SqlAccess::Write,
            "drop interrupt trigger",
            &[SqlStatement {
                sql: "DROP TRIGGER stop_after_first_batch",
                params: Vec::new(),
            }],
        )
        .await
        .expect("drop trigger");
        assert!(matches!(
            store.forget(&session).await,
            Err(StoreError::NotCommitted(_))
        ));
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_gate"), 8);
        let resumed = store.prune_session(&session).await.expect("resume prune");
        assert!(resumed.deleted);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_gate"), 0);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_root"), 0);
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_prune_cursor"),
            0
        );
    });
}

#[test]
fn cross_process_writer_admission_is_typed() {
    if std::env::var_os("NANOCODE_CROSS_PROCESS_CHILD").is_some() {
        let path = PathBuf::from(std::env::var_os("NANOCODE_CROSS_PROCESS_DB").expect("db path"));
        block_on(async {
            let db = Sqlite::waiting(&path, Synchronous::Full, std::time::Duration::ZERO)
                .expect("open child sqlite");
            let error = db
                .run(
                    SqlAccess::Write,
                    "cross process write",
                    &[SqlStatement {
                        sql: "UPDATE progress SET value = 2",
                        params: Vec::new(),
                    }],
                )
                .await
                .expect_err("child write must not bypass the other process");
            assert!(
                matches!(error, StoreError::Backend(ref msg) if msg == "database is locked"),
                "unexpected lock error: {error:?}"
            );
            let pending = db.unresolved_pending();
            assert_eq!(pending.len(), 1);
            assert_eq!(pending[0].error_class, "busy");
            assert_eq!(pending[0].commit_state, CommitState::NotCommitted);
        });
        return;
    }
    let dir = TempDir::new("cross-process");
    let db_path = dir.join("gates.sqlite");
    let db = Sqlite::open(&db_path, Synchronous::Full).expect("open parent sqlite");
    block_on(db.run(
        SqlAccess::Write,
        "create progress",
        &[
            SqlStatement {
                sql: "CREATE TABLE progress(value INTEGER NOT NULL)",
                params: Vec::new(),
            },
            SqlStatement {
                sql: "INSERT INTO progress VALUES (1)",
                params: Vec::new(),
            },
        ],
    ))
    .expect("create progress");
    block_on(db.run(
        SqlAccess::Autocommit,
        "hold parent writer",
        &[
            SqlStatement {
                sql: "BEGIN IMMEDIATE",
                params: Vec::new(),
            },
            SqlStatement {
                sql: "UPDATE progress SET value = 3",
                params: Vec::new(),
            },
        ],
    ))
    .expect("hold parent writer");
    let output = Command::new(std::env::current_exe().expect("test executable"))
        .arg("--exact")
        .arg("cross_process_writer_admission_is_typed")
        .arg("--nocapture")
        .env("NANOCODE_CROSS_PROCESS_CHILD", "1")
        .env("NANOCODE_CROSS_PROCESS_DB", &db_path)
        .output()
        .expect("run child process");
    assert!(output.status.success());
    block_on(db.run(
        SqlAccess::Autocommit,
        "release parent writer",
        &[SqlStatement {
            sql: "COMMIT",
            params: Vec::new(),
        }],
    ))
    .expect("release parent writer");
    block_on(db.close()).expect("close parent sqlite");
}

#[test]
fn failed_gatelog_write_records_real_session_and_idempotency_identity() {
    block_on(async {
        let dir = TempDir::new("pending-identity");
        let db_path = dir.join("gates.sqlite");
        let holder = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open holder"));
        let store = SqlGates::sole(Arc::clone(&holder)).await.expect("sole");
        let session = Session::new("ident-session");
        let head = store.claim(&session).await.expect("claim");
        store
            .append(&session, head, &encode_gate(&session, 1, b"gate-1"))
            .await
            .expect("append 1");
        store
            .put_record(&session, br#"{"id":"ident-session"}"#)
            .await
            .expect("record");

        let contender = Arc::new(
            Sqlite::waiting(&db_path, Synchronous::Full, std::time::Duration::ZERO)
                .expect("open contender"),
        );
        let contender_store = SqlGates::sole(Arc::clone(&contender))
            .await
            .expect("sole contender");
        let head = contender_store
            .claim(&session)
            .await
            .expect("claim contender");

        holder
            .run(
                SqlAccess::Autocommit,
                "hold writer",
                &[
                    SqlStatement {
                        sql: "BEGIN IMMEDIATE",
                        params: Vec::new(),
                    },
                    SqlStatement {
                        sql: "UPDATE mws_root SET root = root WHERE 1 = 0",
                        params: Vec::new(),
                    },
                ],
            )
            .await
            .expect("begin hold");

        let first = contender_store
            .append(&session, head, &encode_gate(&session, 2, b"gate-2"))
            .await
            .expect_err("first busy append");
        assert!(matches!(first, GateError::Uncertain));

        let second = contender_store
            .append(&session, head, &encode_gate(&session, 2, b"gate-2"))
            .await
            .expect_err("second busy append");
        assert!(matches!(second, GateError::Uncertain));

        let unresolved = contender.unresolved_pending();
        assert_eq!(unresolved.len(), 2);
        for record in &unresolved {
            assert_eq!(record.database, "gates.sqlite");
            assert_eq!(record.operation, "mws_gate");
            assert_eq!(record.session, "ident-session");
            assert!(
                record
                    .idempotency_key
                    .starts_with("mws_gate:ident-session:2:"),
                "expected digest in gate idempotency key, got {}",
                record.idempotency_key
            );
            assert_ne!(record.attempt_id, record.idempotency_key);
            assert_eq!(record.commit_state, CommitState::NotCommitted);
            assert_eq!(record.error_class, "busy");
        }
        assert_ne!(unresolved[0].attempt_id, unresolved[1].attempt_id);

        holder
            .run(
                SqlAccess::Autocommit,
                "release holder",
                &[SqlStatement {
                    sql: "ROLLBACK",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("rollback hold");
        contender.close().await.expect("close contender");
        holder.close().await.expect("close holder");
    });
}

#[test]
fn open_recovers_pending_prune_and_verifies_receipt_before_marking_done() {
    block_on(async {
        let dir = TempDir::new("recover-prune");
        let db_path = dir.join("gates.sqlite");
        let holder = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open holder"));
        let store = SqlGates::sole(Arc::clone(&holder)).await.expect("sole");
        let small = Session::new("recover-small");
        let mut head = store.claim(&small).await.expect("claim small");
        for seq in 1..=5 {
            head = store
                .append(&small, head, &encode_gate(&small, seq, b"small"))
                .await
                .expect("append small");
        }
        store
            .put_record(&small, br#"{"id":"recover-small"}"#)
            .await
            .expect("record small");

        holder
            .run(
                SqlAccess::Autocommit,
                "hold writer",
                &[SqlStatement {
                    sql: "BEGIN IMMEDIATE",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("begin hold");

        let contender = Arc::new(
            Sqlite::waiting(&db_path, Synchronous::Full, std::time::Duration::ZERO)
                .expect("open contender"),
        );
        let contender_store = SqlGates::sole(Arc::clone(&contender))
            .await
            .expect("sole contender");
        let err = contender_store
            .prune_session(&small)
            .await
            .expect_err("busy prune");
        assert!(matches!(err, StoreError::Backend(ref msg) if msg == "database is locked"));

        let pending_before = contender.unresolved_pending();
        assert_eq!(pending_before.len(), 1);
        assert_eq!(pending_before[0].operation, "mws_prune_session");
        assert_eq!(pending_before[0].session, "recover-small");
        assert_eq!(
            pending_before[0].idempotency_key,
            "mws_prune_session:recover-small"
        );

        holder
            .run(
                SqlAccess::Autocommit,
                "release holder",
                &[SqlStatement {
                    sql: "ROLLBACK",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("rollback hold");
        contender.close().await.expect("close contender");
        holder.close().await.expect("close holder");

        let reopened = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("reopen"));
        assert!(reopened.pending_recovery().resolved.is_empty());
        assert_eq!(reopened.unresolved_pending().len(), 1);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_gate"), 5);
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_root WHERE root >= 0"),
            1
        );

        let reopened_store = SqlGates::sole(Arc::clone(&reopened))
            .await
            .expect("sole reopened");
        assert!(
            reopened_store
                .prune_session(&small)
                .await
                .expect("retry prune")
                .deleted
        );
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_gate"), 0);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_root"), 0);
        assert!(reopened.unresolved_pending().is_empty());
        reopened.close().await.expect("close reopened");

        let reopened_again = Sqlite::open(&db_path, Synchronous::Full).expect("second reopen");
        assert!(reopened_again.pending_recovery().resolved.is_empty());
        assert!(reopened_again.unresolved_pending().is_empty());
        reopened_again.close().await.expect("close second reopen");
    });
}

#[test]
fn open_surfaces_unresolved_entries_until_receipt_lands_in_gates_sqlite() {
    block_on(async {
        let dir = TempDir::new("surface-unresolved");
        let db_path = dir.join("gates.sqlite");
        let holder = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open holder"));
        let store = SqlGates::sole(Arc::clone(&holder)).await.expect("sole");
        let session = Session::new("unresolved-sess");
        let head = store.claim(&session).await.expect("claim");
        store
            .append(&session, head, &encode_gate(&session, 1, b"gate-1"))
            .await
            .expect("append 1");

        let contender = Arc::new(
            Sqlite::waiting(&db_path, Synchronous::Full, std::time::Duration::ZERO)
                .expect("open contender"),
        );
        let contender_store = SqlGates::sole(Arc::clone(&contender))
            .await
            .expect("sole contender");
        let head = contender_store
            .claim(&session)
            .await
            .expect("claim contender");

        holder
            .run(
                SqlAccess::Autocommit,
                "hold writer",
                &[SqlStatement {
                    sql: "BEGIN IMMEDIATE",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("begin hold");

        let err = contender_store
            .append(&session, head, &encode_gate(&session, 2, b"gate-2"))
            .await
            .expect_err("busy gate 2");
        assert!(matches!(err, GateError::Uncertain));

        holder
            .run(
                SqlAccess::Autocommit,
                "release holder",
                &[SqlStatement {
                    sql: "ROLLBACK",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("rollback hold");
        contender.close().await.expect("close contender");
        holder.close().await.expect("close holder");

        let reopened = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("reopen"));
        let unresolved = reopened.unresolved_pending();
        assert_eq!(unresolved.len(), 1);
        assert_eq!(unresolved[0].operation, "mws_gate");
        assert_eq!(unresolved[0].session, "unresolved-sess");
        assert!(
            unresolved[0]
                .idempotency_key
                .starts_with("mws_gate:unresolved-sess:2:"),
            "expected digest suffix, got {}",
            unresolved[0].idempotency_key
        );

        let reopened_store = SqlGates::sole(Arc::clone(&reopened))
            .await
            .expect("sole reopened");
        let head = reopened_store
            .claim(&session)
            .await
            .expect("claim reopened");
        reopened_store
            .append(&session, head, &encode_gate(&session, 2, b"gate-2"))
            .await
            .expect("append gate 2");
        assert!(reopened.unresolved_pending().is_empty());
        reopened.close().await.expect("close reopened");

        let final_open = Sqlite::open(&db_path, Synchronous::Full).expect("final reopen");
        assert!(final_open.unresolved_pending().is_empty());
        final_open.close().await.expect("close final");
    });
}

#[test]
fn pending_metadata_failure_returns_pending_metadata_unavailable() {
    block_on(async {
        let dir = TempDir::new("pending-unavailable");
        let db_path = dir.join("gates.sqlite");
        let pending_path = dir.join("gates.sqlite.pending");
        let holder = Sqlite::open(&db_path, Synchronous::Full).expect("open holder");
        holder
            .run(
                SqlAccess::Write,
                "seed table",
                &[SqlStatement {
                    sql: "CREATE TABLE t(v INTEGER NOT NULL)",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("seed");
        holder
            .run(
                SqlAccess::Autocommit,
                "hold writer",
                &[SqlStatement {
                    sql: "BEGIN IMMEDIATE",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("begin hold");

        let contender = Sqlite::waiting(&db_path, Synchronous::Full, std::time::Duration::ZERO)
            .expect("open contender");
        std::fs::create_dir(&pending_path).expect("block sidecar path with directory");

        let err = contender
            .run(
                SqlAccess::Write,
                "blocked write",
                &[SqlStatement {
                    sql: "INSERT INTO t VALUES (1)",
                    params: Vec::new(),
                }],
            )
            .await
            .expect_err("sidecar append failure must surface PendingMetadataUnavailable");
        assert!(matches!(err, StoreError::PendingMetadataUnavailable(_)));

        holder
            .run(
                SqlAccess::Autocommit,
                "release holder",
                &[SqlStatement {
                    sql: "ROLLBACK",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("rollback");
        contender.close().await.expect("close contender");
        holder.close().await.expect("close holder");

        let open_err = match Sqlite::open(&db_path, Synchronous::Full) {
            Ok(_) => panic!("open must fail when sidecar cannot be read"),
            Err(error) => error,
        };
        assert!(matches!(
            open_err,
            StoreError::PendingMetadataUnavailable(_)
        ));
    });
}

#[test]
fn open_keeps_interrupted_prune_pending_until_retried_to_completion() {
    block_on(async {
        let dir = TempDir::new("recover-bounded-prune");
        let db_path = dir.join("gates.sqlite");
        let db = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open db"));
        let store = SqlGates::sole(Arc::clone(&db)).await.expect("sole");
        let large = Session::new("recover-large");
        let mut head = store.claim(&large).await.expect("claim large");
        for seq in 1..=40 {
            head = store
                .append(&large, head, &encode_gate(&large, seq, b"large"))
                .await
                .expect("append large");
        }
        db.run(
            SqlAccess::Write,
            "interrupt after batch 1",
            &[SqlStatement {
                sql: "CREATE TRIGGER stop_large BEFORE DELETE ON mws_gate WHEN (SELECT count(*) FROM mws_gate) = 8 BEGIN SELECT RAISE(ABORT, 'stop'); END",
                params: Vec::new(),
            }],
        )
        .await
        .expect("install trigger");

        let err = store
            .prune_session(&large)
            .await
            .expect_err("interrupted prune");
        assert!(matches!(err, StoreError::Backend(_)));

        db.run(
            SqlAccess::Write,
            "drop interrupt",
            &[SqlStatement {
                sql: "DROP TRIGGER stop_large",
                params: Vec::new(),
            }],
        )
        .await
        .expect("drop trigger");
        db.close().await.expect("close db");

        let reopened = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("reopen"));
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_gate"), 8);
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_root WHERE root = -1"),
            1
        );
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_prune_cursor"),
            3
        );
        assert_eq!(reopened.unresolved_pending().len(), 1);

        let reopened_store = SqlGates::sole(Arc::clone(&reopened))
            .await
            .expect("sole reopened");
        let done = reopened_store
            .prune_session(&large)
            .await
            .expect("finish prune");
        assert!(done.deleted);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_gate"), 0);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_root"), 0);
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_prune_cursor"),
            0
        );
        assert!(reopened.unresolved_pending().is_empty());
        reopened.close().await.expect("close reopened");
    });
}

#[test]
fn prune_session_finishes_eighty_gates_across_bounded_transactions() {
    block_on(async {
        let dir = TempDir::new("prune-80-gates");
        let db_path = dir.join("gates.sqlite");
        let db = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open sqlite"));
        let store = SqlGates::sole(Arc::clone(&db)).await.expect("sole store");
        let session = Session::new("eighty-gates");
        let mut head = store.claim(&session).await.expect("claim");
        for seq in 1..=80 {
            head = store
                .append(&session, head, &encode_gate(&session, seq, b"gate-body"))
                .await
                .expect("append");
        }
        store
            .put_record(&session, br#"{"id":"eighty-gates"}"#)
            .await
            .expect("record");

        let warmup = Session::new("warmup-cursor-table");
        store.claim(&warmup).await.expect("claim warmup");
        store.prune_session(&warmup).await.expect("warmup prune");
        db.run(
            SqlAccess::Write,
            "install cursor step counter",
            &[
                SqlStatement {
                    sql: "CREATE TABLE prune_steps(n INTEGER NOT NULL)",
                    params: Vec::new(),
                },
                SqlStatement {
                    sql: "INSERT INTO prune_steps VALUES (0)",
                    params: Vec::new(),
                },
                SqlStatement {
                    sql: "CREATE TRIGGER count_gate_steps AFTER UPDATE OF last_gate ON mws_prune_cursor WHEN NEW.table_name = 'mws_gate' AND NEW.last_gate != OLD.last_gate BEGIN UPDATE prune_steps SET n = n + 1; END",
                    params: Vec::new(),
                },
            ],
        )
        .await
        .expect("install counter");

        let outcome = store.prune_session(&session).await.expect("single prune");
        assert!(outcome.deleted);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_gate"), 0);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_root"), 0);
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_prune_cursor"),
            0
        );
        let steps = count_rows(&db_path, "SELECT n FROM prune_steps");
        assert!(
            steps >= 3,
            "expected >= 3 bounded gate transactions, got {steps}"
        );

        let second = store.prune_session(&session).await.expect("second prune");
        assert!(!second.deleted);
        db.close().await.expect("close");
    });
}

#[test]
fn prune_session_finishes_eighty_templates_without_root() {
    block_on(async {
        let dir = TempDir::new("prune-80-templates");
        let db_path = dir.join("gates.sqlite");
        let db = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open sqlite"));
        let store = SqlGates::sole(Arc::clone(&db)).await.expect("sole store");
        let session = Session::new("eighty-templates-only");
        let rows: Vec<(Vec<u8>, SnapshotBytes)> = (0..80u32)
            .map(|i| {
                let mut key = vec![0u8];
                key.extend_from_slice(&i.to_be_bytes());
                (key, SnapshotBytes::from_vec(vec![b't'; 128]))
            })
            .collect();
        store
            .put_snapshot_rows(
                &session,
                SnapshotRows {
                    head: b"snap-head",
                    rows: &rows,
                    dropped: &[],
                    cleared: false,
                },
            )
            .await
            .expect("put 80 template rows");
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_root"), 0);
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_template"),
            81
        );

        let outcome = store.prune_session(&session).await.expect("single prune");
        assert!(outcome.deleted);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_template"), 0);
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_prune_cursor"),
            0
        );
        let second = store.prune_session(&session).await.expect("second prune");
        assert!(!second.deleted);
        db.close().await.expect("close");
    });
}

#[test]
fn open_does_not_replay_failed_prune_or_lock_live_session() {
    block_on(async {
        let dir = TempDir::new("no-replay-prune");
        let db_path = dir.join("gates.sqlite");
        let holder = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open holder"));
        let store = SqlGates::sole(Arc::clone(&holder)).await.expect("sole");
        let session = Session::new("live-session");
        let head = store.claim(&session).await.expect("claim");
        let head = store
            .append(&session, head, &encode_gate(&session, 1, b"gate-1"))
            .await
            .expect("append 1");
        store
            .put_record(&session, br#"{"id":"live-session"}"#)
            .await
            .expect("record");

        holder
            .run(
                SqlAccess::Autocommit,
                "hold writer",
                &[SqlStatement {
                    sql: "BEGIN IMMEDIATE",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("begin hold");

        let contender = Arc::new(
            Sqlite::waiting(&db_path, Synchronous::Full, std::time::Duration::ZERO)
                .expect("open contender"),
        );
        let contender_store = SqlGates::sole(Arc::clone(&contender))
            .await
            .expect("sole contender");
        let _err = contender_store
            .prune_session(&session)
            .await
            .expect_err("busy prune before reserve");

        holder
            .run(
                SqlAccess::Autocommit,
                "release holder",
                &[SqlStatement {
                    sql: "ROLLBACK",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("rollback hold");
        contender.close().await.expect("close contender");

        let _head2 = store
            .append(&session, head, &encode_gate(&session, 2, b"gate-2-new"))
            .await
            .expect("append new gate on live session");

        holder
            .run(
                SqlAccess::Autocommit,
                "hold writer during open",
                &[SqlStatement {
                    sql: "BEGIN IMMEDIATE",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("begin hold 2");

        let opened_under_contention =
            Sqlite::waiting(&db_path, Synchronous::Full, std::time::Duration::ZERO)
                .expect("open must not take BEGIN IMMEDIATE under write contention");

        holder
            .run(
                SqlAccess::Autocommit,
                "release holder 2",
                &[SqlStatement {
                    sql: "ROLLBACK",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("rollback hold 2");

        assert_eq!(
            count_rows(
                &db_path,
                "SELECT count(*) FROM mws_root WHERE id = 'live-session' AND root >= 0"
            ),
            1,
            "live root must remain root >= 0"
        );
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_gate"),
            2,
            "all committed gates must survive untouched"
        );
        opened_under_contention.close().await.expect("close opened");
        holder.close().await.expect("close holder");
    });
}

#[test]
fn gate_receipt_verification_rejects_different_payload_at_same_seq() {
    block_on(async {
        let dir = TempDir::new("gate-payload-digest");
        let db_path = dir.join("gates.sqlite");
        let holder = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open holder"));
        let store = SqlGates::sole(Arc::clone(&holder)).await.expect("sole");
        let session = Session::new("digest-sess");
        let head = store.claim(&session).await.expect("claim");
        let head = store
            .append(&session, head, &encode_gate(&session, 1, b"gate-1"))
            .await
            .expect("append 1");

        let contender = Arc::new(
            Sqlite::waiting(&db_path, Synchronous::Full, std::time::Duration::ZERO)
                .expect("open contender"),
        );
        let contender_store = SqlGates::sole(Arc::clone(&contender))
            .await
            .expect("sole contender");
        let c_head = contender_store
            .claim(&session)
            .await
            .expect("claim contender");

        holder
            .run(
                SqlAccess::Autocommit,
                "hold writer",
                &[SqlStatement {
                    sql: "BEGIN IMMEDIATE",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("begin hold");

        let err = contender_store
            .append(&session, c_head, &encode_gate(&session, 2, b"payload-A"))
            .await
            .expect_err("payload A fails busy");
        assert!(matches!(err, GateError::Uncertain));

        holder
            .run(
                SqlAccess::Autocommit,
                "release holder",
                &[SqlStatement {
                    sql: "ROLLBACK",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("rollback hold");
        contender.close().await.expect("close contender");

        store
            .append(&session, head, &encode_gate(&session, 2, b"payload-B"))
            .await
            .expect("payload B lands at seq 2");
        holder.close().await.expect("close holder");

        let reopened = Sqlite::open(&db_path, Synchronous::Full).expect("reopen");
        let unresolved = reopened.unresolved_pending();
        assert_eq!(
            unresolved.len(),
            1,
            "payload A must NOT be falsely resolved by payload B at seq 2"
        );
        assert_eq!(unresolved[0].operation, "mws_gate");
        reopened.close().await.expect("close reopened");
    });
}

#[test]
fn superseded_put_record_and_retried_generic_write_resolve_and_compact_sidecar() {
    block_on(async {
        let dir = TempDir::new("compact-superseded");
        let db_path = dir.join("gates.sqlite");
        let pending_path = dir.join("gates.sqlite.pending");
        let holder = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open holder"));
        let store = SqlGates::sole(Arc::clone(&holder)).await.expect("sole");
        let session = Session::new("superseded-sess");
        store.claim(&session).await.expect("claim");
        holder
            .run(
                SqlAccess::Write,
                "create kv",
                &[SqlStatement {
                    sql: "CREATE TABLE kv(k INTEGER PRIMARY KEY, v TEXT)",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("create kv");

        let contender = Arc::new(
            Sqlite::waiting(&db_path, Synchronous::Full, std::time::Duration::ZERO)
                .expect("open contender"),
        );
        let contender_store = SqlGates::sole(Arc::clone(&contender))
            .await
            .expect("sole contender");

        holder
            .run(
                SqlAccess::Autocommit,
                "hold writer",
                &[SqlStatement {
                    sql: "BEGIN IMMEDIATE",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("begin hold");

        let _ = contender
            .run(
                SqlAccess::Write,
                "generic_kv_write",
                &[SqlStatement {
                    sql: "INSERT OR REPLACE INTO kv VALUES (1, 'ok')",
                    params: Vec::new(),
                }],
            )
            .await
            .expect_err("generic write busy");
        let _ = contender_store
            .put_record(&session, br#"{"version":1}"#)
            .await
            .expect_err("put_record v1 busy");
        assert_eq!(contender.unresolved_pending().len(), 2);

        holder
            .run(
                SqlAccess::Autocommit,
                "release holder",
                &[SqlStatement {
                    sql: "ROLLBACK",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("rollback hold");

        contender
            .run(
                SqlAccess::Write,
                "generic_kv_write",
                &[SqlStatement {
                    sql: "INSERT OR REPLACE INTO kv VALUES (1, 'ok')",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("retry generic write succeeds");
        contender_store
            .put_record(&session, br#"{"version":2}"#)
            .await
            .expect("superseding put_record v2 succeeds");

        assert!(
            contender.unresolved_pending().is_empty(),
            "retried generic write and superseded put_record must resolve"
        );
        let compacted_len = std::fs::metadata(&pending_path)
            .map(|meta| meta.len())
            .unwrap_or(0);
        assert_eq!(
            compacted_len, 0,
            "sidecar must compact to empty when zero unresolved entries remain"
        );
        contender.close().await.expect("close contender");
        holder.close().await.expect("close holder");
    });
}

#[test]
fn open_recovers_past_torn_tail_and_compacts_partially_resolved_sidecar() {
    block_on(async {
        let dir = TempDir::new("open-torn-tail-and-compact");
        let db_path = dir.join("gates.sqlite");
        let pending_path = dir.join("gates.sqlite.pending");
        let holder = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open holder"));
        let store = SqlGates::sole(Arc::clone(&holder)).await.expect("sole");
        let s1 = Session::new("compact-s1");
        let s2 = Session::new("compact-s2");
        store.claim(&s1).await.expect("claim s1");
        store.claim(&s2).await.expect("claim s2");

        let contender = Arc::new(
            Sqlite::waiting(&db_path, Synchronous::Full, std::time::Duration::ZERO)
                .expect("open contender"),
        );
        let contender_store = SqlGates::sole(Arc::clone(&contender))
            .await
            .expect("sole contender");

        holder
            .run(
                SqlAccess::Autocommit,
                "hold writer",
                &[SqlStatement {
                    sql: "BEGIN IMMEDIATE",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("begin hold");

        let _ = contender_store
            .put_record(&s1, br#"{"id":"s1"}"#)
            .await
            .expect_err("s1 record busy");
        let _ = contender_store
            .put_record(&s2, br#"{"id":"s2"}"#)
            .await
            .expect_err("s2 record busy");

        holder
            .run(
                SqlAccess::Autocommit,
                "release holder",
                &[SqlStatement {
                    sql: "ROLLBACK",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("rollback hold");
        contender.close().await.expect("close contender");

        store
            .put_record(&s1, br#"{"id":"s1"}"#)
            .await
            .expect("commit s1 record");
        holder.close().await.expect("close holder");

        let mut bytes = std::fs::read(&pending_path).expect("read pending");
        let len_with_two = bytes.len();
        bytes.extend_from_within(..20);
        std::fs::write(&pending_path, &bytes).expect("append torn tail");

        let reopened = Sqlite::open(&db_path, Synchronous::Full)
            .expect("open must recover past torn trailing frame");
        assert_eq!(reopened.pending_recovery().resolved.len(), 1);
        assert_eq!(
            reopened.pending_recovery().resolved[0].session,
            "compact-s1"
        );
        assert_eq!(reopened.unresolved_pending().len(), 1);
        assert_eq!(reopened.unresolved_pending()[0].session, "compact-s2");
        let compacted_len = std::fs::metadata(&pending_path).expect("meta").len() as usize;
        assert!(
            compacted_len < len_with_two,
            "compacted sidecar ({compacted_len}) must shrink below pre-compaction size ({len_with_two})"
        );
        reopened.close().await.expect("close reopened");
    });
}

#[test]
fn prune_template_only_session_inserts_fence_row_and_blocks_claim_until_finished() {
    block_on(async {
        let dir = TempDir::new("prune-template-only-fence");
        let db_path = dir.join("gates.sqlite");
        let db = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open sqlite"));
        let store = SqlGates::sole(Arc::clone(&db)).await.expect("sole store");
        let session = Session::new("template-only-fence");

        let rows: Vec<(Vec<u8>, SnapshotBytes)> = (0..40u32)
            .map(|i| {
                let mut key = vec![0u8];
                key.extend_from_slice(&i.to_be_bytes());
                (key, SnapshotBytes::from_vec(vec![b'x'; 128]))
            })
            .collect();
        store
            .put_snapshot_rows(
                &session,
                SnapshotRows {
                    head: b"snap-head",
                    rows: &rows,
                    dropped: &[],
                    cleared: false,
                },
            )
            .await
            .expect("put template-only snapshot");
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_root"), 0);

        db.run(
            SqlAccess::Write,
            "interrupt template-only prune mid-way",
            &[SqlStatement {
                sql: "CREATE TRIGGER stop_template_only BEFORE DELETE ON mws_template WHEN (SELECT count(*) FROM mws_template) = 9 BEGIN SELECT RAISE(ABORT, 'stop'); END",
                params: Vec::new(),
            }],
        )
        .await
        .expect("create trigger");

        let interrupted = store.prune_session(&session).await;
        assert!(interrupted.is_err());
        assert_eq!(
            count_rows(
                &db_path,
                "SELECT count(*) FROM mws_root WHERE id = 'template-only-fence' AND root = -2"
            ),
            1,
            "template-only prune must insert -2 fence row"
        );
        assert!(
            store.claim(&session).await.is_err(),
            "claim must be refused while template-only prune fence row is active"
        );

        db.run(
            SqlAccess::Write,
            "drop trigger",
            &[SqlStatement {
                sql: "DROP TRIGGER stop_template_only",
                params: Vec::new(),
            }],
        )
        .await
        .expect("drop trigger");

        let done = store.prune_session(&session).await.expect("resume prune");
        assert!(done.deleted);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_template"), 0);
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_root"), 0);
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_prune_cursor"),
            0
        );
        assert_eq!(
            store.claim(&session).await.expect("claim after prune").last,
            0
        );
        db.close().await.expect("close");
    });
}

#[test]
fn resumed_prune_restarts_template_cursor_and_deletes_snapshots_written_during_interruption() {
    block_on(async {
        let dir = TempDir::new("prune-restart-template-cursor");
        let db_path = dir.join("gates.sqlite");
        let db = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open sqlite"));
        let store = SqlGates::sole(Arc::clone(&db)).await.expect("sole store");
        let session = Session::new("interrupted-snap-rewrite");
        store.claim(&session).await.expect("claim");

        let rows: Vec<(Vec<u8>, SnapshotBytes)> = (1..=40u32)
            .map(|i| {
                let mut key = vec![0u8];
                key.extend_from_slice(&i.to_be_bytes());
                (key, SnapshotBytes::from_vec(vec![b'a'; 128]))
            })
            .collect();
        store
            .put_snapshot_rows(
                &session,
                SnapshotRows {
                    head: b"snap-head",
                    rows: &rows,
                    dropped: &[],
                    cleared: false,
                },
            )
            .await
            .expect("put initial snapshots");

        db.run(
            SqlAccess::Write,
            "interrupt after first template batch",
            &[SqlStatement {
                sql: "CREATE TRIGGER stop_templates BEFORE DELETE ON mws_template WHEN (SELECT count(*) FROM mws_template) = 9 BEGIN SELECT RAISE(ABORT, 'stop'); END",
                params: Vec::new(),
            }],
        )
        .await
        .expect("create trigger");

        assert!(store.prune_session(&session).await.is_err());

        db.run(
            SqlAccess::Write,
            "drop trigger",
            &[SqlStatement {
                sql: "DROP TRIGGER stop_templates",
                params: Vec::new(),
            }],
        )
        .await
        .expect("drop trigger");

        let earlier_key = [(
            vec![0u8, 0, 0, 0, 0],
            SnapshotBytes::from_vec(b"late-snapshot-row".to_vec()),
        )];
        store
            .put_snapshot_rows(
                &session,
                SnapshotRows {
                    head: b"late-head",
                    rows: &earlier_key,
                    dropped: &[],
                    cleared: false,
                },
            )
            .await
            .expect("write snapshot during interruption");

        let resumed = store.prune_session(&session).await.expect("resume prune");
        assert!(resumed.deleted);
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_template"),
            0,
            "resumed prune must delete snapshots written earlier in the range during interruption"
        );
        assert_eq!(count_rows(&db_path, "SELECT count(*) FROM mws_root"), 0);
        assert_eq!(
            count_rows(&db_path, "SELECT count(*) FROM mws_prune_cursor"),
            0
        );
        db.close().await.expect("close");
    });
}

#[test]
fn compare_record_mismatch_noop_does_not_resolve_failed_put_record() {
    block_on(async {
        let dir = TempDir::new("compare-record-noop");
        let db_path = dir.join("gates.sqlite");
        let pending_path = dir.join("gates.sqlite.pending");
        let holder = Arc::new(Sqlite::open(&db_path, Synchronous::Full).expect("open holder"));
        let store = SqlGates::sole(Arc::clone(&holder)).await.expect("sole");
        let session = Session::new("cas-sess");
        store.claim(&session).await.expect("claim");
        store
            .put_record(&session, br#"{"v":0}"#)
            .await
            .expect("seed v0");

        let contender = Arc::new(
            Sqlite::waiting(&db_path, Synchronous::Full, std::time::Duration::ZERO)
                .expect("open contender"),
        );
        let contender_store = SqlGates::sole(Arc::clone(&contender))
            .await
            .expect("sole contender");

        holder
            .run(
                SqlAccess::Autocommit,
                "hold writer",
                &[SqlStatement {
                    sql: "BEGIN IMMEDIATE",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("begin hold");

        let _ = contender_store
            .put_record(&session, br#"{"v":1}"#)
            .await
            .expect_err("v1 busy");
        assert_eq!(contender.unresolved_pending().len(), 1);

        holder
            .run(
                SqlAccess::Autocommit,
                "release holder",
                &[SqlStatement {
                    sql: "ROLLBACK",
                    params: Vec::new(),
                }],
            )
            .await
            .expect("rollback hold");

        let swapped_diff = contender_store
            .compare_record(&session, Some(br#"{"v":999}"#), br#"{"v":2}"#)
            .await
            .expect("cas mismatch returns Ok(false)");
        assert!(!swapped_diff);
        assert_eq!(
            contender.unresolved_pending().len(),
            1,
            "compare_record Ok(false) with different body must not resolve failed put_record"
        );

        let swapped_same = contender_store
            .compare_record(&session, Some(br#"{"v":999}"#), br#"{"v":1}"#)
            .await
            .expect("cas mismatch with same body returns Ok(false)");
        assert!(!swapped_same);
        assert_eq!(
            contender.unresolved_pending().len(),
            1,
            "compare_record Ok(false) with same body must not resolve failed put_record"
        );

        let swapped_existing = contender_store
            .compare_record(&session, Some(br#"{"v":999}"#), br#"{"v":0}"#)
            .await
            .expect("cas mismatch with already-stored body returns Ok(false)");
        assert!(!swapped_existing);
        assert_eq!(
            contender.unresolved_pending().len(),
            1,
            "compare_record Ok(false) matching stored v0 must not resolve failed put_record"
        );
        assert!(
            std::fs::metadata(&pending_path).expect("meta").len() > 0,
            "pending sidecar must not be compacted away on no-op compare_record"
        );

        let swapped_ok = contender_store
            .compare_record(&session, Some(br#"{"v":0}"#), br#"{"v":2}"#)
            .await
            .expect("cas match returns Ok(true)");
        assert!(swapped_ok);
        assert!(
            contender.unresolved_pending().is_empty(),
            "committed compare_record Ok(true) must supersede failed put_record"
        );
        assert_eq!(std::fs::metadata(&pending_path).expect("meta").len(), 0);

        contender.close().await.expect("close contender");
        holder.close().await.expect("close holder");
    });
}
