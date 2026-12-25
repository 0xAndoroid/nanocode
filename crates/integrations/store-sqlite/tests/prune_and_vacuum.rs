#![cfg(not(target_family = "wasm"))]

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use nanocode_durability_core::{Sql, SqlAccess, SqlStatement};
use nanocode_gatelog::{
    ChunkRow, Codec, Content, Entry, GateStore, Header, InputClass, Kind, SQLITE_SPAN, Session,
    SnapshotBytes, SnapshotRows, SqlGates, encode, fork_cut_key, hash,
};
use nanocode_store_sqlite::{Sqlite, Synchronous};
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
