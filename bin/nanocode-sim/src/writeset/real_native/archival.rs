use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode_durability_core::{Sql, SqlAccess, SqlStatement, StoreError};
use nanocode_gatelog::{GateStore, Session, SqlGates, snapshot_key};
use nanocode_store_sqlite::{GATES, Sqlite, Synchronous};
use nanocode_sync::future::join;
use rusqlite::Connection;

use super::sqlite_sim;

const ROW_BYTES: u64 = (1 << 19) + 1;
const ROWS: u64 = 6;

const fn statement(sql: &'static str) -> SqlStatement<'static> {
    SqlStatement {
        sql,
        params: Vec::new(),
    }
}

async fn execute(db: &Sqlite, sql: &'static str) -> Result<(), StoreError> {
    db.run(SqlAccess::Autocommit, "archival probe", &[statement(sql)])
        .await?;
    Ok(())
}

fn error(e: impl ToString) -> StoreError {
    StoreError::Backend(e.to_string())
}

async fn seed(
    store: &SqlGates<Sqlite>,
    inspect: &Connection,
    session: &Session,
) -> Result<(), StoreError> {
    store.claim(session).await?;
    for n in 0..ROWS {
        let mut key = snapshot_key(session);
        key.push(0);
        key.extend_from_slice(&n.to_be_bytes());
        inspect
            .execute(
                "INSERT INTO mws_template VALUES(?1, zeroblob(?2))",
                rusqlite::params![key, ROW_BYTES as i64],
            )
            .map_err(error)?;
    }
    Ok(())
}

async fn interleave(
    path: &Path,
    db: &Sqlite,
    store: &SqlGates<Sqlite>,
    session: &Session,
    inspect: &Connection,
    unbounded: bool,
) -> Result<(), StoreError> {
    let mut current = Sqlite::open(path, Synchronous::Full)?;
    let mut next = Sqlite::open(path, Synchronous::Full)?;
    let begin = [
        statement("BEGIN IMMEDIATE"),
        statement("UPDATE progress SET live = live + 1"),
    ];
    current.run(SqlAccess::Autocommit, "live", &begin).await?;
    let live = async {
        let mut remaining = ROWS;
        let mut roots_left = 1;
        let mut free = 0;
        let mut largest = 0;
        let mut gap = 0;
        loop {
            if !sqlite_sim::writer_depth(path, 2).await {
                return Err(error("archive did not queue behind live writer"));
            }
            let pending = next.run(SqlAccess::Autocommit, "live", &begin);
            if !sqlite_sim::writer_depth(path, 3).await {
                return Err(error("live writer did not queue behind archive"));
            }
            execute(&current, "COMMIT").await?;
            pending.await?;
            std::mem::swap(&mut current, &mut next);
            let (rows, roots, pages, done): (u32, u32, u32, bool) = inspect
                .query_row(
                    "SELECT (SELECT count(*) FROM mws_template), (SELECT count(*) FROM mws_root),
                    (SELECT freelist_count FROM pragma_freelist_count), done FROM progress",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
                )
                .map_err(error)?;
            let deleted = remaining - u64::from(rows);
            largest = largest.max(deleted * ROW_BYTES);
            gap = gap.max(if roots_left == 0 {
                u64::from(free - pages)
            } else {
                deleted + u64::from(roots_left - roots)
            });
            roots_left = roots;
            remaining = u64::from(rows);
            free = pages;
            if done || gap > 1 {
                break;
            }
        }
        execute(&current, "COMMIT").await?;
        current.close().await?;
        next.close().await?;
        if remaining != 0 || roots_left != 0 || gap != 1 || largest > 1 << 20 {
            return Err(error(format!(
                "{remaining} rows left, up to {gap} archive rows or pages ({largest} payload bytes) between live commits"
            )));
        }
        Ok(())
    };
    let archive = async {
        if unbounded {
            execute(db, "BEGIN IMMEDIATE").await?;
        }
        let pruned = store.prune_session(session).await?;
        if unbounded {
            execute(db, "COMMIT").await?;
        }
        let first = db.incremental_vacuum(256).await?;
        let second = db.incremental_vacuum(256).await?;
        execute(db, "UPDATE progress SET done = 1").await?;
        if !pruned.deleted || first.pages_freed != 1 || second.pages_freed != 1 {
            return Err(error(format!(
                "bad bounded turns {pruned:?} {first:?} {second:?}"
            )));
        }
        Ok(())
    };
    let (live, archive) = join(live, archive).await;
    live?;
    archive
}

async fn interrupted_prune(path: &Path, phase: &str) -> Result<(), StoreError> {
    let db = Arc::new(Sqlite::open(path, Synchronous::Full)?);
    let store = SqlGates::sole(Arc::clone(&db)).await?;
    let inspect = Connection::open(path).map_err(error)?;
    let target = Session::new("retiring");
    let fresh = Session::new("fresh");
    seed(&store, &inspect, &target).await?;
    store.put_record(&target, b"record").await?;
    store.put_cells(&target, b"cells").await?;
    store.put_snapshot(&target, b"head").await?;
    inspect
        .execute(
            "INSERT INTO mws_template VALUES(?1, x'01')",
            [nanocode_gatelog::fork_cut_key(target.id())],
        )
        .map_err(error)?;
    let slot = |id: &str| {
        Connection::open(path)
            .map_err(error)?
            .query_row("SELECT slot FROM mws_root WHERE id = ?1", [id], |row| {
                row.get::<_, i64>(0)
            })
            .map_err(error)
    };
    let reserved = slot(target.id())?;
    inspect.execute_batch("CREATE TABLE mws_spill(gate INTEGER, piece INTEGER, body BLOB, PRIMARY KEY(gate,piece)) WITHOUT ROWID;
        INSERT INTO mws_gate SELECT slot * 4294967296 + 1, zeroblob(32), NULL, 0 FROM mws_root;
        INSERT INTO mws_spill SELECT id, 0, x'01' FROM mws_gate;").map_err(error)?;
    inspect.execute_batch(&format!("CREATE TRIGGER interrupt BEFORE DELETE ON {phase} BEGIN SELECT RAISE(ABORT, 'stop'); END;")).map_err(error)?;
    let interrupted = store.prune_session(&target).await;
    if interrupted.is_ok() {
        return Err(error(format!("prune did not hit {phase}")));
    }
    db.close().await?;
    inspect
        .execute_batch("DROP TRIGGER interrupt")
        .map_err(error)?;
    drop(inspect);
    let reopened = Arc::new(Sqlite::open(path, Synchronous::Full)?);
    let inspect = Connection::open(path).map_err(error)?;
    let reader = SqlGates::reader(Arc::clone(&reopened))?;
    if reader.tip(&target).await?.is_some() || reader.session_tips().await? != Some(Vec::new()) {
        return Err(error(format!(
            "retiring session visible after interruption at {phase}"
        )));
    }
    let resumed = SqlGates::sole(Arc::clone(&reopened)).await?;
    if resumed.record(&target).await?.is_some()
        || resumed.cells(&target).await?.is_some()
        || resumed.snapshot(&target).await?.is_some()
        || !resumed.records().await?.is_empty()
        || resumed.claim(&target).await.is_ok()
        || resumed.put_record(&target, b"new").await.is_ok()
    {
        return Err(error(format!("retiring session reopened at {phase}")));
    }
    resumed.claim(&fresh).await?;
    if slot(fresh.id())? == reserved
        || !resumed.prune_session(&target).await?.deleted
        || resumed.prune_session(&target).await?.deleted
        || resumed.tip(&fresh).await?.is_none()
    {
        return Err(error(format!(
            "lost reservation or failed to resume at {phase}"
        )));
    }
    let left: i64 = inspect.query_row("SELECT (SELECT count(*) FROM mws_gate) + (SELECT count(*) FROM mws_spill) + (SELECT count(*) FROM mws_template)", [], |row| row.get(0)).map_err(error)?;
    if left != 0 || resumed.claim(&target).await?.last != 0 {
        return Err(error(format!("retirement left rows at {phase}")));
    }
    reopened.close().await
}

async fn vacuum_contention(
    path: &Path,
    db: &Sqlite,
    inspect: &Connection,
) -> Result<(), StoreError> {
    let live = Sqlite::waiting(path, Synchronous::Full, Duration::ZERO)?;
    inspect.execute_batch("CREATE TABLE waste(data BLOB); INSERT INTO waste VALUES(zeroblob(4096)); DROP TABLE waste; BEGIN IMMEDIATE").map_err(error)?;
    let release = async {
        if !sqlite_sim::writer_depth(path, 1).await {
            return Err(error("vacuum did not take its turn"));
        }
        let update = [statement("UPDATE progress SET live = live + 1")];
        let pending = live.run(SqlAccess::Write, "live", &update);
        let queued = sqlite_sim::writer_depth(path, 2).await;
        inspect.execute_batch("COMMIT").map_err(error)?;
        pending.await?;
        if !queued
            || inspect
                .query_row("SELECT live FROM progress", [], |row| row.get::<_, i64>(0))
                .map_err(error)?
                != 1
        {
            return Err(error("live commit lost behind vacuum"));
        }
        live.close().await
    };
    let (vacuum, resumed) = join(db.incremental_vacuum(1), release).await;
    resumed?;
    vacuum?;
    Ok(())
}

pub(super) async fn check(dir: &Path, unbounded: bool) -> Result<(), StoreError> {
    let home = dir.join("archival");
    std::fs::create_dir_all(&home).map_err(error)?;
    for (i, phase) in [
        "mws_spill",
        "mws_gate",
        "mws_template WHEN (SELECT count(*) FROM mws_template) = 9",
        "mws_template WHEN (SELECT count(*) FROM mws_template) = 8",
        "mws_template WHEN (SELECT count(*) FROM mws_template) = 7",
        "mws_template WHEN (SELECT count(*) FROM mws_template) = 4",
        "mws_root",
    ]
    .iter()
    .enumerate()
    {
        interrupted_prune(&home.join(format!("stop-{i}")), phase).await?;
    }
    let path = home.canonicalize().map_err(error)?.join(GATES);
    let db = Arc::new(Sqlite::open(&path, Synchronous::Full)?);
    let store = SqlGates::sole(Arc::clone(&db)).await?;
    let inspect = Connection::open(&path).map_err(error)?;
    inspect
        .execute_batch(
            "CREATE TABLE progress(live INTEGER, done INTEGER); INSERT INTO progress VALUES(0,0);",
        )
        .map_err(error)?;
    vacuum_contention(&path, &db, &inspect).await?;
    let session = Session::new("retiring");
    seed(&store, &inspect, &session).await?;
    interleave(&path, &db, &store, &session, &inspect, unbounded).await?;
    seed(&store, &inspect, &session).await?;
    inspect.execute_batch("CREATE TRIGGER root_last BEFORE DELETE ON mws_root WHEN EXISTS (SELECT 1 FROM mws_template)
        BEGIN SELECT RAISE(ABORT, 'root before snapshots'); END;
        CREATE TRIGGER interrupt BEFORE DELETE ON mws_template
        WHEN (SELECT count(*) FROM mws_template) = 4 BEGIN SELECT RAISE(ABORT, 'stop'); END;").map_err(error)?;
    let interrupted = store.prune_session(&session).await;
    let rows = || {
        inspect
            .query_row(
                "SELECT (SELECT count(*) FROM mws_root), (SELECT count(*) FROM mws_template)",
                [],
                |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)),
            )
            .map_err(error)
    };
    let left = rows()?;
    inspect
        .execute_batch("DROP TRIGGER interrupt")
        .map_err(error)?;
    let resumed = store.prune_session(&session).await?;
    if interrupted.is_ok()
        || left != (1, 4)
        || !resumed.deleted
        || rows()? != (0, 0)
        || store.prune_session(&session).await?.deleted
    {
        return Err(error(format!(
            "prune did not resume with the root last: {interrupted:?}, {left:?}, {resumed:?}"
        )));
    }
    let impatient = Sqlite::waiting(&path, Synchronous::Full, Duration::ZERO)?;
    let writer = Sqlite::open(&path, Synchronous::Full)?;
    execute(&writer, "BEGIN IMMEDIATE").await?;
    execute(&writer, "UPDATE progress SET live = 1").await?;
    if !sqlite_sim::writer_depth(&path, 1).await {
        return Err(error("an open transaction released its turn before commit"));
    }
    static REJECTIONS: AtomicU64 = AtomicU64::new(0);
    nanocode_store_sqlite::set_write_failure_observer(|operation, error| {
        if operation == "contender"
            && matches!(error, StoreError::Backend(message) if message == "database is locked")
        {
            REJECTIONS.fetch_add(1, Ordering::Relaxed);
        }
    });
    let before = REJECTIONS.load(Ordering::Relaxed);
    let busy = impatient
        .run(
            SqlAccess::Write,
            "contender",
            &[statement("UPDATE progress SET live = -1")],
        )
        .await;
    if !matches!(busy, Err(StoreError::Backend(ref message)) if message == "database is locked") {
        return Err(error(format!("wrong writer expiry: {busy:?}")));
    }
    if REJECTIONS.load(Ordering::Relaxed) == before {
        return Err(error("lost SQLite writer failure"));
    }
    execute(&writer, "COMMIT").await?;
    writer.close().await?;
    execute(&impatient, "UPDATE progress SET live = 0").await?;
    impatient.close().await?;
    if !sqlite_sim::writer_registered(&path) {
        return Err(error("lost live file gate"));
    }
    db.close().await?;
    if sqlite_sim::writer_registered(&path) {
        return Err(error("file gate survived last connection"));
    }
    Ok(())
}
