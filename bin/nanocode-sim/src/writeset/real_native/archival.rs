use std::{path::Path, sync::Arc, time::Duration};

use nanocode_durability_core::{Sql, SqlAccess, SqlStatement, StoreError};
use nanocode_gatelog::{GateStore, Session, SqlGates, snapshot_key};
use nanocode_store_sqlite::{ForkWrite, GATES, Sqlite, Synchronous};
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
        if pruned.templates_deleted != ROWS || first.pages_freed != 1 || second.pages_freed != 1 {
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

pub(super) async fn check(dir: &Path, unbounded: bool) -> Result<(), StoreError> {
    let home = dir.join("archival");
    std::fs::create_dir_all(&home).map_err(error)?;
    let path = home.canonicalize().map_err(error)?.join(GATES);
    let db = Arc::new(Sqlite::open(&path, Synchronous::Full)?);
    let store = SqlGates::sole(Arc::clone(&db)).await?;
    let inspect = Connection::open(&path).map_err(error)?;
    inspect
        .execute_batch(
            "CREATE TABLE progress(live INTEGER, done INTEGER); INSERT INTO progress VALUES(0,0);",
        )
        .map_err(error)?;
    let session = Session::new("retiring");
    seed(&store, &inspect, &session).await?;
    interleave(&path, &db, &store, &session, &inspect, unbounded).await?;
    seed(&store, &inspect, &session).await?;
    inspect.execute_batch("CREATE TRIGGER root_last BEFORE DELETE ON mws_root WHEN EXISTS (SELECT 1 FROM mws_template)
        BEGIN SELECT RAISE(ABORT, 'root before snapshots'); END;
        CREATE TRIGGER interrupt BEFORE DELETE ON mws_template
        WHEN (SELECT count(*) FROM mws_template) = 4 BEGIN SELECT RAISE(ABORT, 'stop'); END;").map_err(error)?;
    let interrupted = store.prune_session(&session).await;
    let roots: i64 = inspect
        .query_row("SELECT count(*) FROM mws_root", [], |row| row.get(0))
        .map_err(error)?;
    inspect
        .execute_batch("DROP TRIGGER interrupt")
        .map_err(error)?;
    let resumed = store.prune_session(&session).await?;
    if interrupted.is_ok()
        || roots != 1
        || resumed.templates_deleted != 4
        || !resumed.deleted
        || store.prune_session(&session).await?.deleted
    {
        return Err(error(format!(
            "prune did not resume with the root last: {interrupted:?}, {roots}, {resumed:?}"
        )));
    }
    let impatient = Sqlite::waiting(&path, Synchronous::Full, Duration::ZERO)?;
    let fork = ForkWrite::begin(&home).await?;
    fork.gates().claim(&session).await?;
    if !sqlite_sim::writer_depth(&path, 1).await {
        return Err(error("fork released its turn before commit"));
    }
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
    fork.commit(session.id(), "cut").await?;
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
