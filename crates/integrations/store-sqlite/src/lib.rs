#![cfg(not(target_family = "wasm"))]

use std::{
    cell::Cell,
    ffi::c_int,
    fs::File,
    ops::Range,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
    time::Duration,
};

use writer::Writer;

use nanocode_durability_core::{
    Settle, Sql, SqlAccess, SqlParam, SqlQuery, SqlRow, SqlSink, SqlStatement, StoreError,
    StoreFuture,
};
use nanocode_gatelog::{GateStore, SqlGates};
use nanocode_sync::{StreamExt, block_on, oneshot, unbounded};
use rusqlite::{
    Connection, Transaction, TransactionBehavior,
    hooks::Wal,
    limits::Limit,
    params_from_iter,
    types::{Value, ValueRef},
};

mod log_dump;
pub mod sim;
mod writer;
pub use log_dump::{DumpOptions, DumpStats, dump_jsonl, resolve_db_and_session};

pub const GATES: &str = "gates.sqlite";

type WriteFailureObserver = fn(&str, &StoreError);
static WRITE_FAILURE: OnceLock<WriteFailureObserver> = OnceLock::new();

pub fn set_write_failure_observer(observer: WriteFailureObserver) -> bool {
    WRITE_FAILURE.set(observer).is_ok()
}

const HOME_BUSY: Duration = Duration::from_secs(10);

const PAGE_SIZE: &str = "PRAGMA page_size = 4096";

const LARGE_PAGE_SIZE: &str = "PRAGMA page_size = 16384";

const AUTO_VACUUM_INCREMENTAL: &str = "PRAGMA auto_vacuum = INCREMENTAL";

const DEFAULT_CACHE_SIZE: &str = "PRAGMA cache_size = -256";

const VACUUM_CACHE_SIZE: &str = "PRAGMA cache_size = -65536";

const CACHE_LIMIT: &str = "PRAGMA cache_size = -256; PRAGMA mmap_size = 0;";

const COLD_OPEN_NORMAL: &str = "PRAGMA cache_size = -256; PRAGMA mmap_size = 0; PRAGMA synchronous = NORMAL; PRAGMA wal_autocheckpoint = 0;";

const COLD_OPEN_OFF: &str = "PRAGMA cache_size = -256; PRAGMA mmap_size = 0; PRAGMA synchronous = OFF; PRAGMA wal_autocheckpoint = 0;";

pub const DEFAULT_BUSY: Duration = Duration::from_secs(5);

const EXCLUSIVE_LOCKING: &str = "PRAGMA locking_mode = EXCLUSIVE";

const MEMORY_JOURNAL: &str = "PRAGMA journal_mode = MEMORY";

const WAL: &str = "PRAGMA main.journal_mode = WAL";

const JOURNAL_MODE: &str = "PRAGMA main.journal_mode";

const PAGE_COUNT: &str = "PRAGMA main.page_count";

const BEGIN_EXCLUSIVE: &str = "BEGIN EXCLUSIVE";

const HOLD_EXCLUSIVE: &str = "PRAGMA main.locking_mode = EXCLUSIVE";

const BOOTSTRAP_SYNC: &str = "PRAGMA main.synchronous = EXTRA";

const VACUUM: &str = "VACUUM";

const WAL_AUTOCHECKPOINT_OFF: &str = "PRAGMA wal_autocheckpoint = 0";

const CHECKPOINT_PASSIVE: &str = "PRAGMA wal_checkpoint(PASSIVE)";

const UNSYNCED: &str = "PRAGMA synchronous = OFF";

const SHRINK_MEMORY: &str = "PRAGMA shrink_memory";

const WAL_INDEX_BLOCK_FRAMES: c_int = 4096;

const WAL_INDEX_HEADER_BYTES: c_int = 136;

const WAL_INDEX_FIRST_BLOCK_FRAMES: c_int = WAL_INDEX_BLOCK_FRAMES - WAL_INDEX_HEADER_BYTES / 4;

thread_local! {
    static WAL_FRAMES: Cell<c_int> = const { Cell::new(0) };
    static WAL_COMMITS: Cell<u64> = const { Cell::new(0) };
}

const BEGIN_READ: &str = "BEGIN DEFERRED";

const BEGIN_WRITE: &str = "BEGIN IMMEDIATE";

const COMMIT: &str = "COMMIT";

const ROLLBACK: &str = "ROLLBACK";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VacuumOutcome {
    pub pages_freed: u64,
    pub remaining_freelist: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Synchronous {
    Full,
    Normal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CacheMode {
    Default,
    Vacuum,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Full,
    Normal,
    Off,
}

impl Level {
    const fn pragma(self) -> &'static str {
        match self {
            Self::Full => "PRAGMA synchronous = FULL",
            Self::Normal => "PRAGMA synchronous = NORMAL",
            Self::Off => UNSYNCED,
        }
    }
}

impl Synchronous {
    const fn committed(self) -> Level {
        match self {
            Self::Full => Level::Full,
            Self::Normal => Level::Off,
        }
    }
}

fn wal_frames(_wal: &Wal, frames: c_int) -> rusqlite::Result<()> {
    WAL_FRAMES.set(frames);
    WAL_COMMITS.set(WAL_COMMITS.get().wrapping_add(1));
    Ok(())
}

pub async fn open(path: &Path, synchronous: Synchronous) -> Result<SqlGates<Sqlite>, StoreError> {
    SqlGates::sole(Arc::new(Sqlite::open(path, synchronous)?)).await
}

pub async fn home_sqlite(home: &Path) -> Result<Sqlite, StoreError> {
    let home = home.to_owned();
    nanocode_platform::spawn_blocking(move || {
        std::fs::create_dir_all(&home).map_err(io)?;
        Sqlite::waiting(&home.join(GATES), Synchronous::Full, HOME_BUSY)
    })
    .await
    .map_err(|error| StoreError::Backend(error.to_string()))?
}

pub async fn home_gates(home: &Path) -> Result<Arc<dyn GateStore + Send + Sync>, StoreError> {
    Ok(Arc::new(
        SqlGates::sole(Arc::new(home_sqlite(home).await?)).await?,
    ))
}

const READ_BATCH_BYTES: usize = 64 * 1024;

const READ_BATCH_ROWS: usize = 256;

const STACK_COLUMNS: usize = 8;

#[derive(Default)]
struct RowBatch {
    data: Vec<u8>,
    cells: Vec<Option<Range<usize>>>,
    rows: Vec<(usize, Range<usize>)>,
}

impl RowBatch {
    const fn should_flush(&self) -> bool {
        self.data.len() >= READ_BATCH_BYTES || self.rows.len() >= READ_BATCH_ROWS
    }

    fn visit_all(
        &self,
        each: &mut impl FnMut(usize, &[Option<&[u8]>]) -> Result<(), StoreError>,
    ) -> Result<(), StoreError> {
        let mut columns = Vec::new();
        for &(statement, ref cell_range) in &self.rows {
            let cells = &self.cells[cell_range.clone()];
            if cells.len() <= STACK_COLUMNS {
                let mut stack = [None; STACK_COLUMNS];
                for (slot, cell) in stack.iter_mut().zip(cells) {
                    *slot = cell.as_ref().map(|range| &self.data[range.clone()]);
                }
                each(statement, &stack[..cells.len()])?;
            } else {
                columns.clear();
                columns.extend(
                    cells
                        .iter()
                        .map(|cell| cell.as_ref().map(|range| &self.data[range.clone()])),
                );
                each(statement, &columns)?;
            }
        }
        Ok(())
    }
}

enum Answer {
    Rows(RowBatch),
    Done(RowBatch),
    Failed(StoreError),
}

enum Reply {
    Stream(unbounded::Sender<Answer>),
    Once(oneshot::Sender<Result<RowBatch, StoreError>>),
}

enum Receiver {
    Stream(unbounded::Receiver<Answer>),
    Once(oneshot::Receiver<Result<RowBatch, StoreError>>),
}

type Statements = Vec<(&'static str, Vec<Value>)>;

struct Job {
    access: SqlAccess,
    settle: Settle,
    operation: &'static str,
    statements: Statements,
    reply: Reply,
}

enum Request {
    Run(Job),
    IncrementalVacuum {
        max_pages: u32,
        reply: oneshot::Sender<Result<VacuumOutcome, StoreError>>,
    },
    Close(oneshot::Sender<Result<(), StoreError>>),
}

pub struct Sqlite {
    jobs: unbounded::Sender<Request>,
    row_bytes_max: u64,
}

impl Sqlite {
    pub fn open(path: &Path, synchronous: Synchronous) -> Result<Self, StoreError> {
        Self::waiting(path, synchronous, DEFAULT_BUSY)
    }

    pub fn waiting(
        path: &Path,
        synchronous: Synchronous,
        busy: Duration,
    ) -> Result<Self, StoreError> {
        Self::open_with(
            path,
            synchronous,
            busy,
            sim::mutated(sim::Mutation::ExclusiveLocking),
        )
    }

    pub fn exclusive(path: &Path, synchronous: Synchronous) -> Result<Self, StoreError> {
        Self::open_with(path, synchronous, Duration::ZERO, true)
    }

    fn open_with(
        path: &Path,
        synchronous: Synchronous,
        busy: Duration,
        exclusive: bool,
    ) -> Result<Self, StoreError> {
        let connection = Connection::open(path).map_err(backend)?;
        connection.busy_timeout(busy).map_err(backend)?;
        let private = connection.path().is_none_or(str::is_empty);
        if !private && single::<String>(&connection, JOURNAL_MODE)? != "wal" {
            if sim::mutated(sim::Mutation::UnserializedBootstrap) {
                unserialized_bootstrap(&connection)?;
            } else {
                bootstrap(path, busy)?;
            }
            if !wal_mode(&connection)? {
                return Err(StoreError::Backend(format!(
                    "{} is not in WAL mode after its bootstrap",
                    path.display()
                )));
            }
        }
        let current = configure_connection(&connection, private, synchronous, exclusive)?;
        let path = connection.path().map(Path::new).unwrap_or(path).to_owned();
        Self::worker(&path, connection, synchronous, current, busy)
    }

    fn worker(
        path: &Path,
        connection: Connection,
        synchronous: Synchronous,
        current: Level,
        busy: Duration,
    ) -> Result<Self, StoreError> {
        let writer = Writer::new(path, busy)?;
        let length = connection
            .limit(Limit::SQLITE_LIMIT_LENGTH)
            .map_err(backend)?;
        let row_bytes_max = u64::try_from(length).map_err(|error| {
            StoreError::Backend(format!("SQLite length limit {length}: {error}"))
        })?;
        assert!(row_bytes_max > 0);
        let (jobs, receiver) = unbounded::channel();
        let db_path = path.to_path_buf();
        std::thread::Builder::new()
            .name("nanocode-sqlite".to_owned())
            .spawn(move || serve(connection, db_path, synchronous, current, writer, receiver))
            .map_err(|error| StoreError::Backend(error.to_string()))?;
        Ok(Self {
            jobs,
            row_bytes_max,
        })
    }

    fn submit(
        &self,
        access: SqlAccess,
        settle: Settle,
        operation: &'static str,
        statements: Statements,
    ) -> Result<Receiver, StoreError> {
        let (reply, receiver) = if access == SqlAccess::Read {
            let (tx, rx) = unbounded::channel();
            (Reply::Stream(tx), Receiver::Stream(rx))
        } else {
            let (tx, rx) = oneshot::channel();
            (Reply::Once(tx), Receiver::Once(rx))
        };
        self.jobs
            .send(Request::Run(Job {
                access,
                settle,
                operation,
                statements,
                reply,
            }))
            .map_err(|_| stopped())?;
        Ok(receiver)
    }

    fn text<'a>(
        &'a self,
        access: SqlAccess,
        settle: Settle,
        operation: &'static str,
        statements: &'a [SqlStatement<'a>],
    ) -> StoreFuture<'a, Result<Vec<Vec<SqlRow>>, StoreError>> {
        let owned = statements
            .iter()
            .map(|statement| {
                let params = statement
                    .params
                    .iter()
                    .map(|&param| Value::Text(param.to_owned()));
                (statement.sql, params.collect())
            })
            .collect();
        let answers = self.submit(access, settle, operation, owned);
        let count = statements.len();
        Box::pin(async move {
            let mut results: Vec<Vec<SqlRow>> = vec![Vec::new(); count];
            drain(answers?, |statement, columns| {
                let values = columns
                    .iter()
                    .map(|column| column.map(text).transpose())
                    .collect::<Result<SqlRow, _>>()?;
                results[statement].push(values);
                Ok(())
            })
            .await?;
            Ok(results)
        })
    }

    pub async fn incremental_vacuum(&self, max_pages: u32) -> Result<VacuumOutcome, StoreError> {
        let (reply, done) = oneshot::channel();
        self.jobs
            .send(Request::IncrementalVacuum { max_pages, reply })
            .map_err(|_| stopped())?;
        done.await.map_err(|_| stopped())?
    }

    pub async fn close(&self) -> Result<(), StoreError> {
        let (reply, closed) = oneshot::channel();
        self.jobs
            .send(Request::Close(reply))
            .map_err(|_| stopped())?;
        self.jobs.close();
        closed.await.map_err(|_| stopped())?
    }
}

fn configure_connection(
    connection: &Connection,
    private: bool,
    synchronous: Synchronous,
    exclusive: bool,
) -> Result<Level, StoreError> {
    let initial = if private || synchronous == Synchronous::Normal {
        Level::Off
    } else {
        Level::Normal
    };
    let mut current = initial;
    if !private && !exclusive && !sim::mutated(sim::Mutation::CacheUnbounded) {
        let batch = match initial {
            Level::Off => COLD_OPEN_OFF,
            Level::Normal => COLD_OPEN_NORMAL,
            Level::Full => unreachable!("cold open starts at Off or Normal"),
        };
        connection.execute_batch(batch).map_err(backend)?;
    } else {
        if !sim::mutated(sim::Mutation::CacheUnbounded) {
            connection.execute_batch(CACHE_LIMIT).map_err(backend)?;
        }
        connection
            .execute_batch(initial.pragma())
            .map_err(backend)?;
        if exclusive {
            connection
                .query_row(EXCLUSIVE_LOCKING, [], |_| Ok(()))
                .map_err(backend)?;
        }
        if private {
            connection
                .query_row(MEMORY_JOURNAL, [], |_| Ok(()))
                .map_err(backend)?;
            connection.execute_batch(page_size()).map_err(backend)?;
            connection
                .execute_batch(AUTO_VACUUM_INCREMENTAL)
                .map_err(backend)?;
        }
        connection
            .execute_batch(WAL_AUTOCHECKPOINT_OFF)
            .map_err(backend)?;
    }
    if synchronous == Synchronous::Full && (!private || sim::mutated(sim::Mutation::OrderedSynced))
    {
        let steady = if sim::mutated(sim::Mutation::OrderedSynced) {
            Level::Full
        } else {
            Level::Normal
        };
        settled(connection, &mut current, steady)?;
    }
    connection.wal_hook(Some(wal_frames));
    Ok(current)
}

fn page_size() -> &'static str {
    if sim::mutated(sim::Mutation::LargePages) {
        LARGE_PAGE_SIZE
    } else {
        PAGE_SIZE
    }
}

fn single<T: rusqlite::types::FromSql>(
    connection: &Connection,
    sql: &str,
) -> Result<T, StoreError> {
    let mut statement = connection.prepare(sql).map_err(backend)?;
    let mut rows = statement.query([]).map_err(backend)?;
    let value = rows
        .next()
        .map_err(backend)?
        .ok_or_else(|| StoreError::Backend(format!("{sql} returned no row")))?
        .get(0)
        .map_err(backend)?;
    if rows.next().map_err(backend)?.is_some() {
        return Err(StoreError::Backend(format!(
            "{sql} returned more than one row"
        )));
    }
    Ok(value)
}

fn wal_mode(connection: &Connection) -> Result<bool, StoreError> {
    single::<i64>(connection, PAGE_COUNT)?;
    Ok(single::<String>(connection, JOURNAL_MODE)? == "wal")
}

fn require(connection: &Connection, sql: &str, wanted: &str) -> Result<(), StoreError> {
    let got = single::<String>(connection, sql)?;
    if got == wanted {
        Ok(())
    } else {
        Err(StoreError::Backend(format!(
            "{sql} returned {got}, expected {wanted}"
        )))
    }
}

fn bootstrap(path: &Path, busy: Duration) -> Result<(), StoreError> {
    let connection = Connection::open(path).map_err(backend)?;
    connection.busy_timeout(busy).map_err(backend)?;
    connection.execute_batch(BEGIN_EXCLUSIVE).map_err(backend)?;
    if wal_mode(&connection)? {
        connection.execute_batch(ROLLBACK).map_err(backend)?;
    } else {
        require(&connection, HOLD_EXCLUSIVE, "exclusive")?;
        connection.execute_batch(ROLLBACK).map_err(backend)?;
        connection.execute_batch(BOOTSTRAP_SYNC).map_err(backend)?;
        if single::<i64>(&connection, PAGE_COUNT)? == 0 {
            connection.execute_batch(page_size()).map_err(backend)?;
            connection
                .execute_batch(AUTO_VACUUM_INCREMENTAL)
                .map_err(backend)?;
            connection.execute_batch(VACUUM).map_err(backend)?;
        }
        require(&connection, WAL, "wal")?;
        sim::record_bootstrap();
    }
    connection.close().map_err(|(_, error)| backend(error))
}

fn unserialized_bootstrap(connection: &Connection) -> Result<(), StoreError> {
    connection
        .query_row(MEMORY_JOURNAL, [], |_| Ok(()))
        .map_err(backend)?;
    connection.execute_batch(page_size()).map_err(backend)?;
    connection
        .execute_batch(AUTO_VACUUM_INCREMENTAL)
        .map_err(backend)?;
    connection.query_row(WAL, [], |_| Ok(())).map_err(backend)?;
    sim::record_bootstrap();
    Ok(())
}

async fn drain(
    answers: Receiver,
    mut each: impl FnMut(usize, &[Option<&[u8]>]) -> Result<(), StoreError> + Send,
) -> Result<(), StoreError> {
    match answers {
        Receiver::Once(answer) => {
            let held = answer.await.map_err(|_| stopped())??;
            held.visit_all(&mut each)
        }
        Receiver::Stream(mut answers) => loop {
            match answers.next().await {
                Some(Answer::Rows(batch)) => batch.visit_all(&mut each)?,
                Some(Answer::Done(held)) => return held.visit_all(&mut each),
                Some(Answer::Failed(error)) => return Err(error),
                None => return Err(stopped()),
            }
        },
    }
}

fn settled(connection: &Connection, current: &mut Level, wanted: Level) -> Result<(), StoreError> {
    if *current != wanted {
        sim::record_sync_switch();
        connection.execute_batch(wanted.pragma()).map_err(backend)?;
        *current = wanted;
    }
    Ok(())
}

fn set_cache(
    connection: &Connection,
    current: &mut CacheMode,
    wanted: CacheMode,
) -> Result<(), StoreError> {
    if *current != wanted {
        match wanted {
            CacheMode::Vacuum => {
                connection
                    .execute_batch(VACUUM_CACHE_SIZE)
                    .map_err(backend)?;
            }
            CacheMode::Default => {
                if !sim::mutated(sim::Mutation::CacheUnbounded) {
                    connection
                        .execute_batch(DEFAULT_CACHE_SIZE)
                        .map_err(backend)?;
                }
                let _ = connection.execute_batch(SHRINK_MEMORY);
            }
        }
        *current = wanted;
    }
    Ok(())
}

fn checkpoint_passive(connection: &Connection) -> Result<(i64, i64, i64), StoreError> {
    connection
        .query_row(CHECKPOINT_PASSIVE, [], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })
        .map_err(backend)
}

fn run_incremental_vacuum(
    connection: &Connection,
    max_pages: u32,
    synchronous: Synchronous,
    current: &mut Level,
    cache: &mut CacheMode,
    writer: &Writer,
) -> Result<VacuumOutcome, StoreError> {
    if !connection.is_autocommit() {
        return Err(StoreError::Backend(
            "incremental_vacuum cannot run inside an active transaction".to_owned(),
        ));
    }
    let auto_vacuum: i64 = connection
        .query_row("PRAGMA auto_vacuum", [], |row| row.get(0))
        .map_err(backend)?;
    let free = || {
        connection
            .query_row("PRAGMA freelist_count", [], |row| row.get::<_, u32>(0))
            .map(u64::from)
            .map_err(backend)
    };
    let freelist_before = free()?;
    if auto_vacuum != 2 || max_pages == 0 || freelist_before == 0 {
        return Ok(VacuumOutcome {
            pages_freed: 0,
            remaining_freelist: freelist_before,
        });
    }
    set_cache(connection, cache, CacheMode::Vacuum)?;
    settled(connection, current, synchronous.committed())?;
    let transaction =
        Transaction::new_unchecked(connection, TransactionBehavior::Immediate).map_err(backend)?;
    let pragma = format!("PRAGMA incremental_vacuum({max_pages})");
    let mut statement = transaction.prepare(&pragma).map_err(backend)?;
    let mut rows = statement.raw_query();
    let mut pages_freed = 0;
    while rows.next().map_err(backend)?.is_some() {
        pages_freed += 1;
        if writer.waiting() {
            break;
        }
    }
    drop(rows);
    drop(statement);
    transaction.commit().map_err(backend)?;
    let remaining_freelist = free()?;
    Ok(VacuumOutcome {
        pages_freed,
        remaining_freelist,
    })
}

fn sync_data(path: &Path) -> Result<(), StoreError> {
    File::options()
        .read(true)
        .write(cfg!(windows))
        .open(path)
        .and_then(|file| file.sync_data())
        .map_err(io)
}

fn passive_checkpoint(
    connection: &Connection,
    path: &Path,
    current: &mut Level,
    synchronous: Synchronous,
    wal_unsynced: bool,
    shrink: bool,
) -> Result<bool, StoreError> {
    if synchronous == Synchronous::Full && !wal_unsynced {
        settled(connection, current, Level::Off)?;
        let (busy, log, checkpointed) = checkpoint_passive(connection)?;
        if checkpointed > 0 {
            sync_data(path)?;
        }
        if shrink {
            let _ = connection.execute_batch(SHRINK_MEMORY);
        }
        return Ok(busy == 0 && log == checkpointed);
    }
    settled(connection, current, synchronous.committed())?;
    connection
        .execute_batch(CHECKPOINT_PASSIVE)
        .map_err(backend)?;
    if shrink {
        let _ = connection.execute_batch(SHRINK_MEMORY);
    }
    Ok(true)
}

fn close(
    connection: Connection,
    path: &Path,
    synchronous: Synchronous,
    mut current: Level,
    wal_unsynced: bool,
) -> Result<(), StoreError> {
    if synchronous == Synchronous::Full && !wal_unsynced {
        settled(&connection, &mut current, Level::Off)?;
        match checkpoint_passive(&connection) {
            Ok((0, log, checkpointed)) if log == checkpointed => {
                if checkpointed > 0
                    && let Err(error) = sync_data(path)
                {
                    let _ = settled(&connection, &mut current, Level::Normal);
                    return Err(error);
                }
                return connection.close().map_err(|(_, error)| backend(error));
            }
            Ok(_) => {
                settled(&connection, &mut current, Level::Normal)?;
                return connection.close().map_err(|(_, error)| backend(error));
            }
            Err(error) => {
                let _ = settled(&connection, &mut current, Level::Normal);
                return Err(error);
            }
        }
    }
    let closing = match (synchronous, current) {
        (Synchronous::Full, Level::Off) => Level::Normal,
        (_, level) => level,
    };
    settled(&connection, &mut current, closing)?;
    connection.close().map_err(|(_, error)| backend(error))
}

fn serve(
    connection: Connection,
    path: PathBuf,
    synchronous: Synchronous,
    mut current: Level,
    mut writer: Writer,
    mut requests: unbounded::Receiver<Request>,
) {
    WAL_FRAMES.set(0);
    WAL_COMMITS.set(0);
    let mut wal_unsynced = false;
    let mut cache = CacheMode::Default;
    while let Some(request) = block_on(requests.next()) {
        match request {
            Request::Run(job) => {
                let durable_write = synchronous == Synchronous::Full
                    && job.access != SqlAccess::Read
                    && (sim::mutated(sim::Mutation::OrderedSynced)
                        || (job.access != SqlAccess::Schema && job.settle == Settle::Durable));
                let wanted = if !connection.is_autocommit()
                    || (job.access == SqlAccess::Read
                        && !sim::mutated(sim::Mutation::ReadSwitchesSync))
                {
                    current
                } else {
                    match (synchronous, durable_write) {
                        (Synchronous::Full, true) => Level::Full,
                        (Synchronous::Full, false) => Level::Normal,
                        (Synchronous::Normal, _) => Level::Off,
                    }
                };
                if durable_write {
                    sim::record_synced_write();
                }
                let commits = WAL_COMMITS.get();
                let Job {
                    access,
                    settle: _,
                    operation,
                    statements,
                    reply,
                } = job;
                let outcome = if access == SqlAccess::Read
                    && connection.is_autocommit()
                    && operation == "mws_row_read_many"
                    && statements.len() >= 4
                    && !path.as_os_str().is_empty()
                    && !sim::mutated(sim::Mutation::ExclusiveLocking)
                {
                    set_cache(&connection, &mut cache, CacheMode::Default)
                        .and_then(|()| settled(&connection, &mut current, wanted))
                        .and_then(|()| run_parallel_reads(&path, &statements, &reply))
                } else {
                    set_cache(&connection, &mut cache, CacheMode::Default)
                        .and_then(|()| settled(&connection, &mut current, wanted))
                        .and_then(|()| {
                            writer.run(&connection, access, writer::Kind::Write, |_| {
                                run(&connection, access, &statements, &reply)
                            })
                        })
                };
                drop(statements);
                if access != SqlAccess::Read
                    && let Err(error) = &outcome
                    && let Some(report) = WRITE_FAILURE.get()
                {
                    report(operation, error);
                }
                if access != SqlAccess::Read {
                    if durable_write {
                        if outcome.is_ok() && WAL_COMMITS.get() != commits {
                            wal_unsynced = false;
                        }
                    } else {
                        wal_unsynced = true;
                    }
                    if outcome.is_ok()
                        && connection.is_autocommit()
                        && WAL_FRAMES.get() >= WAL_INDEX_FIRST_BLOCK_FRAMES
                        && matches!(
                            passive_checkpoint(
                                &connection,
                                &path,
                                &mut current,
                                synchronous,
                                wal_unsynced,
                                true,
                            ),
                            Ok(true)
                        )
                    {
                        WAL_FRAMES.set(0);
                    }
                }
                match reply {
                    Reply::Once(reply) => {
                        let _ = reply.send(outcome);
                    }
                    Reply::Stream(reply) => {
                        let answer = match outcome {
                            Ok(held) => Answer::Done(held),
                            Err(error) => Answer::Failed(error),
                        };
                        let _ = reply.send(answer);
                    }
                }
            }
            Request::IncrementalVacuum { max_pages, reply } => {
                let commits = WAL_COMMITS.get();
                let outcome = writer.run(
                    &connection,
                    SqlAccess::Autocommit,
                    writer::Kind::Vacuum,
                    |writer| {
                        run_incremental_vacuum(
                            &connection,
                            max_pages,
                            synchronous,
                            &mut current,
                            &mut cache,
                            writer,
                        )
                    },
                );
                if WAL_COMMITS.get() != commits {
                    wal_unsynced = synchronous != Synchronous::Full;
                    if matches!(
                        passive_checkpoint(
                            &connection,
                            &path,
                            &mut current,
                            synchronous,
                            wal_unsynced,
                            false,
                        ),
                        Ok(true)
                    ) {
                        WAL_FRAMES.set(0);
                    }
                }
                if !matches!(
                    outcome,
                    Ok(VacuumOutcome {
                        pages_freed: 1..,
                        remaining_freelist: 1..,
                    })
                ) {
                    let _ = set_cache(&connection, &mut cache, CacheMode::Default);
                }
                let _ = reply.send(outcome);
            }
            Request::Close(reply) => {
                let closed = close(connection, &path, synchronous, current, wal_unsynced);
                drop(writer);
                let _ = reply.send(closed);
                return;
            }
        }
    }
    drop(connection);
}

fn io(error: std::io::Error) -> StoreError {
    StoreError::Backend(error.to_string())
}

fn deliver(reply: &Reply, batch: RowBatch) -> Result<(), StoreError> {
    match reply {
        Reply::Stream(sender) => sender
            .send(Answer::Rows(batch))
            .map_err(|_| StoreError::Backend("the SQLite caller stopped reading".to_owned())),
        Reply::Once(_) => Err(StoreError::Backend(
            "cannot stream a row on a oneshot SQLite job".to_owned(),
        )),
    }
}

fn run(
    connection: &Connection,
    access: SqlAccess,
    statements: &[(&'static str, Vec<Value>)],
    reply: &Reply,
) -> Result<RowBatch, StoreError> {
    let mut batch = RowBatch::default();
    let streamed = access == SqlAccess::Read;
    let begin = match access {
        _ if !connection.is_autocommit() => None,
        SqlAccess::Read if statements.len() == 1 => None,
        SqlAccess::Read => Some(BEGIN_READ),
        SqlAccess::Write if statements.len() == 1 => None,
        SqlAccess::Write | SqlAccess::Schema => Some(BEGIN_WRITE),
        SqlAccess::Autocommit => None,
    };
    let Some(begin) = begin else {
        for (at, (sql, params)) in statements.iter().enumerate() {
            step(connection, at, sql, params, streamed, reply, &mut batch)?;
        }
        return Ok(batch);
    };
    execute(connection, begin)?;
    let ran = statements
        .iter()
        .enumerate()
        .try_for_each(|(at, (sql, params))| {
            step(connection, at, sql, params, streamed, reply, &mut batch)
        })
        .and_then(|()| execute(connection, COMMIT));
    if let Err(error) = ran {
        if !connection.is_autocommit() {
            execute(connection, ROLLBACK)?;
        }
        return Err(error);
    }
    assert!(
        connection.is_autocommit(),
        "a job's transaction ends with it"
    );
    Ok(batch)
}

fn execute(connection: &Connection, sql: &str) -> Result<(), StoreError> {
    connection
        .prepare_cached(sql)
        .and_then(|mut statement| statement.execute([]))
        .map(drop)
        .map_err(backend)
}

fn run_parallel_reads(
    path: &Path,
    statements: &[(&'static str, Vec<Value>)],
    reply: &Reply,
) -> Result<RowBatch, StoreError> {
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(8)
        .min(statements.len())
        .max(1);
    if workers <= 1 {
        let connection = rusqlite::Connection::open_with_flags(
            path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map_err(backend)?;
        connection
            .execute_batch("PRAGMA cache_size = -256; PRAGMA mmap_size = 0; PRAGMA query_only = ON;")
            .map_err(backend)?;
        return run(&connection, SqlAccess::Read, statements, reply);
    }
    let chunk_size = statements.len().div_ceil(workers);
    let parts: Vec<Result<RowBatch, StoreError>> = std::thread::scope(|scope| {
        let handles: Vec<_> = statements
            .chunks(chunk_size)
            .enumerate()
            .map(|(chunk_idx, slice)| {
                let base = chunk_idx * chunk_size;
                scope.spawn(move || -> Result<RowBatch, StoreError> {
                    let conn = rusqlite::Connection::open_with_flags(
                        path,
                        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY
                            | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
                    )
                    .map_err(backend)?;
                    conn.execute_batch(
                        "PRAGMA cache_size = -256; PRAGMA mmap_size = 0; PRAGMA query_only = ON;",
                    )
                    .map_err(backend)?;
                    let mut batch = RowBatch::default();
                    for (offset, (sql, params)) in slice.iter().enumerate() {
                        let mut stmt = conn.prepare_cached(sql).map_err(backend)?;
                        let columns = stmt.column_count();
                        let mut rows = stmt
                            .query(params_from_iter(params.iter()))
                            .map_err(backend)?;
                        while let Some(row) = rows.next().map_err(backend)? {
                            let cell_start = batch.cells.len();
                            batch.cells.reserve(columns);
                            for column in 0..columns {
                                let start = batch.data.len();
                                match row.get_ref(column).map_err(backend)? {
                                    ValueRef::Null => {
                                        batch.cells.push(None);
                                        continue;
                                    }
                                    ValueRef::Integer(number) => push_int(&mut batch.data, number),
                                    ValueRef::Real(number) => {
                                        batch.data.extend_from_slice(number.to_string().as_bytes());
                                    }
                                    ValueRef::Text(bytes) | ValueRef::Blob(bytes) => {
                                        batch.data.extend_from_slice(bytes);
                                    }
                                }
                                batch.cells.push(Some(start..batch.data.len()));
                            }
                            batch.rows.push((base + offset, cell_start..batch.cells.len()));
                        }
                    }
                    Ok(batch)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| StoreError::Backend("parallel SQLite reader panicked".to_owned()))?
            })
            .collect()
    });
    let mut last = RowBatch::default();
    for part in parts {
        let batch = part?;
        if !batch.rows.is_empty() {
            if !last.rows.is_empty() {
                deliver(reply, std::mem::take(&mut last))?;
            }
            last = batch;
        }
    }
    Ok(last)
}


fn push_int(out: &mut Vec<u8>, value: i64) {
    let mut buf = [0u8; 20];
    let mut at = buf.len();
    let negative = value < 0;
    let mut n = value.unsigned_abs();
    loop {
        at -= 1;
        buf[at] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if negative {
        at -= 1;
        buf[at] = b'-';
    }
    out.extend_from_slice(&buf[at..]);
}

fn step(
    connection: &Connection,
    at: usize,
    sql: &str,
    params: &[Value],
    streamed: bool,
    reply: &Reply,
    batch: &mut RowBatch,
) -> Result<(), StoreError> {
    let mut statement = connection.prepare_cached(sql).map_err(backend)?;
    let columns = statement.column_count();
    if columns == 0 {
        statement
            .execute(params_from_iter(params.iter()))
            .map_err(backend)?;
        return Ok(());
    }
    let mut rows = statement
        .query(params_from_iter(params.iter()))
        .map_err(backend)?;
    let mut pending: Option<RowBatch> = None;
    let mut large_read = false;
    while let Some(row) = rows.next().map_err(backend)? {
        if let Some(ready) = pending.take() {
            deliver(reply, ready)?;
        }
        let cell_start = batch.cells.len();
        batch.cells.reserve(columns);
        for column in 0..columns {
            let start = batch.data.len();
            match row.get_ref(column).map_err(backend)? {
                ValueRef::Null => {
                    batch.cells.push(None);
                    continue;
                }
                ValueRef::Integer(number) => push_int(&mut batch.data, number),
                ValueRef::Real(number) => {
                    batch.data.extend_from_slice(number.to_string().as_bytes());
                }
                ValueRef::Text(bytes) | ValueRef::Blob(bytes) => {
                    if bytes.len() >= READ_BATCH_BYTES {
                        batch.data.reserve_exact(bytes.len());
                        large_read = true;
                    }
                    batch.data.extend_from_slice(bytes)
                }
            }
            batch.cells.push(Some(start..batch.data.len()));
        }
        batch.rows.push((at, cell_start..batch.cells.len()));
        if streamed && batch.should_flush() {
            pending = Some(std::mem::take(batch));
        }
    }
    drop(rows);
    drop(statement);
    if large_read {
        let _ = connection.execute_batch(SHRINK_MEMORY);
    }
    if let Some(ready) = pending.take() {
        deliver(reply, ready)?;
    }
    Ok(())
}

fn backend(error: rusqlite::Error) -> StoreError {
    StoreError::Backend(error.to_string())
}

fn stopped() -> StoreError {
    StoreError::Backend("the SQLite thread stopped".to_owned())
}

const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

fn hex_array(values: &[&[u8]]) -> String {
    let mut text = String::from("[");
    for (at, bytes) in values.iter().enumerate() {
        if at > 0 {
            text.push(',');
        }
        text.push('"');
        for byte in *bytes {
            text.push(char::from(HEX_DIGITS[usize::from(byte >> 4)]));
            text.push(char::from(HEX_DIGITS[usize::from(byte & 0x0f)]));
        }
        text.push('"');
    }
    text.push(']');
    text
}

fn bound(param: &SqlParam<'_>) -> Value {
    match *param {
        SqlParam::Text(text) => Value::Text(text.to_owned()),
        SqlParam::Int(value) => Value::Integer(value),
        SqlParam::Bytes(bytes) => Value::Blob(bytes.to_vec()),
        SqlParam::BytesArray(values) => Value::Text(hex_array(values)),
    }
}

fn text(bytes: &[u8]) -> Result<String, StoreError> {
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|error| StoreError::Backend(format!("a SQLite column is not UTF-8 text: {error}")))
}

impl Sql for Sqlite {
    fn transaction<'a>(
        &'a self,
        operation: &'static str,
        statements: &'a [SqlStatement<'a>],
    ) -> StoreFuture<'a, Result<Vec<Vec<SqlRow>>, StoreError>> {
        self.run(SqlAccess::Write, operation, statements)
    }

    fn call_bound(&self) -> Option<Duration> {
        None
    }

    fn row_bytes_max(&self) -> Option<u64> {
        Some(self.row_bytes_max)
    }

    fn run<'a>(
        &'a self,
        access: SqlAccess,
        operation: &'static str,
        statements: &'a [SqlStatement<'a>],
    ) -> StoreFuture<'a, Result<Vec<Vec<SqlRow>>, StoreError>> {
        self.text(access, Settle::Durable, operation, statements)
    }

    fn write<'a>(
        &'a self,
        settle: Settle,
        operation: &'static str,
        statements: &'a [SqlStatement<'a>],
    ) -> StoreFuture<'a, Result<Vec<Vec<SqlRow>>, StoreError>> {
        self.text(SqlAccess::Write, settle, operation, statements)
    }

    fn dialect(&self) -> nanocode_durability_core::SqlDialect {
        nanocode_durability_core::SqlDialect::Sqlite
    }

    fn binary_rows(&self) -> bool {
        true
    }

    fn stream<'a>(
        &'a self,
        access: SqlAccess,
        settle: Settle,
        operation: &'static str,
        statements: &'a [SqlQuery<'a>],
        sink: &'a mut dyn SqlSink,
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        let owned = statements
            .iter()
            .map(|statement| (statement.sql, statement.params.iter().map(bound).collect()))
            .collect();
        let answers = self.submit(access, settle, operation, owned);
        Box::pin(
            async move { drain(answers?, |statement, columns| sink.row(statement, columns)).await },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_ID: AtomicU64 = AtomicU64::new(0);

    struct TempFile {
        dir: PathBuf,
        db: PathBuf,
    }

    impl TempFile {
        fn new(label: &str) -> Self {
            let id = TEST_ID.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "nanocode-store-sqlite-{label}-{}-{id}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).expect("create temp dir");
            let db = dir.join(GATES);
            Self { dir, db }
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn cache_size(conn: &Connection) -> i64 {
        single(conn, "PRAGMA cache_size").expect("read cache_size")
    }

    #[test]
    fn incremental_vacuum_raises_cache_across_batches_and_restores_on_default() {
        let tmp = TempFile::new("vacuum-cache");
        bootstrap(&tmp.db, DEFAULT_BUSY).expect("bootstrap");
        let conn = Connection::open(&tmp.db).expect("open");
        let mut level = configure_connection(&conn, false, Synchronous::Full, false)
            .expect("configure connection");
        let writer = Writer::new(&tmp.db, DEFAULT_BUSY).expect("writer");
        let mut cache = CacheMode::Default;

        assert_eq!(cache_size(&conn), -256);

        let noop = run_incremental_vacuum(
            &conn,
            16,
            Synchronous::Full,
            &mut level,
            &mut cache,
            &writer,
        )
        .expect("empty freelist noop");
        assert_eq!(noop, VacuumOutcome::default());
        assert_eq!(cache, CacheMode::Default);
        assert_eq!(cache_size(&conn), -256);

        conn.execute_batch(
            "CREATE TABLE churn(id INTEGER PRIMARY KEY, body BLOB);
             INSERT INTO churn VALUES (1, zeroblob(262144));
             DELETE FROM churn;",
        )
        .expect("seed freelist");

        let batch1 =
            run_incremental_vacuum(&conn, 8, Synchronous::Full, &mut level, &mut cache, &writer)
                .expect("first vacuum batch");
        assert_eq!(batch1.pages_freed, 8);
        assert!(batch1.remaining_freelist > 8);
        assert_eq!(cache, CacheMode::Vacuum);
        assert_eq!(cache_size(&conn), -65_536);

        passive_checkpoint(&conn, &tmp.db, &mut level, Synchronous::Full, false, false)
            .expect("checkpoint without shrink");
        assert_eq!(cache_size(&conn), -65_536);

        let batch2 =
            run_incremental_vacuum(&conn, 8, Synchronous::Full, &mut level, &mut cache, &writer)
                .expect("second vacuum batch");
        assert_eq!(batch2.pages_freed, 8);
        assert_eq!(cache, CacheMode::Vacuum);
        assert_eq!(cache_size(&conn), -65_536);

        set_cache(&conn, &mut cache, CacheMode::Default).expect("restore default cache");
        assert_eq!(cache, CacheMode::Default);
        assert_eq!(cache_size(&conn), -256);
    }

    #[test]
    fn normal_run_restores_default_cache_after_partial_vacuum() {
        block_on(async {
            let tmp = TempFile::new("restore-on-run");
            let db = Sqlite::open(&tmp.db, Synchronous::Full).expect("open sqlite");
            db.run(
                SqlAccess::Write,
                "seed freelist",
                &[
                    SqlStatement {
                        sql: "CREATE TABLE churn(id INTEGER PRIMARY KEY, body BLOB)",
                        params: Vec::new(),
                    },
                    SqlStatement {
                        sql: "INSERT INTO churn VALUES (1, zeroblob(262144))",
                        params: Vec::new(),
                    },
                    SqlStatement {
                        sql: "DELETE FROM churn",
                        params: Vec::new(),
                    },
                ],
            )
            .await
            .expect("seed");

            let partial = db.incremental_vacuum(4).await.expect("partial vacuum");
            assert_eq!(partial.pages_freed, 4);
            assert!(partial.remaining_freelist > 0);

            let rows = db
                .run(
                    SqlAccess::Read,
                    "read cache_size",
                    &[SqlStatement {
                        sql: "PRAGMA cache_size",
                        params: Vec::new(),
                    }],
                )
                .await
                .expect("read cache_size");
            assert_eq!(rows[0][0][0].as_deref(), Some("-256"));
            db.close().await.expect("close");
        });
    }

    #[test]
    fn incremental_vacuum_yields_to_waiting_writer_on_512_and_4096_byte_dbs() {
        use nanocode_sync::future::join;

        for page_size in [512_i64, 4096_i64] {
            block_on(async {
                let tmp = TempFile::new(&format!("yield-{page_size}"));
                if page_size == 512 {
                    let conn = Connection::open(&tmp.db).expect("create 512 B db");
                    conn.execute_batch(
                        "PRAGMA page_size = 512;
                         PRAGMA auto_vacuum = INCREMENTAL;
                         PRAGMA journal_mode = WAL;",
                    )
                    .expect("init 512 B db");
                }
                let live = Sqlite::open(&tmp.db, Synchronous::Full).expect("open live");
                let next = Sqlite::open(&tmp.db, Synchronous::Full).expect("open next");
                let vac = Sqlite::open(&tmp.db, Synchronous::Full).expect("open vac");
                let canonical = tmp.db.canonicalize().expect("canonical path");

                let inspect = Connection::open(&tmp.db).expect("open inspect");
                assert_eq!(
                    single::<i64>(&inspect, "PRAGMA page_size").expect("page_size"),
                    page_size
                );
                live.run(
                    SqlAccess::Write,
                    "seed yield churn",
                    &[
                        SqlStatement {
                            sql: "CREATE TABLE progress(v INTEGER NOT NULL)",
                            params: Vec::new(),
                        },
                        SqlStatement {
                            sql: "INSERT INTO progress VALUES (0)",
                            params: Vec::new(),
                        },
                        SqlStatement {
                            sql: "CREATE TABLE churn(body BLOB)",
                            params: Vec::new(),
                        },
                        SqlStatement {
                            sql: "INSERT INTO churn VALUES (zeroblob(262144))",
                            params: Vec::new(),
                        },
                        SqlStatement {
                            sql: "DELETE FROM churn",
                            params: Vec::new(),
                        },
                    ],
                )
                .await
                .expect("seed");
                let freelist_before = u64::try_from(
                    single::<i64>(&inspect, "PRAGMA freelist_count").expect("freelist"),
                )
                .expect("non-negative freelist");
                assert!(freelist_before > 32);

                live.run(
                    SqlAccess::Autocommit,
                    "hold write turn",
                    &[
                        SqlStatement {
                            sql: "BEGIN IMMEDIATE",
                            params: Vec::new(),
                        },
                        SqlStatement {
                            sql: "UPDATE progress SET v = 1",
                            params: Vec::new(),
                        },
                    ],
                )
                .await
                .expect("begin live");

                let driver = async {
                    assert!(
                        writer::writer_depth(&canonical, 2).await,
                        "vacuum did not queue behind live writer"
                    );
                    let update = [SqlStatement {
                        sql: "UPDATE progress SET v = 2",
                        params: Vec::new(),
                    }];
                    let pending = next.run(SqlAccess::Write, "queued writer", &update);
                    assert!(
                        writer::writer_depth(&canonical, 3).await,
                        "second writer did not queue behind vacuum"
                    );
                    live.run(
                        SqlAccess::Autocommit,
                        "release write turn",
                        &[SqlStatement {
                            sql: "COMMIT",
                            params: Vec::new(),
                        }],
                    )
                    .await
                    .expect("commit live");
                    pending.await.expect("queued writer committed");
                };

                let (vac_out, ()) = join(vac.incremental_vacuum(256), driver).await;
                let vac_out = vac_out.expect("vacuum yielded cleanly");
                assert_eq!(
                    vac_out.pages_freed, 1,
                    "vacuum must yield after 1 page on {page_size} B DB when writer is waiting"
                );
                assert_eq!(vac_out.remaining_freelist, freelist_before - 1);
                assert_eq!(
                    single::<i64>(&inspect, "SELECT v FROM progress").expect("progress"),
                    2
                );

                live.close().await.expect("close live");
                next.close().await.expect("close next");
                vac.close().await.expect("close vac");
            });
        }
    }
}
