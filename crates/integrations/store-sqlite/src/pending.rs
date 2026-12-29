use std::{
    collections::{HashMap, HashSet},
    ffi::OsString,
    fs::{File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, LazyLock, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

use nanocode_durability_core::StoreError;
use nanocode_gatelog::{
    SQLITE_SPAN, Session, cells_key, fork_cut_key, hash, record_key, snapshot_key,
    snapshot_rows_range,
};
use nanocode_sync::{AtomMap, StreamExt, block_on, oneshot, unbounded};
use rusqlite::{Connection, OptionalExtension, params};

use crate::{Level, Synchronous, backend};

const MAGIC: &[u8; 4] = b"NCP2";
const KIND_PENDING: u8 = 1;
const KIND_DONE: u8 = 2;

static SIDECARS: LazyLock<AtomMap<PathBuf, Weak<Sidecar>>> = LazyLock::new(AtomMap::new);
static COMPACT_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitState {
    Committed,
    NotCommitted,
    Unknown,
}

impl CommitState {
    const fn byte(self) -> u8 {
        match self {
            Self::Committed => 1,
            Self::NotCommitted => 2,
            Self::Unknown => 3,
        }
    }

    fn from_byte(byte: u8) -> Result<Self, StoreError> {
        match byte {
            1 => Ok(Self::Committed),
            2 => Ok(Self::NotCommitted),
            3 => Ok(Self::Unknown),
            _ => Err(unavailable("pending commit state is invalid")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingRecord {
    pub database: String,
    pub attempt_id: String,
    pub operation: String,
    pub session: String,
    pub idempotency_key: String,
    pub commit_state: CommitState,
    pub error_class: String,
    pub error_detail: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PendingRecovery {
    pub resolved: Vec<PendingRecord>,
    pub unresolved: Vec<PendingRecord>,
}

pub(crate) struct ActiveSnapshot {
    pub(crate) records: Vec<PendingRecord>,
    pub(crate) has_done: bool,
}

struct DecodedJournal {
    active: Vec<PendingRecord>,
    torn_tail_at: Option<usize>,
    has_done: bool,
}

enum SidecarRequest {
    ReadActive(oneshot::Sender<Result<ActiveSnapshot, StoreError>>),
    Append {
        record: PendingRecord,
        reply: oneshot::Sender<Result<(), StoreError>>,
    },
    MarkDone {
        attempt_id: String,
        idempotency_key: String,
        receipt: String,
        reply: oneshot::Sender<Result<(), StoreError>>,
    },
    Compact(oneshot::Sender<Result<(), StoreError>>),
}

struct Sidecar {
    path: PathBuf,
    requests: unbounded::Sender<SidecarRequest>,
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        self.requests.close();
        SIDECARS.remove_if(&self.path, |entry| std::ptr::eq(entry.as_ptr(), self));
    }
}

fn serve_sidecar(path: PathBuf, mut requests: unbounded::Receiver<SidecarRequest>) {
    while let Some(request) = block_on(requests.next()) {
        match request {
            SidecarRequest::ReadActive(reply) => {
                let _ = reply.send(read_active_from_path(&path));
            }
            SidecarRequest::Append { record, reply } => {
                let result = encode_pending(&record)
                    .and_then(|frame| append_frame(&path, &frame))
                    .map_err(|error| wrap_record_unavailable(&record, error));
                let _ = reply.send(result);
            }
            SidecarRequest::MarkDone {
                attempt_id,
                idempotency_key,
                receipt,
                reply,
            } => {
                let result = encode_done(&attempt_id, &idempotency_key, &receipt)
                    .and_then(|frame| append_frame(&path, &frame))
                    .map_err(|error| {
                        StoreError::PendingMetadataUnavailable(format!(
                            "attempt={attempt_id} idempotency_key={idempotency_key}: {error}"
                        ))
                    });
                let _ = reply.send(result);
            }
            SidecarRequest::Compact(reply) => {
                let _ = reply.send(compact_path(&path));
            }
        }
    }
}

fn sidecar_path_for(database: &Path) -> PathBuf {
    let resolved = match (database.parent(), database.file_name()) {
        (Some(parent), Some(name)) if !parent.as_os_str().is_empty() => parent
            .canonicalize()
            .map_or_else(|_| database.to_path_buf(), |canon| canon.join(name)),
        _ => database.to_path_buf(),
    };
    let mut os: OsString = resolved.into_os_string();
    os.push(".pending");
    PathBuf::from(os)
}

fn open_sidecar(path: PathBuf) -> Result<Arc<Sidecar>, StoreError> {
    if let Some(existing) = SIDECARS.get(&path).and_then(|entry| entry.upgrade()) {
        return Ok(existing);
    }
    let (tx, rx) = unbounded::channel();
    let thread_path = path.clone();
    std::thread::Builder::new()
        .name("nanocode-pending".to_owned())
        .spawn(move || serve_sidecar(thread_path, rx))
        .map_err(|error| unavailable_io("spawn sidecar writer", error))?;
    let candidate = Arc::new(Sidecar {
        path: path.clone(),
        requests: tx,
    });
    Ok(SIDECARS.update(|map| {
        if let Some(existing) = map.get(&path).and_then(Weak::upgrade) {
            return existing;
        }
        map.insert(path.clone(), Arc::downgrade(&candidate));
        Arc::clone(&candidate)
    }))
}

#[derive(Clone)]
pub(crate) struct PendingJournal {
    database: String,
    sidecar: Option<Arc<Sidecar>>,
}

impl PendingJournal {
    pub(crate) fn new(database: &Path) -> Result<Self, StoreError> {
        if database.as_os_str().is_empty() || database == Path::new(":memory:") {
            return Ok(Self::disabled());
        }
        let name = database
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(crate::GATES)
            .to_owned();
        let sidecar = open_sidecar(sidecar_path_for(database))?;
        Ok(Self {
            database: name,
            sidecar: Some(sidecar),
        })
    }

    pub(crate) fn disabled() -> Self {
        Self {
            database: ":memory:".to_owned(),
            sidecar: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_sidecar_path(path: PathBuf, database: &str) -> Result<Self, StoreError> {
        Ok(Self {
            database: database.to_owned(),
            sidecar: Some(open_sidecar(path)?),
        })
    }

    pub(crate) fn database_name(&self) -> &str {
        &self.database
    }

    pub(crate) fn read_active_snapshot(&self) -> Result<ActiveSnapshot, StoreError> {
        let Some(sidecar) = &self.sidecar else {
            return Ok(ActiveSnapshot {
                records: Vec::new(),
                has_done: false,
            });
        };
        let (tx, rx) = oneshot::channel();
        sidecar
            .requests
            .send(SidecarRequest::ReadActive(tx))
            .map_err(|_| unavailable("pending sidecar writer stopped"))?;
        block_on(rx).map_err(|_| unavailable("pending sidecar writer stopped"))?
    }

    #[cfg(test)]
    pub(crate) fn read_active(&self) -> Result<Vec<PendingRecord>, StoreError> {
        self.read_active_snapshot().map(|snapshot| snapshot.records)
    }

    pub(crate) fn append(&self, record: &PendingRecord) -> Result<(), StoreError> {
        let Some(sidecar) = &self.sidecar else {
            return Ok(());
        };
        let (tx, rx) = oneshot::channel();
        sidecar
            .requests
            .send(SidecarRequest::Append {
                record: record.clone(),
                reply: tx,
            })
            .map_err(|_| {
                wrap_record_unavailable(record, unavailable("pending sidecar writer stopped"))
            })?;
        block_on(rx).map_err(|_| {
            wrap_record_unavailable(record, unavailable("pending sidecar writer stopped"))
        })?
    }

    pub(crate) fn mark_done(
        &self,
        record: &PendingRecord,
        receipt: &str,
    ) -> Result<(), StoreError> {
        let Some(sidecar) = &self.sidecar else {
            return Ok(());
        };
        let (tx, rx) = oneshot::channel();
        sidecar
            .requests
            .send(SidecarRequest::MarkDone {
                attempt_id: record.attempt_id.clone(),
                idempotency_key: record.idempotency_key.clone(),
                receipt: receipt.to_owned(),
                reply: tx,
            })
            .map_err(|_| {
                wrap_record_unavailable(record, unavailable("pending sidecar writer stopped"))
            })?;
        block_on(rx).map_err(|_| {
            wrap_record_unavailable(record, unavailable("pending sidecar writer stopped"))
        })?
    }

    pub(crate) fn compact(&self) -> Result<(), StoreError> {
        let Some(sidecar) = &self.sidecar else {
            return Ok(());
        };
        let (tx, rx) = oneshot::channel();
        sidecar
            .requests
            .send(SidecarRequest::Compact(tx))
            .map_err(|_| unavailable("pending sidecar writer stopped"))?;
        block_on(rx).map_err(|_| unavailable("pending sidecar writer stopped"))?
    }
}

pub(crate) fn is_latest_wins_template(operation: &str) -> bool {
    matches!(
        operation,
        "mws_put_record" | "mws_put_cells" | "mws_put_snapshot"
    )
}

pub(crate) fn is_known_gatelog_operation(operation: &str) -> bool {
    matches!(
        operation,
        "mws_prune_session"
            | "mws_claim"
            | "mws_gate"
            | "mws_claim_gate"
            | "mws_put_record"
            | "mws_put_cells"
            | "mws_put_snapshot"
            | "mws_put_template"
    )
}

pub(crate) fn recover_pending(
    connection: &Connection,
    db_path: &Path,
    synchronous: Synchronous,
    current: &mut Level,
    wal_unsynced: &mut bool,
    journal: &PendingJournal,
) -> Result<PendingRecovery, StoreError> {
    let snapshot = journal.read_active_snapshot()?;
    if snapshot.records.is_empty() {
        if snapshot.has_done {
            journal.compact()?;
        }
        return Ok(PendingRecovery::default());
    }
    let mut verified_latest: HashMap<(&str, &str), usize> = HashMap::new();
    for (index, record) in snapshot.records.iter().enumerate() {
        if is_latest_wins_template(&record.operation)
            && verify_receipt(connection, record)
                .map_err(|error| recovery_unavailable(record, "receipt verification", &error))?
                .is_some()
        {
            verified_latest.insert((record.operation.as_str(), record.session.as_str()), index);
        }
    }
    let mut recovery = PendingRecovery::default();
    let mut wal_synced = false;
    for (index, record) in snapshot.records.iter().enumerate() {
        match record.operation.as_str() {
            "close" | "checkpoint" => {
                let checkpointed = crate::passive_checkpoint(
                    connection,
                    db_path,
                    current,
                    synchronous,
                    *wal_unsynced,
                    false,
                )
                .map_err(|error| recovery_unavailable(record, "checkpoint recovery", &error))?;
                if !checkpointed {
                    recovery.unresolved.push(record.clone());
                    continue;
                }
                crate::sync_wal(db_path)
                    .map_err(|error| recovery_unavailable(record, "wal sync recovery", &error))?;
                if synchronous == Synchronous::Full {
                    crate::sync_data(db_path).map_err(|error| {
                        recovery_unavailable(record, "close sync recovery", &error)
                    })?;
                    crate::settled(connection, current, Level::Normal).map_err(|error| {
                        recovery_unavailable(record, "restore synchronous level", &error)
                    })?;
                }
                *wal_unsynced = false;
                wal_synced = true;
                journal.mark_done(record, "checkpoint_verified")?;
                recovery.resolved.push(record.clone());
            }
            _ => {
                let verified = verify_receipt(connection, record)
                    .map_err(|error| recovery_unavailable(record, "receipt verification", &error))?
                    .or_else(|| {
                        (is_latest_wins_template(&record.operation)
                            && verified_latest
                                .get(&(record.operation.as_str(), record.session.as_str()))
                                .is_some_and(|&later| later > index))
                        .then_some("superseded")
                    });
                match verified {
                    Some(receipt) => {
                        if !wal_synced {
                            crate::sync_wal(db_path).map_err(|error| {
                                recovery_unavailable(record, "wal sync before done", &error)
                            })?;
                            *wal_unsynced = false;
                            wal_synced = true;
                        }
                        journal.mark_done(record, receipt)?;
                        recovery.resolved.push(record.clone());
                    }
                    None => {
                        recovery.unresolved.push(record.clone());
                    }
                }
            }
        }
    }
    if !recovery.resolved.is_empty() || snapshot.has_done {
        journal.compact()?;
    }
    Ok(recovery)
}

pub(crate) fn verify_receipt(
    connection: &Connection,
    record: &PendingRecord,
) -> Result<Option<&'static str>, StoreError> {
    match record.operation.as_str() {
        "mws_prune_session" => {
            if !table_exists(connection, "mws_root")? {
                return Ok(None);
            }
            if prune_receipt_verified(connection, &record.session)? {
                Ok(Some("prune_verified"))
            } else {
                Ok(None)
            }
        }
        "mws_claim" => {
            if !table_exists(connection, "mws_root")? {
                return Ok(None);
            }
            let session = Session::new(&record.session);
            let exists: i64 = connection
                .query_row(
                    "SELECT EXISTS (SELECT 1 FROM mws_root WHERE session = ?1 AND id = ?2 AND root >= 0)",
                    params![session.key() as i64, session.id()],
                    |row| row.get(0),
                )
                .map_err(backend)?;
            Ok((exists != 0).then_some("claim_verified"))
        }
        "mws_gate" | "mws_claim_gate" => {
            if !table_exists(connection, "mws_root")? || !table_exists(connection, "mws_gate")? {
                return Ok(None);
            }
            let prefix = format!("{}:{}:", record.operation, record.session);
            let Some(rest) = record.idempotency_key.strip_prefix(&prefix) else {
                return Ok(None);
            };
            let Some((seq_str, digest_part)) = rest.split_once(':') else {
                return Ok(None);
            };
            let Ok(seq) = seq_str.parse::<i64>() else {
                return Ok(None);
            };
            let (canonical_hex, delta_hex) = match digest_part.split_once(':') {
                Some((canonical, delta)) => (canonical, Some(delta)),
                None => (digest_part, None),
            };
            if canonical_hex.is_empty() {
                return Ok(None);
            }
            let session = Session::new(&record.session);
            let stored: Option<Vec<u8>> = connection
                .query_row(
                    "SELECT g.body FROM mws_root m JOIN mws_gate g ON g.id = m.slot * ?3 + ?4 WHERE m.session = ?1 AND m.id = ?2 AND m.root >= 0",
                    params![session.key() as i64, session.id(), SQLITE_SPAN, seq],
                    |row| row.get(0),
                )
                .optional()
                .map_err(backend)?;
            let matched = stored.as_deref().is_some_and(|body| {
                let actual = hex_digest(&hash(body));
                actual == canonical_hex || delta_hex.is_some_and(|expected| actual == expected)
            });
            Ok(matched.then_some("gate_verified"))
        }
        "mws_put_record" | "mws_put_cells" | "mws_put_snapshot" => {
            if !table_exists(connection, "mws_template")? {
                return Ok(None);
            }
            let prefix = format!("{}:{}:", record.operation, record.session);
            let Some(expected_hex) = record.idempotency_key.strip_prefix(&prefix) else {
                return Ok(None);
            };
            let session = Session::new(&record.session);
            let key = match record.operation.as_str() {
                "mws_put_record" => record_key(&session),
                "mws_put_cells" => cells_key(&session),
                "mws_put_snapshot" => snapshot_key(&session),
                _ => return Ok(None),
            };
            let stored: Option<Vec<u8>> = connection
                .query_row(
                    "SELECT body FROM mws_template WHERE digest = ?1",
                    params![key],
                    |row| row.get(0),
                )
                .optional()
                .map_err(backend)?;
            let matched = stored
                .as_deref()
                .is_some_and(|body| hex_digest(&hash(body)) == expected_hex);
            Ok(matched.then_some("template_verified"))
        }
        "mws_put_template" => {
            if !table_exists(connection, "mws_template")? {
                return Ok(None);
            }
            let Some(hex) = record.idempotency_key.strip_prefix("mws_put_template:") else {
                return Ok(None);
            };
            let Some(digest) = decode_hex(hex) else {
                return Ok(None);
            };
            let exists: i64 = connection
                .query_row(
                    "SELECT EXISTS (SELECT 1 FROM mws_template WHERE digest = ?1)",
                    params![digest],
                    |row| row.get(0),
                )
                .map_err(backend)?;
            Ok((exists != 0).then_some("template_verified"))
        }
        _ => Ok(None),
    }
}

fn table_exists(connection: &Connection, table: &str) -> Result<bool, StoreError> {
    let count: i64 = connection
        .query_row(
            "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
            params![table],
            |row| row.get(0),
        )
        .map_err(backend)?;
    Ok(count > 0)
}

fn prune_receipt_verified(connection: &Connection, session_id: &str) -> Result<bool, StoreError> {
    let session = Session::new(session_id);
    let key = session.key() as i64;
    let id = session.id();
    let root_present: i64 = connection
        .query_row(
            "SELECT EXISTS (SELECT 1 FROM mws_root WHERE session = ?1 AND id = ?2)",
            params![key, id],
            |row| row.get(0),
        )
        .map_err(backend)?;
    if root_present != 0 {
        return Ok(false);
    }
    if table_exists(connection, "mws_prune_cursor")? {
        let cursor_present: i64 = connection
            .query_row(
                "SELECT EXISTS (SELECT 1 FROM mws_prune_cursor WHERE session = ?1)",
                params![key],
                |row| row.get(0),
            )
            .map_err(backend)?;
        if cursor_present != 0 {
            return Ok(false);
        }
    }
    if table_exists(connection, "mws_template")? {
        let record_k = record_key(&session);
        let cells_k = cells_key(&session);
        let fork_cut_k = fork_cut_key(id);
        let (snap_start, snap_end) = snapshot_rows_range(&session);
        let template_present: i64 = connection
            .query_row(
                "SELECT EXISTS (SELECT 1 FROM mws_template WHERE digest IN (?1, ?2, ?3) OR (digest >= ?4 AND digest < ?5))",
                params![record_k, cells_k, fork_cut_k, snap_start, snap_end],
                |row| row.get(0),
            )
            .map_err(backend)?;
        if template_present != 0 {
            return Ok(false);
        }
    }
    Ok(true)
}

fn recovery_unavailable(record: &PendingRecord, action: &str, error: &StoreError) -> StoreError {
    StoreError::PendingMetadataUnavailable(format!(
        "attempt={} operation={} session={} idempotency_key={}: {action}: {error}",
        record.attempt_id, record.operation, record.session, record.idempotency_key
    ))
}

fn wrap_record_unavailable(record: &PendingRecord, error: StoreError) -> StoreError {
    StoreError::PendingMetadataUnavailable(format!(
        "attempt={} operation={} session={} idempotency_key={}: {error} (cause: {})",
        record.attempt_id,
        record.operation,
        record.session,
        record.idempotency_key,
        record.error_detail
    ))
}

fn read_active_from_path(path: &Path) -> Result<ActiveSnapshot, StoreError> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(ActiveSnapshot {
                records: Vec::new(),
                has_done: false,
            });
        }
        Err(error) => return Err(unavailable_io("open", error)),
    };
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|error| unavailable_io("read", error))?;
    drop(file);
    let decoded = decode_active(&bytes)?;
    if let Some(valid_len) = decoded.torn_tail_at {
        let truncated = OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|error| unavailable_io("open for tail truncate", error))?;
        truncated
            .set_len(valid_len as u64)
            .map_err(|error| unavailable_io("truncate torn tail", error))?;
        truncated
            .sync_data()
            .map_err(|error| unavailable_io("fsync truncated tail", error))?;
    }
    Ok(ActiveSnapshot {
        records: decoded.active,
        has_done: decoded.has_done,
    })
}

fn append_frame(path: &Path, frame: &[u8]) -> Result<(), StoreError> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|error| unavailable_io("open for append", error))?;
    let previous_len = file
        .metadata()
        .map_err(|error| unavailable_io("stat before append", error))?
        .len();
    if let Err(error) = file.write_all(frame) {
        let _ = file.set_len(previous_len);
        let _ = file.sync_data();
        return Err(unavailable_io("append", error));
    }
    if let Err(error) = file.sync_data() {
        let _ = file.set_len(previous_len);
        let _ = file.sync_data();
        return Err(unavailable_io("fsync", error));
    }
    Ok(())
}

fn compact_path(path: &Path) -> Result<(), StoreError> {
    if !path.exists() {
        return Ok(());
    }
    let snapshot = read_active_from_path(path)?;
    let mut compacted = Vec::new();
    for record in &snapshot.records {
        compacted.extend_from_slice(&encode_pending(record)?);
    }
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(format!(
        ".compact.{}.{}.tmp",
        std::process::id(),
        COMPACT_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp_path = PathBuf::from(tmp_os);
    let write_res = (|| -> io::Result<()> {
        let mut tmp = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp_path)?;
        tmp.write_all(&compacted)?;
        tmp.sync_data()?;
        Ok(())
    })();
    if let Err(error) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(unavailable_io("write compacted sidecar", error));
    }
    if let Err(error) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(unavailable_io("rename compacted sidecar", error));
    }
    #[cfg(unix)]
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && let Ok(dir) = File::open(parent)
    {
        let _ = dir.sync_all();
    }
    Ok(())
}

fn unavailable(detail: &str) -> StoreError {
    StoreError::PendingMetadataUnavailable(detail.to_owned())
}

fn unavailable_io(action: &str, error: io::Error) -> StoreError {
    StoreError::PendingMetadataUnavailable(format!("{action}: {error}"))
}

fn push_field(payload: &mut Vec<u8>, field: &str) -> Result<(), StoreError> {
    let bytes = field.as_bytes();
    let length =
        u32::try_from(bytes.len()).map_err(|_| unavailable("pending field is too long"))?;
    payload.extend_from_slice(&length.to_le_bytes());
    payload.extend_from_slice(bytes);
    Ok(())
}

fn take_field(payload: &[u8], cursor: &mut usize) -> Result<String, StoreError> {
    let end = cursor
        .checked_add(4)
        .ok_or_else(|| unavailable("pending field length overflowed"))?;
    let length = payload
        .get(*cursor..end)
        .and_then(|bytes| <[u8; 4]>::try_from(bytes).ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| unavailable("pending field length is truncated"))?;
    *cursor = end;
    let length = usize::try_from(length).map_err(|_| unavailable("pending field is too long"))?;
    let end = cursor
        .checked_add(length)
        .ok_or_else(|| unavailable("pending field overflowed"))?;
    let bytes = payload
        .get(*cursor..end)
        .ok_or_else(|| unavailable("pending field is truncated"))?;
    *cursor = end;
    String::from_utf8(bytes.to_vec()).map_err(|_| unavailable("pending field is not UTF-8"))
}

fn checksum(bytes: &[u8]) -> u32 {
    bytes.iter().fold(2_166_136_261_u32, |hash, byte| {
        hash.wrapping_mul(16_777_619) ^ u32::from(*byte)
    })
}

fn wrap_frame(payload: &[u8]) -> Result<Vec<u8>, StoreError> {
    let length =
        u32::try_from(payload.len()).map_err(|_| unavailable("pending record is too long"))?;
    let mut frame = Vec::with_capacity(12 + payload.len());
    frame.extend_from_slice(MAGIC);
    frame.extend_from_slice(&length.to_le_bytes());
    frame.extend_from_slice(&checksum(payload).to_le_bytes());
    frame.extend_from_slice(payload);
    Ok(frame)
}

fn encode_pending(record: &PendingRecord) -> Result<Vec<u8>, StoreError> {
    let mut payload = Vec::new();
    payload.push(KIND_PENDING);
    payload.push(record.commit_state.byte());
    for field in [
        &record.database,
        &record.attempt_id,
        &record.operation,
        &record.session,
        &record.idempotency_key,
        &record.error_class,
        &record.error_detail,
    ] {
        push_field(&mut payload, field)?;
    }
    wrap_frame(&payload)
}

fn encode_done(
    attempt_id: &str,
    idempotency_key: &str,
    receipt: &str,
) -> Result<Vec<u8>, StoreError> {
    let mut payload = Vec::new();
    payload.push(KIND_DONE);
    for field in [attempt_id, idempotency_key, receipt] {
        push_field(&mut payload, field)?;
    }
    wrap_frame(&payload)
}

fn decode_active(bytes: &[u8]) -> Result<DecodedJournal, StoreError> {
    let mut pending = Vec::new();
    let mut done_attempts = HashSet::new();
    let mut torn_tail_at = None;
    let mut has_done = false;
    let mut cursor = 0_usize;
    while cursor < bytes.len() {
        let remaining = &bytes[cursor..];
        if remaining.len() < 12 {
            let prefix_len = remaining.len().min(MAGIC.len());
            if remaining[..prefix_len] == MAGIC[..prefix_len] {
                torn_tail_at = Some(cursor);
                break;
            }
            return Err(unavailable("pending record magic is invalid"));
        }
        let header = &remaining[..12];
        if header.get(..4) != Some(MAGIC) {
            return Err(unavailable("pending record magic is invalid"));
        }
        let length = header
            .get(4..8)
            .and_then(|value| <[u8; 4]>::try_from(value).ok())
            .map(u32::from_le_bytes)
            .ok_or_else(|| unavailable("pending record length is invalid"))?;
        let length =
            usize::try_from(length).map_err(|_| unavailable("pending record is too long"))?;
        let header_end = cursor
            .checked_add(12)
            .ok_or_else(|| unavailable("pending header overflowed"))?;
        let end = match header_end.checked_add(length) {
            Some(end) if end <= bytes.len() => end,
            _ => {
                torn_tail_at = Some(cursor);
                break;
            }
        };
        let payload = &bytes[header_end..end];
        let expected = header
            .get(8..12)
            .and_then(|value| <[u8; 4]>::try_from(value).ok())
            .map(u32::from_le_bytes)
            .ok_or_else(|| unavailable("pending checksum is invalid"))?;
        if checksum(payload) != expected {
            return Err(unavailable("pending checksum does not match"));
        }
        let kind = payload
            .first()
            .copied()
            .ok_or_else(|| unavailable("pending record has no kind"))?;
        match kind {
            KIND_PENDING => {
                let state = payload
                    .get(1)
                    .copied()
                    .ok_or_else(|| unavailable("pending record has no commit state"))?;
                let mut field_cursor = 2_usize;
                let database = take_field(payload, &mut field_cursor)?;
                let attempt_id = take_field(payload, &mut field_cursor)?;
                let operation = take_field(payload, &mut field_cursor)?;
                let session = take_field(payload, &mut field_cursor)?;
                let idempotency_key = take_field(payload, &mut field_cursor)?;
                let error_class = take_field(payload, &mut field_cursor)?;
                let error_detail = take_field(payload, &mut field_cursor)?;
                if field_cursor != payload.len() {
                    return Err(unavailable("pending record has trailing bytes"));
                }
                pending.push(PendingRecord {
                    database,
                    attempt_id,
                    operation,
                    session,
                    idempotency_key,
                    commit_state: CommitState::from_byte(state)?,
                    error_class,
                    error_detail,
                });
            }
            KIND_DONE => {
                let mut field_cursor = 1_usize;
                let attempt_id = take_field(payload, &mut field_cursor)?;
                let _idempotency_key = take_field(payload, &mut field_cursor)?;
                let _receipt = take_field(payload, &mut field_cursor)?;
                if field_cursor != payload.len() {
                    return Err(unavailable("pending done record has trailing bytes"));
                }
                has_done = true;
                done_attempts.insert(attempt_id);
            }
            _ => return Err(unavailable("pending record kind is invalid")),
        }
        cursor = end;
    }
    let active = pending
        .into_iter()
        .filter(|record| !done_attempts.contains(&record.attempt_id))
        .collect();
    Ok(DecodedJournal {
        active,
        torn_tail_at,
        has_done,
    })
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

fn decode_hex(hex: &str) -> Option<Vec<u8>> {
    if !hex.len().is_multiple_of(2) {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for &[hi, lo] in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(hi)?;
        let lo = hex_nibble(lo)?;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

const fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn journal_round_trips_a_checksummed_record() {
        let path = std::env::temp_dir().join(format!("nanocode-pending-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let journal = PendingJournal::for_sidecar_path(path.clone(), "gates.sqlite").expect("open");
        let record = PendingRecord {
            database: "gates.sqlite".to_owned(),
            attempt_id: "attempt-1".to_owned(),
            operation: "close".to_owned(),
            session: "gates.sqlite".to_owned(),
            idempotency_key: "close:gates.sqlite".to_owned(),
            commit_state: CommitState::Unknown,
            error_class: "busy".to_owned(),
            error_detail: "database is locked".to_owned(),
        };
        journal.append(&record).expect("append");
        assert_eq!(journal.read_active().expect("recover"), vec![record]);
        drop(journal);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn journal_rejects_checksum_corruption() {
        let path =
            std::env::temp_dir().join(format!("nanocode-pending-corrupt-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let journal = PendingJournal::for_sidecar_path(path.clone(), "gates.sqlite").expect("open");
        let record = PendingRecord {
            database: "gates.sqlite".to_owned(),
            attempt_id: "attempt-1".to_owned(),
            operation: "mws_put_record".to_owned(),
            session: "session-a".to_owned(),
            idempotency_key: "mws_put_record:session-a:abc".to_owned(),
            commit_state: CommitState::NotCommitted,
            error_class: "busy".to_owned(),
            error_detail: "locked".to_owned(),
        };
        journal.append(&record).expect("append");
        let mut bytes = std::fs::read(&path).expect("read");
        if let Some(last) = bytes.last_mut() {
            *last ^= 1;
        }
        std::fs::write(&path, bytes).expect("corrupt");
        assert!(matches!(
            journal.read_active(),
            Err(StoreError::PendingMetadataUnavailable(_))
        ));
        drop(journal);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn journal_mark_done_resolves_only_matching_attempt() {
        let path =
            std::env::temp_dir().join(format!("nanocode-pending-done-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let journal = PendingJournal::for_sidecar_path(path.clone(), "gates.sqlite").expect("open");
        let first = PendingRecord {
            database: "gates.sqlite".to_owned(),
            attempt_id: "attempt-1".to_owned(),
            operation: "mws_prune_session".to_owned(),
            session: "sess-1".to_owned(),
            idempotency_key: "mws_prune_session:sess-1".to_owned(),
            commit_state: CommitState::NotCommitted,
            error_class: "busy".to_owned(),
            error_detail: "locked".to_owned(),
        };
        let second = PendingRecord {
            database: "gates.sqlite".to_owned(),
            attempt_id: "attempt-2".to_owned(),
            operation: "mws_gate".to_owned(),
            session: "sess-2".to_owned(),
            idempotency_key: "mws_gate:sess-2:3:deadbeef".to_owned(),
            commit_state: CommitState::Unknown,
            error_class: "backend".to_owned(),
            error_detail: "io error".to_owned(),
        };
        journal.append(&first).expect("append first");
        journal.append(&second).expect("append second");
        journal
            .mark_done(&first, "prune_verified")
            .expect("mark first done");
        assert_eq!(journal.read_active().expect("active"), vec![second]);
        drop(journal);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn journal_recovers_valid_frame_and_truncates_torn_trailing_frame() {
        let path =
            std::env::temp_dir().join(format!("nanocode-pending-torn-tail-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let journal = PendingJournal::for_sidecar_path(path.clone(), "gates.sqlite").expect("open");
        let first = PendingRecord {
            database: "gates.sqlite".to_owned(),
            attempt_id: "attempt-1".to_owned(),
            operation: "mws_put_record".to_owned(),
            session: "sess-1".to_owned(),
            idempotency_key: "mws_put_record:sess-1:abc".to_owned(),
            commit_state: CommitState::NotCommitted,
            error_class: "busy".to_owned(),
            error_detail: "database is locked".to_owned(),
        };
        let second = PendingRecord {
            database: "gates.sqlite".to_owned(),
            attempt_id: "attempt-2".to_owned(),
            operation: "mws_put_record".to_owned(),
            session: "sess-2".to_owned(),
            idempotency_key: "mws_put_record:sess-2:def".to_owned(),
            commit_state: CommitState::Unknown,
            error_class: "backend".to_owned(),
            error_detail: "enospc".to_owned(),
        };
        journal.append(&first).expect("append first");
        let valid_len = std::fs::metadata(&path).expect("meta").len();
        let encoded_second = encode_pending(&second).expect("encode second");
        let mut bytes = std::fs::read(&path).expect("read");
        bytes.extend_from_slice(&encoded_second[..encoded_second.len() / 2]);
        std::fs::write(&path, &bytes).expect("write torn payload");

        assert_eq!(
            journal.read_active().expect("recover past torn tail"),
            vec![first.clone()]
        );
        assert_eq!(
            std::fs::metadata(&path).expect("meta after truncate").len(),
            valid_len
        );

        let mut bytes = std::fs::read(&path).expect("read again");
        bytes.extend_from_slice(&encoded_second[..6]);
        std::fs::write(&path, &bytes).expect("write torn header");
        assert_eq!(
            journal.read_active().expect("recover past torn header"),
            vec![first]
        );
        assert_eq!(
            std::fs::metadata(&path)
                .expect("meta after header truncate")
                .len(),
            valid_len
        );

        drop(journal);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn journal_rejects_mid_file_checksum_corruption() {
        let path = std::env::temp_dir().join(format!(
            "nanocode-pending-mid-corrupt-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        let journal = PendingJournal::for_sidecar_path(path.clone(), "gates.sqlite").expect("open");
        let first = PendingRecord {
            database: "gates.sqlite".to_owned(),
            attempt_id: "attempt-1".to_owned(),
            operation: "mws_put_record".to_owned(),
            session: "sess-1".to_owned(),
            idempotency_key: "mws_put_record:sess-1:abc".to_owned(),
            commit_state: CommitState::NotCommitted,
            error_class: "busy".to_owned(),
            error_detail: "locked".to_owned(),
        };
        let second = PendingRecord {
            database: "gates.sqlite".to_owned(),
            attempt_id: "attempt-2".to_owned(),
            operation: "mws_put_record".to_owned(),
            session: "sess-2".to_owned(),
            idempotency_key: "mws_put_record:sess-2:def".to_owned(),
            commit_state: CommitState::NotCommitted,
            error_class: "busy".to_owned(),
            error_detail: "locked".to_owned(),
        };
        journal.append(&first).expect("append first");
        let first_len = std::fs::metadata(&path).expect("meta").len() as usize;
        journal.append(&second).expect("append second");
        let mut bytes = std::fs::read(&path).expect("read");
        bytes[first_len - 1] ^= 1;
        std::fs::write(&path, bytes).expect("corrupt mid-file");
        assert!(matches!(
            journal.read_active(),
            Err(StoreError::PendingMetadataUnavailable(_))
        ));
        drop(journal);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn journal_compacts_resolved_history_atomically() {
        let path =
            std::env::temp_dir().join(format!("nanocode-pending-compact-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let journal = PendingJournal::for_sidecar_path(path.clone(), "gates.sqlite").expect("open");
        let first = PendingRecord {
            database: "gates.sqlite".to_owned(),
            attempt_id: "attempt-1".to_owned(),
            operation: "mws_put_record".to_owned(),
            session: "sess-1".to_owned(),
            idempotency_key: "mws_put_record:sess-1:abc".to_owned(),
            commit_state: CommitState::NotCommitted,
            error_class: "busy".to_owned(),
            error_detail: "locked".to_owned(),
        };
        let second = PendingRecord {
            database: "gates.sqlite".to_owned(),
            attempt_id: "attempt-2".to_owned(),
            operation: "mws_put_record".to_owned(),
            session: "sess-2".to_owned(),
            idempotency_key: "mws_put_record:sess-2:def".to_owned(),
            commit_state: CommitState::NotCommitted,
            error_class: "busy".to_owned(),
            error_detail: "locked".to_owned(),
        };
        journal.append(&first).expect("append first");
        journal.append(&second).expect("append second");
        journal
            .mark_done(&first, "template_verified")
            .expect("done");
        let before = std::fs::metadata(&path).expect("meta before").len();
        journal.compact().expect("compact one left");
        let after = std::fs::metadata(&path).expect("meta after").len();
        assert!(after < before);
        assert_eq!(journal.read_active().expect("active"), vec![second.clone()]);

        journal
            .mark_done(&second, "template_verified")
            .expect("done 2");
        journal.compact().expect("compact empty");
        assert_eq!(std::fs::metadata(&path).expect("meta empty").len(), 0);
        assert!(journal.read_active().expect("empty").is_empty());
        drop(journal);
        let _ = std::fs::remove_file(path);
    }
}
