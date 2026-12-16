use std::{collections::BTreeMap, fs, path::Path};

use nanocode_gatelog::{
    ADD_ROOT, Entry, SQLITE_SCHEMA, SQLITE_SPAN, Session, cells_key, decode, open_template,
    rebuild_gate_rows, record_key, snapshot_rows_range,
};
use nanocode_platform::TemporaryFile;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};

use crate::{DEFAULT_BUSY, GATES, log_dump::read_transaction};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(PartialEq)]
struct Gate {
    seq: u32,
    body: Vec<u8>,
    chunks: Option<Vec<u8>>,
    root: Option<i64>,
}

#[derive(PartialEq)]
struct Rows {
    root: i64,
    gates: Vec<Gate>,
    spills: Vec<(u32, i64, Vec<u8>)>,
    templates: BTreeMap<Vec<u8>, Vec<u8>>,
}

fn session_root(db: &Connection, session: &Session) -> rusqlite::Result<Option<(i64, i64)>> {
    let key = i64::from_ne_bytes(session.key().to_ne_bytes());
    db.query_row(
        "SELECT slot, root FROM mws_root WHERE session=? AND id=?",
        (key, session.id()),
        |row| Ok((row.get::<_, i64>(0)?, row.get(1)?)),
    )
    .optional()
}

pub fn has_session(home: &Path, id: &str) -> Result<bool> {
    let path = home.join(GATES);
    if !path.try_exists()? {
        return Ok(false);
    }
    let (db, _snapshot) = read_transaction(&path)?;
    Ok(db.table_exists(None, "mws_root")? && session_root(&db, &Session::new(id))?.is_some())
}

fn read(db: &Connection, session: &Session) -> Result<Option<(i64, Rows)>> {
    let Some((slot, root)) = session_root(db, session)? else {
        return Ok(None);
    };
    if slot <= 0 {
        return Err("invalid slot".into());
    }
    let base = slot.checked_mul(SQLITE_SPAN).ok_or("invalid slot")?;
    let last = base.checked_add(SQLITE_SPAN - 1).ok_or("invalid slot")?;
    let gates = db
        .prepare(
            "SELECT id-?1, body, chunks, root FROM mws_gate WHERE id BETWEEN ?1 AND ?2 ORDER BY id",
        )?
        .query_map([base, last], |row| {
            Ok(Gate {
                seq: row.get(0)?,
                body: row.get(1)?,
                chunks: row.get(2)?,
                root: row.get(3)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut spills = Vec::new();
    if db.table_exists(None, "mws_spill")? {
        spills = db.prepare(
            "SELECT gate-?1, piece, body FROM mws_spill WHERE gate BETWEEN ?1 AND ?2 ORDER BY gate, piece",
        )?.query_map([base, last], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
            .collect::<rusqlite::Result<_>>()?;
    }
    let (start, end) = snapshot_rows_range(session);
    let mut templates = db.prepare(
        "SELECT digest, body FROM mws_template WHERE digest IN (?1,?2) OR (digest>=?3 AND digest<?4)",
    )?.query_map([record_key(session), cells_key(session), start, end], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<rusqlite::Result<BTreeMap<Vec<u8>,Vec<u8>>>>()?;
    let mut query = db.prepare("SELECT body FROM mws_template WHERE digest=?")?;
    let live_root = gates.last().and_then(|gate| gate.root).unwrap_or(root);
    let live = &gates[gates.partition_point(|gate| i64::from(gate.seq) < live_root)..];
    let records: Vec<_> = live
        .iter()
        .map(|g| (u64::from(g.seq), g.body.as_slice()))
        .collect();
    for (gate, record) in live.iter().zip(rebuild_gate_rows(session.key(), &records)) {
        let decoded = decode(session.key(), &record?)?;
        if decoded.header.seq != u64::from(gate.seq) {
            return Err("gate sequence mismatch".into());
        }
        for entry in decoded.entries {
            if let Entry::Template(hash) = entry
                && !templates.contains_key(hash.as_slice())
            {
                let body = query.query_row([hash.as_slice()], |row| row.get::<_, Vec<u8>>(0))?;
                open_template(&hash, body.clone())?;
                templates.insert(hash.to_vec(), body);
            }
        }
    }
    Ok(Some((
        slot,
        Rows {
            root,
            gates,
            spills,
            templates,
        },
    )))
}

fn write(db: &mut Connection, session: &Session, slot: i64, rows: &Rows) -> Result<()> {
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    for sql in SQLITE_SCHEMA {
        tx.execute_batch(sql)?;
    }
    if !tx.column_exists(None, c"mws_gate", c"root")? {
        tx.execute_batch(ADD_ROOT)?;
    }
    if let Some((_, current)) = read(&tx, session)? {
        if current != *rows {
            return Err(format!("conflicting session: {}", session.id()).into());
        }
        return Ok(());
    }
    let slot: i64 = tx.query_row(
        "SELECT CASE WHEN EXISTS(SELECT 1 FROM mws_root WHERE slot=?1) THEN max(slot)+1 ELSE ?1 END FROM mws_root",
        [slot], |row| row.get(0),
    )?;
    let base = slot.checked_mul(SQLITE_SPAN).ok_or("invalid slot")?;
    tx.execute(
        "INSERT INTO mws_root(session,slot,root,id) VALUES (?,?,?,?)",
        params![
            i64::from_ne_bytes(session.key().to_ne_bytes()),
            slot,
            rows.root,
            session.id()
        ],
    )?;
    for gate in &rows.gates {
        tx.execute(
            "INSERT INTO mws_gate(id,body,chunks,root) VALUES (?,?,?,?)",
            params![
                base + i64::from(gate.seq),
                gate.body,
                gate.chunks,
                gate.root
            ],
        )?;
    }
    for (seq, piece, body) in &rows.spills {
        tx.execute(
            "INSERT INTO mws_spill(gate,piece,body) VALUES (?,?,?)",
            (base + i64::from(*seq), piece, body),
        )?;
    }
    for (digest, body) in &rows.templates {
        if tx.execute(
            "INSERT INTO mws_template(digest,body) VALUES (?,?) ON CONFLICT DO NOTHING",
            (digest, body),
        )? == 0
            && !tx.query_row(
                "SELECT body=?2 FROM mws_template WHERE digest=?1",
                (digest, body),
                |row| row.get::<_, bool>(0),
            )?
        {
            return Err("conflicting gate template".into());
        }
    }
    tx.commit()?;
    Ok(())
}

pub fn export_session(home: &Path, id: &str, out: &Path) -> Result<()> {
    let path = home.join(GATES);
    let dir = out.parent().ok_or("missing output directory")?;
    let destination = fs::canonicalize(std::env::current_dir()?.join(dir))?
        .join(out.file_name().ok_or("missing output name")?);
    for source in [
        fs::canonicalize(home)?.join(GATES),
        fs::canonicalize(&path)?,
    ] {
        for suffix in ["", "-wal", "-shm", "-journal"] {
            let mut protected = source.as_os_str().to_owned();
            protected.push(suffix);
            if destination
                .as_os_str()
                .as_encoded_bytes()
                .eq_ignore_ascii_case(protected.as_encoded_bytes())
            {
                return Err("cannot overwrite source gate log or sidecars".into());
            }
        }
    }
    let (db, _snapshot) = read_transaction(&path)?;
    let session = Session::new(id);
    let (slot, rows) = read(&db, &session)?.ok_or_else(|| format!("session not found: {id}"))?;
    let file = TemporaryFile::new_in(dir)?;
    write(&mut Connection::open(file.path())?, &session, slot, &rows)?;
    file.persist_noclobber(out)?;
    Ok(())
}

pub fn import_session(home: &Path, path: &Path) -> Result<()> {
    let (db, _snapshot) = read_transaction(path)?;
    let id: String = db.query_row(
        "SELECT min(id) FROM mws_root HAVING count(*)=1",
        [],
        |row| row.get(0),
    )?;
    let session = Session::new(id);
    let (slot, rows) = read(&db, &session)?.ok_or("invalid session archive")?;
    fs::create_dir_all(home)?;
    let mut target = Connection::open(home.join(GATES))?;
    target.busy_timeout(DEFAULT_BUSY)?;
    write(&mut target, &session, slot, &rows)
}
