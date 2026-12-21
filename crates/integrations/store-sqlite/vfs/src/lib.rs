#![cfg(not(target_family = "wasm"))]

use rusqlite::{Connection, Error, OpenFlags, Result, ffi, limits::Limit};
use std::{
    ffi::{CStr, c_char, c_int},
    path::Path,
    ptr,
    sync::OnceLock,
};

const NAME: &CStr = c"nanocode-readonly";

const PERSISTENT_FILES: c_int =
    ffi::SQLITE_OPEN_MAIN_DB | ffi::SQLITE_OPEN_MAIN_JOURNAL | ffi::SQLITE_OPEN_WAL;

const TRANSIENT_FILES: c_int = ffi::SQLITE_OPEN_TEMP_DB
    | ffi::SQLITE_OPEN_TRANSIENT_DB
    | ffi::SQLITE_OPEN_TEMP_JOURNAL
    | ffi::SQLITE_OPEN_SUBJOURNAL;

const PRIVATE_TRANSIENT: c_int = ffi::SQLITE_OPEN_READWRITE
    | ffi::SQLITE_OPEN_CREATE
    | ffi::SQLITE_OPEN_EXCLUSIVE
    | ffi::SQLITE_OPEN_DELETEONCLOSE;

fn open_flags(name: ffi::sqlite3_filename, flags: c_int) -> Option<c_int> {
    if name.is_null() {
        let is_transient = flags & TRANSIENT_FILES != 0
            && flags & (PERSISTENT_FILES | ffi::SQLITE_OPEN_SUPER_JOURNAL) == 0
            && flags & PRIVATE_TRANSIENT == PRIVATE_TRANSIENT
            && flags & ffi::SQLITE_OPEN_READONLY == 0;
        return is_transient.then_some(flags);
    }
    if flags & PERSISTENT_FILES == 0
        || flags & (TRANSIENT_FILES | ffi::SQLITE_OPEN_SUPER_JOURNAL) != 0
        || flags & (ffi::SQLITE_OPEN_DELETEONCLOSE | ffi::SQLITE_OPEN_EXCLUSIVE) != 0
    {
        return None;
    }
    Some(
        flags & !(ffi::SQLITE_OPEN_CREATE | ffi::SQLITE_OPEN_READWRITE) | ffi::SQLITE_OPEN_READONLY,
    )
}

unsafe extern "C" fn open(
    vfs: *mut ffi::sqlite3_vfs,
    name: ffi::sqlite3_filename,
    file: *mut ffi::sqlite3_file,
    flags: c_int,
    out: *mut c_int,
) -> c_int {
    let Some(flags) = open_flags(name, flags) else {
        return ffi::SQLITE_CANTOPEN;
    };
    // SAFETY: register stores the built-in VFS in pAppData and preserves its file size and ABI.
    unsafe {
        let base = (*vfs).pAppData.cast::<ffi::sqlite3_vfs>();
        match (*base).xOpen {
            Some(open) => open(base, name, file, flags, out),
            None => ffi::SQLITE_CANTOPEN,
        }
    }
}

unsafe extern "C" fn delete(_: *mut ffi::sqlite3_vfs, _: *const c_char, _: c_int) -> c_int {
    ffi::SQLITE_READONLY
}

fn register() -> c_int {
    // SAFETY: SQLite owns the built-in VFS for the process lifetime. The registered copy
    // has the same lifetime and its own list link, the only mutable field in the registry.
    unsafe {
        let base = ffi::sqlite3_vfs_find(if cfg!(unix) { c"unix" } else { c"win32" }.as_ptr());
        if base.is_null() {
            return ffi::SQLITE_NOTFOUND;
        }
        let vfs = Box::new(ffi::sqlite3_vfs {
            zName: NAME.as_ptr(),
            pNext: ptr::null_mut(),
            pAppData: base.cast(),
            xOpen: Some(open),
            xDelete: Some(delete),
            ..*base
        });
        ffi::sqlite3_vfs_register(Box::leak(vfs), 0)
    }
}

pub fn reader(db: &Path) -> Result<Connection> {
    static REGISTERED: OnceLock<c_int> = OnceLock::new();
    let rc = *REGISTERED.get_or_init(register);
    if rc != ffi::SQLITE_OK {
        return Err(Error::SqliteFailure(ffi::Error::new(rc), None));
    }
    let mut uri = String::from("file:");
    for &byte in db.as_os_str().as_encoded_bytes() {
        if byte.is_ascii() && !matches!(byte, b'%' | b'?' | b'#') {
            uri.push(char::from(byte));
        } else {
            uri.push_str(&format!("%{byte:02X}"));
        }
    }
    uri.push_str("?readonly_shm=1");
    let connection = Connection::open_with_flags_and_vfs(
        uri,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI,
        NAME,
    )?;
    connection.set_limit(Limit::SQLITE_LIMIT_ATTACHED, 0)?;
    Ok(connection)
}
