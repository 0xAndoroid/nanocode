use crate::windows_sys::Win32::{
    Foundation::{
        DUPLICATE_SAME_ACCESS, DuplicateHandle, ERROR_ACCESS_DENIED, ERROR_INSUFFICIENT_BUFFER,
        ERROR_INVALID_PARAMETER, ERROR_SUCCESS, FALSE, FILETIME, GetLastError, HANDLE, HLOCAL,
        INVALID_HANDLE_VALUE, LocalFree, STILL_ACTIVE, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT,
    },
    Security::{
        ACL,
        Authorization::{
            ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW,
            SDDL_REVISION_1, SE_FILE_OBJECT, SetNamedSecurityInfoW,
        },
        DACL_SECURITY_INFORMATION, GetSecurityDescriptorDacl, GetTokenInformation,
        PROTECTED_DACL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, TOKEN_QUERY, TOKEN_USER,
        TokenUser,
    },
    Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, CreateFileW, FILE_ATTRIBUTE_DIRECTORY,
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_ATTRIBUTE_TAG_INFO, FILE_BASIC_INFO,
        FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_ID_INFO,
        FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
        FileAttributeTagInfo, FileBasicInfo, FileIdInfo, GetFileInformationByHandle,
        GetFileInformationByHandleEx, OPEN_EXISTING, SYNCHRONIZE,
    },
    System::Threading::{
        GetCurrentProcess, GetExitCodeProcess, GetProcessTimes, INFINITE, OpenProcess,
        OpenProcessToken, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_TERMINATE, TerminateProcess,
        WaitForSingleObject,
    },
};
use std::{
    ffi::c_void,
    io, mem,
    os::windows::{
        ffi::OsStrExt as _,
        io::{AsRawHandle as _, FromRawHandle as _, OwnedHandle},
    },
    path::Path,
    ptr,
    time::Duration,
};

const WINDOWS_TO_UNIX_EPOCH_100NS: i128 = 116_444_736_000_000_000;
const REPARSE_TAG_NAME_SURROGATE_BIT: u32 = 0x2000_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileIdentity {
    pub volume_serial: u64,
    pub file_id: u128,
    pub creation_time_ns: i128,
}

struct LocalAlloc<T>(*mut T);

impl<T> Drop for LocalAlloc<T> {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was allocated by a Win32 API that documents `LocalFree` ownership.
            unsafe { LocalFree(self.0.cast::<c_void>() as HLOCAL) };
        }
    }
}

fn encode_wide_null(path: &Path) -> io::Result<Vec<u16>> {
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Windows path cannot contain a NUL code unit",
        ));
    }
    wide.push(0);
    Ok(wide)
}

fn current_user_sid_string() -> io::Result<String> {
    let mut raw_token: HANDLE = ptr::null_mut();
    // SAFETY: `GetCurrentProcess()` returns the valid current-process pseudo-handle and `raw_token` is writable.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &raw mut raw_token) } == FALSE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `OpenProcessToken` succeeded and transferred ownership of `raw_token`.
    let token = unsafe { OwnedHandle::from_raw_handle(raw_token) };

    let mut needed: u32 = 0;
    // SAFETY: Querying required buffer length with a null buffer and zero length is documented for `GetTokenInformation`.
    let probe = unsafe {
        GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            ptr::null_mut(),
            0,
            &raw mut needed,
        )
    };
    if probe != FALSE || needed == 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `GetLastError` reads the calling thread's last Win32 error code.
    let probe_err = unsafe { GetLastError() };
    if probe_err != ERROR_INSUFFICIENT_BUFFER {
        return Err(io::Error::from_raw_os_error(
            i32::try_from(probe_err).expect("Win32 error fits i32"),
        ));
    }

    let needed_usize = usize::try_from(needed).expect("token buffer length fits usize");
    if needed_usize < mem::size_of::<TOKEN_USER>() {
        return Err(io::Error::other(
            "Windows TokenUser buffer unexpectedly short",
        ));
    }
    let words = needed_usize.div_ceil(mem::size_of::<u64>());
    let mut buffer = vec![0_u64; words];
    let mut written: u32 = 0;
    // SAFETY: `buffer` is 8-byte aligned and at least `needed` bytes long.
    let ok = unsafe {
        GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            buffer.as_mut_ptr().cast::<c_void>(),
            needed,
            &raw mut written,
        )
    };
    if ok == FALSE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `GetTokenInformation(TokenUser)` initialized a `TOKEN_USER` at the start of `buffer`.
    let sid = unsafe { (*buffer.as_ptr().cast::<TOKEN_USER>()).User.Sid };
    if sid.is_null() {
        return Err(io::Error::other("Windows TokenUser returned null SID"));
    }

    let mut raw_sid: *mut u16 = ptr::null_mut();
    // SAFETY: `sid` points into `buffer` which remains alive; `ConvertSidToStringSidW` allocates `raw_sid` via LocalAlloc.
    if unsafe { ConvertSidToStringSidW(sid, &raw mut raw_sid) } == FALSE {
        return Err(io::Error::last_os_error());
    }
    let sid_guard = LocalAlloc(raw_sid);
    if sid_guard.0.is_null() {
        return Err(io::Error::other("ConvertSidToStringSidW returned null"));
    }
    let mut len = 0usize;
    // SAFETY: `ConvertSidToStringSidW` returns a NUL-terminated UTF-16 string.
    while unsafe { *sid_guard.0.add(len) } != 0 {
        len += 1;
    }
    // SAFETY: `sid_guard.0` points to `len` initialized UTF-16 code units before the NUL terminator.
    let units = unsafe { std::slice::from_raw_parts(sid_guard.0, len) };
    String::from_utf16(units).map_err(io::Error::other)
}

fn restrict_private_path(path: &Path, is_dir: bool) -> io::Result<()> {
    let path_wide = encode_wide_null(path)?;
    let sid = current_user_sid_string()?;
    let sddl = if is_dir {
        format!("D:P(A;OICI;FA;;;{sid})")
    } else {
        format!("D:P(A;;FA;;;{sid})")
    };
    let sddl_wide: Vec<u16> = sddl.encode_utf16().chain(Some(0)).collect();

    let mut raw_sd: PSECURITY_DESCRIPTOR = ptr::null_mut();
    // SAFETY: `sddl_wide` is NUL-terminated UTF-16; the returned descriptor is freed via `LocalFree`.
    let parsed = unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl_wide.as_ptr(),
            SDDL_REVISION_1,
            &raw mut raw_sd,
            ptr::null_mut(),
        )
    };
    if parsed == FALSE {
        return Err(io::Error::last_os_error());
    }
    let sd = LocalAlloc(raw_sd);

    let mut dacl_present = FALSE;
    let mut dacl: *mut ACL = ptr::null_mut();
    let mut dacl_defaulted = FALSE;
    // SAFETY: `sd.0` is a valid security descriptor owned by `sd`.
    let got_dacl = unsafe {
        GetSecurityDescriptorDacl(
            sd.0,
            &raw mut dacl_present,
            &raw mut dacl,
            &raw mut dacl_defaulted,
        )
    };
    if got_dacl == FALSE {
        return Err(io::Error::last_os_error());
    }
    if dacl_present == FALSE || dacl.is_null() {
        return Err(io::Error::other("private SDDL did not produce a DACL"));
    }

    // SAFETY: `path_wide` is NUL-terminated UTF-16 and `dacl` remains valid while `sd` is alive.
    let status = unsafe {
        SetNamedSecurityInfoW(
            path_wide.as_ptr(),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
            ptr::null_mut(),
            ptr::null_mut(),
            dacl,
            ptr::null(),
        )
    };
    if status != ERROR_SUCCESS {
        return Err(io::Error::from_raw_os_error(
            i32::try_from(status).expect("Win32 error fits i32"),
        ));
    }
    Ok(())
}

pub fn restrict_private_file(path: &Path) -> io::Result<()> {
    restrict_private_path(path, false)
}

pub fn restrict_private_dir(path: &Path) -> io::Result<()> {
    restrict_private_path(path, true)
}

const fn filetime_to_u64(ft: FILETIME) -> u64 {
    ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64)
}

// For a regular file, the only kind pyrepl keys a lease on, this matches CPython 3.13
// `os.lstat(path)` on Windows (`st_dev`, `st_ino`, `st_ctime_ns`). Directories and
// name-surrogate reparse points return `Ok(None)`.
pub fn file_identity(path: &Path) -> io::Result<Option<FileIdentity>> {
    let wide = encode_wide_null(path)?;
    // SAFETY: `wide` is NUL-terminated UTF-16; `OPEN_EXISTING` opens without modifying the file.
    let raw = unsafe {
        CreateFileW(
            wide.as_ptr(),
            FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            ptr::null_mut(),
        )
    };
    if raw == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `CreateFileW` returned a valid owned handle.
    let handle = unsafe { OwnedHandle::from_raw_handle(raw) };

    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: `handle` is open and `info` is a valid writable `BY_HANDLE_FILE_INFORMATION`.
    if unsafe { GetFileInformationByHandle(handle.as_raw_handle(), &raw mut info) } == FALSE {
        return Err(io::Error::last_os_error());
    }
    if info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY != 0 {
        return Ok(None);
    }
    if info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        let mut tag = FILE_ATTRIBUTE_TAG_INFO::default();
        let tag_size = u32::try_from(mem::size_of::<FILE_ATTRIBUTE_TAG_INFO>())
            .expect("FILE_ATTRIBUTE_TAG_INFO fits u32");
        // SAFETY: `handle` is open and `tag` has exact size `tag_size`.
        if unsafe {
            GetFileInformationByHandleEx(
                handle.as_raw_handle(),
                FileAttributeTagInfo,
                (&raw mut tag).cast::<c_void>(),
                tag_size,
            )
        } != FALSE
            && tag.ReparseTag & REPARSE_TAG_NAME_SURROGATE_BIT != 0
        {
            return Ok(None);
        }
    }

    let mut basic = FILE_BASIC_INFO::default();
    let basic_size =
        u32::try_from(mem::size_of::<FILE_BASIC_INFO>()).expect("FILE_BASIC_INFO fits u32");
    // SAFETY: `handle` is open and `basic` has exact size `basic_size`.
    let creation_100ns = if unsafe {
        GetFileInformationByHandleEx(
            handle.as_raw_handle(),
            FileBasicInfo,
            (&raw mut basic).cast::<c_void>(),
            basic_size,
        )
    } != FALSE
    {
        i128::from(basic.CreationTime)
    } else {
        i128::from(filetime_to_u64(info.ftCreationTime))
    };
    let creation_time_ns = (creation_100ns - WINDOWS_TO_UNIX_EPOCH_100NS) * 100;

    let mut id_info = FILE_ID_INFO::default();
    let id_size = u32::try_from(mem::size_of::<FILE_ID_INFO>()).expect("FILE_ID_INFO fits u32");
    // SAFETY: `handle` is open and `id_info` has exact size `id_size`.
    let has_id_info = unsafe {
        GetFileInformationByHandleEx(
            handle.as_raw_handle(),
            FileIdInfo,
            (&raw mut id_info).cast::<c_void>(),
            id_size,
        )
    } != FALSE;

    let volume_serial = if has_id_info {
        id_info.VolumeSerialNumber
    } else {
        u64::from(info.dwVolumeSerialNumber)
    };
    let mut file_id = if has_id_info {
        u128::from_le_bytes(id_info.FileId.Identifier)
    } else {
        0
    };
    if file_id == 0 {
        file_id =
            u128::from((u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow));
    }

    Ok(Some(FileIdentity {
        volume_serial,
        file_id,
        creation_time_ns,
    }))
}

pub struct ProcessHandle(OwnedHandle);

impl ProcessHandle {
    pub fn open(pid: u32) -> io::Result<Self> {
        let access = PROCESS_TERMINATE | SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION;
        // SAFETY: `OpenProcess` is a kernel syscall returning either null or an owned process handle.
        let raw = unsafe { OpenProcess(access, FALSE, pid) };
        if raw.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `raw` is non-null and owned by this process.
        Ok(Self(unsafe { OwnedHandle::from_raw_handle(raw) }))
    }

    pub fn creation_time(&self) -> io::Result<u64> {
        let mut creation = FILETIME::default();
        let mut exit = FILETIME::default();
        let mut kernel = FILETIME::default();
        let mut user = FILETIME::default();
        // SAFETY: `self.0` is a valid process handle with `PROCESS_QUERY_LIMITED_INFORMATION`.
        let ok = unsafe {
            GetProcessTimes(
                self.0.as_raw_handle(),
                &raw mut creation,
                &raw mut exit,
                &raw mut kernel,
                &raw mut user,
            )
        };
        if ok == FALSE {
            return Err(io::Error::last_os_error());
        }
        Ok(filetime_to_u64(creation))
    }

    pub fn terminate(&self) -> io::Result<()> {
        // SAFETY: `self.0` is a valid process handle with `PROCESS_TERMINATE`.
        if unsafe { TerminateProcess(self.0.as_raw_handle(), 1) } != FALSE {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        // Windows returns ERROR_ACCESS_DENIED when terminating a process that already exited.
        if error.raw_os_error() == Some(i32::try_from(ERROR_ACCESS_DENIED).expect("fits i32")) {
            let mut exit_code: u32 = 0;
            // SAFETY: `self.0` has `PROCESS_QUERY_LIMITED_INFORMATION`.
            if unsafe { GetExitCodeProcess(self.0.as_raw_handle(), &raw mut exit_code) } != FALSE
                && exit_code != STILL_ACTIVE.cast_unsigned()
            {
                return Ok(());
            }
        }
        Err(error)
    }

    pub fn try_clone(&self) -> io::Result<Self> {
        let mut duplicated: HANDLE = ptr::null_mut();
        // SAFETY: Both process handles are the valid current-process pseudo-handle and `self.0` is open.
        let ok = unsafe {
            DuplicateHandle(
                GetCurrentProcess(),
                self.0.as_raw_handle(),
                GetCurrentProcess(),
                &raw mut duplicated,
                0,
                FALSE,
                DUPLICATE_SAME_ACCESS,
            )
        };
        if ok == FALSE {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `DuplicateHandle` succeeded and transferred ownership of `duplicated`.
        Ok(Self(unsafe { OwnedHandle::from_raw_handle(duplicated) }))
    }

    pub fn wait_timeout(&self, timeout: Duration) -> io::Result<bool> {
        let millis = u32::try_from(timeout.as_millis())
            .unwrap_or(INFINITE - 1)
            .min(INFINITE - 1);
        // SAFETY: `self.0` is a valid process handle with `SYNCHRONIZE`.
        match unsafe { WaitForSingleObject(self.0.as_raw_handle(), millis) } {
            WAIT_OBJECT_0 => Ok(true),
            WAIT_TIMEOUT => Ok(false),
            WAIT_FAILED => Err(io::Error::last_os_error()),
            other => Err(io::Error::other(format!("process wait returned {other}"))),
        }
    }
}

pub fn probe_process(pid: u32) -> io::Result<bool> {
    // SAFETY: `OpenProcess` is a kernel syscall returning either null or an owned process handle.
    let raw = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid) };
    if raw.is_null() {
        let error = io::Error::last_os_error();
        // OpenProcess fails with ERROR_INVALID_PARAMETER for a PID no process holds and with
        // ERROR_ACCESS_DENIED for a live process this token may not open.
        return match error
            .raw_os_error()
            .and_then(|code| u32::try_from(code).ok())
        {
            Some(ERROR_INVALID_PARAMETER) => Ok(false),
            Some(ERROR_ACCESS_DENIED) => Ok(true),
            _ => Err(error),
        };
    }
    // SAFETY: `raw` is non-null and owned by this process.
    let handle = unsafe { OwnedHandle::from_raw_handle(raw) };
    let mut exit_code: u32 = 0;
    // SAFETY: `handle` has `PROCESS_QUERY_LIMITED_INFORMATION`.
    if unsafe { GetExitCodeProcess(handle.as_raw_handle(), &raw mut exit_code) } == FALSE {
        return Err(io::Error::last_os_error());
    }
    Ok(exit_code == STILL_ACTIVE.cast_unsigned())
}
