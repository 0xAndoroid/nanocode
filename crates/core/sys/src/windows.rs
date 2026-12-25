use crate::windows_sys::Win32::{
    Foundation::{
        DUPLICATE_SAME_ACCESS, DuplicateHandle, ERROR_ACCESS_DENIED, ERROR_INVALID_PARAMETER,
        ERROR_SUCCESS, FALSE, FILETIME, HANDLE, STILL_ACTIVE, WAIT_FAILED, WAIT_OBJECT_0,
        WAIT_TIMEOUT,
    },
    Security::{
        ACCESS_ALLOWED_ACE, ACE_FLAGS, ACL, ACL_REVISION, AddAccessAllowedAceEx,
        Authorization::{SE_FILE_OBJECT, SetNamedSecurityInfoW},
        CONTAINER_INHERIT_ACE, DACL_SECURITY_INFORMATION, GetTokenInformation, InitializeAcl,
        OBJECT_INHERIT_ACE, PROTECTED_DACL_SECURITY_INFORMATION, TOKEN_QUERY, TOKEN_USER,
        TokenUser,
    },
    Storage::FileSystem::{FILE_ALL_ACCESS, SYNCHRONIZE},
    System::{
        SystemServices::SECURITY_MAX_SID_SIZE,
        Threading::{
            GetCurrentProcess, GetExitCodeProcess, GetProcessTimes, INFINITE, OpenProcess,
            OpenProcessToken, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_TERMINATE,
            TerminateProcess, WaitForSingleObject,
        },
    },
};
use std::{
    io, mem,
    os::windows::{
        ffi::OsStrExt as _,
        io::{AsRawHandle as _, FromRawHandle as _, OwnedHandle},
    },
    path::Path,
    ptr,
    time::Duration,
};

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

// The kernel structures below need at most 8-byte alignment, which `u64` words provide.
const TOKEN_USER_WORDS: usize =
    (mem::size_of::<TOKEN_USER>() + SECURITY_MAX_SID_SIZE as usize).div_ceil(8);
const USER_ACL_WORDS: usize =
    (mem::size_of::<ACL>() + mem::size_of::<ACCESS_ALLOWED_ACE>() + SECURITY_MAX_SID_SIZE as usize)
        .div_ceil(8);

/// Replaces the path's access list with one entry: full access for the current user.
fn restrict_private_path(path: &Path, inheritance: ACE_FLAGS) -> io::Result<()> {
    let path = encode_wide_null(path)?;
    let mut raw_token: HANDLE = ptr::null_mut();
    // SAFETY: `GetCurrentProcess()` returns the valid current-process pseudo-handle and `raw_token` is writable.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &raw mut raw_token) } == FALSE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `OpenProcessToken` succeeded and transferred ownership of `raw_token`.
    let token = unsafe { OwnedHandle::from_raw_handle(raw_token) };

    let mut user = [0_u64; TOKEN_USER_WORDS];
    let mut written = 0;
    // SAFETY: `user` is writable for the length passed and aligned for `TOKEN_USER`.
    let read = unsafe {
        GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            user.as_mut_ptr().cast(),
            mem::size_of_val(&user) as u32,
            &raw mut written,
        )
    };
    if read == FALSE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `GetTokenInformation(TokenUser)` initialized a `TOKEN_USER` at the start of `user`.
    let sid = unsafe { (*user.as_ptr().cast::<TOKEN_USER>()).User.Sid };

    let mut acl = [0_u64; USER_ACL_WORDS];
    let size = mem::size_of_val(&acl) as u32;
    let acl = acl.as_mut_ptr().cast::<ACL>();
    // SAFETY: `acl` is writable for `size` bytes, and `sid` points into `user`, which is still alive.
    let built = unsafe {
        InitializeAcl(acl, size, ACL_REVISION) != FALSE
            && AddAccessAllowedAceEx(acl, ACL_REVISION, inheritance, FILE_ALL_ACCESS, sid) != FALSE
    };
    if !built {
        return Err(io::Error::last_os_error());
    }

    // SAFETY: `path` is NUL-terminated UTF-16 and `acl` holds an initialized access list.
    let status = unsafe {
        SetNamedSecurityInfoW(
            path.as_ptr(),
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
            ptr::null_mut(),
            ptr::null_mut(),
            acl,
            ptr::null(),
        )
    };
    if status != ERROR_SUCCESS {
        return Err(io::Error::from_raw_os_error(status.cast_signed()));
    }
    Ok(())
}

pub fn restrict_private_file(path: &Path) -> io::Result<()> {
    restrict_private_path(path, 0)
}

pub fn restrict_private_dir(path: &Path) -> io::Result<()> {
    restrict_private_path(path, OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE)
}

const fn filetime_to_u64(ft: FILETIME) -> u64 {
    ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64)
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
