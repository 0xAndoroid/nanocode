use crate::libc;
use std::{
    io,
    os::fd::{BorrowedFd, FromRawFd, OwnedFd},
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering},
    },
};

use super::{checked, set_close_on_exec, set_nonblocking};

pub use libc::{
    SIGALRM, SIGCHLD, SIGHUP, SIGINT, SIGPIPE, SIGQUIT, SIGTERM, SIGUSR1, SIGUSR2, SIGWINCH,
};

#[cfg(target_os = "linux")]
const SIGNALS: usize = 65;
#[cfg(not(target_os = "linux"))]
const SIGNALS: usize = 33;

const FORBIDDEN: [libc::c_int; 5] = [
    libc::SIGILL,
    libc::SIGFPE,
    libc::SIGKILL,
    libc::SIGSEGV,
    libc::SIGSTOP,
];

static WRITER: AtomicI32 = AtomicI32::new(-1);
static PIPE: OnceLock<io::Result<(OwnedFd, OwnedFd)>> = OnceLock::new();
static PENDING: [AtomicBool; SIGNALS] = [const { AtomicBool::new(false) }; SIGNALS];
static INSTALLED: [AtomicBool; SIGNALS] = [const { AtomicBool::new(false) }; SIGNALS];
static PREVIOUS: [AtomicUsize; SIGNALS] = [const { AtomicUsize::new(0) }; SIGNALS];
static ORIGINAL: [OnceLock<libc::sigaction>; SIGNALS] = [const { OnceLock::new() }; SIGNALS];

#[cfg(target_os = "linux")]
unsafe fn errno_location() -> *mut libc::c_int {
    unsafe { libc::__errno_location() }
}

#[cfg(target_os = "android")]
unsafe fn errno_location() -> *mut libc::c_int {
    unsafe { libc::__errno() }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
unsafe fn errno_location() -> *mut libc::c_int {
    unsafe { libc::__error() }
}

extern "C" fn handle(signal: libc::c_int) {
    let saved = unsafe { *errno_location() };
    if let Ok(index) = usize::try_from(signal)
        && index < SIGNALS
    {
        PENDING[index].store(true, Ordering::SeqCst);
        let writer = WRITER.load(Ordering::SeqCst);
        if writer >= 0 {
            let byte = [0_u8];
            unsafe { libc::write(writer, byte.as_ptr().cast(), 1) };
        }
        let previous = PREVIOUS[index].load(Ordering::SeqCst);
        if previous != libc::SIG_DFL && previous != libc::SIG_IGN && previous != 0 {
            let chained: extern "C" fn(libc::c_int) = unsafe { std::mem::transmute(previous) };
            chained(signal);
        }
    }
    unsafe { *errno_location() = saved };
}

fn pipe() -> io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [0 as libc::c_int; 2];
    checked(unsafe { libc::pipe(fds.as_mut_ptr()) })?;
    let reader = unsafe { OwnedFd::from_raw_fd(fds[0]) };
    let writer = unsafe { OwnedFd::from_raw_fd(fds[1]) };
    for fd in [&reader, &writer] {
        set_close_on_exec(fd, true)?;
        set_nonblocking(fd, true)?;
    }
    Ok((reader, writer))
}

pub fn wakeups() -> io::Result<BorrowedFd<'static>> {
    match PIPE.get_or_init(|| {
        let (reader, writer) = pipe()?;
        WRITER.store(std::os::fd::AsRawFd::as_raw_fd(&writer), Ordering::SeqCst);
        Ok((reader, writer))
    }) {
        Ok((reader, _)) => Ok(std::os::fd::AsFd::as_fd(reader)),
        Err(error) => Err(io::Error::new(error.kind(), error.to_string())),
    }
}

fn index(signal: libc::c_int) -> io::Result<usize> {
    usize::try_from(signal)
        .ok()
        .filter(|index| *index > 0 && *index < SIGNALS)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid signal number"))
}

pub fn listen(signal: libc::c_int) -> io::Result<()> {
    let index = index(signal)?;
    if FORBIDDEN.contains(&signal) {
        return Err(io::Error::other(format!(
            "Refusing to register signal {signal}"
        )));
    }
    wakeups()?;
    if signal == SIGCHLD {
        static CHILD: OnceLock<io::Result<signal_hook_registry::SigId>> = OnceLock::new();
        CHILD
            .get_or_init(|| {
                // SAFETY: share the host's registry; handle uses only atomics and a nonblocking write.
                unsafe {
                    signal_hook_registry::register(SIGCHLD, move || {
                        if INSTALLED[index].load(Ordering::SeqCst) {
                            handle(SIGCHLD);
                        }
                    })
                }
            })
            .as_ref()
            .map_err(|error| io::Error::new(error.kind(), error.to_string()))?;
        INSTALLED[index].store(true, Ordering::SeqCst);
        return Ok(());
    }
    if INSTALLED[index].swap(true, Ordering::SeqCst) {
        return Ok(());
    }
    let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
    action.sa_sigaction = handle as extern "C" fn(libc::c_int) as libc::sighandler_t;
    action.sa_flags = libc::SA_RESTART;
    checked(unsafe { libc::sigemptyset(&raw mut action.sa_mask) })?;
    let mut previous: libc::sigaction = unsafe { std::mem::zeroed() };
    if let Err(error) =
        checked(unsafe { libc::sigaction(signal, &raw const action, &raw mut previous) })
    {
        INSTALLED[index].store(false, Ordering::SeqCst);
        return Err(error);
    }
    if previous.sa_flags & libc::SA_SIGINFO == 0 {
        PREVIOUS[index].store(previous.sa_sigaction, Ordering::SeqCst);
    }
    ORIGINAL[index].get_or_init(|| previous);
    Ok(())
}

pub fn unlisten(signal: libc::c_int) -> io::Result<bool> {
    let index = index(signal)?;
    if signal == SIGCHLD {
        return Ok(INSTALLED[index].swap(false, Ordering::SeqCst));
    }
    let Some(original) = ORIGINAL[index].get() else {
        return Ok(false);
    };
    if !INSTALLED[index].swap(false, Ordering::SeqCst) {
        return Ok(false);
    }
    if let Err(error) = checked(unsafe { libc::sigaction(signal, original, std::ptr::null_mut()) })
    {
        INSTALLED[index].store(true, Ordering::SeqCst);
        return Err(error);
    }
    Ok(true)
}

pub fn raise(signal: libc::c_int) -> io::Result<()> {
    if unsafe { libc::raise(signal) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[must_use]
pub fn take_pending(signal: libc::c_int) -> bool {
    usize::try_from(signal)
        .ok()
        .filter(|index| *index < SIGNALS)
        .is_some_and(|index| PENDING[index].swap(false, Ordering::SeqCst))
}

#[must_use]
pub const fn signal_count() -> usize {
    SIGNALS
}

#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn pidfd_open(pid: u32) -> io::Result<OwnedFd> {
    let pid =
        libc::pid_t::try_from(pid).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let fd = libc::c_int::try_from(fd)
        .map_err(|_| io::Error::other("pidfd_open returned a large descriptor"))?;
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    set_close_on_exec(&fd, true)?;
    Ok(fd)
}

#[cfg(target_vendor = "apple")]
pub fn proc_exit_fd(pid: u32) -> io::Result<OwnedFd> {
    let pid =
        libc::uintptr_t::try_from(pid).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
    let kq = unsafe { libc::kqueue() };
    if kq < 0 {
        return Err(io::Error::last_os_error());
    }
    let kq = unsafe { OwnedFd::from_raw_fd(kq) };
    set_close_on_exec(&kq, true)?;
    let change = libc::kevent {
        ident: pid,
        filter: libc::EVFILT_PROC,
        flags: libc::EV_ADD | libc::EV_ONESHOT,
        fflags: libc::NOTE_EXIT,
        data: 0,
        udata: std::ptr::null_mut(),
    };
    let registered = unsafe {
        libc::kevent(
            super::raw(&kq),
            &raw const change,
            1,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
        )
    };
    if registered < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(kq)
}

pub fn peer_pid(socket: impl std::os::fd::AsFd) -> io::Result<u32> {
    #[cfg(target_vendor = "apple")]
    let (level, option, mut credentials) = {
        const LOCAL_PEERPID: i32 = 2;
        (0, LOCAL_PEERPID, [0_i32; 1])
    };
    #[cfg(not(target_vendor = "apple"))]
    let (level, option, mut credentials) = {
        const SO_PEERCRED: i32 = 17;
        (libc::SOL_SOCKET, SO_PEERCRED, [0_i32; 3])
    };
    let mut length =
        libc::socklen_t::try_from(size_of_val(&credentials)).map_err(io::Error::other)?;
    // SAFETY: LOCAL_PEERPID returns a pid_t and SO_PEERCRED returns pid, uid and gid, all 32-bit.
    checked(unsafe {
        libc::getsockopt(
            super::raw(&socket),
            level,
            option,
            credentials.as_mut_ptr().cast(),
            &raw mut length,
        )
    })?;
    u32::try_from(credentials[0])
        .ok()
        .filter(|&pid| pid > 0)
        .ok_or_else(|| io::Error::other("missing peer PID"))
}

#[cfg(target_os = "linux")]
pub fn pidfd_signal(fd: &OwnedFd, signal: i32) -> io::Result<()> {
    // SAFETY: The borrowed pidfd stays open and a null siginfo selects kernel-provided data.
    let result = unsafe {
        libc::syscall(
            libc::SYS_pidfd_send_signal,
            super::raw(fd),
            signal,
            std::ptr::null::<()>(),
            0_u32,
        )
    };
    if result == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}
