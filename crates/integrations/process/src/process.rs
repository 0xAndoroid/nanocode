use std::{
    env,
    ffi::{OsStr, OsString},
    io::{self, Write},
    path::Path,
    process::{ExitStatus, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use nanocode_executor::JoinHandle;
use nanocode_executor::process::{ChildStderr, ChildStdout, Command};
use nanocode_sync::{mpsc, oneshot};

use nanocode_process_contracts::{MIN_REDACTED_SECRET_BYTES, REDACTED, Redactor};
#[cfg(unix)]
use nanocode_sys::libc;
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt;

use super::selection::Shell;

const SENSITIVE_ENV_PARTS: [&str; 3] = ["KEY", "SECRET", "TOKEN"];

const NORMALIZED_ENVIRONMENT: [(&str, &str); 10] = [
    ("NO_COLOR", "1"),
    ("TERM", "dumb"),
    ("LANG", "C.UTF-8"),
    ("LC_CTYPE", "C.UTF-8"),
    ("LC_ALL", "C.UTF-8"),
    ("COLORTERM", ""),
    ("PAGER", "cat"),
    ("GIT_PAGER", "cat"),
    ("GH_PAGER", "cat"),
    ("CODEX_CI", "1"),
];

pub(super) struct SpawnedProcess {
    pub(super) child: ProcessChild,
    pub(super) stdin: Option<ProcessStdin>,
    pub(super) output: ProcessOutput,
    pub(super) process_group: SharedProcessGroup,
}

pub(super) struct ProcessChild {
    reaping: Reaping,
    process_group: SharedProcessGroup,
    exited: Arc<Exit>,
    group: Option<u32>,
    #[cfg(unix)]
    sentinel: Option<Group>,
}

#[derive(Default)]
pub(super) struct Exit {
    done: AtomicBool,
    timed_out: AtomicBool,
    ended: nanocode_sync::Notify,
    waiters: std::sync::OnceLock<Arc<nanocode_sync::Notify>>,
}

impl Exit {
    fn mark(&self) {
        self.done.store(true, Ordering::SeqCst);
        self.ended.notify_waiters();
        if let Some(waiters) = self.waiters.get() {
            waiters.notify_waiters();
        }
    }

    pub(super) fn get(&self) -> bool {
        self.done.load(Ordering::SeqCst)
    }

    pub(super) async fn wait(&self) {
        let ended = self.ended.notified();
        let mut ended = std::pin::pin!(ended);
        ended.as_mut().enable();
        if !self.get() {
            ended.await;
        }
    }

    pub(super) fn notify(&self, waiters: &Arc<nanocode_sync::Notify>) {
        let _ = self.waiters.set(Arc::clone(waiters));
    }
}

#[derive(Clone, Copy)]
pub(super) struct Completion {
    code: i32,
    killed: bool,
}

impl Completion {
    fn native(status: ExitStatus, code: i32) -> Self {
        #[cfg(unix)]
        let killed = status.signal() == Some(libc::SIGKILL);
        #[cfg(not(unix))]
        let killed = {
            let _ = status;
            false
        };
        Self { code, killed }
    }

    pub(super) fn piped(status: ExitStatus) -> Self {
        Self::native(status, exit_code(status))
    }

    pub(super) const fn killed(self) -> bool {
        self.killed
    }
}

enum Reaping {
    Waiting(JoinHandle<io::Result<Completion>>),
    Reaped(io::Result<Completion>),
}

impl ProcessChild {
    pub(super) fn new(
        mut try_wait: impl FnMut() -> io::Result<Option<Completion>> + Send + 'static,
        pid: u32,
        #[cfg(unix)] sentinel: io::PipeReader,
        io_driver_available: bool,
    ) -> io::Result<Self> {
        #[cfg(not(unix))]
        let _ = io_driver_available;
        let (commands, mut received) = mpsc::unbounded_channel();
        let process_group = SharedProcessGroup(commands);
        let mut guard = ProcessGroupGuard::new(pid);
        #[cfg(unix)]
        let sentinel = Group::new(pid, sentinel)?;
        let exited = Arc::new(Exit::default());
        let reaped = Arc::clone(&exited);
        let wait = nanocode_platform::spawn_task(async move {
            let mut listening = true;
            #[cfg(unix)]
            let mut exited = if io_driver_available {
                match nanocode_executor::signal::unix::signal(
                    nanocode_executor::signal::unix::SignalKind::child(),
                ) {
                    Ok(signal) => Some(signal),
                    Err(error) => {
                        nanocode_trace::warn!(%error, "shell exit notifications unavailable; using polling");
                        None
                    }
                }
            } else {
                None
            };
            loop {
                while let Ok(command) = received.try_recv() {
                    command.apply(&mut guard);
                }
                match try_wait() {
                    Ok(None) => {}
                    Ok(Some(status)) => {
                        guard.disarm();
                        reaped.mark();
                        return Ok(status);
                    }

                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) => {
                        guard.disarm();
                        reaped.mark();
                        return Err(error);
                    }
                }
                let exit = async {
                    #[cfg(unix)]
                    if let Some(signal) = exited.as_mut() {
                        return signal.recv().await.is_some();
                    }
                    nanocode_platform::sleep(REAP_POLL_INTERVAL).await;
                    true
                };
                nanocode_sync::select! {
                    command = received.recv(), if listening => match command {
                        Some(command) => command.apply(&mut guard),
                        None => listening = false,
                    },
                    notified = exit => {
                        #[cfg(unix)]
                        if !notified {
                            exited = None;
                        }
                        #[cfg(not(unix))]
                        let _ = notified;
                    }
                }
            }
        });
        Ok(Self {
            reaping: Reaping::Waiting(wait),
            process_group,
            exited,
            group: Some(pid),
            #[cfg(unix)]
            sentinel: Some(sentinel),
        })
    }

    #[cfg(unix)]
    pub(super) fn served(
        mut guard: ProcessGroupGuard,
        mut exit: oneshot::Receiver<io::Result<i32>>,
    ) -> Self {
        let (commands, mut received) = mpsc::unbounded_channel();
        let process_group = SharedProcessGroup(commands);
        let exited = Arc::new(Exit::default());
        let reaped = Arc::clone(&exited);
        let wait = nanocode_platform::spawn_task(async move {
            let mut listening = true;
            let result = loop {
                nanocode_sync::select! {
                    command = received.recv(), if listening => match command {
                        Some(command) => command.apply(&mut guard),
                        None => listening = false,
                    },
                    status = &mut exit => {
                        let status = status.unwrap_or_else(|_| Err(io::Error::other("the shell server stopped")));
                        if status.is_ok() {
                            guard.disarm();
                        }
                        break status;
                    }
                }
            };
            reaped.mark();
            result.map(|code| Completion {
                code,
                killed: false,
            })
        });
        Self {
            reaping: Reaping::Waiting(wait),
            process_group,
            exited,
            group: None,
            sentinel: None,
        }
    }

    pub(super) const fn group(&self) -> Option<u32> {
        self.group
    }

    #[cfg(unix)]
    pub(super) fn process_group(&self) -> SharedProcessGroup {
        self.process_group.clone()
    }

    pub(super) fn exited(&self) -> Arc<Exit> {
        Arc::clone(&self.exited)
    }

    pub(super) fn timed_out(&self) -> bool {
        self.exited.timed_out.load(Ordering::Acquire)
    }

    pub(super) async fn wait(&mut self) -> io::Result<i32> {
        self.completion().await.map(|status| status.code)
    }

    pub(super) async fn completion(&mut self) -> io::Result<Completion> {
        fn copy(result: &io::Result<Completion>) -> io::Result<Completion> {
            match result {
                Ok(status) => Ok(*status),
                Err(error) => Err(io::Error::new(error.kind(), error.to_string())),
            }
        }
        let result = match &mut self.reaping {
            Reaping::Reaped(result) => return copy(result),
            Reaping::Waiting(wait) => wait
                .await
                .map_err(|error| io::Error::other(format!("shell wait task failed: {error}")))
                .and_then(|result| result),
        };
        let reply = copy(&result);
        self.reaping = Reaping::Reaped(result);
        reply
    }
}

#[cfg(unix)]
struct Group {
    pgid: i32,
    #[cfg(target_os = "linux")]
    leader: Option<std::os::fd::OwnedFd>,
    sentinel: nanocode_executor::Source<io::PipeReader>,
    stopped: AtomicBool,
}

#[cfg(unix)]
impl Group {
    fn new(pid: u32, reader: io::PipeReader) -> io::Result<Self> {
        #[cfg(target_os = "linux")]
        let leader = match nanocode_sys::unix::signal::pidfd_open(pid) {
            Ok(fd) => Some(fd),
            Err(error) if error.raw_os_error() == Some(libc::ENOSYS) => None,
            Err(error) => return Err(error),
        };
        Ok(Self {
            pgid: i32::try_from(pid).map_err(io::Error::other)?,
            #[cfg(target_os = "linux")]
            leader,
            sentinel: nanocode_executor::Source::new(reader)?,
            stopped: AtomicBool::new(false),
        })
    }

    async fn eof(&self) -> io::Result<()> {
        loop {
            let event = self
                .sentinel
                .ready(nanocode_executor::Direction::Read)
                .await;
            if event.is_read_closed() {
                return Ok(());
            }
            if event.is_error() {
                return Err(io::Error::other("shell sentinel registration failed"));
            }
            self.sentinel.clear(event);
        }
    }

    fn closed(&self, wait: Duration) -> bool {
        match nanocode_sys::unix::pipe_closed(self.sentinel.get_ref(), wait) {
            Ok(closed) => closed,
            Err(error) => {
                nanocode_trace::warn!(%error, "failed to check shell sentinel");
                false
            }
        }
    }

    fn signal(&self) -> io::Result<()> {
        #[cfg(target_os = "linux")]
        if let Some(leader) = &self.leader {
            match nanocode_sys::unix::signal::pidfd_signal_group(leader, libc::SIGKILL) {
                Err(error) if error.raw_os_error() == Some(libc::EINVAL) => {}
                result => return result,
            }
        }
        nanocode_platform::unix::signal_group(self.pgid, libc::SIGKILL)
    }

    fn kill(&self) {
        if !self.closed(Duration::ZERO)
            && !self.stopped.swap(true, Ordering::AcqRel)
            && let Err(error) = self.signal()
            && error.raw_os_error() != Some(libc::ESRCH)
        {
            nanocode_trace::warn!(%error, "failed to terminate shell process group");
        }
    }

    async fn stop(&self) {
        self.kill();
        if !matches!(
            nanocode_platform::timeout(super::DRAIN_GRACE, self.eof()).await,
            Ok(Ok(()))
        ) {
            nanocode_trace::warn!(pgid = self.pgid, "shell sentinel did not close");
        }
    }
}

pub(super) struct Workload {
    #[cfg(unix)]
    group: Option<Arc<Group>>,
    deadline: Option<JoinHandle<()>>,
}

impl Workload {
    pub(super) fn new(child: &mut ProcessChild, limit: Option<Duration>) -> Self {
        #[cfg(unix)]
        let group = child.sentinel.take().map(Arc::new);
        let deadline = limit.map(|limit| {
            let deadline = nanocode_platform::now() + limit;
            let exited = child.exited();
            let leader = child.process_group.clone();
            #[cfg(unix)]
            let group = group.clone();
            nanocode_platform::spawn_task(async move {
                let finished = async {
                    exited.wait().await;
                    #[cfg(unix)]
                    if let Some(group) = &group {
                        return group.eof().await;
                    }
                    Ok::<_, io::Error>(())
                };
                match nanocode_platform::timeout_at(deadline, finished).await {
                    Ok(Ok(())) => return,
                    Ok(Err(error)) => {
                        nanocode_trace::warn!(%error, "cannot monitor shell descendants");
                        nanocode_platform::sleep_until(deadline).await;
                    }
                    Err(_) => {}
                }
                if !exited.get() {
                    exited.timed_out.store(true, Ordering::Release);
                }
                #[cfg(unix)]
                if let Some(group) = group
                    && !group.closed(Duration::ZERO)
                {
                    group.stop().await;
                    return;
                }
                if let Err(error) = leader.terminate().await {
                    nanocode_trace::warn!(%error, "failed to terminate timed-out shell");
                }
            })
        });
        Self {
            #[cfg(unix)]
            group,
            deadline,
        }
    }

    pub(super) fn has_descendants(&self) -> bool {
        #[cfg(unix)]
        if let Some(group) = &self.group {
            return !group.closed(Duration::ZERO);
        }
        false
    }

    pub(super) async fn stop(&self) {
        if let Some(deadline) = &self.deadline {
            deadline.abort();
        }
        #[cfg(unix)]
        if let Some(group) = &self.group
            && !group.closed(Duration::ZERO)
        {
            group.stop().await;
        }
    }
}

impl Drop for Workload {
    fn drop(&mut self) {
        if let Some(deadline) = &self.deadline {
            deadline.abort();
        }
        #[cfg(unix)]
        if let Some(group) = &self.group
            && !group.closed(Duration::ZERO)
        {
            group.kill();
            if !group.closed(super::DRAIN_GRACE) {
                nanocode_trace::warn!(
                    pgid = group.pgid,
                    "shell sentinel still open after termination"
                );
            }
        }
    }
}

impl Drop for ProcessChild {
    fn drop(&mut self) {
        self.process_group.terminate_and_disarm();
    }
}

pub(super) const REAP_POLL_INTERVAL: Duration = Duration::from_millis(10);

type Reply<T> = oneshot::Sender<io::Result<T>>;

enum GroupCommand {
    Interrupt(Reply<()>),
    Terminate(Option<Reply<bool>>),
}

impl GroupCommand {
    fn apply(self, guard: &mut ProcessGroupGuard) {
        match self {
            Self::Interrupt(reply) => drop(reply.send(guard.interrupt())),
            Self::Terminate(reply) => {
                let result = guard.signal_and_disarm();
                if let Some(reply) = reply {
                    drop(reply.send(result));
                }
            }
        }
    }
}

#[derive(Clone)]
pub(super) struct SharedProcessGroup(mpsc::UnboundedSender<GroupCommand>);

impl SharedProcessGroup {
    async fn request<T>(
        &self,
        command: impl FnOnce(Reply<T>) -> GroupCommand,
        unavailable: T,
    ) -> io::Result<T> {
        let (reply, response) = oneshot::channel();
        if self.0.send(command(reply)).is_err() {
            return Ok(unavailable);
        }
        response.await.unwrap_or(Ok(unavailable))
    }

    pub(super) async fn interrupt(&self) -> io::Result<()> {
        self.request(GroupCommand::Interrupt, ()).await
    }

    pub(super) async fn terminate(&self) -> io::Result<bool> {
        self.request(|reply| GroupCommand::Terminate(Some(reply)), false)
            .await
    }

    pub(super) fn terminate_and_disarm(&self) {
        let _ = self.0.send(GroupCommand::Terminate(None));
    }
}

type PtyWrite = (Vec<u8>, oneshot::Sender<io::Result<()>>);

pub(super) enum ProcessStdin {
    Pty(mpsc::UnboundedSender<PtyWrite>),
}

impl ProcessStdin {
    #[cfg(unix)]
    fn pty(terminal: std::os::fd::OwnedFd) -> Self {
        let mut writer = std::fs::File::from(terminal);
        let (sender, mut writes) = mpsc::unbounded_channel::<PtyWrite>();
        drop(nanocode_platform::spawn_blocking(move || {
            while let Some((bytes, reply)) = writes.blocking_recv() {
                drop(reply.send(writer.write_all(&bytes).and_then(|()| writer.flush())));
            }
            end_input(&mut writer);
        }));
        Self::Pty(sender)
    }

    pub(super) async fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        match self {
            Self::Pty(writer) => {
                let stopped = || io::Error::new(io::ErrorKind::BrokenPipe, "PTY writer stopped");
                let (reply, written) = oneshot::channel();
                writer
                    .send((bytes.to_vec(), reply))
                    .map_err(|_| stopped())?;
                written.await.map_err(|_| stopped())?
            }
        }
    }
}

pub(super) enum ProcessOutput {
    Pipes {
        stdout: Option<ChildStdout>,
        stderr: Option<ChildStderr>,
    },
    Pty(std::fs::File),
    #[cfg(unix)]
    Streams {
        stdout: super::embedded::Reader,
        stderr: super::embedded::Reader,
    },
    #[cfg(unix)]
    Stream(super::embedded::Reader),
}

pub(super) trait Ready {
    fn ready(&mut self, buffer: &mut [u8]) -> io::Result<Option<usize>>;

    fn open(&self) -> super::output::Open;
}

#[cfg(unix)]
fn ready(pipe: impl std::os::fd::AsFd, buffer: &mut [u8]) -> io::Result<Option<usize>> {
    loop {
        match nanocode_sys::unix::read(&pipe, &mut *buffer) {
            Ok(read) => return Ok(Some(read)),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => return Ok(None),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

#[cfg(not(unix))]
fn ready<P>(_: P, _: &mut [u8]) -> io::Result<Option<usize>> {
    Err(io::ErrorKind::Unsupported.into())
}

impl Ready for ChildStdout {
    fn ready(&mut self, buffer: &mut [u8]) -> io::Result<Option<usize>> {
        ready(&*self, buffer)
    }

    fn open(&self) -> super::output::Open {
        super::output::Open::new(self)
    }
}

impl Ready for ChildStderr {
    fn ready(&mut self, buffer: &mut [u8]) -> io::Result<Option<usize>> {
        ready(&*self, buffer)
    }

    fn open(&self) -> super::output::Open {
        super::output::Open::new(self)
    }
}

pub(super) fn spawn(
    script: &str,
    workspace: &Path,
    shell: &Shell,
    login: bool,
    tty: bool,
    environment: &[(OsString, OsString)],
) -> io::Result<SpawnedProcess> {
    if tty {
        #[cfg(unix)]
        return spawn_pty(script, workspace, shell, login, environment);
        #[cfg(not(unix))]
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "a terminal session (tty) needs a Unix host",
        ));
    }

    spawn_pipes(script, workspace, shell, login, environment)
}

fn spawn_pipes(
    script: &str,
    workspace: &Path,
    shell: &Shell,
    login: bool,
    environment: &[(OsString, OsString)],
) -> io::Result<SpawnedProcess> {
    let mut command = Command::new(shell.path());
    command
        .args(shell.args(script, login))
        .current_dir(workspace)
        .env_clear()
        .envs(environment.iter().cloned())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);
    #[cfg(unix)]
    let sentinel = nanocode_sys::unix::child_sentinel(command.as_std_mut())?;
    let mut child = command.spawn()?;
    drop(command);
    let pid = child
        .id()
        .ok_or_else(|| io::Error::other("spawned shell without a process identifier"))?;
    let output = ProcessOutput::Pipes {
        stdout: child.stdout.take(),
        stderr: child.stderr.take(),
    };
    let child = ProcessChild::new(
        move || child.try_wait().map(|status| status.map(Completion::piped)),
        pid,
        #[cfg(unix)]
        sentinel,
        true,
    )?;
    Ok(SpawnedProcess {
        stdin: None,
        output,
        process_group: child.process_group.clone(),
        child,
    })
}

#[cfg(unix)]
fn spawn_pty(
    script: &str,
    workspace: &Path,
    shell: &Shell,
    login: bool,
    environment: &[(OsString, OsString)],
) -> io::Result<SpawnedProcess> {
    let (controller, terminal) = open_terminal()?;
    nanocode_sys::unix::set_window_size(
        &terminal,
        nanocode_sys::unix::WindowSize {
            rows: TERMINAL_ROWS,
            columns: TERMINAL_COLUMNS,
        },
    )?;
    let mut command = std::process::Command::new(shell.path());
    command
        .args(shell.args(script, login))
        .current_dir(workspace)
        .env_clear()
        .envs(environment.iter().cloned())
        .stdin(Stdio::from(terminal.try_clone()?))
        .stdout(Stdio::from(terminal.try_clone()?))
        .stderr(Stdio::from(terminal));
    lead_session(&mut command);
    let sentinel = nanocode_sys::unix::child_sentinel(&mut command)?;
    let mut child = command.spawn()?;
    drop(command);
    let pid = child.id();
    let reader = std::fs::File::from(controller.try_clone()?);
    let child = ProcessChild::new(
        move || {
            child
                .try_wait()
                .map(|status| status.map(|status| Completion::native(status, exit_code(status))))
        },
        pid,
        sentinel,
        false,
    )?;

    Ok(SpawnedProcess {
        process_group: child.process_group.clone(),
        child,
        stdin: Some(ProcessStdin::pty(controller)),
        output: ProcessOutput::Pty(reader),
    })
}

#[cfg(unix)]
const TERMINAL_ROWS: u16 = 24;
#[cfg(unix)]
const TERMINAL_COLUMNS: u16 = 80;

#[cfg(unix)]
const SESSION_DEFAULT_SIGNALS: [libc::c_int; 6] = [
    libc::SIGCHLD,
    libc::SIGHUP,
    libc::SIGINT,
    libc::SIGQUIT,
    libc::SIGTERM,
    libc::SIGALRM,
];

#[cfg(unix)]
fn open_terminal() -> io::Result<(std::os::fd::OwnedFd, std::os::fd::OwnedFd)> {
    nanocode_sys::unix::open_pseudoterminal()
}

#[cfg(unix)]
fn lead_session(command: &mut std::process::Command) {
    nanocode_sys::unix::lead_session(command, &SESSION_DEFAULT_SIGNALS);
}

#[cfg(unix)]
fn end_input(writer: &mut std::fs::File) {
    let Ok(settings) = nanocode_sys::unix::terminal_attributes(&*writer) else {
        return;
    };
    let end = settings.end_of_file();
    if end != 0 {
        drop(writer.write_all(&[b'\n', end]));
    }
}

#[cfg(unix)]
fn exit_code(status: ExitStatus) -> i32 {
    status
        .code()
        .or_else(|| status.signal().map(|signal| 128_i32.saturating_add(signal)))
        .unwrap_or(1)
}

#[cfg(not(unix))]
fn exit_code(status: ExitStatus) -> i32 {
    status.code().unwrap_or(1)
}

enum Guarded {
    #[cfg(unix)]
    Group(i32),
    #[cfg(not(unix))]
    Group(u32),
    #[cfg(unix)]
    Running(Arc<dyn crate::embedded::Running>),
}

pub struct ProcessGroupGuard {
    guarded: Option<Guarded>,
}

impl ProcessGroupGuard {
    pub fn new(pid: u32) -> Self {
        #[cfg(unix)]
        let guarded = i32::try_from(pid).ok().map(Guarded::Group);
        #[cfg(not(unix))]
        let guarded = Some(Guarded::Group(pid));
        Self { guarded }
    }

    #[cfg(unix)]
    pub(super) fn embedded(running: Arc<dyn crate::embedded::Running>) -> Self {
        Self {
            guarded: Some(Guarded::Running(running)),
        }
    }

    #[cfg(unix)]
    pub(super) fn interrupt(&mut self) -> io::Result<()> {
        match &self.guarded {
            None => Ok(()),
            Some(Guarded::Group(process_group)) => {
                match nanocode_platform::unix::signal_group(*process_group, libc::SIGINT) {
                    Err(error) if error.raw_os_error() == Some(libc::ESRCH) => {
                        self.disarm();
                        Ok(())
                    }
                    result => result,
                }
            }
            #[cfg(unix)]
            Some(Guarded::Running(running)) => {
                running.interrupt();
                Ok(())
            }
        }
    }

    #[cfg(not(unix))]
    pub(super) fn interrupt(&self) -> io::Result<()> {
        self.terminate().map(drop)
    }

    #[cfg(unix)]
    fn terminate(&self) -> io::Result<bool> {
        let process_group = match &self.guarded {
            None => return Ok(false),
            Some(Guarded::Group(process_group)) => *process_group,
            #[cfg(unix)]
            Some(Guarded::Running(running)) => {
                running.stop();
                return Ok(false);
            }
        };
        for signal in [libc::SIGSTOP, libc::SIGKILL] {
            match nanocode_platform::unix::signal_group(process_group, signal) {
                Ok(()) => {}
                Err(error) if error.raw_os_error() == Some(libc::ESRCH) => return Ok(false),
                Err(error) => return Err(error),
            }
        }
        Ok(true)
    }

    #[cfg(windows)]
    fn terminate(&self) -> io::Result<bool> {
        let Some(Guarded::Group(process_group)) = &self.guarded else {
            return Ok(false);
        };

        std::process::Command::new("taskkill.exe")
            .args(["/PID", &process_group.to_string(), "/T", "/F"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|_| false)
    }

    #[cfg(not(any(unix, windows)))]
    fn terminate(&self) -> io::Result<bool> {
        Ok(false)
    }

    pub fn disarm(&mut self) {
        self.guarded = None;
    }

    pub fn terminate_and_disarm(&mut self) -> io::Result<()> {
        self.signal_and_disarm().map(drop)
    }

    fn signal_and_disarm(&mut self) -> io::Result<bool> {
        let result = self.terminate();
        self.disarm();
        result
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        let _ = self.terminate();
    }
}

pub(super) fn sanitized_environment(
    overrides: &[(OsString, OsString)],
    secret_overrides: &[(OsString, OsString)],
) -> (Vec<(OsString, OsString)>, Redactor) {
    let mut environment = Vec::new();
    let mut redactor = Redactor::raw(MIN_REDACTED_SECRET_BYTES);
    for (name, value) in secret_overrides {
        if let Some(value) = value.to_str() {
            redactor.add(value, &format!("[secret {}]", name.to_string_lossy()));
        }
    }
    for (name, value) in env::vars_os() {
        if crate::SessionEnvironment::controls(&name) {
            continue;
        }
        if is_sensitive_name(&name) {
            if let Some(value) = value.to_str() {
                redactor.add(value, REDACTED);
            }
        } else {
            environment.push((name, value));
        }
    }
    normalize_environment(&mut environment);
    for (name, value) in crate::command_environment().iter().chain(overrides) {
        environment.retain(|(candidate, _)| candidate != name);
        environment.push((name.clone(), value.clone()));
        if is_sensitive_name(name)
            && let Some(value) = value.to_str()
        {
            redactor.add(value, REDACTED);
        }
    }
    crate::redact_pass_env(&mut redactor);
    for (name, value) in secret_overrides {
        environment.retain(|(candidate, _)| candidate != name);
        environment.push((name.clone(), value.clone()));
    }
    (environment, redactor)
}

fn normalize_environment(environment: &mut Vec<(OsString, OsString)>) {
    environment.retain(|(candidate, _)| {
        NORMALIZED_ENVIRONMENT
            .iter()
            .all(|(name, _)| candidate != name)
    });
    for (name, value) in NORMALIZED_ENVIRONMENT {
        environment.push((name.into(), value.into()));
    }
}

#[must_use]
pub fn ambient_sensitive_environment() -> Vec<(OsString, OsString)> {
    env::vars_os()
        .filter(|(name, _)| is_sensitive_name(name))
        .collect()
}

pub(super) fn is_sensitive_name(name: &OsStr) -> bool {
    name.as_encoded_bytes()
        .split(|byte| *byte == b'_')
        .any(|part| {
            SENSITIVE_ENV_PARTS
                .iter()
                .any(|sensitive| part.eq_ignore_ascii_case(sensitive.as_bytes()))
        })
}
