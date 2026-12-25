use std::{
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
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::collections::HashMap;
#[cfg(unix)]
use std::os::{
    fd::{AsFd, OwnedFd},
    unix::process::ExitStatusExt,
};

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
    pinned: Arc<nanocode_sync::Slot<ExitedLeader>>,
}

#[derive(Default)]
pub(super) struct Exit {
    done: AtomicBool,
    timed_out: AtomicBool,
    ended: nanocode_sync::Notify,
    group: nanocode_sync::Signal,
    uncertain: AtomicBool,
    tracked: AtomicBool,
    waiters: std::sync::OnceLock<Arc<nanocode_sync::Notify>>,
}

impl Exit {
    pub(super) fn track(&self) {
        self.tracked.store(true, Ordering::Release);
    }

    pub(super) async fn output_end(&self) {
        if self.tracked.load(Ordering::Acquire) {
            self.group.wait().await;
        } else {
            self.wait().await;
        }
    }

    pub(super) fn lost(&self) {
        self.uncertain.store(true, Ordering::Release);
    }

    pub(super) async fn settled(&self) -> bool {
        self.group.wait().await;
        !self.uncertain.load(Ordering::Acquire) && !self.timed_out.load(Ordering::Acquire)
    }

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
        try_wait: impl FnMut() -> io::Result<Option<Completion>> + Send + 'static,
        pid: u32,
        io_driver_available: bool,
    ) -> io::Result<Self> {
        #[cfg(not(unix))]
        let _ = io_driver_available;
        let (commands, mut received) = mpsc::unbounded_channel();
        let process_group = SharedProcessGroup(commands);
        let mut guard = ProcessGroupGuard::new(pid);
        #[cfg(unix)]
        let pinned = Arc::new(nanocode_sync::Slot::default());
        #[cfg(unix)]
        let owner = Arc::clone(&pinned);
        let exited = Arc::new(Exit::default());
        let reaped = Arc::clone(&exited);
        let wait = nanocode_platform::spawn_task(async move {
            #[cfg(not(unix))]
            let mut try_wait = try_wait;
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
                #[cfg(unix)]
                let status =
                    nanocode_sys::unix::peek_exit(pid).map(|exit| exit.map(Completion::piped));
                #[cfg(not(unix))]
                let status = try_wait();
                match status {
                    Ok(None) => {}
                    Ok(Some(status)) => {
                        #[cfg(unix)]
                        {
                            let leader = ExitedLeader {
                                guard,
                                reap: Box::new(try_wait),
                            };
                            if leader.guard.guarded.is_some() {
                                owner.put(leader);
                                drop(received);
                                if let Ok(group) = i32::try_from(pid) {
                                    let pinned = Arc::downgrade(&owner);
                                    let group_exit = Arc::clone(&reaped);
                                    drop(nanocode_platform::spawn_task(async move {
                                        let active = || {
                                            pinned.upgrade().is_some_and(|slot| !slot.is_empty())
                                        };
                                        if wait_for_group(group, active).await.is_ok()
                                            && let Some(pinned) = pinned.upgrade()
                                            && let Some(mut leader) = pinned.take()
                                        {
                                            leader.guard.disarm();
                                        } else {
                                            group_exit.lost();
                                        }
                                        group_exit.group.fire();
                                    }));
                                } else {
                                    reaped.lost();
                                    reaped.group.fire();
                                }
                            } else {
                                reaped.group.fire();
                            }
                        }
                        #[cfg(not(unix))]
                        {
                            guard.disarm();
                            reaped.group.fire();
                        }
                        reaped.mark();
                        return Ok(status);
                    }

                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) => {
                        guard.disarm();
                        reaped.lost();
                        reaped.group.fire();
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
            pinned,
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
            if result.is_err() {
                reaped.lost();
            }
            reaped.group.fire();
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
            pinned: Arc::default(),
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

#[cfg(target_os = "macos")]
async fn wait_for_group(group: i32, active: impl Fn() -> bool) -> io::Result<()> {
    use nanocode_sys::unix::{pinned_group_members, zombie_start_time};

    let mut previous = None;
    while active() {
        let current = nanocode_platform::spawn_blocking(move || {
            let mut zombies = HashMap::new();
            for pid in pinned_group_members(group).ok()? {
                let Ok(Some(start)) = zombie_start_time(pid) else {
                    return None;
                };
                zombies.insert(pid, start);
            }
            Some(zombies)
        })
        .await
        .map_err(io::Error::other)?;
        // A member could fork before becoming a zombie. Confirm its identity across a fresh snapshot.
        if let Some(zombies) = &current
            && (zombies.is_empty() || previous.as_ref() == Some(zombies))
        {
            return Ok(());
        }
        previous = current;
        nanocode_platform::sleep(Duration::from_millis(50)).await;
    }
    Err(io::ErrorKind::Interrupted.into())
}

#[cfg(all(unix, not(target_os = "macos")))]
async fn wait_for_group(group: i32, active: impl Fn() -> bool) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    let mut exited = HashMap::new();
    while active() {
        let GroupScan::Stable(members) =
            nanocode_platform::spawn_blocking(move || group_members(group, process_ids()?))
                .await
                .map_err(io::Error::other)??
        else {
            nanocode_platform::sleep(REAP_POLL_INTERVAL).await;
            continue;
        };
        if members.is_empty() {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        if members_exited(group, &members, &mut exited).await? {
            return Ok(());
        }
        #[cfg(not(target_os = "linux"))]
        nanocode_platform::sleep(Duration::from_millis(50)).await;
    }
    Err(io::ErrorKind::Interrupted.into())
}

#[cfg(target_os = "linux")]
async fn members_exited(
    group: i32,
    members: &[i32],
    exited: &mut HashMap<i32, OwnedFd>,
) -> io::Result<bool> {
    use nanocode_sys::unix::signal::{pidfd_open, pidfd_signal};

    exited
        .retain(|_, fd| !pidfd_signal(fd, 0).is_err_and(|e| e.raw_os_error() == Some(libc::ESRCH)));
    let mut confirmed = true;
    for &pid in members {
        if exited.contains_key(&pid) {
            continue;
        }
        // A member may fork after enumeration, even if its pidfd is already readable.
        confirmed = false;
        let fd = match pidfd_open(pid.cast_unsigned()) {
            Ok(fd) => fd,
            Err(error) if error.raw_os_error() == Some(libc::ESRCH) => continue,
            Err(error) => return Err(error),
        };
        match nanocode_sys::unix::process_group_of(pid) {
            Ok(pgid) if pgid == group => {}
            Ok(_) => continue,
            Err(error) if error.raw_os_error() == Some(libc::ESRCH) => continue,
            Err(error) => return Err(error),
        }
        if nanocode_sys::unix::readable_now(fd.as_fd())? {
            exited.insert(pid, fd);
        } else {
            let process = nanocode_executor::Source::new(fd)?;
            let _ = process.ready(nanocode_executor::Direction::Read).await;
        }
    }
    Ok(confirmed)
}

#[cfg(all(unix, not(target_os = "macos")))]
enum GroupScan {
    Stable(Vec<i32>),
    Unstable,
}

#[cfg(all(unix, not(target_os = "macos")))]
fn process_ids() -> io::Result<impl Iterator<Item = io::Result<i32>>> {
    let ids = std::fs::read_dir("/proc")?.filter_map(|entry| {
        entry
            .map(|entry| entry.file_name().to_str()?.parse().ok())
            .transpose()
    });
    Ok(ids)
}

#[cfg(all(unix, not(target_os = "macos")))]
fn group_members(
    group: i32,
    ids: impl IntoIterator<Item = io::Result<i32>>,
) -> io::Result<GroupScan> {
    let mut members = Vec::new();
    for id in ids {
        let id = id?;
        if id == group {
            continue;
        }
        match nanocode_sys::unix::process_group_of(id) {
            Ok(pgid) if pgid == group => members.push(id),
            Ok(_) => {}
            // A reaped member may have forked a successor absent from this directory snapshot.
            Err(error) if error.raw_os_error() == Some(libc::ESRCH) => {
                return Ok(GroupScan::Unstable);
            }
            Err(error) => return Err(error),
        }
    }
    Ok(GroupScan::Stable(members))
}

#[cfg(unix)]
struct ExitedLeader {
    guard: ProcessGroupGuard,
    reap: Box<dyn FnMut() -> io::Result<Option<Completion>> + Send>,
}

#[cfg(unix)]
impl Drop for ExitedLeader {
    fn drop(&mut self) {
        // WNOWAIT prevents PGID reuse until cancellation signals finish or natural exit disarms the guard.
        let _ = self.guard.terminate_and_disarm();
        loop {
            match (self.reap)() {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Ok(Some(_)) => break,
                other => {
                    nanocode_trace::warn!(error = ?other.err(), "failed to reap shell leader");
                    break;
                }
            }
        }
    }
}

pub(super) struct Workload {
    #[cfg(unix)]
    pinned: Arc<nanocode_sync::Slot<ExitedLeader>>,
    deadline: Option<JoinHandle<()>>,
}

impl Workload {
    pub(super) fn new(child: &ProcessChild, limit: Option<Duration>) -> Self {
        let deadline = limit
            .and_then(|limit| nanocode_platform::now().checked_add(limit))
            .map(|deadline| {
                let exited = child.exited();
                let leader = child.process_group.clone();
                #[cfg(unix)]
                let pinned = Arc::clone(&child.pinned);
                nanocode_platform::spawn_task(async move {
                    nanocode_platform::sleep_until(deadline).await;
                    if !exited.get() {
                        exited.timed_out.store(true, Ordering::Release);
                    }
                    if let Err(error) = leader.terminate().await {
                        nanocode_trace::warn!(%error, "failed to terminate timed-out shell");
                    }
                    #[cfg(unix)]
                    drop(pinned.take());
                })
            });
        Self {
            #[cfg(unix)]
            pinned: Arc::clone(&child.pinned),
            deadline,
        }
    }

    pub(super) fn has_descendants(&self) -> bool {
        #[cfg(unix)]
        return !self.pinned.is_empty();
        #[cfg(not(unix))]
        false
    }

    pub(super) async fn stop(&self) {
        if let Some(deadline) = &self.deadline {
            deadline.abort();
        }
        #[cfg(unix)]
        if let Some(mut leader) = self.pinned.take() {
            let Some(Guarded::Group(group)) = leader.guard.guarded else {
                return;
            };
            let _ = leader.guard.terminate_and_disarm();
            let _ = nanocode_platform::timeout(super::DRAIN_GRACE, wait_for_group(group, || true))
                .await;
        }
    }
}

impl Drop for Workload {
    fn drop(&mut self) {
        if let Some(deadline) = &self.deadline {
            deadline.abort();
        }
        #[cfg(unix)]
        drop(self.pinned.take());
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
    fn pty(terminal: OwnedFd) -> Self {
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
fn ready(pipe: impl AsFd, buffer: &mut [u8]) -> io::Result<Option<usize>> {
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
    command.args(shell.args(script, login));
    spawn_command(command, workspace, environment)
}

pub struct WebCommand<'a> {
    pub argv: &'a [String],
    pub input: &'a str,
    pub question: Option<&'a str>,
}

pub async fn run_web_commands(
    context: &crate::SessionContext,
    workspace: &Path,
    commands: &[WebCommand<'_>],
) -> Result<String, String> {
    let (environment, secrets) = sanitized_environment(context, &[], &[]);
    let limit = context.settings.tool_output_max_chars.unwrap_or_else(|| {
        nanocode_process_contracts::effective_token_limit(Some(
            nanocode_process_contracts::DEFAULT_MAX_OUTPUT_TOKENS,
        ))
    });
    let mut capture = super::SpillOutput::new(context, limit, &secrets);
    let run = async {
        for call in commands {
            let (program, args) = call.argv.split_first().ok_or("web tool disabled")?;
            let mut command = Command::new(program);
            command.args(args).arg(call.input).args(call.question);
            let mut process = spawn_command(command, workspace, &environment)
                .map_err(|error| format!("failed to start web command: {error}"))?;
            let ProcessOutput::Pipes {
                stdout: Some(stdout),
                stderr: Some(stderr),
            } = process.output
            else {
                return Err("web command pipes unavailable".to_owned());
            };
            capture
                .drain(stdout, stderr)
                .await
                .map_err(|error| error.to_string())?;
            let code = process
                .child
                .wait()
                .await
                .map_err(|error| error.to_string())?;
            if code != 0 {
                return Err(format!(
                    "web command exited with code {code}: {}",
                    capture.take()
                ));
            }
        }
        Ok(capture.take())
    };
    match context.bash_timeout_ms() {
        Some(ms) => nanocode_platform::timeout(Duration::from_millis(ms), run)
            .await
            .map_err(|_| format!("web command timed out after {ms} ms"))?,
        None => run.await,
    }
}

fn spawn_command(
    mut command: Command,
    workspace: &Path,
    environment: &[(OsString, OsString)],
) -> io::Result<SpawnedProcess> {
    command
        .current_dir(workspace)
        .env_clear()
        .envs(environment.iter().cloned())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);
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
fn open_terminal() -> io::Result<(OwnedFd, OwnedFd)> {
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
    context: &crate::SessionContext,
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
    for (name, value) in &context.environment {
        if crate::SessionEnvironment::controls(name) {
            continue;
        }
        if is_sensitive_name(name) {
            if let Some(value) = value.to_str() {
                redactor.add(value, REDACTED);
            }
        } else {
            environment.push((name.clone(), value.clone()));
        }
    }
    normalize_environment(&mut environment);
    for (name, value) in context.pass_env.iter().chain(overrides) {
        environment.retain(|(candidate, _)| candidate != name);
        environment.push((name.clone(), value.clone()));
        if is_sensitive_name(name)
            && let Some(value) = value.to_str()
        {
            redactor.add(value, REDACTED);
        }
    }
    crate::redact_pass_env(context, &mut redactor);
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
pub fn ambient_sensitive_environment(context: &crate::SessionContext) -> Vec<(OsString, OsString)> {
    context
        .environment
        .iter()
        .filter(|(name, _)| is_sensitive_name(name))
        .cloned()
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

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::{io::Read, os::unix::process::CommandExt};

    fn listed_pid(pid: u32) -> io::Result<i32> {
        for id in process_ids()? {
            let id = id?;
            if id == pid.cast_signed() {
                return Ok(id);
            }
        }
        Err(io::ErrorKind::NotFound.into())
    }

    #[test]
    fn failed_directory_entry_is_not_an_empty_group() {
        let error = io::ErrorKind::PermissionDenied;
        assert!(group_members(1, [Err(error.into())]).is_err_and(|e| e.kind() == error));
    }

    #[test]
    fn reaped_between_readdir_and_getpgid_keeps_successor_owned() -> io::Result<()> {
        let runtime = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let mut leader = std::process::Command::new("true")
                .process_group(0)
                .spawn()?;
            let pid = leader.id();
            let group = pid.cast_signed();
            let fork = concat!(
                "import os; os.read(0,1); os.fork() and os._exit(0); ",
                "os.write(1,os.read(0,1)); os.read(0,1)"
            );
            let mut member = std::process::Command::new("python3")
                .args(["-c", fork])
                .process_group(group)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?;
            let mut input = member.stdin.take().expect("stdin");
            let mut output = member.stdout.take().expect("stdout");
            let listed = listed_pid(member.id())?;
            input.write_all(b"1")?;
            assert!(member.wait()?.success());
            assert!(matches!(
                group_members(group, [Ok(listed)])?,
                GroupScan::Unstable
            ));

            let mut child = ProcessChild::new(
                move || {
                    leader
                        .try_wait()
                        .map(|status| status.map(Completion::piped))
                },
                pid,
                true,
            )?;
            let workload = Workload::new(&child, None);
            assert_eq!(child.wait().await?, 0);
            input.write_all(b"2")?;
            let mut ack = [0];
            output.read_exact(&mut ack)?;
            assert_eq!(ack, *b"2");
            assert!(workload.has_descendants());
            workload.stop().await;
            assert!(nanocode_sys::unix::readable_now(output.as_fd())?);
            assert_eq!(output.read(&mut ack)?, 0);
            Ok(())
        })
    }

    #[test]
    fn fork_between_group_scan_and_pidfd_check_keeps_successor_alive() -> io::Result<()> {
        let runtime = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async {
            let mut leader = std::process::Command::new("true")
                .process_group(0)
                .spawn()?;
            let pid = leader.id();
            let group = pid.cast_signed();
            let fork =
                "import os; os.read(0,1); os.fork() and os._exit(0); os.write(1,os.read(0,1))";
            let mut member = std::process::Command::new("python3")
                .args(["-c", fork])
                .process_group(group)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?;
            let mut input = member.stdin.take().expect("stdin");
            let listed = listed_pid(member.id())?;
            let GroupScan::Stable(snapshot) = group_members(group, [Ok(listed)])? else {
                panic!("member is still waiting for input");
            };
            assert_eq!(snapshot, [member.id().cast_signed()]);
            input.write_all(b"1")?;
            let fd = nanocode_sys::unix::signal::pidfd_open(member.id())?;
            let process = nanocode_executor::Source::new(fd)?;
            let _ = process.ready(nanocode_executor::Direction::Read).await;
            assert!(nanocode_sys::unix::peek_exit(member.id())?.is_some());
            assert!(!members_exited(group, &snapshot, &mut HashMap::new()).await?);

            let (reaped, mut done) = mpsc::unbounded_channel();
            let mut child = ProcessChild::new(
                move || {
                    let status = leader.try_wait()?;
                    if status.is_some() {
                        reaped.send(()).expect("observer");
                    }
                    Ok(status.map(Completion::piped))
                },
                pid,
                true,
            )?;
            assert_eq!(child.wait().await?, 0);
            assert!(
                nanocode_platform::timeout(Duration::from_millis(100), done.recv())
                    .await
                    .is_err()
            );
            input.write_all(b"2")?;
            let mut ack = [0];
            member.stdout.take().expect("stdout").read_exact(&mut ack)?;
            assert_eq!(ack, *b"2");
            nanocode_platform::timeout(Duration::from_secs(2), done.recv())
                .await
                .expect("reap with zombie present")
                .expect("leader reaped");
            assert!(member.wait()?.success());
            Ok(())
        })
    }
}
