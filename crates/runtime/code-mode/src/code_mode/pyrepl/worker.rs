use nanocode_executor::{UnixStream, timeout_at};
use nanocode_io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use nanocode_sys::{libc, unix::signal};
use std::{
    io,
    path::PathBuf,
    time::{Duration, Instant},
};

const ESCALATION: Duration = Duration::from_millis(150);

#[derive(Clone, Copy)]
pub(super) struct Deadline {
    pub(super) interrupt: Instant,
    pub(super) end: Instant,
}

impl Deadline {
    pub(super) fn at_dispatch(started: Instant, limit: Duration) -> Self {
        let end = started + limit;
        let grace = ESCALATION.min(limit / 5);
        let execution = limit - grace;
        Self {
            interrupt: (Instant::now() + execution).min(end - grace / 3),
            end,
        }
    }

    pub(super) fn stopping(limit: Option<Self>) -> Self {
        let interrupt = Instant::now();
        Self {
            interrupt,
            end: limit
                .map_or(interrupt + ESCALATION, |limit| {
                    limit.end.min(interrupt + ESCALATION)
                })
                .max(interrupt),
        }
    }
}

pub(super) struct Worker {
    pub(super) active: bool,
    control: BufReader<UnixStream>,
    #[cfg(target_os = "linux")]
    process: nanocode_executor::Source<std::os::fd::OwnedFd>,
    #[cfg(not(target_os = "linux"))]
    process: i32,
}

impl Drop for Worker {
    fn drop(&mut self) {
        if self.active {
            let _ = self.signal(libc::SIGKILL);
        }
    }
}

impl Worker {
    pub(super) async fn connect(directory: PathBuf) -> io::Result<Self> {
        nanocode_executor::spawn_blocking(move || {
            let socket = std::os::unix::net::UnixStream::connect(directory.join("sock"))?;
            let pid = signal::peer_pid(&socket)?;
            #[cfg(target_os = "linux")]
            let process = nanocode_executor::Source::new(signal::pidfd_open(pid)?)?;
            #[cfg(not(target_os = "linux"))]
            let process = i32::try_from(pid).map_err(io::Error::other)?;
            let fingerprint = std::fs::read_to_string(directory.join("exec-hooks"))?;
            if fingerprint
                .split_whitespace()
                .next()
                .and_then(|id| id.parse().ok())
                != Some(pid)
            {
                return Err(io::Error::other("pyrepl worker changed during connection"));
            }
            Ok(Self {
                active: false,
                control: BufReader::new(UnixStream::from_std(socket)?),
                process,
            })
        })
        .await
        .map_err(io::Error::other)?
    }

    async fn acknowledge_interrupt(&mut self) -> io::Result<()> {
        self.control
            .get_mut()
            .write_all(b"{\"op\":\"interrupt\"}\n")
            .await?;
        let mut line = String::new();
        loop {
            line.clear();
            self.control.read_line(&mut line).await?;
            let response: serde_json::Value =
                serde_json::from_str(&line).map_err(io::Error::other)?;
            match response.get("running").and_then(serde_json::Value::as_bool) {
                Some(false) => return Ok(()),
                Some(true) => {}
                None => return Err(io::Error::other("invalid pyrepl interrupt response")),
            }
        }
    }

    fn signal(&self, signal: i32) -> io::Result<()> {
        #[cfg(target_os = "linux")]
        let result = signal::pidfd_signal(self.process.get_ref(), signal);
        #[cfg(not(target_os = "linux"))]
        let result = nanocode_platform::unix::signal_process(self.process, signal);
        match result {
            Err(error) if error.raw_os_error() == Some(libc::ESRCH) => Ok(()),
            other => other,
        }
    }

    async fn exited(&mut self) -> io::Result<()> {
        #[cfg(target_os = "linux")]
        {
            let event = self.process.ready(nanocode_executor::Direction::Read).await;
            if event.is_readable() || event.is_read_closed() {
                return Ok(());
            }
            Err(io::Error::other("pyrepl worker exit notification failed"))
        }
        #[cfg(not(target_os = "linux"))]
        {
            use nanocode_io::AsyncReadExt as _;
            match self.control.read(&mut [0]).await {
                Ok(0) => Ok(()),
                Err(error) if error.kind() == io::ErrorKind::ConnectionReset => Ok(()),
                Err(error) => Err(error),
                Ok(_) => Err(io::Error::other(
                    "unexpected pyrepl response during shutdown",
                )),
            }
        }
    }

    pub(super) async fn acknowledged(&mut self, deadline: Deadline) -> bool {
        let terminate = deadline.interrupt + (deadline.end - deadline.interrupt) / 4;
        matches!(
            timeout_at(terminate, self.acknowledge_interrupt()).await,
            Ok(Ok(()))
        )
    }

    pub(super) async fn terminate(&mut self, deadline: Deadline) -> io::Result<()> {
        let kill = deadline.interrupt + (deadline.end - deadline.interrupt) / 2;
        self.signal(libc::SIGTERM)?;
        if !matches!(timeout_at(kill, self.exited()).await, Ok(Ok(()))) {
            self.signal(libc::SIGKILL)?;
            timeout_at(deadline.end, self.exited()).await??;
        }
        Ok(())
    }
}
