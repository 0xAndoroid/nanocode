use std::time::{Duration, Instant};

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
            interrupt: (nanocode_platform::now() + execution).min(end - grace / 3),
            end,
        }
    }

    pub(super) fn stopping(limit: Option<Self>) -> Self {
        let interrupt = nanocode_platform::now();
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

#[cfg(unix)]
mod platform {
    use super::Deadline;
    use nanocode_executor::UnixStream;
    use nanocode_io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
    use nanocode_platform::timeout_at;
    use nanocode_sys::{
        libc,
        unix::{UNIX_SUN_PATH_MAX, signal},
    };
    use std::{io, path::PathBuf};

    pub(in crate::code_mode::pyrepl) struct Worker {
        pub(in crate::code_mode::pyrepl) active: bool,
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
        pub(in crate::code_mode::pyrepl) async fn connect(directory: PathBuf) -> io::Result<Self> {
            nanocode_platform::spawn_blocking(move || {
                let socket_path = directory.join("sock");
                if socket_path.as_os_str().as_encoded_bytes().len() > UNIX_SUN_PATH_MAX {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "pyrepl worker socket path {} exceeds AF_UNIX limit ({UNIX_SUN_PATH_MAX} bytes)",
                            socket_path.display()
                        ),
                    ));
                }
                let socket = std::os::unix::net::UnixStream::connect(&socket_path).map_err(
                    |error| {
                        io::Error::new(
                            error.kind(),
                            format!("connect pyrepl worker socket {}: {error}", socket_path.display()),
                        )
                    },
                )?;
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

        pub(in crate::code_mode::pyrepl) async fn acknowledged(
            &mut self,
            deadline: Deadline,
        ) -> bool {
            let terminate = deadline.interrupt + (deadline.end - deadline.interrupt) / 4;
            matches!(
                timeout_at(terminate, self.acknowledge_interrupt()).await,
                Ok(Ok(()))
            )
        }

        pub(in crate::code_mode::pyrepl) async fn terminate(
            &mut self,
            deadline: Deadline,
        ) -> io::Result<()> {
            let kill = deadline.interrupt + (deadline.end - deadline.interrupt) / 2;
            self.signal(libc::SIGTERM)?;
            if !matches!(timeout_at(kill, self.exited()).await, Ok(Ok(()))) {
                self.signal(libc::SIGKILL)?;
                timeout_at(deadline.end, self.exited()).await??;
            }
            Ok(())
        }
    }
}

#[cfg(any(windows, test))]
#[derive(Debug, PartialEq, Eq)]
struct WorkerEndpoint {
    host: std::net::IpAddr,
    port: u16,
    token: String,
    pid: u32,
    creation_time: Option<u64>,
}

#[cfg(any(windows, test))]
fn parse_worker_endpoint(raw: &str) -> std::io::Result<WorkerEndpoint> {
    let value: serde_json::Value = serde_json::from_str(raw)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
    let host_str = value
        .get("host")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("127.0.0.1");
    let host: std::net::IpAddr = host_str.parse().map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid pyrepl worker host",
        )
    })?;
    if !host.is_loopback() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "pyrepl worker endpoint must be loopback",
        ));
    }
    let port = value
        .get("port")
        .and_then(serde_json::Value::as_u64)
        .and_then(|port| u16::try_from(port).ok())
        .filter(|&port| port != 0)
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "missing or invalid pyrepl worker port",
            )
        })?;
    let token = value
        .get("token")
        .and_then(serde_json::Value::as_str)
        .filter(|token| !token.is_empty())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "missing pyrepl worker auth token",
            )
        })?
        .to_owned();
    let pid = value
        .get("pid")
        .and_then(serde_json::Value::as_u64)
        .and_then(|pid| u32::try_from(pid).ok())
        .filter(|&pid| pid != 0)
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "missing or invalid pyrepl worker pid",
            )
        })?;
    let creation_time = match value.get("creation_time") {
        None | Some(serde_json::Value::Null) => None,
        Some(raw_time) => Some(raw_time.as_u64().ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid pyrepl worker creation_time",
            )
        })?),
    };
    Ok(WorkerEndpoint {
        host,
        port,
        token,
        pid,
        creation_time,
    })
}

#[cfg(any(windows, test))]
fn verify_worker_fingerprint(
    fingerprint: &str,
    expected_pid: u32,
    expected_start: Option<u64>,
) -> std::io::Result<()> {
    let mut parts = fingerprint.split_whitespace();
    let pid = parts.next().and_then(|id| id.parse::<u32>().ok());
    if pid != Some(expected_pid) {
        return Err(std::io::Error::other(
            "pyrepl worker changed during connection",
        ));
    }
    if let Some(expected_start) = expected_start {
        let recorded_start = parts.next().and_then(|start| start.parse::<u64>().ok());
        if recorded_start != Some(expected_start) {
            return Err(std::io::Error::other(
                "pyrepl worker changed during connection",
            ));
        }
    }
    Ok(())
}

#[cfg(windows)]
mod platform {
    use super::{Deadline, parse_worker_endpoint, verify_worker_fingerprint};
    use nanocode_executor::TcpStream;
    use nanocode_io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
    use nanocode_platform::{timeout_at, windows::ProcessHandle};
    use std::{io, net::SocketAddr, path::PathBuf, time::Instant};

    pub(in crate::code_mode::pyrepl) struct Worker {
        pub(in crate::code_mode::pyrepl) active: bool,
        control: BufReader<TcpStream>,
        token: String,
        process: ProcessHandle,
    }

    impl Drop for Worker {
        fn drop(&mut self) {
            if self.active {
                let _ = self.process.terminate();
            }
        }
    }

    impl Worker {
        pub(in crate::code_mode::pyrepl) async fn connect(directory: PathBuf) -> io::Result<Self> {
            nanocode_platform::spawn_blocking(move || {
                let raw_endpoint = std::fs::read_to_string(directory.join("sock"))?;
                let endpoint = parse_worker_endpoint(&raw_endpoint)?;
                // Pin the Windows process object before verifying exec-hooks to prevent PID reuse.
                let process = ProcessHandle::open(endpoint.pid)?;
                let actual_start = process.creation_time()?;
                if let Some(expected_start) = endpoint.creation_time
                    && expected_start != actual_start
                {
                    return Err(io::Error::other("pyrepl worker changed during connection"));
                }
                let fingerprint = std::fs::read_to_string(directory.join("exec-hooks"))?;
                verify_worker_fingerprint(&fingerprint, endpoint.pid, Some(actual_start))?;

                let socket =
                    std::net::TcpStream::connect(SocketAddr::new(endpoint.host, endpoint.port))?;
                let _ = socket.set_nodelay(true);
                Ok(Self {
                    active: false,
                    control: BufReader::new(TcpStream::from_std(socket)?),
                    token: endpoint.token,
                    process,
                })
            })
            .await
            .map_err(io::Error::other)?
        }

        async fn send_control(&mut self, op: &str) -> io::Result<()> {
            let line = format!("{}\n", serde_json::json!({"op": op, "token": self.token}));
            self.control.get_mut().write_all(line.as_bytes()).await
        }

        async fn acknowledge_interrupt(&mut self) -> io::Result<()> {
            self.send_control("interrupt").await?;
            let mut line = String::new();
            loop {
                line.clear();
                let read = self.control.read_line(&mut line).await?;
                if read == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "pyrepl control connection closed before interrupt acknowledgement",
                    ));
                }
                let response: serde_json::Value =
                    serde_json::from_str(&line).map_err(io::Error::other)?;
                match response.get("running").and_then(serde_json::Value::as_bool) {
                    Some(false) => return Ok(()),
                    Some(true) => {}
                    None => return Err(io::Error::other("invalid pyrepl interrupt response")),
                }
            }
        }

        async fn wait_exited(&self, until: Instant) -> io::Result<()> {
            let handle = self.process.try_clone()?;
            let exited = nanocode_platform::spawn_blocking(move || {
                handle.wait_timeout(until.saturating_duration_since(nanocode_platform::now()))
            })
            .await
            .map_err(io::Error::other)??;
            if exited {
                Ok(())
            } else {
                Err(io::Error::from(io::ErrorKind::TimedOut))
            }
        }

        pub(in crate::code_mode::pyrepl) async fn acknowledged(
            &mut self,
            deadline: Deadline,
        ) -> bool {
            let terminate = deadline.interrupt + (deadline.end - deadline.interrupt) / 4;
            matches!(
                timeout_at(terminate, self.acknowledge_interrupt()).await,
                Ok(Ok(()))
            )
        }

        pub(in crate::code_mode::pyrepl) async fn terminate(
            &mut self,
            deadline: Deadline,
        ) -> io::Result<()> {
            let kill = deadline.interrupt + (deadline.end - deadline.interrupt) / 2;
            // Windows has no cross-process SIGTERM; request graceful shutdown over control TCP
            // first, then escalate to TerminateProcess (equivalent to SIGKILL).
            let _ = timeout_at(kill, self.send_control("shutdown")).await;
            if self.wait_exited(kill).await.is_err() {
                self.process.terminate()?;
                self.wait_exited(deadline.end).await?;
            }
            Ok(())
        }
    }
}

pub(super) use platform::Worker;

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

    #[test]
    fn worker_endpoint_requires_loopback_port_pid_and_token() {
        let valid_v4 = parse_worker_endpoint(
            r#"{"host":"127.0.0.1","port":54321,"token":"secret","pid":4242,"creation_time":133700}"#,
        )
        .expect("valid v4");
        assert_eq!(
            valid_v4,
            WorkerEndpoint {
                host: IpAddr::V4(Ipv4Addr::LOCALHOST),
                port: 54321,
                token: "secret".to_owned(),
                pid: 4242,
                creation_time: Some(133700),
            }
        );

        let valid_v6 = parse_worker_endpoint(r#"{"host":"::1","port":1234,"token":"tok","pid":9}"#)
            .expect("valid v6");
        assert_eq!(valid_v6.host, IpAddr::V6(Ipv6Addr::LOCALHOST));
        assert_eq!(valid_v6.creation_time, None);

        for rejected in [
            r#"{"host":"192.168.1.5","port":54321,"token":"secret","pid":4242}"#,
            r#"{"host":"0.0.0.0","port":54321,"token":"secret","pid":4242}"#,
            r#"{"host":"127.0.0.1","port":0,"token":"secret","pid":4242}"#,
            r#"{"host":"127.0.0.1","port":54321,"token":"","pid":4242}"#,
            r#"{"host":"127.0.0.1","port":54321,"token":"secret","pid":0}"#,
            r#"not-json"#,
        ] {
            assert!(
                parse_worker_endpoint(rejected).is_err(),
                "should reject: {rejected}"
            );
        }
    }

    #[test]
    fn worker_fingerprint_rejects_mismatched_pid_or_start_time() {
        assert!(verify_worker_fingerprint("4242 133700\n", 4242, Some(133700)).is_ok());
        assert!(verify_worker_fingerprint("4242 133700", 4243, Some(133700)).is_err());
        assert!(verify_worker_fingerprint("4242 133701", 4242, Some(133700)).is_err());
        assert!(verify_worker_fingerprint("4242", 4242, Some(133700)).is_err());
    }
}
