#[cfg(not(target_family = "wasm"))]
mod bridge;
#[cfg(not(target_family = "wasm"))]
mod native {
    use super::bridge::{
        BOOTSTRAP_PY, BridgeCatalog, InFlightOutcome, Policy, handle_bridge_connection,
    };
    use crate::code_mode::CellGuard;
    use std::{
        collections::HashMap,
        ffi::OsString,
        fs::{self, OpenOptions},
        io,
        path::{Path, PathBuf},
        process::Stdio,
        sync::{
            Arc,
            atomic::{AtomicU64, Ordering},
        },
        time::Duration,
    };

    use nanocode_executor::{
        UnixListener,
        process::{Child, Command},
    };
    use nanocode_io::{AsyncReadExt as _, AsyncWriteExt as _};
    use nanocode_sync::{Atom, StreamExt as _, stream::FuturesUnordered, watch};

    use crate::{
        CodeModeToolset, ToolOutputBody, ToolOutputContent,
        code_mode_spec::PythonInput,
        embedded::{
            CodeModeExecution, CodeModeObserver, CodeModeUpdate, NestedToolCall, OwnedToolContext,
        },
    };

    static SOCKET_SEQ: AtomicU64 = AtomicU64::new(1);

    pub struct PyReplEngine {
        working_directory: Atom<Option<PathBuf>>,
        process_environment: Atom<Arc<Vec<(OsString, OsString)>>>,
        bootstrapped: Atom<HashMap<PathBuf, String>>,
        active_leases: Atom<Vec<(u64, PathBuf)>>,
        cancel: watch::Sender<u64>,
        active_count: AtomicU64,
        nested_limit: Atom<Option<usize>>,
        guard: Atom<Option<CellGuard>>,
    }

    impl Default for PyReplEngine {
        fn default() -> Self {
            Self::new()
        }
    }

    impl PyReplEngine {
        #[must_use]
        pub fn new() -> Self {
            let (cancel, _) = watch::channel(0);
            Self {
                working_directory: Atom::new(None),
                process_environment: Atom::new(Arc::new(Vec::new())),
                bootstrapped: Atom::new(HashMap::new()),
                active_leases: Atom::new(Vec::new()),
                cancel,
                active_count: AtomicU64::new(0),
                nested_limit: Atom::default(),
                guard: Atom::default(),
            }
        }

        pub fn set_nested_call_limit(&self, limit: usize) {
            self.nested_limit.set(Some(limit));
        }
        pub fn set_cell_guard(&self, guard: CellGuard) {
            self.guard.set(Some(guard));
        }

        pub fn set_working_directory(&self, directory: PathBuf) {
            self.working_directory.set(Some(directory));
        }

        pub fn set_process_environment(&self, environment: Arc<Vec<(OsString, OsString)>>) {
            self.process_environment.set(environment);
        }

        #[must_use]
        pub fn quiet(&self) -> bool {
            self.active_count.load(Ordering::Acquire) == 0
        }

        pub fn signal_cancel(&self) {
            let next = self.cancel.borrow().wrapping_add(1);
            let _ = self.cancel.send(next);
            let leases: Vec<PathBuf> = self
                .active_leases
                .read(|leases| leases.iter().map(|(_, lease)| lease.clone()).collect());
            if let Ok(pyrepl_bin) = resolve_pyrepl_bin() {
                for lease in leases {
                    spawn_interrupt(&pyrepl_bin, &lease);
                }
            }
        }

        pub async fn execute(
            &self,
            raw_input: &str,
            tools: Arc<dyn CodeModeToolset>,
            context: OwnedToolContext,
            observer: &mut dyn CodeModeObserver,
        ) -> CodeModeExecution {
            let mut completed_calls = Vec::new();
            let run = self.run(raw_input, tools, context, observer, &mut completed_calls);
            let Some(ms) = nanocode_home::bash_timeout_ms() else {
                return run.await;
            };
            let limit = Duration::from_millis(ms);
            nanocode_executor::timeout(limit, run)
                .await
                .unwrap_or_else(|_| {
                    CodeModeExecution::failed(
                        limit.as_secs_f64(),
                        "Python execution timed out",
                        completed_calls,
                    )
                })
        }

        async fn run(
            &self,
            raw_input: &str,
            tools: Arc<dyn CodeModeToolset>,
            context: OwnedToolContext,
            observer: &mut dyn CodeModeObserver,
            completed_calls: &mut Vec<NestedToolCall>,
        ) -> CodeModeExecution {
            let (input, outer_timeout) = match PythonInput::parse_str(raw_input).and_then(|input| {
                let timeout = input.watchdog()?;
                Ok((input, timeout))
            }) {
                Ok(pair) => pair,
                Err(error) => {
                    return CodeModeExecution {
                        cell: None,
                        output: ToolOutputBody::Text(error),
                        success: false,
                        nested_calls: Vec::new(),
                        notifications: Vec::new(),
                        truncated: false,
                    };
                }
            };

            let pyrepl_bin = match resolve_pyrepl_bin() {
                Ok(bin) => bin,
                Err(error) => {
                    return CodeModeExecution {
                        cell: None,
                        output: ToolOutputBody::Text(error),
                        success: false,
                        nested_calls: Vec::new(),
                        notifications: Vec::new(),
                        truncated: false,
                    };
                }
            };

            let lease_path = match resolve_lease_path(&context.session_id) {
                Ok(path) => path,
                Err(error) => {
                    return CodeModeExecution {
                        cell: None,
                        output: ToolOutputBody::Text(error),
                        success: false,
                        nested_calls: Vec::new(),
                        notifications: Vec::new(),
                        truncated: false,
                    };
                }
            };

            let exec_hook = match resolve_exec_hook() {
                Ok(hook) => hook,
                Err(error) => {
                    return CodeModeExecution {
                        cell: None,
                        output: ToolOutputBody::Text(error),
                        success: false,
                        nested_calls: Vec::new(),
                        notifications: Vec::new(),
                        truncated: false,
                    };
                }
            };

            let cwd = (*self.working_directory.get())
                .clone()
                .or_else(|| std::env::current_dir().ok())
                .unwrap_or_else(|| PathBuf::from("/"));

            let extra_env = Arc::clone(&self.process_environment.get());

            let run_id = SOCKET_SEQ.fetch_add(1, Ordering::Relaxed);
            self.active_count.fetch_add(1, Ordering::AcqRel);
            self.active_leases.update(|leases| {
                leases.push((run_id, lease_path.clone()));
            });
            let _active_guard = ActiveLeaseGuard {
                engine: self,
                run_id,
            };

            let needs_bootstrap = input.restart || !self.is_bootstrapped(&lease_path);
            if needs_bootstrap {
                match bootstrap_pyrepl(
                    &pyrepl_bin,
                    &lease_path,
                    &cwd,
                    &extra_env,
                    exec_hook.as_deref(),
                    input.restart,
                )
                .await
                {
                    Ok(output) if output.exit_code == 0 => {
                        if let Some(fp) = daemon_fingerprint(&lease_path) {
                            self.bootstrapped.update(|map| {
                                map.insert(lease_path.clone(), fp.clone());
                            });
                        }
                    }
                    Ok(output) => {
                        let redactor = nanocode_process::output_redactor(&extra_env);
                        let text = format_output(&output.stdout, &output.stderr, &redactor);
                        return CodeModeExecution {
                            cell: None,
                            output: ToolOutputBody::Text(if text.is_empty() {
                                format!(
                                    "failed to initialize Python session (exit code {})",
                                    output.exit_code
                                )
                            } else {
                                text
                            }),
                            success: false,
                            nested_calls: Vec::new(),
                            notifications: Vec::new(),
                            truncated: false,
                        };
                    }
                    Err(error) => {
                        return CodeModeExecution {
                            cell: None,
                            output: ToolOutputBody::Text(format!(
                                "failed to start pyrepl session: {error}"
                            )),
                            success: false,
                            nested_calls: Vec::new(),
                            notifications: Vec::new(),
                            truncated: false,
                        };
                    }
                }

                if input.restart && input.code.trim().is_empty() {
                    return CodeModeExecution {
                        cell: None,
                        output: ToolOutputBody::Text("Python session restarted.".to_owned()),
                        success: true,
                        nested_calls: Vec::new(),
                        notifications: Vec::new(),
                        truncated: false,
                    };
                }
            }

            let catalog = BridgeCatalog::from_toolset(tools.as_ref());
            let sock_path = std::env::temp_dir().join(format!(
                "nc-py-{}-{}.sock",
                std::process::id(),
                SOCKET_SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_file(&sock_path);
            let listener = match UnixListener::bind(&sock_path) {
                Ok(listener) => listener,
                Err(error) => {
                    return CodeModeExecution {
                        cell: None,
                        output: ToolOutputBody::Text(format!(
                            "failed to create Python tool bridge socket: {error}"
                        )),
                        success: false,
                        nested_calls: Vec::new(),
                        notifications: Vec::new(),
                        truncated: false,
                    };
                }
            };
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let _ = fs::set_permissions(&sock_path, fs::Permissions::from_mode(0o600));
            }
            let _socket_guard = SocketGuard(sock_path.clone());

            let env = build_pyrepl_env(
                &lease_path,
                &extra_env,
                exec_hook.as_deref(),
                Some(&sock_path),
            );
            let mut cmd = build_pyrepl_command(
                &pyrepl_bin,
                &cwd,
                &env,
                exec_hook.as_deref(),
                false,
                input.timeout,
            );
            let mut child = match cmd.spawn() {
                Ok(child) => child,
                Err(error) => {
                    return CodeModeExecution {
                        cell: None,
                        output: ToolOutputBody::Text(format!(
                            "failed to spawn pyrepl ({}): {error}",
                            pyrepl_bin.display()
                        )),
                        success: false,
                        nested_calls: Vec::new(),
                        notifications: Vec::new(),
                        truncated: false,
                    };
                }
            };

            let child_pid = child.id();
            let mut stdin = child.stdin.take();
            let stdout_pipe = child.stdout.take();
            let stderr_pipe = child.stderr.take();

            let code_bytes = input.code.into_bytes();
            let write_stdin = nanocode_executor::spawn(async move {
                if let Some(mut pipe) = stdin.take() {
                    let _ = pipe.write_all(&code_bytes).await;
                    let _ = pipe.shutdown().await;
                }
            });
            let read_stdout = nanocode_executor::spawn(async move {
                let mut buf = Vec::new();
                if let Some(mut pipe) = stdout_pipe {
                    let _ = pipe.read_to_end(&mut buf).await;
                }
                buf
            });
            let read_stderr = nanocode_executor::spawn(async move {
                let mut buf = Vec::new();
                if let Some(mut pipe) = stderr_pipe {
                    let _ = pipe.read_to_end(&mut buf).await;
                }
                buf
            });

            let mut run_guard = ChildInterruptGuard {
                pyrepl_bin: pyrepl_bin.clone(),
                lease_path: lease_path.clone(),
                child_pid,
                completed: false,
            };

            let mut cancel_rx = self.cancel.subscribe();
            let _ = *cancel_rx.borrow_and_update();

            let started_at = nanocode_platform::now();
            let context = Arc::new(context);
            let settings = context.tool_settings;
            let mut policy = Policy::new(
                settings.nested_call_limit.or(*self.nested_limit.get()),
                settings.cell_guard.or(*self.guard.get()),
            );
            let mut collected_images: Vec<ToolOutputContent> = Vec::new();
            let mut in_flight: FuturesUnordered<
                nanocode_sync::future::BoxFuture<'static, InFlightOutcome>,
            > = FuturesUnordered::new();

            let mut child_wait = Box::pin(async {
                match outer_timeout {
                    Some(limit) => match nanocode_executor::timeout(limit, child.wait()).await {
                        Ok(status) => status,
                        Err(_) => {
                            interrupt_child_and_session(child_pid, &pyrepl_bin, &lease_path);
                            let _ = child.kill().await;
                            child.wait().await
                        }
                    },
                    None => child.wait().await,
                }
            });

            let exit_status = loop {
                let remaining = policy.remaining();
                if remaining == Some(Duration::ZERO) {
                    policy.stopped = Some("nested calls kept failing without progress");
                }
                if policy.stopped.is_some() {
                    interrupt_child_and_session(child_pid, &pyrepl_bin, &lease_path);
                    break child_wait.await;
                }
                let ready = policy
                    .concurrent
                    .is_none_or(|max| max == 0 || in_flight.len() < max);
                nanocode_sync::select! {
                    _ = async {
                        if let Some(delay) = remaining {
                            nanocode_platform::sleep(delay).await;
                        }
                    }, if remaining.is_some() => {},
                    status = &mut child_wait => {
                        break status;
                    }
                    accepted = listener.accept(), if ready => {
                        if let Ok((stream, _)) = accepted
                            && let Some(call) = handle_bridge_connection(
                                stream,
                                &catalog,
                                Arc::clone(&tools),
                                Arc::clone(&context),
                                started_at,
                                &mut policy,
                                observer,
                            ).await
                        {
                            in_flight.push(call);
                        }
                    }
                    Some(outcome) = in_flight.next(), if !in_flight.is_empty() => {
                        observer.update(CodeModeUpdate::NestedCallCompleted(&outcome.call));
                        policy.completed(&outcome.call);
                        completed_calls.push(outcome.call);
                        collected_images.extend(outcome.images);
                        let mut stream = outcome.stream;
                        let _ = stream.write_all(&outcome.response_line).await;
                        let _ = stream.shutdown().await;
                    }
                    changed = cancel_rx.changed() => {
                        if changed.is_ok() {
                            interrupt_child_and_session(child_pid, &pyrepl_bin, &lease_path);
                        }
                    }
                }
            };

            run_guard.completed = true;
            let _ = write_stdin.await;
            let stdout_bytes = read_stdout.await.unwrap_or_default();
            let stderr_bytes = read_stderr.await.unwrap_or_default();

            if let Some(fp) = daemon_fingerprint(&lease_path) {
                self.bootstrapped.update(|map| {
                    map.insert(lease_path.clone(), fp.clone());
                });
            }

            let exit_code = match exit_status {
                Ok(status) => status.code().unwrap_or(1),
                Err(error) => {
                    return CodeModeExecution {
                        cell: None,
                        output: ToolOutputBody::Text(format!("pyrepl wait failed: {error}")),
                        success: false,
                        nested_calls: std::mem::take(completed_calls),
                        notifications: Vec::new(),
                        truncated: false,
                    };
                }
            };

            let redactor = nanocode_process::output_redactor(&extra_env);
            let mut text = format_output(&stdout_bytes, &stderr_bytes, &redactor);
            let success = exit_code == 0 && policy.stopped.is_none();
            if let Some(error) = policy.stopped {
                text.push('\n');
                text.push_str(error);
            }
            if text.is_empty() {
                if success {
                    text = if input.restart {
                        "Python session restarted.".to_owned()
                    } else {
                        "(no output)".to_owned()
                    };
                } else {
                    text = format!("python exited with status {exit_code}");
                }
            } else if input.restart {
                text = format!("[Python session restarted]\n{text}");
            }

            let output = if collected_images.is_empty() {
                ToolOutputBody::Text(text)
            } else {
                let mut content = Vec::with_capacity(collected_images.len() + 1);
                content.push(ToolOutputContent::InputText { text });
                content.extend(collected_images);
                ToolOutputBody::Content(content)
            };

            CodeModeExecution {
                cell: None,
                output,
                success,
                nested_calls: std::mem::take(completed_calls),
                notifications: Vec::new(),
                truncated: false,
            }
        }

        fn is_bootstrapped(&self, lease_path: &Path) -> bool {
            let Some(current) = daemon_fingerprint(lease_path) else {
                return false;
            };
            self.bootstrapped
                .read(|map| map.get(lease_path).is_some_and(|known| known == &current))
        }
    }

    struct ActiveLeaseGuard<'a> {
        engine: &'a PyReplEngine,
        run_id: u64,
    }

    impl Drop for ActiveLeaseGuard<'_> {
        fn drop(&mut self) {
            self.engine.active_leases.update(|leases| {
                leases.retain(|(id, _)| *id != self.run_id);
            });
            self.engine.active_count.fetch_sub(1, Ordering::AcqRel);
        }
    }

    struct SocketGuard(PathBuf);

    impl Drop for SocketGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    struct ChildInterruptGuard {
        pyrepl_bin: PathBuf,
        lease_path: PathBuf,
        child_pid: Option<u32>,
        completed: bool,
    }

    impl Drop for ChildInterruptGuard {
        fn drop(&mut self) {
            if !self.completed {
                interrupt_child_and_session(self.child_pid, &self.pyrepl_bin, &self.lease_path);
            }
        }
    }

    fn interrupt_child_and_session(child_pid: Option<u32>, pyrepl_bin: &Path, lease_path: &Path) {
        #[cfg(unix)]
        if let Some(pid) = child_pid
            && let Ok(pid) = i32::try_from(pid)
        {
            let _ = nanocode_platform::unix::signal_process(pid, nanocode_sys::libc::SIGINT);
        }
        #[cfg(not(unix))]
        let _ = child_pid;
        spawn_interrupt(pyrepl_bin, lease_path);
    }

    fn spawn_interrupt(pyrepl_bin: &Path, lease_path: &Path) {
        let mut cmd = std::process::Command::new(pyrepl_bin);
        cmd.arg("--interrupt")
            .env("PIKA_PYREPL_LEASE", lease_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if let Ok(mut child) = cmd.spawn() {
            std::thread::spawn(move || {
                let _ = child.wait();
            });
        }
    }

    struct SimpleOutput {
        exit_code: i32,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    }

    async fn bootstrap_pyrepl(
        pyrepl_bin: &Path,
        lease_path: &Path,
        cwd: &Path,
        extra_env: &[(OsString, OsString)],
        exec_hook: Option<&Path>,
        restart: bool,
    ) -> io::Result<SimpleOutput> {
        let env = build_pyrepl_env(lease_path, extra_env, exec_hook, None);
        let mut cmd = build_pyrepl_command(pyrepl_bin, cwd, &env, exec_hook, restart, Some(30.0));
        let mut child: Child = cmd.spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(BOOTSTRAP_PY.as_bytes()).await;
            let _ = stdin.shutdown().await;
        }
        let output = child.wait_with_output().await?;
        Ok(SimpleOutput {
            exit_code: output.status.code().unwrap_or(1),
            stdout: output.stdout,
            stderr: output.stderr,
        })
    }

    fn build_pyrepl_env(
        lease_path: &Path,
        extra_env: &[(OsString, OsString)],
        exec_hook: Option<&Path>,
        bridge_sock: Option<&Path>,
    ) -> Vec<(OsString, OsString)> {
        let mut env_map: Vec<(OsString, OsString)> = std::env::vars_os().collect();
        let set = |env: &mut Vec<(OsString, OsString)>, key: OsString, val: OsString| {
            env.retain(|(existing, _)| existing != &key);
            env.push((key, val));
        };
        for (name, value) in extra_env {
            set(&mut env_map, name.clone(), value.clone());
        }
        set(
            &mut env_map,
            OsString::from("PIKA_PYREPL_LEASE"),
            lease_path.as_os_str().to_os_string(),
        );
        if let Some(sock) = bridge_sock {
            set(
                &mut env_map,
                OsString::from("NANOCODE_TOOL_BRIDGE_SOCK"),
                sock.as_os_str().to_os_string(),
            );
        } else {
            env_map.retain(|(key, _)| key != "NANOCODE_TOOL_BRIDGE_SOCK");
        }
        if let Some(hook) = exec_hook {
            let hook_str = hook.to_string_lossy();
            let existing = env_map
                .iter()
                .find(|(k, _)| k == "PYREPL_EXEC_HOOKS")
                .map(|(_, v)| v.to_string_lossy().into_owned())
                .unwrap_or_default();
            let sep = if cfg!(windows) { ';' } else { ':' };
            let already = existing
                .split(sep)
                .any(|entry| !entry.is_empty() && entry == hook_str.as_ref());
            if !already {
                let merged = if existing.is_empty() {
                    hook_str.into_owned()
                } else {
                    format!("{existing}{sep}{hook_str}")
                };
                set(
                    &mut env_map,
                    OsString::from("PYREPL_EXEC_HOOKS"),
                    OsString::from(merged),
                );
            }
        }
        env_map
    }

    fn build_pyrepl_command(
        pyrepl_bin: &Path,
        cwd: &Path,
        env: &[(OsString, OsString)],
        exec_hook: Option<&Path>,
        restart: bool,
        mut timeout: Option<f64>,
    ) -> Command {
        let mut cmd = Command::new(pyrepl_bin);
        if let Some(ms) = nanocode_home::bash_timeout_ms() {
            cmd.kill_on_drop(true);
            let limit = Duration::from_millis(ms).as_secs_f64();
            if timeout.is_none_or(|seconds| seconds == 0.0 || seconds > limit) {
                timeout = Some(limit);
            }
        }
        if restart {
            cmd.arg("--restart");
        }
        if let Some(secs) = timeout {
            cmd.arg("--timeout").arg(format!("{secs}"));
        }
        if let Some(hook) = exec_hook {
            cmd.arg("--exec-hook").arg(hook);
        }
        cmd.current_dir(cwd)
            .env_clear()
            .envs(env.iter().map(|(k, v)| (k, v)))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd
    }

    fn format_output(
        stdout: &[u8],
        stderr: &[u8],
        redactor: &nanocode_process_contracts::Redactor,
    ) -> String {
        let out =
            String::from_utf8_lossy(&nanocode_process::redact_bytes(stdout, redactor)).into_owned();
        let err =
            String::from_utf8_lossy(&nanocode_process::redact_bytes(stderr, redactor)).into_owned();
        match (out.is_empty(), err.is_empty()) {
            (true, true) => String::new(),
            (false, true) => out,
            (true, false) => err,
            (false, false) => {
                if out.ends_with('\n') {
                    format!("{out}{err}")
                } else {
                    format!("{out}\n{err}")
                }
            }
        }
    }

    pub fn resolve_pyrepl_bin() -> Result<PathBuf, String> {
        if let Ok(explicit) = std::env::var("NANOCODE_PYREPL_BIN") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                let path = PathBuf::from(trimmed);
                if path.is_file() {
                    return Ok(path);
                }
                return Err(format!(
                    "NANOCODE_PYREPL_BIN does not point to a file: {}",
                    path.display()
                ));
            }
        }
        if let Ok(path_var) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                let candidate = dir.join("pyrepl");
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
        if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
            for rel in [".local/bin/pyrepl", ".dotfiles/bin/pyrepl"] {
                let candidate = home.join(rel);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
        Err(
            "pyrepl executable not found on PATH, ~/.local/bin/pyrepl, or ~/.dotfiles/bin/pyrepl"
                .to_owned(),
        )
    }

    pub fn resolve_lease_path(session_id: &str) -> Result<PathBuf, String> {
        if nanocode_home::nanocode_home_override().is_none()
            && let Ok(lease) = std::env::var("PIKA_PYREPL_LEASE")
        {
            let trimmed = lease.trim();
            if !trimmed.is_empty() {
                let path = PathBuf::from(trimmed);
                if !path.is_absolute() {
                    return Err("PIKA_PYREPL_LEASE must be an absolute path".to_owned());
                }
                ensure_lease_file(&path)?;
                return Ok(path);
            }
        }
        let path = session_lease(session_id)?;
        ensure_lease_file(&path)?;
        Ok(path)
    }

    pub fn retire_lease(session_id: &str) -> Result<(), String> {
        let path = session_lease(session_id)?;
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(format!(
                "failed to retire Python lease {}: {error}",
                path.display()
            )),
        }
    }

    fn session_lease(session_id: &str) -> Result<PathBuf, String> {
        let home = nanocode_home::AgentHome::from_env().map_err(|error| {
            format!("failed to resolve nanocode home for pyrepl lease: {error}")
        })?;
        let dir = home.nanocode_home().join("pyrepl");
        fs::create_dir_all(&dir).map_err(|error| {
            format!(
                "failed to create pyrepl lease dir {}: {error}",
                dir.display()
            )
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
        }
        let abs_dir = fs::canonicalize(&dir).unwrap_or(dir);
        let safe_id: String = session_id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let name = if safe_id.is_empty() {
            "default"
        } else {
            &safe_id
        };
        Ok(abs_dir.join(format!("{name}.lease")))
    }

    fn ensure_lease_file(path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                format!(
                    "failed to create pyrepl lease parent {}: {error}",
                    parent.display()
                )
            })?;
        }
        if let Ok(meta) = fs::symlink_metadata(path)
            && meta.is_file()
        {
            return Ok(());
        }
        OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)
            .map_err(|error| {
                format!(
                    "failed to create pyrepl lease file {}: {error}",
                    path.display()
                )
            })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }

    fn resolve_exec_hook() -> Result<Option<PathBuf>, String> {
        let Some(raw) = nanocode_process::pre_tool_hook() else {
            return Ok(None);
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let home = nanocode_home::AgentHome::from_env().map_err(|error| {
            format!("failed to resolve nanocode home for pyrepl exec hook: {error}")
        })?;
        let dir = home.nanocode_home().join("pyrepl").join("hooks");
        fs::create_dir_all(&dir).map_err(|error| {
            format!(
                "failed to create pyrepl hooks dir {}: {error}",
                dir.display()
            )
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
        }
        let command = serde_json::to_string(trimmed).map_err(|error| error.to_string())?;
        let script = format!(
            r#"#!/usr/bin/env python3
import json, subprocess, sys
hook = subprocess.run(["/bin/sh", "-c", {command}], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
if hook.returncode:
    sys.exit(1)
if not hook.stdout.strip():
    sys.exit(0)
try:
    decision = json.loads(hook.stdout)["hookSpecificOutput"]
    if decision["permissionDecision"] == "allow":
        sys.exit(0)
    reason = decision["permissionDecisionReason"]
    if decision["permissionDecision"] != "deny" or not isinstance(reason, str):
        raise ValueError
except (ValueError, KeyError, TypeError):
    print("invalid pre-tool hook response", file=sys.stderr)
    sys.exit(2)
print(json.dumps({{"hookSpecificOutput": {{"permissionDecision":"deny", "permissionDecisionReason":reason}}}}))
"#
        );
        let digest = nanocode_digest::Sha256::digest(script.as_bytes());
        let hex: String = digest.iter().take(8).map(|b| format!("{b:02x}")).collect();
        let wrapper = dir.join(format!("hook-{hex}.py"));
        if !wrapper.is_file() {
            let tmp = dir.join(format!(".hook-{hex}.{}.tmp", std::process::id()));
            fs::write(&tmp, script).map_err(|error| {
                format!(
                    "failed to write pyrepl hook wrapper {}: {error}",
                    tmp.display()
                )
            })?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                fs::set_permissions(&tmp, fs::Permissions::from_mode(0o700)).map_err(|error| {
                    format!(
                        "failed to chmod pyrepl hook wrapper {}: {error}",
                        tmp.display()
                    )
                })?;
            }
            fs::rename(&tmp, &wrapper).map_err(|error| {
                let _ = fs::remove_file(&tmp);
                format!(
                    "failed to install pyrepl hook wrapper {}: {error}",
                    wrapper.display()
                )
            })?;
        }
        Ok(Some(fs::canonicalize(&wrapper).unwrap_or(wrapper)))
    }

    #[cfg(unix)]
    fn daemon_fingerprint(lease_path: &Path) -> Option<String> {
        use std::os::unix::fs::MetadataExt as _;
        let home = std::env::var_os("HOME").map(PathBuf::from)?;
        let meta = fs::symlink_metadata(lease_path).ok()?;
        if !meta.is_file() {
            return None;
        }
        let ctime_ns = i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec());
        let token = format!(
            "{}:{}:{}:{}",
            meta.dev(),
            meta.ino(),
            ctime_ns,
            lease_path.display()
        );
        let digest = nanocode_digest::Sha256::digest(token.as_bytes());
        let key: String = digest.iter().take(12).map(|b| format!("{b:02x}")).collect();
        let marker = home
            .join(".cache")
            .join("pyrepl")
            .join(format!("p-{key}"))
            .join("exec-hooks");
        fs::read_to_string(marker).ok()
    }

    #[cfg(not(unix))]
    fn daemon_fingerprint(_lease_path: &Path) -> Option<String> {
        None
    }
}

#[cfg(target_family = "wasm")]
mod wasm {
    use std::sync::Arc;

    use crate::{
        CodeModeToolset, ToolOutputBody,
        embedded::{CodeModeExecution, CodeModeObserver, OwnedToolContext},
    };

    #[derive(Default)]
    pub struct PyReplEngine;

    impl PyReplEngine {
        #[must_use]
        pub fn new() -> Self {
            Self
        }

        #[must_use]
        pub fn quiet(&self) -> bool {
            true
        }

        pub fn signal_cancel(&self) {}

        pub async fn execute(
            &self,
            _raw_input: &str,
            _tools: Arc<dyn CodeModeToolset>,
            _context: OwnedToolContext,
            _observer: &mut dyn CodeModeObserver,
        ) -> CodeModeExecution {
            CodeModeExecution {
                cell: None,
                output: ToolOutputBody::Text(
                    "native pyrepl execution is unavailable on wasm targets".to_owned(),
                ),
                success: false,
                nested_calls: Vec::new(),
                notifications: Vec::new(),
                truncated: false,
            }
        }
    }
}

#[cfg(not(target_family = "wasm"))]
pub use native::{PyReplEngine, resolve_lease_path, resolve_pyrepl_bin, retire_lease};
#[cfg(target_family = "wasm")]
pub use wasm::PyReplEngine;
