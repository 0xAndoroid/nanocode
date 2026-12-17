#[cfg(not(target_family = "wasm"))]
mod bridge;
#[cfg(not(target_family = "wasm"))]
mod worker;
#[cfg(not(target_family = "wasm"))]
mod native {
    use super::bridge::{
        BOOTSTRAP_PY, BridgeCallContext, BridgeCatalog, BridgeListener, BridgeOutput, Policy,
        serve_bridge,
    };
    use super::worker::{Deadline, Worker};
    use crate::code_mode::{CellGuard, failed};
    use std::{
        collections::HashMap,
        ffi::{OsStr, OsString},
        fs::{self, OpenOptions},
        io,
        path::{Path, PathBuf},
        process::Stdio,
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicU64, Ordering},
        },
        time::{Duration, Instant},
    };

    use nanocode_executor::process::{Child, Command};
    use nanocode_io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
    use nanocode_process::ProcessGroupGuard;
    use nanocode_sync::{Atom, watch};

    use crate::{
        CodeModeToolset, ToolOutputBody, ToolOutputContent,
        code_mode_spec::PythonInput,
        embedded::{CodeModeExecution, CodeModeObserver, OwnedToolContext},
    };

    fn timeout_message(message: impl Into<String>, timeout: Option<Duration>) -> String {
        let mut message = message.into();
        if let Some(advice) = timeout.and_then(nanocode_home::bash_timeout_error)
            && !crate::sim::mutated(crate::sim::Mutation::PythonTimeoutNoAdvice)
        {
            if !message.ends_with('\n') {
                message.push('\n');
            }
            message.push_str(&advice);
        }
        message
    }

    pub(crate) fn interrupted_timeout(reset: Option<String>, timeout: Option<Duration>) -> String {
        let message = reset.unwrap_or_else(|| {
            "Python execution timed out; the session keeps its state".to_owned()
        });
        timeout_message(message, timeout)
    }

    pub struct PyReplEngine {
        working_directory: Atom<Option<PathBuf>>,
        process_environment: Atom<Arc<Vec<(OsString, OsString)>>>,
        bootstrapped: Atom<HashMap<PathBuf, String>>,
        cancel: watch::Sender<u64>,
        preempted: AtomicBool,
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
                cancel,
                preempted: AtomicBool::new(false),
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
        }

        pub fn preempt(&self) {
            self.preempted.store(true, Ordering::Release);
            self.signal_cancel();
        }

        pub fn settle(&self) {
            self.preempted.store(false, Ordering::Release);
        }

        pub async fn execute(
            &self,
            raw_input: &str,
            tools: Arc<dyn CodeModeToolset>,
            context: OwnedToolContext,
            observer: &mut dyn CodeModeObserver,
        ) -> CodeModeExecution {
            let started = nanocode_platform::now();
            let cap = nanocode_home::bash_timeout_ms().map(Duration::from_millis);
            let run = self.run(raw_input, tools, context, observer, started, cap);
            let mut execution = match cap {
                Some(limit) => nanocode_platform::timeout_at(started + limit, run)
                    .await
                    .unwrap_or_else(|_| {
                        failed(timeout_message("Python execution timed out", Some(limit)))
                    }),
                None => run.await,
            };
            crate::image::omit_image_data(&mut execution.output);
            execution
        }

        async fn run(
            &self,
            raw_input: &str,
            tools: Arc<dyn CodeModeToolset>,
            context: OwnedToolContext,
            observer: &mut dyn CodeModeObserver,
            started: Instant,
            cap: Option<Duration>,
        ) -> CodeModeExecution {
            let input = match PythonInput::parse_str(raw_input) {
                Ok(input) => input,
                Err(error) => return failed(error),
            };

            let policy = match nanocode_process::active_command_policy() {
                Ok(policy) => policy,
                Err(error) => return failed(error),
            };

            let pyrepl_bin = match resolve_pyrepl_bin() {
                Ok(bin) => bin,
                Err(error) => return failed(error),
            };

            let lease_path = match resolve_lease_path(&context.session_id) {
                Ok(path) => path,
                Err(error) => return failed(error),
            };

            let exec_hook = match policy {
                nanocode_process::ActiveCommandPolicy::Hook(hook) => match resolve_exec_hook(&hook)
                {
                    Ok(path) => Some(path),
                    Err(error) => return failed(error),
                },
                nanocode_process::ActiveCommandPolicy::Scoped
                | nanocode_process::ActiveCommandPolicy::AllowAll => None,
            };

            let cwd = (*self.working_directory.get())
                .clone()
                .or_else(|| std::env::current_dir().ok())
                .unwrap_or_else(default_working_directory);

            let extra_env = Arc::clone(&self.process_environment.get());

            self.active_count.fetch_add(1, Ordering::AcqRel);
            let _active_guard = ActiveLeaseGuard(&self.active_count);
            let mut cancel_rx = self.cancel.subscribe();
            let _ = *cancel_rx.borrow_and_update();
            if self.preempted.load(Ordering::Acquire) {
                return interrupted(
                    nanocode_platform::elapsed(started).as_secs_f64(),
                    None,
                    Vec::new(),
                );
            }

            let catalog = BridgeCatalog::from_toolset(tools.as_ref());
            let listener = match BridgeListener::bind() {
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

            let env = build_pyrepl_env(
                &lease_path,
                &extra_env,
                exec_hook.as_deref(),
                Some(listener.env_vars()),
            );
            let mut cmd = match build_pyrepl_command(
                &pyrepl_bin,
                &cwd,
                &env,
                exec_hook.as_deref(),
                false,
                input.timeout.or(cap.map(|_| 0.0)),
            )
            .await
            {
                Ok(cmd) => cmd,
                Err(error) => {
                    return failed(format!(
                        "failed to spawn pyrepl ({}): {error}",
                        pyrepl_bin.display()
                    ));
                }
            };
            cmd.arg("--report-directory")
                .arg("--max-output")
                .arg(usize::MAX.to_string());
            if let Some(gate) = &context.cell_gate
                && let Err(error) = gate.gate().await
            {
                return failed(format!(
                    "Python did not run: could not record the call: {error}"
                ));
            }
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

            let mut client = child.id().map(ProcessGroupGuard::new);

            let mut stdout = BufReader::new(child.stdout.take().expect("piped pyrepl stdout"));
            let mut header = String::new();
            match stdout.read_line(&mut header).await {
                Ok(0) => {
                    let output = match child.wait_with_output().await {
                        Ok(output) => output,
                        Err(error) => return failed(format!("pyrepl startup: {error}")),
                    };
                    let redactor = nanocode_process::output_redactor(&extra_env);
                    if let Some(guard) = &mut client {
                        guard.disarm();
                    }
                    let error = format_output(&[], &output.stderr, &redactor);
                    return failed(format!("pyrepl did not report its directory: {error}"));
                }
                Err(error) => return failed(format!("pyrepl startup: {error}")),
                Ok(_) => {}
            }
            let directory = match serde_json::from_str::<PathBuf>(&header) {
                Ok(path) if path.is_absolute() => path,
                _ => return failed("pyrepl reported an invalid directory".into()),
            };
            let needs_bootstrap = input.restart || !self.is_bootstrapped(&directory);
            if needs_bootstrap {
                let bootstrap = bootstrap_pyrepl(
                    &pyrepl_bin,
                    &lease_path,
                    &cwd,
                    &extra_env,
                    exec_hook.as_deref(),
                    input.restart,
                );
                match bootstrap.await {
                    Ok(output) if output.exit_code == 0 => {
                        if let Some(fp) = daemon_fingerprint(&directory) {
                            self.bootstrapped.update(|map| {
                                map.insert(directory.clone(), fp.clone());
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

            let mut worker = match Worker::connect(directory.clone()).await {
                Ok(worker) => worker,
                Err(error) => return failed(format!("cannot connect to pyrepl worker: {error}")),
            };
            let deadline = cap.map(|limit| Deadline::at_dispatch(started, limit));
            if deadline.is_some_and(|limit| nanocode_platform::now() >= limit.interrupt) {
                return failed(timeout_message(
                    "Python execution timed out during initialization",
                    cap,
                ));
            }
            let client_timeout = input
                .timeout
                .filter(|secs| *secs > 0.0)
                .and_then(|secs| Duration::try_from_secs_f64(secs).ok());
            let client_deadline = client_timeout
                .and_then(|timeout| Deadline::stopping(None).end.checked_add(timeout));
            let cap_interrupt = deadline.map(|limit| limit.interrupt);
            let interrupt = cap_interrupt.into_iter().chain(client_deadline).min();
            let mut stdin = child.stdin.take();
            let stderr = child.stderr.take().expect("piped pyrepl stderr");

            worker.active = true;
            let code_bytes = input.code.into_bytes();
            let write_stdin = nanocode_platform::spawn_task(async move {
                if let Some(mut pipe) = stdin.take() {
                    let _ = pipe.write_all(&code_bytes).await;
                    let _ = pipe.shutdown().await;
                }
            });
            let capture = nanocode_process::SpillOutput::new(
                nanocode_home::session_settings()
                    .tool_output_max_chars
                    .unwrap_or(16_000),
                &nanocode_process::output_redactor(&extra_env),
            );
            let read_output =
                nanocode_platform::spawn_task(capture.read_with_truncation(stdout, stderr));

            let started_at = nanocode_platform::now();
            let context = Arc::new(context);
            let settings = context.tool_settings;
            let mut policy = Policy::new(
                settings.nested_call_limit.or(*self.nested_limit.get()),
                settings.cell_guard.or(*self.guard.get()),
            );
            let mut nested = BridgeOutput::default();

            let serve = serve_bridge(
                || listener.accept(),
                child.wait(),
                BridgeCallContext {
                    token: listener.auth_token(),
                    catalog: &catalog,
                    tools: &tools,
                    context: &context,
                    parent_started: started_at,
                },
                &mut policy,
                observer,
                &mut nested,
            );
            let mut cancelled = false;
            let result = nanocode_sync::select! {
                result = async {
                    match interrupt {
                        Some(at) => nanocode_platform::timeout_at(at, serve).await,
                        None => Ok(serve.await),
                    }
                } => result,
                _ = cancel_rx.changed() => {
                    cancelled = true;
                    Ok(None)
                }
            };
            let exit_status = match result {
                Ok(Some(status)) => {
                    if let Some(guard) = &mut client {
                        guard.disarm();
                    }
                    status
                }
                Ok(None) | Err(_) => {
                    drop(client);
                    let stop = self.stop_worker(&directory, &mut worker, deadline).await;
                    if cancelled && self.preempted.load(Ordering::Acquire) {
                        let _ = child.wait().await;
                        let captured = match read_output.await {
                            Ok(Ok((text, _))) if text.is_empty() => "(no output)".to_owned(),
                            Ok(Ok((text, _))) => text,
                            Ok(Err(error)) => format!("(the output could not be read: {error})"),
                            Err(error) => format!("(the output could not be read: {error})"),
                        };
                        return interrupted(
                            nanocode_platform::elapsed(started).as_secs_f64(),
                            Some((captured, stop)),
                            nested.calls,
                        );
                    }
                    let message = if result.is_err() {
                        interrupted_timeout(
                            stop.as_ref().map(WorkerStop::timed_out),
                            cap.filter(|_| interrupt == cap_interrupt),
                        )
                    } else {
                        policy
                            .stopped
                            .unwrap_or("Python execution cancelled")
                            .to_owned()
                    };
                    let _ = child.wait().await;
                    return CodeModeExecution::failed(
                        nanocode_platform::elapsed(started).as_secs_f64(),
                        &message,
                        nested.calls,
                    );
                }
            };
            let timed_out = exit_status
                .as_ref()
                .is_ok_and(|status| status.code() == Some(124));
            if timed_out
                && let Some(stop) = self.stop_worker(&directory, &mut worker, deadline).await
            {
                return CodeModeExecution::failed(
                    nanocode_platform::elapsed(started).as_secs_f64(),
                    &timeout_message(stop.timed_out(), client_timeout),
                    nested.calls,
                );
            }
            worker.active = false;
            let _ = write_stdin.await;
            let (mut text, truncated) = match read_output.await {
                Ok(Ok(text)) => text,
                Ok(Err(error)) => return failed(format!("pyrepl output: {error}")),
                Err(error) => return failed(format!("pyrepl output task: {error}")),
            };

            if let Some(fp) = daemon_fingerprint(&directory) {
                self.bootstrapped.update(|map| {
                    map.insert(directory.clone(), fp.clone());
                });
            }

            let exit_code = match exit_status {
                Ok(status) => status.code().unwrap_or(1),
                Err(error) => {
                    return CodeModeExecution {
                        cell: None,
                        output: ToolOutputBody::Text(format!("pyrepl wait failed: {error}")),
                        success: false,
                        nested_calls: nested.calls,
                        notifications: Vec::new(),
                        truncated: false,
                    };
                }
            };

            let success = exit_code == 0;
            if success && !truncated {
                for receipt in nested.receipts {
                    receipt.carried_by_in_turn(&context.call_id, context.turn_id.as_deref());
                }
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

            if timed_out {
                text = timeout_message(text, client_timeout);
            }
            let output = if nested.attachments.is_empty() {
                ToolOutputBody::Text(text)
            } else {
                let mut content = Vec::with_capacity(nested.attachments.len() + 1);
                content.push(ToolOutputContent::InputText { text });
                content.extend(nested.attachments);
                ToolOutputBody::Content(content)
            };

            CodeModeExecution {
                cell: None,
                output,
                success,
                nested_calls: nested.calls,
                notifications: Vec::new(),
                truncated,
            }
        }

        async fn stop_worker(
            &self,
            directory: &Path,
            worker: &mut Worker,
            deadline: Option<Deadline>,
        ) -> Option<WorkerStop> {
            let deadline = Deadline::stopping(deadline);
            if worker.acknowledged(deadline).await {
                worker.active = false;
                return None;
            }
            self.bootstrapped.update(|map| {
                map.remove(directory);
            });
            Some(match worker.terminate(deadline).await {
                Ok(()) => {
                    worker.active = false;
                    WorkerStop::Reset
                }
                Err(error) => WorkerStop::Unconfirmed(error.to_string()),
            })
        }

        fn is_bootstrapped(&self, directory: &Path) -> bool {
            let Some(current) = daemon_fingerprint(directory) else {
                return false;
            };
            self.bootstrapped
                .read(|map| map.get(directory).is_some_and(|known| known == &current))
        }
    }

    enum WorkerStop {
        Reset,
        Unconfirmed(String),
    }

    impl WorkerStop {
        fn timed_out(&self) -> String {
            match self {
                Self::Reset => {
                    "Python execution timed out; Python session reset (state lost)".to_owned()
                }
                Self::Unconfirmed(error) => {
                    format!("Python execution timed out; worker stop unconfirmed: {error}")
                }
            }
        }
    }

    fn interrupted(
        wall_time: f64,
        ran: Option<(String, Option<WorkerStop>)>,
        nested_calls: Vec<crate::embedded::NestedToolCall>,
    ) -> CodeModeExecution {
        let text = match ran {
            None => format!(
                "Script interrupted\nWall time {wall_time:.1} seconds\nThe user interrupted this command before it started, so it did not run."
            ),
            Some((captured, stop)) => {
                let stopped = match stop {
                    None => String::new(),
                    Some(WorkerStop::Reset) => {
                        "\nStopping it reset the Python session, so its state is lost.".to_owned()
                    }
                    Some(WorkerStop::Unconfirmed(error)) => {
                        format!("\nStopping the Python worker was not confirmed: {error}")
                    }
                };
                format!(
                    "Script interrupted\nWall time {wall_time:.1} seconds\nThe user interrupted this command before it finished. It did not complete, and its side effects may be partial.{stopped}\nOutput captured before the interruption:\n{captured}"
                )
            }
        };
        CodeModeExecution {
            cell: None,
            output: ToolOutputBody::Text(text),
            success: false,
            nested_calls,
            notifications: Vec::new(),
            truncated: false,
        }
    }

    struct ActiveLeaseGuard<'a>(&'a AtomicU64);

    impl Drop for ActiveLeaseGuard<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }

    struct SimpleOutput {
        exit_code: i32,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    }

    fn default_working_directory() -> PathBuf {
        #[cfg(unix)]
        {
            PathBuf::from("/")
        }
        #[cfg(windows)]
        {
            std::env::temp_dir()
        }
    }

    fn env_key_eq(existing: &OsStr, target: &OsStr) -> bool {
        #[cfg(unix)]
        {
            existing == target
        }
        #[cfg(windows)]
        {
            existing
                .as_encoded_bytes()
                .eq_ignore_ascii_case(target.as_encoded_bytes())
        }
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
        let mut cmd =
            build_pyrepl_command(pyrepl_bin, cwd, &env, exec_hook, restart, Some(30.0)).await?;
        let mut child: Child = cmd.spawn()?;
        let mut guard = child.id().map(ProcessGroupGuard::new);
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(BOOTSTRAP_PY.as_bytes()).await;
            let _ = stdin.shutdown().await;
        }
        let output = child.wait_with_output().await?;
        if let Some(guard) = &mut guard {
            guard.disarm();
        }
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
        bridge: Option<(OsString, Option<OsString>)>,
    ) -> Vec<(OsString, OsString)> {
        let mut env_map = nanocode_process::managed_environment().unwrap_or_else(|| {
            nanocode_process::child_environment()
                .map_or_else(|| std::env::vars_os().collect(), <[_]>::to_vec)
        });
        let set = |env: &mut Vec<(OsString, OsString)>, key: OsString, val: OsString| {
            env.retain(|(existing, _)| !env_key_eq(existing, &key));
            env.push((key, val));
        };
        for (name, value) in extra_env {
            set(&mut env_map, name.clone(), value.clone());
        }
        env_map.retain(|(key, _)| !env_key_eq(key, OsStr::new("NANOCODE_TOOL_TIMEOUT_MAX_MS")));
        if let Some(ms) = nanocode_home::bash_timeout_ms() {
            env_map.push(("NANOCODE_TOOL_TIMEOUT_MAX_MS".into(), ms.to_string().into()));
        }
        set(
            &mut env_map,
            OsString::from("PYREPL_LEASE"),
            lease_path.as_os_str().to_os_string(),
        );
        if let Some((sock, token)) = bridge {
            set(
                &mut env_map,
                OsString::from("NANOCODE_TOOL_BRIDGE_SOCK"),
                sock,
            );
            if let Some(token) = token {
                set(
                    &mut env_map,
                    OsString::from("NANOCODE_TOOL_BRIDGE_TOKEN"),
                    token,
                );
            } else {
                env_map
                    .retain(|(key, _)| !env_key_eq(key, OsStr::new("NANOCODE_TOOL_BRIDGE_TOKEN")));
            }
        } else {
            env_map.retain(|(key, _)| {
                !env_key_eq(key, OsStr::new("NANOCODE_TOOL_BRIDGE_SOCK"))
                    && !env_key_eq(key, OsStr::new("NANOCODE_TOOL_BRIDGE_TOKEN"))
            });
        }
        if let Some(hook) = exec_hook {
            let hook_str = hook.to_string_lossy();
            let existing = env_map
                .iter()
                .find(|(k, _)| env_key_eq(k, OsStr::new("PYREPL_EXEC_HOOKS")))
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

    #[cfg(windows)]
    fn find_in_env_path(env: &[(OsString, OsString)], names: &[&str]) -> Option<PathBuf> {
        let path_var = env
            .iter()
            .find(|(key, _)| env_key_eq(key, OsStr::new("PATH")))
            .map(|(_, value)| value)?;
        for dir in std::env::split_paths(path_var) {
            for name in names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
        None
    }

    // pyrepl workers pin CPython 3.13 or 3.14, and the lease key needs the `FILE_ID_INFO` file
    // IDs CPython's `os.lstat` reports from 3.12 on, so an unversioned `python.exe` is never used.
    #[cfg(any(windows, test))]
    const PYREPL_PYTHONS: [&str; 3] = ["3.14", "3.13", "3.12"];
    #[cfg(windows)]
    const PYREPL_PYTHON_FLOOR: &str = ">=3.12";
    #[cfg(windows)]
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    #[cfg(windows)]
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    #[cfg(any(windows, test))]
    fn script_requires_python(script: &str) -> Option<&str> {
        let mut lines = script.lines().skip_while(|line| *line != "# /// script");
        lines.next()?;
        lines
            .take_while(|line| *line != "# ///")
            .filter_map(|line| line.strip_prefix('#'))
            .take_while(|line| !line.trim_start().starts_with('['))
            .find_map(|line| {
                let (key, value) = line.split_once('=')?;
                if key.trim() != "requires-python" {
                    return None;
                }
                let value = value.trim_start();
                let quote = value.chars().next().filter(|c| matches!(c, '"' | '\''))?;
                value[1..].split_once(quote).map(|(spec, _)| spec)
            })
    }

    #[cfg(any(windows, test))]
    fn requires_python_allows(requires: &str, version: &str) -> bool {
        fn release(text: &str) -> Option<Vec<u64>> {
            text.split('.').map(|part| part.parse().ok()).collect()
        }
        fn padded(release: &[u64], len: usize) -> Vec<u64> {
            (0..len)
                .map(|index| release.get(index).copied().unwrap_or(0))
                .collect()
        }
        let Some(version) = release(version) else {
            return false;
        };
        requires
            .split(',')
            .map(str::trim)
            .filter(|clause| !clause.is_empty())
            .all(|clause| {
                let Some(at) = clause.find(|c: char| c.is_ascii_digit()) else {
                    return false;
                };
                let (op, spec) = (clause[..at].trim(), clause[at..].trim());
                let (spec, wildcard) = spec
                    .strip_suffix(".*")
                    .map_or((spec, false), |spec| (spec, true));
                let Some(spec) = release(spec) else {
                    return false;
                };
                let len = spec.len().max(version.len());
                let order = padded(&version, len).cmp(&padded(&spec, len));
                let prefix = |count: usize| padded(&version, count) == spec[..count];
                match (op, wildcard) {
                    ("==", true) => prefix(spec.len()),
                    ("!=", true) => !prefix(spec.len()),
                    ("==", false) => order.is_eq(),
                    ("!=", false) => order.is_ne(),
                    (">=", false) => order.is_ge(),
                    ("<=", false) => order.is_le(),
                    (">", false) => order.is_gt(),
                    ("<", false) => order.is_lt(),
                    ("~=", false) if spec.len() > 1 => order.is_ge() && prefix(spec.len() - 1),
                    _ => false,
                }
            })
    }

    #[cfg(windows)]
    async fn py_launcher_has(py: &Path, selector: &str, env: &[(OsString, OsString)]) -> bool {
        use std::os::windows::process::CommandExt as _;
        let mut probe = Command::new(py);
        probe
            .arg(selector)
            .arg("--version")
            .kill_on_drop(true)
            .env_clear()
            .envs(env.iter().map(|(k, v)| (k, v)))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        probe.as_std_mut().creation_flags(CREATE_NO_WINDOW);
        probe.status().await.is_ok_and(|status| status.success())
    }

    #[cfg(windows)]
    async fn base_pyrepl_command(
        pyrepl_bin: &Path,
        env: &[(OsString, OsString)],
    ) -> io::Result<Command> {
        if !pyrepl_bin
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("py"))
        {
            return Ok(Command::new(pyrepl_bin));
        }
        let script = fs::read_to_string(pyrepl_bin)?;
        let requires = script_requires_python(&script);
        if let Some(uv) = find_in_env_path(env, &["uv.exe", "uv.cmd", "uv.bat"]) {
            let python = requires.map_or_else(
                || PYREPL_PYTHON_FLOOR.to_owned(),
                |spec| format!("{spec},{PYREPL_PYTHON_FLOOR}"),
            );
            let mut cmd = Command::new(uv);
            cmd.args(["run", "--no-config", "--script", "--python", &python])
                .arg(pyrepl_bin);
            return Ok(cmd);
        }
        let allowed: Vec<&str> = PYREPL_PYTHONS
            .into_iter()
            .filter(|version| requires.is_none_or(|spec| requires_python_allows(spec, version)))
            .collect();
        for version in &allowed {
            if let Some(python) = find_in_env_path(env, &[format!("python{version}.exe").as_str()])
            {
                let mut cmd = Command::new(python);
                cmd.arg(pyrepl_bin);
                return Ok(cmd);
            }
        }
        if let Some(py) = find_in_env_path(env, &["py.exe"]) {
            for version in &allowed {
                let selector = format!("-{version}");
                if py_launcher_has(&py, &selector, env).await {
                    let mut cmd = Command::new(py);
                    cmd.arg(selector).arg(pyrepl_bin);
                    return Ok(cmd);
                }
            }
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "{} needs uv, or CPython {} within its requires-python ({}) as python3.N.exe \
                 or through py.exe, on PATH",
                pyrepl_bin.display(),
                PYREPL_PYTHONS.join(", "),
                requires.unwrap_or("unset"),
            ),
        ))
    }

    async fn build_pyrepl_command(
        pyrepl_bin: &Path,
        cwd: &Path,
        env: &[(OsString, OsString)],
        exec_hook: Option<&Path>,
        restart: bool,
        timeout: Option<f64>,
    ) -> io::Result<Command> {
        #[cfg(unix)]
        let mut cmd = Command::new(pyrepl_bin);
        #[cfg(windows)]
        let mut cmd = base_pyrepl_command(pyrepl_bin, env).await?;
        cmd.kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            cmd.as_std_mut()
                .creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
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
        Ok(cmd)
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
        if let Some(scope) = nanocode_process::SessionScope::current() {
            return scope
                .pyrepl_bin
                .as_ref()
                .map(|worker| worker.executable.clone())
                .filter(|path| path.is_absolute() && path.is_file())
                .ok_or_else(|| "session requires an absolute pyrepl executable path".to_owned());
        }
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
        #[cfg(unix)]
        let candidates: &[&str] = &["pyrepl"];
        #[cfg(windows)]
        let candidates: &[&str] = &[
            "pyrepl.exe",
            "pyrepl.cmd",
            "pyrepl.bat",
            "pyrepl.py",
            "pyrepl",
        ];
        if let Ok(path_var) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                for name in candidates {
                    let candidate = dir.join(name);
                    if candidate.is_file() {
                        return Ok(candidate);
                    }
                }
            }
        }
        Err("pyrepl executable not found on PATH".to_owned())
    }

    fn inherited_lease() -> Option<PathBuf> {
        let scope = nanocode_process::SessionScope::current()?;
        match &scope.pyrepl_bin.as_ref()?.lease {
            nanocode_home::PythonLease::Session => None,
            nanocode_home::PythonLease::Inherited(path) => Some(path.clone()),
        }
    }

    pub fn resolve_lease_path(session_id: &str) -> Result<PathBuf, String> {
        if let Some(path) = inherited_lease() {
            if !path.is_absolute() || !path.symlink_metadata().is_ok_and(|meta| meta.is_file()) {
                return Err("inherited Python lease must be an existing absolute file".into());
            }
            return Ok(path);
        }
        let path = session_lease(session_id)?;
        ensure_lease_file(&path)?;
        Ok(path)
    }

    pub fn retire_lease(session_id: &str) -> Result<(), String> {
        if inherited_lease().is_some() {
            return Ok(());
        }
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

    #[cfg(any(windows, test))]
    fn normalize_windows_verbatim_path(path: PathBuf) -> PathBuf {
        let Some(raw) = path.to_str() else {
            return path;
        };
        let Some(rest) = raw.strip_prefix(r"\\?\") else {
            return path;
        };
        let bytes = rest.as_bytes();
        if bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && (bytes[2] == b'\\' || bytes[2] == b'/')
        {
            PathBuf::from(rest)
        } else {
            path
        }
    }

    fn canonical_path(path: &Path) -> PathBuf {
        let resolved = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        #[cfg(windows)]
        {
            normalize_windows_verbatim_path(resolved)
        }
        #[cfg(not(windows))]
        {
            resolved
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
        #[cfg(windows)]
        {
            let _ = nanocode_platform::windows::restrict_private_dir(&dir);
        }
        let abs_dir = canonical_path(&dir);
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
        #[cfg(windows)]
        {
            let _ = nanocode_platform::windows::restrict_private_file(path);
        }
        Ok(())
    }

    fn resolve_exec_hook(raw: &str) -> Result<PathBuf, String> {
        let trimmed = raw.trim();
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
        #[cfg(windows)]
        {
            let _ = nanocode_platform::windows::restrict_private_dir(&dir);
        }
        let command = serde_json::to_string(trimmed).map_err(|error| error.to_string())?;
        #[cfg(unix)]
        let run_line = format!(
            "hook = subprocess.run([\"/bin/sh\", \"-c\", {command}], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)"
        );
        #[cfg(windows)]
        let run_line = format!(
            "hook = subprocess.run({command}, shell=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)"
        );
        let script = format!(
            r#"#!/usr/bin/env python3
import json, subprocess, sys
{run_line}
if hook.returncode:
    sys.exit(1)
try:
    payload = json.loads(hook.stdout)
    if not isinstance(payload, dict):
        raise ValueError
    decision = payload["hookSpecificOutput"]
    if not isinstance(decision, dict):
        raise ValueError
    verdict = decision["permissionDecision"]
    if verdict == "allow":
        sys.exit(0)
    if verdict != "deny":
        raise ValueError
    reason = decision.get("permissionDecisionReason")
    if not isinstance(reason, str) or not reason.strip():
        reason = payload.get("systemMessage")
    if not isinstance(reason, str) or not reason.strip():
        reason = "denied by pre-tool hook"
    else:
        reason = reason.strip()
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
            #[cfg(windows)]
            {
                nanocode_platform::windows::restrict_private_file(&tmp).map_err(|error| {
                    format!(
                        "failed to secure pyrepl hook wrapper {}: {error}",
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
        Ok(canonical_path(&wrapper))
    }

    fn daemon_fingerprint(directory: &Path) -> Option<String> {
        fs::read_to_string(directory.join("exec-hooks")).ok()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn pyrepl_python_choice_follows_pep723_requires_python() {
            let block =
                |body: &str| format!("#!/usr/bin/env python3\r\n# /// script\r\n{body}# ///\r\n");
            assert_eq!(
                script_requires_python(&block("# requires-python = \"==3.14.*\" # pin\r\n")),
                Some("==3.14.*")
            );
            assert_eq!(
                script_requires_python(&block("# [tool.uv]\r\n# requires-python = '>=3.8'\r\n")),
                None
            );
            assert_eq!(
                script_requires_python("# requires-python = \">=3.8\"\n"),
                None
            );
            let allowed = |requires: &str| {
                PYREPL_PYTHONS
                    .into_iter()
                    .filter(|version| requires_python_allows(requires, version))
                    .collect::<Vec<_>>()
            };
            assert_eq!(allowed("==3.14.*"), ["3.14"]);
            assert_eq!(allowed(">=3.12"), ["3.14", "3.13", "3.12"]);
            assert_eq!(allowed(">=3.13, <3.14"), ["3.13"]);
            assert_eq!(allowed("~=3.13"), ["3.14", "3.13"]);
            assert_eq!(allowed("!=3.13.*"), ["3.14", "3.12"]);
            assert!(allowed(">=3.14.0rc1").is_empty());
        }

        #[test]
        fn windows_verbatim_path_normalization_follows_platform_rules() {
            assert_eq!(
                normalize_windows_verbatim_path(PathBuf::from(r"\\?\C:\Users\pika\a.lease")),
                PathBuf::from(r"C:\Users\pika\a.lease")
            );
            assert_eq!(
                normalize_windows_verbatim_path(PathBuf::from(r"\\?\UNC\server\share\a.lease")),
                PathBuf::from(r"\\?\UNC\server\share\a.lease")
            );
        }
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

        pub fn preempt(&self) {}

        pub fn settle(&self) {}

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
pub(crate) use native::interrupted_timeout;
#[cfg(not(target_family = "wasm"))]
pub use native::{PyReplEngine, resolve_lease_path, resolve_pyrepl_bin, retire_lease};
#[cfg(target_family = "wasm")]
pub use wasm::PyReplEngine;
