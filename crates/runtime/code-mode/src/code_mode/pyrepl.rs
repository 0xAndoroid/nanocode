#[cfg(not(target_family = "wasm"))]
mod bridge;

#[doc(hidden)]
pub const DISPATCH_UNCERTAIN: &str =
    "Tool outcome unknown. Check effects; do not automatically repeat.\n";

#[cfg(not(target_family = "wasm"))]
mod worker;
#[cfg(not(target_family = "wasm"))]
mod native {
    use super::bridge::{
        BOOTSTRAP_PY, BridgeCallContext, BridgeCatalog, BridgeListener, BridgeOutput,
        CallAttachments, MAX_UNFINISHED_IMAGES, Policy, attach, serve_bridge,
    };
    use super::worker::{Deadline, Worker};
    use crate::code_mode::{CellGuard, failed};
    use std::{
        collections::{BTreeMap, HashMap},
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
    use nanocode_sync::{Atom, watch};

    use crate::{
        CodeModeToolset, ToolOutputBody, ToolOutputContent,
        code_mode_spec::PythonInput,
        embedded::{CodeModeExecution, CodeModeObserver, OwnedToolContext},
    };

    const STATE_LOST: &str = "[The Python interpreter was replaced since the previous call; variables, imports and open handles from earlier calls are gone]\n";

    fn prepend(output: &mut ToolOutputBody, notice: &str) {
        match output {
            ToolOutputBody::Text(text) => text.insert_str(0, notice),
            ToolOutputBody::Content(items) => items.insert(
                0,
                ToolOutputContent::InputText {
                    text: notice.into(),
                },
            ),
        }
    }

    fn timeout_message(
        context: &nanocode_home::SessionContext,
        message: impl Into<String>,
        timeout: Option<Duration>,
    ) -> String {
        let mut message = message.into();
        if let Some(advice) = timeout.and_then(|limit| context.bash_timeout_error(limit))
            && !crate::sim::mutated(crate::sim::Mutation::PythonTimeoutNoAdvice)
        {
            if !message.ends_with('\n') {
                message.push('\n');
            }
            message.push_str(&advice);
        }
        message
    }

    pub(crate) fn interrupted_timeout(
        context: &nanocode_home::SessionContext,
        reset: Option<String>,
        timeout: Option<Duration>,
    ) -> String {
        let message = reset.unwrap_or_else(|| {
            "Python execution timed out; the session keeps its state".to_owned()
        });
        timeout_message(context, message, timeout)
    }

    pub struct PyReplEngine {
        working_directory: Atom<Option<PathBuf>>,
        process_environment: Atom<Arc<Vec<(OsString, OsString)>>>,
        context: Arc<nanocode_home::SessionContext>,
        bootstrapped: Atom<HashMap<PathBuf, String>>,
        cancel: watch::Sender<u64>,
        preempted: AtomicBool,
        active_count: AtomicU64,
        nested_limit: Atom<Option<usize>>,
        guard: Atom<Option<CellGuard>>,
    }

    impl PyReplEngine {
        #[must_use]
        pub fn new(context: Arc<nanocode_home::SessionContext>) -> Self {
            let (cancel, _) = watch::channel(0);
            Self {
                working_directory: Atom::new(None),
                process_environment: Atom::new(Arc::new(Vec::new())),
                context,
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
            let session_context = Arc::clone(&self.context);
            let cap = session_context.bash_timeout_ms().map(Duration::from_millis);
            let settings = context.tool_settings;
            let owner = session_context.foreground(&context.session_id);
            let admission = match &owner {
                Some(owner) => {
                    let Ok(work) = owner.admit(
                        &context.call_id,
                        context.turn_id.as_deref(),
                        nanocode_home::foreground::ForegroundKind::Cell,
                    ) else {
                        return failed("foreground is sealed".into());
                    };
                    Some(work)
                }
                None => None,
            };
            let mut policy = Policy::new(
                settings.nested_call_limit.or(*self.nested_limit.get()),
                settings.cell_guard.or(*self.guard.get()),
            );
            let run = self.run(
                raw_input,
                tools,
                (context, session_context),
                observer,
                (started, cap),
                &mut policy,
            );
            let mut execution = match cap {
                Some(limit) => nanocode_platform::timeout_at(started + limit, run)
                    .await
                    .unwrap_or_else(|_| {
                        failed(timeout_message(
                            &self.context,
                            "Python execution timed out",
                            Some(limit),
                        ))
                    }),
                None => run.await,
            };
            if policy.state_lost {
                prepend(&mut execution.output, STATE_LOST);
            }
            if policy.unresolved != 0 {
                execution.success = false;
                prepend(&mut execution.output, super::DISPATCH_UNCERTAIN);
            }
            crate::image::omit_image_data(&mut execution.output);
            if let Some(work) = admission {
                if !policy.dispatched {
                    work.consumed();
                } else if let Some(code) = policy.exit_code
                    && policy.unresolved == 0
                {
                    if policy.late || owner.is_some_and(|owner| !owner.open()) {
                        let text = match &execution.output {
                            ToolOutputBody::Text(text) => text.clone(),
                            ToolOutputBody::Content(items) => items
                                .iter()
                                .filter_map(|item| match item {
                                    ToolOutputContent::InputText { text } => Some(text.as_str()),
                                    _ => None,
                                })
                                .collect::<Vec<_>>()
                                .join("\n"),
                        };
                        work.receipt(Some(code), code == 0, text);
                    } else {
                        work.consumed();
                    }
                }
            }
            execution
        }

        async fn run(
            &self,
            raw_input: &str,
            tools: Arc<dyn CodeModeToolset>,
            (context, session_context): (OwnedToolContext, Arc<nanocode_home::SessionContext>),
            observer: &mut dyn CodeModeObserver,
            (started, cap): (Instant, Option<Duration>),
            policy: &mut Policy,
        ) -> CodeModeExecution {
            let input = match PythonInput::parse_str(raw_input) {
                Ok(input) => input,
                Err(error) => return failed(error),
            };

            if session_context.commands.is_none() {
                return failed("command refused: session has no command policy".to_owned());
            }
            let (pyrepl_bin, host) = match resolve_python(&session_context) {
                Ok(python) => python,
                Err(error) => return failed(error),
            };

            let lease_path = match resolve_lease_path(&session_context, &context.session_id) {
                Ok(path) => path,
                Err(error) => return failed(error),
            };

            let cwd = (*self.working_directory.get())
                .clone()
                .or_else(|| std::env::current_dir().ok())
                .unwrap_or_else(default_working_directory);

            let extra_env = Arc::clone(&self.process_environment.get());

            self.active_count.fetch_add(1, Ordering::AcqRel);
            let _active_guard = ActiveLeaseGuard(&self.active_count);
            let mut cancel_rx = self.cancel.subscribe();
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
                &session_context,
                host,
                &lease_path,
                &extra_env,
                Some(listener.env_vars()),
            );
            let mut cmd = match build_pyrepl_command(
                &pyrepl_bin,
                &cwd,
                &env,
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

            let mut client = child.id().map(|pid| host.process_group(pid));

            let mut stdout = BufReader::new(child.stdout.take().expect("piped pyrepl stdout"));
            let mut header = String::new();
            match stdout.read_line(&mut header).await {
                Ok(0) => {
                    let output = match child.wait_with_output().await {
                        Ok(output) => output,
                        Err(error) => return failed(format!("pyrepl startup: {error}")),
                    };
                    let (stdout, stderr) =
                        host.redact(&session_context, &extra_env, &[], &output.stderr);
                    if let Some(guard) = &mut client {
                        guard.disarm();
                    }
                    let error = format_output(&stdout, &stderr);
                    return failed(format!("pyrepl did not report its directory: {error}"));
                }
                Err(error) => return failed(format!("pyrepl startup: {error}")),
                Ok(_) => {}
            }
            let directory = match serde_json::from_str::<PathBuf>(&header) {
                Ok(path) if path.is_absolute() => path,
                _ => return failed("pyrepl reported an invalid directory".into()),
            };
            let previous = daemon_fingerprint(&directory);
            let mut live = None;
            if !input.restart && self.is_bootstrapped(&directory) {
                live = Worker::connect(directory.clone()).await.ok();
            }
            if live.is_none() {
                let bootstrap = bootstrap_pyrepl(
                    &session_context,
                    host,
                    &pyrepl_bin,
                    &lease_path,
                    &cwd,
                    &extra_env,
                    input.restart,
                );
                match bootstrap.await {
                    Ok(output) if output.exit_code == 0 => {
                        if let Some(fp) = daemon_fingerprint(&directory) {
                            policy.state_lost =
                                !input.restart && previous.is_some_and(|known| known != fp);
                            self.bootstrapped.update(|map| {
                                map.insert(directory.clone(), fp.clone());
                            });
                        }
                    }
                    Ok(output) => {
                        let (stdout, stderr) = host.redact(
                            &session_context,
                            &extra_env,
                            &output.stdout,
                            &output.stderr,
                        );
                        let text = format_output(&stdout, &stderr);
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

            let mut worker = match live {
                Some(worker) => worker,
                None => match Worker::connect(directory.clone()).await {
                    Ok(worker) => worker,
                    Err(error) => {
                        return failed(format!("cannot connect to pyrepl worker: {error}"));
                    }
                },
            };
            let deadline = cap.map(|limit| Deadline::at_dispatch(started, limit));
            if deadline.is_some_and(|limit| nanocode_platform::now() >= limit.interrupt) {
                return failed(timeout_message(
                    &session_context,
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
            policy.dispatched = true;
            let code_bytes = input.code.into_bytes();
            let write_stdin = nanocode_platform::spawn_task(async move {
                let Some(mut pipe) = stdin.take() else {
                    return false;
                };
                let written = pipe.write_all(&code_bytes).await;
                pipe.shutdown().await.is_ok() && written.is_ok()
            });
            let capture = host.capture(
                &session_context,
                &extra_env,
                session_context
                    .settings
                    .tool_output_max_chars
                    .unwrap_or(16_000),
                stdout,
                stderr,
            );
            let read_output = nanocode_platform::spawn_task(capture);

            let started_at = nanocode_platform::now();
            let context = Arc::new(context);
            let mut nested = BridgeOutput::default();

            let serve = serve_bridge(
                || listener.accept(),
                child.wait(),
                BridgeCallContext {
                    token: listener.auth_token(),
                    catalog: &catalog,
                    tools: &tools,
                    context: &context,
                    session_context: &session_context,
                    host,
                    parent_started: started_at,
                },
                policy,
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
            let redact = |path: String| {
                let (path, _) = host.redact(&session_context, &extra_env, path.as_bytes(), &[]);
                String::from_utf8_lossy(&path).into_owned()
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
                        let execution = interrupted(
                            nanocode_platform::elapsed(started).as_secs_f64(),
                            Some((captured, stop)),
                            nested.calls,
                        );
                        return unfinished(execution, nested.attachments, redact);
                    }
                    let message = if result.is_err() {
                        interrupted_timeout(
                            &session_context,
                            stop.as_ref().map(WorkerStop::timed_out),
                            cap.filter(|_| interrupt == cap_interrupt),
                        )
                    } else {
                        policy
                            .stopped
                            .as_deref()
                            .unwrap_or("Python execution cancelled")
                            .to_owned()
                    };
                    let _ = child.wait().await;
                    let execution = CodeModeExecution::failed(
                        nanocode_platform::elapsed(started).as_secs_f64(),
                        &message,
                        nested.calls,
                    );
                    return unfinished(execution, nested.attachments, redact);
                }
            };
            let timed_out = exit_status
                .as_ref()
                .is_ok_and(|status| status.code() == Some(124));
            if timed_out
                && let Some(stop) = self.stop_worker(&directory, &mut worker, deadline).await
            {
                let execution = CodeModeExecution::failed(
                    nanocode_platform::elapsed(started).as_secs_f64(),
                    &timeout_message(&session_context, stop.timed_out(), client_timeout),
                    nested.calls,
                );
                return unfinished(execution, nested.attachments, redact);
            }
            worker.active = false;
            let written = matches!(write_stdin.await, Ok(true));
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
                Ok(status) => {
                    if written {
                        policy.exit_code = status.code();
                    }
                    status.code().unwrap_or(1)
                }
                Err(error) => {
                    let execution = CodeModeExecution {
                        cell: None,
                        output: ToolOutputBody::Text(format!("pyrepl wait failed: {error}")),
                        success: false,
                        nested_calls: nested.calls,
                        notifications: Vec::new(),
                        truncated: false,
                    };
                    return unfinished(execution, nested.attachments, redact);
                }
            };

            let success = exit_code == 0;
            if success && !truncated && policy.unresolved == 0 {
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
                text = timeout_message(&session_context, text, client_timeout);
            }
            let output = attach(text, nested.attachments, usize::MAX, redact);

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

    fn unfinished(
        mut execution: CodeModeExecution,
        attachments: BTreeMap<u64, CallAttachments>,
        redact: impl Fn(String) -> String,
    ) -> CodeModeExecution {
        if let ToolOutputBody::Text(text) = &mut execution.output {
            let text = std::mem::take(text);
            execution.output = attach(text, attachments, MAX_UNFINISHED_IMAGES, redact);
        }
        execution
    }

    fn interrupted(
        wall_time: f64,
        ran: Option<(String, Option<WorkerStop>)>,
        nested_calls: Vec<crate::embedded::NestedToolCall>,
    ) -> CodeModeExecution {
        let text = match ran {
            None => return CodeModeExecution::interrupted_before_start(wall_time),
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
        session_context: &nanocode_home::SessionContext,
        host: &dyn nanocode_home::PythonHost,
        pyrepl_bin: &Path,
        lease_path: &Path,
        cwd: &Path,
        extra_env: &[(OsString, OsString)],
        restart: bool,
    ) -> io::Result<SimpleOutput> {
        let env = build_pyrepl_env(session_context, host, lease_path, extra_env, None);
        let mut cmd = build_pyrepl_command(pyrepl_bin, cwd, &env, restart, Some(30.0)).await?;
        let mut child: Child = cmd.spawn()?;
        let mut guard = child.id().map(|pid| host.process_group(pid));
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
        session_context: &nanocode_home::SessionContext,
        host: &dyn nanocode_home::PythonHost,
        lease_path: &Path,
        extra_env: &[(OsString, OsString)],
        bridge: Option<(OsString, Option<OsString>)>,
    ) -> Vec<(OsString, OsString)> {
        let mut env_map = host.environment(session_context);
        let set = |env: &mut Vec<(OsString, OsString)>, key: OsString, val: OsString| {
            env.retain(|(existing, _)| !env_key_eq(existing, &key));
            env.push((key, val));
        };
        for (name, value) in extra_env {
            set(&mut env_map, name.clone(), value.clone());
        }
        env_map.retain(|(key, _)| !env_key_eq(key, OsStr::new("NANOCODE_TOOL_TIMEOUT_MAX_MS")));
        if let Some(ms) = session_context.bash_timeout_ms() {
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
        cmd.current_dir(cwd)
            .env_clear()
            .envs(env.iter().map(|(k, v)| (k, v)))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        Ok(cmd)
    }

    fn format_output(stdout: &[u8], stderr: &[u8]) -> String {
        let out = String::from_utf8_lossy(stdout).into_owned();
        let err = String::from_utf8_lossy(stderr).into_owned();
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

    pub fn discover_pyrepl_bin(environment: &[(OsString, OsString)]) -> Result<PathBuf, String> {
        let var = |name: &str| {
            environment
                .iter()
                .rev()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value.clone())
        };
        if let Some(explicit) = var("NANOCODE_PYREPL_BIN").and_then(|v| v.into_string().ok()) {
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
        if let Some(path_var) = var("PATH") {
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

    pub fn resolve_pyrepl_bin(
        session_context: &nanocode_home::SessionContext,
    ) -> Result<PathBuf, String> {
        resolve_python(session_context).map(|(executable, _)| executable)
    }

    fn resolve_python(
        session_context: &nanocode_home::SessionContext,
    ) -> Result<(PathBuf, &dyn nanocode_home::PythonHost), String> {
        let python = session_context.pyrepl.as_ref().map_err(Clone::clone)?;
        let worker = &python.worker;
        (worker.executable.is_absolute() && worker.executable.is_file())
            .then(|| (worker.executable.clone(), python.host.as_ref()))
            .ok_or_else(|| "session requires an absolute pyrepl executable path".to_owned())
    }

    fn inherited_lease(session_context: &nanocode_home::SessionContext) -> Option<PathBuf> {
        match &session_context.pyrepl.as_ref().ok()?.worker.lease {
            nanocode_home::PythonLease::Session => None,
            nanocode_home::PythonLease::Inherited(path) => Some(path.clone()),
        }
    }

    pub fn resolve_lease_path(
        session_context: &nanocode_home::SessionContext,
        session_id: &str,
    ) -> Result<PathBuf, String> {
        if let Some(path) = inherited_lease(session_context) {
            if !path.is_absolute() || !path.symlink_metadata().is_ok_and(|meta| meta.is_file()) {
                return Err("inherited Python lease must be an existing absolute file".into());
            }
            return Ok(path);
        }
        let path = session_lease(session_context, session_id)?;
        ensure_lease_file(&path)?;
        Ok(path)
    }

    pub fn retire_lease(
        session_context: &nanocode_home::SessionContext,
        session_id: &str,
    ) -> Result<(), String> {
        if inherited_lease(session_context).is_some() {
            return Ok(());
        }
        let path = session_lease(session_context, session_id)?;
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

    fn session_lease(
        session_context: &nanocode_home::SessionContext,
        session_id: &str,
    ) -> Result<PathBuf, String> {
        let dir = session_context.nanocode_home.join("pyrepl");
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

    pub struct PyReplEngine;

    impl PyReplEngine {
        #[must_use]
        pub fn new(_context: Arc<nanocode_process_contracts::SessionContext>) -> Self {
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
pub use native::{
    PyReplEngine, discover_pyrepl_bin, resolve_lease_path, resolve_pyrepl_bin, retire_lease,
};
#[cfg(target_family = "wasm")]
pub use wasm::PyReplEngine;
