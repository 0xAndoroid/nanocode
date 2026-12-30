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
        CallAttachments, MAX_UNFINISHED_IMAGES, Phase, Policy, attach, serve_bridge,
    };
    use super::worker::{Deadline, Worker};
    use crate::code_mode::failed;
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
        unconfirmed_stop: AtomicBool,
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
                unconfirmed_stop: AtomicBool::new(false),
            }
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

        pub fn retired(&self) -> bool {
            self.quiet() && !self.unconfirmed_stop.load(Ordering::Acquire)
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
            let input = match PythonInput::parse_str(raw_input) {
                Ok(input) => input,
                Err(error) => return failed(error),
            };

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
            let mut policy = Policy::new(settings.nested_call_limit, settings.cell_guard);
            let run = self.run(
                input,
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
                        if policy.dispatched {
                            self.unconfirmed_stop.store(true, Ordering::Release);
                        }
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
            input: PythonInput,
            tools: Arc<dyn CodeModeToolset>,
            (context, session_context): (OwnedToolContext, Arc<nanocode_home::SessionContext>),
            observer: &mut dyn CodeModeObserver,
            (started, cap): (Instant, Option<Duration>),
            policy: &mut Policy,
        ) -> CodeModeExecution {
            if session_context.commands.is_none() {
                return failed("command refused: session has no command policy".to_owned());
            }
            let (worker, host) = match resolve_python(&session_context) {
                Ok(python) => python,
                Err(error) => return failed(error),
            };

            let lease_path = match resolve_lease_path(&session_context, &context.session_id) {
                Ok(path) => path,
                Err(error) => return failed(error),
            };

            let cwd = match session_directory((*self.working_directory.get()).as_deref()) {
                Ok(directory) => directory,
                Err(error) => return failed(error),
            };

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
                        provider_media: false,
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
            let mut cmd =
                build_pyrepl_command(worker, &env, false, input.timeout.or(cap.map(|_| 0.0)));
            cmd.arg("--report-directory").arg("--cwd").arg(&cwd);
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
                    return failed(format_spawn_error(
                        &worker.executable,
                        &client_directory(),
                        &error,
                    ));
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
                    worker,
                    &lease_path,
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
                            provider_media: false,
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
                            provider_media: false,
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
                        provider_media: false,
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
            let mut phase = Phase::Running;

            let exit = async {
                let status = child.wait().await;
                if let Some(guard) = &mut client {
                    guard.disarm();
                }
                worker.active = !matches!(&status, Ok(status) if status.code() != Some(124));
                status
            };
            let serve = serve_bridge(
                || listener.accept(),
                exit,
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
                &mut phase,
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
            let exit_status = match phase {
                Phase::Draining(status) => status,
                Phase::Running => {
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
            let cut = match &result {
                Ok(Some(())) => None,
                Ok(None) if cancelled => Some("was cancelled".to_owned()),
                Ok(None) => Some(format!(
                    "was stopped ({})",
                    policy
                        .stopped
                        .as_deref()
                        .unwrap_or("Python execution cancelled")
                )),
                Err(_) => Some("timed out".to_owned()),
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
                    if written && cut.is_none() {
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
                        provider_media: false,
                    };
                    return unfinished(execution, nested.attachments, redact);
                }
            };

            let success = exit_code == 0 && cut.is_none();
            if success && !truncated && policy.unresolved == 0 {
                for receipt in nested.receipts {
                    receipt.carried_by_in_turn(&context.call_id, context.turn_id.as_deref());
                }
            }
            if text.is_empty() {
                if exit_code == 0 {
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
            if let Some(cut) = cut {
                if cancelled && self.preempted.load(Ordering::Acquire) {
                    let execution = interrupted(
                        nanocode_platform::elapsed(started).as_secs_f64(),
                        Some((text, None)),
                        nested.calls,
                    );
                    return unfinished(execution, nested.attachments, redact);
                }
                if !text.ends_with('\n') {
                    text.push('\n');
                }
                text.push_str(&format!("This Python call {cut} after its code had ended."));
                if nested.running > 0 {
                    text.push_str(&format!(
                        " Tool calls still running: {}. Their outcome is unknown. Check effects; do not automatically repeat.",
                        nested.running
                    ));
                }
                if result.is_err() {
                    text = timeout_message(
                        &session_context,
                        text,
                        cap.filter(|_| interrupt == cap_interrupt),
                    );
                }
                let execution = CodeModeExecution {
                    cell: None,
                    output: ToolOutputBody::Text(text),
                    success,
                    nested_calls: nested.calls,
                    notifications: Vec::new(),
                    truncated,
                    provider_media: false,
                };
                return unfinished(execution, nested.attachments, redact);
            }
            let provider_media = nested.attachments.values().any(CallAttachments::mcp);
            let output = attach(text, nested.attachments, usize::MAX, redact);

            CodeModeExecution {
                cell: None,
                output,
                success,
                nested_calls: nested.calls,
                notifications: Vec::new(),
                truncated,
                provider_media,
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
                Err(error) => {
                    self.unconfirmed_stop.store(true, Ordering::Release);
                    WorkerStop::Unconfirmed(error.to_string())
                }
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
        execution.provider_media = attachments.values().any(CallAttachments::mcp);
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
            provider_media: false,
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

    fn session_directory(configured: Option<&Path>) -> Result<PathBuf, String> {
        if let Some(directory) = configured.filter(|directory| directory.is_absolute()) {
            return Ok(directory.to_owned());
        }
        let host = std::env::current_dir().map_err(|error| {
            format!("Python did not run: the session's working directory is unknown: {error}")
        })?;
        Ok(match configured {
            Some(relative) => host.join(relative),
            None => host,
        })
    }

    fn client_directory() -> PathBuf {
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
        worker: &nanocode_home::PythonWorker,
        lease_path: &Path,
        extra_env: &[(OsString, OsString)],
        restart: bool,
    ) -> Result<SimpleOutput, String> {
        let env = build_pyrepl_env(session_context, host, lease_path, extra_env, None);
        let mut cmd = build_pyrepl_command(worker, &env, restart, Some(30.0));
        let mut child: Child = cmd
            .spawn()
            .map_err(|error| format_spawn_error(&worker.executable, &client_directory(), &error))?;
        let mut guard = child.id().map(|pid| host.process_group(pid));
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(BOOTSTRAP_PY.as_bytes()).await;
            let _ = stdin.shutdown().await;
        }
        let output = child
            .wait_with_output()
            .await
            .map_err(|error| error.to_string())?;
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
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    #[cfg(windows)]
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    fn build_pyrepl_command(
        worker: &nanocode_home::PythonWorker,
        env: &[(OsString, OsString)],
        restart: bool,
        timeout: Option<f64>,
    ) -> Command {
        let mut cmd = Command::new(&worker.executable);
        cmd.args(&worker.arguments).kill_on_drop(true);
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
        cmd.current_dir(client_directory())
            .env_clear()
            .envs(env.iter().map(|(k, v)| (k, v)))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd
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

    enum PathState {
        Ok,
        Missing,
        DanglingSymlink(Option<PathBuf>),
        NotExpectedKind,
        Inaccessible(io::Error),
    }

    impl PathState {
        const fn is_missing(&self) -> bool {
            matches!(self, Self::Missing | Self::DanglingSymlink(_))
        }

        fn label(&self, expected_kind: &str) -> String {
            match self {
                Self::Ok => "ok".to_owned(),
                Self::Missing => "missing".to_owned(),
                Self::DanglingSymlink(Some(target)) => {
                    format!("missing: dangling symlink -> '{}'", format_path(target))
                }
                Self::DanglingSymlink(None) => "missing: dangling symlink".to_owned(),
                Self::NotExpectedKind => format!("not a {expected_kind}"),
                Self::Inaccessible(error) => format!("error: {error}"),
            }
        }
    }

    fn format_path(path: &Path) -> String {
        match path.to_str() {
            Some(text) if !text.chars().any(char::is_control) => text.to_owned(),
            _ => format!("{:?}", path.as_os_str()),
        }
    }

    fn classify_path(path: &Path, expect_dir: bool) -> PathState {
        match fs::metadata(path) {
            Ok(meta) => {
                let matches = if expect_dir {
                    meta.is_dir()
                } else {
                    meta.is_file()
                };
                if matches {
                    PathState::Ok
                } else {
                    PathState::NotExpectedKind
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                if fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
                    PathState::DanglingSymlink(fs::read_link(path).ok())
                } else {
                    PathState::Missing
                }
            }
            Err(error) => PathState::Inaccessible(error),
        }
    }

    #[cfg(unix)]
    fn parse_shebang_interpreter(bytes: &[u8]) -> Option<PathBuf> {
        use std::os::unix::ffi::OsStrExt as _;

        let rest = bytes.strip_prefix(b"#!")?;
        let line_end = rest
            .iter()
            .position(|byte| matches!(byte, b'\n' | b'\0'))
            .unwrap_or(rest.len());
        let line = &rest[..line_end];
        let start = line.iter().position(|byte| !matches!(byte, b' ' | b'\t'))?;
        let tail = &line[start..];
        let end = tail
            .iter()
            .position(|byte| matches!(byte, b' ' | b'\t'))
            .unwrap_or(tail.len());
        Some(PathBuf::from(OsStr::from_bytes(&tail[..end])))
    }

    #[cfg(unix)]
    fn read_shebang_interpreter(worker: &Path) -> Option<PathBuf> {
        use std::io::{BufRead as _, Read as _};

        let file = fs::File::open(worker).ok()?;
        let mut reader = std::io::BufReader::new(file.take(4096));
        let mut line = Vec::new();
        reader.read_until(b'\n', &mut line).ok()?;
        parse_shebang_interpreter(&line)
    }

    #[cfg(not(unix))]
    const fn read_shebang_interpreter(_worker: &Path) -> Option<PathBuf> {
        None
    }

    fn format_spawn_error(worker: &Path, cwd: &Path, error: &io::Error) -> String {
        let worker_state = classify_path(worker, false);
        let cwd_state = classify_path(cwd, true);

        let (interpreter_path, interpreter_state) = if matches!(worker_state, PathState::Ok) {
            match read_shebang_interpreter(worker) {
                Some(interp) => {
                    let state = if interp.is_relative() && matches!(cwd_state, PathState::Ok) {
                        classify_path(&cwd.join(&interp), false)
                    } else {
                        classify_path(&interp, false)
                    };
                    (Some(interp), Some(state))
                }
                None => (None, None),
            }
        } else {
            (None, None)
        };

        let mut causes = Vec::new();
        if worker_state.is_missing() {
            causes.push(format!("missing worker path '{}'", format_path(worker)));
        } else if matches!(worker_state, PathState::NotExpectedKind) {
            causes.push(format!(
                "worker path '{}' is not a file",
                format_path(worker)
            ));
        }
        if let (Some(interp), Some(state)) = (&interpreter_path, &interpreter_state) {
            if state.is_missing() {
                causes.push(format!("missing interpreter '{}'", format_path(interp)));
            } else if matches!(state, PathState::NotExpectedKind) {
                causes.push(format!(
                    "interpreter '{}' is not a file",
                    format_path(interp)
                ));
            }
        }
        if cwd_state.is_missing() {
            causes.push(format!("missing cwd '{}'", format_path(cwd)));
        } else if matches!(cwd_state, PathState::NotExpectedKind) {
            causes.push(format!("cwd '{}' is not a directory", format_path(cwd)));
        }
        let missing_loader = causes.is_empty()
            && error.kind() == io::ErrorKind::NotFound
            && matches!(worker_state, PathState::Ok)
            && matches!(cwd_state, PathState::Ok)
            && interpreter_state
                .as_ref()
                .is_none_or(|state| matches!(state, PathState::Ok));
        if missing_loader {
            causes.push("missing interpreter".to_owned());
        }

        let interp_detail = match (&interpreter_path, &interpreter_state) {
            (Some(interp), Some(state)) => {
                format!("'{}' [{}]", format_path(interp), state.label("file"))
            }
            _ if missing_loader => "loader/not-found [missing]".to_owned(),
            _ if !matches!(worker_state, PathState::Ok) => "unknown".to_owned(),
            _ => "direct".to_owned(),
        };

        let details = format!(
            "worker='{}' [{}], interpreter={interp_detail}, cwd='{}' [{}]",
            format_path(worker),
            worker_state.label("file"),
            format_path(cwd),
            cwd_state.label("directory"),
        );

        if causes.is_empty() {
            format!("failed to spawn pyrepl ({details}): {error}")
        } else {
            format!(
                "failed to spawn pyrepl: {} ({details}): {error}",
                causes.join(" and ")
            )
        }
    }

    fn check_worker_path(path: &Path) -> Result<(), String> {
        match classify_path(path, false) {
            PathState::Ok => Ok(()),
            PathState::Missing => Err(format!(
                "pyrepl worker path '{}' does not exist",
                format_path(path)
            )),
            PathState::DanglingSymlink(Some(target)) => Err(format!(
                "pyrepl worker path '{}' is a dangling symlink to '{}'",
                format_path(path),
                format_path(&target)
            )),
            PathState::DanglingSymlink(None) => Err(format!(
                "pyrepl worker path '{}' is a dangling symlink",
                format_path(path)
            )),
            PathState::NotExpectedKind => Err(format!(
                "pyrepl worker path '{}' is not a file",
                format_path(path)
            )),
            PathState::Inaccessible(error) => Err(format!(
                "pyrepl worker path '{}' is inaccessible: {error}",
                format_path(path)
            )),
        }
    }

    fn absolutize_path(path: PathBuf) -> PathBuf {
        if path.is_absolute() {
            return path;
        }
        match std::env::current_dir() {
            Ok(cwd) => cwd.join(path),
            Err(_) => path,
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
                let path = absolutize_path(PathBuf::from(trimmed));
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
        let candidates: &[&str] = &["pyrepl.exe", "pyrepl.cmd", "pyrepl.bat", "pyrepl"];
        if let Some(path_var) = var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                for name in candidates {
                    let candidate = absolutize_path(dir.join(name));
                    if candidate.is_file() {
                        return Ok(candidate);
                    }
                }
            }
        }
        Err("pyrepl executable not found on PATH".to_owned())
    }

    fn resolve_python(
        session_context: &nanocode_home::SessionContext,
    ) -> Result<(&nanocode_home::PythonWorker, &dyn nanocode_home::PythonHost), String> {
        let python = session_context.pyrepl.as_ref().map_err(Clone::clone)?;
        let worker = &python.worker;
        if !worker.executable.is_absolute() {
            return Err("session requires an absolute pyrepl executable path".to_owned());
        }
        check_worker_path(&worker.executable)?;
        Ok((worker, python.host.as_ref()))
    }

    fn inherited_lease(session_context: &nanocode_home::SessionContext) -> Option<PathBuf> {
        match &session_context.pyrepl.as_ref().ok()?.worker.lease {
            nanocode_home::PythonLease::Session => None,
            nanocode_home::PythonLease::Inherited(path) => Some(path.clone()),
        }
    }

    fn resolve_lease_path(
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
        #[cfg(windows)]
        nanocode_platform::windows::restrict_private_file(&path).map_err(|error| {
            format!(
                "failed to restrict pyrepl lease file {} to the current user: {error}",
                path.display()
            )
        })?;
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
            nanocode_platform::windows::restrict_private_dir(&dir).map_err(|error| {
                format!(
                    "failed to restrict pyrepl lease dir {} to the current user: {error}",
                    dir.display()
                )
            })?;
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
        Ok(())
    }

    fn daemon_fingerprint(directory: &Path) -> Option<String> {
        fs::read_to_string(directory.join("exec-hooks")).ok()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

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

        struct TestDir(PathBuf);

        impl TestDir {
            fn new(tag: &str) -> Self {
                let dir = std::env::temp_dir().join(format!(
                    "nanocode-pyrepl-unit-{tag}-{}",
                    nanocode_platform::uuid_v4()
                ));
                fs::create_dir_all(&dir).expect("create test dir");
                Self(dir)
            }
        }

        impl Drop for TestDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        #[cfg(unix)]
        #[test]
        fn shebang_interpreter_parses_standard_arguments_and_crlf() {
            assert_eq!(
                parse_shebang_interpreter(b"#!/bin/sh\nexit 0\n"),
                Some(PathBuf::from("/bin/sh"))
            );
            assert_eq!(
                parse_shebang_interpreter(b"#!  \t/usr/bin/env -S uv run\n"),
                Some(PathBuf::from("/usr/bin/env"))
            );
            assert_eq!(
                parse_shebang_interpreter(b"#!/bin/sh\r\nexit 0\r\n"),
                Some(PathBuf::from("/bin/sh\r"))
            );
            assert_eq!(parse_shebang_interpreter(b"\x7fELF"), None);
            assert_eq!(parse_shebang_interpreter(b"#!\n"), None);
        }

        #[test]
        fn spawn_error_diagnostics_distinguish_cwd_interpreter_and_worker() {
            let root = TestDir::new("diag");
            let cwd = root.0.join("cwd");
            fs::create_dir_all(&cwd).expect("cwd");
            let missing_cwd = root.0.join("missing-cwd");
            let not_a_dir = root.0.join("file-cwd");
            fs::write(&not_a_dir, b"x").expect("not_a_dir");

            let worker = root.0.join("worker.sh");
            #[cfg(unix)]
            fs::write(&worker, b"#!/bin/sh\nexit 0\n").expect("worker");
            #[cfg(not(unix))]
            fs::write(&worker, b"print(1)\n").expect("worker");
            let missing_worker = root.0.join("missing-worker.sh");
            let dir_worker = root.0.join("dir-worker");
            fs::create_dir_all(&dir_worker).expect("dir_worker");
            let enoent = io::Error::from(io::ErrorKind::NotFound);

            let cwd_msg = format_spawn_error(&worker, &missing_cwd, &enoent);
            assert!(
                cwd_msg.contains("missing cwd")
                    && cwd_msg.contains(&format_path(&missing_cwd))
                    && !cwd_msg.contains("missing worker path")
                    && !cwd_msg.contains("missing interpreter"),
                "{cwd_msg}"
            );

            let worker_msg = format_spawn_error(&missing_worker, &cwd, &enoent);
            assert!(
                worker_msg.contains("missing worker path")
                    && worker_msg.contains(&format_path(&missing_worker))
                    && !worker_msg.contains("missing cwd"),
                "{worker_msg}"
            );

            let dir_worker_msg = format_spawn_error(&dir_worker, &cwd, &enoent);
            assert!(
                dir_worker_msg.contains("is not a file")
                    && dir_worker_msg.contains(&format_path(&dir_worker)),
                "{dir_worker_msg}"
            );

            let not_dir_msg = format_spawn_error(&worker, &not_a_dir, &enoent);
            assert!(
                not_dir_msg.contains("is not a directory")
                    && not_dir_msg.contains(&format_path(&not_a_dir)),
                "{not_dir_msg}"
            );

            let raw_worker = root.0.join("binary-worker");
            fs::write(&raw_worker, b"\x7fELF").expect("raw_worker");
            let loader_msg = format_spawn_error(&raw_worker, &cwd, &enoent);
            assert!(
                loader_msg.contains("missing interpreter")
                    && loader_msg.contains("loader/not-found [missing]"),
                "{loader_msg}"
            );

            #[cfg(unix)]
            {
                let missing_interp_worker = root.0.join("missing-interp-worker.sh");
                fs::write(
                    &missing_interp_worker,
                    b"#!/nonexistent-pyrepl-interpreter/sh\nexit 0\n",
                )
                .expect("missing_interp_worker");
                let interp_msg = format_spawn_error(&missing_interp_worker, &cwd, &enoent);
                assert!(
                    interp_msg.contains("missing interpreter")
                        && interp_msg.contains("/nonexistent-pyrepl-interpreter/sh")
                        && !interp_msg.contains("missing worker path")
                        && !interp_msg.contains("missing cwd"),
                    "{interp_msg}"
                );

                let crlf_worker = root.0.join("crlf-worker.sh");
                fs::write(&crlf_worker, b"#!/bin/sh\r\nexit 0\r\n").expect("crlf_worker");
                let crlf_msg = format_spawn_error(&crlf_worker, &cwd, &enoent);
                assert!(
                    crlf_msg.contains("missing interpreter") && crlf_msg.contains("\\r"),
                    "{crlf_msg}"
                );

                let dangling = root.0.join("dangling-worker.sh");
                std::os::unix::fs::symlink(root.0.join("gone"), &dangling).expect("symlink");
                let dangling_msg = format_spawn_error(&dangling, &cwd, &enoent);
                assert!(
                    dangling_msg.contains("missing worker path")
                        && dangling_msg.contains("dangling symlink"),
                    "{dangling_msg}"
                );
            }
        }

        #[test]
        fn resolve_python_distinguishes_missing_worker_path_and_recovers() {
            let root = TestDir::new("resolve");
            let worker_path = root.0.join("cached-worker.py");
            let make_context = |worker: Option<nanocode_home::PythonWorker>| {
                let mut context = nanocode_home::SessionContext::new(
                    root.0.clone(),
                    nanocode_home::SessionSettings::default(),
                    Vec::new(),
                    nanocode_home::SessionShell::Disabled,
                    None,
                );
                if let Some(worker) = worker {
                    context.pyrepl = Ok(nanocode_home::Python {
                        worker,
                        host: Arc::new(nanocode_process::NativePythonHost),
                    });
                }
                context
            };

            let none_err = resolve_python(&make_context(None))
                .err()
                .expect("unconfigured pyrepl");
            assert_eq!(
                none_err,
                "session requires an absolute pyrepl executable path"
            );

            let rel_err = resolve_python(&make_context(Some(nanocode_home::PythonWorker {
                executable: PathBuf::from("relative/pyrepl"),
                arguments: Vec::new(),
                lease: nanocode_home::PythonLease::Session,
            })))
            .err()
            .expect("relative executable");
            assert_eq!(
                rel_err,
                "session requires an absolute pyrepl executable path"
            );

            let dir_path = root.0.join("dir-worker");
            fs::create_dir_all(&dir_path).expect("dir_path");
            let dir_err = resolve_python(&make_context(Some(nanocode_home::PythonWorker {
                executable: dir_path.clone(),
                arguments: Vec::new(),
                lease: nanocode_home::PythonLease::Session,
            })))
            .err()
            .expect("dir executable");
            assert!(
                dir_err.contains("worker path")
                    && dir_err.contains(&format_path(&dir_path))
                    && dir_err.contains("is not a file"),
                "{dir_err}"
            );

            #[cfg(unix)]
            {
                let dangling = root.0.join("dangling-worker.py");
                std::os::unix::fs::symlink(root.0.join("gone"), &dangling).expect("symlink");
                let dangling_err =
                    resolve_python(&make_context(Some(nanocode_home::PythonWorker {
                        executable: dangling.clone(),
                        arguments: Vec::new(),
                        lease: nanocode_home::PythonLease::Session,
                    })))
                    .err()
                    .expect("dangling symlink");
                assert!(
                    dangling_err.contains("worker path")
                        && dangling_err.contains(&format_path(&dangling))
                        && dangling_err.contains("dangling symlink"),
                    "{dangling_err}"
                );
            }

            let context = make_context(Some(nanocode_home::PythonWorker {
                executable: worker_path.clone(),
                arguments: Vec::new(),
                lease: nanocode_home::PythonLease::Session,
            }));
            let missing_err = resolve_python(&context).err().expect("missing worker");
            assert!(
                missing_err.contains("worker path")
                    && missing_err.contains(&format_path(&worker_path))
                    && missing_err.contains("does not exist"),
                "{missing_err}"
            );

            fs::write(&worker_path, b"#!/bin/sh\n").expect("create worker");
            let (resolved, _) = resolve_python(&context).expect("recovered worker");
            assert_eq!(resolved.executable, worker_path);

            assert!(absolutize_path(PathBuf::from("relative-pyrepl")).is_absolute());
        }

        struct AfterCode(PathBuf);

        impl CodeModeToolset for AfterCode {
            fn nested_tool_metadata(&self) -> Vec<serde_json::Value> {
                vec![serde_json::json!({"name": "hold", "input_schema": {"type": "object"}})]
            }

            fn execute_nested<'a>(
                &'a self,
                _name: &'a str,
                input: serde_json::Value,
                _context: crate::ToolContext<'a>,
            ) -> crate::contract::ToolCallFuture<'a, crate::ToolOutput> {
                Box::pin(async move {
                    fs::write(self.0.join("held"), b"").expect("mark the call as running");
                    while input["forever"] == true || !self.0.join("ended").exists() {
                        nanocode_platform::sleep(Duration::from_millis(1)).await;
                    }
                    crate::ToolOutput::text("held")
                })
            }
        }

        const HOLD: &str = "
import threading, time
from concurrent.futures import ThreadPoolExecutor
ended = os.path.abspath('ended')
def after_code():
    while 'NANOCODE_TOOL_BRIDGE_SOCK' in os.environ: time.sleep(0.001)
    try: return tools.hold()
    finally: open(ended, 'w').close()
pool = ThreadPoolExecutor(2)
held = pool.submit(tools.hold, forever=FOREVER)
while not os.path.exists('held'): time.sleep(0.001)
late = pool.submit(after_code)
print('printed')
";

        #[test]
        fn worker_threads_learn_what_became_of_calls_their_cell_left_running() {
            let tag = &nanocode_platform::uuid_v4().to_string()[..8];
            let root = TestDir(PathBuf::from("/tmp").join(format!("nc-r-{tag}")));
            fs::create_dir_all(&root.0).expect("create test dir");
            let environment: Vec<_> = std::env::vars_os().collect();
            let mut context = nanocode_home::SessionContext::new(
                root.0.clone(),
                nanocode_home::SessionSettings::default(),
                environment.clone(),
                nanocode_home::SessionShell::Disabled,
                Some(Arc::new(|_, _| Ok(()))),
            );
            context.pyrepl = Ok(nanocode_home::Python {
                worker: nanocode_home::PythonWorker {
                    executable: discover_pyrepl_bin(&environment).expect("pyrepl binary on host"),
                    arguments: Vec::new(),
                    lease: nanocode_home::PythonLease::Session,
                },
                host: Arc::new(nanocode_process::NativePythonHost),
            });
            let engine = PyReplEngine::new(Arc::new(context));
            engine.set_working_directory(root.0.clone());
            let cell = async |input: serde_json::Value| {
                engine
                    .execute(
                        &input.to_string(),
                        Arc::new(AfterCode(root.0.clone())),
                        OwnedToolContext::new("m", "cells", "call", Arc::default(), 4096),
                        &mut crate::code_mode::IgnoreCodeModeUpdates,
                    )
                    .await
            };
            let text = |execution: &CodeModeExecution| match &execution.output {
                ToolOutputBody::Text(text) => text.clone(),
                other => panic!("expected text, got {other:?}"),
            };
            let collect = serde_json::json!({"description": "Collect outstanding calls", "code": "
print(held.exception().structured_result if FOREVER else held.result())
print(late.exception().structured_result)
"});
            nanocode_executor::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .expect("executor")
                .block_on(async {
                    let left =
                        cell(serde_json::json!({"description": "Start calls and return", "code": format!("FOREVER = False{HOLD}")})).await;
                    assert!(left.success, "{left:?}");
                    assert_eq!(text(&left), "printed\n");
                    assert_eq!(
                        text(&cell(collect.clone()).await),
                        "held\n{'outcome': 'not_dispatched'}\n"
                    );
                    let code =
                        format!("os.remove('held'); os.remove('ended'); FOREVER = True{HOLD}");
                    let cut = cell(serde_json::json!({"description": "Interrupt pending calls", "code": code, "timeout": 2})).await;
                    assert!(!cut.success, "{cut:?}");
                    let output = text(&cut);
                    assert!(
                        output.starts_with("printed\n") && output.contains("still running: 1"),
                        "{output}"
                    );
                    assert_eq!(
                        text(&cell(collect).await),
                        "{'outcome': 'unknown'}\n{'outcome': 'not_dispatched'}\n"
                    );
                });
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

        pub fn retired(&self) -> bool {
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
                provider_media: false,
            }
        }
    }
}

#[cfg(not(target_family = "wasm"))]
pub(crate) use native::interrupted_timeout;
#[cfg(not(target_family = "wasm"))]
pub use native::{PyReplEngine, discover_pyrepl_bin, retire_lease};
#[cfg(target_family = "wasm")]
pub use wasm::PyReplEngine;
