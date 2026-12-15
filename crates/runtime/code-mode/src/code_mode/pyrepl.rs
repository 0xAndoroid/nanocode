#[cfg(not(target_family = "wasm"))]
mod native {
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
        UnixListener, UnixStream,
        process::{Child, Command},
    };
    use nanocode_io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
    use nanocode_sync::{Atom, StreamExt as _, stream::FuturesUnordered, watch};
    use serde_json::{Value, json};

    use crate::{
        CodeModeToolset, ToolContext, ToolOutputBody, ToolOutputContent,
        code_mode_description::{normalize_python_identifier, python_tool_alias},
        code_mode_spec::PythonInput,
        embedded::{
            CodeModeExecution, CodeModeObserver, CodeModeUpdate, NestedToolCall, OwnedToolContext,
        },
    };

    const BOOTSTRAP_PY: &str = r#"
class ToolCallError(RuntimeError):
    def __init__(self, tool, message, output=None, structured_result=None):
        super().__init__(message)
        self.tool = tool
        self.output = output
        self.structured_result = structured_result

class _NanocodeTools:
    def _rpc(self, payload):
        import json as _json, os as _os, socket as _socket
        sock_path = _os.environ.get("NANOCODE_TOOL_BRIDGE_SOCK")
        if not sock_path:
            raise RuntimeError("nanocode tool bridge is unavailable outside a python tool call")
        data = (_json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        with _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM) as conn:
            conn.connect(sock_path)
            conn.sendall(data)
            conn.shutdown(_socket.SHUT_WR)
            chunks = []
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
        if not chunks:
            raise RuntimeError("nanocode tool bridge closed without a response")
        reply = _json.loads(b"".join(chunks).decode("utf-8"))
        if not reply.get("ok"):
            raise ToolCallError(payload.get("tool", ""), reply.get("error", "tool bridge error"))
        return reply

    def list(self):
        return self._rpc({"op": "list"}).get("tools", [])

    def call(self, name, *args, **kwargs):
        if args:
            if len(args) == 1 and isinstance(args[0], (dict, str)) and not kwargs:
                arguments = args[0]
            else:
                raise TypeError(f"tools.{name}() expects keyword arguments or a single dict/str argument")
        else:
            arguments = kwargs
        reply = self._rpc({"op": "call", "tool": name, "arguments": arguments})
        if not reply.get("success", False):
            msg = reply.get("error") or reply.get("output") or f"tool {name} failed"
            raise ToolCallError(name, msg, reply.get("output"), reply.get("structured_result"))
        structured = reply.get("structured_result")
        if structured is not None:
            return structured
        return reply.get("output", "")

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        def _invoke(*args, **kwargs):
            return self.call(name, *args, **kwargs)
        _invoke.__name__ = name
        return _invoke

    def __dir__(self):
        base = ["call", "list"]
        try:
            names = [entry.get("python_name") or entry.get("name") for entry in self.list()]
            return sorted({*base, *(n for n in names if n)})
        except Exception:
            return base

    def __repr__(self):
        try:
            names = [entry.get("python_name") or entry.get("name") for entry in self.list()]
            return f"<NanocodeTools [{', '.join(n for n in names if n)}]>"
        except Exception:
            return "<NanocodeTools>"

tools = _NanocodeTools()
"#;

    static SOCKET_SEQ: AtomicU64 = AtomicU64::new(1);

    pub struct PyReplEngine {
        working_directory: Atom<Option<PathBuf>>,
        process_environment: Atom<Arc<Vec<(OsString, OsString)>>>,
        bootstrapped: Atom<HashMap<PathBuf, String>>,
        active_leases: Atom<Vec<(u64, PathBuf)>>,
        cancel: watch::Sender<u64>,
        active_count: AtomicU64,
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
            let input = match PythonInput::parse_str(raw_input) {
                Ok(input) => input,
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
            let redactor = nanocode_process::output_redactor(&extra_env);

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
                match run_pyrepl_simple(
                    &pyrepl_bin,
                    &lease_path,
                    &cwd,
                    &extra_env,
                    exec_hook.as_deref(),
                    input.restart,
                    Some(30.0),
                    BOOTSTRAP_PY,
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
            let mut nested_seq: u64 = 0;
            let mut completed_calls: Vec<NestedToolCall> = Vec::new();
            let mut collected_images: Vec<ToolOutputContent> = Vec::new();
            let mut in_flight: FuturesUnordered<
                nanocode_sync::future::BoxFuture<'_, InFlightOutcome>,
            > = FuturesUnordered::new();

            let outer_timeout = input
                .timeout
                .filter(|t| *t > 0.0)
                .map(|t| Duration::from_secs_f64(t) + Duration::from_secs(15));

            let mut child_wait = Box::pin(async {
                let status = match outer_timeout {
                    Some(limit) => match nanocode_executor::timeout(limit, child.wait()).await {
                        Ok(status) => status,
                        Err(_) => {
                            interrupt_child_and_session(child_pid, &pyrepl_bin, &lease_path);
                            let _ = child.kill().await;
                            child.wait().await
                        }
                    },
                    None => child.wait().await,
                };
                status
            });

            let exit_status = loop {
                nanocode_sync::select! {
                    status = &mut child_wait => {
                        break status;
                    }
                    accepted = listener.accept() => {
                        if let Ok((stream, _)) = accepted {
                            handle_bridge_connection(
                                stream,
                                &catalog,
                                Arc::clone(&tools),
                                Arc::clone(&context),
                                started_at,
                                &mut nested_seq,
                                observer,
                                &mut in_flight,
                            ).await;
                        }
                    }
                    Some(outcome) = in_flight.next(), if !in_flight.is_empty() => {
                        if let Some((call, images)) = outcome.completed {
                            observer.update(CodeModeUpdate::NestedCallCompleted(&call));
                            completed_calls.push(call);
                            collected_images.extend(images);
                        }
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
                        nested_calls: completed_calls,
                        notifications: Vec::new(),
                        truncated: false,
                    };
                }
            };

            let mut text = format_output(&stdout_bytes, &stderr_bytes, &redactor);
            let success = exit_code == 0;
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
                nested_calls: completed_calls,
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

    #[allow(clippy::too_many_arguments)]
    async fn run_pyrepl_simple(
        pyrepl_bin: &Path,
        lease_path: &Path,
        cwd: &Path,
        extra_env: &[(OsString, OsString)],
        exec_hook: Option<&Path>,
        restart: bool,
        timeout: Option<f64>,
        code: &str,
    ) -> io::Result<SimpleOutput> {
        let env = build_pyrepl_env(lease_path, extra_env, exec_hook, None);
        let mut cmd = build_pyrepl_command(pyrepl_bin, cwd, &env, exec_hook, restart, timeout);
        let mut child: Child = cmd.spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(code.as_bytes()).await;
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
        timeout: Option<f64>,
    ) -> Command {
        let mut cmd = Command::new(pyrepl_bin);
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

    struct BridgeCatalog {
        entries: Vec<Value>,
        lookup: HashMap<String, String>,
    }

    impl BridgeCatalog {
        fn from_toolset(toolset: &dyn CodeModeToolset) -> Self {
            let mut entries = Vec::new();
            let mut lookup = HashMap::new();
            for meta in toolset.nested_tool_metadata() {
                let Some(canonical) = meta
                    .get("tool_name")
                    .or_else(|| meta.get("name"))
                    .and_then(Value::as_str)
                else {
                    continue;
                };
                if crate::embedded::host_owned_name(canonical) {
                    continue;
                }
                let py_name = normalize_python_identifier(canonical);
                let alias = python_tool_alias(canonical);
                lookup.insert(canonical.to_owned(), canonical.to_owned());
                lookup
                    .entry(py_name.clone())
                    .or_insert_with(|| canonical.to_owned());
                if let Some(alias_name) = &alias {
                    lookup
                        .entry(alias_name.clone())
                        .or_insert_with(|| canonical.to_owned());
                }
                let mut entry = json!({
                    "name": canonical,
                    "python_name": py_name,
                    "description": meta.get("description").and_then(Value::as_str).unwrap_or(""),
                    "parameters": meta.get("input_schema").cloned().unwrap_or(Value::Null),
                });
                if let Some(alias_name) = alias {
                    entry["alias"] = Value::String(alias_name);
                }
                entries.push(entry);
            }
            Self { entries, lookup }
        }

        fn resolve(&self, requested: &str) -> String {
            if let Some(canonical) = self.lookup.get(requested) {
                return canonical.clone();
            }
            let normalized = normalize_python_identifier(requested);
            if let Some(canonical) = self.lookup.get(&normalized) {
                return canonical.clone();
            }
            requested.to_owned()
        }
    }

    struct InFlightOutcome {
        stream: UnixStream,
        response_line: Vec<u8>,
        completed: Option<(NestedToolCall, Vec<ToolOutputContent>)>,
    }

    #[allow(clippy::too_many_arguments)]
    async fn handle_bridge_connection(
        stream: UnixStream,
        catalog: &BridgeCatalog,
        tools: Arc<dyn CodeModeToolset>,
        context: Arc<OwnedToolContext>,
        parent_started: nanocode_platform::Instant,
        nested_seq: &mut u64,
        observer: &mut dyn CodeModeObserver,
        in_flight: &mut FuturesUnordered<nanocode_sync::future::BoxFuture<'_, InFlightOutcome>>,
    ) {
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        match reader.read_line(&mut line).await {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        let mut stream = reader.into_inner();
        let request: Value = match serde_json::from_str(&line) {
            Ok(value) => value,
            Err(error) => {
                let reply = json!({"ok": false, "error": format!("invalid bridge JSON: {error}")});
                let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
                let _ = stream.shutdown().await;
                return;
            }
        };

        let op = request.get("op").and_then(Value::as_str).unwrap_or("call");

        if op == "list" {
            let reply = json!({
                "ok": true,
                "tools": catalog.entries,
            });
            let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
            let _ = stream.shutdown().await;
            return;
        }

        if op != "call" {
            let reply = json!({"ok": false, "error": format!("unsupported bridge op: {op}")});
            let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
            let _ = stream.shutdown().await;
            return;
        }

        let Some(requested_name) = request.get("tool").and_then(Value::as_str) else {
            let reply = json!({"ok": false, "error": "bridge request missing string `tool`"});
            let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
            let _ = stream.shutdown().await;
            return;
        };

        let canonical_name = catalog.resolve(requested_name);
        let arguments = request
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));

        *nested_seq += 1;
        let call_id = format!("{}/code-{}", context.call_id, *nested_seq);
        let started_after_ns = u64::try_from(nanocode_platform::elapsed(parent_started).as_nanos())
            .unwrap_or(u64::MAX);

        observer.update(CodeModeUpdate::NestedCallStarted {
            call_id: &call_id,
            name: &canonical_name,
            input: &arguments,
        });

        let fut = async move {
            let call_started = nanocode_platform::now();
            let nested_ctx = ToolContext::new(
                context.model.as_str(),
                context.session_id.as_str(),
                &call_id,
                &[],
                context.output_token_budget,
            )
            .with_shared_history(&context.history)
            .with_root_session_id(context.root_session_id.as_deref())
            .with_instruction_revision(context.instruction_revision)
            .with_host_context(context.host_context.as_deref())
            .with_turn_id(context.turn_id.as_deref())
            .with_tool_settings(context.tool_settings)
            .with_cell_gate(context.cell_gate.as_ref());

            let output = tools
                .execute_nested(&canonical_name, arguments.clone(), nested_ctx)
                .await;
            let duration_ns = u64::try_from(nanocode_platform::elapsed(call_started).as_nanos())
                .unwrap_or(u64::MAX);

            let structured = output.structured_result();
            let (text_output, images) = extract_body_text_and_images(&output.output);
            let reply = if output.success {
                json!({
                    "ok": true,
                    "success": true,
                    "output": text_output,
                    "structured_result": if structured.is_null() { Value::Null } else { structured.clone() },
                })
            } else {
                json!({
                    "ok": true,
                    "success": false,
                    "error": text_output,
                    "output": text_output,
                    "structured_result": if structured.is_null() { Value::Null } else { structured.clone() },
                })
            };

            let nested_call = NestedToolCall {
                call_id,
                name: canonical_name,
                input: arguments,
                output: output.output,
                structured_result: structured,
                metadata: output.metadata,
                success: output.success,
                started_after_ns,
                duration_ns,
                settled_after_script: false,
            };

            InFlightOutcome {
                stream,
                response_line: format!("{reply}\n").into_bytes(),
                completed: Some((nested_call, images)),
            }
        };

        in_flight.push(Box::pin(fut));
    }

    fn extract_body_text_and_images(body: &ToolOutputBody) -> (String, Vec<ToolOutputContent>) {
        match body {
            ToolOutputBody::Text(text) => (text.clone(), Vec::new()),
            ToolOutputBody::Content(items) => {
                let mut texts = Vec::new();
                let mut images = Vec::new();
                for item in items {
                    match item {
                        ToolOutputContent::InputText { text } => texts.push(text.as_str()),
                        ToolOutputContent::InputImage { .. }
                        | ToolOutputContent::InputImageFile { .. } => images.push(item.clone()),
                        ToolOutputContent::InputAudio { .. }
                        | ToolOutputContent::InputFile { .. }
                        | ToolOutputContent::EncryptedContent { .. } => {}
                    }
                }
                (texts.join("\n"), images)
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
        if let Ok(lease) = std::env::var("PIKA_PYREPL_LEASE") {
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
        let path = abs_dir.join(format!("{name}.lease"));
        ensure_lease_file(&path)?;
        Ok(path)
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
        let simple_path = !trimmed.chars().any(|c| {
            c.is_whitespace()
                || matches!(
                    c,
                    '|' | '&'
                        | ';'
                        | '<'
                        | '>'
                        | '('
                        | ')'
                        | '$'
                        | '`'
                        | '\''
                        | '"'
                        | '\\'
                        | '*'
                        | '?'
                        | '['
                        | ']'
                )
        });
        if simple_path {
            let candidate = PathBuf::from(trimmed);
            if candidate.is_file() {
                return Ok(Some(fs::canonicalize(&candidate).unwrap_or(candidate)));
            }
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
        let digest = nanocode_digest::Sha256::digest(trimmed.as_bytes());
        let hex: String = digest.iter().take(8).map(|b| format!("{b:02x}")).collect();
        let wrapper = dir.join(format!("hook-{hex}.sh"));
        if !wrapper.is_file() {
            let escaped = trimmed.replace('\'', "'\\''");
            let script = format!("#!/bin/sh\nexec /bin/sh -c '{escaped}'\n");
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
pub use native::{PyReplEngine, resolve_lease_path, resolve_pyrepl_bin};
#[cfg(target_family = "wasm")]
pub use wasm::PyReplEngine;
