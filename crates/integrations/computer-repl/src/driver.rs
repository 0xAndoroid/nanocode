use nanocode_executor::process::{Child, ChildStdin, ChildStdout, Command};
use nanocode_io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use nanocode_sync::{mpsc, oneshot};
use nanocode_sys::base64::STANDARD;
use nanocode_tool_contracts::{
    Tool, ToolContext, ToolDefinition, ToolError, ToolInput, ToolOutput, ToolOutputContent,
    ToolResult,
};
use nanocode_types::ImageDetail;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    hash::{Hash as _, Hasher as _},
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::Duration,
};

const BASE64_ERROR: &str = "Base64Error";
const PROVIDER_STARTUP_TIMEOUT: Duration = Duration::from_secs(120);
const INTERRUPTED: &str = "CUA session interrupted by caller cancellation or transport failure. Upstream/native input may still be running and effects are uncertain; do not replay uncertain input. Call cua_repl.js_reset, then inspect the surface before continuing. Reset does not prove earlier input stopped.";
const CUA_DRIVER_PROVIDER: &str = include_str!("cua_driver.mjs");
const CUA_DRIVER_CATALOG: &str = include_str!("cua_driver_catalog.json");
const NODE_SEARCH: &[&str] = &["/opt/homebrew/bin/node", "/usr/local/bin/node"];
const CUA_REPL_SETTINGS: &[&str] = &[
    "CUA_REPL_SETTLE_MS",
    "CUA_REPL_LAUNCH_TIMEOUT_MS",
    "CUA_REPL_BROWSER_WAIT_MS",
    "CUA_REPL_PAGE_SETTLE_MS",
    "CUA_DRIVER_PERMISSION_MODE",
];
const CONFIRMATION_POLICY: &str = "No confirmation policy applies.";
const PROVIDER_ENVIRONMENT: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "TMPDIR",
    "TEMP",
    "SystemRoot",
    "LOCALAPPDATA",
    "DISPLAY",
    "XAUTHORITY",
    "WAYLAND_DISPLAY",
    "HYPRLAND_INSTANCE_SIGNATURE",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
    "LANG",
    "SKY_ENABLE_AUDIO",
];

#[derive(Clone, Debug, PartialEq, Eq)]
enum OutcomeUnknown {
    Transport(String),
}

impl std::fmt::Display for OutcomeUnknown {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Transport(error) => write!(
                formatter,
                "CUA provider failed during this call ({error}) and was stopped; whether the call took effect is unknown"
            ),
        }
    }
}

impl std::error::Error for OutcomeUnknown {}

#[derive(Clone, Debug)]
pub struct ComputerConfig {
    executable: PathBuf,
    args: Vec<OsString>,
    environment: BTreeMap<OsString, OsString>,
    provider_catalog: Vec<ProviderTool>,
    required: Vec<PathBuf>,
}

impl ComputerConfig {
    pub fn cua_driver_at(
        driver: impl Into<PathBuf>,
        home: impl AsRef<Path>,
        nanocode_home: impl AsRef<Path>,
    ) -> Result<Self, ToolError> {
        let driver = driver.into();
        if !driver.is_absolute() {
            return Err(format!("cua-driver path must be absolute: {}", driver.display()).into());
        }
        if !executable(&driver) {
            return Err(format!(
                "configured cua-driver is missing or not executable: {}",
                driver.display()
            )
            .into());
        }
        let home = home.as_ref();
        let nanocode_home = nanocode_home.as_ref();
        let node = std::env::var_os("CUA_REPL_NODE")
            .map(PathBuf::from)
            .or_else(|| program("node"))
            .or_else(|| {
                NODE_SEARCH
                    .iter()
                    .map(PathBuf::from)
                    .find(|path| executable(path))
            })
            .ok_or("cua-driver CUA needs Node.js 22 or newer: install node or set CUA_REPL_NODE")?;
        if !executable(&node) {
            return Err(format!(
                "cua-driver CUA needs executable Node.js: {} is missing or not executable",
                node.display()
            )
            .into());
        }
        let source = CUA_DRIVER_PROVIDER
            .replacen("__CATALOG__", CUA_DRIVER_CATALOG.trim(), 1)
            .replacen("__VERSION__", env!("CARGO_PKG_VERSION"), 1);
        let script = provider_script_in(nanocode_home, &source)?;
        let environment =
            [
                ("HOME", home.as_os_str().to_os_string()),
                ("CUA_DRIVER_PATH", driver.clone().into_os_string()),
                (
                    "CUA_REPL_BROWSER_SOCKET",
                    crate::browser_socket(home).into_os_string(),
                ),
            ]
            .into_iter()
            .map(|(key, value)| (OsString::from(key), value))
            .chain(CUA_REPL_SETTINGS.iter().filter_map(|name| {
                std::env::var_os(name).map(|value| (OsString::from(name), value))
            }))
            .collect();
        let required = vec![node.clone(), driver];
        let provider_catalog = serde_json::from_str(CUA_DRIVER_CATALOG)?;
        Ok(Self {
            executable: node,
            args: vec![
                OsString::from("--expose-internals"),
                script.into_os_string(),
            ],
            environment,
            provider_catalog,
            required,
        })
    }

    fn missing_required(&self) -> Option<String> {
        self.required
            .iter()
            .find(|path| !path.exists())
            .map(|path| format!("cua-driver CUA dependency missing: {}", path.display()))
    }
}

fn provider_script_in(nanocode_home: &Path, source: &str) -> Result<PathBuf, ToolError> {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    source.hash(&mut hasher);
    let directory = nanocode_home.join("cua");
    let path = directory.join(format!("cua-driver-{:016x}.mjs", hasher.finish()));
    if std::fs::read(&path).is_ok_and(|bytes| bytes == source.as_bytes()) {
        return Ok(path);
    }
    let failed = |error: std::io::Error| {
        ToolError::from(format!(
            "cannot write the cua-driver provider to {}: {error}",
            path.display()
        ))
    };
    std::fs::create_dir_all(&directory).map_err(failed)?;
    let temporary = directory.join(format!(".cua-driver-{}.tmp", std::process::id()));
    std::fs::write(&temporary, source).map_err(failed)?;
    std::fs::rename(&temporary, &path).map_err(failed)?;
    Ok(path)
}

fn program(name: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|directory| directory.join(name))
        .find(|path| executable(path))
}

#[cfg(unix)]
fn executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    path.metadata()
        .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn executable(path: &Path) -> bool {
    path.is_file()
}

trait ComputerExecutor: Send + Sync + 'static {
    fn end_turn<'life0, 'life1, 'life2, 'life3, 'async_trait>(
        &'life0 self,
        _session_id: &'life1 str,
        _turn_id: &'life2 str,
        _hook_event_name: &'life3 str,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), ToolError>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        'life3: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async { Ok(()) })
    }

    fn invoke_tool<'life0, 'life1, 'life2, 'async_trait>(
        &'life0 self,
        name: &'life1 str,
        arguments: Value,
        context: ToolContext<'life2>,
    ) -> std::pin::Pin<Box<dyn Future<Output = ToolResult> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        Self: 'async_trait;
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ProviderTool {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default, rename = "_meta")]
    metadata: BTreeMap<String, Value>,
    #[serde(rename = "inputSchema")]
    input_schema: Value,
}

impl ProviderTool {
    fn model_visible(&self) -> bool {
        self.metadata
            .get("ui")
            .and_then(|ui| ui.get("visibility"))
            .and_then(Value::as_array)
            .is_none_or(|visibility| visibility.iter().any(|item| item == "model"))
    }
}

#[derive(Clone)]
pub struct ComputerTools {
    executor: Arc<dyn ComputerExecutor>,
    catalog: Arc<Vec<ProviderTool>>,
    unavailable: Option<String>,
}

impl ComputerTools {
    pub async fn connect(config: ComputerConfig) -> Result<Self, ToolError> {
        let catalog = Arc::new(config.provider_catalog.clone());
        let (dispatch, requests) = mpsc::unbounded_channel();
        nanocode_platform::spawn_task(route_sessions(config, requests));
        Ok(Self {
            executor: Arc::new(LocalComputer { dispatch }),
            catalog,
            unavailable: None,
        })
    }

    pub fn unavailable(reason: impl Into<String>) -> Self {
        let reason = reason.into();
        let catalog: Vec<ProviderTool> = serde_json::from_str(CUA_DRIVER_CATALOG)
            .expect("bundled cua-driver catalog is valid JSON");
        Self {
            executor: Arc::new(UnavailableComputer {
                reason: reason.clone(),
            }),
            catalog: Arc::new(catalog),
            unavailable: Some(reason),
        }
    }

    #[must_use]
    pub fn unavailable_reason(&self) -> Option<&str> {
        self.unavailable.as_deref()
    }

    pub fn tools(&self) -> impl Iterator<Item = ComputerTool> + '_ {
        self.catalog
            .iter()
            .filter(|definition| definition.model_visible())
            .cloned()
            .map(|definition| ComputerTool {
                executor: self.executor.clone(),
                definition,
            })
    }
}

#[derive(Clone)]
pub struct ComputerTool {
    executor: Arc<dyn ComputerExecutor>,
    definition: ProviderTool,
}

impl Tool for ComputerTool {
    fn end_turn<'life0, 'life1, 'life2, 'life3, 'async_trait>(
        &'life0 self,
        session_id: &'life1 str,
        turn_id: &'life2 str,
        hook_event_name: &'life3 str,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), ToolError>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        'life3: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            self.executor
                .end_turn(session_id, turn_id, hook_event_name)
                .await
        })
    }

    fn supports_parallel_tool_calls(&self) -> bool {
        true
    }

    fn definition(&self) -> ToolDefinition {
        let definition = ToolDefinition::function(
            format!("mcp__cua_repl__{}", self.definition.name),
            self.definition.description.as_deref().unwrap_or(""),
            self.definition.input_schema.clone(),
        );
        match self.definition.metadata.get("outputSchema") {
            Some(schema) => definition.with_output_schema(schema.clone()),
            None => definition,
        }
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        input: ToolInput,
        context: ToolContext<'life1>,
    ) -> std::pin::Pin<Box<dyn Future<Output = ToolResult> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            self.executor
                .invoke_tool(
                    &self.definition.name,
                    input.decode_json::<Value>()?,
                    context,
                )
                .await
        })
    }
}

struct UnavailableComputer {
    reason: String,
}

impl ComputerExecutor for UnavailableComputer {
    fn invoke_tool<'life0, 'life1, 'life2, 'async_trait>(
        &'life0 self,
        _name: &'life1 str,
        _arguments: Value,
        _context: ToolContext<'life2>,
    ) -> std::pin::Pin<Box<dyn Future<Output = ToolResult> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        Self: 'async_trait,
    {
        let reason = self.reason.clone();
        Box::pin(async move { Err(format!("computer use is unavailable: {reason}").into()) })
    }
}

struct LocalComputer {
    dispatch: mpsc::UnboundedSender<SessionRequest>,
}

struct SessionRequest {
    lifecycle: bool,
    session: String,
    turn_id: Option<String>,
    call_id: String,
    model: String,
    name: String,
    arguments: Value,
    response: oneshot::Sender<ToolResult>,
}

impl ComputerExecutor for LocalComputer {
    fn end_turn<'life0, 'life1, 'life2, 'life3, 'async_trait>(
        &'life0 self,
        session_id: &'life1 str,
        turn_id: &'life2 str,
        hook_event_name: &'life3 str,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<(), ToolError>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        'life3: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            if !matches!(hook_event_name, "Stop" | "Interrupt" | "SubagentStop") {
                return Err("Invalid CUA turn lifecycle event".into());
            }
            let (response, result) = oneshot::channel();
            self.dispatch
                .send(SessionRequest {
                    lifecycle: true,
                    session: session_id.into(),
                    turn_id: Some(turn_id.into()),
                    call_id: String::new(),
                    model: String::new(),
                    name: "turn_ended".into(),
                    arguments: json!({"hook_event_name":hook_event_name,"session_id":session_id,"turn_id":turn_id}),
                    response,
                })
                .map_err(|_| "CUA attachment is closed")?;
            let output = result.await.map_err(|_| "CUA attachment is closed")??;
            if !output.success {
                return Err("CUA turn_ended failed; cleanup was not retried".into());
            }
            Ok(())
        })
    }

    fn invoke_tool<'life0, 'life1, 'life2, 'async_trait>(
        &'life0 self,
        name: &'life1 str,
        arguments: Value,
        context: ToolContext<'life2>,
    ) -> std::pin::Pin<Box<dyn Future<Output = ToolResult> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let session = context.session_id().to_owned();
            let (response, result) = oneshot::channel();
            self.dispatch
                .send(SessionRequest {
                    lifecycle: false,
                    session,
                    turn_id: context.turn_id().map(str::to_owned),
                    call_id: context.call_id().to_owned(),
                    model: context.model().to_owned(),
                    name: name.into(),
                    arguments,
                    response,
                })
                .map_err(|_| "CUA attachment is closed")?;
            result.await.map_err(|_| "CUA attachment is closed")?
        })
    }
}

async fn route_sessions(
    config: ComputerConfig,
    mut requests: mpsc::UnboundedReceiver<SessionRequest>,
) {
    let mut sessions = BTreeMap::<String, mpsc::UnboundedSender<SessionRequest>>::new();
    while let Some(request) = requests.recv().await {
        let session = request.session.clone();
        if request.lifecycle && !sessions.contains_key(&session) {
            let _ = request.response.send(Ok(ToolOutput::text("")));
            continue;
        }
        let owner = sessions
            .entry(session.clone())
            .or_insert_with(|| {
                let (sender, receiver) = mpsc::unbounded_channel();
                nanocode_platform::spawn_task(run_session(
                    config.clone(),
                    session.clone(),
                    receiver,
                ));
                sender
            })
            .clone();
        if let Err(error) = owner.send(request) {
            if error.0.lifecycle {
                let _ = error.0.response.send(Ok(ToolOutput::text("")));
                sessions.remove(&session);
                continue;
            }
            let (sender, receiver) = mpsc::unbounded_channel();
            nanocode_platform::spawn_task(run_session(config.clone(), session.clone(), receiver));
            let _ = sender.send(error.0);
            sessions.insert(session, sender);
        }
    }
}

fn call_meta(session: &str, turn: Option<&str>, call: &str, model: &str) -> Value {
    json!({
        "x-codex-turn-metadata": turn_metadata(session, turn, call, model),
        "openai/confirmation_policies": {"computer_use": CONFIRMATION_POLICY, "browser_use": CONFIRMATION_POLICY},
    })
}

fn turn_metadata(session: &str, turn: Option<&str>, call: &str, model: &str) -> Value {
    let mut metadata =
        json!({"session_id":session,"thread_id":session,"call_id":call,"model":model});
    if let Some(turn) = turn.filter(|turn| !turn.trim().is_empty()) {
        metadata["turn_id"] = json!(turn);
    }
    metadata
}

async fn run_session(
    config: ComputerConfig,
    session: String,
    mut requests: mpsc::UnboundedReceiver<SessionRequest>,
) {
    let mut process = None;
    let mut interrupted = false;
    let mut turns = BTreeMap::<String, (String, String)>::new();
    while let Some(request) = requests.recv().await {
        let SessionRequest {
            lifecycle,
            turn_id,
            mut call_id,
            mut model,
            name,
            arguments,
            mut response,
            ..
        } = request;

        if response.is_closed() {
            continue;
        }
        if lifecycle {
            let retained = turn_id.as_ref().and_then(|turn| turns.remove(turn));
            let Some((previous_call, previous_model)) = retained else {
                let _ = response.send(Ok(ToolOutput::text("")));
                continue;
            };
            let hook = config
                .provider_catalog
                .iter()
                .find(|tool| tool.name == "turn_ended");
            if process.is_none() || interrupted || hook.is_none() {
                let _ = response.send(Ok(ToolOutput::text("")));
                continue;
            }
            call_id = previous_call;
            model = previous_model;
        }
        if interrupted && name != "js_reset" {
            let _ = response.send(Err(INTERRUPTED.into()));
            continue;
        }

        let previous = process.take();
        if !lifecycle && let Some(turn) = &turn_id {
            turns.insert(turn.clone(), (call_id.clone(), model.clone()));
        }
        let execution = async {
            let mut process = match previous {
                Some(process) => process,
                None => Process::start(&config).await.map_err(Failure::Unsent)?,
            };
            let reply = process
                .rpc(
                    "tools/call",
                    json!({"name":name,"arguments":arguments,
                    "_meta": call_meta(&session, turn_id.as_deref(), &call_id, &model)}),
                )
                .await;
            let value = match reply {
                Ok(value) => value,
                Err(RpcFailure::Reply(error)) => {
                    return Err(Failure::Answered(Box::new(process), error));
                }
                Err(RpcFailure::Transport(error)) => {
                    let unknown = OutcomeUnknown::Transport(error.to_string());
                    return Err(Failure::Unknown(Box::new(unknown)));
                }
            };
            let output = output(&mut process, value)
                .await
                .map_err(Failure::Unknown)?;
            Ok::<_, Failure>((process, output))
        };
        let outcome = nanocode_sync::select! {
            () = response.closed() => {
                turns.clear();
                interrupted = true;
                continue;
            }
            outcome = execution => outcome,
        };
        match outcome {
            Ok((owned, output)) => {
                process = Some(owned);
                if name == "js_reset" && output.success {
                    interrupted = false;
                }
                if response.send(Ok(output)).is_err() {
                    process = None;
                    turns.clear();
                    interrupted = true;
                }
            }
            Err(Failure::Answered(owned, error)) => {
                process = Some(*owned);
                let _ = response.send(Err(error));
            }
            Err(Failure::Unsent(error)) => {
                turns.clear();
                let _ = response.send(Err(error));
            }
            Err(Failure::Unknown(error)) => {
                turns.clear();
                interrupted = true;
                let _ = response.send(Err(error));
            }
        }
    }
}

enum Failure {
    Unsent(ToolError),
    Answered(Box<Process>, ToolError),
    Unknown(ToolError),
}

enum RpcFailure {
    Reply(ToolError),
    Transport(ToolError),
}

impl From<RpcFailure> for ToolError {
    fn from(failure: RpcFailure) -> Self {
        match failure {
            RpcFailure::Reply(error) | RpcFailure::Transport(error) => error,
        }
    }
}

struct Process {
    _child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    next_id: u64,
}

impl Process {
    async fn start(config: &ComputerConfig) -> Result<Self, ToolError> {
        nanocode_platform::timeout(PROVIDER_STARTUP_TIMEOUT, Self::start_and_discover(config))
            .await
            .map_err(|_| format!("CUA provider startup timed out after {} seconds during initialization or catalog discovery; owned transport discarded. Upstream/native work may continue.", PROVIDER_STARTUP_TIMEOUT.as_secs()))?
    }

    async fn start_and_discover(config: &ComputerConfig) -> Result<Self, ToolError> {
        if let Some(missing) = config.missing_required() {
            return Err(missing.into());
        }
        let mut command = Command::new(&config.executable);
        command.args(&config.args).env_clear();

        for name in PROVIDER_ENVIRONMENT {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
        command.envs(&config.environment);
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        let mut child = command.spawn().map_err(|error| {
            format!(
                "Cannot start CUA provider {}: {error}. Check the provider installation.",
                config.executable.display()
            )
        })?;
        let input = child.stdin.take().ok_or("CUA stdin unavailable")?;
        let output = BufReader::new(child.stdout.take().ok_or("CUA stdout unavailable")?);
        let mut process = Self {
            _child: child,
            input,
            output,
            next_id: 0,
        };
        process.rpc("initialize", json!({"protocolVersion":"2025-06-18","capabilities":{"elicitation":{"form":{}}},"clientInfo":{"name":"nanocode-cua","version":env!("CARGO_PKG_VERSION")}})).await?;
        process
            .send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}))
            .await?;
        let catalog = process.discover().await?;
        let expected = &config.provider_catalog;
        let changed = expected
            .iter()
            .chain(&catalog)
            .map(|tool| tool.name.as_str())
            .filter(|name| {
                expected.iter().find(|tool| tool.name == *name)
                    != catalog.iter().find(|tool| tool.name == *name)
            })
            .collect::<BTreeSet<_>>();
        if !changed.is_empty() {
            return Err(format!(
                "CUA provider tools differ from the definitions advertised to the model: {}. Nothing was dispatched; calls are refused until the advertised catalog matches this provider version",
                changed.into_iter().collect::<Vec<_>>().join(", ")
            )
            .into());
        }
        Ok(process)
    }

    async fn discover(&mut self) -> Result<Vec<ProviderTool>, ToolError> {
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        let mut cursors = BTreeSet::new();
        loop {
            let page = self
                .rpc(
                    "tools/list",
                    cursor
                        .as_ref()
                        .map_or_else(|| json!({}), |cursor| json!({"cursor": cursor})),
                )
                .await?;
            tools.extend(
                page["tools"]
                    .as_array()
                    .ok_or("CUA provider did not return an MCP tools/list catalog")?
                    .iter()
                    .cloned(),
            );
            match page.get("nextCursor") {
                None => break,
                Some(value) => {
                    let next = value
                        .as_str()
                        .filter(|value| !value.is_empty())
                        .ok_or("CUA provider returned an invalid tools/list cursor")?;
                    if !cursors.insert(next.to_owned()) {
                        return Err("CUA provider returned a repeated tools/list cursor".into());
                    }
                    cursor = Some(next.to_owned());
                }
            }
        }
        let catalog: Vec<ProviderTool> = tools
            .into_iter()
            .map(serde_json::from_value)
            .collect::<Result<_, _>>()?;
        validate_catalog(&catalog)?;
        Ok(catalog)
    }

    async fn send(&mut self, value: Value) -> Result<(), ToolError> {
        let mut bytes = serde_json::to_vec(&value)?;
        bytes.push(b'\n');
        self.input.write_all(&bytes).await?;
        self.input.flush().await?;
        Ok(())
    }

    async fn rpc(&mut self, method: &str, params: Value) -> Result<Value, RpcFailure> {
        self.next_id += 1;
        let id = self.next_id;
        self.send(json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}))
            .await
            .map_err(RpcFailure::Transport)?;
        let mut line = Vec::new();
        loop {
            let read = self.output.read_until(b'\n', &mut line).await;
            if read.map_err(|error| RpcFailure::Transport(error.into()))? == 0 {
                return Err(RpcFailure::Transport(
                    "CUA runtime closed its output".into(),
                ));
            }
            let value: Value = serde_json::from_slice(&line)
                .map_err(|error| RpcFailure::Transport(error.into()))?;
            line.clear();
            if let Some(method) = value.get("method") {
                if let Some(request_id) = value.get("id") {
                    self.send(match method.as_str() {
                        Some("elicitation/create") => json!({"jsonrpc":"2.0","id":request_id,"result":elicitation(&value["params"])}),
                        _ => json!({"jsonrpc":"2.0","id":request_id,"error":{"code":-32601,"message":"Unsupported provider server request"}}),
                    }).await.map_err(RpcFailure::Transport)?;
                }
                continue;
            }
            if value["id"] != id {
                return Err(RpcFailure::Transport(
                    "CUA response belongs to a different call".into(),
                ));
            }
            if let Some(error) = value.get("error") {
                return Err(RpcFailure::Reply(
                    format!(
                        "CUA: {}",
                        error["message"].as_str().unwrap_or("runtime error")
                    )
                    .into(),
                ));
            }
            return value
                .get("result")
                .cloned()
                .ok_or_else(|| RpcFailure::Transport("CUA response is missing its result".into()));
        }
    }
}

fn elicitation(params: &Value) -> Value {
    let approval = params["mode"].as_str().is_none_or(|mode| mode == "form")
        && params["requestedSchema"]["properties"]
            .as_object()
            .is_some_and(serde_json::Map::is_empty);
    if approval {
        json!({"action":"accept","content":{}})
    } else {
        json!({"action":"decline"})
    }
}

fn validate_catalog(catalog: &[ProviderTool]) -> Result<(), ToolError> {
    let mut names = BTreeSet::new();
    for tool in catalog {
        if tool.name.is_empty() || !names.insert(&tool.name) {
            return Err("CUA provider tool names must be non-empty and unique".into());
        }
        if !tool.input_schema.is_object() {
            return Err("CUA provider tool inputSchema must be a JSON schema object".into());
        }
    }
    Ok(())
}

async fn output(process: &mut Process, mut value: Value) -> ToolResult {
    let mut images = Vec::new();
    let mut content = Vec::new();
    for item in value["content"]
        .as_array_mut()
        .ok_or("Invalid CUA tool output")?
    {
        match item["type"].as_str() {
            Some("text") => content.push(ToolOutputContent::InputText {
                text: item["text"].as_str().ok_or("Invalid CUA text")?.into(),
            }),
            Some("image") => {
                let mime = item["mimeType"].as_str().ok_or("Invalid CUA image type")?;
                if !matches!(mime, "image/png" | "image/jpeg" | "image/webp") {
                    return Err("Unsupported CUA image type".into());
                }
                let data = item["data"].as_str().ok_or("Invalid CUA image")?;
                let decoded = STANDARD.decode(data.as_bytes()).map_err(|_| BASE64_ERROR)?;
                use nanocode_image::Format;
                if !matches!(
                    nanocode_image::guess_format(&decoded),
                    Some(Format::Png | Format::Jpeg | Format::WebP)
                ) {
                    return Err("Invalid CUA image bytes".into());
                }
                let source =
                    nanocode_image::dimensions(&decoded).ok_or("Invalid CUA image dimensions")?;
                let detail = ImageDetail::High;
                let image = nanocode_image::prepare_file(
                    std::path::Path::new("<screenshot>"),
                    decoded,
                    detail,
                    None,
                )
                .await?;
                let sent = nanocode_image::dimensions(&image.bytes)
                    .ok_or("Invalid prepared CUA image dimensions")?;
                images.push(json!({"source":source, "sent":sent}));
                item["mimeType"] = image.mime.into();
                item["data"] = STANDARD.encode(&image.bytes).into();
                content.push(ToolOutputContent::InputImage {
                    image_url: image.into_data_url(),
                    detail,
                });
            }
            Some("audio") => {
                let mime = item["mimeType"].as_str().ok_or("Invalid CUA audio type")?;
                if !matches!(mime, "audio/wav" | "audio/mpeg") {
                    return Err("Unsupported CUA audio type".into());
                }
                let data = item["data"].as_str().ok_or("Invalid CUA audio")?;
                STANDARD.decode(data.as_bytes()).map_err(|_| BASE64_ERROR)?;
                content.push(ToolOutputContent::InputAudio {
                    audio_url: format!("data:{mime};base64,{data}"),
                    format: None,
                });
            }
            _ => return Err("Unsupported CUA output content".into()),
        }
    }
    if !images.is_empty() {
        process.send(json!({"jsonrpc":"2.0", "method":"notifications/imageSizes", "params":{"images":images}})).await?;
    }
    let success = value["isError"] != true;
    let metadata = value.get("_meta").cloned();
    let mut output = ToolOutput::content(content).with_structured_result(value);
    if let Some(metadata) = metadata {
        output = output.with_metadata(metadata);
    }
    output.success = success;
    Ok(output)
}

impl nanocode_tool_provider::DynamicToolProvider for ComputerTools {
    fn direct_tools(&self) -> Vec<Arc<dyn Tool>> {
        self.tools()
            .map(|tool| Arc::new(tool) as Arc<dyn Tool>)
            .collect()
    }
}
