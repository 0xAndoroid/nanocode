use crate::{ComputerConfig, DesktopMode, DesktopTool, browser, browser_socket};
use nanocode_executor::process::{Child, ChildStdin, ChildStdout, Command};
use nanocode_io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use nanocode_sync::{Actor, Atom};
use nanocode_tool_contracts::{
    ToolContext, ToolDefinition, ToolError, ToolInput, ToolResult, json_schema,
};
use nanocode_types::ImageDetail;
use serde_json::{Value, json};
use std::{collections::BTreeMap, env, path::PathBuf, process::Stdio, sync::Arc, time::Duration};

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
const INTERRUPTED: &str = "Browser call interrupted. The outcome is unknown. Use mcp__cua_repl__js_reset and inspect the page before continuing.";

#[derive(Clone)]
pub(crate) struct Browsers {
    script: PathBuf,
    directory: PathBuf,
    sessions: Arc<Atom<BTreeMap<String, Actor<Kernel>>>>,
}

impl Browsers {
    pub(crate) fn detect(config: &ComputerConfig) -> Option<Self> {
        if config.mode != DesktopMode::Interactive || config.policy.is_some() {
            return None;
        }
        let home = PathBuf::from(env::var_os("HOME")?);
        let state = env::var_os("NANOCODE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".nanocode"));
        let script = browser::provider(&state.join("browser"));
        script.is_file().then(|| Self {
            script,
            directory: browser::host_dir(&browser_socket(&home)),
            sessions: Arc::default(),
        })
    }

    pub(crate) fn tools(&self) -> [BrowserTool; 2] {
        [Action::Js, Action::Reset].map(|action| BrowserTool {
            action,
            browsers: self.clone(),
        })
    }

    fn session(&self, id: &str) -> Result<Actor<Kernel>, ToolError> {
        if id.is_empty() {
            return Err("Browser control requires a session id".into());
        }
        if let Some(actor) = self.sessions.read(|all| all.get(id).cloned()) {
            return Ok(actor);
        }
        let actor = Actor::spawn(Kernel::New)?;
        Ok(self.sessions.update(|all| {
            all.entry(id.to_owned())
                .or_insert_with(|| actor.clone())
                .clone()
        }))
    }
}

#[derive(Clone, Copy)]
enum Action {
    Js,
    Reset,
}

#[derive(Clone)]
pub(crate) struct BrowserTool {
    action: Action,
    browsers: Browsers,
}

impl BrowserTool {
    pub(crate) fn definition(&self) -> ToolDefinition {
        match self.action {
            Action::Js => ToolDefinition::function(
                "mcp__cua_repl__js",
                concat!(
                    "Control the user's Chromium browser through the nanocode extension in background ",
                    "tabs grouped per session. Use this for browser work without taking desktop focus. ",
                    "Persistent local Node.js with top-level await. Start with await cua.getState() or ",
                    "let tab = await cua.createBrowserTab('brave', url, {sessionName: 'Research'}). ",
                    "Use tab.playwright.domSnapshot(), tab.playwright.getByRole(), tab.getScreenshot(), ",
                    "and nodeRepl.write(value). Only claim existing tabs when needed via ",
                    "let browser = await cua.getBrowser() and browser.user.claimTab(id). ",
                    "New tabs close at turn end unless marked with await tab.markHandoff() ",
                    "or await tab.markDeliverable()."
                ),
                json_schema!({
                    "type":"object", "required":["code"],
                    "properties":{
                        "code":{"type":"string","minLength":1},
                        "timeout_ms":{"type":"integer","minimum":1,"description":"Defaults to 30000 ms"},
                        "title":{"type":"string"}
                    }
                }),
            ),
            Action::Reset => ToolDefinition::function(
                "mcp__cua_repl__js_reset",
                "Discard this session's browser JavaScript bindings or recover after an interrupted call.",
                json_schema!({"type":"object","properties":{}}),
            ),
        }
    }

    pub(crate) async fn execute(&self, input: ToolInput, context: ToolContext<'_>) -> ToolResult {
        let args = input.decode_json::<Value>()?;
        let name = match self.action {
            Action::Js => {
                if args["code"]
                    .as_str()
                    .is_none_or(|code| code.trim().is_empty())
                {
                    return Err("Expected non-empty browser JavaScript".into());
                }
                "js"
            }
            Action::Reset => "js_reset",
        };
        let timeout = match args.get("timeout_ms") {
            Some(value) => Duration::from_millis(
                value
                    .as_u64()
                    .filter(|ms| *ms > 0)
                    .ok_or("Expected a positive timeout_ms")?,
            ),
            None => DEFAULT_TIMEOUT,
        };
        let session = context.session_id();
        let turn = context
            .turn_id()
            .ok_or("Browser control requires a turn id")?;
        let request = json!({"identity":{"session":session,"turn":turn},"name":name,"args":args});
        let script = self.browsers.script.clone();
        let directory = self.browsers.directory.clone();
        self.browsers
            .session(session)?
            .run(move |kernel| {
                Box::pin(async move {
                    if matches!(kernel, Kernel::Interrupted) && name != "js_reset" {
                        return Err(INTERRUPTED.into());
                    }
                    if !matches!(kernel, Kernel::Running(_)) {
                        *kernel = Kernel::Running(Provider::start(script, directory)?);
                    }
                    kernel.invoke(request, timeout).await
                })
            })
            .await?
    }

    pub(crate) async fn end_turn(&self, session: &str, turn: &str) -> Result<(), ToolError> {
        if !matches!(self.action, Action::Js) {
            return Ok(());
        }
        let Some(actor) = self.browsers.sessions.read(|all| all.get(session).cloned()) else {
            return Ok(());
        };
        let request = json!({"identity":{"session":session,"turn":turn},"name":"turn_ended"});
        actor
            .run(move |kernel| {
                Box::pin(async move {
                    if matches!(kernel, Kernel::Running(_))
                        && !kernel.invoke(request, DEFAULT_TIMEOUT).await?.success
                    {
                        return Err(ToolError::from("Browser cleanup failed"));
                    }
                    Ok(())
                })
            })
            .await?
    }
}

enum Kernel {
    New,
    Running(Provider),
    Interrupted,
}

impl Kernel {
    async fn invoke(&mut self, request: Value, timeout: Duration) -> ToolResult {
        let Self::Running(mut provider) = std::mem::replace(self, Self::Interrupted) else {
            return Err(INTERRUPTED.into());
        };
        let reply = nanocode_platform::timeout(timeout, provider.call(request))
            .await
            .map_err(|error| format!("{error}. {INTERRUPTED}"))?
            .map_err(|error| format!("{error}. {INTERRUPTED}"))?;
        *self = Self::Running(provider);
        Ok(DesktopTool::convert_result(&reply, ImageDetail::Original))
    }
}

struct Provider {
    _child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Provider {
    fn start(script: PathBuf, directory: PathBuf) -> Result<Self, ToolError> {
        let mut command =
            Command::new(env::var_os("CUA_REPL_NODE").unwrap_or_else(|| "node".into()));
        command.env_clear();
        for name in ["HOME", "PATH", "TMPDIR", "LANG", "CUA_REPL_BROWSER_WAIT_MS"] {
            if let Some(value) = env::var_os(name) {
                command.env(name, value);
            }
        }
        let mut child = command
            .arg("--expose-internals")
            .arg(script)
            .env("CUA_REPL_BROWSER_DIR", directory)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|error| {
                format!(
                    "Cannot start browser CUA. Install Node.js 22+ or set CUA_REPL_NODE. {error}"
                )
            })?;
        Ok(Self {
            input: child.stdin.take().ok_or("Missing browser stdin")?,
            output: BufReader::new(child.stdout.take().ok_or("Missing browser stdout")?),
            _child: child,
        })
    }

    async fn call(&mut self, request: Value) -> Result<Value, ToolError> {
        let mut bytes = serde_json::to_vec(&request)?;
        bytes.push(b'\n');
        self.input.write_all(&bytes).await?;
        self.input.flush().await?;
        let mut line = Vec::new();
        if self.output.read_until(b'\n', &mut line).await? == 0 {
            return Err("Browser provider closed its output".into());
        }
        Ok(serde_json::from_slice(&line)?)
    }
}
