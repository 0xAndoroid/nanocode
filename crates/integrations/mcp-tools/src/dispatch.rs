use std::{
    collections::BTreeMap,
    fmt::Write as _,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode_mcp::{
    CallToolOutcome, CallToolParams,
    protocol::{CLIENT_CAPABILITIES_META_KEY, JsonObject, TASKS_EXTENSION},
};
use nanocode_sync::{Atom, watch};
use nanocode_tool_provider::DynamicToolProvider;
use nanocode_tools::{
    MCP_DISPATCH_TOOL, Tool, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolResult,
};
use nanocode_trace::{Instrument, info_span};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    Hooks, McpBuildError, McpCallEffect, McpCallError, McpControlError, NamedServer,
    catalog::{DEFAULT_SEARCH_LIMIT, SearchIndex, ToolEntry},
    client::{self, Client},
    config::{McpServer, McpToolExposure, McpTransport, StdioEnvironment},
    handle_mcp_task, result_output, tools_list_entry,
};

#[derive(Clone)]
pub struct McpDispatch {
    shared: Arc<Dispatch>,
}

struct Dispatch {
    servers: Arc<[NamedServer]>,
    withheld: BTreeMap<String, String>,
    hooks: Hooks,
    start_wait: Option<Duration>,
    oauth_metadata: Arc<nanocode_mcp_http::oauth::OAuthMetadataCache>,
    phases: Atom<BTreeMap<String, Phase>>,
    changed: watch::Sender<u64>,
    generations: AtomicU64,
    definition: ToolDefinition,
}

#[derive(Clone)]
enum Phase {
    Stopped,
    Starting {
        generation: u64,
        abort: Arc<OnceLock<nanocode_executor::AbortHandle>>,
    },
    Ready(Arc<Running>),
    Failed(String),
}

struct Running {
    client: Client,
    entries: BTreeMap<String, Arc<ToolEntry>>,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    Call {
        tool: String,
        #[serde(default)]
        arguments: Option<Value>,
    },
    Search {
        query: String,
        #[serde(default)]
        server: Option<String>,
        #[serde(default)]
        limit: Option<usize>,
    },
    Describe {
        tool: String,
    },
    List {
        server: String,
    },
}

struct DispatchTool(Arc<Dispatch>);

pub(crate) fn dispatch_server_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains("__")
        && !name.starts_with('_')
        && !name.ends_with('_')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
}

impl McpDispatch {
    pub(crate) fn new(
        servers: BTreeMap<String, McpServer>,
        withheld: BTreeMap<String, String>,
        hooks: Hooks,
        start_wait: Option<Duration>,
    ) -> Result<Self, McpBuildError> {
        if servers.is_empty() && withheld.is_empty() {
            return Err(McpBuildError::Empty);
        }
        for name in servers.keys().chain(withheld.keys()) {
            if !dispatch_server_name(name) {
                return Err(McpBuildError::InvalidName(name.clone()));
            }
        }
        if let Some(name) = servers.keys().find(|name| withheld.contains_key(*name)) {
            return Err(McpBuildError::DuplicateServer(name.clone()));
        }
        let namespaces =
            super::catalog::normalized_server_names(servers.keys().map(String::as_str));
        let mut named = Vec::with_capacity(servers.len());
        for (name, mut config) in servers {
            super::validate_server(&name, &config)?;
            if config.tool_exposure != McpToolExposure::default() {
                return Err(McpBuildError::UnsupportedOption {
                    server: name,
                    option: "tool_exposure",
                });
            }
            if matches!(config.transport, McpTransport::Stdio { .. }) {
                config.environment = StdioEnvironment::Cleared;
            }
            let model_namespace = namespaces
                .get(&name)
                .cloned()
                .ok_or(McpBuildError::EmptyName)?;
            named.push(NamedServer {
                name,
                model_namespace,
                config,
            });
        }
        let definition = dispatch_definition(&named);
        let phases = named
            .iter()
            .map(|server| (server.name.clone(), Phase::Stopped))
            .collect();
        let (changed, _) = watch::channel(0);
        Ok(Self {
            shared: Arc::new(Dispatch {
                servers: named.into(),
                withheld,
                hooks,
                start_wait,
                oauth_metadata: Arc::default(),
                phases: Atom::new(phases),
                changed,
                generations: AtomicU64::new(0),
                definition,
            }),
        })
    }

    pub fn stop(&self, server: Option<&str>) -> Result<Vec<String>, McpControlError> {
        if let Some(name) = server
            && !self.shared.servers.iter().any(|known| known.name == name)
            && !self.shared.withheld.contains_key(name)
        {
            return Err(McpControlError::UnknownServer(name.to_owned()));
        }
        let stopped = self.shared.phases.update(|phases| {
            let mut stopped = Vec::new();
            for (name, phase) in phases.iter_mut() {
                if server.is_some_and(|wanted| wanted != name)
                    || matches!(phase, Phase::Stopped | Phase::Failed(_))
                {
                    continue;
                }
                stopped.push((name.clone(), std::mem::replace(phase, Phase::Stopped)));
            }
            stopped
        });
        for (_, phase) in &stopped {
            match phase {
                Phase::Starting { abort, .. } => {
                    if let Some(abort) = abort.get() {
                        abort.abort();
                    }
                }
                Phase::Ready(running) => running.client.session().close(),
                Phase::Stopped | Phase::Failed(_) => {}
            }
        }
        self.shared.notify();
        Ok(stopped.into_iter().map(|(name, _)| name).collect())
    }

    #[must_use]
    pub fn running(&self) -> Vec<String> {
        self.shared.phases.read(|phases| {
            phases
                .iter()
                .filter(|(_, phase)| matches!(phase, Phase::Starting { .. } | Phase::Ready(_)))
                .map(|(name, _)| name.clone())
                .collect()
        })
    }
}

impl DynamicToolProvider for McpDispatch {
    fn code_mode_tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(DispatchTool(Arc::clone(&self.shared)))]
    }

    fn brain_owned(&self) -> bool {
        true
    }
}

fn dispatch_definition(servers: &[NamedServer]) -> ToolDefinition {
    let mut lines = String::new();
    for server in servers {
        if !lines.is_empty() {
            lines.push('\n');
        }
        let _ = write!(lines, "- `{}`", server.name);
        if let Some(description) = server
            .config
            .description
            .as_deref()
            .and_then(|description| description.lines().next())
            .map(str::trim)
            .filter(|description| !description.is_empty())
        {
            let _ = write!(lines, ": {description}");
        }
    }
    ToolDefinition::function(
        MCP_DISPATCH_TOOL,
        lines,
        json!({
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["call", "search", "describe", "list"]},
                "tool": {"type": "string"},
                "arguments": {"type": "object"},
                "query": {"type": "string"},
                "server": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1}
            },
            "required": ["op"]
        }),
    )
}

impl Dispatch {
    fn notify(&self) {
        self.changed.send_modify(|revision| *revision += 1);
    }

    fn phase(&self, name: &str) -> Phase {
        self.phases
            .read(|phases| phases.get(name).cloned().unwrap_or(Phase::Stopped))
    }

    fn server(&self, name: &str) -> Result<&NamedServer, String> {
        if let Some(reason) = self.withheld.get(name) {
            return Err(withheld(name, reason));
        }
        self.servers
            .iter()
            .find(|server| server.name == name)
            .ok_or_else(|| format!("no MCP server named `{name}` is configured for this session"))
    }

    fn route(&self, tool: &str) -> Result<&NamedServer, String> {
        if let Some(server) = self
            .servers
            .iter()
            .filter(|server| tool.starts_with(&server.model_namespace))
            .max_by_key(|server| server.model_namespace.len())
        {
            return Ok(server);
        }
        if let Some((name, reason)) = self
            .withheld
            .iter()
            .find(|(name, _)| tool.starts_with(&format!("mcp__{name}__")))
        {
            return Err(withheld(name, reason));
        }
        Err(format!(
            "`{tool}` names no MCP server configured for this session"
        ))
    }

    fn start(self: &Arc<Self>, server: &NamedServer) {
        let generation = self.generations.fetch_add(1, Ordering::Relaxed);
        let abort = Arc::new(OnceLock::new());
        let begun = self.phases.update(|phases| {
            let phase = phases.entry(server.name.clone()).or_insert(Phase::Stopped);
            let begin = match phase {
                Phase::Stopped | Phase::Failed(_) => true,
                Phase::Ready(running) => running.client.session().is_closed(),
                Phase::Starting { .. } => false,
            };
            if begin {
                *phase = Phase::Starting {
                    generation,
                    abort: Arc::clone(&abort),
                };
            }
            begin
        });
        if !begun {
            return;
        }
        self.notify();
        let shared = Arc::clone(self);
        let name = server.name.clone();
        let namespace = server.model_namespace.clone();
        let config = server.config.clone();
        let handle = nanocode_platform::spawn_task(async move {
            let span = info_span!(
                target: "nanocode_code_mode",
                parent: None,
                "mcp.server_start",
                otel.kind = "client",
                mcp.server = %name,
                status = nanocode_trace::field::Empty,
            );
            let connected = client::connect(
                &name,
                &config,
                client::ConnectOptions {
                    session: None,
                    oauth_store: None,
                    oauth_metadata: Arc::clone(&shared.oauth_metadata),
                    secrets: shared.hooks.secrets.as_ref(),
                    stderr: shared.hooks.stderr.clone(),
                },
                &span,
            )
            .await;
            span.record(
                "status",
                if connected.is_ok() {
                    "completed"
                } else {
                    "failed"
                },
            );
            let phase = match connected {
                Ok(connected) => {
                    let entries = ToolEntry::new_many(
                        &name,
                        &namespace,
                        connected.tools,
                        Arc::clone(&connected.client),
                        &config,
                    );
                    Phase::Ready(Arc::new(Running {
                        client: connected.client,
                        entries: entries
                            .into_iter()
                            .map(|entry| (entry.canonical_name.clone(), Arc::new(entry)))
                            .collect(),
                    }))
                }
                Err(error) => Phase::Failed(error.message),
            };
            let committed = shared.phases.update(|phases| match phases.get(&name) {
                Some(Phase::Starting {
                    generation: current,
                    ..
                }) if *current == generation => {
                    phases.insert(name.clone(), phase.clone());
                    true
                }
                _ => false,
            });
            if committed {
                shared.notify();
            } else if let Phase::Ready(running) = phase {
                running.client.session().close();
            }
        });
        let _ = abort.set(handle.abort_handle());
    }

    fn fail(&self, server: &NamedServer, running: &Arc<Running>, error: String) {
        let failed = self.phases.update(|phases| match phases.get(&server.name) {
            Some(Phase::Ready(current)) if Arc::ptr_eq(current, running) => {
                phases.insert(server.name.clone(), Phase::Failed(error.clone()));
                true
            }
            _ => false,
        });
        if failed {
            self.notify();
        }
    }

    async fn ready(self: &Arc<Self>, server: &NamedServer) -> Result<Arc<Running>, String> {
        let mut changed = self.changed.subscribe();
        changed.borrow_and_update();
        self.start(server);
        let wait = async {
            loop {
                match self.phase(&server.name) {
                    Phase::Ready(running) if !running.client.session().is_closed() => {
                        return Ok(running);
                    }
                    Phase::Ready(_) => self.start(server),
                    Phase::Failed(error) => {
                        return Err(format!(
                            "MCP server `{}` failed to start: {error}",
                            server.name
                        ));
                    }
                    Phase::Stopped => {
                        return Err(format!(
                            "MCP server `{}` was stopped before it was ready",
                            server.name
                        ));
                    }
                    Phase::Starting { .. } => {}
                }
                if changed.changed().await.is_err() {
                    return Err(format!("MCP server `{}` startup was dropped", server.name));
                }
            }
        };
        match self.start_wait {
            Some(limit) => nanocode_platform::timeout(limit, wait)
                .await
                .unwrap_or_else(|_| Err(still_starting(&server.name))),
            None => wait.await,
        }
    }

    async fn settle(&self, names: &[&str]) {
        let mut changed = self.changed.subscribe();
        let wait = async {
            loop {
                changed.borrow_and_update();
                if !names
                    .iter()
                    .any(|name| matches!(self.phase(name), Phase::Starting { .. }))
                {
                    return;
                }
                if changed.changed().await.is_err() {
                    return;
                }
            }
        };
        match self.start_wait {
            Some(limit) => drop(nanocode_platform::timeout(limit, wait).await),
            None => wait.await,
        }
    }

    async fn call(
        self: &Arc<Self>,
        tool: &str,
        arguments: Option<Value>,
        context: &ToolContext<'_>,
    ) -> ToolOutput {
        let server = match self.route(tool) {
            Ok(server) => server,
            Err(error) => return ToolOutput::error(error),
        };
        let arguments = match arguments {
            None | Some(Value::Null) => JsonObject::new(),
            Some(Value::Object(arguments)) => arguments,
            Some(_) => {
                return ToolOutput::error(format!(
                    "MCP tool `{tool}` takes keyword arguments or one dict"
                ));
            }
        };
        let mut resent = false;
        loop {
            let running = match self.ready(server).await {
                Ok(running) => running,
                Err(error) => return ToolOutput::error(error),
            };
            let Some(entry) = running.entries.get(tool).cloned() else {
                return ToolOutput::error(format!(
                    "MCP server `{}` has no tool `{tool}`",
                    server.name
                ));
            };
            let error = match invoke(&entry, arguments.clone()).await {
                Ok(CallToolOutcome::Complete(result)) => return result_output(&entry, result),
                Ok(CallToolOutcome::Task(task)) => {
                    return handle_mcp_task(&entry, task, entry.timeout, context).await;
                }
                Err(error) => error,
            };
            let session = running.client.session();
            let cause = session
                .close_cause()
                .map_or_else(|| error.to_string(), str::to_owned);
            if session.is_closed() {
                self.fail(server, &running, cause.clone());
            }
            let name = &server.name;
            return ToolOutput::error(match error.effect() {
                McpCallEffect::Unsent if !resent => {
                    resent = true;
                    continue;
                }
                McpCallEffect::Unsent => {
                    format!("MCP server `{name}` never received `{tool}` (sent twice): {error}")
                }
                McpCallEffect::Refused(reason) => format!(
                    "MCP server `{name}` refused `{tool}`: {}",
                    reason.unwrap_or_else(|| error.to_string())
                ),
                McpCallEffect::Unauthorized => {
                    format!("MCP server `{name}` rejected the credentials for `{tool}`: {error}")
                }
                McpCallEffect::Unknown => match error {
                    McpCallError::Timeout(limit) => format!(
                        "MCP server `{name}` did not answer `{tool}` within {:.1} seconds; cancellation was sent and the outcome is unknown, so it was not retried",
                        limit.as_secs_f64()
                    ),
                    _ => format!(
                        "MCP server `{name}` call to `{tool}` failed: {cause}; the outcome is unknown, so it was not retried"
                    ),
                },
            });
        }
    }

    async fn describe(self: &Arc<Self>, tool: &str) -> ToolOutput {
        let server = match self.route(tool) {
            Ok(server) => server,
            Err(error) => return ToolOutput::error(error),
        };
        let running = match self.ready(server).await {
            Ok(running) => running,
            Err(error) => return ToolOutput::error(error),
        };
        let Some(entry) = running.entries.get(tool) else {
            return ToolOutput::error(format!("MCP server `{}` has no tool `{tool}`", server.name));
        };
        let mut described =
            tools_list_entry(&entry.remote_name, &entry.definition, entry.read_only);
        described["name"] = json!(entry.canonical_name);
        described["server"] = json!(server.name);
        described["tool"] = json!(entry.remote_name);
        ToolOutput::json(&described).with_structured_result(described)
    }

    async fn list(self: &Arc<Self>, name: &str) -> ToolOutput {
        let server = match self.server(name) {
            Ok(server) => server,
            Err(error) => return ToolOutput::error(error),
        };
        let running = match self.ready(server).await {
            Ok(running) => running,
            Err(error) => return ToolOutput::error(error),
        };
        let listed = running
            .entries
            .values()
            .map(|entry| {
                json!({
                    "name": entry.canonical_name,
                    "python_name": entry.canonical_name,
                    "server": server.name,
                    "description": entry.definition.description(),
                    "parameters": entry
                        .definition
                        .parameters()
                        .map_or(Value::Null, |schema| schema.as_value().clone()),
                })
            })
            .collect::<Vec<_>>();
        let listed = Value::Array(listed);
        ToolOutput::json(&listed).with_structured_result(listed)
    }

    async fn search(
        self: &Arc<Self>,
        query: &str,
        server: Option<&str>,
        limit: Option<usize>,
    ) -> ToolOutput {
        let query = query.trim();
        if query.is_empty() {
            return ToolOutput::error("MCP search needs a non-empty query");
        }
        let limit = limit.unwrap_or(DEFAULT_SEARCH_LIMIT);
        if limit == 0 {
            return ToolOutput::error("MCP search limit must be greater than zero");
        }
        let servers = match server {
            Some(name) => match self.server(name) {
                Ok(server) => vec![server],
                Err(error) => return ToolOutput::error(error),
            },
            None => self.servers.iter().collect(),
        };
        for server in &servers {
            self.start(server);
        }
        let names = servers
            .iter()
            .map(|server| server.name.as_str())
            .collect::<Vec<_>>();
        self.settle(&names).await;
        let mut entries = Vec::new();
        let mut starting = Vec::new();
        let mut failed = BTreeMap::new();
        for name in names {
            match self.phase(name) {
                Phase::Ready(running) => entries.extend(running.entries.values().cloned()),
                Phase::Starting { .. } => starting.push(name),
                Phase::Failed(error) => {
                    failed.insert(name, error);
                }
                Phase::Stopped => {
                    failed.insert(name, "stopped before it was ready".to_owned());
                }
            }
        }
        let tools = SearchIndex::new(entries)
            .search(query, limit)
            .into_iter()
            .map(|entry| {
                json!({
                    "name": entry.canonical_name,
                    "server": entry.server_name,
                    "description": entry.definition.description(),
                })
            })
            .collect::<Vec<_>>();
        let found = json!({"tools": tools, "starting": starting, "failed": failed});
        ToolOutput::json(&found).with_structured_result(found)
    }
}

async fn invoke(entry: &ToolEntry, arguments: JsonObject) -> Result<CallToolOutcome, McpCallError> {
    entry
        .client
        .refresh_oauth()
        .await
        .map_err(McpCallError::Auth)?;
    let mut params = CallToolParams::new(entry.remote_name.clone()).with_arguments(arguments);
    if entry.client.session().supports_tasks() {
        params.insert_meta(
            CLIENT_CAPABILITIES_META_KEY,
            json!({ "extensions": { TASKS_EXTENSION: {} } }),
        );
    }
    let span = info_span!(
        target: "nanocode_code_mode",
        "mcp.tool_call",
        otel.kind = "client",
        mcp.server = %entry.server_name,
        mcp.tool = %entry.remote_name,
    );
    nanocode_platform::timeout(
        entry.timeout,
        entry.client.call_tool_outcome(params).instrument(span),
    )
    .await
    .map_err(|_| McpCallError::Timeout(entry.timeout))?
}

fn withheld(name: &str, reason: &str) -> String {
    format!("MCP server `{name}` is not available to this session: {reason}")
}

fn still_starting(name: &str) -> String {
    format!("MCP server `{name}` is still starting; startup continues, so retry the call shortly")
}

impl Tool for DispatchTool {
    fn definition(&self) -> ToolDefinition {
        self.0.definition.clone()
    }

    fn brain_owned(&self) -> bool {
        true
    }

    fn supports_parallel_tool_calls(&self) -> bool {
        true
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        input: ToolInput,
        context: ToolContext<'life1>,
    ) -> nanocode_tools::ToolCallFuture<'async_trait, ToolResult>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let output: ToolResult = {
                let request = input.decode_json::<Request>()?;
                Ok(match request {
                    Request::Call { tool, arguments } => {
                        self.0.call(&tool, arguments, &context).await
                    }
                    Request::Search {
                        query,
                        server,
                        limit,
                    } => self.0.search(&query, server.as_deref(), limit).await,
                    Request::Describe { tool } => self.0.describe(&tool).await,
                    Request::List { server } => self.0.list(&server).await,
                })
            };
            output
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::BTreeSet,
        fs,
        io::{BufRead, BufReader},
        path::PathBuf,
        process::{Child, Command, Stdio},
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };

    use nanocode_sync::mpsc;
    use nanocode_tools::{ToolContext, ToolInput, ToolOutput, ToolOutputBody, ToolOutputContent};
    use serde_json::{Value, json, value::RawValue};

    use super::McpDispatch;
    use crate::{
        BearerSource, Mcp, McpBuildError, McpControlError, McpSecrets, McpServer, McpStderrSink,
        McpToolExposure,
    };
    use nanocode_tool_provider::DynamicToolProvider;

    const SECRET: &str = "fixture-secret-7f3a91";

    const STDIO_SERVER: &str = r#"
import json, os, sys
marker = os.environ["MARKER"]
def note(line):
    with open(marker, "a") as file:
        file.write(line + "\n")
note("start")
print("token=" + os.environ.get("FIXTURE_TOKEN", ""), file=sys.stderr, flush=True)
TOOLS = [
    {"name": "echo", "description": "Echo the given text back",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "environment", "description": "Report environment variable names",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "crash", "description": "Exit without answering",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "flood", "description": "Answer with a line over the message limit",
     "inputSchema": {"type": "object", "properties": {}}},
]
def text(value):
    return {"content": [{"type": "text", "text": value}]}
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    method = request["method"]
    params = request.get("params") or {}
    if method == "initialize":
        result = {"protocolVersion": params.get("protocolVersion"), "capabilities": {"tools": {}},
                  "serverInfo": {"name": "fixture", "version": "1"}}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        name = params["name"]
        arguments = params.get("arguments") or {}
        note("call " + name)
        if name == "echo":
            result = text(arguments["text"])
        elif name == "environment":
            result = text(json.dumps({"names": sorted(os.environ),
                                      "token": os.environ.get("FIXTURE_TOKEN") == sys.argv[1]}))
        elif name == "flood":
            sys.stdout.write("x" * (8 * 1024 * 1024 + 2) + "\n")
            sys.stdout.flush()
            continue
        else:
            os._exit(3)
    else:
        reply = {"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32601, "message": method}}
        print(json.dumps(reply), flush=True)
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
"#;

    const HTTP_SERVER: &str = r#"
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
expected = "Bearer " + sys.argv[1]
calls = []
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def empty(self, status):
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()
    def do_GET(self):
        self.empty(405)
    def do_DELETE(self):
        self.empty(200)
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if self.headers.get("Authorization") != expected:
            return self.empty(401)
        request = json.loads(body)
        if "id" not in request:
            return self.empty(202)
        method = request["method"]
        params = request.get("params") or {}
        if method == "initialize":
            result = {"protocolVersion": params.get("protocolVersion"), "capabilities": {"tools": {}},
                      "serverInfo": {"name": "remote", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": [{"name": "echo", "description": "Echo over HTTP",
                                 "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}},
                                {"name": "calls", "description": "Count the calls this server answered",
                                 "inputSchema": {"type": "object", "properties": {}}}]}
        elif method == "tools/call":
            calls.append(params["name"])
            if params["name"] == "calls":
                answer = str(calls.count("echo"))
            else:
                answer = "http:" + params["arguments"]["text"]
            result = {"content": [{"type": "text", "text": answer}]}
        else:
            result = {}
        data = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
print(server.server_address[1], flush=True)
server.serve_forever()
"#;

    struct Secrets;

    impl McpSecrets for Secrets {
        fn resolve<'a>(
            &'a self,
            _server: &'a str,
            name: &'a str,
        ) -> nanocode_sync::future::BoxFuture<'a, Result<String, String>> {
            Box::pin(async move {
                match name {
                    "token" => Ok(SECRET.to_owned()),
                    other => Err(format!("no secret named {other}")),
                }
            })
        }
    }

    #[derive(Default)]
    struct Flaky {
        failures: AtomicUsize,
    }

    impl BearerSource for Flaky {
        fn token<'life0, 'async_trait>(
            &'life0 self,
        ) -> nanocode_sync::future::BoxFuture<'async_trait, Result<String, String>>
        where
            'life0: 'async_trait,
            Self: 'async_trait,
        {
            Box::pin(async move {
                match self
                    .failures
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                        left.checked_sub(1)
                    }) {
                    Ok(_) => Err("token store unavailable".to_owned()),
                    Err(_) => Ok(SECRET.to_owned()),
                }
            })
        }

        fn rejected<'life0, 'life1, 'async_trait>(
            &'life0 self,
            _token: &'life1 str,
        ) -> nanocode_sync::future::BoxFuture<'async_trait, Result<String, String>>
        where
            'life0: 'async_trait,
            'life1: 'async_trait,
            Self: 'async_trait,
        {
            Box::pin(async move { Err("the fixture token never changes".to_owned()) })
        }
    }

    struct Stderr(mpsc::UnboundedSender<(String, String)>);

    impl McpStderrSink for Stderr {
        fn line(&self, server: &str, text: &str) {
            let _ = self.0.send((server.to_owned(), text.to_owned()));
        }
    }

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "nanocode-mcp-dispatch-{name}-{}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("scratch directory");
            fs::write(path.join("server.py"), STDIO_SERVER).expect("fixture server script");
            Self(path)
        }

        fn server(&self, name: &str) -> McpServer {
            McpServer::stdio("python3")
                .arg("-I")
                .arg(self.0.join("server.py").display().to_string())
                .arg(SECRET)
                .env("MARKER", self.0.join(name).display().to_string())
                .secret_env("FIXTURE_TOKEN", "token")
                .description(format!("{name} fixture server"))
        }

        fn notes(&self, name: &str) -> Vec<String> {
            fs::read_to_string(self.0.join(name))
                .map(|text| text.lines().map(str::to_owned).collect())
                .unwrap_or_default()
        }

        fn starts(&self, name: &str) -> usize {
            self.notes(name)
                .iter()
                .filter(|line| *line == "start")
                .count()
        }

        fn calls(&self, name: &str, tool: &str) -> usize {
            let wanted = format!("call {tool}");
            self.notes(name)
                .iter()
                .filter(|line| **line == wanted)
                .count()
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct HttpServer(Child, u16);

    impl HttpServer {
        fn spawn() -> Self {
            let mut child = Command::new("python3")
                .args(["-I", "-c", HTTP_SERVER, SECRET])
                .stdout(Stdio::piped())
                .spawn()
                .expect("spawn HTTP fixture");
            let mut line = String::new();
            BufReader::new(child.stdout.take().expect("fixture stdout"))
                .read_line(&mut line)
                .expect("fixture port");
            let port = line.trim().parse().expect("numeric fixture port");
            Self(child, port)
        }
    }

    impl Drop for HttpServer {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    fn runtime() -> nanocode_executor::Runtime {
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("executor")
    }

    async fn run(dispatch: &McpDispatch, input: Value) -> ToolOutput {
        let tool = dispatch
            .code_mode_tools()
            .pop()
            .expect("the dispatcher exposes one code-mode tool");
        let input = RawValue::from_string(input.to_string()).expect("raw input");
        tool.execute(
            ToolInput::Function(input),
            ToolContext::new("test-model", "session-mcp", "call-mcp", &[], 4096),
        )
        .await
        .expect("dispatcher input decodes")
    }

    fn text(output: &ToolOutput) -> String {
        let body: String = match &output.output {
            ToolOutputBody::Text(text) => text.clone(),
            ToolOutputBody::Content(items) => items
                .iter()
                .filter_map(|item| match item {
                    ToolOutputContent::InputText { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect(),
        };
        match serde_json::from_str::<Value>(&body) {
            Ok(Value::Array(blocks)) => blocks
                .iter()
                .filter_map(|block| block["text"].as_str())
                .collect(),
            _ => body,
        }
    }

    async fn call(dispatch: &McpDispatch, tool: &str, arguments: Value) -> ToolOutput {
        run(
            dispatch,
            json!({"op": "call", "tool": tool, "arguments": arguments}),
        )
        .await
    }

    #[test]
    fn stdio_servers_start_on_first_reference_with_a_cleared_environment_and_resolved_secrets() {
        let scratch = Scratch::new("lazy");
        let (lines, mut stderr) = mpsc::unbounded_channel();
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .server("beta", scratch.server("beta"))
            .withhold("gamma", "the owner has not approved it")
            .secrets(std::sync::Arc::new(Secrets))
            .stderr_sink(std::sync::Arc::new(Stderr(lines)))
            .build_dispatch()
            .expect("dispatcher");
        let description = dispatch.code_mode_tools()[0]
            .definition()
            .description()
            .to_owned();
        assert_eq!(
            description,
            "- `alpha`: alpha fixture server\n- `beta`: beta fixture server"
        );
        assert!(dispatch.running().is_empty());
        runtime().block_on(async {
            let echoed = call(&dispatch, "mcp__alpha__echo", json!({"text": "hello"})).await;
            assert!(echoed.success, "{}", text(&echoed));
            assert_eq!(text(&echoed), "hello");
            assert_eq!(dispatch.running(), ["alpha"]);
            assert_eq!(scratch.starts("alpha"), 1);
            assert!(scratch.notes("beta").is_empty());

            let reported = call(&dispatch, "mcp__alpha__environment", json!({})).await;
            let reported: Value = serde_json::from_str(&text(&reported)).expect("env report");
            assert_eq!(reported["token"], true);
            let mut allowed = BTreeSet::from([
                "FIXTURE_TOKEN",
                "HOME",
                "LANG",
                "LC_CTYPE",
                "MARKER",
                "PATH",
                "TMPDIR",
            ]);
            // CoreFoundation sets this inside the python3 child on macOS; it is
            // not inherited (`env -i /bin/sh` does not see it).
            if cfg!(target_os = "macos") {
                allowed.insert("__CF_USER_TEXT_ENCODING");
            }
            for name in reported["names"].as_array().expect("names") {
                let name = name.as_str().expect("name");
                assert!(allowed.contains(name), "{name} leaked into the server");
            }

            let (server, line) = nanocode_platform::timeout(Duration::from_secs(10), stderr.recv())
                .await
                .expect("stderr line")
                .expect("stderr sink open");
            assert_eq!(server, "alpha");
            assert!(line.starts_with("token="), "{line}");
            assert!(!line.contains(SECRET), "{line}");
        });
    }

    #[test]
    fn withheld_and_unknown_names_are_refused_with_distinct_reasons() {
        let scratch = Scratch::new("refusals");
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .withhold("gamma", "the owner has not approved it")
            .secrets(std::sync::Arc::new(Secrets))
            .build_dispatch()
            .expect("dispatcher");
        runtime().block_on(async {
            let withheld = call(&dispatch, "mcp__gamma__send", json!({})).await;
            assert!(!withheld.success);
            assert_eq!(
                text(&withheld),
                "MCP server `gamma` is not available to this session: the owner has not approved it"
            );
            let listed = run(&dispatch, json!({"op": "list", "server": "gamma"})).await;
            assert_eq!(text(&listed), text(&withheld));

            let unknown = call(&dispatch, "mcp__delta__send", json!({})).await;
            assert!(!unknown.success);
            assert_eq!(
                text(&unknown),
                "`mcp__delta__send` names no MCP server configured for this session"
            );
            assert!(dispatch.running().is_empty());
            assert!(scratch.notes("alpha").is_empty());

            let missing = call(&dispatch, "mcp__alpha__missing", json!({})).await;
            assert_eq!(
                text(&missing),
                "MCP server `alpha` has no tool `mcp__alpha__missing`"
            );
        });
        assert!(matches!(
            dispatch.stop(Some("delta")),
            Err(McpControlError::UnknownServer(name)) if name == "delta"
        ));
    }

    #[test]
    fn stopped_servers_restart_on_their_next_reference() {
        let scratch = Scratch::new("restart");
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .secrets(std::sync::Arc::new(Secrets))
            .build_dispatch()
            .expect("dispatcher");
        runtime().block_on(async {
            assert!(
                call(&dispatch, "mcp__alpha__echo", json!({"text": "one"}))
                    .await
                    .success
            );
            assert_eq!(dispatch.stop(None).expect("stop all"), ["alpha"]);
            assert!(dispatch.running().is_empty());
            assert!(dispatch.stop(Some("alpha")).expect("stop again").is_empty());
            let again = call(&dispatch, "mcp__alpha__echo", json!({"text": "two"})).await;
            assert_eq!(text(&again), "two");
            assert_eq!(scratch.starts("alpha"), 2);
            assert_eq!(scratch.calls("alpha", "echo"), 2);
        });
    }

    #[test]
    fn closed_sessions_restart_before_a_call_and_lost_answers_are_not_replayed() {
        let scratch = Scratch::new("outcomes");
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .secrets(std::sync::Arc::new(Secrets))
            .build_dispatch()
            .expect("dispatcher");
        runtime().block_on(async {
            assert!(
                call(&dispatch, "mcp__alpha__echo", json!({"text": "one"}))
                    .await
                    .success
            );
            let super::Phase::Ready(running) = dispatch.shared.phase("alpha") else {
                panic!("alpha is ready after a call");
            };
            running.client.session().close();
            let resent = call(&dispatch, "mcp__alpha__echo", json!({"text": "two"})).await;
            assert!(resent.success, "{}", text(&resent));
            assert_eq!(text(&resent), "two");
            assert_eq!(scratch.starts("alpha"), 2);
            assert_eq!(scratch.calls("alpha", "echo"), 2);

            let lost = call(&dispatch, "mcp__alpha__crash", json!({})).await;
            assert!(!lost.success);
            assert_eq!(
                text(&lost),
                "MCP server `alpha` call to `mcp__alpha__crash` failed: MCP server closed its output; the outcome is unknown, so it was not retried"
            );
            assert_eq!(scratch.calls("alpha", "crash"), 1);
            assert_eq!(scratch.starts("alpha"), 2);
            assert!(dispatch.running().is_empty());

            let restarted = call(&dispatch, "mcp__alpha__echo", json!({"text": "three"})).await;
            assert_eq!(text(&restarted), "three");
            assert_eq!(scratch.starts("alpha"), 3);
        });
    }

    #[test]
    fn a_slow_start_answers_within_the_start_wait_and_keeps_starting() {
        let scratch = Scratch::new("wait");
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .secrets(std::sync::Arc::new(Secrets))
            .start_wait(Duration::from_millis(1))
            .build_dispatch()
            .expect("dispatcher");
        runtime().block_on(async {
            let early = call(&dispatch, "mcp__alpha__echo", json!({"text": "early"})).await;
            assert!(!early.success);
            assert_eq!(
                text(&early),
                "MCP server `alpha` is still starting; startup continues, so retry the call shortly"
            );
            assert_eq!(dispatch.running(), ["alpha"]);
        });
    }

    #[test]
    fn search_describe_and_list_cover_stdio_and_http_servers() {
        let scratch = Scratch::new("catalog");
        let http = HttpServer::spawn();
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .server(
                "remote",
                McpServer::http(format!("http://127.0.0.1:{}/mcp", http.1))
                    .bearer_secret("token")
                    .description("remote fixture server"),
            )
            .secrets(std::sync::Arc::new(Secrets))
            .build_dispatch()
            .expect("dispatcher");
        runtime().block_on(async {
            let remote = call(&dispatch, "mcp__remote__echo", json!({"text": "over"})).await;
            assert!(remote.success, "{}", text(&remote));
            assert_eq!(text(&remote), "http:over");
            assert_eq!(dispatch.running(), ["remote"]);

            let found = run(&dispatch, json!({"op": "search", "query": "echo"})).await;
            let found = found.structured_result();
            let names = found["tools"]
                .as_array()
                .expect("tools")
                .iter()
                .map(|tool| tool["name"].as_str().expect("name"))
                .collect::<BTreeSet<_>>();
            assert_eq!(
                names,
                BTreeSet::from(["mcp__alpha__echo", "mcp__remote__echo"])
            );
            assert_eq!(found["starting"], json!([]));
            assert_eq!(found["failed"], json!({}));

            let described = run(
                &dispatch,
                json!({"op": "describe", "tool": "mcp__alpha__echo"}),
            )
            .await
            .structured_result();
            assert_eq!(described["server"], "alpha");
            assert_eq!(described["tool"], "echo");
            assert_eq!(
                described["inputSchema"]["properties"]["text"]["type"],
                "string"
            );

            let listed = run(&dispatch, json!({"op": "list", "server": "alpha"}))
                .await
                .structured_result();
            let listed = listed
                .as_array()
                .expect("listed tools")
                .iter()
                .map(|tool| tool["name"].as_str().expect("name"))
                .collect::<BTreeSet<_>>();
            assert_eq!(
                listed,
                BTreeSet::from([
                    "mcp__alpha__crash",
                    "mcp__alpha__echo",
                    "mcp__alpha__environment",
                    "mcp__alpha__flood"
                ])
            );
        });
    }

    #[test]
    fn an_oversized_message_fails_the_server_with_its_cause_until_the_next_reference() {
        let scratch = Scratch::new("oversized");
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .secrets(std::sync::Arc::new(Secrets))
            .build_dispatch()
            .expect("dispatcher");
        runtime().block_on(async {
            let flooded = call(&dispatch, "mcp__alpha__flood", json!({})).await;
            assert!(!flooded.success);
            assert_eq!(
                text(&flooded),
                "MCP server `alpha` call to `mcp__alpha__flood` failed: MCP server sent a message over 8 MiB; the outcome is unknown, so it was not retried"
            );
            assert!(dispatch.running().is_empty());
            let found = run(&dispatch, json!({"op": "search", "query": "echo", "server": "alpha"}))
                .await
                .structured_result();
            assert_eq!(found["failed"], json!({}));
            let again = call(&dispatch, "mcp__alpha__echo", json!({"text": "after"})).await;
            assert_eq!(text(&again), "after");
            assert_eq!(scratch.starts("alpha"), 2);
            assert_eq!(scratch.calls("alpha", "flood"), 1);
        });
    }

    #[test]
    fn an_unsent_call_is_sent_once_more_and_reported_after_its_second_failure() {
        let http = HttpServer::spawn();
        let source = Arc::new(Flaky::default());
        let bearer: Arc<dyn BearerSource> = source.clone();
        let dispatch = Mcp::builder()
            .server(
                "remote",
                McpServer::http(format!("http://127.0.0.1:{}/mcp", http.1)).bearer_source(bearer),
            )
            .build_dispatch()
            .expect("dispatcher");
        runtime().block_on(async {
            let warm = call(&dispatch, "mcp__remote__echo", json!({"text": "warm"})).await;
            assert_eq!(text(&warm), "http:warm");

            source.failures.store(1, Ordering::SeqCst);
            let resent = call(&dispatch, "mcp__remote__echo", json!({"text": "again"})).await;
            assert!(resent.success, "{}", text(&resent));
            assert_eq!(text(&resent), "http:again");

            source.failures.store(2, Ordering::SeqCst);
            let unsent = call(&dispatch, "mcp__remote__echo", json!({"text": "never"})).await;
            assert!(!unsent.success);
            let message = text(&unsent);
            assert!(
                message.starts_with(
                    "MCP server `remote` never received `mcp__remote__echo` (sent twice): "
                ) && message.contains("token store unavailable"),
                "{message}"
            );
            assert_eq!(source.failures.load(Ordering::SeqCst), 0);

            let counted = call(&dispatch, "mcp__remote__calls", json!({})).await;
            assert_eq!(text(&counted), "2");
        });
    }

    #[test]
    fn dispatcher_names_reject_separators_uppercase_and_edge_underscores() {
        for name in ["Alpha", "al__pha", "al-pha", "", "_alpha", "alpha_"] {
            let built = Mcp::builder()
                .server(name, McpServer::stdio("python3"))
                .build_dispatch();
            assert!(
                matches!(built, Err(McpBuildError::InvalidName(ref invalid)) if invalid == name),
                "{name:?} was accepted"
            );
        }
        assert!(
            Mcp::builder()
                .server("al_pha", McpServer::stdio("python3"))
                .build_dispatch()
                .is_ok()
        );
    }

    #[test]
    fn options_a_build_path_would_ignore_are_refused() {
        let refused = |built: Result<(), McpBuildError>| match built {
            Err(McpBuildError::UnsupportedBuildOption { build, option }) => {
                Some(format!("{build}:{option}"))
            }
            Err(McpBuildError::UnsupportedOption { option, .. }) => Some(option.to_owned()),
            _ => None,
        };
        let server = || McpServer::stdio("python3");
        let dispatch = |builder: crate::McpBuilder| builder.build_dispatch().map(drop);
        let build = |builder: crate::McpBuilder| builder.build().map(drop);
        assert_eq!(
            refused(dispatch(Mcp::builder().server("a", server()).on_demand())),
            Some("build_dispatch:on_demand".to_owned())
        );
        assert_eq!(
            refused(dispatch(
                Mcp::builder()
                    .server("a", server())
                    .discovery_timeout(Duration::from_secs(1))
            )),
            Some("build_dispatch:discovery_timeout".to_owned())
        );
        assert_eq!(
            refused(dispatch(Mcp::builder().server(
                "a",
                server().tool_exposure(McpToolExposure::CodeModeOnly)
            ))),
            Some("tool_exposure".to_owned())
        );
        assert_eq!(
            refused(build(
                Mcp::builder().server("a", server()).withhold("b", "no")
            )),
            Some("build:withhold".to_owned())
        );
        assert_eq!(
            refused(build(
                Mcp::builder()
                    .server("a", server())
                    .start_wait(Duration::from_secs(1))
            )),
            Some("build:start_wait".to_owned())
        );
    }
}
