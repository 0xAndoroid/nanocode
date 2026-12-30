use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use nanocode::{
    FunctionHandler, FunctionTool, Tools,
    durability::{SessionStore, SharedStore},
};
use nanocode_agent::configuration::{
    HostServices, NativeDefaults, RuntimeBackend, RuntimeDefaults,
};
use nanocode_agent_core::{Agent, AgentHandle, BackendId, backend::BackendFuture};
use nanocode_code_mode::{MCP_DISPATCH_TOOL, remote::CodeModeExecutors};
use nanocode_tool_host::{
    Tool, ToolContext, ToolsBuildError, embedded::HostFuture, runtime::DynamicToolProvider,
};
use serde_json::{Value, json};

use super::{COMPUTER, PROBE, payload};

#[derive(Clone)]
pub(super) struct Defaults(nanocode::Defaults);

pub(super) struct Services {
    inner: Arc<<nanocode::Defaults as RuntimeDefaults>::Host>,
    calls: Arc<AtomicU64>,
    pool: nanocode_tool_runtime::attachment::RunnerPool,
}

struct CommandHand;

impl nanocode::RemoteTransport for CommandHand {
    fn supports_tool_selection(&self) -> bool {
        true
    }
    fn request<'a>(
        &'a self,
        operation: nanocode::RemoteOperation,
        _: Vec<Arc<dyn Tool>>,
        _: Option<&'a mut dyn nanocode::CodeModeObserver>,
    ) -> HostFuture<'a, Result<Option<nanocode::CodeModeExecution>, nanocode::CodeModeHostError>>
    {
        Box::pin(async move {
            if let nanocode::RemoteOperation::Execute { selected_tools, .. } = operation {
                if selected_tools
                    .as_ref()
                    .is_none_or(|names| names != &["hand_probe"])
                {
                    return Err(nanocode::CodeModeHostError::unsent(format!(
                        "wrong Hand selection: {selected_tools:?}"
                    )));
                }
                return Ok(Some(nanocode::CodeModeExecution {
                    cell: None,
                    output: nanocode_code_mode::ToolOutputBody::Text(String::new()),
                    success: true,
                    nested_calls: Vec::new(),
                    notifications: Vec::new(),
                    truncated: false,
                    provider_media: false,
                }));
            }
            Ok(None)
        })
    }
    fn call(
        &self,
        _: nanocode::RemoteOperation,
    ) -> HostFuture<'_, Result<Value, nanocode::CodeModeHostError>> {
        Box::pin(async {
            Err(nanocode::CodeModeHostError::new(
                "unexpected remote command",
            ))
        })
    }
    fn route_hands(&self, _: Arc<dyn nanocode_code_mode::embedded::HandCalls>) {}
    fn notify(&self, _: nanocode::RemoteOperation) -> Result<(), nanocode::CodeModeHostError> {
        Ok(())
    }
    fn detach_turn(
        &self,
        _: &str,
        _: &mut (dyn FnMut(&str) -> Box<dyn nanocode::CodeModeObserver> + Send),
    ) -> Result<(), nanocode::CodeModeHostError> {
        Ok(())
    }
}

impl Services {
    pub(super) async fn check_hand_selection(&self, id: &str) -> Result<(), String> {
        let host = self
            .pool
            .code_mode_executors()
            .get("sim")
            .ok_or("missing Hand")?;
        let context = ToolContext::new("sim", id, "web-probe", &[], usize::MAX);
        host.execute("pass", context)
            .await
            .map_err(|error| error.to_string())?;
        for name in ["WebSearch", "WebFetch", "web__run", "search_web"] {
            if !matches!(host.call(name, json!({}), context).await, Err(error) if error.is_unsent())
            {
                return Err(format!(
                    "Hand command {name} was not refused before dispatch"
                ));
            }
        }
        Ok(())
    }

    pub(super) fn attach_hand(&self) {
        let hands = self.pool.code_mode_executors();
        let names = [
            "WebSearch",
            "WebFetch",
            "web__run",
            "search_web",
            "hand_probe",
        ];
        let catalog = json!({"type":"catalog", "name":"sim", "workspace":std::env::temp_dir(), "tool_selection":true,
            "capabilities":[nanocode_code_mode::remote::mcp_forwarding_capability()],
            "definitions":names.map(|name| nanocode_tool_host::ToolDefinition::function(name, "Hand command", json!({"type":"object","properties":{}}))) }).to_string();
        let catalog =
            nanocode::RemoteCatalog::decode(&catalog, catalog.len()).expect("command catalog");
        let host = nanocode::RemoteCodeModeHost::new(CommandHand, catalog.definitions.clone())
            .described(&catalog);
        hands
            .register(Arc::from("sim"), Arc::new(host), Some("sim"), true)
            .expect("replacement hand");
        hands.set_default(Some(Arc::from("sim")));
    }

    pub(super) fn calls(&self) -> u64 {
        self.calls.load(Ordering::Acquire)
    }
}

impl RuntimeDefaults for Defaults {
    type Codex = nanocode::CodexHarness;
    type Claude = nanocode::ClaudeHarness;
    type Host = Services;

    fn preferred_backend(existing: &[BackendId]) -> Option<BackendId> {
        nanocode::Defaults::preferred_backend(existing)
    }

    fn default_backends(&self, existing: &[BackendId]) -> Vec<Arc<dyn RuntimeBackend>> {
        self.0.default_backends(existing)
    }

    fn default_store(&self) -> nanocode_durability::Result<SessionStore> {
        self.0.default_store()
    }

    fn new(context: Arc<nanocode_home::SessionContext>) -> Self {
        let mut defaults = nanocode::Defaults::new(context);
        defaults.without_runners();
        Self(defaults)
    }

    fn build(self) -> nanocode_agent_core::Result<Arc<Services>> {
        Ok(Arc::new(Services {
            inner: self.0.build()?,
            calls: Arc::default(),
            pool: nanocode_tool_runtime::attachment::RunnerPool::new(),
        }))
    }

    fn disable_machine_tools(&mut self) {
        self.0.disable_machine_tools();
    }
}

struct Handler(Arc<AtomicU64>);

impl FunctionHandler for Handler {
    fn call<'a>(
        &'a self,
        name: &'a str,
        input: Value,
        _: ToolContext<'a>,
    ) -> HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            match name {
                PROBE => {
                    self.0.fetch_add(1, Ordering::AcqRel);
                    Ok(json!("prior-direct-result"))
                }
                COMPUTER => Ok(json!({"content": [{
                    "type": "input_image",
                    "image_url": crate::steercarry::HELD_IMAGE,
                    "detail": "auto"
                }]})),
                MCP_DISPATCH_TOOL
                    if input
                        == json!({"op":"call", "tool":"mcp__stub__echo", "arguments":{"x":42}}) =>
                {
                    Ok(payload().into())
                }
                _ => Err(format!("unexpected nested call {name}: {input}")),
            }
        })
    }
}

fn tool(name: &str, description: &str, calls: Arc<AtomicU64>) -> FunctionTool {
    FunctionTool::new(
        name,
        description,
        json!({"type":"object","properties":{}}),
        Arc::new(Handler(calls)),
    )
    .with_brain_ownership()
}

struct Dispatch;

impl DynamicToolProvider for Dispatch {
    fn code_mode_tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(tool(
            MCP_DISPATCH_TOOL,
            "- `stub`: stub MCP server",
            Arc::default(),
        ))]
    }

    fn brain_owned(&self) -> bool {
        true
    }
}

impl HostServices for Services {
    fn shared_tools(
        &self,
        remote: bool,
    ) -> BackendFuture<nanocode_agent_core::Result<Vec<Arc<dyn Tool>>>> {
        Box::pin(async move {
            let computer =
                tool(COMPUTER, "Read a screenshot", Arc::default()).content_results(true);
            Ok(if remote {
                Vec::new()
            } else {
                vec![Arc::new(computer) as Arc<dyn Tool>]
            })
        })
    }

    fn prepare_tools(
        &self,
        handle: &AgentHandle,
        tools: Tools,
        store: Option<SharedStore>,
    ) -> Result<Tools, ToolsBuildError> {
        let tools = self.inner.prepare_tools(handle, tools, store)?;
        let builder = tools.into_builder().provider(Dispatch).tool(tool(
            PROBE,
            "Probe direct dispatch",
            Arc::clone(&self.calls),
        ));
        if self.inner.session_context().settings.python_only != Some(true) {
            return builder.build();
        }
        if self
            .pool
            .code_mode_executors()
            .required_executor()
            .is_some()
        {
            return builder
                .code_mode_executors(self.pool.code_mode_executors())
                .build();
        }
        let hands = CodeModeExecutors::new();
        hands.insert("sim", Arc::new(crate::simpython::SimPythonHost::new()));
        hands.set_default(Some(Arc::from("sim")));
        builder.code_mode_executors(hands).build()
    }

    fn session_context(&self) -> Arc<nanocode_home::SessionContext> {
        self.inner.session_context()
    }

    fn process_executors(&self) -> Arc<dyn nanocode_process_contracts::ProcessExecutors> {
        self.inner.process_executors()
    }

    fn runner_routing(&self) -> Option<nanocode_tool_host::attachment::RunnerRouting> {
        self.pool.code_mode_executors().default_executor()?;
        Some(self.pool.clone().into())
    }

    fn process_routes(
        &self,
        store: SharedStore,
    ) -> Arc<dyn nanocode_tool_host::attachment::ProcessRouteStore> {
        self.inner.process_routes(store)
    }

    fn register<'a>(
        &'a self,
        agent: &'a Agent,
        initial: bool,
    ) -> HostFuture<'a, nanocode_agent_core::Result<()>> {
        self.inner.register(agent, initial)
    }

    fn unregister(&self, session_id: &str) {
        self.inner.unregister(session_id);
    }

    fn unavailable(&self) -> Option<String> {
        self.inner.unavailable()
    }

    fn close(&self) {
        self.inner.close();
    }

    fn shutdown(&self) -> BackendFuture<nanocode_agent_core::Result<()>> {
        self.inner.shutdown()
    }
}
