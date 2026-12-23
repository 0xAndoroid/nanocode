use crate::{Engine, LocalFiles, NAMES, WebSearch};
use nanocode_http::layer::origin::{self, Origin};
use nanocode_process_contracts::{FileHost, ShellExecutor};
use nanocode_tool_contracts::Tool;
use nanocode_tool_host::embedded::HostFuture;
use nanocode_tool_host::{
    CodeModeToolPolicy, FileAccess, SessionEnvironment, ToolContext, ToolDefinition, ToolInput,
    ToolOutput, ToolResult, Tools, ToolsBuildError, WorkspaceToolRouting,
};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;

pub const HOST_TOOLS: [&str; 5] = [
    "read_file",
    "write_file",
    "edit_file",
    "run_command",
    "manage_task",
];

pub fn host_tools(
    workspace: PathBuf,
    app_data: PathBuf,
    files: Arc<dyn FileHost>,
    shell: Arc<dyn ShellExecutor>,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<Tools, ToolsBuildError> {
    let engine = Engine::new(
        shell,
        files,
        workspace,
        app_data,
        None,
        Arc::clone(&context),
    );
    let settings = &context.settings;
    let search = settings
        .web_search_command
        .as_ref()
        .filter(|command| !command.is_empty())
        .map(|_| "search_web");
    build(&engine, settings, HOST_TOOLS.into_iter().chain(search))
}

pub fn default_tools(
    workspace: PathBuf,
    app_data: PathBuf,
    shell: Arc<dyn ShellExecutor>,
    hand_search: Option<bool>,
    web: Arc<dyn WebSearch>,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<Tools, ToolsBuildError> {
    let search =
        hand_search.unwrap_or_else(|| context.settings.web_search_command.as_deref() != Some(&[]));
    let settings = &context.settings;
    let engine = Engine::new(
        shell,
        Arc::new(LocalFiles),
        workspace,
        app_data,
        Some(web),
        Arc::clone(&context),
    );
    build(
        &engine,
        settings,
        NAMES
            .into_iter()
            .filter(|name| search || *name != "search_web"),
    )
}

fn build(
    engine: &Engine,
    settings: &nanocode_home::SessionSettings,
    names: impl IntoIterator<Item = &'static str>,
) -> Result<Tools, ToolsBuildError> {
    let mut builder = Tools::builder().without_defaults();
    for name in names {
        if matches!(name, "manage_task" | "schedule")
            && settings.disable_background_tasks_tool == Some(true)
        {
            continue;
        }
        let declaration = crate::session_declaration(name, settings.shell_commands);
        builder = builder.tool(AgyTool::new(name, declaration, engine.clone(), settings)?);
    }
    Ok(builder
        .build()?
        .with_code_mode_policy(Arc::new(Notices(engine.clone()))))
}

struct AgyTool {
    brain_owned: bool,
    name: &'static str,
    definition: ToolDefinition,
    engine: Engine,
}

impl AgyTool {
    fn new(
        name: &'static str,
        declaration: Option<&'static str>,
        engine: Engine,
        settings: &nanocode_home::SessionSettings,
    ) -> Result<Self, ToolsBuildError> {
        let unreadable = |reason: String| {
            ToolsBuildError::HostInitialization(format!(
                "the pinned declaration of {name:?} {reason}"
            ))
        };
        let raw = declaration.ok_or_else(|| unreadable("is missing".to_owned()))?;
        let parsed: Value = serde_json::from_str(raw)
            .map_err(|error| unreadable(format!("is invalid: {error}")))?;
        let description = parsed["description"].as_str().unwrap_or_default();
        Ok(Self {
            brain_owned: name == "search_web"
                && settings.python_only == Some(true)
                && settings.web_search_command.is_none(),
            name,
            definition: ToolDefinition::function(
                name,
                description,
                normalize_schema(parsed["parameters"].clone()),
            ),
            engine,
        })
    }
}

impl Tool for AgyTool {
    fn brain_owned(&self) -> bool {
        self.brain_owned
    }

    fn definition(&self) -> ToolDefinition {
        self.definition.clone()
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        input: ToolInput,
        context: ToolContext<'life1>,
    ) -> HostFuture<'async_trait, ToolResult>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let args: Value = input.decode_json()?;
            let session = context.session_id();
            let environment = SessionEnvironment::new(session, context.root_session_id());
            #[cfg(not(target_family = "wasm"))]
            let environment =
                if self.name == "run_command" && self.engine.tracks_foreground(session) {
                    environment.with_origin(context.call_id(), context.turn_id())
                } else {
                    environment
                };
            let scope = Origin {
                context: context
                    .host_context()
                    .map(Arc::from)
                    .or_else(origin::current),
                session: Some(Arc::from(session)),
            };
            let output = scope
                .scope(self.engine.run_with_content(&environment, self.name, &args))
                .await
                .unwrap_or_else(ToolOutput::error);
            Ok(output)
        })
    }
}

struct Notices(Engine);

impl CodeModeToolPolicy for Notices {
    fn workspace_routing(&self, name: &str) -> Option<WorkspaceToolRouting> {
        match name {
            "run_command" | "manage_task" => Some(WorkspaceToolRouting::Shell),
            "read_file" | "write_file" | "edit_file" => Some(WorkspaceToolRouting::File),
            _ => None,
        }
    }

    fn file_access(&self, name: &str, input: &Value) -> Vec<FileAccess> {
        let Some(path) = input.get("Path").and_then(Value::as_str) else {
            return Vec::new();
        };
        let path = path.to_owned();
        match name {
            "read_file" => vec![FileAccess::Read(path)],
            "write_file" | "edit_file" => vec![FileAccess::Write(path)],
            _ => Vec::new(),
        }
    }

    fn session_notices(&self, session_id: &str) -> Vec<String> {
        let notices = self.0.take_notices(session_id);
        match crate::sim::mutated(crate::sim::Mutation::NoticesDropped) {
            true => Vec::new(),
            false => notices,
        }
    }

    fn session_busy(&self, session_id: &str) -> bool {
        self.0.busy(session_id)
    }

    fn session_notice<'a>(&'a self, session_id: &'a str) -> HostFuture<'a, ()> {
        Box::pin(self.0.noticed(session_id))
    }

    fn close_session<'a>(&'a self, session_id: &'a str) -> HostFuture<'a, ()> {
        Box::pin(self.0.close(session_id))
    }
}

pub fn normalize_schema(value: Value) -> Value {
    let Value::Object(mut map) = value else {
        return value;
    };
    if let Some(Value::String(kind)) = map.get_mut("type") {
        *kind = kind.to_ascii_lowercase();
    }
    for keyword in ["minLength", "maxLength", "minItems", "maxItems"] {
        if let Some(Value::String(text)) = map.get(keyword)
            && let Ok(number) = text.parse::<u64>()
        {
            map.insert(keyword.to_owned(), json!(number));
        }
    }
    if let Some(Value::Object(properties)) = map.get_mut("properties") {
        for property in properties.values_mut() {
            let taken = std::mem::replace(property, Value::Null);
            *property = normalize_schema(taken);
        }
    }
    if let Some(items) = map.get_mut("items") {
        let taken = std::mem::replace(items, Value::Null);
        *items = normalize_schema(taken);
    }
    Value::Object(map)
}
