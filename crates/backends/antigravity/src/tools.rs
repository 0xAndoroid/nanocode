use nanocode_backend_antigravity_tools::{Engine, LocalFiles, NAMES, RunOutput, WebSearch};
use nanocode_http::layer::origin::{self, Origin};
use nanocode_process_contracts::{FileHost, ShellExecutor};
use nanocode_tool_contracts::Tool;
use nanocode_tool_host::contract::ToolOutputContent;
use nanocode_tool_host::embedded::HostFuture;
use nanocode_tool_host::{
    CodeModeToolObservation, CodeModeToolPolicy, FileAccess, SessionEnvironment, ToolContext,
    ToolDefinition, ToolInput, ToolOutput, ToolResult, Tools, ToolsBuildError,
    WorkspaceToolRouting,
};
use nanocode_types::ImageDetail;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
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
) -> Result<Tools, ToolsBuildError> {
    let engine = Engine::new(shell, files, workspace, app_data, None);
    build(&engine, HOST_TOOLS)
}

pub(crate) fn default_tools(
    workspace: PathBuf,
    app_data: PathBuf,
    shell: Arc<dyn ShellExecutor>,
    web: Arc<dyn WebSearch>,
) -> Result<Tools, ToolsBuildError> {
    let engine = Engine::new(shell, Arc::new(LocalFiles), workspace, app_data, Some(web));
    build(&engine, NAMES)
}

fn build(
    engine: &Engine,
    names: impl IntoIterator<Item = &'static str>,
) -> Result<Tools, ToolsBuildError> {
    let mut builder = Tools::builder().without_defaults();
    for name in names {
        builder = builder.tool(AgyTool::new(name, engine.clone())?);
    }
    Ok(builder
        .build()?
        .with_code_mode_policy(Arc::new(Notices(engine.clone()))))
}

struct AgyTool {
    name: &'static str,
    definition: ToolDefinition,
    engine: Engine,
}

impl AgyTool {
    fn new(name: &'static str, engine: Engine) -> Result<Self, ToolsBuildError> {
        let unreadable = |reason: String| {
            ToolsBuildError::HostInitialization(format!(
                "the pinned declaration of {name:?} {reason}"
            ))
        };
        let raw = nanocode_backend_antigravity_tools::declaration(name)
            .ok_or_else(|| unreadable("is missing".to_owned()))?;
        let parsed: Value = serde_json::from_str(raw)
            .map_err(|error| unreadable(format!("is invalid: {error}")))?;
        let description = parsed["description"].as_str().unwrap_or_default();
        Ok(Self {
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
            let scope = Origin {
                context: context
                    .host_context()
                    .map(Arc::from)
                    .or_else(origin::current),
                session: Some(Arc::from(session)),
            };
            let output = scope
                .scope(async {
                    let ran = self.engine.run_output(&environment, self.name, &args).await;
                    let path = args.get("Path").and_then(Value::as_str).unwrap_or_default();
                    run_output(Path::new(path), ran)
                })
                .await;
            Ok(output)
        })
    }
}

fn run_output(path: &Path, ran: Result<RunOutput, String>) -> ToolOutput {
    match ran {
        Ok(RunOutput::Text(text)) => ToolOutput::text(text),
        Ok(RunOutput::Image { text, .. })
            if crate::sim::mutated(crate::sim::Mutation::ReadImageDropped) =>
        {
            ToolOutput::text(text)
        }
        Ok(RunOutput::Image { text, mime, bytes }) => image_output(path, text, mime, bytes),
        Ok(RunOutput::Pdf { text, .. })
            if crate::sim::mutated(crate::sim::Mutation::ReadPdfDropped) =>
        {
            ToolOutput::text(text)
        }
        Ok(RunOutput::Pdf { text, bytes }) => pdf_output(path, text, &bytes),
        Err(error) => ToolOutput::error(error),
    }
}

fn pdf_output(path: &Path, text: String, bytes: &[u8]) -> ToolOutput {
    assert!(!bytes.is_empty());
    let file = ToolOutputContent::InputFile {
        file_data: format!(
            "data:application/pdf;base64,{}",
            nanocode_sys::base64::STANDARD.encode(bytes)
        ),
        filename: path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned()),
    };
    let structured = json!({ "content": [&file] });
    ToolOutput::content(vec![ToolOutputContent::InputText { text }, file])
        .with_structured_result(structured)
}

const MAX_IMAGE_DATA_URL_BYTES: usize = if cfg!(target_family = "wasm") {
    2 * 1024 * 1024
} else {
    5 * 1024 * 1024
};

fn data_url_mime(url: &str) -> Option<&str> {
    url.strip_prefix("data:")
        .and_then(|rest| rest.split_once(';'))
        .map(|(mime, _)| mime)
}

fn image_output(path: &Path, text: String, source_mime: &str, bytes: Vec<u8>) -> ToolOutput {
    assert!(!source_mime.is_empty());
    assert!(!bytes.is_empty());
    let prepared =
        match nanocode_tool_host::image::load_for_prompt_data_url(path, bytes, ImageDetail::Auto) {
            Ok(url) => url,
            Err(error) => {
                return ToolOutput::error(format!("Encountered error in tool execution: {error}"));
            }
        };
    let image_url = if prepared.len() <= MAX_IMAGE_DATA_URL_BYTES {
        prepared
    } else {
        match nanocode_tool_host::image::fit_data_url(&prepared, MAX_IMAGE_DATA_URL_BYTES) {
            Ok(url) => url,
            Err(error) => {
                return ToolOutput::error(format!("Encountered error in tool execution: {error}"));
            }
        }
    };
    let text = match data_url_mime(&image_url) {
        Some(final_mime) if final_mime != source_mime => text.replace(
            &format!("Showing binary file of type {source_mime}"),
            &format!("Showing binary file of type {final_mime}"),
        ),
        _ => text,
    };
    let image = ToolOutputContent::InputImage {
        image_url,
        detail: ImageDetail::Auto,
    };
    let structured = json!({ "content": [&image] });
    let output = ToolOutput::content(vec![ToolOutputContent::InputText { text }, image]);
    match crate::sim::mutated(crate::sim::Mutation::ReadImageStructuredDropped) {
        true => output,
        false => output.with_structured_result(structured),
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

    fn append_observation_content(
        &self,
        calls: &[CodeModeToolObservation<'_>],
        content: &mut Vec<ToolOutputContent>,
    ) {
        if !crate::sim::mutated(crate::sim::Mutation::NestedPdfHidden) {
            nanocode_tool_host::append_nested_files(calls, "read_file", content);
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

pub(crate) fn normalize_schema(value: Value) -> Value {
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
