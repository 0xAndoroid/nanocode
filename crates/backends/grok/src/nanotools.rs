use nanocode_agent_core::events::{AgentEventKind, AgentEventPublisher};
use nanocode_backend_grok_client::{ContentPart, GrokToolSpec};
use nanocode_tool_contracts::{ToolOutputBody, ToolOutputContent};
use nanocode_tool_host::embedded::{
    CodeModeExecution, CodeModeObserver, CodeModeUpdate, OwnedToolContext,
};
use nanocode_tool_host::runtime::ToolRuntime;
#[cfg(not(target_family = "wasm"))]
use nanocode_tool_host::runtime::{DynamicToolProvider, ToolExposure};
use nanocode_tool_host::{ToolContext, ToolDefinition, ToolInput, Tools};
use nanocode_types::events::EventPayload;
use serde_json::{Value, json};
use std::collections::BTreeMap;
#[cfg(not(target_family = "wasm"))]
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) struct ToolCallOutput {
    pub(crate) text: String,
    pub(crate) images: Vec<ContentPart>,
    pub(crate) todo_written: bool,
}

impl ToolCallOutput {
    const fn error(text: String) -> Self {
        Self {
            text,
            images: Vec::new(),
            todo_written: false,
        }
    }
}

#[derive(Clone)]
enum Route {
    Exec,
    Wait,
    Freeform(String),
    Function(String),
}

pub(crate) struct NanoTools {
    runtime: ToolRuntime,
    session: String,
    routes: BTreeMap<String, Route>,
    #[cfg(not(target_family = "wasm"))]
    direct_providers: Vec<Arc<dyn DynamicToolProvider>>,
    specs: Vec<GrokToolSpec>,
}

struct Observer<'a> {
    events: &'a AgentEventPublisher,
    parent_call_id: &'a str,
    model_call_index: u64,
    todo_written: &'a AtomicBool,
}

impl<'a> Observer<'a> {
    fn parent<'b>(&self, call_id: &'b str) -> &'b str
    where
        'a: 'b,
    {
        call_id
            .rsplit_once("/code-")
            .map_or(self.parent_call_id, |(parent, _)| parent)
    }
}

fn emit(events: &AgentEventPublisher, kind: AgentEventKind, payload: &Value) {
    if let Ok(encoded) = EventPayload::encode(payload) {
        drop(events.publish_next(kind, encoded));
    }
}

fn redact_media_value(mut root: Value) -> Value {
    let mut stack = vec![&mut root];
    while let Some(current) = stack.pop() {
        match current {
            Value::String(text) => {
                if text.starts_with("data:") && text.contains(";base64,") {
                    *text = "[media data omitted]".to_owned();
                }
            }
            Value::Array(items) => {
                for item in items {
                    stack.push(item);
                }
            }
            Value::Object(map) => {
                for value in map.values_mut() {
                    stack.push(value);
                }
            }
            _ => {}
        }
    }
    root
}

fn redacted_output_value(body: &ToolOutputBody) -> Value {
    match body {
        ToolOutputBody::Text(text) => Value::String(text.clone()),
        ToolOutputBody::Content(items) => {
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ToolOutputContent::InputText { text } => parts.push(text.clone()),
                    ToolOutputContent::InputImage { .. }
                    | ToolOutputContent::InputImageFile { .. } => {
                        parts.push("[image omitted]".to_owned());
                    }
                    ToolOutputContent::InputFile { .. } => {
                        parts.push("[file omitted]".to_owned());
                    }
                    ToolOutputContent::InputAudio { .. } => {
                        parts.push("[audio omitted]".to_owned());
                    }
                    ToolOutputContent::EncryptedContent { .. } => {
                        parts.push("[encrypted content omitted]".to_owned());
                    }
                }
            }
            Value::String(parts.join("\n"))
        }
    }
}

impl CodeModeObserver for Observer<'_> {
    fn update(&mut self, update: CodeModeUpdate<'_>) {
        match update {
            CodeModeUpdate::NestedCallStarted {
                call_id,
                name,
                input,
            } => {
                let parent = self.parent(call_id);
                emit(
                    self.events,
                    AgentEventKind::ToolCall,
                    &json!({
                        "call_id": call_id,
                        "parent_call_id": parent,
                        "tool": name,
                        "arguments": input,
                        "model_call_index": self.model_call_index,
                    }),
                );
            }
            CodeModeUpdate::NestedCallCompleted(call) => {
                if call.name == "todo_write" && call.success {
                    self.todo_written.store(true, Ordering::Release);
                }
                let mut payload = json!({
                    "call_id": call.call_id,
                    "parent_call_id": self.parent(&call.call_id),
                    "tool": call.name,
                    "status": if call.success { "completed" } else { "failed" },
                    "duration_ns": call.duration_ns,
                    "started_after_ns": call.started_after_ns,
                    "result": redacted_output_value(&call.output),
                });
                if !call.structured_result.is_null() {
                    payload["structured_result"] =
                        redact_media_value(call.structured_result.clone());
                }
                emit(self.events, AgentEventKind::ToolResult, &payload);
            }
            CodeModeUpdate::Notification(notification) => {
                emit(
                    self.events,
                    AgentEventKind::ToolNotification,
                    &json!({
                        "call_id": notification.call_id,
                        "text": notification.text,
                    }),
                );
            }
        }
    }
}

fn exec_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "JavaScript source to evaluate."
            },
            "yield_time_ms": {
                "type": "number",
                "description": "How long to wait before a script that is still running yields."
            },
            "max_output_tokens": {
                "type": "number",
                "description": "Token budget for this call's direct results."
            }
        },
        "required": ["code"]
    })
}

fn freeform_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "input": {
                "type": "string",
                "description": "Raw freeform input for the tool."
            }
        },
        "required": ["input"]
    })
}

fn spec_rank(name: &str) -> u8 {
    match name {
        "exec" => 0,
        "wait" => 1,
        _ => 2,
    }
}

fn flatten(definitions: Vec<ToolDefinition>) -> Vec<ToolDefinition> {
    let mut flat = Vec::new();
    for definition in definitions {
        match definition {
            ToolDefinition::Namespace {
                name: namespace,
                tools,
                ..
            } => {
                for mut tool in tools {
                    match &mut tool {
                        ToolDefinition::Function { name, .. }
                        | ToolDefinition::Custom { name, .. } => {
                            *name = format!("{namespace}__{name}").into();
                        }
                        _ => continue,
                    }
                    flat.push(tool);
                }
            }
            ToolDefinition::ToolSearch {
                description,
                parameters,
                ..
            } => {
                flat.push(ToolDefinition::function(
                    "tool_search",
                    description,
                    parameters,
                ));
            }
            definition => flat.push(definition),
        }
    }
    flat
}

impl NanoTools {
    pub(crate) fn new(runtime: ToolRuntime, tools: &Tools, session: &str) -> Self {
        #[cfg(target_family = "wasm")]
        let _ = tools;
        let mut routes = BTreeMap::new();
        let mut specs = Vec::new();
        for definition in flatten(runtime.model_specs(session)) {
            match definition {
                ToolDefinition::Custom {
                    name, description, ..
                } => {
                    let name = name.into_string();
                    if routes.contains_key(&name) {
                        continue;
                    }
                    let (parameters, route) = if name == "exec" {
                        (exec_schema(), Route::Exec)
                    } else {
                        (freeform_schema(), Route::Freeform(name.clone()))
                    };
                    specs.push(GrokToolSpec {
                        name: name.clone(),
                        description: description.as_ref().to_owned(),
                        parameters,
                    });
                    routes.insert(name, route);
                }
                ToolDefinition::Function {
                    name,
                    description,
                    parameters,
                    ..
                } => {
                    let name = name.into_string();
                    if routes.contains_key(&name) {
                        continue;
                    }
                    let parameters = serde_json::to_value(&parameters)
                        .unwrap_or_else(|_| json!({ "type": "object", "properties": {} }));
                    let route = if name == "wait" {
                        Route::Wait
                    } else {
                        Route::Function(name.clone())
                    };
                    specs.push(GrokToolSpec {
                        name: name.clone(),
                        description: description.as_ref().to_owned(),
                        parameters,
                    });
                    routes.insert(name, route);
                }
                _ => {}
            }
        }
        specs.sort_by(|left, right| {
            spec_rank(&left.name)
                .cmp(&spec_rank(&right.name))
                .then_with(|| left.name.cmp(&right.name))
        });
        Self {
            runtime,
            session: session.to_owned(),
            routes,
            #[cfg(not(target_family = "wasm"))]
            direct_providers: if tools.exposure() == ToolExposure::DirectOnly {
                tools.providers().to_vec()
            } else {
                Vec::new()
            },
            specs,
        }
    }

    pub(crate) fn specs(&self) -> &[GrokToolSpec] {
        &self.specs
    }

    #[cfg(not(target_family = "wasm"))]
    fn provider_handles(&self, name: &str) -> bool {
        self.direct_providers
            .iter()
            .any(|provider| provider.contains(name))
    }

    #[cfg(target_family = "wasm")]
    const fn provider_handles(&self, _name: &str) -> bool {
        false
    }

    pub(crate) fn is_cell(&self, name: &str) -> bool {
        matches!(self.routes.get(name), Some(Route::Exec))
    }

    pub(crate) fn begin_turn(&self) {
        self.runtime.control().begin_turn();
    }

    pub(crate) async fn cancel_turn(&self) {
        self.runtime.control().cancel_turn().await;
    }

    pub(crate) async fn shutdown(&self) {
        self.runtime.control().cancel().await;
        self.runtime.close_session(&self.session).await;
    }

    pub(crate) async fn call(
        &self,
        name: &str,
        args: &Value,
        context: ToolContext<'_>,
        events: &AgentEventPublisher,
        model_call_index: u64,
    ) -> std::result::Result<ToolCallOutput, ToolCallOutput> {
        let route = self
            .routes
            .get(name)
            .cloned()
            .or_else(|| {
                self.provider_handles(name)
                    .then(|| Route::Function(name.to_owned()))
            })
            .ok_or_else(|| ToolCallOutput::error(format!("unknown tool {name:?}")))?;
        let todo_written = AtomicBool::new(false);
        let mut observer = Observer {
            events,
            parent_call_id: context.call_id(),
            model_call_index,
            todo_written: &todo_written,
        };
        match route {
            Route::Exec => {
                let Some(source) = args.get("code").and_then(Value::as_str) else {
                    return Err(ToolCallOutput::error(
                        "exec requires a string 'code' argument".to_owned(),
                    ));
                };
                let code = nanocode_tool_host::code_mode::source_with_options(
                    source,
                    args.get("yield_time_ms"),
                    args.get("max_output_tokens"),
                )
                .map_err(ToolCallOutput::error)?;
                let execution = self
                    .runtime
                    .execute_code_owned_with_updates(
                        &code,
                        OwnedToolContext::from_context(context),
                        &mut observer,
                    )
                    .await
                    .map_err(|error| ToolCallOutput::error(error.to_string()))?;
                rendered(execution, todo_written.load(Ordering::Acquire))
            }
            Route::Wait => {
                let execution = self
                    .runtime
                    .wait_for_code_with_updates(&args.to_string(), context, &mut observer)
                    .await
                    .map_err(|error| ToolCallOutput::error(error.to_string()))?;
                rendered(execution, todo_written.load(Ordering::Acquire))
            }
            Route::Freeform(target) => {
                let Some(input) = args.get("input").and_then(Value::as_str) else {
                    return Err(ToolCallOutput::error(format!(
                        "{target} requires a string 'input' argument"
                    )));
                };
                let output = self
                    .runtime
                    .execute_tool(&target, ToolInput::Freeform(input.to_owned()), context)
                    .await
                    .map_err(|error| ToolCallOutput::error(error.to_string()))?;
                let (text, images) = body_parts(&output.output);
                let result = ToolCallOutput {
                    text,
                    images,
                    todo_written: target == "todo_write" && output.success,
                };
                if output.success {
                    Ok(result)
                } else {
                    Err(result)
                }
            }
            Route::Function(target) => {
                let raw = serde_json::value::to_raw_value(args)
                    .map_err(|error| ToolCallOutput::error(error.to_string()))?;
                let output = self
                    .runtime
                    .execute_tool(&target, ToolInput::Function(raw), context)
                    .await
                    .map_err(|error| ToolCallOutput::error(error.to_string()))?;
                let (text, images) = body_parts(&output.output);
                let result = ToolCallOutput {
                    text,
                    images,
                    todo_written: target == "todo_write" && output.success,
                };
                if output.success {
                    Ok(result)
                } else {
                    Err(result)
                }
            }
        }
    }
}

fn rendered(
    execution: CodeModeExecution,
    todo_written: bool,
) -> std::result::Result<ToolCallOutput, ToolCallOutput> {
    let (body, images) = body_parts(&execution.output);
    let text = std::iter::once(body)
        .chain(
            execution
                .notifications
                .into_iter()
                .map(|notification| notification.text),
        )
        .collect::<Vec<_>>()
        .join("\n\n");
    let result = ToolCallOutput {
        text,
        images,
        todo_written,
    };
    if execution.success {
        Ok(result)
    } else {
        Err(result)
    }
}

pub(crate) fn body_parts(body: &ToolOutputBody) -> (String, Vec<ContentPart>) {
    match body {
        ToolOutputBody::Text(text) => (text.clone(), Vec::new()),
        ToolOutputBody::Content(items) => {
            let mut texts = Vec::new();
            let mut images = Vec::new();
            for item in items {
                match item {
                    ToolOutputContent::InputText { text } => texts.push(text.clone()),
                    ToolOutputContent::InputImage { image_url, .. } => {
                        images.push(ContentPart::Image {
                            url: image_url.clone(),
                        });
                    }
                    ToolOutputContent::InputFile {
                        file_data,
                        filename,
                        ..
                    } => {
                        images.push(ContentPart::File {
                            file_data: file_data.clone(),
                            filename: filename.clone(),
                        });
                    }
                    ToolOutputContent::InputImageFile { .. } => {
                        texts.push("[image omitted: unsupported image file reference]".to_owned());
                    }
                    ToolOutputContent::InputAudio { .. } => {
                        texts.push("[audio omitted: unsupported audio tool output]".to_owned());
                    }
                    ToolOutputContent::EncryptedContent { .. } => {
                        texts.push("[encrypted content omitted]".to_owned());
                    }
                }
            }
            (texts.join("\n"), images)
        }
    }
}
