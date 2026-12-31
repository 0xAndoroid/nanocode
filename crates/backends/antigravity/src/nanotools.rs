use nanocode_agent_core::events::{AgentEventKind, AgentEventPublisher};
use nanocode_backend_antigravity_client::{InlineData, Json, Part};
use nanocode_backend_antigravity_tools::{READ_FILE_CLAUDE, TRUNCATE_LIMIT, truncate};
use nanocode_tool_host::contract::{ToolOutputBody, ToolOutputContent};
use nanocode_tool_host::embedded::{CodeModeObserver, CodeModeUpdate, OwnedToolContext};
use nanocode_tool_host::runtime::ToolRuntime;
#[cfg(not(target_family = "wasm"))]
use nanocode_tool_host::runtime::{DynamicToolProvider, ToolExposure};
use nanocode_tool_host::{CodeModeToolPolicy, ToolContext, ToolDefinition, ToolInput, Tools};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

const HAND_RETRY: Duration = Duration::from_secs(2);

pub struct NanoTools {
    runtime: ToolRuntime,
    session: String,
    routes: BTreeMap<String, Route>,
    #[cfg(not(target_family = "wasm"))]
    direct_providers: Vec<Arc<dyn DynamicToolProvider>>,
    builtins: BTreeSet<String>,
    policies: Vec<Arc<dyn CodeModeToolPolicy>>,
    hold: Duration,
    pub declarations: Vec<String>,
}

pub struct Notices {
    pub notices: Vec<String>,
    pub busy: bool,
    pub unavailable: bool,
}

pub(crate) struct ToolCallOutput {
    pub(crate) text: String,
    pub(crate) parts: Vec<Part>,
    pub(crate) truncated: bool,
}

impl ToolCallOutput {
    fn error(text: String) -> Self {
        Self {
            text,
            parts: Vec::new(),
            truncated: false,
        }
    }
}

pub(crate) enum RecoveredCall {
    Found(std::result::Result<ToolCallOutput, ToolCallOutput>),
    Unsent,
    Unknown,
}

#[derive(Clone)]
enum Route {
    Function(String),
    Exec,
    Wait,
    Freeform(String),
}

struct Observer<'a> {
    events: &'a AgentEventPublisher,
    parent_call_id: &'a str,
    model_call_index: u64,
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

impl CodeModeObserver for Observer<'_> {
    fn update(&mut self, update: CodeModeUpdate<'_>) {
        match update {
            CodeModeUpdate::NestedCallStarted {
                call_id,
                name,
                input,
            } => {
                let parent = self.parent(call_id);
                crate::driver::emit(
                    self.events,
                    AgentEventKind::ToolCall,
                    json!({
                        "call_id": call_id,
                        "parent_call_id": parent,
                        "tool": name,
                        "arguments": input,
                        "model_call_index": self.model_call_index,
                    }),
                );
            }
            CodeModeUpdate::NestedCallCompleted(call) => {
                let keep_base64 =
                    crate::sim::mutated(crate::sim::Mutation::NestedToolResultBase64Kept);
                let mut payload = json!({
                    "call_id": call.call_id,
                    "tool": call.name,
                    "status": if call.success { "completed" } else { "failed" },
                    "duration_ns": call.duration_ns,
                    "started_after_ns": call.started_after_ns,
                });
                payload["result"] =
                    crate::event_media::tool_output_body_value(&call.output, !keep_base64);
                if !crate::sim::mutated(crate::sim::Mutation::NestedResultUnparented) {
                    payload["parent_call_id"] = json!(self.parent(&call.call_id));
                }
                if !call.structured_result.is_null() {
                    payload["structured_result"] = match keep_base64 {
                        true => call.structured_result.clone(),
                        false => crate::event_media::redacted_value(
                            &call.structured_result,
                            &call.output,
                        ),
                    };
                }
                crate::driver::emit(self.events, AgentEventKind::ToolResult, payload);
            }
            CodeModeUpdate::Notification(notification) => {
                crate::driver::emit(
                    self.events,
                    AgentEventKind::ToolNotification,
                    json!({
                        "call_id": notification.call_id,
                        "text": notification.text,
                    }),
                );
            }
        }
    }
}

enum Builtin {
    Pinned(&'static str),
    Wrapped,
}

fn builtin(
    name: &str,
    description: &str,
    parameters: &Value,
    claude_read_file: bool,
) -> Option<Builtin> {
    let pinned = nanocode_backend_antigravity_tools::declaration(name)?;
    let parsed: Value = serde_json::from_str(pinned).ok()?;
    if parsed["description"].as_str() != Some(description) {
        return None;
    }
    if crate::tools::normalize_schema(parsed["parameters"].clone()) != *parameters {
        return Some(Builtin::Wrapped);
    }
    Some(Builtin::Pinned(
        match name == "read_file" && claude_read_file {
            true => READ_FILE_CLAUDE.trim_end(),
            false => pinned,
        },
    ))
}

fn inline_cyclic_defs(schema: Value) -> Value {
    let Value::Object(mut root) = schema else {
        return schema;
    };
    let Some(Value::Object(defs)) = root.remove("$defs") else {
        return Value::Object(root);
    };
    expand_defs(Value::Object(root), &defs)
}

enum ExpandFrame {
    Object {
        entries: serde_json::map::IntoIter,
        built: serde_json::Map<String, Value>,
        key: Option<String>,
    },
    Array {
        items: std::vec::IntoIter<Value>,
        built: Vec<Value>,
    },
    PopDef(String),
}

fn expand_defs(root: Value, defs: &serde_json::Map<String, Value>) -> Value {
    let mut visiting: Vec<String> = Vec::new();
    let mut stack: Vec<ExpandFrame> = Vec::new();
    let mut current = root;

    loop {
        match current {
            Value::Object(map) => {
                if let Some(name) = map
                    .get("$ref")
                    .and_then(Value::as_str)
                    .and_then(|reference| reference.strip_prefix("#/$defs/"))
                    .map(str::to_owned)
                    && let Some(target) = defs.get(&name)
                {
                    if visiting.iter().any(|seen| seen == &name) {
                        current = json!({ "type": "object" });
                    } else {
                        visiting.push(name.clone());
                        assert!(visiting.len() <= defs.len());
                        stack.push(ExpandFrame::PopDef(name));
                        current = target.clone();
                        continue;
                    }
                } else {
                    let mut entries = map.into_iter();
                    if let Some((key, value)) = entries.next() {
                        stack.push(ExpandFrame::Object {
                            entries,
                            built: serde_json::Map::new(),
                            key: Some(key),
                        });
                        current = value;
                        continue;
                    }
                    current = Value::Object(serde_json::Map::new());
                }
            }
            Value::Array(items) => {
                let mut items = items.into_iter();
                if let Some(first) = items.next() {
                    stack.push(ExpandFrame::Array {
                        items,
                        built: Vec::new(),
                    });
                    current = first;
                    continue;
                }
                current = Value::Array(Vec::new());
            }
            other => {
                current = other;
            }
        }

        loop {
            match stack.last_mut() {
                None => {
                    assert!(visiting.is_empty());
                    return current;
                }
                Some(ExpandFrame::PopDef(_)) => {
                    let Some(ExpandFrame::PopDef(done)) = stack.pop() else {
                        unreachable!()
                    };
                    let popped = visiting.pop();
                    assert_eq!(popped.as_deref(), Some(done.as_str()));
                }
                Some(ExpandFrame::Object {
                    entries,
                    built,
                    key,
                }) => {
                    let finished_key = key.take().expect("object frame holds its active key");
                    built.insert(finished_key, current);
                    if let Some((next_key, next_value)) = entries.next() {
                        *key = Some(next_key);
                        current = next_value;
                        break;
                    }
                    let Some(ExpandFrame::Object { built, .. }) = stack.pop() else {
                        unreachable!()
                    };
                    current = Value::Object(built);
                }
                Some(ExpandFrame::Array { items, built }) => {
                    built.push(current);
                    if let Some(next_item) = items.next() {
                        current = next_item;
                        break;
                    }
                    let Some(ExpandFrame::Array { built, .. }) = stack.pop() else {
                        unreachable!()
                    };
                    current = Value::Array(built);
                }
            }
        }
    }
}

fn declaration(name: &str, description: &str, schema: Value) -> String {
    let schema = inline_cyclic_defs(schema);
    Json::object([
        ("name", Json::str(name)),
        ("description", Json::str(description)),
        ("parametersJsonSchema", Json::sorted(&schema)),
    ])
    .encode()
}

fn exec_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "JavaScript source to evaluate."},
            "yield_time_ms": {"type": "number", "description": "How long to wait before a script that is still running yields."},
            "max_output_tokens": {"type": "number", "description": "Token budget for this call's direct results."}
        },
        "required": ["code"]
    })
}

impl NanoTools {
    pub fn new(runtime: ToolRuntime, tools: &Tools, session: &str, claude_read_file: bool) -> Self {
        let mut routes = BTreeMap::new();
        let mut builtins = BTreeSet::new();
        let mut builtin_declarations = Vec::new();
        let mut extra_declarations = Vec::new();
        let mut raw_declarations = Vec::new();
        let shuffled = crate::sim::mutated(crate::sim::Mutation::ToolsOrderShuffled);
        let mut add = |name: String, declared: String, route: Route, is_builtin: bool| {
            if routes.contains_key(&name) {
                return;
            }
            if shuffled {
                raw_declarations.push(declared);
            } else if is_builtin {
                builtin_declarations.push(declared);
            } else {
                extra_declarations.push((name.clone(), declared));
            }
            routes.insert(name, route);
        };
        for definition in flatten(runtime.model_specs(session)) {
            match definition {
                ToolDefinition::Function {
                    name,
                    description,
                    parameters,
                    ..
                } => {
                    let schema =
                        serde_json::to_value(&parameters).unwrap_or(json!({"type": "object"}));
                    let found = builtin(&name, &description, &schema, claude_read_file);
                    let is_builtin = found.is_some();
                    if is_builtin {
                        builtins.insert(name.to_string());
                    }
                    let declared = match found {
                        Some(Builtin::Pinned(pinned)) => pinned.to_owned(),
                        Some(Builtin::Wrapped) | None => declaration(&name, &description, schema),
                    };
                    let route = match &*name {
                        "wait" => Route::Wait,
                        _ => Route::Function(name.to_string()),
                    };
                    add(name.to_string(), declared, route, is_builtin);
                }
                ToolDefinition::Custom {
                    name, description, ..
                } => {
                    if &*name == "exec" {
                        let declared = declaration(&name, &description, exec_schema());
                        add(name.to_string(), declared, Route::Exec, false);
                    } else {
                        let declared = declaration(
                            &name,
                            &description,
                            json!({
                                "type": "OBJECT",
                                "properties": {
                                    "input": {
                                        "type": "STRING",
                                        "description": "Raw freeform input for the tool."
                                    }
                                },
                                "required": ["input"]
                            }),
                        );
                        add(
                            name.to_string(),
                            declared,
                            Route::Freeform(name.to_string()),
                            false,
                        );
                    }
                }
                _ => {}
            }
        }
        let declarations = if shuffled {
            raw_declarations
        } else {
            extra_declarations.sort_by(|left, right| left.0.cmp(&right.0));
            builtin_declarations
                .extend(extra_declarations.into_iter().map(|(_, declared)| declared));
            builtin_declarations
        };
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
            builtins,
            policies: tools.code_mode_policies(),
            hold: tools
                .cell_yield()
                .filter(|hold| !hold.is_zero())
                .unwrap_or(nanocode_tool_host::code_mode_spec::DEFAULT_YIELD),
            declarations,
        }
    }

    pub fn handles(&self, name: &str) -> bool {
        self.routes.contains_key(name) || self.provider_handles(name)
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

    pub fn is_code_mode(&self, name: &str) -> bool {
        matches!(self.routes.get(name), Some(Route::Exec | Route::Wait))
    }

    pub(crate) fn has_code_mode(&self) -> bool {
        !crate::sim::mutated(crate::sim::Mutation::CodeModeReminded)
            && matches!(self.routes.get("exec"), Some(Route::Exec))
    }

    pub async fn call(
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
        let mut observer = Observer {
            events,
            parent_call_id: context.call_id(),
            model_call_index,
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
                rendered(execution)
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
                let (text, parts) = body_parts(&output.output);
                let result = ToolCallOutput {
                    text,
                    parts,
                    truncated: false,
                };
                match output.success {
                    true => Ok(result),
                    false => Err(result),
                }
            }
            Route::Wait => {
                let execution = self
                    .runtime
                    .wait_for_code_with_updates(&args.to_string(), context, &mut observer)
                    .await
                    .map_err(|error| ToolCallOutput::error(error.to_string()))?;
                rendered(execution)
            }
            Route::Function(target) => {
                let raw = serde_json::value::to_raw_value(args)
                    .map_err(|error| ToolCallOutput::error(error.to_string()))?;
                let output = self
                    .runtime
                    .execute_tool(&target, ToolInput::Function(raw), context)
                    .await
                    .map_err(|error| ToolCallOutput::error(error.to_string()))?;
                let (text, parts) = body_parts(&output.output);
                let result = ToolCallOutput {
                    text,
                    parts,
                    truncated: false,
                };
                match output.success {
                    true => Ok(result),
                    false => Err(result),
                }
            }
        }
    }
}

impl NanoTools {
    pub fn begin_turn(&self) {
        self.runtime.control().begin_turn();
    }

    pub async fn preempt_turn(&self) {
        self.runtime.control().preempt_turn().await;
    }

    pub fn settle_preempt(&self) {
        self.runtime.control().settle_preempt();
    }

    pub async fn cancel_turn(&self) {
        self.runtime.control().cancel_turn().await;
    }

    pub async fn shutdown(&self) {
        self.runtime.control().cancel().await;
        if !crate::sim::mutated(crate::sim::Mutation::CloseSkipped) {
            self.runtime.close_session(&self.session).await;
        }
    }

    pub fn is_builtin(&self, name: &str) -> bool {
        self.builtins.contains(name)
    }

    pub async fn notices(&self, wait: bool) -> Notices {
        let (mut notices, mut busy) = self.local();
        if wait && notices.is_empty() && busy {
            let waits = self
                .policies
                .iter()
                .map(|policy| policy.session_notice(&self.session))
                .collect::<Vec<_>>();
            nanocode_sync::select! {
                _ = nanocode_sync::future::select_all(waits) => {}
                () = nanocode_platform::sleep(self.hold) => {}
            }
            (notices, busy) = self.local();
        }
        let hold = match wait && notices.is_empty() && !busy {
            true => self.hold,
            false => Duration::ZERO,
        };
        let unavailable = match self.runtime.hand_notices(&self.session, hold).await {
            Ok(hand) => {
                notices.extend(hand.notices);
                busy |= hand.busy;
                false
            }
            Err(_) => {
                if wait {
                    nanocode_platform::sleep(self.hold.min(HAND_RETRY)).await;
                }
                true
            }
        };
        Notices {
            notices,
            busy: busy && !crate::sim::mutated(crate::sim::Mutation::BusyIgnored),
            unavailable,
        }
    }

    fn local(&self) -> (Vec<String>, bool) {
        let notices = self
            .policies
            .iter()
            .flat_map(|policy| policy.session_notices(&self.session))
            .collect();
        let busy = self
            .policies
            .iter()
            .any(|policy| policy.session_busy(&self.session));
        (notices, busy)
    }

    pub async fn abandon(
        &self,
        call_id: &str,
    ) -> std::result::Result<Option<nanocode_tool_host::ToolOutput>, String> {
        self.runtime.abandon(call_id).await
    }

    pub(crate) async fn recover(&self, name: &str, context: ToolContext<'_>) -> RecoveredCall {
        let Some(route) = self.routes.get(name) else {
            return RecoveredCall::Unknown;
        };
        match route {
            Route::Exec | Route::Wait => match self.runtime.recover_code(context).await {
                Ok(Some(execution)) => RecoveredCall::Found(rendered(execution)),
                Err(error)
                    if (error.is_unsent()
                        || crate::sim::mutated(crate::sim::Mutation::UnsentCellAnyOutcome))
                        && !crate::sim::mutated(crate::sim::Mutation::UnsentCellMoved) =>
                {
                    RecoveredCall::Unsent
                }
                Ok(None) if crate::sim::mutated(crate::sim::Mutation::UnsentCellAnyOutcome) => {
                    RecoveredCall::Unsent
                }
                Ok(None) | Err(_) => RecoveredCall::Unknown,
            },
            Route::Function(target) | Route::Freeform(target) => {
                let Some(output) = self.runtime.recover_tool(target, context).await else {
                    return RecoveredCall::Unknown;
                };
                let (text, parts) = body_parts(&output.output);
                let result = ToolCallOutput {
                    text,
                    parts,
                    truncated: false,
                };
                RecoveredCall::Found(match output.success {
                    true => Ok(result),
                    false => Err(result),
                })
            }
        }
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

fn rendered(
    execution: nanocode_tool_host::embedded::CodeModeExecution,
) -> std::result::Result<ToolCallOutput, ToolCallOutput> {
    let (mut body, parts) = body_parts(&execution.output);
    let cut = body.len() > TRUNCATE_LIMIT
        && !crate::sim::mutated(crate::sim::Mutation::CodeOutputUnbounded);
    if cut {
        body = truncate(&body, None);
    }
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
        parts,
        truncated: execution.truncated || cut,
    };
    match execution.success {
        true => Ok(result),
        false => Err(result),
    }
}

pub(crate) fn body_parts(body: &ToolOutputBody) -> (String, Vec<Part>) {
    match body {
        ToolOutputBody::Text(text) => (text.clone(), Vec::new()),
        ToolOutputBody::Content(items) => {
            let mut texts = Vec::new();
            let mut parts = Vec::new();
            for item in items {
                match item {
                    ToolOutputContent::InputText { text } => texts.push(text.clone()),
                    ToolOutputContent::InputImage { image_url, .. } => {
                        if let Some(blob) = nanocode_durability::BlobUrl::parse(image_url) {
                            parts.push(Part::inline_data(blob.media_type(), image_url.clone()));
                        } else if let Some(inline) = InlineData::from_data_url(image_url) {
                            parts.push(Part::inline_data(inline.mime_type, inline.data));
                        } else {
                            texts.push(
                                "[image omitted: Antigravity requires base64 data URLs for tool images]"
                                    .to_owned(),
                            );
                        }
                    }
                    ToolOutputContent::InputFile { file_data, .. } => {
                        if let Some(blob) = nanocode_durability::BlobUrl::parse(file_data) {
                            parts.push(Part::inline_data(blob.media_type(), file_data.clone()));
                        } else if let Some(inline) = InlineData::from_data_url(file_data) {
                            parts.push(Part::inline_data(inline.mime_type, inline.data));
                        } else {
                            texts.push(
                                "[file omitted: Antigravity requires base64 data URLs for tool files]"
                                    .to_owned(),
                            );
                        }
                    }
                    ToolOutputContent::InputImageFile { .. } => texts.push(
                        "[image omitted: Antigravity does not support image file references]"
                            .to_owned(),
                    ),
                    ToolOutputContent::InputAudio { .. } => texts.push(
                        "[audio omitted: Antigravity does not support audio tool output]"
                            .to_owned(),
                    ),
                    ToolOutputContent::EncryptedContent { .. } => texts
                        .push("[encrypted content omitted: unsupported by Antigravity]".to_owned()),
                }
            }
            (texts.join("\n"), parts)
        }
    }
}
