use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use nanocode_agent_core::{
    TurnUsage,
    events::{
        AgentEvent, AgentEventData, AgentEventKind, AssistantEvent, ModelEvent, ReasoningEvent,
    },
    input::{Prompt, UserInput},
    session::{ToolOutcome, TranscriptItem},
};
use serde_json::{Value, json};

use crate::{
    acp::{
        cards::{
            build_edit_content, failed_edit_title, parent_cell_id, script_card_content, text_block,
            tool_kind, tool_locations, unwrap_transcript_arguments, unwrap_transcript_result,
        },
        protocol::{
            ContentBlock, Cost, EmbeddedResourceBody, PromptCapabilities, RpcError, SessionUpdate,
            ToolCallContent, ToolCallStatus, ToolCallUpdate, ToolKind, UsageUpdate,
        },
    },
    tool_display::{
        CodeStatus, ToolCategory, cell_id_argument, describe_tool_in, extract_code,
        extract_text_from_value, parse_tool_outcome, resolve_path, script_title,
    },
};

const CURSOR_PREFIX: &str = "acp-offset:";
const NANO_USD_PER_USD: f64 = 1_000_000_000.0;
const MS_PER_SECOND: u64 = 1_000;
const SECONDS_PER_DAY: u64 = 86_400;
const SECONDS_PER_HOUR: u64 = 3_600;
const SECONDS_PER_MINUTE: u64 = 60;

pub fn prompt_from_blocks(
    blocks: &[ContentBlock],
    capabilities: &PromptCapabilities,
) -> Result<Prompt, RpcError> {
    if blocks.is_empty() {
        return Err(RpcError::invalid_params(
            "prompt must contain at least one content block",
        ));
    }
    let mut parts = Vec::with_capacity(blocks.len());
    for block in blocks {
        match block {
            ContentBlock::Text { text } => {
                parts.push(UserInput::Text { text: text.clone() });
            }
            ContentBlock::Image {
                data, mime_type, ..
            } => {
                if !capabilities.image {
                    return Err(RpcError::invalid_params(
                        "image prompt blocks are not supported by this agent",
                    ));
                }
                if data.trim().is_empty() || mime_type.trim().is_empty() {
                    return Err(RpcError::invalid_params(
                        "image content block requires non-empty data and mimeType",
                    ));
                }
                parts.push(UserInput::Image {
                    image_url: format!("data:{mime_type};base64,{data}"),
                    detail: None,
                });
            }
            ContentBlock::Audio { .. } => {
                return Err(RpcError::invalid_params(
                    "audio prompt blocks are not supported by this agent",
                ));
            }
            ContentBlock::Resource { resource } => {
                if !capabilities.embedded_context {
                    return Err(RpcError::invalid_params(
                        "embedded resource blocks are not supported by this agent",
                    ));
                }
                match &resource.body {
                    EmbeddedResourceBody::Text { text } => {
                        parts.push(UserInput::Text {
                            text: format!(
                                "<resource uri=\"{}\">\n{}\n</resource>",
                                resource.uri, text
                            ),
                        });
                    }
                    EmbeddedResourceBody::Blob { blob } => {
                        let mime = resource.mime_type.as_deref().unwrap_or_default();
                        if mime.starts_with("image/")
                            && capabilities.image
                            && !blob.trim().is_empty()
                        {
                            parts.push(UserInput::Image {
                                image_url: format!("data:{mime};base64,{blob}"),
                                detail: None,
                            });
                        } else {
                            return Err(RpcError::invalid_params(format!(
                                "unsupported binary embedded resource mimeType: {mime}"
                            )));
                        }
                    }
                }
            }
            ContentBlock::ResourceLink {
                uri,
                name,
                title,
                description,
                ..
            } => {
                let mut line = format!("[resource: {name}]({uri})");
                if let Some(title) = title.as_deref().filter(|value| !value.trim().is_empty()) {
                    line.push_str(" - ");
                    line.push_str(title);
                }
                if let Some(description) = description
                    .as_deref()
                    .filter(|value| !value.trim().is_empty())
                {
                    line.push_str(": ");
                    line.push_str(description);
                }
                parts.push(UserInput::Text { text: line });
            }
        }
    }
    let prompt = match parts.as_slice() {
        [UserInput::Text { text }] => Prompt::new(text.clone()),
        _ => Prompt::content(parts),
    };
    prompt
        .validate()
        .map_err(|error| RpcError::invalid_params(error.to_string()))?;
    Ok(prompt)
}

#[must_use]
pub fn classify_tool_kind(name: &str) -> ToolKind {
    let cat = describe_tool_in(name, &Value::Null, Some(Path::new("/")), &BTreeMap::new()).category;
    if cat != ToolCategory::Other {
        return tool_kind(cat);
    }
    let lower = name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "read" | "read_file" | "view_file" | "cat" | "ls" | "list_dir"
    ) || lower.starts_with("read_")
    {
        ToolKind::Read
    } else if matches!(
        lower.as_str(),
        "edit" | "write" | "write_file" | "multiedit" | "notebookedit" | "apply_patch"
    ) || lower.starts_with("write_")
        || lower.starts_with("edit_")
    {
        ToolKind::Edit
    } else if lower.contains("delete") || lower.contains("remove") {
        ToolKind::Delete
    } else if lower.contains("move") || lower.contains("rename") {
        ToolKind::Move
    } else if matches!(lower.as_str(), "glob" | "grep" | "find" | "search" | "rg")
        || lower.contains("search")
        || lower.contains("find")
    {
        ToolKind::Search
    } else if matches!(
        lower.as_str(),
        "bash" | "shell" | "exec" | "exec_command" | "wait" | "run_command"
    ) {
        ToolKind::Execute
    } else if lower.contains("fetch") || lower.contains("web") || lower.contains("http") {
        ToolKind::Fetch
    } else if lower.contains("think") || lower.contains("plan") {
        ToolKind::Think
    } else {
        ToolKind::Other
    }
}

struct PendingCell {
    name: String,
    code: String,
    output: String,
    has_nested: bool,
}
struct Deferred {
    name: String,
    origin: Option<String>,
    session_id: Option<i64>,
    args: Value,
    raw_input: Option<Value>,
}
struct ActiveTool {
    name: String,
    title: String,
    args: Value,
    is_command: bool,
    is_edit: bool,
    terminal: bool,
    streamed: bool,
}
struct ActiveShell {
    call_id: String,
    terminal: bool,
    accumulated: String,
}

#[derive(Default)]
pub struct TurnStreamMapper {
    cwd: PathBuf,
    terminal_output: bool,
    streamed_messages: BTreeSet<String>,
    message_calls: BTreeMap<String, u32>,
    last_context_tokens: Option<u64>,
    agent_roles: BTreeMap<String, String>,
    pending_cells: BTreeMap<String, PendingCell>,
    yielded_cells: BTreeMap<String, String>,
    pending_deferred: BTreeMap<String, Deferred>,
    active_tools: BTreeMap<String, ActiveTool>,
    shell_sessions: BTreeMap<i64, ActiveShell>,
}

impl TurnStreamMapper {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_context(cwd: &Path, terminal_output: bool) -> Self {
        Self {
            cwd: cwd.to_path_buf(),
            terminal_output,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn for_replay(cwd: &Path, terminal_output: bool) -> Self {
        Self::with_context(cwd, terminal_output)
    }

    pub fn begin_turn(&mut self, terminal_output: bool) {
        self.terminal_output = terminal_output;
        self.streamed_messages.clear();
        self.message_calls.clear();
        self.last_context_tokens = None;
        self.pending_cells.clear();
        self.yielded_cells.clear();
        self.pending_deferred.clear();
        self.active_tools.clear();
    }

    #[must_use]
    pub const fn last_context_tokens(&self) -> Option<u64> {
        self.last_context_tokens
    }

    pub fn map_event(&mut self, event: &AgentEvent) -> Vec<SessionUpdate> {
        if matches!(
            event.kind,
            AgentEventKind::ModelAttemptRetrying
                | AgentEventKind::ToolCall
                | AgentEventKind::ToolNotification
                | AgentEventKind::ToolResult
        ) {
            let Ok(p) = serde_json::from_str::<Value>(event.payload.get()) else {
                return Vec::new();
            };
            return match event.kind {
                AgentEventKind::ModelAttemptRetrying => {
                    if let Some(n) = p["model_call_index"].as_u64() {
                        let call = u32::try_from(n).unwrap_or(u32::MAX);
                        self.message_calls.retain(|k, o| {
                            if *o == call {
                                self.streamed_messages.remove(k);
                                false
                            } else {
                                true
                            }
                        });
                    }
                    Vec::new()
                }
                AgentEventKind::ToolCall => {
                    let Some(id) = p["call_id"].as_str() else {
                        return Vec::new();
                    };
                    let raw = p.get("arguments");
                    self.on_tool_call(
                        id.into(),
                        p["tool"].as_str().unwrap_or_default().into(),
                        decode_args(raw),
                        raw.cloned(),
                        p["parent_call_id"].as_str().map(str::to_owned),
                    )
                }
                AgentEventKind::ToolNotification => {
                    let Some(id) = p["call_id"].as_str() else {
                        return Vec::new();
                    };
                    let data = p["text"]
                        .as_str()
                        .or_else(|| p["data"].as_str())
                        .unwrap_or_default();
                    if data.is_empty() {
                        return Vec::new();
                    }
                    let Some(active) = self.active_tools.get_mut(id) else {
                        return Vec::new();
                    };
                    active.streamed = true;
                    if active.is_command && active.terminal {
                        return vec![term_out(id, data)];
                    }
                    vec![upd(
                        id,
                        ToolCallStatus::InProgress,
                        Some(vec![text_block(data.into())]),
                        None,
                    )]
                }
                AgentEventKind::ToolResult => {
                    let Some(id) = p["call_id"].as_str() else {
                        return Vec::new();
                    };
                    let raw = p
                        .get("result")
                        .map(extract_text_from_value)
                        .unwrap_or_default();
                    let structured = p.get("structured_result").unwrap_or(&Value::Null);
                    self.on_tool_result(
                        id,
                        p["tool"].as_str().unwrap_or_default(),
                        &raw,
                        structured,
                        p["status"].as_str() != Some("completed"),
                    )
                }
                _ => Vec::new(),
            };
        }
        let Ok(data) = event.data() else {
            return Vec::new();
        };
        match data {
            AgentEventData::Assistant(AssistantEvent::Delta(delta)) if !delta.text.is_empty() => {
                let key = message_key(delta.item_id.as_deref(), delta.model_call_index);
                self.message_calls
                    .entry(key.clone())
                    .or_insert(delta.model_call_index);
                self.streamed_messages.insert(key);
                vec![SessionUpdate::AgentMessageChunk {
                    content: ContentBlock::Text { text: delta.text },
                }]
            }
            AgentEventData::Assistant(AssistantEvent::Message(message))
                if !message.text.is_empty() =>
            {
                let key = message_key(message.item_id.as_deref(), message.model_call_index);
                if self.streamed_messages.contains(&key) {
                    return Vec::new();
                }
                self.message_calls
                    .entry(key.clone())
                    .or_insert(message.model_call_index);
                self.streamed_messages.insert(key);
                vec![SessionUpdate::AgentMessageChunk {
                    content: ContentBlock::Text { text: message.text },
                }]
            }
            AgentEventData::Reasoning(ReasoningEvent::SummaryDelta(delta))
                if !delta.text.is_empty() =>
            {
                vec![SessionUpdate::AgentThoughtChunk {
                    content: ContentBlock::Text { text: delta.text },
                }]
            }
            AgentEventData::Model(ModelEvent::CallCompleted(completed)) => {
                if let Some(usage) = completed.usage {
                    let tokens = usage.input_tokens.saturating_add(usage.output_tokens);
                    if tokens > 0 {
                        self.last_context_tokens = Some(tokens);
                    }
                }
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    pub fn finish_turn(&mut self, cancelled: bool) -> Vec<SessionUpdate> {
        let mut out = Vec::new();
        for (id, active) in std::mem::take(&mut self.active_tools) {
            out.push(if active.terminal {
                term_exit(&id, ToolCallStatus::Failed, None, None)
            } else {
                upd(&id, ToolCallStatus::Failed, None, None)
            });
        }
        let shell_status = if cancelled {
            ToolCallStatus::Failed
        } else {
            ToolCallStatus::Completed
        };
        for (_, s) in std::mem::take(&mut self.shell_sessions) {
            out.push(finalize_shell(&s, shell_status, None, None));
        }
        for (id, cell) in std::mem::take(&mut self.pending_cells) {
            if !cell.has_nested {
                out.extend(emit_script(
                    &id,
                    &cell,
                    ToolCallStatus::Failed,
                    &cell.output,
                    None,
                ));
            }
        }
        self.yielded_cells.clear();
        self.pending_deferred.clear();
        out
    }

    #[must_use]
    pub fn fallback_final_message(&self, final_message: &str) -> Option<SessionUpdate> {
        (self.streamed_messages.is_empty() && !final_message.is_empty()).then(|| {
            SessionUpdate::AgentMessageChunk {
                content: ContentBlock::Text {
                    text: final_message.to_owned(),
                },
            }
        })
    }

    pub fn replay_items(&mut self, items: &[TranscriptItem]) -> Vec<SessionUpdate> {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            match item {
                TranscriptItem::User(text)
                    if !text.trim().is_empty()
                        && !text.trim_start().starts_with("<turn_aborted>") =>
                {
                    out.push(SessionUpdate::UserMessageChunk {
                        content: ContentBlock::Text { text: text.clone() },
                    });
                }
                TranscriptItem::Assistant(text) if !text.is_empty() => {
                    out.push(SessionUpdate::AgentMessageChunk {
                        content: ContentBlock::Text { text: text.clone() },
                    });
                }
                TranscriptItem::Reasoning(text) if !text.is_empty() => {
                    out.push(SessionUpdate::AgentThoughtChunk {
                        content: ContentBlock::Text { text: text.clone() },
                    });
                }
                TranscriptItem::Tool {
                    call_id,
                    name,
                    arguments,
                    parent_call_id,
                } => {
                    let args = unwrap_transcript_arguments(arguments);
                    let raw = (!args.is_null()).then(|| args.clone());
                    out.extend(self.on_tool_call(
                        call_id.clone(),
                        name.clone(),
                        args,
                        raw,
                        parent_call_id.clone(),
                    ));
                }
                TranscriptItem::ToolResult {
                    call_id,
                    output,
                    outcome,
                } => {
                    let rf = matches!(outcome, ToolOutcome::Failed | ToolOutcome::Unknown);
                    let (raw, structured, failed) = unwrap_transcript_result(output, rf);
                    out.extend(self.on_tool_result(call_id, "", &raw, &structured, failed));
                }
                _ => {}
            }
        }
        out.extend(self.finish_turn(false));
        out
    }

    fn on_tool_call(
        &mut self,
        id: String,
        tool: String,
        args: Value,
        raw_input: Option<Value>,
        parent_hint: Option<String>,
    ) -> Vec<SessionUpdate> {
        if let Some(pid) = parent_cell_id(&id, parent_hint.as_deref()) {
            let origin = self.yielded_cells.get(&pid).cloned().unwrap_or(pid);
            if let Some(cell) = self.pending_cells.get_mut(&origin) {
                cell.has_nested = true;
            }
        }
        if matches!(tool.as_str(), "exec" | "code_mode" | "js") {
            let cell = PendingCell {
                name: tool,
                code: extract_code(&args),
                output: String::new(),
                has_nested: false,
            };
            let leak =
                crate::sim::mutated(crate::sim::Mutation::AcpExposesNestedCodeCell).then(|| {
                    simple_call(
                        &id,
                        script_title(&cell.code),
                        &cell.name,
                        ToolKind::Other,
                        None,
                    )
                });
            self.pending_cells.insert(id, cell);
            return leak.into_iter().collect();
        }
        if matches!(tool.as_str(), "wait" | "write_stdin") {
            let origin = (tool == "wait")
                .then(|| cell_id_argument(&args).and_then(|c| self.yielded_cells.get(&c).cloned()))
                .flatten();
            let session_id = (tool == "write_stdin")
                .then(|| args["session_id"].as_i64())
                .flatten();
            self.pending_deferred.insert(
                id,
                Deferred {
                    name: tool,
                    origin,
                    session_id,
                    args,
                    raw_input,
                },
            );
            return Vec::new();
        }
        let s = describe_tool_in(&tool, &args, Some(&self.cwd), &self.agent_roles);
        let kind = if s.category == ToolCategory::Other {
            classify_tool_kind(&tool)
        } else {
            tool_kind(s.category)
        };
        let term = s.is_command
            && self.terminal_output
            && !crate::sim::mutated(crate::sim::Mutation::AcpDropsCommandTerminalMeta);
        let wd = s
            .workdir
            .as_deref()
            .filter(|d| !d.trim().is_empty())
            .map(|d| resolve_path(&self.cwd, d));
        let cwd = wd.as_deref().unwrap_or(&self.cwd);
        let meta = term.then(
            || json!({ "terminal_info": { "terminal_id": id, "cwd": cwd.display().to_string() } }),
        );
        let content = term.then(|| {
            vec![ToolCallContent::Terminal {
                terminal_id: id.clone(),
            }]
        });
        let locs = tool_locations(&s.files, s.line, &self.cwd);
        self.active_tools.insert(
            id.clone(),
            ActiveTool {
                name: tool.clone(),
                title: s.acp_title.clone(),
                args,
                is_command: s.is_command,
                is_edit: s.is_edit,
                terminal: term,
                streamed: false,
            },
        );
        vec![SessionUpdate::ToolCall {
            tool_call_id: id,
            title: s.acp_title,
            name: Some(tool),
            kind,
            status: ToolCallStatus::InProgress,
            content,
            locations: (!locs.is_empty()).then_some(locs),
            raw_input,
            meta,
        }]
    }

    fn on_tool_result(
        &mut self,
        id: &str,
        hint: &str,
        raw: &str,
        structured: &Value,
        failed: bool,
    ) -> Vec<SessionUpdate> {
        let raw_out = || {
            if structured.is_null() {
                Value::String(raw.to_owned())
            } else {
                structured.clone()
            }
        };
        if let Some(mut cell) = self.pending_cells.remove(id) {
            let parsed = parse_tool_outcome(&cell.name, raw, structured, true);
            append_output(&mut cell.output, &parsed.text);
            if parsed.code_status == Some(CodeStatus::Yielded)
                && let Some(yid) = parsed.yielded_cell_id
            {
                self.yielded_cells.insert(yid, id.into());
                self.pending_cells.insert(id.into(), cell);
                return Vec::new();
            }
            return settle_cell(id, &cell, parsed.code_status, failed, raw_out());
        }
        if let Some(def) = self.pending_deferred.remove(id) {
            return self.finish_deferred(id, def, raw, structured, failed);
        }
        let Some(active) = self.active_tools.remove(id) else {
            let name = if hint.is_empty() { "tool" } else { hint };
            let title = if hint.is_empty() {
                "Tool result".to_owned()
            } else {
                describe_tool_in(hint, &Value::Null, Some(&self.cwd), &self.agent_roles).acp_title
            };
            let st = if failed {
                ToolCallStatus::Failed
            } else {
                ToolCallStatus::Completed
            };
            let content = (!raw.is_empty()).then(|| vec![text_block(raw.into())]);
            return vec![
                simple_call(id, title, name, classify_tool_kind(name), None),
                upd(id, st, content, Some(raw_out())),
            ];
        };
        let name = if active.name.is_empty() {
            hint
        } else {
            active.name.as_str()
        };
        self.record_agent_role(name, &active.args, raw, structured);
        if active.is_command {
            return self.finish_command(id, &active, name, raw, structured, failed);
        }
        if active.is_edit {
            return self.finish_edit(id, &active, name, raw, structured, failed);
        }
        let st = if failed {
            ToolCallStatus::Failed
        } else {
            ToolCallStatus::Completed
        };
        vec![upd(
            id,
            st,
            (!raw.is_empty()).then(|| vec![text_block(raw.into())]),
            Some(raw_out()),
        )]
    }

    fn finish_deferred(
        &mut self,
        id: &str,
        def: Deferred,
        raw: &str,
        structured: &Value,
        failed: bool,
    ) -> Vec<SessionUpdate> {
        let parsed = parse_tool_outcome(&def.name, raw, structured, true);
        let raw_out = if structured.is_null() {
            Value::String(raw.to_owned())
        } else {
            structured.clone()
        };
        if def.name == "wait" {
            if parsed.code_status == Some(CodeStatus::Yielded) {
                if let Some(oid) = def.origin.as_deref()
                    && let Some(cell) = self.pending_cells.get_mut(oid)
                {
                    append_output(&mut cell.output, &parsed.text);
                }
                return Vec::new();
            }
            if let Some(oid) = def.origin.as_deref()
                && let Some(mut cell) = self.pending_cells.remove(oid)
            {
                self.yielded_cells.retain(|_, v| v != oid);
                append_output(&mut cell.output, &parsed.text);
                return settle_cell(oid, &cell, parsed.code_status, failed, raw_out);
            }
            let is_err = failed
                || matches!(
                    parsed.code_status,
                    Some(CodeStatus::Failed | CodeStatus::Cancelled)
                );
            return if is_err || !parsed.text.trim().is_empty() {
                let st = if is_err {
                    ToolCallStatus::Failed
                } else {
                    ToolCallStatus::Completed
                };
                self.emit_deferred(id, def, st, parsed.text, raw_out)
            } else {
                Vec::new()
            };
        }
        if let Some(sid) = def.session_id.or(parsed.session_id)
            && let Some(mut sh) = self.shell_sessions.remove(&sid)
        {
            let mut out = Vec::new();
            if !parsed.text.is_empty() {
                sh.accumulated.push_str(&parsed.text);
                if sh.terminal {
                    out.push(term_out(&sh.call_id, &parsed.text));
                }
            }
            if parsed.exit_code.is_some() || failed {
                out.push(finalize_shell(
                    &sh,
                    cmd_status(parsed.exit_code, failed),
                    parsed.exit_code,
                    Some(raw_out),
                ));
            } else {
                self.shell_sessions.insert(sid, sh);
            }
            return out;
        }
        let is_err = failed || parsed.exit_code.is_some_and(|c| c != 0);
        if is_err || !parsed.text.trim().is_empty() {
            let st = if is_err {
                ToolCallStatus::Failed
            } else {
                ToolCallStatus::Completed
            };
            return self.emit_deferred(id, def, st, parsed.text, raw_out);
        }
        Vec::new()
    }

    fn emit_deferred(
        &self,
        id: &str,
        def: Deferred,
        st: ToolCallStatus,
        text: String,
        raw_out: Value,
    ) -> Vec<SessionUpdate> {
        let title =
            describe_tool_in(&def.name, &def.args, Some(&self.cwd), &self.agent_roles).acp_title;
        vec![
            simple_call(id, title, &def.name, ToolKind::Other, def.raw_input),
            upd(
                id,
                st,
                (!text.is_empty()).then(|| vec![text_block(text)]),
                Some(raw_out),
            ),
        ]
    }

    fn finish_command(
        &mut self,
        id: &str,
        active: &ActiveTool,
        name: &str,
        raw: &str,
        structured: &Value,
        failed: bool,
    ) -> Vec<SessionUpdate> {
        let parsed = parse_tool_outcome(name, raw, structured, true);
        if let Some(sid) = parsed.session_id
            && parsed.exit_code.is_none()
            && !failed
        {
            let out = if active.terminal && !parsed.text.is_empty() && !active.streamed {
                vec![term_out(id, &parsed.text)]
            } else {
                Vec::new()
            };
            self.shell_sessions.insert(
                sid,
                ActiveShell {
                    call_id: id.into(),
                    terminal: active.terminal,
                    accumulated: parsed.text,
                },
            );
            return out;
        }
        let exit_code = parsed
            .exit_code
            .or((!failed && !parsed.background).then_some(0));
        let st = cmd_status(exit_code, failed);
        let raw_out = Some(if structured.is_null() {
            Value::String(raw.to_owned())
        } else {
            structured.clone()
        });
        if active.terminal {
            let mut out = Vec::new();
            if !parsed.text.is_empty() && !active.streamed {
                out.push(term_out(id, &parsed.text));
            }
            out.push(term_exit(id, st, exit_code, raw_out));
            return out;
        }
        vec![upd(
            id,
            st,
            (!parsed.text.is_empty()).then(|| vec![text_block(parsed.text)]),
            raw_out,
        )]
    }

    fn finish_edit(
        &mut self,
        id: &str,
        active: &ActiveTool,
        name: &str,
        raw: &str,
        structured: &Value,
        failed: bool,
    ) -> Vec<SessionUpdate> {
        let raw_out = Some(if structured.is_null() {
            Value::String(raw.to_owned())
        } else {
            structured.clone()
        });
        if failed && !crate::sim::mutated(crate::sim::Mutation::AcpShowsFailedPatchDiff) {
            let clean = raw.trim();
            let content = (!clean.is_empty()).then(|| vec![text_block(clean.into())]);
            return vec![SessionUpdate::ToolCallUpdate {
                update: ToolCallUpdate {
                    tool_call_id: id.into(),
                    title: failed_edit_title(&active.title, clean),
                    status: Some(ToolCallStatus::Failed),
                    content,
                    raw_output: raw_out,
                    ..ToolCallUpdate::default()
                },
            }];
        }
        let items = build_edit_content(name, &active.args, &self.cwd, structured);
        let content = if items.is_empty() {
            (!raw.trim().is_empty()).then(|| vec![text_block(raw.into())])
        } else {
            Some(items)
        };
        vec![upd(
            id,
            if failed {
                ToolCallStatus::Failed
            } else {
                ToolCallStatus::Completed
            },
            content,
            raw_out,
        )]
    }

    fn record_agent_role(&mut self, name: &str, args: &Value, raw: &str, structured: &Value) {
        if name == "close_agent" {
            if let Some(id) = args.get("agent_id").and_then(json_id) {
                self.agent_roles.remove(&id);
            }
            return;
        }
        if name != "spawn_agent" {
            return;
        }
        let Some(role) = args["role"].as_str().filter(|r| !r.trim().is_empty()) else {
            return;
        };
        let id = structured.get("agent_id").and_then(json_id).or_else(|| {
            serde_json::from_str::<Value>(raw)
                .ok()
                .and_then(|v| v.get("agent_id").and_then(json_id))
        });
        if let Some(id) = id {
            self.agent_roles.insert(id, role.into());
        }
    }
}

fn append_output(buf: &mut String, part: &str) {
    if part.is_empty() {
        return;
    }
    if !buf.is_empty() && !buf.ends_with('\n') && !part.starts_with('\n') {
        buf.push('\n');
    }
    buf.push_str(part);
}

fn settle_cell(
    id: &str,
    cell: &PendingCell,
    st: Option<CodeStatus>,
    raw_failed: bool,
    raw_out: Value,
) -> Vec<SessionUpdate> {
    let failed = raw_failed || matches!(st, Some(CodeStatus::Failed | CodeStatus::Cancelled));
    if cell.has_nested
        && !failed
        && !crate::sim::mutated(crate::sim::Mutation::AcpExposesNestedCodeCell)
    {
        return Vec::new();
    }
    emit_script(
        id,
        cell,
        if failed {
            ToolCallStatus::Failed
        } else {
            ToolCallStatus::Completed
        },
        &cell.output,
        Some(raw_out),
    )
}

fn emit_script(
    id: &str,
    cell: &PendingCell,
    status: ToolCallStatus,
    out: &str,
    raw_out: Option<Value>,
) -> Vec<SessionUpdate> {
    let content = script_card_content(&cell.code, out, status == ToolCallStatus::Failed);
    vec![
        simple_call(
            id,
            script_title(&cell.code),
            &cell.name,
            ToolKind::Other,
            None,
        ),
        upd(
            id,
            status,
            (!content.is_empty()).then_some(content),
            raw_out,
        ),
    ]
}

fn simple_call(
    id: &str,
    title: String,
    name: &str,
    kind: ToolKind,
    raw_input: Option<Value>,
) -> SessionUpdate {
    SessionUpdate::ToolCall {
        tool_call_id: id.into(),
        title,
        name: Some(name.into()),
        kind,
        status: ToolCallStatus::InProgress,
        content: None,
        locations: None,
        raw_input,
        meta: None,
    }
}

fn upd(
    id: &str,
    status: ToolCallStatus,
    content: Option<Vec<ToolCallContent>>,
    raw_output: Option<Value>,
) -> SessionUpdate {
    SessionUpdate::ToolCallUpdate {
        update: ToolCallUpdate {
            tool_call_id: id.into(),
            status: Some(status),
            content,
            raw_output,
            ..ToolCallUpdate::default()
        },
    }
}

fn term_out(id: &str, data: &str) -> SessionUpdate {
    SessionUpdate::ToolCallUpdate {
        update: ToolCallUpdate {
            tool_call_id: id.into(),
            meta: Some(json!({ "terminal_output": { "terminal_id": id, "data": data } })),
            ..ToolCallUpdate::default()
        },
    }
}

fn term_exit(
    id: &str,
    status: ToolCallStatus,
    exit_code: Option<i64>,
    raw_output: Option<Value>,
) -> SessionUpdate {
    let meta = Some(
        json!({ "terminal_exit": { "terminal_id": id, "exit_code": exit_code, "signal": Value::Null } }),
    );
    SessionUpdate::ToolCallUpdate {
        update: ToolCallUpdate {
            tool_call_id: id.into(),
            status: Some(status),
            raw_output,
            meta,
            ..ToolCallUpdate::default()
        },
    }
}

fn cmd_status(code: Option<i64>, raw_failed: bool) -> ToolCallStatus {
    let failed = raw_failed || code.is_some_and(|c| c != 0);
    if failed && !crate::sim::mutated(crate::sim::Mutation::AcpMarksNonZeroExitCompleted) {
        ToolCallStatus::Failed
    } else {
        ToolCallStatus::Completed
    }
}

fn finalize_shell(
    sh: &ActiveShell,
    status: ToolCallStatus,
    code: Option<i64>,
    raw_out: Option<Value>,
) -> SessionUpdate {
    if sh.terminal {
        term_exit(&sh.call_id, status, code, raw_out)
    } else {
        upd(
            &sh.call_id,
            status,
            (!sh.accumulated.is_empty()).then(|| vec![text_block(sh.accumulated.clone())]),
            raw_out,
        )
    }
}

fn json_id(v: &Value) -> Option<String> {
    v.as_u64()
        .map(|n| n.to_string())
        .or_else(|| v.as_str().map(str::to_owned))
}

#[must_use]
pub fn usage_meta(usage: &TurnUsage) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("inputTokens".to_owned(), json!(usage.input_tokens()));
    map.insert(
        "cachedInputTokens".to_owned(),
        json!(usage.cached_input_tokens()),
    );
    map.insert(
        "cacheWriteInputTokens".to_owned(),
        json!(usage.cache_write_input_tokens()),
    );
    map.insert("outputTokens".to_owned(), json!(usage.output_tokens()));
    map.insert(
        "reasoningOutputTokens".to_owned(),
        json!(usage.reasoning_output_tokens()),
    );
    map.insert("totalTokens".to_owned(), json!(usage.total_tokens()));
    if let Some(cost) = usage.estimated_cost() {
        let usd = cost.amount().nano_usd() as f64 / NANO_USD_PER_USD;
        map.insert("costUsd".to_owned(), json!(usd));
    }
    json!({ "usage": Value::Object(map) })
}

#[must_use]
pub fn usage_update(
    used_tokens: u64,
    context_window_tokens: u64,
    cumulative_nano_usd: Option<u64>,
) -> Option<SessionUpdate> {
    if context_window_tokens == 0 {
        return None;
    }
    let cost = cumulative_nano_usd.map(|nano| Cost {
        amount: nano as f64 / NANO_USD_PER_USD,
        currency: "USD".to_owned(),
    });
    Some(SessionUpdate::UsageUpdate {
        usage: UsageUpdate {
            used: used_tokens,
            size: context_window_tokens,
            cost,
        },
    })
}

#[must_use]
pub fn replay_transcript(items: &[TranscriptItem]) -> Vec<SessionUpdate> {
    replay_transcript_with(items, Path::new(""), false)
}

#[must_use]
pub fn replay_transcript_with(
    items: &[TranscriptItem],
    cwd: &Path,
    terminal_output: bool,
) -> Vec<SessionUpdate> {
    TurnStreamMapper::for_replay(cwd, terminal_output).replay_items(items)
}

#[must_use]
pub fn encode_cursor(offset: usize) -> String {
    format!("{CURSOR_PREFIX}{offset}")
}

pub fn decode_cursor(cursor: &str) -> Result<usize, RpcError> {
    let rest = cursor
        .strip_prefix(CURSOR_PREFIX)
        .ok_or_else(|| RpcError::invalid_params("invalid session/list cursor"))?;
    rest.parse::<usize>()
        .map_err(|_| RpcError::invalid_params("invalid session/list cursor"))
}

#[must_use]
pub fn format_unix_ms_iso8601(ms: u64) -> String {
    let total_secs = ms / MS_PER_SECOND;
    let days = (total_secs / SECONDS_PER_DAY) as i64;
    let rem = total_secs % SECONDS_PER_DAY;
    let hour = rem / SECONDS_PER_HOUR;
    let minute = (rem % SECONDS_PER_HOUR) / SECONDS_PER_MINUTE;
    let second = rem % SECONDS_PER_MINUTE;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

const fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

fn message_key(item_id: Option<&str>, model_call_index: u32) -> String {
    match item_id {
        Some(id) => id.to_owned(),
        None => format!("call-{model_call_index}"),
    }
}

fn decode_args(raw: Option<&Value>) -> Value {
    match raw {
        Some(Value::String(s)) => {
            serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone()))
        }
        Some(other) => other.clone(),
        None => Value::Null,
    }
}
