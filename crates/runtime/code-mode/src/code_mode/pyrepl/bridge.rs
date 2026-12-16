use crate::{
    CodeModeToolset, ToolContext, ToolOutputBody, ToolOutputContent,
    code_mode::CellGuard,
    code_mode_description::{normalize_python_identifier, python_tool_alias},
    embedded::{CodeModeObserver, CodeModeUpdate, NestedToolCall, OwnedToolContext},
};
use nanocode_executor::UnixStream;
use nanocode_io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use serde_json::{Value, json};
use std::{collections::HashMap, sync::Arc, time::Duration};

pub(super) const BOOTSTRAP_PY: &str = r#"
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

    def list(self, /):
        return self._rpc({"op": "list"}).get("tools", [])

    def call(self, name, /, *args, **kwargs):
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

    def __getattr__(self, name, /):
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

#[derive(Default)]
pub(super) struct Policy {
    pub(super) concurrent: Option<usize>,
    pub(super) guard: Option<CellGuard>,
    sequence: u64,
    calls: HashMap<String, u64>,
    refused: usize,
    failures: usize,
    stalled_since: Option<nanocode_platform::Instant>,
    pub(super) stopped: Option<&'static str>,
}

impl Policy {
    pub(super) fn new(concurrent: Option<usize>, guard: Option<CellGuard>) -> Self {
        Self {
            concurrent,
            guard,
            ..Self::default()
        }
    }
    fn admit(&mut self, name: &str) -> Result<(), &'static str> {
        if self.concurrent == Some(0) {
            return Err("nested calls are disabled");
        }
        if let Some(guard) = self.guard {
            let count = self.calls.entry(name.to_owned()).or_default();
            if *count >= guard.calls_per_tool {
                self.refused += 1;
                let message = "nested call limit for this tool exceeded";
                if self.refused >= guard.refused_before_stop {
                    self.stopped = Some(message);
                }
                return Err(message);
            }
            *count += 1;
        }
        self.sequence += 1;
        Ok(())
    }

    pub(super) fn completed(&mut self, call: &NestedToolCall) {
        let Some(guard) = self.guard else {
            return;
        };
        if call.success {
            self.failures = 0;
            self.stalled_since = None;
        } else {
            self.failures += 1;
            if self.failures >= guard.failing_streak {
                self.stalled_since
                    .get_or_insert_with(nanocode_platform::now);
            }
        }
    }

    pub(super) fn remaining(&self) -> Option<Duration> {
        Some(
            self.guard?
                .failing_stall
                .saturating_sub(nanocode_platform::elapsed(self.stalled_since?)),
        )
    }
}

pub(super) struct BridgeCatalog {
    entries: Vec<Value>,
    lookup: HashMap<String, String>,
}

impl BridgeCatalog {
    pub(super) fn from_toolset(toolset: &dyn CodeModeToolset) -> Self {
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

pub(super) struct InFlightOutcome {
    pub(super) stream: UnixStream,
    pub(super) response_line: Vec<u8>,
    pub(super) call: NestedToolCall,
    pub(super) attachments: Vec<ToolOutputContent>,
}

pub(super) async fn handle_bridge_connection(
    stream: UnixStream,
    catalog: &BridgeCatalog,
    tools: Arc<dyn CodeModeToolset>,
    context: Arc<OwnedToolContext>,
    parent_started: nanocode_platform::Instant,
    policy: &mut Policy,
    observer: &mut dyn CodeModeObserver,
) -> Option<nanocode_sync::future::BoxFuture<'static, InFlightOutcome>> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    match reader.read_line(&mut line).await {
        Ok(0) | Err(_) => return None,
        Ok(_) => {}
    }
    let mut stream = reader.into_inner();
    let request: Value = match serde_json::from_str(&line) {
        Ok(value) => value,
        Err(error) => {
            let reply = json!({"ok": false, "error": format!("invalid bridge JSON: {error}")});
            let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
            let _ = stream.shutdown().await;
            return None;
        }
    };

    let op = request.get("op").and_then(Value::as_str).unwrap_or("call");

    if op == "exec_check" {
        let command = request.get("command").and_then(Value::as_str);
        let cwd = request
            .get("cwd")
            .and_then(Value::as_str)
            .map(std::path::Path::new);
        let result = match (command, cwd) {
            (Some(command), Some(cwd))
                if cwd.is_absolute() && nanocode_process::SessionScope::current().is_some() =>
            {
                nanocode_process::pre_tool_hook::check(command, cwd).await
            }
            _ => Err("exec_check requires a scoped command and absolute cwd".to_owned()),
        };
        let reply = match result {
            Ok(()) => json!({"ok": true}),
            Err(error) => json!({"ok": false, "error": error}),
        };
        let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
        let _ = stream.shutdown().await;
        return None;
    }

    if op == "list" {
        let reply = json!({
            "ok": true,
            "tools": catalog.entries,
        });
        let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
        let _ = stream.shutdown().await;
        return None;
    }

    if op != "call" {
        let reply = json!({"ok": false, "error": format!("unsupported bridge op: {op}")});
        let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
        let _ = stream.shutdown().await;
        return None;
    }

    let Some(requested_name) = request.get("tool").and_then(Value::as_str) else {
        let reply = json!({"ok": false, "error": "bridge request missing string `tool`"});
        let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
        let _ = stream.shutdown().await;
        return None;
    };

    let canonical_name = catalog.resolve(requested_name);
    let arguments = request
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    if let Err(error) = policy.admit(&canonical_name) {
        let reply = json!({"ok":false,"error":error});
        let _ = stream.write_all(format!("{reply}\n").as_bytes()).await;
        let _ = stream.shutdown().await;
        return None;
    }
    let call_id = format!("{}/code-{}", context.call_id, policy.sequence);
    let started_after_ns =
        u64::try_from(nanocode_platform::elapsed(parent_started).as_nanos()).unwrap_or(u64::MAX);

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

        let mut output = tools
            .execute_nested(&canonical_name, arguments.clone(), nested_ctx)
            .await;
        let duration_ns =
            u64::try_from(nanocode_platform::elapsed(call_started).as_nanos()).unwrap_or(u64::MAX);

        let mut structured = output.take_structured_result();
        let forward_files = matches!(output.output, ToolOutputBody::Content(_))
            && output
                .metadata
                .as_deref()
                .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok())
                .is_some_and(|meta| meta["forward_file_attachments"] == true);
        let (text_output, attachments) =
            extract_body_text_and_attachments(&output.output, forward_files);
        let reply = if output.success {
            json!({
                "ok": true,
                "success": true,
                "output": text_output,
                "structured_result": structured,
            })
        } else {
            json!({
                "ok": true,
                "success": false,
                "error": text_output,
                "output": text_output,
                "structured_result": structured,
            })
        };

        output.project_event_fields(&mut structured);
        let nested_call = NestedToolCall {
            call_id,
            name: canonical_name,
            input: arguments,
            structured_result: structured,
            output: match output.event_text {
                Some(text) => ToolOutputBody::Text(text),
                None if forward_files => ToolOutputBody::Text(text_output),
                None => output.output,
            },
            metadata: output.metadata,
            success: output.success,
            started_after_ns,
            duration_ns,
            settled_after_script: false,
        };

        InFlightOutcome {
            stream,
            response_line: format!("{reply}\n").into_bytes(),
            call: nested_call,
            attachments,
        }
    };

    Some(Box::pin(fut))
}

fn extract_body_text_and_attachments(
    body: &ToolOutputBody,
    forward_files: bool,
) -> (String, Vec<ToolOutputContent>) {
    match body {
        ToolOutputBody::Text(text) => (text.clone(), Vec::new()),
        ToolOutputBody::Content(items) => {
            let mut texts = Vec::new();
            let mut attachments = Vec::new();
            for item in items {
                match item {
                    ToolOutputContent::InputText { text } => texts.push(text.as_str()),
                    ToolOutputContent::InputImage { .. }
                    | ToolOutputContent::InputImageFile { .. } => attachments.push(item.clone()),
                    ToolOutputContent::InputFile { .. } if forward_files => {
                        attachments.push(item.clone());
                    }
                    ToolOutputContent::InputFile { .. }
                    | ToolOutputContent::InputAudio { .. }
                    | ToolOutputContent::EncryptedContent { .. } => {}
                }
            }
            (texts.join("\n"), attachments)
        }
    }
}
