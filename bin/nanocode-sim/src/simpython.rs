use std::{collections::HashMap, sync::Arc, time::Duration};

use nanocode_code_mode::{
    Tool, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolOutputBody, ToolOutputContent,
    code_mode::PythonInput,
    embedded::{
        CodeModeExecution, CodeModeHost, CodeModeHostError, CodeModeObserver, CodeModeUpdate,
        EmbeddedToolMode, HostFuture, NestedToolCall, NestedToolRoute,
    },
};
use nanocode_sync::{Atom, watch};
use nanocode_types_core::tools::ToolReceipt;
use serde_json::Value;

#[derive(Clone)]
struct SessionControl {
    cancel: watch::Sender<u64>,
}

#[derive(Clone)]
pub struct SimPythonHost {
    mode: EmbeddedToolMode,
    controls: Arc<Atom<HashMap<String, SessionControl>>>,
    drop_receipts: bool,
    expose_dispatch: bool,
}

impl SimPythonHost {
    pub fn new() -> Self {
        Self {
            mode: EmbeddedToolMode::Code,
            controls: Arc::default(),
            drop_receipts: false,
            expose_dispatch: false,
        }
    }

    pub fn code_only() -> Self {
        Self {
            mode: EmbeddedToolMode::CodeOnly,
            ..Self::new()
        }
    }

    pub(crate) const fn with_receipt_loss(mut self, drop_receipts: bool) -> Self {
        self.drop_receipts = drop_receipts;
        self
    }

    pub(crate) const fn with_exposed_dispatch(mut self, expose: bool) -> Self {
        self.expose_dispatch = expose;
        self
    }

    fn control(&self, session_id: &str) -> SessionControl {
        if let Some(ctrl) = self
            .controls
            .read(|controls| controls.get(session_id).cloned())
        {
            return ctrl;
        }
        self.controls.update(|controls| {
            controls
                .entry(session_id.to_owned())
                .or_insert_with(|| SessionControl {
                    cancel: watch::channel(0).0,
                })
                .clone()
        })
    }

    fn signal_cancel(&self, session_id: &str) {
        let ctrl = self.control(session_id);
        let next = ctrl.cancel.borrow().wrapping_add(1);
        let _ = ctrl.cancel.send(next);
    }

    async fn run_cell(
        &self,
        source: &str,
        context: ToolContext<'_>,
        tools: Vec<Arc<dyn Tool>>,
        observer: Option<&mut dyn CodeModeObserver>,
    ) -> Result<CodeModeExecution, CodeModeHostError> {
        let started = nanocode_platform::now();
        let ctrl = self.control(context.session_id());
        let mut cancel_rx = ctrl.cancel.subscribe();
        let _ = *cancel_rx.borrow_and_update();

        let input = match PythonInput::parse_str(source) {
            Ok(input) => input,
            Err(error) => return Ok(failed(error, Vec::new())),
        };
        if let Some(gate) = context.cell_gate()
            && let Err(error) = gate.gate().await
        {
            return Ok(failed(
                format!("Python did not run: could not record the call: {error}"),
                Vec::new(),
            ));
        }

        let stmts = match parse_program(&input.code) {
            Ok(stmts) => stmts,
            Err(error) => return Ok(failed(format!("SyntaxError: {error}"), Vec::new())),
        };

        let mut state = EvalState {
            vars: HashMap::new(),
            stdout: Vec::new(),
            attachments: Vec::new(),
            nested: Vec::new(),
            receipts: Vec::new(),
            seq: 0,
            dispatched: 0,
            expose_dispatch: self.expose_dispatch,
            started,
            tools: &tools,
            context,
            observer,
        };

        let timeout = input
            .timeout
            .filter(|secs| secs.is_finite() && *secs > 0.0)
            .map(Duration::from_secs_f64);

        let outcome = {
            let run = state.exec_block(&stmts);
            let mut run = std::pin::pin!(run);
            match timeout {
                Some(limit) => {
                    let timer = nanocode_platform::sleep(limit);
                    let mut timer = std::pin::pin!(timer);
                    nanocode_sync::select! {
                        res = &mut run => Outcome::Done(res),
                        _ = cancel_rx.changed() => Outcome::Cancelled,
                        () = &mut timer => Outcome::TimedOut,
                    }
                }
                None => nanocode_sync::select! {
                    res = &mut run => Outcome::Done(res),
                    _ = cancel_rx.changed() => Outcome::Cancelled,
                },
            }
        };

        let nested = state.nested;
        let stdout = state.stdout.join("\n");
        let text = if stdout.is_empty() {
            "(no output)".to_owned()
        } else {
            stdout
        };
        let execution = match outcome {
            Outcome::Done(Ok(())) => CodeModeExecution {
                cell: None,
                output: if state.attachments.is_empty() {
                    ToolOutputBody::Text(text)
                } else {
                    let mut items = vec![ToolOutputContent::InputText { text }];
                    items.extend(state.attachments);
                    ToolOutputBody::Content(items)
                },
                success: true,
                nested_calls: nested,
                notifications: Vec::new(),
                truncated: false,
            },
            Outcome::Done(Err(error)) => failed(error.message(), nested),
            Outcome::Cancelled => failed("Python execution cancelled".to_owned(), nested),
            Outcome::TimedOut => failed(
                nanocode_code_mode::sim::python_timeout(&crate::context(), timeout),
                nested,
            ),
        };
        if execution.success && !execution.truncated && !self.drop_receipts {
            for receipt in state.receipts {
                receipt.carried_by_in_turn(context.call_id(), context.turn_id());
            }
        }
        Ok(execution)
    }
}

impl CodeModeHost for SimPythonHost {
    fn tool_mode(&self) -> EmbeddedToolMode {
        self.mode
    }

    fn supports_local_tools(&self, _session_id: &str) -> bool {
        true
    }

    fn forwards_mcp(&self, _session_id: &str) -> bool {
        true
    }

    fn tool_definitions(
        &self,
        _session_id: &str,
    ) -> Result<Vec<ToolDefinition>, CodeModeHostError> {
        Ok(Vec::new())
    }

    fn execute<'a>(
        &'a self,
        source: &'a str,
        context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async move { self.run_cell(source, context, Vec::new(), None).await })
    }

    fn execute_with_updates<'a>(
        &'a self,
        source: &'a str,
        context: ToolContext<'a>,
        observer: &'a mut dyn CodeModeObserver,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async move {
            self.run_cell(source, context, Vec::new(), Some(observer))
                .await
        })
    }

    fn execute_with_local_tools<'a>(
        &'a self,
        source: &'a str,
        context: ToolContext<'a>,
        tools: Vec<Arc<dyn Tool>>,
        observer: Option<&'a mut dyn CodeModeObserver>,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async move { self.run_cell(source, context, tools, observer).await })
    }

    fn begin_turn(&self, _session_id: &str) {}

    fn preempt_turn<'a>(
        &'a self,
        session_id: &'a str,
    ) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        self.signal_cancel(session_id);
        Box::pin(async { Ok(()) })
    }

    fn settle_preempt(&self, _session_id: &str) {}

    fn cancel_turn<'a>(
        &'a self,
        session_id: &'a str,
    ) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        self.signal_cancel(session_id);
        Box::pin(async { Ok(()) })
    }

    fn cancel<'a>(&'a self, session_id: &'a str) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        self.signal_cancel(session_id);
        Box::pin(async { Ok(()) })
    }
}

enum Outcome {
    Done(Result<(), EvalError>),
    Cancelled,
    TimedOut,
}

enum EvalError {
    ToolCall(String),
    Runtime(String),
}

impl EvalError {
    fn message(self) -> String {
        match self {
            Self::ToolCall(msg) => format!("ToolCallError: {msg}"),
            Self::Runtime(msg) => msg,
        }
    }
}

const fn failed(error: String, nested_calls: Vec<NestedToolCall>) -> CodeModeExecution {
    CodeModeExecution {
        cell: None,
        output: ToolOutputBody::Text(error),
        success: false,
        nested_calls,
        notifications: Vec::new(),
        truncated: false,
    }
}

enum Stmt {
    Assign(String, Expr),
    Append(String, Expr),
    Print(Vec<Expr>),
    Expr(Expr),
    Try { body: Vec<Self>, except: Vec<Self> },
}

enum Expr {
    Lit(Value),
    Var(String),
    List(Vec<Self>),
    Dict(Vec<(Self, Self)>),
    Index(Box<Self>, Box<Self>),
    JsonDumps(Box<Self>),
    Len(Box<Self>),
    ToolCall {
        name: String,
        kwargs: Vec<(String, Self)>,
        positional: Option<Box<Self>>,
    },
}

struct EvalState<'t, 'c, 'o> {
    vars: HashMap<String, Value>,
    stdout: Vec<String>,
    attachments: Vec<ToolOutputContent>,
    nested: Vec<NestedToolCall>,
    receipts: Vec<Arc<dyn ToolReceipt>>,
    seq: u64,
    dispatched: u64,
    expose_dispatch: bool,
    started: std::time::Instant,
    tools: &'t [Arc<dyn Tool>],
    context: ToolContext<'c>,
    observer: Option<&'o mut dyn CodeModeObserver>,
}

impl EvalState<'_, '_, '_> {
    fn exec_block<'b>(
        &'b mut self,
        stmts: &'b [Stmt],
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), EvalError>> + Send + 'b>>
    {
        Box::pin(async move {
            for stmt in stmts {
                match stmt {
                    Stmt::Assign(name, expr) => {
                        let value = self.eval(expr).await?;
                        self.vars.insert(name.clone(), value);
                    }
                    Stmt::Append(name, expr) => {
                        let value = self.eval(expr).await?;
                        match self.vars.get_mut(name) {
                            Some(Value::Array(items)) => items.push(value),
                            _ => {
                                return Err(EvalError::Runtime(format!(
                                    "{name} is not a list for append"
                                )));
                            }
                        }
                    }
                    Stmt::Print(args) => {
                        let mut parts = Vec::with_capacity(args.len());
                        for arg in args {
                            let val = self.eval(arg).await?;
                            parts.push(match val {
                                Value::String(s) => s,
                                other => other.to_string(),
                            });
                        }
                        self.stdout.push(parts.join(" "));
                    }
                    Stmt::Expr(expr) => {
                        let _ = self.eval(expr).await?;
                    }
                    Stmt::Try { body, except } => {
                        if let Err(EvalError::ToolCall(_)) = self.exec_block(body).await {
                            self.exec_block(except).await?;
                        }
                    }
                }
            }
            Ok(())
        })
    }

    fn eval<'b>(
        &'b mut self,
        expr: &'b Expr,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Value, EvalError>> + Send + 'b>>
    {
        Box::pin(async move {
            match expr {
                Expr::Lit(v) => Ok(v.clone()),
                Expr::Var(name) => self
                    .vars
                    .get(name)
                    .cloned()
                    .ok_or_else(|| EvalError::Runtime(format!("NameError: {name}"))),
                Expr::List(items) => {
                    let mut out = Vec::with_capacity(items.len());
                    for item in items {
                        out.push(self.eval(item).await?);
                    }
                    Ok(Value::Array(out))
                }
                Expr::Dict(entries) => {
                    let mut map = serde_json::Map::new();
                    for (k, v) in entries {
                        let key = match self.eval(k).await? {
                            Value::String(s) => s,
                            other => other.to_string(),
                        };
                        let val = self.eval(v).await?;
                        map.insert(key, val);
                    }
                    Ok(Value::Object(map))
                }
                Expr::Index(base, idx) => {
                    let base = self.eval(base).await?;
                    let idx = self.eval(idx).await?;
                    match (&base, &idx) {
                        (Value::Object(map), Value::String(key)) => map
                            .get(key)
                            .cloned()
                            .ok_or_else(|| EvalError::Runtime(format!("KeyError: {key}"))),
                        (Value::Array(arr), Value::Number(n)) => n
                            .as_u64()
                            .and_then(|i| usize::try_from(i).ok())
                            .and_then(|i| arr.get(i))
                            .cloned()
                            .ok_or_else(|| EvalError::Runtime(format!("IndexError: {n}"))),
                        _ => Err(EvalError::Runtime(format!(
                            "cannot index {base} with {idx}"
                        ))),
                    }
                }
                Expr::JsonDumps(inner) => {
                    let val = self.eval(inner).await?;
                    Ok(Value::String(val.to_string()))
                }
                Expr::Len(inner) => {
                    let val = self.eval(inner).await?;
                    let n = match val {
                        Value::Array(a) => a.len(),
                        Value::Object(m) => m.len(),
                        Value::String(s) => s.len(),
                        _ => return Err(EvalError::Runtime("len() on unsized value".to_owned())),
                    };
                    Ok(Value::Number(serde_json::Number::from(n)))
                }
                Expr::ToolCall {
                    name,
                    kwargs,
                    positional,
                } => {
                    let input = if let Some(pos) = positional {
                        self.eval(pos).await?
                    } else {
                        let mut map = serde_json::Map::new();
                        for (k, v) in kwargs {
                            map.insert(k.clone(), self.eval(v).await?);
                        }
                        Value::Object(map)
                    };
                    self.call_tool(name, input).await
                }
            }
        })
    }

    async fn call_tool(&mut self, name: &str, input: Value) -> Result<Value, EvalError> {
        let tool = self
            .tools
            .iter()
            .find(|tool| {
                let def_name = tool.definition().name().to_owned();
                def_name == name
                    || nanocode_code_mode::code_mode_description::normalize_python_identifier(
                        &def_name,
                    ) == name
            })
            .cloned();
        let (tool, route, canonical) = if let Some(tool) = tool {
            let canonical = tool.definition().name().to_owned();
            (tool, NestedToolRoute::Direct, canonical)
        } else if name.starts_with("mcp__")
            && let Some(dispatch) = self
                .tools
                .iter()
                .find(|tool| tool.definition().name() == nanocode_code_mode::MCP_DISPATCH_TOOL)
        {
            (
                Arc::clone(dispatch),
                NestedToolRoute::McpDispatch,
                name.to_owned(),
            )
        } else {
            return Err(EvalError::ToolCall(format!(
                "TOOL_NOT_AVAILABLE: Tool \"{name}\" is not available"
            )));
        };
        let visible = route == NestedToolRoute::Direct || self.expose_dispatch;
        let call_id = if visible {
            self.seq += 1;
            format!("{}/code-{}", self.context.call_id(), self.seq)
        } else {
            self.dispatched += 1;
            format!("{}/code-m{}", self.context.call_id(), self.dispatched)
        };
        let started_after_ns =
            u64::try_from(nanocode_platform::elapsed(self.started).as_nanos()).unwrap_or(u64::MAX);
        if visible && let Some(observer) = self.observer.as_deref_mut() {
            observer.update_routed(
                CodeModeUpdate::NestedCallStarted {
                    call_id: &call_id,
                    name: &canonical,
                    input: &input,
                },
                route,
            );
        }

        let call_started = nanocode_platform::now();
        let nested_ctx = ToolContext::new(
            self.context.model(),
            self.context.session_id(),
            &call_id,
            self.context.history(),
            self.context.output_token_budget(),
        )
        .with_root_session_id(Some(self.context.root_session_id()))
        .with_instruction_revision(self.context.instruction_revision())
        .with_host_context(self.context.host_context())
        .with_turn_id(self.context.turn_id())
        .with_tool_settings(self.context.tool_settings())
        .with_cell_gate(self.context.cell_gate())
        .with_deferred_output();

        let raw = match route {
            NestedToolRoute::Direct => serde_json::value::to_raw_value(&input),
            NestedToolRoute::McpDispatch => serde_json::value::to_raw_value(&serde_json::json!({
                "op": "call", "tool": name, "arguments": input,
            })),
        }
        .map_err(|error| EvalError::Runtime(error.to_string()))?;
        let mut output: ToolOutput = tool
            .execute(ToolInput::Function(raw), nested_ctx)
            .await
            .unwrap_or_else(|error| ToolOutput::error(error.to_string()));
        let duration_ns =
            u64::try_from(nanocode_platform::elapsed(call_started).as_nanos()).unwrap_or(u64::MAX);

        self.receipts.extend(output.take_receipts());
        let mut structured = output.take_structured_result();
        let text = body_text(&output.output);
        if let ToolOutputBody::Content(items) = &output.output {
            self.attachments.extend(
                items
                    .iter()
                    .filter(|item| {
                        matches!(
                            item,
                            ToolOutputContent::InputImage { .. }
                                | ToolOutputContent::InputImageFile { .. }
                        ) || (matches!(item, ToolOutputContent::InputFile { .. })
                            && output
                                .metadata
                                .as_deref()
                                .and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok())
                                .is_some_and(|meta| meta["forward_file_attachments"] == true))
                    })
                    .cloned(),
            );
        }
        let return_val = if !structured.is_null() {
            structured.clone()
        } else {
            Value::String(text.clone())
        };
        let ok = output.success;
        if !visible {
            return if ok {
                Ok(return_val)
            } else {
                Err(EvalError::ToolCall(text))
            };
        }
        output.project_event_fields(&mut structured);
        let nested_call = NestedToolCall {
            call_id,
            name: canonical,
            input,
            structured_result: structured,
            output: match output.event_text {
                Some(event_text) => ToolOutputBody::Text(event_text),
                None => output.output,
            },
            metadata: output.metadata,
            success: ok,
            started_after_ns,
            duration_ns,
            settled_after_script: false,
        };
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.update_routed(CodeModeUpdate::NestedCallCompleted(&nested_call), route);
        }
        self.nested.push(nested_call);
        if ok {
            Ok(return_val)
        } else {
            Err(EvalError::ToolCall(text))
        }
    }
}

fn body_text(body: &ToolOutputBody) -> String {
    match body {
        ToolOutputBody::Text(text) => text.clone(),
        ToolOutputBody::Content(items) => items
            .iter()
            .filter_map(|item| match item {
                ToolOutputContent::InputText { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

fn parse_program(code: &str) -> Result<Vec<Stmt>, String> {
    let lines: Vec<&str> = code.lines().collect();
    let mut index = 0;
    parse_block(&lines, &mut index, 0)
}

fn indent_of(line: &str) -> usize {
    line.bytes().take_while(|b| *b == b' ').count()
}

fn parse_block(lines: &[&str], index: &mut usize, min_indent: usize) -> Result<Vec<Stmt>, String> {
    let mut stmts = Vec::new();
    while *index < lines.len() {
        let raw = lines[*index];
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            *index += 1;
            continue;
        }
        let indent = indent_of(raw);
        if indent < min_indent {
            break;
        }
        if trimmed == "try:" {
            *index += 1;
            let body = parse_block(lines, index, indent + 1)?;
            while *index < lines.len() && lines[*index].trim().is_empty() {
                *index += 1;
            }
            let except_header = lines
                .get(*index)
                .map(|l| l.trim())
                .ok_or("missing except block")?;
            if !except_header.starts_with("except") || !except_header.ends_with(':') {
                return Err(format!("expected except:, got {except_header:?}"));
            }
            *index += 1;
            let except = parse_block(lines, index, indent + 1)?;
            stmts.push(Stmt::Try { body, except });
        } else {
            *index += 1;
            stmts.push(parse_stmt(trimmed)?);
        }
    }
    Ok(stmts)
}

fn parse_stmt(line: &str) -> Result<Stmt, String> {
    if let Some(rest) = line.strip_prefix("print(")
        && let Some(inner) = rest.strip_suffix(')')
    {
        let args = split_top_level(inner, ',')?
            .into_iter()
            .filter(|s| !s.is_empty())
            .map(parse_expr)
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Stmt::Print(args));
    }
    if let Some((lhs, rhs)) = split_assign(line) {
        return Ok(Stmt::Assign(lhs.to_owned(), parse_expr(rhs)?));
    }
    if let Some((target, rest)) = line.split_once(".append(")
        && is_ident(target.trim())
        && let Some(inner) = rest.strip_suffix(')')
    {
        return Ok(Stmt::Append(target.trim().to_owned(), parse_expr(inner)?));
    }
    Ok(Stmt::Expr(parse_expr(line)?))
}

fn is_ident(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .enumerate()
            .all(|(i, b)| b == b'_' || (i > 0 && b.is_ascii_digit()) || b.is_ascii_alphabetic())
}

fn split_assign(line: &str) -> Option<(&str, &str)> {
    let mut depth = 0_usize;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    let bytes = line.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                quote = None;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => quote = Some(b),
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b'=' if depth == 0 => {
                let prev = i.checked_sub(1).and_then(|j| bytes.get(j)).copied();
                let next = bytes.get(i + 1).copied();
                if prev != Some(b'=') && prev != Some(b'!') && next != Some(b'=') {
                    let lhs = line[..i].trim();
                    let rhs = line[i + 1..].trim();
                    if is_ident(lhs) {
                        return Some((lhs, rhs));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_expr(raw: &str) -> Result<Expr, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("empty expression".to_owned());
    }
    if s.ends_with(']')
        && let Some((base, idx)) = split_trailing_index(s)?
    {
        return Ok(Expr::Index(
            Box::new(parse_expr(base)?),
            Box::new(parse_expr(idx)?),
        ));
    }
    if s == "None" {
        return Ok(Expr::Lit(Value::Null));
    }
    if s == "True" {
        return Ok(Expr::Lit(Value::Bool(true)));
    }
    if s == "False" {
        return Ok(Expr::Lit(Value::Bool(false)));
    }
    if ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
        && is_single_string(s)
    {
        return Ok(Expr::Lit(Value::String(unescape_string(s)?)));
    }
    if s.starts_with('[') && s.ends_with(']') {
        let inner = &s[1..s.len() - 1];
        let items = split_top_level(inner, ',')?
            .into_iter()
            .filter(|part| !part.is_empty())
            .map(parse_expr)
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Expr::List(items));
    }
    if s.starts_with('{') && s.ends_with('}') {
        let inner = &s[1..s.len() - 1];
        let mut entries = Vec::new();
        for part in split_top_level(inner, ',')? {
            if part.is_empty() {
                continue;
            }
            let (k, v) = split_pair(part, ':')?;
            entries.push((parse_expr(k)?, parse_expr(v)?));
        }
        return Ok(Expr::Dict(entries));
    }
    if let Some(rest) = s.strip_prefix("json.dumps(")
        && let Some(inner) = rest.strip_suffix(')')
    {
        return Ok(Expr::JsonDumps(Box::new(parse_expr(inner)?)));
    }
    if let Some(rest) = s.strip_prefix("len(")
        && let Some(inner) = rest.strip_suffix(')')
    {
        return Ok(Expr::Len(Box::new(parse_expr(inner)?)));
    }
    if let Some(rest) = s.strip_prefix("tools.")
        && let Some((name, args_raw)) = rest.split_once('(')
        && let Some(inner) = args_raw.strip_suffix(')')
        && is_ident(name)
    {
        let parts = split_top_level(inner, ',')?;
        let mut kwargs = Vec::new();
        let mut positional = None;
        for part in parts {
            if part.is_empty() {
                continue;
            }
            if let Some((k, v)) = split_assign(part) {
                kwargs.push((k.to_owned(), parse_expr(v)?));
            } else if kwargs.is_empty() && positional.is_none() {
                positional = Some(Box::new(parse_expr(part)?));
            } else {
                return Err(format!("unsupported argument {part:?} in tools.{name}"));
            }
        }
        return Ok(Expr::ToolCall {
            name: name.to_owned(),
            kwargs,
            positional,
        });
    }
    if let Ok(n) = s.parse::<i64>() {
        return Ok(Expr::Lit(Value::Number(serde_json::Number::from(n))));
    }
    if let Ok(f) = s.parse::<f64>()
        && let Some(n) = serde_json::Number::from_f64(f)
    {
        return Ok(Expr::Lit(Value::Number(n)));
    }
    if is_ident(s) {
        return Ok(Expr::Var(s.to_owned()));
    }
    Err(format!("unsupported expression: {s:?}"))
}

fn split_trailing_index(s: &str) -> Result<Option<(&str, &str)>, String> {
    let bytes = s.as_bytes();
    let mut depth = 0_usize;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    let mut open_at = None;
    for (i, &b) in bytes.iter().enumerate() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                quote = None;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => quote = Some(b),
            b'(' | b'{' => depth += 1,
            b')' | b'}' => depth = depth.saturating_sub(1),
            b'[' => {
                if depth == 0 && i > 0 {
                    open_at = Some(i);
                }
                depth += 1;
            }
            b']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 && i + 1 < bytes.len() {
                    open_at = None;
                }
            }
            _ => {}
        }
    }
    Ok(open_at.map(|at| (&s[..at], &s[at + 1..s.len() - 1])))
}

fn is_single_string(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 2 {
        return false;
    }
    let q = bytes[0];
    let mut escaped = false;
    for (i, &b) in bytes[1..].iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        if b == b'\\' {
            escaped = true;
            continue;
        }
        if b == q {
            return i + 2 == bytes.len();
        }
    }
    false
}

fn unescape_string(s: &str) -> Result<String, String> {
    let inner = &s[1..s.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => return Err("unterminated escape".to_owned()),
            }
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

fn split_top_level(input: &str, sep: char) -> Result<Vec<&str>, String> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut depth = 0_usize;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    for (i, b) in input.bytes().enumerate() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                quote = None;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => quote = Some(b),
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            c if depth == 0 && c == sep as u8 => {
                parts.push(input[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    if quote.is_some() || depth != 0 {
        return Err(format!("unbalanced delimiters in {input:?}"));
    }
    parts.push(input[start..].trim());
    Ok(parts)
}

fn split_pair(input: &str, sep: char) -> Result<(&str, &str), String> {
    let mut depth = 0_usize;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    for (i, b) in input.bytes().enumerate() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                quote = None;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => quote = Some(b),
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            c if depth == 0 && c == sep as u8 => {
                return Ok((input[..i].trim(), input[i + 1..].trim()));
            }
            _ => {}
        }
    }
    Err(format!("missing {sep} in {input:?}"))
}
