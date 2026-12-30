use std::{
    future::Future,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    task::{Context, Poll, Waker},
    time::Duration,
};

use nanocode::{Nanocode, NanocodeError, PromptRequest, Thinking};
use nanocode_code_mode::{
    ToolContext, ToolInput, ToolOutput, ToolOutputBody,
    embedded::{CodeModeExecution, CodeModeHost, CodeModeObserver, CodeModeUpdate, HostFuture},
    remote::CodeModeExecutors,
};
use nanocode_sync::{Signal, watch};
use nanocode_tool_runtime::{
    BeforeTool, FunctionHandler, FunctionTool, Tool, ToolExposure, ToolRecovery, Tools,
    effects::{EffectCall, EffectClass, EffectGate},
    embedded::EmbeddedToolRuntime,
    runtime::ToolRuntime,
};
use serde_json::{Value, json};

use super::{Clock, cell_context, spin};

const TOOL: &str = "act";
const SOURCE: &str = "tools.act()\nprint('ok')";
const WITHDRAWN: &str = "caller went on speaking";
const HOLD_WAIT_MS: u64 = 1_500;
const BASE_URL: &str = "http://model.sim/v1";

#[derive(Clone, Copy, PartialEq, Eq)]
enum RuntimeKind {
    Native,
    NativeHost,
    Embedded,
}

impl RuntimeKind {
    const ALL: [Self; 3] = [Self::Native, Self::NativeHost, Self::Embedded];

    const fn label(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::NativeHost => "native_host",
            Self::Embedded => "embedded",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Entry {
    Tool,
    Code,
    CodeWithUpdates,
    CodeOwned,
    CodeOwnedWithUpdates,
}

impl Entry {
    const ALL: [Self; 5] = [
        Self::Tool,
        Self::Code,
        Self::CodeWithUpdates,
        Self::CodeOwned,
        Self::CodeOwnedWithUpdates,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Tool => "execute_tool",
            Self::Code => "execute_code",
            Self::CodeWithUpdates => "execute_code_with_updates",
            Self::CodeOwned => "execute_code_owned",
            Self::CodeOwnedWithUpdates => "execute_code_owned_with_updates",
        }
    }

    const fn is_code(self) -> bool {
        !matches!(self, Self::Tool)
    }
}

#[derive(Default)]
struct Counters {
    runs: AtomicU64,
    before_calls: AtomicU64,
    effect_before: AtomicU64,
    effect_settle: AtomicU64,
    dropped: AtomicBool,
    entered_before: Signal,
}

impl Counters {
    fn reset(&self) {
        self.runs.store(0, Ordering::SeqCst);
        self.before_calls.store(0, Ordering::SeqCst);
        self.effect_before.store(0, Ordering::SeqCst);
        self.effect_settle.store(0, Ordering::SeqCst);
        self.dropped.store(false, Ordering::SeqCst);
    }

    fn snapshot(&self) -> (u64, u64, u64, u64) {
        (
            self.runs.load(Ordering::SeqCst),
            self.before_calls.load(Ordering::SeqCst),
            self.effect_before.load(Ordering::SeqCst),
            self.effect_settle.load(Ordering::SeqCst),
        )
    }
}

struct Gate(Arc<Counters>);

impl EffectGate for Gate {
    fn effect(&self, _tool: &str) -> EffectClass {
        EffectClass::External
    }

    fn before<'a>(&'a self, _call: EffectCall<'a>) -> HostFuture<'a, Result<(), String>> {
        self.0.effect_before.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Ok(()) })
    }

    fn after<'a>(&'a self, _call_id: &'a str, _output: &'a ToolOutput) -> HostFuture<'a, ()> {
        Box::pin(async {})
    }

    fn settle(&self) -> HostFuture<'_, Result<(), String>> {
        self.0.effect_settle.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Ok(()) })
    }
}

struct Action(Arc<Counters>);

impl FunctionHandler for Action {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<Value, String>> {
        self.0.runs.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Ok(json!("done")) })
    }
}

struct NoopRecovery;

impl ToolRecovery for NoopRecovery {
    fn recover<'a>(
        &'a self,
        _name: &'a str,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, Option<ToolOutput>> {
        Box::pin(async { None })
    }
}

struct IgnoreUpdates;

impl CodeModeObserver for IgnoreUpdates {
    fn update(&mut self, _update: CodeModeUpdate<'_>) {}
}

struct DropMark(Arc<Counters>);

impl Drop for DropMark {
    fn drop(&mut self) {
        self.0.dropped.store(true, Ordering::SeqCst);
    }
}

enum Runtime {
    Native(ToolRuntime),
    Embedded(EmbeddedToolRuntime),
}

enum Outcome {
    Tool(ToolOutput),
    Code(CodeModeExecution),
}

impl Outcome {
    const fn success(&self) -> bool {
        match self {
            Self::Tool(output) => output.success,
            Self::Code(execution) => execution.success,
        }
    }

    fn text(&self) -> &str {
        let body = match self {
            Self::Tool(output) => &output.output,
            Self::Code(execution) => &execution.output,
        };
        match body {
            ToolOutputBody::Text(text) => text,
            ToolOutputBody::Content(_) => "",
        }
    }
}

fn hold_hook(
    counters: Arc<Counters>,
    rx: watch::Receiver<Option<Result<(), String>>>,
) -> BeforeTool {
    Arc::new(move || {
        counters.before_calls.fetch_add(1, Ordering::SeqCst);
        counters.entered_before.fire();
        let mut rx = rx.clone();
        let mark = DropMark(Arc::clone(&counters));
        Box::pin(async move {
            let _mark = mark;
            loop {
                if let Some(decision) = rx.borrow().clone() {
                    return decision;
                }
                if rx.changed().await.is_err() {
                    return Ok(());
                }
            }
        })
    })
}

fn sleep_hook(counters: Arc<Counters>, delay: Duration) -> BeforeTool {
    Arc::new(move || {
        counters.before_calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            nanocode_platform::sleep(delay).await;
            Ok(())
        })
    })
}

fn build_runtime(
    kind: RuntimeKind,
    counters: &Arc<Counters>,
    before_tool: Option<BeforeTool>,
) -> Result<Runtime, String> {
    let mut builder = Tools::builder()
        .exposure(ToolExposure::DirectAndCodeMode)
        .tool_recovery(Arc::new(NoopRecovery))
        .effect_gate(Arc::new(Gate(Arc::clone(counters))));
    if let Some(hook) = before_tool {
        builder = builder.before_tool(hook);
    }
    let tools = builder
        .build()
        .map_err(|error| format!("before_tool: tools: {error:?}"))?;
    let host = Arc::new(crate::simpython::SimPythonHost::new()) as Arc<dyn CodeModeHost>;
    let tools = match kind {
        RuntimeKind::Native => {
            let executors = CodeModeExecutors::new();
            let local: Arc<str> = Arc::from("local");
            executors.insert(Arc::clone(&local), host);
            executors.set_default(Some(local));
            tools.with_code_mode_executors(executors)
        }
        RuntimeKind::NativeHost | RuntimeKind::Embedded => tools.code_mode_host(host),
    };
    let builtin = vec![Arc::new(FunctionTool::new(
        TOOL,
        TOOL,
        json!({"type": "object", "properties": {}}),
        Arc::new(Action(Arc::clone(counters))),
    )) as Arc<dyn Tool>];
    Ok(match kind {
        RuntimeKind::Native | RuntimeKind::NativeHost => Runtime::Native(
            ToolRuntime::new_with_tools(std::env::temp_dir(), builtin, &tools, crate::context()),
        ),
        RuntimeKind::Embedded => Runtime::Embedded(EmbeddedToolRuntime::new_with_tools(
            std::env::temp_dir(),
            builtin,
            &tools,
        )),
    })
}

fn start_entry<'a>(
    runtime: &'a Runtime,
    entry: Entry,
    session: &'a str,
    call: &'a str,
    source: &'a str,
) -> Pin<Box<dyn Future<Output = Result<Outcome, String>> + 'a>> {
    Box::pin(async move {
        let owned = cell_context(session, call);
        let mut observer = IgnoreUpdates;
        match (runtime, entry) {
            (Runtime::Native(rt), Entry::Tool) => {
                let raw = serde_json::value::RawValue::from_string("{}".to_owned())
                    .map_err(|error| error.to_string())?;
                rt.execute_tool(TOOL, ToolInput::Function(raw), owned.as_context())
                    .await
                    .map(Outcome::Tool)
                    .map_err(|error| error.to_string())
            }
            (Runtime::Embedded(rt), Entry::Tool) => {
                let raw = serde_json::value::RawValue::from_string("{}".to_owned())
                    .map_err(|error| error.to_string())?;
                rt.execute_tool(TOOL, ToolInput::Function(raw), owned.as_context())
                    .await
                    .map(Outcome::Tool)
                    .map_err(|error| error.to_string())
            }
            (Runtime::Native(rt), Entry::Code) => rt
                .execute_code(source, owned.as_context())
                .await
                .map(Outcome::Code)
                .map_err(|error| error.to_string()),
            (Runtime::Embedded(rt), Entry::Code) => rt
                .execute_code(source, owned.as_context())
                .await
                .map(Outcome::Code)
                .map_err(|error| error.to_string()),
            (Runtime::Native(rt), Entry::CodeWithUpdates) => rt
                .execute_code_with_updates(source, owned.as_context(), &mut observer)
                .await
                .map(Outcome::Code)
                .map_err(|error| error.to_string()),
            (Runtime::Embedded(rt), Entry::CodeWithUpdates) => rt
                .execute_code_with_updates(source, owned.as_context(), &mut observer)
                .await
                .map(Outcome::Code)
                .map_err(|error| error.to_string()),
            (Runtime::Native(rt), Entry::CodeOwned) => rt
                .execute_code_owned(source, owned)
                .await
                .map(Outcome::Code)
                .map_err(|error| error.to_string()),
            (Runtime::Embedded(rt), Entry::CodeOwned) => rt
                .execute_code_owned(source, owned)
                .await
                .map(Outcome::Code)
                .map_err(|error| error.to_string()),
            (Runtime::Native(rt), Entry::CodeOwnedWithUpdates) => rt
                .execute_code_owned_with_updates(source, owned, &mut observer)
                .await
                .map(Outcome::Code)
                .map_err(|error| error.to_string()),
            (Runtime::Embedded(rt), Entry::CodeOwnedWithUpdates) => rt
                .execute_code_owned_with_updates(source, owned, &mut observer)
                .await
                .map(Outcome::Code)
                .map_err(|error| error.to_string()),
        }
    })
}

fn poll_once<T>(future: &mut Pin<&mut impl Future<Output = T>>) -> Poll<T> {
    let mut cx = Context::from_waker(Waker::noop());
    future.as_mut().poll(&mut cx)
}

fn check_ok_err_cancel(
    kind: RuntimeKind,
    entry: Entry,
    session: &str,
    clock: &Clock,
) -> Result<(), String> {
    let counters = Arc::new(Counters::default());
    let (tx, rx) = watch::channel(None::<Result<(), String>>);
    let runtime = build_runtime(kind, &counters, Some(hold_hook(Arc::clone(&counters), rx)))?;
    let label = format!("{}/{}", kind.label(), entry.label());
    let mut spawned = Vec::new();

    if entry.is_code() {
        let missing = json!({"code": SOURCE}).to_string();
        let fut = start_entry(&runtime, entry, session, "missing", &missing);
        let mut fut = std::pin::pin!(fut);
        let Poll::Ready(outcome) = poll_once(&mut fut) else {
            return Err(format!(
                "before_tool: {label} waited for admission without a description"
            ));
        };
        let outcome = outcome?;
        if outcome.success()
            || !outcome.text().contains("description")
            || counters.snapshot() != (0, 0, 0, 0)
        {
            return Err(format!(
                "before_tool: {label} did not refuse before admission: {:?} {:?}",
                outcome.text(),
                counters.snapshot()
            ));
        }
    }
    {
        let fut = start_entry(&runtime, entry, session, "ok", SOURCE);
        let mut fut = std::pin::pin!(fut);
        if poll_once(&mut fut).is_ready() {
            return Err(format!("before_tool: {label} ran while pending"));
        }
        let (runs, waits, before, settle) = counters.snapshot();
        if runs != 0 || waits != 1 || before != 0 || settle != 0 {
            return Err(format!(
                "before_tool: {label} leaked while pending (runs={runs} waits={waits} before={before} settle={settle})"
            ));
        }
        tx.send_replace(Some(Ok(())));
        let outcome = spin(&mut fut, &mut spawned, clock)
            .ok_or_else(|| format!("before_tool: {label} stalled after Ok"))??;
        let (runs, waits, _, _) = counters.snapshot();
        if !outcome.success() || runs != 1 || waits != 1 {
            return Err(format!(
                "before_tool: {label} after Ok expected success=true runs=1 waits=1, got success={} runs={runs} waits={waits}",
                outcome.success()
            ));
        }
    }

    counters.reset();
    tx.send_replace(Some(Err(WITHDRAWN.to_owned())));
    {
        let fut = start_entry(&runtime, entry, session, "err", SOURCE);
        let mut fut = std::pin::pin!(fut);
        let outcome = spin(&mut fut, &mut spawned, clock)
            .ok_or_else(|| format!("before_tool: {label} stalled on Err"))??;
        let (runs, waits, before, settle) = counters.snapshot();
        if outcome.success()
            || outcome.text() != WITHDRAWN
            || runs != 0
            || waits != 1
            || before != 0
            || settle != 0
        {
            return Err(format!(
                "before_tool: {label} after Err got success={} text={:?} runs={runs} waits={waits} before={before} settle={settle}",
                outcome.success(),
                outcome.text()
            ));
        }
    }

    counters.reset();
    tx.send_replace(None);
    {
        let fut = start_entry(&runtime, entry, session, "cancel", SOURCE);
        let mut fut = std::pin::pin!(fut);
        if poll_once(&mut fut).is_ready() {
            return Err(format!("before_tool: {label} resolved before cancel"));
        }
    }
    if !counters.dropped.load(Ordering::SeqCst) {
        return Err(format!("before_tool: {label} cancel did not drop wait"));
    }
    tx.send_replace(Some(Ok(())));
    let (runs, _, before, settle) = counters.snapshot();
    if runs != 0 || before != 0 || settle != 0 {
        return Err(format!(
            "before_tool: {label} ran after cancel (runs={runs} before={before} settle={settle})"
        ));
    }
    Ok(())
}

fn check_preempt_and_delay(
    kind: RuntimeKind,
    entry: Entry,
    session: &str,
    clock: &Clock,
) -> Result<(), String> {
    let label = format!("{}/{}", kind.label(), entry.label());
    let mut spawned = Vec::new();
    if entry.is_code() {
        let counters = Arc::new(Counters::default());
        let (tx, rx) = watch::channel(None::<Result<(), String>>);
        let runtime = build_runtime(kind, &counters, Some(hold_hook(Arc::clone(&counters), rx)))?;
        let fut = start_entry(&runtime, entry, session, "preempt", SOURCE);
        let mut fut = std::pin::pin!(fut);
        if poll_once(&mut fut).is_ready() {
            return Err(format!("before_tool: {label} ran before preempt"));
        }
        let preempt = async {
            match &runtime {
                Runtime::Native(rt) => rt.control().preempt_turn().await,
                Runtime::Embedded(rt) => rt.control().preempt_turn().await,
            }
        };
        let mut preempt = std::pin::pin!(preempt);
        let _ = spin(&mut preempt, &mut spawned, clock);
        let outcome = spin(&mut fut, &mut spawned, clock)
            .ok_or_else(|| format!("before_tool: {label} stalled on preempt"))??;
        let (runs, _, before, settle) = counters.snapshot();
        if outcome.success()
            || !counters.dropped.load(Ordering::SeqCst)
            || runs != 0
            || before != 0
            || settle != 0
        {
            return Err(format!(
                "before_tool: {label} preempt got success={} dropped={} runs={runs} before={before} settle={settle}",
                outcome.success(),
                counters.dropped.load(Ordering::SeqCst)
            ));
        }
        tx.send_replace(Some(Ok(())));
        match &runtime {
            Runtime::Native(rt) => rt.control().settle_preempt(),
            Runtime::Embedded(rt) => rt.control().settle_preempt(),
        }
    }

    let counters = Arc::new(Counters::default());
    let runtime = build_runtime(
        kind,
        &counters,
        Some(sleep_hook(
            Arc::clone(&counters),
            Duration::from_millis(HOLD_WAIT_MS),
        )),
    )?;
    let fut = start_entry(&runtime, entry, session, "delay", SOURCE);
    let mut fut = std::pin::pin!(fut);
    let outcome = spin(&mut fut, &mut spawned, clock)
        .ok_or_else(|| format!("before_tool: {label} stalled on 1.5s wait"))??;
    if !outcome.success() || counters.runs.load(Ordering::SeqCst) != 1 {
        return Err(format!(
            "before_tool: {label} failed after 1.5s wait (success={} text={:?})",
            outcome.success(),
            outcome.text()
        ));
    }
    Ok(())
}

fn check_unset_and_excluded(kind: RuntimeKind, session: &str, clock: &Clock) -> Result<(), String> {
    let mut spawned = Vec::new();
    let unset_counters = Arc::new(Counters::default());
    let unset = build_runtime(kind, &unset_counters, None)?;
    for entry in Entry::ALL {
        unset_counters.reset();
        let fut = start_entry(&unset, entry, session, entry.label(), SOURCE);
        let mut fut = std::pin::pin!(fut);
        let outcome = spin(&mut fut, &mut spawned, clock).ok_or_else(|| {
            format!(
                "before_tool: unset {}/{} stalled",
                kind.label(),
                entry.label()
            )
        })??;
        if !outcome.success() || unset_counters.runs.load(Ordering::SeqCst) != 1 {
            return Err(format!(
                "before_tool: unset {}/{} failed",
                kind.label(),
                entry.label()
            ));
        }
    }

    let counters = Arc::new(Counters::default());
    let forbid: BeforeTool = Arc::new({
        let counters = Arc::clone(&counters);
        move || {
            counters.before_calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Err("must not be called".to_owned()) })
        }
    });
    let runtime = build_runtime(kind, &counters, Some(forbid))?;
    let owned = cell_context(session, "excluded");
    let mut observer = IgnoreUpdates;
    let check = async {
        match &runtime {
            Runtime::Native(rt) => {
                let _ = rt
                    .execute_nested_tool(TOOL, json!({}), owned.as_context())
                    .await;
                let _ = rt.wait_for_code("{}", owned.as_context()).await;
                let _ = rt
                    .wait_for_code_with_updates("{}", owned.as_context(), &mut observer)
                    .await;
                let _ = rt.recover_tool(TOOL, owned.as_context()).await;
                let _ = rt.recover_code(owned.as_context()).await;
            }
            Runtime::Embedded(rt) => {
                let _ = rt.wait_for_code("{}", owned.as_context()).await;
                let _ = rt
                    .wait_for_code_with_updates("{}", owned.as_context(), &mut observer)
                    .await;
                let _ = rt.recover_tool(TOOL, owned.as_context()).await;
                let _ = rt.recover_code(owned.as_context()).await;
            }
        }
    };
    let mut check = std::pin::pin!(check);
    let _ = spin(&mut check, &mut spawned, clock);
    let waits = counters.before_calls.load(Ordering::SeqCst);
    if waits != 0 {
        return Err(format!(
            "before_tool: excluded paths on {} called before_tool {waits} time(s)",
            kind.label()
        ));
    }
    Ok(())
}

struct TurnWire;

impl nanocode::http::Layer for TurnWire {
    fn send<'a>(
        &'a self,
        request: nanocode::http::Request,
        _next: nanocode::http::Next<'a>,
    ) -> nanocode::http::BoxFuture<'a, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let _ = request.body.collect().await?;
            let item = json!({
                "type": "function_call",
                "id": "fc_before_tool",
                "call_id": "call_before_tool",
                "name": "python",
                "arguments": json!({ "description": "Run the tool", "code": format!("tools.{TOOL}()\nprint('ok')") }).to_string(),
            });
            let sse: String = [
                json!({"type": "response.created", "response": {"id": "resp_bt"}}),
                json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
                json!({"type": "response.completed", "response": {"id": "resp_bt", "status": "completed", "output": [], "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}),
            ]
            .iter()
            .map(|event| {
                format!(
                    "event: {}\ndata: {event}\n\n",
                    event.get("type").and_then(Value::as_str).unwrap_or_default()
                )
            })
            .collect();
            Ok(nanocode::http::Response::new(
                nanocode_http::types::StatusCode::OK,
                crate::steercarry::event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

fn check_turn_cancel(clock: &Clock) -> Result<(), String> {
    let counters = Arc::new(Counters::default());
    let (tx, rx) = watch::channel(None::<Result<(), String>>);
    let hook = hold_hook(Arc::clone(&counters), rx);
    let tools = Tools::builder()
        .without_defaults()
        .tool(FunctionTool::new(
            TOOL,
            TOOL,
            json!({"type": "object", "properties": {}}),
            Arc::new(Action(Arc::clone(&counters))),
        ))
        .build()
        .map_err(|error| format!("before_tool: turn tools: {error}"))?
        .code_mode_host(crate::simpython::SimPythonHost::code_only());
    let openai = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
        .api_base_url(BASE_URL)
        .transport(nanocode::codex::transport::ResponsesTransport::Https)
        .http_layer(TurnWire)
        .model(nanocode::codex::Model::Luna)
        .build()
        .map_err(|error| format!("before_tool: openai: {error}"))?;
    let runtime = Nanocode::builder(crate::context())
        .tools(tools)
        .before_tool(hook)
        .runner_management(false)
        .without_runners()
        .without_subagents()
        .thinking(Thinking::Low)
        .workspace(std::env::temp_dir())
        .durability(
            nanocode::durability::MemoryStore::new()
                .map_err(|error| format!("before_tool: store: {error}"))?,
        )
        .openai(nanocode::CodexHarness::new(openai).direct_tools_for(|_| false))
        .build()
        .map_err(|error| format!("before_tool: runtime: {error}"))?;

    let counters_run = Arc::clone(&counters);
    let work = async move {
        let (agent, events) = runtime
            .spawn()
            .backend::<nanocode::Codex>()
            .model(nanocode::codex::Model::Luna)
            .build()
            .await
            .map_err(|error| format!("before_tool: spawn: {error}"))?;
        drop(events);
        let turn = agent
            .prompt(PromptRequest::new("run act").request_id("req-before-tool-cancel"))
            .await
            .map_err(|error| format!("before_tool: prompt: {error}"))?;
        counters_run.entered_before.wait().await;
        if counters_run.runs.load(Ordering::SeqCst) != 0 {
            return Err("before_tool: turn ran tool before cancel".to_owned());
        }
        turn.cancel()
            .await
            .map_err(|error| format!("before_tool: cancel: {error}"))?;
        match turn.result().await {
            Err(NanocodeError::TurnCancelled) => {}
            other => {
                return Err(format!("before_tool: cancelled turn returned {other:?}"));
            }
        }
        tx.send_replace(Some(Ok(())));
        let _ = agent.shutdown().await;
        let _ = runtime.shutdown().await;
        Ok(())
    };
    let mut work = std::pin::pin!(work);
    let mut spawned = Vec::new();
    spin(&mut work, &mut spawned, clock)
        .ok_or_else(|| "before_tool: turn cancel stalled".to_owned())??;
    if !counters.dropped.load(Ordering::SeqCst) || counters.runs.load(Ordering::SeqCst) != 0 {
        return Err(format!(
            "before_tool: turn cancel left dropped={} runs={}",
            counters.dropped.load(Ordering::SeqCst),
            counters.runs.load(Ordering::SeqCst)
        ));
    }
    Ok(())
}

pub(super) fn check(seed: u64, clock: &Clock, skipped: bool) -> Result<(), String> {
    let probe: nanocode_embed::embedded::BeforeTool = Arc::new(|| Box::pin(async { Ok(()) }));
    let options = nanocode_embed::embedded::OpenOptions {
        before_tool: Some(probe),
        ..nanocode_embed::embedded::OpenOptions::default()
    };
    if options.before_tool.is_none() {
        return Err("before_tool: OpenOptions dropped before_tool".to_owned());
    }
    nanocode_tool_runtime::sim::mutate(if skipped {
        nanocode_tool_runtime::sim::Mutation::BeforeToolSkipped
    } else {
        nanocode_tool_runtime::sim::Mutation::None
    });
    let result = RuntimeKind::ALL
        .into_iter()
        .try_for_each(|kind| {
            let session = format!("before-tool-{seed}-{}", kind.label());
            for entry in Entry::ALL {
                check_ok_err_cancel(kind, entry, &session, clock)?;
                check_preempt_and_delay(kind, entry, &session, clock)?;
            }
            check_unset_and_excluded(kind, &session, clock)
        })
        .and_then(|()| {
            if skipped {
                Ok(())
            } else {
                check_turn_cancel(clock)
            }
        });
    nanocode_tool_runtime::sim::mutate(nanocode_tool_runtime::sim::Mutation::None);
    result
}
