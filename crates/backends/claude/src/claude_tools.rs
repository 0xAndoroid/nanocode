#[cfg(not(target_family = "wasm"))]
use std::sync::atomic::{AtomicBool, Ordering};
use std::{path::PathBuf, sync::Arc};

use crate::{
    ClaudeNestedToolUpdate, ClaudeToolInvocation, ClaudeToolProgress, ClaudeToolReply, ClaudeTools,
    ToolDefinition, ToolResultContent,
    prompt::{AUDIO_UNSUPPORTED, IMAGE_FILE_UNSUPPORTED, IMAGE_UNPROCESSABLE},
};
use nanocode_agent_core::{AgentHandle, NanocodeError, Origin, Result};
use nanocode_tool_host::{
    SessionEnvironment, ToolContext, ToolDefinition as RuntimeDefinition, ToolInput, ToolOutput,
    Tools,
    contract::{ToolOutputBody, ToolOutputContent},
    embedded::{
        CodeModeExecution, CodeModeObserver, CodeModeUpdate, NestedToolCall, NestedToolRoute,
        OwnedToolContext,
    },
    runtime::ToolRuntime,
};
use serde_json::{Value, json};

const HELD_POLL: std::time::Duration = std::time::Duration::from_secs(2);
const MAX_HELD_ERRORS: u32 = 15;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolSurface {
    CodeMode,
    Direct,
    DirectWithCodeFallback,
}

impl ToolSurface {
    pub(crate) fn configure_tools(self, tools: Tools) -> nanocode_tool_host::ToolsBuilder {
        match self {
            Self::Direct => tools
                .into_builder()
                .exposure(nanocode_tool_host::ToolExposure::DirectOnly),
            Self::DirectWithCodeFallback => tools
                .with_direct_code_fallback(crate::code_mode_policy::HAND_TOOLS.map(str::to_owned))
                .into_builder(),
            Self::CodeMode => tools.into_builder(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct InstallMode {
    pub(crate) headless: bool,
    pub(crate) host_reinvokes_root: bool,
}

pub(crate) fn calling_session(
    fixed: Option<&SessionEnvironment>,
    context: ToolContext<'_>,
) -> Option<SessionEnvironment> {
    nanocode_backend_claude_host::calling_session(fixed, context)
}

pub fn install_shared_tools(
    workspace: PathBuf,
    handle: &AgentHandle,
    selected: Tools,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<ClaudeTools> {
    install(
        &selected,
        workspace,
        handle,
        InstallMode::default(),
        context,
    )
}

pub(super) fn install(
    tools: &Tools,
    workspace: PathBuf,
    handle: &AgentHandle,
    mode: InstallMode,
    context: Arc<nanocode_home::SessionContext>,
) -> Result<ClaudeTools> {
    let tools = tools
        .clone()
        .for_session(&handle.session_environment())
        .for_backend(handle.session_id(), "claude")
        .headless_exec_description(mode.headless)
        .with_code_mode_policy(crate::code_mode_policy::claude_tool_policy());
    let runtime =
        ToolRuntime::new_with_tools(workspace.clone(), Vec::new(), &tools, Arc::clone(&context));
    #[cfg(not(target_family = "wasm"))]
    let runtime = runtime.with_execution_denied(handle.is_transient());
    let runtime = Arc::new(runtime);

    let guard = Arc::new(RuntimeGuard {
        control: runtime.control(),
        #[cfg(not(target_family = "wasm"))]
        owes_cancel: AtomicBool::new(!tools.has_code_mode_host()),
    });
    let cleanup = tools.hand_cleanup();
    let mut native =
        ClaudeTools::new().agent_bound(move |agent, _| agent.bind_hand_cleanup(cleanup.clone()));
    #[cfg(not(target_family = "wasm"))]
    {
        let owed = Arc::clone(&guard);
        native.shutdown_cancel.push(Arc::new(move || {
            let guard = Arc::clone(&owed);
            Box::pin(async move { guard.cancel().await })
        }));
    }
    let nested = Arc::clone(&runtime);
    native.nested_tools = Some(Arc::new(move |name| nested.contains(name)));
    let recovery = Arc::clone(&runtime);
    native.recovery = Some(Arc::new(move |name, invocation| {
        let runtime = Arc::clone(&recovery);
        let name = name.to_owned();
        Box::pin(async move { Call::recover(&runtime, &name, &invocation).await })
    }));
    let abandon = Arc::clone(&runtime);
    native.abandon = Some(Arc::new(move |call_id, reason| {
        let runtime = Arc::clone(&abandon);
        Box::pin(async move { runtime.abandon_with_reason(&call_id, reason).await })
    }));
    let preempt = Arc::clone(&guard);
    native.code_turn_preempt.push(Arc::new(move || {
        let guard = Arc::clone(&preempt);
        Box::pin(async move { guard.control.preempt_turn().await })
    }));
    let quiet = Arc::clone(&guard);
    native
        .code_quiet
        .push(Arc::new(move || quiet.control.quiet()));
    let settle = Arc::clone(&guard);
    native.code_turn_settle.push(Arc::new(move || {
        let guard = Arc::clone(&settle);
        Box::pin(async move { guard.control.settle_preempt() })
    }));
    native.code_turn_cleanup.push(Arc::new(move |progress| {
        let guard = Arc::clone(&guard);
        Box::pin(async move {
            guard
                .control
                .cancel_turn_with_updates(&mut Progress(Some(&progress)))
                .await;
            guard.control.begin_turn();
        })
    }));
    let cell_yield = tools.cell_yield();
    let subagent = handle.origin() == Origin::Subagent;
    let subagent_hold = mode.host_reinvokes_root && subagent;
    let held = (tools.has_code_mode_host() && ((mode.headless && !subagent) || subagent_hold))
        .then(Arc::<Watches>::default);
    if !tools.has_code_mode_host() {
        native = catalog(native, &runtime, handle.session_id(), cell_yield, None)?;
    } else {
        let dynamic = Arc::clone(&runtime);
        let session_id = handle.session_id().to_owned();
        let watches = held.clone();
        let direct = tools.exposure() == nanocode_tool_host::ToolExposure::DirectOnly;
        native = native.dynamic_tools(move || {
            catalog(ClaudeTools::new(), &dynamic, &session_id, cell_yield, direct.then_some(watches.as_ref())).unwrap_or_else(|error| {
                nanocode_trace::warn!(target: "nanocode_claude", %error, "direct hand tools are unavailable");
                ClaudeTools::new()
            })
        });
        let ready_runtime = Arc::clone(&runtime);
        let ready_session_id = handle.session_id().to_owned();
        native = native.tools_ready(move || {
            ready_runtime
                .try_model_specs(&ready_session_id)
                .map(|_| ())
                .map_err(NanocodeError::InvalidRequest)
        });
    }
    if let Some(watches) = held {
        native = hold_hand_jobs(
            native,
            &runtime,
            handle.session_id(),
            cell_yield.unwrap_or(nanocode_tool_host::code_mode_spec::DEFAULT_YIELD),
            watches,
            subagent_hold,
        );
    }
    native.tool_runtime = Some(runtime);
    native.shared_catalog = Some((tools, workspace, handle.clone(), mode, context));
    Ok(native)
}

fn hold_hand_jobs(
    native: ClaudeTools,
    runtime: &Arc<ToolRuntime>,
    session_id: &str,
    wait: std::time::Duration,
    watches: Arc<Watches>,
    subagent_hold: bool,
) -> ClaudeTools {
    let steer: Arc<nanocode_sync::Atom<Option<crate::agent::Steer>>> = Arc::default();
    let bound = Arc::clone(&steer);
    let runtime = Arc::clone(runtime);
    let session_id: Arc<str> = Arc::from(session_id);
    native
        .agent_bound(move |_, steer| {
            bound.set(Some(Arc::clone(steer)));
        })
        .turn_hold(move |mut steered| {
            let runtime = Arc::clone(&runtime);
            let session_id = Arc::clone(&session_id);
            let steer = Option::clone(&steer.get());
            let watches = Arc::clone(&watches);
            async move {
                let steerable = subagent_hold
                    || !crate::sim::mutated(crate::sim::Mutation::HeadlessHandHoldIgnoresSteer);
                let mut errors = 0_u32;
                loop {
                    let mut wait = watches.left().map_or(wait, |left| left.min(wait));
                    if steerable {
                        wait = wait.min(HELD_POLL);
                    }
                    let jobs = match runtime.hand_notices(&session_id, wait).await {
                        Ok(jobs) => {
                            errors = 0;
                            jobs
                        }
                        Err(error) => {
                            nanocode_trace::warn!(target: "nanocode_claude", %error, "background job notices from the hand are unavailable");
                            if !subagent_hold {
                                errors += 1;
                                if errors >= MAX_HELD_ERRORS {
                                    return;
                                }
                            }
                            nanocode_platform::sleep(HELD_POLL).await;
                            if steered.has_changed().unwrap_or(true) {
                                return;
                            }
                            continue;
                        }
                    };
                    let notices = watches.notices(&runtime, &session_id, jobs.notices).await;
                    let prompt = match notices.is_empty() {
                        true => watches.due(),
                        false => None,
                    };
                    if notices.is_empty() && prompt.is_none() {
                        if steerable && steered.has_changed().unwrap_or(true) {
                            return;
                        }
                        if jobs.busy {
                            continue;
                        }
                        match watches.left() {
                            Some(left) => nanocode_sync::select! {
                                _ = steered.changed(), if steerable => { return; },
                                () = nanocode_platform::sleep(left) => { continue; },
                            },
                            None => return,
                        }
                    }
                    let Some(steer) = steer else {
                        nanocode_trace::warn!(target: "nanocode_claude", "background job notices found no bound agent");
                        return;
                    };
                    for notice in notices {
                        if !steer(crate::notification::reminder(&notice)).await {
                            nanocode_trace::debug!("background job notice found no running turn");
                        }
                    }
                    if let Some(prompt) = prompt
                        && !steer(prompt).await
                    {
                        nanocode_trace::debug!("scheduled wakeup found no running turn");
                    }
                    return;
                }
            }
        })
}

#[derive(Default)]
struct Watches {
    monitors: nanocode_sync::Atom<Vec<Monitor>>,
    polls: std::sync::atomic::AtomicU64,
    wakeup: nanocode_sync::Atom<Option<Wakeup>>,
}

#[derive(Clone)]
struct Monitor {
    call_id: String,
    description: String,
    events: u64,
    id: String,
    model: String,
    output: String,
    read: u64,
    started: std::time::SystemTime,
    timeout_ms: u64,
}

#[derive(Clone)]
struct Wakeup {
    at: std::time::SystemTime,
    prompt: String,
}

impl Watches {
    fn left(&self) -> Option<std::time::Duration> {
        self.wakeup.read(|wakeup| {
            wakeup.as_ref().map(|wakeup| {
                wakeup
                    .at
                    .duration_since(nanocode_platform::system_time())
                    .unwrap_or_default()
            })
        })
    }

    fn due(&self) -> Option<String> {
        let now = nanocode_platform::system_time();
        self.wakeup.update(
            |wakeup| match wakeup.as_ref().is_some_and(|wakeup| wakeup.at <= now) {
                true => wakeup.take().map(|wakeup| wakeup.prompt),
                false => None,
            },
        )
    }

    async fn notices(
        &self,
        runtime: &ToolRuntime,
        session_id: &str,
        notices: Vec<String>,
    ) -> Vec<String> {
        let mut texts = Vec::new();
        for monitor in self.monitors.get().iter() {
            let poll = self.polls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let Some((events, read)) = monitor_events(runtime, session_id, monitor, poll).await
            else {
                continue;
            };
            let delivered = u64::from(!events.is_empty());
            self.monitors.update(|monitors| {
                if let Some(known) = monitors.iter_mut().find(|known| known.id == monitor.id) {
                    known.read += read;
                    known.events += delivered;
                }
            });
            if !events.is_empty() {
                texts.push(monitor_notification(monitor, &events));
            }
        }
        for notice in notices {
            let ended = self.monitors.update(|monitors| {
                let at = monitors.iter().position(|monitor| {
                    notice.contains(&format!("<task-id>{}</task-id>", monitor.id))
                })?;
                Some(monitors.remove(at))
            });
            texts.push(match ended {
                Some(monitor) if monitor_expired(&monitor) => {
                    monitor_notification(&monitor, &monitor_expiry(&monitor))
                }
                _ => notice,
            });
        }
        texts
    }
}

const MONITOR_MAX_TIMEOUT_MS: u64 = 600_000;
const WAKEUP_DELAY_SECONDS: std::ops::RangeInclusive<f64> = 60.0..=3600.0;

fn watch_tools(
    native: ClaudeTools,
    runtime: &Arc<ToolRuntime>,
    watches: &Arc<Watches>,
) -> ClaudeTools {
    let monitor = crate::upstream::tool_definition("Monitor")
        .expect("upstream Monitor definition")
        .clone();
    let wakeup = crate::upstream::tool_definition("ScheduleWakeup")
        .expect("upstream ScheduleWakeup definition")
        .clone();
    let runtime = Arc::clone(runtime);
    let started = Arc::clone(watches);
    let scheduled = Arc::clone(watches);
    native
        .tool_with_context(monitor, move |input, invocation| {
            let runtime = Arc::clone(&runtime);
            let watches = Arc::clone(&started);
            async move { start_monitor(&runtime, &watches, &input, &invocation).await }
        })
        .tool_with_context(wakeup, move |input, _| {
            let watches = Arc::clone(&scheduled);
            async move { schedule_wakeup(&watches, &input) }
        })
}

async fn start_monitor(
    runtime: &ToolRuntime,
    watches: &Watches,
    input: &Value,
    invocation: &ClaudeToolInvocation,
) -> std::result::Result<ClaudeToolReply, String> {
    if input.get("ws").is_some() {
        return Err("Monitor cannot open a WebSocket here: this hand runs commands only, so watch the source with a `command`.".into());
    }
    let command = input
        .get("command")
        .and_then(Value::as_str)
        .ok_or("Monitor needs a `command`.")?;
    let description = input
        .get("description")
        .and_then(Value::as_str)
        .ok_or("Monitor needs a `description`.")?;
    let timeout_ms = match input.get("timeout_ms") {
        Some(timeout) => timeout
            .as_u64()
            .or_else(|| {
                timeout
                    .as_f64()
                    .filter(|number| number.is_finite() && *number >= 1.0)
                    .map(|number| number.round().min(u64::MAX as f64) as u64)
            })
            .ok_or("`timeout_ms` must be a positive number of milliseconds.")?,
        None => {
            let schema = nanocode_backend_claude_tools::upstream::tool("Monitor").input_schema();
            schema
                .as_value()
                .pointer("/properties/timeout_ms/default")
                .and_then(Value::as_u64)
                .expect("upstream Monitor default timeout")
        }
    }
    .min(MONITOR_MAX_TIMEOUT_MS);
    let bash = json!({
        "command": command,
        "description": description,
        "run_in_background": true,
        "timeout": timeout_ms,
    });
    let call_id = format!("{}/start", invocation.call_id);
    let context = tool_context_as(invocation, &call_id).with_run_time(Some(
        nanocode_backend_claude_tools::tools::bash::direct_run_time(&bash),
    ));
    let raw = serde_json::value::to_raw_value(&bash).map_err(|error| error.to_string())?;
    let mut output = runtime
        .execute_tool("Bash", ToolInput::Function(raw), context)
        .await
        .map_err(|error| error.to_string())?;
    if !output.success {
        return prepared_tool_reply(output).await;
    }
    let started = output.take_structured_result();
    let (Some(id), Some(file)) = (
        started.get("task_id").and_then(Value::as_str),
        started.get("output_file").and_then(Value::as_str),
    ) else {
        return Err(format!(
            "Monitor did not start: the hand's Bash returned no background task and output file ({started})."
        ));
    };
    let monitor = Monitor {
        call_id: invocation.call_id.clone(),
        description: description.to_owned(),
        events: 0,
        id: id.to_owned(),
        model: invocation.model.clone(),
        output: file.to_owned(),
        read: 0,
        started: nanocode_platform::system_time(),
        timeout_ms,
    };
    watches
        .monitors
        .update(|monitors| monitors.push(monitor.clone()));
    Ok(ClaudeToolReply {
        content: ToolResultContent::Text(format!(
            "Monitor started (task {id}, expires in {} unless the source ends first; you get one notice at expiry \u{2014} re-arm if you still need the watch). You will be notified on each event. Keep working \u{2014} do not poll or sleep. An event that arrives after your reply is not the user's reply.",
            whole_time(timeout_ms)
        )),
        is_error: false,
        metadata: None,
        structured_result: Some(json!({"taskId": id, "timeoutMs": timeout_ms})),
    })
}

async fn monitor_events(
    runtime: &ToolRuntime,
    session_id: &str,
    monitor: &Monitor,
    poll: u64,
) -> Option<(String, u64)> {
    let input = json!({
        "command": format!(
            "tail -c +{} '{}' | head -c {}",
            monitor.read + 1,
            monitor.output.replace('\'', "'\\''"),
            nanocode_backend_claude_tools::tools::bash::MAX_STREAM_BYTES
        ),
        "description": format!("Read new output of monitor {}", monitor.id),
    });
    let call_id = format!("{}/poll-{poll}", monitor.call_id);
    let context = ToolContext::new(&monitor.model, session_id, &call_id, &[], usize::MAX)
        .with_run_time(Some(
            nanocode_backend_claude_tools::tools::bash::direct_run_time(&input),
        ));
    let raw = serde_json::value::to_raw_value(&input).ok()?;
    let mut output = match runtime
        .execute_tool("Bash", ToolInput::Function(raw), context)
        .await
    {
        Ok(output) => output,
        Err(error) => {
            nanocode_trace::warn!(target: "nanocode_claude", %error, task_id = %monitor.id, "monitor output could not be read from the hand");
            return None;
        }
    };
    let result = output.take_structured_result();
    let stdout = result.get("stdout").and_then(Value::as_str)?;
    let end = stdout.rfind('\n').map_or(0, |at| at + 1);
    let events = stdout[..end]
        .lines()
        .filter(|line| {
            !line.trim().is_empty()
                && !nanocode_backend_claude_tools::tools::bash::closes_output(line)
        })
        .collect::<Vec<_>>()
        .join("\n");
    Some((events, end as u64))
}

fn monitor_notification(monitor: &Monitor, event: &str) -> String {
    let escape = |text: &str| {
        text.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    format!(
        "<task-notification>\n<task-id>{}</task-id>\n<summary>Monitor event: \"{}\"</summary>\n<event>{}</event>\n</task-notification>",
        monitor.id,
        escape(&monitor.description),
        escape(event)
    )
}

fn monitor_expired(monitor: &Monitor) -> bool {
    nanocode_platform::system_time()
        .duration_since(monitor.started)
        .is_ok_and(|elapsed| elapsed.as_millis() >= u128::from(monitor.timeout_ms))
}

fn monitor_expiry(monitor: &Monitor) -> String {
    let after = whole_time(monitor.timeout_ms);
    match monitor.events {
        0 => format!(
            "[Monitor expired after {after} with no events delivered. Re-arm it if you still need the watch \u{2014} and widen the filter if silence was unexpected.]"
        ),
        1 => format!(
            "[Monitor expired after {after} with 1 event delivered. Re-arm it if you still need the watch.]"
        ),
        events => format!(
            "[Monitor expired after {after} with {events} events delivered. Re-arm it if you still need the watch.]"
        ),
    }
}

fn whole_time(milliseconds: u64) -> String {
    let seconds = milliseconds / 1000;
    [
        (seconds / 3600, "h"),
        (seconds / 60 % 60, "m"),
        (seconds % 60, "s"),
    ]
    .into_iter()
    .filter(|(count, _)| *count > 0)
    .map(|(count, unit)| format!("{count}{unit}"))
    .collect::<Vec<_>>()
    .join(" ")
}

fn schedule_wakeup(
    watches: &Watches,
    input: &Value,
) -> std::result::Result<ClaudeToolReply, String> {
    let outcome = "Then write the loop's outcome for the user as ordinary visible response text \u{2014} and end the turn.";
    if input.get("stop").and_then(Value::as_bool) == Some(true) {
        let cancelled = watches.wakeup.update(Option::take).is_some();
        let text = match cancelled {
            true => format!(
                "Loop stopped \u{2014} cancelled 1 pending wakeup(s); no further dynamic-loop wakeups scheduled. If you armed a Monitor for this loop, TaskStop it now. {outcome}"
            ),
            false => format!(
                "Loop stopped \u{2014} any dynamic loop in this session is ended; there was no pending wakeup to cancel. If you armed a Monitor for this loop, TaskStop it now. {outcome}"
            ),
        };
        return Ok(ClaudeToolReply {
            content: ToolResultContent::Text(text),
            is_error: false,
            metadata: None,
            structured_result: Some(json!({
                "cancelledWakeups": u8::from(cancelled),
                "clampedDelaySeconds": 0,
                "scheduledFor": 0,
                "stopped": true,
                "wasClamped": false,
            })),
        });
    }
    let (Some(delay), Some(_)) = (
        input.get("delaySeconds").and_then(Value::as_f64),
        input.get("reason").and_then(Value::as_str),
    ) else {
        return Err("`delaySeconds` and `reason` are required when `stop` is not true.".into());
    };
    let prompt = input
        .get("prompt")
        .and_then(Value::as_str)
        .ok_or("`prompt` is required when `stop` is not true.")?;
    let clamped = delay.clamp(*WAKEUP_DELAY_SECONDS.start(), *WAKEUP_DELAY_SECONDS.end());
    let at = nanocode_platform::system_time() + std::time::Duration::from_secs_f64(clamped);
    watches.wakeup.set(Some(Wakeup {
        at,
        prompt: prompt.to_owned(),
    }));
    let note = match clamped == delay {
        true => String::new(),
        false => format!(" (clamped to {clamped}s from your requested value)"),
    };
    let unix = at
        .duration_since(nanocode_platform::UNIX_EPOCH)
        .unwrap_or_default();
    let local = unix.as_secs() as i64 + i64::from(nanocode_platform::utc_offset_seconds(at));
    let day = local.rem_euclid(86_400);
    Ok(ClaudeToolReply {
        content: ToolResultContent::Text(format!(
            "Next wakeup scheduled for {:02}:{:02}:{:02} (in {}s){note}. If you owe the user a status update this tick, write it now as ordinary response text; then end the turn \u{2014} the harness re-invokes you when the wakeup fires or a task-notification arrives.",
            day / 3600,
            day / 60 % 60,
            day % 60,
            clamped.round()
        )),
        is_error: false,
        metadata: None,
        structured_result: Some(json!({
            "clampedDelaySeconds": clamped,
            "scheduledFor": unix.as_millis() as u64,
            "wasClamped": clamped != delay,
        })),
    })
}

fn catalog(
    mut native: ClaudeTools,
    runtime: &Arc<ToolRuntime>,
    session_id: &str,
    _cell_yield: Option<std::time::Duration>,
    watches: Option<Option<&Arc<Watches>>>,
) -> Result<ClaudeTools> {
    for definition in flatten(runtime.model_specs(session_id)) {
        let strict = match &definition {
            RuntimeDefinition::Function {
                strict: true,
                parameters,
                ..
            } if !recursive_schema(parameters.as_value()) => Some(true),
            _ => None,
        };
        let (name, description, input_schema, call) = match definition {
            RuntimeDefinition::Function {
                name,
                description,
                parameters,
                ..
            } if &*name == nanocode_tool_host::code_mode::PYTHON_TOOL_NAME => {
                (name, description, parameters, Call::Python)
            }
            RuntimeDefinition::Function {
                name,
                description,
                parameters,
                ..
            } => {
                let call = Call::Function(Arc::from(name.as_ref()));
                (name, description, parameters, call)
            }
            RuntimeDefinition::ToolSearch {
                description,
                parameters,
                ..
            } => (
                "tool_search".into(),
                description,
                parameters,
                Call::Function(Arc::from("tool_search")),
            ),
            other => {
                return Err(NanocodeError::InvalidRequest(format!(
                    "Claude requires a function tool; `{}` cannot be installed directly",
                    other.name()
                )));
            }
        };
        let tool_name = name.to_string();
        native.shared_tool_names.insert(tool_name.clone());
        if matches!(call, Call::Python) {
            native.cells.insert(tool_name.clone());
        }
        let definition = ToolDefinition {
            description,
            name: tool_name,
            input_schema,
            strict,
            defer_loading: false,
            cache_control: None,
        };
        let runtime = Arc::clone(runtime);
        native = native.tool_with_context(definition, move |input, invocation| {
            let runtime = Arc::clone(&runtime);
            let call = call.clone();
            async move { call.run(&runtime, input, &invocation).await }
        });
    }
    if let Some(Some(watches)) = watches
        && native.shared_tool_names.contains("Bash")
    {
        native = watch_tools(native, runtime, watches);
    }
    Ok(native)
}

#[derive(Clone)]
enum Call {
    Python,
    Function(Arc<str>),
}

struct RuntimeGuard {
    control: nanocode_tool_host::runtime::ToolRuntimeControl,
    #[cfg(not(target_family = "wasm"))]
    owes_cancel: AtomicBool,
}

#[cfg(not(target_family = "wasm"))]
impl RuntimeGuard {
    async fn cancel(&self) {
        if !self.owes_cancel.swap(false, Ordering::AcqRel) {
            return;
        }
        self.control.release_local().await;
    }
}

#[cfg(not(target_family = "wasm"))]
impl Drop for RuntimeGuard {
    fn drop(&mut self) {
        if !*self.owes_cancel.get_mut() {
            return;
        }
        let control = self.control.clone();
        if let Ok(runtime) = nanocode_platform::Handle::try_current() {
            runtime.spawn(async move { control.release_local().await });
        }
    }
}

impl Call {
    async fn run(
        self,
        runtime: &ToolRuntime,
        input: Value,
        invocation: &ClaudeToolInvocation,
    ) -> std::result::Result<ClaudeToolReply, String> {
        let context = tool_context(invocation);
        let mut progress = Progress(invocation.progress.as_ref());
        let execution = match self {
            Self::Python => {
                runtime
                    .execute_code_owned_with_updates(
                        &input.to_string(),
                        OwnedToolContext::from_context(context),
                        &mut progress,
                    )
                    .await
            }
            Self::Function(name) => {
                let context = match &*name {
                    "Bash" => context.with_run_time(Some(
                        nanocode_backend_claude_tools::tools::bash::direct_run_time(&input),
                    )),
                    _ => context,
                };
                // The tool decodes its input from the response record's own bytes when they are
                // the input, and else from one copy: either way the value goes first, so a large
                // input is held at most once beside its record while the tool decodes and runs.
                let recorded = invocation.recorded_input.as_ref().and_then(|recorded| {
                    nanocode_tools::SharedJson::new(recorded.owner().clone(), recorded.range()).ok()
                });
                let input = match recorded {
                    Some(recorded) => {
                        drop(input);
                        ToolInput::SharedFunction(recorded)
                    }
                    None => {
                        let raw = nanocode_agent_core::events::exact_raw_value(&input)
                            .map_err(|error| error.to_string())?;
                        drop(input);
                        ToolInput::Function(raw)
                    }
                };
                let output = runtime
                    .execute_tool(&name, input, context)
                    .await
                    .map_err(|error| error.to_string())?;
                return prepared_tool_reply(output).await;
            }
        }
        .map_err(|error| error.to_string())?;
        Ok(code_reply(execution, &invocation.call_id).await)
    }

    async fn recover(
        runtime: &ToolRuntime,
        name: &str,
        invocation: &ClaudeToolInvocation,
    ) -> std::result::Result<ClaudeToolReply, String> {
        let context = tool_context(invocation);
        if name == nanocode_tool_host::code_mode::PYTHON_TOOL_NAME {
            return match runtime.recover_code(context).await {
                Ok(Some(execution)) => Ok(code_reply(execution, &invocation.call_id).await),
                Ok(None) => Err("not recovered".into()),
                Err(error) if error.is_unsent() => Err(crate::agent::NOT_DISPATCHED.into()),
                Err(error) => Err(error.to_string()),
            };
        }
        match runtime.recover_tool(name, context).await {
            Some(output) => prepared_tool_reply(output).await,
            None => Err("not recovered".into()),
        }
    }
}

pub(crate) fn tool_context(invocation: &ClaudeToolInvocation) -> ToolContext<'_> {
    tool_context_as(invocation, &invocation.call_id)
}

fn tool_context_as<'a>(invocation: &'a ClaudeToolInvocation, call_id: &'a str) -> ToolContext<'a> {
    ToolContext::new(
        &invocation.model,
        &invocation.session_id,
        call_id,
        &[],
        usize::MAX,
    )
    .with_root_session_id(Some(&invocation.root_session_id))
    .with_turn_id(Some(&invocation.turn_id))
    .with_host_context(invocation.host_context.as_deref())
    .with_instruction_revision(invocation.instruction_revision)
}

pub(crate) async fn prepared_tool_reply(
    mut output: ToolOutput,
) -> std::result::Result<ClaudeToolReply, String> {
    nanocode_image::prepare_output_images(&mut output.output).await;
    tool_reply(output)
}

pub(crate) fn tool_reply(mut output: ToolOutput) -> std::result::Result<ClaudeToolReply, String> {
    let structured_result = Some(output.take_structured_result());
    let metadata = output
        .metadata
        .take()
        .map(|value| serde_json::from_str(value.get()))
        .transpose()
        .map_err(|error| error.to_string())?;
    Ok(reply(
        output.output,
        output.success,
        metadata,
        structured_result,
    ))
}

struct Progress<'a>(Option<&'a ClaudeToolProgress>);

impl CodeModeObserver for Progress<'_> {
    fn cell_terminated(&mut self, origin_call_id: &str, output: &str) {
        if let Some(progress) = self.0 {
            progress.update(ClaudeNestedToolUpdate::Terminated {
                call_id: origin_call_id.to_owned(),
                output: output.to_owned(),
            });
        }
    }

    fn update(&mut self, update: CodeModeUpdate<'_>) {
        self.update_routed(update, NestedToolRoute::Direct);
    }

    fn update_routed(&mut self, update: CodeModeUpdate<'_>, route: NestedToolRoute) {
        let Some(progress) = self.0 else {
            return;
        };
        progress.update_routed(
            match update {
                CodeModeUpdate::NestedCallStarted {
                    call_id,
                    name,
                    input,
                } => ClaudeNestedToolUpdate::Started {
                    call_id: call_id.to_owned(),
                    name: name.to_owned(),
                    input: input.clone(),
                },
                CodeModeUpdate::NestedCallCompleted(call) => ClaudeNestedToolUpdate::Completed(
                    nested_call(call, call.input.clone(), call.structured_result.clone()),
                ),
                CodeModeUpdate::Notification(notification) => {
                    ClaudeNestedToolUpdate::Notification {
                        call_id: notification.call_id.clone(),
                        text: notification.text.clone(),
                    }
                }
            },
            route,
        );
    }
}

fn nested_call(call: &NestedToolCall, input: Value, structured_result: Value) -> Value {
    let mut fields = serde_json::Map::new();
    fields.insert("call_id".into(), call.call_id.as_str().into());
    fields.insert("name".into(), call.name.as_str().into());
    fields.insert("input".into(), input);
    fields.insert("output".into(), json!(call.output));
    fields.insert("structured_result".into(), structured_result);
    fields.insert("metadata".into(), json!(call.metadata));
    fields.insert("success".into(), call.success.into());
    fields.insert("started_after_ns".into(), call.started_after_ns.into());
    fields.insert("duration_ns".into(), call.duration_ns.into());
    Value::Object(fields)
}

fn unattached_reads(execution: &CodeModeExecution) -> usize {
    let has_image = |items: &[ToolOutputContent]| {
        items
            .iter()
            .any(|item| matches!(item, ToolOutputContent::InputImage { .. }))
    };
    let images_attached =
        matches!(&execution.output, ToolOutputBody::Content(items) if has_image(items));
    execution
        .nested_calls
        .iter()
        .filter(|call| call.name == "Read")
        .filter(|call| match &call.output {
            ToolOutputBody::Content(items) => {
                (!images_attached && has_image(items))
                    || items
                        .iter()
                        .any(|item| matches!(item, ToolOutputContent::InputFile { .. }))
            }
            ToolOutputBody::Text(_) => false,
        })
        .count()
}

async fn code_reply(mut execution: CodeModeExecution, call_id: &str) -> ClaudeToolReply {
    nanocode_image::prepare_output_images(&mut execution.output).await;
    let unattached = unattached_reads(&execution);
    let mut code = serde_json::Map::new();
    code.insert("calls".into(), Value::Array(Vec::new()));
    code.insert(
        "origin_call_id".into(),
        execution
            .cell
            .as_ref()
            .map_or(call_id, |cell| cell.origin_call_id.as_str())
            .into(),
    );
    code.insert(
        "running".into(),
        execution
            .cell
            .as_ref()
            .is_some_and(|cell| cell.running)
            .into(),
    );
    if execution.truncated {
        code.insert("truncated".into(), Value::Bool(true));
    }
    if execution.provider_media {
        code.insert("provider_media".into(), Value::Bool(true));
    }
    let mut metadata = serde_json::Map::new();
    metadata.insert("_nanocode_code".into(), Value::Object(code));
    let mut reply = reply(
        execution.output,
        execution.success,
        Some(Value::Object(metadata)),
        None,
    );
    if !execution.notifications.is_empty()
        && let ToolResultContent::Text(text) = &mut reply.content
    {
        let body = std::mem::take(text);
        let initial = if body.is_empty() {
            Vec::new()
        } else {
            vec![json!({"type": "text", "text": body})]
        };
        reply.content = ToolResultContent::Blocks(initial);
    }
    if let ToolResultContent::Blocks(blocks) = &mut reply.content {
        blocks.extend(
            execution
                .notifications
                .into_iter()
                .map(|notification| json!({"type": "text", "text": notification.text})),
        );
    }
    if unattached > 0 {
        let notice = format!(
            "[{unattached} image(s) or PDF(s) from inner Read calls not shown: the machine that ran them has an older Nanocode build; call Read directly on each file to see it]"
        );
        match &mut reply.content {
            ToolResultContent::Text(text) => {
                text.push('\n');
                text.push_str(&notice);
            }
            ToolResultContent::Blocks(blocks) => {
                blocks.push(json!({"type": "text", "text": notice}))
            }
        }
    }
    reply
}

fn flatten(definitions: Vec<RuntimeDefinition>) -> Vec<RuntimeDefinition> {
    let mut flat = Vec::new();
    for definition in definitions {
        match definition {
            RuntimeDefinition::Namespace {
                name: namespace,
                tools,
                ..
            } => {
                for mut tool in tools {
                    match &mut tool {
                        RuntimeDefinition::Function { name, .. }
                        | RuntimeDefinition::Custom { name, .. } => {
                            *name = format!("{namespace}__{name}").into();
                        }
                        _ => continue,
                    }
                    flat.push(tool);
                }
            }
            definition => flat.push(definition),
        }
    }
    flat
}

pub(crate) fn reply(
    output: ToolOutputBody,
    success: bool,
    metadata: Option<Value>,
    structured_result: Option<Value>,
) -> ClaudeToolReply {
    let content = match output {
        ToolOutputBody::Text(text) => ToolResultContent::Text(text),
        ToolOutputBody::Content(items) => {
            ToolResultContent::Blocks(items.into_iter().map(block).collect())
        }
    };
    ClaudeToolReply {
        content,
        is_error: !success,
        metadata,
        structured_result,
    }
}

fn block(item: ToolOutputContent) -> Value {
    match item {
        ToolOutputContent::InputText { text } => json!({"type": "text", "text": text}),
        ToolOutputContent::InputImage { image_url, .. } => {
            match image_url
                .get(..5)
                .filter(|scheme| scheme.eq_ignore_ascii_case("data:"))
                .map(|_| image_url[5..].split_once(";base64,"))
            {
                Some(Some((media_type, data))) => json!({
                    "type": "image",
                    "source": {"type": "base64", "media_type": media_type, "data": data},
                }),
                Some(None) => json!({"type": "text", "text": IMAGE_UNPROCESSABLE}),
                None => json!({"type": "image", "source": {"type": "url", "url": image_url}}),
            }
        }
        ToolOutputContent::InputImageFile { .. } => {
            json!({"type": "text", "text": IMAGE_FILE_UNSUPPORTED})
        }
        ToolOutputContent::InputAudio { .. } => json!({"type": "text", "text": AUDIO_UNSUPPORTED}),
        ToolOutputContent::InputFile { file_data, .. } => {
            match file_data
                .strip_prefix("data:")
                .and_then(|rest| rest.split_once(";base64,"))
            {
                Some((media_type, data)) if media_type == "text/plain" => {
                    match nanocode_sys::base64::STANDARD.decode(data) {
                        Ok(bytes) => json!({
                            "type": "document",
                            "source": {
                                "type": "text",
                                "media_type": "text/plain",
                                "data": String::from_utf8_lossy(&bytes),
                            },
                        }),
                        Err(_) => json!({"type": "text", "text": file_data}),
                    }
                }
                Some((media_type, data)) => json!({
                    "type": "document",
                    "source": {"type": "base64", "media_type": media_type, "data": data},
                }),
                None => json!({"type": "document", "source": {"type": "url", "url": file_data}}),
            }
        }
        ToolOutputContent::EncryptedContent { encrypted_content } => json!({
            "type": "text",
            "text": nanocode_types::preview::opaque(&encrypted_content).to_string(),
        }),
    }
}

fn recursive_schema(schema: &Value) -> bool {
    fn visit(value: &Value, root: &Value, references: &mut Vec<String>) -> bool {
        match value {
            Value::Object(object) => {
                if let Some(reference) = object.get("$ref").and_then(Value::as_str)
                    && let Some(pointer) = reference.strip_prefix('#')
                    && let Some(target) = root.pointer(pointer)
                {
                    if references.iter().any(|active| active == reference) {
                        return true;
                    }
                    references.push(reference.to_owned());
                    let recursive = visit(target, root, references);
                    references.pop();
                    if recursive {
                        return true;
                    }
                }
                object.iter().any(|(key, value)| {
                    !matches!(
                        key.as_str(),
                        "$defs" | "definitions" | "const" | "enum" | "default" | "examples"
                    ) && visit(value, root, references)
                })
            }
            Value::Array(values) => values.iter().any(|value| visit(value, root, references)),
            _ => false,
        }
    }
    visit(schema, schema, &mut Vec::new())
}

#[cfg(all(test, not(target_family = "wasm")))]
mod python_tool_tests {
    use super::*;
    use crate::agent::test_runtime;

    #[test]
    fn claude_advertises_native_python_tool_with_no_js_exec() {
        let dir = std::env::temp_dir().join(format!(
            "nanocode-claude-py-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let context = Arc::new(nanocode_home::SessionContext::new(
            dir.clone(),
            nanocode_home::SessionSettings::default(),
            Vec::new(),
            nanocode_home::SessionShell::Disabled,
            None,
        ));
        let tools = crate::defaults::hand_tools(dir.clone(), Arc::clone(&context))
            .expect("claude hand tools");
        let runtime = Arc::new(ToolRuntime::new_with_tools(
            dir.clone(),
            Vec::new(),
            &tools,
            context,
        ));
        let native = catalog(ClaudeTools::new(), &runtime, "claude-py-test", None, None)
            .expect("claude catalog");
        let defs = native.definitions();
        let names: Vec<&str> = defs.iter().map(|def| def.name.as_str()).collect();
        assert!(names.contains(&"python"), "missing python tool: {names:?}");
        assert!(
            !names.contains(&"exec"),
            "unexpected JS exec tool: {names:?}"
        );
        assert!(
            !names.contains(&"wait"),
            "unexpected JS wait tool: {names:?}"
        );
        assert!(native.cells.contains("python"));
        let py_def = defs
            .iter()
            .find(|def| def.name == "python")
            .expect("python definition");
        assert!(py_def.description.contains("tools."));
        assert!(
            py_def.description.contains("tools.Read") || py_def.description.contains("tools.Bash")
        );
        assert!(
            !py_def
                .input_schema
                .as_value()
                .to_string()
                .contains("exclusiveMinimum")
        );
        assert!(!runtime.supports_parallel_tool_calls("python"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct DiskFiles;

    type FileFuture<'a, T> =
        nanocode_process_contracts::ProcessFuture<'a, std::result::Result<T, String>>;

    impl nanocode_process_contracts::FileHost for DiskFiles {
        fn read<'a>(&'a self, path: &'a std::path::Path) -> FileFuture<'a, Option<String>> {
            Box::pin(async move {
                std::fs::read_to_string(path)
                    .map(Some)
                    .map_err(|error| error.to_string())
            })
        }

        fn write<'a>(&'a self, _: &'a std::path::Path, _: &'a str) -> FileFuture<'a, ()> {
            Box::pin(async { Err("read-only".to_owned()) })
        }

        fn remove<'a>(&'a self, _: &'a std::path::Path) -> FileFuture<'a, ()> {
            Box::pin(async { Err("read-only".to_owned()) })
        }
    }

    fn flat(reply: &ClaudeToolReply) -> Vec<String> {
        let ToolResultContent::Blocks(blocks) = &reply.content else {
            panic!("expected blocks: {:?}", reply.content);
        };
        blocks
            .iter()
            .map(|block| match block["type"].as_str() {
                Some("text") => block["text"].as_str().expect("text").to_owned(),
                Some("document" | "image") => {
                    block["source"]["data"].as_str().expect("data").to_owned()
                }
                other => panic!("unexpected block {other:?}"),
            })
            .collect()
    }

    #[test]
    fn nested_bash_and_read_return_only_bounded_text_without_spill_paths() {
        let dir = std::env::temp_dir().join(format!(
            "nanocode-deferred-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("input.txt");
        std::fs::write(&path, "123456789private").unwrap();
        let context = Arc::new(nanocode_home::SessionContext::new(
            dir.clone(),
            nanocode_home::SessionSettings {
                tool_output_max_chars: Some(8),
                ..Default::default()
            },
            vec![("TMPDIR".into(), dir.clone().into())],
            nanocode_home::SessionShell::System(nanocode_home::shell::default_shell_path().into()),
            Some(Arc::new(|_, _| Ok(()))),
        ));
        let native = crate::defaults::hand_tools(dir.clone(), Arc::clone(&context)).unwrap();
        let host = crate::host_tools::host_tools(
            dir.clone(),
            Arc::new(DiskFiles),
            Arc::new(nanocode_process::NativeForeground(Arc::clone(&context))),
            Arc::clone(&context),
        )
        .unwrap();
        test_runtime().block_on(async {
            for tools in [native, host] {
                let runtime =
                    ToolRuntime::new_with_tools(&dir, Vec::new(), &tools, Arc::clone(&context));
                let ctx = ToolContext::new("test", "session", "call/code-1", &[], 4096)
                    .with_deferred_output();
                for (name, input) in [
                    ("Bash", json!({"command":"printf 123456789private"})),
                    ("Read", json!({"file_path":path})),
                ] {
                    let mut result = runtime.execute_nested_tool(name, input, ctx).await;
                    assert!(result.success, "{:?}", result.output);
                    let structured = result.take_structured_result();
                    if name == "Bash" {
                        assert_eq!(structured["truncated"], true);
                        assert!(structured["output_file"].is_null());
                    }
                    let ToolOutputBody::Text(text) = result.output else {
                        panic!("expected text");
                    };
                    assert!(text.contains("1234"), "{text}");
                    assert!(!text.contains("private"), "{text}");
                    assert!(text.contains("truncated and not saved"), "{text}");
                }
            }
        });
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_python_cell_labels_the_pdfs_and_pages_read_tools_return() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = std::env::temp_dir().join(format!(
            "nanocode-claude-pdf-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let pdf = |name: &str| format!("%PDF-1.4\n% {name}\n%%EOF\n");
        for name in ["a.pdf", "b.pdf"] {
            std::fs::write(dir.join(name), pdf(name)).expect("write a PDF");
        }
        let png = PNG.split_once(',').expect("a data URL").1;
        let page = nanocode_sys::base64::STANDARD.decode(png).expect("a PNG");
        std::fs::write(dir.join("page.png"), page).expect("write a page");
        for (name, script) in [
            ("pdfinfo", "echo 'Pages: 5'".to_owned()),
            (
                "pdftoppm",
                format!("cat '{}'", dir.join("page.png").display()),
            ),
        ] {
            let path = dir.join(name);
            std::fs::write(&path, format!("#!/bin/sh\n{script}\n")).expect("write a helper");
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
                .expect("make it executable");
        }
        let mut context = nanocode_home::SessionContext::from_process_env(
            dir.clone(),
            nanocode_home::SessionSettings::default(),
            nanocode_home::SessionShell::System(nanocode_home::shell::default_shell_path().into()),
            Some(Arc::new(|_, _| Ok(()))),
        );
        context.pyrepl = nanocode_code_mode::code_mode::pyrepl::discover_pyrepl_bin(
            &context.environment,
        )
        .map(|executable| nanocode_home::Python {
            worker: nanocode_home::PythonWorker {
                executable,
                arguments: Vec::new(),
                lease: nanocode_home::PythonLease::Session,
            },
            host: Arc::new(nanocode_process::NativePythonHost),
        });
        let context = Arc::new(context);
        let host = crate::host_tools::host_file_tools(
            dir.clone(),
            Arc::new(DiskFiles),
            Arc::clone(&context),
        )
        .expect("host file tools");
        let files = crate::tools::ClaudeWorkspaceFiles::new(&dir, Arc::clone(&context))
            .expect("workspace files")
            .with_media_options(crate::tools::MediaReadOptions {
                pdfinfo: dir.join("pdfinfo"),
                pdftoppm: dir.join("pdftoppm"),
            });
        let native = crate::claude_files::selection(
            &Arc::new(files),
            dir.clone(),
            Arc::new(nanocode_sync::Atom::new(dir.clone())),
            None,
            Arc::new(crate::claude_bash::Jobs::with_subagents(&[])),
            Arc::new(nanocode_process::NativeForeground(Arc::clone(&context))),
            Arc::clone(&context),
        )
        .expect("workspace tools");
        test_runtime().block_on(async {
            for (tools, renders_pages) in [(native, true), (host, false)] {
                let runtime =
                    ToolRuntime::new_with_tools(&dir, Vec::new(), &tools, Arc::clone(&context));
                let session = nanocode_platform::uuid_v4().to_string();
                let cell = async |code: String| {
                    let execution = runtime
                        .execute_code_owned(
                            &json!({"code": code}).to_string(),
                            OwnedToolContext::new("test", &session, "call", Arc::default(), 4096),
                        )
                        .await
                        .expect("python cell");
                    code_reply(execution, "call").await
                };
                let reply = cell(format!(
                    "for name in ['a.pdf', 'b.pdf']: tools.Read(file_path={:?} + '/' + name)",
                    dir.to_str().expect("a UTF-8 path")
                ))
                .await;
                let mut expected = vec!["(no output)".to_owned()];
                for (index, name) in ["a.pdf", "b.pdf"].into_iter().enumerate() {
                    let path = json!(dir.join(name));
                    expected.push(format!("[attachment {}: Read {path}]", index + 1));
                    expected.push(nanocode_sys::base64::STANDARD.encode(pdf(name)));
                }
                assert_eq!(flat(&reply), expected);

                if renders_pages {
                    let path = json!(dir.join("a.pdf"));
                    let reply =
                        cell(format!("_ = tools.Read(file_path={path}, pages='4-5')")).await;
                    let labels: Vec<_> = flat(&reply).into_iter().skip(1).step_by(2).collect();
                    let label =
                        |index, page| format!("[attachment {index}: Read {path} page {page}]");
                    assert_eq!(labels, [label(1, 4), label(2, 5)]);
                }
            }
        });
        let _ = std::fs::remove_dir_all(&dir);
    }

    const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    #[test]
    fn media_an_older_hand_left_in_its_nested_calls_is_reported() {
        let read = |item: Value| {
            json!({
                "call_id": "call/code-1", "name": "Read", "input": {}, "success": true,
                "started_after_ns": 0, "duration_ns": 1, "structured_result": null,
                "output": [item],
            })
        };
        let pdf = read(
            json!({"type": "input_file", "file_data": "data:application/pdf;base64,JVBERi0="}),
        );
        let image = read(json!({"type": "input_image", "image_url": PNG, "detail": "high"}));
        let reply = |output: Value, calls: Value| {
            let execution = serde_json::from_value(
                json!({"cell": null, "output": output, "success": true, "nested_calls": calls}),
            )
            .expect("an execution");
            let reply = test_runtime().block_on(code_reply(execution, "call"));
            assert_eq!(
                reply.metadata.unwrap()["_nanocode_code"]["calls"],
                json!([])
            );
            reply.content
        };
        let ToolResultContent::Text(text) = reply(json!("done"), json!([pdf, image])) else {
            panic!("expected text");
        };
        assert!(text.starts_with("done\n[2 image(s) or PDF(s)"), "{text}");
        let shown = json!([
            {"type": "input_text", "text": "done"},
            {"type": "input_image", "image_url": PNG, "detail": "high"},
        ]);
        let ToolResultContent::Blocks(blocks) = reply(shown, json!([image])) else {
            panic!("expected blocks");
        };
        assert_eq!(blocks.len(), 2);
    }
}
