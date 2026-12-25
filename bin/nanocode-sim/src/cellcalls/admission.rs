use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context, Poll, Waker},
};

use nanocode_code_mode::{
    CodeModeToolset, ToolContext, ToolOutput, ToolOutputBody,
    code_mode::{CellJournals, CodeModeRuntime, JournaledCall, JournaledCallState},
    contract::{CellGate, ToolCallFuture},
    embedded::{CodeModeExecution, HostFuture},
};
use nanocode_home::{
    Python, PythonLease, PythonWorker, SessionContext, SessionSettings, SessionShell,
};
use nanocode_sync::{FutureExt as _, Signal};
use serde_json::{Value, json};

use super::{Clock, Counted, cell_context, held_journal};

#[derive(Default)]
struct Admission {
    attempts: AtomicU64,
    refuse: Signal,
}

impl CellGate for Admission {
    fn needs_row(&self, _tool: &str) -> bool {
        true
    }

    fn gated(&self) -> bool {
        false
    }

    fn gate(&self) -> ToolCallFuture<'_, Result<(), String>> {
        Box::pin(async {
            self.attempts.fetch_add(1, Ordering::SeqCst);
            self.refuse.wait().await;
            Err("simulated gate refusal".to_owned())
        })
    }
}

#[derive(Default)]
struct Probe(AtomicU64);

impl CodeModeToolset for Probe {
    fn nested_tool_metadata(&self) -> Vec<Value> {
        vec![json!({"kind": "function", "name": "probe", "tool_name": "probe"})]
    }

    fn execute_nested<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, ToolOutput> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { ToolOutput::error("unexpected dispatch") })
    }
}

fn refused(execution: &CodeModeExecution, expected: &str) -> Result<(), String> {
    if execution.success
        || execution.cell.is_some()
        || !execution.nested_calls.is_empty()
        || !execution.notifications.is_empty()
        || execution.truncated
        || !matches!(&execution.output, ToolOutputBody::Text(text) if text == expected)
    {
        return Err(format!(
            "admission: expected {expected:?}, got {execution:?}"
        ));
    }
    Ok(())
}

fn terminate(session: &str, tools: &Arc<Probe>, runtime: CodeModeRuntime) -> Result<(), String> {
    let gate = Arc::new(Admission::default());
    let context = cell_context(session, "python").with_cell_gate(Some(gate.clone()));
    let mut observer = Counted(0);
    let mut cx = Context::from_waker(Waker::noop());
    {
        let mut run = std::pin::pin!(runtime.execute_with_updates(
            r#"{"code":"tools.probe()"}"#,
            tools.clone(),
            context,
            &mut observer,
        ));
        if let Poll::Ready(execution) = run.as_mut().poll(&mut cx) {
            return Err(format!(
                "admission: Python did not wait for its gate: {execution:?}"
            ));
        }
        let control = runtime.control();
        if gate.attempts.load(Ordering::SeqCst) != 1 || control.quiet() {
            return Err("admission: no active Python call at the gate".to_owned());
        }
        let mut stop = std::pin::pin!(control.terminate_turn(runtime.current_turn(), None));
        if stop.as_mut().poll(&mut cx).is_pending() {
            return Err("admission: termination blocked behind the gate".to_owned());
        }
        gate.refuse.fire();
        let Poll::Ready(execution) = run.as_mut().poll(&mut cx) else {
            return Err("admission: Python did not settle after gate refusal".to_owned());
        };
        refused(
            &execution,
            "Python did not run: could not record the call: simulated gate refusal",
        )?;
    }
    if gate.attempts.load(Ordering::SeqCst) != 1 || observer.0 != 0 || !runtime.quiet() {
        return Err(
            "admission: a refused call retried, emitted updates or stayed active".to_owned(),
        );
    }
    Ok(())
}

fn timeout(
    session: &str,
    tools: &Arc<Probe>,
    clock: &Clock,
    suffix: &str,
    session_context: &Arc<SessionContext>,
) -> Result<(), String> {
    let runtime = CodeModeRuntime::new_with_turn(Arc::default(), Arc::clone(session_context));
    let gate = Arc::new(Admission::default());
    let context = cell_context(session, "timeout").with_cell_gate(Some(gate.clone()));
    let mut run = std::pin::pin!(runtime.execute("tools.probe()", tools.clone(), context));
    if run.as_mut().now_or_never().is_some() || gate.attempts.load(Ordering::SeqCst) != 1 {
        return Err("timeout: Python did not wait at the gate".to_owned());
    }
    if !clock.advance_to_next() {
        return Err("timeout: Python did not arm the session deadline".to_owned());
    }
    let execution = run
        .now_or_never()
        .ok_or_else(|| "timeout: Python outlived the session deadline".to_owned())?;
    refused(&execution, &format!("Python execution timed out{suffix}"))?;
    let cap = session_context
        .bash_timeout_ms()
        .map(std::time::Duration::from_millis);
    let retained = nanocode_code_mode::sim::python_timeout(session_context, cap);
    let expected = format!("Python execution timed out; the session keeps its state{suffix}");
    if retained != expected {
        return Err(format!("timeout: expected {expected:?}, got {retained:?}"));
    }
    Ok(())
}

fn legacy(session: &str, tools: &Arc<Probe>, mut runtime: CodeModeRuntime) -> Result<(), String> {
    let journals = CellJournals::new();
    runtime.set_journals(journals.clone());
    let mut observer = Counted(0);
    let context = cell_context(session, "record");
    let execution = runtime
        .execute_with_updates("tools.probe()", tools.clone(), context, &mut observer)
        .now_or_never()
        .ok_or_else(|| "legacy: recording did not refuse immediately".to_owned())?;
    refused(&execution, "Python cannot record JavaScript cell journals")?;
    runtime.set_legacy_cell_recovery(journals.clone());
    let context = cell_context(session, "wait");
    let waited = runtime
        .wait_with_updates(r#"{"cell_id":"1"}"#, context.as_context(), &mut observer)
        .now_or_never()
        .ok_or_else(|| "legacy: wait did not refuse immediately".to_owned())?;
    refused(
        &waited,
        "Use the stateful `python` tool directly; JavaScript cell waits are unsupported.",
    )?;
    let journal = interrupted(session, tools);
    let recover = || cell_context(session, &journal.origin_call_id);
    let empty = runtime
        .recover_with_updates(tools.clone(), recover(), &mut observer)
        .now_or_never()
        .ok_or_else(|| "legacy: empty recovery stalled".to_owned())?;
    if empty.is_some() {
        return Err(format!("legacy: empty recovery produced {empty:?}"));
    }
    let restore = journals.expect_restore(session);
    {
        let mut recovery =
            std::pin::pin!(runtime.recover_with_updates(tools.clone(), recover(), &mut observer));
        let mut cx = Context::from_waker(Waker::noop());
        if recovery.as_mut().poll(&mut cx).is_ready() || restore.waiting() != 1 {
            return Err("legacy: recovery did not await the pending restore".to_owned());
        }
        restore.restore(vec![journal], None, Default::default());
        let Poll::Ready(Some(execution)) = recovery.as_mut().poll(&mut cx) else {
            return Err("legacy: restored call produced no outcome".to_owned());
        };
        refused(
            &execution,
            "Interrupted JavaScript cells cannot resume in Python. Prior effects are unknown and were not replayed.",
        )?;
    }
    if journals.state(session).running_calls != 1 || observer.0 != 0 || !runtime.quiet() {
        return Err(
            "legacy: recovery altered the running call, emitted updates or stayed active"
                .to_owned(),
        );
    }
    Ok(())
}

fn interrupted(session: &str, tools: &Probe) -> nanocode_code_mode::code_mode::CellJournal {
    let mut journal = held_journal(tools.nested_tool_metadata().into(), 1, session);
    journal.finished = false;
    journal.script = "await tools.probe({})".to_owned();
    journal.calls.push(JournaledCall {
        id: 1,
        call_id: format!("{}/code-1", journal.origin_call_id),
        name: "probe".to_owned(),
        input: json!({}),
        host: false,
        state: JournaledCallState::Running,
    });
    journal
}

fn context(
    home: std::path::PathBuf,
    lease: &nanocode_platform::TemporaryFile,
    settings: SessionSettings,
) -> Result<Arc<SessionContext>, String> {
    let mut context = SessionContext::new(
        home,
        settings,
        Vec::new(),
        SessionShell::Disabled,
        Some(Arc::new(|_, _| {
            Err("no commands in the simulator".to_owned())
        })),
    );
    context.pyrepl = Ok(Python {
        worker: PythonWorker {
            executable: std::env::current_exe()
                .map_err(|error| format!("admission: executable: {error}"))?,
            arguments: Vec::new(),
            lease: PythonLease::Inherited(lease.path().to_owned()),
        },
        host: Arc::new(nanocode_process::NativePythonHost),
    });
    Ok(Arc::new(context))
}

pub(super) fn check(seed: u64, clock: &Clock) -> Result<(), String> {
    let lease = nanocode_platform::TemporaryFile::new()
        .map_err(|error| format!("admission: lease: {error}"))?;
    let home = lease.path().with_added_extension("home");
    let default_context = context(home.clone(), &lease, SessionSettings::default())?;
    let runtime = || CodeModeRuntime::new_with_turn(Arc::default(), Arc::clone(&default_context));
    let session = format!("cell-admission-{seed}");
    let tools = Arc::new(Probe::default());
    std::fs::create_dir(&home).map_err(|error| format!("admission: home: {error}"))?;
    let result = terminate(&session, &tools, runtime())
        .and_then(|()| legacy(&session, &tools, runtime()))
        .and_then(|()| {
            for (advice, suffix) in [
                (None, ""),
                (Some("run in background"), "\nrun in background"),
            ] {
                let settings = SessionSettings {
                    tool_timeout_max_ms: Some(120_000),
                    tool_timeout_error: advice.map(str::to_owned),
                    ..Default::default()
                };
                let ctx = context(home.clone(), &lease, settings)?;
                timeout(&session, &tools, clock, suffix, &ctx)?;
            }
            Ok(())
        });
    std::fs::remove_dir_all(&home).map_err(|error| format!("admission: cleanup: {error}"))?;
    result?;
    if tools.0.load(Ordering::SeqCst) != 0 {
        return Err("admission: a refused or interrupted call dispatched a tool".to_owned());
    }
    Ok(())
}
