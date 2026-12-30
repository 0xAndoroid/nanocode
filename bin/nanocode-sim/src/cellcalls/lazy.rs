use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use nanocode_code_mode::embedded::CodeModeExecution;
use nanocode_code_mode::embedded::HostFuture;
use nanocode_code_mode::{ToolContext, ToolOutput};
use serde_json::{Value, json};

use super::{Clock, cell_context, spin};

const READ: &str = "r";
const EXTERNAL: &str = "x";

#[derive(Default)]
struct Effects {
    passed: AtomicBool,
    execs: AtomicU64,
    ended: AtomicU64,
    externals: AtomicU64,
    ungated: AtomicU64,
}

impl nanocode_tool_runtime::effects::EffectGate for Effects {
    fn effect(&self, tool: &str) -> nanocode_tool_runtime::effects::EffectClass {
        if tool == READ {
            nanocode_tool_runtime::effects::EffectClass::None
        } else {
            nanocode_tool_runtime::effects::EffectClass::External
        }
    }

    fn before<'a>(
        &'a self,
        call: nanocode_tool_runtime::effects::EffectCall<'a>,
    ) -> HostFuture<'a, Result<(), String>> {
        if call.tool == "exec" {
            self.execs.fetch_add(1, Ordering::SeqCst);
            self.passed.store(true, Ordering::SeqCst);
        }
        Box::pin(async { Ok(()) })
    }

    fn after<'a>(&'a self, _call_id: &'a str, _output: &'a ToolOutput) -> HostFuture<'a, ()> {
        self.ended.fetch_add(1, Ordering::SeqCst);
        Box::pin(async {})
    }
}

struct Hosted(Arc<Effects>);

impl nanocode_tool_runtime::FunctionHandler for Hosted {
    fn call<'a>(
        &'a self,
        name: &'a str,
        _input: Value,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<Value, String>> {
        if name == EXTERNAL {
            self.0.externals.fetch_add(1, Ordering::SeqCst);
            if !self.0.passed.load(Ordering::SeqCst) {
                self.0.ungated.fetch_add(1, Ordering::SeqCst);
            }
        }
        Box::pin(async { Ok(json!("ran")) })
    }
}

fn hosted(seed: u64, clock: &Clock, (wrapped, routed): (bool, bool)) -> Result<(), String> {
    let effects = Arc::new(Effects::default());
    let tools = nanocode_tool_runtime::Tools::builder()
        .build()
        .map_err(|error| format!("cell_gate: tools: {error:?}"))?;
    let tools = if routed {
        let executors = nanocode_code_mode::remote::CodeModeExecutors::new();
        let local: Arc<str> = Arc::from("local");
        executors.insert(
            Arc::clone(&local),
            Arc::new(crate::simpython::SimPythonHost::new())
                as Arc<dyn nanocode_code_mode::embedded::CodeModeHost>,
        );
        executors.set_default(Some(local));
        tools.code_mode_host(executors)
    } else {
        tools.code_mode_host(crate::simpython::SimPythonHost::new())
    };
    let label = match (wrapped, routed) {
        (true, false) => "native",
        (false, false) => "embedded",
        (true, true) => "native routed",
        (false, true) => "embedded routed",
    };
    let tools = tools.with_default_effect_gate(
        Arc::clone(&effects) as Arc<dyn nanocode_tool_runtime::effects::EffectGate>
    );
    let builtin = [READ, EXTERNAL]
        .map(|name| {
            Arc::new(nanocode_tool_runtime::FunctionTool::new(
                name,
                name,
                json!({"type": "object", "properties": {}}),
                Arc::new(Hosted(Arc::clone(&effects))),
            )) as Arc<dyn nanocode_tool_runtime::Tool>
        })
        .to_vec();
    let session = format!("cell-gate-hosted-{seed}-{wrapped}-{routed}");
    let mut spawned = Vec::new();
    let mut cell = |source: &str, call: &str| -> Result<CodeModeExecution, String> {
        let context = cell_context(&session, call);
        let execution = if wrapped {
            let runtime = nanocode_tool_runtime::runtime::ToolRuntime::new_with_tools(
                std::env::temp_dir(),
                builtin.clone(),
                &tools,
                crate::context(),
            );
            let exec = runtime.execute_code_owned(source, context);
            let mut exec = std::pin::pin!(exec);
            spin(&mut exec, &mut spawned, clock)
        } else {
            let runtime = nanocode_tool_runtime::embedded::EmbeddedToolRuntime::new_with_tools(
                std::env::temp_dir(),
                builtin.clone(),
                &tools,
            );
            let exec = runtime.execute_code_owned(source, context);
            let mut exec = std::pin::pin!(exec);
            spin(&mut exec, &mut spawned, clock)
        };
        execution
            .ok_or_else(|| format!("cell_gate: the hosted cell {call} never finished"))?
            .map_err(|error| format!("cell_gate: the hosted cell {call} failed: {error:?}"))
    };
    let read = cell("tools.r()\nprint('read')", "exec-hosted-read")?;
    let (execs, ended) = (
        effects.execs.load(Ordering::SeqCst),
        effects.ended.load(Ordering::SeqCst),
    );
    if !read.success || execs != 1 || ended != 1 {
        return Err(format!(
            "cell_gate: a read cell on the {label} runtime gated exec {execs} times and ended {ended} gates (success {})",
            read.success
        ));
    }
    effects.passed.store(false, Ordering::SeqCst);
    let external = cell(
        "tools.r()\ntools.x()\nprint('external')",
        "exec-hosted-external",
    )?;
    let (execs, ended) = (
        effects.execs.load(Ordering::SeqCst),
        effects.ended.load(Ordering::SeqCst),
    );
    let (externals, ungated) = (
        effects.externals.load(Ordering::SeqCst),
        effects.ungated.load(Ordering::SeqCst),
    );
    if !external.success || execs != 2 || ended != 2 || externals != 1 || ungated != 0 {
        return Err(format!(
            "cell_gate: an external cell on the {label} runtime gated exec {execs} times, ended {ended} gates and ran {externals} external calls, {ungated} before its gate (success {})",
            external.success
        ));
    }
    Ok(())
}

pub(super) fn lazy_gate(seed: u64, clock: &Clock, ungated: bool) -> Result<(), String> {
    nanocode_tool_runtime::sim::mutate(if ungated {
        nanocode_tool_runtime::sim::Mutation::CellsUngated
    } else {
        nanocode_tool_runtime::sim::Mutation::None
    });
    let hosts = [(false, false), (true, false), (false, true), (true, true)]
        .into_iter()
        .try_for_each(|host| hosted(seed, clock, host));
    nanocode_tool_runtime::sim::mutate(nanocode_tool_runtime::sim::Mutation::None);
    hosts
}
