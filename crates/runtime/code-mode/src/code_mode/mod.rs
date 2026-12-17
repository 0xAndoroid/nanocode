mod local;
pub mod pyrepl;
mod replay;

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
#[cfg(not(target_family = "wasm"))]
use std::{ffi::OsString, path::PathBuf};

use super::{ToolContext, ToolOutputBody};
pub use crate::code_mode_spec::{
    PYTHON_TOOL_NAME, PythonInput, exec_spec, exec_spec_budgeted, exec_spec_with,
    exec_spec_yielding, python_parameters, python_spec, python_spec_with, source_budgeted,
    source_with_options, source_yielding, wait_budgeted, wait_spec, wait_spec_with,
    wait_spec_yielding, wait_yielding,
};
use crate::embedded::OwnedToolContext;
pub use crate::embedded::{
    CodeModeCell, CodeModeExecution, CodeModeNotification, CodeModeObserver, CodeModeUpdate,
    NestedToolCall,
};
pub use crate::{CodeModeToolObservation, CodeModeToolset};
pub use local::LocalCells;
pub use nanocode_cell_journal::JournalEntry;
pub use replay::{
    CELL_JOURNAL_VERSION, CellHold, CellJournal, CellJournalHeader, CellJournalSink,
    CellJournalState, CellJournalUpdate, CellJournals, JournaledCall, JournaledCallState,
    MovedCells, PendingRestore,
};

#[cfg(any(not(target_family = "wasm"), feature = "local-cells"))]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum NestedEdge {
    End,
    Start,
    InstantEnd,
}

#[cfg(any(not(target_family = "wasm"), feature = "local-cells"))]
impl NestedEdge {
    fn end(started_at: u64, ended_at: u64) -> Self {
        if crate::sim::mutated(crate::sim::Mutation::NestedEndsFirst) {
            return Self::End;
        }
        if ended_at == started_at || crate::sim::mutated(crate::sim::Mutation::NestedStartsFirst) {
            return Self::InstantEnd;
        }
        Self::End
    }
}

#[cfg(any(not(target_family = "wasm"), feature = "local-cells"))]
pub(crate) fn nested_overlap(calls: &[NestedToolCall]) -> (u64, u64) {
    let mut edges = calls
        .iter()
        .flat_map(|call| {
            let ended_at = call.started_after_ns.saturating_add(call.duration_ns);
            [
                (call.started_after_ns, NestedEdge::Start),
                (ended_at, NestedEdge::end(call.started_after_ns, ended_at)),
            ]
        })
        .collect::<Vec<_>>();
    edges.sort_unstable();
    let (mut running, mut max_concurrent, mut busy_ns, mut busy_since) =
        (0_u64, 0_u64, 0_u64, 0_u64);
    for (at, edge) in edges {
        if edge == NestedEdge::Start {
            if running == 0 {
                busy_since = at;
            }
            running += 1;
            max_concurrent = max_concurrent.max(running);
        } else {
            running -= 1;
            if running == 0 {
                busy_ns += at - busy_since;
            }
        }
    }
    (busy_ns, max_concurrent)
}

pub use nanocode_tool_contracts::CellGuard;

struct IgnoreCodeModeUpdates;

impl CodeModeObserver for IgnoreCodeModeUpdates {
    fn update(&mut self, _update: CodeModeUpdate<'_>) {}
}

#[derive(Clone)]
pub enum CellJournalMode {
    Recovery(CellJournals),
    Recording(CellJournals),
}

impl CellJournalMode {
    pub const fn journals(&self) -> &CellJournals {
        match self {
            Self::Recording(journals) | Self::Recovery(journals) => journals,
        }
    }
}

pub struct CodeModeRuntime {
    journals: Option<CellJournalMode>,
    engine: Arc<pyrepl::PyReplEngine>,
    current_turn: Arc<AtomicU64>,
}

#[derive(Clone)]
pub struct CodeModeControl {
    engine: Arc<pyrepl::PyReplEngine>,
}

impl Default for CodeModeRuntime {
    fn default() -> Self {
        Self::new_with_turn(Arc::new(AtomicU64::new(0)))
    }
}

impl CodeModeRuntime {
    #[must_use]
    pub fn new_with_turn(current_turn: Arc<AtomicU64>) -> Self {
        Self {
            engine: Arc::new(pyrepl::PyReplEngine::new()),
            current_turn,
            journals: None,
        }
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn set_working_directory(&self, directory: PathBuf) {
        self.engine.set_working_directory(directory);
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn set_process_environment(&self, environment: Arc<Vec<(OsString, OsString)>>) {
        self.engine.set_process_environment(environment);
    }

    pub fn set_journals(&mut self, journals: CellJournals) {
        self.journals = Some(CellJournalMode::Recording(journals));
    }

    pub fn set_legacy_cell_recovery(&mut self, journals: CellJournals) {
        self.journals = Some(CellJournalMode::Recovery(journals));
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn set_nested_call_limit(&mut self, limit: usize) {
        self.engine.set_nested_call_limit(limit);
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn set_cell_guard(&mut self, guard: CellGuard) {
        self.engine.set_cell_guard(guard);
    }

    #[must_use]
    pub fn quiet(&self) -> bool {
        self.engine.quiet()
    }

    #[must_use]
    pub fn control(&self) -> CodeModeControl {
        CodeModeControl {
            engine: Arc::clone(&self.engine),
        }
    }

    pub async fn execute(
        &self,
        source: &str,
        tools: Arc<dyn CodeModeToolset>,
        context: OwnedToolContext,
    ) -> CodeModeExecution {
        let mut ignore = IgnoreCodeModeUpdates;
        self.execute_with_updates(source, tools, context, &mut ignore)
            .await
    }

    pub async fn execute_with_updates(
        &self,
        source: &str,
        tools: Arc<dyn CodeModeToolset>,
        context: OwnedToolContext,
        observer: &mut dyn CodeModeObserver,
    ) -> CodeModeExecution {
        if matches!(self.journals, Some(CellJournalMode::Recording(_))) {
            return failed("Python cannot record JavaScript cell journals".into());
        }
        self.engine.execute(source, tools, context, observer).await
    }

    pub async fn wait(&self, input: &str, context: ToolContext<'_>) -> CodeModeExecution {
        self.wait_with_updates(input, context, &mut IgnoreCodeModeUpdates)
            .await
    }

    pub async fn wait_with_updates(
        &self,
        _input: &str,
        _context: ToolContext<'_>,
        _observer: &mut dyn CodeModeObserver,
    ) -> CodeModeExecution {
        failed(
            "Use the stateful `python` tool directly; JavaScript cell waits are unsupported."
                .into(),
        )
    }

    pub async fn recover_with_updates(
        &self,
        _tools: Arc<dyn CodeModeToolset>,
        context: OwnedToolContext,
        _observer: &mut dyn CodeModeObserver,
    ) -> Option<CodeModeExecution> {
        let journals = self.journals.as_ref()?.journals();
        let error = match journals.has_legacy_cells(&context.session_id).await {
            Ok(false) => return None,
            Ok(true) => "Interrupted JavaScript cells cannot resume in Python. Prior effects are unknown and were not replayed.".to_owned(),
            Err(error) => format!("Cannot check prior cell outcomes: {error}"),
        };
        Some(failed(error))
    }

    pub fn current_turn(&self) -> u64 {
        self.current_turn.load(Ordering::Acquire)
    }
}

const fn failed(error: String) -> CodeModeExecution {
    CodeModeExecution {
        cell: None,
        output: ToolOutputBody::Text(error),
        success: false,
        nested_calls: Vec::new(),
        notifications: Vec::new(),
        truncated: false,
    }
}

impl CodeModeExecution {
    #[must_use]
    pub fn interrupted_before_start(wall_time: f64) -> Self {
        failed(format!(
            "Script interrupted\nWall time {wall_time:.1} seconds\nThe user interrupted this command before it started, so it did not run."
        ))
    }
}

impl CodeModeControl {
    #[must_use]
    pub fn quiet(&self) -> bool {
        self.engine.quiet()
    }

    pub fn begin_turn(&self) {
        self.engine.settle();
    }

    pub fn preempt_turn(&self) {
        self.engine.preempt();
    }

    pub fn settle_preempt(&self) {
        self.engine.settle();
    }

    pub async fn detach_turn(
        &self,
        _turn_id: u64,
        _observer: &mut (dyn FnMut(&str) -> Box<dyn CodeModeObserver> + Send),
    ) {
    }

    pub async fn terminate_turn(
        &self,
        _turn_id: u64,
        _observer: Option<&mut dyn CodeModeObserver>,
    ) {
        self.engine.signal_cancel();
    }

    pub async fn terminate_all(&self, _observer: Option<&mut dyn CodeModeObserver>) {
        self.engine.signal_cancel();
    }
}
