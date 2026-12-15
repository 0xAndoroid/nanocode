mod local;
pub mod pyrepl;
#[allow(dead_code)]
mod replay;

use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};
#[cfg(not(target_family = "wasm"))]
use std::{ffi::OsString, path::PathBuf};

use nanocode_sync::{Atom, oneshot};
use serde_json::value::RawValue;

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

#[cfg(not(target_family = "wasm"))]
pub(crate) fn spawn(future: impl std::future::Future<Output = ()> + Send + 'static) {
    nanocode_platform::spawn(future);
}

#[cfg(target_family = "wasm")]
pub(crate) fn spawn(future: impl std::future::Future<Output = ()> + 'static) {
    nanocode_platform::spawn_local(future);
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn spawn_owner(
    future: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    nanocode_platform::Handle::try_current()
        .map_err(std::io::Error::other)?
        .spawn(future);
    Ok(())
}

#[cfg(target_family = "wasm")]
pub(crate) fn spawn_owner(
    future: impl std::future::Future<Output = ()> + 'static,
) -> std::io::Result<()> {
    nanocode_platform::spawn_local(future);
    Ok(())
}

pub(crate) async fn answer<R>(
    mut reply: oneshot::Sender<R>,
    work: impl std::future::Future<Output = R>,
) {
    if reply.is_closed() {
        return;
    }
    let output = {
        let work = std::pin::pin!(work);
        let abandoned = std::pin::pin!(reply.closed());
        match nanocode_sync::future::select(work, abandoned).await {
            nanocode_sync::future::Either::Left((output, _)) => Some(output),
            nanocode_sync::future::Either::Right(_) => None,
        }
    };
    if let Some(output) = output {
        let _ = reply.send(output);
    }
}

static CELL_MEMORY: AtomicUsize = AtomicUsize::new(0);
static INTERRUPT_CHECKS: AtomicU64 = AtomicU64::new(0);

#[must_use]
pub fn cell_memory() -> usize {
    CELL_MEMORY.load(Ordering::Relaxed)
}

pub fn set_cell_memory(bytes: usize) {
    CELL_MEMORY.store(bytes, Ordering::Relaxed);
}

pub fn set_interrupt_checks(checks: u64) {
    INTERRUPT_CHECKS.store(checks, Ordering::Relaxed);
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn nested_overlap(calls: &[NestedToolCall]) -> (u64, u64) {
    let mut intervals: Vec<(u64, u64)> = calls
        .iter()
        .map(|call| {
            (
                call.started_after_ns,
                call.started_after_ns.saturating_add(call.duration_ns),
            )
        })
        .collect();
    intervals.sort_unstable();
    let total: u64 = calls.iter().map(|call| call.duration_ns).sum();
    let mut covered: u64 = 0;
    let mut current: Option<(u64, u64)> = None;
    for (start, end) in intervals {
        match current {
            Some((cur_start, cur_end)) if start <= cur_end => {
                current = Some((cur_start, cur_end.max(end)));
            }
            Some((cur_start, cur_end)) => {
                covered = covered.saturating_add(cur_end.saturating_sub(cur_start));
                current = Some((start, end));
            }
            None => current = Some((start, end)),
        }
    }
    if let Some((cur_start, cur_end)) = current {
        covered = covered.saturating_add(cur_end.saturating_sub(cur_start));
    }
    (total, covered)
}

#[derive(Clone, Copy, Debug)]
pub struct CellGuard {
    pub calls_per_tool: u64,
    pub refused_before_stop: usize,
    pub failing_streak: usize,
    pub failing_stall: Duration,
}

struct IgnoreCodeModeUpdates;

impl CodeModeObserver for IgnoreCodeModeUpdates {
    fn update(&mut self, _update: CodeModeUpdate<'_>) {}
}

pub struct CodeModeRuntime {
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

    #[must_use]
    pub fn with_stored(self, _stored: Arc<Atom<HashMap<String, Arc<RawValue>>>>) -> Self {
        self
    }

    #[must_use]
    pub fn with_prelude(self, _prelude: Arc<str>) -> Self {
        self
    }

    #[must_use]
    pub fn with_journals(self, _journals: CellJournals) -> Self {
        self
    }

    pub fn set_journals(&mut self, _journals: CellJournals) {}

    pub fn set_nested_call_limit(&mut self, _limit: usize) {}

    pub fn set_cell_guard(&mut self, _guard: CellGuard) {}

    pub fn set_default_yield(&mut self, _after: Duration) {}

    pub fn set_exec_yield(&mut self, _after: Duration) {}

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

    pub async fn adopt(&self, _tools: Arc<dyn CodeModeToolset>, _context: &OwnedToolContext) {}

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
        self.engine.execute(source, tools, context, observer).await
    }

    pub async fn wait_with_updates(
        &self,
        _input: &str,
        _context: ToolContext<'_>,
        _observer: &mut dyn CodeModeObserver,
    ) -> CodeModeExecution {
        CodeModeExecution {
            cell: None,
            output: ToolOutputBody::Text(
                "JavaScript code mode `wait` has been removed; use the stateful `python` tool directly."
                    .to_owned(),
            ),
            success: false,
            nested_calls: Vec::new(),
            notifications: Vec::new(),
            truncated: false,
        }
    }

    #[must_use]
    pub const fn never_recorded(&self, _session_id: &str, _call_id: &str) -> bool {
        false
    }

    pub async fn recover_with_updates(
        &self,
        _tools: Arc<dyn CodeModeToolset>,
        _context: OwnedToolContext,
        _observer: &mut dyn CodeModeObserver,
    ) -> Option<CodeModeExecution> {
        None
    }

    pub fn current_turn(&self) -> u64 {
        self.current_turn.load(Ordering::Acquire)
    }
}

impl CodeModeControl {
    #[must_use]
    pub fn quiet(&self) -> bool {
        self.engine.quiet()
    }

    pub fn begin_turn(&self) {}

    pub fn preempt_turn(&self) {
        self.engine.signal_cancel();
    }

    pub fn settle_preempt(&self) {}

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
