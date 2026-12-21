use std::{path::Path, sync::Arc};

use nanocode_home::{Diagnostic, Level, SessionContext, combine_instructions};
use nanocode_trace::warn;

pub(crate) fn load_global_instructions(nanocode_home: Option<&Path>) -> Option<Arc<str>> {
    let global = nanocode_home::global_instructions_cached(nanocode_home?);
    report(&global.diagnostics);
    global.combined().map(Arc::from)
}

pub(super) fn load_instructions(
    workspace: &Path,
    global_instructions: Option<&str>,
    session_context: &SessionContext,
) -> Option<String> {
    combine_instructions(
        global_instructions,
        load_project_instructions(workspace, session_context).as_deref(),
    )
}

fn load_project_instructions(workspace: &Path, session_context: &SessionContext) -> Option<String> {
    let instructions = session_context.project_instructions_cached(workspace);
    report(&instructions.diagnostics);
    instructions.combined()
}

fn report(diagnostics: &[Diagnostic]) {
    for diagnostic in diagnostics {
        if matches!(diagnostic.level, Level::Warning) {
            warn!(
                path = %diagnostic.path.display(),
                message = %diagnostic.message,
                "instruction file skipped"
            );
        }
    }
}
