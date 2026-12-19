use std::sync::atomic::{AtomicBool, Ordering};

use nanocode_tool_host::{SessionEnvironment, ToolContext};

static HAND_ENVIRONMENT_IGNORED: AtomicBool = AtomicBool::new(false);

pub fn set_hand_environment_ignored(ignored: bool) {
    HAND_ENVIRONMENT_IGNORED.store(ignored, Ordering::SeqCst);
}

pub fn hand_environment_ignored() -> bool {
    HAND_ENVIRONMENT_IGNORED.load(Ordering::Relaxed)
}

pub fn calling_session(
    fixed: Option<&SessionEnvironment>,
    context: ToolContext<'_>,
) -> Option<SessionEnvironment> {
    fixed.cloned().or_else(|| {
        (!hand_environment_ignored())
            .then(|| SessionEnvironment::new(context.session_id(), context.root_session_id()))
    })
}
