#[cfg(not(target_family = "wasm"))]
pub mod claude_bash;
#[cfg(not(target_family = "wasm"))]
pub mod claude_files;
pub mod claude_output;
pub mod code_mode_policy;
#[cfg(not(target_family = "wasm"))]
mod hand;
pub mod notification;
#[doc(hidden)]
pub mod sim;
pub mod tools;
pub mod upstream;

pub use code_mode_policy::HAND_TOOLS;
#[cfg(not(target_family = "wasm"))]
pub use hand::{
    HandFiles, command_web, hand_tools, hand_tools_with, runner_tools, runner_tools_with_executor,
};

pub fn calling_session(
    fixed: Option<&nanocode_tool_host::SessionEnvironment>,
    context: nanocode_tool_host::ToolContext<'_>,
) -> Option<nanocode_tool_host::SessionEnvironment> {
    fixed.cloned().or_else(|| {
        (!crate::sim::mutated(crate::sim::Mutation::HandEnvironmentIgnored)).then(|| {
            nanocode_tool_host::SessionEnvironment::new(
                context.session_id(),
                context.root_session_id(),
            )
        })
    })
}
