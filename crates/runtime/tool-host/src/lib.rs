pub use nanocode_code_mode::{code_mode, code_mode_description, code_mode_spec};
pub use nanocode_home::SessionEnvironment;
pub mod image;
pub use nanocode_tools::{
    Tool, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolResult, tool,
};

pub mod contract {
    pub use nanocode_tools::*;
}

pub mod context_steps;
pub mod deadline;
pub mod effects;
pub mod embedded;
mod function_tool;
pub mod hold;
pub use nanocode_types_core::turn_types;

pub type BeforeTool = std::sync::Arc<
    dyn Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), String>> + Send>>
        + Send
        + Sync,
>;

pub(crate) async fn wait_before_tool(before_tool: Option<&BeforeTool>) -> Result<(), ToolOutput> {
    if let Some(before_tool) = before_tool
        && !crate::sim::mutated(crate::sim::Mutation::BeforeToolSkipped)
        && let Err(text) = before_tool().await
    {
        return Err(ToolOutput::error(text));
    }
    Ok(())
}

fn failed_cell(text: String) -> embedded::CodeModeExecution {
    embedded::CodeModeExecution {
        cell: None,
        output: ToolOutput::error(text).output,
        success: false,
        nested_calls: Vec::new(),
        notifications: Vec::new(),
        truncated: false,
        provider_media: false,
    }
}

pub(crate) async fn wait_before_code(
    source: &str,
    before_tool: Option<&BeforeTool>,
    cell_preempted: &nanocode_sync::watch::Sender<bool>,
) -> Option<embedded::CodeModeExecution> {
    if let Err(error) = code_mode::PythonInput::parse_str(source) {
        return Some(failed_cell(error));
    }
    let before_tool = before_tool?;
    if crate::sim::mutated(crate::sim::Mutation::BeforeToolSkipped) {
        return None;
    }
    let mut preempted = cell_preempted.subscribe();
    if *preempted.borrow() {
        return Some(embedded::CodeModeExecution::interrupted_before_start(0.0));
    }
    let wait = before_tool();
    let mut wait = std::pin::pin!(wait);
    let decision = loop {
        nanocode_sync::select! {
            decision = &mut wait => break Some(decision),
            changed = preempted.changed() => {
                if changed.is_err() {
                    break Some(wait.await);
                }
                if *preempted.borrow() {
                    break None;
                }
            }
        }
    };
    match decision {
        None => Some(embedded::CodeModeExecution::interrupted_before_start(0.0)),
        Some(Err(text)) => Some(failed_cell(text)),
        Some(Ok(())) => None,
    }
}

pub trait ToolRecovery: Send + Sync + 'static {
    fn recover<'a>(
        &'a self,
        name: &'a str,
        context: nanocode_tools::ToolContext<'a>,
    ) -> embedded::HostFuture<'a, Option<nanocode_tools::ToolOutput>>;
}

pub use function_tool::{Failure, FunctionHandler, FunctionTool, MaybeSend, TypedHandler};
#[cfg(not(target_family = "wasm"))]
mod escalation;
mod pins;
mod policy;
mod selection;
pub mod sim;
#[cfg(not(target_family = "wasm"))]
pub use escalation::ESCALATION_INPUTS;
pub use nanocode_code_mode::CodeModeToolObservation;
pub use pins::TextPins;
pub use policy::{CodeModeToolPolicy, FileAccess, WorkspaceToolRouting};
#[cfg(not(target_family = "wasm"))]
pub use selection::{AttachTarget, RemoteRunnerTools};
pub use selection::{ToolExposure, ToolSource, Tools, ToolsBuildError, ToolsBuilder};
#[cfg(not(target_family = "wasm"))]
pub mod attachment;
#[cfg(not(target_family = "wasm"))]
pub mod runtime;
#[cfg(not(target_family = "wasm"))]
pub mod workspace_runtime;
#[cfg(not(target_family = "wasm"))]
pub(crate) use nanocode_tools::ToolOutputContent;
#[cfg(not(target_family = "wasm"))]
pub use workspace_runtime::WorkspaceTools;
mod code_mode_order;

pub fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    match payload.downcast::<String>() {
        Ok(message) => *message,
        Err(payload) => payload.downcast::<&'static str>().map_or_else(
            |_| "non-string panic payload".to_owned(),
            |message| (*message).to_owned(),
        ),
    }
}

#[cfg(target_family = "wasm")]
pub mod runtime {
    pub use crate::embedded::{
        EmbeddedToolRuntime as ToolRuntime, EmbeddedToolRuntimeControl as ToolRuntimeControl,
        OwnedToolContext,
    };
    pub use crate::{ToolExposure, ToolSource, Tools, ToolsBuildError, ToolsBuilder};
}

#[doc(hidden)]
pub mod host {
    #[cfg(not(target_family = "wasm"))]
    pub use crate::runtime::RoutingCatalog;
    pub use crate::selection::normalize_public_tool_name;
    #[cfg(not(target_family = "wasm"))]
    pub use crate::selection::{PublicToolCatalogError, validate_public_tool_catalog_names};
}

#[doc(hidden)]
pub mod __private {
    pub use nanocode_tools::__private::*;

    pub fn python_only_refusal(
        name: &str,
        settings: &nanocode_home::SessionSettings,
    ) -> Option<String> {
        (name != crate::code_mode::PYTHON_TOOL_NAME && settings.python_only == Some(true))
            .then(|| python_tool_hint(name))
    }

    pub fn python_tool_hint(name: &str) -> String {
        if crate::sim::mutated(crate::sim::Mutation::PythonOnlyNoHint) {
            return format!("unsupported direct tool call: {name}");
        }
        format!(
            "{name} is not a top-level tool; no handler was invoked. Use the `python` tool. \
             Inspect `tools.list()` and call `tools.call({name:?}, ...)` from Python."
        )
    }

    pub fn model_contract(
        runtime: &crate::runtime::ToolRuntime,
        session_id: &str,
    ) -> (Vec<crate::ToolDefinition>, Vec<(String, String)>) {
        runtime.model_contract(session_id)
    }

    pub fn try_model_contract(
        runtime: &crate::runtime::ToolRuntime,
        session_id: &str,
    ) -> Result<crate::ModelContract, String> {
        runtime.try_model_contract(session_id)
    }
}

pub use nanocode_types_core::StagedToolDescription;

pub type ModelContract = (Vec<ToolDefinition>, Vec<(String, String)>);

pub struct CompactionModelSpecs {
    pub specs: Vec<ToolDefinition>,
    pub staged: Option<StagedToolDescription>,
}

fn description_override(definition: ToolDefinition, lines: Option<&str>) -> ToolDefinition {
    if let Some(lines) = lines
        && definition.name() == nanocode_tools::MCP_DISPATCH_TOOL
    {
        definition.with_description(lines.to_owned())
    } else {
        definition
    }
}

impl runtime::ToolRuntime {
    pub const EXECUTION_DISABLED: &str = "tool execution is disabled on transient forks";

    #[cfg(target_family = "wasm")]
    #[must_use]
    pub const fn is_execution_denied(&self, _session_id: &str) -> bool {
        false
    }

    pub async fn compaction_model_specs(
        &self,
        session_id: &str,
        transient: bool,
    ) -> Result<CompactionModelSpecs, String> {
        #[cfg(not(target_family = "wasm"))]
        if !transient
            && let Some(stage) = self
                .providers()
                .iter()
                .find_map(|p| p.stage_compaction_description(session_id))
        {
            let staged = stage.await?;
            let specs = self.install_specs(session_id, Some(&staged.lines))?;
            return Ok(CompactionModelSpecs {
                specs,
                staged: Some(staged),
            });
        }
        #[cfg(target_family = "wasm")]
        let _ = transient;
        Ok(CompactionModelSpecs {
            specs: self.install_specs(session_id, None)?,
            staged: None,
        })
    }

    pub fn commit_compaction_mcp_description(
        &self,
        session_id: &str,
        staged: &StagedToolDescription,
    ) {
        #[cfg(not(target_family = "wasm"))]
        for provider in self.providers() {
            provider.commit_compaction_description(session_id, staged);
        }
        #[cfg(target_family = "wasm")]
        let _ = (session_id, staged);
    }
}
