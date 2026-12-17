#![deny(rustdoc::broken_intra_doc_links)]
#![cfg_attr(target_family = "wasm", allow(clippy::module_name_repetitions))]

pub mod code_mode;

#[path = "code_mode/description.rs"]
pub mod code_mode_description;

pub mod code_mode_order;

#[path = "code_mode/spec.rs"]
pub mod code_mode_spec;

pub mod embedded;
pub mod remote;
pub mod sim;
mod toolset;

pub use nanocode_image as image;
pub use nanocode_tools::tool;
pub use toolset::{CodeModeToolObservation, CodeModeToolset, shared_tool_metadata};

pub mod contract {
    pub use nanocode_tool_contracts::{
        CellGate, DEFAULT_TOOL_OUTPUT_TOKENS, HistorySource, MCP_DISPATCH_TOOL, SharedHistory,
        Tool, ToolCallFuture, ToolContext, ToolDefinition, ToolError, ToolInput, ToolInputError,
        ToolOutput, ToolOutputBody, ToolOutputContent, ToolOutputWire, ToolProcessTraceWire,
        ToolResult,
    };
}

pub use contract::{
    MCP_DISPATCH_TOOL, Tool, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolOutputBody,
    ToolOutputContent, ToolResult,
};

#[doc(hidden)]
pub mod __private {
    pub use nanocode_tools::__private::*;
}
