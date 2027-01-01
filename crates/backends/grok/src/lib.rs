pub mod compaction;
mod driver;
pub mod durability;
pub mod extract;
pub mod fold;
pub mod harness;
mod lifecycle;
mod nanotools;
pub mod prompts;
#[doc(hidden)]
pub mod sim;
pub mod tools;

pub use compaction::{
    CompactionStrategy, MIN_SUMMARY_SEED_CHARS, build_compacted_history,
    build_compacted_history_with_recent, build_summary_prompt, estimate_tool_specs_tokens,
    extract_recent_messages, format_compact_summary, format_compact_summary_content,
    is_degenerate_summary,
};
pub use durability::{FAMILY, FORMAT, GrokCheckpoint, GrokCheckpointFormat};
pub use extract::GrokExtract;
pub use fold::{
    GrokCompacted, GrokDecision, GrokFold, GrokPinnedTemplate, GrokStepOut, GrokToolOut,
};
pub use harness::{DEFAULT_MODEL, GrokHarness, native_sender};
pub use nanocode_backend_grok_client::{
    Client, CompactResponse, ContentPart, DEFAULT_BASE_URL, DEFAULT_COMPACT_THRESHOLD_PERCENT,
    DEFAULT_MAX_OUTPUT_TOKENS, Endpoint, GROK_4_5, GROK_4_6, GROK_4_7,
    GROK_4_CONTEXT_WINDOW_TOKENS, GROK_5_BETA, GROK_5_CONTEXT_WINDOW_TOKENS, GROK_USER_AGENT,
    GeneratedImage, GrokError, GrokItem, GrokModelSpec, GrokResponse, GrokToolCall, GrokToolSpec,
    GrokUsage, HostedTool, IncompleteReason, KNOWN_MODELS, PINNED_COMPACT_THRESHOLD_PERCENT,
    ResponsesRequest, RetryPolicy, StreamDelta, ToolChoice, VideoGenerationRequest,
    default_auto_compact_threshold_percent, default_context_window, default_max_output_tokens,
    model_spec, normalize_model_id, patch_reasoning_text_types, reasoning_effort_wire,
};
pub use nanocode_backend_grok_tools::{
    Engine, LocalFiles, MEDIA_NAMES, MediaClient, MediaImage, MediaVideoRequest,
    NAMES as CORE_TOOL_NAMES, TodoItem, TodoStatus, ToolRunOutput, description as tool_description,
    parameters as tool_parameters,
};
pub use prompts::{
    AUTO_CONTINUE_PROMPT, build_agents_md_reminder, build_system_prompt, build_user_info,
    model_display_label, wrap_user_query,
};
pub use tools::{ClientMedia, HAND_TOOLS, MEDIA_TOOLS, host_tools, local_tools};
