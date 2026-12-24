mod error;
pub use error::EventError;

mod data;
mod observed;
mod payload;
mod text;
mod wire;

#[doc(inline)]
pub use data::OpenAiEvent;
#[doc(inline)]
pub use data::{
    AcceptedInput, AgentEventData, AssistantDelta, AssistantEvent, AssistantMessage,
    AssistantTextBlockEnd, CompactionCompleted, CompactionFailed, CompactionStarted,
    CompactionTicketSettled, CompactionTicketStarted, CompactionTicketTail, ContextEvent,
    ContextNotice, EventUsage, ModelCallCompleted, ModelCallFailed, ModelCallPipeline,
    ModelCallStarted, ModelCallTiming, ModelEvent, ModelWarmupCompleted, ModelWarmupFailed,
    ModelWarmupStarted, RateLimitBucket, RateLimitObserved, ReasoningEvent, ReasoningSummaryDelta,
    RefusalFallback, RunError, RunEvent, RunFailureReason, RunMetrics, RunNotice, RunStarted,
    RunStatus, RunSteered, RunTerminal, StreamStart, TextDeltaRef, ToolCall, ToolEvent,
    ToolInputDelta, ToolNotification, ToolResultEvent, ToolStatus, TransportEvent,
};
pub use observed::{MessagePhases, ModelRetries, Retry, Shown, Streaming};
pub use payload::{AgentOutput, EventPayload, exact_json, exact_raw_value};
pub use text::{AssistantText, AssistantTextUpdate};
pub use wire::{AGENT_EVENT_PROTOCOL_VERSION, AgentEvent, AgentEventKind};
