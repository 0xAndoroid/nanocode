mod error;
pub use error::EventError;

mod billing;
mod data;
mod failure;
mod observed;
mod payload;
mod text;
mod wire;

pub use billing::{ModelCallBilling, ModelCallCost};
#[doc(inline)]
pub use data::OpenAiEvent;
#[doc(inline)]
pub use data::{
    AcceptedInput, AgentEventData, AssistantDelta, AssistantEvent, AssistantMessage,
    CompactionCompleted, CompactionFailed, CompactionStarted, ContextEvent, ContextNotice,
    EventUsage, ModelCallCompleted, ModelCallContextWindow, ModelCallFailed, ModelCallPipeline,
    ModelCallStarted, ModelCallTiming, ModelEvent, ModelWarmupCompleted, ModelWarmupFailed,
    ModelWarmupStarted, ReasoningEvent, ReasoningSummaryDelta, RunError, RunEvent, RunMetrics,
    RunNotice, RunStarted, RunStatus, RunSteered, RunTerminal, TextDeltaRef, ToolCall, ToolEvent,
    ToolInputDelta, ToolNotification, ToolResultEvent, ToolStatus, TransportEvent,
};
pub use failure::{RunFailure, RunFailureKind};
pub use observed::{MessagePhases, ModelRetries, Retry, Shown, Streaming};
pub use payload::{EventPayload, exact_json, exact_raw_value};
pub use text::{AssistantText, AssistantTextUpdate};
pub use wire::{AGENT_EVENT_PROTOCOL_VERSION, AgentEvent, AgentEventKind};
