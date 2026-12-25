use crate::anthropic::{self, AnthropicEndpoint};
use crate::durability::{FAMILY, PiCheckpointPayload, decode_messages, prompt_messages};
use crate::fold::ContextSteps;
use crate::fold::{
    ENDED_AFTER_TOOLS, ForkBoundary, MAX_OUTPUT_CONTINUATIONS, OUTPUT_CONTINUATION_PROMPT,
    PI_TOOL_LOG_FORMAT, PiCompacted, PiDecision, PiFold, PiPinnedTemplate, Settling, TurnEnd,
    before_trailing_users, compacted_boundary, compacted_messages, compacted_steps, output_limit,
    successful_stop,
};
use crate::google::{self, GoogleEndpoint};
use crate::openai::{self, OpenAiEndpoint};
use crate::prompts::{
    ContextFile, DEFAULT_KEEP_RECENT_TOKENS, DEFAULT_RESERVE_TOKENS, SUMMARIZATION_PROMPT,
    SUMMARIZATION_SYSTEM_PROMPT, SystemPromptOptions, TURN_PREFIX_SUMMARIZATION_PROMPT,
    UPDATE_SUMMARIZATION_PROMPT, build_system_prompt,
};
use crate::retry::{Call, ProviderFailure};
use crate::tools::tool_output_to_pi_content;
use crate::types::{
    CacheRetention, PiContent, PiMessage, PiModelResponse, PiToolSpec, PiUsage, ProviderKind,
    default_context_window, default_max_output_tokens, estimate_messages_tokens,
    estimate_model_messages_tokens, has_preservable_reasoning,
};
use nanocode_agent_core::{
    Agent, AgentHandle, AgentSessionContext, Capabilities, ForkRequest, HarnessFamily, Lineage,
    ModelSelection, Mutability, NanocodeError, Persistence, Result, SessionCheckpoint, SideAnswer,
    SpawnOptions, SteerPriority, Thinking, TurnResult,
    backend::{
        BackendFuture, BackendPrompt, BackendPromptRoute, BackendTurn, BackendTurnKey,
        CompactionContent, CompactionStatus, ContextBudget, LifecycleBackend,
        StagedToolDescription, SteerReceiptStatus,
    },
    compaction::{
        AtBoundary, Captured, CompactionCut, CompactionFuture, CompactionInstalled,
        CompactionOwner, CompactionRun, CompactionTail, CompactionTrigger, Compactions, Compactor,
        ContextLoad, Install, InstalledCompaction, LiveInstructions, Preparation,
        PreparedCompaction, SummaryUsage, Ticket, TurnMark, prepared,
    },
    events::{AgentEventKind, AgentEventPublisher, AgentEvents, OpenToolCalls},
    input::{Prompt, PromptInput, PromptMessage, UserInput},
};
use nanocode_durability::{
    DurableOwner, EncodedPayload, StoreError, agent_error,
    facts::{
        BlockRef, Decision, EffectResult, Fact, FactLog, FoldError, Folded, ForkPolicy, Intent,
        IntentTarget, ModelOut, OwnedFact, commit_fact_with, fold_facts,
    },
};
use nanocode_gatelog::Hash;
use nanocode_http::layer::Sender;
use nanocode_sync::future::{Either, select};
use nanocode_sync::{Atom, Signal, Slot, join_in_order, watch};
use nanocode_tool_contracts::{ToolContext, ToolDefinition, ToolInput};
use nanocode_tool_host::embedded::NestedToolRoute;
use nanocode_tool_host::runtime::ToolRuntime;
use nanocode_types::events::EventPayload;
use nanocode_types::preview;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};

const OPEN: u8 = 0;
const CLOSING: u8 = 1;
const STOPPED: u8 = 2;

const MAX_OVERFLOW_COMPACTION_RECOVERIES: u32 = 2;
const MAX_COMPACTION_TRANSCRIPT_BYTES: usize = 400_000;
pub const COMPACTION_TOOL_RESULT_MAX_CHARS: usize = 2_000;
const MAX_CONSECUTIVE_IDENTICAL_TOOL_ERRORS: usize = 8;

pub fn find_compaction_split_index(
    messages: &[PiMessage],
    keep_recent_tokens: u64,
) -> Option<usize> {
    if messages.len() < 4 {
        return None;
    }
    let mut keep_tokens = 0u64;
    let mut split_idx = None;
    let mut inside_batch = matches!(
        messages[..before_trailing_users(messages)].last(),
        Some(PiMessage::ToolResult { .. })
    );
    for idx in (1..messages.len()).rev() {
        let est = estimate_messages_tokens(&messages[idx..=idx]);
        if keep_tokens + est > keep_recent_tokens && split_idx.is_some() {
            break;
        }
        keep_tokens = keep_tokens.saturating_add(est);
        match messages[idx] {
            PiMessage::ToolResult { .. } => inside_batch = true,
            PiMessage::Assistant { .. } => inside_batch = false,
            PiMessage::User { .. } => {}
        }
        if !inside_batch {
            split_idx = Some(idx);
        }
    }
    split_idx.filter(|&idx| idx > 0 && idx < messages.len())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactionPlan {
    pub split_idx: usize,
    pub history_start: usize,
    pub turn_start_idx: Option<usize>,
    pub previous_summary: Option<String>,
}

pub fn extract_previous_summary(message: &PiMessage) -> Option<String> {
    let PiMessage::User { content } = message else {
        return None;
    };
    let text = content
        .iter()
        .filter_map(|block| match block {
            PiContent::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    let start_tag = "<summary>\n";
    let end_tag = "\n</summary>";
    let start = text.find(start_tag)? + start_tag.len();
    let end = text[start..].rfind(end_tag)? + start;
    let inner = text[start..end].trim();
    if inner.is_empty() {
        None
    } else {
        Some(inner.to_owned())
    }
}

pub fn plan_compaction_split(
    messages: &[PiMessage],
    keep_recent_tokens: u64,
) -> Option<CompactionPlan> {
    let split_idx = find_compaction_split_index(messages, keep_recent_tokens)?;
    let previous_summary = messages.first().and_then(extract_previous_summary);
    let history_start = usize::from(previous_summary.is_some());
    let is_turn_start = matches!(messages[split_idx], PiMessage::User { .. });
    let turn_start_idx = if is_turn_start {
        None
    } else {
        (history_start..split_idx)
            .rev()
            .find(|&idx| matches!(messages[idx], PiMessage::User { .. }))
    };
    Some(CompactionPlan {
        split_idx,
        history_start,
        turn_start_idx,
        previous_summary,
    })
}

pub fn truncate_tool_result_for_summary(text: &str) -> String {
    let total_chars = text.chars().count();
    if total_chars <= COMPACTION_TOOL_RESULT_MAX_CHARS {
        return text.to_owned();
    }
    let head: String = text
        .chars()
        .take(COMPACTION_TOOL_RESULT_MAX_CHARS)
        .collect();
    let omitted = total_chars - COMPACTION_TOOL_RESULT_MAX_CHARS;
    format!("{head}\n\n[... {omitted} more characters truncated]")
}

fn truncate_compaction_transcript(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let head_budget = max_bytes / 3;
    let tail_budget = max_bytes.saturating_sub(head_budget);
    let head_end = text.floor_char_boundary(head_budget);
    let tail_start = text.ceil_char_boundary(text.len().saturating_sub(tail_budget));
    let omitted = text
        .len()
        .saturating_sub(head_end + (text.len() - tail_start));
    format!(
        "{}...[{} bytes truncated]...{}",
        &text[..head_end],
        omitted,
        &text[tail_start..]
    )
}

pub fn serialize_messages_for_summary(messages: &[PiMessage]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for msg in messages {
        match msg {
            PiMessage::User { content } => {
                let text = content
                    .iter()
                    .filter_map(|block| match block {
                        PiContent::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("");
                if !text.is_empty() {
                    parts.push(format!("[User]: {text}"));
                }
            }
            PiMessage::Assistant { content, .. } => {
                let mut text_parts = Vec::new();
                let mut tool_calls = Vec::new();
                for block in content {
                    match block {
                        PiContent::Text { text } if !text.is_empty() => {
                            text_parts.push(text.as_str());
                        }
                        PiContent::ToolCall {
                            name, arguments, ..
                        } => {
                            let args_str = arguments
                                .as_object()
                                .map(|obj| {
                                    obj.iter()
                                        .map(|(k, v)| {
                                            let rendered = v
                                                .as_str()
                                                .map_or_else(|| v.to_string(), ToOwned::to_owned);
                                            format!("{k}={rendered}")
                                        })
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                })
                                .unwrap_or_else(|| arguments.to_string());
                            tool_calls.push(format!("{name}({args_str})"));
                        }
                        _ => {}
                    }
                }
                if !text_parts.is_empty() {
                    parts.push(format!("[Assistant]: {}", text_parts.join("\n")));
                }
                if !tool_calls.is_empty() {
                    parts.push(format!("[Assistant tool calls]: {}", tool_calls.join("; ")));
                }
            }
            PiMessage::ToolResult { content, .. } => {
                let text = content
                    .iter()
                    .filter_map(|c| match c {
                        PiContent::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("");
                if !text.is_empty() {
                    parts.push(format!(
                        "[Tool result]: {}",
                        truncate_tool_result_for_summary(&text)
                    ));
                }
            }
        }
    }
    truncate_compaction_transcript(&parts.join("\n\n"), MAX_COMPACTION_TRANSCRIPT_BYTES)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FileOps {
    pub read: std::collections::BTreeSet<String>,
    pub written: std::collections::BTreeSet<String>,
    pub edited: std::collections::BTreeSet<String>,
}

fn extract_tag_lines(text: &str, tag: &str) -> Vec<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let Some(start) = text.find(&open) else {
        return Vec::new();
    };
    let rest = &text[start + open.len()..];
    let Some(end) = rest.find(&close) else {
        return Vec::new();
    };
    rest[..end]
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

pub fn extract_file_ops(messages: &[PiMessage], previous_summary: Option<&str>) -> FileOps {
    let mut ops = FileOps::default();
    if let Some(prev) = previous_summary {
        for path in extract_tag_lines(prev, "read-files") {
            ops.read.insert(path);
        }
        for path in extract_tag_lines(prev, "modified-files") {
            ops.edited.insert(path);
        }
    }
    for msg in messages {
        let PiMessage::Assistant { content, .. } = msg else {
            continue;
        };
        for block in content {
            let PiContent::ToolCall {
                name, arguments, ..
            } = block
            else {
                continue;
            };
            let Some(path) = arguments.get("path").and_then(Value::as_str) else {
                continue;
            };
            match name.as_str() {
                "read" => {
                    ops.read.insert(path.to_owned());
                }
                "write" => {
                    ops.written.insert(path.to_owned());
                }
                "edit" => {
                    ops.edited.insert(path.to_owned());
                }
                _ => {}
            }
        }
    }
    ops
}

pub fn format_file_ops_xml(ops: &FileOps) -> String {
    let mut modified: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for path in &ops.edited {
        modified.insert(path.as_str());
    }
    for path in &ops.written {
        modified.insert(path.as_str());
    }
    let read_only: Vec<&str> = ops
        .read
        .iter()
        .map(String::as_str)
        .filter(|path| !modified.contains(path))
        .collect();
    let modified_list: Vec<&str> = modified.into_iter().collect();
    let mut out = String::new();
    if !read_only.is_empty() {
        out.push_str(&format!(
            "\n\n<read-files>\n{}\n</read-files>",
            read_only.join("\n")
        ));
    }
    if !modified_list.is_empty() {
        out.push_str(&format!(
            "\n\n<modified-files>\n{}\n</modified-files>",
            modified_list.join("\n")
        ));
    }
    out
}

pub fn build_compaction_prompt(transcript: &str, previous_summary: Option<&str>) -> String {
    let mut prompt = format!("<conversation>\n{transcript}\n</conversation>\n\n");
    if let Some(prev) = previous_summary {
        prompt.push_str(&format!(
            "<previous-summary>\n{prev}\n</previous-summary>\n\n{UPDATE_SUMMARIZATION_PROMPT}"
        ));
    } else {
        prompt.push_str(SUMMARIZATION_PROMPT);
    }
    prompt
}

pub fn build_turn_prefix_prompt(transcript: &str) -> String {
    format!("<conversation>\n{transcript}\n</conversation>\n\n{TURN_PREFIX_SUMMARIZATION_PROMPT}")
}

pub fn validate_compaction_response(response: &PiModelResponse, label: &str) -> Result<String> {
    let stop = response.stop_reason.as_deref().map(str::to_ascii_lowercase);
    if stop.as_deref().is_some_and(output_limit) {
        return Err(NanocodeError::InvalidRequest(format!(
            "{label} failed: generation hit the token cap and the summary is incomplete"
        )));
    }
    if !successful_stop(response.provider, stop.as_deref()) {
        return Err(NanocodeError::InvalidRequest(format!(
            "{label} failed: no successful completion (stop_reason={stop:?})"
        )));
    }
    if !response.tool_calls().is_empty() {
        return Err(NanocodeError::InvalidRequest(format!(
            "{label} failed: model attempted a tool call during summarization"
        )));
    }
    let text = response.text();
    if text.trim().is_empty() {
        return Err(NanocodeError::InvalidRequest(format!(
            "{label} failed: empty summary response"
        )));
    }
    Ok(text)
}
const EMPTY_RESPONSE: &str = "Pi model returned an empty response with no tool calls";
const NOTICE_OPEN: &str = "<system-reminder>\n";
const NOTICE_CLOSE: &str = "\n</system-reminder>";
const EMPTY_TURN_RECOVERY_PROMPT: &str = "Your previous response contained no output or tool calls. Continue working on the task or provide your final verified summary.";
const INCOMPLETE_TURN_NUDGE_PROMPT: &str = "You indicated work is still unfinished or unverified. Diagnose the blocker and complete and verify the remaining work before finishing.";

const fn calibrated_tokens(est_now: u64, last_input_tokens: u64, last_est_tokens: u64) -> u64 {
    if last_input_tokens > 0 {
        last_input_tokens.saturating_add(est_now.saturating_sub(last_est_tokens))
    } else {
        est_now
    }
}

fn upstream_trigger(window: u64) -> Option<u64> {
    (window > DEFAULT_RESERVE_TOKENS).then(|| window - DEFAULT_RESERVE_TOKENS + 1)
}

fn turn_recovery_prompt(
    text: &str,
    settings: &nanocode_process_contracts::SessionSettings,
    empty_recovered: &mut bool,
    incomplete_nudged: &mut bool,
) -> Option<&'static str> {
    if text.trim().is_empty() && !*empty_recovered {
        *empty_recovered = true;
        return Some(EMPTY_TURN_RECOVERY_PROMPT);
    }
    if !*incomplete_nudged
        && settings.persistence_nudge != Some(false)
        && nanocode_tool_host::deadline::admits_incomplete(text)
    {
        *incomplete_nudged = true;
        return Some(INCOMPLETE_TURN_NUDGE_PROMPT);
    }
    None
}

fn reasoning_mode(model: &str, provider: ProviderKind, thinking: Thinking) -> &'static str {
    if thinking == Thinking::None {
        "disabled"
    } else {
        match provider {
            ProviderKind::Anthropic => {
                if anthropic::supports_adaptive_thinking(model) {
                    "adaptive"
                } else {
                    "budget"
                }
            }
            ProviderKind::OpenAi => "standard",
            ProviderKind::Google => {
                if google::uses_google_thinking_level(model) {
                    "level"
                } else {
                    "budget"
                }
            }
        }
    }
}

fn run_started_payload(model: &str, provider: ProviderKind, thinking: Thinking) -> Value {
    json!({
        "model": model,
        "reasoning_mode": reasoning_mode(model, provider, thinking),
        "effort": thinking.as_str(),
        "transport": provider.transport_label(),
        "orchestration": FAMILY,
    })
}

pub struct DriverConfig {
    pub transient: bool,
    pub session_id: String,
    pub lineage: Lineage,
    pub(crate) events: AgentEventPublisher,
    pub workspace: PathBuf,
    pub model: ModelSelection,
    pub thinking: Thinking,
    pub max_output_tokens: Option<u32>,
    pub context_window: Option<u64>,
    pub auto_compact_window: Option<u64>,
    pub headless: bool,
    pub deadline: Option<nanocode_tool_host::deadline::Deadline>,
    pub append_system_prompt: Option<String>,
    pub context_files: Vec<ContextFile>,
    pub anthropic: Option<AnthropicEndpoint>,
    pub anthropic_sender: Option<Arc<dyn Sender>>,
    pub openai: Option<OpenAiEndpoint>,
    pub google: Option<GoogleEndpoint>,
    pub google_sender: Option<Arc<dyn Sender>>,
    pub provider_override: Option<ProviderKind>,
    pub sender: Option<Arc<dyn Sender>>,
    pub runtime: ToolRuntime,
    pub handle: AgentHandle,
    pub durable: Option<Arc<DurableOwner>>,
    pub fact_log: Option<Arc<dyn FactLog>>,
    pub initial_fold: Option<Folded<PiFold>>,
    pub initial_messages: Vec<PiMessage>,
    pub(crate) initial_steps: ContextSteps,
    pub(crate) initial_completed: Option<ForkBoundary>,
    pub initial_template: Option<PiPinnedTemplate>,
    pub cache_retention: CacheRetention,
    pub initial_last_request_unix_ms: u64,
    pub initial_last_input_tokens: u64,
    pub initial_last_est_tokens: u64,
    pub session_context: Arc<nanocode_process_contracts::SessionContext>,
}

#[derive(Clone, Copy)]
struct ModelRequest<'a> {
    system_prompt: &'a str,
    messages: &'a [PiMessage],
    specs: &'a [PiToolSpec],
    thinking: Thinking,
    session_id_override: Option<&'a str>,
    cache_retention: CacheRetention,
    summary: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Occupant {
    Idle,
    Turn,
    Install { waiting: bool },
}

impl Occupant {
    const fn turn(self) -> bool {
        matches!(self, Self::Turn | Self::Install { waiting: true })
    }
}

struct Installing<'a>(&'a watch::Sender<Occupant>);

impl Drop for Installing<'_> {
    fn drop(&mut self) {
        self.0.send_modify(|occupant| {
            *occupant = match occupant {
                Occupant::Install { waiting: true } | Occupant::Turn => Occupant::Turn,
                Occupant::Install { waiting: false } | Occupant::Idle => Occupant::Idle,
            };
        });
    }
}

pub struct Live<'a> {
    turn: Option<&'a str>,
    folded: Arc<Option<Folded<PiFold>>>,
    messages: &'a mut Vec<PiMessage>,
}

impl Live<'_> {
    fn history(&self) -> &[PiMessage] {
        match self.folded.as_ref() {
            Some(folded) => &folded.state().messages,
            None => self.messages,
        }
    }
}

pub struct Snapshot {
    messages: Vec<PiMessage>,
    plan: CompactionPlan,
}

#[derive(Clone)]
struct PendingSteer {
    id: Option<String>,
    prompt: Prompt,
    due: Option<nanocode_platform::Instant>,
    cuts: bool,
}

#[derive(Clone)]
struct ActiveTurn {
    steers: Vec<PendingSteer>,
    key: u64,
    cancel: Arc<Signal>,
    ending: bool,
}

pub struct Inner {
    config: DriverConfig,
    life: AtomicU8,
    occupant: watch::Sender<Occupant>,
    compactor: Compactor<Self>,
    thinking: Atom<Thinking>,
    trigger: Atom<Option<u64>>,
    messages: Atom<Vec<PiMessage>>,
    local_completed: Atom<Option<ForkBoundary>>,
    steps: Atom<ContextSteps>,
    folded: Atom<Option<Folded<PiFold>>>,
    active: Atom<Option<ActiveTurn>>,
    withdrawn_steers: Atom<std::collections::HashSet<String>>,
    steered: watch::Sender<u64>,
    turn_counter: AtomicU64,
    model_calls: AtomicU32,
    last_input_tokens: AtomicU64,
    last_est_tokens: AtomicU64,
    last_request_unix_ms: AtomicU64,
    cache_retention: CacheRetention,
    pinned_template: Atom<Option<PiPinnedTemplate>>,
    last_announced_date: Atom<Option<String>>,
    google_round_seq: AtomicU64,
    deadline: Option<nanocode_tool_host::deadline::Reminders>,
}

#[derive(Clone)]
pub struct Driver {
    pub(crate) inner: Arc<Inner>,
    _compactions: Arc<CompactionOwner<Inner>>,
}

impl Driver {
    #[must_use]
    pub fn new(mut config: DriverConfig) -> Self {
        let thinking = config.thinking;
        let messages = config.initial_messages.clone();
        let initial_round = u64::try_from(messages.len()).unwrap_or(0);
        let folded = config.initial_fold.take();
        let compactor = Compactor::new(
            config.session_id.clone(),
            config.events.clone(),
            LiveInstructions::new(config.append_system_prompt.take().map(Arc::from)),
        );
        compactor.restored(
            folded
                .as_ref()
                .and_then(|folded: &Folded<PiFold>| folded.state().installed.clone()),
        );
        let completed = config.initial_completed.take();
        let initial_template = config.initial_template.take();
        let initial_date = initial_template
            .as_ref()
            .and_then(|template| template.date.clone());
        let initial_input_tokens = config.initial_last_input_tokens;
        let initial_est_tokens = config.initial_last_est_tokens;
        let initial_last_request_ms = config.initial_last_request_unix_ms;
        let cache_retention = config.cache_retention;
        let deadline = config
            .deadline
            .map(nanocode_tool_host::deadline::Reminders::new);
        let inner = Arc::new(Inner {
            steps: Atom::new(config.initial_steps),
            config,
            life: AtomicU8::new(OPEN),
            occupant: watch::Sender::new(Occupant::Idle),
            compactor,
            thinking: Atom::new(thinking),
            trigger: Atom::new(None),
            messages: Atom::new(messages),
            local_completed: Atom::new(completed),
            folded: Atom::new(folded),
            active: Atom::new(None),
            withdrawn_steers: Atom::new(std::collections::HashSet::new()),
            steered: watch::Sender::new(0),
            turn_counter: AtomicU64::new(0),
            model_calls: AtomicU32::new(0),
            last_input_tokens: AtomicU64::new(initial_input_tokens),
            last_est_tokens: AtomicU64::new(initial_est_tokens),
            last_request_unix_ms: AtomicU64::new(initial_last_request_ms),
            cache_retention,
            pinned_template: Atom::new(initial_template),
            last_announced_date: Atom::new(initial_date),
            google_round_seq: AtomicU64::new(initial_round),
            deadline,
        });
        Self {
            _compactions: Arc::new(CompactionOwner::new(&inner)),
            inner,
        }
    }
}

async fn prompt_to_contents(prompt: &mut Prompt) -> Vec<PiContent> {
    nanocode_image::prepare_prompt_images(&mut prompt.instruction).await;
    let mut blocks = Vec::new();
    match &prompt.instruction {
        PromptInput::Text(text) => {
            if !text.is_empty() {
                blocks.push(PiContent::Text { text: text.clone() });
            }
        }
        PromptInput::Content(items) => {
            for item in items {
                match item {
                    UserInput::Text { text } => {
                        if !text.is_empty() {
                            blocks.push(PiContent::Text { text: text.clone() });
                        }
                    }
                    UserInput::Image { image_url, .. } => {
                        if let Some(rest) = image_url.strip_prefix("data:")
                            && let Some((mime, data)) = rest.split_once(";base64,")
                        {
                            blocks.push(PiContent::Image {
                                mime_type: mime.to_owned(),
                                data: data.to_owned(),
                            });
                        }
                    }
                    UserInput::File {
                        file_data,
                        filename,
                    } => {
                        if !crate::sim::mutated(crate::sim::Mutation::PromptFileDropped) {
                            blocks.push(PiContent::from_file_data(file_data, filename.as_deref()));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if blocks.is_empty() {
        blocks.push(PiContent::Text {
            text: String::new(),
        });
    }
    blocks
}

#[derive(Clone, Copy)]
enum ToolRoute {
    Direct,
    Python,
    ClaudeBash,
    ClaudeRead,
    ClaudeWrite,
    ClaudeEdit,
    CodexExecCommand,
}

fn tool_supports_parallel(
    runtime: &ToolRuntime,
    route: ToolRoute,
    call: &crate::types::PiToolCall,
) -> bool {
    if call
        .arguments
        .get(crate::types::UNPARSED_TOOL_ARGUMENTS_KEY)
        .is_some()
    {
        return true;
    }
    match route {
        ToolRoute::ClaudeRead => runtime.supports_parallel_tool_calls("Read"),
        ToolRoute::Direct => runtime.supports_parallel_tool_calls(&call.name),
        ToolRoute::Python
        | ToolRoute::ClaudeBash
        | ToolRoute::ClaudeWrite
        | ToolRoute::ClaudeEdit
        | ToolRoute::CodexExecCommand => false,
    }
}

fn tool_call_batches(
    tool_calls: &[crate::types::PiToolCall],
    tool_routes: &std::collections::HashMap<String, ToolRoute>,
    runtime: &ToolRuntime,
) -> Vec<std::ops::Range<usize>> {
    let mut batches = Vec::new();
    let mut index = 0;
    while index < tool_calls.len() {
        let route = tool_routes
            .get(&tool_calls[index].name)
            .copied()
            .unwrap_or(ToolRoute::Direct);
        if !tool_supports_parallel(runtime, route, &tool_calls[index]) {
            batches.push(index..index + 1);
            index += 1;
            continue;
        }
        let start = index;
        index += 1;
        while index < tool_calls.len() {
            let next_route = tool_routes
                .get(&tool_calls[index].name)
                .copied()
                .unwrap_or(ToolRoute::Direct);
            if !tool_supports_parallel(runtime, next_route, &tool_calls[index]) {
                break;
            }
            index += 1;
        }
        batches.push(start..index);
    }
    batches
}

fn pi_spec(name: &str) -> Option<PiToolSpec> {
    Some(PiToolSpec {
        name: name.to_owned(),
        description: nanocode_backend_pi_tools::description(name)?.to_owned(),
        parameters: nanocode_backend_pi_tools::parameters(name)?,
    })
}

fn flatten_pi_defs(definitions: Vec<ToolDefinition>) -> Vec<ToolDefinition> {
    let mut flat = Vec::new();
    for definition in definitions {
        match definition {
            ToolDefinition::Namespace {
                name: namespace,
                tools,
                ..
            } => {
                for mut tool in tools {
                    if let ToolDefinition::Function { name, .. } = &mut tool {
                        *name = format!("{namespace}__{name}").into();
                        flat.push(tool);
                    }
                }
            }
            definition => flat.push(definition),
        }
    }
    flat
}

fn collect_tool_specs(
    runtime: &ToolRuntime,
    session_id: &str,
) -> Result<(
    Vec<PiToolSpec>,
    std::collections::HashMap<String, ToolRoute>,
)> {
    Ok(pi_tool_specs(
        runtime
            .try_model_specs(session_id)
            .map_err(NanocodeError::InvalidRequest)?,
    ))
}

fn pi_tool_specs(
    definitions: Vec<ToolDefinition>,
) -> (
    Vec<PiToolSpec>,
    std::collections::HashMap<String, ToolRoute>,
) {
    let mut raw = Vec::new();
    let mut names = std::collections::HashSet::new();
    let defs = flatten_pi_defs(definitions);
    for def in defs {
        let (name, description, parameters) = match def {
            ToolDefinition::Function {
                name,
                description,
                parameters,
                ..
            } => (name, description, parameters),
            ToolDefinition::ToolSearch {
                description,
                parameters,
                ..
            } => ("tool_search".into(), description, parameters),
            _ => continue,
        };
        if name.as_ref() == "hands" {
            continue;
        }
        let schema = serde_json::to_value(&parameters)
            .unwrap_or_else(|_| json!({ "type": "object", "properties": {} }));
        names.insert(name.to_string());
        raw.push(PiToolSpec {
            name: name.into(),
            description: description.to_string(),
            parameters: schema,
        });
    }

    let mut specs = Vec::new();
    let mut routes = std::collections::HashMap::new();
    let mut hidden_aliases = std::collections::HashSet::new();

    let has_native_pi = crate::tools::HAND_TOOLS
        .iter()
        .any(|name| names.contains(*name));

    if has_native_pi {
        for upper in ["Bash", "Read", "Edit", "Write", "exec_command"] {
            hidden_aliases.insert(upper);
        }
    } else {
        let mappings: [(&str, &str, ToolRoute); 4] = [
            ("read", "Read", ToolRoute::ClaudeRead),
            ("bash", "Bash", ToolRoute::ClaudeBash),
            ("edit", "Edit", ToolRoute::ClaudeEdit),
            ("write", "Write", ToolRoute::ClaudeWrite),
        ];
        for (pi_name, hand_name, route) in mappings {
            if names.contains(hand_name) {
                if let Some(spec) = pi_spec(pi_name) {
                    specs.push(spec);
                    routes.insert(pi_name.to_owned(), route);
                    hidden_aliases.insert(hand_name);
                }
            } else if pi_name == "bash"
                && names.contains("exec_command")
                && let Some(spec) = pi_spec("bash")
            {
                specs.push(spec);
                routes.insert("bash".to_owned(), ToolRoute::CodexExecCommand);
                hidden_aliases.insert("exec_command");
            }
        }
        if routes.contains_key("bash") {
            hidden_aliases.insert("exec_command");
        }
    }

    let mut native_hand_specs: Vec<PiToolSpec> = Vec::new();
    let mut extra_specs: Vec<PiToolSpec> = Vec::new();
    let shuffled = crate::sim::mutated(crate::sim::Mutation::ToolOrderShuffled);
    for spec in raw {
        if hidden_aliases.contains(spec.name.as_str()) || routes.contains_key(&spec.name) {
            continue;
        }
        let route = if spec.name == nanocode_tool_host::code_mode::PYTHON_TOOL_NAME {
            ToolRoute::Python
        } else {
            ToolRoute::Direct
        };
        routes.insert(spec.name.clone(), route);
        if shuffled {
            specs.push(spec);
        } else if has_native_pi && crate::tools::HAND_TOOLS.contains(&spec.name.as_str()) {
            native_hand_specs.push(spec);
        } else {
            extra_specs.push(spec);
        }
    }
    if !shuffled {
        native_hand_specs.sort_by_key(|spec| {
            crate::tools::HAND_TOOLS
                .iter()
                .position(|name| *name == spec.name)
                .unwrap_or(usize::MAX)
        });
        extra_specs.sort_by(|left, right| left.name.cmp(&right.name));
        specs.extend(native_hand_specs);
        specs.extend(extra_specs);
    }

    (specs, routes)
}

async fn run_one_tool(
    runtime: &ToolRuntime,
    target: &str,
    args: &Value,
    call_ctx: ToolContext<'_>,
) -> std::result::Result<(Vec<PiContent>, bool), String> {
    let raw_args = serde_json::value::to_raw_value(args).unwrap_or_else(|_| {
        serde_json::value::RawValue::from_string("{}".to_owned()).unwrap_or_else(|_| unreachable!())
    });
    match runtime
        .execute_tool(target, ToolInput::Function(raw_args), call_ctx)
        .await
    {
        Ok(mut output) => {
            nanocode_image::prepare_output_images(&mut output.output).await;
            Ok(tool_output_to_pi_content(&output))
        }
        Err(error) => Ok((
            vec![PiContent::Text {
                text: error.to_string(),
            }],
            true,
        )),
    }
}

struct PiCodeModeObserver<'a> {
    events: &'a AgentEventPublisher,
    pending: OpenToolCalls<'a>,
    parent_call_id: &'a str,
    model_call_index: u64,
}

impl nanocode_tool_host::embedded::CodeModeObserver for PiCodeModeObserver<'_> {
    fn update(&mut self, update: nanocode_tool_host::embedded::CodeModeUpdate<'_>) {
        self.update_routed(update, NestedToolRoute::Direct);
    }

    fn update_routed(
        &mut self,
        update: nanocode_tool_host::embedded::CodeModeUpdate<'_>,
        route: NestedToolRoute,
    ) {
        match update {
            nanocode_tool_host::embedded::CodeModeUpdate::NestedCallStarted {
                call_id,
                name,
                input,
            } => {
                let parent = call_id
                    .rsplit_once("/code-")
                    .map_or(self.parent_call_id, |(parent, _)| parent);
                self.pending.start(call_id, name, Some(parent));
                emit_event(
                    self.events,
                    AgentEventKind::ToolCall,
                    route.mark(json!({
                        "call_id": call_id,
                        "parent_call_id": parent,
                        "tool": name,
                        "arguments": input,
                        "model_call_index": self.model_call_index,
                    })),
                );
            }
            nanocode_tool_host::embedded::CodeModeUpdate::NestedCallCompleted(call) => {
                self.pending.complete(&call.call_id);
                let parent = call
                    .call_id
                    .rsplit_once("/code-")
                    .map_or(self.parent_call_id, |(parent, _)| parent);
                let output = preview::EventOutput::new(
                    &call.output,
                    &call.structured_result,
                    call.metadata.as_deref(),
                );
                let mut payload = json!({
                    "call_id": call.call_id,
                    "parent_call_id": parent,
                    "tool": call.name,
                    "status": if call.success { "completed" } else { "failed" },
                    "duration_ns": call.duration_ns,
                    "started_after_ns": call.started_after_ns,
                    "result": output.result,
                });
                if !output.structured_result.is_null() {
                    payload["structured_result"] = output.structured_result.into_owned();
                }
                emit_event(self.events, AgentEventKind::ToolResult, payload);
            }
            nanocode_tool_host::embedded::CodeModeUpdate::Notification(notification) => {
                emit_event(
                    self.events,
                    AgentEventKind::ToolNotification,
                    json!({
                        "call_id": notification.call_id,
                        "text": notification.text,
                    }),
                );
            }
        }
    }
}

async fn execute_routed_tool(
    runtime: &ToolRuntime,
    route: ToolRoute,
    name: &str,
    arguments: &Value,
    ctx: ToolContext<'_>,
    events: &AgentEventPublisher,
    model_call_index: u64,
) -> std::result::Result<(Vec<PiContent>, bool), String> {
    match route {
        ToolRoute::Direct => run_one_tool(runtime, name, arguments, ctx).await,
        ToolRoute::Python => {
            let mut observer = PiCodeModeObserver {
                events,
                pending: OpenToolCalls::new(events),
                parent_call_id: ctx.call_id(),
                model_call_index,
            };
            match runtime
                .execute_code_owned_with_updates(
                    &arguments.to_string(),
                    nanocode_tool_host::embedded::OwnedToolContext::from_context(ctx),
                    &mut observer,
                )
                .await
            {
                Ok(execution) => {
                    let mut output = nanocode_tool_contracts::ToolOutput::text("");
                    output.output = execution.output;
                    output.success = execution.success;
                    nanocode_image::prepare_output_images(&mut output.output).await;
                    Ok(tool_output_to_pi_content(&output))
                }
                Err(error) => Ok((
                    vec![PiContent::Text {
                        text: error.to_string(),
                    }],
                    true,
                )),
            }
        }
        ToolRoute::ClaudeBash => {
            let mut mapped = serde_json::Map::new();
            if let Some(cmd) = arguments.get("command").and_then(Value::as_str) {
                mapped.insert("command".to_owned(), Value::String(cmd.to_owned()));
            }
            if let Some(secs) = arguments.get("timeout").and_then(Value::as_f64)
                && secs.is_finite()
                && secs > 0.0
            {
                let ms = (secs * 1000.0).clamp(1000.0, 600_000.0) as u64;
                mapped.insert("timeout".to_owned(), Value::Number(ms.into()));
            }
            run_one_tool(runtime, "Bash", &Value::Object(mapped), ctx).await
        }
        ToolRoute::CodexExecCommand => {
            let mut mapped = serde_json::Map::new();
            if let Some(cmd) = arguments.get("command").and_then(Value::as_str) {
                mapped.insert("cmd".to_owned(), Value::String(cmd.to_owned()));
            }
            if let Some(secs) = arguments.get("timeout").and_then(Value::as_f64)
                && secs.is_finite()
                && secs > 0.0
            {
                let ms = (secs * 1000.0).clamp(1000.0, 30_000.0) as u64;
                mapped.insert("yield_time_ms".to_owned(), Value::Number(ms.into()));
            }
            run_one_tool(runtime, "exec_command", &Value::Object(mapped), ctx).await
        }
        ToolRoute::ClaudeRead => {
            let mut mapped = serde_json::Map::new();
            if let Some(path) = arguments.get("path").and_then(Value::as_str) {
                mapped.insert("file_path".to_owned(), Value::String(path.to_owned()));
            }
            if let Some(offset) = arguments.get("offset") {
                mapped.insert("offset".to_owned(), offset.clone());
            }
            if let Some(limit) = arguments.get("limit") {
                mapped.insert("limit".to_owned(), limit.clone());
            }
            if let Some(detail) = arguments.get("detail") {
                mapped.insert("detail".to_owned(), detail.clone());
            }
            run_one_tool(runtime, "Read", &Value::Object(mapped), ctx).await
        }
        ToolRoute::ClaudeWrite => {
            let mut mapped = serde_json::Map::new();
            if let Some(path) = arguments.get("path").and_then(Value::as_str) {
                mapped.insert("file_path".to_owned(), Value::String(path.to_owned()));
            }
            if let Some(content) = arguments.get("content").and_then(Value::as_str) {
                mapped.insert("content".to_owned(), Value::String(content.to_owned()));
            }
            run_one_tool(runtime, "Write", &Value::Object(mapped), ctx).await
        }
        ToolRoute::ClaudeEdit => {
            let path = arguments
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let mut pairs: Vec<(String, String)> = Vec::new();
            if let Some(edits) = arguments.get("edits").and_then(Value::as_array) {
                for entry in edits {
                    let old_text = entry
                        .get("oldText")
                        .or_else(|| entry.get("old_string"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    let new_text = entry
                        .get("newText")
                        .or_else(|| entry.get("new_string"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned();
                    pairs.push((old_text, new_text));
                }
            } else if let Some(old_text) = arguments
                .get("oldText")
                .or_else(|| arguments.get("old_string"))
                .and_then(Value::as_str)
            {
                let new_text = arguments
                    .get("newText")
                    .or_else(|| arguments.get("new_string"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                pairs.push((old_text.to_owned(), new_text.to_owned()));
            }
            if pairs.is_empty() {
                return Ok((
                    vec![PiContent::Text {
                        text: "edit requires non-empty edits array".to_owned(),
                    }],
                    true,
                ));
            }
            let mut combined = Vec::new();
            for (old_text, new_text) in pairs {
                let mapped = json!({
                    "file_path": path,
                    "old_string": old_text,
                    "new_string": new_text,
                });
                let (content, is_err) = run_one_tool(runtime, "Edit", &mapped, ctx).await?;
                combined.extend(content);
                if is_err {
                    return Ok((combined, true));
                }
            }
            Ok((combined, false))
        }
    }
}

fn compaction_completed_payload(
    after_model_call_index: u32,
    started: nanocode_platform::Instant,
    status: CompactionStatus,
    usage: &PiUsage,
    staged: Option<&StagedToolDescription>,
    summary: Option<String>,
) -> Value {
    let mut payload = json!({
        "after_model_call_index": after_model_call_index,
        "attempt": 1,
        "connection_generation": 0,
        "status": status,
        "duration_ns": u64::try_from(nanocode_platform::elapsed(started).as_nanos())
            .unwrap_or(u64::MAX),
        "time_to_first_event_ns": 0,
        "time_to_first_output_ns": null,
        "usage": if crate::sim::mutated(crate::sim::Mutation::CompactionUsageRaw) {
            json!(usage)
        } else {
            usage.event_usage()
        },
    });
    if let Some(staged) = staged {
        payload["host_binding"] = json!(staged);
    }
    if let Some(summary) = summary {
        payload["summary"] = Value::String(summary);
    }
    payload
}

const HISTORY_CHANGED: &str = "the Pi history before the compaction changed";

fn history_revision(messages: &[PiMessage], items: usize) -> Option<Hash> {
    let prefix = serde_json::to_vec(messages.get(..items)?).expect("Pi messages serialize");
    Some(nanocode_gatelog::hash(&prefix))
}

fn request_boundary(messages: &[PiMessage]) -> usize {
    let mut answered = std::collections::HashSet::new();
    for (index, message) in messages[..before_trailing_users(messages)]
        .iter()
        .enumerate()
        .rev()
    {
        match message {
            PiMessage::ToolResult { tool_call_id, .. } => {
                answered.insert(tool_call_id.as_str());
            }
            PiMessage::Assistant { content, .. } => {
                let open = content.iter().any(|block| {
                    matches!(block, PiContent::ToolCall { id, .. } if !answered.contains(id.as_str()))
                });
                return if open { index } else { messages.len() };
            }
            PiMessage::User { .. } => break,
        }
    }
    messages.len()
}

fn pi_fold_error(error: FoldError) -> NanocodeError {
    agent_error(StoreError::from(error).into())
}

fn compaction_facts(
    turn: &str,
    template: Option<PiPinnedTemplate>,
    compacting: PiDecision,
    compacted: &PiCompacted,
) -> std::result::Result<Vec<OwnedFact<PiDecision>>, FoldError> {
    let response = serde_json::value::to_raw_value(compacted)
        .map_err(|error| FoldError::Encode(error.to_string()))?;
    let mut facts = Vec::new();
    if let Some(template) = template {
        facts.push(Fact::Decision(Decision::Backend(PiDecision::Template(
            template,
        ))));
    }
    facts.push(Fact::Decision(Decision::Backend(compacting)));
    facts.push(Fact::ModelOut(ModelOut {
        turn: turn.to_owned(),
        response,
        content: None,
        duration_ns: None,
        attempt: None,
        time_to_first_event_ns: None,
        time_to_first_output_ns: None,
        replayed: false,
    }));
    Ok(facts)
}

fn emit_event(events: &AgentEventPublisher, kind: AgentEventKind, payload: Value) {
    if let Ok(encoded) = EventPayload::encode(&payload) {
        let _ = events.publish_next(kind, encoded);
    }
}

impl Inner {
    fn life(&self) -> u8 {
        self.life.load(Ordering::Acquire)
    }

    fn model_name(&self) -> &str {
        self.config.model.as_str()
    }

    fn window(&self) -> u64 {
        self.config
            .context_window
            .unwrap_or_else(|| default_context_window(self.model_name()))
    }

    fn compaction_trigger(&self) -> Option<u64> {
        if self.config.session_context.settings.auto_compact == Some(false) {
            return None;
        }
        match *self.trigger.get() {
            Some(trigger) if !crate::sim::mutated(crate::sim::Mutation::TriggerAsWindow) => {
                Some(trigger)
            }
            Some(window) => upstream_trigger(window),
            None => upstream_trigger(
                self.config
                    .auto_compact_window
                    .unwrap_or_else(|| self.window()),
            ),
        }
    }

    fn provider_kind(&self) -> ProviderKind {
        self.config
            .provider_override
            .unwrap_or_else(|| ProviderKind::for_model(self.model_name()))
    }

    fn steer_accepted(
        &self,
        events: &AgentEventPublisher,
        turn_id: &str,
        steer_index: u64,
        id: Option<&str>,
        steer: &Prompt,
    ) {
        let item = id.map_or_else(|| steer_index.to_string(), str::to_owned);
        emit_event(
            events,
            AgentEventKind::InputAccepted,
            json!({
                "session_id": self.config.session_id,
                "turn_id": turn_id,
                "item_id": format!("{turn_id}:steer:{item}"),
                "kind": "steer",
                "request_id": id,
                "input": steer.instruction,
            }),
        );
        emit_event(
            events,
            AgentEventKind::RunSteered,
            json!({ "steer_index": steer_index, "message_id": id }),
        );
    }

    fn thinking(&self) -> Thinking {
        *self.thinking.get()
    }

    async fn checkpoint_payload(&self) -> Result<PiCheckpointPayload> {
        let mut payload =
            PiCheckpointPayload::new(self.model_name().to_owned(), self.thinking(), Vec::new());
        if let Some(log) = &self.config.fact_log {
            let mut folded = fold_facts::<PiFold>(log.as_ref())
                .await
                .map_err(|error| agent_error(error.into()))?;
            let state = folded.state_mut();
            payload.messages = std::mem::take(&mut state.messages);
            payload.completed = state.completed.take();
            payload.steps = state.steps;
            payload.ends = Some(std::mem::take(&mut state.ends));
            payload.boundary_ends = state.boundary_ends.take();
            payload.template = state.template.take();
            payload.last_request_unix_ms = state.last_request_unix_ms;
            payload.last_input_tokens = state.last_input_tokens;
            payload.last_est_tokens = state.last_est_tokens;
        } else {
            payload.messages = (*self.messages.get()).clone();
            payload.completed = (*self.local_completed.get()).clone();
            payload.steps = *self.steps.get();
            payload.template = (*self.pinned_template.get()).clone();
            payload.last_request_unix_ms = self.last_request_unix_ms.load(Ordering::Acquire);
            payload.last_input_tokens = self.last_input_tokens.load(Ordering::Acquire);
            payload.last_est_tokens = self.last_est_tokens.load(Ordering::Acquire);
        }
        payload.cache_one_hour = self.cache_retention == CacheRetention::Long;
        payload.cache_retention = Some(self.cache_retention);
        Ok(payload)
    }

    pub(crate) async fn fork_point(
        &self,
        policy: ForkPolicy,
        transient: bool,
    ) -> Result<SessionCheckpoint> {
        if self.life() != OPEN {
            return Err(NanocodeError::AgentStopped);
        }
        if self.occupant.borrow().turn() {
            return Err(NanocodeError::ForkBeforeCompletedTurn);
        }
        let mut payload = self.checkpoint_payload().await?;
        if policy == ForkPolicy::Compactable {
            let Some(log) = &self.config.fact_log else {
                return Err(NanocodeError::UnsupportedCapability {
                    capability: "fork_at",
                });
            };
            if let Some(mut prefix) =
                Folded::<PiFold>::before_incomplete_turn_by(log.as_ref(), policy)
                    .await
                    .map_err(|error| agent_error(error.into()))?
            {
                let state = prefix.state_mut();
                payload.messages = std::mem::take(&mut state.messages);
                payload.completed = state.completed.take();
                payload.steps = state.steps;
                payload.ends = Some(std::mem::take(&mut state.ends));
                payload.boundary_ends = state.boundary_ends.take();
            }
        }
        let boundary = payload
            .completed
            .take()
            .ok_or(NanocodeError::ForkBeforeCompletedTurn)?;
        payload.ends = boundary.ends(payload.ends.take(), payload.boundary_ends.take());
        payload.messages = boundary
            .history(&payload.messages)
            .ok_or_else(|| {
                NanocodeError::InvalidCheckpoint("Pi fork boundary exceeds history".into())
            })?
            .to_vec();
        payload.steps.context_step = payload.steps.completed_context_step;
        payload.completed = Some(ForkBoundary::Prefix(payload.messages.len()));
        if transient
            && crate::sim::mutated(crate::sim::Mutation::TransientForkChangesCacheKey)
            && let Some(template) = payload.template.as_mut()
        {
            template.prompt_cache_key = None;
        }
        Ok(self.checkpoint_with(payload))
    }

    pub(crate) async fn start_format(&self) -> Result<()> {
        if self.config.fact_log.is_some() {
            self.commit_pi_fact(Fact::Decision(Decision::Id {
                id: PI_TOOL_LOG_FORMAT.to_owned(),
            }))
            .await?;
        }
        Ok(())
    }

    pub(crate) async fn seed_fork(&self, ends: Option<Vec<TurnEnd>>) -> Result<()> {
        if let Some(log) = &self.config.fact_log {
            if let Some(template) = self.pinned_template.get().as_ref() {
                self.commit_standalone_pi_decision(PiDecision::Template(template.clone()))
                    .await?;
            }
            self.commit_standalone_pi_decision(PiDecision::Settings {
                thinking: self.thinking(),
            })
            .await?;
            let messages = (*self.messages.get()).clone();
            let seed = PiCompacted {
                format: PI_TOOL_LOG_FORMAT.to_owned(),
                steps: *self.steps.get(),
                completed: Some(ForkBoundary::Prefix(messages.len())),
                output_limits: None,
                ends: if crate::sim::mutated(crate::sim::Mutation::ForkCompletionDropped) {
                    Some(Vec::new())
                } else {
                    ends
                },
                boundary_ends: None,
                messages,
                settling: Settling::default(),
            };
            let compacting = PiDecision::Compacting {
                active_turn: None,
                tail_turns: Vec::new(),
                installed: None,
            };
            let current = self.folded.update(Option::take).unwrap_or_default();
            let template = (!current.state().has_template())
                .then(|| (*self.pinned_template.get()).clone().unwrap_or_default());
            let facts = compaction_facts("", template, compacting, &seed).map_err(pi_fold_error)?;
            let updated = current
                .commit_batch(log.as_ref(), facts, None)
                .await
                .map_err(|error| agent_error(error.into()))?;
            self.folded.set(Some(updated));
        }
        self.persist_checkpoint().await
    }

    fn checkpoint_with(&self, payload: PiCheckpointPayload) -> SessionCheckpoint {
        SessionCheckpoint::native(
            self.config.session_id.clone(),
            self.config.model.clone(),
            self.thinking(),
            self.config.lineage.clone(),
            self.config.session_id.clone(),
            None,
            true,
            payload.to_value(),
        )
    }

    pub(crate) fn instructions(&self) -> Option<String> {
        self.compactor.instructions().as_deref().map(str::to_owned)
    }

    async fn tell_instructions(&self, messages: &mut Vec<PiMessage>) -> Result<()> {
        let pinned = self.pinned_template.get();
        let Some(pinned) = pinned.as_ref() else {
            return Ok(());
        };
        let told = latest_drift_notice(messages)
            .filter(|_| !crate::sim::mutated(crate::sim::Mutation::DriftNoticeRepeats));
        let Some(changed) = nanocode_agent_core::instructions_changed(
            (&pinned.system_prompt, &self.system_prompt(&pinned.tools)),
            self.compactor.instructions().as_deref(),
            told,
        ) else {
            return Ok(());
        };
        let content = vec![PiContent::Text {
            text: format!("{NOTICE_OPEN}{changed}{NOTICE_CLOSE}"),
        }];
        messages.push(PiMessage::User {
            content: content.clone(),
        });
        self.messages.set(messages.clone());
        self.commit_pi_fact(Fact::Decision(Decision::Backend(PiDecision::UserMessage {
            content,
        })))
        .await?;
        Ok(())
    }

    fn system_prompt(&self, specs: &[PiToolSpec]) -> String {
        let instructions = self.instructions();
        if self.config.session_context.settings.exact_instructions {
            return instructions.unwrap_or_default();
        }
        let selected_tools = specs.iter().map(|spec| spec.name.clone()).collect();
        let extra_tools = specs
            .iter()
            .filter(|spec| nanocode_backend_pi_tools::prompt_snippet(&spec.name).is_none())
            .map(|spec| crate::prompts::ExtraToolPrompt {
                name: spec.name.clone(),
                snippet: spec
                    .description
                    .lines()
                    .next()
                    .unwrap_or_default()
                    .trim()
                    .to_owned(),
                guidelines: if spec.name == nanocode_tool_host::code_mode::PYTHON_TOOL_NAME {
                    vec![
                        "Use `python` for stateful computation, data analysis, and multi-step orchestration via `tools.<name>(...)`, `tools.call(...)`, and `tools.list()`".to_owned(),
                    ]
                } else {
                    Vec::new()
                },
            })
            .collect();
        build_system_prompt(&SystemPromptOptions {
            cwd: self.config.workspace.to_string_lossy().into_owned(),
            selected_tools,
            extra_tools,
            append_system_prompt: instructions,
            context_files: self.config.context_files.clone(),
            custom_prompt: None,
        })
    }

    fn model_call<'a>(&'a self, events: &'a AgentEventPublisher, thinking: Thinking) -> Call<'a> {
        let index = self
            .model_calls
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);
        self.call(index, events, thinking)
    }

    fn call<'a>(
        &'a self,
        index: u32,
        events: &'a AgentEventPublisher,
        thinking: Thinking,
    ) -> Call<'a> {
        let model = self.model_name();
        Call::new(
            index,
            events,
            model,
            reasoning_mode(model, self.provider_kind(), thinking),
            thinking.as_str(),
        )
    }

    async fn call_model(
        &self,
        request: ModelRequest<'_>,
        call: &mut Call<'_>,
        usage: &mut PiUsage,
        retry_empty: bool,
    ) -> Result<PiModelResponse> {
        call.ensure_started();
        let result = loop {
            let result = self
                .request_model(request, call)
                .await
                .and_then(|response| {
                    usage.accumulate(&response.usage);
                    call.complete(response)
                });
            if !retry_empty
                || !result.as_ref().is_ok_and(PiModelResponse::is_empty_answer)
                || self.has_pending_steers()
            {
                break result;
            }
            if let Err(error) = call.retry_empty().await {
                break Err(error);
            }
        };
        if result.is_err() {
            call.fail(false);
        }
        let cache_retention = request.cache_retention;
        if (cache_retention != CacheRetention::None
            || crate::sim::mutated(crate::sim::Mutation::SummaryLogged))
            && self.provider_kind() != ProviderKind::Google
        {
            let now_ms = nanocode_platform::unix_millis();
            self.last_request_unix_ms.store(now_ms, Ordering::Release);
            let _ = self
                .commit_pi_fact(Fact::Decision(Decision::Backend(PiDecision::CacheState {
                    cache_one_hour: cache_retention == CacheRetention::Long,
                    cache_retention: Some(cache_retention),
                    last_request_unix_ms: now_ms,
                })))
                .await;
        }
        result
    }

    fn has_pending_steers(&self) -> bool {
        self.active
            .read(|active| active.as_ref().is_some_and(|turn| !turn.steers.is_empty()))
    }

    async fn request_model(
        &self,
        request: ModelRequest<'_>,
        call: &mut Call<'_>,
    ) -> Result<PiModelResponse> {
        let ModelRequest {
            system_prompt,
            messages,
            specs,
            thinking,
            session_id_override,
            cache_retention,
            summary,
        } = request;
        let model = self.model_name();
        let max_tokens = self
            .config
            .max_output_tokens
            .unwrap_or_else(|| default_max_output_tokens(model));
        match self.provider_kind() {
            ProviderKind::Anthropic => {
                let sender = self
                    .config
                    .anthropic_sender
                    .as_ref()
                    .or(self.config.sender.as_ref())
                    .ok_or_else(|| {
                        NanocodeError::InvalidRequest(
                            "Pi backend requires an HTTP sender for Anthropic models".into(),
                        )
                    })?;
                let endpoint = self.config.anthropic.as_ref().ok_or_else(|| {
                    NanocodeError::InvalidRequest(
                        "Pi backend requires an Anthropic endpoint for Claude models (set ANTHROPIC_API_KEY or configure providers.claude)".into(),
                    )
                })?;
                let opts = anthropic::AnthropicRequestOptions {
                    headless: self.config.headless,
                    cache_retention,
                };
                let request = if cache_retention == CacheRetention::None {
                    anthropic::build_request_uncached(
                        model,
                        system_prompt,
                        messages,
                        specs,
                        thinking,
                        max_tokens,
                        endpoint.subscription,
                        opts,
                    )
                } else {
                    anthropic::build_request_with_options(
                        model,
                        system_prompt,
                        messages,
                        specs,
                        thinking,
                        max_tokens,
                        endpoint.subscription,
                        opts,
                    )
                };
                anthropic::stream(sender.as_ref(), endpoint, &request, specs, call).await
            }
            ProviderKind::OpenAi => {
                let sender = self.config.sender.as_ref().ok_or_else(|| {
                    NanocodeError::InvalidRequest(
                        "Pi backend requires an HTTP sender for OpenAI models".into(),
                    )
                })?;
                let endpoint = self.config.openai.as_ref().ok_or_else(|| {
                    NanocodeError::InvalidRequest(
                        "Pi backend requires an OpenAI endpoint for GPT models (set OPENAI_API_KEY or configure providers.codex)".into(),
                    )
                })?;
                let wire_session_id = if cache_retention == CacheRetention::None {
                    ""
                } else {
                    session_id_override.unwrap_or(&self.config.session_id)
                };
                let body = openai::build_request_body_with_retention(
                    endpoint,
                    openai::OpenAiRequestOptions {
                        model,
                        session_id: wire_session_id,
                        thinking,
                        max_output_tokens: Some(max_tokens),
                    },
                    system_prompt,
                    messages,
                    specs,
                    cache_retention,
                );
                openai::stream(sender.as_ref(), endpoint, wire_session_id, &body, call).await
            }
            ProviderKind::Google => {
                let sender = self
                    .config
                    .google_sender
                    .as_ref()
                    .or(self.config.sender.as_ref())
                    .ok_or_else(|| {
                        NanocodeError::InvalidRequest(
                            "Pi backend requires an HTTP sender for Google models".into(),
                        )
                    })?;
                let endpoint = self.config.google.as_ref().ok_or_else(|| {
                    NanocodeError::InvalidRequest(
                        "Pi backend requires a Google endpoint for Gemini models (set GEMINI_API_KEY or configure google)".into(),
                    )
                })?;
                let mut body = google::build_request_body(
                    google::GoogleRequestOptions {
                        model,
                        thinking,
                        max_output_tokens: max_tokens,
                    },
                    system_prompt,
                    messages,
                    specs,
                );
                google::attach_session_id(&mut body, endpoint, &self.config.session_id);
                let shared =
                    !summary || crate::sim::mutated(crate::sim::Mutation::SummaryTakesTurnRound);
                let round = usize::try_from(match shared {
                    true => self.google_round_seq.fetch_add(1, Ordering::AcqRel),
                    false => 0,
                })
                .unwrap_or(0)
                .max(messages.len())
                    + 1;
                google::stream(sender.as_ref(), endpoint, model, &body, round, call).await
            }
        }
    }

    async fn live<'a>(
        &self,
        messages: &'a mut Vec<PiMessage>,
        turn: Option<&'a str>,
    ) -> Result<Live<'a>> {
        let held = self.folded.get();
        let folded = match &self.config.fact_log {
            Some(log) if held.is_none() => Arc::new(Some(
                fold_facts::<PiFold>(log.as_ref())
                    .await
                    .map_err(|error| agent_error(error.into()))?,
            )),
            _ => held,
        };
        Ok(Live {
            turn,
            folded,
            messages,
        })
    }

    fn try_occupy(&self) -> Option<Installing<'_>> {
        self.occupant
            .send_if_modified(|occupant| {
                let idle = *occupant == Occupant::Idle;
                if idle {
                    *occupant = Occupant::Install { waiting: false };
                }
                idle
            })
            .then(|| Installing(&self.occupant))
    }

    async fn occupy(&self) -> Installing<'_> {
        let mut occupant = self.occupant.subscribe();
        loop {
            if let Some(installing) = self.try_occupy() {
                return installing;
            }
            if occupant.changed().await.is_err() {
                return std::future::pending().await;
            }
        }
    }

    async fn install_idle(&self) -> Result<()> {
        if !self.compactor.is_ready() {
            return Ok(());
        }
        if let Err(error) = self.refresh_history().await {
            return match crate::sim::mutated(crate::sim::Mutation::IdleRefoldErrorDropped) {
                true => Ok(()),
                false => Err(error),
            };
        }
        let mut messages = (*self.messages.get()).clone();
        let mut live = self.live(&mut messages, None).await?;
        Compactor::install_ready(self, &mut live).await.map(drop)
    }

    fn check_reduced(&self, live: &Live<'_>, split: usize, summary: &str) -> Result<()> {
        let history = live.history();
        let compacted = compacted_messages(summary, &history[split..]);
        let model = self.model_name();
        if estimate_model_messages_tokens(model, &compacted)
            >= estimate_model_messages_tokens(model, history)
            && !crate::sim::mutated(crate::sim::Mutation::GrowthInstalled)
        {
            return Err(NanocodeError::InvalidRequest(
                "Pi summary did not reduce the context".into(),
            ));
        }
        Ok(())
    }

    async fn compact_foreground(
        &self,
        messages: &mut Vec<PiMessage>,
        turn: &str,
        events: &AgentEventPublisher,
        cancel: &Signal,
        total_usage: &mut PiUsage,
    ) -> Result<bool> {
        let mut usage = PiUsage::default();
        let mut kept = false;
        let replaced = self
            .compactor
            .foreground(async {
                kept = !self
                    .compact_now(messages, turn, events, cancel, &mut usage)
                    .await?;
                match kept {
                    true => Err(NanocodeError::InvalidRequest(
                        "the Pi compaction kept the history".into(),
                    )),
                    false => Ok(()),
                }
            })
            .await;
        total_usage.accumulate(&usage);
        match replaced {
            Ok(()) => Ok(true),
            Err(_) if kept => Ok(false),
            Err(error) => Err(error),
        }
    }

    async fn compact_now(
        &self,
        messages: &mut Vec<PiMessage>,
        turn: &str,
        events: &AgentEventPublisher,
        cancel: &Signal,
        usage: &mut PiUsage,
    ) -> Result<bool> {
        let mut live = self.live(messages, Some(turn)).await?;
        let Some(Captured {
            cut,
            snapshot,
            active_context_tokens,
        }) = self.capture(&live)
        else {
            return Ok(false);
        };
        let index = self.model_calls.load(Ordering::Acquire);
        let started = nanocode_platform::now();
        emit_event(
            events,
            AgentEventKind::ModelCompactionStarted,
            json!({
                "after_model_call_index": index,
                "active_context_tokens": active_context_tokens,
                "auto_compact_token_limit": self.compaction_trigger(),
            }),
        );
        let (private, _) = AgentEventPublisher::channel(events.request_id().to_owned());
        let sent = AtomicU32::new(0);
        let generated = {
            let generation = self.summarize(
                &snapshot,
                usage,
                &private,
                None,
                || cancel.is_fired(),
                &sent,
            );
            match select(pin!(cancel.wait()), pin!(generation)).await {
                Either::Right((result, _)) if !cancel.is_fired() => result,
                Either::Right(_) | Either::Left(_) => Err(NanocodeError::TurnCancelled),
            }
        };
        let generated = generated.and_then(|summary| {
            self.check_reduced(&live, cut.items, &summary)
                .map(|()| summary)
        });
        let generation_failed = generated.is_err();
        let outcome = async {
            let summary = generated?;
            let staged = self
                .replace(&mut live, &cut, &summary, None, Vec::new())
                .await?;
            Ok((summary, staged))
        }
        .await;
        match outcome {
            Ok((summary, staged)) => {
                emit_event(
                    events,
                    AgentEventKind::ModelCompactionCompleted,
                    compaction_completed_payload(
                        index,
                        started,
                        CompactionStatus::Completed,
                        usage,
                        staged.as_ref(),
                        Some(summary),
                    ),
                );
                Ok(true)
            }
            Err(error) => {
                let status = CompactionStatus::failure(&error);
                if status == CompactionStatus::Unresolved
                    || (!usage.is_zero()
                        && !crate::sim::mutated(
                            crate::sim::Mutation::CompactionRejectedUsageDropped,
                        ))
                {
                    emit_event(
                        events,
                        AgentEventKind::ModelCompactionCompleted,
                        compaction_completed_payload(index, started, status, usage, None, None),
                    );
                } else {
                    emit_event(
                        events,
                        AgentEventKind::ModelCompactionFailed,
                        json!({"after_model_call_index":index,"duration_ns":nanocode_platform::elapsed(started).as_nanos(), "error":error.to_string()}),
                    );
                }
                if generation_failed && status != CompactionStatus::Unresolved {
                    return Ok(false);
                }
                Err(CompactionStatus::settlement_error(
                    error,
                    usage.to_turn_usage(None),
                ))
            }
        }
    }

    async fn summarize(
        &self,
        snapshot: &Snapshot,
        usage: &mut PiUsage,
        private: &AgentEventPublisher,
        instructions: Option<&str>,
        cancelled: impl Fn() -> bool,
        unreported: &AtomicU32,
    ) -> Result<String> {
        let Snapshot { messages, plan } = snapshot;
        let mut calls = 0;
        let mut generate = async |mut prompt: String, label: &str| {
            if let Some(text) = instructions {
                prompt.push_str("\n\n");
                prompt.push_str(text);
            }
            calls += 1;
            let index = match crate::sim::mutated(crate::sim::Mutation::SummaryTakesTurnCall) {
                true => self.model_calls.fetch_add(1, Ordering::AcqRel) + 1,
                false => calls,
            };
            let response = self
                .call_model(
                    ModelRequest {
                        system_prompt: SUMMARIZATION_SYSTEM_PROMPT,
                        messages: &[PiMessage::user_text(prompt)],
                        specs: &[],
                        thinking: Thinking::Low,
                        session_id_override: None,
                        cache_retention: CacheRetention::None,
                        summary: true,
                    },
                    &mut self
                        .call(index, private, Thinking::Low)
                        .counting(unreported),
                    usage,
                    false,
                )
                .await?;
            validate_compaction_response(&response, label)
        };
        let previous = plan.previous_summary.as_deref();
        let history = &messages[plan.history_start..plan.turn_start_idx.unwrap_or(plan.split_idx)];
        let mut summary = if plan.turn_start_idx.is_some() && history.is_empty() {
            previous.unwrap_or("No prior history.").to_owned()
        } else {
            let transcript = serialize_messages_for_summary(history);
            generate(
                build_compaction_prompt(&transcript, previous),
                "Summarization",
            )
            .await?
        };
        if let Some(start) = plan.turn_start_idx {
            let prefix = serialize_messages_for_summary(&messages[start..plan.split_idx]);
            if cancelled() {
                return Err(NanocodeError::TurnCancelled);
            }
            let text = generate(
                build_turn_prefix_prompt(&prefix),
                "Turn prefix summarization",
            )
            .await?;
            summary.push_str("\n\n---\n\n**Turn Context (split turn):**\n\n");
            summary.push_str(&text);
        }
        let file_ops = extract_file_ops(&messages[plan.history_start..plan.split_idx], previous);
        summary.push_str(&format_file_ops_xml(&file_ops));
        Ok(summary)
    }

    async fn persist_checkpoint(&self) -> Result<()> {
        self.persist_checkpoint_with(None).await
    }

    async fn persist_checkpoint_with(&self, completed: Option<usize>) -> Result<()> {
        let Some(durable) = &self.config.durable else {
            return Ok(());
        };
        let mut payload = self.checkpoint_payload().await?;
        if let Some(len) = completed {
            payload.completed = Some(ForkBoundary::Prefix(len));
            payload.steps.completed_context_step = payload.steps.context_step;
        }
        let encoded = EncodedPayload::encode(&payload.to_value()).map_err(agent_error)?;
        durable
            .commit_checkpoint(encoded)
            .await
            .map_err(agent_error)
    }

    async fn commit_pi_fact(&self, fact: OwnedFact<PiDecision>) -> Result<Option<u64>> {
        let Some(log) = &self.config.fact_log else {
            return Ok(None);
        };
        let mut current = self.held_fold(log.as_ref()).await?;
        let pending = Arc::new(Slot::new(Some(fact)));
        let committed = loop {
            let at = current.seq();
            let write = Arc::clone(&pending);
            let commit = commit_fact_with(log.as_ref(), current, move |_| Ok(write.take())).await;
            match (commit, pending.take()) {
                (Err(error @ StoreError::NotCommitted(_)), Some(fact)) => {
                    current = self.refolded(log.as_ref(), at, error).await?;
                    pending.put(fact);
                }
                (other, _) => break other,
            }
        };
        let (updated, seq) = committed.map_err(|error| agent_error(error.into()))?;
        self.folded.set(Some(updated));
        Ok(seq)
    }

    async fn held_fold(&self, log: &dyn FactLog) -> Result<Folded<PiFold>> {
        match self.folded.update(Option::take) {
            Some(current) => Ok(current),
            None => fold_facts::<PiFold>(log)
                .await
                .map_err(|error| agent_error(error.into())),
        }
    }

    async fn refolded(
        &self,
        log: &dyn FactLog,
        at: u64,
        lost: StoreError,
    ) -> Result<Folded<PiFold>> {
        let current = fold_facts::<PiFold>(log)
            .await
            .map_err(|error| agent_error(error.into()))?;
        if current.seq() == at || crate::sim::mutated(crate::sim::Mutation::LostAppendReturned) {
            self.folded.set(Some(current));
            return Err(agent_error(lost.into()));
        }
        Ok(current)
    }

    async fn commit_input(&self, decision: PiDecision, steered: bool) -> Result<()> {
        self.commit_pi_fact(Fact::Decision(Decision::Backend(decision)))
            .await?;
        if steered {
            self.acknowledge_input().await?;
        }
        Ok(())
    }

    async fn acknowledge_input(&self) -> Result<()> {
        if let Some(log) = &self.config.fact_log
            && let Err(error) = log.acknowledge_input().await
        {
            self.refresh_history().await?;
            return Err(agent_error(error.into()));
        }
        Ok(())
    }

    async fn commit_standalone_pi_decision(&self, decision: PiDecision) -> Result<()> {
        let Some(log) = &self.config.fact_log else {
            return Ok(());
        };
        let null = serde_json::value::to_raw_value(&Value::Null)
            .map_err(|e| NanocodeError::InvalidRequest(e.to_string()))?;
        let turn = format!("idle-{}", nanocode_platform::uuid_v7());
        let input = Fact::Input(nanocode_durability::facts::Input {
            turn: turn.clone(),
            kind: nanocode_durability::facts::InputKind::Harness,
            value: null.clone(),
            metadata: null,
            hand: None,
            first: None,
            session_id: None,
            item_id: None,
        });
        let decision = Fact::Decision(Decision::Backend(decision));
        let mut current = self.held_fold(log.as_ref()).await?;
        let pending = Arc::new(Slot::new(Some((input, decision))));
        let committed = loop {
            let at = current.seq();
            let (write, turn) = (Arc::clone(&pending), turn.clone());
            let commit = current.commit_batch_with(log.as_ref(), move |state: &PiFold| {
                let (input, decision) = write.take().expect("an append writes its facts once");
                if crate::sim::mutated(crate::sim::Mutation::RefusedAppendRetried) {
                    write.put((input.clone(), decision.clone()));
                }
                match state.holds_open_turn()
                    && !crate::sim::mutated(crate::sim::Mutation::NoteClosesOpenTurn)
                {
                    true => (vec![decision], None),
                    false => (vec![input, decision], Some(turn)),
                }
            });
            match (commit.await, pending.take()) {
                (Err(error @ StoreError::NotCommitted(_)), Some(facts)) => {
                    current = self.refolded(log.as_ref(), at, error).await?;
                    pending.put(facts);
                }
                (other, _) => break other,
            }
        };
        let updated = committed.map_err(|error| agent_error(error.into()))?;
        let open = updated.state().holds_open_turn();
        self.folded.set(Some(updated));
        match open {
            true => self.acknowledge_input().await,
            false => Ok(()),
        }
    }

    async fn replace(
        &self,
        live: &mut Live<'_>,
        cut: &CompactionCut<Hash>,
        summary: &str,
        installed: Option<InstalledCompaction>,
        turns: Vec<TurnMark>,
    ) -> Result<Option<StagedToolDescription>> {
        let today = utc_date_ymd(nanocode_platform::unix_millis());
        let candidate = self
            .config
            .runtime
            .compaction_model_specs(&self.config.session_id, self.config.transient)
            .await
            .map_err(NanocodeError::InvalidRequest)?;
        let staged = candidate.staged;
        let template = if crate::sim::mutated(crate::sim::Mutation::CompactionKeepsPin) {
            None
        } else {
            let (specs, _) = pi_tool_specs(candidate.specs);
            Some(PiPinnedTemplate {
                host_binding: staged
                    .clone()
                    .or_else(|| {
                        self.pinned_template
                            .read(|p| p.as_ref().and_then(|t| t.host_binding.clone()))
                    })
                    .or_else(|| {
                        self.config
                            .runtime
                            .current_host_binding(&self.config.session_id)
                    }),
                system_prompt: self.system_prompt(&specs),
                tools: specs,
                provider: Some(self.provider_kind()),
                prompt_cache_key: Some(self.config.session_id.clone()),
                date: Some(today.clone()),
                settings: nanocode_agent_core::pinned_settings(
                    &self.config.session_context.settings,
                ),
            })
        };
        let changed = || NanocodeError::InvalidRequest(HISTORY_CHANGED.into());
        if let Some(log) = &self.config.fact_log {
            let current = Option::clone(&live.folded).ok_or_else(|| {
                NanocodeError::InvalidCheckpoint("Pi compaction needs a current fold".into())
            })?;
            let turn = live.turn.unwrap_or_default().to_owned();
            let (split, revision) = (cut.items, cut.revision);
            let summary = summary.to_owned();
            let template = template.clone();
            let pinned = (*self.pinned_template.get()).clone().unwrap_or_default();
            let updated = current
                .commit_cut_with(log.as_ref(), move |state: &PiFold| {
                    let (compacting, compacted) = (history_revision(&state.messages, split)
                        == Some(revision))
                    .then(|| state.compacted(split, &summary, installed.clone(), &turns))
                    .flatten()
                    .ok_or_else(|| {
                        FoldError::Sink(StoreError::NotCommitted(HISTORY_CHANGED.to_owned()))
                    })?;
                    let template = template
                        .clone()
                        .or_else(|| (!state.has_template()).then(|| pinned.clone()));
                    compaction_facts(&turn, template, compacting, &compacted)
                })
                .await
                .map_err(|error| agent_error(error.into()))?;
            self.steps.set(updated.state().steps);
            live.messages.clone_from(&updated.state().messages);
            self.folded.set(Some(updated));
            live.folded = self.folded.get();
        } else {
            let tail = live.messages.get(cut.items..).ok_or_else(changed)?;
            let messages = compacted_messages(summary, tail);
            let completed = self.local_completed.read(|completed| {
                compacted_boundary(
                    completed.as_ref(),
                    live.messages,
                    messages.len(),
                    live.turn.is_some(),
                )
            });
            let steps = compacted_steps(completed.as_ref(), *self.steps.get());
            if let Some(durable) = &self.config.durable {
                let mut payload = self.checkpoint_payload().await?;
                payload.completed.clone_from(&completed);
                payload.steps = steps;
                payload.messages.clone_from(&messages);
                payload.template = template.clone().or(payload.template);
                payload.last_input_tokens = 0;
                payload.last_est_tokens = 0;
                let encoded = EncodedPayload::encode(&payload.to_value()).map_err(agent_error)?;
                durable
                    .commit_checkpoint(encoded)
                    .await
                    .map_err(agent_error)?;
            }
            self.steps.set(steps);
            self.local_completed.set(completed);
            *live.messages = messages;
        }
        self.messages.set(live.messages.clone());
        self.last_input_tokens.store(0, Ordering::Release);
        self.last_est_tokens.store(0, Ordering::Release);
        let Some(template) = template else {
            return Ok(None);
        };
        self.pinned_template.set(Some(template));
        self.last_announced_date.set(Some(today));
        if let Some(staged) = &staged {
            self.config
                .runtime
                .commit_compaction_mcp_description(&self.config.session_id, staged);
        }
        if self.config.fact_log.is_some()
            && let Err(error) = self.persist_checkpoint().await
        {
            emit_event(
                &self.config.events,
                AgentEventKind::ContextNotice,
                json!({"role":"system", "after_model_call_index": self.model_calls.load(Ordering::Acquire), "text":format!("Pi derivative checkpoint failed: {error}")}),
            );
        }
        Ok(staged)
    }

    async fn refresh_history(&self) -> Result<()> {
        let Some(log) = &self.config.fact_log else {
            return Ok(());
        };
        let folded = fold_facts::<PiFold>(log.as_ref())
            .await
            .map_err(|error| agent_error(error.into()))?;
        self.steps.set(folded.state().steps);
        self.messages.set(folded.state().messages.clone());
        self.pinned_template.set(folded.state().template.clone());
        self.folded.set(Some(folded));
        Ok(())
    }

    async fn refold_for_turn(&self, request_id: Option<&str>) -> Result<(bool, Option<String>)> {
        self.refresh_history().await?;
        let held = self.folded.get();
        let Some(folded) = held.as_ref() else {
            return Ok((false, None));
        };
        let state = folded.state();
        let resuming = request_id.is_some() && state.active_turn.as_deref() == request_id;
        let pending = state.pending_tool_calls();
        if pending.is_empty() {
            return Ok((
                resuming,
                if resuming {
                    state.completed_tail_text()
                } else {
                    None
                },
            ));
        }
        let mut messages = state.messages.clone();
        let intended = state.intended_calls.clone();
        drop(held);
        for call in pending {
            let reason = if intended.contains(&call.id) {
                "Interrupted after dispatch intent. The outcome is unknown. Check effects before retrying."
            } else {
                "No durable result. Dispatch and outcome are unknown. Check effects before retrying."
            };
            self.close_unfinished_calls(&mut messages, std::slice::from_ref(&call), true, reason)
                .await?;
        }
        Ok((resuming, None))
    }

    async fn close_unfinished_calls(
        &self,
        messages: &mut Vec<PiMessage>,
        calls: &[crate::types::PiToolCall],
        durable: bool,
        reason: &str,
    ) -> Result<()> {
        let content = vec![PiContent::Text {
            text: reason.to_owned(),
        }];
        for call in calls {
            if durable {
                let output_raw = serde_json::value::to_raw_value(&json!({
                    "tool_name": call.name,
                    "content": content,
                    "is_error": true,
                    "success": false,
                }))
                .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
                self.commit_pi_fact(Fact::EffectResult(EffectResult {
                    call_id: call.id.clone(),
                    output: output_raw,
                    duration_ns: Some(0),
                    status: Some("failed".to_owned()),
                    tool: Some(call.name.clone()),
                    structured_result: None,
                }))
                .await?;
            }
            messages.insert(
                before_trailing_users(messages),
                PiMessage::ToolResult {
                    tool_call_id: call.id.clone(),
                    tool_name: call.name.clone(),
                    content: content.clone(),
                    is_error: true,
                },
            );
        }
        self.messages.set(messages.clone());
        Ok(())
    }

    async fn run_turn(
        self: Arc<Self>,
        mut prompt: BackendPrompt,
        cancel: Arc<Signal>,
    ) -> Result<TurnResult> {
        let turn_num = self.turn_counter.fetch_add(1, Ordering::Relaxed) + 1;
        let turn_id = format!("pi-turn-{turn_num}");
        self.model_calls.store(0, Ordering::Release);
        self.config.runtime.control().settle_preempt();
        let started = nanocode_platform::now();
        let events = prompt.events.clone();
        let provider = self.provider_kind();

        let request_id_str = prompt.request_id.clone().unwrap_or_default();
        let (resuming_turn, resumed_completed_text) =
            self.refold_for_turn(prompt.request_id.as_deref()).await?;

        let ready = if cancel.is_fired() || self.life() != OPEN {
            Err(NanocodeError::TurnCancelled)
        } else if resuming_turn {
            Ok(())
        } else {
            self.compactor.ask_instructions(cancel.wait()).await
        };
        if let Err(error) = ready {
            if resuming_turn && self.life() == OPEN {
                self.commit_pi_fact(Fact::Decision(Decision::Backend(
                    PiDecision::TurnFinished {
                        request_id: request_id_str,
                    },
                )))
                .await?;
                self.persist_checkpoint().await?;
            }
            let elapsed_ns =
                u64::try_from(nanocode_platform::elapsed(started).as_nanos()).unwrap_or(u64::MAX);
            emit_event(
                &events,
                AgentEventKind::RunError,
                json!({ "message": error.to_string() }),
            );
            emit_event(
                &events,
                AgentEventKind::RunFailed,
                json!({
                    "status": match error {
                        NanocodeError::TurnCancelled => "cancelled",
                        _ => "failed",
                    },
                    "reason_code": error.failure_reason(),
                    "model": self.model_name(),
                    "transport": provider.transport_label(),
                    "orchestration": FAMILY,
                    "duration_ns": elapsed_ns,
                }),
            );
            return Err(error);
        }

        let accepted_turn_id = events.turn_id().unwrap_or(events.request_id()).to_owned();
        let mut steer_index: u64 = 0;
        let prompt_content = if resuming_turn {
            None
        } else {
            let content = prompt_to_contents(&mut prompt.prompt).await;
            emit_event(
                &events,
                AgentEventKind::InputAccepted,
                json!({
                    "session_id": self.config.session_id,
                    "turn_id": accepted_turn_id,
                    "item_id": format!("{accepted_turn_id}:prompt"),
                    "kind": "prompt",
                    "request_id": prompt.request_id,
                    "input": prompt.prompt.instruction,
                }),
            );
            Some(content)
        };
        emit_event(
            &events,
            AgentEventKind::RunStarted,
            run_started_payload(self.model_name(), provider, self.thinking()),
        );

        let mut messages = (*self.messages.get()).clone();
        if let Some(prompt_content) = prompt_content {
            let mut steer_contents = Vec::with_capacity(prompt.carried_steers.len());
            for (_, steer) in &mut prompt.carried_steers {
                steer_contents.push(prompt_to_contents(steer).await);
            }
            messages.push(PiMessage::User {
                content: prompt_content.clone(),
            });
            for content in &steer_contents {
                messages.push(PiMessage::User {
                    content: content.clone(),
                });
            }
            self.commit_input(
                PiDecision::TurnStarted {
                    request_id: request_id_str.clone(),
                    prompt: prompt_content,
                    steers: steer_contents,
                },
                !prompt.carried_steers.is_empty(),
            )
            .await?;
            self.messages.set(messages.clone());
            if !prompt.carried_steers.is_empty() {
                self.persist_checkpoint().await?;
            }
            for (id, steer) in &prompt.carried_steers {
                self.steer_accepted(&events, &accepted_turn_id, steer_index, Some(id), steer);
                steer_index += 1;
            }
        }

        let auto_compact = self.config.session_context.settings.auto_compact != Some(false);
        let trigger = self.compaction_trigger();

        let mut last_input_tokens = self.last_input_tokens.load(Ordering::Acquire);
        let mut last_est_tokens = self.last_est_tokens.load(Ordering::Acquire);
        let mut empty_recovered = false;
        let mut incomplete_nudged = false;
        let mut total_usage = PiUsage::default();
        let (mut output_limits, mut continuation) = self.folded.read(|fold| {
            let Some(fold) = fold.as_ref().filter(|_| resuming_turn) else {
                return (0, None);
            };
            let state = fold.state();
            let stop = state.tail_stop.as_deref().filter(|s| output_limit(s));
            (state.output_limits, stop.map(str::to_owned))
        });
        let mut overflow_recoveries: u32 = 0;
        let mut last_tool_error: Option<String> = None;
        let mut consecutive_tool_errors: usize = 0;
        let mut batched = false;
        let mut told = crate::sim::mutated(crate::sim::Mutation::TurnUnchecked);

        let outcome = loop {
            if resuming_turn && let Some(text) = resumed_completed_text {
                self.commit_pi_fact(Fact::Decision(Decision::Backend(
                    PiDecision::TurnFinished {
                        request_id: request_id_str.clone(),
                    },
                )))
                .await?;
                break Ok(TurnResult {
                    request_id: prompt.request_id.clone(),
                    turn_id: Some(turn_id.clone()),
                    final_message: text,
                    usage: Some(total_usage.to_turn_usage(None)),
                    boundary: None,
                });
            }
            if cancel.is_fired() || self.life() != OPEN {
                break Err(NanocodeError::TurnCancelled);
            }
            if std::mem::take(&mut batched) && self.ending_after_tools() {
                if !crate::sim::mutated(crate::sim::Mutation::ToolOnlyEndUnrecorded) {
                    self.commit_pi_fact(Fact::Decision(Decision::Id {
                        id: ENDED_AFTER_TOOLS.to_owned(),
                    }))
                    .await?;
                }
                break Ok(TurnResult {
                    request_id: prompt.request_id.clone(),
                    turn_id: Some(turn_id.clone()),
                    final_message: String::new(),
                    usage: Some(total_usage.to_turn_usage(None)),
                    boundary: None,
                });
            }
            if let Some(reason) = continuation.take() {
                if output_limits > MAX_OUTPUT_CONTINUATIONS {
                    break Err(NanocodeError::InvalidRequest(format!(
                        "Pi model output truncated before completion (stop_reason={reason})"
                    )));
                }
                let content = vec![PiContent::Text {
                    text: OUTPUT_CONTINUATION_PROMPT.to_owned(),
                }];
                self.commit_input(
                    PiDecision::UserMessage {
                        content: content.clone(),
                    },
                    false,
                )
                .await?;
                messages.push(PiMessage::User { content });
                self.messages.set(messages.clone());
            }
            let (live_specs, tool_routes) =
                collect_tool_specs(&self.config.runtime, &self.config.session_id)?;
            let today = utc_date_ymd(nanocode_platform::unix_millis());
            let settings = &self.config.session_context.settings;
            let refresh = crate::sim::mutated(crate::sim::Mutation::PinDropsOnSettings)
                && settings.overrides_prefix();
            let live_settings = nanocode_agent_core::pinned_settings(settings);
            let (mut system_prompt, mut specs, mut pinned_cache_key) =
                if crate::sim::mutated(crate::sim::Mutation::ResumeRebuildsPrefix) || refresh {
                    (self.system_prompt(&live_specs), live_specs, None)
                } else if let Some(pinned) = (*self.pinned_template.get()).clone()
                    && (crate::sim::mutated(crate::sim::Mutation::SettingsChangeKeepsPin)
                        || !nanocode_agent_core::settings_repin(
                            pinned.settings.as_deref(),
                            live_settings.as_deref(),
                        ))
                {
                    if crate::sim::mutated(crate::sim::Mutation::ToldBeforeInstall)
                        && !std::mem::replace(&mut told, true)
                    {
                        self.tell_instructions(&mut messages).await?;
                    }
                    let prev_date = (*self.last_announced_date.get()).clone();
                    let date_ref = prev_date.as_deref().or(pinned.date.as_deref());
                    if date_ref.is_some_and(|date| date != today) {
                        self.last_announced_date.set(Some(today.clone()));
                        let notice =
                            format!("{NOTICE_OPEN}Current UTC date is now {today}.{NOTICE_CLOSE}");
                        let content = vec![PiContent::Text { text: notice }];
                        messages.push(PiMessage::User {
                            content: content.clone(),
                        });
                        self.messages.set(messages.clone());
                        self.commit_pi_fact(Fact::Decision(Decision::Backend(
                            PiDecision::UserMessage { content },
                        )))
                        .await?;
                    }
                    (pinned.system_prompt, pinned.tools, pinned.prompt_cache_key)
                } else {
                    let live_prompt = self.system_prompt(&live_specs);
                    let pinned = PiPinnedTemplate {
                        host_binding: self
                            .config
                            .runtime
                            .current_host_binding(&self.config.session_id),
                        system_prompt: live_prompt.clone(),
                        tools: live_specs.clone(),
                        provider: Some(provider),
                        prompt_cache_key: Some(self.config.session_id.clone()),
                        date: Some(today.clone()),
                        settings: live_settings,
                    };
                    self.pinned_template.set(Some(pinned.clone()));
                    self.last_announced_date.set(Some(today));
                    self.commit_pi_fact(Fact::Decision(Decision::Backend(PiDecision::Template(
                        pinned,
                    ))))
                    .await?;
                    (
                        live_prompt,
                        live_specs,
                        Some(self.config.session_id.clone()),
                    )
                };

            let pending_steers = self
                .active
                .update(|active| active.as_mut().map(|turn| std::mem::take(&mut turn.steers)))
                .unwrap_or_default();
            if !pending_steers.is_empty() {
                self.config.runtime.control().settle_preempt();
            }
            for mut steer in pending_steers {
                if cancel.is_fired() {
                    return Err(NanocodeError::TurnCancelled);
                }
                let content = prompt_to_contents(&mut steer.prompt).await;
                self.commit_input(
                    PiDecision::UserMessage {
                        content: content.clone(),
                    },
                    true,
                )
                .await?;
                messages.push(PiMessage::User { content });
                self.messages.set(messages.clone());
                self.persist_checkpoint().await?;
                self.steer_accepted(
                    &events,
                    &accepted_turn_id,
                    steer_index,
                    steer.id.as_deref(),
                    &steer.prompt,
                );
                steer_index += 1;
            }

            if let Some(reminders) = &self.deadline
                && let Some(notice) = reminders.notice()
            {
                let reminder = format!("<system-reminder>\n{notice}\n</system-reminder>");
                emit_event(
                    &events,
                    AgentEventKind::ContextNotice,
                    json!({
                        "role": "user",
                        "text": &reminder,
                    }),
                );
                let content = vec![PiContent::Text { text: reminder }];
                messages.push(PiMessage::User {
                    content: content.clone(),
                });
                self.messages.set(messages.clone());
                self.commit_pi_fact(Fact::Decision(Decision::Backend(PiDecision::UserMessage {
                    content,
                })))
                .await?;
            }

            let est_now = estimate_model_messages_tokens(self.model_name(), &messages);
            let est_tokens = calibrated_tokens(est_now, last_input_tokens, last_est_tokens);
            let load = ContextLoad {
                input: est_tokens,
                window: self.window(),
                trigger,
            };
            let mut live = self.live(&mut messages, Some(&request_id_str)).await?;
            let boundary = Compactor::at_boundary(&self, &mut live, load, cancel.wait()).await?;
            if boundary == AtBoundary::Overflow {
                self.compact_foreground(
                    &mut messages,
                    &request_id_str,
                    &events,
                    &cancel,
                    &mut total_usage,
                )
                .await?;
            }
            if boundary != AtBoundary::Unchanged
                && let Some(pinned) = (*self.pinned_template.get()).clone()
            {
                last_input_tokens = self.last_input_tokens.load(Ordering::Acquire);
                last_est_tokens = self.last_est_tokens.load(Ordering::Acquire);
                system_prompt = pinned.system_prompt;
                specs = pinned.tools;
                pinned_cache_key = pinned.prompt_cache_key;
            }

            if cancel.is_fired() {
                break Err(NanocodeError::TurnCancelled);
            }
            if !std::mem::replace(&mut told, true) {
                self.tell_instructions(&mut messages).await?;
            }
            let thinking = self.thinking();
            let model_started = nanocode_platform::now();
            let model_result = {
                let mut call = self.model_call(&events, thinking);
                let model_fut = self.call_model(
                    ModelRequest {
                        system_prompt: &system_prompt,
                        messages: &messages,
                        specs: &specs,
                        thinking,
                        session_id_override: pinned_cache_key.as_deref(),
                        cache_retention: self.cache_retention,
                        summary: false,
                    },
                    &mut call,
                    &mut total_usage,
                    empty_recovered,
                );
                let cut = self.cut_by_steer();
                let result = match select(
                    pin!(cancel.wait()),
                    select(Box::pin(model_fut), Box::pin(cut)),
                )
                .await
                {
                    Either::Left(_) => Some(Err(NanocodeError::TurnCancelled)),
                    Either::Right((Either::Left((res, _)), _)) => Some(res),
                    Either::Right((Either::Right(((), _)), _)) => None,
                };
                let Some(result) = result else {
                    call.fail(true);
                    continue;
                };
                result
            };
            let mut response = match model_result {
                Ok(resp) => resp,
                Err(error) => {
                    if auto_compact
                        && ProviderFailure::get(&error).is_some_and(ProviderFailure::overflow)
                        && overflow_recoveries < MAX_OVERFLOW_COMPACTION_RECOVERIES
                        && !self.compactor.never_compacts()
                    {
                        overflow_recoveries += 1;
                        if self
                            .compact_foreground(
                                &mut messages,
                                &request_id_str,
                                &events,
                                &cancel,
                                &mut total_usage,
                            )
                            .await?
                        {
                            last_input_tokens = 0;
                            last_est_tokens = 0;
                            continue;
                        }
                        if cancel.is_fired() {
                            break Err(NanocodeError::TurnCancelled);
                        }
                    }
                    break Err(error);
                }
            };
            let model_duration_ns =
                u64::try_from(nanocode_platform::elapsed(model_started).as_nanos())
                    .unwrap_or(u64::MAX);
            if response.reported_model.is_none() {
                response.reported_model = Some(self.model_name().to_owned());
            }
            if response.provider.is_none() {
                response.provider = Some(provider);
            }

            let stop_lower = response.stop_reason.as_deref().map(str::to_ascii_lowercase);
            let tool_calls = response.tool_calls();
            let mut text = response.text();
            let has_visible_content = !text.trim().is_empty() || !tool_calls.is_empty();

            let model_out_seq = match serde_json::value::to_raw_value(&response) {
                Ok(raw) => {
                    self.commit_pi_fact(Fact::ModelOut(ModelOut {
                        turn: request_id_str.clone(),
                        response: raw,
                        content: None,
                        duration_ns: Some(model_duration_ns),
                        attempt: None,
                        time_to_first_event_ns: None,
                        time_to_first_output_ns: None,
                        replayed: false,
                    }))
                    .await?
                }
                Err(error) => return Err(NanocodeError::InvalidRequest(error.to_string())),
            };

            let is_output_truncated = stop_lower.as_deref().is_some_and(output_limit);
            let preserve_reasoning_cut =
                is_output_truncated && has_preservable_reasoning(&response.content, provider);
            if !response.content.is_empty() && (has_visible_content || preserve_reasoning_cut) {
                messages.push(PiMessage::Assistant {
                    content: response.content.clone(),
                    model: response.reported_model.clone(),
                    provider: Some(provider),
                });
                self.messages.set(messages.clone());
                self.persist_checkpoint().await?;
            }

            let reported_context = response.usage.context_tokens();
            if reported_context > 0 {
                last_input_tokens = reported_context;
                last_est_tokens = estimate_model_messages_tokens(self.model_name(), &messages);
                self.last_input_tokens
                    .store(last_input_tokens, Ordering::Release);
                self.last_est_tokens
                    .store(last_est_tokens, Ordering::Release);
            }

            if tool_calls.is_empty() {
                if matches!(stop_lower.as_deref(), Some("pauseturn" | "pause_turn")) {
                    continue;
                }
                if is_output_truncated {
                    output_limits += 1;
                    continuation = response.stop_reason;
                    continue;
                }
                let ending = self.ending_after_tools();
                if !ending && self.has_pending_steers() {
                    continue;
                }
                if response.is_empty_answer()
                    && self.config.session_context.settings.persistence_nudge == Some(false)
                {
                    text.clear();
                } else if !ending
                    && let Some(recovery_prompt) = turn_recovery_prompt(
                        &text,
                        &self.config.session_context.settings,
                        &mut empty_recovered,
                        &mut incomplete_nudged,
                    )
                {
                    let nudge = vec![PiContent::Text {
                        text: recovery_prompt.to_owned(),
                    }];
                    messages.push(PiMessage::User {
                        content: nudge.clone(),
                    });
                    self.messages.set(messages.clone());
                    self.commit_pi_fact(Fact::Decision(Decision::Backend(
                        PiDecision::UserMessage { content: nudge },
                    )))
                    .await?;
                    continue;
                } else if !ending && text.trim().is_empty() {
                    break Err(NanocodeError::InvalidRequest(EMPTY_RESPONSE.into()));
                }
                let turn_usage = total_usage.to_turn_usage(None);
                break Ok(TurnResult {
                    request_id: prompt.request_id.clone(),
                    turn_id: Some(turn_id.clone()),
                    final_message: text,
                    usage: Some(turn_usage),
                    boundary: None,
                });
            }

            output_limits = 0;
            batched = true;

            let mut cancelled_at: Option<usize> = None;
            let mut round_all_errors = true;
            let mut round_error_sig = String::new();
            let mut extract_block_idx: u32 = 0;
            let mut header = nanocode_tool_host::context_steps::for_session(
                &self.config.session_context.settings,
                self.steps.get().context_step,
                response.usage.total_input_tokens(),
                self.config
                    .context_window
                    .unwrap_or_else(|| default_context_window(self.model_name())),
            );
            let batches = tool_call_batches(&tool_calls, &tool_routes, &self.config.runtime);
            for batch in batches {
                if cancel.is_fired() || self.life() != OPEN {
                    cancelled_at = Some(batch.start);
                    break;
                }

                let mut pending = OpenToolCalls::new(&events);
                for idx in batch.clone() {
                    let call = &tool_calls[idx];
                    let is_extractable_tool = specs.iter().any(|spec| spec.name == call.name)
                        || crate::tools::HAND_TOOLS.contains(&call.name.as_str());
                    if is_extractable_tool {
                        if let Some(seq) = model_out_seq {
                            self.commit_pi_fact(Fact::Intent(Intent {
                                turn: prompt.request_id.clone(),
                                call_id: call.id.clone(),
                                tool: call.name.clone(),
                                target: IntentTarget::ToolUse(BlockRef {
                                    model_out: seq,
                                    block: extract_block_idx,
                                }),
                                cell: false,
                            }))
                            .await?;
                        }
                        extract_block_idx = extract_block_idx.saturating_add(1);
                    }

                    pending.start(&call.id, &call.name, None);
                    emit_event(
                        &events,
                        AgentEventKind::ToolCall,
                        json!({
                            "call_id": call.id,
                            "tool": call.name,
                            "arguments": call.arguments,
                        }),
                    );
                }

                let model_name = self.model_name();
                let session_id = &self.config.session_id;
                let root_session_id = &self.config.lineage.root_session_id;
                let runtime = &self.config.runtime;
                let session_settings = &self.config.session_context.settings;
                let model_call_index = u64::from(self.model_calls.load(Ordering::Acquire));
                let batch_events = &events;
                let batch_results = join_in_order(batch.clone().map(|idx| {
                    let call = &tool_calls[idx];
                    let route = tool_routes
                        .get(&call.name)
                        .copied()
                        .unwrap_or(ToolRoute::Direct);
                    let cancel = Arc::clone(&cancel);
                    let turn_id = turn_id.as_str();
                    async move {
                        let tool_started = nanocode_platform::now();
                        let outcome = if let Some(text) =
                            nanocode_tool_host::__private::python_only_refusal(
                                &call.name,
                                session_settings,
                            )
                        {
                            Some((vec![PiContent::Text { text }], true))
                        } else if let Some(unparsed) = call
                            .arguments
                            .get(crate::types::UNPARSED_TOOL_ARGUMENTS_KEY)
                        {
                            let err_msg = unparsed
                                .get("error")
                                .and_then(Value::as_str)
                                .unwrap_or("invalid JSON arguments");
                            Some((
                                vec![PiContent::Text {
                                    text: format!(
                                        "Malformed JSON arguments for tool '{}': {err_msg}. Retry with valid JSON object arguments.",
                                        call.name
                                    ),
                                }],
                                true,
                            ))
                        } else {
                            let ctx = ToolContext::new(model_name, session_id, &call.id, &[], 0)
                                .with_turn_id(Some(turn_id))
                                .with_root_session_id(Some(root_session_id));
                            let tool_fut = execute_routed_tool(
                                runtime,
                                route,
                                &call.name,
                                &call.arguments,
                                ctx,
                                batch_events,
                                model_call_index,
                            );
                            let cancel_tool = cancel.wait();
                            match select(Box::pin(tool_fut), Box::pin(cancel_tool)).await {
                                Either::Left((Ok(result), _)) => Some(result),
                                Either::Left((Err(error), _)) => {
                                    Some((vec![PiContent::Text { text: error }], true))
                                }
                                Either::Right(((), _)) => None,
                            }
                        };
                        let tool_duration_ns =
                            u64::try_from(nanocode_platform::elapsed(tool_started).as_nanos())
                                .unwrap_or(u64::MAX);
                        (outcome, tool_duration_ns)
                    }
                }));
                let batch_results = self.interrupt_due_steers(batch_results).await;

                let mut batch_cancelled = false;
                let batch_start = messages.len();
                for (idx, result) in batch.clone().zip(batch_results) {
                    let call = &tool_calls[idx];
                    let (result, tool_duration_ns) = result;
                    let Some((mut result_content, is_error)) = result else {
                        batch_cancelled = true;
                        let cancelled_content = vec![PiContent::Text {
                            text: OpenToolCalls::INTERRUPTED.to_owned(),
                        }];
                        if self.life() == OPEN {
                            let output_raw = serde_json::value::to_raw_value(&json!({
                                "tool_name": call.name,
                                "content": cancelled_content,
                                "is_error": true,
                                "success": false,
                            }))
                            .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
                            self.commit_pi_fact(Fact::EffectResult(EffectResult {
                                call_id: call.id.clone(),
                                output: output_raw,
                                duration_ns: Some(tool_duration_ns),
                                status: Some("failed".to_owned()),
                                tool: Some(call.name.clone()),
                                structured_result: None,
                            }))
                            .await?;
                        }
                        messages.push(PiMessage::ToolResult {
                            tool_call_id: call.id.clone(),
                            tool_name: call.name.clone(),
                            content: cancelled_content,
                            is_error: true,
                        });
                        continue;
                    };

                    pending.complete(&call.id);
                    emit_event(
                        &events,
                        AgentEventKind::ToolResult,
                        json!({
                            "call_id": call.id,
                            "tool": call.name,
                            "status": if is_error { "failed" } else { "completed" },
                            "duration_ns": tool_duration_ns,
                            "result": result_content.iter().filter_map(|block| match block {
                                PiContent::Text { text } => Some(text.as_str()),
                                _ => None,
                            }).collect::<String>(),
                        }),
                    );

                    if is_error {
                        let preview = result_content
                            .iter()
                            .filter_map(|block| match block {
                                PiContent::Text { text } => Some(text.as_str()),
                                _ => None,
                            })
                            .next()
                            .unwrap_or_default();
                        let cut = preview.floor_char_boundary(preview.len().min(160));
                        if !round_error_sig.is_empty() {
                            round_error_sig.push('|');
                        }
                        round_error_sig.push_str(&call.name);
                        round_error_sig.push(':');
                        round_error_sig.push_str(&preview[..cut]);
                    } else {
                        round_all_errors = false;
                    }
                    if self.config.fact_log.is_some() {
                        let output = json!({
                            "tool_name": call.name,
                            "content": result_content,
                            "is_error": is_error,
                            "success": !is_error,
                        });
                        let output_raw = serde_json::value::to_raw_value(&output)
                            .map_err(|error| NanocodeError::InvalidRequest(error.to_string()))?;
                        self.commit_pi_fact(Fact::EffectResult(EffectResult {
                            call_id: call.id.clone(),
                            output: output_raw,
                            duration_ns: Some(tool_duration_ns),
                            status: Some(if is_error { "failed" } else { "completed" }.to_owned()),
                            tool: Some(call.name.clone()),
                            structured_result: None,
                        }))
                        .await?;
                    }
                    if let Some(header) = header.take() {
                        if self.config.fact_log.is_some() {
                            self.commit_pi_fact(Fact::Decision(Decision::Backend(
                                PiDecision::ContextPrefix {
                                    call_id: call.id.clone(),
                                    header: header.clone(),
                                },
                            )))
                            .await?;
                        }
                        crate::fold::prepend_context(&mut result_content, &header);
                        self.steps.update(|steps| steps.context_step = header.step);
                    }
                    messages.push(PiMessage::ToolResult {
                        tool_call_id: call.id.clone(),
                        tool_name: call.name.clone(),
                        content: result_content,
                        is_error,
                    });
                }
                self.messages.update(|current| {
                    let end = before_trailing_users(current);
                    current.splice(end..end, messages[batch_start..].iter().cloned());
                });
                if batch_cancelled {
                    cancelled_at = Some(batch.end);
                    break;
                }
            }
            self.messages.read(|current| {
                messages.extend_from_slice(&current[before_trailing_users(current)..]);
            });
            self.acknowledge_input().await?;
            self.persist_checkpoint().await?;

            if cancelled_at.is_none() {
                if round_all_errors && !round_error_sig.is_empty() {
                    if last_tool_error.as_deref() == Some(round_error_sig.as_str()) {
                        consecutive_tool_errors += 1;
                    } else {
                        last_tool_error = Some(round_error_sig);
                        consecutive_tool_errors = 1;
                    }
                    if consecutive_tool_errors >= MAX_CONSECUTIVE_IDENTICAL_TOOL_ERRORS {
                        break Err(NanocodeError::InvalidRequest(format!(
                            "Pi aborted after {consecutive_tool_errors} consecutive identical tool errors: {}",
                            last_tool_error.as_deref().unwrap_or_default()
                        )));
                    }
                } else {
                    last_tool_error = None;
                    consecutive_tool_errors = 0;
                }
            }

            if let Some(from_idx) = cancelled_at {
                self.close_unfinished_calls(
                    &mut messages,
                    &tool_calls[from_idx..],
                    self.life() == OPEN,
                    "Tool call cancelled before dispatch.",
                )
                .await?;
                break Err(NanocodeError::TurnCancelled);
            }
        };

        let finished = outcome.is_ok()
            || (matches!(outcome, Err(NanocodeError::TurnCancelled))
                && cancel.is_fired()
                && self.life() == OPEN);
        if finished {
            self.commit_pi_fact(Fact::Decision(Decision::Backend(
                PiDecision::TurnFinished {
                    request_id: request_id_str.clone(),
                },
            )))
            .await?;
        }
        let completed = (finished
            && (outcome.is_ok()
                || !crate::sim::mutated(crate::sim::Mutation::CancelledTurnUnforkable))
            && self.config.fact_log.is_none())
        .then_some(messages.len());
        self.messages.set(messages);
        self.persist_checkpoint_with(completed).await?;
        if let Some(len) = completed {
            self.steps
                .update(|steps| steps.completed_context_step = steps.context_step);
            self.local_completed.set(Some(ForkBoundary::Prefix(len)));
        }

        let elapsed_ns =
            u64::try_from(nanocode_platform::elapsed(started).as_nanos()).unwrap_or(u64::MAX);
        match &outcome {
            Ok(result) => {
                emit_event(
                    &events,
                    AgentEventKind::RunCompleted,
                    json!({
                        "status": "completed",
                        "model": self.model_name(),
                        "transport": provider.transport_label(),
                        "orchestration": FAMILY,
                        "duration_ns": elapsed_ns,
                        "final_message": result.final_message,
                        "usage": result.usage,
                    }),
                );
            }
            Err(error) => {
                emit_event(
                    &events,
                    AgentEventKind::RunError,
                    json!({ "message": error.to_string() }),
                );
                let mut payload = json!({
                    "reason_code": error.failure_reason(),
                    "status": match error {
                        NanocodeError::TurnCancelled | NanocodeError::TurnStopped => "cancelled",
                        _ => "failed",
                    },
                    "model": self.model_name(),
                    "transport": provider.transport_label(),
                    "orchestration": FAMILY,
                    "duration_ns": elapsed_ns,
                });
                if let Some(failure) = ProviderFailure::get(error) {
                    payload["error"] = Value::String(failure.to_string());
                }
                emit_event(&events, AgentEventKind::RunFailed, payload);
            }
        }

        outcome
    }

    fn ending_after_tools(&self) -> bool {
        if crate::sim::mutated(crate::sim::Mutation::EndAfterToolsIgnored) {
            return false;
        }
        let Some(unread) = self.active.update(|active| {
            let turn = active.as_mut().filter(|turn| turn.ending)?;
            if crate::sim::mutated(crate::sim::Mutation::EndAfterToolsKeepsSteers) {
                return Some(Vec::new());
            }
            Some(std::mem::take(&mut turn.steers))
        }) else {
            return false;
        };
        self.withdrawn_steers.update(|withdrawn| {
            withdrawn.extend(unread.iter().filter_map(|steer| steer.id.clone()));
        });
        true
    }

    fn enqueue(&self, key: Option<u64>, steer: PendingSteer) -> Result<()> {
        self.active.update(|active| {
            let turn = active
                .as_mut()
                .filter(|turn| {
                    key.is_none_or(|id| turn.key == id) && !turn.cancel.is_fired() && !turn.ending
                })
                .ok_or(NanocodeError::TurnNotSteerable)?;
            turn.steers.push(steer.clone());
            Ok::<_, NanocodeError>(())
        })?;
        self.steered
            .send_modify(|generation| *generation = generation.wrapping_add(1));
        Ok(())
    }

    async fn cut_by_steer(&self) {
        let mut steered = self.steered.subscribe();
        loop {
            if self.active.read(|active| {
                active
                    .as_ref()
                    .is_some_and(|turn| turn.steers.iter().any(|steer| steer.cuts))
            }) {
                return;
            }
            if steered.changed().await.is_err() {
                return std::future::pending().await;
            }
        }
    }

    async fn interrupt_due_steers<T>(&self, work: impl Future<Output = T>) -> T {
        let mut work = std::pin::pin!(work);
        let mut steered = self.steered.subscribe();
        let mut preempted = false;
        loop {
            let due = self
                .active
                .read(|active| {
                    active.as_ref().and_then(|turn| {
                        turn.steers
                            .iter()
                            .filter_map(|steer| {
                                if crate::sim::mutated(crate::sim::Mutation::SteerPreemptsCell) {
                                    Some(nanocode_platform::now())
                                } else {
                                    steer.due
                                }
                            })
                            .min()
                    })
                })
                .filter(|_| !preempted);
            if due.is_some_and(|at| at <= nanocode_platform::now()) {
                preempted = true;
                self.config.runtime.control().preempt_turn().await;
                continue;
            }
            let expired = async {
                match due {
                    Some(at) => nanocode_platform::sleep_until(at).await,
                    None => std::future::pending().await,
                }
            };
            nanocode_sync::select! {
                done = &mut work => return done,
                changed = steered.changed() => {
                    if changed.is_err() {
                        return work.await;
                    }
                }
                () = expired => {}
            }
        }
    }

    fn abort_start(&self) {
        self.active.set(None);
        self.occupant.send_modify(|occupant| {
            *occupant = match occupant {
                Occupant::Install { .. } => Occupant::Install { waiting: false },
                Occupant::Idle | Occupant::Turn => Occupant::Idle,
            };
        });
    }

    fn start_turn(self: Arc<Self>, prompt: BackendPrompt) -> Result<(BackendTurn, bool)> {
        if self.life() != OPEN {
            return Err(NanocodeError::AgentStopped);
        }
        if prompt.cancel_on_admission
            && crate::sim::mutated(crate::sim::Mutation::CancelAdmissionCorruptsState)
        {
            return Ok((
                BackendTurn {
                    request_id: prompt.request_id,
                    result: Box::pin(async { Err(NanocodeError::TurnCancelled) }),
                },
                false,
            ));
        }
        let claimed = self.occupant.send_if_modified(|occupant| {
            *occupant = match occupant {
                Occupant::Idle => Occupant::Turn,
                Occupant::Install { waiting: false }
                    if !crate::sim::mutated(crate::sim::Mutation::PromptRefusedAtInstall) =>
                {
                    Occupant::Install { waiting: true }
                }
                Occupant::Turn | Occupant::Install { .. } => return false,
            };
            true
        });
        if !claimed {
            if prompt.cancel_on_admission {
                let events = prompt.events;
                let model = self.model_name().to_owned();
                let transport = self.provider_kind().transport_label();
                return Ok((
                    BackendTurn {
                        request_id: prompt.request_id,
                        result: Box::pin(async move {
                            emit_event(
                                &events,
                                AgentEventKind::RunError,
                                json!({ "message": NanocodeError::TurnCancelled.to_string() }),
                            );
                            emit_event(
                                &events,
                                AgentEventKind::RunFailed,
                                json!({
                                    "status": "cancelled",
                                    "reason_code": NanocodeError::TurnCancelled.failure_reason(),
                                    "model": model,
                                    "transport": transport,
                                    "orchestration": FAMILY,
                                    "duration_ns": 0_u64,
                                }),
                            );
                            Err(NanocodeError::TurnCancelled)
                        }),
                    },
                    false,
                ));
            }
            return Err(NanocodeError::InvalidRequest(
                "another Pi turn is already running".into(),
            ));
        }
        let cancel = Arc::new(Signal::new());
        if prompt.cancel_on_admission {
            cancel.fire();
        }
        self.active.set(Some(ActiveTurn {
            steers: Vec::new(),
            key: prompt.key.0,
            cancel: Arc::clone(&cancel),
            ending: false,
        }));
        self.withdrawn_steers.set(std::collections::HashSet::new());
        let request_id = prompt.request_id.clone();
        let fut = async move {
            let mut occupant = self.occupant.subscribe();
            while *occupant.borrow_and_update() != Occupant::Turn {
                if occupant.changed().await.is_err() {
                    return std::future::pending().await;
                }
            }
            let outcome = Arc::clone(&self).run_turn(prompt, cancel).await;
            self.active.set(None);
            self.occupant.send_replace(Occupant::Idle);
            outcome
        };
        Ok((
            BackendTurn {
                request_id,
                result: Box::pin(fut),
            },
            true,
        ))
    }
}

impl PreparedCompaction for Inner {
    type Revision = Hash;
    type Snapshot = Snapshot;
    type Summary = String;
    type Live<'a> = Live<'a>;

    fn compactor(&self) -> &Compactor<Self> {
        &self.compactor
    }

    fn cut(&self, live: &Live<'_>, items: usize) -> Option<CompactionCut<Hash>> {
        Some(CompactionCut {
            items,
            revision: history_revision(live.history(), items)?,
            model: self.model_name().to_owned(),
            account: None,
        })
    }

    fn capture(&self, live: &Live<'_>) -> Option<Captured<Self>> {
        let history = live.history();
        let closed = &history[..request_boundary(history)];
        let plan = plan_compaction_split(closed, DEFAULT_KEEP_RECENT_TOKENS)?;
        Some(Captured {
            cut: self.cut(live, plan.split_idx)?,
            active_context_tokens: calibrated_tokens(
                estimate_model_messages_tokens(self.model_name(), history),
                self.last_input_tokens.load(Ordering::Acquire),
                self.last_est_tokens.load(Ordering::Acquire),
            ),
            snapshot: Snapshot {
                messages: closed[..plan.split_idx].to_vec(),
                plan,
            },
        })
    }

    fn capture_last_boundary(self: Arc<Self>) -> BackendFuture<Result<Option<Captured<Self>>>> {
        Box::pin(async move {
            if self.life() != OPEN {
                return Err(NanocodeError::AgentStopped);
            }
            let idle = self.try_occupy();
            if idle.is_some() {
                self.refresh_history().await?;
            }
            let mut messages = (*self.messages.get()).clone();
            let live = self.live(&mut messages, None).await?;
            Ok(self.capture(&live))
        })
    }

    fn prepare(
        self: Arc<Self>,
        ticket: Arc<Ticket<Self>>,
        run: CompactionRun,
    ) -> BackendFuture<Preparation<String>> {
        Box::pin(async move {
            let mut usage = PiUsage::default();
            let unreported = AtomicU32::new(0);
            let summary = {
                let generation = self.summarize(
                    ticket.snapshot(),
                    &mut usage,
                    run.events(),
                    run.focus.as_deref(),
                    || run.is_cancelled(),
                    &unreported,
                );
                nanocode_sync::select! {
                    () = run.cancelled() => Err(NanocodeError::TurnCancelled),
                    summary = generation => summary,
                }
            };
            let usage = usage.to_turn_usage(None);
            Preparation {
                usage: match unreported.load(Ordering::Acquire) {
                    0 => SummaryUsage::Exact(usage),
                    _ => SummaryUsage::AtLeast(usage),
                },
                summary,
            }
        })
    }

    fn install<'a>(
        &'a self,
        install: Install<'a, Self>,
        live: &'a mut Live<'_>,
    ) -> CompactionFuture<'a, Result<CompactionInstalled>> {
        Box::pin(async move {
            let Install {
                installed,
                trigger,
                cut,
                summary,
                turns,
                ..
            } = install;
            if trigger == CompactionTrigger::Threshold {
                self.check_reduced(live, cut.items, &summary)?;
            }
            let host_binding = self
                .replace(live, cut, &summary, Some(installed), turns)
                .await?;
            let model = self.model_name();
            let tail = &live.messages[1..];
            Ok(CompactionInstalled {
                tail: CompactionTail {
                    items: tail.len() as u64,
                    tokens: estimate_model_messages_tokens(model, tail),
                },
                input_tokens: estimate_model_messages_tokens(model, live.messages),
                content: CompactionContent::Summary(Some(summary)),
                host_binding,
                refusal_fallback: None,
            })
        })
    }

    fn install_when_idle(self: Arc<Self>) -> BackendFuture<Result<()>> {
        Box::pin(async move {
            self.compactor.rendered().await;
            let _idle = self.occupy().await;
            let installed = self.install_idle().await;
            if let Err(error) = &installed
                && CompactionStatus::failure(error) == CompactionStatus::Unresolved
                && !crate::sim::mutated(crate::sim::Mutation::UnresolvedInstallKeepsDriver)
            {
                self.life.store(STOPPED, Ordering::Release);
            }
            installed
        })
    }
}

fn spawned(turn: BackendTurn) -> BackendTurn {
    let BackendTurn { request_id, result } = turn;
    let (finished, outcome) = nanocode_sync::oneshot::channel();
    nanocode_platform::spawn(async move {
        let _ = finished.send(result.await);
    });
    BackendTurn {
        request_id,
        result: Box::pin(async move { outcome.await.unwrap_or(Err(NanocodeError::AgentStopped)) }),
    }
}

impl LifecycleBackend for Driver {
    fn harness_family(&self) -> HarnessFamily {
        HarnessFamily::new(FAMILY)
    }

    fn capabilities(&self) -> Capabilities {
        let mut caps = Capabilities::NONE;
        caps.checkpoint = true;
        caps.compaction = true;
        caps.fork = true;
        caps.resume = self.inner.config.durable.is_some() || self.inner.config.fact_log.is_some();
        caps.steering = true;
        caps.identified_steering = true;
        caps.developer_messages = true;
        caps.thinking = Mutability::BetweenTurns;
        caps
    }

    fn persistence(&self) -> Option<Persistence> {
        self.inner
            .config
            .durable
            .as_ref()
            .map(|_| Persistence::durable(self.inner.config.session_id.clone()))
    }

    fn submit(&self, prompt: BackendPrompt) -> BackendFuture<Result<BackendTurn>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            let begun = prompt.begun.clone();
            let (turn, claimed) = Arc::clone(&inner).start_turn(prompt)?;
            if claimed
                && let Some(begun) = begun
                && let Err(error) = begun().await
            {
                inner.abort_start();
                return Err(error);
            }
            Ok(spawned(turn))
        })
    }

    fn route(&self, prompt: BackendPrompt) -> BackendFuture<Result<BackendPromptRoute>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            if inner.life() != OPEN {
                return Err(NanocodeError::AgentStopped);
            }
            if inner
                .enqueue(
                    None,
                    PendingSteer {
                        id: prompt.request_id.clone(),
                        prompt: prompt.prompt.clone(),
                        due: None,
                        cuts: false,
                    },
                )
                .is_ok()
            {
                return Ok(BackendPromptRoute::Steered);
            }
            let begun = prompt.begun.clone();
            let (turn, claimed) = Arc::clone(&inner).start_turn(prompt)?;
            if claimed
                && let Some(begun) = begun
                && let Err(error) = begun().await
            {
                inner.abort_start();
                return Err(error);
            }
            Ok(BackendPromptRoute::Started(spawned(turn)))
        })
    }

    fn steer(&self, key: BackendTurnKey, prompt: Prompt) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            inner.enqueue(
                Some(key.0),
                PendingSteer {
                    id: None,
                    prompt,
                    due: None,
                    cuts: false,
                },
            )
        })
    }

    fn steer_with_id(
        &self,
        key: BackendTurnKey,
        id: String,
        prompt: Prompt,
    ) -> BackendFuture<Result<()>> {
        self.steer_with_priority(key, id, prompt, SteerPriority::Next)
    }

    fn steer_with_priority(
        &self,
        key: BackendTurnKey,
        id: String,
        prompt: Prompt,
        priority: SteerPriority,
    ) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        let accepted = nanocode_platform::now();
        let (due, cuts) = match priority {
            SteerPriority::Now if !crate::sim::mutated(crate::sim::Mutation::NowWaits) => (
                Some(accepted),
                !crate::sim::mutated(crate::sim::Mutation::NowKeepsOutput),
            ),
            SteerPriority::NextWithin(after)
                if !crate::sim::mutated(crate::sim::Mutation::SteerDeadlineIgnored) =>
            {
                (accepted.checked_add(after), false)
            }
            SteerPriority::Now | SteerPriority::NextWithin(_) | SteerPriority::Next => {
                (None, false)
            }
        };
        Box::pin(async move {
            inner.enqueue(
                Some(key.0),
                PendingSteer {
                    id: Some(id),
                    prompt,
                    due,
                    cuts,
                },
            )
        })
    }

    fn withdraw_steer(&self, key: BackendTurnKey, id: String) -> BackendFuture<Result<bool>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            let withdrawn = inner.active.update(|active| {
                let Some(turn) = active.as_mut().filter(|turn| turn.key == key.0) else {
                    return false;
                };
                let before = turn.steers.len();
                turn.steers
                    .retain(|entry| entry.id.as_deref() != Some(id.as_str()));
                turn.steers.len() != before
            });
            if withdrawn {
                inner.withdrawn_steers.update(|ids| {
                    ids.insert(id.clone());
                });
            }
            Ok(withdrawn)
        })
    }

    fn steer_receipt(
        &self,
        id: String,
        _prompt: Prompt,
    ) -> BackendFuture<Result<SteerReceiptStatus>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            Ok(match inner.withdrawn_steers.read(|ids| ids.contains(&id)) {
                true => SteerReceiptStatus::Withdrawn,
                false => SteerReceiptStatus::Unknown,
            })
        })
    }

    fn end_after_tools(&self, key: BackendTurnKey) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            inner.active.update(|active| {
                if let Some(turn) = active.as_mut().filter(|turn| turn.key == key.0) {
                    turn.ending = true;
                }
            });
            Ok(())
        })
    }

    fn cancel(&self, key: BackendTurnKey) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            if let Some(active) = (*inner.active.get()).as_ref()
                && active.key == key.0
            {
                active.cancel.fire();
            }
            Ok(())
        })
    }

    fn cancel_active(&self) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            if let Some(active) = (*inner.active.get()).as_ref() {
                active.cancel.fire();
            }
            Ok(())
        })
    }

    fn set_harness_model(&self, model: ModelSelection) -> BackendFuture<Result<()>> {
        let same = model == self.inner.config.model;
        Box::pin(async move {
            if same {
                Ok(())
            } else {
                Err(NanocodeError::InvalidRequest(
                    "the model is fixed for this Pi session; start a new session to change models"
                        .into(),
                ))
            }
        })
    }

    fn set_thinking(&self, thinking: Thinking) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            inner.thinking.set(thinking);
            inner
                .commit_standalone_pi_decision(PiDecision::Settings { thinking })
                .await?;
            let _ = inner.persist_checkpoint().await;
            Ok(())
        })
    }

    fn set_fast_mode(&self, _enabled: bool) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_auto_compact_token_limit(&self, limit: Option<u64>) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            if let Some(trigger) = limit {
                ContextBudget::check_trigger(trigger, inner.window())?;
            }
            inner.trigger.set(limit);
            Ok(())
        })
    }

    fn context_budget(&self) -> BackendFuture<Result<ContextBudget>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            Ok(ContextBudget {
                window: inner.window(),
                trigger: inner.compaction_trigger(),
                estimated_input: calibrated_tokens(
                    estimate_model_messages_tokens(inner.model_name(), &inner.messages.get()),
                    inner.last_input_tokens.load(Ordering::Acquire),
                    inner.last_est_tokens.load(Ordering::Acquire),
                ),
            })
        })
    }

    fn compactions(&self) -> Result<Box<dyn Compactions>> {
        Ok(prepared(&self.inner))
    }

    fn side_question(&self, _question: String) -> BackendFuture<Result<SideAnswer>> {
        Box::pin(async {
            Err(NanocodeError::UnsupportedCapability {
                capability: "side_question",
            })
        })
    }

    fn transcript(&self) -> BackendFuture<Result<Vec<PromptMessage>>> {
        let msgs = (*self.inner.messages.get()).clone();
        Box::pin(async move { Ok(prompt_messages(&msgs)) })
    }

    fn append_developer_message(&self, text: String) -> BackendFuture<Result<AgentSessionContext>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            let content = vec![PiContent::Text { text }];
            inner.messages.update(|messages| {
                messages.push(PiMessage::User {
                    content: content.clone(),
                });
            });
            if !crate::sim::mutated(crate::sim::Mutation::ResumeDropsDeveloperMessage) {
                inner
                    .commit_standalone_pi_decision(PiDecision::UserMessage { content })
                    .await?;
            }
            inner.persist_checkpoint().await?;
            Ok(AgentSessionContext::from_backend(
                inner.config.workspace.to_string_lossy().into_owned(),
                Vec::new(),
            ))
        })
    }

    fn context(&self) -> BackendFuture<Result<AgentSessionContext>> {
        let workspace = self.inner.config.workspace.to_string_lossy().into_owned();
        Box::pin(async move { Ok(AgentSessionContext::from_backend(workspace, Vec::new())) })
    }

    fn checkpoint(&self) -> BackendFuture<Result<SessionCheckpoint>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { Ok(inner.checkpoint_with(inner.checkpoint_payload().await?)) })
    }

    fn spawn(&self, options: SpawnOptions) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        let handle = self.inner.config.handle.clone();
        Box::pin(async move { handle.spawn_with(options).await })
    }

    fn fork(&self, request: ForkRequest) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        let handle = self.inner.config.handle.clone();
        Box::pin(async move { handle.fork(request).await })
    }

    fn flush(&self) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.persist_checkpoint().await })
    }

    fn shutdown(&self) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            inner.life.store(CLOSING, Ordering::Release);
            let ticket = if crate::sim::mutated(crate::sim::Mutation::ShutdownLeavesTicket) {
                None
            } else {
                inner.compactor.close()
            };
            if let Some(active) = (*inner.active.get()).as_ref() {
                active.cancel.fire();
            }
            if let Some(ticket) = ticket {
                ticket.receipt().await;
            }
            let _ = inner.persist_checkpoint().await;
            inner.life.store(STOPPED, Ordering::Release);
            Ok(())
        })
    }

    fn is_stopped(&self) -> bool {
        self.inner.life() == STOPPED
    }
}

#[must_use]
pub fn decode_checkpoint_messages(checkpoint: &SessionCheckpoint) -> Vec<PiMessage> {
    checkpoint
        .payload()
        .decode::<Value>()
        .ok()
        .map(|val| decode_messages(&val))
        .unwrap_or_default()
}

fn utc_date_ymd(unix_ms: u64) -> String {
    let days = (unix_ms / 86_400_000) as i64;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}")
}

fn latest_drift_notice(messages: &[PiMessage]) -> Option<&str> {
    messages.iter().rev().find_map(|message| match message {
        PiMessage::User { content } => match content.as_slice() {
            [PiContent::Text { text }] => text
                .strip_prefix(NOTICE_OPEN)?
                .strip_suffix(NOTICE_CLOSE)
                .filter(|notice| notice.starts_with(nanocode_agent_core::INSTRUCTIONS_CHANGED)),
            _ => None,
        },
        _ => None,
    })
}

#[cfg(all(test, not(target_family = "wasm")))]
mod turn_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn session_context() -> Arc<nanocode_process_contracts::SessionContext> {
        Arc::new(nanocode_home::SessionContext::new(
            std::env::temp_dir(),
            nanocode_home::SessionSettings::default(),
            Vec::new(),
            nanocode_home::SessionShell::Disabled,
            None,
        ))
    }

    #[test]
    fn calibrated_tokens_uses_reported_input_plus_delta_and_falls_back_to_est() {
        assert_eq!(calibrated_tokens(5_000, 0, 0), 5_000);
        assert_eq!(calibrated_tokens(12_000, 45_000, 10_000), 47_000);
        assert_eq!(calibrated_tokens(8_000, 45_000, 10_000), 45_000);

        let usage = PiUsage {
            input_tokens: 10_000,
            cached_input_tokens: 80_000,
            cache_write_input_tokens: 5_000,
            output_tokens: 4_000,
            reasoning_output_tokens: 1_000,
        };
        assert_eq!(usage.total_input_tokens(), 95_000);
    }

    #[test]
    fn turn_recovery_handles_empty_and_incomplete_turns_once_each() {
        let mut empty_recovered = false;
        let mut incomplete_nudged = false;
        let settings = nanocode_process_contracts::SessionSettings::default();

        assert_eq!(
            turn_recovery_prompt(
                "   \n\t ",
                &settings,
                &mut empty_recovered,
                &mut incomplete_nudged
            ),
            Some(EMPTY_TURN_RECOVERY_PROMPT)
        );
        assert!(empty_recovered);
        assert!(!incomplete_nudged);
        assert_eq!(
            turn_recovery_prompt("", &settings, &mut empty_recovered, &mut incomplete_nudged),
            None
        );

        assert_eq!(
            turn_recovery_prompt(
                "I updated the parser, but I haven't verified the tests yet.",
                &settings,
                &mut empty_recovered,
                &mut incomplete_nudged
            ),
            Some(INCOMPLETE_TURN_NUDGE_PROMPT)
        );
        assert!(incomplete_nudged);
        assert_eq!(
            turn_recovery_prompt(
                "I haven't verified the tests yet.",
                &settings,
                &mut empty_recovered,
                &mut incomplete_nudged
            ),
            None
        );

        let mut fresh_empty = false;
        let mut fresh_incomplete = false;
        assert_eq!(
            turn_recovery_prompt(
                "Updated openai.rs and verified all checks pass.",
                &settings,
                &mut fresh_empty,
                &mut fresh_incomplete
            ),
            None
        );
    }

    struct StaticRemoteHost {
        pinned_session: String,
        state: std::sync::Mutex<std::result::Result<Vec<ToolDefinition>, String>>,
    }

    impl nanocode_tool_host::embedded::CodeModeHost for StaticRemoteHost {
        fn requires_hand(&self, session_id: &str) -> bool {
            session_id == self.pinned_session
        }

        fn tool_definitions(
            &self,
            session_id: &str,
        ) -> std::result::Result<Vec<ToolDefinition>, nanocode_tool_host::embedded::CodeModeHostError>
        {
            if session_id != self.pinned_session {
                return Ok(Vec::new());
            }
            self.state
                .lock()
                .unwrap()
                .clone()
                .map_err(nanocode_tool_host::embedded::CodeModeHostError::new)
        }

        fn execute<'a>(
            &'a self,
            _source: &'a str,
            _context: ToolContext<'a>,
        ) -> nanocode_tool_host::embedded::HostFuture<
            'a,
            std::result::Result<
                nanocode_tool_host::embedded::CodeModeExecution,
                nanocode_tool_host::embedded::CodeModeHostError,
            >,
        > {
            Box::pin(async {
                Err(nanocode_tool_host::embedded::CodeModeHostError::new(
                    "unused",
                ))
            })
        }
    }

    #[test]
    fn collect_tool_specs_rejects_disconnected_or_empty_pinned_hand_and_recovers_on_reconnect() {
        use nanocode_tool_host::{ToolExposure, Tools};

        let host = Arc::new(StaticRemoteHost {
            pinned_session: "sess-pi".to_owned(),
            state: std::sync::Mutex::new(Err(
                "hand `sandbox` selected for this session is not connected; nothing was dispatched"
                    .to_owned(),
            )),
        });
        let selected =
            Tools::builder()
                .code_mode_host(
                    Arc::clone(&host) as Arc<dyn nanocode_tool_host::embedded::CodeModeHost>
                )
                .exposure(ToolExposure::DirectOnly)
                .build()
                .expect("build tools");
        let runtime = ToolRuntime::new_with_tools(
            std::path::PathBuf::from("/"),
            Vec::new(),
            &selected,
            session_context(),
        );

        // 1. Disconnected pinned hand must fail immediately instead of returning empty specs.
        let err = collect_tool_specs(&runtime, "sess-pi")
            .err()
            .expect("disconnected hand must fail");
        assert!(
            err.to_string()
                .contains("hand `sandbox` selected for this session is not connected"),
            "unexpected error: {err}"
        );

        // 2. Connected pinned hand exposing zero tools must also fail in DirectOnly mode.
        *host.state.lock().unwrap() = Ok(Vec::new());
        let err = collect_tool_specs(&runtime, "sess-pi")
            .err()
            .expect("empty tool catalog must fail");
        assert!(
            err.to_string().contains("exposes no callable tools"),
            "unexpected error: {err}"
        );

        // 3. Reconnecting with standard pi hand tools immediately exposes read/bash/edit/write.
        *host.state.lock().unwrap() = Ok(["read", "bash", "edit", "write"]
            .into_iter()
            .map(|name| {
                ToolDefinition::function(
                    name,
                    format!("{name} tool"),
                    serde_json::json!({"type": "object", "properties": {}}),
                )
            })
            .collect());
        let (specs, routes) =
            collect_tool_specs(&runtime, "sess-pi").expect("reconnected hand must expose tools");
        let names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
        assert_eq!(names, vec!["read", "bash", "edit", "write"]);
        assert_eq!(routes.len(), 4);

        // 4. Local/unpinned session (no pinned hand) still permits empty tool specs.
        let (local_specs, _) =
            collect_tool_specs(&runtime, "sess-local").expect("unpinned session may have no tools");
        assert!(local_specs.is_empty());
    }

    #[test]
    fn compaction_split_works_on_single_turn_tool_histories_without_orphaning_results() {
        let mut messages = vec![PiMessage::user_text("Solve this long repo task".to_owned())];
        for i in 0..30 {
            messages.push(PiMessage::Assistant {
                content: vec![PiContent::ToolCall {
                    id: format!("call_{i}"),
                    name: "bash".to_owned(),
                    arguments: serde_json::json!({ "command": format!("step {i}") }),
                }],
                model: Some("claude-opus-5-5".to_owned()),
                provider: Some(ProviderKind::Anthropic),
            });
            messages.push(PiMessage::ToolResult {
                tool_call_id: format!("call_{i}"),
                tool_name: "bash".to_owned(),
                content: vec![PiContent::Text {
                    text: "x".repeat(16_000),
                }],
                is_error: false,
            });
        }
        // Before fix, single-turn history had only messages[0] as User, so split_idx==0 and compaction was dead code.
        let split = find_compaction_split_index(&messages, DEFAULT_KEEP_RECENT_TOKENS)
            .expect("single-turn history must find a valid split point");
        assert!(split > 0 && split < messages.len());
        assert!(
            matches!(
                messages[split],
                PiMessage::Assistant { .. } | PiMessage::User { .. }
            ),
            "split must never orphan a ToolResult"
        );
        // Oversized trailing tool result must still compact earlier rounds.
        let big_split = find_compaction_split_index(&messages, 100)
            .expect("oversized tail must still split before latest assistant");
        assert_eq!(big_split, messages.len() - 2);
        assert!(matches!(messages[big_split], PiMessage::Assistant { .. }));
    }

    #[test]
    fn context_window_exceeded_detector_and_reasoning_preservation_work() {
        assert!(crate::retry::failure::context_overflow(
            "OpenAI HTTP 400: context_length_exceeded"
        ));
        assert!(crate::retry::failure::context_overflow(
            "Anthropic HTTP 400: prompt is too long: 210000 tokens > 200000 maximum"
        ));
        assert!(!crate::retry::failure::context_overflow(
            "invalid tool schema"
        ));
        let openai_reasoning = vec![PiContent::ReasoningItem {
            item: serde_json::json!({ "type": "reasoning", "encrypted_content": "enc_abc" }),
        }];
        assert!(has_preservable_reasoning(
            &openai_reasoning,
            ProviderKind::OpenAi
        ));
        assert!(!has_preservable_reasoning(
            &openai_reasoning,
            ProviderKind::Anthropic
        ));
        let anth_unsigned = vec![PiContent::Thinking {
            thinking: "thought".to_owned(),
            signature: None,
        }];
        assert!(!has_preservable_reasoning(
            &anth_unsigned,
            ProviderKind::Anthropic
        ));
        let anth_signed = vec![PiContent::Thinking {
            thinking: "thought".to_owned(),
            signature: Some("sig_1".to_owned()),
        }];
        assert!(has_preservable_reasoning(
            &anth_signed,
            ProviderKind::Anthropic
        ));
    }

    #[test]
    fn effort_matrix_run_started_payload_reports_effort_for_all_models_and_levels() {
        let models = [
            ("gpt-6.2-astra", ProviderKind::OpenAi, "standard"),
            ("gpt-6.2-sol", ProviderKind::OpenAi, "standard"),
            ("claude-opus-5-5", ProviderKind::Anthropic, "adaptive"),
            ("claude-sonnet-5-5", ProviderKind::Anthropic, "adaptive"),
            ("claude-fable-5-2", ProviderKind::Anthropic, "adaptive"),
        ];
        let levels = [
            (Thinking::Medium, "medium"),
            (Thinking::High, "high"),
            (Thinking::Xhigh, "xhigh"),
        ];
        for (model, provider, expected_mode) in models {
            for (thinking, expected_effort) in levels {
                let payload = run_started_payload(model, provider, thinking);
                assert_eq!(payload["model"], model);
                assert_eq!(payload["effort"], expected_effort);
                assert_eq!(payload["reasoning_mode"], expected_mode);
                assert_eq!(payload["transport"], provider.transport_label());
                assert_eq!(payload["orchestration"], FAMILY);
            }
        }
    }

    #[test]
    fn pi_advertises_native_python_tool_with_no_js_exec() {
        let dir =
            std::env::temp_dir().join(format!("nanocode-pi-py-{}", nanocode_platform::uuid_v4()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let tools = crate::tools::host_tools(
            dir.clone(),
            Arc::new(crate::LocalFiles),
            Arc::new(NoopShell),
            session_context(),
        )
        .expect("pi host tools");
        let runtime =
            ToolRuntime::new_with_tools(dir.clone(), Vec::new(), &tools, session_context());
        let (specs, routes) = collect_tool_specs(&runtime, "pi-py-test").expect("pi specs");
        let names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
        assert!(names.contains(&"python"), "missing python tool: {names:?}");
        assert!(
            names.contains(&"read"),
            "missing direct read tool: {names:?}"
        );
        assert!(
            names.contains(&"bash"),
            "missing direct bash tool: {names:?}"
        );
        assert!(
            !names.contains(&"exec"),
            "unexpected JS exec tool: {names:?}"
        );
        assert!(
            !names.contains(&"wait"),
            "unexpected JS wait tool: {names:?}"
        );
        let py_spec = specs
            .iter()
            .find(|spec| spec.name == "python")
            .expect("python spec");
        assert!(py_spec.description.contains("tools.read"));
        assert!(py_spec.description.contains("tools.bash"));
        assert!(!py_spec.parameters.to_string().contains("exclusiveMinimum"));
        let py_route = *routes.get("python").expect("python route");
        assert!(matches!(py_route, ToolRoute::Python));
        assert!(!tool_supports_parallel(
            &runtime,
            py_route,
            &crate::types::PiToolCall {
                id: "call_1".to_owned(),
                name: "python".to_owned(),
                arguments: json!({"code": "1 + 1"}),
            }
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct NoopShell;

    impl nanocode_process_contracts::ShellExecutor for NoopShell {
        fn execute<'a>(
            &'a self,
            _command: nanocode_process_contracts::ExecCommand,
            _workspace: &'a std::path::Path,
        ) -> nanocode_process_contracts::ProcessFuture<
            'a,
            nanocode_process_contracts::ExecCommandResult,
        > {
            Box::pin(async {
                nanocode_process_contracts::ExecCommandResult {
                    output: String::new(),
                    exit_code: Some(0),
                    session_id: None,
                    chunk_id: None,
                    wall_time_seconds: 0.0,
                    time_left_seconds: None,
                    original_token_count: None,
                    error: None,
                }
            })
        }

        fn write_stdin<'a>(
            &'a self,
            _request: nanocode_process_contracts::WriteStdin,
        ) -> nanocode_process_contracts::ProcessFuture<
            'a,
            nanocode_process_contracts::ExecCommandResult,
        > {
            Box::pin(async {
                nanocode_process_contracts::ExecCommandResult {
                    output: String::new(),
                    exit_code: Some(0),
                    session_id: None,
                    chunk_id: None,
                    wall_time_seconds: 0.0,
                    time_left_seconds: None,
                    original_token_count: None,
                    error: None,
                }
            })
        }

        fn running(&self) -> Vec<nanocode_process_contracts::RunningProcess> {
            Vec::new()
        }

        fn terminate_all(&self) -> nanocode_process_contracts::ProcessFuture<'_, ()> {
            Box::pin(async {})
        }
    }
}
