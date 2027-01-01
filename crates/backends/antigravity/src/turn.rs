use crate::driver::{Inner, Progress, State, Turn, emit, response, response_with_parts};
use crate::fold::Wrap;
use crate::nanotools::RecoveredCall;
use crate::profile::{Profile, SKIP_SIGNATURE, Thinking as ProfileThinking};
use crate::prompts;
use crate::request::Request;
use nanocode_agent_core::{
    BackendError, BackendFailure, CostStatus, GeminiTokens, NanocodeError, ReportedTurnUsage,
    Result, SideAnswer, TurnResult, TurnUsage,
    events::{AgentEventKind, AgentEventPublisher, RunFailure, RunFailureKind},
    input::{Prompt, PromptMessageRole},
};
use nanocode_backend_antigravity_client::{
    Client, ClientError, Content, FunctionCall, Json, Part, Reply, StreamEvent,
};
use nanocode_backend_antigravity_tools::{
    REMINDER, local_timestamp, system_message, truncate, with_header,
};
use nanocode_durability::{BeginStep, EncodedPayload, OwnerWrite, StepRecovery, agent_error};
use nanocode_http::layer::origin::Origin;
use nanocode_tool_host::ToolContext;
use nanocode_trace::{Instrument as _, Span, field::Empty, info_span};
use nanocode_types::events::{ModelCallBilling, ModelCallCost};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::Ordering;

pub(crate) fn transcript_prefix(
    mut old: impl std::io::BufRead,
    body: &[u8],
) -> std::io::Result<usize> {
    if crate::sim::mutated(crate::sim::Mutation::TranscriptRewritten) {
        return Ok(0);
    }
    let mut matched = 0;
    while matched < body.len() {
        let block = old.fill_buf()?;
        let same = block
            .iter()
            .zip(&body[matched..])
            .take_while(|(a, b)| a == b)
            .count();
        matched += same;
        if same < block.len() || same == 0 {
            break;
        }
        old.consume(same);
    }
    Ok(matched)
}

fn sync_transcript(path: &std::path::Path, body: &[u8]) -> std::io::Result<()> {
    use std::io::{BufReader, Seek as _, SeekFrom, Write as _};
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)?;
    let previous = file.metadata()?.len();
    let offset = transcript_prefix(BufReader::new(&mut file), body)?;
    if offset < body.len() {
        file.seek(SeekFrom::Start(offset as u64))?;
        file.write_all(&body[offset..])?;
    }
    if previous > body.len() as u64 {
        file.set_len(body.len() as u64)?;
    }
    Ok(())
}

const MODEL_STEP: &str = "model_call";
pub(crate) const MOVED: &str = "The session moved to another server while this call ran, so its outcome is unknown. Check what it changed before you run it again.";
const RUNNING: &str =
    "This tool call is still running in the main conversation; its result is not available yet.";
pub(crate) const INTERRUPTED: &str =
    "Tool execution interrupted; outcome unknown. Check what it changed before you run it again.";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Output {
    Published,
    Withheld,
}

struct ModelStream<'a> {
    call: u64,
    model: &'a str,
    output: Output,
    events: &'a AgentEventPublisher,
    started: nanocode_platform::Instant,
    attempt_base: u32,
    attempt_started_ns: Option<u64>,
    send_ns: Option<u64>,
    response_headers_ns: Option<u64>,
    first_event: Option<u64>,
    first_output: Option<u64>,
}

fn elapsed_ns(started: nanocode_platform::Instant) -> u64 {
    u64::try_from(nanocode_platform::elapsed(started).as_nanos()).unwrap_or(u64::MAX)
}

impl ModelStream<'_> {
    fn observe(&mut self, event: StreamEvent<'_>) {
        match event {
            StreamEvent::AttemptStarted { .. } => {
                self.attempt_started_ns = Some(elapsed_ns(self.started));
                self.send_ns = None;
                self.response_headers_ns = None;
                self.first_event = None;
                self.first_output = None;
            }
            StreamEvent::ResponseHeaders { send_ns, .. } => {
                self.send_ns = Some(send_ns);
                self.response_headers_ns = Some(elapsed_ns(self.started));
            }
            StreamEvent::Part(part) => self.part(part),
            StreamEvent::Retrying {
                attempt,
                next_attempt,
                max_attempts,
                delay,
                error,
                error_class,
            } => {
                self.first_event = None;
                self.first_output = None;
                if !crate::sim::mutated(crate::sim::Mutation::RetryEventMissing) {
                    emit(
                        self.events,
                        AgentEventKind::ModelAttemptRetrying,
                        json!({
                            "model_call_index": self.call,
                            "model": self.model,
                            "error_class": error_class,
                            "attempt": attempt.saturating_add(self.attempt_base),
                            "next_attempt": next_attempt.saturating_add(self.attempt_base),
                            "max_attempts": max_attempts.saturating_add(u64::from(self.attempt_base)),
                            "delay_ns": u64::try_from(delay.as_nanos()).unwrap_or(u64::MAX),
                            "error": error.to_string(),
                        }),
                    );
                }
            }
            _ => {}
        }
    }

    fn part(&mut self, part: &Part) {
        self.first_event
            .get_or_insert_with(|| elapsed_ns(self.started));
        let Some(text) = part.text.as_deref().filter(|text| !text.is_empty()) else {
            return;
        };
        self.first_output
            .get_or_insert_with(|| elapsed_ns(self.started));
        if self.output == Output::Withheld {
            return;
        }
        let call = self.call;
        if part.is_thought() {
            emit(
                self.events,
                AgentEventKind::ReasoningSummaryDelta,
                json!({"model_call_index": call, "text": text}),
            );
        } else {
            emit(
                self.events,
                AgentEventKind::AssistantDelta,
                json!({"model_call_index": call, "item_id": format!("call-{call}"), "text": text}),
            );
        }
    }

    fn timing(&self, duration_ns: u64, first_event_ns: u64) -> Value {
        json!({
            "replayed": false,
            "attempt_started_ns": self.attempt_started_ns,
            "send_ns": self.send_ns,
            "response_headers_ns": self.response_headers_ns,
            "first_event_ns": first_event_ns,
            "first_output_ns": self.first_output,
            "response_completed_ns": duration_ns,
            "total_ns": duration_ns,
        })
    }
}

#[derive(Debug)]
pub(crate) struct ModelFailure {
    message: String,
    retryable: bool,
    kind: RunFailureKind,
    refused_media: bool,
}

impl std::fmt::Display for ModelFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ModelFailure {}

impl BackendFailure for ModelFailure {
    fn run_failure(&self) -> RunFailure {
        RunFailure::provider(self.kind, self.retryable(), None)
    }

    fn retryable(&self) -> bool {
        self.retryable
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn model_error(error: &ClientError) -> NanocodeError {
    let kind = match error {
        ClientError::Interrupted(_) => return NanocodeError::TurnStopped,
        _ if error.is_context_overflow() => RunFailureKind::ContextWindowExceeded,
        ClientError::Status { status, .. } => RunFailureKind::from_http_status(*status),
        ClientError::Transport(_) => RunFailureKind::Transport,
        ClientError::Auth(_) | ClientError::SubscriptionAuth(_) | ClientError::PlanAuth(_) => {
            RunFailureKind::Auth
        }
        ClientError::Blocked(_) | ClientError::InvalidRequest(_) => RunFailureKind::RequestRejected,
        ClientError::Decode(_) => RunFailureKind::Provider,
    };
    let overflow = kind == RunFailureKind::ContextWindowExceeded;
    let retryable = error.retryable();
    assert!(!(overflow && retryable));
    assert!(!matches!(error, ClientError::Interrupted(_)));
    NanocodeError::Response(BackendError(Box::new(ModelFailure {
        message: error.to_string(),
        retryable,
        kind,
        refused_media: matches!(
            error,
            ClientError::Status { status: 400, body, .. }
                if body.contains("the file or media data is empty, corrupted, or malformed")
        ),
    })))
}

fn refused_media(error: &NanocodeError) -> bool {
    matches!(
        error,
        NanocodeError::Response(backend) if backend
            .0
            .as_any()
            .downcast_ref::<ModelFailure>()
            .is_some_and(|failure| failure.refused_media)
    )
}

fn is_context_overflow(error: &NanocodeError) -> bool {
    let NanocodeError::Response(backend) = error else {
        return false;
    };
    let overflow = backend
        .0
        .as_any()
        .downcast_ref::<ModelFailure>()
        .is_some_and(|failure| failure.kind == RunFailureKind::ContextWindowExceeded);
    assert!(!overflow || !backend.0.retryable());
    assert!(matches!(error, NanocodeError::Response(_)));
    overflow
}

pub(crate) fn normalize(parts: Vec<Part>, skip: bool) -> Vec<Part> {
    let echo_raw_thoughts = crate::sim::mutated(crate::sim::Mutation::RawThoughtsEchoed);
    let has_signed_non_call = parts.iter().any(|part| {
        !part.is_thought() && part.function_call.is_none() && part.thought_signature.is_some()
    });
    let mut carry = None;
    let mut first_non_thought = true;
    let mut first_call = true;
    let mut out = Vec::with_capacity(parts.len());
    for mut part in parts {
        if part.is_thought() {
            let had_signature = part.thought_signature.is_some();
            if had_signature {
                carry = part.thought_signature.take();
            }
            if echo_raw_thoughts || had_signature || has_signed_non_call {
                out.push(part);
            }
            continue;
        }
        if first_non_thought {
            let carried = carry.take();
            if part.thought_signature.is_none() {
                part.thought_signature = carried;
            }
            first_non_thought = false;
        }
        if part.function_call.is_some() {
            if first_call && skip && part.thought_signature.is_none() {
                part.thought_signature = Some(SKIP_SIGNATURE.to_owned());
            }
            first_call = false;
        }
        out.push(part);
    }
    if let Some(sig) = carry {
        if let Some(last) = out.last_mut()
            && last.thought_signature.is_none()
        {
            last.thought_signature = Some(sig);
        } else {
            out.push(Part {
                thought: Some(true),
                thought_signature: Some(sig),
                ..Part::default()
            });
        }
    }
    out
}

pub(crate) fn visible(parts: &[Part]) -> String {
    parts
        .iter()
        .filter(|part| !part.is_thought())
        .filter_map(|part| part.text.as_deref())
        .collect::<Vec<_>>()
        .join("\n")
}

struct Ran {
    key: &'static str,
    body: String,
    parts: Vec<Part>,
    wrapped: Option<(String, Wrap)>,
    truncated: bool,
}

enum RecoveredTool {
    Found(Ran),
    Unsent,
}

struct CallBatch<'a> {
    turn: &'a Turn,
    call_index: u64,
    instruction_revision: Option<u64>,
}

fn finish_reason_error(reason: Option<&str>, called: bool) -> Option<NanocodeError> {
    let reason = reason?;
    match reason.to_ascii_uppercase().as_str() {
        "SAFETY" | "RECITATION" | "PROHIBITED_CONTENT" | "BLOCKLIST" | "SPII" => Some(model_error(
            &ClientError::Blocked(format!("response stopped with finish_reason={reason}")),
        )),
        "MALFORMED_FUNCTION_CALL" | "UNEXPECTED_TOOL_CALL" => Some(model_error(
            &ClientError::Decode(format!("response stopped with finish_reason={reason}")),
        )),
        "MAX_TOKENS" if !called => Some(model_error(&ClientError::Decode(
            "response truncated by MAX_TOKENS without tool calls".to_owned(),
        ))),
        _ => None,
    }
}

struct StreamReply {
    reply: Reply,
    attempts: u32,
    priority: bool,
    recovery_usage: crate::driver::Usage,
}

const OUTPUT_LIMIT_RETRIES: u32 = 3;
const CONTINUE_TRUNCATED: &str =
    "The output limit cut this response short. Continue directly from where it stopped.";

enum FinishRecovery {
    Continue(String),
    RetryOutputLimit,
    RetryMalformedCall,
}

impl FinishRecovery {
    fn from_reply(reply: &Reply) -> Option<Self> {
        let reason = reply.finish_reason.as_deref()?;
        if reason.eq_ignore_ascii_case("MALFORMED_FUNCTION_CALL") {
            Some(Self::RetryMalformedCall)
        } else if reason.eq_ignore_ascii_case("MAX_TOKENS") && !has_calls(&reply.parts) {
            let text = visible(&reply.parts);
            if text.trim().is_empty() {
                Some(Self::RetryOutputLimit)
            } else {
                Some(Self::Continue(text))
            }
        } else {
            None
        }
    }
}

struct FinishRetries {
    continuation_or_malformed: u32,
    output_limit: u32,
}

impl FinishRetries {
    fn take(&mut self, reply: &Reply) -> Option<FinishRecovery> {
        let recovery = FinishRecovery::from_reply(reply)?;
        let remaining = match recovery {
            FinishRecovery::RetryOutputLimit => &mut self.output_limit,
            _ => &mut self.continuation_or_malformed,
        };
        *remaining = remaining.checked_sub(1)?;
        Some(recovery)
    }
}

fn has_calls(parts: &[Part]) -> bool {
    parts.iter().any(|part| part.function_call.is_some())
}

fn extend_reply(contents: &mut Arc<Vec<Content>>, partial: &mut String, text: String) {
    assert!(!text.trim().is_empty());
    partial.push_str(&text);
    let contents = Arc::make_mut(contents);
    contents.push(Content::model(vec![Part::text(text)]));
    contents.push(Content::user(vec![Part::text(system_message(
        CONTINUE_TRUNCATED,
    ))]));
}

fn output_limit_nudge(remaining: u32) -> Content {
    let text = if crate::sim::mutated(crate::sim::Mutation::OutputLimitRetryUsesContinuation) {
        system_message(CONTINUE_TRUNCATED)
    } else {
        system_message(&format!(
            "Error: A response attempt was discarded because its combined reasoning and output \
             exceeded the output token limit\nPlease keep your reasoning and response shorter\n\
             Retries remaining: {remaining}"
        ))
    };
    Content::user(vec![Part::text(text)])
}

fn prepend_partial(parts: &mut Vec<Part>, mut partial: String) {
    if partial.is_empty() {
        return;
    }
    if let Some(part) = parts
        .iter_mut()
        .find(|part| !part.is_thought() && part.text.is_some())
        && part.thought_signature.is_none()
        && let Some(text) = &mut part.text
    {
        partial.push_str(text);
        *text = partial;
        return;
    }
    parts.insert(0, Part::text(partial));
}

async fn stream_reply(
    client: &Client,
    mut request: Request<'_>,
    stream: &mut ModelStream<'_>,
    recover: bool,
) -> std::result::Result<StreamReply, ClientError> {
    let mut recovery_usage = crate::driver::Usage::default();
    let mut partial = String::new();
    let mut attempts = 0u32;
    let recover = recover && !crate::sim::mutated(crate::sim::Mutation::FinishRecoverySkipped);
    let mut retries = FinishRetries {
        continuation_or_malformed: if recover { client.max_retries() } else { 0 },
        output_limit: if recover { OUTPUT_LIMIT_RETRIES } else { 0 },
    };
    let mut retry_nudge = None;
    loop {
        stream.attempt_base = attempts;
        let (mut reply, used, served_priority) = client
            .stream_contents_with_tier(
                &request.profile.model,
                request.body(retry_nudge.as_ref()),
                &request.facts(),
                &mut |event| stream.observe(event),
            )
            .await?;
        attempts = attempts.saturating_add(used);
        let priority = nanocode_agent_core::ServiceTier::from_fast_mode(request.fast_mode)
            .served(served_priority.map(nanocode_agent_core::ServiceTier::from_fast_mode))
            != nanocode_agent_core::ServiceTier::Standard;
        let Some(recovery) = retries.take(&reply) else {
            prepend_partial(&mut reply.parts, partial);
            return Ok(StreamReply {
                reply,
                attempts,
                priority,
                recovery_usage,
            });
        };
        recovery_usage.add(reply.usage, priority);
        match recovery {
            FinishRecovery::Continue(text) => {
                retry_nudge = None;
                extend_reply(&mut request.contents, &mut partial, text);
            }
            FinishRecovery::RetryOutputLimit => {
                retry_nudge = Some(output_limit_nudge(retries.output_limit + 1));
            }
            FinishRecovery::RetryMalformedCall => {
                let error = ClientError::Decode(
                    "response stopped with finish_reason=MALFORMED_FUNCTION_CALL".to_owned(),
                );
                stream.observe(StreamEvent::Retrying {
                    attempt: used,
                    next_attempt: used.saturating_add(1),
                    max_attempts: u64::from(used)
                        + u64::from(retries.continuation_or_malformed)
                        + 1,
                    delay: std::time::Duration::ZERO,
                    error: &error,
                    error_class: "malformed_function_call",
                });
            }
        }
    }
}

pub(crate) enum RequestKind<'a> {
    Reply { turn_id: &'a str },
    Extra(&'a Content),
}

pub(crate) fn append(part: &mut Part, text: &str) {
    if let Some(response) = part.function_response.as_mut()
        && let Some(map) = response.response.as_object_mut()
        && let Some((_, Value::String(body))) = map.iter_mut().next()
    {
        body.push_str("\n\n");
        body.push_str(text);
    }
}

fn passive(call: &FunctionCall) -> bool {
    match call.name.as_str() {
        "schedule" => true,
        "manage_task" => call.args.get("Action").and_then(Value::as_str) != Some("list"),
        _ => false,
    }
}

pub(crate) fn effort(profile: &Profile) -> String {
    match profile.thinking {
        ProfileThinking::Level(level) => level.to_ascii_lowercase(),
        ProfileThinking::Budget(budget) => budget.to_string(),
    }
}

fn model_call_span(
    session_id: &str,
    call_index: u64,
    model: &str,
    reasoning_mode: &str,
    effort: &str,
    input_item_count: usize,
) -> Span {
    info_span!(
        target: "nanocode",
        "model.call",
        otel.kind = "internal",
        otel.status_code = Empty,
        session.id = session_id,
        model,
        reasoning.mode = reasoning_mode,
        reasoning.effort = effort,
        model.call_index = call_index,
        model.input.item_count = input_item_count,
        model.attempts = Empty,
        model.response.status = Empty,
        model.output.item_count = Empty,
        model.tool_call_count = Empty,
        status = Empty,
        duration_ns = Empty,
        input_tokens = Empty,
        cached_input_tokens = Empty,
        cache_write_input_tokens = Empty,
        output_tokens = Empty,
        reasoning_output_tokens = Empty,
        total_tokens = Empty,
        time_to_first_event_ns = Empty,
        time_to_first_output_ns = Empty,
    )
}

impl crate::driver::Usage {
    fn add(&mut self, usage: nanocode_backend_antigravity_client::Usage, priority: bool) {
        let output = usage.candidates_token_count + usage.thoughts_token_count;
        self.input += usage.prompt_token_count;
        self.cached += usage.cached_content_token_count;
        self.output += output;
        self.reasoning += usage.thoughts_token_count;
        self.total += usage.total_token_count;
        if priority {
            let tokens = self.priority.get_or_insert_default();
            tokens.input_tokens += usage.prompt_token_count;
            tokens.cached_input_tokens += usage.cached_content_token_count;
            tokens.output_tokens += output;
        }
    }

    const fn has_tokens(self) -> bool {
        self.total != 0 || self.input != 0 || self.output != 0
    }

    fn merge(&mut self, other: Self) {
        self.input += other.input;
        self.cached += other.cached;
        self.output += other.output;
        self.reasoning += other.reasoning;
        self.total += other.total;
        if let Some(other) = other.priority {
            let tokens = self.priority.get_or_insert_default();
            tokens.input_tokens += other.input_tokens;
            tokens.cached_input_tokens += other.cached_input_tokens;
            tokens.output_tokens += other.output_tokens;
        }
    }
}

fn call_billing(model: &str, call: crate::driver::Usage) -> ModelCallBilling {
    let totals = reported(model, call);
    let cost = match totals.estimated_cost() {
        Some(estimate) => ModelCallCost::EstimatedFromUsage(estimate.amount().nano_usd()),
        None if totals.cost_status() == CostStatus::UsageNotReported => {
            ModelCallCost::UsageNotReported
        }
        None => ModelCallCost::Unpriced,
    };
    ModelCallBilling {
        service_tier: if call.priority.is_some() {
            nanocode_agent_core::ServiceTier::Priority
        } else {
            nanocode_agent_core::ServiceTier::Standard
        },
        cost,
    }
}

pub(crate) fn reported(model: &str, usage: crate::driver::Usage) -> TurnUsage {
    let has_usage = usage.has_tokens();
    let estimated_cost = (has_usage && !crate::sim::mutated(crate::sim::Mutation::CostDropped))
        .then(|| {
            GeminiTokens {
                input_tokens: usage.input,
                cached_input_tokens: usage.cached,
                output_tokens: usage.output,
            }
            .estimate_with_priority(model, usage.priority.unwrap_or_default())
        })
        .flatten();
    let cost_status = match (has_usage, estimated_cost.is_some()) {
        (false, _) => CostStatus::UsageNotReported,
        (true, true) => CostStatus::EstimatedFromUsage,
        (true, false) => CostStatus::Other,
    };
    TurnUsage::from_reported(ReportedTurnUsage {
        input_tokens: usage.input,
        cached_input_tokens: usage.cached,
        cache_write_input_tokens: 0,
        output_tokens: usage.output,
        reasoning_output_tokens: usage.reasoning,
        total_tokens: usage.total,
        estimated_cost,
        cost_status,
    })
}

enum Phase {
    Calls,
    Answered,
    Request,
}

enum Replayed {
    None,
    Reply {
        reply: Reply,
        priority: bool,
        recovery_usage: Option<Box<crate::driver::Usage>>,
    },
    Preempted,
}

pub(crate) struct CallMetadata {
    priority: bool,
    recovery_usage: Option<Box<crate::driver::Usage>>,
    pub duration_ns: u64,
    pub time_to_first_event_ns: Option<u64>,
    pub time_to_first_output_ns: Option<u64>,
}

pub(crate) enum RequestOutcome {
    Reply(Reply, CallMetadata),
    Preempted,
}

enum ReplyOutcome {
    Answered,
    Called,
    Preempted,
}

async fn steered(preempt: Option<&mut nanocode_sync::watch::Receiver<u64>>) {
    if let Some(receiver) = preempt
        && receiver.changed().await.is_ok()
    {
        return;
    }
    std::future::pending::<()>().await;
}

impl State {
    fn phase(&self) -> Phase {
        match self.contents.last() {
            Some(content) if content.role == "model" && content.calls().next().is_some() => {
                Phase::Calls
            }
            Some(content) if content.role == "model" => Phase::Answered,
            _ => Phase::Request,
        }
    }

    pub(crate) fn open_ids(&self, turn: &str) -> Vec<String> {
        if !matches!(self.phase(), Phase::Calls) {
            return Vec::new();
        }
        let Some(last) = self.contents.last() else {
            return Vec::new();
        };
        let mut ids = crate::record::call_ids(turn, self.calls.saturating_sub(1), &last.parts);
        ids.drain(..self.progress.responses.len().min(ids.len()));
        ids
    }

    pub(crate) fn close_calls(&mut self, answer: &str) {
        if !matches!(self.phase(), Phase::Calls) {
            return;
        }
        let Some(last) = self.contents.last() else {
            return;
        };
        let calls = last.calls().cloned().collect::<Vec<_>>();
        let mut responses = std::mem::take(&mut self.progress.responses);
        for call in calls.iter().skip(responses.len()) {
            responses.push(response(call, "error", answer.to_owned()));
        }
        self.push(Content::user(responses));
    }
}

impl Inner {
    pub(crate) fn origin(&self, context: Option<Arc<str>>) -> Origin {
        if crate::sim::mutated(crate::sim::Mutation::OriginMissing) {
            return Origin::default();
        }
        Origin {
            context: self.config.host_context.clone().or(context),
            session: Some(Arc::from(self.config.session.as_str())),
        }
    }

    pub(crate) fn compaction_origin(&self, context: Option<Arc<str>>) -> Origin {
        if crate::sim::mutated(crate::sim::Mutation::CompactionOriginMissing) {
            return Origin::default();
        }
        self.origin(context)
    }

    fn rendered_contents(&self, state: &State) -> Arc<Vec<Content>> {
        let profile = self.profile.get();
        let contents = match profile.gemini {
            true => {
                crate::clearing::clear_contents(&state.contents, self.config.tool_result_clearing)
            }
            false => Arc::clone(&state.contents),
        };
        assert!(contents.len() == state.contents.len());
        assert!(profile.gemini || Arc::ptr_eq(&contents, &state.contents));
        contents
    }

    pub(crate) async fn request(
        &self,
        state: &State,
        kind: RequestKind<'_>,
        max_output_tokens: u32,
        call: u64,
        output: Output,
        events: &AgentEventPublisher,
        preempt: Option<&mut nanocode_sync::watch::Receiver<u64>>,
    ) -> Result<RequestOutcome> {
        let contents = self.rendered_contents(state);
        self.request_contents(
            contents,
            state,
            kind,
            max_output_tokens,
            call,
            output,
            events,
            preempt,
        )
        .await
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared wire call helper for reply, side question, and compaction retries"
    )]
    async fn request_contents(
        &self,
        contents: Arc<Vec<Content>>,
        state: &State,
        kind: RequestKind<'_>,
        max_output_tokens: u32,
        call: u64,
        output: Output,
        events: &AgentEventPublisher,
        preempt: Option<&mut nanocode_sync::watch::Receiver<u64>>,
    ) -> Result<RequestOutcome> {
        let config = &self.config;
        let profile = self.profile.get();
        let contents = crate::images::inline_contents(&config.images, contents).await?;
        let extra = match kind {
            RequestKind::Reply { .. } => None,
            RequestKind::Extra(content) => {
                Some(crate::images::inline_content(&config.images, content).await?)
            }
        };
        let carried_results = match kind {
            RequestKind::Reply { turn_id } => {
                intact_tool_results(&contents, turn_id, call.saturating_sub(1))
            }
            RequestKind::Extra(_) => Vec::new(),
        };
        let request = Request {
            contents,
            extra: extra.as_ref(),
            prefix: &config.prefix,
            profile: &profile,
            ids: &config.ids,
            step: state.step,
            call,
            max_output_tokens,
            execution: state.last_execution.as_deref(),
            labels: crate::request::LabelsMode::for_route(&config.client.endpoint().route),
            fast_mode: self.fast_mode(),
        };
        let effort_label = effort(&profile);
        let input_item_count = request.contents.len() + usize::from(extra.is_some());
        let context_window = (!crate::sim::mutated(
            crate::sim::Mutation::ModelCallContextWindowMissing,
        ))
        .then(|| nanocode_types::events::ModelCallContextWindow {
            tokens: profile.context_window,
            auto_compact_token_limit: Some(self.compaction_limit()),
        });
        emit(
            events,
            AgentEventKind::ModelCallStarted,
            json!({
                "call_index": call,
                "model_call_index": call,
                "model": profile.model,
                "reasoning_mode": "standard",
                "effort": effort_label,
                "context_window": context_window,
            }),
        );
        let span = if crate::sim::mutated(crate::sim::Mutation::ModelCallSpanMissing) {
            Span::none()
        } else {
            model_call_span(
                &config.session,
                call,
                &profile.model,
                "standard",
                &effort_label,
                input_item_count,
            )
        };
        let started = nanocode_platform::now();
        let mut stream = ModelStream {
            call,
            model: &profile.model,
            output,
            events,
            started,
            attempt_base: 0,
            attempt_started_ns: None,
            send_ns: None,
            response_headers_ns: None,
            first_event: None,
            first_output: None,
        };
        let recover = matches!(kind, RequestKind::Reply { .. });
        let fast_mode = request.fast_mode;
        let reply = nanocode_sync::select! {
            () = steered(preempt) => {
                let duration_ns = elapsed_ns(started);
                span.record("status", "cancelled");
                span.record("otel.status_code", "ERROR");
                span.record("duration_ns", duration_ns);
                emit(
                    events,
                    AgentEventKind::ModelCallFailed,
                    json!({
                        "call_index": call,
                        "model_call_index": call,
                        "model": profile.model,
                        "duration_ns": duration_ns,
                        "error": "a steer preempted this model call",
                    }),
                );
                return Ok(RequestOutcome::Preempted);
            }
            reply = stream_reply(&config.client, request, &mut stream, recover)
                .instrument(span.clone()) => reply,
        };
        let StreamReply {
            reply,
            attempts,
            priority,
            recovery_usage,
        } = match reply {
            Ok(reply) => reply,
            Err(error) => {
                let duration_ns = elapsed_ns(started);
                let failure = model_error(&error);
                let status = if matches!(
                    failure,
                    NanocodeError::TurnCancelled | NanocodeError::TurnStopped
                ) {
                    "cancelled"
                } else {
                    "failed"
                };
                span.record("status", status);
                span.record("otel.status_code", "ERROR");
                span.record("duration_ns", duration_ns);
                emit(
                    events,
                    AgentEventKind::ModelCallFailed,
                    json!({
                        "call_index": call,
                        "model_call_index": call,
                        "model": profile.model,
                        "duration_ns": duration_ns,
                        "error": error.to_string(),
                    }),
                );
                return Err(failure);
            }
        };
        let mut usage = recovery_usage;
        usage.add(reply.usage, priority);
        let total_tokens = usage.total.max(usage.input + usage.output);
        let duration_ns = elapsed_ns(started);
        let first_event_ns = stream.first_event.unwrap_or(duration_ns);
        let finish_status = reply
            .finish_reason
            .as_deref()
            .unwrap_or("unknown")
            .to_ascii_lowercase();
        let tool_calls = reply
            .parts
            .iter()
            .filter(|part| part.function_call.is_some())
            .count();
        let reported_attempt = if crate::sim::mutated(crate::sim::Mutation::RetryAttemptLost) {
            1
        } else {
            attempts
        };
        span.record("model.attempts", reported_attempt);
        span.record("model.response.status", finish_status.as_str());
        span.record("model.output.item_count", reply.parts.len());
        span.record("model.tool_call_count", tool_calls);
        span.record("input_tokens", usage.input);
        span.record("cached_input_tokens", usage.cached);
        span.record("cache_write_input_tokens", 0_u64);
        span.record("output_tokens", usage.output);
        span.record("reasoning_output_tokens", usage.reasoning);
        span.record("total_tokens", total_tokens);
        span.record("time_to_first_event_ns", first_event_ns);
        if let Some(first_output_ns) = stream.first_output {
            span.record("time_to_first_output_ns", first_output_ns);
        }
        span.record("status", "completed");
        span.record("otel.status_code", "OK");
        span.record("duration_ns", duration_ns);
        let mut completed = json!({
            "call_index": call,
            "model_call_index": call,
            "model": profile.model,
            "billing": call_billing(&profile.model, usage),
            "attempt": reported_attempt,
            "connection_generation": 0,
            "status": finish_status,
            "duration_ns": duration_ns,
            "time_to_first_event_ns": first_event_ns,
            "time_to_first_output_ns": stream.first_output,
            "tool_calls": tool_calls,
            "usage": {
                "input_tokens": usage.input,
                "input_tokens_details": {
                    "cached_tokens": usage.cached,
                    "cache_write_tokens": 0,
                },
                "output_tokens": usage.output,
                "output_tokens_details": {"reasoning_tokens": usage.reasoning},
                "total_tokens": total_tokens,
            },
        });
        if let Some(object) = completed.as_object_mut() {
            if matches!(kind, RequestKind::Extra(_)) {
                object.insert("outside_turn_usage".to_owned(), Value::Bool(true));
            }
            if fast_mode || usage.priority.is_some() {
                object.insert(
                    "service_tier".to_owned(),
                    json!(if usage.priority.is_some() {
                        "priority"
                    } else {
                        "standard"
                    }),
                );
            }
            if !crate::sim::mutated(crate::sim::Mutation::TimingDropped) {
                object.insert(
                    "timing".to_owned(),
                    stream.timing(duration_ns, first_event_ns),
                );
            }
            if !carried_results.is_empty() {
                object.insert("tool_results".to_owned(), json!(carried_results));
            }
        }
        emit(events, AgentEventKind::ModelCallCompleted, completed);
        self.log_usage(call, &profile.model, usage);
        Ok(RequestOutcome::Reply(
            reply,
            CallMetadata {
                priority,
                recovery_usage: recovery_usage
                    .has_tokens()
                    .then(|| Box::new(recovery_usage)),
                duration_ns,
                time_to_first_event_ns: stream.first_event,
                time_to_first_output_ns: stream.first_output,
            },
        ))
    }

    fn log_usage(&self, call: u64, model: &str, usage: crate::driver::Usage) {
        use std::io::Write as _;
        let Some(logs) = &self.config.logs else {
            return;
        };
        let line = json!({
            "call_index": call,
            "model": model,
            "prompt_tokens": usage.input,
            "cache_read_tokens": usage.cached,
            "output_tokens": usage.output.saturating_sub(usage.reasoning),
            "thoughts_tokens": usage.reasoning,
            "total_tokens": usage.total,
        });
        let _ = std::fs::create_dir_all(logs);
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(logs.join(crate::driver::USAGE_LOG))
        {
            let _ = writeln!(file, "{line}");
        }
    }

    async fn write_transcript(&self, state: &State) {
        let Some(logs) = &self.config.logs else {
            return;
        };
        let logs = logs.clone();
        let mut full = String::new();
        let mut compact = String::new();
        for (index, content) in state.transcript.iter().flatten().enumerate() {
            let line = content.to_json().encode();
            full.push_str(&line);
            full.push('\n');
            let mut truncated = Vec::new();
            let mut short = content.clone();
            for part in short.parts_mut() {
                if let Some(text) = part.text.as_mut()
                    && text.len() > 2_000
                {
                    let mut cut = 2_000;
                    while !text.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    text.truncate(cut);
                    truncated.push("text");
                }
                if let Some(response) = part.function_response.as_mut()
                    && let Some(map) = response.response.as_object_mut()
                {
                    for (key, value) in map.iter_mut() {
                        if let Value::String(body) = value
                            && body.len() > 2_000
                        {
                            let mut cut = 2_000;
                            while !body.is_char_boundary(cut) {
                                cut -= 1;
                            }
                            body.truncate(cut);
                            truncated.push(if key == "error" { "error" } else { "output" });
                        }
                    }
                }
            }
            let mut value: Value =
                serde_json::from_str(&short.to_json().encode()).unwrap_or(Value::Null);
            if let Some(map) = value.as_object_mut() {
                map.insert("step".into(), json!(index));
                if !truncated.is_empty() {
                    map.insert("truncated_fields".into(), json!(truncated));
                }
            }
            compact.push_str(&value.to_string());
            compact.push('\n');
        }
        let save = move || {
            std::fs::create_dir_all(&logs)?;
            let first = sync_transcript(&logs.join("transcript_full.jsonl"), full.as_bytes());
            let second = sync_transcript(&logs.join("transcript.jsonl"), compact.as_bytes());
            first.and(second)
        };
        #[cfg(not(target_family = "wasm"))]
        let result = nanocode_platform::spawn_blocking(save)
            .await
            .map_err(std::io::Error::other)
            .and_then(|r| r);
        #[cfg(target_family = "wasm")]
        let result = save();
        if let Err(error) = result {
            nanocode_trace::warn!(%error, "could not save the transcript");
        }
    }

    async fn compact_reply(
        &self,
        state: &State,
        extra: &Content,
        events: &AgentEventPublisher,
    ) -> Result<(Reply, u64)> {
        let output_tokens = self.profile.get().compaction_output_tokens;
        let output = match crate::sim::mutated(crate::sim::Mutation::CompactionStreamed) {
            true => Output::Published,
            false => Output::Withheld,
        };
        let mut contents = self.rendered_contents(state);
        let mut call = state.calls;
        let mut cleared_all = false;
        loop {
            let reply = self
                .request_contents(
                    Arc::clone(&contents),
                    state,
                    RequestKind::Extra(extra),
                    output_tokens,
                    call,
                    output,
                    events,
                    None,
                )
                .await;
            match reply {
                Ok(RequestOutcome::Reply(reply, _)) => {
                    assert!(call >= state.calls);
                    assert!(call < u64::MAX || state.calls == u64::MAX);
                    return Ok((reply, call.saturating_add(1)));
                }
                Ok(RequestOutcome::Preempted) => return Err(NanocodeError::TurnCancelled),
                Err(error)
                    if is_context_overflow(&error)
                        && !crate::sim::mutated(
                            crate::sim::Mutation::CompactionOverflowNotRecovered,
                        ) =>
                {
                    if !cleared_all {
                        cleared_all = true;
                        if let Some(cleared) = crate::clearing::clear_all_responses(&contents) {
                            contents = cleared;
                            call = call.saturating_add(1);
                            continue;
                        }
                    }
                    if let Some(shorter) = crate::clearing::shrink_for_compaction(&contents) {
                        contents = shorter;
                        call = call.saturating_add(1);
                        continue;
                    }
                    return Err(error);
                }
                Err(error) => return Err(error),
            }
        }
    }

    pub(crate) async fn compact(
        &self,
        state: &mut State,
        events: &AgentEventPublisher,
        instructions: Option<&str>,
    ) -> Result<()> {
        emit(events, AgentEventKind::ModelCompactionStarted, json!({}));
        self.write_transcript(state).await;
        self.before_compaction(state).await;
        let extra = Content::user(vec![match instructions {
            Some(text) => Part::text(format!(
                "{}\n\n## Compact Instructions\n{text}",
                prompts::COMPACTION
            )),
            None => Part::text(prompts::COMPACTION),
        }]);
        let (reply, next_calls) = match self.compact_reply(state, &extra, events).await {
            Ok(outcome) => outcome,
            Err(NanocodeError::TurnCancelled) => return Err(NanocodeError::TurnCancelled),
            Err(error) => {
                emit(
                    events,
                    AgentEventKind::ModelCompactionFailed,
                    json!({"error": error.to_string()}),
                );
                return Err(error);
            }
        };
        if let Some(error) = finish_reason_error(reply.finish_reason.as_deref(), false) {
            emit(
                events,
                AgentEventKind::ModelCompactionFailed,
                json!({"error": error.to_string()}),
            );
            return Err(error);
        }
        state.calls = next_calls;
        let has_tool_call = reply.parts.iter().any(|part| part.function_call.is_some());
        let summary = visible(&reply.parts);
        if has_tool_call || summary.trim().is_empty() {
            let error = NanocodeError::InvalidRequest(
                "Antigravity compaction returned an empty or tool-calling reply".into(),
            );
            emit(
                events,
                AgentEventKind::ModelCompactionFailed,
                json!({"error": error.to_string()}),
            );
            return Err(error);
        }
        let summary = self.compaction_content(state, summary.trim()).await;
        if let Some(transcript) = state.transcript.as_mut() {
            transcript.push(summary.clone());
        }
        state.contents = Arc::new(vec![summary]);
        state.step += 1;
        state.prompt_tokens = 0;
        state.streak = 0;
        emit(events, AgentEventKind::ModelCompactionCompleted, json!({}));
        Ok(())
    }

    async fn compaction_content(&self, state: &State, summary: &str) -> Content {
        let keep = self.profile.get().max_user_requests;
        let requests = &state.requests[state.requests.len().saturating_sub(keep)..];
        let mut text = prompts::context_summary(
            &local_timestamp(Self::now()),
            requests,
            summary,
            self.config.logs.is_some(),
        );
        if let Some(hook) = &self.config.compaction_hooks.after
            && let Some(context) = hook(self.config.session.clone()).await
            && !context.trim().is_empty()
            && !crate::sim::mutated(crate::sim::Mutation::CompactionContextDropped)
        {
            text.push_str("\n\n");
            text.push_str(&system_message(&context));
        }
        Content::user(vec![Part::text(text)])
    }

    fn context<'a>(
        &'a self,
        call_id: &'a str,
        turn: &'a Turn,
        instruction_revision: Option<u64>,
    ) -> ToolContext<'a> {
        let revision = instruction_revision
            .filter(|_| !crate::sim::mutated(crate::sim::Mutation::RevisionMissing));
        let host_context = (!crate::sim::mutated(crate::sim::Mutation::HostContextMissing))
            .then_some(&*turn.host_context);
        ToolContext::new(
            self.config.model.as_str(),
            &self.config.session,
            call_id,
            &[],
            usize::MAX,
        )
        .with_root_session_id(Some(self.config.lineage.root_session_id.as_str()))
        .with_turn_id(Some(&turn.id))
        .with_instruction_revision(revision)
        .with_host_context(host_context)
    }

    async fn execute(
        &self,
        name: &str,
        args: &Value,
        context: ToolContext<'_>,
        events: &AgentEventPublisher,
        model_call_index: u64,
    ) -> Ran {
        let reconciles = self
            .config
            .facts
            .as_ref()
            .is_some_and(crate::facts::AntigravityFacts::reconciles_results);
        let created = (!reconciles
            || crate::sim::mutated(crate::sim::Mutation::FactsResultStamped)
            || crate::sim::mutated(crate::sim::Mutation::FactsResultFormatted))
        .then(Self::now);
        let nano = &self.config.nano;
        if !nano.handles(name) {
            return Ran {
                key: "error",
                body: format!("Encountered error in tool validation: tool {name:?} not found"),
                parts: Vec::new(),
                wrapped: None,
                truncated: false,
            };
        }
        let own_format = nano.is_code_mode(name) || nano.is_builtin(name);
        let (key, output, wrap) = match nano
            .call(name, args, context, events, model_call_index)
            .await
        {
            Ok(output) if own_format => {
                return Ran {
                    key: "output",
                    body: output.text,
                    parts: output.parts,
                    wrapped: None,
                    truncated: output.truncated,
                };
            }
            Err(output) if own_format => {
                return Ran {
                    key: "error",
                    body: output.text,
                    parts: output.parts,
                    wrapped: None,
                    truncated: output.truncated,
                };
            }
            Ok(output) => {
                let prefix =
                    created.map_or_else(String::new, |start| with_header(start, Self::now(), ""));
                ("output", output, Wrap::new(prefix, true))
            }
            Err(output) => (
                "error",
                output,
                Wrap::new("Encountered error in tool execution: ".to_owned(), false),
            ),
        };
        let (rendered, cut_by_wrap) = wrap.render_checked(&output.text);
        Ran {
            key,
            body: rendered,
            parts: output.parts,
            wrapped: Some((output.text, wrap)),
            truncated: output.truncated || cut_by_wrap,
        }
    }

    pub(crate) fn formatted(
        &self,
        name: &str,
        key: &'static str,
        body: String,
    ) -> (&'static str, String, bool) {
        let nano = &self.config.nano;
        if nano.is_code_mode(name) || nano.is_builtin(name) {
            return (key, body, false);
        }
        match key {
            "error" => (
                "error",
                format!("Encountered error in tool execution: {body}"),
                false,
            ),
            _ => {
                let truncated = body.len() > nanocode_backend_antigravity_tools::TRUNCATE_LIMIT;
                ("output", truncate(&body, None), truncated)
            }
        }
    }

    async fn recover(&self, name: &str, context: ToolContext<'_>) -> RecoveredTool {
        let nano = &self.config.nano;
        if nano.handles(name) {
            match nano.recover(name, context).await {
                RecoveredCall::Found(Ok(output)) => {
                    return RecoveredTool::Found(Ran {
                        key: "output",
                        body: output.text,
                        parts: output.parts,
                        wrapped: None,
                        truncated: output.truncated,
                    });
                }
                RecoveredCall::Found(Err(output))
                    if nano.is_code_mode(name) || nano.is_builtin(name) =>
                {
                    return RecoveredTool::Found(Ran {
                        key: "error",
                        body: output.text,
                        parts: output.parts,
                        wrapped: None,
                        truncated: output.truncated,
                    });
                }
                RecoveredCall::Found(Err(output)) => {
                    return RecoveredTool::Found(Ran {
                        key: "error",
                        body: format!("Encountered error in tool execution: {}", output.text),
                        parts: output.parts,
                        wrapped: None,
                        truncated: false,
                    });
                }
                RecoveredCall::Unsent => return RecoveredTool::Unsent,
                RecoveredCall::Unknown => {}
            }
        }
        RecoveredTool::Found(Ran {
            key: "error",
            body: MOVED.to_owned(),
            parts: Vec::new(),
            wrapped: None,
            truncated: false,
        })
    }

    fn finish_execution(&self, state: &mut State) {
        state.executions += 1;
        state.last_execution = Some(crate::harness::new_id(&format!(
            "{}-execution-{}-{:?}",
            self.config.session,
            state.executions,
            Self::now()
        )));
    }

    fn deliver_idle(state: &mut State, notices: Vec<String>) -> bool {
        let delivered = !notices.is_empty();
        for notice in notices {
            state.step += 1;
            state.push(Content::user(vec![Part::text(notice)]));
        }
        delivered
    }

    fn notice(&self, events: &AgentEventPublisher) {
        if let Some(notice) = &self.config.notice
            && !self.noticed.swap(true, Ordering::SeqCst)
        {
            emit(
                events,
                AgentEventKind::RunError,
                json!({"error": notice, "source": "antigravity", "observational": true}),
            );
        }
    }

    async fn open(&self, state: &mut State, prompt: &Prompt, id: &str) -> Result<()> {
        if state.contents.is_empty() {
            for message in prompt.transcript() {
                let model = message.role() == PromptMessageRole::Assistant;
                state.push(match model {
                    true => Content::model(vec![Part::text(message.content().to_owned())]),
                    false => Content::user(vec![Part::text(message.content().to_owned())]),
                });
            }
        }
        let (text, attachments) =
            crate::images::store_prompt_parts(&self.config.images, &prompt.instruction).await?;
        if !state.contents.is_empty() {
            state.step += 1;
        }
        let profile = self.profile.get();
        let settings = (!state.settings_sent).then(|| profile.display.clone());
        state.settings_sent = true;
        state.requests.push(text.clone());
        let mut parts = vec![Part::text(prompts::user_request(
            &text,
            &local_timestamp(Self::now()),
            settings.as_deref(),
        ))];
        parts.extend(attachments);
        if let Some(notice) = self.pending_system_notice.update(Option::take)
            && prompts::should_send_template_notice(&state.contents, &notice)
        {
            parts.push(Part::text(system_message(&notice)));
        }
        state.push(Content::user(parts));
        state.progress = Progress {
            instruction_revision: prompt.instruction_revision(),
            ..Progress::default()
        };
        state.operation = self.config.durable.as_ref().map(|_| id.to_owned());
        Ok(())
    }

    pub(crate) async fn turn(
        &self,
        mut state: State,
        prompt: &Prompt,
        turn: &Turn,
        id: &str,
    ) -> Result<TurnResult> {
        let events = &turn.events;
        self.notice(events);
        let mut recovering = state.operation.as_deref() == Some(id);
        if !recovering {
            self.open(&mut state, prompt, id).await?;
            self.persist(&state).await?;
        } else if crate::sim::mutated(crate::sim::Mutation::RevisionForgotten) {
            state.progress.instruction_revision = None;
        }
        if !crate::sim::mutated(crate::sim::Mutation::SteerBoundaryPerProcess) {
            turn.calls.fetch_max(state.progress.calls, Ordering::SeqCst);
        }
        self.retain_steers(&mut state, turn).await?;
        loop {
            self.rounds(&mut state, turn, recovering).await?;
            recovering = false;
            self.close_steer_admission(turn).await?;
            if turn.steers.get().is_empty() {
                break;
            }
            turn.accepting.store(true, Ordering::SeqCst);
        }
        self.finish_execution(&mut state);
        self.save(&state);
        self.write_transcript(&state).await;
        let model = self.profile.get().model.clone();
        Ok(TurnResult {
            request_id: Some(id.to_owned()),
            turn_id: Some(id.to_owned()),
            final_message: state.progress.message.clone(),
            usage: Some(reported(&model, state.progress.usage)),
            boundary: None,
        })
    }

    async fn run_compaction(&self, state: &mut State, turn: &Turn, advance: bool) -> Result<()> {
        self.compact(state, &turn.events, None).await?;
        self.fact_compacted(&turn.id, state, true).await?;
        assert!(state.prompt_tokens == 0);
        assert!(state.contents.len() == 1);
        if advance || crate::sim::mutated(crate::sim::Mutation::CompactionAdvancesOnResume) {
            self.persist(state).await?;
        } else {
            self.save(state);
        }
        Ok(())
    }

    async fn rounds(&self, state: &mut State, turn: &Turn, mut recovering: bool) -> Result<()> {
        let mut resumed = recovering;
        let subagent = self.config.lineage.origin == nanocode_agent_core::Origin::Subagent;
        let releases = self.config.host_reinvokes_root && !subagent;
        let holds = self.config.host_reinvokes_root && subagent;
        loop {
            let answered = recovering
                && matches!(state.phase(), Phase::Answered)
                && turn.steers.get().is_empty();
            match state.phase() {
                Phase::Calls => self.calls(state, turn, recovering).await?,
                Phase::Answered if answered && !holds => return Ok(()),
                Phase::Answered | Phase::Request => {}
            }
            recovering = false;
            let advance = !resumed;
            resumed = false;
            if !answered {
                if state.prompt_tokens >= self.compaction_limit() {
                    self.run_compaction(state, turn, advance).await?;
                }
                let outcome = match self.reply(state, turn, advance).await {
                    Ok(outcome) => outcome,
                    Err(error)
                        if refused_media(&error)
                            && !crate::sim::mutated(
                                crate::sim::Mutation::RefusedPdfRecoverySkipped,
                            )
                            && crate::images::omit_refused_pdfs(&mut state.contents) =>
                    {
                        self.reply(state, turn, false).await?
                    }
                    Err(error)
                        if is_context_overflow(&error)
                            && !state.contents.is_empty()
                            && !crate::sim::mutated(
                                crate::sim::Mutation::OverflowCompactionSkipped,
                            ) =>
                    {
                        self.run_compaction(state, turn, false).await?;
                        self.reply(state, turn, false).await?
                    }
                    Err(error) => return Err(error),
                };
                if crate::sim::mutated(crate::sim::Mutation::SteerBoundaryPerProcess) {
                    turn.calls.store(state.progress.calls, Ordering::SeqCst);
                }
                assert!(turn.calls.load(Ordering::SeqCst) >= state.progress.calls);
                if matches!(outcome, ReplyOutcome::Called | ReplyOutcome::Preempted)
                    || !turn.steers.get().is_empty()
                {
                    continue;
                }
            }
            let waits = |pending: &crate::nanotools::Notices| {
                !releases && (pending.busy || (holds && pending.unavailable))
            };
            let mut pending = self.config.nano.notices(false).await;
            if pending.notices.is_empty() && !waits(&pending) {
                return Ok(());
            }
            while pending.notices.is_empty() && waits(&pending) && turn.steers.get().is_empty() {
                pending = self.config.nano.notices(true).await;
            }
            self.finish_execution(state);
            if !Self::deliver_idle(state, pending.notices) {
                if turn.steers.get().is_empty() {
                    return Ok(());
                }
                continue;
            }
            if self.reminds() && state.streak >= 2 {
                state.streak = 0;
                state.step += 1;
                state.push(Content::user(vec![Part::text(system_message(REMINDER))]));
            }
            self.persist(state).await?;
        }
    }

    async fn begin_model(
        &self,
        state: &State,
        step: &str,
        index: u32,
        advance: bool,
    ) -> Result<Replayed> {
        self.save(state);
        let (Some(owner), Some(operation)) = (&self.config.durable, &state.operation) else {
            return Ok(Replayed::None);
        };
        let input = EncodedPayload::encode(&json!({"call": index})).map_err(agent_error)?;
        let admit = |writes| {
            owner.admit_step(
                operation.clone(),
                writes,
                step.to_owned(),
                MODEL_STEP.to_owned(),
                input,
                StepRecovery::Rerun,
            )
        };
        let begun = match advance {
            true => {
                self.write(state, |continuation| {
                    admit(vec![OwnerWrite::Advance { continuation }])
                })
                .await?
            }
            false => admit(Vec::new()).await,
        }
        .map_err(agent_error)?;
        let BeginStep::Replay(output) = begun else {
            return Ok(Replayed::None);
        };
        let output: Value = owner
            .load_payload(output)
            .await
            .map_err(agent_error)?
            .decode()
            .map_err(agent_error)?;
        if output.get("refused").is_some() {
            return Ok(Replayed::Preempted);
        }
        let parts = serde_json::from_value(output["parts"].clone())
            .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))?;
        let usage = serde_json::from_value(output["usage"].clone())
            .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))?;
        let priority = output
            .get("priority")
            .and_then(Value::as_bool)
            .unwrap_or_default();
        let recovery_usage = output
            .get("recovery_usage")
            .map(|usage| serde_json::from_value(usage.clone()))
            .transpose()
            .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))?;
        Ok(Replayed::Reply {
            reply: Reply {
                parts,
                usage,
                ..Reply::default()
            },
            priority,
            recovery_usage,
        })
    }

    async fn finish_model(&self, state: &State, step: &str, output: &Value) -> Result<()> {
        self.save(state);
        let (Some(owner), Some(operation)) = (&self.config.durable, &state.operation) else {
            return Ok(());
        };
        let output = EncodedPayload::encode(output).map_err(agent_error)?;
        self.write(state, |continuation| {
            owner.commit_writes(
                operation.clone(),
                vec![
                    OwnerWrite::CompleteStep {
                        step_id: step.to_owned(),
                        output,
                    },
                    OwnerWrite::Advance { continuation },
                ],
            )
        })
        .await?
        .map(drop)
        .map_err(agent_error)
    }

    async fn reply(&self, state: &mut State, turn: &Turn, advance: bool) -> Result<ReplyOutcome> {
        let events = &turn.events;
        let index = state.progress.calls + 1;
        let step = format!("model-{index}");
        let started = turn.calls.load(Ordering::SeqCst);
        let (replayed, binds) = if started >= index {
            let replayed = self.begin_model(state, &step, index, advance).await?;
            let only_bound = !matches!(replayed, Replayed::None);
            let binds = self.inject_steers(state, turn, index, only_bound).await?;
            if !binds.is_empty() && !only_bound && !self.facts_only() {
                self.persist(state).await?;
            }
            (replayed, binds)
        } else {
            let binds = self.inject_steers(state, turn, index, false).await?;
            if !crate::sim::mutated(crate::sim::Mutation::SteerBoundaryPerProcess) {
                turn.calls.fetch_max(index, Ordering::SeqCst);
            }
            let replayed = self
                .begin_model(state, &step, index, advance || !binds.is_empty())
                .await?;
            (replayed, binds)
        };
        self.bind_steers(turn, &binds, index).await?;
        if !crate::sim::mutated(crate::sim::Mutation::RunSteeredEarly) {
            Self::report_steers(turn, &binds);
        }
        let call_index = state.calls;
        let recorded =
            !matches!(replayed, Replayed::None) && self.recorded(&turn.id, index).await?;
        if !recorded {
            self.sync_inherited(&turn.id, state).await?;
            self.sync_facts(&turn.id, &state.contents).await?;
            self.pin_facts().await?;
        }
        let (reply, priority, recovery_usage, metadata) = match replayed {
            Replayed::Preempted => {
                state.calls += 1;
                state.progress.calls = index;
                return Ok(ReplyOutcome::Preempted);
            }
            Replayed::Reply {
                reply,
                priority,
                recovery_usage,
            } => (
                reply,
                priority,
                recovery_usage.as_deref().copied().unwrap_or_default(),
                None,
            ),
            Replayed::None => {
                let max_output_tokens = self.profile.get().max_output_tokens;
                let mut preempt = (self.config.steer_preempts_model
                    && !crate::sim::mutated(crate::sim::Mutation::ModelSteerWaits))
                .then(|| {
                    let mut receiver = turn.preempt.subscribe();
                    if !turn.steers.get().is_empty() {
                        receiver.mark_changed();
                    }
                    receiver
                });
                match self
                    .request(
                        state,
                        RequestKind::Reply { turn_id: &turn.id },
                        max_output_tokens,
                        call_index,
                        Output::Published,
                        events,
                        preempt.as_mut(),
                    )
                    .await?
                {
                    RequestOutcome::Reply(reply, meta) => (
                        reply,
                        meta.priority,
                        meta.recovery_usage.as_deref().copied().unwrap_or_default(),
                        Some(meta),
                    ),
                    RequestOutcome::Preempted => {
                        state.calls += 1;
                        state.progress.calls = index;
                        let output = json!({"refused": "a steer preempted this model call"});
                        self.finish_model(state, &step, &output).await?;
                        return Ok(ReplyOutcome::Preempted);
                    }
                }
            }
        };
        state.calls += 1;
        state.progress.calls = index;
        let mut call_usage = recovery_usage;
        call_usage.add(reply.usage, priority);
        let output_tokens = call_usage.output;
        state.progress.usage.merge(call_usage);
        state.prompt_tokens = reply.usage.prompt_token_count;
        state.step += 1;
        let parts = normalize(reply.parts, self.profile.get().skip_signature);
        let called = has_calls(&parts);
        if let Some(error) = finish_reason_error(reply.finish_reason.as_deref(), called) {
            return Err(error);
        }
        let message = visible(&parts);
        if !message.is_empty() {
            state.progress.message = message.clone();
            emit(
                events,
                AgentEventKind::AssistantMessage,
                json!({"model_call_index": call_index, "item_id": format!("call-{call_index}"), "text": message}),
            );
        }
        if !called && self.reminds() {
            state.streak += 1;
        }
        if !recorded {
            let ids = crate::record::call_ids(&turn.id, call_index, &parts);
            let call_cost = if self.fast_mode() || call_usage.priority.is_some() {
                reported(self.config.model.as_str(), call_usage)
                    .estimated_cost()
                    .map(|cost| cost.amount())
            } else {
                None
            };
            let counters = crate::fold::Counters {
                call_cost,
                step: state.step,
                calls: state.calls,
                executions: state.executions,
                streak: state.streak,
                prompt_tokens: state.prompt_tokens,
                settings_sent: state.settings_sent,
                usage: state.progress.usage,
                instruction_revision: state.progress.instruction_revision,
            };
            self.fact_model(
                &turn.id,
                index,
                &parts,
                &ids,
                (counters, output_tokens),
                metadata.as_ref().map(|t| t.duration_ns),
                metadata.as_ref().and_then(|t| t.time_to_first_event_ns),
                metadata.as_ref().and_then(|t| t.time_to_first_output_ns),
            )
            .await?;
        }
        let mut output = json!({"parts": parts, "usage": reply.usage});
        if recovery_usage.has_tokens() {
            output["recovery_usage"] = json!(recovery_usage);
        }
        if priority {
            output["priority"] = Value::Bool(true);
        }
        if !parts.is_empty() && (called || !message.trim().is_empty()) {
            state.push(Content::model(parts));
        }
        self.finish_model(state, &step, &output).await?;
        Ok(match called {
            true => ReplyOutcome::Called,
            false => ReplyOutcome::Answered,
        })
    }

    async fn dispatch_call(
        &self,
        batch: &CallBatch<'_>,
        call: &FunctionCall,
        context: ToolContext<'_>,
        allow_intended: bool,
        preempt: &mut nanocode_sync::watch::Receiver<u64>,
    ) -> Result<Ran> {
        let turn = batch.turn;
        let events = &turn.events;
        let call_id = context.call_id();
        emit(
            events,
            AgentEventKind::ToolCall,
            json!({
                "call_id": call_id,
                "tool": call.name,
                "arguments": call.args,
                "model_call_index": batch.call_index,
            }),
        );
        self.fact_intent(&turn.id, call_id, &call.name, allow_intended)
            .await?;
        self.pin_facts().await?;
        let execution = self.execute(&call.name, &call.args, context, events, batch.call_index);
        let mut execution = std::pin::pin!(execution);
        loop {
            nanocode_sync::select! {
                ran = &mut execution => return Ok(ran),
                changed = preempt.changed() => {
                    if changed.is_err() {
                        return Ok(execution.await);
                    }
                    if !turn.steers.get().is_empty()
                        && !crate::sim::mutated(crate::sim::Mutation::ToolSteerWaits)
                    {
                        self.config.nano.preempt_turn().await;
                    }
                }
            }
        }
    }

    async fn resolve_call(
        &self,
        batch: &CallBatch<'_>,
        call: &FunctionCall,
        call_id: &str,
        recover: bool,
        preempt: &mut nanocode_sync::watch::Receiver<u64>,
    ) -> Result<Ran> {
        if recover && let Some(settled) = self.settled_result(call_id).await? {
            if settled.raw && self.facts_only() {
                let (key, body, truncated) = self.formatted(&call.name, settled.key, settled.body);
                return Ok(Ran {
                    key,
                    body,
                    parts: settled.parts,
                    wrapped: None,
                    truncated,
                });
            }
            return Ok(Ran {
                key: settled.key,
                body: settled.body,
                parts: settled.parts,
                wrapped: None,
                truncated: false,
            });
        }
        let replayed = self.config.nano.is_code_mode(&call.name)
            && nanocode_gates::cells::replayed(&call.name);
        let unstarted = recover && self.undispatched(call_id, replayed).await?;
        let context = self.context(call_id, batch.turn, batch.instruction_revision);
        let mut allow_intended = false;
        if recover && !unstarted {
            match self.recover(&call.name, context).await {
                RecoveredTool::Found(ran) => return Ok(ran),
                RecoveredTool::Unsent => allow_intended = true,
            }
        }
        self.dispatch_call(batch, call, context, allow_intended, preempt)
            .await
    }

    async fn calls(&self, state: &mut State, turn: &Turn, recovering: bool) -> Result<()> {
        let events = &turn.events;
        let id = &turn.id;
        let calls = state
            .contents
            .last()
            .map(|content| content.calls().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        let call_index = state.calls.saturating_sub(1);
        let start = state.progress.responses.len();
        let ids = state
            .contents
            .last()
            .map(|content| crate::record::call_ids(id, call_index, &content.parts))
            .unwrap_or_default();
        assert_eq!(calls.len(), ids.len());
        let batch = CallBatch {
            turn,
            call_index,
            instruction_revision: state.progress.instruction_revision,
        };
        let mut preempt = turn.preempt.subscribe();
        preempt.mark_unchanged();
        for (index, call) in calls.iter().enumerate().skip(start) {
            state.step += 1;
            let call_id = ids[index].clone();
            let recover = recovering && (index == start || self.facts_only());
            let mut ran = self
                .resolve_call(&batch, call, &call_id, recover, &mut preempt)
                .await?;
            crate::images::offload_parts(&self.config.images, &mut ran.parts).await?;
            self.fact_result(
                &call_id,
                (ran.key, &ran.body),
                &ran.parts,
                ran.wrapped.as_ref(),
                Some(&call.name),
                None,
            )
            .await?;
            let mut event = json!({
                "call_id": call_id,
                "tool": call.name,
                "result": crate::record::event_result(&ran.body, &ran.parts),
                "status": if ran.key == "error" { "failed" } else { "completed" },
            });
            if ran.truncated
                && let Some(object) = event.as_object_mut()
            {
                object.insert("truncated".to_owned(), Value::Bool(true));
            }
            emit(events, AgentEventKind::ToolResult, event);
            state
                .progress
                .responses
                .push(response_with_parts(call, ran.key, ran.body, ran.parts));
            if index + 1 < calls.len()
                && !crate::sim::mutated(crate::sim::Mutation::MovedForgetsResults)
            {
                self.persist(state).await?;
            }
        }
        let mut responses = std::mem::take(&mut state.progress.responses);
        for notice in self.config.nano.notices(false).await.notices {
            state.step += 1;
            if let Some(last) = responses.last_mut() {
                append(last, &notice);
            }
        }
        self.remind(state, &calls, &mut responses);
        state.push(Content::user(responses));
        self.persist(state).await
    }

    fn reminds(&self) -> bool {
        !self.config.nano.has_code_mode()
    }

    fn remind(&self, state: &mut State, calls: &[FunctionCall], responses: &mut [Part]) {
        if !self.reminds() {
            return;
        }
        state.streak = match calls.iter().filter(|call| !passive(call)).count() {
            0 => state.streak,
            1 => state.streak + 1,
            _ => 0,
        };
        if state.streak >= 2 {
            state.streak = 0;
            state.step += 1;
            if let Some(last) = responses.last_mut() {
                append(last, &system_message(REMINDER));
            }
        }
    }

    pub(crate) async fn generate_title(
        &self,
        content: String,
        model: nanocode_agent_core::ModelSelection,
    ) -> Result<Option<String>> {
        let Some(input) = nanocode_agent_core::title::input(&content) else {
            return Ok(None);
        };
        let profile = Profile::for_model(&model.model).with_level(Some("LOW"));
        let mut generation = profile.generation(profile.max_output_tokens);
        if let Json::Object(fields) = &mut generation {
            fields.push(("responseMimeType".to_owned(), Json::str("application/json")));
        }
        let body = Json::object([
            (
                "contents",
                Json::Array(vec![Json::object([
                    ("role", Json::str("user")),
                    (
                        "parts",
                        Json::Array(vec![Json::object([("text", Json::str(input))])]),
                    ),
                ])]),
            ),
            (
                "systemInstruction",
                crate::request::Prefix::new(nanocode_agent_core::title::INSTRUCTIONS, &[]).system,
            ),
            ("generationConfig", generation),
        ])
        .encode();
        let reply = self
            .origin(None)
            .scope(self.config.client.generate(&profile.model, &body))
            .await
            .map_err(|error| model_error(&error))?;
        Ok(nanocode_agent_core::title::parse(&visible(&reply.parts)))
    }

    pub(crate) async fn side_question(&self, question: String) -> Result<SideAnswer> {
        let state = self.load();
        if state.contents.is_empty() {
            return Err(NanocodeError::InvalidRequest(
                "a side question requires a completed turn".into(),
            ));
        }
        let mut parts = state
            .contents
            .last()
            .filter(|content| content.role == "model")
            .map(|content| {
                content
                    .calls()
                    .map(|call| response(call, "output", RUNNING.to_owned()))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        parts.push(Part::text(
            nanocode_agent_core::backend::side_question_prompt(&question),
        ));
        let extra = Content::user(parts);
        let (runtime, _events) =
            nanocode_agent_core::backend::BackendRuntime::new(self.config.session.clone());
        let max_output_tokens = self.profile.get().max_output_tokens;
        let reply = self
            .origin(None)
            .scope(self.request(
                &state,
                RequestKind::Extra(&extra),
                max_output_tokens,
                state.calls,
                Output::Withheld,
                &runtime.events(),
                None,
            ))
            .await?;
        let RequestOutcome::Reply(reply, meta) = reply else {
            return Err(NanocodeError::TurnCancelled);
        };
        if let Some(error) = finish_reason_error(reply.finish_reason.as_deref(), false) {
            return Err(error);
        }
        let text = visible(&reply.parts);
        if text.trim().is_empty() {
            return Err(NanocodeError::InvalidRequest(
                match reply.parts.iter().any(|part| part.function_call.is_some()) {
                    true => {
                        "the side question response called a tool instead of answering directly"
                    }
                    false => "the side question response contained no text",
                }
                .into(),
            ));
        }
        let model = self.profile.get().model.clone();
        let mut usage = crate::driver::Usage::default();
        usage.add(reply.usage, meta.priority);
        Ok(SideAnswer::new(text, Some(reported(&model, usage))))
    }
}

fn intact_tool_results(contents: &[Content], turn_id: &str, prev_call: u64) -> Vec<String> {
    let tail_start = contents
        .iter()
        .rposition(|content| content.role == "model")
        .map_or(0, |idx| idx + 1);
    let fallback = tail_start
        .checked_sub(1)
        .and_then(|idx| contents.get(idx))
        .filter(|content| content.role == "model")
        .map(|content| crate::record::call_ids(turn_id, prev_call, &content.parts))
        .unwrap_or_default();
    let mut ids = Vec::new();
    let mut pos = 0usize;
    for content in &contents[tail_start..] {
        if content.role != "user" {
            continue;
        }
        for resp in content
            .parts
            .iter()
            .filter_map(|part| part.function_response.as_ref())
        {
            let index = pos;
            pos += 1;
            if resp.response.get("error").is_some()
                || resp.response.as_str() == Some(crate::clearing::CLEARED)
                || resp.response.get("output").and_then(Value::as_str)
                    == Some(crate::clearing::CLEARED)
            {
                continue;
            }
            if let Some(id) = resp
                .id
                .as_deref()
                .or_else(|| fallback.get(index).map(String::as_str))
            {
                ids.push(id.to_owned());
            }
        }
    }
    ids
}
