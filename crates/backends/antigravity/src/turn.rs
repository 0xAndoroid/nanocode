use crate::driver::{Inner, Pinned, Progress, State, Turn, emit, response, response_with_parts};
use crate::fold::Wrap;
use crate::nanotools::RecoveredCall;
use crate::profile::{Profile, SKIP_SIGNATURE, Thinking as ProfileThinking};
use crate::prompts;
use crate::request::Request;
use nanocode_agent_core::{
    BackendError, BackendFailure, CostStatus, GeminiTokens, NanocodeError, ReportedTurnUsage,
    Result, SideAnswer, TurnResult, TurnUsage,
    compaction::{Round, SummaryUsage},
    events::{
        AgentEventKind, AgentEventPublisher, OpenToolCalls, RunFailure, RunFailureKind,
        WithheldToolInput,
    },
    input::{Prompt, PromptMessageRole},
};
use nanocode_backend_antigravity_client::{
    ClientError, Content, Failure, FunctionCall, Json, Part, Reply, StreamEvent,
};
use nanocode_backend_antigravity_tools::{REMINDER, local_timestamp, system_message, with_header};
use nanocode_durability::{
    BeginStep, EncodedPayload, OwnerWrite, StepRecovery, agent_error, facts::TailTurn,
};
use nanocode_http::layer::origin::Origin;
use nanocode_sync::Atom;
use nanocode_tool_host::ToolContext;
use nanocode_trace::{Instrument as _, Span, field::Empty, info_span};
use nanocode_types::events::{ModelCallBilling, ModelCallCost};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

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

pub(crate) struct Summarized {
    pub(crate) text: String,
    pub(crate) summary: String,
}

#[derive(Default)]
pub(crate) struct Spent {
    usage: Atom<crate::driver::Usage>,
    sending: AtomicBool,
    unreported: AtomicBool,
}

impl Spent {
    fn observe(&self, event: &StreamEvent<'_>) {
        match event {
            StreamEvent::AttemptStarted { .. } => self.sending.store(true, Ordering::Release),
            StreamEvent::Retrying { error, .. } => self.ended(error),
            _ => {}
        }
    }

    fn ended(&self, error: &ClientError) {
        self.sending.store(false, Ordering::Release);
        if matches!(
            error,
            ClientError::Transport(_)
                | ClientError::Interrupted(_)
                | ClientError::Decode(_)
                | ClientError::IncompleteStream(_)
                | ClientError::Blocked(_)
        ) {
            self.unreported.store(true, Ordering::Release);
        }
    }

    fn reply(&self, requested: &str, reply: &Reply, priority: bool) {
        self.sending.store(false, Ordering::Release);
        if reply.usage == nanocode_backend_antigravity_client::Usage::default() {
            self.unreported.store(true, Ordering::Release);
        }
        self.usage
            .update(|total| total.add(requested, reply, priority));
    }

    pub(crate) fn total(&self, model: &str) -> SummaryUsage {
        let usage = reported(model, &self.usage.get());
        let unreported =
            self.sending.load(Ordering::Acquire) || self.unreported.load(Ordering::Acquire);
        match unreported && !crate::sim::mutated(crate::sim::Mutation::UnreportedSpendExact) {
            true => SummaryUsage::AtLeast(usage),
            false => SummaryUsage::Exact(usage),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum CutStep {
    Clear,
    Pending,
    Overflow,
}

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
    spent: Option<&'a Spent>,
    events: &'a AgentEventPublisher,
    started: nanocode_platform::Instant,
    attempt_base: u32,
    attempt_started_ns: Option<u64>,
    send_ns: Option<u64>,
    response_headers_ns: Option<u64>,
    first_event: Option<u64>,
    first_output: Option<u64>,
    text_open: bool,
    reasoning_started: bool,
    withheld_input: WithheldToolInput,
}

fn elapsed_ns(started: nanocode_platform::Instant) -> u64 {
    u64::try_from(nanocode_platform::elapsed(started).as_nanos()).unwrap_or(u64::MAX)
}

impl ModelStream<'_> {
    fn observe(&mut self, event: StreamEvent<'_>) {
        if let Some(spent) = self.spent {
            spent.observe(&event);
        }
        match event {
            StreamEvent::AttemptStarted { .. } => {
                self.text_open = false;
                self.reasoning_started = false;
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
            StreamEvent::ResponseStarted => {
                self.first_event = Some(elapsed_ns(self.started));
                if self.output == Output::Published {
                    emit(
                        self.events,
                        AgentEventKind::ModelResponseStarted,
                        json!({"model_call_index": self.call}),
                    );
                }
            }
            StreamEvent::ThoughtStarted => self.start_reasoning(),
            StreamEvent::ToolInput { id, name } => {
                if self.output == Output::Published {
                    let call = u32::try_from(self.call).unwrap_or(u32::MAX);
                    let _ = self.withheld_input.signal(self.events, call, id, name);
                }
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

    fn end_text(&mut self) {
        if std::mem::take(&mut self.text_open) {
            emit(
                self.events,
                AgentEventKind::AssistantTextBlockEnd,
                json!({"model_call_index": self.call, "item_id": format!("call-{}", self.call)}),
            );
        }
    }

    fn start_reasoning(&mut self) {
        if !self.reasoning_started && self.output == Output::Published {
            self.reasoning_started = true;
            emit(
                self.events,
                AgentEventKind::ReasoningStarted,
                json!({"model_call_index": self.call}),
            );
        }
    }

    fn part(&mut self, part: &Part) {
        if part.is_thought() || part.text.is_none() {
            self.end_text();
        }
        if part.is_thought() {
            self.start_reasoning();
        }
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
            self.text_open = true;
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
pub struct ModelFailure {
    error: ClientError,
    retryable: bool,
    kind: RunFailureKind,
    transient: bool,
}

impl ModelFailure {
    #[must_use]
    pub const fn error(&self) -> &ClientError {
        &self.error
    }

    #[must_use]
    pub const fn transient(&self) -> bool {
        self.transient
    }
}

impl std::fmt::Display for ModelFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.error.fmt(formatter)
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

fn model_error(error: ClientError) -> NanocodeError {
    let kind = match &error {
        ClientError::Interrupted(_) => return NanocodeError::TurnStopped,
        _ if error.is_context_overflow() => RunFailureKind::ContextWindowExceeded,
        ClientError::Status { status, .. } => RunFailureKind::from_http_status(*status),
        ClientError::Transport(_) | ClientError::IncompleteStream(_) => RunFailureKind::Transport,
        ClientError::Auth(_) | ClientError::SubscriptionAuth(_) | ClientError::PlanAuth(_) => {
            RunFailureKind::Auth
        }
        ClientError::Blocked(_) | ClientError::InvalidRequest(_) => RunFailureKind::RequestRejected,
        ClientError::Decode(_) => RunFailureKind::Provider,
    };
    let overflow = kind == RunFailureKind::ContextWindowExceeded;
    let retryable = error.retryable();
    let transient = error.retryable() || matches!(error, ClientError::IncompleteStream(_));
    assert!(!(overflow && retryable));
    assert!(!matches!(error, ClientError::Interrupted(_)));
    NanocodeError::Response(BackendError(Box::new(ModelFailure {
        error,
        retryable,
        transient,
        kind,
    })))
}

fn refused_media(error: &NanocodeError) -> bool {
    model_failure(error).is_some_and(|failure| {
        matches!(
            &failure.error,
            ClientError::Status { status: 400, body, .. }
                if body.contains("the file or media data is empty, corrupted, or malformed")
        )
    })
}

fn model_failure(error: &NanocodeError) -> Option<&ModelFailure> {
    let NanocodeError::Response(backend) = error else {
        return None;
    };
    backend.as_any().downcast_ref()
}

fn is_context_overflow(error: &NanocodeError) -> bool {
    model_failure(error).is_some_and(|failure| failure.error.is_context_overflow())
}

pub(crate) fn is_rate_limited(error: &NanocodeError) -> bool {
    model_failure(error).is_some_and(|failure| failure.error.failure() == Failure::RateLimited)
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
    mask_images: bool,
    full: Option<String>,
    wrapped: Option<(String, Wrap)>,
    truncated: bool,
}

struct CallBatch<'a> {
    turn: &'a Turn,
    call_index: u64,
    pending: OpenToolCalls<'a>,
    preempt: nanocode_sync::watch::Receiver<u64>,
}

fn finish_reason_error(reason: Option<&str>, called: bool) -> Option<NanocodeError> {
    let reason = reason?;
    match reason.to_ascii_uppercase().as_str() {
        "SAFETY" | "RECITATION" | "PROHIBITED_CONTENT" | "BLOCKLIST" | "SPII" => Some(model_error(
            ClientError::Blocked(format!("response stopped with finish_reason={reason}")),
        )),
        "MALFORMED_FUNCTION_CALL" | "UNEXPECTED_TOOL_CALL" => Some(model_error(
            ClientError::Decode(format!("response stopped with finish_reason={reason}")),
        )),
        "MAX_TOKENS" if !called => Some(model_error(ClientError::Decode(
            "response truncated by MAX_TOKENS without tool calls".to_owned(),
        ))),
        _ => None,
    }
}

struct StreamReply {
    reply: Reply,
    attempts: u32,
    priority: bool,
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

fn refused(reason: &str, recovery_usage: &crate::driver::Usage) -> Value {
    let mut output = json!({"refused": reason});
    if recovery_usage.has_tokens() {
        output["recovery_usage"] = json!(recovery_usage);
    }
    output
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
    inner: &Inner,
    mut request: Request<'_>,
    stream: &mut ModelStream<'_>,
    recovered: Option<&Atom<crate::driver::Usage>>,
) -> std::result::Result<StreamReply, ClientError> {
    let client = &inner.config.client;
    let events = stream.events;
    let mut partial = String::new();
    let mut attempts = 0u32;
    let recover =
        recovered.is_some() && !crate::sim::mutated(crate::sim::Mutation::FinishRecoverySkipped);
    let mut retries = FinishRetries {
        continuation_or_malformed: if recover { client.max_retries() } else { 0 },
        output_limit: if recover { OUTPUT_LIMIT_RETRIES } else { 0 },
    };
    let mut retry_nudge = None;
    loop {
        stream.attempt_base = attempts;
        let (mut reply, used, served_priority) = client
            .stream_contents_gated(
                &request.profile.model,
                request.body(retry_nudge.as_ref()),
                &request.facts(),
                &mut |event| stream.observe(event),
                events.attempt_gate().map(|_| || events.before_attempt()),
            )
            .await?;
        attempts = attempts.saturating_add(used);
        let priority = nanocode_agent_core::ServiceTier::from_fast_mode(request.fast_mode)
            .served(served_priority.map(nanocode_agent_core::ServiceTier::from_fast_mode))
            != nanocode_agent_core::ServiceTier::Standard;
        let Some((recovery, recovered)) = retries.take(&reply).zip(recovered) else {
            prepend_partial(&mut reply.parts, partial);
            return Ok(StreamReply {
                reply,
                attempts,
                priority,
            });
        };
        recovered.update(|total| total.add(&request.profile.model, &reply, priority));
        let mut usage = crate::driver::Usage::default();
        usage.add(&request.profile.model, &reply, priority);
        inner.log_usage(
            stream.call,
            reply_model(&request.profile.model, &reply),
            usage,
        );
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

#[derive(Clone, Copy)]
pub(crate) enum RequestKind<'a> {
    Reply {
        turn_id: &'a str,
        recovered: &'a Atom<crate::driver::Usage>,
    },
    Extra(&'a Content),
    Summary {
        ask: &'a Content,
        spent: &'a Spent,
    },
}

pub(crate) fn prepend(
    parts: &mut [Part],
    header: &nanocode_tool_host::context_steps::ContextStepHeader,
) -> bool {
    for part in parts {
        if let Some(response) = part.function_response.as_mut()
            && let Some(map) = response.response.as_object_mut()
            && let Some(Value::String(body)) = map.values_mut().next()
        {
            *body = header.prefixed(body);
            return true;
        }
    }
    false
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

fn reply_model<'a>(requested: &'a str, reply: &'a Reply) -> &'a str {
    reply
        .model_version
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or(requested)
}

impl crate::driver::Usage {
    fn estimate(&self, requested: &str) -> Option<nanocode_agent_core::EstimatedUsdCost> {
        match &self.charge {
            Some(crate::driver::Charge::Estimated(cost)) => Some(cost.clone()),
            Some(crate::driver::Charge::Unpriced) => None,
            None => GeminiTokens {
                input_tokens: self.input,
                cached_input_tokens: self.cached,
                output_tokens: self.output,
            }
            .estimate_with_priority(requested, self.priority.unwrap_or_default()),
        }
    }

    fn add(&mut self, requested: &str, reply: &Reply, priority: bool) {
        use crate::driver::Charge;
        let tokens = GeminiTokens {
            input_tokens: reply.usage.prompt_token_count,
            cached_input_tokens: reply.usage.cached_content_token_count,
            output_tokens: reply.usage.candidates_token_count + reply.usage.thoughts_token_count,
        };
        let premium = priority.then_some(tokens);
        let model = reply_model(requested, reply);
        let charge = (model != requested).then(|| {
            tokens
                .estimate_with_priority(model, premium.unwrap_or_default())
                .map_or(Charge::Unpriced, Charge::Estimated)
        });
        let call = Self {
            input: tokens.input_tokens,
            cached: tokens.cached_input_tokens,
            output: tokens.output_tokens,
            reasoning: reply.usage.thoughts_token_count,
            total: reply.usage.total_token_count,
            priority: premium,
            charge,
        };
        self.merge(requested, &call);
    }

    const fn has_tokens(&self) -> bool {
        self.input != 0 || self.output != 0 || self.total != 0
    }

    fn merge(&mut self, requested: &str, other: &Self) {
        use crate::driver::Charge;
        if (self.charge.is_some() || other.charge.is_some()) && other.has_tokens() {
            let cost = other.estimate(requested).and_then(|cost| {
                if self.has_tokens() {
                    self.estimate(requested)
                        .map(|prior| prior.saturating_add(cost))
                } else {
                    Some(cost)
                }
            });
            self.charge = Some(cost.map_or(Charge::Unpriced, Charge::Estimated));
        }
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

fn reply_usage(model: &str, reply: &Reply, priority: bool) -> TurnUsage {
    let mut usage = crate::driver::Usage::default();
    usage.add(model, reply, priority);
    reported(model, &usage)
}

fn event_usage(usage: &crate::driver::Usage) -> Value {
    json!({
        "input_tokens": usage.input,
        "input_tokens_details": {
            "cached_tokens": usage.cached,
            "cache_write_tokens": 0,
        },
        "output_tokens": usage.output,
        "output_tokens_details": {"reasoning_tokens": usage.reasoning},
        "total_tokens": usage.total.max(usage.input + usage.output),
    })
}

fn call_billing(model: &str, call: &crate::driver::Usage) -> ModelCallBilling {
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

fn reported(model: &str, usage: &crate::driver::Usage) -> TurnUsage {
    let has_usage = usage.has_tokens();
    let estimated_cost = (has_usage && !crate::sim::mutated(crate::sim::Mutation::CostDropped))
        .then(|| usage.estimate(model))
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
        recovery_usage: crate::driver::Usage,
    },
    Preempted {
        recovery_usage: crate::driver::Usage,
    },
}

pub(crate) struct CallMetadata {
    priority: bool,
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

impl Turn {
    pub(crate) fn spend(&self, total: &crate::driver::Usage) {
        self.recovered.set(crate::driver::Usage::default());
        self.spent.set(total.clone());
    }

    pub(crate) fn stopped_usage(&self, model: &str) -> Option<TurnUsage> {
        let mut usage = (*self.spent.get()).clone();
        usage.merge(model, &self.recovered.get());
        usage.has_tokens().then(|| reported(model, &usage))
    }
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

    pub(crate) fn calling(&self) -> bool {
        matches!(self.phase(), Phase::Calls)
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

    pub(crate) fn close_calls(&mut self, settled: impl IntoIterator<Item = Option<Part>>) {
        if !matches!(self.phase(), Phase::Calls) {
            return;
        }
        let Some(last) = self.contents.last() else {
            return;
        };
        let calls = last.calls().cloned().collect::<Vec<_>>();
        let mut responses = std::mem::take(&mut self.progress.responses);
        let mut settled = settled.into_iter();
        for call in calls.iter().skip(responses.len()) {
            responses.push(
                settled
                    .next()
                    .flatten()
                    .filter(|_| {
                        !crate::sim::mutated(crate::sim::Mutation::FactsQueuedResultIgnored)
                    })
                    .unwrap_or_else(|| response(call, "error", INTERRUPTED.to_owned())),
            );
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

    fn rendered_contents(&self, state: &State, pin: &Pinned) -> Arc<Vec<Content>> {
        let profile = self.profile.get();
        let contents = match profile.gemini {
            true => crate::clearing::clear_contents(&state.contents, pin.template.clearing),
            false => Arc::clone(&state.contents),
        };
        assert!(contents.len() == state.contents.len());
        assert!(profile.gemini || Arc::ptr_eq(&contents, &state.contents));
        if !self.config.session_context.settings.exact_instructions {
            return contents;
        }
        let mut contents = contents;
        for content in Arc::make_mut(&mut contents) {
            if content.role != "user" || !content.parts.iter().any(|part| part.text.is_some()) {
                continue;
            }
            for part in content.parts_mut() {
                if let Some(text) = part.text.as_deref().and_then(prompts::request_text) {
                    part.text = Some(text.to_owned());
                }
            }
        }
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
        let contents = self.rendered_contents(state, &self.pinned.get());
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
        let pinned = self.pinned.get();
        let replaced = self.replaced_pin.get();
        let pin = match kind {
            RequestKind::Summary { .. }
                if !crate::sim::mutated(crate::sim::Mutation::SummaryUsesLivePin) =>
            {
                Option::as_ref(&replaced).unwrap_or(&pinned)
            }
            _ => &pinned,
        };
        if matches!(kind, RequestKind::Reply { .. }) {
            self.replaced_pin.set(None);
        }
        let contents = crate::images::inline_contents(&config.images, contents).await?;
        let extra = match kind {
            RequestKind::Reply { .. } => None,
            RequestKind::Extra(content) | RequestKind::Summary { ask: content, .. } => {
                Some(crate::images::inline_content(&config.images, content).await?)
            }
        };
        let carried_results = match kind {
            RequestKind::Reply { turn_id, .. } => {
                intact_tool_results(&contents, turn_id, call.saturating_sub(1))
            }
            RequestKind::Extra(_) | RequestKind::Summary { .. } => Vec::new(),
        };
        let published = matches!(kind, RequestKind::Reply { .. });
        let request = Request {
            contents,
            extra: extra.as_ref(),
            prefix: &pin.prefix,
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
        if published {
            let context_window = (!crate::sim::mutated(
                crate::sim::Mutation::ModelCallContextWindowMissing,
            ))
            .then(|| nanocode_types::events::ModelCallContextWindow {
                tokens: profile.context_window,
                auto_compact_token_limit: self.compaction_trigger(),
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
        }
        let span = if crate::sim::mutated(crate::sim::Mutation::ModelCallSpanMissing) {
            Span::none()
        } else {
            model_call_span(
                &config.session,
                call,
                &profile.model,
                "standard",
                &effort_label,
                request.contents.len() + usize::from(extra.is_some()),
            )
        };
        let started = nanocode_platform::now();
        let mut stream = ModelStream {
            call,
            model: &profile.model,
            output,
            spent: match kind {
                RequestKind::Summary { spent, .. } => Some(spent),
                _ => None,
            },
            events,
            started,
            attempt_base: 0,
            attempt_started_ns: None,
            send_ns: None,
            response_headers_ns: None,
            first_event: None,
            first_output: None,
            text_open: false,
            reasoning_started: false,
            withheld_input: WithheldToolInput::since(started),
        };
        let recovered = match kind {
            RequestKind::Reply { recovered, .. } => Some(recovered),
            _ => None,
        };
        let fast_mode = request.fast_mode;
        let reply = nanocode_sync::select! {
            () = steered(preempt) => {
                let duration_ns = elapsed_ns(started);
                span.record("status", "cancelled");
                span.record("otel.status_code", "ERROR");
                span.record("duration_ns", duration_ns);
                if published {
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
                }
                return Ok(RequestOutcome::Preempted);
            }
            reply = stream_reply(self, request, &mut stream, recovered)
                .instrument(span.clone()) => reply,
        };
        let StreamReply {
            reply,
            attempts,
            priority,
        } = match reply {
            Ok(reply) => reply,
            Err(error) => {
                if let RequestKind::Summary { spent, .. } = kind {
                    spent.ended(&error);
                }
                let duration_ns = elapsed_ns(started);
                let status = if matches!(error, ClientError::Interrupted(_)) {
                    "cancelled"
                } else {
                    "failed"
                };
                span.record("status", status);
                span.record("otel.status_code", "ERROR");
                span.record("duration_ns", duration_ns);
                if published {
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
                }
                if events.attempt_gate().is_some_and(|gate| gate.blocked()) {
                    return Err(NanocodeError::InvalidAttemptState {
                        detail: "host did not admit the attempt",
                    });
                }
                return Err(model_error(error));
            }
        };
        stream.end_text();
        let mut usage = crate::driver::Usage::default();
        usage.add(&profile.model, &reply, priority);
        let recovery_usage = recovered
            .map(|usage| (*usage.get()).clone())
            .unwrap_or_default();
        let mut spent = recovery_usage.clone();
        spent.merge(&profile.model, &usage);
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
            "billing": call_billing(&profile.model, &spent),
            "attempt": reported_attempt,
            "connection_generation": 0,
            "status": finish_status,
            "duration_ns": duration_ns,
            "time_to_first_event_ns": first_event_ns,
            "time_to_first_output_ns": stream.first_output,
            "tool_calls": tool_calls,
            "usage": event_usage(&usage),
        });
        if let Some(object) = completed.as_object_mut() {
            if !matches!(kind, RequestKind::Reply { .. }) {
                object.insert("outside_turn_usage".to_owned(), Value::Bool(true));
            }
            if recovery_usage.has_tokens() {
                object.insert("recovery_usage".to_owned(), event_usage(&recovery_usage));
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
            if let Some(reported_model) = reply.model_version.as_deref().filter(|name| {
                !name.trim().is_empty()
                    && !crate::sim::mutated(crate::sim::Mutation::ReportedModelDropped)
            }) {
                object.insert("reported_model".to_owned(), json!(reported_model));
            }
            if !carried_results.is_empty() {
                object.insert("tool_results".to_owned(), json!(carried_results));
            }
        }
        if published {
            emit(events, AgentEventKind::ModelCallCompleted, completed);
        }
        self.log_usage(call, reply_model(&profile.model, &reply), usage);
        if let RequestKind::Summary { spent, .. } = kind {
            spent.reply(&profile.model, &reply, priority);
        }
        Ok(RequestOutcome::Reply(
            reply,
            CallMetadata {
                priority,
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

    pub(crate) async fn write_transcript(&self, state: &State) {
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
        ask: &Content,
        events: &AgentEventPublisher,
        spent: &Spent,
    ) -> Result<Reply> {
        let output_tokens = self.profile.get().compaction_output_tokens;
        let pinned = self.pinned.get();
        let replaced = self.replaced_pin.get();
        let mut contents =
            self.rendered_contents(state, Option::as_ref(&replaced).unwrap_or(&pinned));
        let mut call = state.calls;
        let mut cleared_all = false;
        loop {
            let reply = self
                .request_contents(
                    Arc::clone(&contents),
                    state,
                    RequestKind::Summary { ask, spent },
                    output_tokens,
                    call,
                    Output::Withheld,
                    events,
                    None,
                )
                .await;
            match reply {
                Ok(RequestOutcome::Reply(reply, _)) => return Ok(reply),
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

    pub(crate) async fn summarize(
        &self,
        state: &State,
        focus: Option<&str>,
        events: &AgentEventPublisher,
        spent: &Spent,
    ) -> Result<Summarized> {
        self.before_compaction(state).await;
        let prompt = match focus {
            Some(text) => format!("{}\n\n## Compact Instructions\n{text}", prompts::COMPACTION),
            None => prompts::COMPACTION.to_owned(),
        };
        let ask = Content::user(vec![Part::text(prompt)]);
        let reply = self.compact_reply(state, &ask, events, spent).await?;
        if let Some(error) = finish_reason_error(reply.finish_reason.as_deref(), false) {
            return Err(error);
        }
        let has_tool_call = reply.parts.iter().any(|part| part.function_call.is_some());
        let summary = visible(&reply.parts);
        if (has_tool_call || summary.trim().is_empty())
            && !crate::sim::mutated(crate::sim::Mutation::EmptySummaryInstalled)
        {
            return Err(NanocodeError::InvalidRequest(
                "Antigravity compaction returned an empty or tool-calling reply".into(),
            ));
        }
        let keep = self.profile.get().max_user_requests;
        let text = prompts::context_summary(
            &local_timestamp(Self::now()),
            &state.requests[state.requests.len().saturating_sub(keep)..],
            summary.trim(),
            self.config.logs.is_some(),
        );
        Ok(Summarized { text, summary })
    }

    pub(crate) fn compacted(
        &self,
        state: &mut State,
        next: State,
        staged: Option<&nanocode_agent_core::backend::StagedToolDescription>,
    ) {
        *state = next;
        self.restore_pin(state);
        self.save(state);
        if let Some(staged) = staged {
            self.config
                .nano
                .runtime
                .commit_compaction_mcp_description(&self.config.session, staged);
        }
    }

    pub(crate) fn estimated_input(&self, state: &State) -> u64 {
        let pinned = state.pinned_template.as_ref();
        let prefix = pinned.map_or(0, |template| {
            template
                .declarations
                .iter()
                .chain([&template.system])
                .map(|text| crate::clearing::estimate_text_tokens(text))
                .sum()
        });
        crate::clearing::estimate_tokens(&state.contents).saturating_add(prefix)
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
                body: nanocode_tool_host::__private::python_only_refusal(
                    name,
                    &self.config.session_context.settings,
                )
                .unwrap_or_else(|| {
                    format!("Encountered error in tool validation: tool {name:?} not found")
                }),
                parts: Vec::new(),
                mask_images: false,
                full: None,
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
                    mask_images: output.mask_images,
                    full: output.full,
                    wrapped: None,
                    truncated: output.truncated,
                };
            }
            Err(output) if own_format => {
                return Ran {
                    key: "error",
                    body: output.text,
                    parts: output.parts,
                    mask_images: output.mask_images,
                    full: output.full,
                    wrapped: None,
                    truncated: output.truncated,
                };
            }
            Ok(output) => (
                "output",
                output,
                match created {
                    Some(start) => Wrap::new(with_header(start, Self::now(), ""), true),
                    None => Wrap::external(true),
                },
            ),
            Err(output) => ("error", output, Wrap::external(false)),
        };
        let (rendered, cut_by_wrap) = wrap.render_checked(&output.text);
        Ran {
            key,
            body: rendered,
            parts: output.parts,
            mask_images: output.mask_images,
            full: output.full,
            wrapped: Some((output.text, wrap)),
            truncated: output.truncated || cut_by_wrap,
        }
    }

    pub(crate) fn formatted(
        &self,
        name: &str,
        key: &'static str,
        mut body: String,
    ) -> (&'static str, String, bool) {
        let nano = &self.config.nano;
        if nano.is_code_mode(name) || nano.is_builtin(name) {
            return (key, body, false);
        }
        nanocode_tool_host::image::omit_image_data_from_text(&mut body);
        let (rendered, truncated) = Wrap::external(key == "output").render_checked(&body);
        (key, rendered, truncated)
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
        state.push(Content::user(parts));
        state.progress = Progress {
            instruction_revision: prompt.instruction_revision(),
            words_before_tools: prompt.words_before_tools().map(str::to_owned),
            ..Progress::default()
        };
        state.operation = self.config.durable.as_ref().map(|_| id.to_owned());
        Ok(())
    }

    async fn ask_instructions(&self, state: &mut State, turn: &Turn) -> Result<()> {
        let opened = self.compactor.instructions();
        let stopped = async {
            nanocode_sync::select! {
                () = turn.cancel.wait() => {}
                () = turn.stop.wait() => {}
            }
        };
        self.compactor.ask_instructions(stopped).await?;
        if state.contents.is_empty()
            && self.compactor.instructions() != opened
            && !crate::sim::mutated(crate::sim::Mutation::UnsentPromptKept)
            && let Some(pinned) = &mut state.pinned_template
        {
            pinned.system = self.live_template().system;
            self.restore_pin(state);
        }
        Ok(())
    }

    async fn tell_instructions(&self, state: &mut State) -> Result<()> {
        if self.config.transient {
            return Ok(());
        }
        let told = latest_drift_notice(&state.contents).filter(|_| {
            !crate::sim::mutated(crate::sim::Mutation::DriftNoticeRepeats)
                && !crate::sim::mutated(crate::sim::Mutation::ReopenRepeatsContext)
        });
        let changed = nanocode_agent_core::instructions_changed(
            (
                &self.pinned.get().template.system,
                &self.live_template().system,
            ),
            self.compactor.instructions().as_deref(),
            told,
        );
        if let Some(changed) = changed {
            state.step += 1;
            state.push(Content::user(vec![Part::text(system_message(&changed))]));
            self.persist(state).await?;
        }
        Ok(())
    }

    pub(crate) async fn turn(
        self: &Arc<Self>,
        mut state: State,
        prompt: &Prompt,
        turn: &Turn,
        id: &str,
    ) -> Result<TurnResult> {
        let events = &turn.events;
        self.notice(events);
        let mut recovering = state.operation.as_deref() == Some(id);
        if !recovering {
            self.ask_instructions(&mut state, turn).await?;
            self.compactor
                .turn_started(id, crate::compaction::items(&state.contents));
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
            match self.rounds(&mut state, turn, recovering).await {
                Err(NanocodeError::InvalidAttemptState { .. })
                    if turn.events.attempt_finished() =>
                {
                    turn.accepting.store(false, Ordering::SeqCst);
                    self.close_after_tools(&mut state, turn, true).await?;
                    break;
                }
                result => result?,
            }
            recovering = false;
            if self.end_when_read(turn).await? {
                break;
            }
        }
        self.finish_execution(&mut state);
        self.save(&state);
        self.write_transcript(&state).await;
        let model = self.profile.get().model.clone();
        Ok(TurnResult {
            request_id: Some(id.to_owned()),
            turn_id: Some(id.to_owned()),
            final_message: state.progress.message.clone(),
            usage: Some(reported(&model, &state.progress.usage)),
            boundary: None,
        })
    }

    pub(crate) async fn repin(
        &self,
        state: &mut State,
    ) -> Result<Option<nanocode_agent_core::backend::StagedToolDescription>> {
        let candidate = self
            .config
            .nano
            .runtime
            .compaction_model_specs(&self.config.session, self.config.transient)
            .await
            .map_err(NanocodeError::InvalidRequest)?;
        if !crate::sim::mutated(crate::sim::Mutation::CompactionKeepsPin) {
            let catalog = crate::nanotools::NanoTools::from_specs(
                candidate.specs,
                self.profile.get().claude_read_file,
                self.config.session_context.settings.shell_commands,
            );
            let live = self.live_template();
            state.pinned_template = Some(crate::fold::PinnedTemplate {
                host_binding: candidate
                    .staged
                    .clone()
                    .or_else(|| self.pinned.get().template.host_binding.clone()),
                system: live.system,
                declarations: catalog.declarations,
                settings: live.settings,
                clearing: live.clearing,
            });
        }
        Ok(candidate.staged)
    }

    pub(crate) async fn commit_compaction(
        &self,
        state: &State,
        turn: Option<(&Turn, CutStep)>,
        turns: Vec<TailTurn>,
    ) -> Result<()> {
        let Some((turn, step)) = turn else {
            return self.commit_idle_compaction(state, turns).await;
        };
        let id = turn.id.as_str();
        let Some(owner) = &self.config.durable else {
            return Ok(());
        };
        let refused = json!({"refused": "context overflow"});
        if self.facts_only() {
            if matches!(step, CutStep::Overflow) {
                owner
                    .complete_step(
                        id.to_owned(),
                        format!("model-{}", state.progress.calls),
                        &refused,
                    )
                    .await
                    .map_err(agent_error)?;
            }
            return self.fact_compacted(id, state, true, turns).await;
        }
        let failure = matches!(step, CutStep::Overflow)
            .then(|| EncodedPayload::encode(&refused).map_err(agent_error))
            .transpose()?;
        self.write(state, |continuation| {
            let writes = if let Some(output) = failure {
                vec![
                    OwnerWrite::CompleteStep {
                        step_id: format!("model-{}", state.progress.calls),
                        output,
                    },
                    OwnerWrite::Advance { continuation },
                ]
            } else if matches!(step, CutStep::Pending)
                && !crate::sim::mutated(crate::sim::Mutation::CompactionAdvancesOnResume)
            {
                vec![OwnerWrite::ReplacePendingContinuation {
                    step_id: format!("model-{}", state.progress.calls + 1),
                    continuation,
                }]
            } else {
                vec![OwnerWrite::Advance { continuation }]
            };
            owner.commit_writes(id.to_owned(), writes)
        })
        .await?
        .map_err(agent_error)?;
        self.derive_compacted(id, state, true, turns).await;
        Ok(())
    }

    async fn commit_idle_compaction(&self, state: &State, turns: Vec<TailTurn>) -> Result<()> {
        let id = crate::compaction::idle_id();
        self.no_unfinished_turn().await?;
        if self.facts_only() {
            return self.fact_compacted(&id, state, false, turns).await;
        }
        let Some(owner) = &self.config.durable else {
            return Ok(());
        };
        self.write(state, |payload| owner.commit_checkpoint(payload))
            .await?
            .map_err(agent_error)?;
        self.derive_compacted(&id, state, false, turns).await;
        Ok(())
    }

    async fn derive_compacted(&self, id: &str, state: &State, within: bool, turns: Vec<TailTurn>) {
        if let Err(error) = self.fact_compacted(id, state, within, turns).await {
            nanocode_trace::warn!(%error, "Antigravity derivative fact write failed");
        }
    }

    async fn cut_step(&self, state: &State, turn: &Turn) -> Result<Option<CutStep>> {
        if !self.facts_only()
            && turn.pending
            && let Some(session) = &self.config.keep
        {
            let operation = session
                .operation(turn.id.clone())
                .await
                .map_err(agent_error)?;
            if let Some(step) = operation
                .as_ref()
                .and_then(|op| op.steps.get(&format!("model-{}", state.progress.calls + 1)))
            {
                return Ok(match step.status {
                    nanocode_durability::StepStatus::Completed(_) => None,
                    nanocode_durability::StepStatus::EffectPending => Some(CutStep::Pending),
                });
            }
        }
        Ok(Some(CutStep::Clear))
    }

    async fn rounds(
        self: &Arc<Self>,
        state: &mut State,
        turn: &Turn,
        mut recovering: bool,
    ) -> Result<()> {
        let auto_compact = self.config.session_context.settings.auto_compact != Some(false);
        let mut round = Round::default();
        let mut resumed = recovering;
        let subagent = self.config.lineage.origin == nanocode_agent_core::Origin::Subagent;
        let releases = self.config.host_reinvokes_root && !subagent;
        let holds = self.config.host_reinvokes_root && subagent;
        loop {
            let answered = recovering
                && matches!(state.phase(), Phase::Answered)
                && turn.steers.get().is_empty();
            let (batched, ends) = match state.phase() {
                Phase::Calls => (true, self.calls(state, turn, recovering).await?),
                Phase::Answered if answered && !holds => return Ok(()),
                Phase::Answered | Phase::Request => (false, Self::ends_after_tools(state, turn)),
            };
            if ends {
                self.close_after_tools(state, turn, batched).await?;
                return Ok(());
            }
            recovering = false;
            let advance = !resumed;
            resumed = false;
            if !answered {
                if let Some(step) = self.cut_step(state, turn).await? {
                    self.compact_at_boundary(state, turn, step, &mut round)
                        .await?;
                }
                if state.progress.calls == 0
                    && !crate::sim::mutated(crate::sim::Mutation::TurnUnchecked)
                {
                    self.tell_instructions(state).await?;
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
                        if auto_compact
                            && is_context_overflow(&error)
                            && !state.contents.is_empty()
                            && !crate::sim::mutated(
                                crate::sim::Mutation::OverflowCompactionSkipped,
                            ) =>
                    {
                        if !self.compact_refused(state, turn, &mut round).await? {
                            return Err(error);
                        }
                        self.reply(state, turn, false).await?
                    }
                    Err(error) => return Err(error),
                };
                if !matches!(outcome, ReplyOutcome::Preempted) {
                    round.accepted();
                }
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
            if Self::ends_after_tools(state, turn) {
                self.close_after_tools(state, turn, false).await?;
                return Ok(());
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
        let begun = match advance && !self.facts_only() {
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
        let recovery_usage = output
            .get("recovery_usage")
            .map(|usage| serde_json::from_value(usage.clone()))
            .transpose()
            .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))?
            .unwrap_or_default();
        if output.get("refused").is_some() {
            return Ok(Replayed::Preempted { recovery_usage });
        }
        let parts = serde_json::from_value(output["parts"].clone())
            .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))?;
        let usage = serde_json::from_value(output["usage"].clone())
            .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))?;
        let priority = output
            .get("priority")
            .and_then(Value::as_bool)
            .unwrap_or_default();
        Ok(Replayed::Reply {
            reply: Reply {
                parts,
                usage,
                model_version: output["reported_model"].as_str().map(str::to_owned),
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
            if !binds.is_empty() && !only_bound {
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
        let facts_only = self.facts_only();
        if !facts_only {
            self.bind_steers(turn, &binds, index).await?;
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
        if facts_only {
            Self::report_steers(turn, &binds);
        }
        let (reply, priority, recovery_usage, metadata) = match replayed {
            Replayed::Preempted { recovery_usage } => {
                let model = &self.profile.get().model;
                state.progress.usage.merge(model, &recovery_usage);
                turn.spend(&state.progress.usage);
                state.calls += 1;
                state.progress.calls = index;
                return Ok(ReplyOutcome::Preempted);
            }
            Replayed::Reply {
                reply,
                priority,
                recovery_usage,
            } => (reply, priority, recovery_usage, None),
            Replayed::None => {
                let max_output_tokens = self.profile.get().max_output_tokens;
                let every_steer = self.config.steer_preempts_model
                    && !crate::sim::mutated(crate::sim::Mutation::ModelSteerWaits);
                let mut preempt = Some({
                    let mut receiver = if every_steer {
                        turn.preempt.subscribe()
                    } else {
                        turn.cut.subscribe()
                    };
                    if turn
                        .steers
                        .get()
                        .iter()
                        .any(|steer| every_steer || steer.cuts)
                    {
                        receiver.mark_changed();
                    }
                    receiver
                });
                let outcome = self
                    .request(
                        state,
                        RequestKind::Reply {
                            turn_id: &turn.id,
                            recovered: &turn.recovered,
                        },
                        max_output_tokens,
                        call_index,
                        Output::Published,
                        events,
                        preempt.as_mut(),
                    )
                    .await;
                let recovery_usage = (*turn.recovered.get()).clone();
                if !matches!(outcome, Ok(RequestOutcome::Reply(..))) {
                    let model = &self.profile.get().model;
                    state.progress.usage.merge(model, &recovery_usage);
                    turn.spend(&state.progress.usage);
                }
                match outcome {
                    Err(error @ NanocodeError::InvalidAttemptState { .. })
                        if events.attempt_finished() =>
                    {
                        let output = refused("host finished before dispatch", &recovery_usage);
                        self.finish_model(state, &step, &output).await?;
                        return Err(error);
                    }
                    Err(error) => return Err(error),
                    Ok(RequestOutcome::Reply(reply, meta)) => {
                        (reply, meta.priority, recovery_usage, Some(meta))
                    }
                    Ok(RequestOutcome::Preempted) => {
                        state.calls += 1;
                        state.progress.calls = index;
                        let output = refused("a steer preempted this model call", &recovery_usage);
                        self.finish_model(state, &step, &output).await?;
                        return Ok(ReplyOutcome::Preempted);
                    }
                }
            }
        };
        state.calls += 1;
        state.progress.calls = index;
        let requested = self.profile.get();
        let mut call_usage = recovery_usage.clone();
        call_usage.add(&requested.model, &reply, priority);
        let output_tokens = call_usage.output;
        state.progress.usage.merge(&requested.model, &call_usage);
        turn.spend(&state.progress.usage);
        let call_cost =
            (self.fast_mode() || call_usage.priority.is_some() || call_usage.charge.is_some())
                .then(|| {
                    reported(&requested.model, &call_usage)
                        .estimated_cost()
                        .map(|cost| cost.amount())
                })
                .flatten();
        state.prompt_tokens = reply.usage.prompt_token_count;
        state.step += 1;
        let parts = normalize(reply.parts, self.profile.get().skip_signature);
        let called = has_calls(&parts);
        if let Some(error) = finish_reason_error(reply.finish_reason.as_deref(), called) {
            return Err(error);
        }
        let message = visible(&parts);
        if !message.trim().is_empty() {
            state.progress.words_before_tools = None;
            state.progress.refuse_before_words = None;
        } else if called {
            state.progress.refuse_before_words = state.progress.words_before_tools.take();
        }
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
            let counters = crate::fold::Counters {
                call_cost,
                reported_model: reply.model_version.clone(),
                step: state.step,
                calls: state.calls,
                executions: state.executions,
                streak: state.streak,
                prompt_tokens: state.prompt_tokens,
                context_step: state.context_step,
                settings_sent: state.settings_sent,
                usage: state.progress.usage.clone(),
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
        if let Some(model) = reply.model_version {
            output["reported_model"] = Value::String(model);
        }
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

    async fn resolve_call(
        &self,
        batch: &mut CallBatch<'_>,
        call: &FunctionCall,
        context: ToolContext<'_>,
        recover: bool,
    ) -> Result<Ran> {
        let mut allow_intended = false;
        if recover {
            match self.config.nano.recover(&call.name, context).await {
                RecoveredCall::Found(recovered) => {
                    let (key, output) = match recovered {
                        Ok(output) => ("output", output),
                        Err(output) => ("error", output),
                    };
                    let (key, body, truncated) = self.formatted(&call.name, key, output.text);
                    return Ok(Ran {
                        key,
                        body,
                        parts: output.parts,
                        mask_images: output.mask_images,
                        full: output.full,
                        wrapped: None,
                        truncated: output.truncated || truncated,
                    });
                }
                RecoveredCall::Unknown => {
                    return Ok(Ran {
                        key: "error",
                        body: MOVED.to_owned(),
                        parts: Vec::new(),
                        mask_images: false,
                        full: None,
                        wrapped: None,
                        truncated: false,
                    });
                }
                RecoveredCall::Unsent => allow_intended = true,
            }
        }
        self.dispatch_call(batch, call, context, allow_intended)
            .await
    }

    async fn dispatch_call(
        &self,
        batch: &mut CallBatch<'_>,
        call: &FunctionCall,
        context: ToolContext<'_>,
        allow_intended: bool,
    ) -> Result<Ran> {
        let turn = batch.turn;
        let events = &turn.events;
        let call_id = context.call_id();
        batch.pending.start(call_id, &call.name, None);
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
        let preempt = &mut batch.preempt;
        preempt.mark_changed();
        let mut preempted = false;
        loop {
            let due = turn
                .steers
                .get()
                .iter()
                .filter_map(|steer| steer.due)
                .min()
                .filter(|_| !preempted);
            let expired = async {
                match due {
                    Some(at) => nanocode_platform::sleep_until(at).await,
                    None => std::future::pending().await,
                }
            };
            nanocode_sync::select! {
                ran = &mut execution => return Ok(ran),
                changed = preempt.changed() => {
                    if changed.is_err() {
                        return Ok(execution.await);
                    }
                }
                () = expired => {}
            }
            let now = nanocode_platform::now();
            let steers = turn.steers.get();
            if !preempted
                && steers.iter().any(|steer| {
                    steer.due.is_some_and(|at| at <= now)
                        || crate::sim::mutated(crate::sim::Mutation::SteerPreemptsCell)
                })
            {
                preempted = true;
                self.config.nano.preempt_turn().await;
            }
        }
    }

    async fn calls(&self, state: &mut State, turn: &Turn, recovering: bool) -> Result<bool> {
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
        let mut batch = CallBatch {
            turn,
            call_index,
            pending: OpenToolCalls::new(events),
            preempt: turn.preempt.subscribe(),
        };
        batch.preempt.mark_unchanged();
        for (index, call) in calls.iter().enumerate().skip(start) {
            state.step += 1;
            let call_id = ids[index].clone();
            let recover = recovering && (index == start || self.facts_only());
            let settled = match recover {
                true => self.settled_result(&call_id).await?,
                false => None,
            };
            let unstarted =
                recover && settled.is_none() && self.undispatched(&call_id, &call.name).await?;
            let context = self.context(&call_id, turn, state.progress.instruction_revision);
            let started = nanocode_platform::now();
            let mut ran = match settled {
                Some(settled) if settled.raw && self.facts_only() => {
                    let (key, body, truncated) =
                        self.formatted(&call.name, settled.key, settled.body);
                    Ran {
                        key,
                        body,
                        parts: settled.parts,
                        mask_images: call.name == nanocode_tool_host::code_mode::PYTHON_TOOL_NAME,
                        full: None,
                        wrapped: None,
                        truncated,
                    }
                }
                Some(settled) => Ran {
                    key: settled.key,
                    body: settled.body,
                    parts: settled.parts,
                    mask_images: call.name == nanocode_tool_host::code_mode::PYTHON_TOOL_NAME,
                    full: None,
                    wrapped: None,
                    truncated: false,
                },
                None if state.progress.refuse_before_words.is_some() => {
                    let notice = state
                        .progress
                        .refuse_before_words
                        .clone()
                        .unwrap_or_default();
                    batch.pending.start(&call_id, &call.name, None);
                    emit(
                        events,
                        AgentEventKind::ToolCall,
                        json!({
                            "call_id": call_id,
                            "tool": call.name,
                            "arguments": call.args,
                            "model_call_index": call_index,
                        }),
                    );
                    Ran {
                        key: "error",
                        body: notice,
                        parts: Vec::new(),
                        mask_images: false,
                        full: None,
                        wrapped: None,
                        truncated: false,
                    }
                }
                None => {
                    self.resolve_call(&mut batch, call, context, recover && !unstarted)
                        .await?
                }
            };
            let duration_ns =
                u64::try_from(nanocode_platform::elapsed(started).as_nanos()).unwrap_or(u64::MAX);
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
            let full = ran.full.as_ref().or_else(|| {
                ran.wrapped
                    .as_ref()
                    .filter(|_| ran.truncated)
                    .map(|(text, _)| text)
            });
            let mut event = json!({
                "call_id": call_id,
                "tool": call.name,
                "result": crate::record::event_result(
                    full.unwrap_or(&ran.body),
                    &ran.parts,
                    ran.mask_images,
                ),
                "status": if ran.key == "error" { "failed" } else { "completed" },
                "duration_ns": duration_ns,
            });
            if ran.truncated
                && full.is_none()
                && let Some(object) = event.as_object_mut()
            {
                object.insert("truncated".to_owned(), Value::Bool(true));
            }
            if state.progress.refuse_before_words.is_some()
                && let Some(object) = event.as_object_mut()
            {
                object.insert("refused_before_words".to_owned(), Value::Bool(true));
            }
            batch.pending.complete(&call_id);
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
        state.progress.refuse_before_words = None;
        let ends = Self::ends_after_tools(state, turn);
        let mut responses = std::mem::take(&mut state.progress.responses);
        if !ends || crate::sim::mutated(crate::sim::Mutation::EndAfterToolsReminds) {
            for notice in self.config.nano.notices(false).await.notices {
                state.step += 1;
                if let Some(last) = responses.last_mut() {
                    append(last, &notice);
                }
            }
            self.remind(state, &calls, &mut responses);
        }
        let header = nanocode_tool_host::context_steps::for_session(
            &self.config.session_context.settings,
            state.context_step,
            state.prompt_tokens,
            self.profile.get().context_window,
        )
        .filter(|header| prepend(&mut responses, header));
        let content = Content::user(responses);
        if let Some(header) = header {
            let step = header.step;
            self.fact_context_result(id, &content, header).await?;
            state.context_step = step;
        }
        state.push(content);
        self.persist(state).await?;
        Ok(ends)
    }

    fn reminds(&self) -> bool {
        !self.config.session_context.settings.exact_instructions
            && !self.config.nano.has_code_mode()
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
            .map_err(model_error)?;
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
        Ok(SideAnswer::new(
            text,
            Some(reply_usage(&model, &reply, meta.priority)),
        ))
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

fn latest_drift_notice(contents: &[Content]) -> Option<&str> {
    let changed = nanocode_agent_core::INSTRUCTIONS_CHANGED;
    let marked = system_message(changed);
    let (open, close) = marked.split_once(changed)?;
    contents
        .iter()
        .rev()
        .flat_map(|content| content.parts.iter().rev())
        .filter_map(|part| {
            part.text
                .as_deref()?
                .strip_prefix(open)?
                .strip_suffix(close)
        })
        .find(|notice| notice.starts_with(changed))
}

#[cfg(test)]
#[test]
fn stream_signals_its_start_empty_thought_and_withheld_arguments() {
    use nanocode_backend_antigravity_client::{
        Auth, BodyFacts, Client, ContentsBody, Endpoint, Route,
    };
    use nanocode_http::layer::{BoxFuture, Error, Request, Response, Sender};
    use nanocode_sync::{FutureExt as _, Signal, stream};

    struct Sse(&'static str, Arc<Signal>);

    impl Sender for Sse {
        fn send(&self, _: Request) -> BoxFuture<'_, std::result::Result<Response, Error>> {
            Box::pin(async move {
                let split = self.0.find("\n\n").unwrap() + 2;
                let (metadata, thought) = self.0.split_at(split);
                let observed = Arc::clone(&self.1);
                let chunks = std::iter::once(Ok(metadata.as_bytes().to_vec())).chain(
                    std::iter::once_with(move || {
                        assert!(observed.is_fired(), "response started before thought data");
                        Ok(thought.as_bytes().to_vec())
                    }),
                );
                Ok(Response::new(
                    nanocode_http::StatusCode::OK,
                    Default::default(),
                    Box::pin(stream::iter(chunks)),
                ))
            })
        }
    }

    let plan = concat!(
        "data: {\"event_type\":\"interaction.start\"}\n\n",
        "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"thought\"}}\n\n",
        "data: {\"event_type\":\"step.stop\",\"index\":0}\n\n",
        "data: {\"event_type\":\"step.start\",\"index\":1,\"step\":{\"type\":\"function_call\",\"id\":\"call\",\"name\":\"probe\"}}\n\n",
        "data: {\"event_type\":\"step.delta\",\"index\":1,\"delta\":{\"type\":\"arguments_delta\",\"arguments\":\"{\"}}\n\n",
        "data: {\"event_type\":\"step.delta\",\"index\":1,\"delta\":{\"type\":\"arguments_delta\",\"arguments\":\"}\"}}\n\n",
        "data: {\"event_type\":\"step.stop\",\"index\":1}\n\n",
        "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"status\":\"completed\"}}\n\n",
    );
    let gemini = concat!(
        "data: {\"modelVersion\":\"gemini\"}\n\n",
        "data: {\"candidates\":[{\"content\":{\"parts\":[{\"thought\":true},{\"thought\":true}]},\"finishReason\":\"STOP\"}]}\n\n",
    );
    for (route, body, withheld_calls) in [
        (Route::GoogleAiPlan, plan, 1),
        (Route::GeminiApi, gemini, 0),
    ] {
        let endpoint = Endpoint {
            base_url: "https://example.invalid".into(),
            auth: Auth::None,
            user_agent: route.user_agent().into(),
            route,
            notice: None,
        };
        let observed = Arc::new(Signal::new());
        let client = Client::new(endpoint, Arc::new(Sse(body, Arc::clone(&observed))));
        let (events, mut rx) = AgentEventPublisher::channel("turn");
        let mut stream = ModelStream {
            call: 1,
            model: "gemini",
            output: Output::Published,
            spent: None,
            events: &events,
            started: nanocode_platform::now(),
            attempt_base: 0,
            attempt_started_ns: None,
            send_ns: None,
            response_headers_ns: None,
            first_event: None,
            first_output: None,
            text_open: false,
            reasoning_started: false,
            withheld_input: WithheldToolInput::since(
                nanocode_platform::now() - WithheldToolInput::INTERVAL,
            ),
        };
        let mut first = None;
        client
            .stream_contents_events(
                "gemini",
                ContentsBody::new(Arc::default(), None, "]}".into()),
                &BodyFacts::default(),
                &mut |event| {
                    let headers = matches!(event, StreamEvent::ResponseHeaders { .. });
                    let started = matches!(event, StreamEvent::ResponseStarted);
                    stream.observe(event);
                    if headers {
                        assert!(stream.first_event.is_none());
                    }
                    if started {
                        assert!(first.is_none());
                        first = Some(stream.first_event.expect("timestamp before any part"));
                        assert_eq!(
                            rx.try_recv().unwrap().kind,
                            AgentEventKind::ModelResponseStarted
                        );
                        observed.fire();
                    }
                },
            )
            .now_or_never()
            .unwrap()
            .unwrap();
        assert!(first.is_some());
        assert_eq!(stream.first_event, first);
        assert!(stream.first_output.is_none());
        assert_eq!(
            rx.try_recv().unwrap().kind,
            AgentEventKind::ReasoningStarted
        );
        for _ in 0..withheld_calls {
            let event = rx.try_recv().unwrap();
            assert_eq!(event.kind, AgentEventKind::ToolInputDelta);
            let input: Value = event.decode_payload().unwrap();
            assert_eq!(input["call_id"], "call");
            assert_eq!(input["tool"], "probe");
            assert_eq!(input["text"], "");
        }
        assert!(rx.try_recv().is_none());
    }
}
