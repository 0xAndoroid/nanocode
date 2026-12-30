use std::{
    borrow::Cow,
    collections::{HashMap, VecDeque},
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use crate::client::{
    AgentEventKind, ContentItem, EventSink, MessagePhase, MessageRole, ResponseEvent, ResponseItem,
    ResponseItemId,
    events::{AssistantTextBlockEnd, StreamStart, TextDeltaRef, WithheldToolInput},
    monotonic_now_ns,
    pricing::ServiceTier,
    responses::{ReasoningContent, ReasoningPart, ReasoningSummary, StreamedReasoning, Usage},
};
use nanocode_hedge::HedgeOutcome;
use nanocode_platform::Instant;
use nanocode_sync::Atom;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::client::{
    ResponsesError,
    attempt::ResponsesObserver,
    service_error::{FailurePhase, ResponsesServiceError},
    socket::{ReceivedText, ResponsesSocket},
    telemetry::{ApiEvent, ApiEventData, duration_ns, elapsed_ns},
    transport::{error::Credentials, freeform::FreeformCalls},
};

pub(crate) const MODEL_PROGRESS_DEADLINE: Duration = Duration::from_secs(300);

pub(crate) struct ProgressDeadline {
    origin: Instant,
    deadline_ns: AtomicU64,
    frames: AtomicU64,
    ignored_frames: AtomicU64,
    last_type: Atom<Option<Arc<str>>>,
}

impl ProgressDeadline {
    pub(crate) fn new() -> Self {
        Self {
            origin: nanocode_platform::now(),
            deadline_ns: AtomicU64::new(duration_ns(MODEL_PROGRESS_DEADLINE)),
            frames: AtomicU64::new(0),
            ignored_frames: AtomicU64::new(0),
            last_type: Atom::new(None),
        }
    }

    pub(crate) fn observe(&self, kind: &str) {
        if !is_progress_wire_event(kind) {
            self.record_ignored(Some(kind));
            return;
        }
        self.record_frame(Some(kind));
        let next = nanocode_platform::now()
            .saturating_duration_since(self.origin)
            .saturating_add(MODEL_PROGRESS_DEADLINE);
        self.deadline_ns.store(duration_ns(next), Ordering::Release);
        self.ignored_frames.store(0, Ordering::Relaxed);
    }

    pub(crate) fn record_ignored(&self, kind: Option<&str>) {
        self.record_frame(kind);
        self.ignored_frames.fetch_add(1, Ordering::Relaxed);
    }

    fn record_frame(&self, kind: Option<&str>) {
        self.frames.fetch_add(1, Ordering::Relaxed);
        if self.last_type.get().as_deref() != kind {
            self.last_type.set(kind.map(Arc::from));
        }
    }

    pub(crate) fn received(&self) -> String {
        let frames = self.frames.load(Ordering::Relaxed);
        match self.last_type.get().as_deref() {
            Some(kind) => format!("{frames} frames (last: {kind})"),
            None => format!("{frames} frames"),
        }
    }

    fn deadline(&self) -> Instant {
        self.origin + Duration::from_nanos(self.deadline_ns.load(Ordering::Acquire))
    }

    fn stalled(&self) -> ResponsesError {
        let ignored_frames = self.ignored_frames.load(Ordering::Relaxed);
        ResponsesError::Stalled {
            seconds: MODEL_PROGRESS_DEADLINE.as_secs(),
            ignored_frames,
            last_ignored_type: self
                .last_type
                .get()
                .as_deref()
                .filter(|_| ignored_frames > 0)
                .map(str::to_owned),
        }
    }

    pub(crate) fn check(&self) -> Result<(), ResponsesError> {
        if !crate::sim::mutated(crate::sim::Mutation::ModelProgressDeadlineDisabled)
            && nanocode_platform::now() >= self.deadline()
        {
            return Err(self.stalled());
        }
        Ok(())
    }

    pub(crate) async fn wait<T>(
        &self,
        future: impl Future<Output = T>,
    ) -> Result<T, ResponsesError> {
        if crate::sim::mutated(crate::sim::Mutation::ModelProgressDeadlineDisabled) {
            return Ok(future.await);
        }
        let mut future = std::pin::pin!(future);
        loop {
            let deadline = self.deadline();
            if nanocode_platform::now() >= deadline {
                return Err(self.stalled());
            }
            if let Ok(result) = nanocode_platform::timeout_at(deadline, &mut future).await {
                return Ok(result);
            }
            if nanocode_platform::now() >= self.deadline() {
                return Err(self.stalled());
            }
        }
    }
}

#[derive(Deserialize, Serialize)]
pub struct GenerationOutput {
    pub id: String,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reported_model: Option<String>,

    pub status: String,

    pub end_turn: Option<bool>,

    pub final_message: Option<String>,

    pub output_items: Vec<ResponseItem>,

    #[serde(default)]
    pub code_calls: Vec<CodeCall>,

    pub usage: Option<Usage>,

    pub time_to_first_event_ns: u64,

    pub time_to_first_output_ns: Option<u64>,

    #[serde(default)]
    pub pipeline_stats: ResponsePipelineStats,

    #[serde(default)]
    pub timing: ResponseTiming,

    #[serde(default, skip_serializing_if = "HedgeOutcome::unneeded")]
    pub hedge: HedgeOutcome,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<ServiceTier>,
}

impl GenerationOutput {
    #[must_use]
    pub fn billing_model(&self, requested: crate::Model) -> Option<crate::Model> {
        match self.reported_model.as_deref().map(str::trim) {
            None | Some("") => Some(requested),
            Some(name) if name == requested.as_str() => Some(requested),
            Some(name) => crate::Model::known(name),
        }
    }

    #[doc(hidden)]
    pub fn restore_derived_fields(&mut self) {
        self.code_calls = code_calls(&self.output_items);
        self.final_message = final_message(&self.output_items);
    }
}

pub(crate) struct ReceivedGeneration {
    pub(crate) output: GenerationOutput,
    pub(crate) reported_service_tier: Option<Box<str>>,
}

pub struct CompactionOutput {
    pub id: String,

    pub status: String,

    pub item: ResponseItem,

    pub summary: Option<String>,

    pub usage: Option<Usage>,

    pub time_to_first_event_ns: u64,

    pub time_to_first_output_ns: Option<u64>,

    pub pipeline_stats: ResponsePipelineStats,

    pub service_tier: Option<ServiceTier>,
}

#[derive(Clone, Copy, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ResponseTiming {
    pub queue_ns: Option<u64>,

    pub attempt_started_ns: Option<u64>,

    pub connect_ns: Option<u64>,

    pub encode_ns: Option<u64>,

    pub send_ns: Option<u64>,

    pub request_sent_ns: Option<u64>,

    pub response_headers_ns: Option<u64>,

    pub first_event_ns: Option<u64>,

    pub first_output_ns: Option<u64>,

    pub response_completed_ns: Option<u64>,
}

#[derive(Clone, Copy, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct ResponsePipelineStats {
    pub event_count: u64,

    pub event_bytes: u64,

    pub receive_wait_duration_ns: u64,

    pub parse_duration_ns: u64,

    pub emit_duration_ns: u64,

    pub decode_duration_ns: u64,

    pub response_forward_duration_ns: u64,

    pub display_delta_emit_duration_ns: u64,

    pub socket_queue_duration_ns: u64,

    pub display_delta_count: u64,

    pub display_delta_bytes: u64,

    pub inter_delta_gap_duration_ns: u64,

    pub inter_delta_gap_max_ns: u64,

    pub inter_delta_stall_50ms_count: u64,

    pub inter_delta_stall_100ms_count: u64,

    pub inter_delta_stall_250ms_count: u64,
}

#[derive(Clone, Deserialize, Serialize)]
pub struct CodeCall {
    pub call_id: String,

    pub name: String,

    pub namespace: Option<String>,

    pub input: String,

    pub kind: CodeCallKind,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CodeCallKind {
    Custom,

    Function,

    ToolSearch,
}

#[derive(Serialize)]
struct AssistantMessage<'a> {
    model_call_index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    item_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    phase: Option<MessagePhase>,
    text: Cow<'a, str>,
}

struct AssistantStreamItem {
    item_id: Option<ResponseItemId>,
    phase: Option<MessagePhase>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReasoningPartKind {
    Summary,
    Content,
}

struct CachedReasoningPart {
    part: ReasoningPart,
    item_id: String,
}

struct ReasoningStreamItem {
    output_index: Option<u32>,
    item_id: ResponseItemId,
    synthetic: bool,
    summary_index: i64,
    cached: Option<CachedReasoningPart>,
}

impl ReasoningStreamItem {
    const fn new(output_index: Option<u32>, item_id: ResponseItemId, synthetic: bool) -> Self {
        Self {
            output_index,
            item_id,
            synthetic,
            summary_index: 0,
            cached: None,
        }
    }

    fn adopt_id(&mut self, item_id: Option<&str>) {
        if self.synthetic
            && self.cached.is_none()
            && let Some(raw) = item_id
            && !raw.is_empty()
        {
            self.item_id = ResponseItemId::from(raw);
            self.synthetic = false;
        }
    }

    fn delta_part(&mut self, kind: ReasoningPartKind, part_index: Option<i64>) -> ReasoningPart {
        match kind {
            ReasoningPartKind::Summary => {
                if let Some(index) = part_index {
                    self.summary_index = index;
                }
                ReasoningPart::Summary(self.summary_index)
            }
            ReasoningPartKind::Content => ReasoningPart::Content(part_index.unwrap_or(0)),
        }
    }

    fn delta_item_id(&mut self, part: ReasoningPart) -> Option<&str> {
        if crate::sim::mutated(crate::sim::Mutation::ReasoningSummaryPartIdDropped) {
            return None;
        }
        if self
            .cached
            .as_ref()
            .is_none_or(|cached| cached.part != part)
        {
            let (kind, index) = match part {
                ReasoningPart::Summary(index) => ("summary", index),
                ReasoningPart::Content(index) => ("content", index),
            };
            let item_id = format!("{}:{kind}:{index}", self.item_id.as_str());
            self.cached = Some(CachedReasoningPart { part, item_id });
        }
        self.cached.as_ref().map(|cached| cached.item_id.as_str())
    }
}

struct ReasoningStreamTracker {
    namespace: nanocode_platform::Uuid,
    items: Vec<ReasoningStreamItem>,
    active: Option<usize>,
}

impl ReasoningStreamTracker {
    const fn new(namespace: nanocode_platform::Uuid) -> Self {
        Self {
            namespace,
            items: Vec::new(),
            active: None,
        }
    }

    fn synthetic_id(&self, slot: u32) -> ResponseItemId {
        let mut seed = [0u8; 6];
        seed[..2].copy_from_slice(b"rs");
        seed[2..].copy_from_slice(&slot.to_be_bytes());
        ResponseItemId::with_suffix(
            "rs",
            nanocode_platform::Uuid::new_v5(&self.namespace, &seed),
        )
    }

    fn entry(
        &mut self,
        output_index: Option<u32>,
        item_id: Option<&str>,
    ) -> &mut ReasoningStreamItem {
        let raw_id = item_id.filter(|id| !id.is_empty());
        let found = output_index
            .and_then(|index| {
                self.items
                    .iter()
                    .position(|item| item.output_index == Some(index))
            })
            .or_else(|| {
                raw_id.and_then(|id| {
                    self.items
                        .iter()
                        .position(|item| !item.synthetic && item.item_id.as_str() == id)
                })
            })
            .or_else(|| {
                (output_index.is_none() && raw_id.is_none())
                    .then_some(self.active)
                    .flatten()
            });
        let position = if let Some(position) = found {
            if let Some(index) = output_index
                && self.items[position].output_index.is_none()
            {
                self.items[position].output_index = Some(index);
            }
            self.items[position].adopt_id(raw_id);
            position
        } else {
            let slot =
                output_index.unwrap_or_else(|| u32::try_from(self.items.len()).unwrap_or(u32::MAX));
            let (resolved_id, synthetic) = match raw_id {
                Some(id) => (ResponseItemId::from(id), false),
                None => (self.synthetic_id(slot), true),
            };
            self.items.push(ReasoningStreamItem::new(
                output_index,
                resolved_id,
                synthetic,
            ));
            self.items.len() - 1
        };
        assert!(position < self.items.len());
        self.active = Some(position);
        &mut self.items[position]
    }

    fn register_item(&mut self, output_index: Option<u32>, item_id: Option<&ResponseItemId>) {
        let _ = self.entry(output_index, item_id.map(ResponseItemId::as_str));
    }

    fn add_summary_part(
        &mut self,
        output_index: Option<u32>,
        item_id: Option<&str>,
        summary_index: i64,
    ) {
        let item = self.entry(output_index, item_id);
        item.summary_index = summary_index;
    }

    fn finish_item(&mut self, index: u32, item_id: Option<&ResponseItemId>) {
        let raw_id = item_id.map(ResponseItemId::as_str);
        let matched = self.active.is_some_and(|position| {
            self.items.get(position).is_some_and(|item| {
                item.output_index == Some(index)
                    || raw_id.is_some_and(|id| !item.synthetic && item.item_id.as_str() == id)
                    || (item.output_index.is_none() && raw_id.is_none())
            })
        });
        if matched {
            self.active = None;
        }
    }
}

struct DoneMessage {
    index: u32,
    item_id: Option<ResponseItemId>,
    phase: Option<MessagePhase>,
    text: String,
}

struct StreamTiming {
    started_at: Instant,
    model_started_at: Option<Instant>,
    model_started_ns: Option<u64>,
    first_event_ns: Option<u64>,
    first_output_ns: Option<u64>,
    first_event_model_ns: Option<u64>,
    first_output_model_ns: Option<u64>,
    pipeline: ResponsePipelineStats,
    last_display_delta_received_ns: Option<u64>,
}

impl StreamTiming {
    fn new(started_at: Instant, model_started_at: Option<Instant>) -> Self {
        Self {
            started_at,
            model_started_at,
            model_started_ns: model_started_at
                .map(|started_at| monotonic_now_ns().saturating_sub(elapsed_ns(started_at))),
            first_event_ns: None,
            first_output_ns: None,
            first_event_model_ns: None,
            first_output_model_ns: None,
            pipeline: ResponsePipelineStats {
                event_count: 0,
                event_bytes: 0,
                receive_wait_duration_ns: 0,
                parse_duration_ns: 0,
                emit_duration_ns: 0,
                decode_duration_ns: 0,
                response_forward_duration_ns: 0,
                display_delta_emit_duration_ns: 0,
                socket_queue_duration_ns: 0,
                display_delta_count: 0,
                display_delta_bytes: 0,
                inter_delta_gap_duration_ns: 0,
                inter_delta_gap_max_ns: 0,
                inter_delta_stall_50ms_count: 0,
                inter_delta_stall_100ms_count: 0,
                inter_delta_stall_250ms_count: 0,
            },
            last_display_delta_received_ns: None,
        }
    }

    fn model_elapsed_ns(&self) -> Option<u64> {
        self.model_started_at.map(elapsed_ns)
    }

    fn record_display_delta(&mut self, received_ns: u64, bytes: usize) {
        self.pipeline.display_delta_count = self.pipeline.display_delta_count.saturating_add(1);
        self.pipeline.display_delta_bytes = self
            .pipeline
            .display_delta_bytes
            .saturating_add(u64::try_from(bytes).unwrap_or(u64::MAX));
        if let Some(previous_ns) = self.last_display_delta_received_ns {
            let gap_ns = received_ns.saturating_sub(previous_ns);
            self.pipeline.inter_delta_gap_duration_ns = self
                .pipeline
                .inter_delta_gap_duration_ns
                .saturating_add(gap_ns);
            self.pipeline.inter_delta_gap_max_ns = self.pipeline.inter_delta_gap_max_ns.max(gap_ns);
            self.pipeline.inter_delta_stall_50ms_count = self
                .pipeline
                .inter_delta_stall_50ms_count
                .saturating_add(u64::from(gap_ns >= 50_000_000));
            self.pipeline.inter_delta_stall_100ms_count = self
                .pipeline
                .inter_delta_stall_100ms_count
                .saturating_add(u64::from(gap_ns >= 100_000_000));
            self.pipeline.inter_delta_stall_250ms_count = self
                .pipeline
                .inter_delta_stall_250ms_count
                .saturating_add(u64::from(gap_ns >= 250_000_000));
        }
        self.last_display_delta_received_ns = Some(received_ns);
    }

    fn record_first_output(&mut self) {
        if self.first_output_ns.is_none() {
            self.first_output_ns = Some(elapsed_ns(self.started_at));
            self.first_output_model_ns = self.model_elapsed_ns();
        }
    }
}

pub(crate) trait ResponseEventSource {
    async fn next_text(&mut self) -> Result<ReceivedText, ResponsesError>;

    fn try_next_text(&mut self) -> Result<Option<ReceivedText>, ResponsesError>;

    fn is_primed(&self) -> bool {
        false
    }
}

impl ResponseEventSource for ResponsesSocket {
    async fn next_text(&mut self) -> Result<ReceivedText, ResponsesError> {
        Self::next_text(self).await
    }

    fn try_next_text(&mut self) -> Result<Option<ReceivedText>, ResponsesError> {
        Self::try_next_text(self)
    }
}

struct FreeformEvents<'a, S> {
    source: &'a mut S,
    calls: Option<FreeformCalls>,
}

impl<S: ResponseEventSource> FreeformEvents<'_, S> {
    fn rewrite(&mut self, mut received: ReceivedText) -> ReceivedText {
        if let Some(text) = self
            .calls
            .as_mut()
            .and_then(|calls| calls.rewrite(received.text.as_str()))
        {
            #[cfg(not(target_family = "wasm"))]
            {
                received.text = text.into();
            }
            #[cfg(target_family = "wasm")]
            {
                received.text = text;
            }
        }
        received
    }
}

pub(crate) struct Primed<'a, S> {
    buffered: VecDeque<ReceivedText>,
    source: &'a mut S,
}

impl<'a, S> Primed<'a, S> {
    pub(crate) const fn new(buffered: VecDeque<ReceivedText>, source: &'a mut S) -> Self {
        Self { buffered, source }
    }
}

impl<S: ResponseEventSource> ResponseEventSource for Primed<'_, S> {
    async fn next_text(&mut self) -> Result<ReceivedText, ResponsesError> {
        match self.buffered.pop_front() {
            Some(received) => Ok(received),
            None => self.source.next_text().await,
        }
    }

    fn try_next_text(&mut self) -> Result<Option<ReceivedText>, ResponsesError> {
        match self.buffered.pop_front() {
            Some(received) => Ok(Some(received)),
            None => self.source.try_next_text(),
        }
    }

    fn is_primed(&self) -> bool {
        !self.buffered.is_empty()
    }
}

#[derive(Default)]
pub(crate) struct Starts {
    response: AtomicBool,
    reasoning: AtomicBool,
}

impl Starts {
    fn observe(
        &self,
        events: &EventSink,
        call_index: u32,
        received_ns: u64,
        reasoning: bool,
    ) -> Result<(), ResponsesServiceError> {
        let emit = |sent: &AtomicBool, kind| -> Result<(), ResponsesServiceError> {
            if !sent.load(Ordering::Relaxed) && !sent.swap(true, Ordering::Relaxed) {
                events.emit_with_source_sequence(
                    kind,
                    StreamStart {
                        model_call_index: call_index,
                    },
                    Some(received_ns),
                )?;
            }
            Ok(())
        };
        emit(&self.response, AgentEventKind::ModelResponseStarted)?;
        if reasoning {
            emit(&self.reasoning, AgentEventKind::ReasoningStarted)?;
        }
        Ok(())
    }
}

fn is_progress_wire_event(kind: &str) -> bool {
    matches!(
        kind,
        "response.output_text.delta"
            | "response.refusal.delta"
            | "response.reasoning_summary_text.delta"
            | "response.reasoning_summary.delta"
            | "response.reasoning_text.delta"
            | "response.output_item.added"
            | "response.output_item.done"
            | "response.function_call_arguments.delta"
            | "response.custom_tool_call_input.delta"
            | "response.output_text.done"
            | "response.refusal.done"
            | "response.completed"
            | "response.incomplete"
            | "response.failed"
            | "error"
    )
}

pub(crate) async fn first_output<S: ResponseEventSource>(
    source: &mut S,
    events: &EventSink,
    call_index: u32,
    starts: &Starts,
    progress: &ProgressDeadline,
) -> Result<VecDeque<ReceivedText>, ResponsesServiceError> {
    #[derive(Deserialize)]
    struct Item<'a> {
        #[serde(rename = "type", borrow)]
        kind: Cow<'a, str>,
    }

    #[derive(Deserialize)]
    struct Kind<'a> {
        #[serde(borrow)]
        item: Option<Item<'a>>,
        #[serde(rename = "type", borrow)]
        kind: Cow<'a, str>,
    }

    let mut buffered = VecDeque::new();
    loop {
        let received = progress
            .wait(source.next_text())
            .await
            .and_then(|result| result)
            .map_err(|error| ResponsesServiceError::responses(error, FailurePhase::Receive, 0))?;
        let preamble = if let Ok(event) = serde_json::from_str::<Kind<'_>>(received.text.as_str()) {
            progress.observe(&event.kind);
            let reasoning_item = event.item.is_some_and(|item| item.kind == "reasoning");
            let added = reasoning_item && event.kind == "response.output_item.added";
            starts.observe(events, call_index, received.received_ns, added)?;
            matches!(&*event.kind, "response.created" | "response.in_progress")
                || event.kind.starts_with("codex.")
                || added
                || (reasoning_item && event.kind == "response.output_item.done")
        } else {
            false
        };
        buffered.push_back(received);
        if !preamble {
            return Ok(buffered);
        }
    }
}

impl<S: ResponseEventSource> ResponseEventSource for FreeformEvents<'_, S> {
    async fn next_text(&mut self) -> Result<ReceivedText, ResponsesError> {
        let received = self.source.next_text().await?;
        Ok(self.rewrite(received))
    }

    fn try_next_text(&mut self) -> Result<Option<ReceivedText>, ResponsesError> {
        let received = self.source.try_next_text()?;
        Ok(received.map(|received| self.rewrite(received)))
    }

    fn is_primed(&self) -> bool {
        self.source.is_primed()
    }
}

#[derive(Deserialize)]
struct WireEvent<'a> {
    #[serde(rename = "type", borrow)]
    kind: Cow<'a, str>,
    #[serde(borrow)]
    output_index: Option<&'a RawValue>,
    #[serde(borrow)]
    delta: Option<&'a RawValue>,
    #[serde(borrow)]
    item: Option<&'a RawValue>,
    #[serde(borrow)]
    response: Option<&'a RawValue>,
    #[serde(borrow)]
    item_id: Option<&'a RawValue>,
    #[serde(borrow)]
    call_id: Option<&'a RawValue>,
    #[serde(borrow)]
    text: Option<&'a RawValue>,
    #[serde(borrow)]
    refusal: Option<&'a RawValue>,
    #[serde(borrow)]
    summary_index: Option<&'a RawValue>,
    #[serde(borrow)]
    content_index: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct Text<'a>(#[serde(borrow)] Cow<'a, str>);

#[derive(Deserialize)]
struct CompletedResponse<'a> {
    id: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default = "completed_status")]
    status: String,
    #[serde(default)]
    end_turn: Option<bool>,
    #[serde(default)]
    incomplete_details: Option<IncompleteDetails>,
    #[serde(default, borrow)]
    output: Option<&'a RawValue>,
    #[serde(default)]
    usage: Option<Usage>,
    #[serde(default, borrow)]
    service_tier: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct IncompleteDetails {
    #[serde(default)]
    reason: Option<Box<str>>,
}

#[derive(Deserialize)]
struct OutputItemHeader<'a> {
    #[serde(default, borrow)]
    id: Option<Cow<'a, str>>,
}

fn completed_status() -> String {
    "completed".to_owned()
}

enum StreamEvent<'a> {
    ItemAdded {
        output_index: Option<u32>,
        item: ResponseItem,
    },
    TextDelta {
        output_index: Option<u32>,
        delta: Cow<'a, str>,
    },
    ReasoningDelta {
        output_index: Option<u32>,
        item_id: Option<Cow<'a, str>>,
        kind: ReasoningPartKind,
        part_index: Option<i64>,
        delta: Cow<'a, str>,
    },
    ReasoningSummaryPartAdded {
        output_index: Option<u32>,
        item_id: Option<Cow<'a, str>>,
        summary_index: i64,
    },
    ToolInputDelta {
        output_index: Option<u32>,
        item_id: Option<Cow<'a, str>>,
        delta: Cow<'a, str>,
    },
    TextDone {
        output_index: Option<u32>,
        text: &'a RawValue,
    },
    PartAdded {
        output_index: Option<u32>,
    },
    PartDone {
        output_index: Option<u32>,
    },
    ItemDone {
        output_index: Option<u32>,
        item: ResponseItem,
    },
    Completed(CompletedResponse<'a>),
    Failure,
    Other,
}

impl StreamEvent<'_> {
    fn ends_text(&self, index: u32) -> bool {
        match self {
            Self::TextDelta { output_index, .. } => output_index.unwrap_or(0) != index,
            Self::PartDone { output_index }
            | Self::TextDone { output_index, .. }
            | Self::ItemDone { output_index, .. } => output_index.is_none_or(|i| i == index),
            Self::Failure | Self::Other => false,
            Self::ItemAdded { .. }
            | Self::PartAdded { .. }
            | Self::ReasoningSummaryPartAdded { .. }
            | Self::ToolInputDelta { .. }
            | Self::ReasoningDelta { .. }
            | Self::Completed(_) => true,
        }
    }

    const fn is_delta(&self) -> bool {
        matches!(
            self,
            Self::TextDelta { .. } | Self::ReasoningDelta { .. } | Self::ToolInputDelta { .. }
        )
    }

    const fn is_output(&self) -> bool {
        matches!(
            self,
            Self::TextDelta { .. }
                | Self::ReasoningDelta { .. }
                | Self::ToolInputDelta { .. }
                | Self::ItemAdded { .. }
                | Self::TextDone { .. }
                | Self::ItemDone { .. }
        )
    }
}

type DecodedEvent<'a> = (StreamEvent<'a>, Option<ResponseEvent>);

fn required<'a, T: Deserialize<'a>>(
    value: Option<&'a RawValue>,
    field: &'static str,
) -> Result<T, serde_json::Error> {
    let value =
        value.ok_or_else(|| <serde_json::Error as serde::de::Error>::missing_field(field))?;
    serde_json::from_str(value.get())
}

fn required_text<'a>(
    value: Option<&'a RawValue>,
    field: &'static str,
) -> Result<Cow<'a, str>, serde_json::Error> {
    let value =
        value.ok_or_else(|| <serde_json::Error as serde::de::Error>::missing_field(field))?;
    match value
        .get()
        .strip_prefix('"')
        .and_then(|text| text.strip_suffix('"'))
    {
        Some(text) if !text.bytes().any(|byte| byte == b'\\' || byte < b' ') => {
            Ok(Cow::Borrowed(text))
        }
        _ => serde_json::from_str::<Text<'_>>(value.get()).map(|text| text.0),
    }
}

fn optional<'a, T: Deserialize<'a>>(
    value: Option<&'a RawValue>,
) -> Result<Option<T>, serde_json::Error> {
    value
        .map(|value| serde_json::from_str(value.get()))
        .transpose()
}

fn decode_wire_event(raw: &str, responses: bool) -> Result<DecodedEvent<'_>, serde_json::Error> {
    decode_wire_event_with_kind(raw, responses, &mut None).map(|(_, decoded)| decoded)
}

fn decode_wire_event_with_kind<'a>(
    raw: &'a str,
    responses: bool,
    reported_model: &mut Option<String>,
) -> Result<(Cow<'a, str>, DecodedEvent<'a>), serde_json::Error> {
    #[derive(Deserialize)]
    struct Metadata {
        model: Option<String>,
    }
    let event = serde_json::from_str::<WireEvent<'_>>(raw)?;
    if !matches!(
        event.kind.as_ref(),
        "response.completed" | "response.incomplete"
    ) && let Some(response) = event.response
        && let Ok(Metadata { model: Some(model) }) = serde_json::from_str(response.get())
        && !model.trim().is_empty()
    {
        *reported_model = Some(model);
    }
    let decoded = match event.kind.as_ref() {
        "response.output_text.delta" | "response.refusal.delta" => {
            let delta = required_text(event.delta, "delta")?;
            let response =
                responses.then(|| ResponseEvent::OutputTextDelta(delta.clone().into_owned()));
            (
                StreamEvent::TextDelta {
                    output_index: optional(event.output_index)?,
                    delta,
                },
                response,
            )
        }
        "response.reasoning_summary_text.delta" => {
            let delta = required_text(event.delta, "delta")?;
            let summary_index = optional::<Option<i64>>(event.summary_index)?.flatten();
            let response = responses.then(|| ResponseEvent::ReasoningSummaryDelta {
                delta: delta.clone().into_owned(),
                summary_index: summary_index.unwrap_or(0),
            });
            (
                StreamEvent::ReasoningDelta {
                    output_index: optional::<Option<u32>>(event.output_index)?.flatten(),
                    item_id: optional::<Option<Text<'_>>>(event.item_id)?
                        .flatten()
                        .map(|item| item.0),
                    kind: ReasoningPartKind::Summary,
                    part_index: summary_index,
                    delta,
                },
                response,
            )
        }
        "response.reasoning_summary.delta" => {
            let delta = required_text(event.delta, "delta")?;
            let summary_index = optional::<Option<i64>>(event.summary_index)?.flatten();
            let response = summary_index.filter(|_| responses).map(|summary_index| {
                ResponseEvent::ReasoningSummaryDelta {
                    delta: delta.clone().into_owned(),
                    summary_index,
                }
            });
            (
                StreamEvent::ReasoningDelta {
                    output_index: optional::<Option<u32>>(event.output_index)?.flatten(),
                    item_id: optional::<Option<Text<'_>>>(event.item_id)?
                        .flatten()
                        .map(|item| item.0),
                    kind: ReasoningPartKind::Summary,
                    part_index: summary_index,
                    delta,
                },
                response,
            )
        }
        "response.reasoning_text.delta" => {
            let delta = required_text(event.delta, "delta")?;
            let content_index = optional::<Option<i64>>(event.content_index)?.flatten();
            let response = responses.then(|| ResponseEvent::ReasoningContentDelta {
                delta: delta.clone().into_owned(),
                content_index: content_index.unwrap_or(0),
            });
            (
                StreamEvent::ReasoningDelta {
                    output_index: optional::<Option<u32>>(event.output_index)?.flatten(),
                    item_id: optional::<Option<Text<'_>>>(event.item_id)?
                        .flatten()
                        .map(|item| item.0),
                    kind: ReasoningPartKind::Content,
                    part_index: content_index,
                    delta,
                },
                response,
            )
        }
        "response.output_item.added" => {
            let item = required::<ResponseItem>(event.item, "item")?;
            let response = responses.then(|| ResponseEvent::OutputItemAdded(item.clone()));
            (
                StreamEvent::ItemAdded {
                    output_index: optional(event.output_index)?,
                    item,
                },
                response,
            )
        }
        "response.output_item.done" => {
            let item = required::<ResponseItem>(event.item, "item")?;
            let response = responses.then(|| ResponseEvent::OutputItemDone(item.clone()));
            (
                StreamEvent::ItemDone {
                    output_index: optional(event.output_index)?,
                    item,
                },
                response,
            )
        }
        "response.completed" => {
            let completed = required::<CompletedResponse<'_>>(event.response, "response")?;
            let response = responses.then(|| ResponseEvent::Completed {
                usage: completed.usage.clone(),
                end_turn: completed.end_turn,
            });
            (StreamEvent::Completed(completed), response)
        }
        "response.function_call_arguments.delta" => (
            StreamEvent::ToolInputDelta {
                output_index: optional(event.output_index)?,
                item_id: optional::<Text<'_>>(event.item_id)?.map(|item| item.0),
                delta: required_text(event.delta, "delta")?,
            },
            None,
        ),
        "response.custom_tool_call_input.delta" => {
            let delta = required_text(event.delta, "delta")?;
            let item_id = optional::<Text<'_>>(event.item_id)?.map(|item| item.0);
            let call_id = optional::<String>(event.call_id)?;
            let response = responses
                .then(|| {
                    Some(ResponseEvent::ToolCallInputDelta {
                        item_id: item_id
                            .as_deref()
                            .map(str::to_owned)
                            .or_else(|| call_id.clone())?,
                        call_id,
                        delta: delta.clone().into_owned(),
                    })
                })
                .flatten();
            (
                StreamEvent::ToolInputDelta {
                    output_index: optional(event.output_index)?,
                    item_id,
                    delta,
                },
                response,
            )
        }
        "response.content_part.added" => (
            StreamEvent::PartAdded {
                output_index: optional(event.output_index)?,
            },
            None,
        ),
        "response.content_part.done" => (
            StreamEvent::PartDone {
                output_index: optional(event.output_index)?,
            },
            None,
        ),
        "response.output_text.done" => (
            StreamEvent::TextDone {
                output_index: optional(event.output_index)?,
                text: required(event.text, "text")?,
            },
            None,
        ),
        "response.refusal.done" => (
            StreamEvent::TextDone {
                output_index: optional(event.output_index)?,
                text: required(event.refusal, "refusal")?,
            },
            None,
        ),
        "response.reasoning_summary_text.done" => {
            let item_id = required::<String>(event.item_id, "item_id")?;
            let text = required::<Text<'_>>(event.text, "text")?.0;
            let summary_index = optional(event.summary_index)?.unwrap_or(0);
            let response = responses.then(|| ResponseEvent::ReasoningSummaryDone {
                item_id,
                text: text.into_owned(),
                summary_index,
            });
            (StreamEvent::Other, response)
        }
        "response.reasoning_summary_part.added" => {
            let summary_index = optional::<Option<i64>>(event.summary_index)?
                .flatten()
                .unwrap_or(0);
            let response =
                responses.then_some(ResponseEvent::ReasoningSummaryPartAdded { summary_index });
            (
                StreamEvent::ReasoningSummaryPartAdded {
                    output_index: optional::<Option<u32>>(event.output_index)?.flatten(),
                    item_id: optional::<Option<Text<'_>>>(event.item_id)?
                        .flatten()
                        .map(|item| item.0),
                    summary_index,
                },
                response,
            )
        }
        "response.created" => (
            StreamEvent::Other,
            responses.then_some(ResponseEvent::Created),
        ),
        "response.incomplete" => {
            let interrupted = event
                .response
                .and_then(|raw| serde_json::from_str::<CompletedResponse<'_>>(raw.get()).ok())
                .filter(|completed| {
                    completed
                        .incomplete_details
                        .as_ref()
                        .and_then(|details| details.reason.as_deref())
                        == Some("interrupted")
                });
            if let Some(mut completed) = interrupted {
                completed.end_turn = Some(false);
                let response = responses.then(|| ResponseEvent::Completed {
                    usage: completed.usage.clone(),
                    end_turn: completed.end_turn,
                });
                (StreamEvent::Completed(completed), response)
            } else {
                (StreamEvent::Failure, None)
            }
        }
        "response.failed" | "error" => (StreamEvent::Failure, None),
        _ => (StreamEvent::Other, None),
    };
    Ok((event.kind, decoded))
}

struct ReceivedEvent<'a> {
    raw: &'a str,
    kind: Option<Cow<'a, str>>,
    decoded: Result<DecodedEvent<'a>, ResponsesError>,
    decoded_ns: u64,
}

fn decode_received<'a>(
    received: &'a ReceivedText,
    started_ns: u64,
    timing: &mut StreamTiming,
    responses: bool,
    reported_model: &mut Option<String>,
) -> Result<ReceivedEvent<'a>, ResponsesError> {
    let text = received.text.as_str();
    timing.pipeline.event_count = timing.pipeline.event_count.saturating_add(1);
    timing.pipeline.socket_queue_duration_ns = timing
        .pipeline
        .socket_queue_duration_ns
        .saturating_add(started_ns.saturating_sub(received.received_ns));
    timing.pipeline.event_bytes = timing
        .pipeline
        .event_bytes
        .saturating_add(u64::try_from(text.len()).unwrap_or(u64::MAX));
    let raw = text.trim_matches([' ', '\t', '\n', '\r']);
    let (kind, decoded) = match decode_wire_event_with_kind(raw, responses, reported_model) {
        Ok((kind, decoded)) => (Some(kind), Ok(decoded)),
        Err(source) if source.is_syntax() || source.is_eof() => {
            return Err(ResponsesError::InvalidJson(source));
        }
        Err(source) => (
            None,
            Err(ResponsesError::InvalidPayload {
                source,
                event: raw.to_owned(),
            }),
        ),
    };
    let decoded_ns = monotonic_now_ns();
    timing.pipeline.decode_duration_ns = timing
        .pipeline
        .decode_duration_ns
        .saturating_add(decoded_ns.saturating_sub(started_ns));
    if timing.first_event_ns.is_none() {
        timing.first_event_ns = Some(elapsed_ns(timing.started_at));
        timing.first_event_model_ns = timing.model_elapsed_ns();
    }
    Ok(ReceivedEvent {
        raw,
        kind,
        decoded,
        decoded_ns,
    })
}

struct EventContext<'a> {
    transport: &'static str,
    observer: &'a ResponsesObserver,
    credentials: &'a Credentials,
    phase: &'static str,
    call_index: u32,
}

#[derive(Clone, Copy)]
struct Published {
    api_event_seq: u64,
    ready_ns: u64,
}

async fn publish_received<'a>(
    context: &EventContext<'_>,
    received: &ReceivedText,
    event: ReceivedEvent<'a>,
    timing: &mut StreamTiming,
) -> Result<(StreamEvent<'a>, Published), ResponsesServiceError> {
    let failure = matches!(&event.decoded, Ok((StreamEvent::Failure, _)));
    let traced = nanocode_trace::enabled!(target: "nanocode_codex", nanocode_trace::Level::TRACE);
    let raw_event = if failure || traced || context.observer.raw_api_events {
        context.credentials.redact(event.raw)
    } else {
        Cow::Borrowed(event.raw)
    };
    if traced {
        nanocode_trace::trace!(
            target: "nanocode_codex",
            direction = "inbound",
            transport = context.transport,
            phase = context.phase,
            model.call_index = context.call_index,
            api.event = %raw_event,
            "OpenAI Responses API event"
        );
    }
    let api_event_seq = context.observer.events.emit_with_source_sequence(
        AgentEventKind::ApiEvent,
        ApiEvent {
            direction: "inbound",
            transport: context.transport,
            phase: context.phase,
            model_call_index: Some(context.call_index),
            event: ApiEventData::Received(&raw_event),
        },
        Some(received.received_ns),
    )?;
    if event.raw.contains("rate_limits")
        && let Some(observed) =
            crate::client::transport::rate_limit::parse_codex_rate_limit_event(event.raw)
    {
        let _ = context
            .observer
            .emit(AgentEventKind::RateLimitObserved, observed);
    }
    let emitted_ns = monotonic_now_ns();
    timing.pipeline.emit_duration_ns = timing
        .pipeline
        .emit_duration_ns
        .saturating_add(emitted_ns.saturating_sub(event.decoded_ns));
    let (stream_event, response) = event.decoded?;
    if failure {
        return Err(
            ResponsesServiceError::from(ResponsesError::api_event_received(
                raw_event.into_owned(),
                received.retry_receipt,
            ))
            .with_connection_renewal(timing.pipeline.event_count == 1),
        );
    }
    let mut ready_ns = emitted_ns;
    if let Some(response) = response {
        context.observer.emit_response(response).await;
        ready_ns = monotonic_now_ns();
        timing.pipeline.response_forward_duration_ns = timing
            .pipeline
            .response_forward_duration_ns
            .saturating_add(ready_ns.saturating_sub(emitted_ns));
    }
    if stream_event.is_output() {
        timing.record_first_output();
    }
    Ok((
        stream_event,
        Published {
            api_event_seq,
            ready_ns,
        },
    ))
}

pub(crate) struct StreamContext<'a> {
    pub(crate) transport: &'static str,
    pub(crate) observer: &'a ResponsesObserver,
    pub(crate) credentials: &'a Credentials,
    pub(crate) call_index: u32,
    pub(crate) progress: &'a ProgressDeadline,
    pub(crate) started_at: Instant,
}

pub(crate) async fn receive<S>(
    source: &mut S,
    freeform: Option<FreeformCalls>,
    stream: StreamContext<'_>,
    starts: &Starts,
    model_started_at: Option<Instant>,
) -> Result<ReceivedGeneration, ResponsesServiceError>
where
    S: ResponseEventSource,
{
    let StreamContext {
        transport,
        observer,
        credentials,
        call_index,
        progress,
        started_at,
    } = stream;
    let source = &mut FreeformEvents {
        source,
        calls: freeform,
    };
    let mut done_items = Vec::with_capacity(2);
    let mut assistant_items = HashMap::new();
    let mut tool_items = HashMap::new();
    let mut reasoning = StreamedReasoning::default();
    let mut assistant_texts = HashMap::<u32, (Option<MessagePhase>, String)>::new();
    let mut done_texts = HashMap::<u32, String>::new();
    let mut done_message = None::<DoneMessage>;
    let mut reported_model = None;
    let mut open_text = None::<(u32, AssistantTextBlockEnd)>;
    let item_namespace = nanocode_platform::uuid_v4();
    let mut withheld_input = WithheldToolInput::since(nanocode_platform::now());
    let mut reasoning_items = ReasoningStreamTracker::new(item_namespace);
    let mut timing = StreamTiming::new(started_at, model_started_at);
    let context = EventContext {
        transport,
        observer,
        credentials,
        phase: "generation",
        call_index,
    };
    let responses = observer.wants_responses();
    let events = &observer.events;

    loop {
        #[cfg(not(target_family = "wasm"))]
        {
            if !nanocode_executor::coop::has_budget_remaining() {
                flush_display_deltas(events, &mut timing)?;
            }
            nanocode_executor::coop::consume_budget().await;
        }
        let was_primed = source.is_primed();
        let (received, started_ns) = match source.try_next_text() {
            Ok(Some(received)) => (received, monotonic_now_ns()),
            Ok(None) => {
                flush_display_deltas(events, &mut timing)?;
                let wait_started_ns = monotonic_now_ns();
                let received = progress.wait(source.next_text()).await??;
                let started_ns = monotonic_now_ns();
                timing.pipeline.receive_wait_duration_ns = timing
                    .pipeline
                    .receive_wait_duration_ns
                    .saturating_add(started_ns.saturating_sub(wait_started_ns));
                (received, started_ns)
            }
            Err(error) => {
                flush_display_deltas(events, &mut timing)?;
                return Err(error.into());
            }
        };
        let event = match decode_received(
            &received,
            started_ns,
            &mut timing,
            responses,
            &mut reported_model,
        ) {
            Ok(event) => event,
            Err(error) => {
                flush_display_deltas(events, &mut timing)?;
                return Err(error.into());
            }
        };
        if !was_primed && let Some(kind) = event.kind.as_deref() {
            progress.observe(kind);
            if let Err(error) = progress.check() {
                flush_display_deltas(events, &mut timing)?;
                return Err(error.into());
            }
        }
        let thinking = matches!(
            &event.decoded,
            Ok((
                StreamEvent::ItemAdded {
                    item: ResponseItem::Reasoning { .. },
                    ..
                } | StreamEvent::ReasoningDelta { .. },
                _
            ))
        );
        starts.observe(events, call_index, received.received_ns, thinking)?;
        if !matches!(&event.decoded, Ok((decoded, _)) if decoded.is_delta()) {
            flush_display_deltas(events, &mut timing)?;
        }
        if let Ok((decoded, _)) = &event.decoded
            && let Some(message) = done_message.take()
        {
            match decoded {
                StreamEvent::Failure | StreamEvent::Other | StreamEvent::PartDone { .. } => {
                    done_message = Some(message)
                }
                StreamEvent::PartAdded { output_index }
                    if output_index.unwrap_or(0) == message.index =>
                {
                    done_texts.insert(message.index, message.text);
                }
                _ => {
                    events.emit(
                        AgentEventKind::AssistantMessage,
                        AssistantMessage {
                            model_call_index: call_index,
                            item_id: message.item_id.as_deref(),
                            phase: message.phase,
                            text: Cow::Borrowed(&message.text),
                        },
                    )?;
                    assistant_texts.insert(message.index, (message.phase, message.text));
                }
            }
        }
        let (event, published) =
            match publish_received(&context, &received, event, &mut timing).await {
                Ok(published) => published,
                Err(error) => {
                    flush_display_deltas(events, &mut timing)?;
                    return Err(error);
                }
            };
        let emit_reasoning = |item_id: Option<&str>, delta: &str, timing: &mut StreamTiming| {
            emit_display_delta(
                events,
                timing,
                AgentEventKind::ReasoningSummaryDelta,
                TextDeltaRef {
                    model_call_index: call_index,
                    item_id: item_id.map(Cow::Borrowed),
                    call_id: None,
                    tool: None,
                    phase: None,
                    text: Cow::Borrowed(delta),
                    model_elapsed_ns: None,
                },
                &received,
                published,
            )
        };
        let mut emit_remaining_reasoning = |index,
                                            item: &ResponseItem,
                                            timing: &mut StreamTiming|
         -> Result<(), ResponsesServiceError> {
            if let ResponseItem::Reasoning {
                id,
                content,
                summary,
                ..
            } = item
            {
                let raw = content.iter().flatten().enumerate().map(|(index, block)| {
                    let (ReasoningContent::ReasoningText { text }
                    | ReasoningContent::Text { text }) = block;
                    (ReasoningPart::Content(index as i64), text)
                });
                let summaries = summary.iter().enumerate().map(
                    |(index, ReasoningSummary::SummaryText { text })| {
                        (ReasoningPart::Summary(index as i64), text)
                    },
                );
                for (part, text) in raw.chain(summaries) {
                    let rest = reasoning.remaining(u64::from(index), part, text);
                    if !rest.is_empty() {
                        let stream = reasoning_items.entry(Some(index), id.as_deref());
                        emit_reasoning(stream.delta_item_id(part), rest, timing)?;
                    }
                }
            }
            Ok(())
        };
        if let Some((index, _)) = &open_text
            && event.ends_text(*index)
            && let Some((_, end)) = open_text.take()
        {
            events.emit(AgentEventKind::AssistantTextBlockEnd, end)?;
        }
        match event {
            StreamEvent::ItemAdded {
                output_index,
                mut item,
            } => {
                if let ResponseItem::Reasoning { id, .. } = &item {
                    reasoning_items.register_item(output_index, id.as_ref());
                    continue;
                }
                let Some(output_index) = output_index else {
                    continue;
                };
                normalize_stream_item(
                    &mut item,
                    output_index,
                    &item_namespace,
                    &mut assistant_items,
                );
                if let Some((tool, input)) = ToolStreamItem::of(&item) {
                    if observer.tool_input_deltas && !input.is_empty() {
                        emit_tool_input(
                            events,
                            &mut timing,
                            call_index,
                            &tool,
                            Cow::Borrowed(input),
                            &received,
                            published,
                        )?;
                    }
                    tool_items.insert(output_index, tool);
                    continue;
                }
                let ResponseItem::Message {
                    id,
                    role: MessageRole::Assistant,
                    phase,
                    ..
                } = item
                else {
                    continue;
                };
                assistant_items.insert(output_index, AssistantStreamItem { item_id: id, phase });
            }
            StreamEvent::TextDelta {
                output_index,
                delta,
            } => {
                let index = output_index.unwrap_or(0);
                let item = &*assistant_items
                    .entry(index)
                    .or_insert_with(|| AssistantStreamItem {
                        item_id: Some(ResponseItemId::with_suffix(
                            "msg",
                            nanocode_platform::Uuid::new_v5(&item_namespace, &index.to_be_bytes()),
                        )),
                        phase: None,
                    });
                if !delta.is_empty() {
                    open_text.get_or_insert_with(|| {
                        (
                            index,
                            AssistantTextBlockEnd {
                                model_call_index: call_index,
                                item_id: item.item_id.as_deref().map(str::to_owned),
                                phase: item.phase,
                            },
                        )
                    });
                }
                emit_display_delta(
                    events,
                    &mut timing,
                    AgentEventKind::AssistantDelta,
                    TextDeltaRef {
                        model_call_index: call_index,
                        item_id: item.item_id.as_deref().map(Cow::Borrowed),
                        call_id: None,
                        tool: None,
                        phase: item.phase,
                        text: delta,
                        model_elapsed_ns: None,
                    },
                    &received,
                    published,
                )?;
            }
            StreamEvent::ReasoningSummaryPartAdded {
                output_index,
                item_id,
                summary_index,
            } => {
                if !crate::sim::mutated(crate::sim::Mutation::ReasoningSummaryPartIdDropped) {
                    reasoning_items.add_summary_part(
                        output_index,
                        item_id.as_deref(),
                        summary_index,
                    );
                }
            }
            StreamEvent::ReasoningDelta {
                output_index,
                item_id,
                kind,
                part_index,
                delta,
            } => {
                let stream = reasoning_items.entry(output_index, item_id.as_deref());
                let output = *stream.output_index.get_or_insert(done_items.len() as u32);
                let part = stream.delta_part(kind, part_index);
                reasoning.push(u64::from(output), part, &delta);
                emit_reasoning(stream.delta_item_id(part), &delta, &mut timing)?;
            }
            StreamEvent::ToolInputDelta {
                output_index,
                item_id,
                delta,
            } => {
                let tool = output_index
                    .and_then(|index| tool_items.get(&index))
                    .or_else(|| {
                        let item_id = item_id.as_deref()?;
                        tool_items
                            .values()
                            .find(|tool| tool.item_id.as_deref() == Some(item_id))
                    });
                let Some(tool) = tool else {
                    continue;
                };
                let text = if observer.tool_input_deltas {
                    delta
                } else if withheld_input.due() {
                    Cow::Borrowed("")
                } else {
                    continue;
                };
                emit_tool_input(
                    events,
                    &mut timing,
                    call_index,
                    tool,
                    text,
                    &received,
                    published,
                )?;
            }
            StreamEvent::TextDone { output_index, text } => {
                let index = output_index.unwrap_or(0);
                let text = serde_json::from_str::<Text<'_>>(text.get())
                    .map_err(|source| ResponsesError::InvalidPayload {
                        source,
                        event: text.get().to_owned(),
                    })?
                    .0;
                let item = &*assistant_items
                    .entry(index)
                    .or_insert_with(|| AssistantStreamItem {
                        item_id: Some(ResponseItemId::with_suffix(
                            "msg",
                            nanocode_platform::Uuid::new_v5(&item_namespace, &index.to_be_bytes()),
                        )),
                        phase: None,
                    });
                let mut done = done_texts.remove(&index).unwrap_or_default();
                done.push_str(&text);
                done_message = Some(DoneMessage {
                    index,
                    item_id: item.item_id.clone(),
                    phase: item.phase,
                    text: done,
                });
            }
            StreamEvent::PartAdded { .. } | StreamEvent::PartDone { .. } => {}
            StreamEvent::ItemDone {
                output_index,
                mut item,
            } => {
                let index = output_index.unwrap_or(done_items.len() as u32);
                normalize_stream_item(&mut item, index, &item_namespace, &mut assistant_items);
                done_texts.remove(&index);
                emit_remaining_reasoning(index, &item, &mut timing)?;
                if let ResponseItem::Reasoning { id, .. } = &item {
                    reasoning_items.finish_item(index, id.as_ref());
                }
                if !emitted_message(&item, assistant_texts.remove(&index)) {
                    emit_assistant_message(events, call_index, &item)?;
                }
                done_items.push(item);
            }
            StreamEvent::Completed(response) => {
                let emitted_ids = done_items
                    .iter()
                    .filter_map(|item| item.id().cloned())
                    .collect::<std::collections::HashSet<_>>();
                let mut output_items = completed_output(response.output, done_items)?;
                for (index, item) in output_items.iter_mut().enumerate() {
                    normalize_stream_item(
                        item,
                        index as u32,
                        &item_namespace,
                        &mut assistant_items,
                    );
                    emit_remaining_reasoning(index as u32, item, &mut timing)?;
                    if item.id().is_some_and(|id| !emitted_ids.contains(id))
                        && !emitted_message(item, assistant_texts.remove(&(index as u32)))
                    {
                        emit_assistant_message(events, call_index, item)?;
                    }
                }
                let code_calls = code_calls(&output_items);
                let final_message = final_message(&output_items);
                let reported_service_tier = response.service_tier.map(Box::<str>::from);
                let output = GenerationOutput {
                    id: response.id,
                    reported_model: response
                        .model
                        .filter(|model| !model.trim().is_empty())
                        .or(reported_model),
                    status: response.status,
                    end_turn: response.end_turn,
                    final_message,
                    output_items,
                    code_calls,
                    usage: response.usage,
                    time_to_first_event_ns: timing.first_event_ns.unwrap_or_default(),
                    time_to_first_output_ns: timing.first_output_ns,
                    pipeline_stats: timing.pipeline,
                    timing: ResponseTiming {
                        first_event_ns: timing.first_event_model_ns,
                        first_output_ns: timing.first_output_model_ns,
                        response_completed_ns: timing.model_elapsed_ns(),
                        ..ResponseTiming::default()
                    },
                    hedge: HedgeOutcome::Unneeded,
                    service_tier: reported_service_tier
                        .as_deref()
                        .and_then(ServiceTier::from_reported),
                };
                return Ok(ReceivedGeneration {
                    output,
                    reported_service_tier,
                });
            }
            StreamEvent::Failure | StreamEvent::Other => {}
        }
    }
}

fn completed_output(
    output: Option<&RawValue>,
    done_items: Vec<ResponseItem>,
) -> Result<Vec<ResponseItem>, ResponsesError> {
    let Some(output) = output else {
        return Ok(done_items);
    };
    let invalid = |source| ResponsesError::InvalidPayload {
        source,
        event: output.get().to_owned(),
    };
    let headers =
        serde_json::from_str::<Vec<OutputItemHeader<'_>>>(output.get()).map_err(invalid)?;
    let streamed = headers.len() == done_items.len()
        && headers.iter().zip(&done_items).all(|(header, item)| {
            header
                .id
                .as_deref()
                .is_some_and(|id| item.id().is_some_and(|item_id| item_id.as_str() == id))
        });
    if headers.is_empty() || streamed {
        return Ok(done_items);
    }
    serde_json::from_str(output.get()).map_err(invalid)
}

struct ToolStreamItem {
    item_id: Option<String>,
    call_id: String,
    tool: String,
}

impl ToolStreamItem {
    fn of(item: &ResponseItem) -> Option<(Self, &str)> {
        let (id, call_id, name, namespace, input) = match item {
            ResponseItem::FunctionCall {
                id,
                call_id,
                name,
                namespace,
                arguments,
                ..
            } => (id, call_id, name, namespace, arguments),
            ResponseItem::CustomToolCall {
                id,
                call_id,
                name,
                namespace,
                input,
                ..
            } => (id, call_id, name, namespace, input),
            _ => return None,
        };
        Some((
            Self {
                item_id: id.as_deref().map(str::to_owned),
                call_id: call_id.to_string(),
                tool: qualified_tool_name(name, namespace.as_deref()),
            },
            input,
        ))
    }
}

#[must_use]
pub fn qualified_tool_name(name: &str, namespace: Option<&str>) -> String {
    let Some(namespace) = call_namespace(namespace) else {
        return name.to_owned();
    };
    if namespace.ends_with('_') || name.starts_with('_') {
        format!("{namespace}{name}")
    } else {
        format!("{namespace}__{name}")
    }
}

fn call_namespace(namespace: Option<&str>) -> Option<&str> {
    namespace.filter(|namespace| *namespace != crate::client::responses::DEFAULT_FUNCTION_NAMESPACE)
}

fn emit_tool_input(
    events: &EventSink,
    timing: &mut StreamTiming,
    call_index: u32,
    tool: &ToolStreamItem,
    text: Cow<'_, str>,
    received: &ReceivedText,
    published: Published,
) -> Result<(), ResponsesServiceError> {
    emit_display_delta(
        events,
        timing,
        AgentEventKind::ToolInputDelta,
        TextDeltaRef {
            model_call_index: call_index,
            item_id: None,
            call_id: Some(Cow::Borrowed(&tool.call_id)),
            tool: Some(Cow::Borrowed(&tool.tool)),
            phase: None,
            text,
            model_elapsed_ns: None,
        },
        received,
        published,
    )
}

fn emit_display_delta(
    events: &EventSink,
    timing: &mut StreamTiming,
    kind: AgentEventKind,
    mut delta: TextDeltaRef<'_>,
    received: &ReceivedText,
    published: Published,
) -> Result<(), ResponsesServiceError> {
    let payload_bytes = delta.text.len();
    timing.record_display_delta(received.received_ns, payload_bytes);
    delta.model_elapsed_ns = timing
        .model_started_ns
        .map(|started_ns| published.ready_ns.saturating_sub(started_ns));
    events.emit_text_delta(kind, delta, Some(received.received_ns))?;
    let emitted_ns = monotonic_now_ns();
    timing.pipeline.display_delta_emit_duration_ns = timing
        .pipeline
        .display_delta_emit_duration_ns
        .saturating_add(emitted_ns.saturating_sub(published.ready_ns));
    nanocode_trace::trace!(
        target: "nanocode_stream_timing",
        stage = "api_delta_emitted",
        request.id = events.request_id(),
        event.kind = ?kind,
        source.api.event.seq = published.api_event_seq,
        payload.bytes = payload_bytes,
        socket_to_agent_emit_ns = emitted_ns.saturating_sub(received.received_ns),
        "Responses display delta entered the agent event stream"
    );
    Ok(())
}

fn flush_display_deltas(
    events: &EventSink,
    timing: &mut StreamTiming,
) -> Result<(), ResponsesServiceError> {
    let started_ns = monotonic_now_ns();
    events.flush_deltas()?;
    timing.pipeline.display_delta_emit_duration_ns = timing
        .pipeline
        .display_delta_emit_duration_ns
        .saturating_add(monotonic_now_ns().saturating_sub(started_ns));
    Ok(())
}

fn normalize_stream_item(
    item: &mut ResponseItem,
    index: u32,
    namespace: &nanocode_platform::Uuid,
    known: &mut HashMap<u32, AssistantStreamItem>,
) {
    if let ResponseItem::Message {
        id,
        role: MessageRole::Assistant,
        phase,
        ..
    } = item
    {
        let stream = known.entry(index).or_insert_with(|| AssistantStreamItem {
            item_id: id.clone().or_else(|| {
                Some(ResponseItemId::with_suffix(
                    "msg",
                    nanocode_platform::Uuid::new_v5(namespace, &index.to_be_bytes()),
                ))
            }),
            phase: *phase,
        });
        *id = stream.item_id.clone();
        if phase.is_some() {
            stream.phase = *phase;
        } else {
            *phase = stream.phase;
        }
    }
}

fn emitted_message(item: &ResponseItem, emitted: Option<(Option<MessagePhase>, String)>) -> bool {
    matches!(
        (item, emitted),
        (
            ResponseItem::Message {
                role: MessageRole::Assistant,
                content,
                phase,
                ..
            },
            Some((emitted_phase, text)),
        ) if *phase == emitted_phase && output_text(content) == text
    )
}

fn emit_assistant_message(
    events: &EventSink,
    call_index: u32,
    item: &ResponseItem,
) -> Result<(), ResponsesServiceError> {
    let ResponseItem::Message {
        id,
        role: MessageRole::Assistant,
        content,
        phase,
        ..
    } = item
    else {
        return Ok(());
    };
    events.emit(
        AgentEventKind::AssistantMessage,
        AssistantMessage {
            model_call_index: call_index,
            item_id: id.as_deref(),
            phase: *phase,
            text: output_text(content),
        },
    )?;
    Ok(())
}

pub(crate) async fn receive_compaction<S>(
    source: &mut S,
    local: bool,
    stream: StreamContext<'_>,
) -> Result<CompactionOutput, ResponsesServiceError>
where
    S: ResponseEventSource,
{
    let StreamContext {
        transport,
        observer,
        credentials,
        call_index,
        progress,
        started_at,
    } = stream;
    let mut done_items = Vec::with_capacity(2);
    let mut timing = StreamTiming::new(started_at, None);
    let context = EventContext {
        transport,
        observer,
        credentials,
        phase: "compaction",
        call_index,
    };
    let responses = observer.wants_responses();

    loop {
        let was_primed = source.is_primed();
        let wait_started_ns = monotonic_now_ns();
        let received = progress.wait(source.next_text()).await??;
        let started_ns = monotonic_now_ns();
        timing.pipeline.receive_wait_duration_ns = timing
            .pipeline
            .receive_wait_duration_ns
            .saturating_add(started_ns.saturating_sub(wait_started_ns));
        let event = decode_received(&received, started_ns, &mut timing, responses, &mut None)?;
        if !was_primed && let Some(kind) = event.kind.as_deref() {
            progress.observe(kind);
            progress.check()?;
        }
        match publish_received(&context, &received, event, &mut timing)
            .await?
            .0
        {
            StreamEvent::ItemDone { item, .. } => done_items.push(item),
            StreamEvent::Completed(response) => {
                let done_items = completed_output(response.output, done_items)?;
                let (item, summary) = if local {
                    let summary = last_output_text(&done_items);
                    let item = crate::client::session::compaction::summary_message(
                        summary.as_deref().unwrap_or_default(),
                    );
                    (item, summary)
                } else {
                    let mut compactions = done_items
                        .into_iter()
                        .filter(|item| matches!(item, ResponseItem::Compaction { .. }));
                    let item = compactions.next();
                    let count = usize::from(item.is_some()) + compactions.count();
                    if count != 1 {
                        return Err(ResponsesServiceError::invalid_compaction(count));
                    }
                    let Some(item) = item else {
                        return Err(ResponsesServiceError::invalid_compaction(0));
                    };
                    (item, None)
                };
                return Ok(CompactionOutput {
                    id: response.id,
                    status: response.status,
                    item,
                    summary,
                    usage: response.usage,
                    time_to_first_event_ns: timing.first_event_ns.unwrap_or_default(),
                    time_to_first_output_ns: timing.first_output_ns,
                    pipeline_stats: timing.pipeline,
                    service_tier: response
                        .service_tier
                        .as_deref()
                        .and_then(ServiceTier::from_reported),
                });
            }
            _ => {}
        }
    }
}

fn code_calls(items: &[ResponseItem]) -> Vec<CodeCall> {
    let mut calls = Vec::with_capacity(items.len().min(4));
    for item in items {
        match item {
            ResponseItem::CustomToolCall {
                call_id,
                name,
                namespace,
                input,
                ..
            } => {
                calls.push(CodeCall {
                    call_id: call_id.to_string(),
                    name: name.to_string(),
                    namespace: call_namespace(namespace.as_deref()).map(str::to_owned),
                    input: input.to_string(),
                    kind: CodeCallKind::Custom,
                });
            }
            ResponseItem::FunctionCall {
                call_id,
                name,
                namespace,
                arguments,
                ..
            } => {
                calls.push(CodeCall {
                    call_id: call_id.to_string(),
                    name: name.to_string(),
                    namespace: call_namespace(namespace.as_deref()).map(str::to_owned),
                    input: arguments.to_string(),
                    kind: CodeCallKind::Function,
                });
            }
            ResponseItem::ToolSearchCall {
                call_id: Some(call_id),
                execution,
                arguments,
                ..
            } if execution.as_ref() == "client" => {
                calls.push(CodeCall {
                    call_id: call_id.to_string(),
                    name: "tool_search".to_owned(),
                    namespace: None,
                    input: arguments.as_value().to_string(),
                    kind: CodeCallKind::ToolSearch,
                });
            }
            _ => {}
        }
    }
    calls
}

fn last_output_text(items: &[ResponseItem]) -> Option<String> {
    items.iter().rev().find_map(|item| {
        let ResponseItem::Message {
            role: MessageRole::Assistant,
            content,
            ..
        } = item
        else {
            return None;
        };
        let text = output_text(content);
        (!text.is_empty()).then(|| text.into_owned())
    })
}

fn final_message(items: &[ResponseItem]) -> Option<String> {
    items.iter().rev().find_map(|item| {
        let ResponseItem::Message {
            role: MessageRole::Assistant,
            content,
            phase,
            ..
        } = item
        else {
            return None;
        };
        if *phase == Some(crate::client::MessagePhase::Commentary) {
            return None;
        }
        Some(output_text(content).into_owned())
    })
}

#[doc(hidden)]
pub const fn model_progress_deadline_for_sim() -> Duration {
    MODEL_PROGRESS_DEADLINE
}

#[doc(hidden)]
pub fn final_message_for_sim(items: &[ResponseItem]) -> Option<String> {
    final_message(items)
}

#[doc(hidden)]
pub fn decode_incomplete_end_turn_for_sim(raw: &str) -> Result<Option<bool>, String> {
    let (event, _) = decode_wire_event(raw, false).map_err(|error| error.to_string())?;
    match event {
        StreamEvent::Completed(completed) => Ok(completed.end_turn),
        _ => Ok(None),
    }
}

fn output_text(content: &[ContentItem]) -> Cow<'_, str> {
    let mut parts = content.iter().filter_map(|part| match part {
        ContentItem::OutputText { text, .. } | ContentItem::Refusal { refusal: text } => {
            Some(text.as_ref())
        }
        ContentItem::InputText { .. }
        | ContentItem::InputImage { .. }
        | ContentItem::InputImageFile { .. }
        | ContentItem::InputAudio { .. }
        | ContentItem::InputFile { .. } => None,
    });
    let Some(first) = parts.next() else {
        return Cow::Borrowed("");
    };
    match parts.next() {
        None => Cow::Borrowed(first),
        Some(second) => {
            let mut text = String::from(first);
            text.push_str(second);
            text.extend(parts);
            Cow::Owned(text)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl ResponseEventSource for nanocode_sync::mpsc::UnboundedReceiver<ReceivedText> {
        async fn next_text(&mut self) -> Result<ReceivedText, ResponsesError> {
            self.recv().await.ok_or(ResponsesError::UnexpectedEnd)
        }

        fn try_next_text(&mut self) -> Result<Option<ReceivedText>, ResponsesError> {
            Ok(self.try_recv().ok())
        }
    }

    #[test]
    fn hedged_stream_starts_before_first_output() {
        check_stream_starts(true);
    }

    #[test]
    fn unhedged_stream_starts_before_first_output() {
        check_stream_starts(false);
    }

    fn check_stream_starts(hedged: bool) {
        use crate::{
            __private::ManagedSessionState, Model, ModelConfig, ResponsesAttemptFactory,
            responses::RequestProfile,
        };
        use nanocode_sync::{FutureExt as _, mpsc};
        use std::sync::Arc;

        let (sink, mut events) = EventSink::channel("session".to_owned());
        let config = ModelConfig::for_sim(Model::Luna);
        let profile = RequestProfile::new("session", "key", Arc::default());
        let mut observer =
            ResponsesAttemptFactory::new(profile, sink.with_raw_api_events(false), Arc::default())
                .generation(
                    1,
                    &ManagedSessionState::new(Vec::new()).generation_request(),
                    Model::Luna,
                    config.thinking,
                    config.service_tier,
                )
                .observer;
        observer.raw_api_events = false;
        let (tx, mut source) = mpsc::unbounded_channel();
        let send = |text: &'static str, received_ns| {
            tx.send(ReceivedText {
                text: text.into(),
                received_ns,
                retry_receipt: crate::transport::RetryReceipt::now(),
            })
            .unwrap();
        };
        let mut run = std::pin::pin!(async {
            let starts = Starts::default();
            let progress = ProgressDeadline::new();
            let buffered = if hedged {
                first_output(&mut source, &observer.events, 1, &starts, &progress)
                    .await
                    .unwrap()
            } else {
                VecDeque::new()
            };
            receive(
                &mut Primed::new(buffered, &mut source),
                None,
                StreamContext {
                    transport: "https",
                    observer: &observer,
                    credentials: &Credentials::new(),
                    call_index: 1,
                    progress: &progress,
                    started_at: Instant::now(),
                },
                &starts,
                None,
            )
            .await
            .unwrap()
        });
        for (text, ns, kind) in [
            (
                r#"{"type":"response.created"}"#,
                1,
                AgentEventKind::ModelResponseStarted,
            ),
            (
                r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","summary":[]}}"#,
                2,
                AgentEventKind::ReasoningStarted,
            ),
        ] {
            send(text, ns);
            assert!(run.as_mut().now_or_never().is_none());
            let marker = events.try_recv_timed().expect("marker before more input");
            assert_eq!(marker.event.kind, kind);
            assert_eq!(marker.timing.source_received_ns, Some(ns));
            assert!(events.try_recv().is_none());
        }
        send(r#"{"type":"response.completed","response":{"id":"r"}}"#, 3);
        drop(tx);
        let received = run.now_or_never().unwrap();
        assert_eq!(received.output.pipeline_stats.event_count, 3);
        assert!(events.try_recv().is_none());
    }

    #[test]
    fn refusal_content_item_deserializes_and_extracts() {
        let item: ContentItem =
            serde_json::from_str(r#"{"type":"refusal","refusal":"I cannot help with that."}"#)
                .expect("refusal content item deserializes");
        assert!(matches!(
            item,
            ContentItem::Refusal { ref refusal } if &**refusal == "I cannot help with that."
        ));
        assert_eq!(
            output_text(std::slice::from_ref(&item)),
            "I cannot help with that."
        );

        let items = vec![ResponseItem::Message {
            id: None,
            status: None,
            phase: Some(MessagePhase::FinalAnswer),
            role: MessageRole::Assistant,
            content: vec![item],
            internal_chat_message_metadata_passthrough: None,
        }];
        assert_eq!(
            last_output_text(&items).as_deref(),
            Some("I cannot help with that.")
        );
        assert_eq!(
            final_message(&items).as_deref(),
            Some("I cannot help with that.")
        );
    }

    #[test]
    fn refusal_delta_and_done_decode_as_text_events() {
        let (delta_event, delta_resp) = decode_wire_event(
            r#"{"type":"response.refusal.delta","output_index":0,"delta":"Cannot comply"}"#,
            true,
        )
        .expect("refusal delta decodes");
        assert!(matches!(
            delta_event,
            StreamEvent::TextDelta {
                output_index: Some(0),
                ref delta,
            } if delta == "Cannot comply"
        ));
        assert!(matches!(
            delta_resp,
            Some(ResponseEvent::OutputTextDelta(ref text)) if text == "Cannot comply"
        ));

        let (done_event, done_resp) = decode_wire_event(
            r#"{"type":"response.refusal.done","output_index":0,"refusal":"Cannot comply."}"#,
            true,
        )
        .expect("refusal done decodes");
        assert!(done_resp.is_none());
        match done_event {
            StreamEvent::TextDone {
                output_index: Some(0),
                text,
            } => {
                let decoded: Text<'_> = serde_json::from_str(text.get()).expect("valid string");
                assert_eq!(decoded.0, "Cannot comply.");
            }
            _ => panic!("expected TextDone for response.refusal.done"),
        }
    }
}
