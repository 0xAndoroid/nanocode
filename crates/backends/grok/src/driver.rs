use crate::compaction::{
    CompactionStrategy, DEFAULT_COMPACTION_INPUT_RESERVE_TOKENS,
    build_compacted_history_with_recent, build_state_reminder, build_summary_prompt,
    estimate_tool_specs_tokens, extract_recent_messages, fit_conversation_to_budget,
    is_degenerate_summary, last_real_user_query, prepare_lossy_for_summarization,
    prepare_verbatim_for_summarization,
};
use crate::durability::{FAMILY, FORMAT, GrokCheckpoint};
use crate::fold::{
    GrokCompacted, GrokDecision, GrokFold, GrokPinnedTemplate, GrokStepOut, GrokToolOut,
};
use crate::nanotools::{NanoTools, ToolCallOutput};
use crate::prompts::{
    AUTO_CONTINUE_PROMPT, TODO_REMINDER, TURNS_BETWEEN_TODO_REMINDERS, TURNS_SINCE_TODO_WRITE,
    build_agents_md_reminder, build_system_prompt, build_user_info, wrap_user_query,
};
use crate::sim::{Mutation, mutated};
use nanocode_agent_config::configuration::run_failure;
use nanocode_agent_core::events::{
    AgentEventKind, AgentEventPublisher, RunFailure, RunFailureKind,
};
use nanocode_agent_core::input::{Prompt, PromptInput, UserInput};
use nanocode_agent_core::{
    AgentHandle, CostStatus, EstimatedUsdCost, GrokTokens, Lineage, ModelSelection, NanocodeError,
    ReportedTurnUsage, Result, ServiceTier, SessionCheckpoint, Thinking, TurnResult, TurnUsage,
    UsdAmount,
    backend::{BackendPrompt, BackendTurn, BackendTurnKey},
    estimate_grok_cost,
};
use nanocode_backend_grok_client::{
    Client, ContentPart, GrokError, GrokItem, GrokResponse, GrokToolCall, GrokUsage, HostedTool,
    IncompleteReason, ResponsesRequest, StreamDelta, ToolChoice,
    default_auto_compact_threshold_percent, default_context_window, estimate_items_tokens,
    normalize_model_id,
};
use nanocode_backend_grok_tools::Engine;
use nanocode_durability::{
    DurableOwner, EncodedPayload, StoreError, agent_error,
    facts::{
        BlockRef, Decision, DurableFold, EffectResult, Fact, FactLog, Folded, Input, InputKind,
        Intent, IntentTarget, Marker, ModelOut, Outcome, OwnedFact, TurnStatus, commit_fact,
        fold_facts,
    },
};
use nanocode_sync::future::{Either, select};
use nanocode_sync::{Atom, Signal, Slot};
use nanocode_tool_contracts::ToolContext;
use nanocode_tool_host::deadline::{Deadline, Reminders};
use nanocode_types::events::EventPayload;
use serde_json::value::{RawValue, to_raw_value};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

pub(crate) const OPEN: u8 = 0;
pub(crate) const CLOSING: u8 = 1;
pub(crate) const STOPPED: u8 = 2;
const TURNS_MAX: usize = 256;
const EMPTY_REPLIES_MAX: usize = 3;
const MAX_OVERFLOW_COMPACTION_RECOVERIES: u32 = 2;
const MAX_CONSECUTIVE_IDENTICAL_TOOL_ERRORS: usize = 8;
const EVENT_RESULT_BYTES: usize = 64 * 1024;
const NO_RESULT: &str = "Tool execution was interrupted before a result was recorded.";
const INTERRUPTED_RESULT: &str = "Tool execution cancelled by user.";
const INTERRUPTED_NOTE: &str =
    "<system-reminder>The previous turn was cancelled.</system-reminder>";

pub(crate) struct DriverConfig {
    pub(crate) session_id: String,
    pub(crate) lineage: Lineage,
    pub(crate) workspace: PathBuf,
    pub(crate) model: ModelSelection,
    pub(crate) thinking: Arc<Atom<Thinking>>,
    pub(crate) stopped: Arc<AtomicBool>,
    pub(crate) client: Client,
    pub(crate) instructions: Option<String>,
    pub(crate) max_output_tokens: Option<u32>,
    pub(crate) context_window_tokens: Option<u64>,
    pub(crate) auto_compact_token_limit: Option<u64>,
    pub(crate) compaction_strategy: CompactionStrategy,
    pub(crate) hosted_tools: Vec<HostedTool>,
    pub(crate) headless: bool,
    pub(crate) deadline: Option<Deadline>,
    pub(crate) engine: Engine,
    pub(crate) nano: NanoTools,
    pub(crate) handle: AgentHandle,
    pub(crate) durable: Option<Arc<DurableOwner>>,
    pub(crate) fact_log: Option<Arc<dyn FactLog>>,
    pub(crate) initial: Folded<GrokFold>,
}

#[derive(Clone)]
pub(crate) struct ActiveTurn {
    pub(crate) key: u64,
    pub(crate) cancel: Arc<Signal>,
}

#[derive(Clone)]
pub(crate) enum Queued {
    Steer { id: Option<String>, prompt: Prompt },
    Note(String),
    Thinking(Thinking),
}

pub(crate) struct Session {
    folded: Folded<GrokFold>,
    log: Option<Arc<dyn FactLog>>,
}

pub(crate) struct Inner {
    pub(crate) config: DriverConfig,
    pub(crate) life: AtomicU8,
    pub(crate) stopped: Arc<AtomicBool>,
    pub(crate) busy: AtomicBool,
    pub(crate) thinking: Arc<Atom<Thinking>>,
    pub(crate) auto_compact_limit: AtomicU64,
    pub(crate) active: Atom<Option<ActiveTurn>>,
    pub(crate) queue: Atom<Vec<Queued>>,
    pub(crate) published: Atom<Arc<GrokFold>>,
    session: Slot<Session>,
    deadline: Option<Reminders>,
}

struct Turn<'a> {
    prompt: &'a BackendPrompt,
    request_id: String,
    turn_id: String,
    instruction_revision: Option<u64>,
    cancel: &'a Signal,
    steers: u64,
    usage: GrokUsage,
    cost_nano_usd: Option<u64>,
    begun: bool,
}

enum Stepped {
    Tools(GrokResponse, u64),
    Reply(String),
    Cut,
    Empty,
}

fn raw(value: &impl serde::Serialize) -> Result<Box<RawValue>> {
    to_raw_value(value).map_err(NanocodeError::ExecutionPayload)
}

fn store_error(error: StoreError) -> NanocodeError {
    agent_error(error.into())
}

fn emit(events: &AgentEventPublisher, kind: AgentEventKind, payload: &Value) {
    if let Ok(encoded) = EventPayload::encode(payload) {
        drop(events.publish_next(kind, encoded));
    }
}

fn elapsed_ns(started: nanocode_platform::Instant) -> u64 {
    u64::try_from(nanocode_platform::elapsed(started).as_nanos()).unwrap_or(u64::MAX)
}

fn map_grok_error(error: GrokError) -> NanocodeError {
    match error {
        GrokError::ContextLengthExceeded(message) => {
            NanocodeError::InvalidRequest(format!("context_length_exceeded: {message}"))
        }
        GrokError::PayloadTooLarge(message) => {
            NanocodeError::InvalidRequest(format!("payload_too_large: {message}"))
        }
        GrokError::EncryptedContent(message) => {
            NanocodeError::InvalidRequest(format!("encrypted_content: {message}"))
        }
        GrokError::Auth(message) => NanocodeError::InvalidRequest(format!(
            "grok authentication error (HTTP 401): {message}"
        )),
        GrokError::RateLimited { message, .. } => {
            NanocodeError::InvalidRequest(format!("grok HTTP 429: {message}"))
        }
        GrokError::InvalidRequest(message) => NanocodeError::InvalidRequest(message),
        GrokError::Transient {
            status, message, ..
        } => {
            let prefix = status.map_or_else(
                || "grok transport error".to_owned(),
                |code| format!("grok HTTP {code}"),
            );
            NanocodeError::InvalidRequest(format!("{prefix}: {message}"))
        }
        GrokError::Incomplete { reason, detail } => {
            NanocodeError::InvalidRequest(format!("grok incomplete ({reason:?}): {detail}"))
        }
        GrokError::Stream(message) => {
            NanocodeError::InvalidRequest(format!("grok stream error: {message}"))
        }
        GrokError::Cancelled => NanocodeError::TurnCancelled,
    }
}

fn grok_failure(error: &NanocodeError) -> RunFailure {
    let text = error.to_string();
    if text.contains("HTTP 401") {
        return RunFailure::new(RunFailureKind::from_http_status(401));
    }
    if text.contains("HTTP 403") {
        return RunFailure::new(RunFailureKind::from_http_status(403));
    }
    if text.contains("HTTP 429") {
        return RunFailure::new(RunFailureKind::from_http_status(429));
    }
    run_failure(error)
}

async fn unless_cancelled<T>(cancel: &Signal, work: impl Future<Output = T>) -> Result<T> {
    match select(Box::pin(work), Box::pin(cancel.wait())).await {
        Either::Left((done, _)) => Ok(done),
        Either::Right(((), _)) => Err(NanocodeError::TurnCancelled),
    }
}

fn prompt_to_grok_item(prompt: &Prompt) -> GrokItem {
    match &prompt.instruction {
        PromptInput::Text(text) => GrokItem::user_text(wrap_user_query(text)),
        PromptInput::Content(items) => {
            let mut parts = Vec::new();
            let mut text_chunks = Vec::new();
            for item in items {
                match item {
                    UserInput::Text { text } => text_chunks.push(text.as_str()),
                    UserInput::Image { image_url, .. } => {
                        parts.push(ContentPart::Image {
                            url: image_url.clone(),
                        });
                    }
                    UserInput::File {
                        filename: Some(name),
                        ..
                    } => {
                        text_chunks.push(name.as_str());
                    }
                    _ => {}
                }
            }
            let joined = text_chunks.join("\n");
            if !joined.is_empty() {
                parts.insert(
                    0,
                    ContentPart::Text {
                        text: wrap_user_query(&joined),
                    },
                );
            }
            GrokItem::User {
                content: parts,
                synthetic: false,
            }
        }
    }
}

fn estimate_step_cost(model: &str, usage: &GrokUsage) -> Option<u64> {
    let normalized = normalize_model_id(model);
    let cost = estimate_grok_cost(
        &normalized,
        GrokTokens {
            input_tokens: usage.input_tokens,
            cached_input_tokens: usage.cached_input_tokens,
            output_tokens: usage.output_tokens,
            reasoning_output_tokens: usage.reasoning_tokens,
        },
    )?;
    Some(cost.amount().nano_usd())
}

impl Session {
    const fn state(&self) -> &GrokFold {
        self.folded.state()
    }

    async fn record(&mut self, fact: OwnedFact<GrokDecision>) -> Result<u64> {
        let Some(log) = self.log.clone() else {
            let seq = self.state().turn;
            self.folded
                .state_mut()
                .apply(seq, fact.seen())
                .map_err(|error| store_error(error.into()))?;
            return Ok(seq);
        };
        let folded = std::mem::take(&mut self.folded);
        let committed = match commit_fact(log.as_ref(), folded, fact.clone()).await {
            Err(StoreError::NotCommitted(_)) => {
                let folded = fold_facts::<GrokFold>(log.as_ref())
                    .await
                    .map_err(store_error)?;
                commit_fact(log.as_ref(), folded, fact).await
            }
            other => other,
        };
        match committed {
            Ok((folded, seq)) => {
                self.folded = folded;
                Ok(seq)
            }
            Err(error) => {
                self.folded = fold_facts::<GrokFold>(log.as_ref())
                    .await
                    .map_err(store_error)?;
                Err(store_error(error))
            }
        }
    }

    async fn decide(&mut self, decision: GrokDecision) -> Result<u64> {
        self.record(Fact::Decision(Decision::Backend(decision)))
            .await
    }

    async fn append(&mut self, items: Vec<GrokItem>) -> Result<()> {
        self.decide(GrokDecision::Appended { items })
            .await
            .map(drop)
    }

    async fn settle_calls(&mut self, text: &str) -> Result<usize> {
        let open = self.state().open_calls.clone();
        for call in &open {
            self.answer(call, GrokToolOut::failed(&call.name, text.to_owned()), 0)
                .await?;
        }
        Ok(open.len())
    }

    async fn answer(
        &mut self,
        call: &GrokToolCall,
        out: GrokToolOut,
        duration_ns: u64,
    ) -> Result<()> {
        let is_error = out.is_error;
        let encoded = raw(&out)?;
        self.record(Fact::EffectResult(EffectResult {
            call_id: call.id.clone(),
            output: encoded,
            duration_ns: Some(duration_ns),
            status: Some(if is_error { "failed" } else { "completed" }.to_owned()),
            tool: Some(call.name.clone()),
            structured_result: None,
        }))
        .await
        .map(drop)
    }
}

impl Turn<'_> {
    fn add_usage(&mut self, usage: &GrokUsage, cost_nano_usd: Option<u64>) {
        self.usage.add_assign(*usage);
        self.cost_nano_usd = self
            .cost_nano_usd
            .zip(cost_nano_usd)
            .map(|(total, delta)| total.saturating_add(delta));
    }

    fn usage(&self, model: &str) -> TurnUsage {
        let normalized = normalize_model_id(model);
        let tokens = GrokTokens {
            input_tokens: self.usage.input_tokens,
            cached_input_tokens: self.usage.cached_input_tokens,
            output_tokens: self.usage.output_tokens,
            reasoning_output_tokens: self.usage.reasoning_tokens,
        };
        let cost = estimate_grok_cost(&normalized, tokens).or_else(|| {
            let zero = UsdAmount::default();
            self.cost_nano_usd.map(|nano| {
                EstimatedUsdCost::new(
                    UsdAmount::from_nano_usd(nano),
                    zero,
                    zero,
                    zero,
                    ServiceTier::Standard,
                )
            })
        });
        let cost_status = if cost.is_some() {
            CostStatus::EstimatedFromUsage
        } else {
            CostStatus::Unpriced
        };
        TurnUsage::from_reported(ReportedTurnUsage {
            input_tokens: self.usage.input_tokens,
            cached_input_tokens: self.usage.cached_input_tokens,
            cache_write_input_tokens: 0,
            output_tokens: self.usage.output_tokens,
            reasoning_output_tokens: self.usage.reasoning_tokens,
            total_tokens: self.usage.context_tokens(),
            estimated_cost: cost,
            cost_status,
        })
    }
}

impl Inner {
    pub(crate) fn new(mut config: DriverConfig) -> Self {
        let folded = std::mem::take(&mut config.initial);
        let thinking = Arc::clone(&config.thinking);
        let stopped = Arc::clone(&config.stopped);
        let window = config
            .context_window_tokens
            .unwrap_or_else(|| default_context_window(config.model.as_str()));
        let default_pct = default_auto_compact_threshold_percent(config.model.as_str());
        let limit = config
            .auto_compact_token_limit
            .unwrap_or_else(|| window.saturating_mul(u64::from(default_pct)) / 100);
        Self {
            life: AtomicU8::new(OPEN),
            stopped,
            busy: AtomicBool::new(false),
            thinking,
            auto_compact_limit: AtomicU64::new(limit),
            active: Atom::new(None),
            queue: Atom::new(Vec::new()),
            published: Atom::new(Arc::new(folded.state().clone())),
            session: Slot::new(Some(Session {
                folded,
                log: config.fact_log.clone(),
            })),
            deadline: config.deadline.map(Reminders::new),
            config,
        }
    }

    pub(crate) fn life(&self) -> u8 {
        self.life.load(Ordering::Acquire)
    }

    fn stopping(&self, cancel: &Signal) -> bool {
        cancel.is_fired() || self.life() != OPEN
    }

    fn context_window(&self) -> u64 {
        self.config
            .context_window_tokens
            .unwrap_or_else(|| default_context_window(self.config.model.as_str()))
    }

    pub(crate) fn set_auto_compact_token_limit(&self, limit: Option<u64>) {
        let resolved = limit.unwrap_or_else(|| {
            let window = self.context_window();
            let pct = default_auto_compact_threshold_percent(self.config.model.as_str());
            window.saturating_mul(u64::from(pct)) / 100
        });
        self.auto_compact_limit.store(resolved, Ordering::Release);
    }

    pub(crate) fn checkpoint(&self) -> SessionCheckpoint {
        SessionCheckpoint::native(
            self.config.session_id.clone(),
            self.config.model.clone(),
            *self.thinking.get(),
            self.config.lineage.clone(),
            self.config.session_id.clone(),
            None,
            true,
            self.checkpoint_value(),
        )
    }

    fn checkpoint_value(&self) -> Value {
        serde_json::to_value(GrokCheckpoint {
            format: FORMAT.to_owned(),
            model: self.config.model.as_str().to_owned(),
            thinking: *self.thinking.get(),
            state: self.published.read(|state| (**state).clone()),
        })
        .unwrap_or_else(|error| unreachable!("a grok checkpoint encodes: {error}"))
    }

    pub(crate) async fn persist(&self) -> Result<()> {
        let Some(durable) = &self.config.durable else {
            return Ok(());
        };
        let encoded = EncodedPayload::encode(&self.checkpoint_value()).map_err(agent_error)?;
        durable
            .commit_checkpoint(encoded)
            .await
            .map_err(agent_error)
    }

    async fn publish(&self, session: &Session) -> Result<()> {
        self.published.set(Arc::new(session.state().clone()));
        self.persist().await
    }

    pub(crate) async fn decide_idle(&self, decision: GrokDecision) -> Result<bool> {
        if self.busy.swap(true, Ordering::AcqRel) {
            return Ok(false);
        }
        let Some(mut session) = self.session.take() else {
            self.busy.store(false, Ordering::Release);
            return Ok(false);
        };
        let decided = Self::decide_alone(&mut session, decision).await;
        let published = self.publish(&session).await;
        self.session.put(session);
        self.busy.store(false, Ordering::Release);
        decided.and(published).map(|()| true)
    }

    async fn decide_alone(session: &mut Session, decision: GrokDecision) -> Result<()> {
        if session.log.is_none() {
            return session.decide(decision).await.map(drop);
        }
        let turn = format!("idle-{}", nanocode_platform::uuid_v7());
        session
            .record(Fact::Input(Input {
                turn: turn.clone(),
                kind: InputKind::Harness,
                value: raw(&Value::Null)?,
                metadata: raw(&Value::Null)?,
                hand: None,
                first: None,
                session_id: None,
                item_id: None,
            }))
            .await?;
        let last = session.decide(decision).await?;
        session
            .record(Fact::Marker(Marker::Status {
                turn,
                status: TurnStatus::Finished {
                    last,
                    outcome: Outcome::Completed,
                    result: raw(&Value::Null)?,
                    cost_usd: None,
                },
            }))
            .await
            .map(drop)
    }

    pub(crate) async fn compact_idle(&self, instructions: Option<&str>) -> Result<()> {
        if self.busy.swap(true, Ordering::AcqRel) {
            return Err(NanocodeError::InvalidRequest(
                "cannot compact while a grok turn is active".into(),
            ));
        }
        let Some(mut session) = self.session.take() else {
            self.busy.store(false, Ordering::Release);
            return Err(NanocodeError::AgentStopped);
        };
        let outcome = self
            .run_compaction(&mut session, None, instructions, false)
            .await;
        let published = self.publish(&session).await;
        self.session.put(session);
        self.busy.store(false, Ordering::Release);
        outcome.and(published).map(drop)
    }

    fn ensure_template_sync(&self, state: &GrokFold) -> GrokPinnedTemplate {
        if let Some(template) = &state.template {
            return template.clone();
        }
        GrokPinnedTemplate {
            system_prompt: build_system_prompt(
                self.config.model.as_str(),
                self.config.headless,
                self.config.instructions.as_deref(),
            ),
            user_info: build_user_info(&self.config.workspace, nanocode_platform::unix_millis()),
            agents_md_reminder: build_agents_md_reminder(&self.config.workspace),
        }
    }

    fn payload(&self, extra: Value) -> Value {
        let mut payload = json!({
            "model": self.config.model.as_str(),
            "transport": "grok_responses",
            "orchestration": FAMILY,
        });
        if let (Some(payload), Value::Object(extra)) = (payload.as_object_mut(), extra) {
            payload.extend(extra);
        }
        payload
    }

    fn accepted(&self, turn: &Turn<'_>, item: &str, kind: &str, id: Option<&str>, prompt: &Prompt) {
        emit(
            &turn.prompt.events,
            AgentEventKind::InputAccepted,
            &json!({
                "session_id": self.config.session_id,
                "turn_id": turn.turn_id,
                "item_id": format!("{}:{item}", turn.turn_id),
                "kind": kind,
                "request_id": id,
                "input": prompt.instruction,
            }),
        );
    }

    fn steered(&self, turn: &mut Turn<'_>, id: Option<&str>, prompt: &Prompt) {
        let index = turn.steers;
        turn.steers += 1;
        let item = id.map_or_else(|| index.to_string(), str::to_owned);
        self.accepted(turn, &format!("steer:{item}"), "steer", id, prompt);
        emit(
            &turn.prompt.events,
            AgentEventKind::RunSteered,
            &json!({ "steer_index": index, "message_id": id }),
        );
    }

    pub(crate) fn start(self: &Arc<Self>, prompt: BackendPrompt) -> Result<BackendTurn> {
        if self.life() != OPEN {
            return Err(NanocodeError::AgentStopped);
        }
        if self.busy.swap(true, Ordering::AcqRel) {
            if !prompt.cancel_on_admission {
                return Err(NanocodeError::InvalidRequest(
                    "another grok turn is already running".into(),
                ));
            }
            let (inner, events) = (Arc::clone(self), prompt.events);
            return Ok(BackendTurn {
                request_id: prompt.request_id,
                result: Box::pin(async move {
                    let error = NanocodeError::TurnCancelled;
                    emit(
                        &events,
                        AgentEventKind::RunError,
                        &json!({ "message": error.to_string() }),
                    );
                    let failed = inner.payload(json!({
                        "status": "cancelled",
                        "failure": grok_failure(&error),
                        "duration_ns": 0_u64,
                    }));
                    emit(&events, AgentEventKind::RunFailed, &failed);
                    Err(error)
                }),
            });
        }
        let cancel = Arc::new(Signal::new());
        if prompt.cancel_on_admission {
            cancel.fire();
        }
        let BackendTurnKey(key) = prompt.key;
        self.active.set(Some(ActiveTurn {
            key,
            cancel: Arc::clone(&cancel),
        }));
        let request_id = prompt.request_id.clone();
        let (finished, outcome) = nanocode_sync::oneshot::channel();
        let run = Arc::clone(self).run(prompt, cancel);
        nanocode_platform::spawn(async move {
            drop(finished.send(run.await));
        });
        Ok(BackendTurn {
            request_id,
            result: Box::pin(
                async move { outcome.await.unwrap_or(Err(NanocodeError::AgentStopped)) },
            ),
        })
    }

    async fn run(
        self: Arc<Self>,
        prompt: BackendPrompt,
        cancel: Arc<Signal>,
    ) -> Result<TurnResult> {
        let started = nanocode_platform::now();
        let events = prompt.events.clone();
        let turn_id = events.turn_id().unwrap_or(events.request_id()).to_owned();
        let instruction_revision = if mutated(Mutation::InstructionRevisionDropped) {
            None
        } else {
            prompt.prompt.instruction_revision()
        };
        let mut turn = Turn {
            prompt: &prompt,
            request_id: prompt.request_id.clone().unwrap_or_default(),
            turn_id,
            instruction_revision,
            cancel: &cancel,
            steers: 0,
            usage: GrokUsage::default(),
            cost_nano_usd: Some(0),
            begun: false,
        };
        let outcome = match self.session.take() {
            Some(mut session) => {
                let outcome = self.turn(&mut session, &mut turn).await;
                let outcome = match self.close(&mut session, &turn, &outcome).await {
                    Ok(()) => outcome,
                    Err(error) => outcome.and(Err(error)),
                };
                self.session.put(session);
                outcome
            }
            None => Err(NanocodeError::AgentStopped),
        };
        self.active.set(None);
        self.busy.store(false, Ordering::Release);
        self.ended(&events, &turn, &outcome, elapsed_ns(started));
        outcome
    }

    async fn close(
        &self,
        session: &mut Session,
        turn: &Turn<'_>,
        outcome: &Result<TurnResult>,
    ) -> Result<()> {
        let interrupted = turn.begun
            && self.life() == OPEN
            && matches!(outcome, Err(NanocodeError::TurnCancelled));
        if interrupted {
            session.settle_calls(INTERRUPTED_RESULT).await?;
            session
                .append(vec![GrokItem::user_meta(INTERRUPTED_NOTE)])
                .await?;
        }
        if interrupted || outcome.is_ok() {
            session
                .decide(GrokDecision::TurnFinished {
                    request_id: turn.request_id.clone(),
                })
                .await?;
        }
        self.publish(session).await
    }

    fn ended(
        &self,
        events: &AgentEventPublisher,
        turn: &Turn<'_>,
        outcome: &Result<TurnResult>,
        duration_ns: u64,
    ) {
        let usage = turn.usage(self.config.model.as_str());
        match outcome {
            Ok(result) => emit(
                events,
                AgentEventKind::RunCompleted,
                &self.payload(json!({
                    "status": "completed",
                    "duration_ns": duration_ns,
                    "final_message": result.final_message,
                    "estimated_cost": usage.estimated_cost(),
                })),
            ),
            Err(error) => {
                let status = match error {
                    NanocodeError::TurnCancelled | NanocodeError::TurnStopped => "cancelled",
                    _ => "failed",
                };
                emit(
                    events,
                    AgentEventKind::RunError,
                    &json!({ "message": error.to_string() }),
                );
                emit(
                    events,
                    AgentEventKind::RunFailed,
                    &self.payload(json!({
                        "status": status,
                        "failure": grok_failure(error),
                        "duration_ns": duration_ns,
                        "estimated_cost": usage.estimated_cost(),
                    })),
                );
            }
        }
    }

    async fn begin(&self, session: &mut Session, turn: &mut Turn<'_>) -> Result<Option<String>> {
        self.config.nano.begin_turn();
        if session.state().template.is_none() {
            let template = self.ensure_template_sync(session.state());
            session.decide(GrokDecision::Template(template)).await?;
        }
        let resuming = turn.prompt.request_id.is_some()
            && session.state().active_turn.as_deref() == Some(turn.request_id.as_str());
        if self.stopping(turn.cancel) {
            return Err(NanocodeError::TurnCancelled);
        }
        let items = (!resuming).then(|| self.admitted(turn));
        let thinking = *self.thinking.get();
        emit(
            &turn.prompt.events,
            AgentEventKind::RunStarted,
            &self.payload(json!({
                "effort": thinking.as_str(),
                "reasoning_mode": if thinking == Thinking::None { "disabled" } else { "standard" },
            })),
        );
        session.settle_calls(NO_RESULT).await?;
        turn.begun = true;
        let Some(items) = items else {
            return Ok(session.state().reply.clone());
        };
        session
            .decide(GrokDecision::TurnStarted {
                request_id: turn.request_id.clone(),
                items,
                at_unix_ms: nanocode_platform::unix_millis(),
            })
            .await?;
        Ok(None)
    }

    fn admitted(&self, turn: &mut Turn<'_>) -> Vec<GrokItem> {
        let prompt = turn.prompt;
        self.accepted(
            turn,
            "prompt",
            "prompt",
            prompt.request_id.as_deref(),
            &prompt.prompt,
        );
        let mut items = vec![prompt_to_grok_item(&prompt.prompt)];
        for (id, steer) in &prompt.carried_steers {
            self.steered(turn, Some(id), steer);
            items.push(prompt_to_grok_item(steer));
        }
        items
    }

    async fn drain(&self, session: &mut Session, turn: &mut Turn<'_>) -> Result<()> {
        let queued = self.queue.update(std::mem::take);
        let mut items = Vec::new();
        for entry in queued {
            match entry {
                Queued::Steer { id, prompt } => {
                    if !mutated(Mutation::InstructionRevisionDropped)
                        && let Some(revision) = prompt.instruction_revision()
                    {
                        turn.instruction_revision = Some(revision);
                    }
                    self.steered(turn, id.as_deref(), &prompt);
                    items.push(prompt_to_grok_item(&prompt));
                }
                Queued::Note(text) => items.push(GrokItem::user_meta(text)),
                Queued::Thinking(thinking) => {
                    session.decide(GrokDecision::Settings { thinking }).await?;
                }
            }
        }
        if let Some(notice) = self.deadline.as_ref().and_then(Reminders::notice) {
            let text = format!("<system-reminder>{notice}</system-reminder>");
            emit(
                &turn.prompt.events,
                AgentEventKind::ContextNotice,
                &json!({ "role": "user", "text": &text }),
            );
            items.push(GrokItem::user_meta(text));
        }
        if !items.is_empty() {
            session.append(items).await?;
        }
        Ok(())
    }

    fn should_auto_compact(&self, state: &GrokFold) -> bool {
        let limit = self.auto_compact_limit.load(Ordering::Acquire);
        limit > 0 && state.context_tokens >= limit
    }

    async fn turn(&self, session: &mut Session, turn: &mut Turn<'_>) -> Result<TurnResult> {
        if let Some(reply) = self.begin(session, turn).await? {
            return Ok(self.replied(turn, reply));
        }
        let mut empty_replies = 0_usize;
        let mut overflow_recoveries = 0_u32;
        let mut last_error_sig: Option<String> = None;
        let mut consecutive_tool_errors = 0_usize;

        for _ in 0..TURNS_MAX {
            if self.stopping(turn.cancel) {
                return Err(NanocodeError::TurnCancelled);
            }
            self.drain(session, turn).await?;
            if self.should_auto_compact(session.state()) {
                self.run_compaction(session, Some(turn), None, true).await?;
            }

            let started = nanocode_platform::now();
            let response = match self.step(session, turn).await {
                Ok(response) => response,
                Err(GrokError::ContextLengthExceeded(_))
                    if overflow_recoveries < MAX_OVERFLOW_COMPACTION_RECOVERIES =>
                {
                    overflow_recoveries += 1;
                    self.run_compaction(session, Some(turn), None, true).await?;
                    continue;
                }
                Err(error) => return Err(map_grok_error(error)),
            };

            if response.incomplete == Some(IncompleteReason::MaxPromptTokens)
                && overflow_recoveries < MAX_OVERFLOW_COMPACTION_RECOVERIES
            {
                overflow_recoveries += 1;
                self.run_compaction(session, Some(turn), None, true).await?;
                continue;
            }

            let stepped = self
                .stepped(session, turn, response, elapsed_ns(started))
                .await?;
            let reply = match stepped {
                Stepped::Empty => {
                    empty_replies += 1;
                    if empty_replies >= EMPTY_REPLIES_MAX {
                        return Err(NanocodeError::MalformedResponse {
                            detail: "the grok model returned no assistant text or tool calls in 3 consecutive responses",
                        });
                    }
                    continue;
                }
                Stepped::Tools(response, seq) => {
                    self.run_tools(
                        session,
                        turn,
                        &response,
                        seq,
                        &mut last_error_sig,
                        &mut consecutive_tool_errors,
                    )
                    .await?;
                    self.maybe_append_todo_reminder(session).await?;
                    None
                }
                Stepped::Cut => {
                    session
                        .append(vec![GrokItem::user_meta(AUTO_CONTINUE_PROMPT)])
                        .await?;
                    None
                }
                Stepped::Reply(reply) => Some(reply),
            };
            empty_replies = 0;
            self.publish(session).await?;
            if let Some(reply) = reply
                && self.queue.read(Vec::is_empty)
            {
                return Ok(self.replied(turn, reply));
            }
        }
        Err(NanocodeError::InvalidRequest(format!(
            "max_turns={TURNS_MAX} reached"
        )))
    }

    async fn maybe_append_todo_reminder(&self, session: &mut Session) -> Result<()> {
        let state = session.state();
        if state.turns_since_todo >= TURNS_SINCE_TODO_WRITE
            && state.turns_since_todo_reminder >= TURNS_BETWEEN_TODO_REMINDERS
            && !self.config.engine.todos().is_empty()
        {
            session
                .append(vec![GrokItem::user_meta(TODO_REMINDER)])
                .await?;
        }
        Ok(())
    }

    async fn step(
        &self,
        session: &Session,
        turn: &Turn<'_>,
    ) -> std::result::Result<GrokResponse, GrokError> {
        let specs = self.config.nano.specs();
        let state = session.state();
        let req_id = format!("{}-{}", turn.request_id, state.turn);
        let request = ResponsesRequest {
            model: self.config.model.as_str(),
            session_id: &self.config.session_id,
            request_id: &req_id,
            turn_index: Some(state.turn),
            thinking: *self.thinking.get(),
            max_output_tokens: self.config.max_output_tokens,
            items: &state.items,
            tools: specs,
            hosted_tools: &self.config.hosted_tools,
            tool_choice: Some(ToolChoice::Auto),
            stream: true,
        };
        let events = &turn.prompt.events;
        let call = self
            .config
            .client
            .stream_responses(&request, |delta| match delta {
                StreamDelta::Text(text) => {
                    emit(
                        events,
                        AgentEventKind::AssistantDelta,
                        &json!({ "delta": text }),
                    );
                }
                StreamDelta::Thinking(text) => {
                    emit(
                        events,
                        AgentEventKind::ReasoningSummaryDelta,
                        &json!({ "delta": text }),
                    );
                }
            });
        match unless_cancelled(turn.cancel, call).await {
            Ok(result) => result,
            Err(_) => Err(GrokError::Cancelled),
        }
    }

    async fn stepped(
        &self,
        session: &mut Session,
        turn: &mut Turn<'_>,
        response: GrokResponse,
        duration_ns: u64,
    ) -> Result<Stepped> {
        let cost_nano_usd = response
            .usage
            .reported_cost_nano_usd()
            .or_else(|| estimate_step_cost(self.config.model.as_str(), &response.usage));
        turn.add_usage(&response.usage, cost_nano_usd);
        if !response.text.is_empty() && response.tool_calls.is_empty() {
            emit(
                &turn.prompt.events,
                AgentEventKind::AssistantMessage,
                &json!({ "text": &response.text }),
            );
        }
        let seq = session
            .record(Fact::ModelOut(ModelOut {
                turn: turn.request_id.clone(),
                response: raw(&GrokStepOut {
                    response: response.clone(),
                    cost_nano_usd,
                })?,
                content: None,
                duration_ns: Some(duration_ns),
                attempt: None,
                time_to_first_event_ns: None,
                time_to_first_output_ns: None,
                replayed: false,
            }))
            .await?;
        if !response.tool_calls.is_empty() {
            return Ok(Stepped::Tools(response, seq));
        }
        if response.incomplete == Some(IncompleteReason::MaxOutputTokens) {
            return Ok(Stepped::Cut);
        }
        Ok(match session.state().reply.clone() {
            Some(reply) => Stepped::Reply(reply),
            None => Stepped::Empty,
        })
    }

    async fn run_tools(
        &self,
        session: &mut Session,
        turn: &mut Turn<'_>,
        response: &GrokResponse,
        model_out: u64,
        last_error_sig: &mut Option<String>,
        consecutive_tool_errors: &mut usize,
    ) -> Result<()> {
        for (index, call) in response.tool_calls.iter().enumerate() {
            if self.stopping(turn.cancel) {
                return Err(NanocodeError::TurnCancelled);
            }
            let started = nanocode_platform::now();
            session
                .record(Fact::Intent(Intent {
                    turn: turn.prompt.request_id.clone(),
                    call_id: call.id.clone(),
                    tool: call.name.clone(),
                    target: IntentTarget::ToolUse(BlockRef {
                        model_out,
                        block: u32::try_from(index).unwrap_or(u32::MAX),
                    }),
                    cell: self.config.nano.is_cell(&call.name),
                }))
                .await?;
            let parsed_args: Value =
                serde_json::from_str(&call.arguments).unwrap_or_else(|_| json!({}));
            emit(
                &turn.prompt.events,
                AgentEventKind::ToolCall,
                &json!({ "call_id": call.id, "tool": call.name, "arguments": parsed_args }),
            );
            let (out, is_error) = self
                .execute_tool(turn, call, &parsed_args, session.state().turn)
                .await?;
            if is_error {
                let sig = format!("{}:{}:{}", call.name, call.arguments, out.text);
                if last_error_sig.as_deref() == Some(sig.as_str()) {
                    *consecutive_tool_errors += 1;
                } else {
                    *last_error_sig = Some(sig);
                    *consecutive_tool_errors = 1;
                }
                if *consecutive_tool_errors >= MAX_CONSECUTIVE_IDENTICAL_TOOL_ERRORS {
                    return Err(NanocodeError::InvalidRequest(format!(
                        "Repeated identical tool call failure for {} ({MAX_CONSECUTIVE_IDENTICAL_TOOL_ERRORS} times)",
                        call.name
                    )));
                }
            } else {
                *last_error_sig = None;
                *consecutive_tool_errors = 0;
            }
            let duration_ns = elapsed_ns(started);
            let shown = out.text.floor_char_boundary(EVENT_RESULT_BYTES);
            emit(
                &turn.prompt.events,
                AgentEventKind::ToolResult,
                &json!({
                    "call_id": call.id,
                    "tool": call.name,
                    "status": if is_error { "failed" } else { "completed" },
                    "duration_ns": duration_ns,
                    "result": &out.text[..shown],
                }),
            );
            let todos = (out.todo_written || (call.name == "todo_write" && !is_error))
                .then(|| self.config.engine.todos());
            session
                .answer(
                    call,
                    GrokToolOut {
                        tool_name: call.name.clone(),
                        output: out.text,
                        is_error,
                        images: out.images,
                        todo_written: out.todo_written,
                        todos,
                    },
                    duration_ns,
                )
                .await?;
        }
        Ok(())
    }

    async fn execute_tool(
        &self,
        turn: &Turn<'_>,
        call: &GrokToolCall,
        parsed_args: &Value,
        model_call_index: u64,
    ) -> Result<(ToolCallOutput, bool)> {
        let turn_id = turn.turn_id.clone();
        let context = ToolContext::new(
            self.config.model.as_str(),
            &self.config.session_id,
            &call.id,
            &[],
            0,
        )
        .with_turn_id(Some(&turn_id))
        .with_instruction_revision(turn.instruction_revision)
        .with_root_session_id(Some(&self.config.lineage.root_session_id));
        let call_fut = self.config.nano.call(
            &call.name,
            parsed_args,
            context,
            &turn.prompt.events,
            model_call_index,
        );
        match unless_cancelled(turn.cancel, call_fut).await? {
            Ok(output) => Ok((output, false)),
            Err(output) => Ok((output, true)),
        }
    }

    async fn run_compaction(
        &self,
        session: &mut Session,
        mut turn: Option<&mut Turn<'_>>,
        instructions: Option<&str>,
        auto_continue: bool,
    ) -> Result<()> {
        if session.state().template.is_none() {
            let template = self.ensure_template_sync(session.state());
            session.decide(GrokDecision::Template(template)).await?;
        }
        let template = self.ensure_template_sync(session.state());
        match self.config.compaction_strategy {
            CompactionStrategy::Server => {
                match self
                    .run_server_compaction(session, turn.as_deref_mut(), &template, auto_continue)
                    .await
                {
                    Ok(()) => Ok(()),
                    Err(NanocodeError::TurnCancelled) => Err(NanocodeError::TurnCancelled),
                    Err(_) => {
                        self.run_summary_compaction(
                            session,
                            turn,
                            &template,
                            instructions,
                            auto_continue,
                        )
                        .await
                    }
                }
            }
            CompactionStrategy::Summary => {
                self.run_summary_compaction(session, turn, &template, instructions, auto_continue)
                    .await
            }
        }
    }

    async fn run_server_compaction(
        &self,
        session: &mut Session,
        turn: Option<&mut Turn<'_>>,
        template: &GrokPinnedTemplate,
        auto_continue: bool,
    ) -> Result<()> {
        let req_id = format!("compact-server-{}", nanocode_platform::uuid_v7());
        let response = self
            .config
            .client
            .compact_responses(
                self.config.model.as_str(),
                &self.config.session_id,
                &req_id,
                &session.state().items,
            )
            .await
            .map_err(map_grok_error)?;
        let cost_nano_usd = response
            .usage
            .reported_cost_nano_usd()
            .or_else(|| estimate_step_cost(self.config.model.as_str(), &response.usage));
        let mut compacted_items = Vec::new();
        let has_system = response
            .output
            .iter()
            .any(|item| matches!(item, GrokItem::System { .. }));
        if !has_system {
            compacted_items.push(GrokItem::system(template.system_prompt.clone()));
        }
        let has_user_info = response
            .output
            .iter()
            .any(|item| item.user_text_joined().contains("<user_info>"));
        if !has_user_info {
            compacted_items.push(GrokItem::user_meta(template.user_info.clone()));
        }
        if let Some(agents) = &template.agents_md_reminder
            && !response
                .output
                .iter()
                .any(|item| item.user_text_joined() == *agents)
        {
            compacted_items.push(GrokItem::user_meta(agents.clone()));
        }
        compacted_items.extend(response.output);
        if let Some(reminder) = build_state_reminder(
            &self.config.engine.edited_paths(),
            &self.config.engine.todos(),
        ) {
            compacted_items.push(GrokItem::user_meta(reminder));
        }
        if auto_continue {
            compacted_items.push(GrokItem::user_meta(AUTO_CONTINUE_PROMPT));
        }
        let usage = if mutated(Mutation::CompactionUsageNotCounted) {
            GrokUsage::default()
        } else {
            response.usage
        };
        let recorded_cost = if mutated(Mutation::CompactionUsageNotCounted) {
            None
        } else {
            cost_nano_usd
        };
        if let Some(turn) = turn {
            turn.add_usage(&usage, recorded_cost);
            emit(
                &turn.prompt.events,
                AgentEventKind::ContextNotice,
                &json!({ "role": "user", "text": "Compacted conversation via Grok Responses /compact." }),
            );
        }
        session
            .decide(GrokDecision::Compacted(GrokCompacted {
                items: compacted_items,
                usage,
                cost_nano_usd: recorded_cost,
            }))
            .await
            .map(drop)
    }

    async fn run_summary_compaction(
        &self,
        session: &mut Session,
        turn: Option<&mut Turn<'_>>,
        template: &GrokPinnedTemplate,
        instructions: Option<&str>,
        auto_continue: bool,
    ) -> Result<()> {
        let specs = self.config.nano.specs();
        let summary_prompt = build_summary_prompt(instructions);
        let tool_tokens = estimate_tool_specs_tokens(specs);
        let fitted_budget = self
            .context_window()
            .saturating_sub(DEFAULT_COMPACTION_INPUT_RESERVE_TOKENS)
            .saturating_sub(tool_tokens)
            .max(8_000);
        let lossy_budget = (self.context_window().saturating_mul(7) / 10)
            .saturating_sub(tool_tokens)
            .max(8_000);
        let base_items = session.state().items.clone();
        let last_query = last_real_user_query(&base_items);
        let recent_messages = extract_recent_messages(&base_items, fitted_budget / 5);
        let verbatim = prepare_verbatim_for_summarization(&base_items);
        let start_stage: u8 = if estimate_items_tokens(&verbatim) > fitted_budget {
            1
        } else {
            0
        };
        let mut total_usage = GrokUsage::default();
        let mut total_cost = Some(0_u64);
        let mut raw_summary: Option<String> = None;

        'stages: for stage in start_stage..=2 {
            let mut input_items = match stage {
                0 => verbatim.clone(),
                1 => fit_conversation_to_budget(verbatim.clone(), fitted_budget),
                _ => prepare_lossy_for_summarization(&base_items, lossy_budget),
            };
            input_items.push(GrokItem::user_meta(summary_prompt.clone()));
            for attempt in 0_u8..3 {
                let req_id = format!(
                    "compact-s{stage}-a{attempt}-{}",
                    nanocode_platform::uuid_v7()
                );
                let request = ResponsesRequest {
                    model: self.config.model.as_str(),
                    session_id: &self.config.session_id,
                    request_id: &req_id,
                    turn_index: None,
                    thinking: *self.thinking.get(),
                    max_output_tokens: self.config.max_output_tokens,
                    items: &input_items,
                    tools: specs,
                    hosted_tools: &self.config.hosted_tools,
                    tool_choice: Some(ToolChoice::None),
                    stream: true,
                };
                let leak_events = turn
                    .as_deref()
                    .filter(|_| mutated(Mutation::CompactionSummaryLeaked))
                    .map(|t| t.prompt.events.clone());
                let result = self
                    .config
                    .client
                    .stream_responses(&request, |delta| {
                        if let (Some(events), StreamDelta::Text(text)) = (&leak_events, delta) {
                            emit(
                                events,
                                AgentEventKind::AssistantDelta,
                                &json!({ "delta": text }),
                            );
                        }
                    })
                    .await;
                match result {
                    Ok(response) => {
                        let step_cost = response.usage.reported_cost_nano_usd().or_else(|| {
                            estimate_step_cost(self.config.model.as_str(), &response.usage)
                        });
                        total_usage.add_assign(response.usage);
                        total_cost = total_cost
                            .zip(step_cost)
                            .map(|(acc, delta)| acc.saturating_add(delta));
                        if is_degenerate_summary(&response.text, response.usage.input_tokens) {
                            continue;
                        }
                        raw_summary = Some(response.text);
                        break 'stages;
                    }
                    Err(GrokError::ContextLengthExceeded(_)) if stage < 2 => {
                        continue 'stages;
                    }
                    Err(error) => return Err(map_grok_error(error)),
                }
            }
        }

        let summary_text = raw_summary.ok_or_else(|| {
            NanocodeError::InvalidRequest("grok compaction did not produce a valid summary".into())
        })?;
        let state_reminder = build_state_reminder(
            &self.config.engine.edited_paths(),
            &self.config.engine.todos(),
        );
        let compacted_items = build_compacted_history_with_recent(
            template.system_prompt.clone(),
            template.user_info.clone(),
            template.agents_md_reminder.clone(),
            last_query,
            recent_messages,
            &summary_text,
            state_reminder,
            auto_continue.then_some(AUTO_CONTINUE_PROMPT),
        );
        let usage = if mutated(Mutation::CompactionUsageNotCounted) {
            GrokUsage::default()
        } else {
            total_usage
        };
        let recorded_cost = if mutated(Mutation::CompactionUsageNotCounted) {
            None
        } else {
            total_cost
        };
        if let Some(turn) = turn {
            turn.add_usage(&usage, recorded_cost);
            emit(
                &turn.prompt.events,
                AgentEventKind::ContextNotice,
                &json!({ "role": "user", "text": "Compacted conversation into Grok Build summary." }),
            );
        }
        session
            .decide(GrokDecision::Compacted(GrokCompacted {
                items: compacted_items,
                usage,
                cost_nano_usd: recorded_cost,
            }))
            .await
            .map(drop)
    }

    fn replied(&self, turn: &Turn<'_>, final_message: String) -> TurnResult {
        TurnResult {
            request_id: turn.prompt.request_id.clone(),
            turn_id: Some(turn.turn_id.clone()),
            final_message,
            usage: Some(turn.usage(self.config.model.as_str())),
            boundary: None,
        }
    }

    pub(crate) async fn title(
        &self,
        content: &str,
        model: &ModelSelection,
    ) -> Result<Option<String>> {
        let Some(input) = nanocode_agent_core::title::input(content) else {
            return Ok(None);
        };
        let items = vec![
            GrokItem::system(nanocode_agent_core::title::INSTRUCTIONS),
            GrokItem::user_text(input),
        ];
        let req_id = format!("title-{}", nanocode_platform::uuid_v7());
        let request = ResponsesRequest {
            model: model.as_str(),
            session_id: "",
            request_id: &req_id,
            turn_index: None,
            thinking: Thinking::Low,
            max_output_tokens: Some(128),
            items: &items,
            tools: &[],
            hosted_tools: &[],
            tool_choice: None,
            stream: false,
        };
        let response = self
            .config
            .client
            .stream_responses(&request, |_| {})
            .await
            .map_err(map_grok_error)?;
        Ok(nanocode_agent_core::title::parse(&response.text))
    }
}
