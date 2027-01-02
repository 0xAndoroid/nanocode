use crate::durability::{FAMILY, FORMAT, FreehandCheckpoint};
use crate::fold::{FreehandDecision, FreehandFold, StepOut, Synced, Template, ToolOut};
use crate::machine::{Command, Fetched, Machine, Ran, transcript_path};
use crate::meter::{Spend, SpendCapReached, admit, list_price, status_line};
use crate::prompts::{
    BASH, BASH_TIMEOUT_SECS, BASH_TIMEOUT_SECS_MAX, CUT_OFF_RESULT, EMPTY_REPLIES_MAX,
    INTERRUPTED_NOTE, INTERRUPTED_RESULT, NO_RESULT, TURNS_MAX, bash_spec, no_result_note,
    system_prompt,
};
use crate::sim::{Mutation, mutated};
use crate::transcript;
use crate::wire::{Endpoints, StepRequest, Wire};
use nanocode_agent_config::configuration::run_failure;
use nanocode_agent_core::events::{
    AgentEventKind, AgentEventPublisher, RunFailure, RunFailureKind,
};
use nanocode_agent_core::input::{Prompt, PromptInput, UserInput};
use nanocode_agent_core::{
    AgentHandle, CostStatus, EstimatedUsdCost, Lineage, ModelSelection, NanocodeError,
    ReportedTurnUsage, Result, ServiceTier, SessionCheckpoint, Thinking, TurnResult, TurnUsage,
    UsdAmount,
    backend::{BackendPrompt, BackendTurn, BackendTurnKey},
};
use nanocode_durability::{
    DurableOwner, EncodedPayload, StoreError, agent_error,
    facts::{
        BlockRef, Decision, DurableFold, EffectResult, Fact, FactLog, Folded, Input, InputKind,
        Intent, IntentTarget, Marker, ModelOut, Outcome, OwnedFact, TurnStatus, commit_fact,
        fold_facts,
    },
};
use nanocode_model_wire::retry::{Cause, ProviderFailure};
use nanocode_model_wire::types::{
    CacheRetention, PiContent, PiModelResponse, PiToolCall, PiUsage, ProviderKind,
    UNPARSED_TOOL_ARGUMENTS_KEY, answered_status,
};
use nanocode_sync::future::{Either, select};
use nanocode_sync::{Atom, Signal, Slot};
use nanocode_tool_contracts::ToolContext;
use nanocode_tool_host::deadline::{Deadline, Reminders};
use nanocode_tool_host::runtime::ToolRuntime;
use nanocode_types::events::EventPayload;
use serde_json::value::{RawValue, to_raw_value};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

pub(crate) const OPEN: u8 = 0;
pub(crate) const CLOSING: u8 = 1;
pub(crate) const STOPPED: u8 = 2;
const RECEIVED_ARGUMENT_CHARS: usize = 500;
const REJECTION_CHARS: usize = 1_500;
const START_ATTEMPTS: u32 = 3;
const EVENT_RESULT_BYTES: usize = 64 * 1024;

pub(crate) struct DriverConfig {
    pub(crate) session_id: String,
    pub(crate) lineage: Lineage,
    pub(crate) workspace: PathBuf,
    pub(crate) directory: String,
    pub(crate) model: ModelSelection,
    pub(crate) thinking: Arc<Atom<Thinking>>,
    pub(crate) stopped: Arc<AtomicBool>,
    pub(crate) endpoints: Endpoints,
    pub(crate) wire: Wire,
    pub(crate) instructions: Option<String>,
    pub(crate) max_output_tokens: Option<u32>,
    pub(crate) window: Option<u64>,
    pub(crate) cache_retention: CacheRetention,
    pub(crate) headless: bool,
    pub(crate) deadline: Option<Deadline>,
    pub(crate) spend: Option<Arc<dyn Spend>>,
    pub(crate) spend_cap: Option<UsdAmount>,
    pub(crate) runtime: ToolRuntime,
    pub(crate) handle: AgentHandle,
    pub(crate) durable: Option<Arc<DurableOwner>>,
    pub(crate) fact_log: Option<Arc<dyn FactLog>>,
    pub(crate) initial: Folded<FreehandFold>,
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
    folded: Folded<FreehandFold>,
    log: Option<Arc<dyn FactLog>>,
}

pub(crate) struct Inner {
    pub(crate) config: DriverConfig,
    pub(crate) life: AtomicU8,
    pub(crate) stopped: Arc<AtomicBool>,
    pub(crate) busy: AtomicBool,
    pub(crate) thinking: Arc<Atom<Thinking>>,
    pub(crate) active: Atom<Option<ActiveTurn>>,
    pub(crate) queue: Atom<Vec<Queued>>,
    pub(crate) published: Atom<Arc<FreehandFold>>,
    session: Slot<Session>,
    model_calls: AtomicU32,
    deadline: Option<Reminders>,
}

struct Turn<'a> {
    prompt: &'a BackendPrompt,
    request_id: String,
    turn_id: String,
    cancel: &'a Signal,
    steers: u64,
    usage: PiUsage,
    cost_nano_usd: Option<u64>,
    notes: Vec<String>,
    begun: bool,
}

enum Stepped {
    Tools(PiModelResponse, u64),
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

impl Session {
    const fn state(&self) -> &FreehandFold {
        self.folded.state()
    }

    async fn record(&mut self, fact: OwnedFact<FreehandDecision>) -> Result<u64> {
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
                let folded = fold_facts::<FreehandFold>(log.as_ref())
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
                self.folded = fold_facts::<FreehandFold>(log.as_ref())
                    .await
                    .map_err(store_error)?;
                Err(store_error(error))
            }
        }
    }

    async fn decide(&mut self, decision: FreehandDecision) -> Result<u64> {
        self.record(Fact::Decision(Decision::Backend(decision)))
            .await
    }

    async fn append(&mut self, items: Vec<Value>) -> Result<()> {
        self.decide(FreehandDecision::Appended { items })
            .await
            .map(drop)
    }

    async fn settle_calls(&mut self, text: &str) -> Result<usize> {
        let open = self.state().open_calls.clone();
        for call in &open {
            self.answer(call, text.to_owned(), true, None, 0, 0).await?;
        }
        Ok(open.len())
    }

    async fn answer(
        &mut self,
        call: &PiToolCall,
        text: String,
        is_error: bool,
        synced: Option<Synced>,
        spent_nano_usd: u64,
        duration_ns: u64,
    ) -> Result<()> {
        let output = raw(&ToolOut {
            tool_name: call.name.clone(),
            content: vec![PiContent::Text { text }],
            is_error,
            success: !is_error,
            synced,
            spent_nano_usd,
        })?;
        self.record(Fact::EffectResult(EffectResult {
            call_id: call.id.clone(),
            output,
            duration_ns: Some(duration_ns),
            status: Some(if is_error { "failed" } else { "completed" }.to_owned()),
            tool: Some(call.name.clone()),
            structured_result: None,
        }))
        .await
        .map(drop)
    }
}

fn emit(events: &AgentEventPublisher, kind: AgentEventKind, payload: &Value) {
    if let Ok(encoded) = EventPayload::encode(payload) {
        drop(events.publish_next(kind, encoded));
    }
}

fn elapsed_ns(started: nanocode_platform::Instant) -> u64 {
    u64::try_from(nanocode_platform::elapsed(started).as_nanos()).unwrap_or(u64::MAX)
}

fn prompt_content(prompt: &Prompt) -> Vec<PiContent> {
    match &prompt.instruction {
        PromptInput::Text(text) => vec![PiContent::Text { text: text.clone() }],
        PromptInput::Content(items) => items
            .iter()
            .filter_map(|item| match item {
                UserInput::Text { text } => Some(PiContent::Text { text: text.clone() }),
                UserInput::Image { image_url, .. } => {
                    let (mime, data) = image_url.strip_prefix("data:")?.split_once(";base64,")?;
                    Some(PiContent::Image {
                        mime_type: mime.to_owned(),
                        data: data.to_owned(),
                    })
                }
                UserInput::File {
                    file_data,
                    filename,
                } => Some(PiContent::from_file_data(file_data, filename.as_deref())),
                _ => None,
            })
            .collect(),
    }
}

fn timeout_of(arguments: &Value) -> std::result::Result<u64, String> {
    let Some(timeout) = arguments.get("timeout_s").filter(|value| !value.is_null()) else {
        return Ok(BASH_TIMEOUT_SECS);
    };
    let secs = timeout
        .as_f64()
        .or_else(|| {
            timeout
                .as_str()?
                .trim()
                .parse::<u64>()
                .ok()
                .map(|secs| secs as f64)
        })
        .ok_or("bash: timeout_s must be a number of seconds; nothing was run")?;
    if !(1.0..=BASH_TIMEOUT_SECS_MAX as f64).contains(&secs) {
        return Err(format!(
            "bash: timeout_s must be between 1 and {BASH_TIMEOUT_SECS_MAX} seconds, got {timeout}; the command was not run"
        ));
    }
    Ok(secs as u64)
}

fn bash_call(call: &PiToolCall) -> std::result::Result<(String, u64), String> {
    if call.name != BASH {
        return Err(format!("unknown tool {}", call.name));
    }
    if let Some(unparsed) = call.arguments.get(UNPARSED_TOOL_ARGUMENTS_KEY) {
        let reason = unparsed
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("not an object");
        return Err(format!("bash: arguments are not valid JSON ({reason})"));
    }
    let Some(command) = call.arguments.get("command").and_then(Value::as_str) else {
        let received: String = call
            .arguments
            .to_string()
            .chars()
            .take(RECEIVED_ARGUMENT_CHARS)
            .collect();
        return Err(format!(
            "bash: missing or invalid argument(s) command; nothing was run. Received: {received}"
        ));
    };
    Ok((command.to_owned(), timeout_of(&call.arguments)?))
}

fn rejects_transcript(error: &NanocodeError) -> bool {
    match answered_status(error) {
        Some(status) => matches!(status, 400 | 422),
        None => {
            ProviderFailure::get(error).is_some_and(|failure| failure.cause() == Cause::Rejected)
        }
    }
}

fn failure(error: &NanocodeError) -> RunFailure {
    answered_status(error).map_or_else(
        || run_failure(error),
        |status| RunFailure::new(RunFailureKind::from_http_status(status)),
    )
}

fn spend_cap(error: &NanocodeError) -> Option<Value> {
    let NanocodeError::ExecutionPolicy { source, .. } = error else {
        return None;
    };
    Some(match source.downcast_ref::<SpendCapReached>()? {
        SpendCapReached::Exceeded {
            cap,
            spent,
            next_step,
        } => json!({
            "reached": "exceeded",
            "cap_usd": cap.as_f64(),
            "spent_usd": spent.as_f64(),
            "next_step_usd": next_step.as_f64(),
        }),
        SpendCapReached::Unpriced { cap, model } => json!({
            "reached": "unpriced",
            "cap_usd": cap.as_f64(),
            "model": model,
        }),
    })
}

async fn unless_cancelled<T>(cancel: &Signal, work: impl Future<Output = T>) -> Result<T> {
    match select(Box::pin(work), Box::pin(cancel.wait())).await {
        Either::Left((done, _)) => Ok(done),
        Either::Right(((), _)) => Err(NanocodeError::TurnCancelled),
    }
}

fn cut_off(response: &PiModelResponse) -> bool {
    response
        .stop_reason
        .as_deref()
        .is_some_and(|reason| ["max_tokens", "MAX_TOKENS", "incomplete"].contains(&reason))
}

fn paused(response: &PiModelResponse) -> bool {
    response.stop_reason.as_deref() == Some("pause_turn")
}

impl Turn<'_> {
    fn spent(&mut self, cost: Option<u64>) {
        self.cost_nano_usd = self
            .cost_nano_usd
            .zip(cost)
            .map(|(total, cost)| total.saturating_add(cost));
    }

    fn usage(&self, reported: bool) -> TurnUsage {
        let zero = UsdAmount::default();
        let cost = self.cost_nano_usd.map(|nano| {
            EstimatedUsdCost::new(
                UsdAmount::from_nano_usd(nano),
                zero,
                zero,
                zero,
                ServiceTier::Standard,
            )
        });
        let cost_status = match (&cost, reported) {
            (None, _) => CostStatus::Unpriced,
            (Some(_), true) => CostStatus::ReportedByProvider,
            (Some(_), false) => CostStatus::EstimatedFromUsage,
        };
        TurnUsage::from_reported(ReportedTurnUsage {
            input_tokens: self.usage.total_input_tokens(),
            cached_input_tokens: self.usage.cached_input_tokens,
            cache_write_input_tokens: self.usage.cache_write_input_tokens,
            output_tokens: self.usage.output_tokens,
            reasoning_output_tokens: self.usage.reasoning_output_tokens,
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
        Self {
            life: AtomicU8::new(OPEN),
            stopped,
            busy: AtomicBool::new(false),
            thinking,
            active: Atom::new(None),
            queue: Atom::new(Vec::new()),
            published: Atom::new(Arc::new(folded.state().clone())),
            session: Slot::new(Some(Session {
                folded,
                log: config.fact_log.clone(),
            })),
            model_calls: AtomicU32::new(0),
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

    fn spent_now(&self) -> Option<u64> {
        self.config
            .spend
            .as_ref()
            .and_then(|spend| spend.spent())
            .map(UsdAmount::nano_usd)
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
        serde_json::to_value(FreehandCheckpoint {
            format: FORMAT.to_owned(),
            model: self.config.model.as_str().to_owned(),
            thinking: *self.thinking.get(),
            state: self.published.read(|state| (**state).clone()),
        })
        .unwrap_or_else(|error| unreachable!("a freehand checkpoint encodes: {error}"))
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

    pub(crate) async fn decide_idle(&self, decision: FreehandDecision) -> Result<bool> {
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

    async fn decide_alone(session: &mut Session, decision: FreehandDecision) -> Result<()> {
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

    fn payload(&self, extra: Value) -> Value {
        let mut payload = json!({
            "model": self.config.model.as_str(),
            "transport": self.config.wire.protocol.transport_label(),
            "orchestration": FAMILY,
        });
        if let (Some(payload), Value::Object(extra)) = (payload.as_object_mut(), extra) {
            payload.extend(extra);
        }
        payload
    }

    async fn run(
        self: Arc<Self>,
        prompt: BackendPrompt,
        cancel: Arc<Signal>,
    ) -> Result<TurnResult> {
        let started = nanocode_platform::now();
        let events = prompt.events.clone();
        let turn_id = events.turn_id().unwrap_or(events.request_id()).to_owned();
        self.model_calls.store(0, Ordering::Release);
        let mut turn = Turn {
            prompt: &prompt,
            request_id: prompt.request_id.clone().unwrap_or_default(),
            turn_id,
            cancel: &cancel,
            steers: 0,
            usage: PiUsage::default(),
            cost_nano_usd: Some(0),
            notes: Vec::new(),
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
            let note = self.config.wire.note(INTERRUPTED_NOTE);
            session.append(vec![note]).await?;
        }
        if interrupted || outcome.is_ok() {
            session
                .decide(FreehandDecision::TurnFinished {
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
        let usage = turn.usage(self.spent_now().is_some());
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
                        "failure": failure(error),
                        "duration_ns": duration_ns,
                        "estimated_cost": usage.estimated_cost(),
                        "spend_cap": spend_cap(error),
                    })),
                );
            }
        }
    }

    async fn begin(&self, session: &mut Session, turn: &mut Turn<'_>) -> Result<Option<String>> {
        if session.state().template.is_none() {
            let wire = self.config.wire.clone();
            let system_prompt = system_prompt(
                &transcript_path(&self.config.directory),
                wire.image_part(),
                self.config.instructions.as_deref(),
            );
            session
                .decide(FreehandDecision::Template(Template {
                    system_prompt,
                    wire,
                }))
                .await?;
        }
        let resuming = turn.prompt.request_id.is_some()
            && session.state().active_turn.as_deref() == Some(turn.request_id.as_str());
        if self.stopping(turn.cancel) {
            return Err(NanocodeError::TurnCancelled);
        }
        let items = (!resuming).then(|| self.admitted(turn));
        self.started(turn);
        let unanswered = if mutated(Mutation::OpenCallUnsettled) {
            0
        } else {
            session.settle_calls(NO_RESULT).await?
        };
        if unanswered > 0 {
            turn.notes.push(no_result_note(unanswered));
        }
        if session.state().metered_turn < session.state().turn {
            self.meter(session, turn).await?;
        }
        turn.begun = true;
        let Some(items) = items else {
            return Ok(session.state().reply.clone());
        };
        session
            .decide(FreehandDecision::TurnStarted {
                request_id: turn.request_id.clone(),
                items,
                at_unix_ms: nanocode_platform::unix_millis(),
            })
            .await?;
        Ok(None)
    }

    fn admitted(&self, turn: &mut Turn<'_>) -> Vec<Value> {
        let prompt = turn.prompt;
        self.accepted(
            turn,
            "prompt",
            "prompt",
            prompt.request_id.as_deref(),
            &prompt.prompt,
        );
        let mut items = self.config.wire.user(prompt_content(&prompt.prompt));
        for (id, steer) in &prompt.carried_steers {
            self.steered(turn, Some(id), steer);
            items.extend(self.config.wire.user(prompt_content(steer)));
        }
        items
    }

    fn started(&self, turn: &Turn<'_>) {
        let thinking = *self.thinking.get();
        emit(
            &turn.prompt.events,
            AgentEventKind::RunStarted,
            &self.payload(json!({
                "effort": thinking.as_str(),
                "reasoning_mode": if thinking == Thinking::None { "disabled" } else { "standard" },
            })),
        );
    }

    async fn turn(&self, session: &mut Session, turn: &mut Turn<'_>) -> Result<TurnResult> {
        if let Some(reply) = self.begin(session, turn).await? {
            return Ok(self.replied(turn, reply));
        }
        let mut empty_replies = 0;
        for _ in 0..TURNS_MAX {
            if self.stopping(turn.cancel) {
                return Err(NanocodeError::TurnCancelled);
            }
            self.drain(session, turn).await?;
            admit(
                self.config.spend_cap,
                session.state(),
                self.config.model.as_str(),
            )?;
            let before = self.spent_now();
            let started = nanocode_platform::now();
            let response = match self.step(session, turn).await {
                Err(error) if session.state().before_edit.is_some() => {
                    self.reject_edit(session, turn, error).await?;
                    continue;
                }
                stepped => stepped?,
            };
            let stepped = self
                .stepped(session, turn, response, before, elapsed_ns(started))
                .await?;
            let reply = match stepped {
                Stepped::Empty => {
                    empty_replies += 1;
                    if empty_replies >= EMPTY_REPLIES_MAX {
                        return Err(NanocodeError::MalformedResponse {
                            detail: "the model returned no assistant text or tool calls in 3 consecutive responses",
                        });
                    }
                    continue;
                }
                Stepped::Tools(response, seq) => {
                    self.tools(session, turn, &response, seq).await?;
                    None
                }
                Stepped::Cut => None,
                Stepped::Reply(reply) => Some(reply),
            };
            empty_replies = 0;
            self.meter(session, turn).await?;
            match reply {
                Some(reply) if self.queue.read(Vec::is_empty) => {
                    return Ok(self.replied(turn, reply));
                }
                _ => {}
            }
        }
        Err(NanocodeError::InvalidRequest(format!(
            "max_turns={TURNS_MAX} reached"
        )))
    }

    fn replied(&self, turn: &Turn<'_>, final_message: String) -> TurnResult {
        TurnResult {
            request_id: turn.prompt.request_id.clone(),
            turn_id: Some(turn.turn_id.clone()),
            final_message,
            usage: Some(turn.usage(self.spent_now().is_some())),
            boundary: None,
        }
    }

    async fn drain(&self, session: &mut Session, turn: &mut Turn<'_>) -> Result<()> {
        let queued = self.queue.update(std::mem::take);
        let mut items = Vec::new();
        for queued in queued {
            match queued {
                Queued::Steer { id, prompt } => {
                    self.steered(turn, id.as_deref(), &prompt);
                    items.extend(self.config.wire.user(prompt_content(&prompt)));
                }
                Queued::Note(text) => items.push(self.config.wire.note(&text)),
                Queued::Thinking(thinking) => {
                    session
                        .decide(FreehandDecision::Settings { thinking })
                        .await?;
                }
            }
        }
        if let Some(notice) = self.deadline.as_ref().and_then(Reminders::notice) {
            items.push(self.noticed(turn, &format!("[harness] {notice}")));
        }
        if items.is_empty() {
            return Ok(());
        }
        session.append(items).await
    }

    fn noticed(&self, turn: &Turn<'_>, text: &str) -> Value {
        emit(
            &turn.prompt.events,
            AgentEventKind::ContextNotice,
            &json!({ "role": "user", "text": text }),
        );
        self.config.wire.note(text)
    }

    async fn step(&self, session: &Session, turn: &Turn<'_>) -> Result<PiModelResponse> {
        self.reachable()?;
        let state = session.state();
        let tools = [bash_spec()];
        let request = StepRequest {
            session_id: &self.config.session_id,
            system_prompt: state
                .template
                .as_ref()
                .map_or("", |template| template.system_prompt.as_str()),
            items: &state.items,
            tools: &tools,
            thinking: *self.thinking.get(),
            max_output_tokens: self.config.max_output_tokens,
            cache_retention: self.config.cache_retention,
            headless: self.config.headless,
            model_call_index: self.model_calls.fetch_add(1, Ordering::AcqRel),
        };
        let call = self
            .config
            .wire
            .call(&self.config.endpoints, &request, &turn.prompt.events);
        unless_cancelled(turn.cancel, call).await?
    }

    fn reachable(&self) -> Result<()> {
        let tools = self
            .config
            .runtime
            .try_model_specs(&self.config.session_id)
            .map_err(NanocodeError::InvalidRequest)?;
        if tools.iter().any(|tool| tool.name() == BASH) {
            return Ok(());
        }
        let names: Vec<&str> = tools.iter().map(|tool| tool.name()).collect();
        Err(NanocodeError::InvalidRequest(format!(
            "the freehand harness runs commands through a hand's bash tool, and this session's tools are: {}",
            names.join(", ")
        )))
    }

    async fn reject_edit(
        &self,
        session: &mut Session,
        turn: &Turn<'_>,
        error: NanocodeError,
    ) -> Result<()> {
        if !rejects_transcript(&error) || mutated(Mutation::RejectedEditKept) {
            return Err(error);
        }
        session.decide(FreehandDecision::EditRejected).await?;
        let reason = answered_status(&error).map_or_else(
            || "stream validation".to_owned(),
            |status| format!("HTTP {status}"),
        );
        let detail: String = error.to_string().chars().take(REJECTION_CHARS).collect();
        let note = self.noticed(
            turn,
            &format!(
                "[harness] the API rejected your edited transcript ({reason}); the last accepted transcript was restored. Error: {detail}"
            ),
        );
        session.append(vec![note]).await
    }

    fn cost(&self, before: Option<u64>, usage: &PiUsage) -> Option<u64> {
        match self.spent_now() {
            Some(now) => Some(now.saturating_sub(before.unwrap_or_default())),
            None => list_price(
                self.config.model.as_str(),
                usage,
                self.config.cache_retention,
            )
            .map(UsdAmount::nano_usd),
        }
    }

    async fn stepped(
        &self,
        session: &mut Session,
        turn: &mut Turn<'_>,
        mut response: PiModelResponse,
        before: Option<u64>,
        duration_ns: u64,
    ) -> Result<Stepped> {
        let cost_nano_usd = self.cost(before, &response.usage);
        turn.usage.accumulate(&response.usage);
        turn.spent(cost_nano_usd);
        response
            .reported_model
            .get_or_insert_with(|| self.config.model.as_str().to_owned());
        response.provider.get_or_insert(self.config.wire.protocol);
        if response.stop_reason.as_deref() == Some("refusal") {
            response.content.clear();
        }
        let seq = session
            .record(Fact::ModelOut(ModelOut {
                turn: turn.request_id.clone(),
                response: raw(&StepOut {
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
        if response.stop_reason.as_deref() == Some("refusal") {
            return Err(NanocodeError::InvalidRequest(
                "the model's safety classifier declined this turn; nothing from that response was kept or run".into(),
            ));
        }
        let cut = cut_off(&response);
        if cut {
            turn.notes.push(format!(
                "[harness] the model response was cut off: {}",
                json!({ "reason": response.stop_reason })
            ));
        }
        if !response.tool_calls().is_empty() {
            return Ok(Stepped::Tools(response, seq));
        }
        if cut || paused(&response) {
            return Ok(Stepped::Cut);
        }
        Ok(match session.state().reply.clone() {
            Some(reply) => Stepped::Reply(reply),
            None => Stepped::Empty,
        })
    }

    async fn tools(
        &self,
        session: &mut Session,
        turn: &mut Turn<'_>,
        response: &PiModelResponse,
        model_out: u64,
    ) -> Result<()> {
        let cut = self.config.wire.protocol == ProviderKind::Anthropic && cut_off(response);
        for (index, call) in response.tool_calls().iter().enumerate() {
            if self.stopping(turn.cancel) {
                return Err(NanocodeError::TurnCancelled);
            }
            let started = nanocode_platform::now();
            let parsed = if cut {
                Err(CUT_OFF_RESULT.to_owned())
            } else {
                bash_call(call)
            };
            self.intend(session, turn, call, model_out, index).await?;
            let before = self.spent_now().unwrap_or_default();
            let done = match parsed {
                Err(reason) => Done::failed(reason),
                Ok((command, timeout_secs)) => {
                    let command = Command {
                        script: &command,
                        timeout_secs,
                        output_name: format!("t{:03}_c{}.txt", session.state().turn, index + 1),
                    };
                    self.bash(session, turn, call, &command).await?
                }
            };
            let spent = self.spent_now().unwrap_or_default().saturating_sub(before);
            turn.spent(Some(spent));
            self.finish_call(session, turn, call, done, spent, elapsed_ns(started))
                .await?;
        }
        Ok(())
    }

    async fn intend(
        &self,
        session: &mut Session,
        turn: &Turn<'_>,
        call: &PiToolCall,
        model_out: u64,
        index: usize,
    ) -> Result<()> {
        if call.name == BASH {
            session
                .record(Fact::Intent(Intent {
                    turn: turn.prompt.request_id.clone(),
                    call_id: call.id.clone(),
                    tool: call.name.clone(),
                    target: IntentTarget::ToolUse(BlockRef {
                        model_out,
                        block: u32::try_from(index).unwrap_or(u32::MAX),
                    }),
                    cell: false,
                }))
                .await?;
        }
        emit(
            &turn.prompt.events,
            AgentEventKind::ToolCall,
            &json!({ "call_id": call.id, "tool": call.name, "arguments": call.arguments }),
        );
        Ok(())
    }

    async fn finish_call(
        &self,
        session: &mut Session,
        turn: &mut Turn<'_>,
        call: &PiToolCall,
        done: Done,
        spent: u64,
        duration_ns: u64,
    ) -> Result<()> {
        let shown = done.text.floor_char_boundary(EVENT_RESULT_BYTES);
        emit(
            &turn.prompt.events,
            AgentEventKind::ToolResult,
            &json!({
                "call_id": call.id,
                "tool": call.name,
                "status": if done.is_error { "failed" } else { "completed" },
                "duration_ns": duration_ns,
                "result": &done.text[..shown],
            }),
        );
        session
            .answer(
                call,
                done.text,
                done.is_error,
                done.synced,
                spent,
                duration_ns,
            )
            .await?;
        match done.edit {
            Some(edit) => self.adopt(session, turn, edit).await,
            None => Ok(()),
        }
    }

    async fn bash(
        &self,
        session: &mut Session,
        turn: &mut Turn<'_>,
        call: &PiToolCall,
        command: &Command<'_>,
    ) -> Result<Done> {
        let turn_id = turn.turn_id.clone();
        let context = ToolContext::new(
            self.config.model.as_str(),
            &self.config.session_id,
            &call.id,
            &[],
            0,
        )
        .with_turn_id(Some(&turn_id))
        .with_root_session_id(Some(&self.config.lineage.root_session_id));
        let machine = Machine {
            runtime: &self.config.runtime,
            context,
            directory: &self.config.directory,
        };
        let mut synced = session.state().synced.clone();
        for _ in 0..START_ATTEMPTS {
            let state = session.state();
            let attempt = self.attempt(state, &machine, command, synced.as_ref());
            match unless_cancelled(turn.cancel, attempt).await? {
                Ok(Attempt::Done(done)) => return Ok(done),
                Ok(Attempt::Stale(None)) => synced = None,
                Ok(Attempt::Stale(Some(edit))) => {
                    synced = Some(edit.covers.synced(edit.sum.clone(), false));
                    let unedited = edit
                        .items
                        .as_ref()
                        .is_ok_and(|items| state.items.starts_with(items));
                    if !unedited {
                        self.adopt(session, turn, edit).await?;
                    }
                }
                Err(error) => {
                    return Ok(Done::failed(format!(
                        "bash: the tool call failed ({error})"
                    )));
                }
            }
        }
        Ok(Done::failed(
            "bash: the transcript kept changing while the command waited to start; it was not run"
                .to_owned(),
        ))
    }

    async fn attempt(
        &self,
        state: &FreehandFold,
        machine: &Machine<'_>,
        command: &Command<'_>,
        synced: Option<&Synced>,
    ) -> std::result::Result<Attempt, String> {
        let protocol = self.config.wire.protocol;
        let Ran::Finished {
            shown,
            before,
            after,
        } = machine.run(command, protocol, &state.items, synced).await?
        else {
            let covers = state
                .synced
                .as_ref()
                .map_or_else(Covers::default, |synced| Covers {
                    on_disk: synced.items,
                    tail_start: synced.tail_start,
                });
            return Ok(Attempt::Stale(
                self.fetch_edit(machine, state, covers).await.ok(),
            ));
        };
        let covers = Covers {
            on_disk: state.items.len(),
            tail_start: state.step_start,
        };
        let edit = if before == after {
            None
        } else {
            Some(match self.fetch_edit(machine, state, covers).await {
                Ok(edit) => edit,
                Err(error) => Edit {
                    items: Err(error),
                    sum: after.clone(),
                    covers,
                },
            })
        };
        let canonical = edit.is_none();
        let sum = edit.as_ref().map_or(after, |edit| edit.sum.clone());
        Ok(Attempt::Done(Done {
            text: shown,
            is_error: false,
            synced: Some(covers.synced(sum, canonical)),
            edit,
        }))
    }

    async fn fetch_edit(
        &self,
        machine: &Machine<'_>,
        state: &FreehandFold,
        covers: Covers,
    ) -> std::result::Result<Edit, String> {
        let protocol = self.config.wire.protocol;
        let Fetched { bytes, sum } = machine
            .fetch(&transcript_path(&self.config.directory))
            .await?;
        let mut items = match transcript::parse(&bytes) {
            Ok(items) => items,
            Err(error) => {
                return Ok(Edit {
                    items: Err(error),
                    sum,
                    covers,
                });
            }
        };
        let known = transcript::images(protocol, &state.items);
        let mut images = BTreeMap::new();
        for pointer in transcript::pointers(protocol, &mut items) {
            if images.contains_key(&pointer) {
                continue;
            }
            let image = match known.get(&pointer) {
                Some(image) => Ok(image.clone()),
                None => self.read_image(machine, &pointer).await,
            };
            images.insert(pointer, image);
        }
        transcript::hydrate(protocol, &mut items, &images);
        Ok(Edit {
            items: Ok(items),
            sum,
            covers,
        })
    }

    async fn read_image(
        &self,
        machine: &Machine<'_>,
        pointer: &str,
    ) -> std::result::Result<transcript::Image, String> {
        let path = pointer.strip_prefix("file://").unwrap_or(pointer);
        let bytes = machine.fetch(path).await?.bytes;
        let mime =
            transcript::mime_of(&bytes).ok_or("not a supported PNG, JPEG, GIF or WEBP image.")?;
        Ok(transcript::Image {
            mime: mime.to_owned(),
            data: nanocode_sys::base64::STANDARD.encode(&bytes),
        })
    }

    async fn adopt(&self, session: &mut Session, turn: &mut Turn<'_>, edit: Edit) -> Result<()> {
        let edited = match edit.items {
            Ok(edited) => edited,
            Err(error) => {
                turn.notes.push(format!(
                    "[harness] transcript.json was edited but could not be loaded ({error}); the previous transcript is used."
                ));
                return Ok(());
            }
        };
        if mutated(Mutation::TranscriptEditDropped) {
            return Ok(());
        }
        let state = session.state();
        let before = edit.covers.on_disk;
        let after = edited.len();
        let adopted = transcript::adopt(
            self.config.wire.protocol,
            &state.items,
            state.step_start.min(edit.covers.tail_start),
            edit.covers.on_disk,
            edited,
        );
        let kept = if adopted.kept > 0 {
            format!(
                "; the {} items of the current turn were appended after them",
                adopted.kept
            )
        } else {
            String::new()
        };
        turn.notes.push(format!(
            "[harness] loaded your edited transcript.json ({before} -> {after} items{kept})."
        ));
        let decision = FreehandDecision::Edited {
            items: adopted.items,
            kept: adopted.kept,
            synced: Synced {
                sum: edit.sum,
                items: after,
                tail_start: after,
                canonical: false,
            },
        };
        if mutated(Mutation::TranscriptEditUnrecorded) {
            return session
                .folded
                .state_mut()
                .apply(0, Fact::Decision(Decision::Backend(&decision)))
                .map_err(|error| store_error(error.into()));
        }
        session.decide(decision).await.map(drop)
    }

    async fn meter(&self, session: &mut Session, turn: &mut Turn<'_>) -> Result<()> {
        let mut items = Vec::new();
        if !turn.notes.is_empty() {
            let notes = std::mem::take(&mut turn.notes).join("\n");
            items.push(self.noticed(turn, &notes));
        }
        if !mutated(Mutation::StatusLineOmitted) {
            let line = status_line(
                session.state(),
                self.config.window,
                nanocode_platform::unix_millis(),
            );
            items.push(self.noticed(turn, &line));
        }
        session.decide(FreehandDecision::Metered { items }).await?;
        self.publish(session).await
    }

    pub(crate) async fn title(
        &self,
        content: &str,
        model: &ModelSelection,
        cache_retention: CacheRetention,
    ) -> Result<Option<String>> {
        let Some(input) = nanocode_agent_core::title::input(content) else {
            return Ok(None);
        };
        let wire = Wire::choose(model.as_str(), &self.config.endpoints)?;
        let items = wire.user(vec![PiContent::Text { text: input }]);
        let (runtime, _events) =
            nanocode_agent_core::backend::BackendRuntime::new(self.config.session_id.clone());
        let request = StepRequest {
            session_id: "",
            system_prompt: nanocode_agent_core::title::INSTRUCTIONS,
            items: &items,
            tools: &[],
            thinking: Thinking::Low,
            max_output_tokens: None,
            cache_retention,
            headless: self.config.headless,
            model_call_index: 0,
        };
        let response = wire
            .call(&self.config.endpoints, &request, &runtime.events())
            .await?;
        Ok(nanocode_agent_core::title::parse(&response.text()))
    }

    pub(crate) fn start(self: &Arc<Self>, prompt: BackendPrompt) -> Result<BackendTurn> {
        if self.life() != OPEN {
            return Err(NanocodeError::AgentStopped);
        }
        if self.busy.swap(true, Ordering::AcqRel) {
            if !prompt.cancel_on_admission {
                return Err(NanocodeError::InvalidRequest(
                    "another freehand turn is already running".into(),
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
                        "failure": run_failure(&error),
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
}

struct Edit {
    items: std::result::Result<Vec<Value>, String>,
    sum: String,
    covers: Covers,
}

#[derive(Clone, Copy, Default)]
struct Covers {
    on_disk: usize,
    tail_start: usize,
}

impl Covers {
    const fn synced(self, sum: String, canonical: bool) -> Synced {
        Synced {
            sum,
            items: self.on_disk,
            tail_start: self.tail_start,
            canonical,
        }
    }
}

enum Attempt {
    Done(Done),
    Stale(Option<Edit>),
}

struct Done {
    text: String,
    is_error: bool,
    synced: Option<Synced>,
    edit: Option<Edit>,
}

impl Done {
    const fn failed(text: String) -> Self {
        Self {
            text,
            is_error: true,
            synced: None,
            edit: None,
        }
    }
}
