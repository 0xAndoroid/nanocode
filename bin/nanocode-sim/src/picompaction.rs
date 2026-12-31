mod attempt;
mod overflow;
mod turn;

use std::{
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Agent, ForkRequest, Nanocode, NanocodeError, PromptRequest, Thinking, Tools, Turn, TurnControl,
    compaction::{
        CompactionFailure, CompactionOutcome, CompactionReceipt, CompactionTicket, Stale,
        SummaryUsage,
    },
    gates::PiFold,
    pi::{AnthropicEndpoint, GoogleEndpoint, Pi, PiBuilder, PiExtract, PiHarness},
};
use nanocode_agent_core::{
    AgentEvents, ExecutionPolicyDisposition,
    events::{AgentEvent, AgentEventKind, AttemptBoundary, AttemptDecision, BeforeAttempt},
};
use nanocode_durability::MemoryStore;
use nanocode_durability_core::{FactLog, Folded, StoreError, StoreFuture};
use nanocode_gatelog::{
    ChunkKey, ChunkSink, Codec, Encoded, GateError, GateStore, Hash, Head, LiveSink, MemoryGates,
    Session as GateSession, ThinkingRetention, Tip,
};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_sync::{Atom, Slot};
use nanocode_tool_provider::{DescriptionFuture, DynamicToolProvider, StagedToolDescription};
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    hosttext::{Host, Render},
    rng::{FNV_OFFSET, fnv},
    steercarry::{epoch, event_stream, json_headers},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000c0a7b001";
const CLAUDE_MODEL: &str = "claude-haiku-5-5";
const GEMINI_MODEL: &str = "gemini-4-neon";
const SUMMARIZE: &str = "context summarization assistant";
const SUMMARY: &str = "summary-mark";
const TOOL: &str = "probe";
const TOOLS: &str = "TOOLS";
const LARGE: &str = "LARGE";
const RESULT: &str = "tool-result";
const NEXT: &str = "mark-next";
const RENDERED: &str = "rendered-instructions";
const CALLED: &str = "called-instructions";
const UNDONE: &str = "applies as it is written";
const FILLER_CHARS: usize = 90_000;
const TURN_INPUT: u64 = 100;
const SUMMARY_INPUT: u64 = 1_000;
const OUTPUT: u64 = 7;
const TRIGGER: u64 = 60_000;
const POLL: Duration = Duration::from_millis(5);
const SETTLED: Duration = Duration::from_secs(1);
const START_POLLS: usize = 24;
const REFUSALS: u64 = 4;

macro_rules! mutations {
    ($($variant:ident => $name:literal, $owner:ident;)*) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub enum PiCompactionMutation {
            #[default]
            None,
            $($variant,)*
        }

        impl PiCompactionMutation {
            pub const ALL: &'static [Self] = &[$(Self::$variant,)*];

            pub const fn name(self) -> &'static str {
                match self {
                    Self::None => "none",
                    $(Self::$variant => $name,)*
                }
            }

            fn apply(self) {
                nanocode_agent_core::backend::sim::mutate(
                    nanocode_agent_core::backend::sim::Mutation::None,
                );
                nanocode_durability_core::sim::mutate(
                    nanocode_durability_core::sim::Mutation::None,
                );
                nanocode_backend_pi::sim::mutate(nanocode_backend_pi::sim::Mutation::None);
                nanocode_gates::sim::mutate(nanocode_gates::sim::Mutation::None);
                nanocode_model_wire::sim::mutate(nanocode_model_wire::sim::Mutation::None);
                match self {
                    Self::None => {}
                    $(Self::$variant => mutations!(@$owner $variant),)*
                }
            }
        }
    };
    (@agent $variant:ident) => {
        nanocode_agent_core::backend::sim::mutate(
            nanocode_agent_core::backend::sim::Mutation::$variant,
        )
    };
    (@log $variant:ident) => {
        nanocode_durability_core::sim::mutate(
            nanocode_durability_core::sim::Mutation::$variant,
        )
    };
    (@gates $variant:ident) => {
        nanocode_gates::sim::mutate(nanocode_gates::sim::Mutation::$variant)
    };
    (@wire $variant:ident) => {
        nanocode_model_wire::sim::mutate(nanocode_model_wire::sim::Mutation::$variant)
    };
    (@pi $variant:ident) => {
        nanocode_backend_pi::sim::mutate(nanocode_backend_pi::sim::Mutation::$variant)
    };
}

mutations! {
    StaleInstalled => "stale_installed", agent;
    ThresholdReattempted => "threshold_reattempted", agent;
    TicketUsageDropped => "ticket_usage_dropped", agent;
    TurnWaitsForSummary => "turn_waits_for_summary", agent;
    TailTurnsUnread => "tail_turns_unread", log;
    CutBuiltBeforeAppend => "cut_built_before_append", log;
    InstallDropsItem => "install_drops_item", pi;
    InstallRepeatsItem => "install_repeats_item", pi;
    InstallForgetsTurnEnd => "install_forgets_turn_end", pi;
    InstallIdUnstored => "install_id_unstored", pi;
    TailRewindKeepsTurn => "tail_rewind_keeps_turn", pi;
    GrowthInstalled => "growth_installed", pi;
    RootCallShifted => "root_call_shifted", pi;
    SummaryTakesTurnCall => "summary_takes_turn_call", pi;
    SummaryTakesTurnRound => "summary_takes_turn_round", pi;
    SummaryLogged => "summary_logged", pi;
    AttemptUngated => "attempt_ungated", wire;
    PromptRefusedAtInstall => "prompt_refused_at_install", pi;
    RenderedInstructionsDropped => "rendered_instructions_dropped", agent;
    EarlierAnswerWins => "earlier_answer_wins", agent;
    ReopenForgetsSource => "reopen_forgets_source", agent;
    StandingNoticeWithdrawn => "standing_notice_withdrawn", agent;
    ToldBeforeInstall => "told_before_install", pi;
    IdleRefoldErrorDropped => "idle_refold_error_dropped", pi;
    UnresolvedInstallKeepsDriver => "unresolved_install_keeps_driver", pi;
    ShutdownLeavesTicket => "shutdown_leaves_ticket", pi;
    LostAppendReturned => "lost_append_returned", pi;
    NoteClosesOpenTurn => "note_closes_open_turn", pi;
    UnstartedPromptUnheld => "unstarted_prompt_unheld", pi;
    RefusedAppendRetried => "refused_append_retried", pi;
    DroppedSessionCompacts => "dropped_session_compacts", agent;
    AdmittedTurnUnmarked => "admitted_turn_unmarked", agent;
    TransientRefusalEscapes => "transient_refusal_escapes", agent;
    StoppedOverflowInstalls => "stopped_overflow_installs", agent;
    TurnErrorSkipsRunFailed => "turn_error_skips_run_failed", pi;
    TurnOverwritesLiveNotice => "turn_overwrites_live_notice", pi;
    RollbackKeepsTurn => "rollback_keeps_turn", pi;
    CloseOutsideWriter => "close_outside_writer", pi;
    CalibrateWithNotice => "calibrate_with_notice", pi;
    StaleStartupReplay => "stale_startup_replay", pi;
    NoteDrivenByCaller => "note_driven_by_caller", pi;
    AbandonedQueuedNote => "abandoned_queued_note", pi;
    InstallUsesOldTail => "install_uses_old_tail", pi;
    CheckpointImportSkipped => "checkpoint_import_skipped", pi;
    SeedAfterMetadata => "seed_after_metadata", pi;
    CheckpointReadsStaleFold => "checkpoint_reads_stale_fold", pi;
    SaveSnapshotsEarly => "save_snapshots_early", pi;
    ShutdownHoldsWriter => "shutdown_holds_writer", pi;
    KeepInvisibleReasoning => "keep_invisible_reasoning", pi;
    FreshCutFenced => "gates_fresh_cut_fenced", gates;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PiCompactionStats {
    pub cases: u64,
}

impl PiCompactionStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum SummaryReply {
    #[default]
    Text,
    Refused,
    SecondRefused,
    Empty,
    Longer,
}

#[derive(Default)]
struct Wire {
    google: bool,
    turns: Atom<Vec<Value>>,
    summaries: Atom<Vec<Value>>,
    summary: Atom<SummaryReply>,
    held_summary: AtomicU64,
    stop: Slot<TurnControl>,
    input: AtomicU64,
    overflows: AtomicU64,
    refuse_turns: AtomicBool,
    hold_turn: AtomicBool,
    turn_held: AtomicBool,
    hold_tool: AtomicBool,
    tool_held: AtomicBool,
    hold_specs: AtomicBool,
    specs_held: AtomicBool,
}

enum Reply {
    Text(String, u64),
    Tools(u64),
    Refused(&'static str),
}

fn after_last<'a>(text: &'a str, mark: &str) -> Option<&'a str> {
    text.rfind(mark).map(|at| &text[at..])
}

impl Wire {
    fn new(google: bool) -> Arc<Self> {
        let wire = Self {
            google,
            ..Self::default()
        };
        wire.input.store(TURN_INPUT, Ordering::Release);
        wire.release_summary();
        Arc::new(wire)
    }

    fn hold_summary(&self, index: usize) {
        self.held_summary.store(index as u64, Ordering::Release);
    }

    fn release_summary(&self) {
        self.held_summary.store(u64::MAX, Ordering::Release);
    }

    fn asked_summaries(&self) -> usize {
        self.summaries.read(Vec::len)
    }

    fn conversation(&self, body: &Value) -> String {
        body[if self.google { "contents" } else { "messages" }].to_string()
    }

    fn last_turn(&self) -> Value {
        self.turns
            .read(|turns| turns.last().cloned())
            .unwrap_or_default()
    }

    fn requests(&self) -> usize {
        self.turns.read(Vec::len)
    }

    async fn reply(&self, body: Value) -> Reply {
        if body.to_string().contains(SUMMARIZE) {
            let index = self.summaries.update(|summaries| {
                summaries.push(body.clone());
                summaries.len() as u64 - 1
            });
            until(|| self.held_summary.load(Ordering::Acquire) != index).await;
            if let Some(turn) = self.stop.take() {
                crate::mocks::stop(turn);
            }
            let text = match *self.summary.get() {
                SummaryReply::Refused => return Reply::Refused("simulated refusal"),
                SummaryReply::SecondRefused if index % 2 == 1 => {
                    return Reply::Refused("simulated refusal");
                }
                SummaryReply::Text | SummaryReply::SecondRefused => format!("{SUMMARY}-{index}"),
                SummaryReply::Empty => String::new(),
                SummaryReply::Longer => "longer ".repeat(FILLER_CHARS),
            };
            return Reply::Text(text, SUMMARY_INPUT);
        }
        let conversation = self.conversation(&body);
        let number = self.turns.update(|turns| {
            turns.push(body.clone());
            turns.len() as u64
        });
        let refused = self
            .overflows
            .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                left.checked_sub(1)
            })
            .is_ok();
        if refused {
            return Reply::Refused("prompt is too long: 210000 tokens > 200000 maximum");
        }
        if self.refuse_turns.load(Ordering::Acquire) {
            return Reply::Refused("simulated refusal");
        }
        if self.hold_turn.load(Ordering::Acquire) {
            self.turn_held.store(true, Ordering::Release);
            until(|| !self.hold_turn.load(Ordering::Acquire)).await;
            self.turn_held.store(false, Ordering::Release);
        }
        let unprobed = after_last(&conversation, TOOLS)
            .is_some_and(|turn| !turn.contains(RESULT) && !turn.contains("mark-next"));
        if unprobed {
            return Reply::Tools(number);
        }
        Reply::Text(
            format!("answer-{number}."),
            self.input.load(Ordering::Acquire),
        )
    }
}

async fn until(done: impl Fn() -> bool) {
    while !done() {
        nanocode_platform::sleep(POLL).await;
    }
}

struct Probe(Arc<Wire>);

impl nanocode::FunctionHandler for Probe {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            if self.0.hold_tool.load(Ordering::Acquire) {
                self.0.tool_held.store(true, Ordering::Release);
                until(|| !self.0.hold_tool.load(Ordering::Acquire)).await;
            }
            let conversation = self.0.conversation(&self.0.last_turn());
            let large = after_last(&conversation, TOOLS).is_some_and(|turn| turn.contains(LARGE));
            let filler = if large { FILLER_CHARS } else { 0 };
            Ok(Value::String(format!("{RESULT} {}", "r".repeat(filler))))
        })
    }
}

fn response(status: nanocode_http::types::StatusCode, body: String) -> nanocode::http::Response {
    let headers = match status {
        nanocode_http::types::StatusCode::OK => event_stream(),
        _ => json_headers(),
    };
    nanocode::http::Response::new(
        status,
        headers,
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(body.into_bytes()) },
        )),
    )
}

fn anthropic(reply: &Reply) -> String {
    let (blocks, stop, input) = match reply {
        Reply::Refused(message) => {
            return json!({"type": "error", "error": {"type": "invalid_request_error", "message": message}})
                .to_string();
        }
        Reply::Text(text, input) => (
            vec![(
                json!({"type": "text", "text": ""}),
                json!({"type": "text_delta", "text": text}),
            )],
            "end_turn",
            *input,
        ),
        Reply::Tools(number) => (
            ["a", "b"]
                .into_iter()
                .map(|call| {
                    (
                        json!({"type": "tool_use", "id": format!("toolu_{call}{number}"), "name": TOOL, "input": {}}),
                        json!({"type": "input_json_delta", "partial_json": "{}"}),
                    )
                })
                .collect(),
            "tool_use",
            TURN_INPUT,
        ),
    };
    let mut events = vec![json!({
        "type": "message_start",
        "message": {
            "id": "msg_sim", "type": "message", "role": "assistant", "model": CLAUDE_MODEL,
            "content": [], "stop_reason": null, "stop_sequence": null,
            "usage": {"input_tokens": input, "output_tokens": 0},
        },
    })];
    for (index, (block, delta)) in blocks.into_iter().enumerate() {
        events.push(json!({"type": "content_block_start", "index": index, "content_block": block}));
        events.push(json!({"type": "content_block_delta", "index": index, "delta": delta}));
        events.push(json!({"type": "content_block_stop", "index": index}));
    }
    events.push(json!({"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": null}, "usage": {"output_tokens": OUTPUT}}));
    events.push(json!({"type": "message_stop"}));
    events
        .iter()
        .map(|event| {
            format!(
                "event: {}\ndata: {event}\n\n",
                event["type"].as_str().unwrap_or_default()
            )
        })
        .collect()
}

fn google(reply: &Reply) -> String {
    let (parts, input) = match reply {
        Reply::Refused(message) => {
            return json!({"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": message}})
                .to_string();
        }
        Reply::Text(text, input) => (json!([{"text": text}]), *input),
        Reply::Tools(_) => {
            let call = json!({"functionCall": {"name": TOOL, "args": {}}});
            (json!([call, call]), TURN_INPUT)
        }
    };
    let chunk = json!({
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": input, "candidatesTokenCount": OUTPUT, "totalTokenCount": input + OUTPUT},
        "modelVersion": GEMINI_MODEL,
    });
    format!("data: {chunk}\n\n")
}

struct Sender(Arc<Wire>);

impl nanocode::http::Sender for Sender {
    fn send(
        &self,
        request: nanocode::http::Request,
    ) -> nanocode::http::BoxFuture<'_, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let body = serde_json::from_slice(&body).unwrap_or_default();
            let reply = self.0.reply(body).await;
            let status = match reply {
                Reply::Refused(_) => nanocode_http::types::StatusCode::BAD_REQUEST,
                Reply::Text(..) | Reply::Tools(_) => nanocode_http::types::StatusCode::OK,
            };
            Ok(response(
                status,
                match self.0.google {
                    true => google(&reply),
                    false => anthropic(&reply),
                },
            ))
        })
    }
}

struct Specs(Arc<Wire>);

impl DynamicToolProvider for Specs {
    fn stage_compaction_description(&self, _session_id: &str) -> Option<DescriptionFuture<'_>> {
        self.0.hold_specs.load(Ordering::Acquire).then(|| {
            Box::pin(async {
                self.0.specs_held.store(true, Ordering::Release);
                until(|| !self.0.hold_specs.load(Ordering::Acquire)).await;
                Ok(StagedToolDescription {
                    lines: String::new(),
                    binding: None,
                })
            }) as DescriptionFuture<'_>
        })
    }
}

struct ExternalEffects;

impl nanocode_gates::Tools for ExternalEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

#[derive(Default)]
struct Store {
    gates: Arc<MemoryGates>,
    down: AtomicBool,
    lost: Slot<bool>,
    refusals: AtomicU64,
    hold_close: Slot<Arc<turn::CloseGate>>,
    uncertain_seed: Option<bool>,
    capture_first: AtomicBool,
    first: Slot<MemoryGates>,
}

fn down() -> StoreError {
    StoreError::Backend("the simulated store is down".to_owned())
}

impl Store {
    fn up(&self) -> Result<(), StoreError> {
        match self.down.load(Ordering::Acquire) {
            true => Err(down()),
            false => Ok(()),
        }
    }
}

impl GateStore for Store {
    fn next_epoch(&self, current: u64) -> Option<u64> {
        self.uncertain_seed
            .and_then(|_| self.gates.next_epoch(current))
    }

    fn claim_and_append<'a>(
        &'a self,
        session: &'a GateSession,
        expected: Head,
        gate: &'a Encoded,
        templates: &'a [Hash],
        uploads: &'a [(Hash, &'a [u8])],
    ) -> StoreFuture<'a, Result<Head, GateError>> {
        if let Some(unreadable) = self.uncertain_seed {
            self.down.store(unreadable, Ordering::Release);
            return Box::pin(async { Err(GateError::Uncertain) });
        }
        self.gates
            .claim_and_append(session, expected, gate, templates, uploads)
    }

    fn claim<'a>(&'a self, session: &'a GateSession) -> StoreFuture<'a, Result<Head, StoreError>> {
        Box::pin(async move {
            self.up()?;
            self.gates.claim(session).await
        })
    }

    fn tip<'a>(
        &'a self,
        session: &'a GateSession,
    ) -> StoreFuture<'a, Result<Option<Tip>, StoreError>> {
        Box::pin(async move {
            self.up()?;
            self.gates.tip(session).await
        })
    }

    fn append<'a>(
        &'a self,
        session: &'a GateSession,
        head: Head,
        gate: &'a Encoded,
    ) -> StoreFuture<'a, Result<Head, GateError>> {
        Box::pin(async move {
            self.up().map_err(GateError::Backend)?;
            let refused = self
                .refusals
                .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                    left.checked_sub(1)
                })
                .is_ok();
            if gate.header.kind == nanocode_gatelog::Kind::Reply
                && let Some(hold) = self.hold_close.take()
            {
                hold.ready.fire();
                hold.release.wait().await;
            }
            if refused {
                return Err(GateError::Backend(StoreError::NotCommitted(
                    "the simulated store refused the gate".to_owned(),
                )));
            }
            match self.lost.take() {
                Some(applied) => {
                    self.down.store(true, Ordering::Release);
                    if applied {
                        self.gates.append(session, head, gate).await?;
                    }
                    Err(GateError::Backend(down()))
                }
                None => {
                    let head = self.gates.append(session, head, gate).await?;
                    if self.capture_first.swap(false, Ordering::AcqRel) {
                        self.first.put(self.gates.copied());
                    }
                    Ok(head)
                }
            }
        })
    }

    fn live<'a>(
        &'a self,
        session: &'a GateSession,
        sink: &'a mut dyn LiveSink,
    ) -> StoreFuture<'a, Result<Head, StoreError>> {
        Box::pin(async move {
            self.up()?;
            self.gates.live(session, sink).await
        })
    }

    fn chunks<'a>(
        &'a self,
        session: &'a GateSession,
        keys: &'a [ChunkKey],
        sink: &'a mut dyn ChunkSink,
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.gates.chunks(session, keys, sink)
    }

    fn template<'a>(
        &'a self,
        digest: &'a Hash,
    ) -> StoreFuture<'a, Result<Option<Vec<u8>>, StoreError>> {
        self.gates.template(digest)
    }

    fn put_template<'a>(
        &'a self,
        digest: &'a Hash,
        body: &'a [u8],
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.gates.put_template(digest, body)
    }
}

fn gate_facts(store: SharedGates) -> Arc<GateFacts> {
    Arc::new(GateFacts::new(GateConfig {
        store,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(PiExtract::new(vec![TOOL.to_owned()])),
        tools: Arc::new(ExternalEffects),
        workspace: None,
    }))
}

struct Session {
    runtime: Nanocode,
    agent: Agent,
    facts: Arc<GateFacts>,
    gates: Arc<MemoryGates>,
    wire: Arc<Wire>,
    host: Host,
}

fn failed<E: std::fmt::Display>(what: &str) -> impl Fn(E) -> String + '_ {
    move |error| format!("{what}: {error}")
}

impl Session {
    async fn open(gates: Arc<MemoryGates>, wire: Arc<Wire>) -> Result<Self, String> {
        Self::open_in(gates, wire, None, None).await
    }

    async fn open_in(
        gates: Arc<MemoryGates>,
        wire: Arc<Wire>,
        window: Option<u64>,
        instructions: Option<&str>,
    ) -> Result<Self, String> {
        let store = Arc::clone(&gates) as SharedGates;
        Self::open_on(store, gates, wire, window, instructions).await
    }

    async fn on_store(store: &Arc<Store>) -> Result<Self, String> {
        let shared = Arc::clone(store) as SharedGates;
        let gates = Arc::clone(&store.gates);
        Self::open_on(shared, gates, Wire::new(false), None, None)
            .await?
            .claimed()
            .await
    }

    async fn open_on(
        store: SharedGates,
        gates: Arc<MemoryGates>,
        wire: Arc<Wire>,
        window: Option<u64>,
        instructions: Option<&str>,
    ) -> Result<Self, String> {
        Self::open_with(Some(store), gates, wire, window, instructions).await
    }

    async fn open_with(
        store: Option<SharedGates>,
        gates: Arc<MemoryGates>,
        wire: Arc<Wire>,
        window: Option<u64>,
        instructions: Option<&str>,
    ) -> Result<Self, String> {
        let builder = Nanocode::builder(crate::context());
        let (facts, builder) = match store {
            Some(store) => {
                let facts = gate_facts(store);
                (Arc::clone(&facts), builder.gates(facts))
            }
            None => (
                gate_facts(Arc::clone(&gates) as SharedGates),
                builder.durability(MemoryStore::new().map_err(failed("memory store"))?),
            ),
        };
        let tools = Tools::builder()
            .without_defaults()
            .tool(nanocode::FunctionTool::new(
                TOOL,
                "Probe the ledger",
                json!({"type": "object", "properties": {}}),
                Arc::new(Probe(Arc::clone(&wire))),
            ))
            .build()
            .map_err(failed("tools"))?;
        let mut harness = PiHarness::new()
            .anthropic(AnthropicEndpoint {
                base_url: "https://api.anthropic.com".to_owned(),
                api_key: Some("sim-key".to_owned()),
                subscription: false,
            })
            .google(GoogleEndpoint {
                base_url: "http://model.sim".to_owned(),
                api_key: Some("sim-key".to_owned()),
            })
            .sender(Arc::new(Sender(Arc::clone(&wire))))
            .workspace(std::env::temp_dir());
        if let Some(window) = window {
            harness = harness.context_window_tokens(window);
        }
        if let Some(instructions) = instructions {
            harness = harness.instructions(instructions);
        }
        let model = if wire.google {
            GEMINI_MODEL
        } else {
            CLAUDE_MODEL
        };
        let runtime = builder
            .runner_management(false)
            .workspace(std::env::temp_dir())
            .tools(tools)
            .tool_provider(Specs(Arc::clone(&wire)))
            .pi(harness)
            .for_backend::<Pi>()
            .model(model.to_owned())
            .build()
            .map_err(failed("runtime build"))?;
        let (agent, events) = runtime
            .spawn()
            .session_id(SESSION)
            .build()
            .await
            .map_err(failed("open"))?;
        drop(events);
        Ok(Self {
            host: Host::of(&agent, instructions.unwrap_or_default())?,
            runtime,
            agent,
            facts,
            gates,
            wire,
        })
    }

    async fn fresh(wire: Arc<Wire>, window: Option<u64>) -> Result<Self, String> {
        Self::open_in(Arc::new(MemoryGates::new()), wire, window, None)
            .await?
            .claimed()
            .await
    }

    async fn claimed(self) -> Result<Self, String> {
        self.facts
            .log(SESSION)
            .claim()
            .await
            .map_err(failed("claim"))?;
        Ok(self)
    }

    async fn prompt(&self, text: &str, id: &str) -> Result<Turn, String> {
        self.agent
            .prompt(PromptRequest::new(text).request_id(id))
            .await
            .map_err(failed(id))
    }

    async fn ask(&self, text: &str) -> Result<String, String> {
        let id = text.split(' ').next().unwrap_or_default();
        Ok(self
            .prompt(text, id)
            .await?
            .result()
            .await
            .map_err(failed(id))?
            .final_message()
            .to_owned())
    }

    async fn large(&self, names: [&str; 2]) -> Result<(), String> {
        for name in names {
            self.ask(&format!("{name} {}", "x".repeat(FILLER_CHARS)))
                .await?;
        }
        Ok(())
    }

    async fn begin(&self, render: Option<&Render>) -> Result<CompactionTicket, String> {
        if let Some(render) = render {
            self.host.answer_install(render);
        }
        self.agent
            .begin_compaction(None)
            .await
            .map_err(failed("begin"))?
            .ok_or_else(|| "begin found nothing to compact".to_owned())
    }

    async fn begin_held(&self) -> Result<CompactionTicket, String> {
        let asked = self.wire.asked_summaries();
        self.wire.hold_summary(asked);
        let ticket = self.begin(None).await?;
        until(|| self.wire.asked_summaries() > asked).await;
        Ok(ticket)
    }

    fn told(&self, turn: &str, pinned: bool, expected: [usize; 2]) -> Result<(), String> {
        let sent = self.wire.last_turn();
        let conversation = self.wire.conversation(&sent);
        let told = [nanocode_agent_core::INSTRUCTIONS_CHANGED, UNDONE]
            .map(|text| conversation.matches(text).count());
        let system = sent["system"].to_string();
        match told == expected && system.contains(RENDERED) == pinned {
            true => Ok(()),
            false => Err(format!(
                "{turn} carries {told:?} notices, not {expected:?}, beside {system}"
            )),
        }
    }

    async fn release_summary(&self) {
        self.wire.release_summary();
        nanocode_platform::sleep(SETTLED).await;
    }

    async fn flushed(&self) -> Result<(), String> {
        self.agent.flush().await.map_err(failed("flush"))?;
        self.facts
            .log(SESSION)
            .ack()
            .await
            .map_err(failed("ack"))
            .map(drop)
    }

    async fn logged(&self) -> Result<usize, String> {
        Ok(FactLog::replay(&*self.facts.log(SESSION))
            .await
            .map_err(failed("replay"))?
            .facts
            .len())
    }

    async fn copied(&self) -> Result<Self, String> {
        let wire = Wire::new(self.wire.google);
        wire.turns.set((*self.wire.turns.get()).clone());
        Self::open(Arc::new(self.gates.copied()), wire).await
    }

    fn last_installed(&self) -> Result<Option<(String, SummaryUsage)>, String> {
        Ok(self
            .agent
            .last_compaction()
            .map_err(failed("last compaction"))?
            .map(|installed| (installed.id.to_string(), installed.usage)))
    }

    async fn close(self) -> Result<(), String> {
        self.agent
            .shutdown()
            .await
            .map_err(failed("shutdown agent"))?;
        self.runtime
            .shutdown()
            .await
            .map_err(failed("shutdown runtime"))
    }

    async fn same_when_reopened(&self) -> Result<(), String> {
        self.flushed().await?;
        let reopened = self.copied().await?;
        if self.last_installed()? != reopened.last_installed()? {
            return Err(format!(
                "live last installed {:?}, reopened {:?}",
                self.last_installed()?,
                reopened.last_installed()?
            ));
        }
        reopened.ask(NEXT).await?;
        self.ask(NEXT).await?;
        let (live, stored) = (self.wire.last_turn(), reopened.wire.last_turn());
        let (live, stored) = (
            self.wire.conversation(&live),
            self.wire.conversation(&stored),
        );
        if live != stored {
            return Err(format!(
                "a reopened session sends another history: live {} reopened {}",
                shown(&live),
                shown(&stored)
            ));
        }
        for session in [self, &reopened] {
            let (child, events) = session
                .agent
                .fork(ForkRequest::latest())
                .await
                .map_err(failed("fork after the install"))?;
            drop(events);
            child.shutdown().await.map_err(failed("shutdown fork"))?;
        }
        reopened.close().await
    }

    async fn rewound(&self, before: &str) -> Result<(Vec<String>, String), String> {
        self.flushed().await?;
        let gates = Arc::new(self.gates.copied());
        let facts = gate_facts(Arc::clone(&gates) as SharedGates);
        let log = facts.log(SESSION);
        log.claim().await.map_err(failed("claim"))?;
        let (_, dropped) = Folded::<PiFold>::rewind(&*log, before, PiFold::rewound)
            .await
            .map_err(failed("rewind"))?;
        log.ack().await.map_err(failed("ack"))?;
        let wire = Wire::new(self.wire.google);
        wire.turns.set((*self.wire.turns.get()).clone());
        let session = Self::open(gates, wire).await?;
        session.ask("mark-rewound").await?;
        let conversation = session.wire.conversation(&session.wire.last_turn());
        session.close().await?;
        Ok((dropped, conversation))
    }
}

fn shown(text: &str) -> String {
    let mut shown = text
        .replace(&"x".repeat(64), "")
        .replace(&"r".repeat(64), "");
    shown.truncate(shown.floor_char_boundary(shown.len().min(6_000)));
    shown
}

fn ordered(conversation: &str, expected: &[&str], absent: &[&str]) -> Result<(), String> {
    let mut last = 0;
    for mark in expected {
        let found: Vec<usize> = conversation.match_indices(mark).map(|(at, _)| at).collect();
        match found.as_slice() {
            [at] if *at >= last => last = *at,
            [_] => {
                return Err(format!("{mark} is out of order in {}", shown(conversation)));
            }
            found => {
                return Err(format!(
                    "{mark} is sent {} times, not once, in {}",
                    found.len(),
                    shown(conversation)
                ));
            }
        }
    }
    match absent.iter().find(|mark| conversation.contains(**mark)) {
        Some(mark) => Err(format!("{mark} is still in {}", shown(conversation))),
        None => Ok(()),
    }
}

fn status(receipt: &CompactionReceipt) -> String {
    match &receipt.outcome {
        CompactionOutcome::Failed(failure) => format!("{} ({failure})", receipt.status()),
        _ => receipt.status().to_owned(),
    }
}

fn installed(receipt: &CompactionReceipt) -> Result<u64, String> {
    receipt
        .installed()
        .map(|installed| installed.tail.items)
        .ok_or_else(|| format!("the ticket ended {}, not installed", status(receipt)))
}

fn spent(receipt: &CompactionReceipt, calls: u64, exact: bool) -> Result<(), String> {
    let usage = receipt.usage.reported();
    let reported = (
        usage.input_tokens(),
        usage.output_tokens(),
        receipt.usage.is_exact(),
    );
    let expected = (calls * SUMMARY_INPUT, calls * OUTPUT, exact);
    if reported == expected {
        Ok(())
    } else {
        Err(format!(
            "the receipt reports (input, output, exact) {reported:?}, not {expected:?}"
        ))
    }
}

async fn ended(turn: Turn) -> Result<(Vec<AgentEvent>, u64), String> {
    let mut turn = turn;
    let mut events = Vec::new();
    while let Some(event) = nanocode_sync::StreamExt::next(&mut turn).await {
        events.push(event);
    }
    let result = turn.await.map_err(failed("turn"))?;
    let input = result
        .usage
        .as_ref()
        .map_or(0, nanocode::TurnUsage::input_tokens);
    Ok((events, input))
}

fn count(events: &[AgentEvent], kind: AgentEventKind) -> usize {
    events.iter().filter(|event| event.kind == kind).count()
}

async fn tail(completed: usize) -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let mut stream = session.agent.subscribe();
    let before = session.logged().await?;
    let ticket = session.begin_held().await?;
    if session.logged().await? != before {
        return Err("a running summary wrote to the log".to_owned());
    }
    let done: Vec<String> = (0..completed)
        .map(|turn| format!("mark-done{turn}"))
        .collect();
    let mut expected = vec!["answer-2.".to_owned()];
    for prompt in &done {
        let answer = session.ask(prompt).await?;
        expected.extend([prompt.clone(), answer]);
    }
    session.wire.hold_turn.store(true, Ordering::Release);
    let cancelled = session.prompt("mark-cancelled", "mark-cancelled").await?;
    until(|| session.wire.turn_held.load(Ordering::Acquire)).await;
    cancelled.cancel().await.map_err(failed("cancel"))?;
    if !matches!(cancelled.result().await, Err(NanocodeError::TurnCancelled)) {
        return Err("the cancelled turn did not end cancelled".to_owned());
    }
    session.wire.hold_turn.store(false, Ordering::Release);
    session.wire.turn_held.store(false, Ordering::Release);
    session.wire.hold_tool.store(true, Ordering::Release);
    let flying = session.prompt("mark-flying TOOLS", "mark-flying").await?;
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    flying.steer("mark-steer").await.map_err(failed("steer"))?;
    let unsettled = session.logged().await?;
    session.release_summary().await;
    if session.logged().await? != unsettled {
        return Err("a finished summary wrote to the log before its install".to_owned());
    }
    session.flushed().await?;
    let uninstalled = session.copied().await?;
    if let Some(installed) = uninstalled.last_installed()? {
        return Err(format!("a crash before the install reports {installed:?}"));
    }
    session.wire.hold_turn.store(true, Ordering::Release);
    session.wire.hold_tool.store(false, Ordering::Release);
    let receipt = ticket.receipt().await;
    let items = installed(&receipt)?;
    until(|| session.wire.turn_held.load(Ordering::Acquire)).await;
    session.flushed().await?;
    let crashed = session.copied().await?;
    let sent = session.wire.conversation(&session.wire.last_turn());
    if crashed.last_installed()? != Some((ticket.id().to_string(), receipt.usage.clone())) {
        return Err(format!(
            "a crash after install {} reports {:?}",
            ticket.id(),
            crashed.last_installed()?
        ));
    }
    let resumed = crashed.prompt("mark-flying TOOLS", "mark-flying").await?;
    resumed.result().await.map_err(failed("resumed turn"))?;
    let resent = crashed.wire.conversation(&crashed.wire.last_turn());
    if resent != sent {
        return Err(format!(
            "a crash after the install resumes with {} where the live turn sent {}",
            shown(&resent),
            shown(&sent)
        ));
    }
    crashed.close().await?;
    session.wire.hold_turn.store(false, Ordering::Release);
    let (events, input) = ended(flying).await?;
    if input != 2 * TURN_INPUT {
        return Err(format!(
            "the turn reports {input} input tokens for 2 requests"
        ));
    }
    spent(&receipt, 2, true)?;
    if items != 7 + 2 * completed as u64 {
        return Err(format!("the receipt reports a tail of {items} items"));
    }
    if events.iter().any(|event| {
        matches!(
            event.kind,
            AgentEventKind::CompactionStarted | AgentEventKind::CompactionSettled
        )
    }) {
        return Err("the turn's stream carries a ticket's events".to_owned());
    }
    let seen: Vec<AgentEvent> = std::iter::from_fn(|| stream.try_recv()).collect();
    for kind in [
        AgentEventKind::CompactionStarted,
        AgentEventKind::CompactionSettled,
    ] {
        if count(&seen, kind) != 1 {
            return Err(format!(
                "the session stream carries {} {kind:?} events",
                count(&seen, kind)
            ));
        }
    }
    let calls = format!("toolu_a{}", session.wire.requests() - 1);
    expected.extend(["mark-cancelled".to_owned(), "mark-flying".to_owned()]);
    let mut marks: Vec<&str> = vec![SUMMARY_FIRST, SUMMARY_SECOND];
    marks.extend(expected.iter().map(String::as_str));
    marks.push("mark-steer");
    ordered(&sent, &marks, &["mark-old", "mark-edge"])?;
    if sent.matches(&calls).count() != 2 || sent.matches(RESULT).count() != 2 {
        return Err(format!(
            "the tool batch after the cut lost a call or a result: {}",
            shown(&sent)
        ));
    }
    uninstalled
        .prompt("mark-flying TOOLS", "mark-flying")
        .await?
        .result()
        .await
        .map_err(failed("turn resumed before the install"))?;
    let kept = uninstalled.wire.conversation(&uninstalled.wire.last_turn());
    let mut whole = vec!["mark-old", "mark-edge"];
    whole.extend(expected.iter().map(String::as_str));
    ordered(&kept, &whole, &[SUMMARY])?;
    uninstalled.close().await?;

    let turns: Vec<String> = FactLog::replay(&*session.facts.log(SESSION))
        .await
        .map_err(failed("replay"))?
        .prompt_turns()
        .into_iter()
        .map(|turn| turn.request_id)
        .collect();
    let listed: Vec<String> = done
        .iter()
        .cloned()
        .chain(["mark-cancelled".to_owned(), "mark-flying".to_owned()])
        .collect();
    let live = turns
        .iter()
        .filter(|turn| !matches!(turn.as_str(), "mark-old" | "mark-edge"))
        .cloned()
        .collect::<Vec<_>>();
    if live != listed {
        return Err(format!("the log lists the turns {turns:?}, not {listed:?}"));
    }
    for (at, before) in listed.iter().enumerate() {
        let (dropped, conversation) = session.rewound(before).await?;
        if dropped != listed[at..] {
            return Err(format!("a rewind before {before} dropped {dropped:?}"));
        }
        let mut marks = vec![SUMMARY_FIRST, "answer-2."];
        marks.extend(listed[..at].iter().map(String::as_str));
        marks.push("mark-rewound");
        let gone: Vec<&str> = listed[at..].iter().map(String::as_str).collect();
        ordered(&conversation, &marks, &gone)?;
    }
    refused(session.rewound("mark-edge").await)?;
    session.same_when_reopened().await?;
    session.close().await
}

const SUMMARY_FIRST: &str = "summary-mark-0";
const SUMMARY_SECOND: &str = "summary-mark-1";

fn refused(rewound: Result<(Vec<String>, String), String>) -> Result<(), String> {
    match rewound {
        Err(error) if error.starts_with("rewind: ") => Ok(()),
        Err(error) => Err(error),
        Ok((dropped, conversation)) => Err(format!(
            "a rewind to a turn whose prompt is in the summary dropped {dropped:?} and sends {}",
            shown(&conversation)
        )),
    }
}

async fn turn_open_at_cut() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.ask("mark-early").await?;
    session.wire.hold_tool.store(true, Ordering::Release);
    let open = session.prompt("mark-open TOOLS LARGE", "mark-open").await?;
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    session.wire.hold_turn.store(true, Ordering::Release);
    session.wire.hold_tool.store(false, Ordering::Release);
    until(|| session.wire.turn_held.load(Ordering::Acquire)).await;
    let ticket = session.begin(None).await?;
    nanocode_platform::sleep(SETTLED).await;
    session.wire.hold_turn.store(false, Ordering::Release);
    open.result().await.map_err(failed("open turn"))?;
    installed(&*ticket.receipt().await)?;
    session.ask("mark-after").await?;
    ordered(
        &session.wire.conversation(&session.wire.last_turn()),
        &[SUMMARY_FIRST, "answer-3.", "mark-after"],
        &["mark-open", "mark-early"],
    )?;
    refused(session.rewound("mark-open").await)?;
    let (dropped, _) = session.rewound("mark-after").await?;
    if dropped != ["mark-after"] {
        return Err(format!("a rewind after the install dropped {dropped:?}"));
    }
    session.same_when_reopened().await?;
    session.close().await
}

async fn ready_at_turn_end(noted: bool) -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let ticket = session.begin_held().await?;
    session.wire.hold_turn.store(true, Ordering::Release);
    let last = session.prompt("mark-last", "mark-last").await?;
    until(|| session.wire.turn_held.load(Ordering::Acquire)).await;
    session.release_summary().await;
    session.wire.hold_turn.store(false, Ordering::Release);
    let note = async {
        if noted {
            last_reply(&session).await;
            session
                .agent
                .append_developer_message("mark-note")
                .await
                .map_err(failed("note"))?;
        }
        Ok::<_, String>(())
    };
    let (answer, note) = both(last.result(), note).await;
    answer.map_err(failed("last turn"))?;
    note?;
    installed(&*ticket.receipt().await)?;
    session.flushed().await?;
    let turns = FactLog::replay(&*session.facts.log(SESSION))
        .await
        .map_err(failed("replay"))?
        .prompt_turns();
    if !turns
        .iter()
        .any(|turn| turn.request_id == "mark-last" && turn.finished)
    {
        return Err(format!("the turn that ended at the install is {turns:?}"));
    }
    if !noted {
        let (fork, events) = session
            .agent
            .fork(ForkRequest::latest())
            .await
            .map_err(failed("fork after turn end"))?;
        drop(events);
        fork.prompt(PromptRequest::new(NEXT).request_id("fork-after-end"))
            .await
            .map_err(failed("fork prompt"))?
            .result()
            .await
            .map_err(failed("fork result"))?;
        let sent = session.wire.conversation(&session.wire.last_turn());
        ordered(
            &sent,
            &[SUMMARY_FIRST, "answer-2.", "mark-last", "answer-3.", NEXT],
            &["mark-old"],
        )?;
        fork.shutdown().await.map_err(failed("shutdown fork"))?;
    }
    session.same_when_reopened().await?;
    let mut marks = vec![SUMMARY_FIRST, "answer-2.", "mark-last"];
    if !noted {
        marks.push("answer-3.");
    }
    marks.push(NEXT);
    let sent = session.wire.conversation(&session.wire.last_turn());
    ordered(&sent, &marks, &["mark-old"])?;
    if noted {
        ordered(&sent, &["mark-note"], &[])?;
        ordered(&sent, &["answer-3."], &[])?;
    }
    session.close().await
}

async fn last_reply(session: &Session) {
    until(|| !session.wire.turn_held.load(Ordering::Acquire)).await;
}

async fn both<A, B>(left: impl Future<Output = A>, right: impl Future<Output = B>) -> (A, B) {
    use nanocode_sync::future::{Either, select};
    let (left, right) = (std::pin::pin!(left), std::pin::pin!(right));
    match select(left, right).await {
        Either::Left((left, right)) => (left, right.await),
        Either::Right((right, left)) => (left.await, right),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Written {
    Note,
    Thinking,
}

impl Written {
    async fn by(self, session: &Session) -> Result<(), String> {
        match self {
            Self::Note => session
                .agent
                .append_developer_message("mark-note")
                .await
                .map(drop),
            Self::Thinking => session.agent.set_thinking(Thinking::High).await,
        }
        .map_err(failed("write"))
    }
}

async fn before_turn_starts(written: Written) -> Result<(), String> {
    for polls in 0..START_POLLS {
        let session = Session::fresh(Wire::new(false), None).await?;
        session.ask("mark-old").await?;
        session.wire.hold_turn.store(true, Ordering::Release);
        let write = async {
            for _ in 0..polls {
                nanocode_executor::yield_now().await;
            }
            written.by(&session).await
        };
        let (turn, write) = both(session.prompt("mark-new", "mark-new"), write).await;
        let turn = turn?;
        write?;
        until(|| session.wire.turn_held.load(Ordering::Acquire)).await;
        session.flushed().await?;
        let crashed = session.copied().await?;
        let interrupted = crashed.agent.interrupted_requests();
        if interrupted != ["mark-new"] {
            return Err(format!(
                "a {written:?} {polls} polls after a prompt leaves {interrupted:?} to resume"
            ));
        }
        crashed.close().await?;
        session.wire.hold_turn.store(false, Ordering::Release);
        turn.result().await.map_err(failed("turn"))?;
        session.ask("mark-later").await?;
        let (dropped, conversation) = session.rewound("mark-later").await?;
        let (whole, _) = session.rewound("mark-new").await?;
        if dropped != ["mark-later"] || whole != ["mark-new", "mark-later"] {
            return Err(format!(
                "after a {written:?} {polls} polls after a prompt rewinds dropped {dropped:?} and {whole:?}"
            ));
        }
        if written == Written::Note {
            ordered(&conversation, &["mark-note"], &["mark-later"])?;
        }
        session.same_when_reopened().await?;
        session.close().await?;
    }
    Ok(())
}

async fn refused_append() -> Result<(), String> {
    let store = Arc::new(Store::default());
    let session = Session::on_store(&store).await?;
    session.ask("mark-old").await?;
    session.flushed().await?;
    store.refusals.store(REFUSALS, Ordering::Release);
    let note = Written::Note.by(&session).await;
    let left = store.refusals.swap(0, Ordering::AcqRel);
    if note.is_ok() || left != REFUSALS - 1 {
        return Err(format!(
            "a message the store refused was tried {} times and ended {note:?}",
            REFUSALS - left
        ));
    }
    session
        .agent
        .append_developer_message("mark-accepted")
        .await
        .map_err(failed("note after rollback"))?;
    session.ask("mark-after").await?;
    ordered(
        &session.wire.conversation(&session.wire.last_turn()),
        &["mark-old", "mark-accepted", "mark-after"],
        &["mark-note"],
    )?;
    session.same_when_reopened().await?;
    session.close().await
}

async fn stale_history() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    session.ask("mark-tail").await?;
    let ticket = session.begin_held().await?;
    let refused = session
        .agent
        .set_harness_model(PiHarness::selection("claude-opus-5-5"))
        .await;
    if refused.is_ok() {
        return Err("a Pi session changed its model".to_owned());
    }
    let log = session.facts.log(SESSION);
    Folded::<PiFold>::rewind(&*log, "mark-edge", PiFold::rewound)
        .await
        .map_err(failed("rewind under a ticket"))?;
    session.release_summary().await;
    let receipt = ticket.receipt().await;
    if !matches!(
        receipt.outcome,
        CompactionOutcome::Failed(CompactionFailure::Stale(Stale::History))
    ) {
        return Err(format!(
            "a summary of a rewound history ended {}",
            status(&receipt)
        ));
    }
    spent(&receipt, 2, true)?;
    session.same_when_reopened().await?;
    ordered(
        &session.wire.conversation(&session.wire.last_turn()),
        &["mark-old", "answer-1.", NEXT],
        &["mark-edge", "mark-tail", SUMMARY],
    )?;
    session.close().await
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    Refused,
    SecondRefused,
    Empty,
    Cancelled,
}

async fn failure(failure: Failure) -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let before = session.logged().await?;
    session.wire.summary.set(match failure {
        Failure::Refused => SummaryReply::Refused,
        Failure::SecondRefused => SummaryReply::SecondRefused,
        Failure::Empty => SummaryReply::Empty,
        Failure::Cancelled => SummaryReply::Text,
    });
    let (ticket, calls, exact, ended) = match failure {
        Failure::Refused => (session.begin(None).await?, 0, true, "failed"),
        Failure::SecondRefused | Failure::Empty => (session.begin(None).await?, 1, true, "failed"),
        Failure::Cancelled => {
            session.wire.hold_summary(1);
            let ticket = session.begin(None).await?;
            until(|| session.wire.asked_summaries() == 2).await;
            ticket.cancel();
            (ticket, 1, false, "cancelled")
        }
    };
    let receipt = ticket.receipt().await;
    if receipt.status() != ended {
        return Err(format!("a {failure:?} summary ended {}", status(&receipt)));
    }
    spent(&receipt, calls, exact)?;
    if session.logged().await? != before {
        return Err(format!("a {failure:?} summary changed the log"));
    }
    if let Some(installed) = session.last_installed()? {
        return Err(format!(
            "a {failure:?} summary is reported as {installed:?}"
        ));
    }
    session.same_when_reopened().await?;
    ordered(
        &session.wire.conversation(&session.wire.last_turn()),
        &["mark-old", "answer-1.", "mark-edge", "answer-2.", NEXT],
        &[SUMMARY],
    )?;
    session.close().await
}

async fn over_trigger(session: &Session, names: [&str; 2]) -> Result<(), String> {
    session.wire.input.store(TRIGGER, Ordering::Release);
    session.ask(names[0]).await?;
    session.wire.input.store(TURN_INPUT, Ordering::Release);
    session.ask(names[1]).await?;
    nanocode_platform::sleep(SETTLED).await;
    Ok(())
}

async fn threshold(session: &Session) -> Result<AgentEvents, String> {
    session.large(["mark-old", "mark-edge"]).await?;
    session
        .agent
        .set_auto_compact_token_limit(Some(TRIGGER))
        .await
        .map_err(failed("trigger"))?;
    Ok(session.agent.subscribe())
}

fn settled(stream: &mut AgentEvents) -> (usize, Vec<String>) {
    let events: Vec<AgentEvent> = std::iter::from_fn(|| stream.try_recv()).collect();
    let statuses = events
        .iter()
        .filter(|event| event.kind == AgentEventKind::CompactionSettled)
        .filter_map(|event| {
            serde_json::from_str::<Value>(event.payload.get()).ok()?["status"]
                .as_str()
                .map(str::to_owned)
        })
        .collect();
    (count(&events, AgentEventKind::CompactionStarted), statuses)
}

async fn two_thresholds() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    let mut stream = threshold(&session).await?;
    over_trigger(&session, ["mark-a", "mark-b"]).await?;
    let first = session.last_installed()?;
    session.large(["mark-older", "mark-later"]).await?;
    over_trigger(&session, ["mark-c", "mark-d"]).await?;
    let second = session.last_installed()?;
    let seen = settled(&mut stream);
    if first.is_none()
        || second.is_none()
        || first == second
        || seen != (2, vec!["installed".to_owned(); 2])
    {
        return Err(format!(
            "two crossings of the trigger settled {seen:?} and installed {first:?}, then {second:?}"
        ));
    }
    session.same_when_reopened().await?;
    ordered(
        &session.wire.conversation(&session.wire.last_turn()),
        &["mark-c", "mark-d", NEXT],
        &["mark-a", "mark-b", "mark-older", "mark-later", "mark-old"],
    )?;
    let (dropped, _) = session.rewound("mark-d").await?;
    if dropped != ["mark-d", NEXT] {
        return Err(format!("a rewind into the second tail dropped {dropped:?}"));
    }
    session.close().await
}

async fn failed_threshold(reply: SummaryReply) -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    let mut stream = threshold(&session).await?;
    session.wire.summary.set(reply);
    over_trigger(&session, ["mark-a", "mark-b"]).await?;
    over_trigger(&session, ["mark-c", "mark-d"]).await?;
    let seen = settled(&mut stream);
    if seen != (1, vec!["failed".to_owned()]) {
        return Err(format!(
            "a {reply:?} summary of one history was tried {} times and settled {:?}",
            seen.0, seen.1
        ));
    }
    session.same_when_reopened().await?;
    ordered(
        &session.wire.conversation(&session.wire.last_turn()),
        &[
            "mark-old",
            "mark-edge",
            "mark-a",
            "mark-b",
            "mark-c",
            "mark-d",
            NEXT,
        ],
        &[SUMMARY],
    )?;
    session.close().await
}

async fn turn_beside(google: bool, summary: bool) -> Result<(Vec<Value>, Vec<String>), String> {
    let session = Session::fresh(Wire::new(google), None).await?;
    if google {
        for round in 0..3 {
            session
                .large([&format!("mark-old{round}"), &format!("mark-edge{round}")])
                .await?;
            let ticket = session.begin(None).await?;
            installed(&*ticket.receipt().await)?;
        }
    }
    session.large(["mark-old", "mark-edge"]).await?;
    let ticket = match summary {
        true => {
            let asked = session.wire.asked_summaries();
            session.wire.hold_summary(asked);
            Some((session.begin(None).await?, asked))
        }
        false => None,
    };
    let from = session.wire.requests();
    session.wire.hold_tool.store(true, Ordering::Release);
    let beside = session.prompt("mark-beside TOOLS", "mark-beside").await?;
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    if let Some((_, asked)) = ticket {
        session.wire.hold_summary(asked + 1);
        until(|| session.wire.asked_summaries() == asked + 2).await;
    }
    session.wire.hold_tool.store(false, Ordering::Release);
    let (events, input) = ended(beside).await?;
    if let Some((ticket, _)) = ticket {
        ticket.cancel();
        let receipt = ticket.receipt().await;
        if receipt.status() != "cancelled" {
            return Err(format!("the held summary ended {}", status(&receipt)));
        }
    }
    let roots = events
        .iter()
        .filter(|event| event.kind == AgentEventKind::ToolCall)
        .map(|event| {
            serde_json::from_str::<Value>(event.payload.get())
                .map(|payload| payload["model_call_index"].as_u64())
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| error.to_string())?;
    if roots != [Some(1), Some(1)] {
        return Err(format!(
            "expected both probes in the first model call, got {roots:?}"
        ));
    }
    let mut seen = vec![format!("input {input}")];
    seen.extend(events.iter().filter_map(|event| {
        let payload: Value = serde_json::from_str(event.payload.get()).ok()?;
        let fields = ["call_index", "model_call_index", "call_id", "tool", "usage"]
            .map(|field| payload[field].to_string());
        Some(format!("{:?} {}", event.kind, fields.join(" ")))
    }));
    let requests = session.wire.turns.read(|turns| turns[from..].to_vec());
    session.close().await?;
    Ok((requests, seen))
}

async fn unchanged_beside(google: bool) -> Result<(), String> {
    let (alone, quiet) = turn_beside(google, false).await?;
    let (beside, seen) = turn_beside(google, true).await?;
    if alone != beside {
        return Err("a running summary changed the turn's own requests".to_owned());
    }
    match quiet.iter().zip(&seen).find(|(quiet, seen)| quiet != seen) {
        Some((quiet, seen)) => Err(format!(
            "a running summary changed the turn's events from {quiet} to {seen}"
        )),
        None if quiet.len() != seen.len() => {
            Err("a running summary changed how many events the turn has".to_owned())
        }
        None => Ok(()),
    }
}

async fn size_refusal() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let ticket = session.begin_held().await?;
    session.wire.overflows.store(1, Ordering::Release);
    let refused = session.prompt("mark-refused", "mark-refused").await?;
    let (_, input) = ended(refused).await?;
    let receipt = ticket.receipt().await;
    if receipt.status() != "cancelled" {
        return Err(format!(
            "a size refusal left the running ticket {}",
            status(&receipt)
        ));
    }
    spent(&receipt, 0, false)?;
    if input != TURN_INPUT || session.last_installed()?.is_none() {
        return Err(format!(
            "a size refusal left a turn that reports {input} input tokens"
        ));
    }
    ordered(
        &session.wire.conversation(&session.wire.last_turn()),
        &[
            "summary-mark-1",
            "summary-mark-2",
            "answer-2.",
            "mark-refused",
        ],
        &["mark-old", "mark-edge", SUMMARY_FIRST],
    )?;
    session.same_when_reopened().await?;
    session.close().await
}

async fn failed_turn() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let ticket = session.begin_held().await?;
    session.wire.hold_tool.store(true, Ordering::Release);
    let failing = session.prompt("mark-failing TOOLS", "mark-failing").await?;
    until(|| session.wire.tool_held.load(Ordering::Acquire)).await;
    session.wire.refuse_turns.store(true, Ordering::Release);
    session.wire.hold_tool.store(false, Ordering::Release);
    if failing.result().await.is_ok() {
        return Err("a turn whose second request was refused finished".to_owned());
    }
    session.release_summary().await;
    let receipt = ticket.receipt().await;
    installed(&receipt)?;
    session.wire.refuse_turns.store(false, Ordering::Release);
    session.ask("mark-after").await?;
    let sent = session.wire.conversation(&session.wire.last_turn());
    ordered(
        &sent,
        &[
            SUMMARY_FIRST,
            SUMMARY_SECOND,
            "answer-2.",
            "mark-failing",
            "mark-after",
        ],
        &["mark-old", "mark-edge"],
    )?;
    if sent.matches(RESULT).count() != 2 {
        return Err(format!(
            "an install over a failed turn lost a tool result: {}",
            shown(&sent)
        ));
    }
    let (dropped, _) = session.rewound("mark-failing").await?;
    if dropped != ["mark-failing", "mark-after"] {
        return Err(format!(
            "a rewind before the failed turn dropped {dropped:?}"
        ));
    }
    session.same_when_reopened().await?;
    session.close().await
}

async fn waits_when_full() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), Some(TRIGGER)).await?;
    let mut stream = threshold(&session).await?;
    session.wire.input.store(TRIGGER, Ordering::Release);
    session.ask("mark-full").await?;
    session.wire.input.store(TURN_INPUT, Ordering::Release);
    session.wire.hold_summary(0);
    let wire = Arc::clone(&session.wire);
    let from = wire.requests();
    let release = async {
        until(|| wire.asked_summaries() == 1).await;
        nanocode_platform::sleep(SETTLED).await;
        let early = wire.requests() != from;
        wire.release_summary();
        early
    };
    let (answer, early) = both(session.ask("mark-waited"), release).await;
    answer?;
    if early {
        return Err("a request that does not fit was sent before the summary".to_owned());
    }
    let events: Vec<AgentEvent> = std::iter::from_fn(|| stream.try_recv()).collect();
    let waited = events
        .iter()
        .find(|event| event.kind == AgentEventKind::CompactionSettled)
        .and_then(|event| serde_json::from_str::<Value>(event.payload.get()).ok())
        .and_then(|payload| payload["waited_ms"].as_u64());
    if waited.is_none_or(|waited| u128::from(waited) < SETTLED.as_millis()) {
        return Err(format!("the receipt reports a wait of {waited:?} ms"));
    }
    ordered(
        &session.wire.conversation(&session.wire.last_turn()),
        &[SUMMARY_FIRST, "mark-full", "mark-waited"],
        &["mark-old", "mark-edge"],
    )?;
    session.close().await
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    Render,
    Install,
}

async fn prompt_during(held: Held) -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    session.ask("mark-tail").await?;
    session
        .wire
        .hold_specs
        .store(held == Held::Install, Ordering::Release);
    let render = Render::held(RENDERED);
    if held == Held::Install {
        render.answer();
    }
    let ticket = session.begin(Some(&render)).await?;
    until(|| match held {
        Held::Render => render.is_asked(),
        Held::Install => session.wire.specs_held.load(Ordering::Acquire),
    })
    .await;
    let asked = session.wire.requests();
    let release = async {
        nanocode_platform::sleep(SETTLED).await;
        let waited = session.wire.requests() == asked;
        session.wire.hold_specs.store(false, Ordering::Release);
        render.answer();
        waited
    };
    let (turn, waited) = both(session.ask("mark-during"), release).await;
    turn?;
    if !waited {
        return Err("a turn sent its request before the install finished".to_owned());
    }
    installed(&*ticket.receipt().await)?;
    let sent = session.wire.last_turn();
    ordered(
        &session.wire.conversation(&sent),
        &[SUMMARY_FIRST, "answer-2.", "mark-tail", "mark-during"],
        &["mark-old"],
    )?;
    if !sent["system"].to_string().contains(RENDERED) {
        return Err("the installed prompt lacks the rendered instructions".to_owned());
    }
    if sent
        .to_string()
        .contains(nanocode_agent_core::INSTRUCTIONS_CHANGED)
    {
        return Err("a turn after the install announces the installed instructions".to_owned());
    }
    session.flushed().await?;
    let gates = Arc::new(session.gates.copied());
    let reopened = Session::open_in(gates, Wire::new(false), None, Some(RENDERED)).await?;
    reopened.ask(NEXT).await?;
    let stored = reopened.wire.last_turn();
    if stored["system"] != sent["system"] || stored.to_string().matches(RENDERED).count() != 1 {
        return Err("a session reopened with the rendered instructions sends others".to_owned());
    }
    reopened.close().await?;
    session.ask("mark-later").await?;
    let tail = ["mark-tail", "mark-during", "mark-later"];
    for (at, before) in tail.iter().enumerate() {
        let (dropped, conversation) = session.rewound(before).await?;
        if dropped != tail[at..] {
            return Err(format!("a rewind before {before} dropped {dropped:?}"));
        }
        let mut marks = vec![SUMMARY_FIRST, "answer-2."];
        marks.extend(&tail[..at]);
        marks.push("mark-rewound");
        ordered(&conversation, &marks, &tail[at..])?;
    }
    session.close().await
}

async fn edited_during_render() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let render = Render::held(RENDERED);
    let ticket = session.begin(Some(&render)).await?;
    render.asked().await;
    session.host.edit(CALLED);
    let release = async {
        nanocode_platform::sleep(SETTLED).await;
        render.answer();
    };
    let (turn, ()) = both(session.ask("mark-first"), release).await;
    turn?;
    installed(&*ticket.receipt().await)?;
    session.host.edit(CALLED);
    for turn in ["mark-first", "mark-second"] {
        if turn == "mark-second" {
            session.ask(turn).await?;
        }
        let sent = session.wire.last_turn();
        let system = sent["system"].to_string();
        let told = session
            .wire
            .conversation(&sent)
            .matches(nanocode_agent_core::INSTRUCTIONS_CHANGED)
            .count();
        if !system.contains(CALLED) || told != 0 {
            return Err(format!(
                "a turn asked during the render left {told} notices beside {system}"
            ));
        }
    }
    session.close().await
}

async fn instructions_told_in_the_tail(text: &'static str, undone: usize) -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let asked = session.wire.asked_summaries();
    session.wire.hold_summary(asked);
    let ticket = session.begin(Some(&Render::now(text))).await?;
    until(|| session.wire.asked_summaries() > asked).await;
    session.host.edit(CALLED);
    session.ask("mark-tail").await?;
    session.release_summary().await;
    installed(&*ticket.receipt().await)?;
    for turn in ["mark-next", "mark-later"] {
        session.ask(turn).await?;
        let sent = session.wire.last_turn();
        let conversation = session.wire.conversation(&sent);
        let told = [nanocode_agent_core::INSTRUCTIONS_CHANGED, UNDONE]
            .map(|text| conversation.matches(text).count());
        if told != [1 + undone, undone] || !sent["system"].to_string().contains(text) {
            return Err(format!(
                "a notice kept by an install of {text} left {told:?} notices"
            ));
        }
    }
    session.close().await
}

async fn prompt_during_state_install() -> Result<(), String> {
    let gates = Arc::new(MemoryGates::new());
    let session = Session::open_with(None, gates, Wire::new(false), None, None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    session.wire.hold_specs.store(true, Ordering::Release);
    let ticket = session.begin(None).await?;
    until(|| session.wire.specs_held.load(Ordering::Acquire)).await;
    let turn = session.prompt("mark-during", "mark-during").await?;
    nanocode_platform::sleep(SETTLED).await;
    session.wire.hold_specs.store(false, Ordering::Release);
    turn.result().await.map_err(failed("turn during install"))?;
    installed(&*ticket.receipt().await)?;
    ordered(
        &session.wire.conversation(&session.wire.last_turn()),
        &[SUMMARY_FIRST, "answer-2.", "mark-during"],
        &["mark-old"],
    )?;
    session.close().await
}

async fn transient_size_refusal() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let (fork, events) = session
        .agent
        .fork(ForkRequest::latest().transient())
        .await
        .map_err(failed("fork"))?;
    drop(events);
    fork.set_auto_compact_token_limit(Some(TRIGGER))
        .await
        .map_err(failed("trigger"))?;
    session.wire.overflows.store(1, Ordering::Release);
    let mut turn = fork
        .prompt(PromptRequest::new("mark-fork").request_id("mark-fork"))
        .await
        .map_err(failed("prompt the fork"))?;
    let mut events = Vec::new();
    while let Some(event) = nanocode_sync::StreamExt::next(&mut turn).await {
        events.push(event);
    }
    match turn.await {
        Err(NanocodeError::CompactionRefused(refusal)) => {
            return Err(format!("a size refusal in a fork ended with: {refusal}"));
        }
        Err(_) => {}
        Ok(_) => return Err("a transient fork compacted".to_owned()),
    }
    let ends = (
        count(&events, AgentEventKind::RunError),
        count(&events, AgentEventKind::RunFailed),
    );
    if ends != (1, 1) {
        return Err(format!(
            "a size refusal in a fork ended with events {ends:?}"
        ));
    }
    fork.shutdown().await.map_err(failed("shutdown fork"))?;
    session.close().await
}

async fn unresolved_install(applied: bool) -> Result<(), String> {
    let store = Arc::new(Store::default());
    let session = Session::on_store(&store).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    store.lost.put(applied);
    let receipt = session.begin(None).await?.receipt().await;
    if !matches!(
        receipt.outcome,
        CompactionOutcome::Failed(CompactionFailure::Unresolved(_))
    ) {
        return Err(format!(
            "an install whose append lost its answer ended {}",
            status(&receipt)
        ));
    }
    spent(&receipt, 2, true)?;
    if !session.agent.is_stopped() {
        return Err("the driver still runs after an unresolved install".to_owned());
    }
    store.down.store(false, Ordering::Release);
    session.ask("mark-after").await?;
    if session.last_installed()?.is_some() != applied {
        return Err("the reopened session reports another last compaction".to_owned());
    }
    let sent = session.wire.conversation(&session.wire.last_turn());
    match applied {
        true => ordered(
            &sent,
            &[SUMMARY_FIRST, "answer-2.", "mark-after"],
            &["mark-old"],
        )?,
        false => ordered(
            &sent,
            &[
                "mark-old",
                "answer-1.",
                "mark-edge",
                "answer-2.",
                "mark-after",
            ],
            &[SUMMARY],
        )?,
    }
    session.same_when_reopened().await?;
    session.close().await
}

async fn unresolved_instructions(applied: bool) -> Result<(), String> {
    let store = Arc::new(Store::default());
    let session = Session::on_store(&store).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    store.lost.put(applied);
    let render = Render::now(RENDERED);
    let receipt = session.begin(Some(&render)).await?.receipt().await;
    if receipt.status() != "unresolved" {
        return Err(format!(
            "an install whose append lost its answer ended {}",
            status(&receipt)
        ));
    }
    store.down.store(false, Ordering::Release);
    for turn in ["mark-after", "mark-later"] {
        session.ask(turn).await?;
        session.told(turn, applied, [usize::from(!applied), 0])?;
    }
    session.close().await
}

async fn notice_lost_with_its_turn() -> Result<(), String> {
    let store = Arc::new(Store::default());
    let session = Session::on_store(&store).await?;
    session.ask("mark-first").await?;
    session.host.edit(RENDERED);
    store.refusals.store(1, Ordering::Release);
    if session.ask("mark-lost").await.is_ok() {
        return Err("a turn ended though the store refused its append".to_owned());
    }
    for turn in ["mark-after", "mark-later"] {
        session.ask(turn).await?;
        session.told(turn, false, [1, 0])?;
    }
    session.close().await
}

async fn idle_refold_error() -> Result<(), String> {
    let store = Arc::new(Store::default());
    let session = Session::on_store(&store).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let ticket = session.begin_held().await?;
    store.down.store(true, Ordering::Release);
    if session
        .agent
        .append_developer_message("mark-note")
        .await
        .is_ok()
    {
        return Err("a message was stored while the store was down".to_owned());
    }
    session.release_summary().await;
    let receipt = ticket.receipt().await;
    match &receipt.outcome {
        CompactionOutcome::Failed(CompactionFailure::Install(error))
            if error.execution_policy_disposition() == Some(ExecutionPolicyDisposition::Reopen) => {
        }
        _ => {
            return Err(format!(
                "an idle install without a readable log ended {}",
                status(&receipt)
            ));
        }
    }
    spent(&receipt, 2, true)
}

async fn shutdown_under_ticket() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let ticket = session.begin_held().await?;
    let logged = session.logged().await?;
    session
        .agent
        .shutdown()
        .await
        .map_err(failed("shutdown under a ticket"))?;
    session.release_summary().await;
    let receipt = ticket.receipt().await;
    if !matches!(receipt.outcome, CompactionOutcome::Cancelled) {
        return Err(format!(
            "a ticket open at shutdown ended {}",
            status(&receipt)
        ));
    }
    if session.logged().await? != logged {
        return Err("a ticket wrote to the log after shutdown".to_owned());
    }
    session
        .runtime
        .shutdown()
        .await
        .map_err(failed("shutdown runtime"))
}

async fn dropped_under_ticket() -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let ticket = session.begin_held().await?;
    let logged = session.logged().await?;
    let Session {
        runtime,
        agent,
        facts,
        wire,
        ..
    } = session;
    drop(agent);
    wire.release_summary();
    let receipt = ticket.receipt().await;
    if !matches!(receipt.outcome, CompactionOutcome::Cancelled) {
        return Err(format!(
            "a ticket open when the session was dropped ended {}",
            status(&receipt)
        ));
    }
    let replay = FactLog::replay(&*facts.log(SESSION))
        .await
        .map_err(failed("replay"))?;
    if replay.facts.len() != logged {
        return Err("a dropped session's ticket wrote to the log".to_owned());
    }
    runtime.shutdown().await.map_err(failed("shutdown runtime"))
}

async fn gated_attempts(finish: bool) -> Result<(), String> {
    let session = Session::fresh(Wire::new(false), None).await?;
    session.large(["mark-old", "mark-edge"]).await?;
    let asked = Arc::new(Atom::new(Vec::<AttemptBoundary>::new()));
    let record = Arc::clone(&asked);
    let gate: BeforeAttempt = Arc::new(move |boundary| {
        record.update(|asked| asked.push(boundary.clone()));
        let decision = match finish && boundary.attempt == 2 {
            true => AttemptDecision::Finish,
            false => AttemptDecision::Continue,
        };
        Box::pin(async move { Some((boundary, decision)) })
    });
    session
        .agent
        .set_compaction_gate(Some(gate))
        .map_err(failed("gate"))?;
    let ticket = session.begin(None).await?;
    session.ask("mark-ungated").await?;
    let receipt = ticket.receipt().await;
    let expected = if finish { "cancelled" } else { "installed" };
    if receipt.status() != expected {
        return Err(format!("a gated ticket ended {}", status(&receipt)));
    }
    spent(&receipt, if finish { 1 } else { 2 }, true)?;
    let id = ticket.id().to_string();
    let attempts = asked.get();
    if attempts.len() != 2
        || attempts
            .iter()
            .zip(1..)
            .any(|(asked, attempt)| asked.attempt != attempt || asked.request_id != id)
    {
        return Err(format!("the ticket's gate was asked {attempts:?}"));
    }
    session.close().await
}

type Case = (
    &'static str,
    fn() -> std::pin::Pin<Box<dyn Future<Output = Result<(), String>>>>,
);

const CASES: &[Case] = &[
    ("tail after 0 turns", || Box::pin(tail(0))),
    ("tail after 1 turn", || Box::pin(tail(1))),
    ("tail after 2 turns", || Box::pin(tail(2))),
    ("turn open at the cut", || Box::pin(turn_open_at_cut())),
    ("ready at a turn's end 1", || {
        Box::pin(ready_at_turn_end(false))
    }),
    ("ready at a turn's end 2", || {
        Box::pin(ready_at_turn_end(false))
    }),
    ("ready at a turn's end 3", || {
        Box::pin(ready_at_turn_end(false))
    }),
    ("ready at a turn's end 4", || {
        Box::pin(ready_at_turn_end(false))
    }),
    ("ready at a turn's end with a note", || {
        Box::pin(ready_at_turn_end(true))
    }),
    ("a note before a turn starts", || {
        Box::pin(before_turn_starts(Written::Note))
    }),
    ("an effort before a turn starts", || {
        Box::pin(before_turn_starts(Written::Thinking))
    }),
    ("an append the store refuses", || Box::pin(refused_append())),
    ("stale history", || Box::pin(stale_history())),
    ("provider refusal", || Box::pin(failure(Failure::Refused))),
    ("second call refused", || {
        Box::pin(failure(Failure::SecondRefused))
    }),
    ("empty summary", || Box::pin(failure(Failure::Empty))),
    ("cancelled", || Box::pin(failure(Failure::Cancelled))),
    ("two thresholds", || Box::pin(two_thresholds())),
    ("refused threshold", || {
        Box::pin(failed_threshold(SummaryReply::Refused))
    }),
    ("longer summary", || {
        Box::pin(failed_threshold(SummaryReply::Longer))
    }),
    ("beside a Claude turn", || Box::pin(unchanged_beside(false))),
    ("beside a Gemini turn", || Box::pin(unchanged_beside(true))),
    ("size refusal", || Box::pin(size_refusal())),
    ("size refusal in a transient fork", || {
        Box::pin(transient_size_refusal())
    }),
    ("install over a failed turn", || Box::pin(failed_turn())),
    ("full window", || Box::pin(waits_when_full())),
    ("prompt during the render", || {
        Box::pin(prompt_during(Held::Render))
    }),
    ("prompt during the install", || {
        Box::pin(prompt_during(Held::Install))
    }),
    ("instructions set during the render", || {
        Box::pin(edited_during_render())
    }),
    ("a kept notice that still holds", || {
        Box::pin(instructions_told_in_the_tail(CALLED, 0))
    }),
    ("a kept notice an install undoes", || {
        Box::pin(instructions_told_in_the_tail(RENDERED, 1))
    }),
    ("prompt during an install without a gate log", || {
        Box::pin(prompt_during_state_install())
    }),
    ("unresolved install, applied", || {
        Box::pin(unresolved_install(true))
    }),
    ("unresolved install, lost", || {
        Box::pin(unresolved_install(false))
    }),
    ("instructions of an unresolved install, applied", || {
        Box::pin(unresolved_instructions(true))
    }),
    ("instructions of an unresolved install, lost", || {
        Box::pin(unresolved_instructions(false))
    }),
    ("a notice lost with its turn", || {
        Box::pin(notice_lost_with_its_turn())
    }),
    ("idle refold error", || Box::pin(idle_refold_error())),
    ("shutdown under a ticket", || {
        Box::pin(shutdown_under_ticket())
    }),
    (
        "dropped under a ticket",
        || Box::pin(dropped_under_ticket()),
    ),
    ("gated redirects", || Box::pin(attempt::redirects())),
    ("gated turns", || Box::pin(attempt::turns())),
    ("gated attempts", || Box::pin(gated_attempts(false))),
    ("gate finishes", || Box::pin(gated_attempts(true))),
];

pub(crate) fn run_checks(
    seed: u64,
    mutation: PiCompactionMutation,
) -> Result<(u64, PiCompactionStats), String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut stats = PiCompactionStats::default();
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    for (name, case) in CASES.iter().chain(overflow::CASES).chain(turn::CASES) {
        let label = format!("pi_compaction {name}");
        stats.cases += 1;
        match epoch(seed, &clock, &label, case()) {
            (Ended::Finished, Some(Ok(()))) => {
                digest = fnv(digest, format!("{name} {}", clock.now_ns()).as_bytes());
            }
            (Ended::Finished, Some(Err(error))) => wrong.push(format!("{label}: {error}")),
            (ended, _) => wrong.push(format!("{label}: ended {ended:?} without a result")),
        }
    }
    PiCompactionMutation::None.apply();
    if wrong.is_empty() {
        Ok((digest, stats))
    } else {
        Err(wrong.join(" | "))
    }
}
