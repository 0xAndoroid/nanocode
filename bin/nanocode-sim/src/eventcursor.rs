use std::{
    collections::{BTreeMap, VecDeque},
    future::Future,
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    ClaudeClient, ForkRequest, HarnessFamily, HostFuture, ModelSelection, Nanocode, PromptRequest,
    Thinking, Tools,
    backend::Prompt,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    durability::SessionRecord,
    session_host::{Driven, InboxHost, LoggedEvent, MovedQueued, Submission, Submitted, TurnInbox},
};
use nanocode_agent::{
    EventLog as _, GateLog, Recording, SessionEvent, TurnLog as _, TurnState,
    events::{
        AGENT_EVENT_PROTOCOL_VERSION, AgentEvent, AgentEventKind, AgentEventTiming, EventPayload,
    },
};
use nanocode_durability_core::{
    EffectResult, Fact, FactLog as _, ModelOut, StoredFact, Value as FactValue,
};
use nanocode_gatelog::{
    AtRisk, Codec, GateStore as _, MemoryGates, Session, SqlGates, ThinkingRetention,
};
use nanocode_gates::{GateConfig, GateFacts, GateStateStore, Policy, SharedGates, Window};
use nanocode_sync::Atom;
use nanocode_tool_host::effects::EffectClass;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended, Executor, Task},
    inboxstress::pumped,
    rng::{FNV_OFFSET, Rng, fnv},
    steercarry::event_stream,
    writeset::Lite,
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-00000000e5c0";
const CLAUDE_MODEL: &str = "claude-haiku-5-5";
const CODEX_MODEL: &str = "gpt-6-luna";
const PROBE: &str = "probe";
const COMPACTION_TRIGGER: &str = "\"type\":\"compaction_trigger\"";
const LIVES: u64 = 4;
const DRIVES_MAX: u64 = 200;
const DRIVE_PAUSE: Duration = Duration::from_millis(20);
const LIFE_LIMIT: Duration = Duration::from_secs(600);
const PAGE_ALL: usize = 100_000;
const STEER: &str = "steered";
const QUIET: &str = "quiet";
const COMPACT_AT: u64 = 100_000;
const COMPACTED: &str = "compaction.settled";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventCursorMutation {
    None,
    Renumbered,
    AnchorDropped,
    Unplaced,
    PlacedWritten,
}

impl EventCursorMutation {
    const ALL: [Self; 5] = [
        Self::None,
        Self::Renumbered,
        Self::AnchorDropped,
        Self::Unplaced,
        Self::PlacedWritten,
    ];

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|mutation| mutation.name() == name)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Renumbered => nanocode_gates::sim::Mutation::EventsRenumbered.name(),
            Self::AnchorDropped => nanocode_gates::sim::Mutation::EventAnchorDropped.name(),
            Self::Unplaced => "published_unplaced",
            Self::PlacedWritten => nanocode_gates::sim::Mutation::EventsPlacedWritten.name(),
        }
    }

    pub fn names() -> String {
        Self::ALL
            .iter()
            .skip(1)
            .map(|mutation| mutation.name())
            .collect::<Vec<_>>()
            .join("|")
    }

    fn install(self) {
        nanocode_gates::sim::mutate(match self {
            Self::Renumbered => nanocode_gates::sim::Mutation::EventsRenumbered,
            Self::AnchorDropped => nanocode_gates::sim::Mutation::EventAnchorDropped,
            Self::PlacedWritten => nanocode_gates::sim::Mutation::EventsPlacedWritten,
            Self::None | Self::Unplaced => nanocode_gates::sim::Mutation::None,
        });
        nanocode_agent::gate_log::sim::mutate(if self == Self::Unplaced {
            nanocode_agent::gate_log::sim::Mutation::PublishedUnplaced
        } else {
            nanocode_agent::gate_log::sim::Mutation::None
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct EventCursorStats {
    pub seeds: u64,
    pub cases: u64,
    pub turns: u64,
    pub pages: u64,
    pub logged: u64,
    pub published: u64,
    pub compactions: u64,
    pub steers: u64,
    pub forks: u64,
    pub unfolded: u64,
}

impl EventCursorStats {
    pub const fn add(&mut self, other: &Self) {
        self.seeds += other.seeds;
        self.cases += other.cases;
        self.turns += other.turns;
        self.pages += other.pages;
        self.logged += other.logged;
        self.published += other.published;
        self.compactions += other.compactions;
        self.steers += other.steers;
        self.forks += other.forks;
        self.unfolded += other.unfolded;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Claude,
    Codex,
}

#[derive(Clone, Copy, Debug)]
struct Case {
    backend: Backend,
    sole: bool,
    effect: EffectClass,
    parallel: bool,
    acknowledges: bool,
    shuts_down: bool,
}

impl Case {
    fn of(seed: u64, backend: Backend) -> Self {
        let mut rng = Rng::derive(seed, &format!("event_cursor {backend:?}"));
        Self {
            backend,
            sole: rng.chance(500_000),
            effect: if rng.chance(500_000) {
                EffectClass::External
            } else {
                EffectClass::None
            },
            parallel: rng.chance(500_000),
            acknowledges: rng.chance(300_000),
            shuts_down: rng.chance(500_000),
        }
    }
}

#[derive(Clone, Debug)]
struct Round {
    text: Option<String>,
    tools: usize,
    tokens: u64,
}

impl Round {
    const fn new(text: Option<String>, tools: usize) -> Self {
        Self {
            text,
            tools,
            tokens: 10,
        }
    }

    fn says(text: impl Into<String>) -> Self {
        Self::new(Some(text.into()), 0)
    }
}

#[derive(Default)]
struct Wire {
    script: Atom<VecDeque<Round>>,
    calls: AtomicU64,
    probes: AtomicU64,
    entered: AtomicU64,
    held: Atom<bool>,
}

impl Wire {
    fn next(&self, compacting: bool) -> Round {
        if compacting {
            return Round::says("a summary of the work so far");
        }
        self.script
            .update(VecDeque::pop_front)
            .unwrap_or_else(|| Round::says("nothing more to say"))
    }
}

struct Probe(Arc<Wire>);

impl nanocode::FunctionHandler for Probe {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            let number = self.0.probes.fetch_add(1, Ordering::AcqRel);
            self.0.entered.fetch_add(1, Ordering::AcqRel);
            let pause = 1 + (number * 7) % 13;
            nanocode_platform::sleep(Duration::from_millis(pause)).await;
            until(|| !*self.0.held.get()).await;
            Ok(Value::String(format!("probed {number}")))
        })
    }
}

struct ClaudeWire(Arc<Wire>);

fn claude_stream(number: u64, round: &Round) -> String {
    let mut events = vec![
        json!({"type":"message_start","message":{"id":format!("msg_{number}"),"type":"message","role":"assistant","model":CLAUDE_MODEL,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":round.tokens,"output_tokens":0}}}),
    ];
    let mut blocks = Vec::new();
    if let Some(text) = &round.text {
        blocks.push((
            json!({"type":"text","text":""}),
            json!({"type":"text_delta","text":text}),
        ));
    }
    for tool in 0..round.tools {
        blocks.push((
            json!({"type":"tool_use","id":format!("toolu_{number}_{tool}"),"name":PROBE,"input":{}}),
            json!({"type":"input_json_delta","partial_json":json!({"at":tool}).to_string()}),
        ));
    }
    for (index, (block, delta)) in blocks.into_iter().enumerate() {
        events.push(json!({"type":"content_block_start","index":index,"content_block":block}));
        events.push(json!({"type":"content_block_delta","index":index,"delta":delta}));
        events.push(json!({"type":"content_block_stop","index":index}));
    }
    let stop = if round.tools > 0 {
        "tool_use"
    } else {
        "end_turn"
    };
    events.push(json!({"type":"message_delta","delta":{"stop_reason":stop,"stop_sequence":null},"usage":{"output_tokens":5}}));
    events.push(json!({"type":"message_stop"}));
    streamed(&events)
}

fn codex_stream(number: u64, round: &Round, compacting: bool) -> String {
    let id = format!("resp_{number}");
    let mut events = vec![json!({"type":"response.created","response":{"id":id}})];
    let mut items = Vec::new();
    if compacting {
        items.push(json!({"type":"compaction","id":format!("cmp_{number}"),"encrypted_content":format!("COMPACTED{number}")}));
    } else {
        if let Some(text) = &round.text {
            items.push(json!({"type":"message","id":format!("item_{number}"),"role":"assistant","content":[{"type":"output_text","text":text}]}));
        }
        for tool in 0..round.tools {
            items.push(json!({"type":"function_call","id":format!("fc_{number}_{tool}"),"call_id":format!("call_{number}_{tool}"),"name":PROBE,"arguments":json!({"at":tool}).to_string()}));
        }
    }
    for (index, item) in items.into_iter().enumerate() {
        events.push(json!({"type":"response.output_item.done","output_index":index,"item":item}));
    }
    events.push(json!({"type":"response.completed","response":{"id":id,"status":"completed","output":[],"usage":{"input_tokens":round.tokens,"output_tokens":5,"total_tokens":round.tokens + 5}}}));
    streamed(&events)
}

fn streamed(events: &[Value]) -> String {
    events
        .iter()
        .map(|event| {
            format!(
                "event: {}\ndata: {event}\n\n",
                event
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
            )
        })
        .collect()
}

impl HttpTransport for ClaudeWire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let compacting = request.body.contains(crate::memory::COMPACT_MARK)
                || request.body.contains(r#""type":"summarize""#);
            drop(request);
            nanocode_platform::sleep(Duration::from_millis(20)).await;
            let number = self.0.calls.fetch_add(1, Ordering::AcqRel) + 1;
            let sse = claude_stream(number, &self.0.next(compacting));
            Ok(HttpResponse::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

struct CodexWire(Arc<Wire>);

impl nanocode::http::Layer for CodexWire {
    fn send<'a>(
        &'a self,
        request: nanocode::http::Request,
        _next: nanocode::http::Next<'a>,
    ) -> nanocode::http::BoxFuture<'a, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let compacting = String::from_utf8_lossy(&body).contains(COMPACTION_TRIGGER);
            nanocode_platform::sleep(Duration::from_millis(20)).await;
            let number = self.0.calls.fetch_add(1, Ordering::AcqRel) + 1;
            let sse = codex_stream(number, &self.0.next(compacting), compacting);
            Ok(nanocode::http::Response::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Named {
    kind: String,
    request_id: Option<String>,
    detail: String,
}

fn named(event: &LoggedEvent) -> Named {
    let body: Value = serde_json::from_str(event.event.get()).unwrap_or(Value::Null);
    let kind = body
        .get("type")
        .or_else(|| body.pointer("/event/type"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let payload = body
        .pointer("/event/payload")
        .cloned()
        .unwrap_or(Value::Null);
    let detail = if kind == COMPACTED {
        payload.get("status").and_then(Value::as_str)
    } else {
        ["call_id", "text", "kind"]
            .into_iter()
            .find_map(|name| payload.get(name).and_then(Value::as_str))
    }
    .unwrap_or_default()
    .to_owned();
    Named {
        kind: if kind == "run.failed" {
            "run.completed".to_owned()
        } else {
            kind
        },
        request_id: event.request_id.clone(),
        detail,
    }
}

#[derive(Clone, Debug)]
struct Published {
    life: u64,
    seq: u64,
    named: Named,
}

#[derive(Default)]
struct Host {
    life: AtomicU64,
    published: Atom<Vec<Published>>,
}

impl Host {
    fn took(&self, events: &[LoggedEvent]) {
        let life = self.life.load(Ordering::Acquire);
        self.published.update(|published| {
            published.extend(events.iter().map(|event| Published {
                life,
                seq: event.seq,
                named: named(event),
            }));
        });
    }
}

impl InboxHost for Host {
    fn publish(&self, events: Vec<LoggedEvent>) -> HostFuture<'_, Result<(), String>> {
        Box::pin(async move {
            self.took(&events);
            Ok(())
        })
    }
}

struct Effects(EffectClass);

impl nanocode_gates::Tools for Effects {
    fn effect(&self, _tool: &str) -> EffectClass {
        self.0
    }
}

#[derive(Default)]
struct Known {
    events: BTreeMap<u64, Named>,
    compacted: u64,
    saved: Vec<u64>,
}

struct World {
    case: Case,
    gates: SharedGates,
    wire: Arc<Wire>,
    host: Arc<Host>,
    known: Atom<Known>,
    stats: Atom<EventCursorStats>,
}

impl Clone for Known {
    fn clone(&self) -> Self {
        Self {
            events: self.events.clone(),
            compacted: self.compacted,
            saved: self.saved.clone(),
        }
    }
}

struct Process {
    inbox: TurnInbox<GateLog>,
    pump: HostFuture<'static, ()>,
    runtime: Nanocode,
}

async fn until(check: impl Fn() -> bool) {
    while !check() {
        nanocode_platform::sleep(Duration::from_millis(1)).await;
    }
}

fn facts(world: &World) -> Arc<GateFacts> {
    let names = vec!["python".to_owned(), PROBE.to_owned()];
    let extract: Arc<dyn nanocode_gates::Extract> = match world.case.backend {
        Backend::Claude => Arc::new(nanocode::claude::durability::ClaudeExtract::new(names)),
        Backend::Codex => Arc::new(nanocode_backend_codex::durability::CodexExtract::new(
            false, names,
        )),
    };
    Arc::new(
        GateFacts::new(GateConfig {
            store: Arc::clone(&world.gates),
            policy: Policy {
                codec: Codec::Plain,
                at_risk: AtRisk::default(),
                seen: Window::Turns(8),
                thinking: ThinkingRetention::Session,
            },
            extract,
            tools: Arc::new(Effects(world.case.effect)),
            workspace: None,
        })
        .pin_model_boundaries(),
    )
}

async fn open(world: &World) -> Result<Process, String> {
    let facts = facts(world);
    let store = nanocode::session_store(GateStateStore::new(Arc::clone(&facts)))
        .map_err(|error| format!("session store: {error}"))?;
    let log = GateLog::open(facts.log(SESSION), SESSION)
        .await
        .map_err(|error| format!("gate log: {error}"))?
        .acknowledging(world.case.acknowledges);
    let tools = Tools::builder()
        .without_defaults()
        .tool(
            nanocode::FunctionTool::new(
                PROBE,
                "Probe one value",
                json!({"type": "object", "properties": {"at": {"type": "integer"}}}),
                Arc::new(Probe(Arc::clone(&world.wire))),
            )
            .parallel_tool_calls(world.case.parallel),
        )
        .build()
        .map_err(|error| format!("tools: {error}"))?;
    let builder = Nanocode::builder(crate::context())
        .tools(tools)
        .runner_management(false)
        .thinking(Thinking::Low)
        .workspace(std::env::temp_dir())
        .durability(store.clone())
        .gate_turns(facts);
    let (builder, selection) = match world.case.backend {
        Backend::Claude => {
            let client = ClaudeClient::messages_api(
                "http://model.sim/v1",
                "sk-sim",
                Duration::from_secs(10),
                Duration::from_secs(120),
            )
            .map_err(|error| format!("claude client: {error}"))?
            .with_transport(ClaudeWire(Arc::clone(&world.wire)));
            (
                builder.claude(nanocode::ClaudeHarness::new(client).direct_tools_for(|_| true)),
                ModelSelection::new(HarnessFamily::Claude, CLAUDE_MODEL),
            )
        }
        Backend::Codex => {
            let openai = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
                .api_base_url("http://model.sim/v1")
                .transport(nanocode::codex::transport::ResponsesTransport::Https)
                .http_layer(CodexWire(Arc::clone(&world.wire)))
                .model(nanocode::codex::Model::Luna)
                .build()
                .map_err(|error| format!("openai client: {error}"))?;
            (
                builder.openai(nanocode::CodexHarness::new(openai).direct_tools_for(|_| true)),
                ModelSelection::new(HarnessFamily::Codex, CODEX_MODEL),
            )
        }
    };
    let runtime = builder
        .build()
        .map_err(|error| format!("runtime build: {error}"))?;
    let record = SessionRecord::root(SESSION, selection, None);
    let (inbox, pump) = TurnInbox::open(
        (*runtime).clone(),
        &store,
        record,
        Arc::new(log),
        Arc::clone(&world.host) as Arc<dyn InboxHost>,
        Duration::from_millis(5),
    )
    .await
    .map_err(|error| format!("open inbox: {error}"))?;
    inbox
        .agent()
        .set_auto_compact_token_limit(Some(COMPACT_AT))
        .await
        .map_err(|error| format!("set the compaction limit: {error}"))?;
    Ok(Process {
        inbox,
        pump,
        runtime,
    })
}

async fn submit(process: &Process, world: &World, id: &str, prompt: &str) -> Result<(), String> {
    let submitted = process
        .inbox
        .log()
        .submit(&Submission {
            request_id: id.to_owned(),
            prompt: Prompt::new(prompt),
            hand: None,
            metadata: serde_json::value::to_raw_value(&json!({})).expect("an object encodes"),
        })
        .await
        .map_err(|error| format!("submit {id}: {error}"))?;
    if let Submitted::Accepted { event, .. } = submitted {
        world.host.took(&[event]);
    }
    Ok(())
}

async fn drive(process: &Process) -> Result<(), String> {
    for _ in 0..DRIVES_MAX {
        let driven = process
            .inbox
            .drive(None)
            .await
            .map_err(|error| format!("drive: {error}"))?;
        let queued = process
            .inbox
            .log()
            .pending()
            .await
            .map_err(|error| format!("pending: {error}"))?;
        if matches!(driven, Driven::Idle) && queued.is_empty() {
            return Ok(());
        }
        nanocode_platform::sleep(DRIVE_PAUSE).await;
    }
    Err(format!("the turn did not settle after {DRIVES_MAX} drives"))
}

fn rounds(rng: &mut Rng, id: &str) -> Vec<Round> {
    let mut rounds: Vec<Round> = (0..rng.range(0, 3))
        .map(|round| {
            let text = rng
                .chance(500_000)
                .then(|| format!("{id} looks into step {round}"));
            Round::new(text, usize::try_from(rng.range(1, 4)).unwrap_or(1))
        })
        .collect();
    if rng.chance(250_000)
        && let Some(last) = rounds.last_mut()
    {
        last.tokens = COMPACT_AT * 2;
        if rng.chance(500_000) {
            rounds.push(Round::new(None, 1));
        }
    }
    rounds.push(Round::says(format!("{id} is answered")));
    rounds
}

async fn turn(
    process: &Process,
    world: &World,
    rng: &mut Rng,
    id: &str,
    steers: bool,
) -> Result<(), String> {
    let mut script = rounds(rng, id);
    let steers = steers && script.len() > 1;
    if steers {
        script.push(Round::says(format!("{id} answers the steer")));
    }
    world.wire.script.set(script.into());
    world.wire.entered.store(0, Ordering::Release);
    world.wire.held.set(steers);
    submit(process, world, id, &format!("please handle {id}")).await?;
    if steers {
        let (driven, steered) = nanocode_sync::join!(drive(process), steer(process, world, id));
        steered?;
        driven?;
    } else {
        drive(process).await?;
    }
    if let Some(ticket) = process
        .inbox
        .agent()
        .open_compaction()
        .map_err(|error| format!("open compaction after {id}: {error}"))?
    {
        ticket.receipt().await;
    }
    if !process
        .inbox
        .settle()
        .await
        .map_err(|error| format!("settle after {id}: {error}"))?
    {
        return Err(format!("the inbox was not idle after {id}"));
    }
    world.stats.update(|stats| stats.turns += 1);
    audit(process.inbox.log(), world, &format!("after {id}")).await
}

async fn steer(process: &Process, world: &World, id: &str) -> Result<(), String> {
    until(|| world.wire.entered.load(Ordering::Acquire) > 0).await;
    let steer = format!("{id}-{STEER}");
    submit(process, world, &steer, "and cover this as well").await?;
    let moved = process
        .inbox
        .move_queued(&steer, Some(id))
        .await
        .map_err(|error| format!("move {steer}: {error}"))?;
    if matches!(moved, MovedQueued::Moved) {
        world.stats.update(|stats| stats.steers += 1);
    }
    world.wire.held.set(false);
    Ok(())
}

async fn page(log: &GateLog, after: u64, limit: usize) -> Result<(Vec<LoggedEvent>, bool), String> {
    log.page(after, limit)
        .await
        .map(|page| (page.events, page.has_more))
        .map_err(|error| format!("page({after}): {error}"))
}

fn seqs(events: &[LoggedEvent]) -> Vec<u64> {
    events.iter().map(|event| event.seq).collect()
}

async fn audit(log: &GateLog, world: &World, when: &str) -> Result<(), String> {
    let (all, _) = page(log, 0, PAGE_ALL).await?;
    let published = world.host.published.get();
    let compactions = compactions(&published);
    let compacted = log
        .compacted_through()
        .await
        .map_err(|error| format!("compacted_through: {error}"))?;
    if (compactions == 0) != (compacted == 0) {
        return Err(format!(
            "event_cursor_compacted {when}: the session compacted {compactions} times, and the log says events through seq {compacted} are gone"
        ));
    }
    world.known.update(|known| known.compacted = compacted);
    let known = world.known.get();
    if let Some(pair) = all.windows(2).find(|pair| pair[0].seq >= pair[1].seq) {
        return Err(format!(
            "event_cursor_order {when}: page(0) returns seq {} before {}",
            pair[0].seq, pair[1].seq
        ));
    }
    let highest = known.events.keys().next_back().copied().unwrap_or(0);
    for event in &all {
        match known.events.get(&event.seq) {
            Some(named_before) if *named_before == named(event) => {}
            Some(before) => {
                return Err(format!(
                    "event_cursor_moved {when}: seq {} was {before:?} and is now {:?}",
                    event.seq,
                    named(event)
                ));
            }
            None if event.seq > highest => {}
            None => {
                return Err(format!(
                    "event_cursor_repeated {when}: {:?} takes seq {}, at or below {highest}, which a client already read",
                    named(event),
                    event.seq
                ));
            }
        }
    }
    let held = seqs(&all);
    if let Some((seq, lost)) = known
        .events
        .range(known.compacted + 1..)
        .find(|(seq, _)| held.binary_search(seq).is_err())
    {
        return Err(format!(
            "event_cursor_lost {when}: {lost:?} at seq {seq} is gone without a compaction"
        ));
    }
    resumed(log, &all, &known, &published, when).await?;
    placed(&all, &known, &published, when)?;
    world.stats.update(|stats| {
        stats.pages += known.saved.len() as u64 + 1;
        stats.logged = stats.logged.max(all.len() as u64);
        stats.published = published.len() as u64;
        stats.compactions = compactions;
    });
    world.known.update(|known| {
        known.saved.extend(held.last().copied());
        known.saved.dedup();
        known
            .events
            .extend(all.iter().map(|event| (event.seq, named(event))));
    });
    Ok(())
}

fn compactions(published: &[Published]) -> u64 {
    published
        .iter()
        .filter(|event| event.named.kind == COMPACTED && event.named.detail == "installed")
        .count() as u64
}

async fn resumed(
    log: &GateLog,
    all: &[LoggedEvent],
    known: &Known,
    published: &[Published],
    when: &str,
) -> Result<(), String> {
    let live = published.iter().rev().step_by(5).take(4);
    for saved in known
        .saved
        .iter()
        .copied()
        .chain(live.map(|event| event.seq))
    {
        let (later, _) = page(log, saved, PAGE_ALL).await?;
        let wanted: Vec<u64> = all
            .iter()
            .map(|event| event.seq)
            .filter(|seq| *seq > saved)
            .collect();
        if seqs(&later) != wanted {
            return Err(format!(
                "event_cursor_resume {when}: page({saved}) returns {:?}, not {wanted:?}",
                seqs(&later)
            ));
        }
    }
    let mut cursor = 0;
    let mut paged = Vec::new();
    loop {
        let (events, more) = page(log, cursor, 3).await?;
        cursor = events.last().map_or(cursor, |event| event.seq);
        paged.extend(seqs(&events));
        if !more {
            break;
        }
    }
    if paged != seqs(all) {
        return Err(format!(
            "event_cursor_pages {when}: pages of three return {paged:?}, not {:?}",
            seqs(all)
        ));
    }
    let turns: std::collections::BTreeSet<&str> = all
        .iter()
        .filter_map(|event| event.request_id.as_deref())
        .collect();
    for turn in turns {
        let of_turn = log
            .turn_page(turn, 0, PAGE_ALL)
            .await
            .map_err(|error| format!("turn_page({turn}): {error}"))?;
        let wanted: Vec<u64> = all
            .iter()
            .filter(|event| event.request_id.as_deref() == Some(turn))
            .map(|event| event.seq)
            .collect();
        if seqs(&of_turn.events) != wanted {
            return Err(format!(
                "event_cursor_turn_page {when}: turn_page({turn}) returns {:?}, not {wanted:?}",
                seqs(&of_turn.events)
            ));
        }
    }
    Ok(())
}

fn placed(
    all: &[LoggedEvent],
    known: &Known,
    published: &[Published],
    when: &str,
) -> Result<(), String> {
    let mut last = BTreeMap::new();
    let mut taken = BTreeMap::new();
    if let Some(event) = published.iter().find(|event| event.seq == 0) {
        return Err(format!(
            "event_cursor_unnumbered {when}: life {} published {:?} without a seq",
            event.life, event.named
        ));
    }
    for event in published {
        let before = last.insert(event.life, event.seq).unwrap_or(0);
        if before >= event.seq {
            return Err(format!(
                "event_cursor_published_order {when}: life {} published {:?} at seq {} after seq {before}",
                event.life, event.named, event.seq
            ));
        }
        taken.insert(event.seq, &event.named);
    }
    let reached = taken.keys().next_back().copied().unwrap_or(0);
    for event in all.iter().filter(|event| event.seq <= reached) {
        let logged = named(event);
        match taken.get(&event.seq) {
            Some(live) if live.kind == logged.kind && live.detail == logged.detail => {}
            other => {
                return Err(format!(
                    "event_cursor_published {when}: page returns {logged:?} at seq {}, published has {other:?} there; it published {:?}",
                    event.seq,
                    published
                        .iter()
                        .filter(|live| live.named.kind == logged.kind
                            && live.named.detail == logged.detail)
                        .map(|live| live.seq)
                        .collect::<Vec<_>>()
                ));
            }
        }
    }
    let gone = known.compacted;
    let missing = taken.iter().find(|(seq, live)| {
        **seq > gone
            && ["assistant.message", "tool.result", "tool.call"].contains(&live.kind.as_str())
            && all.binary_search_by_key(*seq, |event| event.seq).is_err()
    });
    match missing {
        Some((seq, live)) => Err(format!(
            "event_cursor_unlogged {when}: published {live:?} at seq {seq}, which page does not return"
        )),
        None => Ok(()),
    }
}

async fn compact(process: &Process, world: &World) -> Result<(), String> {
    let before = world
        .host
        .published
        .read(|published| compactions(published));
    process
        .inbox
        .agent()
        .compact()
        .await
        .map_err(|error| format!("compact: {error}"))?;
    until(|| {
        world
            .host
            .published
            .read(|published| compactions(published))
            > before
    })
    .await;
    audit(process.inbox.log(), world, "after a compaction").await
}

async fn fork(process: &Process, world: &World) -> Result<String, String> {
    let (child, _events) = process
        .inbox
        .agent()
        .fork(ForkRequest::latest())
        .await
        .map_err(|error| format!("fork: {error}"))?;
    let id = child.session_id().to_owned();
    let own = facts(world);
    let log = GateLog::open(own.log(&id), &id)
        .await
        .map_err(|error| format!("fork log: {error}"))?;
    let inherited = page(&log, 0, PAGE_ALL).await?.0;
    drop(log);
    world
        .wire
        .script
        .set(VecDeque::from([Round::says("the fork answers")]));
    child
        .prompt(PromptRequest::new("continue in the fork").request_id("forked"))
        .await
        .map_err(|error| format!("fork prompt: {error}"))?
        .result()
        .await
        .map_err(|error| format!("fork turn: {error}"))?;
    child
        .shutdown()
        .await
        .map_err(|error| format!("fork shutdown: {error}"))?;
    let saved = inherited.last().map_or(0, |event| event.seq);
    for opened in 0..2 {
        let own = facts(world);
        let log = GateLog::open(own.log(&id), &id)
            .await
            .map_err(|error| format!("fork log: {error}"))?;
        let (all, _) = page(&log, 0, PAGE_ALL).await?;
        let (later, _) = page(&log, saved, PAGE_ALL).await?;
        let kept: Vec<(u64, Named)> = all
            .iter()
            .take(inherited.len())
            .map(|event| (event.seq, named(event)))
            .collect();
        let before: Vec<(u64, Named)> = inherited
            .iter()
            .map(|event| (event.seq, named(event)))
            .collect();
        if kept != before {
            return Err(format!(
                "event_cursor_fork: open {opened} of the fork returns {kept:?}, not {before:?}"
            ));
        }
        let turns: Vec<Option<String>> =
            later.iter().map(|event| event.request_id.clone()).collect();
        if later.is_empty() || turns.iter().any(|turn| turn.as_deref() != Some("forked")) {
            return Err(format!(
                "event_cursor_fork: open {opened} of the fork, page({saved}) returns the turns {turns:?}"
            ));
        }
    }
    world.stats.update(|stats| stats.forks += 1);
    Ok(id)
}

async fn reread(world: &World, number: u64) -> Result<(), String> {
    for opened in 0..2 {
        let facts = facts(world);
        let log = GateLog::open(facts.log(SESSION), SESSION)
            .await
            .map_err(|error| format!("reread the gate log: {error}"))?;
        audit(&log, world, &format!("at read {number}.{opened}")).await?;
    }
    Ok(())
}

async fn life(process: &Process, world: &World, rng: &mut Rng, number: u64) -> Result<(), String> {
    audit(process.inbox.log(), world, &format!("at open {number}")).await?;
    for at in 0..rng.range(1, 3) {
        let id = format!("t{number}-{at}");
        let steers = rng.chance(300_000);
        turn(process, world, rng, &id, steers).await?;
    }
    if number > 0 && rng.chance(500_000) {
        compact(process, world).await?;
        if rng.chance(500_000) {
            turn(process, world, rng, &format!("t{number}-after"), false).await?;
        }
    }
    if number + 1 == LIVES {
        fork(process, world).await?;
        audit(process.inbox.log(), world, "after a fork").await?;
    }
    if world.case.shuts_down {
        process
            .inbox
            .agent()
            .shutdown()
            .await
            .map_err(|error| format!("shutdown: {error}"))?;
        process
            .runtime
            .shutdown()
            .await
            .map_err(|error| format!("runtime shutdown: {error}"))?;
    }
    Ok(())
}

fn notified(kind: AgentEventKind, payload: &Value) -> Result<SessionEvent, String> {
    Ok(SessionEvent::Agent {
        event: AgentEvent {
            protocol_version: AGENT_EVENT_PROTOCOL_VERSION,
            request_id: Arc::from(QUIET),
            seq: 1,
            kind,
            payload: EventPayload::encode(payload).map_err(|error| error.to_string())?,
        },
        timing: AgentEventTiming {
            emitted_ns: 0,
            source_received_ns: None,
        },
        received_ns: 0,
    })
}

fn logged_output(id: &str, tool: bool) -> Result<StoredFact, String> {
    let mut content = vec![json!({"type": "text", "text": id})];
    if tool {
        content.push(
            json!({"type": "tool_use", "id": format!("toolu_{id}"), "name": PROBE, "input": {}}),
        );
    }
    let response = json!({"id": id, "type": "message", "role": "assistant", "model": CLAUDE_MODEL, "stop_reason": if tool { "tool_use" } else { "end_turn" }, "usage": {"input_tokens": 1, "output_tokens": 1}, "content": content});
    Ok(Fact::ModelOut(ModelOut {
        turn: QUIET.to_owned(),
        response: FactValue::Inline(
            serde_json::value::to_raw_value(&response).map_err(|error| error.to_string())?,
        ),
        content: None,
        duration_ns: None,
        attempt: None,
        time_to_first_event_ns: None,
        time_to_first_output_ns: None,
        replayed: false,
    }))
}

fn logged_result(id: &str) -> Result<StoredFact, String> {
    let output = json!({"success": true, "output": "probed"});
    Ok(Fact::EffectResult(EffectResult {
        call_id: format!("toolu_{id}"),
        output: FactValue::Inline(
            serde_json::value::to_raw_value(&output).map_err(|error| error.to_string())?,
        ),
        duration_ns: None,
        status: None,
        tool: None,
        structured_result: None,
    }))
}

async fn gates_of_turn(world: &World, rounds: u64, records: bool) -> Result<u64, String> {
    let store: SharedGates = Arc::new(MemoryGates::new());
    let world = World {
        case: world.case,
        gates: Arc::clone(&store),
        wire: Arc::default(),
        host: Arc::default(),
        known: Atom::default(),
        stats: Atom::default(),
    };
    let facts = facts(&world);
    let log = GateLog::open(facts.log(SESSION), SESSION)
        .await
        .map_err(|error| error.to_string())?;
    let record = async |kind: AgentEventKind, payload: Value| -> Result<(), String> {
        if !records {
            return Ok(());
        }
        log.record(Recording {
            session_id: SESSION,
            annotation: &serde_json::Map::new(),
            events: &[notified(kind, &payload)?],
            request_ids: &[Some(QUIET.to_owned())],
            read: &|_| false,
        })
        .await
        .map(drop)
    };
    let append = async |fact: StoredFact| -> Result<(), String> {
        log.facts()
            .append_at_tip(Box::new(move |_, sink| sink.append(fact)))
            .await
            .map(drop)
            .map_err(|error| error.to_string())
    };
    let pin = async || log.facts().pin().await.map_err(|error| error.to_string());
    log.submit(&Submission {
        request_id: QUIET.to_owned(),
        prompt: Prompt::new("probe quietly"),
        hand: None,
        metadata: serde_json::value::to_raw_value(&json!({})).map_err(|error| error.to_string())?,
    })
    .await
    .map_err(|error| error.to_string())?;
    log.start(QUIET).await.map_err(|error| error.to_string())?;
    record(
        AgentEventKind::InputAccepted,
        json!({"kind": "prompt", "request_id": QUIET}),
    )
    .await?;
    pin().await?;
    for round in 0..rounds {
        let id = format!("msg_quiet_{round}");
        append(logged_output(&id, true)?).await?;
        record(
            AgentEventKind::ModelCallCompleted,
            json!({"response_id": id}),
        )
        .await?;
        record(
            AgentEventKind::ToolCall,
            json!({"call_id": format!("toolu_{id}")}),
        )
        .await?;
        append(logged_result(&id)?).await?;
        record(
            AgentEventKind::ToolResult,
            json!({"call_id": format!("toolu_{id}")}),
        )
        .await?;
        pin().await?;
    }
    append(logged_output("msg_quiet_last", false)?).await?;
    record(
        AgentEventKind::ModelCallCompleted,
        json!({"response_id": "msg_quiet_last"}),
    )
    .await?;
    record(AgentEventKind::RunCompleted, json!({"status": "completed"})).await?;
    log.finish(QUIET, TurnState::Completed, &serde_json::Map::new())
        .await
        .map_err(|error| error.to_string())?;
    store
        .tip(&Session::new(SESSION))
        .await
        .map_err(|error| error.to_string())?
        .map(|tip| tip.head.last)
        .ok_or_else(|| "the quiet turn wrote no gate".to_owned())
}

async fn quiet(world: &World, rounds: u64) -> Result<(), String> {
    let silent = gates_of_turn(world, rounds, false).await?;
    let recorded = gates_of_turn(world, rounds, true).await?;
    if silent != recorded {
        return Err(format!(
            "event_cursor_gate: a turn of {rounds} tool rounds writes {silent} gates, and {recorded} when its events are recorded"
        ));
    }
    Ok(())
}

fn run<T>(
    seed: u64,
    clock: &Arc<Clock>,
    label: &str,
    work: impl Future<Output = Result<T, String>>,
) -> Result<T, String> {
    let result = std::cell::RefCell::new(None);
    let mut executor = Executor::new(Arc::clone(clock), Rng::derive(seed, label));
    let task: Task<'_> = Box::pin(async {
        result.replace(Some(work.await));
    });
    let limit = clock.now_ns() + u64::try_from(LIFE_LIMIT.as_nanos()).unwrap_or(u64::MAX);
    let ended = executor.run(vec![task], Some(limit));
    drop(executor);
    loop {
        let spawned = crate::host::spawned();
        if spawned.is_empty() {
            break;
        }
        drop(spawned);
    }
    match (ended, result.into_inner()) {
        (Ended::Finished, Some(result)) => result,
        (ended, _) => Err(format!(
            "{label} did not finish: {}",
            match ended {
                Ended::Finished => "it ended without a result",
                Ended::Crashed => "it ran past its limit",
                Ended::Stuck => "every task waits",
            }
        )),
    }
}

fn simulate_case(
    seed: u64,
    backend: Backend,
    stats: &mut EventCursorStats,
) -> Result<String, String> {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let case = Case::of(seed, backend);
    let gates: SharedGates = if case.sole {
        run(seed, &clock, "event_cursor store", async {
            SqlGates::sole(Lite::open()?)
                .await
                .map(|gates| Arc::new(gates) as SharedGates)
                .map_err(|error| error.to_string())
        })?
    } else {
        Arc::new(MemoryGates::new())
    };
    let world = World {
        case,
        gates,
        wire: Arc::default(),
        host: Arc::default(),
        known: Atom::default(),
        stats: Atom::default(),
    };
    let mut rng = Rng::derive(seed, &format!("event_cursor script {backend:?}"));
    if backend == Backend::Claude {
        let rounds = rng.range(0, 3);
        run(seed, &clock, "event_cursor quiet", quiet(&world, rounds))?;
    }
    let outcome = (0..LIVES).try_fold(true, |reopens, number| {
        if !reopens {
            return Ok(false);
        }
        world.host.life.store(number, Ordering::Release);
        run(
            seed,
            &clock,
            &format!("event_cursor {backend:?} {number}"),
            async {
                let mut process = match open(&world).await {
                    Err(error) if error.contains("does not fold") => {
                        world.stats.update(|stats| stats.unfolded += 1);
                        reread(&world, number).await?;
                        return Ok(false);
                    }
                    opened => opened?,
                };
                let mut pump = std::mem::replace(&mut process.pump, Box::pin(async {}));
                pumped(&mut pump, life(&process, &world, &mut rng, number)).await?;
                Ok(true)
            },
        )
    });
    stats.add(&world.stats.get());
    stats.cases += 1;
    let digest = format!(
        "{case:?} {:?}",
        world.host.published.read(|published| published
            .iter()
            .map(|event| (event.life, event.seq, event.named.kind.clone()))
            .collect::<Vec<_>>())
    );
    outcome
        .map(|_| digest)
        .map_err(|error| format!("{case:?}: {error}"))
}

struct Outcome {
    digest: u64,
    stats: EventCursorStats,
    wrong: Option<String>,
}

fn simulate(seed: u64, mutation: EventCursorMutation) -> Outcome {
    mutation.install();
    let mut stats = EventCursorStats {
        seeds: 1,
        ..EventCursorStats::default()
    };
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    for backend in [Backend::Claude, Backend::Codex] {
        match simulate_case(seed, backend, &mut stats) {
            Ok(seen) => digest = fnv(digest, seen.as_bytes()),
            Err(error) => wrong.push(error),
        }
    }
    EventCursorMutation::None.install();
    Outcome {
        digest,
        stats,
        wrong: (!wrong.is_empty()).then(|| wrong.join(" | ")),
    }
}

pub fn judge(
    seed: u64,
    mutation: EventCursorMutation,
    twice: bool,
    verbose: bool,
    totals: &mut EventCursorStats,
) -> Option<String> {
    let first = simulate(seed, mutation);
    totals.add(&first.stats);
    if verbose {
        println!("seed {seed} digest {:016x} {:?}", first.digest, first.stats);
    }
    if first.wrong.is_some() || !twice {
        return first.wrong;
    }
    let second = simulate(seed, mutation);
    (second.digest != first.digest || second.wrong.is_some()).then(|| {
        format!(
            "nondeterminism: digest {:016x} then {:016x}",
            first.digest, second.digest
        )
    })
}

pub fn replay(seed: u64, mutation: EventCursorMutation) -> String {
    let mut command = format!("nanocode-sim --scenario event_cursor --seed {seed}");
    if mutation != EventCursorMutation::None {
        command.push_str(" --mutation ");
        command.push_str(mutation.name());
    }
    command
}

pub fn report(
    seeds: &Range<u64>,
    passed: u64,
    failed: u64,
    twice: bool,
    mutation: EventCursorMutation,
    totals: &EventCursorStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=event_cursor mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        EventCursorMutation::None if failed == 0 => ExitCode::SUCCESS,
        EventCursorMutation::None => ExitCode::FAILURE,
        _ if failed > 0 => {
            println!("MUTATION {} caught by {failed} seeds", mutation.name());
            ExitCode::SUCCESS
        }
        _ => {
            println!("MUTATION {} NOT caught", mutation.name());
            ExitCode::FAILURE
        }
    }
}
