use std::{
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use nanocode::{
    Agent, Nanocode, PromptRequest, Tools,
    gates::PiFold,
    pi::{AnthropicEndpoint, Pi, PiBuilder, PiExtract, PiHarness},
    tools::ToolOutput,
};
use nanocode_durability::facts::{Fact, FactLog, FoldError, Folded, RewindError, Rewinding};
use nanocode_durability_core::{StoreError, StoreFuture, fold_facts};
use nanocode_gatelog::{
    ChunkKey, ChunkSink, Codec, Encoded, GateError, GateStore, Hash, Head, Key, Kind, LiveSink,
    MemoryGates, Session, ThinkingRetention, Tip,
};
use nanocode_gates::{
    Continuation, GateConfig, GateFacts, Policy, SharedGates, UNKNOWN_OUTCOME, Window,
};
use nanocode_sync::Atom;
use nanocode_tool_host::effects::{EffectClass, Recovered};
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    rng::{FNV_OFFSET, fnv},
    steercarry::{epoch, event_stream},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-00000910b7b2";
const PROBE_TOOL: &str = "mcp__ledger__probe";
const READ_TOOL: &str = "ledger_read";
const PROBE_ID: &str = "toolu_unlisted1";
const READ_ID: &str = "toolu_listed1";
const PI_MODEL: &str = "claude-haiku-5-5";
const ASK: &str = "ASKMARK use the ledger";
const ASK_MARK: &str = "ASKMARK";
const PROBED: &str = "PROBEMARK probed";
const PROBED_MARK: &str = "PROBEMARK";
const READ: &str = "READMARK read";
const NEXT: &str = "NEXTMARK what changed";
const NEXT_MARK: &str = "NEXTMARK";
const DONE: &str = "done";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PiUnlistedToolsMutation {
    #[default]
    None,
    UnlistedDropped,
    UnlistedUnread,
    UnlistedRefused,
    UnlistedUnreconciled,
    OldToolLogAccepted,
    OldToolLogRewound,
}

impl PiUnlistedToolsMutation {
    pub const ALL: &'static [Self] = &[
        Self::UnlistedDropped,
        Self::UnlistedUnread,
        Self::UnlistedRefused,
        Self::UnlistedUnreconciled,
        Self::OldToolLogAccepted,
        Self::OldToolLogRewound,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::UnlistedDropped => "unlisted_dropped",
            Self::UnlistedUnread => "unlisted_unread",
            Self::UnlistedRefused => "unlisted_refused",
            Self::UnlistedUnreconciled => "unlisted_unreconciled",
            Self::OldToolLogAccepted => "old_tool_log_accepted",
            Self::OldToolLogRewound => "old_tool_log_rewound",
        }
    }

    pub fn names() -> String {
        Self::ALL
            .iter()
            .map(|entry| entry.name())
            .collect::<Vec<_>>()
            .join("|")
    }

    pub fn parse(raw: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|entry| entry.name() == raw)
    }

    fn apply(self) {
        nanocode_backend_pi::sim::mutate(match self {
            Self::UnlistedDropped => nanocode_backend_pi::sim::Mutation::UnlistedDropped,
            Self::UnlistedUnread => nanocode_backend_pi::sim::Mutation::UnlistedUnread,
            Self::UnlistedRefused => nanocode_backend_pi::sim::Mutation::UnlistedRefused,
            Self::OldToolLogAccepted => nanocode_backend_pi::sim::Mutation::OldToolLogAccepted,
            Self::OldToolLogRewound => nanocode_backend_pi::sim::Mutation::OldToolLogRewound,
            Self::None | Self::UnlistedUnreconciled => nanocode_backend_pi::sim::Mutation::None,
        });
        nanocode_gates::sim::mutate(match self {
            Self::UnlistedUnreconciled => nanocode_gates::sim::Mutation::NativeUsesUnreconciled,
            Self::None
            | Self::UnlistedDropped
            | Self::UnlistedUnread
            | Self::UnlistedRefused
            | Self::OldToolLogAccepted
            | Self::OldToolLogRewound => nanocode_gates::sim::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PiUnlistedToolsStats {
    pub cases: u64,
    pub unlisted_runs: u64,
    pub listed_runs: u64,
    pub reconciled: u64,
    pub model_calls: u64,
}

impl PiUnlistedToolsStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.unlisted_runs += other.unlisted_runs;
        self.listed_runs += other.listed_runs;
        self.reconciled += other.reconciled;
        self.model_calls += other.model_calls;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Factory,
    Provider,
    Dropped,
    KillMidRun,
}

impl Case {
    const ALL: [Self; 4] = [
        Self::Factory,
        Self::Provider,
        Self::Dropped,
        Self::KillMidRun,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::Factory => "tools_factory",
            Self::Provider => "provider",
            Self::Dropped => "listed_tool_dropped",
            Self::KillMidRun => "kill_mid_run",
        }
    }

    fn calls(self) -> Vec<(&'static str, &'static str, &'static str)> {
        match self {
            Self::Factory => vec![(PROBE_ID, PROBE_TOOL, PROBED)],
            Self::Provider | Self::Dropped | Self::KillMidRun => {
                vec![(PROBE_ID, PROBE_TOOL, PROBED), (READ_ID, READ_TOOL, READ)]
            }
        }
    }

    const fn listed(self, reopened: bool) -> bool {
        match self {
            Self::Factory => false,
            Self::Provider | Self::KillMidRun => true,
            Self::Dropped => !reopened,
        }
    }
}

struct Wire {
    case: Case,
    bodies: Atom<Vec<String>>,
    probes: AtomicU64,
    reads: AtomicU64,
}

impl Wire {
    fn new(case: Case) -> Self {
        Self {
            case,
            bodies: Atom::new(Vec::new()),
            probes: AtomicU64::new(0),
            reads: AtomicU64::new(0),
        }
    }

    fn reply(&self, body: &[u8]) -> String {
        let body = String::from_utf8_lossy(body).into_owned();
        let asks = body.rfind(ASK_MARK) > body.rfind(NEXT_MARK)
            && !body.contains(PROBED_MARK)
            && !body.contains("\"tool_result\"");
        self.bodies.update(|bodies| bodies.push(body.clone()));
        if asks {
            let uses = self
                .case
                .calls()
                .into_iter()
                .map(|(id, name, _)| json!({"type": "tool_use", "id": id, "name": name, "input": {}}))
                .collect::<Vec<_>>();
            stream("unlisted-tools", &uses, "tool_use")
        } else {
            stream(
                "unlisted-text",
                &[json!({"type": "text", "text": DONE})],
                "end_turn",
            )
        }
    }

    fn calls(&self) -> usize {
        self.bodies.read(Vec::len)
    }

    fn since(&self, from: usize) -> Vec<String> {
        self.bodies.read(|bodies| bodies[from..].to_vec())
    }
}

fn stream(id: &str, blocks: &[Value], stop: &str) -> String {
    let mut list = vec![(
        "message_start",
        json!({"type":"message_start","message":{"id":format!("msg_{id}"),"type":"message","role":"assistant","model":PI_MODEL,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}),
    )];
    for (index, block) in blocks.iter().enumerate() {
        let (start, delta) = match block["type"].as_str() {
            Some("tool_use") => (
                block.clone(),
                json!({"type": "input_json_delta", "partial_json": "{}"}),
            ),
            _ => (
                json!({"type": "text", "text": ""}),
                json!({"type": "text_delta", "text": block["text"]}),
            ),
        };
        list.push((
            "content_block_start",
            json!({"type":"content_block_start","index":index,"content_block":start}),
        ));
        list.push((
            "content_block_delta",
            json!({"type":"content_block_delta","index":index,"delta":delta}),
        ));
        list.push((
            "content_block_stop",
            json!({"type":"content_block_stop","index":index}),
        ));
    }
    list.push((
        "message_delta",
        json!({"type":"message_delta","delta":{"stop_reason":stop,"stop_sequence":null},"usage":{"output_tokens":1}}),
    ));
    list.push(("message_stop", json!({"type":"message_stop"})));
    list.into_iter()
        .map(|(name, event)| format!("event: {name}\ndata: {event}\n\n"))
        .collect()
}

fn results(body: &str) -> Vec<Value> {
    let Ok(request) = serde_json::from_str::<Value>(body) else {
        return Vec::new();
    };
    request["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| message["content"].as_array())
        .flatten()
        .filter(|block| block["type"] == "tool_result")
        .map(uncached)
        .collect()
}

fn uncached(block: &Value) -> Value {
    match block {
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .filter(|(key, _)| *key != "cache_control")
                .map(|(key, value)| (key.clone(), uncached(value)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(uncached).collect()),
        other => other.clone(),
    }
}

fn answered(results: &[Value], id: &str, text: &str) -> bool {
    results.iter().any(|result| {
        result["tool_use_id"] == id && crate::server::text_of(&result["content"]).contains(text)
    })
}

fn answered_with_error(results: &[Value], id: &str, text: &str, is_error: bool) -> bool {
    results.iter().any(|result| {
        result["tool_use_id"] == id
            && crate::server::text_of(&result["content"]) == text
            && result
                .get("is_error")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                == is_error
    })
}

struct PiWire(Arc<Wire>);

impl nanocode::http::Sender for PiWire {
    fn send(
        &self,
        request: nanocode::http::Request,
    ) -> nanocode::http::BoxFuture<'_, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let sse = self.0.reply(&body);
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

struct Run {
    wire: Arc<Wire>,
    listed: bool,
}

impl nanocode::FunctionHandler for Run {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            let (count, text) = if self.listed {
                (&self.wire.reads, READ)
            } else {
                (&self.wire.probes, PROBED)
            };
            count.fetch_add(1, Ordering::AcqRel);
            Ok(Value::String(text.to_owned()))
        })
    }
}

fn tool(wire: &Arc<Wire>, listed: bool) -> nanocode::FunctionTool {
    let (name, description) = if listed {
        (READ_TOOL, "Read the ledger")
    } else {
        (PROBE_TOOL, "Probe the ledger server")
    };
    nanocode::FunctionTool::new(
        name,
        description,
        json!({"type": "object", "properties": {}}),
        Arc::new(Run {
            wire: Arc::clone(wire),
            listed,
        }),
    )
}

struct Provider(Arc<nanocode::FunctionTool>);

impl nanocode_tool_host::runtime::DynamicToolProvider for Provider {
    fn direct_tools(&self) -> Vec<Arc<dyn nanocode_tool_host::Tool>> {
        vec![Arc::clone(&self.0) as Arc<dyn nanocode_tool_host::Tool>]
    }
}

struct ExternalEffects {
    recovered: Option<Arc<Atom<Vec<String>>>>,
}

impl ExternalEffects {
    fn plain() -> Arc<dyn nanocode_gates::Tools> {
        Arc::new(Self { recovered: None })
    }

    fn reconciling(recovered: Arc<Atom<Vec<String>>>) -> Arc<dyn nanocode_gates::Tools> {
        Arc::new(Self {
            recovered: Some(recovered),
        })
    }
}

impl nanocode_gates::Tools for ExternalEffects {
    fn effect(&self, _tool: &str) -> EffectClass {
        EffectClass::External
    }

    fn recover<'a>(
        &'a self,
        tool: &'a str,
        _key: &'a Key,
    ) -> nanocode::HostFuture<'a, Result<Recovered, String>> {
        Box::pin(async move {
            let Some(recorded) = &self.recovered else {
                return Ok(Recovered::Unknown);
            };
            recorded.update(|tools| tools.push(tool.to_owned()));
            if tool == PROBE_TOOL {
                Ok(Recovered::Output(ToolOutput::text(PROBED)))
            } else {
                Ok(Recovered::Unknown)
            }
        })
    }
}

struct CrashAfterEffectGates {
    inner: Arc<MemoryGates>,
    crashed: Arc<AtomicBool>,
}

impl CrashAfterEffectGates {
    fn new(inner: Arc<MemoryGates>, crashed: Arc<AtomicBool>) -> Arc<Self> {
        Arc::new(Self { inner, crashed })
    }
}

impl GateStore for CrashAfterEffectGates {
    fn claim<'a>(&'a self, session: &'a Session) -> StoreFuture<'a, Result<Head, StoreError>> {
        self.inner.claim(session)
    }

    fn tip<'a>(&'a self, session: &'a Session) -> StoreFuture<'a, Result<Option<Tip>, StoreError>> {
        self.inner.tip(session)
    }

    fn append<'a>(
        &'a self,
        session: &'a Session,
        head: Head,
        gate: &'a Encoded,
    ) -> StoreFuture<'a, Result<Head, GateError>> {
        Box::pin(async move {
            let crash = gate.header.kind == Kind::Effect && !self.crashed.load(Ordering::Acquire);
            let next = self.inner.append(session, head, gate).await?;
            if crash {
                self.crashed.store(true, Ordering::Release);
                std::future::pending::<()>().await;
            }
            Ok(next)
        })
    }

    fn live<'a>(
        &'a self,
        session: &'a Session,
        sink: &'a mut dyn LiveSink,
    ) -> StoreFuture<'a, Result<Head, StoreError>> {
        self.inner.live(session, sink)
    }

    fn chunks<'a>(
        &'a self,
        session: &'a Session,
        keys: &'a [ChunkKey],
        sink: &'a mut dyn ChunkSink,
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.inner.chunks(session, keys, sink)
    }

    fn template<'a>(
        &'a self,
        digest: &'a Hash,
    ) -> StoreFuture<'a, Result<Option<Vec<u8>>, StoreError>> {
        self.inner.template(digest)
    }

    fn put_template<'a>(
        &'a self,
        digest: &'a Hash,
        body: &'a [u8],
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.inner.put_template(digest, body)
    }
}

struct Opened {
    runtime: Nanocode,
    agent: Agent,
    facts: Arc<GateFacts>,
}

async fn open(
    store: SharedGates,
    effects: Arc<dyn nanocode_gates::Tools>,
    wire: &Arc<Wire>,
    reopened: bool,
) -> Result<Opened, String> {
    let facts = Arc::new(GateFacts::new(GateConfig {
        store,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(PiExtract::new(Vec::new())),
        tools: effects,
        workspace: None,
    }));
    let builder = Nanocode::builder(crate::context())
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .gates(Arc::clone(&facts));
    let builder = match wire.case {
        Case::Factory => {
            let held = Arc::clone(wire);
            builder.tools_factory(move |_| {
                Tools::builder()
                    .without_defaults()
                    .tool(tool(&held, false))
                    .build()
            })
        }
        Case::Provider | Case::Dropped | Case::KillMidRun if wire.case.listed(reopened) => builder
            .tools(
                Tools::builder()
                    .without_defaults()
                    .tool(tool(wire, true))
                    .build()
                    .map_err(|error| format!("tools: {error}"))?,
            )
            .tool_provider(Provider(Arc::new(tool(wire, false)))),
        Case::Provider | Case::Dropped | Case::KillMidRun => builder
            .tools(
                Tools::builder()
                    .without_defaults()
                    .build()
                    .map_err(|error| format!("tools: {error}"))?,
            )
            .tool_provider(Provider(Arc::new(tool(wire, false)))),
    };
    let runtime = builder
        .pi(PiHarness::new()
            .anthropic(AnthropicEndpoint {
                base_url: "https://api.anthropic.com".to_owned(),
                api_key: Some("sim-key".to_owned()),
                subscription: false,
            })
            .anthropic_sender(Arc::new(PiWire(Arc::clone(wire))))
            .workspace(std::env::temp_dir()))
        .for_backend::<Pi>()
        .model(PI_MODEL.to_owned())
        .build()
        .map_err(|error| format!("runtime build: {error}"))?;
    let (agent, events) = runtime
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(|error| format!("open: {error}"))?;
    drop(events);
    Ok(Opened {
        runtime,
        agent,
        facts,
    })
}

async fn close(opened: Opened) -> Result<(), String> {
    opened
        .agent
        .flush()
        .await
        .map_err(|error| format!("flush: {error}"))?;
    opened
        .facts
        .log(SESSION)
        .ack()
        .await
        .map_err(|error| format!("ack: {error}"))?;
    opened
        .agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown agent: {error}"))?;
    opened
        .runtime
        .shutdown()
        .await
        .map_err(|error| format!("shutdown runtime: {error}"))
}

async fn ask(agent: &Agent, prompt: &str, request: &str) -> Result<String, String> {
    Ok(agent
        .prompt(PromptRequest::new(prompt).request_id(request))
        .await
        .map_err(|error| format!("{request}: {error}"))?
        .result()
        .await
        .map_err(|error| format!("{request} result: {error}"))?
        .final_message()
        .to_owned())
}

async fn session(wire: &Arc<Wire>) -> Result<Vec<String>, String> {
    let mut wrong = Vec::new();
    let calls = wire.case.calls();
    let listed = u64::from(wire.case.listed(false));
    let gates = Arc::new(MemoryGates::new());
    let first = open(
        Arc::clone(&gates) as SharedGates,
        ExternalEffects::plain(),
        wire,
        false,
    )
    .await?;
    let answer = ask(&first.agent, ASK, "unlisted-ask").await?;
    let asked = wire.since(0);
    let before = asked.get(1).map(|body| results(body)).unwrap_or_default();
    let probes = wire.probes.load(Ordering::Acquire);
    let reads = wire.reads.load(Ordering::Acquire);
    if answer != DONE || asked.len() != 2 || probes != 1 || reads != listed {
        wrong.push(format!(
            "the tool turn answered {answer:?} after {} model calls, {probes} unlisted and {reads} listed runs, not {DONE:?} after 2 calls, 1 unlisted and {listed} listed runs",
            asked.len()
        ));
    }
    if before.len() != calls.len()
        || calls
            .iter()
            .any(|(id, _, text)| !answered(&before, id, text))
    {
        wrong.push(format!(
            "the request after the tool round carries the results {before:?}, not one per call {:?}",
            calls
                .iter()
                .map(|(id, _, text)| format!("{id}={text}"))
                .collect::<Vec<_>>()
        ));
    }
    close(first).await?;
    let second = open(
        Arc::clone(&gates) as SharedGates,
        ExternalEffects::plain(),
        wire,
        true,
    )
    .await?;
    let from = wire.calls();
    ask(&second.agent, NEXT, "unlisted-next").await?;
    let next = wire.since(from);
    let after = next.first().map(|body| results(body)).unwrap_or_default();
    if next.len() != 1 || !next[0].contains(ASK_MARK) || after != before {
        wrong.push(format!(
            "after reopening, the next turn sent {} requests, the first with the results {after:?} where the tool turn sent {before:?}",
            next.len()
        ));
    }
    if wire.probes.load(Ordering::Acquire) != probes || wire.reads.load(Ordering::Acquire) != reads
    {
        wrong.push("after reopening, a tool ran again".to_owned());
    }
    close(second).await?;
    Ok(wrong)
}

fn refold_pi(replay: nanocode_durability::facts::Replay) -> Result<Folded<PiFold>, FoldError> {
    let (folded, _) = Folded::<PiFold>::open(replay.snapshot, replay.facts, |digest| {
        replay
            .blobs
            .get(digest)
            .map(AsRef::as_ref)
            .ok_or(FoldError::MissingBlob { digest: *digest })
    })?;
    Ok(folded)
}

async fn reject_legacy_bare_result(log: &dyn FactLog) -> Result<(), String> {
    let mut replay = log
        .replay()
        .await
        .map_err(|error| format!("replay old result control: {error}"))?;
    let old = serde_json::value::to_raw_value(UNKNOWN_OUTCOME)
        .map_err(|error| format!("encode old result control: {error}"))?;
    let mut replaced = 0;
    for (_, fact) in &mut replay.facts {
        if let Fact::EffectResult(result) = fact
            && result.call_id == READ_ID
        {
            result.output = nanocode_durability::facts::Value::Inline(old.clone());
            result.tool = None;
            result.status = None;
            replaced += 1;
        }
    }
    if replaced != 1 {
        return Err(format!(
            "old result control found {replaced} {READ_ID} results"
        ));
    }
    match refold_pi(replay) {
        Err(FoldError::Decode { reason, .. })
            if reason == "Pi tool result must hold content and is_error" =>
        {
            Ok(())
        }
        Ok(_) => Err("old bare Unknown result reopened".to_owned()),
        Err(error) => Err(format!(
            "old bare Unknown result rejected for wrong reason: {error}"
        )),
    }
}

fn reject_unmarked_rewind() -> Result<(), String> {
    let unmarked = PiFold::default();
    let rewinding = Rewinding {
        current: &unmarked,
        boundary: &unmarked,
        tail: None,
        refusal: None,
        requested: &unmarked,
        dropped: &[],
        turn: "old",
    };
    match PiFold::rewound(rewinding) {
        Err(RewindError::Refused(reason))
            if reason == "Pi session has no current tool-log format" =>
        {
            Ok(())
        }
        Ok(_) => Err("unmarked Pi rewind accepted a context rewrite".to_owned()),
        Err(error) => Err(format!(
            "unmarked Pi rewind rejected for wrong reason: {error}"
        )),
    }
}

async fn reject_old_tool_log(log: &dyn FactLog) -> Result<(), String> {
    let mut replay = log
        .replay()
        .await
        .map_err(|error| format!("replay old format control: {error}"))?;
    let before = replay.facts.len();
    replay.facts.retain(|(_, fact)| {
        !matches!(fact, Fact::Decision(nanocode_durability::facts::Decision::Id { id })
            if id == "nanocode:pi:tool-log/1")
    });
    if before != replay.facts.len() + 1 {
        return Err(format!(
            "old format control found {} markers",
            before - replay.facts.len()
        ));
    }
    replay.snapshot = None;
    match refold_pi(replay) {
        Err(FoldError::Rejected { reason, .. }) if reason.contains("retired tool-log format") => {
            Ok(())
        }
        Ok(_) => Err("old Pi tool log reopened".to_owned()),
        Err(error) => Err(format!(
            "old Pi tool log rejected for wrong reason: {error}"
        )),
    }
}

fn crash_mid_run(
    seed: u64,
    clock: &Arc<Clock>,
    wire: &Arc<Wire>,
    label: &str,
) -> Result<Arc<MemoryGates>, String> {
    let gates = Arc::new(MemoryGates::new());
    let crashed = Arc::new(AtomicBool::new(false));
    let crash_gates = CrashAfterEffectGates::new(Arc::clone(&gates), Arc::clone(&crashed));
    let (ended, first_out) = epoch(seed, clock, &format!("{label} crash"), async {
        let first = open(
            Arc::clone(&crash_gates) as SharedGates,
            ExternalEffects::plain(),
            wire,
            false,
        )
        .await?;
        ask(&first.agent, ASK, "unlisted-ask").await?;
        close(first).await
    });
    if !crashed.load(Ordering::Acquire) {
        return Err(format!(
            "{label}: no Effect gate before ending ({ended:?}, {first_out:?})"
        ));
    }
    if !matches!(ended, Ended::Stuck | Ended::Crashed) {
        return Err(format!("{label}: expected crash, got {ended:?}"));
    }
    let calls = wire.calls();
    let probes = wire.probes.load(Ordering::Acquire);
    let reads = wire.reads.load(Ordering::Acquire);
    if calls != 1 || probes != 0 || reads != 0 {
        return Err(format!(
            "{label}: before crash {calls} model, {probes} unlisted, {reads} listed; expected 1/0/0"
        ));
    }
    Ok(gates)
}

fn check_recovered(
    wire: &Wire,
    recovered: &Atom<Vec<String>>,
    answer: &str,
    resumed: &[String],
    results: &[Value],
    wrong: &mut Vec<String>,
) {
    if answer != DONE || resumed.len() != 1 {
        wrong.push(format!(
            "resumed answer {answer:?} after {} model calls; expected {DONE:?} after 1",
            resumed.len()
        ));
    }
    let probes = wire.probes.load(Ordering::Acquire);
    let reads = wire.reads.load(Ordering::Acquire);
    if probes != 0 || reads != 0 {
        wrong.push(format!(
            "recovery ran {probes} unlisted and {reads} listed tools"
        ));
    }
    let tools = recovered.read(Clone::clone);
    let probe_count = tools
        .iter()
        .filter(|name| name.as_str() == PROBE_TOOL)
        .count();
    let read_count = tools
        .iter()
        .filter(|name| name.as_str() == READ_TOOL)
        .count();
    if probe_count != 1 || read_count != 1 {
        wrong.push(format!("recovered tools {tools:?}; expected one each"));
    }
    if results.len() != 2
        || !answered_with_error(results, PROBE_ID, PROBED, false)
        || !answered_with_error(results, READ_ID, UNKNOWN_OUTCOME, true)
    {
        wrong.push(format!(
            "reconciled results {results:?}; expected output and Unknown error"
        ));
    }
}

async fn reopen_mid_run(
    gates: &Arc<MemoryGates>,
    wire: &Arc<Wire>,
    recovered: &Arc<Atom<Vec<String>>>,
    wrong: &mut Vec<String>,
) -> Result<Vec<Value>, String> {
    let second = open(
        Arc::clone(gates) as SharedGates,
        ExternalEffects::reconciling(Arc::clone(recovered)),
        wire,
        true,
    )
    .await?;
    let interrupted = second.agent.interrupted_requests();
    if !interrupted.iter().any(|id| id == "unlisted-ask") {
        wrong.push(format!("restart missed unlisted-ask: {interrupted:?}"));
    }
    let from = wire.calls();
    let answer = ask(&second.agent, ASK, "unlisted-ask").await?;
    let resumed = wire.since(from);
    let reconciled = resumed
        .first()
        .map(|body| results(body))
        .unwrap_or_default();
    check_recovered(wire, recovered, &answer, &resumed, &reconciled, wrong);
    let log = second.facts.log(SESSION);
    let folded = fold_facts::<PiFold>(&*log)
        .await
        .map_err(|error| format!("fold after reconcile: {error}"))?;
    if let Err(error) = folded.state().closed_history() {
        wrong.push(format!("reconciled history failed validation: {error}"));
    }
    if let Err(error) = reject_legacy_bare_result(&*log).await {
        wrong.push(error);
    }
    if let Err(error) = reject_old_tool_log(&*log).await {
        wrong.push(error);
    }
    if let Err(error) = reject_unmarked_rewind() {
        wrong.push(error);
    }
    close(second).await?;
    Ok(reconciled)
}

async fn cold_reopen(
    gates: &Arc<MemoryGates>,
    wire: &Arc<Wire>,
    reconciled: &[Value],
    wrong: &mut Vec<String>,
) -> Result<(), String> {
    let third = open(
        Arc::clone(gates) as SharedGates,
        ExternalEffects::plain(),
        wire,
        true,
    )
    .await?;
    let from = wire.calls();
    ask(&third.agent, NEXT, "unlisted-next").await?;
    let next = wire.since(from);
    let after = next.first().map(|body| results(body)).unwrap_or_default();
    if next.len() != 1
        || !next.first().is_some_and(|body| body.contains(ASK_MARK))
        || after != reconciled
    {
        wrong.push(format!(
            "cold reopen sent {} requests with {after:?}",
            next.len()
        ));
    }
    let probes = wire.probes.load(Ordering::Acquire);
    let reads = wire.reads.load(Ordering::Acquire);
    if probes != 0 || reads != 0 {
        wrong.push(format!(
            "cold reopen ran {probes} unlisted and {reads} listed tools"
        ));
    }
    close(third).await
}

fn run_kill_mid_run(
    seed: u64,
    clock: &Arc<Clock>,
    wire: &Arc<Wire>,
    label: &str,
) -> Result<u64, String> {
    let gates = crash_mid_run(seed, clock, wire, label)?;
    let recovered = Arc::new(Atom::new(Vec::new()));
    let outcome = match epoch(seed, clock, &format!("{label} reopen"), async {
        let mut wrong = Vec::new();
        let reconciled = reopen_mid_run(&gates, wire, &recovered, &mut wrong).await?;
        cold_reopen(&gates, wire, &reconciled, &mut wrong).await?;
        Ok(wrong)
    }) {
        (Ended::Finished, Some(Ok(wrong))) if wrong.is_empty() => Ok(()),
        (Ended::Finished, Some(Ok(wrong))) => Err(format!("{label}: {}", wrong.join("; "))),
        (Ended::Finished, Some(Err(error))) => Err(format!("{label}: {error}")),
        (ended, _) => Err(format!(
            "{label}: reopen ended {ended:?} after {} model calls",
            wire.calls()
        )),
    };
    outcome?;
    Ok(recovered.read(Vec::len) as u64)
}

fn run_case(
    seed: u64,
    case: Case,
    mutation: PiUnlistedToolsMutation,
) -> Result<PiUnlistedToolsStats, String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let wire = Arc::new(Wire::new(case));
    let label = format!("pi_unlisted_tools {} Gates", case.name());
    let outcome = match case {
        Case::KillMidRun => run_kill_mid_run(seed, &clock, &wire, &label),
        Case::Factory | Case::Provider | Case::Dropped => {
            match epoch(seed, &clock, &label, session(&wire)) {
                (Ended::Finished, Some(Ok(wrong))) if wrong.is_empty() => Ok(0),
                (Ended::Finished, Some(Ok(wrong))) => Err(format!("{label}: {}", wrong.join("; "))),
                (Ended::Finished, Some(Err(error))) => Err(format!("{label}: {error}")),
                (ended, _) => Err(format!(
                    "{label}: ended {ended:?} without a result after {} model calls",
                    wire.calls()
                )),
            }
        }
    };
    PiUnlistedToolsMutation::None.apply();
    let reconciled = outcome?;
    Ok(PiUnlistedToolsStats {
        cases: 1,
        unlisted_runs: wire.probes.load(Ordering::Acquire),
        listed_runs: wire.reads.load(Ordering::Acquire),
        reconciled,
        model_calls: wire.calls() as u64,
    })
}

fn run_checks(
    seed: u64,
    mutation: PiUnlistedToolsMutation,
) -> Result<(u64, PiUnlistedToolsStats), String> {
    let mut stats = PiUnlistedToolsStats::default();
    let mut failures = Vec::new();
    for case in Case::ALL {
        match run_case(seed, case, mutation) {
            Ok(one) => stats.add(&one),
            Err(error) => failures.push(error),
        }
    }
    if !failures.is_empty() {
        return Err(failures.join("; "));
    }
    let digest = fnv(
        FNV_OFFSET,
        format!(
            "{} {} {} {} {}",
            stats.cases,
            stats.unlisted_runs,
            stats.listed_runs,
            stats.reconciled,
            stats.model_calls
        )
        .as_bytes(),
    );
    Ok((digest, stats))
}

pub fn judge(
    seed: u64,
    mutation: PiUnlistedToolsMutation,
    twice: bool,
    verbose: bool,
    totals: &mut PiUnlistedToolsStats,
) -> Option<String> {
    let (digest, stats) = match run_checks(seed, mutation) {
        Ok(first) => first,
        Err(error) => return Some(format!("pi_unlisted_tools :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} pi_unlisted_tools stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match run_checks(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "pi_unlisted_tools :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("pi_unlisted_tools :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: PiUnlistedToolsMutation) -> String {
    let mut command = format!("nanocode-sim --scenario pi_unlisted_tools --seed {seed}");
    if mutation != PiUnlistedToolsMutation::None {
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
    mutation: PiUnlistedToolsMutation,
    totals: &PiUnlistedToolsStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=pi_unlisted_tools mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        PiUnlistedToolsMutation::None if failed == 0 => ExitCode::SUCCESS,
        PiUnlistedToolsMutation::None => ExitCode::FAILURE,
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
