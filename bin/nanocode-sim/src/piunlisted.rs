use std::{
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use nanocode::{
    Agent, Nanocode, PromptRequest, Tools,
    pi::{AnthropicEndpoint, Pi, PiBuilder, PiExtract, PiHarness},
};
use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_sync::Atom;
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
}

impl PiUnlistedToolsMutation {
    pub const ALL: &'static [Self] = &[
        Self::UnlistedDropped,
        Self::UnlistedUnread,
        Self::UnlistedRefused,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::UnlistedDropped => "unlisted_dropped",
            Self::UnlistedUnread => "unlisted_unread",
            Self::UnlistedRefused => "unlisted_refused",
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
            Self::None => nanocode_backend_pi::sim::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PiUnlistedToolsStats {
    pub cases: u64,
    pub unlisted_runs: u64,
    pub listed_runs: u64,
    pub model_calls: u64,
}

impl PiUnlistedToolsStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.unlisted_runs += other.unlisted_runs;
        self.listed_runs += other.listed_runs;
        self.model_calls += other.model_calls;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Factory,
    Provider,
    Dropped,
}

impl Case {
    const ALL: [Self; 3] = [Self::Factory, Self::Provider, Self::Dropped];

    const fn name(self) -> &'static str {
        match self {
            Self::Factory => "tools_factory",
            Self::Provider => "provider",
            Self::Dropped => "listed_tool_dropped",
        }
    }

    fn calls(self) -> Vec<(&'static str, &'static str, &'static str)> {
        match self {
            Self::Factory => vec![(PROBE_ID, PROBE_TOOL, PROBED)],
            Self::Provider | Self::Dropped => {
                vec![(PROBE_ID, PROBE_TOOL, PROBED), (READ_ID, READ_TOOL, READ)]
            }
        }
    }

    const fn listed(self, reopened: bool) -> bool {
        match self {
            Self::Factory => false,
            Self::Provider => true,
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
        let asks = body.rfind(ASK_MARK) > body.rfind(NEXT_MARK) && !body.contains(PROBED_MARK);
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

struct ExternalEffects;

impl nanocode_gates::Tools for ExternalEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

struct Opened {
    runtime: Nanocode,
    agent: Agent,
    facts: Arc<GateFacts>,
}

async fn open(
    gates: &Arc<MemoryGates>,
    wire: &Arc<Wire>,
    reopened: bool,
) -> Result<Opened, String> {
    let facts = Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(gates) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(PiExtract::new(Vec::new())),
        tools: Arc::new(ExternalEffects),
        workspace: None,
    }));
    let builder = Nanocode::builder()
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
        Case::Provider | Case::Dropped if wire.case.listed(reopened) => builder
            .tools(
                Tools::builder()
                    .without_defaults()
                    .tool(tool(wire, true))
                    .build()
                    .map_err(|error| format!("tools: {error}"))?,
            )
            .tool_provider(Provider(Arc::new(tool(wire, false)))),
        Case::Provider | Case::Dropped => builder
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
    let first = open(&gates, wire, false).await?;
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
    let second = open(&gates, wire, true).await?;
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

struct CaseGuard;

impl Drop for CaseGuard {
    fn drop(&mut self) {
        nanocode_gatelog::sim::release_pi_unlisted(false);
        PiUnlistedToolsMutation::None.apply();
    }
}

fn run_case(
    seed: u64,
    case: Case,
    mutation: PiUnlistedToolsMutation,
) -> Result<PiUnlistedToolsStats, String> {
    let _guard = CaseGuard;
    mutation.apply();
    nanocode_gatelog::sim::release_pi_unlisted(true);
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let wire = Arc::new(Wire::new(case));
    let label = format!("pi_unlisted_tools {} Gates", case.name());
    let outcome = match epoch(seed, &clock, &label, session(&wire)) {
        (Ended::Finished, Some(Ok(wrong))) if wrong.is_empty() => Ok(()),
        (Ended::Finished, Some(Ok(wrong))) => Err(format!("{label}: {}", wrong.join("; "))),
        (Ended::Finished, Some(Err(error))) => Err(format!("{label}: {error}")),
        (ended, _) => Err(format!(
            "{label}: ended {ended:?} without a result after {} model calls",
            wire.calls()
        )),
    };
    drop(_guard);
    outcome?;
    Ok(PiUnlistedToolsStats {
        cases: 1,
        unlisted_runs: wire.probes.load(Ordering::Acquire),
        listed_runs: wire.reads.load(Ordering::Acquire),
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
            "{} {} {} {}",
            stats.cases, stats.unlisted_runs, stats.listed_runs, stats.model_calls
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
