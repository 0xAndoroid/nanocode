use std::{ops::Range, process::ExitCode, sync::Arc};

use nanocode::{
    ForkRequest, HarnessFamily, ModelSelection, Nanocode, NanocodeError, PromptRequest, Tools,
};
use nanocode_gatelog::{GateStore, MemoryGates, Meter};
use nanocode_gates::GateFacts;
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    mocks::{
        Backend, Durability, RuntimeConfig, Unused, WireResponse, build_runtime, codex_sse, differ,
        gate_facts as facts, gemini_sse, scripted_sync, spawn_default,
    },
    rng::{FNV_OFFSET, fnv},
    steercarry::epoch,
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000000f0c01";
const OPENAI_MODEL: &str = "gpt-5.4";
const INSTRUCTIONS: &str = "You keep the ledger.\nAnswer in one word.";
const REPLY: &str = "noted";
const PROBE: &str = "ledger_probe";
const FIRST: &str = "first ledger entry";
const SIDE: &str = "SIDE_QUESTION what does the ledger hold";
const SECOND: &str = "second ledger entry";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ForkTransientMutation {
    #[default]
    None,
    ClaudePersists,
    ClaudeChangesCacheKey,
    CodexPersists,
    CodexChangesCacheKey,
    GeminiPersists,
    GeminiChangesCacheKey,
    GeminiOwnIdentity,
    GeminiWritesLogs,
    PiPersists,
    PiChangesCacheKey,
}

impl ForkTransientMutation {
    pub const ALL: &'static [Self] = &[
        Self::ClaudePersists,
        Self::ClaudeChangesCacheKey,
        Self::CodexPersists,
        Self::CodexChangesCacheKey,
        Self::GeminiPersists,
        Self::GeminiChangesCacheKey,
        Self::GeminiOwnIdentity,
        Self::GeminiWritesLogs,
        Self::PiPersists,
        Self::PiChangesCacheKey,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ClaudePersists => "claude_transient_fork_persists",
            Self::ClaudeChangesCacheKey => "claude_transient_fork_changes_cache_key",
            Self::CodexPersists => "codex_transient_fork_persists",
            Self::CodexChangesCacheKey => "codex_transient_fork_changes_cache_key",
            Self::GeminiPersists => "gemini_transient_fork_persists",
            Self::GeminiChangesCacheKey => "gemini_transient_fork_changes_cache_key",
            Self::GeminiOwnIdentity => "gemini_transient_fork_own_identity",
            Self::GeminiWritesLogs => "gemini_transient_fork_writes_logs",
            Self::PiPersists => "pi_transient_fork_persists",
            Self::PiChangesCacheKey => "pi_transient_fork_changes_cache_key",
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
        nanocode::claude::sim::mutate(match self {
            Self::ClaudePersists => nanocode::claude::sim::Mutation::TransientForkPersists,
            Self::ClaudeChangesCacheKey => {
                nanocode::claude::sim::Mutation::TransientForkChangesCacheKey
            }
            _ => nanocode::claude::sim::Mutation::None,
        });
        nanocode_backend_codex::sim::mutate(match self {
            Self::CodexPersists => nanocode_backend_codex::sim::Mutation::TransientForkPersists,
            Self::CodexChangesCacheKey => {
                nanocode_backend_codex::sim::Mutation::TransientForkChangesCacheKey
            }
            _ => nanocode_backend_codex::sim::Mutation::None,
        });
        nanocode_backend_antigravity::sim::mutate(match self {
            Self::GeminiPersists => {
                nanocode_backend_antigravity::sim::Mutation::TransientForkPersists
            }
            Self::GeminiChangesCacheKey => {
                nanocode_backend_antigravity::sim::Mutation::TransientForkChangesCacheKey
            }
            Self::GeminiOwnIdentity => {
                nanocode_backend_antigravity::sim::Mutation::TransientForkOwnIdentity
            }
            Self::GeminiWritesLogs => {
                nanocode_backend_antigravity::sim::Mutation::TransientForkWritesLogs
            }
            _ => nanocode_backend_antigravity::sim::Mutation::None,
        });
        nanocode_backend_pi::sim::mutate(match self {
            Self::PiPersists => nanocode_backend_pi::sim::Mutation::TransientForkPersists,
            Self::PiChangesCacheKey => {
                nanocode_backend_pi::sim::Mutation::TransientForkChangesCacheKey
            }
            _ => nanocode_backend_pi::sim::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ForkTransientStats {
    pub cases: u64,
    pub forks: u64,
    pub requests: u64,
}

impl ForkTransientStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.forks += other.forks;
        self.requests += other.requests;
    }
}

#[derive(Default)]
struct Wire {
    bodies: Atom<Vec<String>>,
}

impl Wire {
    fn record(&self, body: &[u8]) -> usize {
        let body = String::from_utf8_lossy(body).into_owned();
        let mut calls = 0;
        self.bodies.update(|bodies| {
            bodies.push(body.clone());
            calls = bodies.len();
        });
        calls
    }

    fn calls(&self) -> usize {
        self.bodies.read(Vec::len)
    }

    fn last(&self) -> Option<String> {
        self.bodies.read(|bodies| bodies.last().cloned())
    }
}

fn openai_sse(call: usize) -> String {
    let id = format!("resp_ft{call}");
    let message = |status: &str, content: Value| json!({"type": "message", "id": format!("msg_{id}"), "role": "assistant", "status": status, "content": content});
    codex_sse(&[
        json!({"type": "response.created", "response": {"id": id, "model": OPENAI_MODEL, "status": "in_progress"}}),
        json!({"type": "response.output_item.added", "output_index": 0, "item": message("in_progress", json!([]))}),
        json!({"type": "response.output_text.delta", "item_id": format!("msg_{id}"), "output_index": 0, "content_index": 0, "delta": REPLY}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": message("completed", json!([{"type": "output_text", "text": REPLY}]))}),
        json!({"type": "response.completed", "response": {"id": id, "model": OPENAI_MODEL, "status": "completed", "output": [], "usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 1, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 101}}}),
    ])
}

async fn ack(facts: &GateFacts, session: &str) -> Result<(), String> {
    facts
        .log(session)
        .ack()
        .await
        .map(drop)
        .map_err(|error| format!("ack {session}: {error}"))
}

fn app_data() -> std::path::PathBuf {
    std::env::temp_dir().join(format!(
        "nanocode-sim-fork-transient-{}",
        std::process::id()
    ))
}

fn runtime(backend: Backend, wire: &Arc<Wire>, facts: &Arc<GateFacts>) -> Result<Nanocode, String> {
    let tools = Tools::builder()
        .without_defaults()
        .tool(nanocode::FunctionTool::new(
            PROBE,
            "Probe the ledger",
            json!({"type": "object", "properties": {}}),
            Arc::new(Unused),
        ))
        .build()
        .map_err(|error| format!("tools: {error}"))?;
    let context = Arc::new(nanocode_home::SessionContext::new(
        std::env::temp_dir(),
        nanocode_home::SessionSettings {
            load_project_instructions: Some(false),
            ..nanocode_home::SessionSettings::default()
        },
        Vec::new(),
        nanocode_home::SessionShell::Disabled,
        None,
    ));
    let wire = Arc::clone(wire);
    let mut config = RuntimeConfig::new(Durability::Gates(Arc::clone(facts)), app_data());
    config.context = context;
    config.instructions = Some(INSTRUCTIONS.to_owned());
    config.tools = Some(tools);
    config.direct_tools = Some(true);
    config.pi_openai = true;
    config.pi_model = OPENAI_MODEL.to_owned();
    build_runtime(
        backend,
        scripted_sync(move |_, body| {
            let call = wire.record(&body);
            WireResponse::Sse(match backend {
                Backend::Gemini => gemini_sse(json!({"text": REPLY}), 100, None),
                _ => openai_sse(call),
            })
        }),
        config,
    )
}

async fn spawn(
    runtime: &Nanocode,
    backend: Backend,
) -> Result<(nanocode::Agent, nanocode::AgentEvents), NanocodeError> {
    match backend {
        Backend::Claude => {
            runtime
                .spawn()
                .session_id(SESSION)
                .harness_model(ModelSelection::new(HarnessFamily::Claude, OPENAI_MODEL))
                .build()
                .await
        }
        _ => spawn_default(runtime, backend, SESSION).await,
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Stored {
    meter: Meter,
    records: Vec<(String, Vec<u8>)>,
    tips: Option<Vec<(String, u64)>>,
}

impl Stored {
    async fn take(gates: &MemoryGates) -> Result<Self, String> {
        Ok(Self {
            meter: gates.meter(),
            records: gates
                .records()
                .await
                .map_err(|error| format!("records: {error}"))?,
            tips: gates
                .session_tips()
                .await
                .map_err(|error| format!("session tips: {error}"))?,
        })
    }

    fn changes(&self, after: &Self) -> String {
        let names = |stored: &Self| {
            stored
                .records
                .iter()
                .map(|(key, _)| key.clone())
                .collect::<Vec<_>>()
        };
        format!(
            "meter {:?} -> {:?}, records {:?} -> {:?}, tips {:?} -> {:?}",
            self.meter,
            after.meter,
            names(self),
            names(after),
            self.tips,
            after.tips
        )
    }
}

async fn turn(
    agent: &nanocode::Agent,
    wire: &Wire,
    text: &str,
    id: &str,
) -> Result<String, String> {
    let from = wire.calls();
    agent
        .prompt(PromptRequest::new(text).request_id(id))
        .await
        .map_err(|error| format!("{id}: {error}"))?
        .result()
        .await
        .map_err(|error| format!("{id} result: {error}"))?;
    let calls = wire.calls() - from;
    if calls != 1 {
        return Err(format!("{id} made {calls} model calls, not 1"));
    }
    wire.last().ok_or_else(|| format!("{id} sent nothing"))
}

struct Ran {
    bodies: Vec<String>,
    wrong: Vec<String>,
}

async fn run(backend: Backend, fork: bool) -> Result<Ran, String> {
    let wire = Arc::new(Wire::default());
    let gates = Arc::new(MemoryGates::new());
    let facts = facts(backend, &gates);
    let runtime = runtime(backend, &wire, &facts)?;
    let (agent, events) = spawn(&runtime, backend)
        .await
        .map_err(|error| format!("open: {error}"))?;
    drop(events);
    facts
        .log(SESSION)
        .claim()
        .await
        .map_err(|error| format!("claim {SESSION}: {error}"))?;
    let mut ran = Ran {
        bodies: vec![turn(&agent, &wire, FIRST, "first").await?],
        wrong: Vec::new(),
    };
    agent
        .flush()
        .await
        .map_err(|error| format!("flush: {error}"))?;
    if fork {
        let before = Stored::take(&gates).await?;
        let (child, child_events) = agent
            .fork(ForkRequest::latest().transient())
            .await
            .map_err(|error| format!("transient fork: {error}"))?;
        drop(child_events);
        let child_id = child.session_id().to_owned();
        ran.bodies.push(turn(&child, &wire, SIDE, "side").await?);
        child
            .flush()
            .await
            .map_err(|error| format!("flush transient fork: {error}"))?;
        ack(&facts, &child_id).await?;
        child
            .shutdown()
            .await
            .map_err(|error| format!("shutdown transient fork: {error}"))?;
        let brain = app_data().join("brain").join(&child_id);
        if brain.exists() {
            ran.wrong.push(format!(
                "the transient fork wrote brain logs under {}",
                brain.display()
            ));
            drop(std::fs::remove_dir_all(app_data()));
        }
        let after = Stored::take(&gates).await?;
        if after != before {
            ran.wrong.push(format!(
                "the transient fork wrote to the gate store: {}",
                before.changes(&after)
            ));
        }
    }
    ran.bodies
        .push(turn(&agent, &wire, SECOND, "second").await?);
    agent
        .flush()
        .await
        .map_err(|error| format!("flush: {error}"))?;
    ack(&facts, SESSION).await?;
    agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown agent: {error}"))?;
    runtime
        .shutdown()
        .await
        .map_err(|error| format!("shutdown runtime: {error}"))?;
    Ok(ran)
}

fn cache_key(backend: Backend, body: &str) -> String {
    let body = serde_json::from_str::<Value>(body).unwrap_or(Value::Null);
    let body = body.get("request").unwrap_or(&body);
    let key = match backend {
        Backend::Gemini => &body["labels"]["cascade_id"],
        _ => &body["prompt_cache_key"],
    };
    key.as_str().unwrap_or_default().to_owned()
}

fn prefix(backend: Backend, body: &str) -> String {
    let body = serde_json::from_str::<Value>(body).unwrap_or(Value::Null);
    let body = body.get("request").unwrap_or(&body);
    match backend {
        Backend::Gemini => json!([body["systemInstruction"], body["tools"]]),
        _ => json!([body["instructions"], body["tools"]]),
    }
    .to_string()
}

fn next_uuid(text: &str) -> Option<(usize, &str)> {
    let bytes = text.as_bytes();
    (0..bytes.len().saturating_sub(35)).find_map(|at| {
        let shaped = bytes[at..at + 36]
            .iter()
            .enumerate()
            .all(|(index, byte)| match index {
                8 | 13 | 18 | 23 => *byte == b'-',
                _ => byte.is_ascii_hexdigit(),
            });
        shaped.then(|| (at, &text[at..at + 36]))
    })
}

fn renamed<const N: usize>(bodies: [&str; N]) -> [String; N] {
    let mut names: Vec<String> = Vec::new();
    bodies.map(|body| {
        let mut out = String::with_capacity(body.len());
        let mut rest = body;
        while let Some((at, uuid)) = next_uuid(rest) {
            out.push_str(&rest[..at]);
            let index = match names.iter().position(|name| name == uuid) {
                Some(index) => index,
                None => {
                    names.push(uuid.to_owned());
                    names.len() - 1
                }
            };
            out.push_str(&format!("uuid-{index}"));
            rest = &rest[at + 36..];
        }
        out.push_str(rest);
        out
    })
}

fn without_thread(body: &str) -> Result<String, String> {
    let mut value = serde_json::from_str::<Value>(body)
        .map_err(|error| format!("the request is not JSON: {error}"))?;
    if let Some(metadata) = value
        .get_mut("client_metadata")
        .and_then(Value::as_object_mut)
    {
        metadata.remove("thread_id");
        if let Some(turn) = metadata.get_mut("x-codex-turn-metadata")
            && let Some(raw) = turn.as_str()
        {
            let mut parsed = serde_json::from_str::<Value>(raw)
                .map_err(|error| format!("x-codex-turn-metadata is not JSON: {error}"))?;
            if let Some(fields) = parsed.as_object_mut() {
                fields.remove("thread_id");
                fields.remove("turn_id");
            }
            *turn = Value::String(parsed.to_string());
        }
    }
    Ok(value.to_string())
}

fn next_request(backend: Backend, body: &str) -> Result<String, String> {
    let body = match backend {
        Backend::Codex => without_thread(body)?,
        _ => body.to_owned(),
    };
    let [body] = renamed([body.replace(SESSION, "session").as_str()]);
    Ok(body)
}

async fn compare(backend: Backend) -> Result<(Vec<String>, usize), String> {
    let control = run(backend, false).await?;
    let forked = run(backend, true).await?;
    let mut wrong = forked.wrong;
    let [first, side, second] = forked.bodies.as_slice() else {
        return Err(format!("forked run sent {} requests", forked.bodies.len()));
    };
    let [control_first, control_second] = control.bodies.as_slice() else {
        return Err(format!(
            "control run sent {} requests",
            control.bodies.len()
        ));
    };
    let [control_first, control_second] = renamed([control_first, control_second]);
    let [same_first, same_second] = renamed([first, second]);
    if same_first != control_first {
        wrong.push(format!(
            "the first request differs between two identical runs: {}",
            differ(&control_first, &same_first)
        ));
    }
    let key = cache_key(backend, first);
    if key.is_empty() {
        wrong.push("the session's request carries no cache key".to_owned());
    }
    let side_key = cache_key(backend, side);
    if side_key != key {
        wrong.push(format!(
            "the transient fork's cache key {side_key:?} is not the session's {key:?}"
        ));
    }
    if prefix(backend, side) != prefix(backend, first) {
        wrong.push(format!(
            "the transient fork's prompt prefix differs from the session's: {}",
            differ(&prefix(backend, first), &prefix(backend, side))
        ));
    }
    if !side.contains(SIDE) || !side.contains(FIRST) {
        wrong.push(
            "the transient fork's request lacks the session history or its own question".to_owned(),
        );
    }
    if second.contains(SIDE) {
        wrong.push("the session's next request carries the transient fork's question".to_owned());
    }
    let next = next_request(backend, second)?;
    let side_next = next_request(backend, &side.replace(SIDE, SECOND))?;
    if side_next != next {
        wrong.push(format!(
            "the transient fork's request is not the session's next request with the side question: {}",
            differ(&next, &side_next)
        ));
    }
    if same_second != control_second {
        wrong.push(format!(
            "the session's next request after a transient fork differs from one without it: {}",
            differ(&control_second, &same_second)
        ));
    }
    Ok((wrong, control.bodies.len() + forked.bodies.len()))
}

fn case(seed: u64, clock: &Arc<Clock>, backend: Backend) -> Result<usize, String> {
    let label = format!("fork_transient {backend:?}");
    match epoch(seed, clock, &label, compare(backend)) {
        (Ended::Finished, Some(Ok((wrong, requests)))) if wrong.is_empty() => Ok(requests),
        (Ended::Finished, Some(Ok((wrong, _)))) => Err(format!("{label}: {}", wrong.join("; "))),
        (Ended::Finished, Some(Err(error))) => Err(format!("{label}: {error}")),
        (ended, _) => Err(format!("{label}: ended {ended:?} without a result")),
    }
}

fn run_checks(
    seed: u64,
    mutation: ForkTransientMutation,
) -> Result<(u64, ForkTransientStats), String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut stats = ForkTransientStats::default();
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    for backend in [
        Backend::Claude,
        Backend::Codex,
        Backend::Gemini,
        Backend::Pi,
    ] {
        stats.cases += 1;
        match case(seed, &clock, backend) {
            Ok(requests) => {
                stats.forks += 1;
                stats.requests += requests as u64;
                digest = fnv(digest, format!("{backend:?} {requests}").as_bytes());
            }
            Err(error) => wrong.push(error),
        }
    }
    ForkTransientMutation::None.apply();
    if wrong.is_empty() {
        Ok((digest, stats))
    } else {
        Err(wrong.join(" | "))
    }
}

pub fn judge(
    seed: u64,
    mutation: ForkTransientMutation,
    twice: bool,
    verbose: bool,
    totals: &mut ForkTransientStats,
) -> Option<String> {
    let (digest, stats) = match run_checks(seed, mutation) {
        Ok(first) => first,
        Err(error) => return Some(format!("fork_transient :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} fork_transient stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match run_checks(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "fork_transient :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("fork_transient :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: ForkTransientMutation) -> String {
    let mut command = format!("nanocode-sim --scenario fork_transient --seed {seed}");
    if mutation != ForkTransientMutation::None {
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
    mutation: ForkTransientMutation,
    totals: &ForkTransientStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=fork_transient mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        ForkTransientMutation::None if failed == 0 => ExitCode::SUCCESS,
        ForkTransientMutation::None => ExitCode::FAILURE,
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
