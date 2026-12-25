use std::{
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use nanocode::{Agent, AgentEvents, Nanocode, NanocodeError, PromptRequest};
use nanocode_gatelog::MemoryGates;
use nanocode_gates::GateFacts;
use nanocode_sync::Atom;
use serde_json::json;

use crate::{
    executor::{Clock, Ended},
    mocks::{
        Backend, Durability, RuntimeConfig, WireResponse, anthropic_refusal_sse,
        anthropic_text_sse, body_model, build_runtime, codex_message, codex_output_sse,
        empty_tools, gate_facts as facts, gemini_sse, gemini_url_model, scripted_sync,
    },
    rng::{FNV_OFFSET, fnv},
    steercarry::epoch,
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-000000e0de11";
const CLAUDE_FIRST: nanocode::ClaudeModel = nanocode::ClaudeModel::Sonnet46;
const CLAUDE_SECOND: nanocode::ClaudeModel = nanocode::ClaudeModel::Opus55;
const CLAUDE_FALLBACK: &str = "claude-opus-4-8";
const CODEX_FIRST: nanocode::codex::Model = nanocode::codex::Model::Luna;
const CODEX_SECOND: nanocode::codex::Model = nanocode::codex::Model::Terra;
const GEMINI_FIRST: &str = "gemini-4-neon";
const GEMINI_SECOND: &str = "gemini-3-pro-preview";
const PI_FIRST: &str = "claude-haiku-5-5";
const PI_SECOND: &str = "claude-sonnet-4-6";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReopenModelMutation {
    #[default]
    None,
    ClaudeKeepsRecordedModel,
    ClaudeSwitchKeepsLatch,
    CodexKeepsRecordedModel,
    AntigravityKeepsRecordedModel,
    PiKeepsRecordedModel,
}

impl ReopenModelMutation {
    pub const ALL: &'static [Self] = &[
        Self::ClaudeKeepsRecordedModel,
        Self::ClaudeSwitchKeepsLatch,
        Self::CodexKeepsRecordedModel,
        Self::AntigravityKeepsRecordedModel,
        Self::PiKeepsRecordedModel,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ClaudeKeepsRecordedModel => "claude_keeps_recorded_model",
            Self::ClaudeSwitchKeepsLatch => "claude_switch_keeps_latch",
            Self::CodexKeepsRecordedModel => "codex_keeps_recorded_model",
            Self::AntigravityKeepsRecordedModel => "antigravity_keeps_recorded_model",
            Self::PiKeepsRecordedModel => "pi_keeps_recorded_model",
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
            Self::ClaudeKeepsRecordedModel => {
                nanocode::claude::sim::Mutation::ReopenKeepsRecordedModel
            }
            Self::ClaudeSwitchKeepsLatch => nanocode::claude::sim::Mutation::SwitchKeepsLatch,
            _ => nanocode::claude::sim::Mutation::None,
        });
        nanocode_backend_codex::sim::mutate(match self {
            Self::CodexKeepsRecordedModel => {
                nanocode_backend_codex::sim::Mutation::ReopenKeepsRecordedModel
            }
            _ => nanocode_backend_codex::sim::Mutation::None,
        });
        nanocode_backend_antigravity::sim::mutate(match self {
            Self::AntigravityKeepsRecordedModel => {
                nanocode_backend_antigravity::sim::Mutation::ReopenKeepsRecordedModel
            }
            _ => nanocode_backend_antigravity::sim::Mutation::None,
        });
        nanocode_backend_pi::sim::mutate(match self {
            Self::PiKeepsRecordedModel => {
                nanocode_backend_pi::sim::Mutation::ReopenKeepsRecordedModel
            }
            _ => nanocode_backend_pi::sim::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ReopenModelStats {
    pub cases: u64,
    pub opens: u64,
    pub refused: u64,
    pub model_calls: u64,
}

impl ReopenModelStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.opens += other.opens;
        self.refused += other.refused;
        self.model_calls += other.model_calls;
    }
}

fn models(backend: Backend) -> (String, String) {
    match backend {
        Backend::Claude => (
            CLAUDE_FIRST.as_str().to_owned(),
            CLAUDE_SECOND.as_str().to_owned(),
        ),
        Backend::Codex => (
            CODEX_FIRST.as_str().to_owned(),
            CODEX_SECOND.as_str().to_owned(),
        ),
        Backend::Gemini => (GEMINI_FIRST.to_owned(), GEMINI_SECOND.to_owned()),
        Backend::Pi => (PI_FIRST.to_owned(), PI_SECOND.to_owned()),
    }
}

const fn switches(backend: Backend) -> bool {
    matches!(backend, Backend::Claude | Backend::Pi)
}

#[derive(Default)]
struct Wire {
    models: Atom<Vec<String>>,
    refusals: AtomicU64,
}

impl Wire {
    fn record(&self, model: String) {
        self.models.update(|models| models.push(model.clone()));
    }

    fn calls(&self) -> usize {
        self.models.read(Vec::len)
    }

    fn since(&self, from: usize) -> Vec<String> {
        self.models.read(|models| models[from..].to_vec())
    }
}

fn reply(backend: Backend, wire: &Wire, url: &str, body: &[u8]) -> WireResponse {
    let model = match backend {
        Backend::Gemini => gemini_url_model(url),
        _ => body_model(body),
    };
    wire.record(model.clone());
    let sse = match backend {
        Backend::Claude => {
            let refusal =
                model == CLAUDE_FIRST.as_str() && wire.refusals.fetch_add(1, Ordering::AcqRel) == 0;
            match refusal {
                true => anthropic_refusal_sse("msg_reopen", &model, Some("done"), 100, 1),
                false => anthropic_text_sse("msg_reopen", &model, "done", 100, 1),
            }
        }
        Backend::Pi => anthropic_text_sse("msg_reopen", &model, "done", 100, 1),
        Backend::Gemini => gemini_sse(json!({"text": "done"}), 100, None),
        Backend::Codex => codex_output_sse("resp_reopen", codex_message("msg_reopen", "done"), 100),
    };
    WireResponse::Sse(sse)
}

fn runtime(backend: Backend, wire: &Arc<Wire>, facts: Arc<GateFacts>) -> Result<Nanocode, String> {
    let wire = Arc::clone(wire);
    let mut config = RuntimeConfig::new(
        Durability::Gates(facts),
        std::env::temp_dir().join("nanocode-sim-reopen-model"),
    );
    config.tools_factory = true;
    config.pi_tools = Some(empty_tools()?);
    config.codex_model = CODEX_FIRST;
    config.pi_model = PI_FIRST.to_owned();
    config.claude = Some(Box::new(|harness| {
        harness.configure(|claude| {
            Ok(claude.refusal_fallback_scope(nanocode::claude::RefusalFallbackScope::Session))
        })
    }));
    build_runtime(
        backend,
        scripted_sync(move |url, body| reply(backend, &wire, &url, &body)),
        config,
    )
}

async fn spawn(
    runtime: &Nanocode,
    backend: Backend,
    second: bool,
) -> Result<(Agent, AgentEvents), NanocodeError> {
    let spawn = runtime.spawn().session_id(SESSION);
    match (backend, second) {
        (Backend::Claude, false) => {
            spawn
                .backend::<nanocode::Claude>()
                .model(CLAUDE_FIRST)
                .build()
                .await
        }
        (Backend::Claude, true) => {
            spawn
                .backend::<nanocode::Claude>()
                .model(CLAUDE_SECOND)
                .build()
                .await
        }
        (Backend::Codex, false) => {
            spawn
                .backend::<nanocode::Codex>()
                .model(CODEX_FIRST)
                .build()
                .await
        }
        (Backend::Codex, true) => {
            spawn
                .backend::<nanocode::Codex>()
                .model(CODEX_SECOND)
                .build()
                .await
        }
        (Backend::Gemini, second) => {
            spawn
                .backend::<crate::antigravitydurable::Gemini>()
                .model(if second { GEMINI_SECOND } else { GEMINI_FIRST })
                .build()
                .await
        }
        (Backend::Pi, second) => {
            spawn
                .backend::<nanocode::pi::Pi>()
                .model(if second { PI_SECOND } else { PI_FIRST }.to_owned())
                .build()
                .await
        }
    }
}

struct Ran {
    wrong: Vec<String>,
    opens: u64,
    refused: u64,
}

async fn session(
    backend: Backend,
    wire: &Arc<Wire>,
    gates: &Arc<MemoryGates>,
    second: bool,
    turn: usize,
    ran: &mut Ran,
) -> Result<(), String> {
    let (first_model, second_model) = models(backend);
    let requested = if second { &second_model } else { &first_model };
    let facts = facts(backend, gates);
    let runtime = runtime(backend, wire, Arc::clone(&facts))?;
    let opened = spawn(&runtime, backend, second).await;
    let refusing = second && !switches(backend);
    let agent = match opened {
        Ok((agent, events)) => {
            drop(events);
            agent
        }
        Err(error) if refusing => {
            let detail = error.to_string();
            if !detail.contains(first_model.as_str()) || !detail.contains(second_model.as_str()) {
                ran.wrong.push(format!(
                    "reopen {turn} on {requested} was refused with {detail:?}, which does not name both {first_model} and {second_model}"
                ));
            }
            ran.refused += 1;
            runtime
                .shutdown()
                .await
                .map_err(|error| format!("shutdown runtime: {error}"))?;
            return Ok(());
        }
        Err(error) => return Err(format!("open {turn} on {requested}: {error}")),
    };
    ran.opens += 1;
    if turn == 0 {
        facts
            .log(SESSION)
            .claim()
            .await
            .map_err(|error| format!("claim: {error}"))?;
    }
    let from = wire.calls();
    let result = agent
        .prompt(PromptRequest::new(format!("turn {turn}")).request_id(format!("reopen-{turn}")))
        .await
        .map_err(|error| format!("turn {turn}: {error}"))?
        .result()
        .await
        .map_err(|error| format!("turn {turn} result: {error}"));
    let sent = wire.since(from);
    let expected = match (backend, turn) {
        (Backend::Claude, 0) => vec![requested.clone(), CLAUDE_FALLBACK.to_owned()],
        (Backend::Claude, 1) => vec![CLAUDE_FALLBACK.to_owned()],
        _ => vec![requested.clone()],
    };
    if refusing {
        ran.wrong.push(format!(
            "reopen {turn} on {requested} opened a thread recorded on {first_model} and sent {sent:?}"
        ));
    } else if sent != expected {
        ran.wrong.push(format!(
            "reopen {turn} requested {requested} and the wire carried {sent:?}, not {expected:?}"
        ));
    }
    result?;
    agent
        .flush()
        .await
        .map_err(|error| format!("flush: {error}"))?;
    facts
        .log(SESSION)
        .ack()
        .await
        .map_err(|error| format!("ack: {error}"))?;
    agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown agent: {error}"))?;
    runtime
        .shutdown()
        .await
        .map_err(|error| format!("shutdown runtime: {error}"))
}

async fn run(backend: Backend, wire: &Arc<Wire>) -> Result<Ran, String> {
    let gates = Arc::new(MemoryGates::new());
    let mut ran = Ran {
        wrong: Vec::new(),
        opens: 0,
        refused: 0,
    };
    for (turn, second) in [false, false, true, true, false].into_iter().enumerate() {
        session(backend, wire, &gates, second, turn, &mut ran).await?;
    }
    Ok(ran)
}

fn case(seed: u64, clock: &Arc<Clock>, backend: Backend) -> Result<(Ran, usize), String> {
    let wire = Arc::new(Wire::default());
    let label = format!("reopen_model {backend:?}");
    match epoch(seed, clock, &label, run(backend, &wire)) {
        (Ended::Finished, Some(Ok(ran))) if ran.wrong.is_empty() => Ok((ran, wire.calls())),
        (Ended::Finished, Some(Ok(ran))) => Err(format!("{label}: {}", ran.wrong.join("; "))),
        (Ended::Finished, Some(Err(error))) => Err(format!("{label}: {error}")),
        (ended, _) => Err(format!("{label}: ended {ended:?} without a result")),
    }
}

fn run_checks(seed: u64, mutation: ReopenModelMutation) -> Result<(u64, ReopenModelStats), String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut stats = ReopenModelStats::default();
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
            Ok((ran, calls)) => {
                stats.opens += ran.opens;
                stats.refused += ran.refused;
                stats.model_calls += calls as u64;
                digest = fnv(
                    digest,
                    format!("{backend:?} {calls} {} {}", ran.opens, ran.refused).as_bytes(),
                );
            }
            Err(error) => wrong.push(error),
        }
    }
    ReopenModelMutation::None.apply();
    if wrong.is_empty() {
        Ok((digest, stats))
    } else {
        Err(wrong.join(" | "))
    }
}

pub fn judge(
    seed: u64,
    mutation: ReopenModelMutation,
    twice: bool,
    verbose: bool,
    totals: &mut ReopenModelStats,
) -> Option<String> {
    let (digest, stats) = match run_checks(seed, mutation) {
        Ok(first) => first,
        Err(error) => return Some(format!("reopen_model :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} reopen_model stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match run_checks(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "reopen_model :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("reopen_model :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: ReopenModelMutation) -> String {
    let mut command = format!("nanocode-sim --scenario reopen_model --seed {seed}");
    if mutation != ReopenModelMutation::None {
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
    mutation: ReopenModelMutation,
    totals: &ReopenModelStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=reopen_model mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        ReopenModelMutation::None if failed == 0 => ExitCode::SUCCESS,
        ReopenModelMutation::None => ExitCode::FAILURE,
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
