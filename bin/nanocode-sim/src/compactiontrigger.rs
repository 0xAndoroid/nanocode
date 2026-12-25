use std::{
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use nanocode::{NanocodeError, PromptRequest, Thinking};
use nanocode_types_core::events::AgentEventKind;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    mocks::{
        Backend, CLAUDE_MODEL, Durability, GEMINI_MODEL, RuntimeConfig, WireResponse,
        anthropic_text_sse, build_runtime, codex_message, codex_output_sse, empty_tools,
        gemini_sse, scripted_sync, spawn_default,
    },
    rng::{FNV_OFFSET, fnv},
    sqlstore::SimSql,
    steercarry::epoch,
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000c0a77e16";
const SUMMARY: &str = "<summary>compacted history</summary>";
const CODEX_COMPACTION: &str = "\"type\":\"compaction_trigger\"";
const BELOW: u64 = 1_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompactionTriggerMutation {
    #[default]
    None,
    ClaudeTriggerIgnored,
    CodexTriggerIgnored,
    PiTriggerAsWindow,
    AntigravityTriggerClamped,
    TriggerOverWindowAccepted,
}

impl CompactionTriggerMutation {
    pub const ALL: &'static [Self] = &[
        Self::ClaudeTriggerIgnored,
        Self::CodexTriggerIgnored,
        Self::PiTriggerAsWindow,
        Self::AntigravityTriggerClamped,
        Self::TriggerOverWindowAccepted,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ClaudeTriggerIgnored => "claude_trigger_ignored",
            Self::CodexTriggerIgnored => "codex_trigger_ignored",
            Self::PiTriggerAsWindow => "pi_trigger_as_window",
            Self::AntigravityTriggerClamped => "antigravity_trigger_clamped",
            Self::TriggerOverWindowAccepted => "trigger_over_window_accepted",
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
            Self::ClaudeTriggerIgnored => nanocode::claude::sim::Mutation::TriggerIgnored,
            _ => nanocode::claude::sim::Mutation::None,
        });
        nanocode_backend_codex::sim::mutate(match self {
            Self::CodexTriggerIgnored => nanocode_backend_codex::sim::Mutation::TriggerIgnored,
            _ => nanocode_backend_codex::sim::Mutation::None,
        });
        nanocode_backend_pi::sim::mutate(match self {
            Self::PiTriggerAsWindow => nanocode_backend_pi::sim::Mutation::TriggerAsWindow,
            _ => nanocode_backend_pi::sim::Mutation::None,
        });
        nanocode_backend_antigravity::sim::mutate(match self {
            Self::AntigravityTriggerClamped => {
                nanocode_backend_antigravity::sim::Mutation::TriggerClamped
            }
            _ => nanocode_backend_antigravity::sim::Mutation::None,
        });
        nanocode_agent::backend::sim::mutate(match self {
            Self::TriggerOverWindowAccepted => {
                nanocode_agent::backend::sim::Mutation::TriggerOverWindowAccepted
            }
            _ => nanocode_agent::backend::sim::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CompactionTriggerStats {
    pub cases: u64,
    pub turns: u64,
    pub model_calls: u64,
    pub compactions: u64,
}

impl CompactionTriggerStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.turns += other.turns;
        self.model_calls += other.model_calls;
        self.compactions += other.compactions;
    }
}

const fn trigger(backend: Backend) -> u64 {
    match backend {
        Backend::Gemini => 600_000,
        Backend::Claude | Backend::Codex | Backend::Pi => 100_000,
    }
}

struct Wire {
    calls: AtomicU64,
    usage: AtomicU64,
}

impl Wire {
    fn reply(&self) -> (u64, u64) {
        let number = self.calls.fetch_add(1, Ordering::AcqRel) + 1;
        (number, self.usage.load(Ordering::Acquire))
    }
}

fn reply(backend: Backend, wire: &Wire, body: &[u8]) -> WireResponse {
    if backend == Backend::Claude
        && serde_json::from_slice::<Value>(body).is_ok_and(|body| body.get("compaction").is_some())
    {
        return WireResponse::Rejected(json!({
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "compaction parameter is not supported"},
        }));
    }
    let (number, usage) = wire.reply();
    let sse = match backend {
        Backend::Claude | Backend::Pi => anthropic_text_sse(
            &format!("msg_trigger{number}"),
            CLAUDE_MODEL,
            SUMMARY,
            usage,
            1,
        ),
        Backend::Gemini => gemini_sse(json!({"text": SUMMARY}), usage, Some(GEMINI_MODEL)),
        Backend::Codex => {
            let id = format!("resp_trigger{number}");
            let item = if String::from_utf8_lossy(body).contains(CODEX_COMPACTION) {
                json!({"type": "compaction", "id": format!("cmp_trigger{number}"), "encrypted_content": format!("COMPACTED{number}")})
            } else {
                codex_message(&format!("msg_trigger{number}"), SUMMARY)
            };
            codex_output_sse(&id, item, usage)
        }
    };
    WireResponse::Sse(sse)
}

async fn open(backend: Backend, wire: &Arc<Wire>, kv: &SimSql) -> Result<nanocode::Agent, String> {
    let store =
        nanocode::session_store(kv.store()).map_err(|error| format!("session store: {error}"))?;
    let wire = Arc::clone(wire);
    let mut config = RuntimeConfig::new(
        Durability::Store(store),
        std::env::temp_dir().join("nanocode-sim-compaction-trigger"),
    );
    config.thinking = Some(Thinking::Low);
    match backend {
        Backend::Pi => config.pi_tools = Some(empty_tools()?),
        _ => config.tools = Some(empty_tools()?),
    }
    let runtime = build_runtime(
        backend,
        scripted_sync(move |_, body| reply(backend, &wire, &body)),
        config,
    )?;
    let (agent, events) = spawn_default(&runtime, backend, SESSION)
        .await
        .map_err(|error| format!("open: {error}"))?;
    drop(events);
    Ok(agent)
}

struct Ran {
    wrong: Vec<String>,
    turns: u64,
    compactions: u64,
    estimates: Vec<u64>,
}

async fn budget(agent: &nanocode::Agent) -> Result<nanocode::backend::ContextBudget, String> {
    agent
        .context_budget()
        .await
        .map_err(|error| format!("context budget: {error}"))
}

async fn run(backend: Backend, wire: &Arc<Wire>, kv: &SimSql) -> Result<Ran, String> {
    let agent = open(backend, wire, kv).await?;
    let trigger = trigger(backend);
    let window = budget(&agent).await?.window;
    if trigger >= window {
        return Err(format!(
            "the {window}-token window leaves no room for a {trigger}-token trigger"
        ));
    }
    let mut ran = Ran {
        wrong: Vec::new(),
        turns: 0,
        compactions: 0,
        estimates: Vec::new(),
    };
    for refused in [0, window + 1] {
        match agent.set_auto_compact_token_limit(Some(refused)).await {
            Err(NanocodeError::InvalidRequest(_)) => {}
            other => ran.wrong.push(format!(
                "a {refused}-token trigger on a {window}-token window was {other:?}, not refused"
            )),
        }
    }
    agent
        .set_auto_compact_token_limit(Some(trigger))
        .await
        .map_err(|error| format!("set trigger: {error}"))?;
    let set = budget(&agent).await?;
    if set.window != window || set.trigger != Some(trigger) {
        ran.wrong.push(format!(
            "the budget after setting a {trigger}-token trigger is {set:?}"
        ));
    }
    let plan = [
        (BELOW, false),
        (trigger - BELOW, false),
        (trigger, false),
        (BELOW, true),
    ];
    for (index, (usage, compacts)) in plan.into_iter().enumerate() {
        wire.usage.store(usage, Ordering::Release);
        let mut session = agent.subscribe();
        let mut turn = agent
            .prompt(
                PromptRequest::new(format!("turn {index}")).request_id(format!("trigger-{index}")),
            )
            .await
            .map_err(|error| format!("turn {index}: {error}"))?;
        let mut started = Vec::new();
        while nanocode_sync::StreamExt::next(&mut turn).await.is_some() {}
        turn.await
            .map_err(|error| format!("turn {index} result: {error}"))?;
        if let Some(ticket) = agent
            .open_compaction()
            .map_err(|error| format!("turn {index} compaction: {error}"))?
        {
            ticket.receipt().await;
        }
        while let Some(event) = session.try_recv() {
            if event.kind == AgentEventKind::CompactionStarted {
                started.push(
                    serde_json::from_str::<Value>(event.payload.get())
                        .map_err(|error| format!("compaction event: {error}"))?,
                );
            }
        }
        ran.turns += 1;
        ran.compactions += started.len() as u64;
        if started.len() != usize::from(compacts) {
            ran.wrong.push(format!(
                "turn {index} after {usage} reported input tokens compacted {} times, not {}",
                started.len(),
                usize::from(compacts)
            ));
        }
        for event in &started {
            let limit = match event.get("compaction_id") {
                Some(_) => Some(trigger),
                None => event
                    .get("auto_compact_token_limit")
                    .and_then(Value::as_u64),
            };
            let active = event.get("active_context_tokens").and_then(Value::as_u64);
            if limit != Some(trigger) || active.is_none_or(|active| active < trigger) {
                ran.wrong.push(format!(
                    "turn {index} compacted at {active:?} tokens against a limit of {limit:?}, not at {trigger}"
                ));
            }
        }
        let after = budget(&agent).await?;
        ran.estimates.push(after.estimated_input);
        let reached = after.estimated_input >= trigger;
        if (index == 1 && reached) || (index == 2 && !reached) {
            ran.wrong.push(format!(
                "after turn {index} reported {usage} input tokens the budget estimates {} against a {trigger}-token trigger",
                after.estimated_input
            ));
        }
    }
    agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown: {error}"))?;
    Ok(ran)
}

fn case(seed: u64, clock: &Arc<Clock>, backend: Backend) -> Result<(Ran, u64), String> {
    let wire = Arc::new(Wire {
        calls: AtomicU64::new(0),
        usage: AtomicU64::new(BELOW),
    });
    let kv = SimSql::open(seed, clock);
    let label = format!("compaction_trigger {backend:?}");
    match epoch(seed, clock, &label, run(backend, &wire, &kv)) {
        (Ended::Finished, Some(Ok(ran))) if ran.wrong.is_empty() => {
            Ok((ran, wire.calls.load(Ordering::Acquire)))
        }
        (Ended::Finished, Some(Ok(ran))) => Err(format!("{label}: {}", ran.wrong.join("; "))),
        (Ended::Finished, Some(Err(error))) => Err(format!("{label}: {error}")),
        (ended, _) => Err(format!("{label}: ended {ended:?} without a result")),
    }
}

fn run_checks(
    seed: u64,
    mutation: CompactionTriggerMutation,
) -> Result<(u64, CompactionTriggerStats), String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut stats = CompactionTriggerStats::default();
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
                stats.turns += ran.turns;
                stats.compactions += ran.compactions;
                stats.model_calls += calls;
                digest = fnv(
                    digest,
                    format!("{backend:?} {calls} {:?}", ran.estimates).as_bytes(),
                );
            }
            Err(error) => wrong.push(error),
        }
    }
    CompactionTriggerMutation::None.apply();
    if wrong.is_empty() {
        Ok((digest, stats))
    } else {
        Err(wrong.join(" | "))
    }
}

pub fn judge(
    seed: u64,
    mutation: CompactionTriggerMutation,
    twice: bool,
    verbose: bool,
    totals: &mut CompactionTriggerStats,
) -> Option<String> {
    let (digest, stats) = match run_checks(seed, mutation) {
        Ok(first) => first,
        Err(error) => return Some(format!("compaction_trigger :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} compaction_trigger stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match run_checks(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "compaction_trigger :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("compaction_trigger :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: CompactionTriggerMutation) -> String {
    let mut command = format!("nanocode-sim --scenario compaction_trigger --seed {seed}");
    if mutation != CompactionTriggerMutation::None {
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
    mutation: CompactionTriggerMutation,
    totals: &CompactionTriggerStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=compaction_trigger mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        CompactionTriggerMutation::None if failed == 0 => ExitCode::SUCCESS,
        CompactionTriggerMutation::None => ExitCode::FAILURE,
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
