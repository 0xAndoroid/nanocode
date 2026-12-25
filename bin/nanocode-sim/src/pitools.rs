use std::{
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use nanocode::{
    Nanocode, Tools,
    pi::{Pi, PiBuilder},
};
use nanocode_gatelog::MemoryGates;
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    mocks::{
        Backend, CLAUDE_MODEL as PI_MODEL, Opened, WireResponse, ask, gate_facts,
        pi_anthropic_harness, scripted_sync,
    },
    rng::{FNV_OFFSET, fnv},
    steercarry::epoch,
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-00000910b7a1";
const TOOL: &str = "ledger_probe";
const PROBE: &str = "PROBEMARK probe the ledger";
const PROBE_MARK: &str = "PROBEMARK";
const RESULT: &str = "TOOLMARK probed";
const RESULT_MARK: &str = "TOOLMARK";
const NEXT: &str = "NEXTMARK what changed";
const NEXT_MARK: &str = "NEXTMARK";
const DONE: &str = "done";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PiHarnessToolsMutation {
    #[default]
    None,
    HarnessToolsUnlisted,
}

impl PiHarnessToolsMutation {
    pub const ALL: &'static [Self] = &[Self::HarnessToolsUnlisted];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::HarnessToolsUnlisted => "harness_tools_unlisted",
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
            Self::HarnessToolsUnlisted => nanocode_backend_pi::sim::Mutation::HarnessToolsUnlisted,
            Self::None => nanocode_backend_pi::sim::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PiHarnessToolsStats {
    pub cases: u64,
    pub tool_calls: u64,
    pub model_calls: u64,
}

impl PiHarnessToolsStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.tool_calls += other.tool_calls;
        self.model_calls += other.model_calls;
    }
}

#[derive(Default)]
struct Wire {
    bodies: Atom<Vec<String>>,
    probes: AtomicU64,
}

impl Wire {
    fn reply(&self, body: &[u8]) -> String {
        let body = String::from_utf8_lossy(body).into_owned();
        let asks_probe =
            body.rfind(PROBE_MARK) > body.rfind(NEXT_MARK) && !body.contains(RESULT_MARK);
        self.bodies.update(|bodies| bodies.push(body.clone()));
        if asks_probe {
            crate::server::events(
                PI_MODEL,
                "harness-tool",
                &json!({"type": "tool_use", "id": "toolu_harness1", "name": TOOL, "input": {}}),
                Some(json!({"type": "input_json_delta", "partial_json": "{}"})),
                "tool_use",
            )
        } else {
            crate::server::events(
                PI_MODEL,
                "harness-text",
                &json!({"type": "text", "text": ""}),
                Some(json!({"type": "text_delta", "text": DONE})),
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

struct Probe(Arc<Wire>);

impl nanocode::FunctionHandler for Probe {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            self.0.probes.fetch_add(1, Ordering::AcqRel);
            Ok(Value::String(RESULT.to_owned()))
        })
    }
}

async fn open(gates: &Arc<MemoryGates>, wire: &Arc<Wire>) -> Result<Opened, String> {
    let facts = gate_facts(Backend::Pi, gates);
    let tools = Tools::builder()
        .without_defaults()
        .tool(nanocode::FunctionTool::new(
            TOOL,
            "Probe the ledger",
            json!({"type": "object", "properties": {}}),
            Arc::new(Probe(Arc::clone(wire))),
        ))
        .build()
        .map_err(|error| format!("tools: {error}"))?;
    let sender_wire = Arc::clone(wire);
    let runtime = Nanocode::builder(crate::context())
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .gates(Arc::clone(&facts))
        .pi(pi_anthropic_harness(
            Arc::new(scripted_sync(move |_, body| {
                WireResponse::Sse(sender_wire.reply(&body))
            })),
            std::env::temp_dir(),
        )
        .tools(tools))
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

async fn session(wire: &Arc<Wire>) -> Result<Vec<String>, String> {
    let mut wrong = Vec::new();
    let gates = Arc::new(MemoryGates::new());
    let first = open(&gates, wire).await?;
    let answer = ask(&first.agent, PROBE, "harness-probe").await?;
    let probed = wire.since(0);
    if answer != DONE
        || probed.len() != 2
        || !probed[1].contains(RESULT_MARK)
        || wire.probes.load(Ordering::Acquire) != 1
    {
        wrong.push(format!(
            "the harness tool turn answered {answer:?} after {} model calls and {} tool runs, not {DONE:?} after 2 calls and 1 run with the result in the second",
            probed.len(),
            wire.probes.load(Ordering::Acquire)
        ));
    }
    first.close().await?;
    let second = open(&gates, wire).await?;
    let from = wire.calls();
    ask(&second.agent, NEXT, "harness-next").await?;
    let next = wire.since(from);
    if next.len() != 1 || !next[0].contains(PROBE_MARK) || !next[0].contains(RESULT_MARK) {
        wrong.push(format!(
            "after reopening, the next turn sent {} requests, the first without the harness tool turn's prompt and result",
            next.len()
        ));
    }
    second.close().await?;
    Ok(wrong)
}

fn run_checks(
    seed: u64,
    mutation: PiHarnessToolsMutation,
) -> Result<(u64, PiHarnessToolsStats), String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let wire = Arc::new(Wire::default());
    let label = "pi_harness_tools Gates";
    let outcome = match epoch(seed, &clock, label, session(&wire)) {
        (Ended::Finished, Some(Ok(wrong))) if wrong.is_empty() => Ok(()),
        (Ended::Finished, Some(Ok(wrong))) => Err(format!("{label}: {}", wrong.join("; "))),
        (Ended::Finished, Some(Err(error))) => Err(format!("{label}: {error}")),
        (ended, _) => Err(format!(
            "{label}: ended {ended:?} without a result after {} model calls",
            wire.calls()
        )),
    };
    PiHarnessToolsMutation::None.apply();
    outcome?;
    let stats = PiHarnessToolsStats {
        cases: 1,
        tool_calls: wire.probes.load(Ordering::Acquire),
        model_calls: wire.calls() as u64,
    };
    let digest = fnv(
        FNV_OFFSET,
        format!("{} {}", stats.tool_calls, stats.model_calls).as_bytes(),
    );
    Ok((digest, stats))
}

pub fn judge(
    seed: u64,
    mutation: PiHarnessToolsMutation,
    twice: bool,
    verbose: bool,
    totals: &mut PiHarnessToolsStats,
) -> Option<String> {
    let (digest, stats) = match run_checks(seed, mutation) {
        Ok(first) => first,
        Err(error) => return Some(format!("pi_harness_tools :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} pi_harness_tools stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match run_checks(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "pi_harness_tools :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("pi_harness_tools :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: PiHarnessToolsMutation) -> String {
    let mut command = format!("nanocode-sim --scenario pi_harness_tools --seed {seed}");
    if mutation != PiHarnessToolsMutation::None {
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
    mutation: PiHarnessToolsMutation,
    totals: &PiHarnessToolsStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=pi_harness_tools mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        PiHarnessToolsMutation::None if failed == 0 => ExitCode::SUCCESS,
        PiHarnessToolsMutation::None => ExitCode::FAILURE,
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
