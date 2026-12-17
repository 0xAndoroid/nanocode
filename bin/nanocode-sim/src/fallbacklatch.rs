use std::{
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Agent, ClaudeClient, Nanocode, PromptRequest, Tools,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
};
use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    rng::{FNV_OFFSET, fnv},
    sqlstore::SimSql,
    steercarry::{epoch, event_stream},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000fa11ba7c";
const BASE_URL: &str = "http://model.sim/v1";
const MAIN: nanocode::ClaudeModel = nanocode::ClaudeModel::Sonnet46;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FallbackLatchMutation {
    #[default]
    None,
    ReturnedLatchUnsaved,
}

impl FallbackLatchMutation {
    pub const ALL: &'static [Self] = &[Self::ReturnedLatchUnsaved];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ReturnedLatchUnsaved => "returned_latch_unsaved",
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
            Self::ReturnedLatchUnsaved => nanocode::claude::sim::Mutation::ReturnedLatchUnsaved,
            Self::None => nanocode::claude::sim::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FallbackLatchStats {
    pub cases: u64,
    pub reopens: u64,
    pub model_calls: u64,
}

impl FallbackLatchStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.reopens += other.reopens;
        self.model_calls += other.model_calls;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Store {
    Gates,
    Sql,
}

enum Medium {
    Gates(Arc<MemoryGates>),
    Sql(SimSql),
}

#[derive(Default)]
struct Wire {
    models: Atom<Vec<String>>,
    refusals: AtomicU64,
}

impl Wire {
    fn calls(&self) -> usize {
        self.models.read(Vec::len)
    }

    fn since(&self, from: usize) -> Vec<String> {
        self.models.read(|models| models[from..].to_vec())
    }
}

fn body_model(body: &[u8]) -> String {
    serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|body| body.get("model").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_default()
}

fn anthropic_sse(model: &str, refusal: bool) -> String {
    let start = json!({
        "type": "message_start",
        "message": {
            "id": "msg_latch",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {"input_tokens": 100, "output_tokens": 0},
        },
    });
    let block_start = json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}});
    let delta = json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "done"}});
    let block_stop = json!({"type": "content_block_stop", "index": 0});
    let stop = if refusal {
        json!({"stop_reason": "refusal", "stop_sequence": null, "stop_details": {"type": "refusal", "category": "cyber"}})
    } else {
        json!({"stop_reason": "end_turn", "stop_sequence": null})
    };
    let message_delta =
        json!({"type": "message_delta", "delta": stop, "usage": {"output_tokens": 1}});
    let message_stop = json!({"type": "message_stop"});
    format!(
        "event: message_start\ndata: {start}\n\n\
         event: content_block_start\ndata: {block_start}\n\n\
         event: content_block_delta\ndata: {delta}\n\n\
         event: content_block_stop\ndata: {block_stop}\n\n\
         event: message_delta\ndata: {message_delta}\n\n\
         event: message_stop\ndata: {message_stop}\n\n"
    )
}

struct ClaudeWire(Arc<Wire>);

impl HttpTransport for ClaudeWire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let model = body_model(request.body.as_bytes());
            drop(request);
            self.0.models.update(|models| models.push(model.clone()));
            let refusal =
                model == MAIN.as_str() && self.0.refusals.fetch_add(1, Ordering::AcqRel) == 0;
            let sse = anthropic_sse(&model, refusal);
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

struct ExternalEffects;

impl nanocode_gates::Tools for ExternalEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

struct Opened {
    runtime: Nanocode,
    agent: Agent,
    facts: Option<Arc<GateFacts>>,
}

async fn open(medium: &Medium, wire: &Arc<Wire>, reopen: bool) -> Result<Opened, String> {
    let builder = Nanocode::builder()
        .runner_management(false)
        .tools_factory(|_| Tools::builder().without_defaults().build())
        .workspace(std::env::temp_dir());
    let (builder, facts) = match medium {
        Medium::Gates(gates) => {
            let facts = Arc::new(GateFacts::new(GateConfig {
                store: Arc::clone(gates) as SharedGates,
                policy: Policy {
                    codec: Codec::Plain,
                    at_risk: Default::default(),
                    seen: Window::Turns(16),
                    thinking: ThinkingRetention::Session,
                },
                extract: Arc::new(nanocode::claude::durability::ClaudeExtract::new(Vec::new())),
                tools: Arc::new(ExternalEffects),
                workspace: None,
            }));
            (builder.gates(Arc::clone(&facts)), Some(facts))
        }
        Medium::Sql(kv) => {
            let store = nanocode::session_store(kv.store())
                .map_err(|error| format!("session store: {error}"))?;
            (builder.durability(store), None)
        }
    };
    let client = ClaudeClient::messages_api(
        BASE_URL,
        "sk-sim",
        Duration::from_secs(10),
        Duration::from_secs(600),
    )
    .map_err(|error| format!("claude client: {error}"))?
    .with_transport(ClaudeWire(Arc::clone(wire)));
    let runtime = builder
        .claude(nanocode::ClaudeHarness::new(client))
        .build()
        .map_err(|error| format!("runtime build: {error}"))?;
    let opened = match medium {
        Medium::Sql(_) if reopen => runtime.open_session(SESSION).await,
        _ => {
            runtime
                .spawn()
                .session_id(SESSION)
                .backend::<nanocode::Claude>()
                .model(MAIN)
                .build()
                .await
        }
    };
    let (agent, events) = opened.map_err(|error| format!("open: {error}"))?;
    drop(events);
    if let Some(facts) = &facts {
        facts
            .log(SESSION)
            .claim()
            .await
            .map_err(|error| format!("claim: {error}"))?;
    }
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
    if let Some(facts) = &opened.facts {
        facts
            .log(SESSION)
            .ack()
            .await
            .map_err(|error| format!("ack: {error}"))?;
    }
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

async fn ask(agent: &Agent, prompt: &str, request: &str) -> Result<(), String> {
    agent
        .prompt(PromptRequest::new(prompt).request_id(request))
        .await
        .map_err(|error| format!("{request}: {error}"))?
        .result()
        .await
        .map_err(|error| format!("{request} result: {error}"))?;
    Ok(())
}

async fn session(medium: &Medium, wire: &Arc<Wire>) -> Result<Vec<String>, String> {
    let mut wrong = Vec::new();
    let first = open(medium, wire, false).await?;
    ask(&first.agent, "audit the ledger", "latch-refused").await?;
    let served = wire.since(0);
    if served.len() != 2 || served[0] != MAIN.as_str() || served[1] == MAIN.as_str() {
        wrong.push(format!(
            "the refused turn asked {served:?}, not {} then a fallback model",
            MAIN.as_str()
        ));
    }
    close(first).await?;
    let second = open(medium, wire, true).await?;
    let from = wire.calls();
    ask(&second.agent, "what changed", "latch-reopened").await?;
    let next = wire.since(from);
    if next != [MAIN.as_str()] {
        wrong.push(format!(
            "after the fallback answered and the session reopened, the next turn asked {next:?}, not {} once",
            MAIN.as_str()
        ));
    }
    close(second).await?;
    Ok(wrong)
}

fn case(seed: u64, clock: &Arc<Clock>, store: Store) -> Result<u64, String> {
    let wire = Arc::new(Wire::default());
    let medium = match store {
        Store::Gates => Medium::Gates(Arc::new(MemoryGates::new())),
        Store::Sql => Medium::Sql(SimSql::open(seed, clock)),
    };
    let label = format!("fallback_latch {store:?}");
    match epoch(seed, clock, &label, session(&medium, &wire)) {
        (Ended::Finished, Some(Ok(wrong))) if wrong.is_empty() => Ok(wire.calls() as u64),
        (Ended::Finished, Some(Ok(wrong))) => Err(format!("{label}: {}", wrong.join("; "))),
        (Ended::Finished, Some(Err(error))) => Err(format!("{label}: {error}")),
        (ended, _) => Err(format!("{label}: ended {ended:?} without a result")),
    }
}

fn run_checks(
    seed: u64,
    mutation: FallbackLatchMutation,
) -> Result<(u64, FallbackLatchStats), String> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut stats = FallbackLatchStats::default();
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    for store in [Store::Gates, Store::Sql] {
        stats.cases += 1;
        match case(seed, &clock, store) {
            Ok(calls) => {
                stats.reopens += 1;
                stats.model_calls += calls;
                digest = fnv(digest, format!("{store:?} {calls}").as_bytes());
            }
            Err(error) => wrong.push(error),
        }
    }
    FallbackLatchMutation::None.apply();
    if wrong.is_empty() {
        Ok((digest, stats))
    } else {
        Err(wrong.join(" | "))
    }
}

pub fn judge(
    seed: u64,
    mutation: FallbackLatchMutation,
    twice: bool,
    verbose: bool,
    totals: &mut FallbackLatchStats,
) -> Option<String> {
    let (digest, stats) = match run_checks(seed, mutation) {
        Ok(first) => first,
        Err(error) => return Some(format!("fallback_latch :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} fallback_latch stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match run_checks(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "fallback_latch :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("fallback_latch :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: FallbackLatchMutation) -> String {
    let mut command = format!("nanocode-sim --scenario fallback_latch --seed {seed}");
    if mutation != FallbackLatchMutation::None {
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
    mutation: FallbackLatchMutation,
    totals: &FallbackLatchStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=fallback_latch mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        FallbackLatchMutation::None if failed == 0 => ExitCode::SUCCESS,
        FallbackLatchMutation::None => ExitCode::FAILURE,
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
