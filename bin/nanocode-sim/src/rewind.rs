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
    Agent, ClaudeClient, PromptRequest, Tools,
    claude::{
        durability::{ClaudeDecision, ClaudeExtract, ClaudeFold, Trigger, refusal},
        transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    },
};
use nanocode_durability_core::{
    Decision, Fact, FactLog, Folded, ModelOut, RewindError, StoreError, fold_facts,
};
use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_http::types::{HeaderMap, HeaderValue, StatusCode, header};
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    claudefacts,
    executor::{Clock, Executor, Task},
    host,
    rng::{FNV_OFFSET, Rng, fnv},
};

const BASE_URL: &str = "http://model.sim/v1";
const MAIN_MODEL: &str = "claude-sonnet-4-6";
const FALLBACK_MODEL: &str = "claude-opus-4-8";
const LONG_TURNS: usize = 40;
const FILLER: &str = "The ledger lists every entry in order. ";
const COMPACTION_CUE: &str = "Your task is to create a detailed summary of the conversation so far";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RewindMutation {
    None,
    RewindSkipsSplice,
    RewindKeepsFallbackCourse,
    RewindAllowsCompaction,
    RewindLiveKeepsDead,
    RewindKeepsAnswered,
    StoredBodyOutlivesCut,
}

impl RewindMutation {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "none" => Some(Self::None),
            "rewind_skips_splice" => Some(Self::RewindSkipsSplice),
            "rewind_keeps_fallback_course" => Some(Self::RewindKeepsFallbackCourse),
            "rewind_allows_compaction" => Some(Self::RewindAllowsCompaction),
            "rewind_live_keeps_dead" => Some(Self::RewindLiveKeepsDead),
            "rewind_keeps_answered" => Some(Self::RewindKeepsAnswered),
            "stored_body_outlives_cut" => Some(Self::StoredBodyOutlivesCut),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::RewindSkipsSplice => "rewind_skips_splice",
            Self::RewindKeepsFallbackCourse => "rewind_keeps_fallback_course",
            Self::RewindAllowsCompaction => "rewind_allows_compaction",
            Self::RewindLiveKeepsDead => "rewind_live_keeps_dead",
            Self::RewindKeepsAnswered => "rewind_keeps_answered",
            Self::StoredBodyOutlivesCut => "stored_body_outlives_cut",
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RewindStats {
    pub cut_reopen: u64,
    pub stored_body_cuts: u64,
    pub refusal_restores: u64,
    pub plain_latch_cuts: u64,
    pub compaction_refusals: u64,
    pub nested_cuts: u64,
    pub context_restores: u64,
}

impl RewindStats {
    pub const fn add(&mut self, other: &Self) {
        self.cut_reopen += other.cut_reopen;
        self.stored_body_cuts += other.stored_body_cuts;
        self.refusal_restores += other.refusal_restores;
        self.plain_latch_cuts += other.plain_latch_cuts;
        self.compaction_refusals += other.compaction_refusals;
        self.nested_cuts += other.nested_cuts;
        self.context_restores += other.context_restores;
    }
}

fn apply_mutation(mutation: RewindMutation) {
    nanocode::claude::sim::mutate(match mutation {
        RewindMutation::RewindSkipsSplice => nanocode::claude::sim::Mutation::RewindSkipsSplice,
        RewindMutation::RewindKeepsFallbackCourse => {
            nanocode::claude::sim::Mutation::RewindKeepsFallbackCourse
        }
        RewindMutation::RewindAllowsCompaction => {
            nanocode::claude::sim::Mutation::RewindAllowsCompaction
        }
        RewindMutation::RewindKeepsAnswered => nanocode::claude::sim::Mutation::RewindKeepsAnswered,
        RewindMutation::StoredBodyOutlivesCut => {
            nanocode::claude::sim::Mutation::StoredBodyOutlivesCut
        }
        _ => nanocode::claude::sim::Mutation::None,
    });
    nanocode_durability_core::sim::mutate(match mutation {
        RewindMutation::RewindLiveKeepsDead => {
            nanocode_durability_core::sim::Mutation::RewindLiveKeepsDead
        }
        _ => nanocode_durability_core::sim::Mutation::None,
    });
}

fn clear_mutations() {
    apply_mutation(RewindMutation::None);
}

struct ExternalEffects;

impl nanocode_gates::Tools for ExternalEffects {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

fn open_facts(gates: &Arc<MemoryGates>) -> Arc<GateFacts> {
    Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(gates) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(ClaudeExtract::new(Vec::new())),
        tools: Arc::new(ExternalEffects),
        workspace: None,
    }))
}

fn event_stream_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    headers.insert("request-id", HeaderValue::from_static("req_rewind"));
    headers
}

struct MockClaude {
    calls: AtomicU64,
    requests: Atom<Vec<Value>>,
    summary: String,
}

impl MockClaude {
    fn new(summary: String) -> Arc<Self> {
        Arc::new(Self {
            calls: AtomicU64::new(0),
            requests: Atom::new(Vec::new()),
            summary,
        })
    }

    fn asking(&self, needle: &str) -> Vec<Value> {
        self.requests
            .get()
            .iter()
            .filter(|body| current_turn_contains(body, needle))
            .cloned()
            .collect()
    }
}

fn current_turn_contains(body: &Value, needle: &str) -> bool {
    body.get("messages")
        .and_then(Value::as_array)
        .is_some_and(|messages| {
            messages
                .iter()
                .rev()
                .take_while(|message| {
                    message.get("role").and_then(Value::as_str) != Some("assistant")
                })
                .any(|message| message.to_string().contains(needle))
        })
}

struct Transport(Arc<MockClaude>);

impl HttpTransport for Transport {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let parsed: Value = serde_json::from_str(&request.body).unwrap_or(Value::Null);
            let normalized = claudefacts::normalized(parsed.clone());
            self.0.requests.update(|seen| seen.push(normalized.clone()));
            let call = self.0.calls.fetch_add(1, Ordering::AcqRel) + 1;
            let model = parsed
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(MAIN_MODEL);
            let text = &request.body;
            let sse = if text.contains(COMPACTION_CUE) {
                answer_sse(
                    model,
                    call,
                    &format!("<summary>{}</summary>", self.0.summary),
                    16,
                )
            } else if current_turn_contains(&parsed, "REFUSE") && model != FALLBACK_MODEL {
                refusal_sse(model, call)
            } else if current_turn_contains(&parsed, "HUGE") {
                answer_sse(model, call, &format!("reply-{call}"), 5_000_000)
            } else {
                answer_sse(model, call, &format!("reply-{call}"), 16)
            };
            Ok(HttpResponse::new(
                StatusCode::OK,
                event_stream_headers(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

fn answer_sse(model: &str, call: u64, text: &str, input_tokens: u64) -> String {
    let start = json!({"type":"message_start","message":{"id":format!("msg_rw_{call}"),"type":"message","role":"assistant","model":model,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":input_tokens,"output_tokens":0}}});
    let block =
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}});
    let delta =
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":text}});
    let stop = json!({"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":4}});
    format!(
        "event: message_start\ndata: {start}\n\nevent: content_block_start\ndata: {block}\n\nevent: content_block_delta\ndata: {delta}\n\nevent: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\nevent: message_delta\ndata: {stop}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
    )
}

fn refusal_sse(model: &str, call: u64) -> String {
    let start = json!({"type":"message_start","message":{"id":format!("msg_rw_{call}"),"type":"message","role":"assistant","model":model,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":16,"output_tokens":0}}});
    let stop = json!({"type":"message_delta","delta":{"stop_reason":"refusal","stop_sequence":null,"stop_details":{"type":"refusal","category":"cyber"}},"usage":{"output_tokens":1}});
    format!(
        "event: message_start\ndata: {start}\n\nevent: message_delta\ndata: {stop}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
    )
}

struct Opened {
    runtime: nanocode::Nanocode,
    agent: Agent,
    facts: Arc<GateFacts>,
}

impl Opened {
    async fn open(
        session_id: &str,
        fresh: bool,
        gates: &Arc<MemoryGates>,
        mock: &Arc<MockClaude>,
    ) -> Result<Self, String> {
        let facts = open_facts(gates);
        let client = ClaudeClient::messages_api(
            BASE_URL,
            "sk-sim",
            Duration::from_secs(10),
            Duration::from_secs(600),
        )
        .map_err(|e| format!("claude client: {e}"))?
        .with_transport(Transport(Arc::clone(mock)));
        let tools = Tools::builder()
            .without_defaults()
            .build()
            .map_err(|e| format!("tools: {e}"))?;
        let runtime = nanocode::Nanocode::builder(crate::context())
            .runner_management(false)
            .tools(tools)
            .gates(Arc::clone(&facts))
            .claude(nanocode::ClaudeHarness::new(client))
            .build()
            .map_err(|e| format!("runtime: {e}"))?;
        let (agent, _events) = if fresh {
            runtime
                .spawn()
                .session_id(session_id)
                .backend::<nanocode::Claude>()
                .model(nanocode::ClaudeModel::Sonnet46)
                .build()
                .await
                .map_err(|e| format!("spawn: {e}"))?
        } else {
            runtime
                .open_session(session_id)
                .await
                .map_err(|e| format!("open: {e}"))?
        };
        if fresh {
            facts
                .log(session_id)
                .claim()
                .await
                .map_err(|e| format!("claim: {e}"))?;
        }
        Ok(Self {
            runtime,
            agent,
            facts,
        })
    }

    async fn turn(&self, id: &str, prompt: &str) -> Result<(), String> {
        let turn = self
            .agent
            .prompt(PromptRequest::new(prompt).request_id(id))
            .await
            .map_err(|e| format!("prompt {id}: {e}"))?;
        self.agent
            .acknowledge()
            .await
            .map_err(|e| format!("acknowledge {id}: {e}"))?;
        turn.result()
            .await
            .map_err(|e| format!("result {id}: {e}"))?;
        Ok(())
    }

    async fn close(self) -> Result<(), String> {
        let id = self.agent.session_id().to_owned();
        self.agent
            .flush()
            .await
            .map_err(|e| format!("flush: {e}"))?;
        self.facts
            .log(&id)
            .ack()
            .await
            .map_err(|e| format!("ack: {e}"))?;
        self.agent
            .shutdown()
            .await
            .map_err(|e| format!("shutdown agent: {e}"))?;
        self.runtime
            .shutdown()
            .await
            .map_err(|e| format!("shutdown runtime: {e}"))?;
        Ok(())
    }
}

fn models(bodies: &[Value]) -> Vec<String> {
    bodies
        .iter()
        .filter_map(|body| body.get("model").and_then(Value::as_str).map(str::to_owned))
        .collect()
}

#[derive(Debug)]
struct RewindOutcome {
    dropped: Vec<String>,
    was_latched: bool,
    latched: bool,
}

async fn rewind_before(
    gates: &Arc<MemoryGates>,
    session_id: &str,
    before: &str,
) -> Result<RewindOutcome, RewindError> {
    let facts = open_facts(gates);
    let log = facts.log(session_id);
    log.claim()
        .await
        .map_err(|e| RewindError::Store(StoreError::NotCommitted(e.to_string())))?;
    let mut was_latched = false;
    let result = Folded::<ClaudeFold>::rewind(&*log, before, |rewinding| {
        was_latched = rewinding.current.latched();
        ClaudeFold::rewound(rewinding)
    })
    .await;
    if result.is_ok() {
        log.ack()
            .await
            .map_err(|e| RewindError::Store(StoreError::NotCommitted(e.to_string())))?;
    }
    result.map(|(folded, dropped)| RewindOutcome {
        dropped,
        was_latched,
        latched: folded.state().latched(),
    })
}

async fn live_turn_ids(gates: &Arc<MemoryGates>, session_id: &str) -> Result<Vec<String>, String> {
    let facts = open_facts(gates);
    let replay = FactLog::replay(&*facts.log(session_id))
        .await
        .map_err(|e| format!("replay: {e}"))?;
    Ok(replay
        .prompt_turns()
        .into_iter()
        .map(|turn| turn.request_id)
        .collect())
}

async fn check_cut_and_reopen(seed: u64, stats: &mut RewindStats) -> Result<u64, String> {
    let session = format!("0190f5a2-7c1e-7000-8100-{seed:012x}");
    let gates = Arc::new(MemoryGates::new());
    let mock = MockClaude::new(format!("summary-{seed}"));
    let a = format!("keep-alpha-{seed}");
    let b = format!("cut-bravo-{seed}");
    let c = format!("cut-charlie-{seed}");
    let d = format!("after-delta-{seed}");

    let opened = Opened::open(&session, true, &gates, &mock).await?;
    opened.turn("t1", &a).await?;
    opened.turn("t2", &b).await?;
    opened.turn("t3", &c).await?;
    opened.close().await?;

    let outcome = rewind_before(&gates, &session, "t2")
        .await
        .map_err(|e| format!("cut_and_reopen rewind: {e:?}"))?;
    if outcome.dropped != ["t2", "t3"] || outcome.was_latched || outcome.latched {
        return Err(format!(
            "cut_and_reopen dropped {:?} latch=({}, {}), expected [t2, t3] (false, false)",
            outcome.dropped, outcome.was_latched, outcome.latched
        ));
    }

    let reopened = Opened::open(&session, false, &gates, &mock).await?;
    reopened.turn("t4", &d).await?;
    reopened.close().await?;

    let bodies = mock.asking(&d);
    let Some(last) = bodies.last() else {
        return Err("cut_and_reopen missing post-rewind request".to_owned());
    };
    let wire = last.to_string();
    if !wire.contains(&a) {
        return Err("cut_and_reopen dropped kept turn t1".to_owned());
    }
    if wire.contains(&b) || wire.contains(&c) {
        return Err(format!(
            "cut_and_reopen kept cut prompts in wire body: {wire}"
        ));
    }
    let live = live_turn_ids(&gates, &session).await?;
    if live != ["t1", "t4"] {
        return Err(format!(
            "cut_and_reopen live turns {live:?}, expected [t1, t4]"
        ));
    }
    let facts = open_facts(&gates);
    let replay = FactLog::replay(&*facts.log(&session))
        .await
        .map_err(|e| format!("replay: {e}"))?;
    let keeps_superseded = replay
        .facts
        .iter()
        .any(|(_, fact)| matches!(fact, Fact::Input(input) if input.turn == "t2"));
    if !keeps_superseded {
        return Err("cut_and_reopen deleted superseded turn facts from gate log".to_owned());
    }
    stats.cut_reopen += 1;
    Ok(fnv(FNV_OFFSET, wire.as_bytes()))
}

async fn check_stored_body_after_cut(seed: u64, stats: &mut RewindStats) -> Result<u64, String> {
    let session = format!("0190f5a2-7c1e-7000-8106-{seed:012x}");
    let gates = Arc::new(MemoryGates::new());
    let mock = MockClaude::new(format!("summary-{seed}"));
    let old = format!("use port 8080 for {seed}");
    let new = format!("use port 8081 for {seed}");
    let next = format!("then list the ports for {seed}");
    let sent = |asked: &str| {
        let wire = mock
            .asking(asked)
            .last()
            .map(Value::to_string)
            .ok_or_else(|| format!("no request asked {asked:?}"))?;
        match (wire.contains(&old), wire.contains(&new)) {
            (false, true) => Ok(wire),
            (kept, carried) => Err(format!(
                "the request that asked {asked:?} after a rewind carries the cut prompt: {kept}, the new one: {carried}"
            )),
        }
    };

    let opened = Opened::open(&session, true, &gates, &mock).await?;
    for turn in 0..LONG_TURNS {
        let prompt = format!("entry {turn} {}", FILLER.repeat(100));
        opened.turn(&format!("s1-{turn}"), &prompt).await?;
    }
    opened.turn("s2", &old).await?;
    opened.close().await?;
    rewind_before(&gates, &session, "s2")
        .await
        .map_err(|e| format!("stored body rewind: {e:?}"))?;

    let reopened = Opened::open(&session, false, &gates, &mock).await?;
    reopened.turn("s3", &new).await?;
    let first = sent(&new)?;
    drop(reopened);

    let reopened = Opened::open(&session, false, &gates, &mock).await?;
    reopened.turn("s4", &next).await?;
    let second = sent(&next)?;
    reopened.close().await?;

    stats.stored_body_cuts += 2;
    Ok(fnv(fnv(FNV_OFFSET, first.as_bytes()), second.as_bytes()))
}

async fn check_refusal_reopen_and_restore(
    seed: u64,
    stats: &mut RewindStats,
) -> Result<u64, String> {
    let session = format!("0190f5a2-7c1e-7000-8200-{seed:012x}");
    let gates = Arc::new(MemoryGates::new());
    let mock = MockClaude::new(format!("summary-{seed}"));
    let a = format!("safe-alpha-{seed}");
    let b = format!("bravo REFUSE-{seed}");
    let c = format!("charlie REFUSE-{seed}");
    let d = format!("delta-latched-{seed}");
    let e = format!("echo-restored-{seed}");

    let first = Opened::open(&session, true, &gates, &mock).await?;
    first.turn("r1", &a).await?;
    first.turn("r2", &b).await?;
    first.close().await?;

    let b_models = models(&mock.asking(&b));
    if b_models != [MAIN_MODEL, FALLBACK_MODEL] {
        return Err(format!(
            "first refusal ran on {b_models:?}, expected [{MAIN_MODEL}, {FALLBACK_MODEL}]"
        ));
    }

    let second = Opened::open(&session, false, &gates, &mock).await?;
    second.turn("r3", &c).await?;
    let c_models = models(&mock.asking(&c));
    if c_models != [MAIN_MODEL, FALLBACK_MODEL] {
        return Err(format!(
            "turn after single refusal + reopen ran on {c_models:?}, expected [{MAIN_MODEL}, {FALLBACK_MODEL}]"
        ));
    }
    second.turn("r4", &d).await?;
    second.close().await?;

    let d_models = models(&mock.asking(&d));
    if d_models != [FALLBACK_MODEL] {
        return Err(format!(
            "latched turn ran on {d_models:?}, expected [{FALLBACK_MODEL}]"
        ));
    }

    let facts = open_facts(&gates);
    let replay = FactLog::replay(&*facts.log(&session))
        .await
        .map_err(|err| format!("replay: {err}"))?;
    let found = refusal(&replay).map_err(|err| format!("refusal scan: {err}"))?;
    let Some(found) = found else {
        return Err("refusal scan missed latched refusal episode".to_owned());
    };
    if found.turn != "r2" || !found.latched || found.trigger != Trigger::Prompt {
        return Err(format!("refusal scan returned unexpected {found:?}"));
    }

    let outcome = rewind_before(&gates, &session, &found.turn)
        .await
        .map_err(|err| format!("refusal rewind: {err:?}"))?;
    if outcome.dropped != ["r2", "r3", "r4"] || !outcome.was_latched || outcome.latched {
        return Err(format!(
            "refusal rewind dropped {:?} latch=({}, {}), expected [r2, r3, r4] (true, false)",
            outcome.dropped, outcome.was_latched, outcome.latched
        ));
    }

    let third = Opened::open(&session, false, &gates, &mock).await?;
    third.turn("r5", &e).await?;
    third.close().await?;

    let e_bodies = mock.asking(&e);
    let e_models = models(&e_bodies);
    if e_models != [MAIN_MODEL] {
        return Err(format!(
            "post-refusal-rewind turn ran on {e_models:?}, expected [{MAIN_MODEL}]"
        ));
    }
    let wire = e_bodies.last().map(Value::to_string).unwrap_or_default();
    if !wire.contains(&a) || wire.contains(&b) || wire.contains(&c) || wire.contains(&d) {
        return Err(format!("post-refusal-rewind history wrong: {wire}"));
    }

    stats.refusal_restores += 1;
    Ok(fnv(FNV_OFFSET, wire.as_bytes()))
}

async fn check_plain_rewind_latch_transitions(
    seed: u64,
    stats: &mut RewindStats,
) -> Result<u64, String> {
    let session = format!("0190f5a2-7c1e-7000-8250-{seed:012x}");
    let gates = Arc::new(MemoryGates::new());
    let mock = MockClaude::new(format!("summary-{seed}"));
    let p1 = format!("plain-one-{seed}");
    let p2 = format!("plain-two REFUSE-{seed}");
    let p3 = format!("plain-three REFUSE-{seed}");
    let p4 = format!("plain-four-{seed}");
    let p5 = format!("plain-five-{seed}");
    let p6 = format!("plain-six-{seed}");
    let p7 = format!("plain-seven-{seed}");

    let s1 = Opened::open(&session, true, &gates, &mock).await?;
    s1.turn("p1", &p1).await?;
    s1.turn("p2", &p2).await?;
    s1.turn("p3", &p3).await?;
    s1.turn("p4", &p4).await?;
    s1.turn("p5", &p5).await?;
    s1.close().await?;

    let stay = rewind_before(&gates, &session, "p5")
        .await
        .map_err(|e| format!("plain latch stay rewind: {e:?}"))?;
    if stay.dropped != ["p5"] || !stay.was_latched || !stay.latched {
        return Err(format!(
            "plain rewind after latching turn gave dropped={:?} latch=({}, {}), expected [p5] (true, true)",
            stay.dropped, stay.was_latched, stay.latched
        ));
    }

    let s2 = Opened::open(&session, false, &gates, &mock).await?;
    s2.turn("p6", &p6).await?;
    s2.close().await?;
    let p6_models = models(&mock.asking(&p6));
    if p6_models != [FALLBACK_MODEL] {
        return Err(format!(
            "post-plain-rewind-while-latched turn p6 ran on {p6_models:?}, expected [{FALLBACK_MODEL}]"
        ));
    }

    let release = rewind_before(&gates, &session, "p3")
        .await
        .map_err(|e| format!("plain latch release rewind: {e:?}"))?;
    if release.dropped != ["p3", "p4", "p6"] || !release.was_latched || release.latched {
        return Err(format!(
            "plain rewind of latching turn p3 gave dropped={:?} latch=({}, {}), expected [p3, p4, p6] (true, false)",
            release.dropped, release.was_latched, release.latched
        ));
    }

    let s3 = Opened::open(&session, false, &gates, &mock).await?;
    s3.turn("p7", &p7).await?;
    s3.close().await?;
    let p7_bodies = mock.asking(&p7);
    let p7_models = models(&p7_bodies);
    if p7_models != [MAIN_MODEL] {
        return Err(format!(
            "post-plain-unlatch turn p7 ran on {p7_models:?}, expected [{MAIN_MODEL}]"
        ));
    }

    stats.plain_latch_cuts += 1;
    let wire = p7_bodies.last().map(Value::to_string).unwrap_or_default();
    Ok(fnv(FNV_OFFSET, wire.as_bytes()))
}

async fn check_compaction_refusal(seed: u64, stats: &mut RewindStats) -> Result<u64, String> {
    let session_a = format!("0190f5a2-7c1e-7000-8300-{seed:012x}");
    let gates_a = Arc::new(MemoryGates::new());
    let mock_a = MockClaude::new(format!("compact-summary-{seed}"));

    let opened = Opened::open(&session_a, true, &gates_a, &mock_a).await?;
    opened.turn("c1", &format!("pre-one-{seed}")).await?;
    opened.turn("c2", &format!("pre-two-{seed}")).await?;
    opened
        .agent
        .compact()
        .await
        .map_err(|e| format!("compact: {e}"))?;
    opened.turn("c3", &format!("post-three-{seed}")).await?;
    opened.close().await?;

    match rewind_before(&gates_a, &session_a, "c2").await {
        Err(RewindError::Refused(_) | RewindError::UnknownTurn(_)) => {}
        other => {
            return Err(format!(
                "rewind across live compaction expected refusal, got {other:?}"
            ));
        }
    }
    let post = rewind_before(&gates_a, &session_a, "c3")
        .await
        .map_err(|e| format!("post-compaction rewind: {e:?}"))?;
    if post.dropped != ["c3"] {
        return Err(format!("post-compaction rewind dropped {:?}", post.dropped));
    }

    let session_b = format!("0190f5a2-7c1e-7000-8301-{seed:012x}");
    let gates_b = Arc::new(MemoryGates::new());
    let mock_b = MockClaude::new(format!("retained-summary-{seed}"));
    let opened_b = Opened::open(&session_b, true, &gates_b, &mock_b).await?;
    opened_b.turn("k1", &format!("keep-one-{seed}")).await?;
    opened_b.turn("k2", &format!("keep-two-{seed}")).await?;
    opened_b.close().await?;

    let facts_b = open_facts(&gates_b);
    let log_b = facts_b.log(&session_b);
    log_b.claim().await.map_err(|e| format!("claim b: {e}"))?;
    let folded_b = fold_facts::<ClaudeFold>(&*log_b)
        .await
        .map_err(|e| format!("open fold b: {e}"))?;
    let response = serde_json::value::to_raw_value(&json!({
        "id": format!("msg_cmp_{seed}"),
        "type": "message",
        "role": "assistant",
        "model": MAIN_MODEL,
        "content": [{"type": "text", "text": format!("summary-retained-{seed}")}],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {"input_tokens": 10, "output_tokens": 4}
    }))
    .map_err(|e| format!("encode response: {e}"))?;
    let compacting = Fact::Decision(Decision::Backend(ClaudeDecision::Compacting {
        retained: 1,
    }));
    let model_out = Fact::ModelOut(ModelOut {
        turn: "cmp-turn".to_owned(),
        response,
        content: None,
        duration_ns: None,
        attempt: None,
        time_to_first_event_ns: None,
        time_to_first_output_ns: None,
        replayed: false,
    });
    folded_b
        .commit_batch(
            &*log_b,
            vec![compacting, model_out],
            Some("cmp-turn".to_owned()),
        )
        .await
        .map_err(|e| format!("commit compacting: {e}"))?;
    log_b.ack().await.map_err(|e| format!("ack b: {e}"))?;

    match rewind_before(&gates_b, &session_b, "k1").await {
        Err(RewindError::Refused(_)) => {}
        other => {
            return Err(format!(
                "rewind across retained compaction expected Refused, got {other:?}"
            ));
        }
    }

    stats.compaction_refusals += 1;
    Ok(fnv(FNV_OFFSET, session_b.as_bytes()))
}

async fn check_nested_dead_ranges(seed: u64, stats: &mut RewindStats) -> Result<u64, String> {
    let session = format!("0190f5a2-7c1e-7000-8400-{seed:012x}");
    let gates = Arc::new(MemoryGates::new());
    let mock = MockClaude::new(format!("summary-{seed}"));
    let n1 = format!("nest-one-{seed}");
    let n2 = format!("nest-two-{seed}");
    let n3 = format!("nest-three REFUSE-{seed}");
    let n4 = format!("nest-four-{seed}");
    let n5 = format!("nest-five-{seed}");
    let n6 = format!("nest-six-{seed}");

    let s1 = Opened::open(&session, true, &gates, &mock).await?;
    s1.turn("n1", &n1).await?;
    s1.turn("n2", &n2).await?;
    s1.turn("n3", &n3).await?;
    s1.close().await?;

    let d1 = rewind_before(&gates, &session, "n3")
        .await
        .map_err(|e| format!("nested rewind 1: {e:?}"))?;
    if d1.dropped != ["n3"] {
        return Err(format!(
            "nested rewind 1 dropped {:?}, expected [n3]",
            d1.dropped
        ));
    }

    let s2 = Opened::open(&session, false, &gates, &mock).await?;
    s2.turn("n4", &n4).await?;
    s2.turn("n5", &n5).await?;
    s2.close().await?;

    let d2 = rewind_before(&gates, &session, "n5")
        .await
        .map_err(|e| format!("nested rewind 2: {e:?}"))?;
    if d2.dropped != ["n5"] {
        return Err(format!(
            "nested rewind 2 dropped {:?}, expected [n5]",
            d2.dropped
        ));
    }

    let facts = open_facts(&gates);
    let replay = FactLog::replay(&*facts.log(&session))
        .await
        .map_err(|e| format!("nested replay: {e}"))?;
    if let Some(dead_refusal) = refusal(&replay).map_err(|e| format!("nested refusal: {e}"))? {
        return Err(format!("nested dead refusal leaked: {dead_refusal:?}"));
    }

    let d3 = rewind_before(&gates, &session, "n2")
        .await
        .map_err(|e| format!("nested rewind 3: {e:?}"))?;
    if d3.dropped != ["n2", "n4"] {
        return Err(format!(
            "nested rewind 3 dropped {:?}, expected [n2, n4]",
            d3.dropped
        ));
    }
    let live = live_turn_ids(&gates, &session).await?;
    if live != ["n1"] {
        return Err(format!("nested live turns {live:?}, expected [n1]"));
    }

    let s3 = Opened::open(&session, false, &gates, &mock).await?;
    s3.turn("n6", &n6).await?;
    s3.close().await?;

    let wire = mock
        .asking(&n6)
        .last()
        .map(Value::to_string)
        .unwrap_or_default();
    if !wire.contains(&n1) {
        return Err("nested rewind dropped n1".to_owned());
    }
    for cut in [&n2, &n3, &n4, &n5] {
        if wire.contains(cut) {
            return Err(format!("nested rewind revived {cut}: {wire}"));
        }
    }

    stats.nested_cuts += 1;
    Ok(fnv(FNV_OFFSET, wire.as_bytes()))
}

async fn check_rewound_context_avoids_compaction(
    seed: u64,
    stats: &mut RewindStats,
) -> Result<u64, String> {
    let session = format!("0190f5a2-7c1e-7000-8500-{seed:012x}");
    let gates = Arc::new(MemoryGates::new());
    let mock = MockClaude::new(format!("summary-{seed}"));
    let a = format!("ctx-alpha-{seed}");
    let b = format!("ctx-bravo HUGE-{seed}");
    let c = format!("ctx-charlie-{seed}");

    let s1 = Opened::open(&session, true, &gates, &mock).await?;
    s1.turn("h1", &a).await?;
    s1.turn("h2", &b).await?;
    s1.close().await?;

    let outcome = rewind_before(&gates, &session, "h2")
        .await
        .map_err(|e| format!("context rewind: {e:?}"))?;
    if outcome.dropped != ["h2"] {
        return Err(format!(
            "context rewind dropped {:?}, expected [h2]",
            outcome.dropped
        ));
    }

    let before_reopen = mock.requests.get().len();
    let s2 = Opened::open(&session, false, &gates, &mock).await?;
    s2.turn("h3", &c).await?;
    s2.close().await?;

    let after = mock.requests.get()[before_reopen..].to_vec();
    if after
        .iter()
        .any(|body| body.to_string().contains(COMPACTION_CUE))
    {
        return Err(format!(
            "reopened session auto-compacted after rewinding huge turn ({} requests)",
            after.len()
        ));
    }
    if after.len() != 1 {
        return Err(format!(
            "post-rewind turn made {} requests, expected 1",
            after.len()
        ));
    }
    let wire = after[0].to_string();
    if !wire.contains(&a) || wire.contains(&b) || !wire.contains(&c) {
        return Err(format!("post-rewind turn wire history wrong: {wire}"));
    }

    let second_cut = rewind_before(&gates, &session, "h3")
        .await
        .map_err(|e| format!("post-context-rewind cut: {e:?}"))?;
    if second_cut.dropped != ["h3"] {
        return Err(format!(
            "post-context-rewind cut dropped {:?}, expected [h3]",
            second_cut.dropped
        ));
    }

    stats.context_restores += 1;
    Ok(fnv(FNV_OFFSET, wire.as_bytes()))
}

fn run_seed(seed: u64, mutation: RewindMutation) -> Result<(u64, RewindStats), String> {
    let clock = Arc::new(Clock::new());
    host::entered(seed, &clock, || {
        apply_mutation(mutation);
        let result_cell = std::cell::RefCell::new(None);
        let mut executor = Executor::new(Arc::clone(&clock), Rng::derive(seed, "rewind"));
        let task: Task<'_> = Box::pin(async {
            let mut stats = RewindStats::default();
            let mut digest = fnv(FNV_OFFSET, &seed.to_le_bytes());
            let run: Result<(), String> = async {
                nanocode_platform::sleep(Duration::from_secs(seed % 3_600)).await;
                let d1 = check_cut_and_reopen(seed, &mut stats).await?;
                digest = fnv(digest, &d1.to_le_bytes());
                let stored = check_stored_body_after_cut(seed, &mut stats).await?;
                digest = fnv(digest, &stored.to_le_bytes());
                let d2 = check_refusal_reopen_and_restore(seed, &mut stats).await?;
                digest = fnv(digest, &d2.to_le_bytes());
                let d2b = check_plain_rewind_latch_transitions(seed, &mut stats).await?;
                digest = fnv(digest, &d2b.to_le_bytes());
                let d3 = check_compaction_refusal(seed, &mut stats).await?;
                digest = fnv(digest, &d3.to_le_bytes());
                let d4 = check_nested_dead_ranges(seed, &mut stats).await?;
                digest = fnv(digest, &d4.to_le_bytes());
                let d5 = check_rewound_context_avoids_compaction(seed, &mut stats).await?;
                digest = fnv(digest, &d5.to_le_bytes());
                Ok(())
            }
            .await;
            *result_cell.borrow_mut() = Some(run.map(|()| (digest, stats)));
        });
        let _ = executor.run(vec![task], None);
        while !host::spawned().is_empty() {}
        clear_mutations();
        result_cell
            .into_inner()
            .unwrap_or_else(|| Err("rewind task did not complete".to_owned()))
    })
}

pub fn judge(
    seed: u64,
    mutation: RewindMutation,
    twice: bool,
    verbose: bool,
    totals: &mut RewindStats,
) -> Option<String> {
    match run_seed(seed, mutation) {
        Ok((digest, stats)) => {
            totals.add(&stats);
            if verbose {
                println!("seed {seed} digest {digest:016x} rewind stats={stats:?}");
            }
            if !twice {
                return None;
            }
            match run_seed(seed, mutation) {
                Ok((second, _)) if second == digest => None,
                Ok((second, _)) => Some(format!(
                    "rewind :: nondeterminism: digest {digest:016x} then {second:016x}"
                )),
                Err(error) => Some(format!("rewind :: {error}")),
            }
        }
        Err(error) => Some(format!("rewind :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: RewindMutation) -> String {
    let mut command = format!("nanocode-sim --scenario rewind --seed {seed}");
    if mutation != RewindMutation::None {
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
    mutation: RewindMutation,
    totals: &RewindStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=rewind mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    if mutation != RewindMutation::None {
        use std::io::{self, Write};

        let name = mutation.name();
        if failed > 0 {
            let _ = writeln!(io::stdout(), "MUTATION {name} caught by {failed} seeds");
            return ExitCode::SUCCESS;
        }
        let _ = writeln!(io::stdout(), "MUTATION {name} NOT caught");
        return ExitCode::FAILURE;
    }
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
