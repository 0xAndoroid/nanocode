use std::{collections::BTreeSet, io::Write, ops::Range, process::ExitCode, sync::Arc};

use nanocode::{
    Agent, Claude, ClaudeClient, PromptRequest, Thinking,
    claude::{
        HEDGE_HEADER, ThinkingRetention, ToolDefinition, sim, subscription_wire,
        transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    },
    hedge::{HedgePolicy, Hedging},
};
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    memory::{COMPACT_MARK, CONNECT_TIMEOUT, IDLE_TIMEOUT},
    rng::{FNV_OFFSET, fnv},
    steercarry::{epoch, event_stream},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mutation(&'static str, sim::Mutation);

impl Mutation {
    pub(crate) const NONE: Self = Self("none", sim::Mutation::None);
    const ALL: [Self; 5] = [
        Self("lowers_effort", sim::Mutation::CompactionLowersEffort),
        Self(
            "drops_effort_updates",
            sim::Mutation::CompactionDropsEffortUpdates,
        ),
        Self(
            "drops_fallback_context",
            sim::Mutation::CompactionDropsFallbackContext,
        ),
        Self("hedged", sim::Mutation::CompactionHedged),
        Self("caches_tail", sim::Mutation::CompactionCachesTail),
    ];

    pub(crate) fn parse(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .chain([Self::NONE])
            .find(|m| m.0 == name)
    }

    pub(crate) fn names() -> String {
        Self::ALL.map(|m| m.0).join("|")
    }

    pub(crate) fn replay(self, seed: u64) -> String {
        format!(
            "nanocode-sim --scenario compaction_cache --seed {seed} --mutation {}",
            self.0
        )
    }

    pub(crate) fn judge(self, seed: u64, twice: bool) -> Option<String> {
        sim::mutate(self.1);
        let first = run(seed);
        let result = match first {
            Err(error) => Some(error),
            Ok(digest) if twice => match crate::host::second_pass(|| run(seed)) {
                Ok(second) if digest == second => None,
                Ok(second) => Some(format!(
                    "compaction wire changed: {digest:016x} vs {second:016x}"
                )),
                Err(error) => Some(error),
            },
            Ok(_) => None,
        };
        sim::mutate(sim::Mutation::None);
        result
    }

    pub(crate) fn report(
        self,
        seeds: &Range<u64>,
        passed: u64,
        failed: u64,
        twice: bool,
    ) -> ExitCode {
        let mut out = std::io::stdout().lock();
        let name = self.0;
        let _ = writeln!(
            out,
            "RESULT seeds={seeds:?} scenario=compaction_cache mutation={name} passed={passed} failed={failed} twice={twice}"
        );
        if self != Self::NONE {
            let _ = writeln!(out, "MUTATION {name} caught by {failed} seeds");
        }
        if (self == Self::NONE) == (failed == 0) {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        }
    }
}

#[derive(Clone)]
struct Call {
    body: Value,
    betas: BTreeSet<String>,
    hedge: bool,
    compact: bool,
}

struct Wire {
    calls: Arc<Atom<Vec<Call>>>,
    mid_turn: bool,
    refuse: bool,
}

impl HttpTransport for Wire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let body: Value = serde_json::from_str(&request.body).expect("Claude sends JSON");
            let betas = request
                .headers
                .get_all("anthropic-beta")
                .iter()
                .flat_map(|value| value.to_str().expect("ASCII betas").split(','))
                .map(|beta| beta.trim().to_owned())
                .collect::<BTreeSet<_>>();
            let hedge = request.headers.contains_key(HEDGE_HEADER);
            let server = body["compaction"]["type"] == "summarize";
            let compact = server || request.body.contains(COMPACT_MARK);
            let index = self.calls.update(|calls| {
                calls.push(Call {
                    body: body.clone(),
                    betas: betas.clone(),
                    hedge,
                    compact,
                });
                calls.len()
            });
            if !hedge && (index == 2 || compact) {
                nanocode_platform::sleep(HedgePolicy::DEFAULT.floor * 2).await;
            }
            if server && self.refuse {
                let error = json!({"type":"error", "error":{
                    "type":"invalid_request_error", "message":"compaction parameter is not supported"
                }});
                return Ok(HttpResponse::new(
                    nanocode_http::types::StatusCode::BAD_REQUEST,
                    nanocode_http::types::HeaderMap::new(),
                    Box::pin(nanocode_sync::stream::once(async move {
                        Ok(error.to_string().into_bytes())
                    })),
                ));
            }
            let model = body["model"].as_str().expect("a Claude model");
            let id = format!("cache-{index}");
            let events = if self.mid_turn && matches!(index, 2 | 3) {
                crate::server::events_after(
                    model,
                    &id,
                    (
                        &json!({"type":"tool_use", "name":"probe", "id":"toolu_probe", "input":{}}),
                        Some(json!({"type":"input_json_delta", "partial_json":"{}"})),
                    ),
                    "tool_use",
                    nanocode::claude::default_context_window_tokens(model),
                )
            } else if server {
                crate::server::events(
                    model,
                    &id,
                    &json!({"type":"compaction", "content":"summary", "signature":"signed"}),
                    None,
                    "compaction",
                )
            } else {
                let text = if compact {
                    "<summary>done</summary>"
                } else {
                    "answer"
                };
                crate::server::events(
                    model,
                    &id,
                    &json!({"type":"text", "text":""}),
                    Some(json!({"type":"text_delta", "text":text})),
                    "end_turn",
                )
            };
            Ok(HttpResponse::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(events.into_bytes())
                })),
            ))
        })
    }
}

async fn prompt(agent: &Agent, text: String) -> Result<(), String> {
    agent
        .prompt(PromptRequest::new(text))
        .await
        .map_err(|e| e.to_string())?
        .result()
        .await
        .map_err(|e| e.to_string())?;
    Ok(())
}

async fn exercise(
    seed: u64,
    retention: ThinkingRetention,
    auto: bool,
    refuse: bool,
) -> Result<Arc<Vec<Call>>, String> {
    let calls = Arc::new(Atom::new(Vec::new()));
    let mid_turn = auto && seed & 8 != 0;
    let client =
        ClaudeClient::messages_api("http://claude.sim", "sk-sim", CONNECT_TIMEOUT, IDLE_TIMEOUT)
            .map_err(|e| e.to_string())?
            .with_transport(Wire {
                calls: Arc::clone(&calls),
                mid_turn,
                refuse,
            });
    let model = if seed.is_multiple_of(2) {
        "claude-sonnet-4-6"
    } else {
        "claude-opus-5-5"
    };
    let tool = ToolDefinition {
        name: "probe".into(),
        description: "Read the probe".into(),
        input_schema: json!({"type":"object", "properties":{}}).into(),
        strict: None,
        defer_loading: false,
        cache_control: None,
    };
    let builder = if seed & 4 == 0 {
        Claude::builder(client, model, crate::context()).system("Keep the transcript intact")
    } else {
        Claude::builder(client.subscription_compatibility(), model, crate::context()).system_blocks(vec![json!({
            "type":"text", "text":subscription_wire::IDENTITY, "cache_control":{"type":"ephemeral"}
        })])
    };
    let builder = builder
        .tool(tool, |_| async { Ok("ok".to_owned()) })
        .thinking(Thinking::High)
        .map_err(|e| e.to_string())?
        .thinking_retention(retention)
        .hedging(Arc::new(Hedging::new(HedgePolicy {
            quantile_percent: 0,
            cap_percent: 100,
            ..HedgePolicy::DEFAULT
        })));
    let builder = if seed & 2 == 0 {
        builder.cache_one_hour()
    } else {
        builder.cache_five_minutes()
    };
    let (agent, _events) = builder.build().map_err(|e| e.to_string())?;
    prompt(&agent, format!("first-{seed}")).await?;
    if refuse && model == "claude-opus-5-5" && seed & 4 == 0 {
        agent
            .set_thinking(Thinking::Medium)
            .await
            .map_err(|e| e.to_string())?;
    }
    prompt(&agent, format!("warm-{seed}")).await?;
    if !auto {
        agent.compact().await.map_err(|e| e.to_string())?;
    } else if !mid_turn {
        agent
            .set_auto_compact_token_limit(Some(1))
            .await
            .map_err(|e| e.to_string())?;
        prompt(&agent, format!("next-{seed}")).await?;
    }
    if let Some(ticket) = agent.open_compaction().map_err(|e| e.to_string())? {
        ticket.receipt().await;
    }
    Ok(calls.get())
}

fn system(request: &Value) -> Value {
    let mut system = request["system"].clone();
    if let Some(billing) = system[0]["text"].as_str()
        && billing.starts_with("x-anthropic-billing-header:")
        && let Some((header, _)) = billing.rsplit_once(" cch=")
    {
        system[0]["text"] = json!(header);
    }
    system
}

fn live_prefix(seed: u64, warm: &Value, managed: bool) -> Result<Vec<Value>, String> {
    let marker = if seed & 2 == 0 {
        json!({"type":"ephemeral", "ttl":"1h"})
    } else {
        json!({"type":"ephemeral"})
    };
    if warm["output_config"]["effort"] != "high"
        || warm["thinking"]["type"] != "adaptive"
        || warm.get("context_management").is_some() != managed
        || warm["tools"][0]["cache_control"] != marker
        || !warm["system"]
            .as_array()
            .is_some_and(|blocks| blocks.iter().any(|block| block["cache_control"] == marker))
    {
        return Err("live prompt missing cache or thinking configuration".into());
    }
    let mut prefix = warm["messages"]
        .as_array()
        .ok_or("no live messages")?
        .clone();
    let last = prefix
        .last_mut()
        .and_then(|m| m["content"].as_array_mut())
        .and_then(|blocks| blocks.last_mut())
        .ok_or("no live cache target")?;
    if let Some(automatic) = warm.get("cache_control") {
        last["cache_control"] = automatic.clone();
    }
    if last["cache_control"] != marker {
        return Err("live turn did not cache its final input block at the selected TTL".into());
    }
    Ok(prefix)
}

fn check_summary(
    seed: u64,
    live: &Call,
    summary: &Call,
    prefix: &[Value],
    auto: bool,
    server: bool,
) -> Result<(), String> {
    let warm = &live.body;
    let compact = &summary.body;
    let mut betas = live.betas.clone();
    if server {
        betas.insert("compact-2026-09-04".into());
        if seed & 4 == 0 {
            betas.remove("context-management-2025-06-27");
        }
    }
    let mut changed = Vec::new();
    if summary.betas != betas {
        changed.push("anthropic-beta");
    }
    if server != (compact["compaction"]["type"] == "summarize") {
        changed.push("summary route");
    }
    let context = if server {
        None
    } else {
        warm.get("context_management")
    };
    if compact.get("context_management") != context {
        changed.push("context_management");
    }
    for key in [
        "model",
        "tools",
        "thinking",
        "speed",
        "tool_choice",
        "output_config",
    ] {
        if warm.get(key) != compact.get(key) {
            changed.push(key);
        }
    }
    if system(warm) != system(compact) {
        changed.push("system");
    }
    let messages = compact["messages"]
        .as_array()
        .ok_or("no summary messages")?;
    if !messages.starts_with(prefix)
        || (!(auto && seed & 8 != 0)
            && messages
                .get(prefix.len())
                .is_none_or(|m| m["role"] != "assistant"))
    {
        changed.push("message prefix or breakpoint");
    }
    if compact.get("cache_control").is_some()
        || messages
            .iter()
            .skip(prefix.len())
            .filter_map(|m| m["content"].as_array())
            .flatten()
            .any(|b| b.get("cache_control").is_some())
    {
        changed.push("discarded tail cached");
    }
    let inline_low = messages
        .iter()
        .skip(prefix.len())
        .any(|m| m["role"] == "system" && m["output_config"]["effort"] == "low");
    if inline_low != (auto && !server && live.betas.contains("per-turn-control-2026-07-01")) {
        changed.push("inline effort");
    }
    if changed.is_empty() {
        Ok(())
    } else {
        Err(changed.join(", "))
    }
}

fn check(
    seed: u64,
    calls: &[Call],
    retention: ThinkingRetention,
    auto: bool,
    refuse: bool,
) -> Result<(), String> {
    let [_, live, control, rest @ ..] = calls else {
        return Err(format!("missing live call: {} requests", calls.len()));
    };
    if live.hedge
        || !control.hedge
        || control.body != live.body
        || control.betas != live.betas
        || control.compact
    {
        return Err("the slow live request did not hedge".into());
    }
    let managed = retention == ThinkingRetention::Session;
    let prefix = live_prefix(seed, &live.body, managed)?;
    if !live.betas.contains("effort-2025-11-24")
        || live.betas.contains("compact-2026-09-04")
        || live.betas.contains("context-management-2025-06-27") != (managed || seed & 4 != 0)
    {
        return Err(format!("unexpected live betas: {:?}", live.betas));
    }
    let mut failures = Vec::new();
    let mut summaries = rest.iter().filter(|c| c.compact && !c.hedge);
    for server in [true, false] {
        if !server && !refuse {
            break;
        }
        let summary = summaries.next().ok_or("missing compaction request")?;
        if let Err(error) = check_summary(seed, live, summary, &prefix, auto, server) {
            failures.push(format!("server={server}: {error}"));
        }
    }
    if summaries.next().is_some() || rest.iter().any(|c| c.compact && c.hedge) {
        failures.push("duplicate compaction".into());
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join(", "))
    }
}

fn run(seed: u64) -> Result<u64, String> {
    let clock = Clock::new();
    crate::host::entered(seed, &clock, || {
        let mut digest = FNV_OFFSET;
        let mut failures = Vec::new();
        for retention in [ThinkingRetention::Session, ThinkingRetention::Turn] {
            for auto in [true, false] {
                for refuse in [false, true] {
                    let label =
                        format!("compaction_cache {retention:?} auto={auto} refuse={refuse}");
                    let calls = match epoch(
                        seed,
                        &clock,
                        &label,
                        exercise(seed, retention, auto, refuse),
                    ) {
                        (Ended::Finished, Some(result)) => result?,
                        (ended, _) => return Err(format!("{label}: {ended:?}")),
                    };
                    if let Err(error) = check(seed, &calls, retention, auto, refuse) {
                        failures.push(format!("{label}: {error}"));
                    }
                    for call in calls.iter() {
                        digest = fnv(digest, call.body.to_string().as_bytes());
                        for beta in &call.betas {
                            digest = fnv(digest, beta.as_bytes());
                        }
                    }
                }
            }
        }
        if failures.is_empty() {
            Ok(digest)
        } else {
            Err(failures.join("; "))
        }
    })
}
