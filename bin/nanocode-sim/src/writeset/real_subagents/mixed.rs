use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use nanocode::{
    ClaudeClient, ClaudeHarness, Codex, CodexHarness, Nanocode, PromptRequest, Thinking, Tools,
    claude::{
        durability::ClaudeExtract,
        transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    },
};
use nanocode_backend_antigravity::AntigravityExtract;
use nanocode_backend_codex::durability::CodexExtract;
use nanocode_backend_pi::PiExtract;
use nanocode_durability_core::{
    Decision, EffectResult, Fact, FactLog, FactLogs, Input, InputKind, Marker, ModelOut, Outcome,
    StateSummary, StoreError, StoreFuture, TurnStatus, Value,
};
use nanocode_gatelog::{
    AtRisk, ChunkKey, ChunkSink, Codec, Encoded, GateError, GateStore, Hash, Head, LiveSink,
    MemoryGates, OpenedLive, Session, SnapshotRows, SnapshotSink, ThinkingRetention, Tip,
};
use nanocode_gates::{Extract, GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_subagents::AgentId;
use nanocode_subagents::facts::{self, ChildOf, SEND, SPAWN, SUBMIT};
use serde_json::{Value as Json, json};

use super::{
    LIVE_MODEL, LIVE_RESPONSE_TIMEOUT, LiveEffects, Plan, ROOT_TURN, SEEN_TURNS, answered, epoch,
    finished, gemini, live_table, put_live, raw, wired_output,
};
use crate::{executor::Clock, writeset::Run};

const MIXED_ROOT: &str = "01950000-0000-7000-8000-000000001614";
const MIXED_TURN: &str = "mixed-turn-1";
const CODEX_TASK: &str = "mixed-codex-child-task";
const CLAUDE_TASK: &str = "mixed-claude-child-task";
const CODEX_OUT: &str = "codex-child-ok";
const CLAUDE_OUT: &str = "claude-child-ok";
const PARENT_OUT: &str = "mixed-parent-done";
const ALL_ROOT: &str = "mixed-all-families-root";
const ALL_FAMILIES: [&str; 4] = ["codex", "antigravity", "pi", "claude"];

#[derive(Clone)]
struct MixedCodexWire {
    calls: Arc<AtomicU64>,
}

impl MixedCodexWire {
    fn new() -> Self {
        Self {
            calls: Arc::new(AtomicU64::new(0)),
        }
    }
}

fn codex_sse(response_id: &str, items: &[Json]) -> String {
    let mut events = vec![json!({"type": "response.created", "response": {"id": response_id}})];
    for (index, item) in items.iter().enumerate() {
        events.push(json!({
            "type": "response.output_item.done",
            "output_index": index,
            "item": item
        }));
    }
    events.push(json!({
        "type": "response.completed",
        "response": {
            "id": response_id,
            "status": "completed",
            "output": [],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
        }
    }));
    events
        .iter()
        .map(|event| {
            format!(
                "event: {}\ndata: {event}\n\n",
                event["type"].as_str().unwrap_or_default()
            )
        })
        .collect()
}

fn parent_spawn_items(call: u64) -> Vec<Json> {
    vec![
        json!({
            "type": "function_call",
            "id": format!("fc_spawn_codex_{call}"),
            "call_id": format!("call_spawn_codex_{call}"),
            "name": SPAWN,
            "arguments": json!({
                "role": "codex-worker",
                "task": CODEX_TASK,
                "harness": "codex",
                "model": "gpt-6-luna",
                "thinking": null,
                "reasoning_mode": null,
                "output_contract": {"kind": "string"}
            }).to_string()
        }),
        json!({
            "type": "function_call",
            "id": format!("fc_spawn_claude_{call}"),
            "call_id": format!("call_spawn_claude_{call}"),
            "name": SPAWN,
            "arguments": json!({
                "role": "claude-worker",
                "task": CLAUDE_TASK,
                "harness": "claude",
                "model": "claude-sonnet-4-6",
                "thinking": null,
                "reasoning_mode": null,
                "output_contract": {"kind": "string"}
            }).to_string()
        }),
    ]
}

fn parent_wait_item(call: u64, ids: &[u64]) -> Json {
    json!({
        "type": "function_call",
        "id": format!("fc_wait_{call}"),
        "call_id": format!("call_wait_{call}"),
        "name": "wait_agent",
        "arguments": json!({
            "agent_ids": ids,
            "timeout_ms": crate::server::WAIT_AGENT_TIMEOUT_MS
        }).to_string()
    })
}

fn spawned_ids(input: &[Json]) -> Vec<u64> {
    let mut ids = Vec::new();
    for item in input {
        if item["type"] != "function_call_output" {
            continue;
        }
        let Some(output) = item["output"].as_str() else {
            continue;
        };
        let Ok(parsed) = serde_json::from_str::<Json>(output) else {
            continue;
        };
        if let Some(id) = parsed["agent_id"].as_u64() {
            ids.push(id);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

impl nanocode::http::Layer for MixedCodexWire {
    fn send<'a>(
        &'a self,
        request: nanocode::http::Request,
        _next: nanocode::http::Next<'a>,
    ) -> nanocode::http::BoxFuture<'a, Result<nanocode::http::Response, nanocode::http::Error>> {
        Box::pin(async move {
            let call = self.calls.fetch_add(1, Ordering::AcqRel);
            let body: Json = serde_json::from_slice(&request.body.collect().await?)
                .map_err(|error| nanocode::http::Error::new(error.to_string()))?;
            let input = body["input"].as_array().cloned().unwrap_or_default();
            let encoded = body["input"].to_string();
            if call >= 12 {
                return Err(nanocode::http::Error::new(format!(
                    "mixed codex wire exceeded 12 calls: {encoded}"
                )));
            }
            let has_output = input
                .iter()
                .any(|item| item["type"] == "function_call_output");
            let items = if encoded.contains(CODEX_TASK) && !encoded.contains("Delegate mixed") {
                if has_output {
                    vec![json!({
                        "type": "message",
                        "id": format!("msg_codex_child_{call}"),
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "codex done"}]
                    })]
                } else {
                    vec![json!({
                        "type": "function_call",
                        "id": format!("fc_submit_codex_{call}"),
                        "call_id": format!("call_submit_codex_{call}"),
                        "name": SUBMIT,
                        "arguments": json!({"output": CODEX_OUT}).to_string()
                    })]
                }
            } else {
                let ids = spawned_ids(&input);
                if !has_output {
                    parent_spawn_items(call)
                } else if encoded.contains(CODEX_OUT) && encoded.contains(CLAUDE_OUT) {
                    vec![json!({
                        "type": "message",
                        "id": format!("msg_parent_{call}"),
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": PARENT_OUT}]
                    })]
                } else if ids.is_empty() || call >= 12 {
                    let last = input
                        .iter()
                        .rev()
                        .find(|item| item["type"] == "function_call_output")
                        .map(|item| item["output"].to_string())
                        .unwrap_or_else(|| "no tool output".to_owned());
                    vec![json!({
                        "type": "message",
                        "id": format!("msg_parent_err_{call}"),
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": format!("unexpected mixed state after {call} calls (ids={ids:?}): {last}")}]
                    })]
                } else {
                    vec![parent_wait_item(call, &ids)]
                }
            };
            let sse = codex_sse(&format!("resp_mixed_{call}"), &items);
            Ok(nanocode::http::Response::new(
                nanocode_http::types::StatusCode::OK,
                crate::memory::event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

#[derive(Clone)]
struct MixedClaudeWire {
    calls: Arc<AtomicU64>,
}

impl MixedClaudeWire {
    fn new() -> Self {
        Self {
            calls: Arc::new(AtomicU64::new(0)),
        }
    }
}

impl HttpTransport for MixedClaudeWire {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let call = self.calls.fetch_add(1, Ordering::AcqRel);
            if call >= 8 {
                return Err(HttpError::Transport {
                    detail: format!("mixed claude wire exceeded 8 calls: {}", request.body),
                    retryable: false,
                    timeout: false,
                    unsent: false,
                });
            }
            let body: Json = serde_json::from_str(&request.body)
                .expect("Claude sends a JSON request");
            let messages = body["messages"].as_array().cloned().unwrap_or_default();
            let id = format!("claude_mixed_{call}");
            let sse = if answered(&messages) {
                crate::server::events(
                    LIVE_MODEL,
                    &id,
                    &json!({"type": "text", "text": ""}),
                    Some(json!({"type": "text_delta", "text": "claude done"})),
                    "end_turn",
                )
            } else {
                let input = json!({"output": CLAUDE_OUT}).to_string();
                crate::server::events(
                    LIVE_MODEL,
                    &id,
                    &json!({"type": "tool_use", "id": format!("toolu_{id}"), "name": SUBMIT, "input": {}}),
                    Some(json!({"type": "input_json_delta", "partial_json": input})),
                    "tool_use",
                )
            };
            Ok(HttpResponse::new(
                nanocode_http::types::StatusCode::OK,
                crate::memory::event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

fn build_mixed_runtime_on(
    facts: Arc<GateFacts>,
    codex_wire: MixedCodexWire,
    claude_wire: MixedClaudeWire,
) -> Result<(Nanocode, Arc<GateFacts>), String> {
    let openai = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
        .api_base_url("http://model.sim/v1")
        .transport(nanocode::codex::transport::ResponsesTransport::Https)
        .http_layer(codex_wire)
        .store(false)
        .build()
        .map_err(|error| error.to_string())?;
    let claude = ClaudeClient::messages_api(
        "http://model.sim/v1",
        "sk-sim",
        LIVE_RESPONSE_TIMEOUT,
        LIVE_RESPONSE_TIMEOUT,
    )
    .map_err(|error| error.to_string())?
    .with_transport(claude_wire);
    let tools = Tools::builder()
        .without_defaults()
        .exposure(nanocode_tool_host::ToolExposure::DirectOnly)
        .build()
        .map_err(|error| error.to_string())?;
    let runtime = Nanocode::builder(crate::context())
        .tools(tools)
        .runner_management(false)
        .thinking(Thinking::Low)
        .workspace(std::env::temp_dir())
        .gates(Arc::clone(&facts))
        .openai(
            CodexHarness::new(openai)
                .headless(true)
                .direct_tools_for(|_| true)
                .direct_subagents(true),
        )
        .claude(
            ClaudeHarness::new(claude)
                .direct_tools_for(|_| true)
                .direct_subagents(true),
        )
        .for_backend::<Codex>()
        .model(nanocode::codex::Model::Luna)
        .build()
        .map_err(|error| format!("mixed runtime: {error}"))?;
    runtime
        .subagents()
        .ok_or("mixed runtime lacked subagents")?
        .keep_facts(MIXED_ROOT, nanocode::gates::gate_children(&facts));
    Ok((runtime, facts))
}

fn build_mixed_runtime(
    memory: &Arc<MemoryGates>,
    codex_wire: MixedCodexWire,
    claude_wire: MixedClaudeWire,
) -> Result<(Nanocode, Arc<GateFacts>), String> {
    let (_store, logs) = nanocode::gates::gate_sessions(
        Arc::clone(memory) as SharedGates,
        Arc::new(ClaudeExtract::new(Vec::new())),
    );
    build_mixed_runtime_on(Arc::clone(logs.facts()), codex_wire, claude_wire)
}

async fn run_live_mixed_first(memory: &Arc<MemoryGates>) -> Result<(), String> {
    let codex_wire = MixedCodexWire::new();
    let claude_wire = MixedClaudeWire::new();
    let (runtime, facts) = build_mixed_runtime(memory, codex_wire, claude_wire)?;
    let (parent, _events) = runtime
        .spawn()
        .session_id(MIXED_ROOT)
        .build()
        .await
        .map_err(|error| format!("spawn mixed Codex parent: {error}"))?;
    let result = parent
        .prompt(PromptRequest::new("Delegate mixed children").request_id(MIXED_TURN))
        .await
        .map_err(|error| format!("mixed parent prompt: {error}"))?
        .result()
        .await
        .map_err(|error| format!("mixed parent turn: {error}"))?;
    if result.final_message != PARENT_OUT {
        return Err(format!(
            "mixed Codex parent replied {:?}, expected {:?}",
            result.final_message, PARENT_OUT
        ));
    }
    facts.ack().await.map_err(|error| error.to_string())?;
    Ok(())
}

fn preread_facts(memory: &Arc<MemoryGates>) -> Arc<GateFacts> {
    let (_store, logs) = nanocode::gates::gate_sessions(
        Arc::clone(memory) as SharedGates,
        Arc::new(ClaudeExtract::new(Vec::new())),
    );
    let facts = Arc::clone(logs.facts());
    facts.register_family("codex", Arc::new(CodexExtract::new(false, Vec::new())));
    facts.register_family("claude", Arc::new(ClaudeExtract::new(Vec::new())));
    facts.register_family("antigravity", Arc::new(AntigravityExtract::new(Vec::new())));
    facts.register_family("pi", Arc::new(PiExtract::new(Vec::new())));
    facts
}

async fn run_preread_then_open(
    memory: &Arc<MemoryGates>,
    open_task: bool,
) -> Result<(), String> {
    let facts = preread_facts(memory);
    let history = facts
        .history(MIXED_ROOT.to_owned())
        .await
        .map_err(|error| format!("pre-runtime history: {error}"))?;
    if history.is_none() {
        return Err("pre-runtime history returned None for Codex session".to_owned());
    }
    let typed = facts
        .typed_history(MIXED_ROOT.to_owned())
        .await
        .map_err(|error| format!("pre-runtime typed_history: {error}"))?;
    if typed.is_none() {
        return Err("pre-runtime typed_history returned None for Codex session".to_owned());
    }
    let mut attributes = BTreeMap::new();
    attributes.insert("family".to_owned(), "codex".to_owned());
    attributes.insert("origin".to_owned(), "root".to_owned());
    facts
        .described(
            MIXED_ROOT.to_owned(),
            StateSummary {
                scope: None,
                parent: None,
                title: None,
                preview: None,
                attributes,
                updated_at_ms: 1,
                value: "{}".to_owned(),
            },
        )
        .await
        .map_err(|error| format!("pre-runtime described: {error}"))?;
    let mut codex_child = None;
    if open_task {
        let _ = facts
            .answers_after(MIXED_ROOT.to_owned(), "missing-turn".to_owned())
            .await
            .map_err(|error| format!("pre-runtime answers_after: {error}"))?;
        let pre_tree = facts::rebuild(
            &*facts,
            &*nanocode::gates::gate_children(&facts).calls,
            None,
            MIXED_ROOT,
            false,
        )
        .await
        .map_err(|error| format!("pre-runtime gate_children rebuild: {error}"))?;
        if pre_tree.children.len() != 2 {
            return Err(format!(
                "pre-runtime rebuild found {} children, expected 2",
                pre_tree.children.len()
            ));
        }
        codex_child = pre_tree
            .children
            .iter()
            .find(|child| child.output.as_str() == Some(CODEX_OUT))
            .map(|child| child.state.clone());
    }
    let (runtime, facts) =
        build_mixed_runtime_on(facts, MixedCodexWire::new(), MixedClaudeWire::new())?;
    let (_parent, _events) = runtime
        .open_session(MIXED_ROOT)
        .await
        .map_err(|error| format!("open_session after pre-runtime reads: {error}"))?;
    if let Some(child_state) = codex_child {
        let mut child_attrs = BTreeMap::new();
        child_attrs.insert("family".to_owned(), "codex".to_owned());
        child_attrs.insert("origin".to_owned(), "subagent".to_owned());
        facts
            .described(
                child_state.clone(),
                StateSummary {
                    scope: None,
                    parent: Some(MIXED_ROOT.to_owned()),
                    title: None,
                    preview: None,
                    attributes: child_attrs,
                    updated_at_ms: 2,
                    value: "{}".to_owned(),
                },
            )
            .await
            .map_err(|error| format!("described same-family child after pre-runtime rebuild: {error}"))?;
        let (_child, _child_events) = runtime
            .open_session(&child_state)
            .await
            .map_err(|error| format!("open_session same-family child after described: {error}"))?;
    }
    let tree = facts::rebuild(
        &*facts,
        &*nanocode::gates::gate_children(&facts).calls,
        None,
        MIXED_ROOT,
        false,
    )
    .await
    .map_err(|error| format!("rebuild after pre-runtime open_session: {error}"))?;
    let mut outputs: Vec<String> = tree
        .children
        .iter()
        .filter_map(|child| child.output.as_str().map(str::to_owned))
        .collect();
    outputs.sort_unstable();
    if outputs != [CLAUDE_OUT, CODEX_OUT] {
        return Err(format!(
            "post-preread tree recovered outputs {outputs:?}, expected [{CLAUDE_OUT:?}, {CODEX_OUT:?}]"
        ));
    }
    Ok(())
}

async fn run_live_mixed_reopen(memory: &Arc<MemoryGates>) -> Result<(), String> {
    let (reopened_runtime, reopened_facts) =
        build_mixed_runtime(memory, MixedCodexWire::new(), MixedClaudeWire::new())?;
    let (_reopened_parent, _events) = reopened_runtime
        .open_session(MIXED_ROOT)
        .await
        .map_err(|error| format!("reopen mixed Codex parent: {error}"))?;
    let tree = facts::rebuild(
        &*reopened_facts,
        &*nanocode::gates::gate_children(&reopened_facts).calls,
        None,
        MIXED_ROOT,
        false,
    )
    .await
    .map_err(|error| format!("rebuild mixed Codex/Claude tree: {error}"))?;
    let mut outputs: Vec<String> = tree
        .children
        .iter()
        .filter_map(|child| child.output.as_str().map(str::to_owned))
        .collect();
    outputs.sort_unstable();
    if outputs != [CLAUDE_OUT, CODEX_OUT] {
        return Err(format!(
            "reopened mixed tree recovered outputs {outputs:?}, expected [{CLAUDE_OUT:?}, {CODEX_OUT:?}]"
        ));
    }
    Ok(())
}

fn family_extract(family: &str, listed: bool) -> Arc<dyn Extract> {
    let table = if listed { live_table() } else { Vec::new() };
    match family {
        "codex" => Arc::new(CodexExtract::new(false, table)),
        "antigravity" => Arc::new(AntigravityExtract::new(table)),
        "pi" => Arc::new(PiExtract::new(table)),
        "claude" => Arc::new(ClaudeExtract::new(table)),
        other => unreachable!("unknown family {other}"),
    }
}

fn family_called(family: &str, uses: &[(String, &str, Json)]) -> Json {
    match family {
        "claude" => json!({
            "role": "assistant",
            "content": uses
                .iter()
                .map(|(id, tool, input)| json!({"type": "tool_use", "id": id, "name": tool, "input": input}))
                .collect::<Vec<_>>()
        }),
        "codex" => json!({
            "id": format!("resp_{}", uses.first().map_or("", |(id, _, _)| id.as_str())),
            "output": uses
                .iter()
                .map(|(id, tool, input)| json!({
                    "type": "function_call",
                    "id": format!("fc_{id}"),
                    "call_id": id,
                    "name": tool,
                    "arguments": input.to_string()
                }))
                .collect::<Vec<_>>()
        }),
        "antigravity" => gemini::called(uses),
        "pi" => json!({
            "content": uses
                .iter()
                .map(|(id, tool, input)| json!({
                    "type": "tool_call",
                    "id": id,
                    "name": tool,
                    "arguments": input
                }))
                .collect::<Vec<_>>(),
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "cached_input_tokens": 0,
                "cache_write_input_tokens": 0,
                "reasoning_output_tokens": 0
            },
            "stop_reason": "tool_use"
        }),
        other => unreachable!("unknown family {other}"),
    }
}

fn family_compaction(family: &str) -> (Json, Json) {
    match family {
        "codex" => (
            json!({"compacting": {"prefix": []}}),
            json!({"output": [{
                "type": "function_call",
                "id": "fc_stale",
                "call_id": "call_stale_codex",
                "name": SEND,
                "arguments": r#"{"agent_id":1,"message":"stale"}"#
            }]}),
        ),
        "antigravity" => (
            json!({"compacting": {"requests": []}}),
            json!({"text": "compacted summary", "counters": null}),
        ),
        "pi" => (
            json!({"compacting": {}}),
            json!({
                "content": [{
                    "type": "tool_call",
                    "id": "call_stale_pi",
                    "name": SEND,
                    "arguments": {"agent_id": 1, "message": "stale"}
                }],
                "usage": {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "cached_input_tokens": 0,
                    "cache_write_input_tokens": 0,
                    "reasoning_output_tokens": 0
                }
            }),
        ),
        "claude" => (
            json!({"compacting": {"retained": 0}}),
            json!({"role": "assistant", "content": [{
                "type": "tool_use",
                "id": "call_stale_claude",
                "name": SEND,
                "input": {"agent_id": 1, "message": "stale"}
            }]}),
        ),
        other => unreachable!("unknown family {other}"),
    }
}

fn family_effect_output(family: &str, tool: &str, payload: &Json) -> Result<Box<serde_json::value::RawValue>, String> {
    if family == "pi" {
        raw(&json!({
            "tool_name": tool,
            "content": [{"type": "text", "text": payload.to_string()}],
            "is_error": false,
            "success": true
        }))
    } else {
        wired_output(payload)
    }
}

async fn put_family_summary(
    memory: &MemoryGates,
    state: &str,
    parent: Option<&str>,
    family: &str,
) -> Result<(), String> {
    let mut attributes = BTreeMap::new();
    attributes.insert("family".to_owned(), family.to_owned());
    attributes.insert(
        "origin".to_owned(),
        if parent.is_some() { "subagent" } else { "root" }.to_owned(),
    );
    let summary = Some(StateSummary {
        scope: None,
        parent: parent.map(str::to_owned),
        title: None,
        preview: None,
        attributes,
        updated_at_ms: 1,
        value: "{}".to_owned(),
    });
    let body = serde_json::to_vec(&summary).map_err(|error| error.to_string())?;
    memory
        .put_record(&Session::new(state), &body)
        .await
        .map_err(|error| format!("put summary {state}: {error}"))
}

fn claude_default_facts(memory: &Arc<MemoryGates>, listed: bool) -> Arc<GateFacts> {
    Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(memory) as Arc<dyn GateStore>,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: AtRisk { max: None },
            seen: Window::Turns(SEEN_TURNS),
            thinking: ThinkingRetention::Session,
        },
        extract: family_extract("claude", listed),
        tools: Arc::new(LiveEffects),
        workspace: None,
    }))
}

async fn write_all_families_tree(memory: &Arc<MemoryGates>, listed: bool) -> Result<Vec<(String, &'static str)>, String> {
    let writer = claude_default_facts(memory, listed);
    for family in ALL_FAMILIES {
        writer.register_family(family, family_extract(family, listed));
    }
    put_family_summary(memory, ALL_ROOT, None, "codex").await?;
    writer
        .bind(ALL_ROOT, &family_extract("codex", listed))
        .map_err(|error| error.to_string())?;

    let mut children = Vec::new();
    let mut spawn_uses = Vec::new();
    for (idx, family) in ALL_FAMILIES.iter().enumerate() {
        let call = format!("call_spawn_{family}");
        let id = (idx + 1) as u64;
        spawn_uses.push((
            call.clone(),
            SPAWN,
            json!({
                "role": family,
                "task": format!("task-{family}"),
                "harness": family,
                "output_contract": {"kind": "string"}
            }),
        ));
        children.push((facts::child_state(ALL_ROOT, &call), *family, call, id));
    }

    put_live(
        &writer,
        ALL_ROOT,
        Fact::Input(Input {
            turn: ROOT_TURN.to_owned(),
            kind: InputKind::Prompt,
            value: Value::Inline(raw(&json!({"instruction": "spawn all families"}))?),
            metadata: Value::Inline(raw(&json!({}))?),
            hand: None,
            first: None,
            session_id: None,
            item_id: None,
        }),
    )
    .await?;
    let mut last = put_live(
        &writer,
        ALL_ROOT,
        Fact::ModelOut(ModelOut {
            turn: ROOT_TURN.to_owned(),
            response: Value::Inline(raw(&family_called("codex", &spawn_uses))?),
            content: None,
            duration_ns: None,
            attempt: None,
            replayed: false,
            time_to_first_event_ns: None,
            time_to_first_output_ns: None,
        }),
    )
    .await?;
    for (_, _, call, id) in &children {
        last = put_live(
            &writer,
            ALL_ROOT,
            Fact::EffectResult(EffectResult {
                call_id: call.clone(),
                output: Value::Inline(wired_output(&json!({"agent_id": id}))?),
                duration_ns: None,
                status: None,
                tool: Some(SPAWN.to_owned()),
                structured_result: None,
            }),
        )
        .await?;
    }
    put_live(
        &writer,
        ALL_ROOT,
        Fact::Marker(Marker::Status {
            turn: ROOT_TURN.to_owned(),
            status: TurnStatus::Finished {
                outcome: Outcome::Completed,
                last,
                result: raw(&json!({}))?,
                cost_usd: None,
            },
        }),
    )
    .await?;

    let mut pairs = vec![(ALL_ROOT.to_owned(), "codex")];
    for (state, family, call, id) in children {
        put_family_summary(memory, &state, Some(ALL_ROOT), family).await?;
        writer
            .bind(&state, &family_extract(family, listed))
            .map_err(|error| error.to_string())?;
        let of = ChildOf {
            agent_id: AgentId::new(id),
            parent: ALL_ROOT.to_owned(),
            call,
        };
        let turn = format!("turn-{family}");
        let started = facts::started(&of, &turn, raw(&json!({"instruction": family}))?)
            .map_err(|error| error.to_string())?;
        put_live(&writer, &state, facts::stored(started)).await?;

        put_live(
            &writer,
            &state,
            Fact::Decision(Decision::Backend(raw(&json!({"template": true}))?)),
        )
        .await?;
        let (decision, summary) = family_compaction(family);
        put_live(
            &writer,
            &state,
            Fact::Decision(Decision::Backend(raw(&decision)?)),
        )
        .await?;
        put_live(
            &writer,
            &state,
            Fact::ModelOut(ModelOut {
                turn: turn.clone(),
                response: Value::Inline(raw(&summary)?),
                content: None,
                duration_ns: None,
                attempt: None,
                replayed: false,
                time_to_first_event_ns: None,
                time_to_first_output_ns: None,
            }),
        )
        .await?;

        let submit_call = format!("call_submit_{family}");
        let send_call = format!("call_send_{family}");
        let uses = [
            (
                submit_call.clone(),
                SUBMIT,
                json!({"output": format!("{family}-ok")}),
            ),
            (
                send_call,
                SEND,
                json!({"agent_id": id, "message": format!("ping-{family}")}),
            ),
        ];
        put_live(
            &writer,
            &state,
            Fact::ModelOut(ModelOut {
                turn: turn.clone(),
                response: Value::Inline(raw(&family_called(family, &uses))?),
                content: None,
                duration_ns: None,
                attempt: None,
                replayed: false,
                time_to_first_event_ns: None,
                time_to_first_output_ns: None,
            }),
        )
        .await?;
        let child_last = put_live(
            &writer,
            &state,
            Fact::EffectResult(EffectResult {
                call_id: submit_call,
                output: Value::Inline(family_effect_output(
                    family,
                    SUBMIT,
                    &json!({"accepted": true}),
                )?),
                duration_ns: None,
                status: None,
                tool: Some(SUBMIT.to_owned()),
                structured_result: None,
            }),
        )
        .await?;
        put_live(
            &writer,
            &state,
            Fact::Marker(Marker::Status {
                turn,
                status: TurnStatus::Finished {
                    outcome: Outcome::Completed,
                    last: child_last,
                    result: raw(&json!({}))?,
                    cost_usd: None,
                },
            }),
        )
        .await?;
        pairs.push((state, family));
    }
    writer.ack().await.map_err(|error| error.to_string())?;
    Ok(pairs)
}

fn check_all_families_tree(tree: &facts::Tree, mode: &str) -> Result<(), String> {
    let mut outputs: Vec<String> = tree
        .children
        .iter()
        .filter_map(|child| child.output.as_str().map(str::to_owned))
        .collect();
    outputs.sort_unstable();
    let expected_outputs = ["antigravity-ok", "claude-ok", "codex-ok", "pi-ok"];
    if outputs != expected_outputs {
        return Err(format!(
            "{mode}: recovered outputs {outputs:?}, expected {expected_outputs:?}"
        ));
    }
    let mut sends: Vec<&str> = tree.sends.iter().map(|send| send.call.as_str()).collect();
    sends.sort_unstable();
    let expected_sends = [
        "call_send_antigravity",
        "call_send_claude",
        "call_send_codex",
        "call_send_pi",
    ];
    if sends != expected_sends {
        return Err(format!(
            "{mode}: recovered sends {sends:?}, expected {expected_sends:?}"
        ));
    }
    Ok(())
}

async fn run_all_families(listed: bool) -> Result<(), String> {
    let memory = Arc::new(MemoryGates::new());
    let pairs = write_all_families_tree(&memory, listed).await?;

    let bound_facts = claude_default_facts(&memory, listed);
    for (state, family) in &pairs {
        bound_facts
            .bind(state, &family_extract(family, listed))
            .map_err(|error| error.to_string())?;
    }
    let bound_tree = facts::rebuild(
        &*bound_facts,
        &*nanocode::gates::gate_children(&bound_facts).calls,
        None,
        ALL_ROOT,
        false,
    )
    .await
    .map_err(|error| format!("rebuild bound multi-family tree: {error}"))?;
    check_all_families_tree(&bound_tree, "bound")?;

    let family_facts = claude_default_facts(&memory, listed);
    for family in ALL_FAMILIES {
        family_facts.register_family(family, family_extract(family, listed));
    }
    let family_tree = facts::rebuild(
        &*family_facts,
        &*nanocode::gates::gate_children(&family_facts).calls,
        None,
        ALL_ROOT,
        false,
    )
    .await
    .map_err(|error| format!("rebuild family-resolved multi-family tree: {error}"))?;
    check_all_families_tree(&family_tree, "family")?;
    Ok(())
}

async fn run_family_overwrite_tool_table() -> Result<(), String> {
    let memory = Arc::new(MemoryGates::new());
    let pi_state = "mixed-overwrite-pi";
    let pi_writer = claude_default_facts(&memory, false);
    put_family_summary(&memory, pi_state, None, "pi").await?;
    pi_writer
        .bind(pi_state, &(Arc::new(PiExtract::new(Vec::new())) as Arc<dyn Extract>))
        .map_err(|error| error.to_string())?;
    put_live(
        &pi_writer,
        pi_state,
        Fact::Input(Input {
            turn: "pi-turn-1".to_owned(),
            kind: InputKind::Prompt,
            value: Value::Inline(raw(&json!({"instruction": "run tools"}))?),
            metadata: Value::Inline(raw(&json!({}))?),
            hand: None,
            first: None,
            session_id: None,
            item_id: None,
        }),
    )
    .await?;
    put_live(
        &pi_writer,
        pi_state,
        Fact::ModelOut(ModelOut {
            turn: "pi-turn-1".to_owned(),
            response: Value::Inline(raw(&family_called(
                "pi",
                &[
                    ("call_pi_read".to_owned(), "read", json!({"path": "a"})),
                    ("call_pi_bash".to_owned(), "bash", json!({"command": "true"})),
                ],
            ))?),
            content: None,
            duration_ns: None,
            attempt: None,
            replayed: false,
            time_to_first_event_ns: None,
            time_to_first_output_ns: None,
        }),
    )
    .await?;
    for (call_id, tool) in [("call_pi_read", "read"), ("call_pi_bash", "bash")] {
        put_live(
            &pi_writer,
            pi_state,
            Fact::EffectResult(EffectResult {
                call_id: call_id.to_owned(),
                output: Value::Inline(family_effect_output("pi", tool, &json!({"ok": true}))?),
                duration_ns: None,
                status: None,
                tool: Some(tool.to_owned()),
                structured_result: None,
            }),
        )
        .await?;
    }
    pi_writer.ack().await.map_err(|error| error.to_string())?;

    let pi_reader = claude_default_facts(&memory, false);
    pi_reader.register_family("pi", Arc::new(PiExtract::new(Vec::new())));
    let _ = pi_reader
        .log(pi_state)
        .task()
        .await
        .map_err(|error| format!("initial Pi task open: {error}"))?;
    pi_reader.register_family(
        "pi",
        Arc::new(PiExtract::new(vec!["exec".to_owned(), "wait".to_owned()])),
    );
    let pi_replayed = pi_reader
        .scoped(pi_state, false)
        .replay()
        .await
        .map_err(|error| format!("post-overwrite Pi replay: {error}"))?;
    let pi_intents: Vec<&str> = pi_replayed
        .facts
        .iter()
        .filter_map(|(_, fact)| match fact {
            Fact::Intent(intent) => Some(intent.tool.as_str()),
            _ => None,
        })
        .collect();
    if pi_intents != ["read", "bash"] {
        return Err(format!(
            "post-overwrite Pi decoded intents {pi_intents:?}, expected [read, bash]"
        ));
    }
    let pi_response = pi_replayed
        .facts
        .iter()
        .find_map(|(_, fact)| match fact {
            Fact::ModelOut(ModelOut {
                response: Value::Inline(response),
                ..
            }) => Some(response.as_ref()),
            _ => None,
        })
        .ok_or("post-overwrite Pi replay missing ModelOut")?;
    let pi_names: Vec<String> = nanocode::gates::gate_children(&pi_reader)
        .calls
        .uses_for(pi_state, pi_response)
        .map_err(|error| format!("post-overwrite Pi uses_for: {error}"))?
        .into_iter()
        .map(|used| used.tool)
        .collect();
    if pi_names != ["read", "bash"] {
        return Err(format!(
            "post-overwrite Pi decoded tools {pi_names:?}, expected [read, bash]"
        ));
    }

    let claude_state = "mixed-overwrite-claude";
    let claude_tools_a = vec![
        "exec".to_owned(),
        "wait".to_owned(),
        "Alpha".to_owned(),
        "Beta".to_owned(),
    ];
    let claude_tools_b = vec!["exec".to_owned(), "wait".to_owned(), "Gamma".to_owned()];
    let claude_writer = Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(&memory) as Arc<dyn GateStore>,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: AtRisk { max: None },
            seen: Window::Turns(SEEN_TURNS),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(CodexExtract::new(false, Vec::new())),
        tools: Arc::new(LiveEffects),
        workspace: None,
    }));
    put_family_summary(&memory, claude_state, None, "claude").await?;
    claude_writer
        .bind(
            claude_state,
            &(Arc::new(ClaudeExtract::new(claude_tools_a.clone())) as Arc<dyn Extract>),
        )
        .map_err(|error| error.to_string())?;
    put_live(
        &claude_writer,
        claude_state,
        Fact::Input(Input {
            turn: "claude-turn-1".to_owned(),
            kind: InputKind::Prompt,
            value: Value::Inline(raw(&json!({"instruction": "call alpha beta"}))?),
            metadata: Value::Inline(raw(&json!({}))?),
            hand: None,
            first: None,
            session_id: None,
            item_id: None,
        }),
    )
    .await?;
    put_live(
        &claude_writer,
        claude_state,
        Fact::ModelOut(ModelOut {
            turn: "claude-turn-1".to_owned(),
            response: Value::Inline(raw(&family_called(
                "claude",
                &[
                    ("call_alpha".to_owned(), "Alpha", json!({})),
                    ("call_beta".to_owned(), "Beta", json!({})),
                ],
            ))?),
            content: None,
            duration_ns: None,
            attempt: None,
            replayed: false,
            time_to_first_event_ns: None,
            time_to_first_output_ns: None,
        }),
    )
    .await?;
    for (call_id, tool) in [("call_alpha", "Alpha"), ("call_beta", "Beta")] {
        put_live(
            &claude_writer,
            claude_state,
            Fact::EffectResult(EffectResult {
                call_id: call_id.to_owned(),
                output: Value::Inline(wired_output(&json!({"ok": true}))?),
                duration_ns: None,
                status: None,
                tool: Some(tool.to_owned()),
                structured_result: None,
            }),
        )
        .await?;
    }
    claude_writer.ack().await.map_err(|error| error.to_string())?;

    let claude_reader = Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(&memory) as Arc<dyn GateStore>,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: AtRisk { max: None },
            seen: Window::Turns(SEEN_TURNS),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(CodexExtract::new(false, Vec::new())),
        tools: Arc::new(LiveEffects),
        workspace: None,
    }));
    claude_reader.register_family("claude", Arc::new(ClaudeExtract::new(claude_tools_a)));
    let _ = claude_reader
        .log(claude_state)
        .task()
        .await
        .map_err(|error| format!("initial Claude task open: {error}"))?;
    claude_reader.register_family("claude", Arc::new(ClaudeExtract::new(claude_tools_b)));
    let claude_replayed = claude_reader
        .scoped(claude_state, false)
        .replay()
        .await
        .map_err(|error| format!("post-overwrite Claude replay: {error}"))?;
    let claude_intents: Vec<&str> = claude_replayed
        .facts
        .iter()
        .filter_map(|(_, fact)| match fact {
            Fact::Intent(intent) => Some(intent.tool.as_str()),
            _ => None,
        })
        .collect();
    if claude_intents != ["Alpha", "Beta"] {
        return Err(format!(
            "post-overwrite Claude decoded intents {claude_intents:?}, expected [Alpha, Beta]"
        ));
    }
    let claude_response = claude_replayed
        .facts
        .iter()
        .find_map(|(_, fact)| match fact {
            Fact::ModelOut(ModelOut {
                response: Value::Inline(response),
                ..
            }) => Some(response.as_ref()),
            _ => None,
        })
        .ok_or("post-overwrite Claude replay missing ModelOut")?;
    let claude_names: Vec<String> = nanocode::gates::gate_children(&claude_reader)
        .calls
        .uses_for(claude_state, claude_response)
        .map_err(|error| format!("post-overwrite Claude uses_for: {error}"))?
        .into_iter()
        .map(|used| used.tool)
        .collect();
    if claude_names != ["Alpha", "Beta"] {
        return Err(format!(
            "post-overwrite Claude decoded tools {claude_names:?}, expected [Alpha, Beta]"
        ));
    }
    Ok(())
}

struct PausedGateStore {
    inner: Arc<MemoryGates>,
    target: String,
    paused: AtomicBool,
    entered: nanocode_sync::Slot<nanocode_sync::oneshot::Sender<()>>,
    release: nanocode_sync::Slot<nanocode_sync::oneshot::Receiver<()>>,
}

impl GateStore for PausedGateStore {
    fn keeps_records(&self) -> bool {
        self.inner.keeps_records()
    }

    fn put_record<'a>(
        &'a self,
        session: &'a Session,
        body: &'a [u8],
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.inner.put_record(session, body)
    }

    fn records(&self) -> StoreFuture<'_, Result<Vec<(String, Vec<u8>)>, StoreError>> {
        self.inner.records()
    }

    fn keeps_snapshots(&self) -> bool {
        self.inner.keeps_snapshots()
    }

    fn reads_snapshots(&self) -> bool {
        self.inner.reads_snapshots()
    }

    fn put_snapshot<'a>(
        &'a self,
        session: &'a Session,
        body: &'a [u8],
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.inner.put_snapshot(session, body)
    }

    fn snapshot<'a>(
        &'a self,
        session: &'a Session,
    ) -> StoreFuture<'a, Result<Option<Vec<u8>>, StoreError>> {
        self.inner.snapshot(session)
    }

    fn put_snapshot_rows<'a>(
        &'a self,
        session: &'a Session,
        write: SnapshotRows<'a>,
    ) -> StoreFuture<'a, Result<bool, StoreError>> {
        self.inner.put_snapshot_rows(session, write)
    }

    fn snapshot_rows<'a>(
        &'a self,
        session: &'a Session,
        sink: &'a mut dyn SnapshotSink,
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.inner.snapshot_rows(session, sink)
    }

    fn snapshot_rows_and_tip<'a>(
        &'a self,
        session: &'a Session,
        sink: &'a mut dyn SnapshotSink,
    ) -> StoreFuture<'a, Result<Option<Tip>, StoreError>> {
        self.inner.snapshot_rows_and_tip(session, sink)
    }

    fn open_live<'a>(
        &'a self,
        session: &'a Session,
        snapshot: &'a mut dyn SnapshotSink,
        live: &'a mut dyn LiveSink,
    ) -> StoreFuture<'a, Result<OpenedLive, StoreError>> {
        Box::pin(async move {
            if session.id() == self.target && !self.paused.swap(true, Ordering::AcqRel) {
                if let Some(entered) = self.entered.take() {
                    let _ = entered.send(());
                }
                if let Some(release) = self.release.take() {
                    let _ = release.await;
                }
            }
            self.inner.open_live(session, snapshot, live).await
        })
    }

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
        self.inner.append(session, head, gate)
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

async fn run_concurrent_replay_and_bind() -> Result<(), String> {
    let memory = Arc::new(MemoryGates::new());
    let state = "mixed-race-claude";
    let seed_writer = claude_default_facts(&memory, false);
    put_family_summary(&memory, state, None, "claude").await?;
    seed_writer
        .bind(
            state,
            &(Arc::new(ClaudeExtract::new(Vec::new())) as Arc<dyn Extract>),
        )
        .map_err(|error| error.to_string())?;
    put_live(
        &seed_writer,
        state,
        Fact::Input(Input {
            turn: "race-turn-1".to_owned(),
            kind: InputKind::Prompt,
            value: Value::Inline(raw(&json!({"instruction": "seed"}))?),
            metadata: Value::Inline(raw(&json!({}))?),
            hand: None,
            first: None,
            session_id: None,
            item_id: None,
        }),
    )
    .await?;
    seed_writer.ack().await.map_err(|error| error.to_string())?;

    let (entered_tx, entered_rx) = nanocode_sync::oneshot::channel();
    let (release_tx, release_rx) = nanocode_sync::oneshot::channel();
    let paused = Arc::new(PausedGateStore {
        inner: Arc::clone(&memory),
        target: state.to_owned(),
        paused: AtomicBool::new(false),
        entered: nanocode_sync::Slot::new(Some(entered_tx)),
        release: nanocode_sync::Slot::new(Some(release_rx)),
    });
    let facts = Arc::new(GateFacts::new(GateConfig {
        store: paused as Arc<dyn GateStore>,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: AtRisk { max: None },
            seen: Window::Turns(SEEN_TURNS),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(CodexExtract::new(false, Vec::new())),
        tools: Arc::new(LiveEffects),
        workspace: None,
    }));
    let extract_a: Arc<dyn Extract> = Arc::new(ClaudeExtract::new(Vec::new()));
    let extract_b: Arc<dyn Extract> =
        Arc::new(ClaudeExtract::new(vec!["exec".to_owned(), "wait".to_owned()]));
    facts.register_family("claude", Arc::clone(&extract_a));

    let facts_replay = Arc::clone(&facts);
    let facts_bind = Arc::clone(&facts);
    let bind_extract = Arc::clone(&extract_b);
    let (replay_res, bind_res) = nanocode_sync::future::join(
        async move { facts_replay.scoped(state, false).replay().await },
        async move {
            let _ = entered_rx.await;
            let bound = facts_bind.bind(state, &bind_extract);
            let _ = release_tx.send(());
            bound
        },
    )
    .await;
    replay_res.map_err(|error| format!("concurrent replay failed: {error}"))?;
    bind_res.map_err(|error| format!("concurrent bind failed: {error}"))?;

    put_live(
        &facts,
        state,
        Fact::ModelOut(ModelOut {
            turn: "race-turn-1".to_owned(),
            response: Value::Inline(raw(&family_called(
                "claude",
                &[("call_exec_1".to_owned(), "exec", json!({"code": "1"}))],
            ))?),
            content: None,
            duration_ns: None,
            attempt: None,
            replayed: false,
            time_to_first_event_ns: None,
            time_to_first_output_ns: None,
        }),
    )
    .await?;
    facts.ack().await.map_err(|error| format!("post-race ack: {error}"))?;

    let verify = Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(&memory) as Arc<dyn GateStore>,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: AtRisk { max: None },
            seen: Window::Turns(SEEN_TURNS),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::clone(&extract_b),
        tools: Arc::new(LiveEffects),
        workspace: None,
    }));
    let replayed = verify
        .scoped(state, false)
        .replay()
        .await
        .map_err(|error| format!("post-race reopen replay: {error}"))?;
    let response = replayed
        .facts
        .iter()
        .find_map(|(_, fact)| match fact {
            Fact::ModelOut(ModelOut {
                response: Value::Inline(response),
                ..
            }) => Some(response.as_ref()),
            _ => None,
        })
        .ok_or("post-race reopen replay missing ModelOut")?;
    let names: Vec<String> = nanocode::gates::gate_children(&verify)
        .calls
        .uses_for(state, response)
        .map_err(|error| format!("post-race uses_for: {error}"))?
        .into_iter()
        .map(|used| used.tool)
        .collect();
    if names != ["exec"] {
        return Err(format!(
            "post-race reopen decoded tools {names:?}, expected [exec]"
        ));
    }

    let detached_facts = Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(&memory) as Arc<dyn GateStore>,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: AtRisk { max: None },
            seen: Window::Turns(SEEN_TURNS),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(CodexExtract::new(false, Vec::new())),
        tools: Arc::new(LiveEffects),
        workspace: None,
    }));
    detached_facts.register_family("claude", Arc::clone(&extract_a));
    let detached = detached_facts.log(state);
    let _ = detached
        .replay()
        .await
        .map_err(|error| format!("detached pre-replace replay: {error}"))?;
    nanocode_gates::sim::contend_log_update_once();
    detached_facts
        .bind(state, &extract_b)
        .map_err(|error| format!("replace detached log under CAS contention: {error}"))?;
    detached
        .sync()
        .await
        .map_err(|error| format!("sync on replaced log failed: {error}"))?;
    let acked = detached
        .ack()
        .await
        .map_err(|error| format!("ack on replaced log failed: {error}"))?;
    if acked.is_some() {
        return Err("replaced GateFactLog reported committed ack".to_owned());
    }
    let write_attempt = detached
        .append_at_tip(Box::new(|_replay, sink| {
            sink.append(Fact::Input(Input {
                turn: "detached-turn".to_owned(),
                kind: InputKind::Prompt,
                value: Value::Inline(serde_json::value::RawValue::from_string(
                    "{}".to_owned(),
                ).expect("empty json object")),
                metadata: Value::Inline(serde_json::value::RawValue::from_string(
                    "{}".to_owned(),
                ).expect("empty json object")),
                hand: None,
                first: None,
                session_id: None,
                item_id: None,
            }))
        }))
        .await;
    if write_attempt.is_ok() {
        return Err("detached replaced GateFactLog accepted a write".to_owned());
    }
    let _ = detached_facts
        .scoped(state, false)
        .replay()
        .await
        .map_err(|error| format!("replay after contended bind: {error}"))?;
    put_live(
        &detached_facts,
        state,
        Fact::Input(Input {
            turn: "post-contended-turn".to_owned(),
            kind: InputKind::Prompt,
            value: Value::Inline(raw(&json!({"instruction": "after contended bind"}))?),
            metadata: Value::Inline(raw(&json!({}))?),
            hand: None,
            first: None,
            session_id: None,
            item_id: None,
        }),
    )
    .await?;
    detached_facts
        .ack()
        .await
        .map_err(|error| format!("ack after contended bind: {error}"))?;
    Ok(())
}

pub(super) fn scenario(run: &mut Run, plan: &Plan) -> Result<(), String> {
    let clock = Clock::new();
    let memory = Arc::new(MemoryGates::new());
    finished(
        "mixed Codex/Claude runtime with Claude default extractor",
        crate::host::entered(run.seed, &clock, || {
            epoch(run.seed, &clock, run_live_mixed_first(&memory))
        }),
    )?;
    finished(
        "reopening mixed Codex/Claude runtime with Claude default extractor",
        crate::host::entered(run.seed, &clock, || {
            epoch(run.seed, &clock, run_live_mixed_reopen(&memory))
        }),
    )?;
    finished(
        "pre-runtime history/typed_history/described before Nanocode::open_session",
        crate::host::entered(run.seed, &clock, || {
            epoch(run.seed, &clock, run_preread_then_open(&memory, false))
        }),
    )?;
    finished(
        "pre-runtime answers_after/gate_children rebuild before Nanocode::open_session",
        crate::host::entered(run.seed, &clock, || {
            epoch(run.seed, &clock, run_preread_then_open(&memory, true))
        }),
    )?;
    finished(
        "multi-family gate_children replay across Codex, Antigravity, Pi and Claude",
        crate::host::entered(run.seed, &clock, || {
            epoch(run.seed, &clock, run_all_families(plan.listed))
        }),
    )?;
    finished(
        "overwriting registered family extractor preserves opened log tool table",
        crate::host::entered(run.seed, &clock, || {
            epoch(run.seed, &clock, run_family_overwrite_tool_table())
        }),
    )?;
    finished(
        "concurrent replay and bind pins one extractor and blocks detached writes",
        crate::host::entered(run.seed, &clock, || {
            epoch(run.seed, &clock, run_concurrent_replay_and_bind())
        }),
    )?;
    run.cover("subagents_mixed_family_extract");
    Ok(())
}
