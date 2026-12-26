use super::*;
use crate::{PiExtract, PiHarness};
use nanocode_agent::{GateTurns, PromptRequest, TurnControl, TurnLog, TurnState};
use nanocode_agent_core::backend::{BackendRuntime, CrossHarnessOnly, DurableTurns};
use nanocode_durability::StoreFuture;
use nanocode_durability::facts::{RewindError, commit_fact};
use nanocode_executor::Builder;
use nanocode_gatelog::{
    ChunkKey, ChunkSink, Codec, Encoded, GateError, GateStore, Head, LiveSink, MemoryGates,
    Session, ThinkingRetention, Tip,
};
use nanocode_gates::{GateConfig, GateFactLog, Policy, SharedGates, Tools, Window};
use nanocode_http::StatusCode;
use nanocode_http::layer::{BoxFuture, Error, Request, Response};
use nanocode_sync::{FutureExt, Slot, stream};
use nanocode_tool_contracts::{Tool, ToolCallFuture, ToolOutput, ToolResult};
use nanocode_tool_host::effects::EffectClass;

fn run(test: impl Future<Output = ()>) {
    Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(test);
}

struct Script<F>(F);

impl<F: Fn(&Value) -> Option<String> + Send + Sync> Sender for Script<F> {
    fn send(&self, request: Request) -> BoxFuture<'_, std::result::Result<Response, Error>> {
        Box::pin(async move {
            let body = serde_json::from_slice(request.body.as_bytes().unwrap()).unwrap();
            let Some(reply) = (self.0)(&body) else {
                return std::future::pending().await;
            };
            Ok(Response::new(
                StatusCode::OK,
                Default::default(),
                Box::pin(stream::iter([Ok(reply.into_bytes())])),
            ))
        })
    }
}

fn answer(text: &str) -> String {
    let delta = json!({"type":"response.output_text.delta","delta":text});
    let end = json!({"type":"response.completed","response":{"status":"completed"}});
    format!("data: {delta}\n\ndata: {end}\n\n")
}

fn summary(body: &Value) -> bool {
    body["input"][0]["content"] == SUMMARIZATION_SYSTEM_PROMPT
}

fn config(reply: impl Fn(&Value) -> Option<String> + Send + Sync + 'static) -> DriverConfig {
    let model = PiHarness::selection("gpt-6.2");
    DriverConfig {
        transient: false,
        session_id: "session".into(),
        lineage: Lineage::root("session"),
        events: AgentEventPublisher::channel("session").0,
        workspace: PathBuf::from("/workspace"),
        handle: AgentHandle::new("session", model.clone(), Arc::new(CrossHarnessOnly)),
        model,
        thinking: Thinking::Low,
        max_output_tokens: None,
        context_window: None,
        auto_compact_window: Some(DEFAULT_RESERVE_TOKENS + DEFAULT_KEEP_RECENT_TOKENS),
        headless: true,
        deadline: None,
        append_system_prompt: None,
        context_files: Vec::new(),
        anthropic: None,
        anthropic_sender: None,
        openai: Some(OpenAiEndpoint::default()),
        google: None,
        google_sender: None,
        provider_override: None,
        sender: Some(Arc::new(Script(reply))),
        runtime: ToolRuntime::new("/workspace", vec![], session_context()),
        durable: None,
        fact_log: None,
        initial_fold: None,
        initial_messages: Vec::new(),
        initial_completed: None,
        initial_template: None,
        cache_retention: CacheRetention::None,
        initial_last_request_unix_ms: 0,
        initial_steps: Default::default(),
        initial_last_input_tokens: 0,
        initial_last_est_tokens: 0,
        session_context: session_context(),
    }
}

fn session_context() -> Arc<nanocode_home::SessionContext> {
    Arc::new(nanocode_home::SessionContext::new(
        PathBuf::from("/workspace"),
        nanocode_home::SessionSettings::default(),
        Vec::new(),
        nanocode_home::SessionShell::Disabled,
        None,
    ))
}

struct NoTools;

impl Tools for NoTools {
    fn effect(&self, _: &str) -> EffectClass {
        EffectClass::None
    }
}

fn gates(store: SharedGates) -> Arc<GateFactLog> {
    let config = GateConfig {
        store,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(1),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(PiExtract::new(vec!["probe".into()])),
        tools: Arc::new(NoTools),
        workspace: None,
    };
    Arc::new(GateFactLog::new(Arc::new(config), Session::new("session")))
}

async fn new_format(log: &GateFactLog) -> Folded<PiFold> {
    let folded = fold_facts::<PiFold>(log).await.unwrap();
    if folded.seq() == 0 {
        commit_fact(
            log,
            folded,
            Fact::Decision(Decision::Id {
                id: PI_TOOL_LOG_FORMAT.to_owned(),
            }),
        )
        .await
        .unwrap()
        .0
    } else {
        folded
    }
}

async fn open(cfg: DriverConfig, log: Arc<GateFactLog>) -> (Agent, GateTurns) {
    let (_, agent, turns) = open_driver(cfg, log).await;
    (agent, turns)
}

async fn open_driver(mut cfg: DriverConfig, log: Arc<GateFactLog>) -> (Driver, Agent, GateTurns) {
    let folded = new_format(&log).await;
    let turns = GateTurns::open(log.clone(), "session")
        .await
        .unwrap()
        .acknowledging(true);
    cfg.initial_messages = folded.state().messages.clone();
    cfg.initial_template = folded.state().template.clone();
    cfg.initial_fold = Some(folded);
    cfg.fact_log = Some(log);
    let (runtime, _) = BackendRuntime::new("session");
    cfg.events = runtime.events();
    let driver = Driver::new(cfg);
    let agent = runtime
        .bind(driver.clone())
        .with_durable_turns(Arc::new(turns.clone()));
    (driver, agent, turns)
}

async fn interrupted(stop: &str, outputs: u32, nudges: u32) -> Arc<GateFactLog> {
    let store = Arc::new(MemoryGates::new());
    let log = gates(store.clone());
    new_format(&log).await;
    let turns = GateTurns::open(log.clone(), "session")
        .await
        .unwrap()
        .acknowledging(true);
    turns.begin("id".into(), "question".into()).await.unwrap();
    let response = json!({
        "content":[{"type":"text","text":"first part"}],
        "usage":PiUsage::default(), "stop_reason":stop,
        "provider":if stop == "pause_turn" {"anthropic"} else {"open_ai"}
    });
    let mut facts = vec![
        Fact::Decision(Decision::Backend(PiDecision::TurnStarted {
            request_id: "id".into(),
            prompt: vec![PiContent::Text {
                text: "question".into(),
            }],
            steers: vec![],
        })),
        Fact::Decision(Decision::Backend(PiDecision::Template(
            PiPinnedTemplate::default(),
        ))),
    ];
    for index in 0..outputs {
        facts.push(Fact::ModelOut(ModelOut {
            turn: "id".into(),
            response: serde_json::value::to_raw_value(&response).unwrap(),
            content: None,
            duration_ns: None,
            attempt: None,
            time_to_first_event_ns: None,
            time_to_first_output_ns: None,
            replayed: false,
        }));
        if index < nudges {
            facts.push(Fact::Decision(Decision::Backend(PiDecision::UserMessage {
                content: vec![PiContent::Text {
                    text: OUTPUT_CONTINUATION_PROMPT.into(),
                }],
            })));
        }
    }
    fold_facts::<PiFold>(&*log)
        .await
        .unwrap()
        .commit_batch(&*log, facts, None)
        .await
        .unwrap();
    log.ack().await.unwrap();
    gates(Arc::new(store.copied()))
}

#[test]
fn restart_only_finishes_a_confirmed_answer() {
    run(async {
        for stop in ["incomplete", "max_tokens", "pause_turn", "completed"] {
            let log = interrupted(stop, 1, 0).await;
            let cfg = config(move |body| {
                assert_ne!(stop, "completed");
                let input = body["input"].to_string();
                assert!(input.contains("first part"));
                assert_eq!(
                    input.contains(OUTPUT_CONTINUATION_PROMPT),
                    stop != "pause_turn"
                );
                Some(answer("rest"))
            });
            let (agent, _) = open(cfg, log).await;
            let turn = agent
                .prompt(PromptRequest::new("question").request_id("id"))
                .await
                .unwrap();
            let expected = if stop == "completed" {
                "first part"
            } else {
                "rest"
            };
            assert_eq!(turn.await.unwrap().final_message, expected, "{stop}");
        }
    });
}

async fn resume_with_instructions(
    cfg: DriverConfig,
    edit: &str,
    outputs: u32,
    nudges: u32,
) -> Result<TurnResult> {
    let (agent, turns) = open(cfg, interrupted("incomplete", outputs, nudges).await).await;
    assert_eq!(turns.interrupted().await.unwrap().len(), 1);
    agent.append_developer_message(edit).await.unwrap();
    agent
        .prompt(PromptRequest::new("question").request_id("id"))
        .await
        .unwrap()
        .await
}

#[test]
fn instructions_on_restart_preserve_exactly_one_continuation() {
    run(async {
        for recorded in [0, 1] {
            let cfg = config(|body| {
                let input = body["input"].as_array().unwrap();
                for expected in ["question", "new instructions", OUTPUT_CONTINUATION_PROMPT] {
                    assert_eq!(
                        input
                            .iter()
                            .filter(|item| item["role"] == "user"
                                && item["content"][0]["text"] == expected)
                            .count(),
                        1,
                        "{expected}"
                    );
                }
                Some(answer("rest"))
            });
            let resumed = resume_with_instructions(cfg, "new instructions", 1, recorded)
                .await
                .unwrap();
            assert_eq!(resumed.final_message, "rest");
        }
    });
}

#[test]
fn instructions_on_restart_cannot_reset_an_exhausted_budget() {
    run(async {
        for edit in ["new instructions", OUTPUT_CONTINUATION_PROMPT] {
            let cfg = config(|_| panic!("fifth call after three continuations"));
            let result = resume_with_instructions(cfg, edit, 4, 3).await;
            assert!(
                matches!(result, Err(NanocodeError::InvalidRequest(reason)) if reason.contains("truncated"))
            );
        }
    });
}

#[test]
fn shutdown_after_cancel_leaves_no_work_on_cold_reopen() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let started = Arc::new(Signal::new());
        let sender = started.clone();
        let cfg = config(move |_| {
            sender.fire();
            None
        });
        let (agent, turns) = open(cfg, gates(store.clone())).await;
        let request = || PromptRequest::new("question").request_id("id");
        let turn = agent.prompt(request()).await.unwrap();
        started.wait().await;
        turn.cancel().await.unwrap();
        agent.shutdown().await.unwrap();
        assert!(matches!(turn.await, Err(NanocodeError::TurnCancelled)));

        let cfg = config(|_| panic!("cancelled work restarted"));
        let (cold, reopened) = open(cfg, gates(Arc::new(store.copied()))).await;
        for log in [turns.log(), reopened.log()] {
            assert_eq!(
                log.turn("id").await.unwrap().unwrap().state,
                TurnState::Cancelled
            );
            assert!(log.pending().await.unwrap().is_empty());
        }
        assert!(cold.prompt(request()).await.is_err());
    });
}

fn large() -> String {
    "x".repeat(usize::try_from(DEFAULT_KEEP_RECENT_TOKENS).unwrap() * 4)
}

fn history() -> Vec<PiMessage> {
    vec![
        PiMessage::user_text("old"),
        PiMessage::Assistant {
            content: vec![PiContent::Text { text: large() }],
            model: None,
            provider: None,
        },
        PiMessage::user_text("recent"),
        PiMessage::user_text("edit"),
    ]
}

#[test]
fn cancel_drops_pending_and_late_overflow_summaries() {
    run(async {
        for (late, split) in [(false, false), (true, false), (true, true)] {
            let started = Arc::new(Signal::new());
            let sender = started.clone();
            let control = Arc::new(Slot::<TurnControl>::default());
            let stop = control.clone();
            let mut cfg = config(move |body| {
                if !summary(body) {
                    let input = body["input"].as_array().unwrap();
                    if input.last().unwrap()["content"][0]["text"] != "next" {
                        return Some(answer("ready"));
                    }
                    return Some(
                        "data: {\"type\":\"error\",\"message\":\"context_length_exceeded\"}\n\n"
                            .into(),
                    );
                }
                assert!(!sender.is_fired(), "prefix summary after cancellation");
                sender.fire();
                stop.take().map(|turn| {
                    turn.cancel().now_or_never().unwrap().unwrap();
                    answer("too late")
                })
            });
            cfg.auto_compact_window = None;
            let store = Arc::new(MemoryGates::new());
            let log = gates(store.clone());
            let (agent, _) = open(cfg, log.clone()).await;
            let prompts = if split {
                ["old".into(), large()]
            } else {
                [large(), "recent".into()]
            };
            for prompt in prompts {
                agent.prompt(prompt).await.unwrap().await.unwrap();
            }
            let mut expected = fold_facts::<PiFold>(&*log)
                .await
                .unwrap()
                .state()
                .messages
                .clone();
            expected.push(PiMessage::user_text("next"));
            let turn = agent.prompt("next").await.unwrap();
            if late {
                control.put(turn.control());
            } else {
                started.wait().await;
                turn.cancel().await.unwrap();
            }
            assert!(matches!(turn.await, Err(NanocodeError::TurnCancelled)));
            let cold = gates(Arc::new(store.copied()));
            let folded = fold_facts::<PiFold>(&*cold).await.unwrap();
            assert_eq!(folded.state().messages, expected);
        }
    });
}

#[test]
fn automatic_and_manual_summaries_are_not_answers() {
    run(async {
        for manual in [false, true] {
            let mut cfg =
                config(|body| Some(answer(if summary(body) { "private" } else { "public" })));
            cfg.initial_messages = history();
            let (runtime, mut events) = BackendRuntime::new("session");
            cfg.events = runtime.events();
            let driver = Driver::new(cfg);
            let agent = runtime.bind(driver.clone());
            if manual {
                agent.compact().await.unwrap();
            } else {
                let turn = agent.prompt("next").await.unwrap();
                assert_eq!(turn.await.unwrap().final_message, "public");
            }
            assert_eq!(
                extract_previous_summary(&driver.inner.history.get().messages()[0]).as_deref(),
                Some("private")
            );
            let mut deltas = std::iter::from_fn(|| events.try_recv())
                .filter(|e| e.kind == AgentEventKind::AssistantDelta)
                .map(|e| serde_json::from_str::<Value>(e.payload.get()).unwrap());
            if !manual {
                assert_eq!(deltas.next().unwrap()["delta"], "public");
            }
            assert!(deltas.next().is_none());
        }
    });
}

#[derive(Default)]
struct HeldTool {
    started: Signal,
    release: Signal,
}

impl Tool for HeldTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::function("probe", "probe", json!({"type":"object"}))
    }

    fn execute<'a, 'b, 'c>(
        &'a self,
        _: ToolInput,
        _: ToolContext<'b>,
    ) -> ToolCallFuture<'c, ToolResult>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        Box::pin(async move {
            self.started.fire();
            self.release.wait().await;
            Ok(ToolOutput::text(large()))
        })
    }
}

fn tool_calls(ids: &[&str]) -> String {
    let calls: Vec<_> = ids
        .iter()
        .map(|id| {
            json!({
                "type":"function_call","call_id":id,"name":"probe","arguments":"{}","status":"completed"
            })
        })
        .collect();
    let end = json!({
        "type":"response.completed","response":{"status":"completed","output":calls}
    });
    format!("data: {end}\n\n")
}

#[test]
fn compaction_keeps_calls_paired_across_a_developer_edit() {
    run(async {
        let tool = Arc::new(HeldTool::default());
        let mut cfg = config(|body| {
            if summary(body) {
                return Some(answer("condensed"));
            }
            let input = body["input"].as_array().unwrap();
            if input
                .iter()
                .any(|item| item["type"] == "function_call_output")
            {
                let history = body["input"].to_string();
                assert!(history.contains("condensed"));
                assert!(history.contains("edit during tool"));
                for id in ["first", "second"] {
                    let pair: Vec<_> = input
                        .iter()
                        .filter(|i| i["call_id"] == id)
                        .map(|i| &i["type"])
                        .collect();
                    assert_eq!(pair, ["function_call", "function_call_output"]);
                }
                return Some(answer("done"));
            }
            Some(tool_calls(&["first", "second"]))
        });
        cfg.context_window = Some(3 * DEFAULT_KEEP_RECENT_TOKENS);
        cfg.runtime = ToolRuntime::new("/workspace", vec![tool.clone()], session_context());
        let agent = BackendRuntime::new("session").0.bind(Driver::new(cfg));
        let turn = agent.prompt(large()).await.unwrap();
        tool.started.wait().await;
        agent
            .append_developer_message("edit during tool")
            .await
            .unwrap();
        tool.release.fire();
        assert_eq!(turn.await.unwrap().final_message, "done");
    });
}

#[derive(Default)]
struct CountedTool(std::sync::atomic::AtomicUsize);

impl Tool for CountedTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::function("probe", "probe", json!({"type":"object"}))
    }

    fn execute<'a, 'b, 'c>(
        &'a self,
        _: ToolInput,
        _: ToolContext<'b>,
    ) -> ToolCallFuture<'c, ToolResult>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        self.0.fetch_add(1, Ordering::Relaxed);
        Box::pin(async { Ok(ToolOutput::text("ok")) })
    }
}

#[test]
fn a_turn_runs_more_than_256_tool_rounds() {
    run(async {
        let rounds = 257;
        let tool = Arc::new(CountedTool::default());
        let mut cfg = config(move |body| {
            let results = body["input"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|item| item["type"] == "function_call_output")
                .count();
            Some(if results < rounds {
                tool_calls(&[&format!("call-{results}")])
            } else {
                answer("done")
            })
        });
        cfg.auto_compact_window = None;
        cfg.runtime = ToolRuntime::new("/workspace", vec![tool.clone()], session_context());
        let (agent, _) = open(cfg, gates(Arc::new(MemoryGates::new()))).await;
        let turn = agent.prompt("question").await.unwrap();
        assert_eq!(turn.await.unwrap().final_message, "done");
        assert_eq!(tool.0.load(Ordering::Relaxed), rounds);
    });
}

fn anthropic_reply(blocks: &[Value], stop: &str) -> String {
    let mut events = String::new();
    for (index, block) in blocks.iter().enumerate() {
        let start = json!({"type":"content_block_start","index":index,"content_block":block});
        events.push_str(&format!("data: {start}\n\n"));
    }
    let end = json!({"type":"message_delta","delta":{"stop_reason":stop}});
    format!("{events}data: {end}\n\n")
}

fn check_anthropic_results(body: &Value) {
    let messages = body["messages"].as_array().unwrap();
    let user = &messages[2];
    assert_eq!(user["role"], "user");
    let blocks = user["content"].as_array().unwrap();
    let types: Vec<_> = blocks.iter().map(|b| &b["type"]).collect();
    assert_eq!(types, ["tool_result", "tool_result", "text"]);
    assert_eq!(blocks[0]["tool_use_id"], "first");
    assert_eq!(blocks[1]["tool_use_id"], "second");
    assert_eq!(blocks[2]["text"], "edit during tool");
}

#[test]
fn anthropic_keeps_edits_after_all_serial_results_live_and_on_replay() {
    run(async {
        for compact in [false, true] {
            let store = Arc::new(MemoryGates::new());
            let tool = Arc::new(HeldTool::default());
            let mut cfg = config(move |body| {
                let messages = body["messages"].as_array().unwrap();
                let text = if body["system"][0]["text"] == SUMMARIZATION_SYSTEM_PROMPT {
                    assert!(compact);
                    "condensed"
                } else if messages.len() == 1 {
                    let calls = ["first", "second"]
                        .map(|id| json!({"type":"tool_use","id":id,"name":"probe","input":{}}));
                    return Some(anthropic_reply(&calls, "tool_use"));
                } else {
                    assert_eq!(messages[0].to_string().contains("condensed"), compact);
                    check_anthropic_results(body);
                    "done"
                };
                Some(anthropic_reply(
                    &[json!({"type":"text","text":text})],
                    "end_turn",
                ))
            });
            cfg.model = PiHarness::selection("claude-opus-5-5");
            cfg.anthropic = Some(AnthropicEndpoint::default());
            if compact {
                cfg.context_window = Some(3 * DEFAULT_KEEP_RECENT_TOKENS);
            } else {
                cfg.auto_compact_window = None;
            }
            cfg.runtime = ToolRuntime::new("/workspace", vec![tool.clone()], session_context());
            let (agent, _) = open(cfg, gates(store.clone())).await;
            let turn = agent.prompt(large()).await.unwrap();
            tool.started.wait().await;
            agent
                .append_developer_message("edit during tool")
                .await
                .unwrap();
            tool.release.fire();
            assert_eq!(turn.await.unwrap().final_message, "done");
            let log = gates(Arc::new(store.copied()));
            let cold = fold_facts::<PiFold>(&*log).await.unwrap();
            check_anthropic_results(&anthropic::build_request(
                "claude-opus-5-5",
                "",
                &cold.state().messages,
                &[],
                Thinking::Low,
                default_max_output_tokens("claude-opus-5-5"),
                false,
            ));
        }
    });
}

#[test]
fn cold_reopen_closes_held_calls_across_an_edit_without_replaying_them() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let tool = Arc::new(HeldTool::default());
        let mut cfg = config(|_| Some(tool_calls(&["first", "second"])));
        cfg.runtime = ToolRuntime::new("/workspace", vec![tool.clone()], session_context());
        let (agent, _) = open(cfg, gates(store.clone())).await;
        let request = || PromptRequest::new("question").request_id("id");
        let turn = agent.prompt(request()).await.unwrap();
        tool.started.wait().await;
        agent
            .append_developer_message("edit during tool")
            .await
            .unwrap();
        let cold = gates(Arc::new(store.copied()));
        turn.cancel().await.unwrap();
        assert!(matches!(turn.await, Err(NanocodeError::TurnCancelled)));
        let mut cfg = config(|body| {
            let input = body["input"].as_array().unwrap();
            for id in ["first", "second"] {
                let pair: Vec<_> = input.iter().filter(|item| item["call_id"] == id).collect();
                assert_eq!(pair.len(), 2);
                assert_eq!(pair[0]["type"], "function_call");
                assert_eq!(pair[1]["type"], "function_call_output");
                assert!(pair[1]["output"].as_str().unwrap().contains("unknown"));
            }
            assert_eq!(
                input.last().unwrap()["content"][0]["text"],
                "edit during tool"
            );
            Some(answer("done"))
        });
        let replay = Arc::new(HeldTool::default());
        replay.release.fire();
        cfg.runtime = ToolRuntime::new("/workspace", vec![replay.clone()], session_context());
        let (agent, _) = open(cfg, cold).await;
        let resumed = agent.prompt(request()).await.unwrap();
        assert_eq!(resumed.await.unwrap().final_message, "done");
        assert!(!replay.started.is_fired());
    });
}

#[test]
fn context_prefix_keeps_effect_result_and_gate_log_tool_result_raw() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let log = gates(store.clone());
        new_format(&log).await;
        let turns = GateTurns::open(log.clone(), "session")
            .await
            .unwrap()
            .acknowledging(true);
        turns.begin("t1".into(), "go".into()).await.unwrap();
        let response = json!({
            "content": [{"type": "tool_call", "id": "call_1", "name": "probe", "arguments": {}}],
            "usage": PiUsage::default(),
            "stop_reason": "tool_use",
            "provider": "anthropic"
        });
        let raw_output = serde_json::value::to_raw_value(&json!({
            "tool_name": "probe",
            "content": [{"type": "text", "text": "ok"}],
            "is_error": false,
            "success": true,
        }))
        .unwrap();
        let header = nanocode_tool_host::context_steps::ContextStepHeader {
            step: 25,
            line: "[Context: 25% of window used (25,000 / 100,000 tokens)]".into(),
        };
        let live = fold_facts::<PiFold>(&*log)
            .await
            .unwrap()
            .commit_batch(
                &*log,
                vec![
                    Fact::Decision(Decision::Backend(PiDecision::TurnStarted {
                        request_id: "t1".into(),
                        prompt: vec![PiContent::Text { text: "go".into() }],
                        steers: Vec::new(),
                    })),
                    Fact::ModelOut(ModelOut {
                        turn: "t1".into(),
                        response: serde_json::value::to_raw_value(&response).unwrap(),
                        content: None,
                        duration_ns: None,
                        attempt: None,
                        time_to_first_event_ns: None,
                        time_to_first_output_ns: None,
                        replayed: false,
                    }),
                ],
                None,
            )
            .await
            .unwrap();
        let model_out = live.seq();
        live.commit_batch(
            &*log,
            vec![
                Fact::Intent(Intent {
                    turn: Some("t1".into()),
                    call_id: "call_1".into(),
                    tool: "probe".into(),
                    target: IntentTarget::ToolUse(BlockRef {
                        model_out,
                        block: 0,
                    }),
                    cell: false,
                }),
                Fact::EffectResult(EffectResult {
                    call_id: "call_1".into(),
                    output: raw_output,
                    duration_ns: Some(1),
                    status: Some("completed".into()),
                    tool: Some("probe".into()),
                    structured_result: None,
                }),
                Fact::Decision(Decision::Backend(PiDecision::ContextPrefix {
                    call_id: "call_1".into(),
                    header: header.clone(),
                })),
            ],
            None,
        )
        .await
        .unwrap();
        log.ack().await.unwrap();

        let gate_log = nanocode_agent::gate_log::GateLog::open(log.clone(), "session")
            .await
            .unwrap();
        let page = gate_log.page(0, 128).await.unwrap();
        let logged_results: Vec<Value> = page
            .events
            .into_iter()
            .filter_map(|event| {
                let parsed: Value = serde_json::from_str(event.event.get()).unwrap();
                (parsed["event"]["type"] == "tool.result")
                    .then(|| parsed["event"]["payload"].clone())
            })
            .collect();
        assert_eq!(logged_results.len(), 1);
        let result_obj = &logged_results[0]["result"];
        assert!(result_obj.get("context_step").is_none());
        assert_eq!(
            result_obj["content"],
            json!([{"type": "text", "text": "ok"}])
        );

        let cold = fold_facts::<PiFold>(&*log).await.unwrap();
        assert_eq!(cold.state().steps.context_step, 25);
        assert!(matches!(
            &cold.state().messages[2],
            PiMessage::ToolResult { content, .. }
                if content == &[PiContent::Text {
                    text: "[Context: 25% of window used (25,000 / 100,000 tokens)]\nok".into()
                }]
        ));
        let mut folded = cold.state().clone();
        assert!(
            nanocode_durability::facts::DurableFold::apply(
                &mut folded,
                99,
                Fact::Decision(Decision::Backend(&PiDecision::ContextPrefix {
                    call_id: "call_1".into(),
                    header,
                })),
            )
            .is_err()
        );
    });
}

#[test]
fn refused_second_prompt_leaves_running_turn_alone() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let tool = Arc::new(HeldTool::default());
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let mut cfg = config(move |_| {
            if calls.fetch_add(1, Ordering::AcqRel) == 0 {
                return Some(tool_calls(&["call-1"]));
            }
            Some(answer("done"))
        });
        cfg.auto_compact_window = None;
        cfg.runtime = ToolRuntime::new("/workspace", vec![tool.clone()], session_context());
        let log = gates(store.clone());
        let (agent, _) = open(cfg, log.clone()).await;

        let running = agent
            .prompt(PromptRequest::new("first").request_id("mark-during"))
            .await
            .unwrap();
        tool.started.wait().await;

        let second = agent
            .prompt(PromptRequest::new("second").request_id("refused-second"))
            .await;
        let err = second
            .err()
            .expect("second prompt must be refused while running");
        assert!(
            err.to_string()
                .contains("another Pi turn is already running"),
            "unexpected error: {err}"
        );

        tool.release.fire();
        assert_eq!(running.await.unwrap().final_message, "done");

        let after = agent
            .prompt(PromptRequest::new("third").request_id("after"))
            .await
            .unwrap();
        assert_eq!(after.await.unwrap().final_message, "done");

        let replay = nanocode_durability::facts::FactLog::replay(&*log)
            .await
            .unwrap();
        let turns = replay.prompt_turns();
        assert_eq!(
            turns
                .iter()
                .map(|t| (t.request_id.as_str(), t.finished))
                .collect::<Vec<_>>(),
            vec![("mark-during", true), ("after", true)],
            "prompt_turns corrupted: {turns:?}"
        );

        Folded::<PiFold>::rewind(&*log, "after", PiFold::rewound)
            .await
            .expect("rewind to later turn must succeed");
    });
}

struct PausingStartTurns {
    inner: Arc<GateTurns>,
    pause_next: std::sync::atomic::AtomicBool,
    entered: Arc<Signal>,
}

impl DurableTurns for PausingStartTurns {
    fn mark_writes(&self, marks: Arc<dyn nanocode_agent_core::backend::TurnMarks>) {
        self.inner.mark_writes(marks);
    }

    fn begin(
        &self,
        request_id: String,
        prompt: Prompt,
    ) -> BackendFuture<Result<nanocode_agent_core::backend::TurnAdmission>> {
        self.inner.begin(request_id, prompt)
    }

    fn queue(
        &self,
        request_id: String,
        prompt: Prompt,
    ) -> BackendFuture<Result<nanocode_agent_core::backend::TurnAdmission>> {
        self.inner.queue(request_id, prompt)
    }

    fn start(&self, request_id: String) -> BackendFuture<Result<()>> {
        if self.pause_next.swap(false, Ordering::AcqRel) {
            self.entered.fire();
            return Box::pin(std::future::pending());
        }
        self.inner.start(request_id)
    }

    fn routed(&self, request_id: String, started: bool) -> BackendFuture<Result<()>> {
        self.inner.routed(request_id, started)
    }

    fn end(
        &self,
        request_id: String,
        ending: nanocode_agent_core::backend::TurnEnding,
    ) -> BackendFuture<Result<()>> {
        self.inner.end(request_id, ending)
    }

    fn acknowledge(&self) -> BackendFuture<Result<()>> {
        self.inner.acknowledge()
    }

    fn unanswered(&self) -> BackendFuture<Result<bool>> {
        self.inner.unanswered()
    }
}

#[test]
fn dropped_prompt_while_starting_releases_busy_claim() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let log = gates(store.clone());
        let folded = new_format(&log).await;
        let inner_turns = Arc::new(
            GateTurns::open(log.clone(), "session")
                .await
                .unwrap()
                .acknowledging(true),
        );
        let entered = Arc::new(Signal::new());
        let pausing = Arc::new(PausingStartTurns {
            inner: inner_turns,
            pause_next: std::sync::atomic::AtomicBool::new(true),
            entered: Arc::clone(&entered),
        });
        let mut cfg = config(|_| Some(answer("done")));
        cfg.auto_compact_window = None;
        cfg.initial_messages = folded.state().messages.clone();
        cfg.initial_template = folded.state().template.clone();
        cfg.initial_fold = Some(folded);
        cfg.fact_log = Some(log.clone());
        let (runtime, _) = BackendRuntime::new("session");
        cfg.events = runtime.events();
        let agent = runtime.bind(Driver::new(cfg)).with_durable_turns(pausing);

        let mut dropped =
            Box::pin(agent.prompt(PromptRequest::new("first").request_id("dropped-start")));
        nanocode_sync::select! {
            _ = &mut dropped => panic!("first prompt should pause while starting"),
            () = entered.wait() => {}
        }
        drop(dropped);

        let retried = agent
            .prompt(PromptRequest::new("first").request_id("dropped-start"))
            .await
            .expect("session must not stay busy after dropped prompt");
        assert_eq!(retried.await.unwrap().final_message, "done");

        let replay = nanocode_durability::facts::FactLog::replay(&*log)
            .await
            .unwrap();
        let turns = replay.prompt_turns();
        assert_eq!(
            turns
                .iter()
                .map(|t| (t.request_id.as_str(), t.finished))
                .collect::<Vec<_>>(),
            vec![("dropped-start", true)],
        );
    });
}

#[test]
fn route_during_starting_is_not_dropped_on_abort() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let log = gates(store.clone());
        let folded = new_format(&log).await;
        let inner_turns = Arc::new(
            GateTurns::open(log.clone(), "session")
                .await
                .unwrap()
                .acknowledging(true),
        );
        let entered = Arc::new(Signal::new());
        let pausing = Arc::new(PausingStartTurns {
            inner: inner_turns,
            pause_next: std::sync::atomic::AtomicBool::new(true),
            entered: Arc::clone(&entered),
        });
        let mut cfg = config(|_| Some(answer("done")));
        cfg.auto_compact_window = None;
        cfg.initial_messages = folded.state().messages.clone();
        cfg.initial_template = folded.state().template.clone();
        cfg.initial_fold = Some(folded);
        cfg.fact_log = Some(log.clone());
        let (runtime, _) = BackendRuntime::new("session");
        cfg.events = runtime.events();
        let agent = runtime.bind(Driver::new(cfg)).with_durable_turns(pausing);

        let mut dropped =
            Box::pin(agent.prompt(PromptRequest::new("first").request_id("dropped-start")));
        nanocode_sync::select! {
            _ = &mut dropped => panic!("first prompt should pause while starting"),
            () = entered.wait() => {}
        }

        let routed = agent
            .route_prompt_request(PromptRequest::new("second").request_id("second"))
            .await;
        assert!(
            routed.is_err(),
            "route during begun must be refused instead of accepted as a steer that abort_start drops"
        );
        drop(dropped);

        let retried = agent
            .route_prompt_request(PromptRequest::new("second").request_id("after-abort"))
            .await
            .expect("session must accept the next prompt after dropped start");
        let turn = match retried {
            nanocode_agent_core::PromptRoute::Started(turn) => turn,
            nanocode_agent_core::PromptRoute::Steered => {
                panic!("second prompt should start a turn after aborted start")
            }
        };
        assert_eq!(turn.await.unwrap().final_message, "done");
    });
}

struct YieldOnce(bool);

impl Future for YieldOnce {
    type Output = ();

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<()> {
        if self.0 {
            return std::task::Poll::Ready(());
        }
        self.0 = true;
        cx.waker().wake_by_ref();
        std::task::Poll::Pending
    }
}

struct ReopeningOwner {
    store: Arc<MemoryGates>,
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl nanocode_agent_core::backend::AgentOwner for ReopeningOwner {
    fn admit(&self) -> Result<()> {
        Ok(())
    }

    fn finish(&self) {}

    fn adopt(&self, _: usize, _: Agent) -> bool {
        true
    }

    fn release(&self, _: usize) {}

    fn reopen(
        &self,
        _: &str,
    ) -> Option<BackendFuture<Result<(Agent, nanocode_agent_core::AgentEvents)>>> {
        let store = Arc::clone(&self.store);
        let calls = Arc::clone(&self.calls);
        Some(Box::pin(async move {
            let log = gates(store);
            let folded = new_format(&log).await;
            let turns = GateTurns::open(log.clone(), "session")
                .await
                .unwrap()
                .acknowledging(true);
            let pending = turns.interrupted().await.unwrap();
            let mut cfg = config(move |_| {
                calls.fetch_add(1, Ordering::AcqRel);
                Some(answer("done"))
            });
            cfg.auto_compact_window = None;
            cfg.initial_messages = folded.state().messages.clone();
            cfg.initial_template = folded.state().template.clone();
            cfg.initial_fold = Some(folded);
            cfg.fact_log = Some(log);
            let (runtime, events) = BackendRuntime::new("session");
            cfg.events = runtime.events();
            let agent = runtime.bind(Driver::new(cfg));
            let mut interrupted = Vec::with_capacity(pending.len());
            for (request_id, prompt) in pending {
                interrupted.push((request_id, agent.encode_durable_prompt(&prompt)?));
            }
            Ok((
                agent
                    .with_durable_turns(Arc::new(turns))
                    .with_interrupted_turns(interrupted),
                events,
            ))
        }))
    }
}

#[test]
fn healed_reopen_closes_resubmitted_turn_in_turn_log() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let log = gates(store.clone());
        let folded = new_format(&log).await;
        let turns = GateTurns::open(log.clone(), "session")
            .await
            .unwrap()
            .acknowledging(true);
        turns.begin("first".into(), "first".into()).await.unwrap();

        let mut cfg = config(|_| Some(answer("stale")));
        cfg.auto_compact_window = None;
        cfg.initial_messages = folded.state().messages.clone();
        cfg.initial_template = folded.state().template.clone();
        cfg.initial_fold = Some(folded);
        cfg.fact_log = Some(log.clone());
        let (runtime, _) = BackendRuntime::new("session");
        cfg.events = runtime.events();
        let driver = Driver::new(cfg);
        driver.inner.life.store(STOPPED, Ordering::Release);
        let agent = runtime.bind(driver).with_durable_turns(Arc::new(turns));

        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let owner: Arc<dyn nanocode_agent_core::backend::AgentOwner> = Arc::new(ReopeningOwner {
            store: Arc::clone(&store),
            calls: Arc::clone(&calls),
        });
        let owned = nanocode_agent_core::backend::adopt(agent, &owner)
            .await
            .unwrap();

        let second = owned
            .prompt(PromptRequest::new("second").request_id("second"))
            .await
            .expect("healed reopen should submit second prompt");
        assert_eq!(second.await.unwrap().final_message, "done");
        assert_eq!(calls.load(Ordering::Acquire), 2);

        let fresh_log = gates(store);
        let fresh_turns = GateTurns::open(fresh_log.clone(), "session").await.unwrap();
        assert!(
            fresh_turns.interrupted().await.unwrap().is_empty(),
            "resubmitted turn must be closed after healed reopen"
        );
        let replay = nanocode_durability::facts::FactLog::replay(&*fresh_log)
            .await
            .unwrap();
        let turns = replay.prompt_turns();
        assert_eq!(
            turns
                .iter()
                .map(|t| (t.request_id.as_str(), t.finished))
                .collect::<Vec<_>>(),
            vec![("first", true), ("second", true)],
        );
    });
}

struct GatedReopenSender {
    entered: Arc<Signal>,
    release: Arc<Signal>,
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl Sender for GatedReopenSender {
    fn send(&self, _: Request) -> BoxFuture<'_, std::result::Result<Response, Error>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::AcqRel);
            self.entered.fire();
            self.release.wait().await;
            Ok(Response::new(
                StatusCode::OK,
                Default::default(),
                Box::pin(stream::iter([Ok(answer("done").into_bytes())])),
            ))
        })
    }
}

struct GatedReopenOwner {
    store: Arc<MemoryGates>,
    entered: Arc<Signal>,
    release: Arc<Signal>,
    calls: Arc<std::sync::atomic::AtomicUsize>,
    inner: Arc<std::sync::OnceLock<Arc<Inner>>>,
}

impl nanocode_agent_core::backend::AgentOwner for GatedReopenOwner {
    fn admit(&self) -> Result<()> {
        Ok(())
    }

    fn finish(&self) {}

    fn adopt(&self, _: usize, _: Agent) -> bool {
        true
    }

    fn release(&self, _: usize) {}

    fn reopen(
        &self,
        _: &str,
    ) -> Option<BackendFuture<Result<(Agent, nanocode_agent_core::AgentEvents)>>> {
        let store = Arc::clone(&self.store);
        let sender = Arc::new(GatedReopenSender {
            entered: Arc::clone(&self.entered),
            release: Arc::clone(&self.release),
            calls: Arc::clone(&self.calls),
        });
        let slot = Arc::clone(&self.inner);
        Some(Box::pin(async move {
            let log = gates(store);
            let folded = new_format(&log).await;
            let turns = GateTurns::open(log.clone(), "session")
                .await
                .unwrap()
                .acknowledging(true);
            let pending = turns.interrupted().await.unwrap();
            let mut cfg = config(|_| None);
            cfg.sender = Some(sender);
            cfg.auto_compact_window = None;
            cfg.initial_messages = folded.state().messages.clone();
            cfg.initial_template = folded.state().template.clone();
            cfg.initial_fold = Some(folded);
            cfg.fact_log = Some(log);
            let (runtime, events) = BackendRuntime::new("session");
            cfg.events = runtime.events();
            let driver = Driver::new(cfg);
            let _ = slot.set(Arc::clone(&driver.inner));
            let agent = runtime.bind(driver);
            let mut interrupted = Vec::with_capacity(pending.len());
            for (request_id, prompt) in pending {
                interrupted.push((request_id, agent.encode_durable_prompt(&prompt)?));
            }
            Ok((
                agent
                    .with_durable_turns(Arc::new(turns))
                    .with_interrupted_turns(interrupted),
                events,
            ))
        }))
    }
}

#[test]
fn dropped_healing_prompt_closes_resubmitted_turn() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let log = gates(store.clone());
        let folded = new_format(&log).await;
        let turns = GateTurns::open(log.clone(), "session")
            .await
            .unwrap()
            .acknowledging(true);
        turns.begin("first".into(), "first".into()).await.unwrap();

        let mut cfg = config(|_| Some(answer("stale")));
        cfg.auto_compact_window = None;
        cfg.initial_messages = folded.state().messages.clone();
        cfg.initial_template = folded.state().template.clone();
        cfg.initial_fold = Some(folded);
        cfg.fact_log = Some(log.clone());
        let (runtime, _) = BackendRuntime::new("session");
        cfg.events = runtime.events();
        let driver = Driver::new(cfg);
        driver.inner.life.store(STOPPED, Ordering::Release);
        let agent = runtime.bind(driver).with_durable_turns(Arc::new(turns));

        let entered = Arc::new(Signal::new());
        let release = Arc::new(Signal::new());
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let inner = Arc::new(std::sync::OnceLock::new());
        let owner: Arc<dyn nanocode_agent_core::backend::AgentOwner> = Arc::new(GatedReopenOwner {
            store: Arc::clone(&store),
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            calls: Arc::clone(&calls),
            inner: Arc::clone(&inner),
        });
        let owned = nanocode_agent_core::backend::adopt(agent, &owner)
            .await
            .unwrap();

        let mut second = Box::pin(owned.prompt(PromptRequest::new("second").request_id("second")));
        nanocode_sync::select! {
            _ = &mut second => panic!("second prompt returned before the resubmitted turn ran"),
            () = entered.wait() => {}
        }
        drop(second);
        release.fire();

        let reopened: Arc<Inner> = Arc::clone(inner.get().unwrap());
        let mut occupant = reopened.occupant.subscribe();
        while *occupant.borrow_and_update() != Occupant::Idle {
            occupant.changed().await.unwrap();
        }
        for _ in 0..64 {
            YieldOnce(false).await;
        }
        assert_eq!(calls.load(Ordering::Acquire), 1);

        let fresh_log = gates(store);
        let fresh_turns = GateTurns::open(fresh_log.clone(), "session").await.unwrap();
        assert!(
            fresh_turns.interrupted().await.unwrap().is_empty(),
            "resubmitted turn finished in the driver but stays open in the turn log"
        );
        let replay = nanocode_durability::facts::FactLog::replay(&*fresh_log)
            .await
            .unwrap();
        assert_eq!(
            replay
                .prompt_turns()
                .iter()
                .map(|t| (t.request_id.as_str(), t.finished))
                .collect::<Vec<_>>(),
            vec![("first", true)],
        );
    });
}

struct SlowOpenOwner {
    store: Arc<MemoryGates>,
    opening: Arc<Signal>,
    open: Arc<Signal>,
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl nanocode_agent_core::backend::AgentOwner for SlowOpenOwner {
    fn admit(&self) -> Result<()> {
        Ok(())
    }

    fn finish(&self) {}

    fn adopt(&self, _: usize, _: Agent) -> bool {
        true
    }

    fn release(&self, _: usize) {}

    fn reopen(
        &self,
        _: &str,
    ) -> Option<BackendFuture<Result<(Agent, nanocode_agent_core::AgentEvents)>>> {
        let store = Arc::clone(&self.store);
        let calls = Arc::clone(&self.calls);
        let opening = Arc::clone(&self.opening);
        let open = Arc::clone(&self.open);
        Some(Box::pin(async move {
            opening.fire();
            open.wait().await;
            let log = gates(store);
            let folded = new_format(&log).await;
            let turns = GateTurns::open(log.clone(), "session")
                .await
                .unwrap()
                .acknowledging(true);
            let pending = turns.interrupted().await.unwrap();
            let mut cfg = config(move |_| {
                calls.fetch_add(1, Ordering::AcqRel);
                Some(answer("done"))
            });
            cfg.auto_compact_window = None;
            cfg.initial_messages = folded.state().messages.clone();
            cfg.initial_template = folded.state().template.clone();
            cfg.initial_fold = Some(folded);
            cfg.fact_log = Some(log);
            let (runtime, events) = BackendRuntime::new("session");
            cfg.events = runtime.events();
            let agent = runtime.bind(Driver::new(cfg));
            let mut interrupted = Vec::with_capacity(pending.len());
            for (request_id, prompt) in pending {
                interrupted.push((request_id, agent.encode_durable_prompt(&prompt)?));
            }
            Ok((
                agent
                    .with_durable_turns(Arc::new(turns))
                    .with_interrupted_turns(interrupted),
                events,
            ))
        }))
    }
}

#[test]
fn same_id_retry_during_heal_returns() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let log = gates(store.clone());
        let folded = new_format(&log).await;
        let turns = GateTurns::open(log.clone(), "session")
            .await
            .unwrap()
            .acknowledging(true);
        turns.begin("first".into(), "first".into()).await.unwrap();

        let mut cfg = config(|_| Some(answer("stale")));
        cfg.auto_compact_window = None;
        cfg.initial_messages = folded.state().messages.clone();
        cfg.initial_template = folded.state().template.clone();
        cfg.initial_fold = Some(folded);
        cfg.fact_log = Some(log.clone());
        let (runtime, _) = BackendRuntime::new("session");
        cfg.events = runtime.events();
        let driver = Driver::new(cfg);
        driver.inner.life.store(STOPPED, Ordering::Release);
        let agent = runtime.bind(driver).with_durable_turns(Arc::new(turns));

        let opening = Arc::new(Signal::new());
        let open = Arc::new(Signal::new());
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let owner: Arc<dyn nanocode_agent_core::backend::AgentOwner> = Arc::new(SlowOpenOwner {
            store: Arc::clone(&store),
            opening: Arc::clone(&opening),
            open: Arc::clone(&open),
            calls: Arc::clone(&calls),
        });
        let owned = nanocode_agent_core::backend::adopt(agent, &owner)
            .await
            .unwrap();

        let mut second = Box::pin(owned.prompt(PromptRequest::new("second").request_id("second")));
        nanocode_sync::select! {
            _ = &mut second => panic!("second prompt returned before the session reopened"),
            () = opening.wait() => {}
        }
        let mut retry = Box::pin(owned.prompt(PromptRequest::new("first").request_id("first")));
        for _ in 0..256 {
            nanocode_sync::select! {
                _ = &mut retry => panic!("the same-ID retry returned before the session reopened"),
                () = YieldOnce(false) => {}
            }
        }
        open.fire();

        let second_done = std::sync::atomic::AtomicBool::new(false);
        let retry_done = std::sync::atomic::AtomicBool::new(false);
        let finish = nanocode_sync::future::join(
            async {
                let out = second.await;
                second_done.store(true, Ordering::Release);
                out
            },
            async {
                let out = retry.await;
                retry_done.store(true, Ordering::Release);
                out
            },
        );
        let spin = async {
            for _ in 0..200_000 {
                YieldOnce(false).await;
            }
        };
        let (second_res, retry_res) = nanocode_sync::select! {
            both = finish => both,
            () = spin => panic!(
                "wedged after 200000 yields: second returned={}, same-ID retry returned={}, model calls={}",
                second_done.load(Ordering::Acquire),
                retry_done.load(Ordering::Acquire),
                calls.load(Ordering::Acquire),
            ),
        };
        let second_turn = second_res.expect("healing prompt must succeed");
        let retry_turn = retry_res.expect("same-ID retry must not be refused");
        assert_eq!(second_turn.await.unwrap().final_message, "done");
        assert_eq!(retry_turn.await.unwrap().final_message, "done");
        assert_eq!(calls.load(Ordering::Acquire), 2);

        let fresh_log = gates(store);
        let fresh_turns = GateTurns::open(fresh_log.clone(), "session").await.unwrap();
        assert!(fresh_turns.interrupted().await.unwrap().is_empty());
        let first_record = nanocode_agent::turn_log::TurnLog::turn(fresh_turns.log(), "first")
            .await
            .unwrap()
            .expect("first turn record");
        assert_eq!(first_record.state, nanocode_agent::TurnState::Completed);
        let second_record = nanocode_agent::turn_log::TurnLog::turn(fresh_turns.log(), "second")
            .await
            .unwrap()
            .expect("second turn record");
        assert_eq!(second_record.state, nanocode_agent::TurnState::Completed);
    });
}

#[derive(Default)]
struct HeldAppend {
    entered: Signal,
    release: Signal,
}

#[derive(Default)]
struct StagedGates {
    gates: Arc<MemoryGates>,
    hold: Slot<Arc<HeldAppend>>,
    refuse: Slot<()>,
    watch: Slot<Box<dyn Fn() + Send + Sync>>,
}

type Stored<T> = std::result::Result<T, StoreError>;

impl GateStore for StagedGates {
    fn claim<'a>(&'a self, session: &'a Session) -> StoreFuture<'a, Stored<Head>> {
        self.gates.claim(session)
    }

    fn tip<'a>(&'a self, session: &'a Session) -> StoreFuture<'a, Stored<Option<Tip>>> {
        self.gates.tip(session)
    }

    fn append<'a>(
        &'a self,
        session: &'a Session,
        head: Head,
        gate: &'a Encoded,
    ) -> StoreFuture<'a, std::result::Result<Head, GateError>> {
        Box::pin(async move {
            if let Some(watch) = self.watch.take() {
                watch();
                self.watch.put(watch);
            }
            if self.refuse.take().is_some() {
                let refused = StoreError::NotCommitted("the store refused the gate".into());
                return Err(GateError::Backend(refused));
            }
            if let Some(held) = self.hold.take() {
                held.entered.fire();
                held.release.wait().await;
            }
            self.gates.append(session, head, gate).await
        })
    }

    fn live<'a>(
        &'a self,
        session: &'a Session,
        sink: &'a mut dyn LiveSink,
    ) -> StoreFuture<'a, Stored<Head>> {
        self.gates.live(session, sink)
    }

    fn chunks<'a>(
        &'a self,
        session: &'a Session,
        keys: &'a [ChunkKey],
        sink: &'a mut dyn ChunkSink,
    ) -> StoreFuture<'a, Stored<()>> {
        self.gates.chunks(session, keys, sink)
    }

    fn template<'a>(&'a self, digest: &'a Hash) -> StoreFuture<'a, Stored<Option<Vec<u8>>>> {
        self.gates.template(digest)
    }

    fn put_template<'a>(&'a self, digest: &'a Hash, body: &'a [u8]) -> StoreFuture<'a, Stored<()>> {
        self.gates.put_template(digest, body)
    }
}

const NOTICE: &str = "Runner hand linux connected";

fn notices(messages: &[PiMessage]) -> usize {
    let notice = PiMessage::user_text(NOTICE);
    messages
        .iter()
        .filter(|message| **message == notice)
        .count()
}

#[test]
fn a_notice_during_an_idle_install_stays_in_the_live_history() {
    run(async {
        let store = Arc::new(StagedGates::default());
        let mut cfg = config(|body| Some(answer(if summary(body) { "condensed" } else { "ok" })));
        cfg.auto_compact_window = None;
        let log = gates(store.clone());
        let (driver, agent, _) = open_driver(cfg, log.clone()).await;
        for prompt in [large(), "recent".into()] {
            agent.prompt(prompt).await.unwrap().await.unwrap();
        }

        let install = Arc::new(HeldAppend::default());
        store.hold.put(install.clone());
        let ticket = agent.begin_compaction(None).await.unwrap().unwrap();
        install.entered.wait().await;
        let notice = || driver.append_developer_notice(NOTICE.into(), Some("Runner".into()));
        let (appended, ()) = nanocode_sync::future::join(notice(), async {
            YieldOnce(false).await;
            install.release.fire();
        })
        .await;
        assert!(appended.unwrap());
        assert!(ticket.receipt().await.installed().is_some());

        let folded = fold_facts::<PiFold>(&*log).await.unwrap();
        assert_eq!(notices(&folded.state().messages), 1);
        assert_eq!(
            driver.inner.history.get().messages(),
            folded.state().messages
        );
        assert!(!notice().await.unwrap());
    });
}

#[test]
fn a_refused_notice_is_not_live_and_a_retry_writes_it() {
    run(async {
        let store = Arc::new(StagedGates::default());
        let mut cfg = config(|_| Some(answer("ok")));
        cfg.auto_compact_window = None;
        let log = gates(store.clone());
        let (driver, agent, _) = open_driver(cfg, log.clone()).await;
        agent.prompt("first").await.unwrap().await.unwrap();

        store.refuse.put(());
        let notice = || driver.append_developer_notice(NOTICE.into(), Some("Runner".into()));
        assert!(notice().await.is_err());
        assert_eq!(notices(driver.inner.history.get().messages()), 0);
        assert!(notice().await.unwrap());
        let folded = fold_facts::<PiFold>(&*log).await.unwrap();
        assert_eq!(notices(&folded.state().messages), 1);
        assert_eq!(
            driver.inner.history.get().messages(),
            folded.state().messages
        );
    });
}

#[test]
fn a_rewind_refuses_a_turn_that_two_compactions_summarized() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let tool = Arc::new(HeldTool::default());
        tool.release.fire();
        let rounds = std::sync::atomic::AtomicUsize::new(0);
        let mut cfg = config(move |body| {
            if summary(body) {
                return Some(answer("condensed"));
            }
            Some(match rounds.fetch_add(1, Ordering::AcqRel) {
                0 => tool_calls(&["a1", "b1"]),
                1 => tool_calls(&["a2", "b2"]),
                _ => answer("done"),
            })
        });
        cfg.context_window = Some(3 * DEFAULT_KEEP_RECENT_TOKENS);
        cfg.runtime = ToolRuntime::new("/workspace", vec![tool], session_context());
        let log = gates(store);
        let (agent, _) = open(cfg, log.clone()).await;
        let mut events = agent.subscribe();
        let request = PromptRequest::new(large()).request_id("running");
        let turn = agent.prompt(request).await.unwrap();
        assert_eq!(turn.await.unwrap().final_message, "done");

        let installs = std::iter::from_fn(|| events.try_recv()).filter(|event| {
            event.kind == AgentEventKind::CompactionSettled
                && event.payload.get().contains("\"status\":\"installed\"")
        });
        assert_eq!(installs.count(), 2);
        let rewound = Folded::<PiFold>::rewind(&*log, "running", PiFold::rewound).await;
        assert!(
            matches!(rewound, Err(RewindError::Refused(_))),
            "the second summary keeps the turn, yet the rewind returned {:?}",
            rewound.map(|(_, dropped)| dropped)
        );
    });
}

#[test]
fn cancel_between_steers_finishes_the_turn() {
    run(async {
        let store = Arc::new(StagedGates::default());
        let tool = Arc::new(HeldTool::default());
        let mut cfg = config(|_| Some(tool_calls(&["call"])));
        cfg.auto_compact_window = None;
        cfg.runtime = ToolRuntime::new("/workspace", vec![tool.clone()], session_context());
        let (driver, agent, _) = open_driver(cfg, gates(store.clone())).await;
        let mut turn = agent.prompt("question").await.unwrap();
        tool.started.wait().await;
        for steer in ["taken", "left"] {
            turn.steer(steer).await.unwrap();
        }
        let inner = Arc::downgrade(&driver.inner);
        store.watch.put(Box::new(move || {
            let inner = inner.upgrade().unwrap();
            inner.active.read(|active| {
                if let Some(turn) = active.as_ref().filter(|turn| turn.steers.len() == 1) {
                    turn.cancel.fire();
                }
            });
        }));
        tool.release.fire();

        let mut events = Vec::new();
        while let Some(event) = nanocode_sync::StreamExt::next(&mut turn).await {
            events.push(event.kind);
        }
        assert!(matches!(turn.await, Err(NanocodeError::TurnCancelled)));
        assert!(events.ends_with(&[AgentEventKind::RunError, AgentEventKind::RunFailed]));
        let fork = driver.inner.fork_point(false).await.unwrap();
        let payload = PiCheckpointPayload::from_value(fork.payload().decode().unwrap()).unwrap();
        assert_eq!(
            payload.messages.last(),
            Some(&PiMessage::user_text("taken"))
        );
    });
}

#[test]
fn a_refused_effort_leaves_the_logged_effort_live() {
    run(async {
        let store = Arc::new(StagedGates::default());
        let mut cfg = config(|body| {
            let effort = body["reasoning"]["effort"].as_str().unwrap();
            Some(answer(effort))
        });
        cfg.auto_compact_window = None;
        let log = gates(store.clone());
        let (agent, _) = open(cfg, log.clone()).await;
        agent.set_thinking(Thinking::Medium).await.unwrap();

        store.refuse.put(());
        assert!(agent.set_thinking(Thinking::High).await.is_err());
        let folded = fold_facts::<PiFold>(&*log).await.unwrap();
        assert_eq!(folded.state().thinking, Some(Thinking::Medium));
        let turn = agent.prompt("question").await.unwrap();
        assert_eq!(turn.await.unwrap().final_message, "medium");
    });
}
