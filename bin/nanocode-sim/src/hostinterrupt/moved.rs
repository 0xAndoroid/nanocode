use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Nanocode,
    http::{BoxFuture, Error, Request, Response, Sender},
};
use serde_json::{Value, json};

use super::{
    ANSWER, BASE_URL, Backend, CHILD_DONE, CHILD_MARK, CHILD_TASK, COMPLETION_MARK, FOUND, Reply,
    claude_events,
};
use crate::{
    executor::{Clock, Ended},
    rng::Rng,
    steercarry::{epoch, event_stream},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000000057a3";
const REQUEST: &str = "moved-operation";
const ROOT_PROMPT: &str = "MOVEDROOT start the workers, then look the value up";
const ROOT_MARK: &str = "MOVEDROOT";
const TOOL: &str = "lookup";
const LOOKED: &str = "looked-up-value";
const NOTED: &str = "noted the worker";
const MOVED_NOTE: &str = "This turn moved to another process.";
const CHILDREN_MAX: u64 = 2;
const WAIT_BOUND: Duration = Duration::from_secs(60);
const DISCARD_DELAY_MS_MAX: u64 = 40;
const POLL: Duration = Duration::from_millis(5);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    ModelCall,
    Tool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ending {
    Crash,
    Shutdown,
    Cancelled,
    Released,
}

impl Ending {
    const fn hands_over(self) -> bool {
        matches!(self, Self::Cancelled | Self::Released)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Case {
    children: u64,
    waits: bool,
    cut: Cut,
    ending: Ending,
    steers: bool,
    discard_delay_ms: u64,
}

impl Case {
    pub(super) fn of(seed: u64) -> Self {
        let mut rng = Rng::derive(seed, "host_interrupt moved");
        let children = rng.below(CHILDREN_MAX + 1);
        let waits = children > 0 && rng.below(2) == 0;
        let cut = if rng.below(2) == 0 {
            Cut::ModelCall
        } else {
            Cut::Tool
        };
        let ending = [
            Ending::Crash,
            Ending::Shutdown,
            Ending::Cancelled,
            Ending::Released,
        ][usize::try_from(rng.below(4)).unwrap_or(0)];
        Self {
            children,
            waits,
            cut,
            ending,
            steers: rng.below(2) == 0,
            discard_delay_ms: rng.below(DISCARD_DELAY_MS_MAX + 1),
        }
    }
}

struct Model {
    case: Case,
    moved: AtomicBool,
    reached: AtomicBool,
    calls: AtomicU64,
    lookups: AtomicU64,
    replays: AtomicU64,
}

fn has_result(messages: &[Value], needle: &str) -> bool {
    messages.iter().any(|message| {
        message["content"].as_array().is_some_and(|blocks| {
            blocks.iter().any(|block| {
                block["type"].as_str() == Some("tool_result") && block.to_string().contains(needle)
            })
        })
    })
}

fn answered(messages: &[Value]) -> bool {
    messages
        .iter()
        .rev()
        .find(|message| message["role"].as_str() == Some("assistant"))
        .is_some_and(|message| !message.to_string().contains(r#""tool_use""#))
}

fn completion(message: &Value) -> bool {
    let results = has_result(std::slice::from_ref(message), "");
    !results && message.to_string().contains(COMPLETION_MARK)
}

fn python(code: String) -> Reply {
    Reply::Tool(
        "python",
        json!({ "description": "Run the delegated task", "code": code }),
    )
}

impl Model {
    fn spawn_code(&self) -> String {
        if self.case.children == 0 {
            return r#"print("started")"#.to_owned();
        }
        let mut code = String::from("ids = []\n");
        for _ in 0..self.case.children {
            code.push_str(&format!(
                concat!(
                    "spawned = tools.spawn_agent(role=\"worker\", ",
                    "task=\"{task}\", harness=None, model=None, thinking=None, ",
                    "reasoning_mode=None, output_contract={{\"kind\": \"string\"}})\n",
                    "ids.append(spawned[\"agent_id\"])\n",
                ),
                task = CHILD_TASK
            ));
        }
        if self.case.waits {
            return format!(
                concat!(
                    "{code}",
                    "waited = tools.wait_agent(agent_ids=ids, timeout_ms={bound})\n",
                    "print(json.dumps(waited))",
                ),
                bound = WAIT_BOUND.as_millis(),
                code = code
            );
        }
        code.push_str("print(\"spawned\", json.dumps(ids))");
        code
    }

    async fn root(&self, messages: &[Value]) -> Reply {
        if has_result(messages, LOOKED) {
            return Reply::Text(ANSWER);
        }
        if messages.last().is_some_and(completion) && answered(messages) {
            return Reply::Text(NOTED);
        }
        if !has_result(messages, "") {
            return python(self.spawn_code());
        }
        if self.case.cut == Cut::ModelCall && !self.moved.load(Ordering::Acquire) {
            self.reached.store(true, Ordering::Release);
            std::future::pending::<()>().await;
        }
        if self.moved.load(Ordering::Acquire) {
            self.replays.fetch_add(1, Ordering::AcqRel);
        }
        python(format!("found = tools.{TOOL}()\nprint(json.dumps(found))"))
    }

    fn child(&self, messages: &[Value]) -> Reply {
        if has_result(messages, "") {
            return Reply::Text(CHILD_DONE);
        }
        python(format!(
            concat!(
                "result = tools.submit_result(output=\"{found}\")\n",
                "print(json.dumps(result))",
            ),
            found = FOUND
        ))
    }

    async fn reply(&self, body: &str) -> Reply {
        let messages = Backend::Claude.conversation(body);
        let first = messages.first().map(Value::to_string).unwrap_or_default();
        if first.contains(CHILD_MARK) && !first.contains(ROOT_MARK) {
            return self.child(&messages);
        }
        self.root(&messages).await
    }
}

#[derive(Clone)]
struct Wire(Arc<Model>);

impl Sender for Wire {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            nanocode_platform::sleep(Duration::from_millis(10)).await;
            let body = String::from_utf8_lossy(&request.body.collect().await?).into_owned();
            let number = self.0.calls.fetch_add(1, Ordering::AcqRel) + 1;
            let number = usize::try_from(number).unwrap_or(usize::MAX);
            let reply = self.0.reply(&body).await;
            let body = claude_events(number, &reply);
            Ok(Response::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(body.into_bytes()) },
                )),
            ))
        })
    }
}

struct Lookup(Arc<Model>);

impl nanocode::FunctionHandler for Lookup {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            if !self.0.moved.load(Ordering::Acquire) {
                self.0.reached.store(true, Ordering::Release);
                std::future::pending::<()>().await;
            }
            self.0.lookups.fetch_add(1, Ordering::AcqRel);
            Ok(Value::String(LOOKED.to_owned()))
        })
    }
}

async fn finished(runtime: &Nanocode) -> Result<u64, String> {
    let control = runtime
        .subagents()
        .ok_or("the durable runtime has no subagents")?;
    let listed = control
        .registry()
        .directory(SESSION, true, false)
        .await
        .map_err(|error| format!("directory: {error}"))?;
    let finished = listed
        .iter()
        .filter(|entry| {
            matches!(
                entry.status,
                nanocode_subagents::AgentStatus::Completed { .. }
            )
        })
        .count();
    Ok(u64::try_from(finished).expect("a child count fits in u64"))
}

async fn reached(runtime: &Nanocode, wire: &Wire) -> Result<(), String> {
    let children = wire.0.case.children;
    while !wire.0.reached.load(Ordering::Acquire)
        || finished(runtime).await? < children
        || !runtime
            .pending_turns(SESSION)
            .await
            .map_err(|error| format!("pending turns: {error}"))?
            .iter()
            .any(|id| id == REQUEST)
    {
        nanocode_platform::sleep(POLL).await;
    }
    Ok(())
}

async fn discard(
    control: &nanocode_subagents::SubagentControl,
    delay_ms: u64,
) -> Result<(), String> {
    nanocode_platform::sleep(Duration::from_millis(delay_ms)).await;
    control
        .discard_restored(SESSION)
        .await
        .map_err(|error| format!("discard_restored: {error}"))
}

async fn noted(turn: &nanocode::TurnControl, steers: bool) -> Result<(), String> {
    if !steers {
        return Ok(());
    }
    match turn.steer(MOVED_NOTE).await {
        Ok(())
        | Err(
            nanocode::NanocodeError::TurnNotSteerable
            | nanocode::NanocodeError::TurnStopped
            | nanocode::NanocodeError::TurnCancelled,
        ) => Ok(()),
        Err(error) => Err(format!("steering the note on the move: {error}")),
    }
}

fn ended(phase: &str, run: (Ended, Option<Result<(), String>>)) -> Option<String> {
    match run {
        (Ended::Finished, Some(Ok(()))) => None,
        (Ended::Finished, Some(Err(error))) => Some(format!("{phase}: {error}")),
        (ended, _) => Some(format!("{phase} ended {ended:?}")),
    }
}

/// Gatelog variant: the same moved-operation test with a gatelog-backed runtime.
pub(super) fn simulate_case(seed: u64, case: Case) -> (Vec<String>, u64) {
    use nanocode::{
        ClaudeClient, Nanocode, PromptRequest, Thinking, Tools,
        claude::transport::SenderTransport,
    };
    use nanocode_gatelog::{Codec, MemoryGates};
    use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
    use nanocode_turnlog::EffectClass;

    struct GateEffects;
    impl nanocode_gates::Tools for GateEffects {
        fn effect(&self, _tool: &str) -> EffectClass {
            EffectClass::External
        }
    }

    fn gate_facts(gates: &Arc<MemoryGates>) -> Arc<GateFacts> {
        Arc::new(
            GateFacts::new(GateConfig {
                store: Arc::clone(gates) as SharedGates,
                policy: Policy {
                    codec: Codec::Plain,
                    at_risk: Default::default(),
                    seen: Window::Turns(8),
                    thinking: nanocode_gatelog::ThinkingRetention::Session,
                },
                extract: Arc::new(nanocode::claude::durability::ClaudeExtract::new(vec![
                    TOOL.to_owned(),
                    "python".to_owned(),
                    "spawn_agent".to_owned(),
                    "wait_agent".to_owned(),
                    "submit_result".to_owned(),
                ])),
                tools: Arc::new(GateEffects),
                workspace: None,
            })
            .pin_model_boundaries(),
        )
    }

    fn gate_runtime(
        gates: &Arc<MemoryGates>,
        wire: &Wire,
    ) -> Result<(Nanocode, Arc<GateFacts>), String> {
        let facts = gate_facts(gates);
        let tools = Tools::builder()
            .without_defaults()
            .tool(nanocode::FunctionTool::new(
                TOOL,
                "Look the value up",
                json!({"type": "object", "properties": {}}),
                Arc::new(Lookup(Arc::clone(&wire.0))),
            ))
            .build()
            .map_err(|error| format!("tools: {error}"))?
            .code_mode_host(crate::simpython::SimPythonHost::code_only());
        let client = ClaudeClient::messages_api(
            BASE_URL,
            "sk-sim",
            Duration::from_secs(10),
            Duration::from_secs(600),
        )
        .map_err(|error| format!("claude client: {error}"))?
        .with_transport(SenderTransport(wire.clone()));
        Nanocode::builder(crate::context())
            .tools(tools)
            .runner_management(false)
            .thinking(Thinking::Low)
            .workspace(std::env::temp_dir())
            .gates(Arc::clone(&facts))
            .claude(nanocode::ClaudeHarness::new(client).direct_tools_for(|_| false))
            .build()
            .map(|runtime| (runtime, facts))
            .map_err(|error| format!("runtime build: {error}"))
    }

    async fn gate_before_move(gates: &Arc<MemoryGates>, wire: &Wire) -> Result<(), String> {
        let (runtime, _) = gate_runtime(gates, wire)?;
        let control = runtime
            .subagents()
            .ok_or("the durable runtime has no subagents")?;
        control.set_manual_resume(true);
        control.set_deferred_restore(true);
        let (root, _events) = runtime
            .spawn()
            .session_id(SESSION)
            .build()
            .await
            .map_err(|error| format!("root: {error}"))?;
        let turn = root
            .prompt(PromptRequest::new(ROOT_PROMPT).request_id(REQUEST))
            .await
            .map_err(|error| format!("root turn: {error}"))?;
        reached(&runtime, wire).await?;
        if wire.0.case.ending == Ending::Shutdown {
            root.shutdown()
                .await
                .map_err(|error| format!("root shutdown before the move: {error}"))?;
            runtime
                .shutdown()
                .await
                .map_err(|error| format!("runtime shutdown before the move: {error}"))?;
        }
        drop(turn);
        Ok(())
    }

    async fn gate_after_move(gates: &Arc<MemoryGates>, wire: &Wire) -> Result<(), String> {
        let (runtime, _) = gate_runtime(gates, wire)?;
        let control = runtime
            .subagents()
            .ok_or("the durable runtime has no subagents")?;
        control.set_manual_resume(true);
        control.set_deferred_restore(true);
        let (root, _events) = runtime
            .open_session(SESSION)
            .await
            .map_err(|error| format!("open: {error}"))?;
        gate_moved(&runtime, &root, wire).await
    }

    async fn gate_handed_over(gates: &Arc<MemoryGates>, wire: &Wire) -> Result<(), String> {
        let (old_runtime, _) = gate_runtime(gates, wire)?;
        let old_control = old_runtime
            .subagents()
            .cloned()
            .ok_or("the old runtime has no subagents")?;
        old_control.set_manual_resume(true);
        old_control.set_deferred_restore(true);
        let (old_root, _old_events) = old_runtime
            .spawn()
            .session_id(SESSION)
            .build()
            .await
            .map_err(|error| format!("root: {error}"))?;
        let old_turn = old_root
            .prompt(PromptRequest::new(ROOT_PROMPT).request_id(REQUEST))
            .await
            .map_err(|error| format!("root turn: {error}"))?;
        reached(&old_runtime, wire).await?;
        old_control
            .persist(SESSION)
            .await
            .map_err(|error| format!("persist before the handover: {error}"))?;
        let (runtime, facts) = gate_runtime(gates, wire)?;
        let new_control = runtime
            .subagents()
            .ok_or("the new durable runtime has no subagents")?;
        new_control.set_manual_resume(true);
        new_control.set_deferred_restore(true);
        let (root, _events) = runtime
            .open_session(SESSION)
            .await
            .map_err(|error| format!("open after the claim: {error}"))?;
        facts
            .log(SESSION)
            .claim()
            .await
            .map_err(|error| format!("claim: {error}"))?;
        if wire.0.case.ending == Ending::Cancelled {
            drop(old_turn.cancel().await);
        } else {
            drop(old_control.close_all(SESSION).await);
            drop(old_root.shutdown().await);
            drop(old_runtime.shutdown().await);
        }
        drop(old_turn.result().await);
        wire.0.moved.store(true, Ordering::Release);
        gate_moved(&runtime, &root, wire).await
    }

    async fn gate_moved(
        runtime: &Nanocode,
        root: &nanocode::Agent,
        wire: &Wire,
    ) -> Result<(), String> {
        let control = runtime
            .subagents()
            .cloned()
            .ok_or("the durable runtime has no subagents")?;
        let root = root.clone();
        let prompt = runtime
            .durable_prompt(&root, REQUEST)
            .await
            .map_err(|error| format!("durable prompt: {error}"))?
            .ok_or("the moved operation has no stored prompt")?;
        let running = async {
            let turn = root
                .prompt(PromptRequest::new(prompt).request_id(REQUEST))
                .await
                .map_err(|error| format!("moved turn: {error}"))?;
            let steering = turn.control();
            let resuming = async {
                let discarded = discard(&control, wire.0.case.discard_delay_ms).await;
                noted(&steering, wire.0.case.steers).await?;
                Ok::<_, String>(discarded)
            };
            let ended = async {
                turn.result()
                    .await
                    .map_err(|error| format!("the moved operation ended with: {error}"))
            };
            let (result, resumed) = nanocode_sync::join!(ended, resuming);
            let discarded = resumed?;
            match (result, discarded) {
                (Ok(result), Ok(())) => Ok(result),
                (Ok(_), Err(error)) => Err(format!("the root answered, but {error}")),
                (Err(error), Ok(())) => Err(error),
                (Err(error), Err(discarded)) => Err(format!("{error}, after {discarded}")),
            }
        };
        let result = running.await?;
        if result.final_message != ANSWER {
            return Err(format!(
                "the moved operation answered {:?} instead of {ANSWER:?}",
                result.final_message
            ));
        }
        let pending = runtime
            .pending_turns(SESSION)
            .await
            .map_err(|error| format!("pending turns: {error}"))?;
        if pending.iter().any(|id| id == REQUEST) {
            return Err("the moved operation stayed pending after it answered".to_owned());
        }
        root.shutdown()
            .await
            .map_err(|error| format!("root shutdown: {error}"))?;
        runtime
            .shutdown()
            .await
            .map_err(|error| format!("runtime shutdown: {error}"))
    }

    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let gates = Arc::new(MemoryGates::new());
    let wire = Wire(Arc::new(Model {
        case,
        moved: AtomicBool::new(false),
        reached: AtomicBool::new(false),
        calls: AtomicU64::new(0),
        lookups: AtomicU64::new(0),
        replays: AtomicU64::new(0),
    }));
    let label = format!("host_interrupt moved gatelog {case:?}");
    if case.ending.hands_over() {
        let run = epoch(seed, &clock, &label, gate_handed_over(&gates, &wire));
        let mut wrong: Vec<String> = ended("handed over", run).into_iter().collect();
        if wrong.is_empty() && wire.0.lookups.load(Ordering::Acquire) == 0 {
            wrong.push("the moved root never looked the value up".to_owned());
        }
        return (wrong, wire.0.calls.load(Ordering::Acquire));
    }
    let before = epoch(
        seed,
        &clock,
        &format!("{label} before"),
        gate_before_move(&gates, &wire),
    );
    let mut wrong: Vec<String> = ended("before the move", before).into_iter().collect();
    if wrong.is_empty() {
        wire.0.moved.store(true, Ordering::Release);
        let after = epoch(
            seed,
            &clock,
            &format!("{label} after"),
            gate_after_move(&gates, &wire),
        );
        wrong.extend(ended("after the move", after));
    }
    let lookups = wire.0.lookups.load(Ordering::Acquire);
    if wrong.is_empty() && lookups == 0 {
        wrong.push("the moved root never looked the value up".to_owned());
    }
    let replays = wire.0.replays.load(Ordering::Acquire);
    if wrong.is_empty() && case.cut == Cut::ModelCall && replays == 0 {
        wrong.push("the moved root never sent its cut-off model call again".to_owned());
    }
    (wrong, wire.0.calls.load(Ordering::Acquire))
}
