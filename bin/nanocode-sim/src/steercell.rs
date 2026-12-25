use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{PromptRequest, SteerPriority, Thinking, Tools, backend::Prompt};
use nanocode_code_mode::{
    ToolContext, ToolDefinition, ToolOutputBody,
    embedded::{CodeModeExecution, CodeModeHost, CodeModeHostError, HostFuture},
};
use nanocode_gatelog::MemoryGates;
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    mocks::{
        self, CLAUDE_MODEL, Durability, GEMINI_MODEL, RuntimeConfig, WireResponse, build_runtime,
        codex_function_call, codex_message, codex_sse, gate_facts, gemini_sse, scripted,
        spawn_default,
    },
    sqlstore::SimSql,
    steercarry::epoch,
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-00000ce11a7e";
const PYTHON: &str = "python";
const CODE: &str = "print(ledger())";
const HELD: &str = "CELLDONEMARK";
const INTERRUPTED: &str = "CELLINTERRUPTEDMARK";
const WRITING: &str = "CELLWRITINGMARK";
const WRITTEN: &str = " written";
const PROMPT: &str = "CELLTURN check the ledger";
const REQUEST: &str = "turn-cell";
const STEER_ID: &str = "steer-cell";
const STEER_TEXT: &str = "CELLSTEERMARK use the second ledger";
const STEER_MARK: &str = "CELLSTEERMARK";
const DONE: &str = "done";
const POLL: Duration = Duration::from_millis(5);
const SETTLE: Duration = Duration::from_millis(50);
const WITHIN_SETTLE: Duration = Duration::from_millis(10);
const BEYOND_SETTLE: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Cell,
    Output,
    Silent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Claude,
    Codex,
    CodexGated,
    CodexFacts,
    Gemini,
    Pi,
}

impl Backend {
    const fn provider(self) -> mocks::Backend {
        match self {
            Self::Claude => mocks::Backend::Claude,
            Self::Codex | Self::CodexGated | Self::CodexFacts => mocks::Backend::Codex,
            Self::Gemini => mocks::Backend::Gemini,
            Self::Pi => mocks::Backend::Pi,
        }
    }
}

struct Wire {
    phase: Phase,
    calls: AtomicU64,
    bodies: Atom<Vec<String>>,
    started: AtomicBool,
    released: AtomicBool,
    preempts: AtomicU64,
    before_release: AtomicU64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reply {
    Cell,
    Writing,
    Silent,
    Done,
}

impl Wire {
    fn reply(&self, body: &[u8]) -> Reply {
        let number = self.calls.fetch_add(1, Ordering::AcqRel) + 1;
        self.bodies
            .update(|bodies| bodies.push(String::from_utf8_lossy(body).into_owned()));
        match (number, self.phase) {
            (1, Phase::Cell) => Reply::Cell,
            (1, Phase::Output) => Reply::Writing,
            (1, Phase::Silent) => Reply::Silent,
            _ => Reply::Done,
        }
    }

    async fn hold(&self, reply: Reply) {
        if reply != Reply::Silent {
            return;
        }
        self.started.store(true, Ordering::Release);
        while !self.released.load(Ordering::Acquire) {
            nanocode_platform::sleep(POLL).await;
        }
    }
}

fn whole((head, held): (String, Option<String>)) -> (String, Option<String>) {
    (head + held.as_deref().unwrap_or_default(), None)
}

fn into_response(wire: &Arc<Wire>, (head, held): (String, Option<String>)) -> WireResponse {
    match held {
        None => WireResponse::Sse(head),
        Some(tail) => {
            let on_start = Arc::clone(wire);
            let wait = Arc::clone(wire);
            WireResponse::Split {
                head,
                on_head: Box::new(move || on_start.started.store(true, Ordering::Release)),
                tail: Box::pin(async move {
                    while !wait.released.load(Ordering::Acquire) {
                        nanocode_platform::sleep(POLL).await;
                    }
                    tail
                }),
            }
        }
    }
}

fn held_at(sse: &str, at: &str) -> (String, Option<String>) {
    let index = sse
        .find(at)
        .expect("the held Messages stream has the event it is held at");
    (sse[..index].to_owned(), Some(sse[index..].to_owned()))
}

struct Cell(Arc<Wire>);

impl CodeModeHost for Cell {
    fn tool_definitions(
        &self,
        _session_id: &str,
    ) -> Result<Vec<ToolDefinition>, CodeModeHostError> {
        Ok(Vec::new())
    }

    fn execute<'a>(
        &'a self,
        _source: &'a str,
        _context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async move {
            self.0.started.store(true, Ordering::Release);
            let (text, success) = loop {
                if self.0.preempts.load(Ordering::Acquire) > 0 {
                    break (format!("Script interrupted\nOutput:\n{INTERRUPTED}"), false);
                }
                if self.0.released.load(Ordering::Acquire) {
                    break (HELD.to_owned(), true);
                }
                nanocode_platform::sleep(POLL).await;
            };
            Ok(CodeModeExecution {
                cell: None,
                output: ToolOutputBody::Text(text),
                success,
                nested_calls: Vec::new(),
                notifications: Vec::new(),
                truncated: false,
            })
        })
    }

    fn execute_with_local_tools<'a>(
        &'a self,
        source: &'a str,
        context: ToolContext<'a>,
        _tools: Vec<Arc<dyn nanocode_code_mode::Tool>>,
        _observer: Option<&'a mut dyn nanocode_code_mode::embedded::CodeModeObserver>,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        self.execute(source, context)
    }

    fn preempt_turn<'a>(
        &'a self,
        _session_id: &'a str,
    ) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        self.0.preempts.fetch_add(1, Ordering::AcqRel);
        Box::pin(async { Ok(()) })
    }
}

fn anthropic_events(reply: Reply) -> (String, Option<String>) {
    match reply {
        Reply::Cell => (
            crate::server::events(
                CLAUDE_MODEL,
                "cell1",
                &json!({"type": "tool_use", "id": "toolu_cell1", "name": PYTHON, "input": {}}),
                Some(
                    json!({"type": "input_json_delta", "partial_json": json!({"code": CODE}).to_string()}),
                ),
                "tool_use",
            ),
            None,
        ),
        Reply::Writing => held_at(
            &crate::server::events(
                CLAUDE_MODEL,
                "cell-writing",
                &json!({"type": "text", "text": ""}),
                Some(json!({"type": "text_delta", "text": WRITING})),
                "end_turn",
            ),
            "event: content_block_stop",
        ),
        Reply::Silent => whole(anthropic_events(Reply::Writing)),
        Reply::Done => (
            crate::server::events(
                CLAUDE_MODEL,
                "cell-text",
                &json!({"type": "text", "text": ""}),
                Some(json!({"type": "text_delta", "text": DONE})),
                "end_turn",
            ),
            None,
        ),
    }
}

async fn respond(provider: mocks::Backend, wire: Arc<Wire>, body: Vec<u8>) -> WireResponse {
    let reply = wire.reply(&body);
    let number = wire.calls.load(Ordering::Acquire);
    wire.hold(reply).await;
    let body = match provider {
        mocks::Backend::Claude | mocks::Backend::Pi => anthropic_events(reply),
        mocks::Backend::Gemini => {
            let last = |part: Value| gemini_sse(part, 1, Some(GEMINI_MODEL));
            let writing = || {
                let chunk = json!({
                    "candidates": [{"content": {"role": "model", "parts": [{"text": WRITING}]}}],
                    "modelVersion": GEMINI_MODEL,
                });
                (
                    format!("data: {chunk}\n\n"),
                    Some(last(json!({"text": WRITTEN}))),
                )
            };
            match reply {
                Reply::Cell => (
                    last(json!({"functionCall": {"name": PYTHON, "args": {"code": CODE}}})),
                    None,
                ),
                Reply::Writing => writing(),
                Reply::Silent => whole(writing()),
                Reply::Done => (last(json!({"text": DONE})), None),
            }
        }
        mocks::Backend::Codex => {
            let id = format!("resp_cell{number}");
            let msg_id = format!("msg_cell{number}");
            let item = match reply {
                Reply::Cell => codex_function_call(
                    "fc_cell1",
                    "call_cell1",
                    PYTHON,
                    &json!({"code": CODE}).to_string(),
                ),
                Reply::Writing | Reply::Silent => {
                    codex_message(&msg_id, &format!("{WRITING}{WRITTEN}"))
                }
                Reply::Done => codex_message(&msg_id, DONE),
            };
            let created = codex_sse(&[json!({"type": "response.created", "response": {"id": id}})]);
            let rest = codex_sse(&[
                json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
                json!({"type": "response.completed", "response": {"id": id, "status": "completed", "output": [], "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}),
            ]);
            let delta = codex_sse(&[
                json!({"type": "response.output_text.delta", "output_index": 0, "delta": WRITING}),
            ]);
            match reply {
                Reply::Writing => (created + &delta, Some(rest)),
                Reply::Silent => (created + &delta + &rest, None),
                Reply::Cell | Reply::Done => (created + &rest, None),
            }
        }
    };
    into_response(&wire, body)
}

fn tools(wire: &Arc<Wire>) -> Result<Tools, String> {
    Tools::builder()
        .without_defaults()
        .code_mode_host(Cell(Arc::clone(wire)))
        .build()
        .map_err(|error| format!("tools: {error}"))
}

async fn open(backend: Backend, wire: &Arc<Wire>, kv: &SimSql) -> Result<nanocode::Agent, String> {
    let provider = backend.provider();
    let durability = match backend {
        Backend::CodexFacts => Durability::Gates(gate_facts(
            mocks::Backend::Codex,
            &Arc::new(MemoryGates::new()),
        )),
        Backend::Claude | Backend::Codex | Backend::CodexGated | Backend::Gemini | Backend::Pi => {
            Durability::Store(
                nanocode::session_store(kv.store())
                    .map_err(|error| format!("session store: {error}"))?,
            )
        }
    };
    let mut config = RuntimeConfig::new(
        durability,
        std::env::temp_dir().join("nanocode-sim-steer-cell"),
    );
    config.thinking = Some(Thinking::Low);
    config.direct_tools = Some(false);
    match provider {
        mocks::Backend::Pi => config.pi_tools = Some(tools(wire)?),
        _ => config.tools = Some(tools(wire)?),
    }
    let wire = Arc::clone(wire);
    let runtime = build_runtime(
        provider,
        scripted(move |_, body| respond(provider, Arc::clone(&wire), body)),
        config,
    )?;
    let (agent, events) = spawn_default(&runtime, provider, SESSION)
        .await
        .map_err(|error| format!("open: {error}"))?;
    drop(events);
    Ok(agent)
}

async fn turn(
    backend: Backend,
    priority: SteerPriority,
    wire: &Arc<Wire>,
    kv: &SimSql,
) -> Result<nanocode::TurnResult, String> {
    let agent = open(backend, wire, kv).await?;
    let turn = agent
        .prompt(PromptRequest::new(PROMPT).request_id(REQUEST))
        .await
        .map_err(|error| format!("turn: {error}"))?;
    while !wire.started.load(Ordering::Acquire) {
        nanocode_platform::sleep(POLL).await;
    }
    turn.steer_with_priority(STEER_ID.to_owned(), Prompt::new(STEER_TEXT), priority)
        .await
        .map_err(|error| format!("steer: {error}"))?;
    nanocode_platform::sleep(SETTLE).await;
    wire.before_release
        .store(wire.calls.load(Ordering::Acquire), Ordering::Release);
    wire.released.store(true, Ordering::Release);
    turn.result()
        .await
        .map_err(|error| format!("turn result: {error}"))
}

const fn interrupts(priority: SteerPriority) -> bool {
    match priority {
        SteerPriority::Now => true,
        SteerPriority::Next => false,
        SteerPriority::NextWithin(after) => after.as_nanos() < SETTLE.as_nanos(),
    }
}

const fn cuts(backend: Backend, priority: SteerPriority) -> bool {
    matches!(priority, SteerPriority::Now) && !matches!(backend, Backend::CodexGated)
}

fn judged(
    wire: &Wire,
    (backend, priority): (Backend, SteerPriority),
    result: &nanocode::TurnResult,
) -> Vec<String> {
    let mut wrong = Vec::new();
    let cuts = wire.phase != Phase::Cell && cuts(backend, priority);
    let output = match wire.phase {
        Phase::Cell => {
            let preempts = wire.preempts.load(Ordering::Acquire);
            let interrupts = interrupts(priority);
            if interrupts && preempts == 0 {
                wrong.push("the steer did not interrupt the running Python cell".to_owned());
            }
            if !interrupts && preempts > 0 {
                wrong.push(format!(
                    "a steer preempted the running Python cell {preempts} times"
                ));
            }
            if interrupts { INTERRUPTED } else { HELD }
        }
        Phase::Output | Phase::Silent => {
            let before = wire.before_release.load(Ordering::Acquire);
            if cuts && before != 2 {
                wrong.push(format!(
                    "{before} model requests before the held output was released: the steer did not cut the model output"
                ));
            }
            if !cuts && before != 1 {
                wrong.push(format!(
                    "{before} model requests before the held output was released: the steer cut the model output"
                ));
            }
            WRITING
        }
    };
    if result.final_message() != DONE {
        wrong.push(format!(
            "the turn's final message was {:?}, not {DONE:?}",
            result.final_message()
        ));
    }
    let bodies = wire.bodies.get();
    if bodies.len() != 2 {
        wrong.push(format!("{} model requests, not 2", bodies.len()));
        return wrong;
    }
    if bodies[0].contains(STEER_MARK) {
        wrong.push("the first model request held the steer".to_owned());
    }
    let body = &bodies[1];
    if body.matches(STEER_MARK).count() != 1 {
        wrong.push("the second model request did not hold the steer once".to_owned());
    }
    match (body.find(output), body.find(STEER_MARK)) {
        (Some(at), Some(steer)) if at < steer => {}
        (None, _) if cuts => {}
        (at, steer) => wrong.push(format!(
            "the steer at {steer:?} does not follow the {output} output at {at:?}"
        )),
    }
    wrong
}

fn case(
    seed: u64,
    clock: &Arc<Clock>,
    (phase, backend, priority): (Phase, Backend, SteerPriority),
) -> Result<u64, String> {
    let wire = Arc::new(Wire {
        phase,
        calls: AtomicU64::new(0),
        bodies: Atom::new(Vec::new()),
        started: AtomicBool::new(false),
        released: AtomicBool::new(false),
        preempts: AtomicU64::new(0),
        before_release: AtomicU64::new(0),
    });
    let kv = SimSql::open(seed, clock);
    let label = format!("steer_cell {phase:?} {backend:?} {priority:?}");
    nanocode_backend_codex::sim::release_model_cut(backend == Backend::Codex);
    let ended = epoch(seed, clock, &label, turn(backend, priority, &wire, &kv));
    nanocode_backend_codex::sim::release_model_cut(false);
    let result = match ended {
        (Ended::Finished, Some(Ok(result))) => result,
        (Ended::Finished, Some(Err(error))) => return Err(format!("{label}: {error}")),
        (ended, _) => return Err(format!("{label}: ended {ended:?} without a result")),
    };
    let wrong = judged(&wire, (backend, priority), &result);
    if wrong.is_empty() {
        Ok(wire.calls.load(Ordering::Acquire))
    } else {
        Err(format!("{label}: {}", wrong.join("; ")))
    }
}

pub fn check(seed: u64, clock: &Arc<Clock>) -> Result<u64, String> {
    let mut calls = 0;
    let mut wrong = Vec::new();
    for phase in [Phase::Cell, Phase::Output, Phase::Silent] {
        for backend in [
            Backend::Claude,
            Backend::Codex,
            Backend::CodexGated,
            Backend::CodexFacts,
            Backend::Gemini,
            Backend::Pi,
        ] {
            for priority in [
                SteerPriority::Now,
                SteerPriority::Next,
                SteerPriority::NextWithin(WITHIN_SETTLE),
                SteerPriority::NextWithin(BEYOND_SETTLE),
            ] {
                match case(seed, clock, (phase, backend, priority)) {
                    Ok(count) => calls += count,
                    Err(error) => wrong.push(error),
                }
            }
        }
    }
    if wrong.is_empty() {
        Ok(calls)
    } else {
        Err(wrong.join(" | "))
    }
}
