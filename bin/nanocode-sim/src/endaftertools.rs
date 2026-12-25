use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{
    Nanocode, NanocodeError, PromptRequest, SteerReceiptStatus, Thinking, Tools, backend::Prompt,
};
use nanocode_sync::Atom;
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Ended},
    mocks::{
        Backend, CLAUDE_MODEL, Durability, GEMINI_MODEL, RuntimeConfig, WireResponse,
        build_runtime, codex_function_call, codex_message, codex_output_sse, gemini_sse, scripted,
        spawn_default,
    },
    sqlstore::SimSql,
    steercarry::epoch,
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-00000e0daf7e";
const TOOL: &str = "hold";
const HELD: &str = "HELDMARK";
const PROMPT: &str = "ENDTURN check the ledger";
const REQUEST: &str = "turn-end";
const NEXT_PROMPT: &str = "NEXTTURN what changed";
const NEXT_REQUEST: &str = "turn-after-end";
const UNREAD: [(&str, &str); 2] = [
    ("steer-unread", "UNREADMARK use the second ledger"),
    ("steer-queued", "UNREADMARK reconcile both ledgers"),
];
const STEER_MARK: &str = "UNREADMARK";
const LATE_ID: &str = "steer-late";
const LATE_TEXT: &str = "LATEMARK use the third ledger";
const LATE_MARK: &str = "LATEMARK";
const ANSWER: &str = "ANSWERMARK the ledger balances";
const ANSWER_MARK: &str = "ANSWERMARK";
const NEXT_MARK: &str = "NEXTTURN";
const DONE: &str = "done";
const POLL: Duration = Duration::from_millis(5);
const DETACH_AFTER: Duration = Duration::from_millis(50);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arrival {
    Tools,
    Continued,
    Answer,
    Silent,
    Late,
}

enum Reply {
    Tool(u64),
    Text(&'static str),
}

struct Wire {
    arrival: Arrival,
    calls: AtomicU64,
    bodies: Atom<Vec<String>>,
    held: AtomicBool,
    released: AtomicBool,
}

impl Wire {
    async fn reply(&self, body: &[u8]) -> Reply {
        let number = self.calls.fetch_add(1, Ordering::AcqRel) + 1;
        self.bodies
            .update(|bodies| bodies.push(String::from_utf8_lossy(body).into_owned()));
        match (self.arrival, number) {
            (Arrival::Tools | Arrival::Continued | Arrival::Late, 1) => Reply::Tool(number),
            (Arrival::Late, 2) => {
                self.held.store(true, Ordering::Release);
                Reply::Text(ANSWER)
            }
            (Arrival::Answer | Arrival::Silent, 1) => {
                self.held.store(true, Ordering::Release);
                while !self.released.load(Ordering::Acquire) {
                    nanocode_platform::sleep(POLL).await;
                }
                Reply::Text(if self.arrival == Arrival::Silent {
                    ""
                } else {
                    ANSWER
                })
            }
            _ => Reply::Text(DONE),
        }
    }
}

struct Hold(Arc<Wire>);

impl nanocode::FunctionHandler for Hold {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            if self.0.arrival != Arrival::Late {
                self.0.held.store(true, Ordering::Release);
            }
            while !self.0.released.load(Ordering::Acquire) {
                nanocode_platform::sleep(POLL).await;
            }
            Ok(Value::String(HELD.to_owned()))
        })
    }
}

fn anthropic_events(reply: &Reply) -> String {
    match reply {
        Reply::Tool(number) => crate::server::events(
            CLAUDE_MODEL,
            &format!("end{number}"),
            &json!({"type": "tool_use", "id": format!("toolu_end{number}"), "name": TOOL, "input": {}}),
            Some(json!({"type": "input_json_delta", "partial_json": "{}"})),
            "tool_use",
        ),
        Reply::Text(text) => crate::server::events(
            CLAUDE_MODEL,
            "end-text",
            &json!({"type": "text", "text": ""}),
            Some(json!({"type": "text_delta", "text": text})),
            "end_turn",
        ),
    }
}

async fn respond(backend: Backend, wire: Arc<Wire>, body: Vec<u8>) -> WireResponse {
    let reply = wire.reply(&body).await;
    let sse = match backend {
        Backend::Claude | Backend::Pi => anthropic_events(&reply),
        Backend::Gemini => {
            let part = match reply {
                Reply::Tool(_) => json!({"functionCall": {"name": TOOL, "args": {}}}),
                Reply::Text(text) => json!({"text": text}),
            };
            gemini_sse(part, 1, Some(GEMINI_MODEL))
        }
        Backend::Codex => {
            let number = wire.calls.load(Ordering::Acquire);
            let item = match reply {
                Reply::Tool(number) => codex_function_call(
                    &format!("fc_end{number}"),
                    &format!("call_end{number}"),
                    TOOL,
                    "{}",
                ),
                Reply::Text(text) => codex_message(&format!("msg_end{number}"), text),
            };
            codex_output_sse(&format!("resp_end{number}"), item, 1)
        }
    };
    WireResponse::Sse(sse)
}

fn tools(wire: &Arc<Wire>) -> Result<Tools, String> {
    Tools::builder()
        .without_defaults()
        .tool(nanocode::FunctionTool::new(
            TOOL,
            "Wait until the operator releases the hold",
            json!({"type": "object", "properties": {}}),
            Arc::new(Hold(Arc::clone(wire))),
        ))
        .build()
        .map_err(|error| format!("tools: {error}"))
}

fn runtime(backend: Backend, wire: &Arc<Wire>, kv: &SimSql) -> Result<Nanocode, String> {
    let store =
        nanocode::session_store(kv.store()).map_err(|error| format!("session store: {error}"))?;
    let detaching = wire.arrival == Arrival::Late;
    let mut config = RuntimeConfig::new(
        Durability::Store(store),
        std::env::temp_dir().join("nanocode-sim-end-after-tools"),
    );
    config.thinking = Some(Thinking::Low);
    config.direct_tools = Some(true);
    config.codex_store = (wire.arrival == Arrival::Continued).then_some(true);
    match backend {
        Backend::Pi => config.pi_tools = Some(tools(wire)?),
        _ => config.tools = Some(tools(wire)?),
    }
    config.claude = Some(Box::new(move |harness| {
        harness.configure(move |claude| {
            Ok(match detaching {
                true => claude.async_tools(true).async_tool_yield(DETACH_AFTER),
                false => claude,
            })
        })
    }));
    let wire = Arc::clone(wire);
    build_runtime(
        backend,
        scripted(move |_, body| respond(backend, Arc::clone(&wire), body)),
        config,
    )
}

async fn open(backend: Backend, wire: &Arc<Wire>, kv: &SimSql) -> Result<nanocode::Agent, String> {
    let runtime = runtime(backend, wire, kv)?;
    let (agent, events) = spawn_default(&runtime, backend, SESSION)
        .await
        .map_err(|error| format!("open: {error}"))?;
    drop(events);
    Ok(agent)
}

async fn check_withdrawn(agent: &nanocode::Agent) -> Result<(), String> {
    for (id, text) in UNREAD {
        let receipt = agent
            .steer_receipt(id.to_owned(), Prompt::new(text))
            .await
            .map_err(|error| format!("steer receipt {id}: {error}"))?;
        if receipt != SteerReceiptStatus::Withdrawn {
            return Err(format!(
                "the receipt for {id} was {receipt:?}, not Withdrawn"
            ));
        }
    }
    Ok(())
}

struct Seen {
    first: nanocode::TurnResult,
    late: Result<(), NanocodeError>,
    requests: usize,
    next: nanocode::TurnResult,
}

async fn turns(backend: Backend, wire: &Arc<Wire>, kv: &SimSql) -> Result<Seen, String> {
    let agent = open(backend, wire, kv).await?;
    let turn = agent
        .prompt(PromptRequest::new(PROMPT).request_id(REQUEST))
        .await
        .map_err(|error| format!("turn: {error}"))?;
    while !wire.held.load(Ordering::Acquire) {
        nanocode_platform::sleep(POLL).await;
    }
    for (id, text) in UNREAD {
        turn.steer_with_id(id.to_owned(), Prompt::new(text))
            .await
            .map_err(|error| format!("steer {id}: {error}"))?;
    }
    if wire.arrival == Arrival::Answer && backend != Backend::Pi {
        let (first, _) = UNREAD[0];
        if turn
            .withdraw_steer(first.to_owned())
            .await
            .map_err(|error| format!("withdraw non-tail steer: {error}"))?
        {
            return Err("withdrew the older of two pending steers".to_owned());
        }
    }
    turn.control()
        .end_after_tools()
        .await
        .map_err(|error| format!("end_after_tools: {error}"))?;
    let late = turn
        .steer_with_id(LATE_ID.to_owned(), Prompt::new(LATE_TEXT))
        .await;
    wire.released.store(true, Ordering::Release);
    let first = turn
        .result()
        .await
        .map_err(|error| format!("ended turn: {error}"))?;
    let requests = wire.bodies.get().len();
    check_withdrawn(&agent).await?;
    let next = agent
        .prompt(PromptRequest::new(NEXT_PROMPT).request_id(NEXT_REQUEST))
        .await
        .map_err(|error| format!("next turn: {error}"))?
        .result()
        .await
        .map_err(|error| format!("next turn result: {error}"))?;
    Ok(Seen {
        first,
        late,
        requests,
        next,
    })
}

fn judged(wire: &Wire, arrival: Arrival, seen: &Seen) -> Vec<String> {
    let mut wrong = Vec::new();
    let requests = match arrival {
        Arrival::Late => 2,
        Arrival::Tools | Arrival::Continued | Arrival::Answer | Arrival::Silent => 1,
    };
    if seen.requests != requests {
        wrong.push(format!(
            "the turn asked to end after its tools made {} model requests, not {requests}",
            seen.requests
        ));
    }
    let expected = match arrival {
        Arrival::Tools | Arrival::Continued | Arrival::Silent => "",
        Arrival::Answer | Arrival::Late => ANSWER,
    };
    if seen.first.final_message() != expected {
        wrong.push(format!(
            "the ended turn's final message was {:?}, not {expected:?}",
            seen.first.final_message()
        ));
    }
    if seen.first.usage().is_none() {
        wrong.push("the ended turn reported no usage".to_owned());
    }
    if !matches!(seen.late, Err(NanocodeError::TurnNotSteerable)) {
        wrong.push(format!(
            "a steer after the end request answered {:?}, not TurnNotSteerable",
            seen.late.as_ref().map_err(ToString::to_string)
        ));
    }
    if seen.next.final_message() != DONE {
        wrong.push(format!(
            "the next turn's final message was {:?}",
            seen.next.final_message()
        ));
    }
    let bodies = wire.bodies.get();
    for (index, body) in bodies.iter().enumerate() {
        if body.contains(STEER_MARK) || body.contains(LATE_MARK) {
            wrong.push(format!("model request {} held a steer", index + 1));
        }
    }
    match bodies.last() {
        Some(body) if bodies.len() > seen.requests && body.contains(NEXT_MARK) => {
            if matches!(arrival, Arrival::Tools | Arrival::Continued | Arrival::Late)
                && !body.contains(HELD)
            {
                wrong
                    .push("the next turn's request lacks the ended batch's tool result".to_owned());
            }
            if matches!(arrival, Arrival::Answer | Arrival::Late) && !body.contains(ANSWER_MARK) {
                wrong.push("the next turn's request lacks the ended turn's answer".to_owned());
            }
        }
        _ => wrong.push("the next turn made no model request with its prompt".to_owned()),
    }
    let continued = bodies
        .last()
        .is_some_and(|body| body.contains("\"previous_response_id\":\"resp_end1\""));
    if continued != (arrival == Arrival::Continued) {
        wrong.push(format!(
            "the next turn's request continued the ended turn's response: {continued}"
        ));
    }
    wrong
}

async fn recover(backend: Backend, wire: &Arc<Wire>, kv: &SimSql) -> Result<(), String> {
    let (agent, events) = runtime(backend, wire, kv)?
        .open_session(SESSION)
        .await
        .map_err(|error| format!("reopen: {error}"))?;
    drop(events);
    check_withdrawn(&agent).await?;
    let before = wire.bodies.get().len();
    let mut wake = PromptRequest::new("Resume the ledger").request_id("turn-wake");
    for (id, text) in UNREAD {
        wake = wake.carry_steer(id, Prompt::new(text));
    }
    agent
        .prompt(wake)
        .await
        .map_err(|error| format!("wake: {error}"))?
        .result()
        .await
        .map_err(|error| format!("wake result: {error}"))?;
    let store = nanocode::session_store(kv.store()).map_err(|error| format!("store: {error}"))?;
    let bodies = wire.bodies.get();
    let [body] = &bodies[before..] else {
        return Err("wake did not make exactly one model request".to_owned());
    };
    let mut rest = body.as_str();
    for (id, text) in UNREAD {
        let read = store
            .steer_read(SESSION, id)
            .await
            .map_err(|error| format!("steer_read {id}: {error}"))?;
        if read != Some(true) || body.matches(text).count() != 1 {
            return Err(format!("wake did not carry {id} exactly once"));
        }
        let Some((_, tail)) = rest.split_once(text) else {
            return Err(format!("wake carried {id} out of order"));
        };
        rest = tail;
    }
    Ok(())
}

fn case(seed: u64, clock: &Arc<Clock>, backend: Backend, arrival: Arrival) -> Result<u64, String> {
    let wire = Arc::new(Wire {
        arrival,
        calls: AtomicU64::new(0),
        bodies: Atom::new(Vec::new()),
        held: AtomicBool::new(false),
        released: AtomicBool::new(false),
    });
    let kv = SimSql::open(seed, clock);
    let label = format!("end_after_tools {backend:?} {arrival:?}");
    let seen = match epoch(seed, clock, &label, turns(backend, &wire, &kv)) {
        (Ended::Finished, Some(Ok(seen))) => seen,
        (Ended::Finished, Some(Err(error))) => return Err(format!("{label}: {error}")),
        (ended, _) => return Err(format!("{label}: ended {ended:?} without a result")),
    };
    let wrong = judged(&wire, arrival, &seen);
    if !wrong.is_empty() {
        return Err(format!("{label}: {}", wrong.join("; ")));
    }
    if matches!(arrival, Arrival::Tools | Arrival::Continued) && backend != Backend::Pi {
        match epoch(seed, clock, &label, recover(backend, &wire, &kv)) {
            (Ended::Finished, Some(Ok(()))) => {}
            (Ended::Finished, Some(Err(error))) => return Err(format!("{label}: {error}")),
            (ended, _) => return Err(format!("{label}: wake ended {ended:?} without a result")),
        }
    }
    Ok(wire.calls.load(Ordering::Acquire))
}

pub fn check(seed: u64, clock: &Arc<Clock>) -> Result<u64, String> {
    let mut calls = 0;
    let mut wrong = Vec::new();
    for backend in [
        Backend::Claude,
        Backend::Codex,
        Backend::Gemini,
        Backend::Pi,
    ] {
        let arrivals: &[Arrival] = match backend {
            Backend::Claude => &[
                Arrival::Tools,
                Arrival::Answer,
                Arrival::Silent,
                Arrival::Late,
            ],
            Backend::Codex => &[Arrival::Tools, Arrival::Continued, Arrival::Answer],
            Backend::Gemini | Backend::Pi => &[Arrival::Tools, Arrival::Answer],
        };
        for &arrival in arrivals {
            match case(seed, clock, backend, arrival) {
                Ok(count) => calls += count,
                Err(error) => wrong.push(error),
            }
        }
    }
    if wrong.is_empty() {
        Ok(calls)
    } else {
        Err(wrong.join(" | "))
    }
}
