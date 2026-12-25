use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

use nanocode::{
    Agent, ClaudeClient, Nanocode, PromptRequest, Thinking, Tools,
    claude::transport::SenderTransport,
    http::{BoxFuture, Error, Request, Response, Sender},
};
use nanocode_durability_core::{StoreError, StoreFuture};
use nanocode_gatelog::{
    ChunkKey, ChunkSink, Codec, Encoded, GateError, GateStore, Hash, Head, LiveSink, MemoryGates,
    Session, ThinkingRetention, Tip,
};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_sync::{Atom, Slot};

use super::{BASE_URL, NoEffects, Reply, claude_events};
use crate::{
    executor::{Clock, Ended},
    steercarry::{epoch, event_stream},
};

const SESSION: &str = "0190f5a2-7c1e-7000-8000-0000000057a9";
const FIRST: &str = "mark-first";
const LOST: &str = "mark-lost";
const NEXT: &str = "mark-next";
const LAST: &str = "mark-last";
const ANSWERS: [&str; 5] = [
    "answer-1.",
    "answer-2.",
    "answer-3.",
    "answer-4.",
    "answer-5.",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Append {
    TurnEnd,
    Compaction,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Host {
    Prompts,
    Prepares,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Message {
    Retried,
    New,
    Taken,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Case {
    append: Append,
    host: Host,
    message: Message,
    applied: bool,
}

pub(super) fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for host in [Host::Prompts, Host::Prepares] {
        for applied in [true, false] {
            for (append, message) in [
                (Append::TurnEnd, Message::Retried),
                (Append::TurnEnd, Message::New),
                (Append::Compaction, Message::New),
                (Append::TurnEnd, Message::Taken),
            ] {
                cases.push(Case {
                    append,
                    host,
                    message,
                    applied,
                });
            }
        }
    }
    cases
}

#[derive(Default)]
pub(super) struct Store {
    gates: Arc<MemoryGates>,
    down: AtomicBool,
    lost: Atom<Option<(u64, bool)>>,
}

fn down() -> StoreError {
    StoreError::Backend("the simulated store is down".to_owned())
}

impl Store {
    pub(super) fn lose(&self, nth: u64, applied: bool) {
        self.lost.set(Some((nth, applied)));
    }

    pub(super) fn recover(&self) -> bool {
        self.lost.set(None);
        self.down.swap(false, Ordering::AcqRel)
    }

    fn losing(&self) -> Option<bool> {
        self.lost.update(|lost| match lost {
            Some((1, applied)) => {
                let applied = *applied;
                *lost = None;
                Some(applied)
            }
            Some((nth, _)) => {
                *nth -= 1;
                None
            }
            None => None,
        })
    }

    fn up(&self) -> Result<(), StoreError> {
        match self.down.load(Ordering::Acquire) {
            true => Err(down()),
            false => Ok(()),
        }
    }
}

impl GateStore for Store {
    fn claim<'a>(&'a self, session: &'a Session) -> StoreFuture<'a, Result<Head, StoreError>> {
        Box::pin(async move {
            self.up()?;
            self.gates.claim(session).await
        })
    }

    fn tip<'a>(&'a self, session: &'a Session) -> StoreFuture<'a, Result<Option<Tip>, StoreError>> {
        Box::pin(async move {
            self.up()?;
            self.gates.tip(session).await
        })
    }

    fn append<'a>(
        &'a self,
        session: &'a Session,
        head: Head,
        gate: &'a Encoded,
    ) -> StoreFuture<'a, Result<Head, GateError>> {
        Box::pin(async move {
            self.up().map_err(GateError::Backend)?;
            match self.losing() {
                Some(applied) => {
                    self.down.store(true, Ordering::Release);
                    if applied {
                        self.gates.append(session, head, gate).await?;
                    }
                    Err(GateError::Backend(down()))
                }
                None => self.gates.append(session, head, gate).await,
            }
        })
    }

    fn live<'a>(
        &'a self,
        session: &'a Session,
        sink: &'a mut dyn LiveSink,
    ) -> StoreFuture<'a, Result<Head, StoreError>> {
        Box::pin(async move {
            self.up()?;
            self.gates.live(session, sink).await
        })
    }

    fn chunks<'a>(
        &'a self,
        session: &'a Session,
        keys: &'a [ChunkKey],
        sink: &'a mut dyn ChunkSink,
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.gates.chunks(session, keys, sink)
    }

    fn template<'a>(
        &'a self,
        digest: &'a Hash,
    ) -> StoreFuture<'a, Result<Option<Vec<u8>>, StoreError>> {
        self.gates.template(digest)
    }

    fn put_template<'a>(
        &'a self,
        digest: &'a Hash,
        body: &'a [u8],
    ) -> StoreFuture<'a, Result<(), StoreError>> {
        self.gates.put_template(digest, body)
    }
}

#[derive(Default)]
struct Wire {
    sent: Atom<Vec<String>>,
    losing: Slot<(Arc<Store>, bool)>,
}

struct Model(Arc<Wire>);

impl Sender for Model {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            nanocode_platform::sleep(Duration::from_millis(10)).await;
            let body = request.body.collect().await?;
            let body = String::from_utf8_lossy(&body).into_owned();
            let number = self.0.sent.update(|sent| {
                sent.push(body.clone());
                sent.len()
            });
            if let Some((store, applied)) = self.0.losing.take() {
                store.lose(1, applied);
            }
            let body = claude_events(number, &Reply::Text(ANSWERS[number - 1]));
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

pub(super) fn failed<E: std::fmt::Display>(what: &str) -> impl Fn(E) -> String + '_ {
    move |error| format!("{what}: {error}")
}

fn process(store: &Arc<Store>, wire: &Arc<Wire>) -> Result<Nanocode, String> {
    let facts = Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(store) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(8),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(nanocode::claude::durability::ClaudeExtract::new(Vec::new())),
        tools: Arc::new(NoEffects),
        workspace: None,
    }));
    let tools = Tools::builder()
        .without_defaults()
        .build()
        .map_err(failed("tools"))?;
    let client = ClaudeClient::messages_api(
        BASE_URL,
        "sk-sim",
        Duration::from_secs(10),
        Duration::from_secs(600),
    )
    .map_err(failed("claude client"))?
    .with_transport(SenderTransport(Model(Arc::clone(wire))));
    Nanocode::builder(crate::context())
        .tools(tools)
        .runner_management(false)
        .thinking(Thinking::Low)
        .workspace(std::env::temp_dir())
        .gates(facts)
        .claude(nanocode::ClaudeHarness::new(client).direct_tools_for(|_| false))
        .build()
        .map_err(failed("runtime build"))
}

async fn ask(
    runtime: &Nanocode,
    agent: &Agent,
    host: Host,
    message: &str,
) -> Result<String, String> {
    if host == Host::Prepares {
        runtime
            .prepare_serial_turn_with_status(agent, message)
            .await
            .map_err(failed("prepare"))?;
    }
    agent
        .prompt(PromptRequest::new(message).request_id(message))
        .await
        .map_err(failed(message))?
        .result()
        .await
        .map(|result| result.final_message)
        .map_err(failed(message))
}

async fn verify(store: Arc<Store>, wire: Arc<Wire>, case: Case) -> Result<(), String> {
    let runtime = process(&store, &wire)?;
    let (agent, _events) = runtime
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(failed("spawn"))?;
    ask(&runtime, &agent, case.host, FIRST).await?;
    wire.losing.put((Arc::clone(&store), case.applied));
    let lost = match case.append {
        Append::TurnEnd => ask(&runtime, &agent, case.host, LOST).await.is_err(),
        Append::Compaction => agent.compact().await.is_err(),
    };
    if !store.recover() || !lost {
        return Err("the append that lost its answer was reported as stored".to_owned());
    }
    let asked = wire.sent.read(Vec::len);
    match case.message {
        Message::Retried => {
            let answer = ask(&runtime, &agent, case.host, LOST).await;
            let calls = wire.sent.read(Vec::len) - asked;
            if calls != usize::from(!case.applied) {
                return Err(format!("the retried message made {calls} model calls"));
            }
            match answer {
                Ok(answer) if !case.applied && answer == ANSWERS[asked] => {}
                Err(error) if case.applied && error.ends_with("already finished") => {}
                answer => return Err(format!("the retried message ended {answer:?}")),
            }
        }
        Message::New => {
            ask(&runtime, &agent, case.host, NEXT).await?;
        }
        Message::Taken => {
            let taker = process(&store, &wire)?;
            let (taken, _events) = taker
                .spawn()
                .session_id(SESSION)
                .build()
                .await
                .map_err(failed("open on the second host"))?;
            ask(&taker, &taken, case.host, NEXT).await?;
            let asked = wire.sent.read(Vec::len);
            if ask(&runtime, &agent, case.host, LAST).await.is_ok()
                || wire.sent.read(Vec::len) != asked
            {
                return Err("the first host took the session back".to_owned());
            }
            ask(&taker, &taken, case.host, LAST).await?;
            taken.shutdown().await.map_err(failed("second shutdown"))?;
            return taker
                .shutdown()
                .await
                .map_err(failed("second runtime shutdown"));
        }
    }
    ask(&runtime, &agent, case.host, LAST).await?;
    let sent = wire
        .sent
        .read(|sent| sent.last().cloned())
        .unwrap_or_default();
    let count = |mark: &str| sent.matches(mark).count();
    let compacted = case.append == Append::Compaction && case.applied;
    let expected = [
        (FIRST, usize::from(!compacted)),
        (NEXT, usize::from(case.message == Message::New)),
        (LAST, 1),
    ];
    if let Some((mark, times)) = expected.iter().find(|(mark, times)| count(mark) != *times) {
        return Err(format!(
            "the last request holds {mark} {} times instead of {times}",
            count(mark)
        ));
    }
    if case.append == Append::TurnEnd && (case.applied || case.message == Message::Retried) {
        for mark in [LOST, "answer-2."] {
            let times = usize::from(mark == LOST || case.applied);
            if count(mark) != times {
                return Err(format!(
                    "the last request holds {mark} {} times instead of {times}",
                    count(mark)
                ));
            }
        }
    }
    agent.shutdown().await.map_err(failed("shutdown"))?;
    runtime.shutdown().await.map_err(failed("runtime shutdown"))
}

pub(super) fn simulate_case(seed: u64, case: Case) -> (Vec<String>, u64) {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let wire = Arc::new(Wire::default());
    let run = epoch(
        seed,
        &clock,
        &format!("host_interrupt unresolved {case:?}"),
        verify(Arc::new(Store::default()), Arc::clone(&wire), case),
    );
    let wrong = match run {
        (Ended::Finished, Some(Ok(()))) => Vec::new(),
        (Ended::Finished, Some(Err(error))) => vec![error],
        (ended, _) => vec![format!("the unresolved append ended {ended:?}")],
    };
    (wrong, wire.sent.read(|sent| sent.len() as u64))
}
