use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    task::{Context, Poll, Waker},
    time::Duration,
};

use nanocode_code_mode::{
    ToolDefinition, ToolOutput, ToolOutputBody,
    embedded::{
        CodeModeExecution, CodeModeHost, CodeModeHostError, CodeModeObserver, HandCalls,
        HostFuture, OwnedToolContext,
    },
    remote::{
        DetachedObservers, ExecutorOptions, HAND_RESTARTED, HandActivity, HandBrain,
        HandConnection, HandCore, HandHost, HandSession, RemoteCatalog, RemoteClient,
        RemoteCodeModeHost, RemoteDelivery, RemoteFrame, RemoteLink, RemoteTransport,
    },
};
use nanocode_sync::{Atom, Signal, Slot, mpsc};
use nanocode_tool_runtime::remote::{RedialLeg, RedialLink, Redialed, Redialer, Sent};
use serde_json::{Value, json};

use super::{
    CellCallsMutation, Clock, cell_context,
    stubs::{idle_hand_session, plain_hand_host},
};
use crate::rng::Rng;

const FRAME_BYTES: usize = 1_048_576;
const CALL_TIMEOUT: Duration = Duration::from_secs(30);
const HELD: Duration = Duration::from_secs(3_600);
const SEVERED: &str = "the simulator severed the hand link";
const UNREACHABLE: &str = "the simulator's hand is unreachable";
const SPINS_MAX: u64 = 200_000;
const NS_PER_MS: u64 = 1_000_000;
const ASK: &str = "ask ";
const ELSEWHERE: &str = "elsewhere";
const ANSWERED: &str = "the other hand answered";

#[derive(Default)]
struct HeldExecution {
    started: Signal,
    release: Signal,
}

pub(crate) async fn retirement() -> Result<(), String> {
    use nanocode_code_mode::remote::{RemoteContext, RemoteOperation};
    let held = Arc::new(HeldExecution::default());
    let host = SleepHost {
        started: Arc::default(),
        asked: Arc::default(),
        held: Some(Arc::clone(&held)),
    };
    let (core, driver) = HandCore::new(
        Arc::new(host),
        ExecutorOptions::default(),
        HandActivity::new(Vec::new()),
    );
    let task = nanocode_platform::spawn_task(driver);
    let (wire, mut replies) = mpsc::unbounded_channel();
    let connection = core.connect(wire, FRAME_BYTES);
    let send = |id, operation| {
        core.receive(
            connection.id,
            RemoteFrame::Request {
                id,
                operation,
                max_frame_bytes: None,
                resumable: false,
                extend_yield: false,
            },
        )
    };
    let result = nanocode_platform::timeout(CALL_TIMEOUT, async {
        send(
            1,
            RemoteOperation::Execute {
                source: "held".into(),
                context: RemoteContext::new("session".into(), "cell".into(), Some("turn".into())),
                local_tools: Vec::new(),
                local_tools_key: None,
                hand: None,
                selected_tools: None,
            },
        );
        held.started.wait().await;
        send(
            2,
            RemoteOperation::RetireTurn {
                session_id: "session".into(),
                turn_id: Some("turn".into()),
            },
        );
        send(
            3,
            RemoteOperation::BeginTurn {
                session_id: "session".into(),
            },
        );
        for expected in [3, 1, 2] {
            let text = replies
                .recv()
                .await
                .ok_or("hand stopped during retirement")?;
            let reply = RemoteFrame::decode(&text, FRAME_BYTES).map_err(|e| e.to_string())?;
            let RemoteFrame::Reply { id, result: Ok(_) } = reply else {
                return Err(format!("unexpected retirement reply: {text}"));
            };
            if id != expected {
                return Err(format!(
                    "retirement response {id} arrived before {expected}"
                ));
            }
            if id == 3 {
                held.release.fire();
            }
        }
        Ok(())
    })
    .await;
    held.release.fire();
    core.reset().await;
    task.abort();
    result.map_err(|_| "retirement did not settle".to_owned())?
}

struct SleepHost {
    held: Option<Arc<HeldExecution>>,
    started: Arc<AtomicU64>,
    asked: Arc<AtomicU64>,
}

impl HandHost for SleepHost {
    fn definitions(&self) -> HostFuture<'_, Vec<ToolDefinition>> {
        Box::pin(async {
            vec![ToolDefinition::function(
                "Sleep",
                "Sleeps for ms milliseconds",
                json!({ "type": "object", "properties": { "ms": { "type": "number" } } }),
            )]
        })
    }

    fn workspace(&self) -> Option<String> {
        Some("/sim/resume".to_owned())
    }

    fn open(
        &self,
        _session_id: &str,
        _excluded: Vec<String>,
        brain: HandBrain,
    ) -> Result<Arc<dyn HandSession>, CodeModeHostError> {
        Ok(Arc::new(SleepSession {
            held: self.held.clone(),
            started: Arc::clone(&self.started),
            asked: Arc::clone(&self.asked),
            hands: brain.hand_calls(),
        }))
    }

    plain_hand_host!();
}

struct SleepSession {
    held: Option<Arc<HeldExecution>>,
    started: Arc<AtomicU64>,
    asked: Arc<AtomicU64>,
    hands: Arc<dyn HandCalls>,
}

impl HandSession for SleepSession {
    fn execute<'a>(
        &'a self,
        source: &'a str,
        context: OwnedToolContext,
        _observer: &'a mut dyn CodeModeObserver,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        if let Some(held) = &self.held {
            return Box::pin(async move {
                held.started.fire();
                held.release.wait().await;
                Ok(CodeModeExecution {
                    cell: None,
                    output: ToolOutputBody::Text("completed".into()),
                    success: true,
                    nested_calls: Vec::new(),
                    notifications: Vec::new(),
                    truncated: false,
                    provider_media: false,
                })
            });
        }
        let Some(ms) = source
            .strip_prefix(ASK)
            .and_then(|ms| ms.parse::<u64>().ok())
        else {
            return Box::pin(async {
                Err(CodeModeHostError::new("the resume hand runs no cells"))
            });
        };
        self.started.fetch_add(1, Ordering::SeqCst);
        let hands = Arc::clone(&self.hands);
        let counted = Arc::clone(&self.asked);
        Box::pin(async move {
            nanocode_platform::sleep(Duration::from_millis(ms)).await;
            counted.fetch_add(1, Ordering::SeqCst);
            let asked = hands
                .call(ELSEWHERE, "Echo", json!({}), context.as_context())
                .await;
            Ok(CodeModeExecution {
                cell: None,
                output: asked.output,
                success: true,
                nested_calls: Vec::new(),
                notifications: Vec::new(),
                truncated: false,
                provider_media: false,
            })
        })
    }

    fn call<'a>(
        &'a self,
        name: &'a str,
        input: Value,
        _context: OwnedToolContext,
    ) -> HostFuture<'a, ToolOutput> {
        self.started.fetch_add(1, Ordering::SeqCst);
        let ms = input.get("ms").and_then(Value::as_u64).unwrap_or(0);
        Box::pin(async move {
            nanocode_platform::sleep(Duration::from_millis(ms)).await;
            ToolOutput::text(format!("{name}-done-{ms}ms"))
        })
    }

    idle_hand_session!();
}

type FromHand = Arc<Slot<mpsc::UnboundedReceiver<String>>>;

struct MemoryLeg {
    core: HandCore,
    id: u64,
    from_hand: FromHand,
    cut: Arc<Signal>,
    _connection: Slot<HandConnection>,
}

impl RedialLeg for MemoryLeg {
    fn send(&self, texts: Vec<String>) -> Sent {
        if self.cut.is_fired() {
            return Sent::Unsent(texts, CodeModeHostError::new(SEVERED));
        }
        for text in texts {
            match serde_json::from_str::<RemoteFrame>(&text) {
                Ok(frame) => self.core.receive(self.id, frame),
                Err(issue) => return Sent::Partly(CodeModeHostError::new(issue.to_string())),
            }
        }
        Sent::All
    }

    fn receive(&self) -> HostFuture<'_, Result<Vec<String>, CodeModeHostError>> {
        Box::pin(async move {
            let mut rx = self
                .from_hand
                .take()
                .ok_or_else(|| CodeModeHostError::new("the leg is already receiving"))?;
            let next = nanocode_sync::select! {
                text = rx.recv() => Some(text),
                () = self.cut.wait() => None,
            };
            let _ = self.from_hand.put(rx);
            match next {
                Some(Some(text)) => Ok(vec![text]),
                Some(None) => Err(CodeModeHostError::new("the hand closed its link")),
                None => Err(CodeModeHostError::new(SEVERED)),
            }
        })
    }

    fn close(&self) -> HostFuture<'_, ()> {
        self.cut.fire();
        Box::pin(async {})
    }
}

struct Plain(MemoryLeg);

impl RemoteLink for Plain {
    fn send(
        &self,
        frames: Vec<RemoteFrame>,
        _delivery: RemoteDelivery,
    ) -> HostFuture<'_, Result<(), CodeModeHostError>> {
        let texts = frames
            .iter()
            .map(|frame| frame.encode(FRAME_BYTES))
            .collect::<Result<Vec<_>, _>>();
        let sent = texts.and_then(|texts| match self.0.send(texts) {
            Sent::All => Ok(()),
            Sent::Unsent(_, issue) => Err(CodeModeHostError::unsent(issue.message())),
            Sent::Partly(issue) => Err(issue),
        });
        Box::pin(std::future::ready(sent))
    }

    fn receive(&self) -> HostFuture<'_, Result<Vec<RemoteFrame>, CodeModeHostError>> {
        Box::pin(async move {
            self.0
                .receive()
                .await?
                .iter()
                .map(|text| RemoteFrame::decode(text, FRAME_BYTES))
                .collect()
        })
    }

    fn close<'a>(&'a self, _reason: &'a str) -> HostFuture<'a, ()> {
        Box::pin(async {})
    }
}

type Reached = (Arc<Signal>, u64, HandCore, FromHand);

struct Remote {
    target: Atom<HandCore>,
    reachable: AtomicBool,
    current: Atom<Option<Reached>>,
}

impl Remote {
    fn new(core: HandCore) -> Arc<Self> {
        Arc::new(Self {
            target: Atom::new(core),
            reachable: AtomicBool::new(true),
            current: Atom::new(None),
        })
    }

    fn sever(&self) -> nanocode_platform::HostFuture {
        self.reachable.store(false, Ordering::SeqCst);
        let Some((cut, id, core, _)) = Option::clone(&self.current.get()) else {
            return Box::pin(async {});
        };
        cut.fire();
        Box::pin(async move { core.closed(id).await })
    }

    fn sever_unnoticed(&self) -> Option<FromHand> {
        self.reachable.store(false, Ordering::SeqCst);
        let (cut, _, _, from_hand) = Option::clone(&self.current.get())?;
        cut.fire();
        Some(from_hand)
    }
}

async fn reach(remote: Arc<Remote>) -> Result<MemoryLeg, CodeModeHostError> {
    if !remote.reachable.load(Ordering::SeqCst) {
        return Err(CodeModeHostError::new(UNREACHABLE));
    }
    let core = HandCore::clone(&remote.target.get());
    let (to_brain, from_hand) = mpsc::unbounded_channel();
    let connection = core.connect(to_brain, FRAME_BYTES);
    let cut = Arc::new(Signal::new());
    let from_hand = Arc::new(Slot::new(Some(from_hand)));
    remote.current.set(Some((
        Arc::clone(&cut),
        connection.id,
        core.clone(),
        Arc::clone(&from_hand),
    )));
    Ok(MemoryLeg {
        core,
        id: connection.id,
        from_hand,
        cut,
        _connection: Slot::new(Some(connection)),
    })
}

async fn dial(remote: Arc<Remote>) -> Redialed {
    let core = HandCore::clone(&remote.target.get());
    let text = match core.catalog(FRAME_BYTES).await {
        Ok(text) => text,
        Err(issue) => return Redialed::Retry(issue),
    };
    match reach(remote).await {
        Ok(leg) => Redialed::Up(Box::new(leg), text),
        Err(issue) => Redialed::Retry(issue),
    }
}

fn hand(
    runtime: &str,
    started: &Arc<AtomicU64>,
    spawned: &mut Vec<nanocode_platform::HostFuture>,
) -> HandCore {
    hand_with(runtime, started, &Arc::default(), spawned)
}

fn hand_with(
    runtime: &str,
    started: &Arc<AtomicU64>,
    asked: &Arc<AtomicU64>,
    spawned: &mut Vec<nanocode_platform::HostFuture>,
) -> HandCore {
    let (core, driver) = HandCore::new(
        Arc::new(SleepHost {
            held: None,
            started: Arc::clone(started),
            asked: Arc::clone(asked),
        }),
        ExecutorOptions {
            name: Some("resume-hand".to_owned()),
            runtime_id: Some(runtime.to_owned()),
            keeps_runtime: true,
            ..ExecutorOptions::default()
        },
        HandActivity::new(Vec::new()),
    );
    spawned.push(driver);
    core
}

fn settle<T>(
    future: impl Future<Output = T>,
    spawned: &mut Vec<nanocode_platform::HostFuture>,
    clock: &Clock,
) -> Result<T, String> {
    let mut future = std::pin::pin!(future);
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..SPINS_MAX {
        for _ in 0..8 {
            if let Poll::Ready(value) = future.as_mut().poll(&mut cx) {
                return Ok(value);
            }
            spawned.extend(crate::host::spawned().into_iter().map(|(future, _)| future));
            spawned.retain_mut(|future| future.as_mut().poll(&mut cx).is_pending());
        }
        if !clock.advance_to_next() {
            std::thread::yield_now();
        }
    }
    Err("hand_resume: a step never settled".to_owned())
}

struct Brain {
    host: RemoteCodeModeHost,
    remote: Arc<Remote>,
}

struct SlowHands {
    delay: Duration,
}

impl HandCalls for SlowHands {
    fn here(&self, _hand: &str) -> bool {
        false
    }

    fn call<'a>(
        &'a self,
        _hand: &'a str,
        _name: &'a str,
        _input: Value,
        _context: nanocode_code_mode::ToolContext<'a>,
    ) -> HostFuture<'a, ToolOutput> {
        Box::pin(async move {
            nanocode_platform::sleep(self.delay).await;
            ToolOutput::text(ANSWERED)
        })
    }
}

fn brain(
    remote: &Arc<Remote>,
    within: Option<Duration>,
    spawned: &mut Vec<nanocode_platform::HostFuture>,
    clock: &Clock,
) -> Result<Brain, String> {
    brain_with(remote, within, CALL_TIMEOUT, None, spawned, clock)
}

fn brain_with(
    remote: &Arc<Remote>,
    within: Option<Duration>,
    timeout: Duration,
    hands: Option<Arc<dyn HandCalls>>,
    spawned: &mut Vec<nanocode_platform::HostFuture>,
    clock: &Clock,
) -> Result<Brain, String> {
    let core = HandCore::clone(&remote.target.get());
    let text = settle(core.catalog(FRAME_BYTES), spawned, clock)?
        .map_err(|issue| format!("hand_resume: catalog: {issue}"))?;
    let catalog = RemoteCatalog::decode(&text, FRAME_BYTES)
        .map_err(|issue| format!("hand_resume: catalog: {issue}"))?;
    let leg = settle(reach(Arc::clone(remote)), spawned, clock)?
        .map_err(|issue| format!("hand_resume: first leg: {issue}"))?;
    let (client, driver) = match within {
        Some(within) => {
            let dialing = Arc::clone(remote);
            let dialer: Redialer = Arc::new(move || Box::pin(dial(Arc::clone(&dialing))));
            let link = RedialLink::new(
                Box::new(leg),
                &catalog,
                FRAME_BYTES,
                dialer,
                within,
                Arc::new(Signal::new()),
            );
            RemoteClient::new(link, Some(timeout))
        }
        None => RemoteClient::new(Plain(leg), Some(timeout)),
    };
    if let Some(hands) = hands {
        client.route_hands(hands);
    }
    spawned.push(Box::pin(async move {
        let _ = driver.await;
    }));
    Ok(Brain {
        host: client.into_host(catalog.definitions),
        remote: Arc::clone(remote),
    })
}

type Answer = Result<String, String>;

struct Pending<'a> {
    future: HostFuture<'a, Result<ToolOutput, CodeModeHostError>>,
    answer: Option<(Answer, u64)>,
}

fn call<'a>(brain: &'a Brain, context: &'a OwnedToolContext, ms: u64) -> Pending<'a> {
    Pending {
        future: brain
            .host
            .call("Sleep", json!({ "ms": ms }), context.as_context()),
        answer: None,
    }
}

fn ask<'a>(brain: &'a Brain, context: &'a OwnedToolContext, source: &'a str) -> Pending<'a> {
    Pending {
        future: Box::pin(async move {
            brain
                .host
                .execute(source, context.as_context())
                .await
                .map(|execution| match execution.output {
                    ToolOutputBody::Text(text) => ToolOutput::text(text),
                    ToolOutputBody::Content(content) => ToolOutput::text(format!("{content:?}")),
                })
        }),
        answer: None,
    }
}

fn text(output: ToolOutput) -> String {
    match output.output {
        ToolOutputBody::Text(text) => text,
        ToolOutputBody::Content(content) => format!("{content:?}"),
    }
}

fn advance(
    calls: &mut [Pending<'_>],
    spawned: &mut Vec<nanocode_platform::HostFuture>,
    clock: &Clock,
    done: impl Fn(&[Pending<'_>], u64) -> bool,
) -> Result<(), String> {
    let mut cx = Context::from_waker(Waker::noop());
    for _ in 0..SPINS_MAX {
        for _ in 0..8 {
            for pending in calls.iter_mut().filter(|pending| pending.answer.is_none()) {
                if let Poll::Ready(result) = pending.future.as_mut().poll(&mut cx) {
                    let answer = result.map(text).map_err(|issue| issue.to_string());
                    pending.answer = Some((answer, clock.now_ns()));
                }
            }
            spawned.extend(crate::host::spawned().into_iter().map(|(future, _)| future));
            spawned.retain_mut(|future| future.as_mut().poll(&mut cx).is_pending());
            if done(calls, clock.now_ns()) {
                return Ok(());
            }
        }
        if !clock.advance_to_next() {
            std::thread::yield_now();
        }
    }
    Err("hand_resume: the calls never settled".to_owned())
}

fn answered(calls: &[Pending<'_>]) -> bool {
    calls.iter().all(|pending| pending.answer.is_some())
}

fn answer(pending: &Pending<'_>) -> Answer {
    pending.answer.as_ref().map_or_else(
        || Err("unanswered".to_owned()),
        |(answer, _)| answer.clone(),
    )
}

fn alarm(spawned: &mut Vec<nanocode_platform::HostFuture>, ms: u64) -> Arc<Signal> {
    let rung = Arc::new(Signal::new());
    let ringing = Arc::clone(&rung);
    spawned.push(Box::pin(async move {
        nanocode_platform::sleep(Duration::from_millis(ms)).await;
        ringing.fire();
    }));
    rung
}

fn away(
    brain: &Brain,
    calls: &mut [Pending<'_>],
    spawned: &mut Vec<nanocode_platform::HostFuture>,
    clock: &Clock,
    sever_ms: u64,
) -> Result<u64, String> {
    let sever = alarm(spawned, sever_ms);
    advance(calls, spawned, clock, |_, _| sever.is_fired())?;
    if let Some(answer) = calls.iter().find_map(|pending| pending.answer.as_ref()) {
        return Err(format!(
            "hand_resume: a call settled before the link was severed: {answer:?}"
        ));
    }
    spawned.push(brain.remote.sever());
    Ok(clock.now_ns())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Invariant {
    Unsent,
    Runtime,
    Deadline,
    HeldCallback,
    FreshCallback,
    Other,
}

pub(super) const fn target(mutation: CellCallsMutation) -> Option<Invariant> {
    match mutation {
        CellCallsMutation::RedialFailsUnsent => Some(Invariant::Unsent),
        CellCallsMutation::RedialForgetsRuntime => Some(Invariant::Runtime),
        CellCallsMutation::DeadlineCountsOffline => Some(Invariant::Deadline),
        CellCallsMutation::SupersedeSkipsHold => Some(Invariant::HeldCallback),
        CellCallsMutation::SupersedeSkipsReset => Some(Invariant::FreshCallback),
        _ => None,
    }
}

struct Failure(Invariant, String);

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self(Invariant::Other, message)
    }
}

fn resumed(seed: u64, clock: &Clock) -> Result<(), Failure> {
    let mut rng = Rng::derive(seed, "cell_calls_hand_resume");
    let first_ms = rng.range(15_000, 25_000);
    let second_ms = rng.range(1_000, 10_000);
    let sever_ms = rng.range(1_000, first_ms - 1_000);
    let outage_ms = rng.range(60_000, 600_000);
    let started = Arc::new(AtomicU64::new(0));
    let mut spawned = Vec::new();
    let remote = Remote::new(hand("runtime-a", &started, &mut spawned));
    let brain = brain(&remote, Some(HELD), &mut spawned, clock)?;
    let session = format!("hand-resume-{seed}");
    let first = cell_context(&session, "call-first");
    let second = cell_context(&session, "call-second");
    let mut calls = vec![call(&brain, &first, first_ms)];
    let severed = away(&brain, &mut calls, &mut spawned, clock, sever_ms)?;
    calls.push(call(&brain, &second, second_ms));
    let outage = alarm(&mut spawned, outage_ms);
    advance(&mut calls, &mut spawned, clock, |calls, _| {
        outage.is_fired() || calls.iter().any(|pending| pending.answer.is_some())
    })?;
    if let Some((answer, at)) = calls.iter().find_map(|pending| pending.answer.as_ref()) {
        let invariant = match answer {
            Err(issue) if *at == severed && issue.starts_with(SEVERED) => Invariant::Unsent,
            Err(issue) if issue.starts_with("remote operation deadline elapsed") => {
                Invariant::Deadline
            }
            _ => Invariant::Other,
        };
        return Err(Failure(
            invariant,
            format!(
                "hand_resume: a call settled {} ms into a {outage_ms} ms outage instead of waiting for the hand: {answer:?}",
                (at - severed) / NS_PER_MS
            ),
        ));
    }
    remote.reachable.store(true, Ordering::SeqCst);
    advance(&mut calls, &mut spawned, clock, |calls, _| answered(calls))?;
    let expected = format!("Sleep-done-{first_ms}ms");
    let first = answer(&calls[0]);
    if first.as_deref() != Ok(expected.as_str()) {
        let invariant = match &first {
            Err(issue) if issue.contains(HAND_RESTARTED) => Invariant::Runtime,
            _ => Invariant::Other,
        };
        return Err(Failure(
            invariant,
            format!(
                "hand_resume: the call in flight across a {outage_ms} ms outage answered {first:?}, not the hand's result {expected:?}"
            ),
        ));
    }
    let expected = format!("Sleep-done-{second_ms}ms");
    if answer(&calls[1]).as_deref() != Ok(expected.as_str()) {
        return Err(format!(
            "hand_resume: the call made while the hand was away answered {:?}, not {expected:?}",
            answer(&calls[1])
        )
        .into());
    }
    let ran = started.load(Ordering::SeqCst);
    if ran != 2 {
        return Err(format!("hand_resume: the hand ran {ran} calls for 2 dispatched calls").into());
    }
    Ok(())
}

fn restarted(seed: u64, clock: &Clock) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "cell_calls_hand_restarted");
    let first_ms = rng.range(15_000, 25_000);
    let sever_ms = rng.range(1_000, first_ms - 1_000);
    let started = Arc::new(AtomicU64::new(0));
    let mut spawned = Vec::new();
    let remote = Remote::new(hand("runtime-a", &started, &mut spawned));
    let brain = brain(&remote, Some(HELD), &mut spawned, clock)?;
    let session = format!("hand-restarted-{seed}");
    let first = cell_context(&session, "call-first");
    let mut calls = vec![call(&brain, &first, first_ms)];
    away(&brain, &mut calls, &mut spawned, clock, sever_ms)?;
    remote.target.set(hand("runtime-b", &started, &mut spawned));
    remote.reachable.store(true, Ordering::SeqCst);
    advance(&mut calls, &mut spawned, clock, |calls, _| answered(calls))?;
    match answer(&calls[0]) {
        Err(issue) if issue.contains(HAND_RESTARTED) => Ok(()),
        other => Err(format!(
            "hand_resume: a call whose hand came back as a new runtime answered {other:?}, not {HAND_RESTARTED:?}"
        )),
    }
}

fn expired(seed: u64, clock: &Clock) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "cell_calls_hand_expired");
    let first_ms = rng.range(15_000, 25_000);
    let sever_ms = rng.range(1_000, first_ms - 1_000);
    let within_ms = rng.range(40_000, 300_000);
    let started = Arc::new(AtomicU64::new(0));
    let mut spawned = Vec::new();
    let remote = Remote::new(hand("runtime-a", &started, &mut spawned));
    let brain = brain(
        &remote,
        Some(Duration::from_millis(within_ms)),
        &mut spawned,
        clock,
    )?;
    let session = format!("hand-expired-{seed}");
    let first = cell_context(&session, "call-first");
    let mut calls = vec![call(&brain, &first, first_ms)];
    let severed = away(&brain, &mut calls, &mut spawned, clock, sever_ms)?;
    advance(&mut calls, &mut spawned, clock, |calls, _| answered(calls))?;
    let waited_ms = calls[0]
        .answer
        .as_ref()
        .map_or(0, |(_, at)| (at - severed) / NS_PER_MS);
    match answer(&calls[0]) {
        Err(issue) if issue.starts_with(SEVERED) && waited_ms >= within_ms => Ok(()),
        other => Err(format!(
            "hand_resume: a call whose hand stayed away past reconnect_within ({within_ms} ms) answered {other:?} after {waited_ms} ms, not {SEVERED:?} at the bound"
        )),
    }
}

fn superseded(seed: u64, clock: &Clock) -> Result<(), Failure> {
    let mut rng = Rng::derive(seed, "cell_calls_hand_superseded");
    let sever_ms = rng.range(1_000, 5_000);
    let ask_ms = sever_ms + rng.range(1_000, 5_000);
    let back_ms = rng.range(1_000, 10_000);
    let started = Arc::new(AtomicU64::new(0));
    let mut spawned = Vec::new();
    let remote = Remote::new(hand("runtime-a", &started, &mut spawned));
    let brain = brain(&remote, Some(HELD), &mut spawned, clock)?;
    let context = cell_context(&format!("hand-superseded-{seed}"), "call-ask");
    let source = format!("{ASK}{ask_ms}");
    let mut calls = vec![ask(&brain, &context, &source)];
    let sever = alarm(&mut spawned, sever_ms);
    advance(&mut calls, &mut spawned, clock, |_, _| sever.is_fired())?;
    let swallowed = remote.sever_unnoticed();
    let back = alarm(&mut spawned, ask_ms - sever_ms + back_ms);
    advance(&mut calls, &mut spawned, clock, |calls, _| {
        back.is_fired() || answered(calls)
    })?;
    remote.reachable.store(true, Ordering::SeqCst);
    advance(&mut calls, &mut spawned, clock, |calls, _| answered(calls))?;
    drop(swallowed);
    let ran = started.load(Ordering::SeqCst);
    match answer(&calls[0]) {
        Ok(_) if ran == 1 => Ok(()),
        other => {
            let invariant = match &other {
                Err(issue)
                    if ran == 1 && issue.starts_with("remote operation deadline elapsed") =>
                {
                    Invariant::HeldCallback
                }
                _ => Invariant::Other,
            };
            Err(Failure(
                invariant,
                format!(
                    "hand_resume: a cell whose brain callback was sent on a link the hand had not yet noticed was gone answered {other:?} after {ran} runs, not its callback's result"
                ),
            ))
        }
    }
}

fn unresumed(seed: u64, clock: &Clock) -> Result<(), Failure> {
    let mut rng = Rng::derive(seed, "cell_calls_hand_unresumed");
    let sever_ms = rng.range(1_000, 5_000);
    let old_ms = sever_ms + rng.range(5_000, 30_000);
    let ask_ms = rng.range(1_000, 20_000);
    let slow_ms = rng.range(60_000, 120_000);
    let started = Arc::new(AtomicU64::new(0));
    let asked = Arc::new(AtomicU64::new(0));
    let mut spawned = Vec::new();
    let remote = Remote::new(hand_with("runtime-a", &started, &asked, &mut spawned));
    let old = brain(&remote, None, &mut spawned, clock)?;
    let session = format!("hand-unresumed-{seed}");
    let old_context = cell_context(&session, "call-old");
    let old_source = format!("{ASK}{old_ms}");
    let mut calls = vec![ask(&old, &old_context, &old_source)];
    let sever = alarm(&mut spawned, sever_ms);
    advance(&mut calls, &mut spawned, clock, |_, _| sever.is_fired())?;
    let swallowed = remote.sever_unnoticed();
    advance(&mut calls, &mut spawned, clock, |calls, _| answered(calls))?;
    remote.reachable.store(true, Ordering::SeqCst);
    let slow: Arc<dyn HandCalls> = Arc::new(SlowHands {
        delay: Duration::from_millis(slow_ms),
    });
    let new = brain_with(&remote, None, HELD, Some(slow), &mut spawned, clock)?;
    let new_context = cell_context(&session, "call-new");
    let new_source = format!("{ASK}{ask_ms}");
    let mut fresh = vec![ask(&new, &new_context, &new_source)];
    advance(&mut fresh, &mut spawned, clock, |calls, _| answered(calls))?;
    let past_old = alarm(&mut spawned, old_ms);
    advance(&mut fresh, &mut spawned, clock, |_, _| past_old.is_fired())?;
    drop(swallowed);
    let next = answer(&fresh[0]);
    if next.as_deref() != Ok(ANSWERED) {
        let invariant = match &next {
            Ok(text) if text.contains("connection to its brain dropped") => {
                Invariant::FreshCallback
            }
            _ => Invariant::Other,
        };
        return Err(Failure(
            invariant,
            format!(
                "hand_resume: after a brain that does not resume was superseded, the next brain's callback held across {slow_ms} ms answered {next:?}, not {ANSWERED:?}"
            ),
        ));
    }
    let ran = asked.load(Ordering::SeqCst);
    if ran != 1 {
        return Err(format!(
            "hand_resume: {ran} cells called their brain after a brain that does not resume was superseded, not just the next brain's one: the superseded brain's cell kept running"
        ).into());
    }
    Ok(())
}

fn plain(seed: u64, clock: &Clock) -> Result<(), String> {
    let mut rng = Rng::derive(seed, "cell_calls_hand_plain");
    let first_ms = rng.range(15_000, 25_000);
    let sever_ms = rng.range(1_000, first_ms - 1_000);
    let started = Arc::new(AtomicU64::new(0));
    let mut spawned = Vec::new();
    let remote = Remote::new(hand("runtime-a", &started, &mut spawned));
    let brain = brain(&remote, None, &mut spawned, clock)?;
    let session = format!("hand-plain-{seed}");
    let first = cell_context(&session, "call-first");
    let mut calls = vec![call(&brain, &first, first_ms)];
    let severed = away(&brain, &mut calls, &mut spawned, clock, sever_ms)?;
    advance(&mut calls, &mut spawned, clock, |calls, _| answered(calls))?;
    match &calls[0].answer {
        Some((Err(issue), at)) if issue.starts_with(SEVERED) && *at == severed => Ok(()),
        other => Err(format!(
            "hand_resume: without reconnect_within a severed link answered {other:?} (severed at {severed} ns), not {SEVERED:?} at once"
        )),
    }
}

fn run(seed: u64, mutation: CellCallsMutation) -> Result<(), Failure> {
    nanocode_tool_runtime::remote::sim::mutate(match mutation {
        CellCallsMutation::RedialFailsUnsent => {
            nanocode_tool_runtime::remote::sim::Mutation::RedialFailsUnsent
        }
        CellCallsMutation::RedialForgetsRuntime => {
            nanocode_tool_runtime::remote::sim::Mutation::RedialForgetsRuntime
        }
        _ => nanocode_tool_runtime::remote::sim::Mutation::None,
    });
    nanocode_code_mode::sim::mutate(match mutation {
        CellCallsMutation::DeadlineCountsOffline => {
            nanocode_code_mode::sim::Mutation::DeadlineCountsOffline
        }
        CellCallsMutation::SupersedeSkipsHold => {
            nanocode_code_mode::sim::Mutation::SupersedeSkipsHold
        }
        CellCallsMutation::SupersedeSkipsReset => {
            nanocode_code_mode::sim::Mutation::SupersedeSkipsReset
        }
        _ => nanocode_code_mode::sim::Mutation::None,
    });
    let clock = Clock::new();
    let checked = crate::host::entered(seed, &clock, || -> Result<(), Failure> {
        resumed(seed, &clock)?;
        restarted(seed, &clock)?;
        expired(seed, &clock)?;
        superseded(seed, &clock)?;
        unresumed(seed, &clock)?;
        plain(seed, &clock)?;
        Ok(())
    });
    nanocode_tool_runtime::remote::sim::mutate(nanocode_tool_runtime::remote::sim::Mutation::None);
    nanocode_code_mode::sim::mutate(nanocode_code_mode::sim::Mutation::None);
    checked
}

pub(super) fn control(seed: u64) -> Result<(), String> {
    run(seed, CellCallsMutation::None).map_err(|Failure(_, message)| message)
}

pub(super) fn canary(
    seed: u64,
    mutation: CellCallsMutation,
    target: Invariant,
) -> Result<Option<String>, String> {
    control(seed).map_err(|error| format!("unmutated control failed: {error}"))?;
    match run(seed, mutation) {
        Ok(()) => Ok(None),
        Err(Failure(observed, message)) if observed == target => Ok(Some(message)),
        Err(Failure(_, message)) => Err(format!("unrelated failure: {message}")),
    }
}
