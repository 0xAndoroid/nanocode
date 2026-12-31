use std::{
    future::Future,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll},
};

use nanocode_agent::{
    Agent, AgentEvents, AgentSessionContext, Capabilities, ForkRequest, HarnessFamily,
    ModelSelection, NanocodeError, PromptRequest, PromptRoute, Result, SessionCheckpoint,
    SpawnOptions, Thinking, TurnResult, TurnState, gate_log::GateTurns, input::Prompt,
    turn_log::TurnLog,
};
use nanocode_agent_core::backend::{
    AgentOwner, BackendFuture, BackendPrompt, BackendPromptRoute, BackendRuntime, BackendTurn,
    BackendTurnKey, DurableTurns, LifecycleBackend, TurnAdmission, TurnEnding, TurnMarks, adopt,
};
use nanocode_agent_core::compaction::Compactions;
use nanocode_gatelog::{AtRisk, Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{
    Extract, Extracted, GateConfig, GateFacts, Intended, Policy, SharedGates, Tools, Window,
};
use nanocode_sync::{Atom, Signal};
use nanocode_tool_host::effects::EffectClass;
use serde_json::{json, value::RawValue};

const SESSION_ID: &str = "healed-reopen-same-id";

struct MinimalExtract;
impl Extract for MinimalExtract {
    fn blocks(&self, _: &RawValue) -> std::result::Result<Extracted, String> {
        Ok(Extracted {
            blocks: Vec::new(),
            cost: 0,
            retrievable: false,
        })
    }
    fn response(
        &self,
        _: &[nanocode_gatelog::Block],
    ) -> std::result::Result<Box<RawValue>, String> {
        serde_json::value::to_raw_value(&json!({})).map_err(|e| e.to_string())
    }
    fn intended(&self, _: &[nanocode_gatelog::Block], _: usize) -> Option<Intended> {
        None
    }
}

struct MinimalTools;
impl Tools for MinimalTools {
    fn effect(&self, _: &str) -> EffectClass {
        EffectClass::None
    }
}

fn make_facts(store: &Arc<MemoryGates>) -> Arc<GateFacts> {
    Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(store) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: AtRisk::default(),
            seen: Window::Turns(64),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(MinimalExtract),
        tools: Arc::new(MinimalTools),
        workspace: None,
    }))
}

fn run<F: Future<Output = ()>>(future: F) {
    nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(future);
}

struct YieldOnce(bool);

impl Future for YieldOnce {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.0 {
            return Poll::Ready(());
        }
        self.0 = true;
        cx.waker().wake_by_ref();
        Poll::Pending
    }
}

#[derive(Clone, Copy)]
enum Mode {
    SingleTurn,
    Queueing,
}

struct TurnGate {
    target_id: String,
    entered: Arc<Signal>,
    release: Arc<Signal>,
}

struct MockBackend {
    stopped: AtomicBool,
    mode: Mode,
    busy: Arc<AtomicBool>,
    submitted: Arc<Atom<Vec<String>>>,
    turn_gate: Option<Arc<TurnGate>>,
    route_stop_gate: Option<Arc<TurnGate>>,
    fail_gated_turn_reopen: bool,
}

impl MockBackend {
    fn stopped() -> Self {
        Self {
            stopped: AtomicBool::new(true),
            mode: Mode::SingleTurn,
            busy: Arc::new(AtomicBool::new(false)),
            submitted: Arc::new(Atom::new(Vec::new())),
            turn_gate: None,
            route_stop_gate: None,
            fail_gated_turn_reopen: false,
        }
    }

    fn live(
        mode: Mode,
        submitted: Arc<Atom<Vec<String>>>,
        turn_gate: Option<Arc<TurnGate>>,
    ) -> Self {
        Self {
            stopped: AtomicBool::new(false),
            mode,
            busy: Arc::new(AtomicBool::new(false)),
            submitted,
            turn_gate,
            route_stop_gate: None,
            fail_gated_turn_reopen: false,
        }
    }

    fn with_route_stop_gate(mut self, gate: Arc<TurnGate>) -> Self {
        self.route_stop_gate = Some(gate);
        self
    }

    const fn failing_gated_turn_reopen(mut self) -> Self {
        self.fail_gated_turn_reopen = true;
        self
    }
}

impl LifecycleBackend for MockBackend {
    fn harness_family(&self) -> HarnessFamily {
        HarnessFamily::new("pi")
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn submit(&self, prompt: BackendPrompt) -> BackendFuture<Result<BackendTurn>> {
        if self.stopped.load(Ordering::Acquire) {
            return Box::pin(async { Err(NanocodeError::AgentStopped) });
        }
        if matches!(self.mode, Mode::SingleTurn) && self.busy.swap(true, Ordering::AcqRel) {
            return Box::pin(async {
                Err(NanocodeError::InvalidRequest(
                    "another Pi turn is already running".to_owned(),
                ))
            });
        }
        let id = prompt.request_id.clone().unwrap_or_default();
        self.submitted.update(|ids| ids.push(id.clone()));
        let busy = Arc::clone(&self.busy);
        let single_turn = matches!(self.mode, Mode::SingleTurn);
        let begun = prompt.begun.clone();
        let request_id = prompt.request_id.clone();
        let gate = self
            .turn_gate
            .as_ref()
            .filter(|gate| gate.target_id == id)
            .cloned();
        let fail_gated_reopen = self.fail_gated_turn_reopen && gate.is_some();
        Box::pin(async move {
            let (sender, receiver) = nanocode_sync::oneshot::channel();
            let reply = format!("done:{id}");
            let req = request_id.clone();
            nanocode_platform::Handle::try_current()
                .expect("runtime handle")
                .spawn(async move {
                    if let Some(begun) = begun
                        && let Err(error) = begun().await
                    {
                        if single_turn {
                            busy.store(false, Ordering::Release);
                        }
                        let _ = sender.send(Err(error));
                        return;
                    }
                    if let Some(gate) = gate {
                        gate.entered.fire();
                        gate.release.wait().await;
                    }
                    if single_turn {
                        busy.store(false, Ordering::Release);
                    }
                    if fail_gated_reopen {
                        let _ = sender.send(Err(NanocodeError::ExecutionPolicyOwnerStopped));
                        return;
                    }
                    let _ = sender.send(Ok(TurnResult {
                        request_id: req,
                        turn_id: None,
                        final_message: reply,
                        usage: None,
                        boundary: None,
                    }));
                });
            Ok(BackendTurn {
                request_id,
                result: Box::pin(async move {
                    receiver.await.unwrap_or(Err(NanocodeError::TurnStopped))
                }),
            })
        })
    }

    fn route(&self, prompt: BackendPrompt) -> BackendFuture<Result<BackendPromptRoute>> {
        if let Some(gate) = self
            .route_stop_gate
            .as_ref()
            .filter(|gate| prompt.request_id.as_deref() == Some(gate.target_id.as_str()))
            .cloned()
        {
            return Box::pin(async move {
                gate.entered.fire();
                gate.release.wait().await;
                Err(NanocodeError::AgentStopped)
            });
        }
        let submitted = self.submit(prompt);
        Box::pin(async move { submitted.await.map(BackendPromptRoute::Started) })
    }

    fn steer(&self, _: BackendTurnKey, _: Prompt) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn cancel(&self, _: BackendTurnKey) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_harness_model(&self, _: ModelSelection) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_thinking(&self, _: Thinking) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_fast_mode(&self, _: bool) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn compactions(&self) -> Result<Box<dyn Compactions>> {
        Err(NanocodeError::UnsupportedCapability {
            capability: "compaction",
        })
    }

    fn append_developer_message(&self, _: String) -> BackendFuture<Result<AgentSessionContext>> {
        Box::pin(async {
            Err(NanocodeError::UnsupportedCapability {
                capability: "context",
            })
        })
    }

    fn context(&self) -> BackendFuture<Result<AgentSessionContext>> {
        Box::pin(async {
            Err(NanocodeError::UnsupportedCapability {
                capability: "context",
            })
        })
    }

    fn checkpoint(&self) -> BackendFuture<Result<SessionCheckpoint>> {
        Box::pin(async {
            Err(NanocodeError::UnsupportedCapability {
                capability: "checkpoint",
            })
        })
    }

    fn spawn(&self, _: SpawnOptions) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        Box::pin(async {
            Err(NanocodeError::UnsupportedCapability {
                capability: "spawn",
            })
        })
    }

    fn fork(&self, _: ForkRequest) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        Box::pin(async { Err(NanocodeError::UnsupportedCapability { capability: "fork" }) })
    }

    fn flush(&self) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn shutdown(&self) -> BackendFuture<Result<()>> {
        self.stopped.store(true, Ordering::Release);
        Box::pin(async { Ok(()) })
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }
}

struct ReopenOwner {
    store: Arc<MemoryGates>,
    mode: Mode,
    extra_interrupted: Vec<String>,
    opening: Arc<Signal>,
    open: Arc<Signal>,
    submitted: Arc<Atom<Vec<String>>>,
    turn_gate: Option<Arc<TurnGate>>,
}

impl AgentOwner for ReopenOwner {
    fn admit(&self) -> Result<()> {
        Ok(())
    }

    fn finish(&self) {}

    fn adopt(&self, _: usize, _: Agent) -> bool {
        true
    }

    fn release(&self, _: usize) {}

    fn reopen(&self, _: &str) -> Option<BackendFuture<Result<(Agent, AgentEvents)>>> {
        let store = Arc::clone(&self.store);
        let mode = self.mode;
        let extra_interrupted = self.extra_interrupted.clone();
        let opening = Arc::clone(&self.opening);
        let open = Arc::clone(&self.open);
        let submitted = Arc::clone(&self.submitted);
        let turn_gate = self.turn_gate.clone();
        Some(Box::pin(async move {
            opening.fire();
            open.wait().await;
            let facts = make_facts(&store);
            let turns = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
                .await
                .expect("reopen GateTurns")
                .acknowledging(true);
            let pending = turns.interrupted().await.expect("interrupted turns");
            let (runtime, events) = BackendRuntime::new(SESSION_ID);
            let agent = runtime.bind(MockBackend::live(mode, submitted, turn_gate));
            let mut interrupted = Vec::with_capacity(pending.len() + extra_interrupted.len());
            for (request_id, prompt) in pending {
                interrupted.push((request_id, agent.encode_durable_prompt(&prompt)?));
            }
            for request_id in extra_interrupted {
                let prompt = Prompt::new(request_id.clone());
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

async fn setup_stopped_agent(
    mode: Mode,
    interrupted_ids: &[&str],
    turn_gate: Option<Arc<TurnGate>>,
) -> (
    Agent,
    Arc<MemoryGates>,
    Arc<Signal>,
    Arc<Signal>,
    Arc<Atom<Vec<String>>>,
    Arc<dyn AgentOwner>,
) {
    let store = Arc::new(MemoryGates::new());
    let facts = make_facts(&store);
    let turns = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
        .await
        .expect("open GateTurns")
        .acknowledging(true);
    if let Some((first, _)) = interrupted_ids.split_first() {
        turns
            .begin((*first).to_owned(), Prompt::new(*first))
            .await
            .expect("begin interrupted turn");
    }
    let extra_interrupted = interrupted_ids
        .iter()
        .skip(1)
        .map(|id| (*id).to_owned())
        .collect();
    let (runtime, _) = BackendRuntime::new(SESSION_ID);
    let agent = runtime
        .bind(MockBackend::stopped())
        .with_durable_turns(Arc::new(turns));
    let opening = Arc::new(Signal::new());
    let open = Arc::new(Signal::new());
    let submitted = Arc::new(Atom::new(Vec::new()));
    let owner: Arc<dyn AgentOwner> = Arc::new(ReopenOwner {
        store: Arc::clone(&store),
        mode,
        extra_interrupted,
        opening: Arc::clone(&opening),
        open: Arc::clone(&open),
        submitted: Arc::clone(&submitted),
        turn_gate,
    });
    let owned = adopt(agent, &owner).await.expect("adopt agent");
    (owned, store, opening, open, submitted, owner)
}

async fn assert_turn_state(store: &Arc<MemoryGates>, id: &str, expected: TurnState) {
    let facts = make_facts(store);
    let turns = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
        .await
        .expect("fresh GateTurns");
    let record = turns
        .log()
        .turn(id)
        .await
        .expect("read turn record")
        .unwrap_or_else(|| panic!("missing turn record `{id}`"));
    assert_eq!(
        record.state, expected,
        "unexpected durable state for `{id}`: {record:?}"
    );
}

#[test]
fn same_id_retry_during_healed_reopen_single_turn_backend() {
    run(async {
        let (owned, store, opening, open, submitted, _owner) =
            setup_stopped_agent(Mode::SingleTurn, &["first"], None).await;

        let mut second = Box::pin(owned.prompt(PromptRequest::new("second").request_id("second")));
        nanocode_sync::select! {
            _ = &mut second => panic!("second prompt returned before reopen completed"),
            () = opening.wait() => {}
        }

        let mut retry = Box::pin(owned.prompt(PromptRequest::new("first").request_id("first")));
        for _ in 0..64 {
            nanocode_sync::select! {
                _ = &mut retry => panic!("same-ID retry returned before reopen completed"),
                () = YieldOnce(false) => {}
            }
        }

        open.fire();

        let (second_res, retry_res) = nanocode_sync::select! {
            both = nanocode_sync::future::join(second, retry) => both,
            () = async {
                for _ in 0..50_000 {
                    YieldOnce(false).await;
                }
            } => panic!("deadlocked during healed reopen with concurrent same-ID retry"),
        };

        let second_turn = second_res.expect("healing prompt must succeed");
        let retry_turn = retry_res.expect("same-ID retry must not be refused");

        assert_eq!(
            second_turn
                .result()
                .await
                .expect("second result")
                .final_message(),
            "done:second"
        );
        assert_eq!(
            retry_turn
                .result()
                .await
                .expect("retry result")
                .final_message(),
            "done:first"
        );
        assert_eq!(
            *submitted.get(),
            vec!["first".to_owned(), "second".to_owned()]
        );
        assert_turn_state(&store, "first", TurnState::Completed).await;
        assert_turn_state(&store, "second", TurnState::Completed).await;
    });
}

#[test]
fn same_id_retry_during_healed_reopen_queueing_backend_runs_once() {
    run(async {
        let (owned, store, opening, open, submitted, _owner) =
            setup_stopped_agent(Mode::Queueing, &["first"], None).await;

        let mut second = Box::pin(owned.prompt(PromptRequest::new("second").request_id("second")));
        nanocode_sync::select! {
            _ = &mut second => panic!("second prompt returned before reopen completed"),
            () = opening.wait() => {}
        }

        let mut retry = Box::pin(owned.prompt(PromptRequest::new("first").request_id("first")));
        for _ in 0..64 {
            nanocode_sync::select! {
                _ = &mut retry => panic!("same-ID retry returned before reopen completed"),
                () = YieldOnce(false) => {}
            }
        }

        open.fire();

        let (second_res, retry_res) = nanocode_sync::select! {
            both = nanocode_sync::future::join(second, retry) => both,
            () = async {
                for _ in 0..50_000 {
                    YieldOnce(false).await;
                }
            } => panic!("deadlocked during healed reopen on queueing backend"),
        };

        let second_turn = second_res.expect("healing prompt must succeed");
        let retry_turn = retry_res.expect("same-ID retry must return stored result");

        assert_eq!(
            second_turn
                .result()
                .await
                .expect("second result")
                .final_message(),
            "done:second"
        );
        assert_eq!(
            retry_turn
                .result()
                .await
                .expect("retry result")
                .final_message(),
            "done:first"
        );
        assert_eq!(
            *submitted.get(),
            vec!["first".to_owned(), "second".to_owned()],
            "queueing backend must not run the resubmitted interrupted turn a second time"
        );
        assert_turn_state(&store, "first", TurnState::Completed).await;
        assert_turn_state(&store, "second", TurnState::Completed).await;
    });
}

#[test]
fn same_id_retry_waits_when_healing_prompt_dropped_mid_resubmission() {
    run(async {
        let entered = Arc::new(Signal::new());
        let release = Arc::new(Signal::new());
        let gate = Arc::new(TurnGate {
            target_id: "first".to_owned(),
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        });
        let (owned, store, opening, open, submitted, _owner) =
            setup_stopped_agent(Mode::SingleTurn, &["first"], Some(gate)).await;

        let mut second = Box::pin(owned.prompt(PromptRequest::new("second").request_id("second")));
        nanocode_sync::select! {
            _ = &mut second => panic!("second prompt returned before reopen completed"),
            () = opening.wait() => {}
        }
        open.fire();

        nanocode_sync::select! {
            _ = &mut second => panic!("second prompt returned before resubmitted turn finished"),
            () = entered.wait() => {}
        }

        let mut retry = Box::pin(owned.prompt(PromptRequest::new("first").request_id("first")));
        for _ in 0..64 {
            nanocode_sync::select! {
                _ = &mut retry => panic!("same-ID retry returned while resubmitted turn was still running"),
                () = YieldOnce(false) => {}
            }
        }

        drop(second);
        for _ in 0..64 {
            nanocode_sync::select! {
                _ = &mut retry => panic!("same-ID retry returned after healer drop before resubmitted turn finished"),
                () = YieldOnce(false) => {}
            }
        }

        release.fire();

        let retry_turn = nanocode_sync::select! {
            res = retry => res.expect("same-ID retry must return stored completed result"),
            () = async {
                for _ in 0..50_000 {
                    YieldOnce(false).await;
                }
            } => panic!("same-ID retry deadlocked after healing prompt was dropped"),
        };
        assert_eq!(
            retry_turn
                .result()
                .await
                .expect("retry result")
                .final_message(),
            "done:first"
        );
        assert_eq!(*submitted.get(), vec!["first".to_owned()]);
        assert_turn_state(&store, "first", TurnState::Completed).await;
    });
}

#[test]
fn same_id_route_and_multiple_interrupted_turns_preserve_order_and_log() {
    run(async {
        let (owned, store, opening, open, submitted, _owner) =
            setup_stopped_agent(Mode::Queueing, &["first", "middle"], None).await;

        let mut second = Box::pin(owned.prompt(PromptRequest::new("second").request_id("second")));
        nanocode_sync::select! {
            _ = &mut second => panic!("second prompt returned before reopen completed"),
            () = opening.wait() => {}
        }

        let mut routed_retry =
            Box::pin(owned.route_prompt_request(PromptRequest::new("first").request_id("first")));
        for _ in 0..64 {
            nanocode_sync::select! {
                _ = &mut routed_retry => panic!("routed retry returned before reopen completed"),
                () = YieldOnce(false) => {}
            }
        }

        open.fire();

        let (second_res, routed_res) = nanocode_sync::select! {
            both = nanocode_sync::future::join(second, routed_retry) => both,
            () = async {
                for _ in 0..50_000 {
                    YieldOnce(false).await;
                }
            } => panic!("deadlocked during healed reopen with routed retry"),
        };

        let second_turn = second_res.expect("healing prompt must succeed");
        assert_eq!(
            second_turn
                .result()
                .await
                .expect("second result")
                .final_message(),
            "done:second"
        );
        match routed_res {
            Err(NanocodeError::InvalidRequest(msg)) if msg.contains("already finished") => {}
            Ok(PromptRoute::Started(_)) => panic!("routed retry must not start a duplicate turn"),
            Ok(PromptRoute::Steered) => panic!("routed retry must not steer a finished turn"),
            Err(other) => panic!("unexpected routed retry error: {other}"),
        }
        assert_eq!(
            *submitted.get(),
            vec!["first".to_owned(), "middle".to_owned(), "second".to_owned()]
        );
        assert_turn_state(&store, "first", TurnState::Completed).await;
        assert_turn_state(&store, "middle", TurnState::Completed).await;
        assert_turn_state(&store, "second", TurnState::Completed).await;
    });
}

struct FailingThenLiveOwner {
    store: Arc<MemoryGates>,
    attempts: std::sync::atomic::AtomicUsize,
    opening: Arc<Signal>,
    open: Arc<Signal>,
    submitted: Arc<Atom<Vec<String>>>,
}

impl AgentOwner for FailingThenLiveOwner {
    fn admit(&self) -> Result<()> {
        Ok(())
    }

    fn finish(&self) {}

    fn adopt(&self, _: usize, _: Agent) -> bool {
        true
    }

    fn release(&self, _: usize) {}

    fn reopen(&self, _: &str) -> Option<BackendFuture<Result<(Agent, AgentEvents)>>> {
        let attempt = self.attempts.fetch_add(1, Ordering::AcqRel);
        let store = Arc::clone(&self.store);
        let opening = Arc::clone(&self.opening);
        let open = Arc::clone(&self.open);
        let submitted = Arc::clone(&self.submitted);
        Some(Box::pin(async move {
            if attempt == 0 {
                opening.fire();
                open.wait().await;
                return Err(NanocodeError::AgentStopped);
            }
            let facts = make_facts(&store);
            let turns = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
                .await
                .expect("reopen GateTurns")
                .acknowledging(true);
            let pending = turns.interrupted().await.expect("interrupted turns");
            let (runtime, events) = BackendRuntime::new(SESSION_ID);
            let agent = runtime.bind(MockBackend::live(Mode::SingleTurn, submitted, None));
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
fn same_id_retry_recovers_after_failed_reopen_without_false_failure() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let facts = make_facts(&store);
        let turns = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
            .await
            .expect("open GateTurns")
            .acknowledging(true);
        turns
            .begin("first".to_owned(), Prompt::new("first"))
            .await
            .expect("begin interrupted turn");
        let (runtime, _) = BackendRuntime::new(SESSION_ID);
        let agent = runtime
            .bind(MockBackend::stopped())
            .with_durable_turns(Arc::new(turns));
        let opening = Arc::new(Signal::new());
        let open = Arc::new(Signal::new());
        let submitted = Arc::new(Atom::new(Vec::new()));
        let owner: Arc<dyn AgentOwner> = Arc::new(FailingThenLiveOwner {
            store: Arc::clone(&store),
            attempts: std::sync::atomic::AtomicUsize::new(0),
            opening: Arc::clone(&opening),
            open: Arc::clone(&open),
            submitted: Arc::clone(&submitted),
        });
        let owned = adopt(agent, &owner).await.expect("adopt agent");

        let mut second = Box::pin(owned.prompt(PromptRequest::new("second").request_id("second")));
        nanocode_sync::select! {
            _ = &mut second => panic!("second prompt returned before first reopen failed"),
            () = opening.wait() => {}
        }
        let mut retry = Box::pin(owned.prompt(PromptRequest::new("first").request_id("first")));
        for _ in 0..64 {
            nanocode_sync::select! {
                _ = &mut retry => panic!("same-ID retry returned while first reopen was in flight"),
                () = YieldOnce(false) => {}
            }
        }
        open.fire();

        let (second_res, retry_res) = nanocode_sync::select! {
            both = nanocode_sync::future::join(second, retry) => both,
            () = async {
                for _ in 0..50_000 {
                    YieldOnce(false).await;
                }
            } => panic!("deadlocked after failed reopen"),
        };

        assert!(
            matches!(second_res, Err(NanocodeError::AgentStopped)),
            "healing prompt should surface AgentStopped when first reopen fails"
        );
        let retry_turn = retry_res.expect("same-ID retry should succeed on second reopen");
        assert_eq!(
            retry_turn
                .result()
                .await
                .expect("retry result")
                .final_message(),
            "done:first"
        );
        assert_eq!(*submitted.get(), vec!["first".to_owned()]);
        assert_turn_state(&store, "first", TurnState::Completed).await;
    });
}

struct ObservedTurns {
    inner: Arc<dyn DurableTurns>,
    routed_false: Arc<std::sync::atomic::AtomicUsize>,
}

impl DurableTurns for ObservedTurns {
    fn mark_writes(&self, marks: Arc<dyn TurnMarks>) {
        self.inner.mark_writes(marks);
    }

    fn begin(&self, request_id: String, prompt: Prompt) -> BackendFuture<Result<TurnAdmission>> {
        self.inner.begin(request_id, prompt)
    }

    fn queue(&self, request_id: String, prompt: Prompt) -> BackendFuture<Result<TurnAdmission>> {
        self.inner.queue(request_id, prompt)
    }

    fn start(&self, request_id: String) -> BackendFuture<Result<()>> {
        self.inner.start(request_id)
    }

    fn routed(&self, request_id: String, started: bool) -> BackendFuture<Result<()>> {
        if !started {
            self.routed_false.fetch_add(1, Ordering::AcqRel);
        }
        self.inner.routed(request_id, started)
    }

    fn end(&self, request_id: String, ending: TurnEnding) -> BackendFuture<Result<()>> {
        self.inner.end(request_id, ending)
    }

    fn acknowledge(&self) -> BackendFuture<Result<()>> {
        self.inner.acknowledge()
    }

    fn unanswered(&self) -> BackendFuture<Result<bool>> {
        self.inner.unanswered()
    }
}

struct FailingThenObservedOwner {
    store: Arc<MemoryGates>,
    fail_attempts: usize,
    attempts: std::sync::atomic::AtomicUsize,
    opening: Arc<Signal>,
    open: Arc<Signal>,
    submitted: Arc<Atom<Vec<String>>>,
    t1_routed_false: Arc<std::sync::atomic::AtomicUsize>,
}

impl AgentOwner for FailingThenObservedOwner {
    fn admit(&self) -> Result<()> {
        Ok(())
    }

    fn finish(&self) {}

    fn adopt(&self, _: usize, _: Agent) -> bool {
        true
    }

    fn release(&self, _: usize) {}

    fn reopen(&self, _: &str) -> Option<BackendFuture<Result<(Agent, AgentEvents)>>> {
        let attempt = self.attempts.fetch_add(1, Ordering::AcqRel);
        let fail_attempts = self.fail_attempts;
        let store = Arc::clone(&self.store);
        let opening = Arc::clone(&self.opening);
        let open = Arc::clone(&self.open);
        let submitted = Arc::clone(&self.submitted);
        let t1_routed_false = Arc::clone(&self.t1_routed_false);
        Some(Box::pin(async move {
            if attempt < fail_attempts {
                if attempt == 0 {
                    opening.fire();
                    open.wait().await;
                }
                return Err(NanocodeError::AgentStopped);
            }
            let facts = make_facts(&store);
            let turns = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
                .await
                .expect("reopen GateTurns")
                .acknowledging(true);
            let observed: Arc<dyn DurableTurns> = Arc::new(ObservedTurns {
                inner: Arc::new(turns),
                routed_false: t1_routed_false,
            });
            let (runtime, events) = BackendRuntime::new(SESSION_ID);
            let agent = runtime
                .bind(MockBackend::live(Mode::SingleTurn, submitted, None))
                .with_durable_turns(observed);
            Ok((agent, events))
        }))
    }
}

#[test]
fn route_prompt_reopen_failure_does_not_cancel_concurrent_retry_turn() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let facts = make_facts(&store);
        let t0_raw = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
            .await
            .expect("open GateTurns")
            .acknowledging(true);
        let t0_routed_false = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let t1_routed_false = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let t0: Arc<dyn DurableTurns> = Arc::new(ObservedTurns {
            inner: Arc::new(t0_raw),
            routed_false: Arc::clone(&t0_routed_false),
        });
        let (runtime, _) = BackendRuntime::new(SESSION_ID);
        let agent = runtime.bind(MockBackend::stopped()).with_durable_turns(t0);
        let opening = Arc::new(Signal::new());
        let open = Arc::new(Signal::new());
        let submitted = Arc::new(Atom::new(Vec::new()));
        let owner: Arc<dyn AgentOwner> = Arc::new(FailingThenObservedOwner {
            store: Arc::clone(&store),
            fail_attempts: 1,
            attempts: std::sync::atomic::AtomicUsize::new(0),
            opening: Arc::clone(&opening),
            open: Arc::clone(&open),
            submitted: Arc::clone(&submitted),
            t1_routed_false: Arc::clone(&t1_routed_false),
        });
        let owned = adopt(agent, &owner).await.expect("adopt agent");

        let mut caller1 =
            Box::pin(owned.route_prompt_request(PromptRequest::new("r1").request_id("r1")));
        nanocode_sync::select! {
            _ = &mut caller1 => panic!("caller1 returned before first reopen failed"),
            () = opening.wait() => {}
        }

        assert_eq!(
            t0_routed_false.load(Ordering::Acquire),
            0,
            "healable route error must not mark T0's queued record cancelled"
        );

        let mut caller2 =
            Box::pin(owned.route_prompt_request(PromptRequest::new("r1").request_id("r1")));
        for _ in 0..64 {
            nanocode_sync::select! {
                _ = &mut caller2 => panic!("caller2 returned while first reopen was in flight"),
                () = YieldOnce(false) => {}
            }
        }

        open.fire();

        let (res1, res2) = nanocode_sync::select! {
            both = nanocode_sync::future::join(caller1, caller2) => both,
            () = async {
                for _ in 0..50_000 {
                    YieldOnce(false).await;
                }
            } => panic!("deadlocked during route_prompt_request reopen recovery"),
        };

        assert!(
            matches!(res1, Err(NanocodeError::AgentStopped)),
            "caller1 should surface AgentStopped when its reopen fails"
        );
        let turn2 = match res2.expect("caller2 retry must succeed on T1/B1") {
            PromptRoute::Started(turn) => turn,
            PromptRoute::Steered => panic!("caller2 must start a turn on B1"),
        };
        assert_eq!(
            turn2
                .result()
                .await
                .expect("caller2 result")
                .final_message(),
            "done:r1"
        );
        assert_eq!(
            t0_routed_false.load(Ordering::Acquire),
            0,
            "healable route error must leave T0's queued record uncancelled"
        );
        assert_eq!(
            t1_routed_false.load(Ordering::Acquire),
            0,
            "caller1 ReopenFailed must not cancel caller2's turn in T1"
        );
        assert_eq!(*submitted.get(), vec!["r1".to_owned()]);
        assert_turn_state(&store, "r1", TurnState::Completed).await;
    });
}

#[test]
fn route_prompt_concurrent_claim_waiter_heals_after_transient_reopen_failure() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let facts = make_facts(&store);
        let t0_raw = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
            .await
            .expect("open GateTurns")
            .acknowledging(true);
        let t0_routed_false = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let t1_routed_false = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let t0: Arc<dyn DurableTurns> = Arc::new(ObservedTurns {
            inner: Arc::new(t0_raw),
            routed_false: Arc::clone(&t0_routed_false),
        });
        let route_entered = Arc::new(Signal::new());
        let route_release = Arc::new(Signal::new());
        let b0_submitted = Arc::new(Atom::new(Vec::new()));
        let b0 = MockBackend::live(Mode::SingleTurn, Arc::clone(&b0_submitted), None)
            .with_route_stop_gate(Arc::new(TurnGate {
                target_id: "r1".to_owned(),
                entered: Arc::clone(&route_entered),
                release: Arc::clone(&route_release),
            }));
        let (runtime, _) = BackendRuntime::new(SESSION_ID);
        let agent = runtime.bind(b0).with_durable_turns(t0);
        let opening = Arc::new(Signal::new());
        let open = Arc::new(Signal::new());
        let b1_submitted = Arc::new(Atom::new(Vec::new()));
        let owner: Arc<dyn AgentOwner> = Arc::new(FailingThenObservedOwner {
            store: Arc::clone(&store),
            fail_attempts: 1,
            attempts: std::sync::atomic::AtomicUsize::new(0),
            opening: Arc::clone(&opening),
            open: Arc::clone(&open),
            submitted: Arc::clone(&b1_submitted),
            t1_routed_false: Arc::clone(&t1_routed_false),
        });
        let owned = adopt(agent, &owner).await.expect("adopt agent");

        let mut caller1 =
            Box::pin(owned.route_prompt_request(PromptRequest::new("r1").request_id("r1")));
        nanocode_sync::select! {
            _ = &mut caller1 => panic!("caller1 returned before B0 route gate released"),
            () = route_entered.wait() => {}
        }

        let mut caller2 =
            Box::pin(owned.route_prompt_request(PromptRequest::new("r1").request_id("r1")));
        for _ in 0..64 {
            nanocode_sync::select! {
                _ = &mut caller2 => panic!("caller2 returned while caller1 held RequestClaim"),
                () = YieldOnce(false) => {}
            }
        }
        assert!(
            owned.active_request_settled("r1").is_some(),
            "caller1 must still hold RequestClaim while caller2 waits in claim_request"
        );

        route_release.fire();
        nanocode_sync::select! {
            _ = &mut caller1 => panic!("caller1 returned before first reopen failed"),
            () = opening.wait() => {}
        }
        assert_eq!(
            t0_routed_false.load(Ordering::Acquire),
            0,
            "healable route error must not cancel T0's queued record"
        );

        open.fire();

        let (res1, res2) = nanocode_sync::select! {
            both = nanocode_sync::future::join(caller1, caller2) => both,
            () = async {
                for _ in 0..50_000 {
                    YieldOnce(false).await;
                }
            } => panic!("deadlocked during concurrent claim_request reopen recovery"),
        };

        assert!(
            matches!(res1, Err(NanocodeError::AgentStopped)),
            "caller1 should surface AgentStopped when reopen attempt 0 fails"
        );
        let turn2 = match res2
            .expect("caller2 must heal B0 -> B1 on attempt 1 instead of already finished")
        {
            PromptRoute::Started(turn) => turn,
            PromptRoute::Steered => panic!("caller2 must start a turn on B1"),
        };
        assert_eq!(
            turn2
                .result()
                .await
                .expect("caller2 result")
                .final_message(),
            "done:r1"
        );
        assert_eq!(t0_routed_false.load(Ordering::Acquire), 0);
        assert_eq!(t1_routed_false.load(Ordering::Acquire), 0);
        assert!(b0_submitted.get().is_empty());
        assert_eq!(*b1_submitted.get(), vec!["r1".to_owned()]);
        assert_turn_state(&store, "r1", TurnState::Completed).await;
    });
}

#[test]
fn route_prompt_repeated_reopen_failures_do_not_cancel_queued_record() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let facts = make_facts(&store);
        let t0_raw = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
            .await
            .expect("open GateTurns")
            .acknowledging(true);
        let t0_routed_false = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let t1_routed_false = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let t0: Arc<dyn DurableTurns> = Arc::new(ObservedTurns {
            inner: Arc::new(t0_raw),
            routed_false: Arc::clone(&t0_routed_false),
        });
        let (runtime, _) = BackendRuntime::new(SESSION_ID);
        let agent = runtime.bind(MockBackend::stopped()).with_durable_turns(t0);
        let opening = Arc::new(Signal::new());
        let open = Arc::new(Signal::new());
        open.fire();
        let b1_submitted = Arc::new(Atom::new(Vec::new()));
        let owner: Arc<dyn AgentOwner> = Arc::new(FailingThenObservedOwner {
            store: Arc::clone(&store),
            fail_attempts: 3,
            attempts: std::sync::atomic::AtomicUsize::new(0),
            opening,
            open,
            submitted: Arc::clone(&b1_submitted),
            t1_routed_false: Arc::clone(&t1_routed_false),
        });
        let owned = adopt(agent, &owner).await.expect("adopt agent");

        for attempt in 0..3 {
            let err = owned
                .route_prompt_request(PromptRequest::new("r1").request_id("r1"))
                .await
                .err()
                .expect("reopen failure must surface error");
            assert!(
                matches!(err, NanocodeError::AgentStopped),
                "attempt {attempt} must surface AgentStopped rather than already finished, got: {err}"
            );
            assert_eq!(
                t0_routed_false.load(Ordering::Acquire),
                0,
                "attempt {attempt} must not cancel T0's queued record on non-terminal error"
            );
        }

        let turn = match owned
            .route_prompt_request(PromptRequest::new("r1").request_id("r1"))
            .await
            .expect("fourth attempt must reopen B0 -> B1 and succeed")
        {
            PromptRoute::Started(turn) => turn,
            PromptRoute::Steered => panic!("recovered call must start a turn on B1"),
        };
        assert_eq!(
            turn.result()
                .await
                .expect("recovered result")
                .final_message(),
            "done:r1"
        );
        assert_eq!(t0_routed_false.load(Ordering::Acquire), 0);
        assert_eq!(t1_routed_false.load(Ordering::Acquire), 0);
        assert_eq!(*b1_submitted.get(), vec!["r1".to_owned()]);
        assert_turn_state(&store, "r1", TurnState::Completed).await;
    });
}

struct GatedQueueTurns {
    inner: Arc<dyn DurableTurns>,
    target_id: String,
    queued: Arc<Signal>,
    release: Arc<Signal>,
}

impl DurableTurns for GatedQueueTurns {
    fn mark_writes(&self, marks: Arc<dyn TurnMarks>) {
        self.inner.mark_writes(marks);
    }

    fn begin(&self, request_id: String, prompt: Prompt) -> BackendFuture<Result<TurnAdmission>> {
        self.inner.begin(request_id, prompt)
    }

    fn queue(&self, request_id: String, prompt: Prompt) -> BackendFuture<Result<TurnAdmission>> {
        let should_gate = request_id == self.target_id;
        let inner = Arc::clone(&self.inner);
        let queued = Arc::clone(&self.queued);
        let release = Arc::clone(&self.release);
        Box::pin(async move {
            let admission = inner.queue(request_id, prompt).await?;
            if should_gate {
                queued.fire();
                release.wait().await;
            }
            Ok(admission)
        })
    }

    fn start(&self, request_id: String) -> BackendFuture<Result<()>> {
        self.inner.start(request_id)
    }

    fn routed(&self, request_id: String, started: bool) -> BackendFuture<Result<()>> {
        self.inner.routed(request_id, started)
    }

    fn end(&self, request_id: String, ending: TurnEnding) -> BackendFuture<Result<()>> {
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
fn pre_reopen_caller_crossing_reopen_re_admits_on_new_generation() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let facts = make_facts(&store);
        let t0_raw = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
            .await
            .expect("open GateTurns")
            .acknowledging(true);
        t0_raw
            .begin("first".to_owned(), Prompt::new("first"))
            .await
            .expect("begin interrupted turn");
        let queued = Arc::new(Signal::new());
        let release = Arc::new(Signal::new());
        let t0: Arc<dyn DurableTurns> = Arc::new(GatedQueueTurns {
            inner: Arc::new(t0_raw),
            target_id: "third".to_owned(),
            queued: Arc::clone(&queued),
            release: Arc::clone(&release),
        });
        let (runtime, _) = BackendRuntime::new(SESSION_ID);
        let agent = runtime.bind(MockBackend::stopped()).with_durable_turns(t0);
        let opening = Arc::new(Signal::new());
        let open = Arc::new(Signal::new());
        open.fire();
        let submitted = Arc::new(Atom::new(Vec::new()));
        let owner: Arc<dyn AgentOwner> = Arc::new(ReopenOwner {
            store: Arc::clone(&store),
            mode: Mode::Queueing,
            extra_interrupted: Vec::new(),
            opening,
            open,
            submitted: Arc::clone(&submitted),
            turn_gate: None,
        });
        let owned = adopt(agent, &owner).await.expect("adopt agent");

        let mut caller_a = Box::pin(owned.prompt(PromptRequest::new("third").request_id("third")));
        nanocode_sync::select! {
            _ = &mut caller_a => panic!("caller_a returned while paused after T0.queue"),
            () = queued.wait() => {}
        }

        let second_turn = owned
            .prompt(PromptRequest::new("second").request_id("second"))
            .await
            .expect("caller_b must reopen B0 -> B1 and succeed");
        assert_eq!(
            second_turn
                .result()
                .await
                .expect("second result")
                .final_message(),
            "done:second"
        );

        release.fire();

        let third_turn = nanocode_sync::select! {
            res = caller_a => res.expect("caller_a must re-admit onto B1/T1"),
            () = async {
                for _ in 0..50_000 {
                    YieldOnce(false).await;
                }
            } => panic!("caller_a deadlocked after reopen"),
        };
        assert_eq!(
            third_turn
                .result()
                .await
                .expect("third result")
                .final_message(),
            "done:third"
        );
        assert_eq!(
            *submitted.get(),
            vec!["first".to_owned(), "second".to_owned(), "third".to_owned()]
        );
        assert_turn_state(&store, "first", TurnState::Completed).await;
        assert_turn_state(&store, "second", TurnState::Completed).await;
        assert_turn_state(&store, "third", TurnState::Completed).await;
    });
}

#[test]
fn pre_reopen_caller_waits_for_in_flight_heal_resume_before_submitting() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let facts = make_facts(&store);
        let t0_raw = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
            .await
            .expect("open GateTurns")
            .acknowledging(true);
        t0_raw
            .begin("first".to_owned(), Prompt::new("first"))
            .await
            .expect("begin interrupted turn");
        let queued = Arc::new(Signal::new());
        let release = Arc::new(Signal::new());
        let t0: Arc<dyn DurableTurns> = Arc::new(GatedQueueTurns {
            inner: Arc::new(t0_raw),
            target_id: "third".to_owned(),
            queued: Arc::clone(&queued),
            release: Arc::clone(&release),
        });
        let first_entered = Arc::new(Signal::new());
        let first_release = Arc::new(Signal::new());
        let gate = Arc::new(TurnGate {
            target_id: "first".to_owned(),
            entered: Arc::clone(&first_entered),
            release: Arc::clone(&first_release),
        });
        let (runtime, _) = BackendRuntime::new(SESSION_ID);
        let agent = runtime.bind(MockBackend::stopped()).with_durable_turns(t0);
        let opening = Arc::new(Signal::new());
        let open = Arc::new(Signal::new());
        open.fire();
        let submitted = Arc::new(Atom::new(Vec::new()));
        let owner: Arc<dyn AgentOwner> = Arc::new(ReopenOwner {
            store: Arc::clone(&store),
            mode: Mode::SingleTurn,
            extra_interrupted: Vec::new(),
            opening,
            open,
            submitted: Arc::clone(&submitted),
            turn_gate: Some(gate),
        });
        let owned = adopt(agent, &owner).await.expect("adopt agent");

        let mut caller_a =
            Box::pin(owned.route_prompt_request(PromptRequest::new("third").request_id("third")));
        nanocode_sync::select! {
            _ = &mut caller_a => panic!("caller_a returned while paused after T0.queue"),
            () = queued.wait() => {}
        }

        let mut caller_b =
            Box::pin(owned.prompt(PromptRequest::new("second").request_id("second")));
        nanocode_sync::select! {
            _ = &mut caller_b => panic!("caller_b returned before resumed turn finished"),
            () = first_entered.wait() => {}
        }

        release.fire();
        for _ in 0..64 {
            nanocode_sync::select! {
                res = &mut caller_a => match res {
                    Ok(_) => panic!("caller_a must not submit while heal resume is in flight"),
                    Err(error) => panic!("caller_a failed while heal resume was in flight: {error}"),
                },
                () = YieldOnce(false) => {}
            }
        }
        assert_eq!(*submitted.get(), vec!["first".to_owned()]);

        first_release.fire();

        let second_turn = nanocode_sync::select! {
            res = caller_b => res.expect("caller_b must succeed"),
            () = async {
                for _ in 0..50_000 {
                    YieldOnce(false).await;
                }
            } => panic!("caller_b deadlocked waiting for heal resume to finish"),
        };
        assert_eq!(
            second_turn
                .result()
                .await
                .expect("second result")
                .final_message(),
            "done:second"
        );

        let third_turn = match nanocode_sync::select! {
            res = caller_a => res.expect("caller_a must succeed after heal"),
            () = async {
                for _ in 0..50_000 {
                    YieldOnce(false).await;
                }
            } => panic!("caller_a deadlocked after heal finished"),
        } {
            PromptRoute::Started(turn) => turn,
            PromptRoute::Steered => panic!("caller_a must start a turn on B1"),
        };
        assert_eq!(
            third_turn
                .result()
                .await
                .expect("third result")
                .final_message(),
            "done:third"
        );

        assert_eq!(
            *submitted.get(),
            vec!["first".to_owned(), "second".to_owned(), "third".to_owned()]
        );
        assert_turn_state(&store, "first", TurnState::Completed).await;
        assert_turn_state(&store, "second", TurnState::Completed).await;
        assert_turn_state(&store, "third", TurnState::Completed).await;
    });
}

struct UnansweredTurns {
    inner: Arc<dyn DurableTurns>,
}

impl DurableTurns for UnansweredTurns {
    fn mark_writes(&self, marks: Arc<dyn TurnMarks>) {
        self.inner.mark_writes(marks);
    }

    fn begin(&self, request_id: String, prompt: Prompt) -> BackendFuture<Result<TurnAdmission>> {
        self.inner.begin(request_id, prompt)
    }

    fn queue(&self, request_id: String, prompt: Prompt) -> BackendFuture<Result<TurnAdmission>> {
        self.inner.queue(request_id, prompt)
    }

    fn start(&self, request_id: String) -> BackendFuture<Result<()>> {
        self.inner.start(request_id)
    }

    fn routed(&self, request_id: String, started: bool) -> BackendFuture<Result<()>> {
        self.inner.routed(request_id, started)
    }

    fn end(&self, request_id: String, ending: TurnEnding) -> BackendFuture<Result<()>> {
        self.inner.end(request_id, ending)
    }

    fn acknowledge(&self) -> BackendFuture<Result<()>> {
        self.inner.acknowledge()
    }

    fn unanswered(&self) -> BackendFuture<Result<bool>> {
        Box::pin(async { Ok(true) })
    }
}

struct StoppedThenLiveOwner {
    store: Arc<MemoryGates>,
    attempts: std::sync::atomic::AtomicUsize,
    submitted: Arc<Atom<Vec<String>>>,
}

impl AgentOwner for StoppedThenLiveOwner {
    fn admit(&self) -> Result<()> {
        Ok(())
    }

    fn finish(&self) {}

    fn adopt(&self, _: usize, _: Agent) -> bool {
        true
    }

    fn release(&self, _: usize) {}

    fn reopen(&self, _: &str) -> Option<BackendFuture<Result<(Agent, AgentEvents)>>> {
        let attempt = self.attempts.fetch_add(1, Ordering::AcqRel);
        let store = Arc::clone(&self.store);
        let submitted = Arc::clone(&self.submitted);
        Some(Box::pin(async move {
            let facts = make_facts(&store);
            let turns = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
                .await
                .expect("reopen GateTurns")
                .acknowledging(true);
            let pending = turns.interrupted().await.expect("interrupted turns");
            let (runtime, events) = BackendRuntime::new(SESSION_ID);
            let backend = if attempt == 0 {
                MockBackend::stopped()
            } else {
                MockBackend::live(Mode::SingleTurn, submitted, None)
            };
            let agent = runtime.bind(backend);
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
fn admit_reopen_unanswered_captures_reopened_generation_for_resume_heal() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let facts = make_facts(&store);
        let t0_raw = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
            .await
            .expect("open GateTurns")
            .acknowledging(true);
        t0_raw
            .begin("first".to_owned(), Prompt::new("first"))
            .await
            .expect("begin interrupted turn");
        let t0: Arc<dyn DurableTurns> = Arc::new(UnansweredTurns {
            inner: Arc::new(t0_raw),
        });
        let submitted = Arc::new(Atom::new(Vec::new()));
        let (runtime, _) = BackendRuntime::new(SESSION_ID);
        let agent = runtime
            .bind(MockBackend::live(
                Mode::SingleTurn,
                Arc::clone(&submitted),
                None,
            ))
            .with_durable_turns(t0);
        let owner: Arc<dyn AgentOwner> = Arc::new(StoppedThenLiveOwner {
            store: Arc::clone(&store),
            attempts: std::sync::atomic::AtomicUsize::new(0),
            submitted: Arc::clone(&submitted),
        });
        let owned = adopt(agent, &owner).await.expect("adopt agent");

        let turn = owned
            .prompt(PromptRequest::new("second").request_id("second"))
            .await
            .expect("heal after reopen_unanswered must reopen B1 -> B2 and succeed");
        assert_eq!(
            turn.result().await.expect("second result").final_message(),
            "done:second"
        );
        assert_eq!(
            *submitted.get(),
            vec!["first".to_owned(), "second".to_owned()]
        );
        assert_turn_state(&store, "first", TurnState::Completed).await;
        assert_turn_state(&store, "second", TurnState::Completed).await;
    });
}

#[derive(Clone, Copy)]
enum SubmitKind {
    Prompt,
    Route,
}

async fn submit_with_kind(
    agent: &Agent,
    kind: SubmitKind,
    request: PromptRequest,
) -> Result<nanocode_agent::Turn> {
    match kind {
        SubmitKind::Prompt => agent.prompt(request).await,
        SubmitKind::Route => match agent.route_prompt_request(request).await? {
            PromptRoute::Started(turn) => Ok(turn),
            PromptRoute::Steered => panic!("expected Started turn, got Steered"),
        },
    }
}

struct CountingReopenOwner {
    store: Arc<MemoryGates>,
    mode: Mode,
    reopens: Arc<std::sync::atomic::AtomicUsize>,
    submitted: Arc<Atom<Vec<String>>>,
}

impl AgentOwner for CountingReopenOwner {
    fn admit(&self) -> Result<()> {
        Ok(())
    }

    fn finish(&self) {}

    fn adopt(&self, _: usize, _: Agent) -> bool {
        true
    }

    fn release(&self, _: usize) {}

    fn reopen(&self, _: &str) -> Option<BackendFuture<Result<(Agent, AgentEvents)>>> {
        self.reopens.fetch_add(1, Ordering::AcqRel);
        let store = Arc::clone(&self.store);
        let mode = self.mode;
        let submitted = Arc::clone(&self.submitted);
        Some(Box::pin(async move {
            let facts = make_facts(&store);
            let turns = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
                .await
                .expect("reopen GateTurns")
                .acknowledging(true);
            let pending = turns.interrupted().await.expect("interrupted turns");
            let (runtime, events) = BackendRuntime::new(SESSION_ID);
            let agent = runtime.bind(MockBackend::live(mode, submitted, None));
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

async fn assert_claim_request_waiter_pre_heals_on_stale(kind: SubmitKind) {
    let store = Arc::new(MemoryGates::new());
    let facts = make_facts(&store);
    let t0 = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
        .await
        .expect("open GateTurns")
        .acknowledging(true);
    let turn1_entered = Arc::new(Signal::new());
    let turn1_release = Arc::new(Signal::new());
    let b0_submitted = Arc::new(Atom::new(Vec::new()));
    let b0 = MockBackend::live(
        Mode::SingleTurn,
        Arc::clone(&b0_submitted),
        Some(Arc::new(TurnGate {
            target_id: "r1".to_owned(),
            entered: Arc::clone(&turn1_entered),
            release: Arc::clone(&turn1_release),
        })),
    )
    .failing_gated_turn_reopen();
    let (runtime, _) = BackendRuntime::new(SESSION_ID);
    let agent = runtime.bind(b0).with_durable_turns(Arc::new(t0));
    let reopens = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let b1_submitted = Arc::new(Atom::new(Vec::new()));
    let owner: Arc<dyn AgentOwner> = Arc::new(CountingReopenOwner {
        store: Arc::clone(&store),
        mode: Mode::SingleTurn,
        reopens: Arc::clone(&reopens),
        submitted: Arc::clone(&b1_submitted),
    });
    let owned = adopt(agent, &owner).await.expect("adopt agent");

    let turn1 = owned
        .prompt(PromptRequest::new("r1").request_id("r1"))
        .await
        .expect("turn1 must start on live B0");
    turn1_entered.wait().await;
    assert_eq!(*b0_submitted.get(), vec!["r1".to_owned()]);

    let mut caller2 = Box::pin(submit_with_kind(
        &owned,
        kind,
        PromptRequest::new("r1").request_id("r1"),
    ));
    for _ in 0..64 {
        nanocode_sync::select! {
            _ = &mut caller2 => panic!("caller2 returned while turn1 still held RequestClaim"),
            () = YieldOnce(false) => {}
        }
    }
    assert!(owned.active_request_settled("r1").is_some());

    turn1_release.fire();
    assert!(
        matches!(
            turn1.result().await,
            Err(NanocodeError::ExecutionPolicyOwnerStopped)
        ),
        "turn1 must fail with Reopen disposition to mark B0 stale"
    );

    let turn2 = nanocode_sync::select! {
        res = caller2 => res.expect("caller2 must pre-heal B0 -> B1 and succeed"),
        () = async {
            for _ in 0..50_000 {
                YieldOnce(false).await;
            }
        } => panic!("caller2 deadlocked after session became stale"),
    };
    assert_eq!(
        turn2
            .result()
            .await
            .expect("caller2 result")
            .final_message(),
        "done:r1"
    );
    assert_eq!(
        reopens.load(Ordering::Acquire),
        1,
        "caller2 must pre-heal instead of submitting to stale B0"
    );
    assert_eq!(
        *b0_submitted.get(),
        vec!["r1".to_owned()],
        "stale B0 must not receive caller2's submission"
    );
    assert_eq!(*b1_submitted.get(), vec!["r1".to_owned()]);
    assert_turn_state(&store, "r1", TurnState::Completed).await;
}

#[test]
fn claim_request_waiter_pre_heals_when_session_becomes_stale_prompt() {
    run(assert_claim_request_waiter_pre_heals_on_stale(
        SubmitKind::Prompt,
    ));
}

#[test]
fn claim_request_waiter_pre_heals_when_session_becomes_stale_route() {
    run(assert_claim_request_waiter_pre_heals_on_stale(
        SubmitKind::Route,
    ));
}

async fn assert_pre_submit_waiter_pre_heals_on_stale(kind: SubmitKind) {
    let store = Arc::new(MemoryGates::new());
    let facts = make_facts(&store);
    let t0_raw = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
        .await
        .expect("open GateTurns")
        .acknowledging(true);
    let r2_queued = Arc::new(Signal::new());
    let r2_release = Arc::new(Signal::new());
    let t0: Arc<dyn DurableTurns> = Arc::new(GatedQueueTurns {
        inner: Arc::new(t0_raw),
        target_id: "r2".to_owned(),
        queued: Arc::clone(&r2_queued),
        release: Arc::clone(&r2_release),
    });
    let turn1_entered = Arc::new(Signal::new());
    let turn1_release = Arc::new(Signal::new());
    let b0_submitted = Arc::new(Atom::new(Vec::new()));
    let b0 = MockBackend::live(
        Mode::Queueing,
        Arc::clone(&b0_submitted),
        Some(Arc::new(TurnGate {
            target_id: "r1".to_owned(),
            entered: Arc::clone(&turn1_entered),
            release: Arc::clone(&turn1_release),
        })),
    )
    .failing_gated_turn_reopen();
    let (runtime, _) = BackendRuntime::new(SESSION_ID);
    let agent = runtime.bind(b0).with_durable_turns(t0);
    let reopens = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let b1_submitted = Arc::new(Atom::new(Vec::new()));
    let owner: Arc<dyn AgentOwner> = Arc::new(CountingReopenOwner {
        store: Arc::clone(&store),
        mode: Mode::Queueing,
        reopens: Arc::clone(&reopens),
        submitted: Arc::clone(&b1_submitted),
    });
    let owned = adopt(agent, &owner).await.expect("adopt agent");

    let turn1 = owned
        .prompt(PromptRequest::new("r1").request_id("r1"))
        .await
        .expect("turn1 must start on live B0");
    turn1_entered.wait().await;

    let mut caller2 = Box::pin(submit_with_kind(
        &owned,
        kind,
        PromptRequest::new("r2").request_id("r2"),
    ));
    nanocode_sync::select! {
        _ = &mut caller2 => panic!("caller2 returned while paused in T0.queue"),
        () = r2_queued.wait() => {}
    }

    turn1_release.fire();
    assert!(
        matches!(
            turn1.result().await,
            Err(NanocodeError::ExecutionPolicyOwnerStopped)
        ),
        "turn1 must fail with Reopen disposition to mark B0 stale"
    );

    r2_release.fire();

    let turn2 = nanocode_sync::select! {
        res = caller2 => res.expect("caller2 must pre-heal B0 -> B1 before submitting"),
        () = async {
            for _ in 0..50_000 {
                YieldOnce(false).await;
            }
        } => panic!("caller2 deadlocked after session became stale during begun"),
    };
    assert_eq!(
        turn2
            .result()
            .await
            .expect("caller2 result")
            .final_message(),
        "done:r2"
    );
    assert_eq!(
        reopens.load(Ordering::Acquire),
        1,
        "caller2 must pre-heal before submitting to stale B0"
    );
    assert_eq!(
        *b0_submitted.get(),
        vec!["r1".to_owned()],
        "stale B0 must not receive caller2's submission"
    );
    assert_eq!(*b1_submitted.get(), vec!["r1".to_owned(), "r2".to_owned()]);
    assert_turn_state(&store, "r1", TurnState::Completed).await;
    assert_turn_state(&store, "r2", TurnState::Completed).await;
}

#[test]
fn pre_submit_waiter_pre_heals_when_session_becomes_stale_prompt() {
    run(assert_pre_submit_waiter_pre_heals_on_stale(
        SubmitKind::Prompt,
    ));
}

#[test]
fn pre_submit_waiter_pre_heals_when_session_becomes_stale_route() {
    run(assert_pre_submit_waiter_pre_heals_on_stale(
        SubmitKind::Route,
    ));
}

struct NoticeGate {
    entered: Arc<Signal>,
    release: Arc<Signal>,
    failed: Arc<Signal>,
}

struct NoticeBackend {
    stopped: Arc<AtomicBool>,
    gate: Option<Arc<NoticeGate>>,
    notices: Arc<Atom<Vec<String>>>,
}

impl LifecycleBackend for NoticeBackend {
    fn harness_family(&self) -> HarnessFamily {
        HarnessFamily::new("pi")
    }

    fn capabilities(&self) -> Capabilities {
        let mut capabilities = Capabilities::NONE;
        capabilities.developer_messages = true;
        capabilities
    }

    fn submit(&self, _: BackendPrompt) -> BackendFuture<Result<BackendTurn>> {
        Box::pin(async {
            Err(NanocodeError::UnsupportedCapability {
                capability: "submit",
            })
        })
    }

    fn route(&self, _: BackendPrompt) -> BackendFuture<Result<BackendPromptRoute>> {
        Box::pin(async {
            Err(NanocodeError::UnsupportedCapability {
                capability: "route",
            })
        })
    }

    fn steer(&self, _: BackendTurnKey, _: Prompt) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn cancel(&self, _: BackendTurnKey) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_harness_model(&self, _: ModelSelection) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_thinking(&self, _: Thinking) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_fast_mode(&self, _: bool) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn compactions(&self) -> Result<Box<dyn Compactions>> {
        Err(NanocodeError::UnsupportedCapability {
            capability: "compaction",
        })
    }

    fn append_developer_message(&self, _: String) -> BackendFuture<Result<AgentSessionContext>> {
        Box::pin(async {
            Err(NanocodeError::UnsupportedCapability {
                capability: "context",
            })
        })
    }

    fn append_developer_notice(
        &self,
        text: String,
        _: Option<String>,
    ) -> BackendFuture<Result<bool>> {
        let stopped = Arc::clone(&self.stopped);
        let gate = self.gate.clone();
        let notices = Arc::clone(&self.notices);
        Box::pin(async move {
            if let Some(gate) = &gate {
                gate.entered.fire();
                gate.release.wait().await;
            }
            if stopped.load(Ordering::Acquire) {
                if let Some(gate) = &gate {
                    gate.failed.fire();
                }
                return Err(NanocodeError::AgentStopped);
            }
            notices.update(|list| list.push(text.clone()));
            Ok(true)
        })
    }

    fn context(&self) -> BackendFuture<Result<AgentSessionContext>> {
        Box::pin(async {
            Err(NanocodeError::UnsupportedCapability {
                capability: "context",
            })
        })
    }

    fn checkpoint(&self) -> BackendFuture<Result<SessionCheckpoint>> {
        Box::pin(async {
            Err(NanocodeError::UnsupportedCapability {
                capability: "checkpoint",
            })
        })
    }

    fn spawn(&self, _: SpawnOptions) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        Box::pin(async {
            Err(NanocodeError::UnsupportedCapability {
                capability: "spawn",
            })
        })
    }

    fn fork(&self, _: ForkRequest) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        Box::pin(async { Err(NanocodeError::UnsupportedCapability { capability: "fork" }) })
    }

    fn flush(&self) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn shutdown(&self) -> BackendFuture<Result<()>> {
        self.stopped.store(true, Ordering::Release);
        Box::pin(async { Ok(()) })
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }
}

struct NoticeReopenOwner {
    generations: Vec<(Arc<NoticeBackend>, Arc<Signal>, Arc<Signal>)>,
    next: std::sync::atomic::AtomicUsize,
}

impl AgentOwner for NoticeReopenOwner {
    fn admit(&self) -> Result<()> {
        Ok(())
    }

    fn finish(&self) {}

    fn adopt(&self, _: usize, _: Agent) -> bool {
        true
    }

    fn release(&self, _: usize) {}

    fn reopen(&self, _: &str) -> Option<BackendFuture<Result<(Agent, AgentEvents)>>> {
        let index = self.next.fetch_add(1, Ordering::AcqRel);
        let (backend, opening, open) = self.generations.get(index)?.clone();
        Some(Box::pin(async move {
            opening.fire();
            open.wait().await;
            let (runtime, events) = BackendRuntime::new(SESSION_ID);
            let agent = runtime.bind(NoticeBackend {
                stopped: Arc::clone(&backend.stopped),
                gate: backend.gate.clone(),
                notices: Arc::clone(&backend.notices),
            });
            Ok((agent, events))
        }))
    }
}

#[test]
fn developer_notice_waits_for_heal_and_retries_on_reopened_backend() {
    run(async {
        let b1_stopped = Arc::new(AtomicBool::new(false));
        let b1_gate = Arc::new(NoticeGate {
            entered: Arc::new(Signal::new()),
            release: Arc::new(Signal::new()),
            failed: Arc::new(Signal::new()),
        });
        let b1_notices = Arc::new(Atom::new(Vec::new()));

        let b2_stopped = Arc::new(AtomicBool::new(false));
        let b2_notices = Arc::new(Atom::new(Vec::new()));
        let b2_opening = Arc::new(Signal::new());
        let b2_open = Arc::new(Signal::new());

        let owner: Arc<dyn AgentOwner> = Arc::new(NoticeReopenOwner {
            generations: vec![(
                Arc::new(NoticeBackend {
                    stopped: Arc::clone(&b2_stopped),
                    gate: None,
                    notices: Arc::clone(&b2_notices),
                }),
                Arc::clone(&b2_opening),
                Arc::clone(&b2_open),
            )],
            next: std::sync::atomic::AtomicUsize::new(0),
        });

        let (runtime, _) = BackendRuntime::new(SESSION_ID);
        let agent = runtime.bind(NoticeBackend {
            stopped: Arc::clone(&b1_stopped),
            gate: Some(Arc::clone(&b1_gate)),
            notices: Arc::clone(&b1_notices),
        });
        let owned = adopt(agent, &owner).await.expect("adopt agent");
        let weak = owned.downgrade();

        let mut notice1 =
            Box::pin(weak.append_developer_notice(
                "Runner hand h1 status: Ready.",
                Some("Runner ".to_owned()),
            ));
        nanocode_sync::select! {
            res = &mut notice1 => panic!("notice1 finished before entering B1: {res:?}"),
            () = b1_gate.entered.wait() => {}
        }

        let mut reopen1 = Box::pin(owned.reopen());
        nanocode_sync::select! {
            res = &mut reopen1 => panic!("reopen1 finished while paused at opening: {res:?}"),
            () = b2_opening.wait() => {}
        }

        b1_stopped.store(true, Ordering::Release);
        b1_gate.release.fire();
        nanocode_sync::select! {
            res = &mut notice1 => panic!("notice1 failed instead of waiting for in-flight heal: {res:?}"),
            () = b1_gate.failed.wait() => {}
        }
        nanocode_sync::select! {
            res = &mut notice1 => panic!("notice1 returned before in-flight heal completed: {res:?}"),
            () = YieldOnce(false) => {}
        }

        b2_open.fire();
        reopen1.await.expect("reopen1 must install B2");
        assert!(
            matches!(notice1.await, Some(Ok(true))),
            "notice1 must retry on B2 after waiting out in-flight heal"
        );
        assert!(b1_notices.get().is_empty());
        assert_eq!(
            *b2_notices.get(),
            vec!["Runner hand h1 status: Ready.".to_owned()]
        );

        let b2_post_swap_stopped = Arc::new(AtomicBool::new(false));
        let b2_post_gate = Arc::new(NoticeGate {
            entered: Arc::new(Signal::new()),
            release: Arc::new(Signal::new()),
            failed: Arc::new(Signal::new()),
        });
        let b2_post_notices = Arc::new(Atom::new(Vec::new()));
        let b3_post_stopped = Arc::new(AtomicBool::new(false));
        let b3_post_notices = Arc::new(Atom::new(Vec::new()));
        let b3_post_open = Arc::new(Signal::new());
        b3_post_open.fire();
        let owner2: Arc<dyn AgentOwner> = Arc::new(NoticeReopenOwner {
            generations: vec![(
                Arc::new(NoticeBackend {
                    stopped: Arc::clone(&b3_post_stopped),
                    gate: None,
                    notices: Arc::clone(&b3_post_notices),
                }),
                Arc::new(Signal::new()),
                b3_post_open,
            )],
            next: std::sync::atomic::AtomicUsize::new(0),
        });
        let (runtime2, _) = BackendRuntime::new(SESSION_ID);
        let owned2 = adopt(
            runtime2.bind(NoticeBackend {
                stopped: Arc::clone(&b2_post_swap_stopped),
                gate: Some(Arc::clone(&b2_post_gate)),
                notices: Arc::clone(&b2_post_notices),
            }),
            &owner2,
        )
        .await
        .expect("adopt agent2");
        let weak2 = owned2.downgrade();

        let mut notice2 =
            Box::pin(weak2.append_developer_notice(
                "Runner hand h2 status: Ready.",
                Some("Runner ".to_owned()),
            ));
        nanocode_sync::select! {
            res = &mut notice2 => panic!("notice2 finished before entering B1: {res:?}"),
            () = b2_post_gate.entered.wait() => {}
        }

        owned2
            .reopen()
            .await
            .expect("reopen2 must install B2 and shut down B1");
        assert!(b2_post_swap_stopped.load(Ordering::Acquire));

        b2_post_gate.release.fire();
        assert!(
            matches!(notice2.await, Some(Ok(true))),
            "notice2 must retry on already-swapped B2 after B1 shuts down"
        );
        assert!(b2_post_notices.get().is_empty());
        assert_eq!(
            *b3_post_notices.get(),
            vec!["Runner hand h2 status: Ready.".to_owned()]
        );

        b3_post_stopped.store(true, Ordering::Release);
        let stopped_outcome = weak2
            .append_developer_notice(
                "Runner hand h2 status: Disconnected.",
                Some("Runner ".to_owned()),
            )
            .await;
        assert!(
            matches!(stopped_outcome, Some(Err(NanocodeError::AgentStopped))),
            "stopped backend with no in-flight heal must return AgentStopped without hanging: {stopped_outcome:?}"
        );

        owned2.shutdown().await.expect("shutdown owned2");
        let closed_outcome = weak2
            .append_developer_notice("Runner hand h2 status: Ready.", Some("Runner ".to_owned()))
            .await;
        assert!(
            matches!(closed_outcome, Some(Err(NanocodeError::AgentStopped))),
            "closed Owned must return AgentStopped: {closed_outcome:?}"
        );
    });
}

struct FlakyReopenOwner {
    store: Arc<MemoryGates>,
    reopens: Arc<std::sync::atomic::AtomicUsize>,
    fail_next: Arc<AtomicBool>,
}

impl AgentOwner for FlakyReopenOwner {
    fn admit(&self) -> Result<()> {
        Ok(())
    }
    fn finish(&self) {}
    fn adopt(&self, _: usize, _: Agent) -> bool {
        true
    }
    fn release(&self, _: usize) {}
    fn reopen(&self, session_id: &str) -> Option<BackendFuture<Result<(Agent, AgentEvents)>>> {
        let store = Arc::clone(&self.store);
        let session_id = session_id.to_owned();
        let reopens = Arc::clone(&self.reopens);
        let fail = self.fail_next.swap(false, Ordering::AcqRel);
        Some(Box::pin(async move {
            reopens.fetch_add(1, Ordering::AcqRel);
            if fail {
                return Err(NanocodeError::InvalidRequest(
                    "transient reopen failure".into(),
                ));
            }
            let facts = make_facts(&store);
            let turns = GateTurns::open(facts.log(&session_id), &session_id)
                .await
                .expect("reopen GateTurns")
                .acknowledging(true);
            let (runtime, events) = BackendRuntime::new(session_id);
            let submitted = Arc::new(Atom::new(Vec::new()));
            let agent = runtime
                .bind(MockBackend::live(Mode::SingleTurn, submitted, None))
                .with_durable_turns(Arc::new(turns));
            Ok((agent, events))
        }))
    }
}

#[test]
fn failed_reopen_marks_owned_stale_and_heals_on_retry() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let facts = make_facts(&store);
        let turns = GateTurns::open(facts.log(SESSION_ID), SESSION_ID)
            .await
            .expect("open GateTurns")
            .acknowledging(true);
        let (runtime, _) = BackendRuntime::new(SESSION_ID);
        let agent = runtime
            .bind(MockBackend::live(
                Mode::SingleTurn,
                Arc::new(Atom::new(Vec::new())),
                None,
            ))
            .with_durable_turns(Arc::new(turns));
        let reopens = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let owner: Arc<dyn AgentOwner> = Arc::new(FlakyReopenOwner {
            store: Arc::clone(&store),
            reopens: Arc::clone(&reopens),
            fail_next: Arc::new(AtomicBool::new(true)),
        });
        let owned = adopt(agent, &owner).await.expect("adopt agent");
        assert!(!owned.is_stopped());

        let first = owned.reopen().await;
        assert!(first.is_err(), "first reopen must fail transiently");
        assert_eq!(reopens.load(Ordering::Acquire), 1);
        assert!(
            owned.is_stopped(),
            "failed reopen must mark Owned stale so is_stopped stays true"
        );

        owned
            .reopen()
            .await
            .expect("second reopen must succeed after transient failure");
        assert_eq!(reopens.load(Ordering::Acquire), 2);
        assert!(!owned.is_stopped());

        owned.shutdown().await.expect("shutdown owned");
        assert!(owned.is_stopped());
        let closed = owned.reopen().await;
        assert!(
            matches!(closed, Err(NanocodeError::AgentStopped)),
            "closed Owned must refuse reopen with AgentStopped: {closed:?}"
        );
        assert_eq!(reopens.load(Ordering::Acquire), 2);
    });
}

#[test]
fn a_weak_agent_keeps_the_turn_log_attached_after_adoption() {
    run(async {
        let store = Arc::new(MemoryGates::new());
        let log: Arc<dyn DurableTurns> = Arc::new(
            GateTurns::open(make_facts(&store).log(SESSION_ID), SESSION_ID)
                .await
                .expect("open GateTurns"),
        );
        let (runtime, _) = BackendRuntime::new(SESSION_ID);
        let owner: Arc<dyn AgentOwner> = Arc::new(StoppedThenLiveOwner {
            store,
            attempts: std::sync::atomic::AtomicUsize::new(0),
            submitted: Arc::new(Atom::new(Vec::new())),
        });
        let owned = adopt(runtime.bind(MockBackend::stopped()), &owner)
            .await
            .expect("adopt agent")
            .with_durable_turns(Arc::clone(&log));
        let held = Arc::strong_count(&log);

        let upgraded = owned.downgrade().upgrade().expect("the agent is alive");

        assert_eq!(Arc::strong_count(&log), held + 1);
        drop(upgraded);
    });
}
