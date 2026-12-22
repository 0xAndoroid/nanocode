use std::{
    future::{Future, poll_fn},
    io::Write as _,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    task::Poll,
    time::Duration,
};

use nanocode_code_mode::{
    MCP_DISPATCH_TOOL, Tool, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolResult,
    contract::ToolCallFuture,
    embedded::{
        CodeModeExecution, CodeModeHost, CodeModeHostError, CodeModeObserver, HostFuture,
        OwnedToolContext,
    },
    remote::{
        ExecutorOptions, HandActivity, HandBrain, HandCore, HandHost, HandSession, RemoteClient,
        RemoteContext, RemoteDelivery, RemoteFrame, RemoteLink, RemoteOperation, RemoteTransport,
        ResumingRequest,
    },
};
use nanocode_sync::{Atom, Signal, Slot, mpsc};
use serde_json::{Value, json};

use super::{ORIGINAL, REPLACEMENT, catalog, poll};
use crate::cellcalls::{Clock, cell_context};

#[derive(Default)]
struct HeldEffects {
    started: AtomicU64,
    finished: AtomicU64,
    release: Signal,
}

struct HeldProbe {
    effects: Arc<HeldEffects>,
    client: RemoteClient,
    hold: fn(&str, &str) -> bool,
}

impl Tool for HeldProbe {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::function(MCP_DISPATCH_TOOL, "probe", json!({"type":"object"}))
    }

    fn execute<'a, 'b, 'c>(
        &'a self,
        _input: ToolInput,
        context: ToolContext<'b>,
    ) -> ToolCallFuture<'c, ToolResult>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        Box::pin(async move {
            self.effects.started.fetch_add(1, Ordering::SeqCst);
            if (self.hold)(context.session_id(), context.call_id()) {
                self.effects.release.wait().await;
            }
            if self.client.callback_usage_for_sim().0 == 0 {
                return Ok(ToolOutput::error("uncharged callback request"));
            }
            self.effects.finished.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutput::text("probe payload"))
        })
    }
}

fn hold_code9(_session: &str, call_id: &str) -> bool {
    call_id.ends_with("/code-9")
}

fn hold_after_zero(_session: &str, call_id: &str) -> bool {
    !call_id.ends_with("/code-0")
}

const fn hold_never(_session: &str, _call_id: &str) -> bool {
    false
}

struct WaiterSession {
    brain: HandBrain,
    returned: Arc<AtomicU64>,
    succeeded: Arc<AtomicU64>,
    after_close: Arc<Signal>,
}

impl HandSession for WaiterSession {
    fn execute<'a>(
        &'a self,
        source: &'a str,
        mut context: OwnedToolContext,
        _observer: &'a mut dyn CodeModeObserver,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async move {
            if let Some(count) = source.strip_prefix("edge:") {
                let n = count
                    .parse::<usize>()
                    .map_err(|issue| CodeModeHostError::new(issue.to_string()))?;
                let mut first =
                    cell_context(&context.session_id, &format!("{}/code-0", context.call_id));
                first.turn_id = context.turn_id.clone();
                let answer = self
                    .brain
                    .execute(MCP_DISPATCH_TOOL, json!({}), first.as_context())
                    .await
                    .ok_or_else(|| CodeModeHostError::new("callback_retire: missing edge tool"))?;
                if !answer.success {
                    return Err(CodeModeHostError::new(
                        "callback_retire: edge code-0 did not succeed",
                    ));
                }
                self.returned.fetch_add(1, Ordering::SeqCst);
                self.succeeded.fetch_add(1, Ordering::SeqCst);
                let mut pending = Vec::with_capacity(n);
                for index in 1..=n {
                    let mut nested = cell_context(
                        &context.session_id,
                        &format!("{}/code-{index}", context.call_id),
                    );
                    nested.turn_id = context.turn_id.clone();
                    let brain = self.brain.clone();
                    pending.push(Box::pin(async move {
                        brain
                            .execute(MCP_DISPATCH_TOOL, json!({"i": index}), nested.as_context())
                            .await
                            .unwrap_or_else(|| ToolOutput::error("missing"))
                    }));
                }
                poll_fn(|cx| {
                    pending.retain_mut(|fut| {
                        if let Poll::Ready(result) = fut.as_mut().poll(cx) {
                            self.returned.fetch_add(1, Ordering::SeqCst);
                            if result.success {
                                self.succeeded.fetch_add(1, Ordering::SeqCst);
                            }
                            false
                        } else {
                            true
                        }
                    });
                    if pending.is_empty() {
                        Poll::Ready(())
                    } else {
                        Poll::Pending
                    }
                })
                .await;
                return Ok(CodeModeExecution {
                    cell: None,
                    output: ToolOutput::text("done").output,
                    success: false,
                    nested_calls: Vec::new(),
                    notifications: Vec::new(),
                    truncated: false,
                });
            }
            if source == "answer-races" {
                let mut first =
                    cell_context(&context.session_id, &format!("{}/code-0", context.call_id));
                first.turn_id = context.turn_id.clone();
                let taken = self
                    .brain
                    .execute(MCP_DISPATCH_TOOL, json!({"step": 0}), first.as_context())
                    .await
                    .ok_or_else(|| CodeModeHostError::new("callback_retire: missing race tool"))?;
                self.returned.fetch_add(1, Ordering::SeqCst);
                if taken.success {
                    self.succeeded.fetch_add(1, Ordering::SeqCst);
                }
                let mut second =
                    cell_context(&context.session_id, &format!("{}/code-1", context.call_id));
                second.turn_id = context.turn_id.clone();
                let mut third =
                    cell_context(&context.session_id, &format!("{}/code-2", context.call_id));
                third.turn_id = context.turn_id.clone();
                let mut f1 = Box::pin(self.brain.execute(
                    MCP_DISPATCH_TOOL,
                    json!({"step": 1}),
                    second.as_context(),
                ));
                let mut f2 = Box::pin(self.brain.execute(
                    MCP_DISPATCH_TOOL,
                    json!({"step": 2}),
                    third.as_context(),
                ));
                let _ = poll(f1.as_mut());
                let _ = poll(f2.as_mut());
                self.after_close.wait().await;
                for result in [f1.await, f2.await] {
                    self.returned.fetch_add(1, Ordering::SeqCst);
                    if result.is_some_and(|out| out.success) {
                        self.succeeded.fetch_add(1, Ordering::SeqCst);
                    }
                }
                return Ok(CodeModeExecution {
                    cell: None,
                    output: ToolOutput::text("races").output,
                    success: false,
                    nested_calls: Vec::new(),
                    notifications: Vec::new(),
                    truncated: false,
                });
            }
            context.call_id.push_str("/code-9");
            let value = self
                .brain
                .execute(
                    MCP_DISPATCH_TOOL,
                    json!({"payload": "x".repeat(65536)}),
                    context.as_context(),
                )
                .await
                .ok_or_else(|| CodeModeHostError::new("callback_retire: missing dispatch tool"))?;
            self.returned.fetch_add(1, Ordering::SeqCst);
            if value.success {
                self.succeeded.fetch_add(1, Ordering::SeqCst);
            }
            Ok(CodeModeExecution {
                cell: None,
                output: value.output,
                success: value.success,
                nested_calls: Vec::new(),
                notifications: Vec::new(),
                truncated: false,
            })
        })
    }

    fn wait<'a>(
        &'a self,
        _input: &'a str,
        _context: OwnedToolContext,
        _observer: &'a mut dyn CodeModeObserver,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async { Err(CodeModeHostError::new("wait unsupported")) })
    }

    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: OwnedToolContext,
    ) -> HostFuture<'a, ToolOutput> {
        Box::pin(async { std::future::pending().await })
    }

    fn cancel<'a>(&'a self, _observer: &'a mut dyn CodeModeObserver) -> HostFuture<'a, ()> {
        Box::pin(async {})
    }

    fn cancel_turn<'a>(&'a self, _observer: &'a mut dyn CodeModeObserver) -> HostFuture<'a, ()> {
        Box::pin(async {})
    }

    fn detach_turn<'a>(
        &'a self,
        _observers: nanocode_code_mode::remote::DetachedObservers<'a>,
    ) -> HostFuture<'a, ()> {
        Box::pin(async {})
    }

    fn begin_turn(&self) {}

    fn preempt(&self) -> HostFuture<'_, ()> {
        Box::pin(async {})
    }

    fn settle_preempt(&self) {}

    fn close(&self) -> HostFuture<'_, ()> {
        Box::pin(async {})
    }
}

struct WaiterHost {
    brain: Arc<Slot<HandBrain>>,
    returned: Arc<AtomicU64>,
    succeeded: Arc<AtomicU64>,
    after_close: Arc<Signal>,
}

impl HandHost for WaiterHost {
    fn definitions(&self) -> HostFuture<'_, Vec<ToolDefinition>> {
        Box::pin(async {
            vec![ToolDefinition::function(
                "solo",
                "standalone tool",
                json!({"type":"object"}),
            )]
        })
    }

    fn workspace(&self) -> Option<String> {
        None
    }

    fn selects_tools(&self) -> bool {
        false
    }

    fn open(
        &self,
        _session_id: &str,
        _excluded: Vec<String>,
        brain: HandBrain,
    ) -> Result<Arc<dyn HandSession>, CodeModeHostError> {
        self.brain.put(brain.clone());
        Ok(Arc::new(WaiterSession {
            brain,
            returned: Arc::clone(&self.returned),
            succeeded: Arc::clone(&self.succeeded),
            after_close: Arc::clone(&self.after_close),
        }))
    }

    fn end_turn<'a>(
        &'a self,
        _session_id: &'a str,
        _turn_id: &'a str,
        _hook_event_name: &'a str,
    ) -> HostFuture<'a, ()> {
        Box::pin(async {})
    }

    fn spawn(&self, task: HostFuture<'static, ()>) {
        nanocode_platform::spawn(task);
    }
}

#[derive(Default)]
struct WireCounts {
    cancel_calls: AtomicU64,
    cancel_turns: AtomicU64,
    callback_results: AtomicU64,
    callback_retires: AtomicU64,
    hand_callbacks_seen: AtomicU64,
    hand_callback_cancels: AtomicU64,
}

#[derive(Clone)]
struct Endpoint {
    executor: HandCore,
    connection: u64,
}

struct RetireLink {
    endpoint: Arc<Atom<Endpoint>>,
    inbound: Slot<mpsc::UnboundedReceiver<RemoteFrame>>,
    resumes: Option<String>,
    delay_id0_ms: u64,
    blackhole: Arc<AtomicBool>,
    send_gate: Arc<Atom<Option<Arc<Signal>>>>,
    intercept_id: Option<u64>,
    intercepted: Arc<Slot<RemoteFrame>>,
    counts: Arc<WireCounts>,
}

impl RemoteLink for RetireLink {
    fn resumes(&self) -> Option<String> {
        self.resumes.clone()
    }

    fn send(
        &self,
        frames: Vec<RemoteFrame>,
        _delivery: RemoteDelivery,
    ) -> HostFuture<'_, Result<(), CodeModeHostError>> {
        let gate = self.send_gate.read(Clone::clone);
        let delay = self.delay_id0_ms > 0
            && frames.iter().any(|frame| {
                matches!(
                    frame,
                    RemoteFrame::CallbackResult {
                        id: 0,
                        result: Ok(_)
                    }
                )
            });
        let delay_ms = self.delay_id0_ms;
        Box::pin(async move {
            if let Some(signal) = gate {
                signal.wait().await;
            }
            let target = self.endpoint.get();
            for frame in frames {
                match &frame {
                    RemoteFrame::Request {
                        operation: RemoteOperation::CancelCall { .. },
                        ..
                    } => {
                        self.counts.cancel_calls.fetch_add(1, Ordering::SeqCst);
                    }
                    RemoteFrame::Request {
                        operation: RemoteOperation::CancelTurn { .. },
                        ..
                    } => {
                        self.counts.cancel_turns.fetch_add(1, Ordering::SeqCst);
                    }
                    RemoteFrame::CallbackResult { result, .. } => {
                        self.counts.callback_results.fetch_add(1, Ordering::SeqCst);
                        if result.is_err() {
                            self.counts.callback_retires.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                    _ => {}
                }
                if let RemoteFrame::CallbackResult { id, .. } = &frame
                    && self.intercept_id == Some(*id)
                {
                    self.intercepted.put(frame);
                    continue;
                }
                if !self.blackhole.load(Ordering::SeqCst) {
                    target.executor.receive(target.connection, frame);
                }
            }
            if delay {
                nanocode_platform::sleep(Duration::from_millis(delay_ms)).await;
            }
            Ok(())
        })
    }

    fn receive(&self) -> HostFuture<'_, Result<Vec<RemoteFrame>, CodeModeHostError>> {
        Box::pin(async {
            let mut rx = self
                .inbound
                .take()
                .ok_or_else(|| CodeModeHostError::new("retire receive already taken"))?;
            let next = rx.recv().await;
            let _ = self.inbound.put(rx);
            let Some(frame) = next else {
                return Err(CodeModeHostError::new("retire link closed"));
            };
            match &frame {
                RemoteFrame::Callback { .. } => {
                    self.counts
                        .hand_callbacks_seen
                        .fetch_add(1, Ordering::SeqCst);
                }
                RemoteFrame::CallbackCancel { .. } => {
                    self.counts
                        .hand_callback_cancels
                        .fetch_add(1, Ordering::SeqCst);
                }
                _ => {}
            }
            Ok(vec![frame])
        })
    }

    fn close<'a>(&'a self, _reason: &'a str) -> HostFuture<'a, ()> {
        Box::pin(async {})
    }
}

fn forward_hand(
    mut from_hand: mpsc::UnboundedReceiver<String>,
    to_client: mpsc::UnboundedSender<RemoteFrame>,
) -> nanocode_platform::HostFuture {
    Box::pin(async move {
        while let Some(text) = from_hand.recv().await {
            if let Ok(frame) = serde_json::from_str::<RemoteFrame>(&text)
                && to_client.send(frame).is_err()
            {
                break;
            }
        }
    })
}

fn pump(spawned: &mut Vec<nanocode_platform::HostFuture>) {
    for _ in 0..32 {
        spawned.extend(crate::host::spawned().into_iter().map(|(future, _)| future));
        spawned.retain_mut(|future| poll(future.as_mut()).is_pending());
    }
}

struct Rig {
    executor: HandCore,
    _connection: nanocode_code_mode::remote::HandConnection,
    brain: Arc<Slot<HandBrain>>,
    returned: Arc<AtomicU64>,
    succeeded: Arc<AtomicU64>,
    after_close: Arc<Signal>,
    endpoint: Arc<Atom<Endpoint>>,
    to_client: mpsc::UnboundedSender<RemoteFrame>,
    blackhole: Arc<AtomicBool>,
    send_gate: Arc<Atom<Option<Arc<Signal>>>>,
    intercepted: Arc<Slot<RemoteFrame>>,
    counts: Arc<WireCounts>,
    client: RemoteClient,
    spawned: Vec<nanocode_platform::HostFuture>,
}

impl Rig {
    fn open(
        timeout: Option<Duration>,
        resumes: Option<String>,
        delay_id0_ms: u64,
        intercept_id: Option<u64>,
    ) -> Self {
        let brain = Arc::new(Slot::default());
        let returned = Arc::new(AtomicU64::new(0));
        let succeeded = Arc::new(AtomicU64::new(0));
        let after_close = Arc::new(Signal::new());
        let host = Arc::new(WaiterHost {
            brain: Arc::clone(&brain),
            returned: Arc::clone(&returned),
            succeeded: Arc::clone(&succeeded),
            after_close: Arc::clone(&after_close),
        });
        let (executor, hand_driver) = HandCore::new(
            host,
            ExecutorOptions::default(),
            HandActivity::new(Vec::new()),
        );
        let (tx_hand, rx_hand) = mpsc::unbounded_channel();
        let connection = executor.connect(tx_hand, 1_048_576);
        let (to_client, inbound) = mpsc::unbounded_channel();
        let endpoint = Arc::new(Atom::new(Endpoint {
            executor: executor.clone(),
            connection: connection.id,
        }));
        let blackhole = Arc::default();
        let send_gate = Arc::default();
        let intercepted = Arc::default();
        let counts = Arc::new(WireCounts::default());
        let link = RetireLink {
            endpoint: Arc::clone(&endpoint),
            inbound: Slot::new(Some(inbound)),
            resumes,
            delay_id0_ms,
            blackhole: Arc::clone(&blackhole),
            send_gate: Arc::clone(&send_gate),
            intercept_id,
            intercepted: Arc::clone(&intercepted),
            counts: Arc::clone(&counts),
        };
        let (client, client_driver) = RemoteClient::new(link, timeout);
        let spawned: Vec<nanocode_platform::HostFuture> = vec![
            hand_driver,
            forward_hand(rx_hand, to_client.clone()),
            Box::pin(async move {
                let _ = client_driver.await;
            }),
        ];
        Self {
            executor,
            _connection: connection,
            brain,
            returned,
            succeeded,
            after_close,
            endpoint,
            to_client,
            blackhole,
            send_gate,
            intercepted,
            counts,
            client,
            spawned,
        }
    }

    fn pump(&mut self) {
        pump(&mut self.spawned);
    }
}

fn check_core_modes(clock: &Clock, verbose: bool) -> Result<(), String> {
    for mode in ["normal", "drop", "timeout", "cancel-call", "named-turn"] {
        let mut rig = Rig::open(Some(Duration::from_secs(30)), None, 0, None);
        let remote_host = rig.client.clone().into_host(Vec::new());

        let effects_a = Arc::new(HeldEffects::default());
        let mut ctx_a = cell_context(
            mode,
            if mode == "named-turn" {
                "cell-a"
            } else {
                "cell"
            },
        );
        ctx_a.turn_id = Some("turn-id".into());
        let tool_a: Arc<dyn Tool> = Arc::new(HeldProbe {
            effects: Arc::clone(&effects_a),
            client: rig.client.clone(),
            hold: hold_code9,
        });
        let mut call_a = remote_host.execute_with_local_tools(
            "held-mcp",
            ctx_a.as_context(),
            vec![tool_a],
            None,
        );
        if poll(call_a.as_mut()).is_ready() {
            return Err(format!("callback_retire: {mode} finished before callback"));
        }

        let effects_b = Arc::new(HeldEffects::default());
        let mut ctx_b = cell_context(mode, "cell-b");
        ctx_b.turn_id = Some("turn-id".into());
        let mut call_b = if mode == "named-turn" {
            let tool_b: Arc<dyn Tool> = Arc::new(HeldProbe {
                effects: Arc::clone(&effects_b),
                client: rig.client.clone(),
                hold: hold_code9,
            });
            let mut f = remote_host.execute_with_local_tools(
                "held-mcp",
                ctx_b.as_context(),
                vec![tool_b],
                None,
            );
            if poll(f.as_mut()).is_ready() {
                return Err("callback_retire: named-turn cell-b finished early".into());
            }
            Some(f)
        } else {
            None
        };

        let sibling_effects = Arc::new(HeldEffects::default());
        let mut sibling_ctx = cell_context(mode, "sibling");
        sibling_ctx.turn_id = Some(if mode == "cancel-call" {
            "turn-id".into()
        } else {
            "other-turn".into()
        });
        let mut sibling_call = if matches!(mode, "cancel-call" | "named-turn") {
            let sibling_tool: Arc<dyn Tool> = Arc::new(HeldProbe {
                effects: Arc::clone(&sibling_effects),
                client: rig.client.clone(),
                hold: hold_code9,
            });
            let mut f = remote_host.execute_with_local_tools(
                "held-mcp",
                sibling_ctx.as_context(),
                vec![sibling_tool],
                None,
            );
            if poll(f.as_mut()).is_ready() {
                return Err(format!("callback_retire: {mode} sibling finished early"));
            }
            Some(f)
        } else {
            None
        };

        rig.pump();
        let hand = rig
            .brain
            .take()
            .ok_or_else(|| format!("callback_retire: {mode} hand never opened"))?;
        if effects_a.started.load(Ordering::SeqCst) != 1
            || effects_a.finished.load(Ordering::SeqCst) != 0
            || rig.returned.load(Ordering::SeqCst) != 0
            || rig.client.callback_usage_for_sim().0 == 0
            || hand.callback_usage_for_sim().0 == 0
        {
            return Err(format!("callback_retire: {mode} did not hold callback"));
        }
        if mode == "named-turn"
            && (effects_b.started.load(Ordering::SeqCst) != 1
                || effects_b.finished.load(Ordering::SeqCst) != 0)
        {
            return Err("callback_retire: named-turn cell-b did not hold callback".into());
        }
        if matches!(mode, "cancel-call" | "named-turn")
            && (sibling_effects.started.load(Ordering::SeqCst) != 1
                || sibling_effects.finished.load(Ordering::SeqCst) != 0)
        {
            return Err(format!(
                "callback_retire: {mode} sibling did not hold callback"
            ));
        }

        let mut held_a = Some(call_a);
        match mode {
            "drop" => {
                drop(held_a.take());
            }
            "timeout" => {
                clock.skip(Duration::from_secs(100));
                match poll(held_a.as_mut().unwrap().as_mut()) {
                    Poll::Ready(Err(issue)) if issue.to_string().contains("deadline elapsed") => {}
                    other => {
                        return Err(format!(
                            "callback_retire: timeout returned unexpected {other:?}"
                        ));
                    }
                }
                drop(held_a.take());
            }
            "cancel-call" => {
                rig.client
                    .notify(RemoteOperation::CancelCall {
                        session_id: mode.into(),
                        call_id: "cell".into(),
                    })
                    .map_err(|issue| issue.to_string())?;
            }
            "named-turn" => {
                rig.client
                    .notify(RemoteOperation::CancelTurn {
                        session_id: mode.into(),
                        turn_id: Some("turn-id".into()),
                    })
                    .map_err(|issue| issue.to_string())?;
            }
            _ => {}
        }
        rig.pump();

        if mode != "normal" {
            let expected_pre_returns = if mode == "named-turn" { 2 } else { 1 };
            let (want_cc, want_ct) = match mode {
                "drop" | "named-turn" => (0, 1),
                "timeout" | "cancel-call" => (1, 0),
                _ => (0, 0),
            };
            if rig.counts.cancel_calls.load(Ordering::SeqCst) != want_cc
                || rig.counts.cancel_turns.load(Ordering::SeqCst) != want_ct
                || rig.counts.callback_retires.load(Ordering::SeqCst) != 0
                || rig.counts.hand_callback_cancels.load(Ordering::SeqCst)
                    != u64::from(mode == "drop")
            {
                return Err(format!(
                    "callback_retire: {mode} wrong close control counts cc={} ct={} retires={} hand_cancels={}",
                    rig.counts.cancel_calls.load(Ordering::SeqCst),
                    rig.counts.cancel_turns.load(Ordering::SeqCst),
                    rig.counts.callback_retires.load(Ordering::SeqCst),
                    rig.counts.hand_callback_cancels.load(Ordering::SeqCst),
                ));
            }
            if rig.returned.load(Ordering::SeqCst) != expected_pre_returns
                || rig.succeeded.load(Ordering::SeqCst) != 0
            {
                return Err(format!(
                    "callback_retire: {mode} Hand waiter stranded before effect release (returned={}, hand={:?})",
                    rig.returned.load(Ordering::SeqCst),
                    hand.callback_usage_for_sim()
                ));
            }
            if !matches!(mode, "cancel-call" | "named-turn")
                && hand.callback_usage_for_sim() != (0, 0)
            {
                return Err(format!(
                    "callback_retire: {mode} Hand kept charge before drain {:?}",
                    hand.callback_usage_for_sim()
                ));
            }
            if matches!(mode, "cancel-call" | "named-turn") {
                match poll(held_a.take().unwrap().as_mut()) {
                    Poll::Ready(Ok(exec)) if !exec.success => {}
                    other => {
                        return Err(format!(
                            "callback_retire: {mode} outer cell-a not ready before drain: {other:?}"
                        ));
                    }
                }
                if let Some(mut outer_b) = call_b.take() {
                    match poll(outer_b.as_mut()) {
                        Poll::Ready(Ok(exec)) if !exec.success => {}
                        other => {
                            return Err(format!(
                                "callback_retire: named-turn outer cell-b not ready: {other:?}"
                            ));
                        }
                    }
                }
            }
        }

        effects_a.release.fire();
        if mode == "named-turn" {
            effects_b.release.fire();
        }
        rig.pump();

        if effects_a.started.load(Ordering::SeqCst) != 1
            || effects_a.finished.load(Ordering::SeqCst) != 1
        {
            return Err(format!(
                "callback_retire: {mode} effect_a did not drain once"
            ));
        }
        if mode == "named-turn"
            && (effects_b.started.load(Ordering::SeqCst) != 1
                || effects_b.finished.load(Ordering::SeqCst) != 1)
        {
            return Err("callback_retire: named-turn effect_b did not drain once".into());
        }
        if mode == "normal" {
            match poll(held_a.take().unwrap().as_mut()) {
                Poll::Ready(Ok(exec)) if exec.success => {}
                other => {
                    return Err(format!("callback_retire: normal outer returned {other:?}"));
                }
            }
            if rig.returned.load(Ordering::SeqCst) != 1
                || rig.succeeded.load(Ordering::SeqCst) != 1
                || rig.counts.cancel_calls.load(Ordering::SeqCst) != 0
                || rig.counts.cancel_turns.load(Ordering::SeqCst) != 0
            {
                return Err("callback_retire: normal sent unexpected cancel or failed".into());
            }
        } else if rig.counts.callback_results.load(Ordering::SeqCst) != 0
            || rig.succeeded.load(Ordering::SeqCst) != 0
        {
            return Err(format!(
                "callback_retire: {mode} late result escaped after close"
            ));
        }

        if let Some(mut sibling) = sibling_call.take() {
            if poll(sibling.as_mut()).is_ready() || hand.callback_usage_for_sim().0 == 0 {
                return Err(format!("callback_retire: {mode} cancelled live sibling"));
            }
            sibling_effects.release.fire();
            rig.pump();
            match poll(sibling.as_mut()) {
                Poll::Ready(Ok(exec)) if exec.success => {}
                other => {
                    return Err(format!("callback_retire: {mode} sibling failed {other:?}"));
                }
            }
            let expected_total = if mode == "named-turn" { 3 } else { 2 };
            if sibling_effects.started.load(Ordering::SeqCst) != 1
                || sibling_effects.finished.load(Ordering::SeqCst) != 1
                || rig.returned.load(Ordering::SeqCst) != expected_total
                || rig.succeeded.load(Ordering::SeqCst) != 1
            {
                return Err(format!("callback_retire: {mode} sibling counts wrong"));
            }
        }

        if rig.client.callback_usage_for_sim() != (0, 0)
            || hand.callback_usage_for_sim() != (0, 0)
            || rig.client.failure().is_some()
        {
            return Err(format!(
                "callback_retire: {mode} retained bytes client={:?} hand={:?} failure={:?}",
                rig.client.callback_usage_for_sim(),
                hand.callback_usage_for_sim(),
                rig.client.failure()
            ));
        }
        if verbose {
            let _ = writeln!(
                std::io::stdout(),
                "callback_retire {mode} verified returned={} succeeded={} cc={} ct={} client=(0, 0) hand=(0, 0)",
                rig.returned.load(Ordering::SeqCst),
                rig.succeeded.load(Ordering::SeqCst),
                rig.counts.cancel_calls.load(Ordering::SeqCst),
                rig.counts.cancel_turns.load(Ordering::SeqCst),
            );
        }
    }
    Ok(())
}

fn check_resumed_drop(verbose: bool) -> Result<(), String> {
    let brain = Arc::new(Slot::default());
    let returned = Arc::new(AtomicU64::new(0));
    let succeeded = Arc::new(AtomicU64::new(0));
    let after_close = Arc::new(Signal::new());
    let host = Arc::new(WaiterHost {
        brain: Arc::clone(&brain),
        returned: Arc::clone(&returned),
        succeeded: Arc::clone(&succeeded),
        after_close,
    });
    let (executor, hand_driver) = HandCore::new(
        host,
        ExecutorOptions::default(),
        HandActivity::new(Vec::new()),
    );
    let mut spawned: Vec<nanocode_platform::HostFuture> = vec![hand_driver];
    let (tx1, _rx1) = mpsc::unbounded_channel();
    let conn1 = executor.connect(tx1, 1_048_576);
    executor.receive(
        conn1.id,
        RemoteFrame::Request {
            id: 42,
            operation: RemoteOperation::Execute {
                source: "held-mcp".into(),
                context: RemoteContext::new(
                    "resumed-drop".into(),
                    "cell".into(),
                    Some("turn-id".into()),
                ),
                local_tools: vec![ToolDefinition::function(
                    MCP_DISPATCH_TOOL,
                    "probe",
                    json!({"type":"object"}),
                )],
                local_tools_key: None,
                hand: None,
                selected_tools: None,
            },
            max_frame_bytes: None,
            resumable: true,
            extend_yield: false,
        },
    );
    pump(&mut spawned);
    let hand = brain
        .take()
        .ok_or("callback_retire: resumed-drop hand never opened")?;
    if hand.callback_usage_for_sim().0 == 0 || returned.load(Ordering::SeqCst) != 0 {
        return Err("callback_retire: resumed-drop did not park waiting callback".into());
    }
    let (tx2, rx2) = mpsc::unbounded_channel();
    let conn2 = executor.connect(tx2, 1_048_576);
    let (to_client, inbound) = mpsc::unbounded_channel();
    let counts = Arc::new(WireCounts::default());
    let link2 = RetireLink {
        endpoint: Arc::new(Atom::new(Endpoint {
            executor: executor.clone(),
            connection: conn2.id,
        })),
        inbound: Slot::new(Some(inbound)),
        resumes: Some(ORIGINAL.into()),
        delay_id0_ms: 0,
        blackhole: Arc::default(),
        send_gate: Arc::default(),
        intercept_id: None,
        intercepted: Arc::default(),
        counts: Arc::clone(&counts),
    };
    let (client2, driver2, mut waiting) = RemoteClient::resume_requests(
        link2,
        Some(Duration::from_secs(30)),
        vec![ResumingRequest::Origin {
            id: 42,
            session_id: "resumed-drop".into(),
            call_id: "cell".into(),
            turn_id: Some("turn-id".into()),
        }],
        None,
    );
    let effects = Arc::new(HeldEffects::default());
    client2.adopt(
        &RemoteContext::new("resumed-drop".into(), "cell".into(), Some("turn-id".into())),
        vec![Arc::new(HeldProbe {
            effects: Arc::clone(&effects),
            client: client2.clone(),
            hold: hold_code9,
        })],
    );
    spawned.push(forward_hand(rx2, to_client));
    spawned.push(Box::pin(async move {
        let _ = driver2.await;
    }));
    pump(&mut spawned);
    if effects.started.load(Ordering::SeqCst) != 1
        || effects.finished.load(Ordering::SeqCst) != 0
        || returned.load(Ordering::SeqCst) != 0
        || client2.callback_usage_for_sim().0 == 0
        || hand.callback_usage_for_sim().0 == 0
    {
        return Err("callback_retire: resumed-drop did not admit held callback".into());
    }

    drop(waiting.pop());
    pump(&mut spawned);
    if counts.cancel_calls.load(Ordering::SeqCst) != 1
        || counts.cancel_turns.load(Ordering::SeqCst) != 0
        || counts.callback_retires.load(Ordering::SeqCst) != 0
        || counts.hand_callback_cancels.load(Ordering::SeqCst) != 0
        || returned.load(Ordering::SeqCst) != 1
        || succeeded.load(Ordering::SeqCst) != 0
        || hand.callback_usage_for_sim() != (0, 0)
    {
        return Err(format!(
            "callback_retire: resumed-drop failed pre-drain retirement returned={} cc={} hand={:?}",
            returned.load(Ordering::SeqCst),
            counts.cancel_calls.load(Ordering::SeqCst),
            hand.callback_usage_for_sim()
        ));
    }
    effects.release.fire();
    pump(&mut spawned);
    if effects.started.load(Ordering::SeqCst) != 1
        || effects.finished.load(Ordering::SeqCst) != 1
        || counts.callback_results.load(Ordering::SeqCst) != 0
        || client2.callback_usage_for_sim() != (0, 0)
        || hand.callback_usage_for_sim() != (0, 0)
        || client2.failure().is_some()
    {
        return Err(format!(
            "callback_retire: resumed-drop post-drain wrong client={:?} hand={:?}",
            client2.callback_usage_for_sim(),
            hand.callback_usage_for_sim()
        ));
    }
    drop((conn1, conn2, spawned));

    let (to_client3, inbound3) = mpsc::unbounded_channel();
    let blackhole3 = Arc::new(AtomicBool::new(true));
    let counts3 = Arc::new(WireCounts::default());
    let link3 = RetireLink {
        endpoint: Arc::new(Atom::new(Endpoint {
            executor,
            connection: 0,
        })),
        inbound: Slot::new(Some(inbound3)),
        resumes: Some(ORIGINAL.into()),
        delay_id0_ms: 0,
        blackhole: Arc::clone(&blackhole3),
        send_gate: Arc::default(),
        intercept_id: None,
        intercepted: Arc::default(),
        counts: Arc::clone(&counts3),
    };
    let (_client3, driver3, waiting3) = RemoteClient::resume_requests(
        link3,
        Some(Duration::from_secs(30)),
        vec![
            ResumingRequest::Id(101),
            ResumingRequest::Origin {
                id: 102,
                session_id: "no-cb".into(),
                call_id: "cell".into(),
                turn_id: None,
            },
            ResumingRequest::Origin {
                id: 103,
                session_id: "yielded".into(),
                call_id: "cell".into(),
                turn_id: None,
            },
        ],
        None,
    );
    let mut spawned3: Vec<nanocode_platform::HostFuture> = vec![Box::pin(async move {
        let _ = driver3.await;
    })];
    pump(&mut spawned3);
    blackhole3.store(false, Ordering::SeqCst);
    let _ = to_client3.send(RemoteFrame::Reply {
        id: 103,
        result: Ok(Some(
            json!({"cell":{"origin_call_id":"cell","running":true}}),
        )),
    });
    pump(&mut spawned3);
    drop(waiting3);
    pump(&mut spawned3);
    if counts3.cancel_calls.load(Ordering::SeqCst) != 0
        || counts3.cancel_turns.load(Ordering::SeqCst) != 0
    {
        return Err(
            "callback_retire: dropped id-only, unadmitted, or disarmed recovery sent CancelCall"
                .into(),
        );
    }
    if verbose {
        let _ = writeln!(
            std::io::stdout(),
            "callback_retire resumed-drop verified returned=1 cc=1 disarmed/id-only/no-cb cc=0 client=(0, 0) hand=(0, 0)"
        );
    }
    Ok(())
}

fn check_retire_limit(clock: &Clock, verbose: bool) -> Result<(), String> {
    for (n, delay) in [(1023usize, true), (1024, false), (1024, true)] {
        let mut rig = Rig::open(None, None, if delay { 50 } else { 0 }, None);
        let remote_host = rig.client.clone().into_host(Vec::new());
        let mut ctx = cell_context("edge", "cell");
        ctx.turn_id = Some("named".into());
        let effects = Arc::new(HeldEffects::default());
        let tool: Arc<dyn Tool> = Arc::new(HeldProbe {
            effects: Arc::clone(&effects),
            client: rig.client.clone(),
            hold: hold_after_zero,
        });
        let source = format!("edge:{n}");
        let mut outer =
            remote_host.execute_with_local_tools(&source, ctx.as_context(), vec![tool], None);
        if poll(outer.as_mut()).is_ready() {
            return Err(format!("callback_retire: edge({n},{delay}) finished early"));
        }
        for _ in 0..5 {
            rig.pump();
        }
        let hand = rig
            .brain
            .take()
            .ok_or_else(|| format!("callback_retire: edge({n},{delay}) hand never opened"))?;
        if effects.started.load(Ordering::SeqCst) != 1 + n as u64
            || effects.finished.load(Ordering::SeqCst) != 1
            || rig.returned.load(Ordering::SeqCst) != 1
            || rig.succeeded.load(Ordering::SeqCst) != 1
        {
            return Err(format!(
                "callback_retire: edge({n},{delay}) wrong pre-cancel counts started={} finished={} returned={}",
                effects.started.load(Ordering::SeqCst),
                effects.finished.load(Ordering::SeqCst),
                rig.returned.load(Ordering::SeqCst)
            ));
        }
        rig.client
            .notify(RemoteOperation::CancelTurn {
                session_id: "edge".into(),
                turn_id: Some("named".into()),
            })
            .map_err(|issue| issue.to_string())?;
        clock.skip(Duration::from_millis(100));
        for _ in 0..5 {
            rig.pump();
        }
        if rig.returned.load(Ordering::SeqCst) != 1 + n as u64
            || rig.succeeded.load(Ordering::SeqCst) != 1
            || hand.callback_usage_for_sim() != (0, 0)
            || rig.counts.cancel_turns.load(Ordering::SeqCst) != 1
            || rig.counts.callback_retires.load(Ordering::SeqCst) != 0
            || rig.counts.hand_callback_cancels.load(Ordering::SeqCst) != 0
        {
            return Err(format!(
                "callback_retire: edge({n},{delay}) stranded waiter returned={} expected={} hand={:?}",
                rig.returned.load(Ordering::SeqCst),
                1 + n,
                hand.callback_usage_for_sim()
            ));
        }
        match poll(outer.as_mut()) {
            Poll::Ready(Ok(_)) => {}
            other => {
                return Err(format!(
                    "callback_retire: edge({n},{delay}) outer not ready: {other:?}"
                ));
            }
        }
        effects.release.fire();
        for _ in 0..5 {
            rig.pump();
        }
        if effects.started.load(Ordering::SeqCst) != 1 + n as u64
            || effects.finished.load(Ordering::SeqCst) != 1 + n as u64
            || rig.succeeded.load(Ordering::SeqCst) != 1
            || rig.client.callback_usage_for_sim() != (0, 0)
            || hand.callback_usage_for_sim() != (0, 0)
            || rig.client.failure().is_some()
        {
            return Err(format!(
                "callback_retire: edge({n},{delay}) post-drain wrong client={:?} hand={:?}",
                rig.client.callback_usage_for_sim(),
                hand.callback_usage_for_sim()
            ));
        }
        if verbose {
            let _ = writeln!(
                std::io::stdout(),
                "callback_retire retire-limit n={n} delay={delay} verified returned={} succeeded=1 ct=1 client=(0, 0) hand=(0, 0)",
                rig.returned.load(Ordering::SeqCst),
            );
        }
    }
    Ok(())
}

fn check_answer_races(verbose: bool) -> Result<(), String> {
    let mut rig = Rig::open(None, None, 0, Some(2));
    let remote_host = rig.client.clone().into_host(Vec::new());
    let mut ctx = cell_context("answer-races", "cell");
    ctx.turn_id = Some("race-turn".into());
    let effects = Arc::new(HeldEffects::default());
    let tool: Arc<dyn Tool> = Arc::new(HeldProbe {
        effects: Arc::clone(&effects),
        client: rig.client.clone(),
        hold: hold_never,
    });
    let mut outer =
        remote_host.execute_with_local_tools("answer-races", ctx.as_context(), vec![tool], None);
    if poll(outer.as_mut()).is_ready() {
        return Err("callback_retire: answer-races finished early".into());
    }
    rig.pump();
    let hand = rig
        .brain
        .take()
        .ok_or("callback_retire: answer-races hand never opened")?;
    let late = rig
        .intercepted
        .take()
        .ok_or("callback_retire: answer-races did not intercept id 2")?;
    if rig.returned.load(Ordering::SeqCst) != 1
        || rig.succeeded.load(Ordering::SeqCst) != 1
        || hand.callback_usage_for_sim().0 == 0
        || hand.callback_usage_for_sim().1 == 0
    {
        return Err(format!(
            "callback_retire: answer-races missing taken/untaken/waiting setup returned={} hand={:?}",
            rig.returned.load(Ordering::SeqCst),
            hand.callback_usage_for_sim()
        ));
    }
    rig.client
        .notify(RemoteOperation::CancelCall {
            session_id: "answer-races".into(),
            call_id: "cell".into(),
        })
        .map_err(|issue| issue.to_string())?;
    rig.pump();
    if hand.callback_usage_for_sim() != (0, 0) {
        return Err(format!(
            "callback_retire: answer-races kept untaken or waiting charge {:?}",
            hand.callback_usage_for_sim()
        ));
    }
    rig.after_close.fire();
    rig.pump();
    match poll(outer.as_mut()) {
        Poll::Ready(Ok(_)) => {}
        other => {
            return Err(format!(
                "callback_retire: answer-races outer not ready: {other:?}"
            ));
        }
    }
    let ep = rig.endpoint.get();
    ep.executor.receive(ep.connection, late);
    rig.pump();
    if rig.returned.load(Ordering::SeqCst) != 3
        || rig.succeeded.load(Ordering::SeqCst) != 1
        || rig.client.callback_usage_for_sim() != (0, 0)
        || hand.callback_usage_for_sim() != (0, 0)
    {
        return Err(format!(
            "callback_retire: answer-races wrong outcome returned={} succeeded={} client={:?} hand={:?}",
            rig.returned.load(Ordering::SeqCst),
            rig.succeeded.load(Ordering::SeqCst),
            rig.client.callback_usage_for_sim(),
            hand.callback_usage_for_sim()
        ));
    }
    if verbose {
        let _ = writeln!(
            std::io::stdout(),
            "callback_retire answer-races verified taken=1 untaken-dropped=1 late-discarded=1 client=(0, 0) hand=(0, 0)"
        );
    }
    Ok(())
}

fn check_reconnects_and_standalone(verbose: bool) -> Result<(), String> {
    for lost in [false, true] {
        let label = if lost {
            "reconnect-lost"
        } else {
            "reconnect-delivered"
        };
        let mut rig = Rig::open(None, Some(ORIGINAL.into()), 0, None);
        let remote_host = rig.client.clone().into_host(Vec::new());
        let mut ctx = cell_context(label, "cell");
        ctx.turn_id = Some("turn-id".into());
        let effects = Arc::new(HeldEffects::default());
        let tool: Arc<dyn Tool> = Arc::new(HeldProbe {
            effects: Arc::clone(&effects),
            client: rig.client.clone(),
            hold: hold_code9,
        });
        let mut outer =
            remote_host.execute_with_local_tools("held-mcp", ctx.as_context(), vec![tool], None);
        if poll(outer.as_mut()).is_ready() {
            return Err(format!("callback_retire: {label} finished early"));
        }
        rig.pump();
        let hand = rig
            .brain
            .take()
            .ok_or_else(|| format!("callback_retire: {label} hand never opened"))?;
        if effects.started.load(Ordering::SeqCst) != 1 || hand.callback_usage_for_sim().0 == 0 {
            return Err(format!("callback_retire: {label} did not hold callback"));
        }
        let callbacks_before = rig.counts.hand_callbacks_seen.load(Ordering::SeqCst);
        if lost {
            rig.blackhole.store(true, Ordering::SeqCst);
        }
        rig.client
            .notify(RemoteOperation::CancelCall {
                session_id: label.into(),
                call_id: "cell".into(),
            })
            .map_err(|issue| issue.to_string())?;
        rig.pump();
        if lost && rig.returned.load(Ordering::SeqCst) != 0 {
            return Err("callback_retire: reconnect-lost closed despite blackhole".into());
        }
        if !lost
            && (rig.returned.load(Ordering::SeqCst) != 1 || hand.callback_usage_for_sim() != (0, 0))
        {
            return Err("callback_retire: reconnect-delivered did not retire on Hand".into());
        }
        rig.blackhole.store(false, Ordering::SeqCst);
        let (tx2, rx2) = mpsc::unbounded_channel();
        let conn2 = rig.executor.connect(tx2, 1_048_576);
        rig.endpoint.set(Endpoint {
            executor: rig.executor.clone(),
            connection: conn2.id,
        });
        rig.spawned.push(forward_hand(rx2, rig.to_client.clone()));
        catalog(&rig.to_client, ORIGINAL)?;
        rig.pump();
        let resends = rig.counts.hand_callbacks_seen.load(Ordering::SeqCst) - callbacks_before;
        if lost {
            if resends != 1
                || rig.counts.callback_retires.load(Ordering::SeqCst) != 1
                || effects.started.load(Ordering::SeqCst) != 1
                || rig.returned.load(Ordering::SeqCst) != 1
                || rig.succeeded.load(Ordering::SeqCst) != 0
                || hand.callback_usage_for_sim() != (0, 0)
            {
                return Err(format!(
                    "callback_retire: reconnect-lost failed resends={resends} retires={} started={} returned={} hand={:?}",
                    rig.counts.callback_retires.load(Ordering::SeqCst),
                    effects.started.load(Ordering::SeqCst),
                    rig.returned.load(Ordering::SeqCst),
                    hand.callback_usage_for_sim()
                ));
            }
        } else if resends != 0 || rig.counts.callback_retires.load(Ordering::SeqCst) != 0 {
            return Err(format!(
                "callback_retire: reconnect-delivered resent retired callback resends={resends}"
            ));
        }
        effects.release.fire();
        rig.pump();
        if effects.started.load(Ordering::SeqCst) != 1
            || effects.finished.load(Ordering::SeqCst) != 1
            || rig.client.callback_usage_for_sim() != (0, 0)
            || hand.callback_usage_for_sim() != (0, 0)
        {
            return Err(format!(
                "callback_retire: {label} post-drain wrong client={:?} hand={:?}",
                rig.client.callback_usage_for_sim(),
                hand.callback_usage_for_sim()
            ));
        }
        drop(conn2);
        if verbose {
            let _ = writeln!(
                std::io::stdout(),
                "callback_retire {label} verified resends={resends} retires={} client=(0, 0) hand=(0, 0)",
                rig.counts.callback_retires.load(Ordering::SeqCst),
            );
        }
    }

    let mut rig = Rig::open(None, Some(ORIGINAL.into()), 0, None);
    let remote_host = rig.client.clone().into_host(Vec::new());
    let mut ctx1 = cell_context("same-key", "cell");
    ctx1.turn_id = Some("turn-id".into());
    let effects1 = Arc::new(HeldEffects::default());
    let tool1: Arc<dyn Tool> = Arc::new(HeldProbe {
        effects: Arc::clone(&effects1),
        client: rig.client.clone(),
        hold: hold_code9,
    });
    let mut outer1 =
        remote_host.execute_with_local_tools("held-mcp", ctx1.as_context(), vec![tool1], None);
    let _ = poll(outer1.as_mut());
    rig.pump();
    let _hand1 = rig
        .brain
        .take()
        .ok_or("callback_retire: runtime-changed hand1 never opened")?;
    let gate = Arc::new(Signal::new());
    rig.send_gate.set(Some(Arc::clone(&gate)));
    rig.client
        .notify(RemoteOperation::CancelCall {
            session_id: "same-key".into(),
            call_id: "cell".into(),
        })
        .map_err(|issue| issue.to_string())?;
    rig.client
        .notify(RemoteOperation::CancelTurn {
            session_id: "same-key".into(),
            turn_id: Some("turn-id".into()),
        })
        .map_err(|issue| issue.to_string())?;
    rig.pump();

    let brain2 = Arc::new(Slot::default());
    let returned2 = Arc::new(AtomicU64::new(0));
    let succeeded2 = Arc::new(AtomicU64::new(0));
    let host2 = Arc::new(WaiterHost {
        brain: Arc::clone(&brain2),
        returned: Arc::clone(&returned2),
        succeeded: Arc::clone(&succeeded2),
        after_close: Arc::new(Signal::new()),
    });
    let (executor2, hand_driver2) = HandCore::new(
        host2,
        ExecutorOptions::default(),
        HandActivity::new(Vec::new()),
    );
    let (tx2, rx2) = mpsc::unbounded_channel();
    let conn2 = executor2.connect(tx2, 1_048_576);
    rig.endpoint.set(Endpoint {
        executor: executor2,
        connection: conn2.id,
    });
    rig.spawned.push(hand_driver2);
    rig.spawned.push(forward_hand(rx2, rig.to_client.clone()));
    catalog(&rig.to_client, REPLACEMENT)?;
    rig.pump();
    rig.send_gate.set(None);
    gate.fire();
    rig.pump();
    drop(outer1);
    effects1.release.fire();
    rig.pump();
    if rig.counts.cancel_calls.load(Ordering::SeqCst) != 0
        || rig.counts.cancel_turns.load(Ordering::SeqCst) != 0
    {
        return Err(
            "callback_retire: stale old-epoch control escaped to replacement runtime".into(),
        );
    }
    let mut ctx2 = cell_context("same-key", "cell");
    ctx2.turn_id = Some("turn-id".into());
    let effects2 = Arc::new(HeldEffects::default());
    let tool2: Arc<dyn Tool> = Arc::new(HeldProbe {
        effects: Arc::clone(&effects2),
        client: rig.client.clone(),
        hold: hold_code9,
    });
    let mut outer2 =
        remote_host.execute_with_local_tools("held-mcp", ctx2.as_context(), vec![tool2], None);
    if poll(outer2.as_mut()).is_ready() {
        return Err("callback_retire: replacement same-key finished early".into());
    }
    rig.pump();
    let hand2 = brain2
        .take()
        .ok_or("callback_retire: replacement hand2 never opened")?;
    if effects2.started.load(Ordering::SeqCst) != 1
        || returned2.load(Ordering::SeqCst) != 0
        || hand2.callback_usage_for_sim().0 == 0
    {
        return Err(
            "callback_retire: held old control cancelled replacement same-key origin".into(),
        );
    }
    effects2.release.fire();
    rig.pump();
    match poll(outer2.as_mut()) {
        Poll::Ready(Ok(exec)) if exec.success => {}
        other => {
            return Err(format!(
                "callback_retire: replacement same-key failed: {other:?}"
            ));
        }
    }
    if returned2.load(Ordering::SeqCst) != 1
        || succeeded2.load(Ordering::SeqCst) != 1
        || rig.client.callback_usage_for_sim() != (0, 0)
        || hand2.callback_usage_for_sim() != (0, 0)
    {
        return Err("callback_retire: replacement same-key wrong post-settle state".into());
    }
    drop(conn2);
    if verbose {
        let _ = writeln!(
            std::io::stdout(),
            "callback_retire runtime-changed verified held-old-controls-discarded=true replacement-succeeded=1 client=(0, 0) hand=(0, 0)"
        );
    }

    Ok(())
}

fn check_standalone_cancel(verbose: bool) -> Result<(), String> {
    let mut rig = Rig::open(None, None, 0, None);
    let client = rig.client.clone();
    let mut solo1 = client.call_output(
        RemoteOperation::Call {
            name: "solo".into(),
            input: json!({}),
            context: RemoteContext::new("standalone".into(), "solo-1".into(), None),
            selected_tools: None,
            run_time_ms: None,
        },
        None,
    );
    let mut solo2 = client.call_output(
        RemoteOperation::Call {
            name: "solo".into(),
            input: json!({}),
            context: RemoteContext::new(
                "standalone".into(),
                "solo-2".into(),
                Some("solo-turn".into()),
            ),
            selected_tools: None,
            run_time_ms: None,
        },
        None,
    );
    if poll(solo1.as_mut()).is_ready() || poll(solo2.as_mut()).is_ready() {
        return Err("callback_retire: standalone call finished early".into());
    }
    rig.pump();
    rig.client
        .notify(RemoteOperation::CancelCall {
            session_id: "standalone".into(),
            call_id: "solo-1".into(),
        })
        .map_err(|issue| issue.to_string())?;
    rig.client
        .notify(RemoteOperation::CancelTurn {
            session_id: "standalone".into(),
            turn_id: Some("solo-turn".into()),
        })
        .map_err(|issue| issue.to_string())?;
    rig.pump();
    if !poll(solo1.as_mut()).is_ready() || !poll(solo2.as_mut()).is_ready() {
        return Err("callback_retire: standalone cancellation broken".into());
    }
    if verbose {
        let _ = writeln!(
            std::io::stdout(),
            "callback_retire standalone-cancel verified solo-call=cancelled solo-turn=cancelled"
        );
    }
    Ok(())
}

pub(in crate::cellcalls) fn run(clock: &Clock, verbose: bool) -> Result<(), String> {
    check_standalone_cancel(verbose)?;
    check_core_modes(clock, verbose)?;
    check_resumed_drop(verbose)?;
    check_retire_limit(clock, verbose)?;
    check_answer_races(verbose)?;
    check_reconnects_and_standalone(verbose)?;
    Ok(())
}
