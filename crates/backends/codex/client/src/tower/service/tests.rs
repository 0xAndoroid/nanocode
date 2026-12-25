use std::{
    future::Future,
    net::SocketAddr,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime},
};

use nanocode_executor::{Builder, JoinHandle, TcpListener, TcpStream};
use nanocode_hedge::{HedgePolicy, Hedging};
use nanocode_io::{AsyncReadExt as _, AsyncWriteExt as _};
use nanocode_platform::HostFuture;
use nanocode_sync::{SinkExt as _, StreamExt as _, mpsc, oneshot, watch};
use nanocode_types::events::{AgentEvent, AgentEvents};
use nanocode_websocket::{Message, accept_hdr_async};

use crate::{
    __private::ManagedSessionState,
    AgentEventKind, EventSink, Model, ModelConfig, OpenAiAuth, ResponsesAttemptFactory,
    ResponsesClient, ResponsesTransport,
    responses::RequestProfile,
    tower::{ResponsesOutput, ResponsesRetryPolicy, stream::MODEL_PROGRESS_DEADLINE},
};

use super::ResponsesService;

const KEEPALIVE_STEP: Duration = Duration::from_secs(60);
const CREATED: &str = r#"{"type":"response.created"}"#;
const REASONING_ADDED: &str = r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[]}}"#;

struct PausedClock {
    base: Instant,
    now_ns: AtomicU64,
    ticks: watch::Sender<u64>,
    _keep_alive: watch::Receiver<u64>,
}

impl nanocode_platform::Host for PausedClock {
    fn now(&self) -> Instant {
        self.base + Duration::from_nanos(self.now_ns.load(Ordering::Acquire))
    }

    fn system_time(&self) -> SystemTime {
        SystemTime::now()
    }

    fn sleep(&self, duration: Duration) -> HostFuture {
        let delta = u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        let target = self.now_ns.load(Ordering::Acquire).saturating_add(delta);
        let mut rx = self.ticks.subscribe();
        Box::pin(async move {
            while *rx.borrow_and_update() < target {
                if rx.changed().await.is_err() {
                    return;
                }
            }
        })
    }

    fn fill_random(&self, bytes: &mut [u8]) -> std::io::Result<()> {
        nanocode_sys::fill_random(bytes)
    }

    fn spawn(&self, future: HostFuture) {
        drop(nanocode_executor::spawn(future));
    }
}

static CLOCK: OnceLock<PausedClock> = OnceLock::new();
static CLOCK_BUSY: AtomicBool = AtomicBool::new(false);

struct ClockGuard(&'static PausedClock);

#[derive(Clone, Copy)]
struct ClockHandle(&'static PausedClock);

impl ClockGuard {
    fn acquire() -> Self {
        while CLOCK_BUSY
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::thread::yield_now();
        }
        let clock = CLOCK.get_or_init(|| {
            let (ticks, keep_alive) = watch::channel(0u64);
            PausedClock {
                base: Instant::now(),
                now_ns: AtomicU64::new(0),
                ticks,
                _keep_alive: keep_alive,
            }
        });
        let _ = nanocode_platform::install(clock);
        Self(clock)
    }
}

impl ClockHandle {
    fn now_secs(self) -> u64 {
        self.0.now_ns.load(Ordering::Acquire) / 1_000_000_000
    }

    fn advance(self, duration: Duration) {
        let delta = u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        let next = self
            .0
            .now_ns
            .fetch_add(delta, Ordering::AcqRel)
            .saturating_add(delta);
        let _ = self.0.ticks.send(next);
    }
}

impl Drop for ClockGuard {
    fn drop(&mut self) {
        CLOCK_BUSY.store(false, Ordering::Release);
    }
}

struct IoFence {
    tx: TcpStream,
    rx: TcpStream,
}

impl IoFence {
    async fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback fence");
        let addr = listener.local_addr().expect("fence addr");
        let (tx, accepted) = nanocode_sync::join!(TcpStream::connect(addr), listener.accept());
        let tx = tx.expect("connect fence");
        let (rx, _) = accepted.expect("accept fence");
        Self { tx, rx }
    }

    async fn settle(&mut self) {
        for _ in 0..3 {
            self.tx.write_all(&[1]).await.expect("write fence byte");
            let mut byte = [0u8; 1];
            self.rx
                .read_exact(&mut byte)
                .await
                .expect("read fence byte");
            nanocode_executor::yield_now().await;
        }
    }
}

fn run_paused<F, Fut>(test: F)
where
    F: FnOnce(ClockHandle) -> Fut,
    Fut: Future<Output = ()>,
{
    let guard = ClockGuard::acquire();
    let runtime = Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current_thread runtime");
    runtime.block_on(test(ClockHandle(guard.0)));
    drop(runtime);
    drop(guard);
}

fn ws_client_and_attempt(
    addr: SocketAddr,
) -> (
    ResponsesClient<crate::DefaultResponsesService>,
    crate::ResponsesAttempt,
    AgentEvents,
) {
    let mut config = ModelConfig::for_sim(Model::Astra63);
    config.auth = OpenAiAuth::api_key("test-key".to_owned());
    config.responses_transport = ResponsesTransport::WebSocket;
    config.raw_api_events = false;
    config.hedging = Some(Arc::new(Hedging::new(HedgePolicy::DEFAULT)));
    config.websocket_url = format!("ws://{addr}/v1/responses");
    assert!(!config.tool_input_deltas);
    let config = Arc::new(config);
    let (sink, events) = EventSink::channel("session".to_owned());
    let profile = RequestProfile::new("session", "thread", Arc::default());
    let attempt = ResponsesAttemptFactory::new(profile, sink, Arc::default()).generation(
        1,
        &ManagedSessionState::new(Vec::new()).generation_request(),
        config.model,
        config.thinking,
        config.service_tier,
    );
    let service = ResponsesService::standard_with_http_client_and_max_attempts(
        config,
        nanocode_http::client(),
        ResponsesRetryPolicy::DEFAULT_MAX_ATTEMPTS,
    );
    (ResponsesClient::new(service), attempt, events)
}

fn payload_json(event: &AgentEvent) -> serde_json::Value {
    serde_json::to_value(&event.payload).expect("serialize event payload")
}

async fn wait_for_kind(
    events: &mut AgentEvents,
    collected: &mut Vec<AgentEvent>,
    target: AgentEventKind,
) -> AgentEvent {
    loop {
        let event = events
            .recv()
            .await
            .expect("event stream stayed open until expected event");
        let matched = event.kind == target;
        if matched {
            let found = event.clone();
            collected.push(event);
            return found;
        }
        collected.push(event);
    }
}

fn drain_events(events: &mut AgentEvents, collected: &mut Vec<AgentEvent>) {
    while let Some(event) = events.try_recv() {
        collected.push(event);
    }
}

enum WsPlan {
    KeepalivePings {
        initial: &'static [&'static str],
        keepalive: &'static str,
        ticks: mpsc::UnboundedReceiver<()>,
        acks: mpsc::UnboundedSender<bool>,
    },
    Stepped {
        initial: &'static [&'static str],
        ready: Option<oneshot::Sender<()>>,
        cmds: mpsc::UnboundedReceiver<&'static str>,
        acks: mpsc::UnboundedSender<()>,
        tail: &'static [&'static str],
    },
    Immediate {
        frames: Vec<String>,
        done: Option<oneshot::Sender<()>>,
    },
}

async fn spawn_ws_server(plans: Vec<WsPlan>) -> (SocketAddr, Arc<AtomicU32>, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind WS loopback");
    let addr = listener.local_addr().expect("WS loopback addr");
    let connections = Arc::new(AtomicU32::new(0));
    let server_connections = Arc::clone(&connections);
    let (plan_tx, plan_rx) = mpsc::unbounded_channel::<WsPlan>();
    for plan in plans {
        let _ = plan_tx.send(plan);
    }
    drop(plan_tx);
    let plan_rx = Arc::new(nanocode_sync::Actor::spawn(plan_rx).expect("ws plan actor"));
    let handle = nanocode_executor::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let server_connections = Arc::clone(&server_connections);
            let plan_rx = Arc::clone(&plan_rx);
            drop(nanocode_executor::spawn(async move {
                let Ok(mut ws) = accept_hdr_async(
                    stream,
                    |_: &nanocode_http::types::Request<()>,
                     response: nanocode_http::types::Response<()>| Ok(response),
                )
                .await
                else {
                    return;
                };
                let Some(Ok(Message::Text(_))) = ws.next().await else {
                    return;
                };
                server_connections.fetch_add(1, Ordering::AcqRel);
                let Ok(Some(plan)) = plan_rx
                    .run(|rx| Box::pin(async move { rx.recv().await }))
                    .await
                else {
                    return;
                };
                match plan {
                    WsPlan::KeepalivePings {
                        initial,
                        keepalive,
                        mut ticks,
                        acks,
                    } => {
                        for frame in initial {
                            ws.send(Message::text(*frame)).await.expect("send initial");
                        }
                        while ticks.recv().await.is_some() {
                            if ws.send(Message::text(keepalive)).await.is_err()
                                || ws.send(Message::Ping(b"hb".to_vec())).await.is_err()
                            {
                                let _ = acks.send(false);
                                break;
                            }
                            let alive = matches!(ws.next().await, Some(Ok(Message::Pong(_))));
                            let _ = acks.send(alive);
                            if !alive {
                                break;
                            }
                        }
                    }
                    WsPlan::Stepped {
                        initial,
                        ready,
                        mut cmds,
                        acks,
                        tail,
                    } => {
                        for frame in initial {
                            ws.send(Message::text(*frame)).await.expect("send initial");
                        }
                        if let Some(ready) = ready {
                            ws.send(Message::Ping(b"init".to_vec()))
                                .await
                                .expect("send init ping");
                            let pong = ws.next().await.expect("init pong").expect("ws pong");
                            assert!(matches!(pong, Message::Pong(_)));
                            let _ = ready.send(());
                        }
                        while let Some(frame) = cmds.recv().await {
                            ws.send(Message::text(frame)).await.expect("send frame");
                            ws.send(Message::Ping(b"sync".to_vec()))
                                .await
                                .expect("send sync ping");
                            let pong = ws.next().await.expect("pong").expect("ws pong");
                            assert!(matches!(pong, Message::Pong(_)));
                            let _ = acks.send(());
                        }
                        for frame in tail {
                            ws.send(Message::text(*frame)).await.expect("send tail");
                        }
                    }
                    WsPlan::Immediate { frames, done } => {
                        for frame in frames {
                            ws.send(Message::text(frame)).await.expect("send frame");
                        }
                        if let Some(done) = done {
                            let _ = done.send(());
                        }
                    }
                }
            }));
        }
    });
    (addr, connections, handle)
}

fn completed_message_events(text: &str) -> Vec<String> {
    vec![
        r#"{"type":"response.created","response":{"id":"resp_ok"}}"#.to_owned(),
        format!(r#"{{"type":"response.output_text.delta","output_index":0,"delta":"{text}"}}"#),
        format!(
            r#"{{"type":"response.output_item.done","output_index":0,"item":{{"type":"message","id":"msg_ok","role":"assistant","content":[{{"type":"output_text","text":"{text}"}}]}}}}"#
        ),
        format!(
            r#"{{"type":"response.completed","response":{{"id":"resp_ok","status":"completed","output":[{{"type":"message","id":"msg_ok","role":"assistant","content":[{{"type":"output_text","text":"{text}"}}]}}]}}}}"#
        ),
    ]
}

async fn run_ws_slow_deltas(
    clock: ClockHandle,
    initial: &'static [&'static str],
    wait_event: Option<AgentEventKind>,
    deltas: &'static [&'static str],
    tail: &'static [&'static str],
) -> (ResponsesOutput, Vec<AgentEvent>) {
    let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<&'static str>();
    let (ack_tx, mut ack_rx) = mpsc::unbounded_channel::<()>();
    let (ready_tx, ready_rx) = if wait_event.is_none() {
        let (tx, rx) = oneshot::channel::<()>();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };
    let (addr, connections, server) = spawn_ws_server(vec![WsPlan::Stepped {
        initial,
        ready: ready_tx,
        cmds: cmd_rx,
        acks: ack_tx,
        tail,
    }])
    .await;
    let (mut client, attempt, mut events) = ws_client_and_attempt(addr);
    let mut fence = IoFence::new().await;
    let client_task = nanocode_executor::spawn(async move { client.execute(attempt).await });
    let mut collected = Vec::new();
    if let Some(kind) = wait_event {
        wait_for_kind(&mut events, &mut collected, kind).await;
    } else if let Some(rx) = ready_rx {
        rx.await.expect("initial WS item synced");
        fence.settle().await;
    }
    let interval_secs = MODEL_PROGRESS_DEADLINE.as_secs() - 1;
    let started_secs = clock.now_secs();
    for delta in deltas {
        clock.advance(Duration::from_secs(interval_secs));
        fence.settle().await;
        cmd_tx.send(delta).expect("send WS delta");
        ack_rx.recv().await.expect("ack WS delta");
        fence.settle().await;
    }
    drop(cmd_tx);
    let response = client_task
        .await
        .expect("client task joined")
        .expect("slow progressing WS stream must complete without retry");
    server.abort();
    drain_events(&mut events, &mut collected);
    assert!(
        clock.now_secs() - started_secs >= (deltas.len() as u64) * interval_secs,
        "stream ran past multiple deadline intervals"
    );
    assert_eq!(response.attempt(), 1);
    assert_eq!(connections.load(Ordering::Acquire), 1);
    assert!(
        !collected.iter().any(|event| matches!(
            event.kind,
            AgentEventKind::ModelAttemptFailed | AgentEventKind::ModelAttemptRetrying
        )),
        "no retry or attempt failure expected"
    );
    (response.into_output(), collected)
}

#[test]
fn websocket_keepalive_and_pings_stall_at_deadline_and_retry_completes() {
    run_paused(|clock| async move {
        let (tick_tx, tick_rx) = mpsc::unbounded_channel::<()>();
        let (ack_tx, mut ack_rx) = mpsc::unbounded_channel::<bool>();
        let (done_tx, done_rx) = oneshot::channel::<()>();
        let (addr, connections, server) = spawn_ws_server(vec![
            WsPlan::KeepalivePings {
                initial: &[CREATED, REASONING_ADDED],
                keepalive: r#"{"type":"keepalive"}"#,
                ticks: tick_rx,
                acks: ack_tx,
            },
            WsPlan::Immediate {
                frames: completed_message_events("ws-recovered"),
                done: Some(done_tx),
            },
        ])
        .await;

        let (mut client, attempt, mut events) = ws_client_and_attempt(addr);
        let mut fence = IoFence::new().await;
        let client_task = nanocode_executor::spawn(async move { client.execute(attempt).await });

        let mut collected = Vec::new();
        wait_for_kind(
            &mut events,
            &mut collected,
            AgentEventKind::ReasoningStarted,
        )
        .await;
        let started_secs = clock.now_secs();
        let deadline_secs = MODEL_PROGRESS_DEADLINE.as_secs();
        let cap_secs = deadline_secs + 120;

        let mut failed_at = None;
        while clock.now_secs() - started_secs < cap_secs {
            let elapsed = clock.now_secs() - started_secs;
            if elapsed > 0 && elapsed < deadline_secs {
                let _ = tick_tx.send(());
                let _ = ack_rx.recv().await;
                fence.settle().await;
            }
            drain_events(&mut events, &mut collected);
            if collected
                .iter()
                .any(|event| event.kind == AgentEventKind::ModelAttemptFailed)
            {
                failed_at = Some(elapsed);
                break;
            }
            clock.advance(KEEPALIVE_STEP);
            fence.settle().await;
            drain_events(&mut events, &mut collected);
            if collected
                .iter()
                .any(|event| event.kind == AgentEventKind::ModelAttemptFailed)
            {
                failed_at = Some(clock.now_secs() - started_secs);
                break;
            }
        }
        drop(tick_tx);

        assert_eq!(failed_at, Some(deadline_secs));
        clock.advance(Duration::from_secs(5));
        fence.settle().await;

        let response = client_task
            .await
            .expect("client task joined")
            .expect("attempt 2 must succeed");
        let _ = done_rx.await;
        server.abort();
        drain_events(&mut events, &mut collected);

        assert_eq!(response.attempt(), 2);
        assert_eq!(response.connection_generation(), 2);
        assert_eq!(connections.load(Ordering::Acquire), 2);
        match response.into_output() {
            ResponsesOutput::Generation(output) => {
                assert_eq!(output.final_message.as_deref(), Some("ws-recovered"));
            }
            _ => panic!("expected generation output"),
        }

        let failed = collected
            .iter()
            .find(|event| event.kind == AgentEventKind::ModelAttemptFailed)
            .expect("ModelAttemptFailed event emitted");
        let failed_payload = payload_json(failed);
        assert_eq!(failed_payload["attempt"], 1);
        assert_eq!(failed_payload["error_class"], "stream_timeout");
        assert_eq!(failed_payload["retryable"], true);
        let detail = failed_payload["error"].as_str().expect("error detail");
        assert!(
            detail.contains(&format!("{deadline_secs} seconds")),
            "{detail}"
        );
        assert!(detail.contains("ignored frames"), "{detail}");
        assert!(detail.contains("last: keepalive"), "{detail}");

        let retrying = collected
            .iter()
            .find(|event| event.kind == AgentEventKind::ModelAttemptRetrying)
            .expect("ModelAttemptRetrying event emitted");
        let retrying_payload = payload_json(retrying);
        assert_eq!(retrying_payload["attempt"], 1);
        assert_eq!(retrying_payload["next_attempt"], 2);
        assert_eq!(retrying_payload["error_class"], "stream_timeout");
        assert_eq!(retrying_payload["opens_new_socket"], true);
    });
}

#[test]
fn websocket_text_deltas_every_deadline_minus_one_complete_without_retry() {
    run_paused(|clock| async move {
        let (output, _) = run_ws_slow_deltas(
            clock,
            &[CREATED, REASONING_ADDED],
            Some(AgentEventKind::ReasoningStarted),
            &[
                r#"{"type":"response.output_text.delta","output_index":1,"delta":"part1-"}"#,
                r#"{"type":"response.output_text.delta","output_index":1,"delta":"part2"}"#,
            ],
            &[
                r#"{"type":"response.output_item.done","output_index":1,"item":{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"part1-part2"}]}}"#,
                r#"{"type":"response.completed","response":{"id":"resp_long","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"part1-part2"}]}]}}"#,
            ],
        )
        .await;
        match output {
            ResponsesOutput::Generation(output) => {
                assert_eq!(output.final_message.as_deref(), Some("part1-part2"));
            }
            _ => panic!("expected generation output"),
        }
    });
}

#[test]
fn websocket_tool_argument_deltas_every_deadline_minus_one_complete_without_retry() {
    run_paused(|clock| async move {
        let (output, events) = run_ws_slow_deltas(
            clock,
            &[
                CREATED,
                r#"{"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"exec","arguments":""}}"#,
            ],
            None,
            &[
                r#"{"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_1","delta":"{\"cmd\":"}"#,
                r#"{"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_1","delta":"\"echo "}"#,
                r#"{"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_1","delta":"hi\"}"}"#,
            ],
            &[
                r#"{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"exec","arguments":"{\"cmd\":\"echo hi\"}"}}"#,
                r#"{"type":"response.completed","response":{"id":"resp_tool","status":"completed","output":[{"type":"function_call","id":"fc_1","call_id":"call_1","name":"exec","arguments":"{\"cmd\":\"echo hi\"}"}]}}"#,
            ],
        )
        .await;
        match output {
            ResponsesOutput::Generation(output) => {
                assert_eq!(output.code_calls.len(), 1);
                assert_eq!(output.code_calls[0].name, "exec");
                assert_eq!(output.code_calls[0].input, r#"{"cmd":"echo hi"}"#);
            }
            _ => panic!("expected generation output"),
        }
        let started = events
            .iter()
            .position(|event| event.kind == AgentEventKind::ModelResponseStarted)
            .expect("ModelResponseStarted event emitted");
        let streaming: Vec<_> = events[started + 1..]
            .iter()
            .map(|event| (event.kind, payload_json(event)["text"].clone()))
            .collect();
        assert_eq!(
            streaming,
            [(AgentEventKind::ToolInputDelta, serde_json::json!(""))],
            "a host hears that the model is still writing, not what it writes"
        );
    });
}

#[test]
fn a_cancelled_attempt_says_how_many_frames_came_and_the_last_ones_type() {
    run_paused(|_clock| async move {
        let (_cmd_tx, cmd_rx) = mpsc::unbounded_channel::<&'static str>();
        let (ack_tx, _ack_rx) = mpsc::unbounded_channel::<()>();
        let (ready_tx, ready_rx) = oneshot::channel::<()>();
        let (addr, _, server) = spawn_ws_server(vec![WsPlan::Stepped {
            initial: &[
                CREATED,
                REASONING_ADDED,
                r#"{"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"exec","arguments":""}}"#,
                r#"{"type":"response.function_call_arguments.delta","output_index":1,"item_id":"fc_1","delta":"{"}"#,
            ],
            ready: Some(ready_tx),
            cmds: cmd_rx,
            acks: ack_tx,
            tail: &[],
        }])
        .await;
        let (mut client, attempt, mut events) = ws_client_and_attempt(addr);
        let mut fence = IoFence::new().await;
        let client_task = nanocode_executor::spawn(async move { client.execute(attempt).await });
        ready_rx.await.expect("initial WS items synced");
        fence.settle().await;
        client_task.abort();
        let failed = wait_for_kind(
            &mut events,
            &mut Vec::new(),
            AgentEventKind::ModelAttemptFailed,
        )
        .await;
        server.abort();
        let payload = payload_json(&failed);
        assert_eq!(payload["error_class"], "cancelled");
        let error = payload["error"].as_str().expect("error detail");
        assert!(
            error.ends_with("after 4 frames (last: response.function_call_arguments.delta)"),
            "{error}"
        );
    });
}
