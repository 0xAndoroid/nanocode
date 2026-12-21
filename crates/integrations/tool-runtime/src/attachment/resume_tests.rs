use std::{
    net::SocketAddr,
    path::PathBuf,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use nanocode_code_mode::embedded::OwnedToolContext;
use nanocode_executor::{JoinHandle, TcpListener, TcpStream};
use nanocode_sync::{Signal, mpsc, watch};
use serde_json::json;

use super::{Runner, RunnerPool};
use crate::{
    Tool, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolResult, Tools,
    embedded::CodeModeHostError,
    remote::{Hand, HandEvent, IDENTITY_CHANGED, RUNTIME_NOT_KEPT},
};

const TOKEN: &str = "resume-test-token";
const NAME: &str = "resume";
const CALL_TIMEOUT: Duration = Duration::from_secs(120);
const RECONNECT_WITHIN: Duration = Duration::from_secs(120);
const BOUND: Duration = Duration::from_secs(60);
const OPENED: &str = "gate-open";

#[derive(Clone, Default)]
struct Gate {
    runs: Arc<AtomicUsize>,
    entered: Arc<Signal>,
    release: Arc<Signal>,
    finished: Arc<Signal>,
}

impl Tool for Gate {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::function(
            "Gate",
            "Waits until the test opens the gate",
            json!({ "type": "object", "properties": {} }),
        )
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        _input: ToolInput,
        _context: ToolContext<'life1>,
    ) -> Pin<Box<dyn Future<Output = ToolResult> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            self.runs.fetch_add(1, Ordering::SeqCst);
            self.entered.fire();
            self.release.wait().await;
            self.finished.fire();
            Ok(ToolOutput::text(OPENED))
        })
    }
}

struct Proxy {
    address: SocketAddr,
    open: watch::Sender<bool>,
    cuts: watch::Sender<u64>,
    upstream: watch::Sender<SocketAddr>,
    accepting: JoinHandle<()>,
}

impl Proxy {
    async fn start(upstream: SocketAddr) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let open = watch::Sender::new(true);
        let cuts = watch::Sender::new(0_u64);
        let upstream = watch::Sender::new(upstream);
        let gate = open.subscribe();
        let severs = cuts.clone();
        let target = upstream.subscribe();
        let accepting = nanocode_executor::spawn(async move {
            while let Ok((mut client, _)) = listener.accept().await {
                if !*gate.borrow() {
                    continue;
                }
                let mut severed = severs.subscribe();
                let upstream = *target.borrow();
                nanocode_executor::spawn(async move {
                    let Ok(mut server) = TcpStream::connect(upstream).await else {
                        return;
                    };
                    nanocode_sync::select! {
                        _ = nanocode_io::copy_bidirectional(&mut client, &mut server) => {},
                        _ = severed.changed() => {},
                    }
                });
            }
        });
        Self {
            address,
            open,
            cuts,
            upstream,
            accepting,
        }
    }

    fn redirect(&self, upstream: SocketAddr) {
        self.upstream.send_replace(upstream);
    }

    fn cut(&self) {
        self.open.send_replace(false);
        self.cuts.send_modify(|cuts| *cuts += 1);
    }

    fn reopen(&self) {
        self.open.send_replace(true);
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        self.accepting.abort();
    }
}

struct Listening {
    address: SocketAddr,
    events: mpsc::UnboundedReceiver<HandEvent>,
    serving: JoinHandle<Result<(), CodeModeHostError>>,
    directory: PathBuf,
}

impl Listening {
    async fn start(
        directory: Option<PathBuf>,
        token: &str,
        gate: &Gate,
        hand: impl FnOnce(Hand) -> Hand,
    ) -> Self {
        let directory = directory.unwrap_or_else(|| {
            std::env::temp_dir().join(format!("nanocode-resume-{}", nanocode_platform::uuid_v4()))
        });
        std::fs::create_dir_all(&directory).unwrap();
        let tools = Tools::builder()
            .workspace(false)
            .tool(gate.clone())
            .build()
            .unwrap();
        let context = std::sync::Arc::new(nanocode_home::SessionContext::new(
            directory.clone(),
            nanocode_home::SessionSettings::default(),
            Vec::new(),
            nanocode_home::SessionShell::Disabled,
            None,
        ));
        let listening = Hand::listen("127.0.0.1:0".parse().unwrap(), token, tools, context)
            .name(NAME)
            .directory(&directory);
        let (report, mut events) = mpsc::unbounded_channel();
        let serving = nanocode_executor::spawn(hand(listening).run(move |event| {
            let _ = report.send(event);
        }));
        let endpoint = loop {
            match events.recv().await {
                Some(HandEvent::Listening { endpoint }) => break endpoint,
                Some(_) => {}
                None => panic!("the hand stopped before it listened"),
            }
        };
        let address = endpoint
            .trim_start_matches("ws://")
            .trim_end_matches('/')
            .parse()
            .unwrap();
        Self {
            address,
            events,
            serving,
            directory,
        }
    }
}

impl Drop for Listening {
    fn drop(&mut self) {
        self.serving.abort();
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

struct Setup {
    gate: Gate,
    proxy: Proxy,
    pool: RunnerPool,
    hand: Listening,
    connections: usize,
}

impl Setup {
    async fn start(hand: impl FnOnce(Hand) -> Hand, runner: impl FnOnce(Runner) -> Runner) -> Self {
        let gate = Gate::default();
        let listening = Listening::start(None, TOKEN, &gate, hand).await;
        let proxy = Proxy::start(listening.address).await;
        let pool = RunnerPool::new();
        pool.connect(runner(
            Runner::connect(format!("ws://{}/", proxy.address))
                .token(TOKEN)
                .name(NAME)
                .call_timeout(CALL_TIMEOUT),
        ))
        .await
        .unwrap();
        Self {
            gate,
            proxy,
            pool,
            hand: listening,
            connections: 0,
        }
    }

    fn call(&self) -> JoinHandle<Result<ToolOutput, CodeModeHostError>> {
        let host = self.pool.code_mode_executors().get(NAME).unwrap();
        nanocode_executor::spawn(async move {
            let context = OwnedToolContext {
                instruction_revision: None,
                model: String::new(),
                session_id: "resume-session".to_owned(),
                root_session_id: None,
                call_id: "resume-call".to_owned(),
                turn_id: None,
                history: Arc::default(),
                output_token_budget: crate::contract::DEFAULT_TOOL_OUTPUT_TOKENS,
                host_context: None,
                tool_settings: Default::default(),
                cell_gate: None,
                deferred_output: false,
            };
            host.call("Gate", json!({}), context.as_context()).await
        })
    }

    async fn disconnected(&mut self) {
        loop {
            match self.hand.events.recv().await {
                Some(HandEvent::Disconnected { .. }) => return,
                Some(HandEvent::BrainConnected { .. }) => self.connections += 1,
                Some(_) => {}
                None => panic!("the hand stopped before the brain disconnected"),
            }
        }
    }

    async fn cut_while_running(&mut self) -> JoinHandle<Result<ToolOutput, CodeModeHostError>> {
        let call = self.call();
        self.gate.entered.wait().await;
        self.proxy.cut();
        self.disconnected().await;
        call
    }

    fn connected(&mut self) -> usize {
        while let Ok(event) = self.hand.events.try_recv() {
            if matches!(event, HandEvent::BrainConnected { .. }) {
                self.connections += 1;
            }
        }
        self.connections
    }
}

fn answered(answer: Result<ToolOutput, CodeModeHostError>) -> Result<String, String> {
    match answer {
        Ok(output) => match output.output {
            crate::contract::ToolOutputBody::Text(text) => Ok(text),
            other => Err(format!("non-text output {other:?}")),
        },
        Err(issue) => Err(issue.to_string()),
    }
}

fn run<T>(test: impl Future<Output = T>) -> T {
    let runtime = nanocode_executor::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async move {
        nanocode_platform::timeout(BOUND, test)
            .await
            .expect("the scenario settles")
    })
}

#[test]
fn a_kept_runtime_answers_a_call_that_finished_while_the_link_was_down() {
    run(async {
        let mut setup = Setup::start(Hand::keep_runtime, |runner| {
            runner.reconnect_within(RECONNECT_WITHIN)
        })
        .await;
        let call = setup.cut_while_running().await;
        setup.gate.release.fire();
        setup.gate.finished.wait().await;
        setup.proxy.reopen();
        let answer = answered(call.await.unwrap());
        assert_eq!(answer.as_deref(), Ok(OPENED));
        assert_eq!(setup.gate.runs.load(Ordering::SeqCst), 1);
        assert_eq!(setup.connected(), 2);
    });
}

#[test]
fn a_hand_that_does_not_keep_its_runtime_is_not_redialed() {
    run(async {
        let mut setup = Setup::start(std::convert::identity, |runner| {
            runner.reconnect_within(RECONNECT_WITHIN)
        })
        .await;
        let call = setup.cut_while_running().await;
        let answer = answered(call.await.unwrap());
        assert!(
            answer
                .as_ref()
                .is_err_and(|issue| issue.starts_with("runner connection failed: ")
                    && !issue.contains(nanocode_code_mode::remote::NOT_RECEIVED)),
            "{answer:?}"
        );
        assert!(!setup.gate.release.is_fired());
        assert_eq!(setup.gate.runs.load(Ordering::SeqCst), 1);
        assert_eq!(setup.connected(), 1);
    });
}

async fn redialed_to(
    token: &str,
    same_workspace: bool,
    hand: impl FnOnce(Hand) -> Hand,
) -> (Result<String, String>, usize) {
    let mut setup = Setup::start(Hand::keep_runtime, |runner| {
        runner.reconnect_within(RECONNECT_WITHIN)
    })
    .await;
    let call = setup.cut_while_running().await;
    let directory = same_workspace.then(|| setup.hand.directory.clone());
    let elsewhere = Listening::start(directory, token, &Gate::default(), hand).await;
    setup.proxy.redirect(elsewhere.address);
    setup.proxy.reopen();
    let answer = answered(call.await.unwrap());
    (answer, setup.gate.runs.load(Ordering::SeqCst))
}

#[test]
fn a_redial_that_reaches_another_workspace_gives_up_at_once() {
    run(async {
        let (answer, runs) = redialed_to(TOKEN, false, Hand::keep_runtime).await;
        assert!(
            answer
                .as_ref()
                .is_err_and(|issue| issue.contains(IDENTITY_CHANGED)),
            "{answer:?}"
        );
        assert_eq!(runs, 1);
    });
}

#[test]
fn a_redial_whose_credential_is_refused_gives_up_at_once() {
    run(async {
        let (answer, runs) = redialed_to("another-token", false, Hand::keep_runtime).await;
        assert!(
            answer
                .as_ref()
                .is_err_and(|issue| issue.contains("runner rejected the bearer credential")),
            "{answer:?}"
        );
        assert_eq!(runs, 1);
    });
}

#[test]
fn without_reconnect_within_a_dropped_link_fails_the_call_at_once() {
    run(async {
        let mut setup = Setup::start(Hand::keep_runtime, std::convert::identity).await;
        let call = setup.cut_while_running().await;
        let answer = answered(call.await.unwrap());
        assert!(
            answer
                .as_ref()
                .is_err_and(|issue| issue.starts_with("runner connection failed: ")),
            "{answer:?}"
        );
        assert!(!setup.gate.release.is_fired());
        assert_eq!(setup.gate.runs.load(Ordering::SeqCst), 1);
        assert_eq!(setup.connected(), 1);
    });
}

#[test]
fn a_redial_that_reaches_a_hand_that_no_longer_keeps_its_runtime_gives_up_at_once() {
    run(async {
        let (answer, runs) = redialed_to(TOKEN, true, std::convert::identity).await;
        assert!(
            answer
                .as_ref()
                .is_err_and(|issue| issue.contains(RUNTIME_NOT_KEPT)),
            "{answer:?}"
        );
        assert_eq!(runs, 1);
    });
}
