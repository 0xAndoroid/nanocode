use std::{
    env, fs,
    io::{self, Write},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use nanocode::agent::events::AgentEventKind;
use nanocode_cli::embedded::{
    CompactionOutcome, Hand, OpenOptions, PolicyCommand, PythonLease, PythonWorker, Session,
    SessionSettings,
};
use nanocode_io::AsyncReadExt;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Interrupt {
    Cancel,
    Steer(String),
    SteerAndCancel(String),
    EndAfterTools,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    home: PathBuf,
    harness: String,
    model: String,
    endpoint: String,
    worker: PathBuf,
    mcp: Option<Vec<String>>,
    settings: SessionSettings,
    resume: Option<String>,
    tier: Option<String>,
    thinking: Option<String>,
    auth_mode: Option<String>,
    cache_ttl: Option<String>,
    hand: Option<SessionSettings>,
    pass_env: Vec<(String, String)>,
    prompts: Vec<(String, String)>,
    retire: bool,
    fork: bool,
    compact: bool,
    compaction_trigger: Option<u64>,
    context_window: Option<u64>,
    instructions: Option<String>,
    interrupt: Interrupt,
    settle_after: Option<usize>,
}

impl Case {
    fn options(self, endpoint: Option<String>) -> io::Result<OpenOptions> {
        let pi = self.harness == "pi";
        let auth_mode = self.auth_mode.unwrap_or_else(|| {
            if self.harness == "antigravity" {
                "plan"
            } else {
                "api-key"
            }
            .into()
        });
        let plan = auth_mode == "plan";
        let mut options = OpenOptions {
            home: self.home,
            cwd: env::current_dir()?.display().to_string(),
            model: self.model,
            harness: self.harness,
            auth_mode: Some(auth_mode),
            cache_ttl: self
                .cache_ttl
                .as_deref()
                .map(|value| match value {
                    "5m" => Ok(nanocode::CacheTtlOption::FiveMinutes),
                    "30m" => Ok(nanocode::CacheTtlOption::ThirtyMinutes),
                    "1h" => Ok(nanocode::CacheTtlOption::OneHour),
                    "12h" => Ok(nanocode::CacheTtlOption::TwelveHours),
                    other => Err(io::Error::other(format!("unknown cache_ttl {other:?}"))),
                })
                .transpose()?,
            base_url: pi.then_some(self.endpoint),
            provider: pi.then(|| "openai".into()),
            settings: self.settings,
            resume_session_id: self.resume,
            tier: self.tier,
            thinking: self.thinking,
            compaction_trigger: self.compaction_trigger,
            context_window: self.context_window,
            instructions: self.instructions,
            ..OpenOptions::default()
        };
        if let Some(args) = self.mcp {
            use nanocode::tools::mcp::{Mcp, McpServer};
            options.mcp = Some(
                Mcp::builder()
                    .server("sample", McpServer::stdio("python3").args(args))
                    .build_dispatch()
                    .map_err(io::Error::other)?,
            );
        }
        if !plan {
            let key = if options.harness == "claude" {
                "ANTHROPIC_API_KEY"
            } else {
                "OPENAI_API_KEY"
            };
            options.env.insert(key.to_owned(), "local-fixture".into());
        }
        if let Some(endpoint) = endpoint {
            let timeout = Duration::from_millis(
                options
                    .settings
                    .tool_timeout_max_ms
                    .ok_or_else(|| io::Error::other("missing hand deadline"))?,
            );
            options.hand = Some(Hand {
                endpoint,
                name: "fixture".into(),
                token: "loopback-binding".into(),
                connect_timeout: Duration::from_secs(10),
                call_timeout: timeout + Duration::from_secs(60),
                reconnect_within: None,
            });
        } else {
            options.pyrepl = Some(PythonWorker {
                executable: self.worker,
                arguments: Vec::new(),
                lease: PythonLease::Session,
            });
            options.environment = [
                "HOME",
                "PATH",
                "TMPDIR",
                "UV_OFFLINE",
                "UV_CACHE_DIR",
                "UV_PYTHON_INSTALL_DIR",
            ]
            .into_iter()
            .filter_map(|name| env::var_os(name).map(|value| (name.into(), value)))
            .collect();
            options.pass_env = self
                .pass_env
                .into_iter()
                .map(|(k, v)| (k.into(), v.into()))
                .collect();
            options.policy = Some(Arc::new(|command, _| {
                let blocked = match command {
                    PolicyCommand::Script(script) => script.contains("blocked-probe"),
                    PolicyCommand::Argv(argv) => {
                        argv.iter().any(|arg| arg.contains("blocked-probe"))
                    }
                };
                if blocked {
                    Err("probe refused".into())
                } else {
                    Ok(())
                }
            }));
        }
        Ok(options)
    }
}

async fn exercise(mut case: Case) -> io::Result<()> {
    use nanocode::hand::{HandConfig, HandEvent, listen_configured};

    let Some(settings) = case.hand.take() else {
        return run_session(case, None).await;
    };
    let config = HandConfig {
        name: "fixture".into(),
        directory: env::current_dir()?,
        nanocode_home: case.home.clone(),
        settings,
        environment: env::vars_os().collect(),
        pass_env: Vec::new(),
        pyrepl: Ok(PythonWorker {
            executable: case.worker.clone(),
            arguments: Vec::new(),
            lease: PythonLease::Session,
        }),
        policy: Arc::new(|_, _| Ok(())),
    };
    let (hand, _) = listen_configured(
        ([127, 0, 0, 1], 0).into(),
        "loopback-binding".into(),
        config,
    )
    .await
    .map_err(io::Error::other)?;
    let (ready, listening) = nanocode_sync::oneshot::channel();
    let mut ready = Some(ready);
    let serve = hand.run(move |event| {
        if let HandEvent::Listening { endpoint } = event
            && let Some(ready) = ready.take()
        {
            let _ = ready.send(endpoint);
        }
    });
    nanocode_sync::select! {
        result = serve => {
            result.map_err(io::Error::other)?;
            Err(io::Error::other("Hand stopped before session closed"))
        }
        result = async {
            let endpoint = listening.await.map_err(io::Error::other)?;
            run_session(case, Some(endpoint)).await
        } => result,
    }
}

async fn run_session(mut case: Case, endpoint: Option<String>) -> io::Result<()> {
    let mut input = nanocode_executor::fs::stdin();
    let prompts = std::mem::take(&mut case.prompts);
    let retire = case.retire;
    let fork = case.fork;
    let compact = case.compact;
    let settle_after = case.settle_after;
    let action = std::mem::replace(&mut case.interrupt, Interrupt::Cancel);
    let mut session = Session::open(case.options(endpoint)?)
        .await
        .map_err(io::Error::other)?;
    let mut session_events = session.agent().subscribe();
    writeln!(io::stdout(), "{}", session.id())?;
    for (index, (id, prompt)) in prompts.into_iter().enumerate() {
        if index != 0 {
            input.read_exact(&mut [0]).await?;
        }
        let mut turn = match session.start(prompt, id, None, None).await {
            Ok(turn) => turn,
            Err(error) => {
                writeln!(
                    io::stdout(),
                    "{}",
                    serde_json::to_string(&error.to_string())?
                )?;
                continue;
            }
        };
        writeln!(io::stdout(), "started")?;
        let control = turn.control();
        let mut events = Vec::new();
        let mut signal = [0];
        let mut interrupted = false;
        loop {
            nanocode_sync::select! {
                item = turn.events.recv_timed() => {
                    let Some(timed) = item else { break };
                    events.push((timed.timing.emitted_ns, timed.event));
                }
                result = input.read_exact(&mut signal), if !interrupted => {
                    result?;
                    if let Interrupt::Steer(text) | Interrupt::SteerAndCancel(text) = &action {
                        control.steer_with_id("steer".into(), text.clone()).await.map_err(io::Error::other)?;
                    }
                    match action {
                        Interrupt::Cancel | Interrupt::SteerAndCancel(_) => control.cancel().await.map_err(io::Error::other)?,
                        Interrupt::EndAfterTools => control.end_after_tools().await.map_err(io::Error::other)?,
                        Interrupt::Steer(_) => {}
                    }
                    interrupted = true;
                    writeln!(io::stdout(), "interrupted")?;
                }
            }
        }
        let error = turn.await.err().map(|error| error.to_string());
        nanocode_platform::spawn_blocking(move || {
            let trace = serde_json::to_value((events, error))?;
            writeln!(io::stdout(), "{trace}")
        })
        .await
        .map_err(io::Error::other)??;
        if settle_after == Some(index) {
            session.settle().await.map_err(io::Error::other)?;
            while let Some(event) = session_events.recv().await {
                if event.kind == AgentEventKind::CompactionSettled {
                    writeln!(io::stdout(), "{}", serde_json::to_string(&event.payload)?)?;
                    break;
                }
            }
        }
    }
    if compact {
        let details = match session.begin_compaction(None).await {
            Ok(Some(ticket)) => {
                let receipt = ticket.receipt().await;
                match &receipt.outcome {
                    CompactionOutcome::Installed(installed) => Ok(Some((
                        receipt.usage.reported().clone(),
                        installed.content.clone(),
                    ))),
                    CompactionOutcome::Cancelled => Err("compaction cancelled".to_owned()),
                    CompactionOutcome::Failed(failure) => Err(failure.to_string()),
                }
            }
            Ok(None) => Ok(None),
            Err(error) => Err(error.to_string()),
        };
        writeln!(io::stdout(), "{}", serde_json::to_string(&details)?)?;
    }
    if fork {
        input.read_exact(&mut [0]).await?;
        let result = session.fork().await.map_err(|error| error.to_string());
        writeln!(io::stdout(), "{}", serde_json::to_string(&result)?)?;
    }
    input.read_exact(&mut [0]).await?;
    session
        .close(retire, nanocode_cli::embedded::CloseCompaction::Cancel)
        .await
        .map(drop)
        .map_err(io::Error::other)
}

fn main() -> io::Result<()> {
    let case = env::args_os()
        .nth(1)
        .ok_or_else(|| io::Error::other("missing scenario"))?;
    let config: Case = serde_json::from_slice(&fs::read(case)?)?;
    nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(exercise(config))
}
