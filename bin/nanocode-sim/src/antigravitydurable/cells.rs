use super::notices::exec;
use super::*;

const TICK: &str = "tick";
const COUNTING: &str = "yield_control(); for (;;) { await tools.tick({}); await new Promise((done) => setTimeout(done, 300)); }";
const AFTER: Duration = Duration::from_secs(3);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    Completed,
    Failed,
    Cancelled,
}

struct CellWire {
    calls: AtomicU64,
    ticks: AtomicU64,
    waiting: Signal,
    end: End,
}

struct CellSender(Arc<CellWire>);

impl nanocode_http::layer::Sender for CellSender {
    fn send(
        &self,
        _request: nanocode_http::layer::Request,
    ) -> nanocode_http::layer::BoxFuture<
        '_,
        Result<nanocode_http::layer::Response, nanocode_http::layer::Error>,
    > {
        Box::pin(async move {
            if self.0.calls.fetch_add(1, Ordering::AcqRel) == 0 {
                return Ok(model_response(exec(COUNTING), true));
            }
            while self.0.ticks.load(Ordering::Acquire) == 0 {
                nanocode_platform::sleep(POLL).await;
            }
            match self.0.end {
                End::Completed => Ok(model_response(vec![json!({"text": DONE})], true)),
                End::Failed => {
                    let error = json!({"error": {"code": 400, "message": "bad request"}});
                    Ok(nanocode_http::layer::Response::new(
                        nanocode_http::types::StatusCode::BAD_REQUEST,
                        nanocode_http::types::HeaderMap::new(),
                        Box::pin(nanocode_sync::stream::once(async move {
                            Ok(error.to_string().into_bytes())
                        })),
                    ))
                }
                End::Cancelled => {
                    self.0.waiting.fire();
                    std::future::pending().await
                }
            }
        })
    }
}

struct Tick(Arc<CellWire>);

impl nanocode::FunctionHandler for Tick {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move { Ok(json!(self.0.ticks.fetch_add(1, Ordering::AcqRel) + 1)) })
    }
}

async fn run(wire: Arc<CellWire>, media: &Media, store: Store) -> Result<(), String> {
    let end = wire.end;
    let (session, facts) = media.open(store).await?;
    let tools = Tools::builder()
        .without_defaults()
        .tool(nanocode::FunctionTool::new(
            TICK,
            "Count one step",
            json!({"type": "object", "properties": {}}),
            Arc::new(Tick(Arc::clone(&wire))),
        ))
        .build()
        .map_err(|error| error.to_string())?;
    let sender = Arc::new(CellSender(Arc::clone(&wire)));
    let runtime = runtime(sender, session, facts, tools, false)?;
    let (agent, events) = runtime
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(|error| format!("open: {error}"))?;
    drop(events);
    let turn = agent
        .prompt(PromptRequest::new(PROMPT).request_id("antigravity-yielded-cell"))
        .await
        .map_err(|error| format!("admit: {error}"))?;
    if end == End::Cancelled {
        wire.waiting.wait().await;
        turn.cancel()
            .await
            .map_err(|error| format!("cancel: {error}"))?;
    }
    let result = turn.result().await;
    let expected = match end {
        End::Completed => result.is_ok(),
        End::Failed => {
            matches!(&result, Err(error) if !matches!(error, nanocode::NanocodeError::TurnCancelled))
        }
        End::Cancelled => matches!(result, Err(nanocode::NanocodeError::TurnCancelled)),
    };
    if !expected {
        return Err(format!("the {end:?} turn ended with {result:?}"));
    }
    let before = wire.ticks.load(Ordering::Acquire);
    nanocode_platform::sleep(AFTER).await;
    let after = wire.ticks.load(Ordering::Acquire);
    if before == 0 || after != before {
        return Err(format!(
            "antigravity_cells_outlive_turn: a yielded cell went from {before} to {after} calls after its {end:?} turn"
        ));
    }
    agent
        .shutdown()
        .await
        .map_err(|error| format!("shutdown: {error}"))
}

pub(super) const CASES: u64 = 6;

pub(super) fn simulate(seed: u64) -> (u64, Vec<String>) {
    let mut calls = 0;
    let mut wrong = Vec::new();
    for store in [Store::Kv, Store::GateLog] {
        for end in [End::Completed, End::Failed, End::Cancelled] {
            let clock = Clock::new();
            crate::host::enter(seed, &clock);
            let media = media(seed, &clock);
            let wire = Arc::new(CellWire {
                calls: AtomicU64::new(0),
                ticks: AtomicU64::new(0),
                waiting: Signal::new(),
                end,
            });
            let label = format!("antigravity cells {store:?} {end:?}");
            match epoch(seed, &clock, &label, run(Arc::clone(&wire), &media, store)) {
                (_, Some(Ok(()))) => {}
                (_, Some(Err(error))) => wrong.push(format!("{store:?}: {error}")),
                (ended, None) => wrong.push(format!("{label} ended {ended:?} without a result")),
            }
            calls += wire.calls.load(Ordering::Acquire);
        }
    }
    (calls, wrong)
}
