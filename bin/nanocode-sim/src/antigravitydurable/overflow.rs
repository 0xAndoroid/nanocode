use super::*;
use nanocode::{AgentEvents, Turn};
use nanocode_agent_core::events::AgentEventKind;
use nanocode_http::layer::{self, Response};
use nanocode_http::types::StatusCode;
use std::{future::Future, pin::Pin};

const ASK: &str = "Write a continuation summary";
const SUMMARY: &str = "OVERFLOWSUMMARY";
const TOO_LARGE: &str = "exceeds the maximum number of tokens";
const MODEL_TURN: &str = "\"role\":\"model\"";
const TURN_INPUT: u64 = 100;
const SUMMARY_INPUT: u64 = 900;
const TRIGGER: u64 = 100_000;
const WINDOW: u64 = 200_000;
const SETTLED: Duration = Duration::from_secs(1);

#[derive(Debug, PartialEq, Eq)]
struct Seen {
    in_turn: [usize; 3],
    tickets: Vec<(String, String)>,
    summaries: u64,
    answered: Result<u64, &'static str>,
    installed: bool,
}

#[derive(Default)]
struct OverflowWire {
    calls: AtomicU64,
    summaries: AtomicU64,
    overflows: AtomicU64,
    input: AtomicU64,
    truncate_summary: AtomicBool,
    hold_summary: AtomicBool,
    last: Atom<String>,
}

struct OverflowSender(Arc<OverflowWire>);

fn refused() -> Response {
    let body = json!({
        "error": {
            "code": 400,
            "message": "The input token count exceeds the maximum number of tokens allowed (1048576); input token count: 1148539."
        }
    })
    .to_string();
    Response::new(
        StatusCode::BAD_REQUEST,
        nanocode_http::types::HeaderMap::new(),
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(body.into_bytes()) },
        )),
    )
}

fn usage(input: u64) -> Value {
    json!({"promptTokenCount": input, "candidatesTokenCount": 10, "totalTokenCount": input + 10})
}

impl layer::Sender for OverflowSender {
    fn send(
        &self,
        request: layer::Request,
    ) -> layer::BoxFuture<'_, Result<Response, layer::Error>> {
        Box::pin(async move {
            let wire = &self.0;
            wire.calls.fetch_add(1, Ordering::AcqRel);
            let body = String::from_utf8_lossy(&request.body.collect().await?).into_owned();
            if body.contains(ASK) {
                wire.summaries.fetch_add(1, Ordering::AcqRel);
                while wire.hold_summary.load(Ordering::Acquire) {
                    nanocode_platform::sleep(POLL).await;
                }
                let finish = match wire.truncate_summary.load(Ordering::Acquire) {
                    true => "MAX_TOKENS",
                    false => "STOP",
                };
                let chunk = json!({
                    "candidates": [{"content": {"role": "model", "parts": [{"text": SUMMARY}]}, "finishReason": finish}],
                    "usageMetadata": usage(SUMMARY_INPUT),
                    "modelVersion": MODEL,
                });
                return Ok(chunk_response(chunk, true));
            }
            let overflows = &wire.overflows;
            if overflows
                .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                    left.checked_sub(1)
                })
                .is_ok()
            {
                return Ok(refused());
            }
            wire.last.set(body);
            Ok(model_response_usage(
                vec![json!({"text": DONE})],
                true,
                usage(wire.input.load(Ordering::Acquire)),
            ))
        })
    }
}

fn class(error: &nanocode::NanocodeError) -> &'static str {
    let text = error.to_string();
    match (text.contains(TOO_LARGE), text.contains("cancelled")) {
        (true, _) => "too large",
        (false, true) => "cancelled",
        (false, false) => "another error",
    }
}

fn failed<E: std::fmt::Display>(what: &str) -> impl Fn(E) -> String + '_ {
    move |error| format!("{what}: {error}")
}

struct Session {
    agent: nanocode::Agent,
    stream: AgentEvents,
    wire: Arc<OverflowWire>,
}

impl Session {
    async fn open(media: &Media, store: Store, id: &str, limits: bool) -> Result<Self, String> {
        let wire = Arc::new(OverflowWire::default());
        wire.input.store(TURN_INPUT, Ordering::Release);
        let (session_store, facts) = media.open(store).await?;
        let mut google = harness(Arc::new(OverflowSender(Arc::clone(&wire))), true);
        if limits {
            google = google.context_window_tokens(Some(WINDOW));
        }
        let tools = Tools::builder()
            .without_defaults()
            .build()
            .map_err(failed("tools"))?;
        let runtime = runtime_on(google, session_store, facts, tools, true)?;
        let (agent, stream) = runtime
            .spawn()
            .session_id(id)
            .build()
            .await
            .map_err(failed("open"))?;
        if limits {
            agent
                .set_auto_compact_token_limit(Some(TRIGGER))
                .await
                .map_err(failed("trigger"))?;
        }
        Ok(Self {
            agent,
            stream,
            wire,
        })
    }

    async fn prompt(&self, id: &str) -> Result<Turn, String> {
        self.agent
            .prompt(PromptRequest::new(format!("PROMPT {id}")).request_id(id))
            .await
            .map_err(failed(id))
    }

    async fn ask(&self, id: &str) -> Result<(), String> {
        self.prompt(id)
            .await?
            .result()
            .await
            .map(drop)
            .map_err(failed(id))
    }

    fn tickets(&mut self) -> Vec<(String, String)> {
        std::iter::from_fn(|| self.stream.try_recv())
            .filter(|event| event.kind == AgentEventKind::CompactionSettled)
            .filter_map(|event| serde_json::from_str::<Value>(event.payload.get()).ok())
            .map(|payload| {
                let text = |name: &str| payload[name].as_str().unwrap_or_default().to_owned();
                (text("trigger"), text("status"))
            })
            .collect()
    }

    async fn seen(&mut self, mut turn: Turn, from: u64) -> Result<Seen, String> {
        let mut events = Vec::new();
        while let Some(event) = nanocode_sync::StreamExt::next(&mut turn).await {
            events.push(event);
        }
        let answered = match turn.await {
            Ok(result) => Ok(result
                .usage
                .as_ref()
                .map_or(0, nanocode::TurnUsage::input_tokens)),
            Err(error) => Err(class(&error)),
        };
        nanocode_platform::sleep(SETTLED).await;
        let count = |kind| events.iter().filter(|event| event.kind == kind).count();
        Ok(Seen {
            in_turn: [
                AgentEventKind::ModelCompactionStarted,
                AgentEventKind::ModelCompactionCompleted,
                AgentEventKind::ModelCompactionFailed,
            ]
            .map(count),
            tickets: self.tickets(),
            summaries: self.wire.summaries.load(Ordering::Acquire) - from,
            answered,
            installed: self
                .agent
                .last_compaction()
                .map_err(failed("last compaction"))?
                .is_some(),
        })
    }

    async fn close(self) -> Result<u64, String> {
        self.agent.shutdown().await.map_err(failed("shutdown"))?;
        Ok(self.wire.calls.load(Ordering::Acquire))
    }
}

fn expect(what: &str, seen: &Seen, expected: &Seen) -> Result<(), String> {
    match seen == expected {
        true => Ok(()),
        false => Err(format!("{what}: saw {seen:?}, not {expected:?}")),
    }
}

async fn refused_request(media: Media, store: Store, refusals: u64) -> Result<u64, String> {
    let id = "0190f5a2-7c1e-7000-8000-0000000a6d50";
    let mut session = Session::open(&media, store, id, false).await?;
    session.ask("overflow-old").await?;
    session.wire.overflows.store(refusals, Ordering::Release);
    let turn = session.prompt("overflow-refused").await?;
    let seen = session.seen(turn, 0).await?;
    let expected = Seen {
        in_turn: [0, 0, 0],
        tickets: vec![("overflow".to_owned(), "installed".to_owned())],
        summaries: 1,
        answered: match refusals {
            1 => Ok(TURN_INPUT),
            _ => Err("too large"),
        },
        installed: true,
    };
    expect("a refused request", &seen, &expected)?;
    if refusals == 1 {
        let sent = String::clone(&session.wire.last.get());
        if !sent.contains(SUMMARY) || sent.contains(MODEL_TURN) {
            return Err(
                "the request after the overflow summary keeps a model turn or lacks the summary"
                    .to_owned(),
            );
        }
    }
    session.close().await
}

async fn unfit_request(media: Media) -> Result<u64, String> {
    let id = "0190f5a2-7c1e-7000-8000-0000000a6d51";
    let mut session = Session::open(&media, Store::GateLog, id, true).await?;
    session.wire.truncate_summary.store(true, Ordering::Release);
    session.wire.input.store(TRIGGER, Ordering::Release);
    session.ask("overflow-trigger").await?;
    session.wire.input.store(WINDOW, Ordering::Release);
    session.ask("overflow-full").await?;
    nanocode_platform::sleep(SETTLED).await;
    let failed = session.tickets();
    if failed != [("threshold".to_owned(), "failed".to_owned())] {
        return Err(format!(
            "a truncated threshold summary settled as {failed:?}"
        ));
    }
    session
        .wire
        .truncate_summary
        .store(false, Ordering::Release);
    session.wire.input.store(TURN_INPUT, Ordering::Release);
    let from = session.wire.summaries.load(Ordering::Acquire);
    let turn = session.prompt("overflow-unfit").await?;
    let seen = session.seen(turn, from).await?;
    let expected = Seen {
        in_turn: [0, 0, 0],
        tickets: vec![("overflow".to_owned(), "installed".to_owned())],
        summaries: 1,
        answered: Ok(TURN_INPUT),
        installed: true,
    };
    expect("a request that does not fit", &seen, &expected)?;
    session.close().await
}

async fn stopped_summary(media: Media) -> Result<u64, String> {
    let id = "0190f5a2-7c1e-7000-8000-0000000a6d52";
    let mut session = Session::open(&media, Store::GateLog, id, false).await?;
    session.ask("overflow-old").await?;
    session.wire.overflows.store(1, Ordering::Release);
    session.wire.hold_summary.store(true, Ordering::Release);
    let turn = session.prompt("overflow-stopped").await?;
    while session.wire.summaries.load(Ordering::Acquire) == 0 {
        nanocode_platform::sleep(POLL).await;
    }
    turn.cancel().await.map_err(failed("cancel"))?;
    let seen = session.seen(turn, 0).await?;
    session.wire.hold_summary.store(false, Ordering::Release);
    let expected = Seen {
        in_turn: [0, 0, 0],
        tickets: vec![("overflow".to_owned(), "cancelled".to_owned())],
        summaries: 1,
        answered: Err("cancelled"),
        installed: false,
    };
    expect(
        "a turn stopped during its overflow summary",
        &seen,
        &expected,
    )?;
    session.ask("overflow-next").await?;
    let sent = String::clone(&session.wire.last.get());
    if sent.contains(SUMMARY)
        || !sent.contains(MODEL_TURN)
        || !sent.contains("PROMPT overflow-stopped")
    {
        return Err("the request after a stopped overflow summary lost its history".to_owned());
    }
    session.close().await
}

pub(super) const CASES: u64 = 6;

pub(super) fn simulate(seed: u64) -> (u64, Vec<String>) {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut wrong = Vec::new();
    let mut calls = 0;
    let mut check =
        |label: &str, work: Pin<Box<dyn Future<Output = Result<u64, String>>>>| match epoch(
            seed, &clock, label, work,
        ) {
            (Ended::Finished, Some(Ok(sent))) => calls += sent,
            (Ended::Finished, Some(Err(error))) => wrong.push(format!("{label}: {error}")),
            (ended, _) => wrong.push(format!("{label} ended {ended:?}")),
        };
    for store in [Store::Kv, Store::GateLog] {
        check(
            "antigravity overflow: a refused request",
            Box::pin(refused_request(media(seed, &clock), store, 1)),
        );
        check(
            "antigravity overflow: a request refused twice",
            Box::pin(refused_request(media(seed, &clock), store, 2)),
        );
    }
    check(
        "antigravity overflow: a request that does not fit",
        Box::pin(unfit_request(media(seed, &clock))),
    );
    check(
        "antigravity overflow: stopped during the summary",
        Box::pin(stopped_summary(media(seed, &clock))),
    );
    (calls, wrong)
}
