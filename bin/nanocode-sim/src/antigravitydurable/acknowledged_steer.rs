use super::*;
use nanocode_agent_core::events::AgentEventKind;

const STEER_ID: &str = "acknowledged-steer";
const STEER_TEXT: &str = "CORRECTIONMARK change the answer";
const MARK: &str = "CORRECTIONMARK";

#[derive(Default)]
struct Wire {
    marks: Atom<Vec<u64>>,
    first: Signal,
    release: Signal,
    second: Signal,
}

struct Sender(Arc<Wire>);

impl nanocode_http::layer::Sender for Sender {
    fn send(
        &self,
        request: nanocode_http::layer::Request,
    ) -> nanocode_http::layer::BoxFuture<
        '_,
        Result<nanocode_http::layer::Response, nanocode_http::layer::Error>,
    > {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let count = String::from_utf8_lossy(&body).matches(MARK).count() as u64;
            let call = self.0.marks.update(|marks| {
                marks.push(count);
                marks.len()
            });
            let text = match call {
                1 => {
                    self.0.first.fire();
                    self.0.release.wait().await;
                    "noted"
                }
                2 => {
                    self.0.second.fire();
                    return std::future::pending().await;
                }
                _ => DONE,
            };
            Ok(model_response(vec![json!({"text": text})], true))
        })
    }
}

async fn run(media: &Media, wire: Arc<Wire>, resumed: bool) -> Result<(), String> {
    let facts = Arc::new(media.gate_facts(Arc::new(NoEffects)));
    let store = nanocode::session_store(GateStateStore::new(Arc::clone(&facts)))
        .map_err(|error| format!("session store: {error}"))?;
    let tools = Tools::builder()
        .without_defaults()
        .build()
        .map_err(|error| format!("tools: {error}"))?;
    let runtime = runtime(
        Arc::new(Sender(Arc::clone(&wire))),
        store,
        Some(facts),
        tools,
        true,
    )?;
    let (agent, mut events) = if resumed {
        runtime.open_session(SESSION).await
    } else {
        runtime.spawn().session_id(SESSION).build().await
    }
    .map_err(|error| format!("open: {error}"))?;
    let turn = agent
        .prompt(PromptRequest::new(PROMPT).request_id(TURN))
        .await
        .map_err(|error| format!("admit: {error}"))?;
    if resumed {
        let done = turn
            .result()
            .await
            .map_err(|error| format!("turn: {error}"))?;
        return (done.final_message == DONE)
            .then_some(())
            .ok_or_else(|| format!("reopened turn answered {:?}", done.final_message));
    }
    wire.first.wait().await;
    agent
        .acknowledge()
        .await
        .map_err(|error| format!("acknowledge prompt: {error}"))?;
    turn.control()
        .steer_with_id(STEER_ID.to_owned(), STEER_TEXT)
        .await
        .map_err(|error| format!("steer: {error}"))?;
    wire.release.fire();
    while let Some(event) = events.recv().await {
        if event.kind == AgentEventKind::RunSteered {
            agent
                .acknowledge()
                .await
                .map_err(|error| format!("acknowledge steer: {error}"))?;
            wire.second.wait().await;
            return Ok(());
        }
    }
    Err("turn did not publish RunSteered".to_owned())
}

pub(super) fn simulate(seed: u64) -> (u64, Option<String>) {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let media = media(seed, &clock);
    let wire = Arc::new(Wire::default());
    let mut error = None;
    for (label, resumed) in [("acknowledge steer", false), ("reopen after steer", true)] {
        match epoch(seed, &clock, label, run(&media, Arc::clone(&wire), resumed)) {
            (Ended::Finished, Some(Ok(()))) => {}
            (_, Some(Err(reason))) => {
                error = Some(format!("{label}: {reason}"));
                break;
            }
            (ended, _) => {
                error = Some(format!("{label}: epoch ended {ended:?}"));
                break;
            }
        }
    }
    let marks = wire.marks.get();
    let error = error.or_else(|| {
        (marks.as_slice() != [0, 1, 1])
            .then(|| format!("acknowledged steer: correction counts {marks:?}, expected [0, 1, 1]"))
    });
    (marks.len() as u64, error)
}
