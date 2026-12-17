use super::*;
use nanocode::durability::TurnStatus;
use nanocode_http::layer::{self, Response};
use nanocode_http::types::{HeaderMap, StatusCode};
use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Script {
    Unavailable,
    Tool,
    SecondTurn,
}

struct Capture {
    script: Script,
    wire: Arc<Wire>,
}

impl layer::Sender for Capture {
    fn send(
        &self,
        _request: layer::Request,
    ) -> layer::BoxFuture<'_, Result<Response, layer::Error>> {
        Box::pin(async move {
            let call = self.wire.calls.fetch_add(1, Ordering::Relaxed);
            match (call, self.script) {
                (0, Script::Unavailable) => Ok(Response::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    HeaderMap::new(),
                    Box::pin(nanocode_sync::stream::once(async {
                        Ok(b"unavailable".to_vec())
                    })),
                )),
                (0, Script::Tool) => Ok(model_response(
                    vec![json!({"functionCall": {"name": QUICK[0], "args": {}}})],
                    true,
                )),
                _ => Ok(model_response(vec![json!({"text": DONE})], true)),
            }
        })
    }
}

fn bounded(store: SessionStore, wire: &Arc<Wire>, script: Script) -> Result<Nanocode, String> {
    let sender = Arc::new(Capture {
        script,
        wire: Arc::clone(wire),
    });
    Nanocode::builder(crate::context())
        .tools(tools(wire, None))
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .durability(store)
        .google(harness(sender, true).max_requests(NonZeroU32::MIN))
        .for_backend::<Gemini>()
        .model(MODEL)
        .build()
        .map_err(|error| format!("budget build: {error}"))
}

async fn check_reopen(store: SessionStore, session: &str) -> Result<(), String> {
    let wire = Arc::new(Wire::default());
    let runtime = bounded(store.clone(), &wire, Script::SecondTurn)?;
    let stored = store
        .load(session)
        .await
        .map_err(|error| error.to_string())?;
    if stored.in_progress.is_some()
        || !matches!(stored.turns.as_slice(), [turn] if turn.status == TurnStatus::Failed)
    {
        return Err(format!("503 did not settle as failed: {:?}", stored.turns));
    }
    let (agent, _events) = runtime
        .open_loaded_owned(&store, stored)
        .await
        .map_err(|error| format!("503 reopen: {error}"))?;
    let active = agent.turn_controls().len();
    agent.shutdown().await.map_err(|error| error.to_string())?;
    if active != 0 || wire.calls.load(Ordering::Relaxed) != 0 {
        return Err("503 replayed on reopen".to_owned());
    }
    Ok(())
}

async fn check(media: &Media, script: Script, session: &str) -> Result<u64, String> {
    let (store, _) = media.open(Store::Kv).await?;
    let wire = Arc::new(Wire::default());
    let runtime = bounded(store.clone(), &wire, script)?;
    let (agent, _events) = runtime
        .spawn()
        .session_id(session)
        .build()
        .await
        .map_err(|error| format!("{script:?} open: {error}"))?;
    if script == Script::SecondTurn {
        let first = agent
            .prompt(PromptRequest::new(PROMPT).request_id("first"))
            .await
            .map_err(|error| format!("first admit: {error}"))?
            .result()
            .await
            .map_err(|error| format!("first turn: {error}"))?;
        if first.final_message != DONE {
            return Err(format!("unexpected first turn: {first:?}"));
        }
    }
    let prompt = Prompt::new(PROMPT).with_instruction_revision(STEER_REVISION);
    let outcome = agent
        .prompt(PromptRequest::new(prompt).request_id(TURN))
        .await
        .map_err(|error| format!("{script:?} admit: {error}"))?
        .result()
        .await;
    agent.shutdown().await.map_err(|error| error.to_string())?;
    let calls = wire.calls.load(Ordering::Relaxed);
    if calls != 1 {
        return Err(format!(
            "antigravity_request_budget_ignored: {script:?} sent {calls} requests"
        ));
    }
    if script == Script::Tool && wire.ran(QUICK[0]) != 1 {
        return Err("expected one completed tool before refusal".to_owned());
    }
    let Err(nanocode::NanocodeError::Response(error)) = outcome else {
        return Err(format!(
            "{script:?} expected a model failure, got {outcome:?}"
        ));
    };
    if error.retryable() {
        return Err(format!(
            "antigravity_budget_exhausted_retryable: {script:?}: {error}"
        ));
    }
    let expected = match script {
        Script::Unavailable => "503",
        Script::Tool | Script::SecondTurn => "model request budget exhausted",
    };
    if !error.to_string().contains(expected) {
        return Err(format!("{script:?}: expected {expected}, got {error}"));
    }
    if script == Script::Unavailable {
        check_reopen(store, session).await?;
    }
    Ok(calls)
}

async fn run(media: &Media) -> Result<u64, String> {
    let mut calls = 0;
    for (script, session) in [
        (Script::Tool, "0190f5a2-7c1e-7000-8000-0000000b0701"),
        (Script::SecondTurn, "0190f5a2-7c1e-7000-8000-0000000b0202"),
        (Script::Unavailable, "0190f5a2-7c1e-7000-8000-0000000b0503"),
    ] {
        calls += check(media, script, session).await?;
    }
    Ok(calls)
}

pub(super) fn simulate(seed: u64) -> (u64, Vec<String>) {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let media = media(seed, &clock);
    match epoch(seed, &clock, "antigravity request budget", run(&media)) {
        (Ended::Finished, Some(Ok(calls))) => (calls, Vec::new()),
        (Ended::Finished, Some(Err(error))) => (0, vec![error]),
        (ended, _) => (
            0,
            vec![format!("antigravity request budget ended {ended:?}")],
        ),
    }
}
