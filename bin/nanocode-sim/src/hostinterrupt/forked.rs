use std::sync::Arc;

use nanocode::{Agent, ForkRequest, PromptRequest, TurnResult, durability::SessionStore};
use nanocode_agent_host::GateLogs;
use nanocode_gatelog::SqlGates;
use nanocode_gates::SharedGates;

use crate::{
    executor::{Clock, Ended},
    memory::{self, Backend, Model},
    steercarry::epoch,
    writeset::Lite,
};

const PARENT: &str = "parent-turn";
const CHILD: &str = "fork-turn";
const PROMPT: &str = "Continue the fork";

#[derive(Clone, Copy, Debug)]
enum ForkKind {
    AtTurn,
    AtCheckpoint,
    SideConversation,
}

fn open(backend: &Backend, gates: &SharedGates) -> Result<(SessionStore, GateLogs), String> {
    let (store, logs) = nanocode_agent_host::gate_sessions(Arc::clone(gates), (backend.extract)());
    let store = nanocode::session_store(store).map_err(|error| error.to_string())?;
    Ok((store, logs))
}

async fn turn(agent: &Agent, id: &str, prompt: &str) -> Result<TurnResult, String> {
    let running = agent
        .prompt(PromptRequest::new(prompt).request_id(id))
        .await
        .map_err(|error| format!("{id} prompt: {error}"))?;
    agent
        .acknowledge()
        .await
        .map_err(|error| format!("{id} acknowledge: {error}"))?;
    running
        .result()
        .await
        .map_err(|error| format!("{id}: {error}"))
}

async fn verify(backend: &Backend, model: Arc<Model>, kind: ForkKind) -> Result<(), String> {
    let gates: SharedGates = Arc::new(
        SqlGates::sole(Lite::open()?)
            .await
            .map_err(|error| error.to_string())?,
    );
    let (store, logs) = open(backend, &gates)?;
    let runtime = memory::gated_runtime(backend, &model, store.clone(), Arc::clone(logs.facts()))?;
    let parent = (backend.spawn)(&runtime, true).await?;
    let result = turn(&parent, PARENT, "Start the parent conversation").await?;
    if !logs
        .holds(parent.session_id())
        .await
        .map_err(|error| error.to_string())?
    {
        return Err("the gate log lost the parent".into());
    }
    let request = match kind {
        ForkKind::AtTurn => ForkRequest::at_turn(&result),
        ForkKind::AtCheckpoint => ForkRequest::at(
            parent
                .checkpoint()
                .await
                .map_err(|error| error.to_string())?,
        ),
        ForkKind::SideConversation => ForkRequest::latest().side_conversation(),
    };
    let (child, _events) = parent
        .fork(request)
        .await
        .map_err(|error| format!("fork: {error}"))?;
    let id = child.session_id().to_owned();
    let initial = logs.holds(&id).await.map_err(|error| error.to_string())?;
    turn(&child, CHILD, PROMPT).await?;
    child
        .flush()
        .await
        .map_err(|error| format!("flush: {error}"))?;
    child
        .shutdown()
        .await
        .map_err(|error| format!("shutdown: {error}"))?;
    let kept = logs.holds(&id).await.map_err(|error| error.to_string())?;
    if !kept {
        return Err(format!(
            "fork gate present initially: {initial}, after shutdown: {kept}"
        ));
    }
    let (reopened, _events) = runtime
        .open_session(&id)
        .await
        .map_err(|error| format!("reopen: {error}"))?;
    reopened
        .shutdown()
        .await
        .map_err(|error| error.to_string())?;
    runtime
        .shutdown()
        .await
        .map_err(|error| error.to_string())?;
    drop(runtime);
    drop(store);
    drop(logs);
    restarted(backend, &gates, &model, &id).await
}

async fn restarted(
    backend: &Backend,
    gates: &SharedGates,
    model: &Arc<Model>,
    id: &str,
) -> Result<(), String> {
    let (store, logs) = open(backend, gates)?;
    let listed = store.list().await.map_err(|error| error.to_string())?;
    if !listed.iter().any(|summary| summary.record.session_id == id) {
        return Err("the restarted host did not list the fork".into());
    }
    let runtime = memory::gated_runtime(backend, model, store, Arc::clone(logs.facts()))?;
    let (reopened, _events) = runtime
        .open_session(id)
        .await
        .map_err(|error| format!("open after restart: {error}"))?;
    if runtime
        .durable_prompt(&reopened, CHILD)
        .await
        .map_err(|error| error.to_string())?
        .is_none()
    {
        return Err("the restarted host found no prompt for the fork's acknowledged turn".into());
    }
    runtime.shutdown().await.map_err(|error| error.to_string())
}

pub(super) fn simulate(seed: u64) -> Vec<String> {
    let mut failures = Vec::new();
    for backend in memory::BACKENDS {
        for kind in [
            ForkKind::AtTurn,
            ForkKind::AtCheckpoint,
            ForkKind::SideConversation,
        ] {
            let clock = Clock::new();
            crate::host::enter(seed, &clock);
            let model = Arc::new(Model::sized(backend, 0, 1, 1, seed));
            match epoch(seed, &clock, "gate-log fork", verify(backend, model, kind)) {
                (Ended::Finished, Some(Ok(()))) => {}
                (Ended::Finished, Some(Err(error))) => {
                    failures.push(format!("{} fork ({kind:?}): {error}", backend.name))
                }
                (ended, _) => {
                    failures.push(format!("{} fork ({kind:?}) ended {ended:?}", backend.name))
                }
            }
        }
    }
    failures
}
