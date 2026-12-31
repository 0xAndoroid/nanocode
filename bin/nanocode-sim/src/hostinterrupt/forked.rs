use std::sync::Arc;

use nanocode::{
    Agent, ForkRequest, Nanocode, NanocodeError, PromptRequest, TurnResult,
    durability::SessionStore,
};
use nanocode_agent_host::GateLogs;
use nanocode_gatelog::{
    JOURNAL_CELLS_SESSION_PREFIX, STORED_CELLS_SESSION_PREFIX, Session, SqlGates,
};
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
    if !matches!(runtime.delete_session(&id).await, Err(NanocodeError::InvalidRequest(message)) if message.ends_with("is open"))
    {
        return Err("deleting an open fork did not report it as open".to_owned());
    }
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
    restarted(backend, &gates, &model, parent.session_id(), &id).await
}

async fn restarted(
    backend: &Backend,
    gates: &SharedGates,
    model: &Arc<Model>,
    parent: &str,
    id: &str,
) -> Result<(), String> {
    let (store, logs) = open(backend, gates)?;
    let listed = store.list().await.map_err(|error| error.to_string())?;
    if !listed.iter().any(|summary| summary.record.session_id == id) {
        return Err("the restarted host did not list the fork".into());
    }
    let runtime = memory::gated_runtime(backend, model, store.clone(), Arc::clone(logs.facts()))?;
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
    reopened
        .shutdown()
        .await
        .map_err(|error| error.to_string())?;
    let kept = Session::new(format!("{STORED_CELLS_SESSION_PREFIX}{id}-kept"));
    let removed = write_cells(gates, id, &kept).await?;
    deleted(&runtime, gates, &store, id).await?;
    check_cells(gates, &kept, &removed).await?;
    let (parent, _) = runtime
        .open_session(parent)
        .await
        .map_err(|error| format!("open parent after deletion: {error}"))?;
    if runtime
        .durable_prompt(&parent, PARENT)
        .await
        .map_err(|error| error.to_string())?
        .is_none()
    {
        return Err("deleting the fork lost its parent's prompt".to_owned());
    }
    let (cold, _) = open(backend, gates)?;
    if cold
        .summary(id)
        .await
        .map_err(|error| error.to_string())?
        .is_some()
    {
        return Err("a fresh store read the deleted fork".to_owned());
    }
    runtime.shutdown().await.map_err(|error| error.to_string())
}

async fn write_cells(
    gates: &SharedGates,
    id: &str,
    kept: &Session,
) -> Result<Vec<Session>, String> {
    let gone = vec![
        Session::new(id),
        Session::new(format!("{STORED_CELLS_SESSION_PREFIX}{id}")),
        Session::new(format!("{STORED_CELLS_SESSION_PREFIX}{id}\0{}\0{TOKEN}", 0)),
        Session::new(format!("{JOURNAL_CELLS_SESSION_PREFIX}{}\0{}\0{id}", 0, 0)),
    ];
    let rows = gone
        .iter()
        .chain(std::iter::once(kept))
        .map(|session| (session, b"cell".as_slice()))
        .collect::<Vec<_>>();
    gates
        .put_cells_many(&rows)
        .await
        .map_err(|error| error.to_string())?;
    Ok(gone)
}

const TOKEN: &str = "8ba9ef12300000000000000000000000";

async fn check_cells(gates: &SharedGates, kept: &Session, gone: &[Session]) -> Result<(), String> {
    for session in gone {
        if gates
            .cells(session)
            .await
            .map_err(|error| error.to_string())?
            .is_some()
        {
            return Err("deleting the fork left a cell row".to_owned());
        }
    }
    if gates
        .cells(kept)
        .await
        .map_err(|error| error.to_string())?
        .as_deref()
        != Some(b"cell")
    {
        return Err("deleting the fork removed another session's cell row".to_owned());
    }
    Ok(())
}

async fn deleted(
    runtime: &Nanocode,
    gates: &SharedGates,
    store: &SessionStore,
    id: &str,
) -> Result<(), String> {
    if !runtime
        .delete_session(id)
        .await
        .map_err(|error| format!("delete the fork: {error}"))?
    {
        return Err("delete did not find the fork".into());
    }
    if store
        .summary(id)
        .await
        .map_err(|error| error.to_string())?
        .is_some()
        || store
            .list()
            .await
            .map_err(|error| error.to_string())?
            .iter()
            .any(|entry| entry.record.session_id == id)
        || !matches!(runtime.open_session(id).await, Err(NanocodeError::InvalidRequest(message)) if message.contains("unknown session"))
    {
        return Err("the warm runtime still found the deleted fork".to_owned());
    }
    if runtime
        .delete_session(id)
        .await
        .map_err(|error| error.to_string())?
    {
        return Err("a second deletion found the fork again".to_owned());
    }
    let replacement = gates
        .claim(&Session::new("replacement-slot"))
        .await
        .map_err(|error| error.to_string())?;
    if replacement.last != 0 {
        return Err(format!(
            "a reused slot contained {} old gates",
            replacement.last
        ));
    }
    Ok(())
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
