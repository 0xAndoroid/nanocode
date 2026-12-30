use super::*;
use crate::cold_resume_wire::MeteredGates;
use nanocode_gatelog::{AtRisk, Fault, MemoryGates, Status};
use nanocode_gates::{GateConfig, GateFacts, Policy};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    Intent,
    Output,
    Prompt,
    RefusedTwice,
    RefusedPrompt,
    LostReply,
}

const fn policy(at_risk: AtRisk) -> Policy {
    Policy {
        codec: nanocode_gatelog::Codec::Plain,
        at_risk,
        seen: nanocode_gates::Window::Turns(2),
        thinking: nanocode_gatelog::ThinkingRetention::Session,
    }
}

async fn prompt(agent: &nanocode::Agent, id: &str) -> Result<(), String> {
    let result = agent
        .prompt(PromptRequest::new("look up the balance").request_id(id))
        .await
        .map_err(|e| e.to_string())?
        .result()
        .await
        .map_err(|e| e.to_string())?;
    if result.final_message != "done" {
        return Err(format!("{id} ended with {:?}", result.final_message));
    }
    Ok(())
}

async fn run(backend: Backend, failure: Failure) -> Result<u64, String> {
    let gates = MeteredGates::paced(MemoryGates::new(), Duration::ZERO);
    let facts = Arc::new(GateFacts::new(GateConfig {
        store: Arc::clone(&gates) as nanocode_gates::SharedGates,
        policy: policy(if failure == Failure::Output {
            AtRisk { max: Some(0) }
        } else {
            AtRisk::DISABLED
        }),
        extract: Arc::new(nanocode::claude::durability::ClaudeExtract::new(Vec::new())),
        tools: Arc::new(HoldEffects),
        workspace: None,
    }));
    let store = nanocode::session_store(nanocode_gates::GateStateStore::new(Arc::clone(&facts)))
        .map_err(|e| e.to_string())?;
    let wire = Arc::new(Wire {
        acknowledge: matches!(failure, Failure::Prompt | Failure::RefusedPrompt),
        ..Wire::default()
    });
    let rt = runtime(
        backend,
        &wire,
        store,
        None,
        false,
        false,
        None,
        Some(Arc::clone(&facts)),
    )?;
    let agent = open(&rt, backend, true, false, None).await?;
    if backend == Backend::Claude || failure == Failure::Prompt {
        prompt(&agent, FIRST_REQUEST).await?;
    }
    wire.plan(&[true, false]);
    wire.released.store(true, Ordering::Release);
    match failure {
        Failure::RefusedTwice => {
            gates.refuse_next_append();
            gates.fault_next(Fault::Before);
        }
        Failure::Intent | Failure::RefusedPrompt => gates.refuse_next_append(),
        Failure::Output | Failure::Prompt => gates.fault_next(Fault::Before),
        Failure::LostReply => gates.fault_next(Fault::After),
    }
    let result = prompt(&agent, NEXT_REQUEST).await;
    if failure == Failure::RefusedTwice {
        if result.is_ok()
            || wire.dispatches.load(Ordering::Acquire) != 0
            || !facts
                .log(SESSION)
                .unanswered()
                .await
                .map_err(|e| e.to_string())?
        {
            return Err(format!(
                "refused gate did not stop for reopen before dispatch: {result:?}"
            ));
        }
        rt.prepare_serial_turn_with_status(&agent, AGAIN_REQUEST)
            .await
            .map_err(|e| e.to_string())?;
        wire.plan(&[false]);
    } else {
        result?;
        if wire.dispatches.load(Ordering::Acquire) != 1 || wire.unkeyed.load(Ordering::Acquire) != 0
        {
            return Err("the recovered gate did not dispatch exactly once with a key".to_owned());
        }
        if closed(&facts, NEXT_REQUEST).await? != (1, 1) {
            return Err("the recovered turn did not have one prompt and close".to_owned());
        }
    }
    prompt(&agent, AGAIN_REQUEST).await?;
    agent.shutdown().await.map_err(|e| e.to_string())?;
    settled_gated(&facts, "after retry").await?;
    Ok(wire.calls.load(Ordering::Acquire))
}

async fn cancelled(backend: Backend, fault: Fault, media: &Media) -> Result<u64, String> {
    let (store, facts) = media.open(Store::FactsGated).await?;
    let wire = Arc::new(Wire::default());
    let rt = runtime(backend, &wire, store, None, false, false, None, facts)?;
    let agent = open(&rt, backend, true, false, None).await?;
    wire.plan(&[true]);
    let turn = agent
        .prompt(PromptRequest::new("hold").request_id(FIRST_REQUEST))
        .await
        .map_err(|e| e.to_string())?;
    while !wire.entered.load(Ordering::Acquire) {
        nanocode_platform::sleep(POLL).await;
    }
    media.gates.fault_next(fault);
    turn.cancel().await.map_err(|e| e.to_string())?;
    if !matches!(
        turn.result().await,
        Err(nanocode::NanocodeError::TurnCancelled)
    ) {
        return Err("a cancelled turn failed to settle".to_owned());
    }
    cancelled_gate(&*media.gates, &[Status::Unknown]).await?;
    prompt(&agent, NEXT_REQUEST).await?;
    if wire.dispatches.load(Ordering::Acquire) != 1 {
        return Err("a dispatched call was replayed after cancellation".to_owned());
    }
    agent.shutdown().await.map_err(|e| e.to_string())?;
    Ok(wire.calls.load(Ordering::Acquire))
}

async fn unanswered() -> Result<(), String> {
    use crate::antigravitydurable::losing::Losing;
    use nanocode_gatelog::{ID_BYTES, InputClass, Session};
    use nanocode_gates::{GateSession, GatesError};

    let store = Arc::new(Losing::default());
    let mut writer = GateSession::open(
        store.clone(),
        Session::new(SESSION),
        policy(AtRisk::DISABLED),
    )
    .await
    .map_err(|e| e.to_string())?;
    let id = [1; ID_BYTES];
    writer
        .input(InputClass::Prompt, id, b"hold")
        .map_err(|e| e.to_string())?;
    store.lose_next(true);
    if !matches!(writer.ack().await, Err(GatesError::Store(_))) {
        return Err("the lost acknowledgement did not leave an unanswered gate".into());
    }
    let committed = writer.flush().await.map_err(|e| e.to_string())?;
    if committed.acked != [id] || committed.head.last != 1 {
        return Err("the unanswered gate was not recovered at its original sequence".into());
    }
    Ok(())
}

pub(super) fn check(seed: u64) -> Result<u64, String> {
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    match epoch(seed, &clock, "unanswered gate", unanswered()) {
        (Ended::Finished, Some(result)) => result?,
        (ended, _) => return Err(format!("unanswered gate ended {ended:?}")),
    }
    let mut total = 0;
    for backend in [Backend::Gemini, Backend::Claude, Backend::Codex] {
        for failure in [
            Failure::Intent,
            Failure::Output,
            Failure::Prompt,
            Failure::LostReply,
            Failure::RefusedTwice,
            Failure::RefusedPrompt,
        ] {
            let clock = Clock::new();
            crate::host::enter(seed, &clock);
            let label = format!("gate retry {backend:?} {failure:?}");
            match epoch(seed, &clock, &label, run(backend, failure)) {
                (Ended::Finished, Some(Ok(calls))) => total += calls,
                (ended, result) => return Err(format!("{label}: {ended:?} {result:?}")),
            }
        }
        for fault in [Fault::Before, Fault::After] {
            let clock = Clock::new();
            crate::host::enter(seed, &clock);
            let media = Media::new(seed, &clock, backend);
            let label = format!("cancel gate {backend:?} {fault:?}");
            match epoch(seed, &clock, &label, cancelled(backend, fault, &media)) {
                (Ended::Finished, Some(Ok(calls))) => total += calls,
                (ended, result) => return Err(format!("{label}: {ended:?} {result:?}")),
            }
        }
    }
    Ok(total)
}
