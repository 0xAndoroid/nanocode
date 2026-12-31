mod stage;

use std::{process::ExitCode, sync::Arc, time::Duration};

use nanocode::CodeModeExecutors;
use nanocode_agent::gate_log_sim::Mutation as GateLog;
use nanocode_agent_core::backend::sim::Mutation as Agent;
use nanocode_agent_host::sim::Mutation as AgentHost;
use nanocode_code_mode::{
    ToolContext,
    embedded::{CodeModeHostError, HostFuture},
    remote::{
        RemoteCatalog, RemoteClient, RemoteDelivery, RemoteFrame, RemoteLink, RemoteOperation,
        RemoteTransport,
    },
    sim::Mutation as CodeMode,
};
use nanocode_embed::embedded::{CompactionTicket, Error, HandEnded, HandRefusal, Session};
use nanocode_embed::sim::Mutation as Embed;
use nanocode_sync::{FutureExt, Slot, mpsc};
use nanocode_tool_host::sim::Mutation as ToolHost;
use nanocode_tool_runtime::remote::sim::Mutation as ToolRuntime;
use stage::{
    Call, Checked, Ending, Harness, Held, Kit, Machine, Move, REFUSED, Served, Shape, Stage,
    WITHIN, prompt, require, same_prompt, same_request,
};

const ONE: &str = "hand-one";
const TWO: &str = "hand-two";
const THREE: &str = "hand-three";
const LOSSES: usize = 8;
const SPENT: Duration = Duration::from_millis(200);
const KEPT: Duration = Duration::from_secs(60);

#[derive(Clone, Copy)]
enum Broken {
    CodeMode(CodeMode),
    ToolHost(ToolHost),
    ToolRuntime(ToolRuntime),
    Embed(Embed),
    AgentHost(AgentHost),
    Agent(Agent),
    GateLog(GateLog),
}

const MUTATIONS: &[(&str, &[Broken])] = &[
    (
        "hand_facts_from_host",
        &[
            Broken::CodeMode(CodeMode::HandFactsFromHost),
            Broken::ToolHost(ToolHost::InstallWithoutHandFacts),
        ],
    ),
    (
        "install_without_hand_facts",
        &[Broken::ToolHost(ToolHost::InstallWithoutHandFacts)],
    ),
    (
        "detach_clears_binding",
        &[Broken::CodeMode(CodeMode::DetachClearsBinding)],
    ),
    (
        "detach_leaves_running",
        &[Broken::CodeMode(CodeMode::DetachLeavesRunning)],
    ),
    (
        "session_end_unconfirmed",
        &[Broken::CodeMode(CodeMode::SessionEndUnconfirmed)],
    ),
    (
        "fork_reaches_new_hand",
        &[Broken::CodeMode(CodeMode::ForkReachesNewHand)],
    ),
    (
        "foreground_pin_kept",
        &[Broken::CodeMode(CodeMode::ForegroundPinKept)],
    ),
    (
        "attach_ignores_place",
        &[Broken::CodeMode(CodeMode::AttachIgnoresPlace)],
    ),
    (
        "attach_keeps_facts",
        &[Broken::CodeMode(CodeMode::AttachKeepsFacts)],
    ),
    (
        "attach_announced",
        &[Broken::ToolRuntime(ToolRuntime::AttachAnnounced)],
    ),
    (
        "open_fork_ignored",
        &[Broken::Embed(Embed::OpenForkIgnored)],
    ),
    (
        "foreground_owner_kept",
        &[Broken::Embed(Embed::ForegroundOwnerKept)],
    ),
    (
        "start_without_hand",
        &[Broken::Embed(Embed::StartWithoutHand)],
    ),
    (
        "start_names_no_hand",
        &[Broken::Embed(Embed::StartNamesNoHand)],
    ),
    (
        "lost_hand_unnamed",
        &[Broken::Embed(Embed::LostHandUnnamed)],
    ),
    (
        "launch_tier_after_start",
        &[Broken::Embed(Embed::LaunchTierAfterStart)],
    ),
    (
        "ended_hand_connected",
        &[Broken::CodeMode(CodeMode::EndedHandConnected)],
    ),
    (
        "ended_only_by_failure",
        &[Broken::ToolRuntime(ToolRuntime::EndedOnlyByFailure)],
    ),
    (
        "ended_only_by_disconnect",
        &[Broken::ToolRuntime(ToolRuntime::EndedOnlyByDisconnect)],
    ),
    (
        "first_listener_kept",
        &[Broken::AgentHost(AgentHost::FirstListenerKept)],
    ),
    (
        "notice_worker_exits_on_stopped",
        &[Broken::AgentHost(AgentHost::NoticeWorkerExitsOnStopped)],
    ),
    (
        "reopen_ends_session",
        &[Broken::Agent(Agent::ReopenEndsSession)],
    ),
    (
        "stopped_agent_unhealed",
        &[Broken::GateLog(GateLog::StoppedAgentUnhealed)],
    ),
    (
        "retire_replies_early",
        &[Broken::CodeMode(CodeMode::RetireRepliesEarly)],
    ),
];

pub fn names() -> String {
    MUTATIONS
        .iter()
        .map(|(name, _)| *name)
        .collect::<Vec<_>>()
        .join("|")
}

fn apply(broken: &[Broken]) {
    nanocode_code_mode::sim::mutate(CodeMode::None);
    nanocode_tool_host::sim::mutate(ToolHost::None);
    nanocode_tool_runtime::remote::sim::mutate(ToolRuntime::None);
    nanocode_embed::sim::mutate(Embed::None);
    nanocode_agent_host::sim::mutate(AgentHost::None);
    nanocode_agent_core::backend::sim::mutate(Agent::None);
    nanocode_agent::gate_log_sim::mutate(GateLog::None);
    for broken in broken {
        match broken {
            Broken::CodeMode(mutation) => nanocode_code_mode::sim::mutate(*mutation),
            Broken::ToolHost(mutation) => nanocode_tool_host::sim::mutate(*mutation),
            Broken::ToolRuntime(mutation) => {
                nanocode_tool_runtime::remote::sim::mutate(*mutation);
            }
            Broken::Embed(mutation) => nanocode_embed::sim::mutate(*mutation),
            Broken::AgentHost(mutation) => nanocode_agent_host::sim::mutate(*mutation),
            Broken::Agent(mutation) => nanocode_agent_core::backend::sim::mutate(*mutation),
            Broken::GateLog(mutation) => nanocode_agent::gate_log_sim::mutate(*mutation),
        }
    }
}

async fn installed_after_a_lost_hand(harness: Harness) -> Checked {
    let stage = Stage::new(harness, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let hand = machine.serve(ONE).await?;
    let mut session = stage.open(&hand, None).await?;
    stage.turn(&mut session, "first").await?;
    stage.turn(&mut session, "second").await?;
    let live = prompt(harness, &stage.last())?;
    let summary = stage.hold_next(Move::Summary);
    let ticket = session
        .begin_compaction(None)
        .await
        .map_err(|error| format!("begin a compaction: {error}"))?
        .ok_or("a session with a turn had nothing to compact")?;
    summary.asked().await;
    if harness != Harness::Pi {
        require(prompt(harness, &stage.last())? == live, || {
            "the summary request has another prompt than the live one".to_owned()
        })?;
    }
    hand.lose(&session).await?;
    summary.release();
    let receipt = ticket.receipt().await;
    require(receipt.installed().is_some(), || {
        format!("the summary settled {}", receipt.status())
    })?;
    let id = session.id().to_owned();
    stage.close(session).await?;
    let hand = machine.serve(ONE).await?;
    let mut session = stage.open(&hand, Some(id)).await?;
    stage.turn(&mut session, "third").await?;
    let stored = prompt(harness, &stage.last())?;
    stage.close(session).await?;
    same_prompt("an install without a connected hand", &stored, &live)
}

async fn launch_tier_reaches_the_first_handshake() -> Checked {
    let stage = Stage::new(Harness::Codex, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let hand = machine.serve(ONE).await?;
    nanocode_backend_codex::sim::forget_preconnect();
    let session = stage.open_on_plan(&hand, "fast").await?;
    let hint = stage.first_handshake_hint()?;
    stage.close(session).await?;
    let expected = "model=gpt-6.3-astra;tier=priority";
    require(hint.as_deref() == Some(expected), || {
        format!(
            "a plan session opened with fast would send x-codex-routing-hint {hint:?} on its first handshake, the official client sends {expected:?}"
        )
    })
}

async fn control(stage: &Stage, session: &mut Session, machine: &Machine) -> Checked {
    let marker = machine.marker();
    for call in stage.calls(&marker) {
        let name = call.0;
        stage.next(Move::Call(call));
        stage.turn(session, "control").await?;
        require(marker.exists(), || {
            format!(
                "`{name}` did not run on the connected hand: {}",
                stage.answer()
            )
        })?;
        std::fs::remove_file(&marker).map_err(|error| error.to_string())?;
    }
    Ok(())
}

async fn fork_refuses(stage: &Stage, session: &mut Session, machine: &Machine) -> Checked {
    let marker = machine.marker();
    let disabled = nanocode_tool_host::runtime::ToolRuntime::EXECUTION_DISABLED;
    for call in stage.calls(&marker) {
        let (name, before) = (call.0, stage.last().matches(disabled).count());
        stage.next(Move::Call(call));
        stage.turn(session, "refused").await?;
        untouched(&marker, name)?;
        require(stage.last().matches(disabled).count() == before + 1, || {
            format!(
                "the transient fork did not refuse `{name}`: {}",
                stage.answer()
            )
        })?;
    }
    Ok(())
}

fn untouched(marker: &std::path::Path, name: &str) -> Checked {
    require(!marker.exists(), || {
        format!("`{name}` ran despite the execution restriction")
    })
}

async fn late(
    session: &Session,
    session_id: &str,
    hand: &str,
    call: Call,
    machine: &Machine,
) -> Checked {
    let executors = nanocode_embed::sim::executors(session);
    let output = nested(&executors, session_id, hand, call.clone()).await;
    untouched(&machine.marker(), call.0)?;
    require(output.contains(REFUSED), || {
        format!("a late nested `{}` was not refused: {output}", call.0)
    })
}

async fn nested(
    executors: &CodeModeExecutors,
    session_id: &str,
    hand: &str,
    (name, input): Call,
) -> String {
    let context = ToolContext::new("model", session_id, "late", &[], 1000);
    let output = executors.calls().call(hand, name, input, context).await;
    format!("{:?}", output.output)
}

async fn start_refused(stage: &Stage, session: &mut Session) -> Checked {
    let sent = stage.sent();
    let started = session
        .start("Go on.".to_owned(), "without-a-hand".to_owned(), None, None)
        .await;
    match started {
        Err(Error::NoHand) => require(stage.sent() == sent, || {
            "a refused start sent a request".to_owned()
        }),
        Err(error) => Err(format!("a start without a hand failed with {error}")),
        Ok(_) => Err("a start without a hand ran".to_owned()),
    }
}

async fn no_tool_on_the_brain(harness: Harness, shape: Shape) -> Checked {
    let stage = Stage::new(harness, shape)?;
    let machine = Machine::new("machine")?;
    let hand = machine.serve(ONE).await?;
    let mut session = stage.open(&hand, None).await?;
    control(&stage, &mut session, &machine).await?;
    detach(&mut session).await?;
    start_refused(&stage, &mut session).await?;
    let mut fork = fork(&mut session).await?;
    fork_refuses(&stage, &mut fork, &machine).await?;
    for call in stage.calls(&machine.marker()) {
        late(&fork, fork.id(), ONE, call.clone(), &machine).await?;
        late(&session, session.id(), ONE, call, &machine).await?;
    }
    stage.close(fork).await?;
    stage.close(session).await
}

async fn no_tool_after_a_loss(harness: Harness, shape: Shape) -> Checked {
    let stage = Stage::new(harness, shape)?;
    let machine = Machine::new("machine")?;
    let hand = machine.serve(ONE).await?;
    let mut session = stage.open(&hand, None).await?;
    stage.turn(&mut session, "first").await?;
    let calls = stage.calls(&machine.marker());
    let mut held = None;
    for call in calls.clone() {
        match held {
            None => held = Some(stage.hold_next(Move::Call(call))),
            Some(_) => stage.next(Move::Call(call)),
        }
    }
    let held = held.ok_or("no calls to make")?;
    let turn = session
        .start("Go on.".to_owned(), "lost".to_owned(), None, None)
        .await
        .map_err(|error| format!("start: {error}"))?;
    held.asked().await;
    hand.lose(&session).await?;
    held.release();
    turn.result()
        .await
        .map_err(|error| format!("the turn that lost its hand: {error}"))?;
    untouched(&machine.marker(), calls[0].0)?;
    require(stage.refusals() == calls.len(), || {
        format!(
            "{} of {} calls were refused after the hand was lost: {}",
            stage.refusals(),
            calls.len(),
            stage.answer()
        )
    })?;
    start_refused(&stage, &mut session).await?;
    let hand = machine.serve(TWO).await?;
    attach(&mut session, &hand).await?;
    control(&stage, &mut session, &machine).await?;
    stage.close(session).await
}

async fn forks_cannot_reach_either_hand(harness: Harness) -> Checked {
    let stage = Stage::new(harness, Shape::Direct)?;
    let machine = Machine::new("machine")?;
    let hand = machine.serve(ONE).await?;
    let mut session = stage.open(&hand, None).await?;
    stage.turn(&mut session, "first").await?;
    let with_hand = fork(&mut session).await?;
    refused(session.detach_hand().await, HandRefusal::ForkOpen)?;
    let executors = nanocode_embed::sim::executors(&session);
    let inherit = |fork: &Session| {
        let child = format!("{}-child", fork.id());
        executors.inherit_pin(&child, fork.id());
        child
    };
    let first_child = inherit(&with_hand);
    for id in [with_hand.id(), &first_child] {
        for call in stage.calls(&machine.marker()) {
            late(&session, id, ONE, call, &machine).await?;
        }
    }
    stage.close(with_hand).await?;
    detach(&mut session).await?;
    let without = fork(&mut session).await?;
    let second = machine.serve(TWO).await?;
    refused(
        session.attach_hand(second.link()).await,
        HandRefusal::ForkOpen,
    )?;
    let second_child = inherit(&without);
    stage.close(without).await?;
    attach(&mut session, &second).await?;
    refused(
        session.attach_hand(second.link()).await,
        HandRefusal::Connected,
    )?;
    for child in [first_child, second_child] {
        for call in stage.calls(&machine.marker()) {
            late(&session, &child, TWO, call, &machine).await?;
        }
        executors.forget(&child);
    }
    control(&stage, &mut session, &machine).await?;
    stage.close(session).await
}

async fn ticket_over_three_hands(harness: Harness) -> Checked {
    let stage = Stage::new(harness, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let mut session = stage.open(&machine.serve(ONE).await?, None).await?;
    stage.turn(&mut session, "first").await?;
    stage.turn(&mut session, "second").await?;
    let live = stage.last();
    let (ticket, summary) = compacting(&stage, &session).await?;
    detach(&mut session).await?;
    attach(&mut session, &machine.serve(TWO).await?).await?;
    stage.turn(&mut session, "third").await?;
    same_request(harness, "the summary request", &summary.body(), &live)?;
    detach(&mut session).await?;
    summary.release();
    let receipt = ticket.receipt().await;
    require(receipt.installed().is_some(), || {
        format!("the summary settled {}", receipt.status())
    })?;
    let last = session.last_compaction().map_err(|e| e.to_string())?;
    require(last.is_some(), || "no install is recorded".to_owned())?;
    attach(&mut session, &machine.serve(THREE).await?).await?;
    let sent = stage.sent();
    stage.turn(&mut session, "fourth").await?;
    require(stage.sent() == sent + 1, || {
        "the turn after the install compacted again".to_owned()
    })?;
    same_prompt(
        "an install between hands",
        &prompt(harness, &stage.last())?,
        &prompt(harness, &live)?,
    )?;
    stage.close(session).await
}

async fn compacting_between_hands(harness: Harness) -> Checked {
    let stage = Stage::new(harness, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let mut session = stage.open(&machine.serve(ONE).await?, None).await?;
    stage.turn(&mut session, "first").await?;
    stage.turn(&mut session, "second").await?;
    let live = stage.last();
    require(live.contains("stub"), || {
        "the live request names no MCP server".to_owned()
    })?;
    detach(&mut session).await?;
    let (ticket, summary) = compacting(&stage, &session).await?;
    same_request(harness, "the summary request", &summary.body(), &live)?;
    summary.release();
    let receipt = ticket.receipt().await;
    require(receipt.installed().is_some(), || {
        format!("the summary settled {}", receipt.status())
    })?;
    let fork = fork(&mut session).await?;
    let mut fork = fork;
    stage.turn(&mut fork, "kept warm").await?;
    let kept = prompt(harness, &stage.last())?;
    stage.close(fork).await?;
    let live = prompt(harness, &live)?;
    same_prompt("a fork between hands", &kept, &live)?;
    attach(&mut session, &machine.serve(TWO).await?).await?;
    stage.turn(&mut session, "third").await?;
    same_prompt(
        "an install between hands",
        &prompt(harness, &stage.last())?,
        &live,
    )?;
    stage.close(session).await
}

async fn gated_on_the_second_hand(harness: Harness) -> Checked {
    let stage = Stage::new(harness, Shape::Direct)?;
    let machine = Machine::new("machine")?;
    let resuming = Kit {
        reconnect_within: Some(Duration::from_secs(60)),
        ..Kit::default()
    };
    let hand = machine.serve_with(ONE, resuming).await?;
    let mut session = stage.open(&hand, None).await?;
    if harness == Harness::Pi {
        stage.gated(&mut session).await?;
        detach(&mut session).await?;
        attach(&mut session, &machine.serve(TWO).await?).await?;
        stage.gated(&mut session).await?;
        return stage.close(session).await;
    }
    let marker = machine.marker();
    let started = |then: &str| format!("true; echo $$ > {}; {then}", marker.display());
    stage.next(Move::Call(stage.running(&started("sleep 100"))));
    stage.gated(&mut session).await?;
    let process = pid(&marker)?;
    require(running(&process)?.is_some(), || {
        format!("the command ended before the detach: {}", stage.answer())
    })?;
    detach(&mut session).await?;
    ended(&process).await?;
    let mut fork = fork(&mut session).await?;
    stage.gated(&mut fork).await?;
    let receipts = fork.drain_foreground().await;
    stage.close(fork).await?;
    let receipts = receipts.map_err(|error| format!("drain a fork: {error}"))?;
    require(receipts.is_empty(), || {
        format!("a fork without a hand settled {} calls", receipts.len())
    })?;
    attach(&mut session, &machine.serve(TWO).await?).await?;
    stage.next(Move::Call(
        stage.running(&started("sleep 6; echo from-two")),
    ));
    stage.gated(&mut session).await?;
    let process = pid(&marker)?;
    ended(&process).await?;
    let receipts = session
        .drain_foreground()
        .await
        .map_err(|error| format!("drain on the second hand: {error}"))?;
    let outputs = receipts
        .iter()
        .map(|receipt| receipt.output.as_str())
        .collect::<Vec<_>>();
    require(
        matches!(outputs[..], [output] if output.contains("from-two")),
        || format!("the second hand's drain returned {outputs:?}"),
    )?;
    refused(session.detach_hand().await, HandRefusal::Drained)?;
    stage.close(session).await
}

async fn owner_survives_unresolved_install(harness: Harness) -> Checked {
    if harness == Harness::Pi {
        return Ok(());
    }
    let source = Arc::new(crate::antigravitydurable::losing::Losing::default());
    let stage = Stage::new(harness, Shape::Direct)?.with_source(source.clone());
    let machine = Machine::new("machine")?;
    let hand = machine.serve(ONE).await?;
    let mut session = stage.open(&hand, None).await?;
    stage.gated(&mut session).await?;
    let marker = machine.marker();
    stage.next(Move::Call(stage.running(&format!(
        "true; echo $$ > {}; sleep 6; echo carried",
        marker.display()
    ))));
    stage.gated(&mut session).await?;
    let process = pid(&marker)?;
    let (ticket, summary) = compacting(&stage, &session).await?;
    session
        .agent()
        .flush()
        .await
        .map_err(|error| error.to_string())?;
    source.lose_next(false);
    summary.release();
    let receipt = ticket.receipt().await;
    require(receipt.status() == "unresolved", || {
        format!("lost install settled {}", receipt.status())
    })?;
    stage::until("backend stopped", || session.agent().is_stopped()).await?;
    stage.gated(&mut session).await?;
    ended(&process).await?;
    let receipts = session
        .drain_foreground()
        .await
        .map_err(|error| format!("drain after reopen: {error}"))?;
    require(
        matches!(&receipts[..], [one] if one.output.contains("carried")),
        || {
            format!(
                "expected the original foreground receipt, got {}",
                receipts.len()
            )
        },
    )?;
    stage.close(session).await
}

async fn reopened_after_a_provider_failure(harness: Harness) -> Checked {
    if matches!(harness, Harness::Pi | Harness::Gemini) {
        return Ok(());
    }
    let stage = Stage::new(harness, Shape::Direct)?;
    let machine = Machine::new("machine")?;
    let mut session = stage.open(&machine.serve(ONE).await?, None).await?;
    stage.next(Move::Limited);
    let sent = stage.sent();
    let failed = stage.gated(&mut session).await;
    require(failed.is_err() && stage.sent() == sent + 1, || {
        format!("a rate-limited turn ended {failed:?}")
    })?;
    let id = session.id().to_owned();
    stage.close(session).await?;
    let mut session = stage.open(&machine.serve(TWO).await?, Some(id)).await?;
    let marker = machine.marker();
    let call = stage.hold_next(Move::Call(stage.running(&format!(
        "true; echo $$ > {}; sleep 6; echo reopened",
        marker.display()
    ))));
    let sent = stage.sent();
    let turn = stage
        .start_gated(&mut session)
        .await
        .map_err(|error| format!("start a gated turn: {error}"))?;
    call.asked().await;
    call.release();
    stage.settled(turn).await?;
    let named = stage
        .last()
        .matches(&format!("Hands connected: {TWO} "))
        .count();
    require(named == 1, || {
        format!("{TWO} is named {named} times after a provider failure")
    })?;
    require(marker.exists(), || {
        format!(
            "the command after a provider failure did not run: {}",
            stage.answer()
        )
    })?;
    require(stage.sent() == sent + 2, || {
        format!(
            "the turn after a provider failure sent {} requests",
            stage.sent() - sent
        )
    })?;
    ended(&pid(&marker)?).await?;
    let receipts = session
        .drain_foreground()
        .await
        .map_err(|error| format!("drain after a provider failure: {error}"))?;
    let outputs = receipts
        .iter()
        .map(|receipt| receipt.output.as_str())
        .collect::<Vec<_>>();
    require(
        matches!(outputs[..], [output] if output.contains("reopened")),
        || format!("the drain after a provider failure returned {outputs:?}"),
    )?;
    stage.close(session).await
}

fn pid(marker: &std::path::Path) -> Checked<String> {
    std::fs::read_to_string(marker).map_err(|error| format!("the command on the hand: {error}"))
}

fn running(process: &str) -> Checked<Option<String>> {
    std::process::Command::new("ps")
        .args(["-o", "stat=,etime=,args=", "-p", process.trim()])
        .output()
        .map(|listed| {
            let listed = String::from_utf8_lossy(&listed.stdout).trim().to_owned();
            (!listed.is_empty() && !listed.starts_with('Z')).then_some(listed)
        })
        .map_err(|error| format!("ps: {error}"))
}

async fn ended(process: &str) -> Checked {
    let started = std::time::Instant::now();
    while let Some(listed) = running(process)? {
        require(started.elapsed() < WITHIN, || {
            format!("the command still runs: {listed}")
        })?;
        nanocode_platform::sleep(Duration::from_millis(50)).await;
    }
    Ok(())
}

async fn another_place(harness: Harness) -> Checked {
    let stage = Stage::new(harness, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let mut session = stage.open(&machine.serve(ONE).await?, None).await?;
    stage.turn(&mut session, "first").await?;
    stage.turn(&mut session, "second").await?;
    let live = prompt(harness, &stage.last())?;
    detach(&mut session).await?;
    let other = Machine::new("other")?;
    let platform = Kit {
        platform: "otheros",
        ..Kit::default()
    };
    for hand in [
        other.serve(TWO).await?,
        machine.serve_with(TWO, platform).await?,
    ] {
        match session.attach_hand(hand.link()).await {
            Err(Error::HandChanged) => {}
            Err(error) => return Err(format!("another place was refused with {error}")),
            Ok(()) => return Err("a hand in another place was attached".to_owned()),
        }
        hand.unused().await?;
        start_refused(&stage, &mut session).await?;
    }
    let kit = Kit {
        hidden: &["Grep", "grep", "grep_search", "apply_patch"],
        shell: "othershell",
        version: "HandOS 8",
        ..Kit::default()
    };
    attach(&mut session, &machine.serve_with(THREE, kit).await?).await?;
    stage.turn(&mut session, "third").await?;
    let (ticket, summary) = compacting(&stage, &session).await?;
    summary.release();
    ticket.receipt().await;
    stage.turn(&mut session, "fourth").await?;
    let rendered = prompt(harness, &stage.last())?;
    require(rendered != live, || {
        "an install kept the tools of the hand before".to_owned()
    })?;
    stage.close(session).await?;
    let stage = Stage::new(harness, Shape::PythonOnly)?;
    let mut session = stage
        .open(&machine.serve_with(ONE, kit).await?, None)
        .await?;
    stage.turn(&mut session, "first").await?;
    same_prompt(
        "an install on another tool set",
        &rendered,
        &prompt(harness, &stage.last())?,
    )?;
    stage.close(session).await
}

async fn lost_while_attaching(harness: Harness) -> Checked {
    let stage = Stage::new(harness, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let mut session = stage.open(&machine.serve(ONE).await?, None).await?;
    stage.turn(&mut session, "first").await?;
    detach(&mut session).await?;
    detach(&mut session).await?;
    let gone = machine.serve(TWO).await?;
    let link = gone.link();
    gone.stop();
    match session.attach_hand(link).await {
        Err(Error::Host(_)) => {}
        Err(error) => return Err(format!("a lost hand was refused with {error}")),
        Ok(()) => return Err("a lost hand was attached".to_owned()),
    }
    let mut misnamed = machine.serve(TWO).await?.link();
    misnamed.name = THREE.to_owned();
    if session.attach_hand(misnamed).await.is_ok() {
        return Err("a hand with another name was attached".to_owned());
    }
    start_refused(&stage, &mut session).await?;
    let hand = machine.serve(TWO).await?;
    attach(&mut session, &hand).await?;
    hand.lose(&session).await?;
    start_refused(&stage, &mut session).await?;
    attach(&mut session, &machine.serve(THREE).await?).await?;
    control(&stage, &mut session, &machine).await?;
    stage.close(session).await
}

async fn lost_while_starting(harness: Harness) -> Checked {
    let stage = Stage::new(harness, Shape::Direct)?;
    let machine = Machine::new("machine")?;
    let mut session = stage.open(&machine.serve(ONE).await?, None).await?;
    stage.turn(&mut session, "first").await?;
    for _ in 0..LOSSES {
        detach(&mut session).await?;
        let hand = machine.serve(TWO).await?;
        attach(&mut session, &hand).await?;
        let sent = stage.sent();
        hand.stop();
        match stage.start_gated(&mut session).await {
            Err(Error::NoHand) => require(stage.sent() == sent, || {
                "a start that lost its hand sent a request".to_owned()
            })?,
            Err(error) => return Err(format!("a start that lost its hand failed with {error}")),
            Ok(turn) => {
                stage.settled(turn).await?;
                break;
            }
        }
    }
    stage.close(session).await
}

async fn stopped_backend_reopens_on_start(harness: Harness) -> Checked {
    let stage = Stage::new(harness, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let mut session = stage.open(&machine.serve(ONE).await?, None).await?;
    stage.turn(&mut session, "first").await?;
    nanocode_embed::sim::stop_backend(&session)
        .await
        .map_err(|error| format!("stop inner backend: {error}"))?;
    require(session.agent().is_stopped(), || {
        "stopped inner backend did not report is_stopped".to_owned()
    })?;
    let turn = session
        .start(
            "Do second.".to_owned(),
            format!("second-{}", nanocode_platform::uuid_v4()),
            None,
            Some("Keep checking.".to_owned()),
        )
        .await
        .map_err(|error| format!("start after stopped inner backend: {error}"))?;
    require(!session.agent().is_stopped(), || {
        "session remained stopped after start reopened it".to_owned()
    })?;
    turn.result()
        .await
        .map_err(|error| format!("turn after stopped inner backend: {error}"))?;
    let last = stage.last();
    let named = last.matches(&format!("Hands connected: {ONE} ")).count();
    require(named == 1, || {
        format!("{ONE} is named {named} times after reopening a stopped backend")
    })?;
    require(last.contains("Keep checking."), || {
        "instructions were dropped after reopening a stopped backend".to_owned()
    })?;
    stage.close(session).await
}

async fn named_once(harness: Harness) -> Checked {
    let stage = Stage::new(harness, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let mut session = stage.open(&machine.serve(ONE).await?, None).await?;
    for hand in [ONE, TWO, THREE] {
        if hand != ONE {
            let before = stage.told(&session).await?;
            detach(&mut session).await?;
            attach(&mut session, &machine.serve(hand).await?).await?;
            require(stage.told(&session).await? == before, || {
                "a detach or an attach wrote to the history".to_owned()
            })?;
        }
        for turn in ["one turn", "another turn"] {
            stage.turn(&mut session, turn).await?;
            let named = stage
                .last()
                .matches(&format!("Hands connected: {hand} "))
                .count();
            require(named == 1, || {
                format!("{hand} is named {named} times in {turn} after it was attached")
            })?;
            require(!stage.last().contains("status: Ready"), || {
                format!("the attach of {hand} was written to the history")
            })?;
        }
    }
    stage.close(session).await
}

async fn verdict(
    what: &str,
    ended: impl Future<Output = Option<HandEnded>>,
) -> Checked<Option<String>> {
    nanocode_platform::timeout(WITHIN, ended)
        .await
        .map(|ended| ended.map(|ended| ended.reason))
        .map_err(|_| format!("{what} left the end of its hand pending"))
}

fn ended_with(what: &str, verdict: Option<String>, reason: &str) -> Checked {
    require(verdict.as_deref() == Some(reason), || {
        format!("{what} ended its hand with {verdict:?}, not {reason:?}")
    })
}

fn let_go(what: &str, verdict: Option<String>) -> Checked {
    require(verdict.is_none(), || {
        format!("{what} reported a hand the engine ended: {verdict:?}")
    })
}

async fn relayed(
    stage: &Stage,
    machine: &Machine,
    reconnect_within: Option<Duration>,
) -> Checked<(Served, stage::Relay, Session)> {
    let kit = Kit {
        reconnect_within,
        ..Kit::default()
    };
    let mut hand = machine.serve_with(ONE, kit).await?;
    let relay = hand.relay().await?;
    let session = stage.open(&hand, None).await?;
    Ok((hand, relay, session))
}

async fn ended_after_a_spent_redial() -> Checked {
    let stage = Stage::new(Harness::Claude, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let (_hand, relay, session) = relayed(&stage, &machine, Some(SPENT)).await?;
    let ended = session.hand_ended();
    relay.shut();
    relay.end(Ending::Closed);
    ended_with(
        "a close by the peer",
        verdict("a close by the peer", ended).await?,
        nanocode_code_mode::remote::PEER_CLOSED,
    )?;
    stage.close(session).await
}

async fn asked_after_the_end() -> Checked {
    let stage = Stage::new(Harness::Claude, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let (_hand, relay, mut session) = relayed(&stage, &machine, None).await?;
    let ended = session.hand_ended();
    let delayed = session.hand_ended();
    relay.end(Ending::Closed);
    verdict("a close by the peer", ended).await?;
    let asked_late = session.hand_ended().now_or_never().flatten();
    ended_with(
        "a hand asked about after it ended",
        asked_late.map(|ended| ended.reason),
        nanocode_code_mode::remote::PEER_CLOSED,
    )?;
    detach(&mut session).await?;
    ended_with(
        "a peer close observed after detach",
        verdict("a peer close observed after detach", delayed).await?,
        nanocode_code_mode::remote::PEER_CLOSED,
    )?;
    stage.close(session).await
}

async fn ended_by_a_refused_redial() -> Checked {
    let stage = Stage::new(Harness::Claude, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let (_hand, relay, session) = relayed(&stage, &machine, Some(KEPT)).await?;
    let elsewhere = Machine::new("elsewhere")?;
    let other = elsewhere.serve(ONE).await?;
    let ended = session.hand_ended();
    relay.redirect(&other)?;
    relay.end(Ending::Reset);
    ended_with(
        "a refused redial",
        verdict("a refused redial", ended).await?,
        nanocode_tool_runtime::remote::IDENTITY_CHANGED,
    )?;
    stage.close(session).await
}

async fn ended_without_a_redial() -> Checked {
    let stage = Stage::new(Harness::Claude, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let (_hand, relay, session) = relayed(&stage, &machine, None).await?;
    let ended = session.hand_ended();
    relay.end(Ending::Closed);
    ended_with(
        "a hand without a redial",
        verdict("a hand without a redial", ended).await?,
        nanocode_code_mode::remote::PEER_CLOSED,
    )?;
    stage.close(session).await
}

async fn pending_across_a_redial() -> Checked {
    let stage = Stage::new(Harness::Claude, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let (hand, relay, mut session) = relayed(&stage, &machine, Some(KEPT)).await?;
    let mut ended = Box::pin(session.hand_ended());
    relay.shut();
    relay.end(Ending::Reset);
    hand.unused().await?;
    relay.open();
    control(&stage, &mut session, &machine).await?;
    require((&mut ended).now_or_never().is_none(), || {
        "a redial that succeeded ended the hand".to_owned()
    })?;
    detach(&mut session).await?;
    let_go(
        "a detach after a redial",
        verdict("a detach after a redial", ended).await?,
    )?;
    stage.close(session).await
}

async fn ended_by_the_session() -> Checked {
    let stage = Stage::new(Harness::Claude, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let mut session = stage.open(&machine.serve(ONE).await?, None).await?;
    let ended = session.hand_ended();
    detach(&mut session).await?;
    let_go("a detach", verdict("a detach", ended).await?)?;
    let_go(
        "a session without a hand",
        verdict("a session without a hand", session.hand_ended()).await?,
    )?;
    attach(&mut session, &machine.serve(TWO).await?).await?;
    let ended = session.hand_ended();
    stage.close(session).await?;
    let_go("a close", verdict("a close", ended).await?)
}

async fn ended_hand_after_hand() -> Checked {
    let stage = Stage::new(Harness::Claude, Shape::PythonOnly)?;
    let machine = Machine::new("machine")?;
    let mut session = stage.open(&machine.serve(ONE).await?, None).await?;
    let first = session.hand_ended();
    detach(&mut session).await?;
    let hand = machine.serve(ONE).await?;
    attach(&mut session, &hand).await?;
    let second = session.hand_ended();
    hand.lose(&session).await?;
    let lost = verdict("the loss of the second hand", second).await?;
    require(lost.is_some(), || {
        "the loss of the second hand was not reported".to_owned()
    })?;
    let_go(
        "the first hand, detached before the second was lost,",
        verdict("the first hand", first).await?,
    )?;
    stage.close(session).await
}

async fn detach(session: &mut Session) -> Checked {
    session
        .detach_hand()
        .await
        .map_err(|error| format!("detach: {error}"))?;
    require(!nanocode_embed::sim::hand_connected(session), || {
        "a detached hand is still connected".to_owned()
    })
}

async fn attach(session: &mut Session, hand: &Served) -> Checked {
    session
        .attach_hand(hand.link())
        .await
        .map_err(|error| format!("attach: {error}"))
}

async fn fork(session: &mut Session) -> Checked<Session> {
    session
        .fork_transient()
        .await
        .map_err(|error| format!("fork: {error}"))
}

fn refused(outcome: Result<(), Error>, expected: HandRefusal) -> Checked {
    match outcome {
        Err(Error::HandRefused(refusal)) if refusal == expected => Ok(()),
        Err(error) => Err(format!("expected {expected:?}, got {error}")),
        Ok(()) => Err(format!("expected {expected:?}, got no refusal")),
    }
}

async fn compacting(stage: &Stage, session: &Session) -> Checked<(CompactionTicket, Arc<Held>)> {
    let summary = stage.hold_next(Move::Summary);
    let ticket = session
        .begin_compaction(None)
        .await
        .map_err(|error| format!("begin a compaction: {error}"))?
        .ok_or("a session with turns had nothing to compact")?;
    summary.asked().await;
    Ok((ticket, summary))
}

async fn install_without_facts() -> Checked {
    let executors = nanocode_code_mode::remote::CodeModeExecutors::new();
    executors.select_prompt_hand("session", Some("absent"));
    let tools = nanocode::Tools::builder()
        .without_defaults()
        .code_mode_executors(executors)
        .build()
        .map_err(|error| error.to_string())?;
    let directory = std::env::temp_dir();
    let context = std::sync::Arc::new(nanocode_home::SessionContext::new(
        directory.clone(),
        nanocode_home::SessionSettings::default(),
        Vec::new(),
        nanocode_home::SessionShell::Disabled,
        None,
    ));
    let runtime = nanocode_tool_host::runtime::ToolRuntime::new_with_tools(
        directory,
        Vec::new(),
        &tools,
        context,
    );
    match runtime.compaction_model_specs("session", false).await {
        Err(_) => Ok(()),
        Ok(_) => Err("an install rendered a hand it knows nothing about".to_owned()),
    }
}

struct FlakyNoticeBackend {
    calls: std::sync::atomic::AtomicUsize,
    first_failed: Arc<nanocode_sync::Signal>,
}

impl nanocode_agent_core::backend::LifecycleBackend for FlakyNoticeBackend {
    fn harness_family(&self) -> nanocode_agent_core::HarnessFamily {
        nanocode_agent_core::HarnessFamily::Claude
    }

    fn capabilities(&self) -> nanocode_agent_core::Capabilities {
        let mut capabilities = nanocode_agent_core::Capabilities::NONE;
        capabilities.developer_messages = true;
        capabilities
    }

    fn submit(
        &self,
        _: nanocode_agent_core::backend::BackendPrompt,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<nanocode_agent_core::backend::BackendTurn>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "submit",
            })
        })
    }

    fn route(
        &self,
        _: nanocode_agent_core::backend::BackendPrompt,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<nanocode_agent_core::backend::BackendPromptRoute>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "route",
            })
        })
    }

    fn steer(
        &self,
        _: nanocode_agent_core::backend::BackendTurnKey,
        _: nanocode_agent_core::input::Prompt,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "steer",
            })
        })
    }

    fn cancel(
        &self,
        _: nanocode_agent_core::backend::BackendTurnKey,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_harness_model(
        &self,
        _: nanocode_agent_core::ModelSelection,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_thinking(
        &self,
        _: nanocode_agent_core::Thinking,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_fast_mode(
        &self,
        _: bool,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn compactions(
        &self,
    ) -> nanocode_agent_core::Result<Box<dyn nanocode_agent_core::compaction::Compactions>> {
        Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
            capability: "compaction",
        })
    }

    fn append_developer_message(
        &self,
        _: String,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<nanocode_agent_core::AgentSessionContext>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "developer_messages",
            })
        })
    }

    fn append_developer_notice(
        &self,
        _: String,
        _: Option<String>,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<bool>> {
        let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let first_failed = Arc::clone(&self.first_failed);
        Box::pin(async move {
            if call == 0 {
                first_failed.fire();
                return Err(
                    nanocode_agent_core::NanocodeError::execution_policy_with_disposition(
                        "durability",
                        nanocode_agent_core::ExecutionPolicyDisposition::Retry,
                        nanocode_agent_core::NanocodeError::InvalidRequest("blocked".into()),
                    ),
                );
            }
            Ok(true)
        })
    }

    fn context(
        &self,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<nanocode_agent_core::AgentSessionContext>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "context",
            })
        })
    }

    fn checkpoint(
        &self,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<nanocode_agent_core::SessionCheckpoint>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "checkpoint",
            })
        })
    }

    fn spawn(
        &self,
        _: nanocode_agent_core::SpawnOptions,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<(nanocode_agent_core::Agent, nanocode_agent_core::AgentEvents)>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "spawn",
            })
        })
    }

    fn fork(
        &self,
        _: nanocode_agent_core::ForkRequest,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<(nanocode_agent_core::Agent, nanocode_agent_core::AgentEvents)>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability { capability: "fork" })
        })
    }

    fn flush(
        &self,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn shutdown(
        &self,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }
}

async fn notice_worker_survives_retry_error() -> Checked {
    use nanocode_agent::configuration::HostServices as _;

    let cwd_path = std::env::temp_dir();
    let context = Arc::new(nanocode_home::SessionContext::new(
        cwd_path.clone(),
        nanocode_home::SessionSettings::default(),
        Vec::new(),
        nanocode_home::SessionShell::Disabled,
        None,
    ));
    let client =
        nanocode::ClaudeClient::messages_api("http://claude.sim", "sk-sim", WITHIN, WITHIN)
            .map_err(|error| format!("client: {error}"))?;
    let runtime = nanocode::Nanocode::builder(context)
        .without_default_backends()
        .claude(client)
        .build()
        .map_err(|error| format!("runtime: {error}"))?;
    let machine = Machine::new("notice-worker")?;
    let hand = machine.serve(ONE).await?;
    let link = hand.link();
    let runner = nanocode::Runner::connect(link.endpoint.as_str())
        .token(link.token.as_str())
        .replace()
        .call_timeout(link.call_timeout)
        .connect_within(link.connect_timeout);
    runtime
        .runner_pool()
        .connect(runner)
        .await
        .map_err(|error| format!("connect hand: {error}"))?;

    let first_failed = Arc::new(nanocode_sync::Signal::new());
    let backend = FlakyNoticeBackend {
        calls: std::sync::atomic::AtomicUsize::new(0),
        first_failed: Arc::clone(&first_failed),
    };
    let (agent_runtime, _events) = nanocode_agent_core::backend::BackendRuntime::new("notice-test");
    let agent = agent_runtime.bind(backend);
    runtime
        .host()
        .register(&agent, false)
        .await
        .map_err(|error| format!("register agent: {error}"))?;
    first_failed.wait().await;
    runtime
        .host()
        .name_runners(agent.session_id())
        .await
        .map_err(|error| format!("name_runners after retryable notice failure: {error}"))?;
    Ok(())
}

struct ReopenNoticeGen {
    stopped: std::sync::atomic::AtomicBool,
    gate: Slot<(Arc<nanocode_sync::Signal>, Arc<nanocode_sync::Signal>)>,
    notices: nanocode_sync::Atom<Vec<String>>,
    watch: Option<(String, Arc<nanocode_sync::Signal>)>,
}

impl ReopenNoticeGen {
    fn new(
        gate: Option<(Arc<nanocode_sync::Signal>, Arc<nanocode_sync::Signal>)>,
        watch: Option<(String, Arc<nanocode_sync::Signal>)>,
    ) -> Self {
        Self {
            stopped: std::sync::atomic::AtomicBool::new(false),
            gate: Slot::new(gate),
            notices: nanocode_sync::Atom::new(Vec::new()),
            watch,
        }
    }
}

struct ReopenNoticeBackend(Arc<ReopenNoticeGen>);

impl nanocode_agent_core::backend::LifecycleBackend for ReopenNoticeBackend {
    fn harness_family(&self) -> nanocode_agent_core::HarnessFamily {
        nanocode_agent_core::HarnessFamily::Claude
    }

    fn capabilities(&self) -> nanocode_agent_core::Capabilities {
        let mut capabilities = nanocode_agent_core::Capabilities::NONE;
        capabilities.developer_messages = true;
        capabilities
    }

    fn submit(
        &self,
        _: nanocode_agent_core::backend::BackendPrompt,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<nanocode_agent_core::backend::BackendTurn>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "submit",
            })
        })
    }

    fn route(
        &self,
        _: nanocode_agent_core::backend::BackendPrompt,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<nanocode_agent_core::backend::BackendPromptRoute>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "route",
            })
        })
    }

    fn steer(
        &self,
        _: nanocode_agent_core::backend::BackendTurnKey,
        _: nanocode_agent_core::input::Prompt,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "steer",
            })
        })
    }

    fn cancel(
        &self,
        _: nanocode_agent_core::backend::BackendTurnKey,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_harness_model(
        &self,
        _: nanocode_agent_core::ModelSelection,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_thinking(
        &self,
        _: nanocode_agent_core::Thinking,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_fast_mode(
        &self,
        _: bool,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn compactions(
        &self,
    ) -> nanocode_agent_core::Result<Box<dyn nanocode_agent_core::compaction::Compactions>> {
        Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
            capability: "compaction",
        })
    }

    fn append_developer_message(
        &self,
        _: String,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<nanocode_agent_core::AgentSessionContext>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "developer_messages",
            })
        })
    }

    fn append_developer_notice(
        &self,
        text: String,
        _: Option<String>,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<bool>> {
        let state = Arc::clone(&self.0);
        Box::pin(async move {
            if let Some((entered, release)) = state.gate.take() {
                entered.fire();
                release.wait().await;
            }
            if state.stopped.load(std::sync::atomic::Ordering::Acquire) {
                return Err(nanocode_agent_core::NanocodeError::AgentStopped);
            }
            state.notices.update(|list| list.push(text.clone()));
            if let Some((needle, signal)) = &state.watch
                && text.contains(needle)
            {
                signal.fire();
            }
            Ok(true)
        })
    }

    fn context(
        &self,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<nanocode_agent_core::AgentSessionContext>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "context",
            })
        })
    }

    fn checkpoint(
        &self,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<nanocode_agent_core::SessionCheckpoint>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "checkpoint",
            })
        })
    }

    fn spawn(
        &self,
        _: nanocode_agent_core::SpawnOptions,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<(nanocode_agent_core::Agent, nanocode_agent_core::AgentEvents)>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability {
                capability: "spawn",
            })
        })
    }

    fn fork(
        &self,
        _: nanocode_agent_core::ForkRequest,
    ) -> nanocode_agent_core::backend::BackendFuture<
        nanocode_agent_core::Result<(nanocode_agent_core::Agent, nanocode_agent_core::AgentEvents)>,
    > {
        Box::pin(async {
            Err(nanocode_agent_core::NanocodeError::UnsupportedCapability { capability: "fork" })
        })
    }

    fn flush(
        &self,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn shutdown(
        &self,
    ) -> nanocode_agent_core::backend::BackendFuture<nanocode_agent_core::Result<()>> {
        self.0
            .stopped
            .store(true, std::sync::atomic::Ordering::Release);
        Box::pin(async { Ok(()) })
    }

    fn is_stopped(&self) -> bool {
        self.0.stopped.load(std::sync::atomic::Ordering::Acquire)
    }
}

struct ReopenNoticeOwner {
    runtime: nanocode::Nanocode,
    generations: Vec<(Arc<ReopenNoticeGen>, bool)>,
    next: std::sync::atomic::AtomicUsize,
}

impl nanocode_agent_core::backend::AgentOwner for ReopenNoticeOwner {
    fn admit(&self) -> nanocode_agent_core::Result<()> {
        Ok(())
    }

    fn finish(&self) {}

    fn adopt(&self, _: usize, _: nanocode_agent_core::Agent) -> bool {
        true
    }

    fn release(&self, _: usize) {}

    fn reopen(
        &self,
        session_id: &str,
    ) -> Option<
        nanocode_agent_core::backend::BackendFuture<
            nanocode_agent_core::Result<(
                nanocode_agent_core::Agent,
                nanocode_agent_core::AgentEvents,
            )>,
        >,
    > {
        use nanocode_agent::configuration::HostServices as _;

        let index = self.next.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let (state, register_backend) = self.generations.get(index)?.clone();
        let runtime = self.runtime.clone();
        let session_id = session_id.to_owned();
        Some(Box::pin(async move {
            let (agent_runtime, events) =
                nanocode_agent_core::backend::BackendRuntime::new(session_id);
            let agent = agent_runtime.bind(ReopenNoticeBackend(state));
            if register_backend {
                runtime.host().register(&agent, false).await?;
            }
            Ok((agent, events))
        }))
    }
}

async fn notice_worker_survives_reopen() -> Checked {
    use nanocode_agent::configuration::HostServices as _;

    let cwd_path = std::env::temp_dir();
    let context = Arc::new(nanocode_home::SessionContext::new(
        cwd_path,
        nanocode_home::SessionSettings::default(),
        Vec::new(),
        nanocode_home::SessionShell::Disabled,
        None,
    ));
    let client =
        nanocode::ClaudeClient::messages_api("http://claude.sim", "sk-sim", WITHIN, WITHIN)
            .map_err(|error| format!("client: {error}"))?;
    let runtime = nanocode::Nanocode::builder(context)
        .without_default_backends()
        .claude(client)
        .build()
        .map_err(|error| format!("runtime: {error}"))?;
    let machine = Machine::new("notice-reopen")?;
    let hand_one = machine.serve(ONE).await?;
    let link_one = hand_one.link();
    let runner_one = nanocode::Runner::connect(link_one.endpoint.as_str())
        .token(link_one.token.as_str())
        .replace()
        .call_timeout(link_one.call_timeout)
        .connect_within(link_one.connect_timeout);
    runtime
        .runner_pool()
        .connect(runner_one)
        .await
        .map_err(|error| format!("connect first hand: {error}"))?;

    let b1_entered = Arc::new(nanocode_sync::Signal::new());
    let b1_release = Arc::new(nanocode_sync::Signal::new());
    let b1 = Arc::new(ReopenNoticeGen::new(
        Some((Arc::clone(&b1_entered), Arc::clone(&b1_release))),
        None,
    ));
    let b2 = Arc::new(ReopenNoticeGen::new(None, None));
    let two_noticed = Arc::new(nanocode_sync::Signal::new());
    let b3 = Arc::new(ReopenNoticeGen::new(
        None,
        Some((TWO.to_owned(), Arc::clone(&two_noticed))),
    ));
    let owner: Arc<dyn nanocode_agent_core::backend::AgentOwner> = Arc::new(ReopenNoticeOwner {
        runtime: runtime.clone(),
        generations: vec![(Arc::clone(&b2), true), (Arc::clone(&b3), false)],
        next: std::sync::atomic::AtomicUsize::new(0),
    });

    let (agent_runtime, _events) =
        nanocode_agent_core::backend::BackendRuntime::new("notice-reopen-test");
    let owned = nanocode_agent_core::backend::adopt(
        agent_runtime.bind(ReopenNoticeBackend(Arc::clone(&b1))),
        &owner,
    )
    .await
    .map_err(|error| format!("adopt agent: {error}"))?;
    runtime
        .host()
        .register(&owned, false)
        .await
        .map_err(|error| format!("register owned: {error}"))?;
    nanocode_platform::timeout(WITHIN, b1_entered.wait())
        .await
        .map_err(|_| "initial notice never entered B1".to_owned())?;

    owned
        .reopen()
        .await
        .map_err(|error| format!("reopen B1 -> B2: {error}"))?;
    require(
        b1.stopped.load(std::sync::atomic::Ordering::Acquire),
        || "reopen did not shut down B1".to_owned(),
    )?;

    let mut naming = Box::pin(runtime.host().name_runners(owned.session_id()));
    let early = std::future::poll_fn(|cx| match naming.as_mut().poll(cx) {
        std::task::Poll::Ready(outcome) => std::task::Poll::Ready(Some(outcome)),
        std::task::Poll::Pending => std::task::Poll::Ready(None),
    })
    .await;
    if let Some(outcome) = early {
        return Err(format!(
            "name_runners finished before B1 released: {outcome:?}"
        ));
    }
    b1_release.fire();
    nanocode_platform::timeout(WITHIN, naming)
        .await
        .map_err(|_| "name_runners timed out after B1 released".to_owned())?
        .map_err(|error| format!("name_runners failed after reopen race: {error}"))?;
    require(
        b2.notices.get().iter().any(|text| text.contains(ONE)),
        || format!("B2 missed runner notice for {ONE}: {:?}", b2.notices.get()),
    )?;

    b2.stopped.store(true, std::sync::atomic::Ordering::Release);
    let stopped_outcome = runtime.host().name_runners(owned.session_id()).await;
    require(
        matches!(
            stopped_outcome,
            Err(nanocode_agent_core::NanocodeError::AgentStopped)
        ),
        || format!("stopped B2 without heal returned {stopped_outcome:?}"),
    )?;

    owned
        .reopen()
        .await
        .map_err(|error| format!("reopen B2 -> B3: {error}"))?;
    runtime
        .host()
        .name_runners(owned.session_id())
        .await
        .map_err(|error| format!("name_runners failed on B3 after B2 AgentStopped: {error}"))?;
    require(
        b3.notices.get().iter().any(|text| text.contains(ONE)),
        || format!("B3 missed runner notice for {ONE}: {:?}", b3.notices.get()),
    )?;

    let hand_two = machine.serve(TWO).await?;
    let link_two = hand_two.link();
    let runner_two = nanocode::Runner::connect(link_two.endpoint.as_str())
        .token(link_two.token.as_str())
        .call_timeout(link_two.call_timeout)
        .connect_within(link_two.connect_timeout);
    runtime
        .runner_pool()
        .connect(runner_two)
        .await
        .map_err(|error| format!("connect second hand: {error}"))?;
    nanocode_platform::timeout(WITHIN, two_noticed.wait())
        .await
        .map_err(|_| format!("B3 never received RunnerEvent notice for {TWO}"))?;

    let session_id = owned.session_id().to_owned();
    drop(owned);
    let after_drop = runtime.host().name_runners(&session_id).await;
    require(
        matches!(
            after_drop,
            Err(nanocode_agent_core::NanocodeError::AgentStopped)
        ),
        || format!("dropped Owned listener returned {after_drop:?}"),
    )?;
    let _ = runtime.shutdown().await;
    drop(hand_two);
    drop(hand_one);
    Ok(())
}

struct Unanswered {
    sent: mpsc::UnboundedSender<RemoteFrame>,
    answers: Slot<mpsc::UnboundedReceiver<RemoteFrame>>,
}

impl RemoteLink for Unanswered {
    fn send(
        &self,
        frames: Vec<RemoteFrame>,
        _: RemoteDelivery,
    ) -> HostFuture<'_, Result<(), CodeModeHostError>> {
        Box::pin(async move {
            for frame in frames {
                let _ = self.sent.send(frame);
            }
            Ok(())
        })
    }

    fn receive(&self) -> HostFuture<'_, Result<Vec<RemoteFrame>, CodeModeHostError>> {
        Box::pin(async move {
            let mut answers = self
                .answers
                .take()
                .ok_or_else(|| CodeModeHostError::new("the answers are already read"))?;
            let answer = answers.recv().await;
            self.answers.put(answers);
            answer
                .map(|answer| vec![answer])
                .ok_or_else(|| CodeModeHostError::new("no more answers"))
        })
    }

    fn close<'a>(&'a self, _: &'a str) -> HostFuture<'a, ()> {
        Box::pin(self.sent.closed())
    }
}

async fn session_end_is_confirmed() -> Checked {
    let (sent, mut requests) = mpsc::unbounded_channel();
    let (answers, answered) = mpsc::unbounded_channel();
    let link = Unanswered {
        sent,
        answers: Slot::new(Some(answered)),
    };
    let (client, driver) = RemoteClient::new(link, None);
    let driver = nanocode_platform::spawn_task(driver);
    let mut ended = client.end_session("session");
    let early = nanocode_platform::timeout(Duration::from_millis(100), &mut ended).await;
    require(early.is_err(), || {
        "a session ended before its hand answered".to_owned()
    })?;
    let id = loop {
        match requests.try_recv() {
            Ok(RemoteFrame::Request {
                id,
                operation: RemoteOperation::Cancel { .. },
                ..
            }) => break id,
            Ok(_) => {}
            Err(_) => return Err("the end of a session was not sent".to_owned()),
        }
    };
    let _ = answers.send(RemoteFrame::Reply {
        id,
        result: Ok(None),
    });
    let ended = nanocode_platform::timeout(WITHIN, ended).await;
    driver.abort();
    require(matches!(ended, Ok(Ok(()))), || {
        "a confirmed end of a session failed".to_owned()
    })
}

async fn ended_connection_is_no_hand() -> Checked {
    let (sent, requests) = mpsc::unbounded_channel();
    let (answers, answered) = mpsc::unbounded_channel();
    let link = Unanswered {
        sent,
        answers: Slot::new(Some(answered)),
    };
    let (client, mut driver) = RemoteClient::new(link, None);
    let terminal = client.subscribe_failure();
    let host = client.into_host(Vec::new()).described(&RemoteCatalog {
        definitions: Vec::new(),
        name: None,
        workspace: Some("/work".to_owned()),
        runtime_id: None,
        max_frame_bytes: None,
        resumable: false,
        tool_selection: false,
        cancels_calls: false,
        caches_local_tools: false,
        job_notices: false,
        environment: None,
        capabilities: Vec::new(),
        tools_only: false,
        version: None,
        host: None,
    });
    let executors = CodeModeExecutors::new();
    executors
        .register(ONE.into(), Arc::new(host), None, true)
        .map_err(|error| format!("register a hand: {error}"))?;
    require(executors.hand_connected(), || {
        "a registered hand is not connected".to_owned()
    })?;
    drop(answers);
    require(driver.as_mut().now_or_never().is_none(), || {
        "the driver finished before link cleanup".to_owned()
    })?;
    require(!executors.hand_connected(), || {
        "a hand counts as connected after its connection ended".to_owned()
    })?;
    ended_with(
        "a blocked link close",
        terminal.borrow().clone(),
        "no more answers",
    )?;
    drop(requests);
    driver.await;
    Ok(())
}

struct PrepareExtract;

impl nanocode_gates::Extract for PrepareExtract {
    fn blocks(&self, _: &serde_json::value::RawValue) -> Result<nanocode_gates::Extracted, String> {
        Ok(nanocode_gates::Extracted {
            blocks: Vec::new(),
            cost: 0,
            retrievable: false,
        })
    }

    fn response(
        &self,
        _: &[nanocode_gatelog::Block],
    ) -> Result<Box<serde_json::value::RawValue>, String> {
        serde_json::value::to_raw_value(&serde_json::json!({})).map_err(|e| e.to_string())
    }

    fn intended(
        &self,
        _: &[nanocode_gatelog::Block],
        _: usize,
    ) -> Option<nanocode_gates::Intended> {
        None
    }
}

struct PrepareTools;

impl nanocode_gates::Tools for PrepareTools {
    fn effect(&self, _: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::None
    }
}

struct PrepareReopenOwner {
    facts: Arc<nanocode_gates::GateFacts>,
    reopens: Arc<std::sync::atomic::AtomicUsize>,
    fail_next: Arc<std::sync::atomic::AtomicBool>,
}

impl nanocode_agent_core::backend::AgentOwner for PrepareReopenOwner {
    fn admit(&self) -> nanocode_agent_core::Result<()> {
        Ok(())
    }

    fn finish(&self) {}

    fn adopt(&self, _: usize, _: nanocode_agent_core::Agent) -> bool {
        true
    }

    fn release(&self, _: usize) {}

    fn reopen(
        &self,
        session_id: &str,
    ) -> Option<
        nanocode_agent_core::backend::BackendFuture<
            nanocode_agent_core::Result<(
                nanocode_agent_core::Agent,
                nanocode_agent_core::AgentEvents,
            )>,
        >,
    > {
        let facts = Arc::clone(&self.facts);
        let session_id = session_id.to_owned();
        let reopens = Arc::clone(&self.reopens);
        let fail = self
            .fail_next
            .swap(false, std::sync::atomic::Ordering::AcqRel);
        Some(Box::pin(async move {
            reopens.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            if fail {
                return Err(nanocode_agent_core::NanocodeError::InvalidRequest(
                    "transient reopen failure".into(),
                ));
            }
            let turns = nanocode_agent::GateTurns::open(facts.log(&session_id), &session_id)
                .await
                .map_err(|error| {
                    nanocode_agent_core::NanocodeError::InvalidRequest(error.to_string())
                })?
                .acknowledging(true);
            let (agent_runtime, events) =
                nanocode_agent_core::backend::BackendRuntime::new(session_id);
            let state = Arc::new(ReopenNoticeGen::new(None, None));
            let agent = agent_runtime
                .bind(ReopenNoticeBackend(state))
                .with_durable_turns(Arc::new(turns));
            Ok((agent, events))
        }))
    }
}

async fn prepare_serial_turn_heals_stopped() -> Checked {
    use nanocode_agent::turn_log::TurnLog as _;
    use nanocode_agent_core::backend::DurableTurns as _;

    let store = Arc::new(nanocode_gatelog::MemoryGates::new());
    let facts = Arc::new(nanocode_gates::GateFacts::new(nanocode_gates::GateConfig {
        store: Arc::clone(&store) as nanocode_gates::SharedGates,
        policy: nanocode_gates::Policy {
            codec: nanocode_gatelog::Codec::Plain,
            at_risk: nanocode_gatelog::AtRisk::default(),
            seen: nanocode_gates::Window::Turns(64),
            thinking: nanocode_gatelog::ThinkingRetention::Session,
        },
        extract: Arc::new(PrepareExtract),
        tools: Arc::new(PrepareTools),
        workspace: None,
    }));
    let context = Arc::new(nanocode_home::SessionContext::new(
        std::env::temp_dir(),
        nanocode_home::SessionSettings::default(),
        Vec::new(),
        nanocode_home::SessionShell::Disabled,
        None,
    ));
    let client =
        nanocode::ClaudeClient::messages_api("http://claude.sim", "sk-sim", WITHIN, WITHIN)
            .map_err(|error| format!("client: {error}"))?;
    let runtime = nanocode::Nanocode::builder(context)
        .without_default_backends()
        .claude(client)
        .gates(Arc::clone(&facts))
        .build()
        .map_err(|error| format!("runtime: {error}"))?;

    let sid_clean = "prepare-clean-stopped";
    let turns_clean = nanocode_agent::GateTurns::open(facts.log(sid_clean), sid_clean)
        .await
        .map_err(|error| format!("turns_clean: {error}"))?
        .acknowledging(true);
    let stopped_gen = Arc::new(ReopenNoticeGen::new(None, None));
    stopped_gen
        .stopped
        .store(true, std::sync::atomic::Ordering::Release);
    let (br_clean, _) = nanocode_agent_core::backend::BackendRuntime::new(sid_clean);
    let reopens_clean = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let owner_clean: Arc<dyn nanocode_agent_core::backend::AgentOwner> =
        Arc::new(PrepareReopenOwner {
            facts: Arc::clone(&facts),
            reopens: Arc::clone(&reopens_clean),
            fail_next: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        });
    let owned_clean = nanocode_agent_core::backend::adopt(
        br_clean
            .bind(ReopenNoticeBackend(stopped_gen))
            .with_durable_turns(Arc::new(turns_clean)),
        &owner_clean,
    )
    .await
    .map_err(|error| format!("adopt clean: {error}"))?;
    let reopened = runtime
        .prepare_serial_turn_with_status(&owned_clean, "req-clean-1")
        .await
        .map_err(|error| format!("prepare clean stopped: {error}"))?;
    require(
        reopened && reopens_clean.load(std::sync::atomic::Ordering::Acquire) == 1,
        || "clean log with stopped backend did not reopen once".to_owned(),
    )?;
    require(!owned_clean.is_stopped(), || {
        "reopened backend still reports stopped".to_owned()
    })?;
    let reopened_again = runtime
        .prepare_serial_turn_with_status(&owned_clean, "req-clean-2")
        .await
        .map_err(|error| format!("prepare clean live: {error}"))?;
    require(
        !reopened_again && reopens_clean.load(std::sync::atomic::Ordering::Acquire) == 1,
        || "settled live backend spuriously reopened".to_owned(),
    )?;
    owned_clean
        .shutdown()
        .await
        .map_err(|error| format!("shutdown clean: {error}"))?;
    let closed_err = runtime
        .prepare_serial_turn_with_status(&owned_clean, "req-after-close")
        .await;
    require(
        matches!(
            closed_err,
            Err(nanocode_agent_core::NanocodeError::AgentStopped)
        ),
        || format!("closed session did not return AgentStopped: {closed_err:?}"),
    )?;

    let sid_fail = "prepare-failed-reopen";
    let turns_fail = nanocode_agent::GateTurns::open(facts.log(sid_fail), sid_fail)
        .await
        .map_err(|error| format!("turns_fail: {error}"))?
        .acknowledging(true);
    turns_fail
        .begin(
            "req-interrupted".to_owned(),
            nanocode_agent_core::input::Prompt::new("interrupted"),
        )
        .await
        .map_err(|error| format!("begin interrupted: {error}"))?;
    let live_gen = Arc::new(ReopenNoticeGen::new(None, None));
    let (br_fail, _) = nanocode_agent_core::backend::BackendRuntime::new(sid_fail);
    let reopens_fail = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let owner_fail: Arc<dyn nanocode_agent_core::backend::AgentOwner> =
        Arc::new(PrepareReopenOwner {
            facts: Arc::clone(&facts),
            reopens: Arc::clone(&reopens_fail),
            fail_next: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        });
    let owned_fail = nanocode_agent_core::backend::adopt(
        br_fail
            .bind(ReopenNoticeBackend(live_gen))
            .with_durable_turns(Arc::new(turns_fail)),
        &owner_fail,
    )
    .await
    .map_err(|error| format!("adopt fail: {error}"))?;
    let first = runtime
        .prepare_serial_turn_with_status(&owned_fail, "req-next")
        .await;
    require(first.is_err(), || {
        "first prepare with failing reopen unexpectedly succeeded".to_owned()
    })?;
    let second = runtime
        .prepare_serial_turn_with_status(&owned_fail, "req-next")
        .await
        .map_err(|error| format!("second prepare after transient reopen failure: {error}"))?;
    require(
        second && reopens_fail.load(std::sync::atomic::Ordering::Acquire) == 2,
        || "second prepare after transient reopen failure did not reopen".to_owned(),
    )?;

    let sid_same = "prepare-same-id";
    let turns_same = nanocode_agent::GateTurns::open(facts.log(sid_same), sid_same)
        .await
        .map_err(|error| format!("turns_same: {error}"))?
        .acknowledging(true);
    turns_same
        .begin(
            "req-same".to_owned(),
            nanocode_agent_core::input::Prompt::new("same"),
        )
        .await
        .map_err(|error| format!("begin same: {error}"))?;
    let stopped_same = Arc::new(ReopenNoticeGen::new(None, None));
    stopped_same
        .stopped
        .store(true, std::sync::atomic::Ordering::Release);
    let (br_same, _) = nanocode_agent_core::backend::BackendRuntime::new(sid_same);
    let reopens_same = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let owner_same: Arc<dyn nanocode_agent_core::backend::AgentOwner> =
        Arc::new(PrepareReopenOwner {
            facts: Arc::clone(&facts),
            reopens: Arc::clone(&reopens_same),
            fail_next: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        });
    let owned_same = nanocode_agent_core::backend::adopt(
        br_same
            .bind(ReopenNoticeBackend(stopped_same))
            .with_durable_turns(Arc::new(turns_same)),
        &owner_same,
    )
    .await
    .map_err(|error| format!("adopt same: {error}"))?;
    let retried = runtime
        .prepare_serial_turn_with_status(&owned_same, "req-same")
        .await
        .map_err(|error| format!("prepare same-id retry: {error}"))?;
    require(
        retried && reopens_same.load(std::sync::atomic::Ordering::Acquire) == 1,
        || "same-id retry on stopped backend did not reopen".to_owned(),
    )?;
    let check_turns = nanocode_agent::GateTurns::open(facts.log(sid_same), sid_same)
        .await
        .map_err(|error| format!("check_turns: {error}"))?;
    let record = check_turns
        .log()
        .turn("req-same")
        .await
        .map_err(|error| format!("read req-same: {error}"))?
        .ok_or_else(|| "missing req-same record".to_owned())?;
    require(record.state == nanocode_agent::TurnState::Running, || {
        format!("same-id retry changed turn state to {:?}", record.state)
    })?;
    Ok(())
}

async fn check() -> Vec<String> {
    let mut wrong = Vec::new();
    if let Err(error) = ended_connection_is_no_hand().await {
        wrong.push(format!("the end of a connection: {error}"));
    }
    if let Err(error) = crate::cellcalls::resume::retirement().await {
        wrong.push(format!("retirement before completion: {error}"));
    }
    if let Err(error) = session_end_is_confirmed().await {
        wrong.push(format!("the end of a session: {error}"));
    }
    if let Err(error) = install_without_facts().await {
        wrong.push(format!("install without facts: {error}"));
    }
    if let Err(error) = notice_worker_survives_retry_error().await {
        wrong.push(format!("notice worker survives retry error: {error}"));
    }
    if let Err(error) = notice_worker_survives_reopen().await {
        wrong.push(format!("notice worker survives reopen: {error}"));
    }
    if let Err(error) = prepare_serial_turn_heals_stopped().await {
        wrong.push(format!("prepare serial turn heals stopped: {error}"));
    }
    if let Err(error) = launch_tier_reaches_the_first_handshake().await {
        wrong.push(format!("the launch tier: {error}"));
    }
    for (name, outcome) in [
        (
            "ended after a spent redial",
            ended_after_a_spent_redial().await,
        ),
        (
            "ended by a refused redial",
            ended_by_a_refused_redial().await,
        ),
        ("ended without a redial", ended_without_a_redial().await),
        ("pending across a redial", pending_across_a_redial().await),
        ("ended by the session", ended_by_the_session().await),
        ("ended hand after hand", ended_hand_after_hand().await),
        ("asked after the end", asked_after_the_end().await),
    ] {
        if let Err(error) = outcome {
            wrong.push(format!("hand ended, {name}: {error}"));
        }
    }
    let checked = Harness::ALL.map(|harness| async move {
        let mut wrong = Vec::new();
        for (name, outcome) in [
            (
                "no tool on the brain, python only",
                no_tool_on_the_brain(harness, Shape::PythonOnly).await,
            ),
            (
                "no tool on the brain, direct tools",
                no_tool_on_the_brain(harness, Shape::Direct).await,
            ),
            (
                "no tool after a loss, python only",
                no_tool_after_a_loss(harness, Shape::PythonOnly).await,
            ),
            (
                "no tool after a loss, direct tools",
                no_tool_after_a_loss(harness, Shape::Direct).await,
            ),
            (
                "forks cannot reach either hand",
                forks_cannot_reach_either_hand(harness).await,
            ),
            (
                "installed after a lost hand",
                installed_after_a_lost_hand(harness).await,
            ),
            (
                "a ticket over three hands",
                ticket_over_three_hands(harness).await,
            ),
            (
                "compacting between hands",
                compacting_between_hands(harness).await,
            ),
            (
                "gated on the second hand",
                gated_on_the_second_hand(harness).await,
            ),
            ("a hand in another place", another_place(harness).await),
            ("lost while attaching", lost_while_attaching(harness).await),
            ("lost while starting", lost_while_starting(harness).await),
            (
                "owner survives unresolved install",
                owner_survives_unresolved_install(harness).await,
            ),
            (
                "reopened after a provider failure",
                reopened_after_a_provider_failure(harness).await,
            ),
            (
                "stopped backend reopens on start",
                stopped_backend_reopens_on_start(harness).await,
            ),
            ("named once", named_once(harness).await),
        ] {
            if let Err(error) = outcome {
                wrong.push(format!("{harness:?} {name}: {error}"));
            }
        }
        wrong
    });
    wrong.extend(
        nanocode_sync::future::join_all(checked)
            .await
            .into_iter()
            .flatten(),
    );
    wrong
}

pub fn run(args: &[String]) -> ExitCode {
    let named = args
        .windows(2)
        .find(|pair| pair[0] == "--mutation")
        .map(|pair| pair[1].as_str());
    let broken = match named {
        None => &[],
        Some(name) => match MUTATIONS.iter().find(|(known, _)| *known == name) {
            Some((_, broken)) => *broken,
            None => {
                println!("unknown session_hand mutation {name}");
                return ExitCode::FAILURE;
            }
        },
    };
    apply(broken);
    let wrong = match nanocode_executor::Runtime::new() {
        Ok(runtime) => runtime.block_on(check()),
        Err(error) => vec![format!("runtime: {error}")],
    };
    apply(&[]);
    for error in &wrong {
        println!("FAIL session_hand: {error}");
    }
    match (named, wrong.is_empty()) {
        (None, passed) => {
            println!(
                "RESULT scenario=session_hand passed={} failed={}",
                u8::from(passed),
                wrong.len()
            );
            ExitCode::from(u8::from(!passed))
        }
        (Some(name), false) => {
            println!("MUTATION {name} caught by 1 seeds");
            ExitCode::SUCCESS
        }
        (Some(name), true) => {
            println!("MUTATION {name} NOT caught");
            ExitCode::FAILURE
        }
    }
}
