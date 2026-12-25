mod overflow;

use std::{
    ops::Range,
    process::ExitCode,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode_agent::{GateTurns, gate_log_sim};
use nanocode_agent_core::{
    CompactionRefusal, ExecutionPolicyDisposition, NanocodeError, ReportedTurnUsage, Result,
    TurnUsage,
    backend::{
        BackendFuture, CompactionContent, DurableTurns, TurnAdmission, TurnEnding, TurnMarks,
        sim::{Mutation, mutate},
    },
    compaction::{
        AtBoundary, Captured, CompactionCut, CompactionFuture, CompactionInstalled,
        CompactionOwner, CompactionRun, CompactionTail, CompactionTicket, Compactions, Compactor,
        ContextLoad, Install, LiveInstructions, Preparation, PreparedCompaction, RefusalTrigger,
        SummaryUsage, Ticket, TurnMark, TurnRefusal, prepared,
    },
    events::{AgentEventKind, AgentEventPublisher, AgentEvents, AttemptDecision},
    input::Prompt,
};
use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
use nanocode_platform::sleep;
use nanocode_sync::{Atom, Notify, Signal};
use serde_json::Value;

use crate::{
    executor::{Clock, Ended},
    hosttext::{Host, Render},
    rng::{FNV_OFFSET, Rng, fnv},
    steercarry::epoch,
};

const SUMMARY: u64 = 1_000_000;
const PAID: u64 = 7;
const TURN_LOG: &str = "0190f5a2-7c1e-7000-8000-0000000c0de5";
const OPENED: &str = "opened";
const RENDERED: &str = "rendered";
const CALLED: &str = "called";
const TICK: Duration = Duration::from_millis(1);
const WAIT: Duration = Duration::from_millis(30);

const MUTATIONS: &[(&str, Mutation)] = &[
    ("stale_installed", Mutation::StaleInstalled),
    ("threshold_reattempted", Mutation::ThresholdReattempted),
    ("attempt_outlives_install", Mutation::AttemptOutlivesInstall),
    ("ticket_usage_dropped", Mutation::TicketUsageDropped),
    ("turn_waits_for_summary", Mutation::TurnWaitsForSummary),
    ("turn_waits_for_render", Mutation::TurnWaitsForRender),
    ("idle_error_dropped", Mutation::IdleErrorDropped),
    ("unresolved_forgotten", Mutation::UnresolvedForgotten),
    ("close_forgotten", Mutation::CloseForgotten),
    ("stopped_turn_begins", Mutation::StoppedTurnBegins),
    ("lost_ticket_open", Mutation::LostTicketOpen),
    ("cancelled_counts", Mutation::CancelledCounts),
    ("refused_uncounted", Mutation::RefusedUncounted),
    ("overtaken_counts", Mutation::OvertakenCounts),
    ("admitted_turn_unmarked", Mutation::AdmittedTurnUnmarked),
    ("started_turn_moves_last", Mutation::StartedTurnMovesLast),
    ("transient_compacts", Mutation::TransientCompacts),
    ("dropped_session_compacts", Mutation::DroppedSessionCompacts),
    (
        "rendered_instructions_dropped",
        Mutation::RenderedInstructionsDropped,
    ),
    ("failed_answer_ignored", Mutation::FailedAnswerIgnored),
    ("earlier_answer_wins", Mutation::EarlierAnswerWins),
    ("equal_answer_counts", Mutation::EqualAnswerCounts),
    ("overflow_repeats", Mutation::OverflowRepeats),
    ("overflow_outlives_turn", Mutation::OverflowOutlivesTurn),
    (
        "overflow_keeps_open_ticket",
        Mutation::OverflowKeepsOpenTicket,
    ),
    ("overflow_render_fails", Mutation::OverflowRenderFails),
    (
        "empty_tail_summarized_again",
        Mutation::EmptyTailSummarizedAgain,
    ),
];

const TURN_LOG_MUTATIONS: &[(&str, gate_log_sim::Mutation)] = &[
    (
        "resumed_turn_marked",
        gate_log_sim::Mutation::ResumedTurnMarked,
    ),
    (
        "resent_turn_marked",
        gate_log_sim::Mutation::ResentTurnMarked,
    ),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Broken {
    Engine(Mutation),
    TurnLog(gate_log_sim::Mutation),
}

fn mutations() -> impl Iterator<Item = (&'static str, Broken)> {
    let engine = MUTATIONS
        .iter()
        .map(|(name, mutation)| (*name, Broken::Engine(*mutation)));
    let turn_log = TURN_LOG_MUTATIONS
        .iter()
        .map(|(name, mutation)| (*name, Broken::TurnLog(*mutation)));
    engine.chain(turn_log)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompactionTicketMutation(Option<(&'static str, Broken)>);

impl CompactionTicketMutation {
    pub const NONE: Self = Self(None);

    pub const fn name(self) -> &'static str {
        match self.0 {
            Some((name, _)) => name,
            None => "none",
        }
    }

    pub fn names() -> String {
        mutations()
            .map(|(name, _)| name)
            .collect::<Vec<_>>()
            .join("|")
    }

    pub fn parse(raw: &str) -> Option<Self> {
        mutations()
            .find(|(name, _)| *name == raw)
            .map(|found| Self(Some(found)))
    }

    fn apply(self) {
        let broken = self.0.map(|(_, broken)| broken);
        mutate(match broken {
            Some(Broken::Engine(mutation)) => mutation,
            _ => Mutation::None,
        });
        gate_log_sim::mutate(match broken {
            Some(Broken::TurnLog(mutation)) => mutation,
            _ => gate_log_sim::Mutation::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CompactionTicketStats {
    pub cases: u64,
    pub tickets: u64,
    pub turns: u64,
}

impl CompactionTicketStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.tickets += other.tickets;
        self.turns += other.turns;
    }
}

type Checked<T = ()> = std::result::Result<T, String>;

struct Installed {
    instructions: Option<Arc<str>>,
    turns: Vec<TurnMark>,
}

struct Mock {
    compactor: Compactor<Self>,
    resting: Atom<Option<Vec<u64>>>,
    freed: Notify,
    model: Atom<String>,
    precise: bool,
    answer: Signal,
    latency: Atom<Option<Duration>>,
    provider_fails: Atom<bool>,
    commit_unresolved: Atom<bool>,
    idle_refused: Atom<Option<fn() -> NanocodeError>>,
    paid: AtomicU64,
    installed: Atom<Vec<Arc<Installed>>>,
}

struct Live<'a>(&'a mut Vec<u64>);

fn usage() -> TurnUsage {
    TurnUsage::from_reported(ReportedTurnUsage {
        input_tokens: PAID,
        cached_input_tokens: 0,
        cache_write_input_tokens: 0,
        output_tokens: 1,
        reasoning_output_tokens: 0,
        total_tokens: PAID + 1,
        estimated_cost: None,
        cost_status: Default::default(),
    })
}

fn unresolved() -> NanocodeError {
    NanocodeError::UnresolvedCompaction {
        usage: Box::default(),
        source: Box::new(NanocodeError::InvalidRequest("the commit was lost".into())),
    }
}

impl Mock {
    fn open(items: Vec<u64>, precise: bool) -> (Arc<Self>, AgentEvents) {
        let (events, stream) = AgentEventPublisher::channel("compaction-ticket".to_owned());
        let mock = Self {
            compactor: Compactor::new(
                "compaction-ticket",
                events,
                LiveInstructions::new(Some(Arc::from(OPENED))),
            ),
            resting: Atom::new(Some(items)),
            freed: Notify::new(),
            model: Atom::new("first".to_owned()),
            precise,
            answer: Signal::new(),
            latency: Atom::new(None),
            provider_fails: Atom::new(false),
            commit_unresolved: Atom::new(false),
            idle_refused: Atom::new(None),
            paid: AtomicU64::new(0),
            installed: Atom::new(Vec::new()),
        };
        (Arc::new(mock), stream)
    }

    fn cut_at(&self, items: &[u64]) -> CompactionCut<Vec<u64>> {
        CompactionCut {
            items: items.len(),
            revision: match self.precise {
                true => items.to_vec(),
                false => Vec::new(),
            },
            model: String::clone(&self.model.get()),
            account: None,
        }
    }

    fn captured(&self, items: &[u64]) -> Option<Captured<Self>> {
        (!items.is_empty()).then(|| Captured {
            cut: self.cut_at(items),
            snapshot: items.to_vec(),
            active_context_tokens: items.len() as u64,
        })
    }

    async fn lend(&self) -> Vec<u64> {
        loop {
            let freed = self.freed.notified();
            if let Some(items) = self.resting.update(Option::take) {
                return items;
            }
            freed.await;
        }
    }

    fn rest(&self, items: Vec<u64>) {
        self.resting.set(Some(items));
        self.freed.notify_waiters();
    }

    fn engine(self: &Arc<Self>) -> Box<dyn Compactions> {
        prepared(self)
    }

    fn host(self: &Arc<Self>) -> Host {
        let host = Host::new(OPENED);
        self.engine().set_instructions_source(Some(host.source()));
        host
    }

    async fn begin(self: &Arc<Self>) -> Checked<CompactionTicket> {
        self.engine()
            .begin(None)
            .await
            .map_err(|error| format!("begin: {error}"))?
            .ok_or_else(|| "a session with history had nothing to compact".to_owned())
    }

    async fn refused(self: &Arc<Self>) -> Checked<NanocodeError> {
        match self.engine().begin(None).await {
            Ok(_) => Err("a host compaction began where the engine must refuse it".to_owned()),
            Err(error) => Ok(error),
        }
    }

    async fn boundary(self: &Arc<Self>, items: &mut Vec<u64>, load: ContextLoad) -> AtBoundary {
        let mut live = Live(items);
        Compactor::at_boundary(self, &mut live, load, std::future::pending())
            .await
            .unwrap_or(AtBoundary::Unchanged)
    }

    fn paid(&self) -> u64 {
        self.paid.load(Ordering::SeqCst)
    }
}

impl PreparedCompaction for Mock {
    type Revision = Vec<u64>;
    type Snapshot = Vec<u64>;
    type Summary = u64;
    type Live<'a> = Live<'a>;

    fn compactor(&self) -> &Compactor<Self> {
        &self.compactor
    }

    fn cut(&self, live: &Live<'_>, items: usize) -> Option<CompactionCut<Vec<u64>>> {
        live.0.get(..items).map(|items| self.cut_at(items))
    }

    fn capture(&self, live: &Live<'_>) -> Option<Captured<Self>> {
        self.captured(live.0)
    }

    fn capture_last_boundary(self: Arc<Self>) -> BackendFuture<Result<Option<Captured<Self>>>> {
        Box::pin(async move {
            Ok(self
                .resting
                .read(|resting| resting.as_ref().and_then(|items| self.captured(items))))
        })
    }

    fn prepare(
        self: Arc<Self>,
        _ticket: Arc<Ticket<Self>>,
        run: CompactionRun,
    ) -> BackendFuture<Preparation<u64>> {
        Box::pin(async move {
            if !run.events().before_attempt().await {
                return Preparation {
                    usage: SummaryUsage::Exact(TurnUsage::default()),
                    summary: Err(NanocodeError::TurnCancelled),
                };
            }
            let summary = SUMMARY + self.paid.fetch_add(1, Ordering::SeqCst);
            let answered = async {
                match *self.latency.get() {
                    Some(latency) => sleep(latency).await,
                    None => self.answer.wait().await,
                }
            };
            nanocode_sync::select! {
                () = answered => {}
                () = run.cancelled() => return Preparation {
                    usage: SummaryUsage::AtLeast(usage()),
                    summary: Err(NanocodeError::TurnCancelled),
                },
            }
            Preparation {
                usage: SummaryUsage::Exact(usage()),
                summary: match *self.provider_fails.get() {
                    true => Err(NanocodeError::InvalidRequest("the provider failed".into())),
                    false => Ok(summary),
                },
            }
        })
    }

    fn install<'a>(
        &'a self,
        install: Install<'a, Self>,
        live: &'a mut Live<'_>,
    ) -> CompactionFuture<'a, Result<CompactionInstalled>> {
        Box::pin(async move {
            sleep(TICK).await;
            if *self.commit_unresolved.get() {
                return Err(unresolved());
            }
            let tail = live.0.split_off(install.cut.items);
            live.0.clear();
            live.0.push(install.summary);
            live.0.extend(&tail);
            let mut installed = Some(Arc::new(Installed {
                instructions: self.compactor.instructions(),
                turns: install.turns,
            }));
            self.installed
                .update(|installs| installs.extend(installed.take()));
            Ok(CompactionInstalled {
                tail: CompactionTail {
                    items: tail.len() as u64,
                    tokens: tail.len() as u64,
                },
                input_tokens: live.0.len() as u64,
                content: CompactionContent::Summary(None),
                host_binding: None,
                refusal_fallback: None,
            })
        })
    }

    fn install_when_idle(self: Arc<Self>) -> BackendFuture<Result<()>> {
        Box::pin(async move {
            let mut items = self.lend().await;
            let installed = match *self.idle_refused.get() {
                Some(refusal) => Err(refusal()),
                None => Compactor::install_ready(&*self, &mut Live(&mut items))
                    .await
                    .map(drop),
            };
            self.rest(items);
            installed
        })
    }
}

const fn load(input: u64, window: u64) -> ContextLoad {
    ContextLoad {
        input,
        window,
        trigger: Some(3),
    }
}

fn expect(holds: bool, what: impl FnOnce() -> String) -> Checked {
    match holds {
        true => Ok(()),
        false => Err(what()),
    }
}

async fn settled(ticket: &CompactionTicket, status: &str, exact: bool) -> Checked {
    let receipt = nanocode_platform::timeout(WAIT, ticket.receipt())
        .await
        .map_err(|_| format!("a ticket that ended as {status} left no receipt"))?;
    expect(receipt.status() == status, || {
        format!("a ticket settled as {}, not {status}", receipt.status())
    })?;
    expect(
        receipt.usage.reported().input_tokens() == PAID && receipt.usage.is_exact() == exact,
        || format!("a {status} ticket reports {:?}", receipt.usage),
    )
}

async fn outcomes() -> Checked {
    for (status, exact) in [("installed", true), ("failed", true), ("cancelled", false)] {
        let (mock, mut events) = Mock::open(vec![1, 2, 3], true);
        mock.provider_fails.set(status == "failed");
        let ticket = mock.begin().await?;
        sleep(TICK).await;
        match status {
            "cancelled" => ticket.cancel(),
            _ => mock.answer.fire(),
        }
        settled(&ticket, status, exact).await?;
        let items = mock.lend().await;
        let kept = match status {
            "installed" => vec![SUMMARY],
            _ => vec![1, 2, 3],
        };
        expect(items == kept, || {
            format!("a {status} ticket left the history {items:?}, not {kept:?}")
        })?;
        let last = mock.engine().last_installed().map(|last| last.id);
        let installed = (status == "installed").then(|| ticket.id().clone());
        expect(last == installed, || {
            format!("after a {status} ticket the last install is {last:?}, not {installed:?}")
        })?;
        let events = drained(&mut events)?;
        let [(started, _), (settled, payload)] = events.as_slice() else {
            return Err(format!(
                "a {status} ticket published {} events",
                events.len()
            ));
        };
        expect(
            (*started, *settled)
                == (
                    AgentEventKind::CompactionStarted,
                    AgentEventKind::CompactionSettled,
                )
                && payload["status"] == status
                && payload["usage"][if exact { "exact" } else { "at_least" }].is_object(),
            || format!("a {status} ticket settled in the stream as {payload}"),
        )?;
    }
    Ok(())
}

fn drained(events: &mut AgentEvents) -> Checked<Vec<(AgentEventKind, Value)>> {
    let mut all = Vec::new();
    while let Some(event) = events.try_recv() {
        let payload = serde_json::from_str(event.payload.get())
            .map_err(|error| format!("a compaction event: {error}"))?;
        all.push((event.kind, payload));
    }
    Ok(all)
}

async fn marks() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let mut items = mock.lend().await;
    mock.compactor.turn_started("before", 2);
    mock.boundary(&mut items, load(3, 100)).await;
    items.push(4);
    mock.compactor.turn_ended("before", 4);
    let refusal = |category: &str, fallback| TurnRefusal {
        trigger: RefusalTrigger::Prompt,
        category: Some(category.to_owned()),
        fallback,
    };
    mock.compactor.turn_started("refused", 4);
    items.extend([5, 6]);
    mock.compactor
        .turn_refused("refused", &refusal("first", true));
    mock.compactor
        .turn_refused("refused", &refusal("second", false));
    mock.compactor.turn_ended("refused", 6);
    mock.compactor.turn_started("open", 6);
    items.push(7);
    mock.answer.fire();
    sleep(TICK).await;
    let at = mock.boundary(&mut items, load(7, 100)).await;
    expect(at == AtBoundary::Installed, || {
        format!("a ready summary met a boundary as {at:?}")
    })?;
    expect(items == [SUMMARY, 4, 5, 6, 7], || {
        format!("the tail after an install is {items:?}")
    })?;
    let turns = mock.installed.read(|installs| {
        installs
            .last()
            .map(|installed| installed.turns.clone())
            .unwrap_or_default()
    });
    let expected = [
        TurnMark {
            request_id: "refused".to_owned(),
            start: Some(4),
            end: Some(6),
            refusal: Some(refusal("first", true)),
        },
        TurnMark {
            request_id: "open".to_owned(),
            start: Some(6),
            end: None,
            refusal: None,
        },
    ];
    expect(turns == expected, || {
        format!("an install got the turn marks {turns:?}")
    })
}

struct Marks(Arc<Mock>);

impl TurnMarks for Marks {
    fn writing(&self, request_id: String) -> BackendFuture<()> {
        let mock = Arc::clone(&self.0);
        Box::pin(async move {
            mock.engine().turn_writing(&request_id).await;
        })
    }

    fn closed(&self, request_id: &str) {
        self.0.engine().turn_closed(request_id);
    }
}

struct Untooled;

impl nanocode_gates::Tools for Untooled {
    fn effect(&self, _tool: &str) -> nanocode_tool_host::effects::EffectClass {
        nanocode_tool_host::effects::EffectClass::External
    }
}

async fn turn_log(gates: &Arc<MemoryGates>, mock: &Arc<Mock>) -> Checked<GateTurns> {
    let facts = GateFacts::new(GateConfig {
        store: Arc::clone(gates) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(16),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(nanocode::claude::durability::ClaudeExtract::new(Vec::new())),
        tools: Arc::new(Untooled),
        workspace: None,
    });
    let log = facts.log(TURN_LOG);
    log.claim()
        .await
        .map_err(|error| format!("claim: {error}"))?;
    let turns = GateTurns::open(log, TURN_LOG)
        .await
        .map_err(|error| format!("turn log: {error}"))?;
    turns.mark_writes(Arc::new(Marks(Arc::clone(mock))));
    Ok(turns)
}

async fn runs(turns: &GateTurns, id: &str) -> Checked<bool> {
    match turns.begin(id.to_owned(), Prompt::new(id)).await {
        Ok(TurnAdmission::Run) => Ok(true),
        Ok(TurnAdmission::Finished { .. }) => Ok(false),
        Err(error) => Err(format!("begin {id}: {error}")),
    }
}

async fn written_turns() -> Checked {
    let gates = Arc::new(MemoryGates::new());
    let (crashed, _events) = Mock::open(vec![1], true);
    let turns = turn_log(&gates, &crashed).await?;
    let ran = runs(&turns, "ended").await?;
    let completed = TurnEnding::Completed {
        final_message: "done".to_owned(),
        usage: None,
    };
    turns
        .end("ended".to_owned(), completed)
        .await
        .map_err(|error| format!("end: {error}"))?;
    let ran = ran && runs(&turns, "resumed").await?;
    turns
        .acknowledge()
        .await
        .map_err(|error| format!("acknowledge: {error}"))?;
    drop(turns);

    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let turns = turn_log(&gates, &mock).await?;
    let ran = ran
        && runs(&turns, "resumed").await?
        && !runs(&turns, "ended").await?
        && runs(&turns, "first").await?
        && runs(&turns, "second").await?
        && runs(&turns, "third").await?;
    expect(ran, || "the turn log admitted a wrong turn".to_owned())?;
    let ticket = mock.begin().await?;
    let mut items = mock.lend().await;
    mock.compactor.turn_started("first", 3);
    items.push(4);
    mock.answer.fire();
    sleep(TICK).await;
    mock.boundary(&mut items, load(4, 100)).await;
    settled(&ticket, "installed", true).await?;
    let marked: Vec<(String, Option<usize>)> = mock.installed.read(|installs| {
        installs
            .iter()
            .flat_map(|installed| &installed.turns)
            .map(|turn| (turn.request_id.clone(), turn.start))
            .collect()
    });
    let expected = [
        ("first".to_owned(), Some(3)),
        ("second".to_owned(), None),
        ("third".to_owned(), None),
    ];
    expect(marked == expected, || {
        format!("an install marks {marked:?}, not the turns whose prompts were written")
    })
}

async fn attempts() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let mut items = mock.lend().await;
    mock.provider_fails.set(true);
    mock.answer.fire();
    for next in 4..8 {
        mock.boundary(&mut items, load(next, 100)).await;
        sleep(TICK).await;
        items.push(next);
    }
    expect(mock.paid() == 1, || {
        format!("one failed history was summarized {} times", mock.paid())
    })?;
    let over = mock.boundary(&mut items, load(101, 100)).await;
    expect(over == AtBoundary::Overflow, || {
        format!("a request over the window without a ticket met the boundary as {over:?}")
    })?;
    mock.model.set("second".to_owned());
    mock.boundary(&mut items, load(7, 100)).await;
    sleep(TICK).await;
    expect(mock.paid() == 2, || {
        "a new model did not start a new threshold ticket".to_owned()
    })
}

async fn attempts_after_install() -> Checked {
    for foreground in [false, true] {
        let (mock, _events) = Mock::open(vec![1, 1, 1], false);
        let mut items = mock.lend().await;
        mock.boundary(&mut items, load(3, 100)).await;
        sleep(TICK).await;
        if foreground {
            mock.compactor
                .foreground(async { Ok(()) })
                .await
                .map_err(|error| format!("foreground: {error}"))?;
        } else {
            mock.answer.fire();
            sleep(TICK).await;
            mock.boundary(&mut items, load(1, 100)).await;
        }
        let mut grown = vec![1, 1, 1, 1];
        mock.boundary(&mut grown, load(4, 100)).await;
        sleep(TICK).await;
        expect(mock.paid() == 2, || {
            format!(
                "a history that grew back after a compaction (foreground {foreground}) was summarized {} times",
                mock.paid()
            )
        })?;
    }
    Ok(())
}

async fn cancelled_attempt() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let mut items = mock.lend().await;
    mock.boundary(&mut items, load(3, 100)).await;
    sleep(TICK).await;
    let ticket = mock.compactor.open().ok_or("no threshold ticket began")?;
    ticket.cancel();
    settled(&ticket, "cancelled", false).await?;
    items.push(4);
    mock.boundary(&mut items, load(4, 100)).await;
    expect(mock.compactor.open().is_some(), || {
        "a cancelled ticket counted as the attempt on its history".to_owned()
    })
}

async fn overtaken_attempt() -> Checked {
    for refused in [false, true] {
        let (mock, _events) = Mock::open(vec![1, 2, 3], true);
        let mut items = mock.lend().await;
        mock.boundary(&mut items, load(3, 100)).await;
        sleep(TICK).await;
        let ticket = mock.compactor.open().ok_or("no threshold ticket began")?;
        let status = match refused {
            true => {
                mock.idle_refused.set(Some(|| {
                    NanocodeError::CompactionRefused(CompactionRefusal::UnfinishedTurn)
                }));
                "failed"
            }
            false => {
                items[1] = 9;
                "stale"
            }
        };
        mock.answer.fire();
        mock.rest(items);
        settled(&ticket, status, true).await?;
        mock.idle_refused.set(None);
        drop(mock.lend().await);
        let mut items = vec![1, 2, 3, 4];
        mock.boundary(&mut items, load(4, 100)).await;
        sleep(TICK).await;
        items.push(5);
        let at = mock.boundary(&mut items, load(5, 100)).await;
        expect(
            at == AtBoundary::Installed && items == [SUMMARY + 1, 5] && mock.paid() == 2,
            || {
                format!(
                    "after a summary that ended as {status} the history {items:?} met its next boundary as {at:?}"
                )
            },
        )?;
    }
    Ok(())
}

async fn refused_attempt() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let mut items = mock.lend().await;
    let asked = Arc::new(AtomicU64::new(0));
    let counted = Arc::clone(&asked);
    mock.engine()
        .set_attempt_gate(Some(Arc::new(move |boundary| {
            counted.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move { Some((boundary, AttemptDecision::Finish)) })
        })));
    for next in 4..8 {
        mock.boundary(&mut items, load(next, 100)).await;
        sleep(TICK).await;
        items.push(next);
    }
    let asked = asked.load(Ordering::SeqCst);
    expect(asked == 1 && mock.paid() == 0, || {
        format!("a host that refused one history was asked {asked} times")
    })
}

async fn transient() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    mock.engine().never_compact();
    let mut items = mock.lend().await;
    let at = mock.boundary(&mut items, load(101, 100)).await;
    let replaced = mock.compactor.foreground(async { Ok(()) }).await;
    expect(
        at == AtBoundary::Unchanged
            && mock.compactor.open().is_none()
            && matches!(
                replaced,
                Err(NanocodeError::CompactionRefused(
                    CompactionRefusal::TransientSession
                ))
            ),
        || format!("a transient session over its window met a boundary as {at:?} and {replaced:?}"),
    )
}

async fn summary_fails_over_window() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let mut items = mock.lend().await;
    mock.provider_fails.set(true);
    let failing = async {
        sleep(WAIT).await;
        mock.answer.fire();
    };
    let boundary = mock.boundary(&mut items, load(101, 100));
    let (at, ()) = nanocode_sync::join!(boundary, failing);
    expect(at == AtBoundary::Overflow, || {
        format!("a turn over the window met a failed summary as {at:?}")
    })
}

async fn waits() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let mut items = mock.lend().await;
    let fits = nanocode_platform::timeout(WAIT, mock.boundary(&mut items, load(3, 100))).await;
    expect(fits.is_ok(), || {
        "a turn whose request fits waited for a summary".to_owned()
    })?;
    let ticket = mock.compactor.open().ok_or("no threshold ticket began")?;
    let over = nanocode_platform::timeout(WAIT, mock.boundary(&mut items, load(101, 100))).await;
    expect(over.is_err(), || {
        "a request over the window did not wait for the running summary".to_owned()
    })?;
    sleep(WAIT * 4).await;
    mock.answer.fire();
    let installed = mock.boundary(&mut items, load(101, 100)).await;
    expect(installed == AtBoundary::Installed, || {
        format!("a request over the window met the finished summary as {installed:?}")
    })?;
    let receipt = ticket.receipt().await;
    let waited = u64::try_from(WAIT.as_millis()).unwrap_or(u64::MAX);
    expect(
        (waited..waited * 2).contains(&receipt.waited_ms) && receipt.duration_ms > waited * 4,
        || {
            format!(
                "a dropped wait of {waited} ms counted as {} ms of {} ms",
                receipt.waited_ms, receipt.duration_ms
            )
        },
    )
}

async fn stop_during_render() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let (host, render) = (mock.host(), Render::held(RENDERED));
    host.answer_install(&render);
    let ticket = mock.begin().await?;
    let mut items = mock.lend().await;
    mock.answer.fire();
    sleep(TICK).await;
    let mut live = Live(&mut items);
    let stopped = Compactor::at_boundary(&mock, &mut live, load(1, 100), sleep(TICK));
    let stopped = nanocode_platform::timeout(WAIT, stopped).await;
    expect(matches!(stopped, Ok(Ok(AtBoundary::Unchanged))), || {
        "a stopped turn waited for the host to render its instructions".to_owned()
    })?;
    let dropped = nanocode_platform::timeout(WAIT, mock.boundary(&mut items, load(1, 100))).await;
    expect(dropped.is_err(), || {
        "a boundary installed before the instructions were rendered".to_owned()
    })?;
    render.answer();
    mock.rest(items);
    settled(&ticket, "installed", true).await?;
    let instructions = mock.installed.read(|installs| {
        installs
            .iter()
            .map(|installed| installed.instructions.clone())
            .collect::<Vec<_>>()
    });
    expect(
        instructions == [Some(Arc::from(RENDERED))] && host.installs() == 1,
        || {
            format!(
                "{} renders installed the instructions {instructions:?}",
                host.installs()
            )
        },
    )
}

#[derive(Clone, Copy, Debug)]
enum Asked {
    Never,
    BeforeTheInstall,
    DuringTheRender,
    DuringTheRenderUnchanged,
}

async fn answers() -> Checked {
    for (asked, pinned) in [
        (Asked::Never, OPENED),
        (Asked::BeforeTheInstall, RENDERED),
        (Asked::DuringTheRender, CALLED),
        (Asked::DuringTheRenderUnchanged, RENDERED),
    ] {
        let (mock, _events) = Mock::open(vec![1, 2, 3], true);
        let render = Render::held(RENDERED);
        let host = match asked {
            Asked::Never => None,
            _ => Some(mock.host()),
        };
        if let Some(host) = &host {
            host.answer_install(&render);
        }
        let turn = async |text: &str| {
            if let Some(host) = &host {
                host.edit(text);
            }
            mock.compactor
                .ask_instructions(std::future::pending())
                .await
                .map_err(|error| format!("a turn's ask: {error}"))
        };
        if matches!(asked, Asked::Never | Asked::BeforeTheInstall) {
            turn(CALLED).await?;
        }
        let ticket = mock.begin().await?;
        mock.answer.fire();
        sleep(TICK).await;
        match asked {
            Asked::Never | Asked::BeforeTheInstall => {}
            Asked::DuringTheRender => turn(CALLED).await?,
            Asked::DuringTheRenderUnchanged => turn(OPENED).await?,
        }
        render.answer();
        settled(&ticket, "installed", true).await?;
        let installed = mock.installed.read(|installs| {
            installs
                .iter()
                .map(|installed| installed.instructions.clone())
                .collect::<Vec<_>>()
        });
        let left = mock.compactor.instructions();
        expect(
            installed == [Some(Arc::from(pinned))] && left.as_deref() == Some(pinned),
            || format!("asked {asked:?}, {installed:?} was installed and {left:?} left"),
        )?;
    }
    Ok(())
}

async fn failed_answers() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let host = mock.host();
    host.fail(true);
    let turn = mock.compactor.ask_instructions(std::future::pending());
    expect(turn.await.is_err(), || {
        "a turn began though the host could not answer".to_owned()
    })?;
    mock.answer.fire();
    settled(&mock.begin().await?, "failed", true).await?;
    let items = mock.lend().await;
    expect(
        items == [1, 2, 3] && mock.compactor.instructions().as_deref() == Some(OPENED),
        || format!("a failed answer left {items:?}"),
    )?;
    host.fail(false);
    let held = Render::held(CALLED);
    host.answer_turn(&held);
    let stopped = mock.compactor.ask_instructions(sleep(TICK));
    let stopped = nanocode_platform::timeout(WAIT, stopped).await;
    expect(
        matches!(stopped, Ok(Err(NanocodeError::TurnCancelled))),
        || "a stopped turn waited for the host's answer".to_owned(),
    )
}

async fn stale() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let ticket = mock.begin().await?;
    let mut items = mock.lend().await;
    items[1] = 9;
    mock.answer.fire();
    mock.rest(items);
    settled(&ticket, "stale", true).await?;

    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let render = Render::held(RENDERED);
    mock.host().answer_install(&render);
    let ticket = mock.begin().await?;
    mock.answer.fire();
    render.asked().await;
    mock.model.set("second".to_owned());
    render.answer();
    settled(&ticket, "stale", true).await
}

async fn idle_error() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    mock.idle_refused.set(Some(|| {
        NanocodeError::InvalidRequest("the lane was lost".into())
    }));
    mock.answer.fire();
    settled(&mock.begin().await?, "failed", true).await?;
    mock.idle_refused.set(None);
    settled(&mock.begin().await?, "installed", true).await
}

fn reopens(error: &NanocodeError) -> bool {
    error.execution_policy_disposition() == Some(ExecutionPolicyDisposition::Reopen)
}

async fn unresolved_install() -> Checked {
    for foreground in [false, true] {
        let (mock, _events) = Mock::open(vec![1, 2, 3], true);
        if foreground {
            let lost = mock
                .compactor
                .foreground(async { Err::<(), _>(unresolved()) });
            expect(lost.await.is_err(), || {
                "a lost foreground commit was reported as done".to_owned()
            })?;
        } else {
            mock.commit_unresolved.set(true);
            mock.answer.fire();
            settled(&mock.begin().await?, "unresolved", true).await?;
        }
        let begun = mock.refused().await?;
        let mut items = mock.lend().await;
        let mut live = Live(&mut items);
        let boundary =
            Compactor::at_boundary(&mock, &mut live, load(1, 100), std::future::pending()).await;
        let replaced = mock.compactor.foreground(async { Ok(()) }).await;
        expect(
            reopens(&begun)
                && boundary.as_ref().is_err_and(reopens)
                && replaced.as_ref().is_err_and(reopens),
            || {
                format!(
                    "after a lost commit the session goes on: begin {begun}, boundary {boundary:?}, foreground {replaced:?}"
                )
            },
        )?;
    }
    Ok(())
}

async fn closed() -> Checked {
    for open in [false, true] {
        let (mock, _events) = Mock::open(vec![1, 2, 3], true);
        let held = match open {
            true => Some(mock.begin().await?),
            false => None,
        };
        sleep(TICK).await;
        expect(mock.compactor.close().is_some() == open, || {
            format!("closing a session with a ticket open ({open}) found another state")
        })?;
        if let Some(ticket) = &held {
            settled(ticket, "cancelled", false).await?;
        }
        let refused = mock.refused().await?;
        expect(matches!(refused, NanocodeError::AgentStopped), || {
            format!("a closed session refused a compaction with {refused}")
        })?;
        let mut items = mock.lend().await;
        let at = mock.boundary(&mut items, load(3, 100)).await;
        expect(
            at == AtBoundary::Unchanged && mock.compactor.open().is_none(),
            || format!("a turn of a closed session met its trigger as {at:?}"),
        )?;
    }
    Ok(())
}

async fn dropped_session() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let owner = CompactionOwner::new(&mock);
    let ticket = mock.begin().await?;
    sleep(TICK).await;
    drop(owner);
    settled(&ticket, "cancelled", false).await
}

async fn stopped_turn() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let mut items = mock.lend().await;
    let mut live = Live(&mut items);
    let at = Compactor::at_boundary(&mock, &mut live, load(3, 100), std::future::ready(())).await;
    expect(
        matches!(at, Ok(AtBoundary::Unchanged)) && mock.compactor.open().is_none(),
        || "a stopped turn began a compaction".to_owned(),
    )
}

async fn lost_task() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let ticket = mock.begin().await?;
    drop(crate::host::spawned());
    let receipt = nanocode_platform::timeout(WAIT, ticket.receipt())
        .await
        .map_err(|_| "a ticket whose task was lost stays open".to_owned())?;
    expect(
        receipt.status() == "failed" && !receipt.usage.is_exact(),
        || format!("a lost ticket settled as {}", receipt.status()),
    )?;
    mock.answer.fire();
    settled(&mock.begin().await?, "installed", true).await
}

async fn typed_refusals() -> Checked {
    let (mock, _events) = Mock::open(vec![1, 2, 3], true);
    let ticket = mock.begin().await?;
    let open = mock.refused().await?;
    let engine = mock.engine();
    let running = mock
        .compactor
        .foreground(async { engine.begin(None).await.map(|_| ()) })
        .await;
    expect(
        matches!(
            open,
            NanocodeError::CompactionRefused(CompactionRefusal::TicketOpen)
        ) && matches!(
            running,
            Err(NanocodeError::CompactionRefused(
                CompactionRefusal::ForegroundRunning
            ))
        ),
        || format!("a second compaction was refused with {open} and {running:?}"),
    )?;
    settled(&ticket, "cancelled", false).await?;
    let (empty, _events) = Mock::open(Vec::new(), true);
    let nothing = empty.engine().begin(None).await;
    expect(matches!(nothing, Ok(None)), || {
        "an empty session did not answer that it has nothing to compact".to_owned()
    })
}

async fn hosts(mock: Arc<Mock>, mut rng: Rng, done: Arc<Signal>, left: Arc<AtomicU64>) {
    while !done.is_fired() {
        mock.provider_fails.set(rng.below(5) == 0);
        mock.latency
            .set(Some(Duration::from_micros(rng.below(4_000))));
        let begun = mock.engine().begin(None).await;
        sleep(Duration::from_micros(rng.below(6_000))).await;
        if let Ok(Some(ticket)) = begun {
            if rng.below(3) == 0 {
                ticket.cancel();
            }
            ticket.receipt().await;
        } else if let Some(open) = mock.compactor.open()
            && rng.below(4) == 0
        {
            open.cancel();
        }
    }
    left.fetch_sub(1, Ordering::SeqCst);
}

fn whole(items: &[u64], next: u64) -> Checked {
    let kept = match items.split_first() {
        Some((first, kept)) if *first >= SUMMARY => kept,
        _ => items,
    };
    let in_order = kept.windows(2).all(|pair| pair[1] == pair[0] + 1);
    expect(
        in_order && kept.last().is_none_or(|last| *last == next - 1),
        || format!("the history lost or repeated an item before {next}: {items:?}"),
    )
}

async fn schedules(seed: u64) -> Checked<(u64, u64)> {
    let mut rng = Rng::derive(seed, "compaction_ticket turns");
    let (mock, mut events) = Mock::open((0..10).collect(), true);
    let _host = (rng.below(2) == 0).then(|| mock.host());
    let done = Arc::new(Signal::new());
    let left = Arc::new(AtomicU64::new(2));
    for host in 0..2 {
        let rng = Rng::derive(seed, &format!("compaction_ticket host {host}"));
        nanocode_platform::spawn(hosts(
            Arc::clone(&mock),
            rng,
            Arc::clone(&done),
            Arc::clone(&left),
        ));
    }
    let mut next = 10;
    let turns = 40;
    for turn in 0..turns {
        let mut items = mock.lend().await;
        whole(&items, next)?;
        let id = format!("turn-{turn}");
        mock.compactor.turn_started(&id, items.len());
        for _ in 0..rng.below(6) {
            items.push(next);
            next += 1;
            let load = ContextLoad {
                input: items.len() as u64,
                window: 24,
                trigger: Some(12),
            };
            let stop = rng.below(8) == 0;
            let stopped = async move {
                match stop {
                    true => sleep(TICK).await,
                    false => std::future::pending().await,
                }
            };
            let mut live = Live(&mut items);
            let boundary = Compactor::at_boundary(&mock, &mut live, load, stopped);
            let reached = match rng.below(12) {
                0 => {
                    let within = Duration::from_micros(rng.below(2_000));
                    nanocode_platform::timeout(within, boundary).await.ok()
                }
                _ => Some(boundary.await),
            };
            if let Some(Ok(AtBoundary::Overflow)) = reached {
                let summary = SUMMARY + mock.paid.fetch_add(1, Ordering::SeqCst);
                let items = &mut items;
                mock.compactor
                    .foreground(async move {
                        items.clear();
                        items.push(summary);
                        Ok(())
                    })
                    .await
                    .map_err(|error| format!("foreground: {error}"))?;
            }
            whole(&items, next)?;
            sleep(Duration::from_micros(rng.below(1_500))).await;
        }
        mock.compactor.turn_ended(&id, items.len());
        mock.rest(items);
        sleep(Duration::from_micros(rng.below(1_500))).await;
    }
    done.fire();
    while left.load(Ordering::SeqCst) > 0 {
        sleep(TICK).await;
    }
    if let Some(open) = mock.compactor.close() {
        open.receipt().await;
    }
    let (mut open, mut tickets) = (false, 0);
    for (kind, payload) in drained(&mut events)? {
        let starts = kind == AgentEventKind::CompactionStarted;
        expect(starts != open, || {
            format!("the stream holds {payload} while a ticket is open: {open}")
        })?;
        open = starts;
        tickets += u64::from(starts);
    }
    expect(!open, || "a ticket started and never settled".to_owned())?;
    Ok((tickets, turns))
}

fn check(
    seed: u64,
    clock: &Arc<Clock>,
    name: &str,
    work: impl Future<Output = Checked<(u64, u64)>>,
) -> Checked<(u64, u64)> {
    let label = format!("compaction_ticket {name}");
    match epoch(seed, clock, &label, work) {
        (Ended::Finished, Some(Ok(counted))) => Ok(counted),
        (Ended::Finished, Some(Err(error))) => Err(format!("{name}: {error}")),
        (ended, _) => Err(format!("{name}: ended {ended:?} without a result")),
    }
}

fn run_checks(
    seed: u64,
    mutation: CompactionTicketMutation,
) -> Checked<(u64, CompactionTicketStats)> {
    mutation.apply();
    let clock = Clock::new();
    crate::host::enter(seed, &clock);
    let mut stats = CompactionTicketStats::default();
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    macro_rules! cases {
        ($($case:ident),* $(,)?) => {
            $(
                let work = async { $case().await.map(|()| (0, 0)) };
                match check(seed, &clock, stringify!($case), work) {
                    Ok(_) => stats.cases += 1,
                    Err(error) => wrong.push(error),
                }
            )*
        };
    }
    cases!(
        outcomes,
        marks,
        written_turns,
        attempts,
        attempts_after_install,
        cancelled_attempt,
        overtaken_attempt,
        refused_attempt,
        transient,
        summary_fails_over_window,
        waits,
        stop_during_render,
        answers,
        failed_answers,
        stale,
        idle_error,
        unresolved_install,
        closed,
        dropped_session,
        stopped_turn,
        lost_task,
        typed_refusals,
    );
    {
        use overflow::*;
        cases!(
            overflow_once,
            overflow_cancels_open,
            overflow_stops,
            overflow_after_failed_summary,
            overflow_empty_tail,
            overflow_failed_render,
            overflow_transient,
        );
    }
    match check(seed, &clock, "schedules", schedules(seed)) {
        Ok((tickets, turns)) => {
            stats.cases += 1;
            stats.tickets += tickets;
            stats.turns += turns;
            digest = fnv(digest, format!("{tickets} {}", clock.now_ns()).as_bytes());
        }
        Err(error) => wrong.push(error),
    }
    CompactionTicketMutation::NONE.apply();
    match wrong.is_empty() {
        true => Ok((digest, stats)),
        false => Err(wrong.join(" | ")),
    }
}

pub fn judge(
    seed: u64,
    mutation: CompactionTicketMutation,
    twice: bool,
    verbose: bool,
    totals: &mut CompactionTicketStats,
) -> Option<String> {
    let (digest, stats) = match run_checks(seed, mutation) {
        Ok(first) => first,
        Err(error) => return Some(format!("compaction_ticket :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} compaction_ticket stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match run_checks(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "compaction_ticket :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("compaction_ticket :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: CompactionTicketMutation) -> String {
    let mut command = format!("nanocode-sim --scenario compaction_ticket --seed {seed}");
    if mutation != CompactionTicketMutation::NONE {
        command.push_str(" --mutation ");
        command.push_str(mutation.name());
    }
    command
}

pub fn report(
    seeds: &Range<u64>,
    passed: u64,
    failed: u64,
    twice: bool,
    mutation: CompactionTicketMutation,
    totals: &CompactionTicketStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=compaction_ticket mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    if mutation == CompactionTicketMutation::NONE {
        return match failed {
            0 => ExitCode::SUCCESS,
            _ => ExitCode::FAILURE,
        };
    }
    if failed > 0 {
        println!("MUTATION {} caught by {failed} seeds", mutation.name());
        ExitCode::SUCCESS
    } else {
        println!("MUTATION {} NOT caught", mutation.name());
        ExitCode::FAILURE
    }
}
