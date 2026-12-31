mod overflow;
mod stage;

use std::{
    collections::BTreeMap,
    future::Future,
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

use nanocode::{
    ClaudeModel, ForkRequest, NanocodeError, Thinking,
    claude::{
        durability::{ClaudeFold, Trigger, refusal},
        sim::Mutation as Claude,
    },
    compaction::{CompactionReceipt, CompactionTicket},
};
use nanocode_agent::gate_log_sim::Mutation as TurnLog;
use nanocode_agent_core::{
    CompactionRefusal, ExecutionPolicyDisposition, backend::sim::Mutation as Engine,
};
use nanocode_durability_core::{FactLog, Folded, RewindError, sim::Mutation as Facts};
use nanocode_platform::sleep;
use nanocode_types_core::events::AgentEventKind;
use serde::Deserialize;
use serde_json::{Value, value::RawValue};
use stage::{
    Answer, BATCHES, Checked, EXHAUST, FALLBACK_MODEL, HOLD, HUGE, Login, Medium, Options,
    PacedGates, REFUSE, RELEASE, REST, SEARCH, SESSION, SIZE, SLOW, SLOWED, SPENT, Session, Store,
    TOO_LONG, TOOLS, UNSIGNED, Wire, facts, marks, open,
};

use crate::{
    executor::{Clock, Ended},
    hosttext::{Host, Render},
    rng::{FNV_OFFSET, Rng, fnv},
    steercarry::epoch,
};

const MAIN_MODEL: &str = "claude-sonnet-4-6";
const TRIGGER: u64 = 100_000;
const OVER_TRIGGER: u64 = 120_000;
const OVER_DEFAULT_TRIGGER: u64 = 190_000;
const CACHE_LOOKBACK: usize = 20;
const WIDE: u64 = 22;
const LONG: usize = 12;
const TINY_WINDOW: u64 = 100;
const SEALED: usize = 1_800;
const RULES_A: &str = "You keep the ledger.\nRULE_A keep entries short.";
const RULES_B: &str = "You keep the ledger.\nRULE_B keep entries terse.";
const UNDONE: &str = "applies as it is written";
const SECTIONS_CHANGED: &str = "The following changed since it was first sent in this conversation. The earlier text above stays as sent; where they differ, the current version below is the one in effect.\nA section of your instructions was updated:\n";
const SECTION_CHANGED: &str = "\nA section of your instructions was updated:\n";
const PROJECT_A: &str = "PROJECT_A keep the ledger in one file.";
const PROJECT_B: &str = "PROJECT_B keep the ledger in two files.";
const RULES_C: &str = "You keep the ledger.\nRULE_C keep entries dated.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Broken {
    Claude(Claude),
    Engine(Engine),
    Facts(Facts),
    TurnLog(TurnLog),
}

const MUTATIONS: &[(&str, Broken)] = &[
    (
        "reopen_packs_boundary",
        Broken::Claude(Claude::ReopenPacksBoundary),
    ),
    (
        "install_drops_tail",
        Broken::Claude(Claude::InstallDropsTail),
    ),
    (
        "install_forgets_effort",
        Broken::Claude(Claude::InstallForgetsEffort),
    ),
    (
        "ticket_usage_in_turn",
        Broken::Claude(Claude::TicketUsageInTurn),
    ),
    (
        "tail_refusal_unread",
        Broken::Claude(Claude::TailRefusalUnread),
    ),
    (
        "recovery_forgets_install",
        Broken::Claude(Claude::RecoveryForgetsInstall),
    ),
    (
        "resume_estimates_context",
        Broken::Claude(Claude::ResumeEstimatesContext),
    ),
    (
        "rewound_tail_refusal_read",
        Broken::Claude(Claude::RewoundTailRefusalRead),
    ),
    (
        "summary_cut_off_exact",
        Broken::Claude(Claude::SummaryCutOffExact),
    ),
    (
        "summary_keeps_cut_id",
        Broken::Claude(Claude::SummaryKeepsCutId),
    ),
    ("summary_repins", Broken::Claude(Claude::SummaryRepins)),
    (
        "rendered_instructions_dropped",
        Broken::Engine(Engine::RenderedInstructionsDropped),
    ),
    (
        "earlier_answer_wins",
        Broken::Engine(Engine::EarlierAnswerWins),
    ),
    (
        "told_outlives_history",
        Broken::Claude(Claude::ToldOutlivesHistory),
    ),
    (
        "standing_notice_withdrawn",
        Broken::Engine(Engine::StandingNoticeWithdrawn),
    ),
    (
        "stored_notices_unread",
        Broken::Claude(Claude::StoredNoticesUnread),
    ),
    (
        "stored_words_trusted",
        Broken::Claude(Claude::StoredWordsTrusted),
    ),
    (
        "combined_notice_unread",
        Broken::Claude(Claude::CombinedNoticeUnread),
    ),
    (
        "unloaded_notices_read",
        Broken::Claude(Claude::UnloadedNoticesRead),
    ),
    ("tail_turns_unread", Broken::Facts(Facts::TailTurnsUnread)),
    (
        "cut_built_before_append",
        Broken::Facts(Facts::CutBuiltBeforeAppend),
    ),
    ("stale_installed", Broken::Engine(Engine::StaleInstalled)),
    (
        "threshold_reattempted",
        Broken::Engine(Engine::ThresholdReattempted),
    ),
    (
        "turn_waits_for_summary",
        Broken::Engine(Engine::TurnWaitsForSummary),
    ),
    (
        "ticket_usage_dropped",
        Broken::Engine(Engine::TicketUsageDropped),
    ),
    (
        "unresolved_install_runs_on",
        Broken::Claude(Claude::UnresolvedInstallRunsOn),
    ),
    (
        "transient_compacts",
        Broken::Engine(Engine::TransientCompacts),
    ),
    (
        "dropped_session_compacts",
        Broken::Engine(Engine::DroppedSessionCompacts),
    ),
    (
        "transient_refusal_escapes",
        Broken::Engine(Engine::TransientRefusalEscapes),
    ),
    (
        "admitted_turn_unmarked",
        Broken::Engine(Engine::AdmittedTurnUnmarked),
    ),
    (
        "resumed_turn_marked",
        Broken::TurnLog(TurnLog::ResumedTurnMarked),
    ),
    (
        "resent_turn_marked",
        Broken::TurnLog(TurnLog::ResentTurnMarked),
    ),
    ("overtaken_counts", Broken::Engine(Engine::OvertakenCounts)),
    (
        "blocked_install_stops",
        Broken::Claude(Claude::BlockedInstallStops),
    ),
    (
        "unfinished_turn_ignored",
        Broken::Claude(Claude::UnfinishedTurnIgnored),
    ),
    (
        "cut_splits_server_call",
        Broken::Claude(Claude::CutSplitsServerCall),
    ),
    (
        "summary_keeps_login",
        Broken::Claude(Claude::SummaryKeepsLogin),
    ),
    (
        "repin_forgets_install",
        Broken::Claude(Claude::RepinForgetsInstall),
    ),
    (
        "checkpoint_drops_pin",
        Broken::Claude(Claude::CheckpointDropsPin),
    ),
    (
        "recovery_forgets_rapid",
        Broken::Claude(Claude::RecoveryForgetsRapid),
    ),
    (
        "summary_prompt_moves_notice",
        Broken::Claude(Claude::SummaryPromptMovesNotice),
    ),
    (
        "overflow_cuts_reply",
        Broken::Claude(Claude::OverflowCutsReply),
    ),
    (
        "overflow_forgets_prompt",
        Broken::Claude(Claude::OverflowForgetsPrompt),
    ),
    (
        "exhausted_counts_as_answer",
        Broken::Claude(Claude::ExhaustedCountsAsAnswer),
    ),
    (
        "empty_tail_summarized_again",
        Broken::Engine(Engine::EmptyTailSummarizedAgain),
    ),
    (
        "stopped_overflow_installs",
        Broken::Engine(Engine::StoppedOverflowInstalls),
    ),
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PreparedCompactionMutation(Option<(&'static str, Broken)>);

impl PreparedCompactionMutation {
    pub const NONE: Self = Self(None);

    pub const fn name(self) -> &'static str {
        match self.0 {
            Some((name, _)) => name,
            None => "none",
        }
    }

    pub(crate) fn all() -> impl Iterator<Item = Self> {
        MUTATIONS.iter().copied().map(|found| Self(Some(found)))
    }

    fn apply(self) {
        let broken = self.0.map(|(_, broken)| broken);
        nanocode::claude::sim::mutate(match broken {
            Some(Broken::Claude(mutation)) => mutation,
            _ => Claude::None,
        });
        nanocode_agent_core::backend::sim::mutate(match broken {
            Some(Broken::Engine(mutation)) => mutation,
            _ => Engine::None,
        });
        nanocode_durability_core::sim::mutate(match broken {
            Some(Broken::Facts(mutation)) => mutation,
            _ => Facts::None,
        });
        nanocode_agent::gate_log_sim::mutate(match broken {
            Some(Broken::TurnLog(mutation)) => mutation,
            _ => TurnLog::None,
        });
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PreparedCompactionStats {
    pub cases: u64,
    pub requests: u64,
}

impl PreparedCompactionStats {
    pub const fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.requests += other.requests;
    }
}

struct Run {
    seed: u64,
    clock: Arc<Clock>,
    label: String,
}

impl Run {
    fn act<T>(&self, step: &str, work: impl Future<Output = Checked<T>>) -> Checked<T> {
        let label = format!("prepared_compaction {} {step}", self.label);
        match epoch(self.seed, &self.clock, &label, work) {
            (Ended::Finished, Some(done)) => done.map_err(|error| format!("{step}: {error}")),
            (ended, _) => Err(format!("{step}: ended {ended:?} without a result")),
        }
    }

    fn medium(&self, store: Store, paced: bool) -> Medium {
        let pace = paced.then(|| Rng::derive(self.seed, &format!("{} pace", self.label)));
        Medium::new(store, self.seed, &self.clock, pace)
    }
}

fn run<T>(seed: u64, label: String, work: impl FnOnce(&Run) -> Checked<T>) -> Checked<T> {
    let clock = Clock::new();
    crate::host::entered(seed, &clock, || {
        let run = Run {
            seed,
            clock: Arc::clone(&clock),
            label,
        };
        work(&run).map_err(|error| format!("{}: {error}", run.label))
    })
}

fn require(holds: bool, wrong: impl FnOnce() -> String) -> Checked {
    match holds {
        true => Ok(()),
        false => Err(wrong()),
    }
}

fn next_uuid(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    (0..bytes.len().saturating_sub(35)).find(|&at| {
        bytes[at..at + 36]
            .iter()
            .enumerate()
            .all(|(index, byte)| match index {
                8 | 13 | 18 | 23 => *byte == b'-',
                _ => byte.is_ascii_hexdigit(),
            })
    })
}

fn renamed(text: &str) -> String {
    let mut names: Vec<&str> = Vec::new();
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = next_uuid(rest) {
        let uuid = &rest[at..at + 36];
        out.push_str(&rest[..at]);
        let index = names
            .iter()
            .position(|name| *name == uuid)
            .unwrap_or_else(|| {
                names.push(uuid);
                names.len() - 1
            });
        out.push_str(&format!("uuid-{index}"));
        rest = &rest[at + 36..];
    }
    out.push_str(rest);
    out
}

fn same(what: &str, left: &str, right: &str) -> Checked {
    let (left, right) = (renamed(left), renamed(right));
    if left == right {
        return Ok(());
    }
    let at = left
        .bytes()
        .zip(right.bytes())
        .take_while(|(left, right)| left == right)
        .count();
    let window = |text: &str| {
        String::from_utf8_lossy(
            &text.as_bytes()[at.saturating_sub(120)..(at + 160).min(text.len())],
        )
        .into_owned()
    };
    Err(format!(
        "{what}: lengths {} and {}, first difference at byte {at}: {:?} and {:?}",
        left.len(),
        right.len(),
        window(&left),
        window(&right)
    ))
}

fn parsed(body: &str) -> Checked<Value> {
    serde_json::from_str(body).map_err(|error| format!("a request is not JSON: {error}"))
}

fn history(body: &str) -> Checked<Vec<String>> {
    Ok(marks(&parsed(body)?["messages"].to_string()))
}

fn effort(body: &str) -> Checked<Value> {
    let body = parsed(body)?;
    let inline = body["messages"].as_array().and_then(|messages| {
        messages
            .iter()
            .rev()
            .map(|message| &message["output_config"]["effort"])
            .find(|effort| !effort.is_null())
    });
    Ok(inline.unwrap_or(&body["output_config"]["effort"]).clone())
}

fn summarized(control: &[String], kept: usize) -> Vec<String> {
    std::iter::once("sum".to_owned())
        .chain(control.iter().skip(kept).cloned())
        .collect()
}

fn position(marks: &[String], mark: &str) -> Checked<usize> {
    marks
        .iter()
        .position(|held| held == mark)
        .ok_or_else(|| format!("{mark} is not in {marks:?}"))
}

async fn receipt(ticket: &CompactionTicket, status: &str) -> Checked<Arc<CompactionReceipt>> {
    let receipt = ticket.receipt().await;
    require(receipt.status() == status, || {
        format!(
            "the compaction settled {} ({}), not {status}",
            receipt.status(),
            match &receipt.outcome {
                nanocode::compaction::CompactionOutcome::Failed(failure) => failure.to_string(),
                _ => String::new(),
            }
        )
    })?;
    Ok(receipt)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Plain,
    Tools(u64),
    Steered(u64),
    Cancelled,
}

impl Shape {
    fn asks(self) -> String {
        match self {
            Self::Plain => String::new(),
            Self::Tools(calls) | Self::Steered(calls) => format!("{TOOLS}{calls}"),
            Self::Cancelled => HOLD.to_owned(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Begin {
    Idle,
    MidTurn,
    Threshold,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Release {
    Idle,
    MidTurn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    Live,
    Closed,
    CrashedBeforeInstall,
    CrashedAfterInstall,
    CrashedBeforeNextRequest,
}

impl End {
    const fn installs(self) -> bool {
        !matches!(self, Self::CrashedBeforeInstall)
    }
}

#[derive(Clone, Debug)]
struct Plan {
    options: Options,
    server: bool,
    store: Store,
    lowers: bool,
    turns: Vec<Shape>,
    cut: usize,
    begin: Begin,
    release: Release,
}

impl Plan {
    fn asks(&self, index: usize) -> String {
        let shape = self.turns.get(index).copied().unwrap_or(Shape::Plain);
        let size = self.begin == Begin::Threshold && index + 1 == self.cut;
        match size {
            true => format!("{} {SIZE}{OVER_TRIGGER}", shape.asks()),
            false => shape.asks(),
        }
    }

    fn begins_mid_turn(&self) -> bool {
        match self.begin {
            Begin::Idle => false,
            Begin::MidTurn => true,
            Begin::Threshold => self.turns[self.cut - 1] != Shape::Plain,
        }
    }

    fn kept(&self, marks: &[String]) -> Checked<usize> {
        match self.begins_mid_turn() {
            true => position(marks, &format!("p{}", self.cut - 1)).map(|at| at + 1),
            false => position(marks, &format!("p{}", self.cut)),
        }
    }

    const fn reopened(&self) -> Options {
        Options {
            thinking: match self.lowers {
                true => Thinking::Medium,
                false => self.options.thinking,
            },
            ..self.options
        }
    }
}

struct Played {
    bodies: Vec<Arc<str>>,
    summaries: Vec<Arc<str>>,
    usages: BTreeMap<usize, u64>,
    events: Vec<Value>,
    last: Option<u64>,
}

impl Played {
    fn history(&self) -> Checked<Vec<String>> {
        history(self.bodies.last().ok_or("nothing was sent")?)
    }
}

struct Script<'a> {
    plan: &'a Plan,
    wire: &'a Arc<Wire>,
    medium: &'a Medium,
    end: Option<End>,
    usages: BTreeMap<usize, u64>,
    events: Vec<Value>,
}

fn spent(result: &nanocode::TurnResult) -> u64 {
    result
        .usage
        .as_ref()
        .map_or(0, nanocode::TurnUsage::input_tokens)
}

impl Script<'_> {
    async fn batch(
        &mut self,
        session: &Session,
        index: usize,
        steered: bool,
    ) -> Checked<Option<nanocode::TurnResult>> {
        let plan = self.plan;
        self.wire.tools.close();
        let turn = session
            .begun(&format!("p{index}"), &plan.asks(index))
            .await?;
        sleep(REST).await;
        if self.end.is_some() && plan.begin == Begin::MidTurn && index + 1 == plan.cut {
            session.compact().await?;
        }
        if plan.release == Release::MidTurn
            && index + 1 == plan.turns.len()
            && self.end.is_some_and(End::installs)
        {
            let hangs = self.end == Some(End::CrashedBeforeNextRequest);
            self.wire.hangs.store(hangs, Ordering::Release);
            self.wire.summary.open();
            sleep(REST).await;
        }
        if steered {
            turn.steer_with_id(format!("s{index}"), format!("@@s{index}@@ and this"))
                .await
                .map_err(|error| format!("steer {index}: {error}"))?;
        }
        self.wire.tools.open();
        if self.wire.hangs.load(Ordering::Acquire) {
            sleep(REST).await;
            return Ok(None);
        }
        turn.result()
            .await
            .map(Some)
            .map_err(|error| format!("turn {index}: {error}"))
    }

    async fn turns(&mut self) -> Checked<Option<Session>> {
        let plan = self.plan;
        let mut session = open(self.wire, self.medium, plan.options, true).await?;
        if self.end.is_some() {
            self.wire.summary.close();
            if plan.begin == Begin::Threshold {
                session
                    .agent
                    .set_auto_compact_token_limit(Some(TRIGGER))
                    .await
                    .map_err(|error| format!("trigger: {error}"))?;
            }
        }
        for (index, shape) in plan.turns.iter().copied().enumerate() {
            if self.end.is_some() && plan.begin == Begin::Idle && index == plan.cut {
                session.compact().await?;
            }
            let result = match shape {
                Shape::Plain => Some(
                    session
                        .turn(&format!("p{index}"), &plan.asks(index))
                        .await?,
                ),
                Shape::Tools(_) | Shape::Steered(_) => {
                    let steered = matches!(shape, Shape::Steered(_));
                    let Some(result) = self.batch(&session, index, steered).await? else {
                        return Ok(None);
                    };
                    Some(result)
                }
                Shape::Cancelled => {
                    let turn = session
                        .begun(&format!("p{index}"), &plan.asks(index))
                        .await?;
                    sleep(REST).await;
                    turn.cancel()
                        .await
                        .map_err(|error| format!("cancel {index}: {error}"))?;
                    match turn.result().await {
                        Err(NanocodeError::TurnCancelled) => None,
                        Err(error) => return Err(format!("cancelled turn {index}: {error}")),
                        Ok(_) => return Err(format!("cancelled turn {index} completed")),
                    }
                }
            };
            if let Some(result) = result {
                self.usages.insert(index, spent(&result));
            }
            if plan.lowers && index == 0 {
                session
                    .agent
                    .set_thinking(Thinking::Medium)
                    .await
                    .map_err(|error| format!("lower the effort: {error}"))?;
            }
        }
        if self.end.is_some() && plan.begin == Begin::Idle && plan.cut == plan.turns.len() {
            session.compact().await?;
        }
        if self.end.is_some_and(End::installs) {
            self.wire.summary.open();
            let open = session
                .agent
                .open_compaction()
                .map_err(|error| format!("open compaction: {error}"))?;
            if let Some(ticket) = open {
                receipt(&ticket, "installed").await?;
            }
            self.events = session.seen()?;
        }
        Ok(Some(session))
    }

    async fn probe(&mut self, session: Session) -> Checked<Option<u64>> {
        let index = self.plan.turns.len();
        let result = session.turn(&format!("p{index}"), "").await?;
        self.usages.insert(index, spent(&result));
        let last = session
            .agent
            .last_compaction()
            .map_err(|error| format!("last compaction: {error}"))?
            .map(|last| last.usage.reported().input_tokens());
        session.close().await?;
        Ok(last)
    }
}

fn play(run: &Run, plan: &Plan, end: Option<End>) -> Checked<(Played, Medium)> {
    let wire = Wire::new(plan.server);
    let medium = run.medium(plan.store, false);
    let mut script = Script {
        plan,
        wire: &wire,
        medium: &medium,
        end,
        usages: BTreeMap::new(),
        events: Vec::new(),
    };
    let live = matches!(end, None | Some(End::Live));
    let mut last = run.act("script", async {
        let Some(session) = script.turns().await? else {
            return Ok(None);
        };
        match end {
            None | Some(End::Live) => script.probe(session).await,
            Some(End::Closed) => session.close().await.map(|()| None),
            Some(_) => Ok(None),
        }
    })?;
    if !live {
        wire.hangs.store(false, Ordering::Release);
        last = run.act("reopen", async {
            let session = open(&wire, &medium, plan.reopened(), false).await?;
            if end == Some(End::CrashedBeforeNextRequest) {
                let index = plan.turns.len() - 1;
                let result = session
                    .turn(&format!("p{index}"), &plan.asks(index))
                    .await?;
                script.usages.insert(index, spent(&result));
            }
            script.probe(session).await
        })?;
    }
    let Script { usages, events, .. } = script;
    let played = Played {
        bodies: wire.sent(false),
        summaries: wire.sent(true),
        usages,
        events,
        last,
    };
    Ok((played, medium))
}

fn settled_once(plan: &Plan, events: &[Value]) -> Checked {
    let [started, settled] = events else {
        return Err(format!(
            "one compaction reported {} events: {events:?}",
            events.len()
        ));
    };
    require(
        started["compaction_id"] == settled["compaction_id"]
            && settled["status"] == "installed"
            && settled["usage"]["exact"]["input_tokens"] == SPENT,
        || format!("the compaction started as {started} and settled as {settled}"),
    )?;
    let empty = plan.cut == plan.turns.len() && !plan.begins_mid_turn();
    require((settled["tail"]["items"] == 0) == empty, || {
        format!("the installed tail is {}", settled["tail"])
    })
}

fn compare(plan: &Plan, control: &Played, end: End, mut played: Played) -> Checked<Arc<str>> {
    let sum = |body: &Arc<str>| body.contains("@@sum@@");
    let all = control.history()?;
    let kept = plan.kept(&all)?;
    let mut first = played.bodies.iter().position(sum);
    if end == End::CrashedBeforeNextRequest {
        let at = first.ok_or("the turn sent no request after the install")?;
        let hung = played.bodies.remove(at);
        let sent = played.bodies.get(at).ok_or("the turn did not resume")?;
        require(history(&hung)? == history(sent)?, || {
            "the resumed turn sent another history".to_owned()
        })?;
        first = Some(at);
    }
    let requests = control.bodies.len();
    require(played.bodies.len() == requests, || {
        format!(
            "{} requests, not the control's {requests}",
            played.bodies.len()
        )
    })?;
    let expected = end.installs().then(|| match plan.release {
        Release::Idle => requests - 1,
        Release::MidTurn => requests - 2,
    });
    require(first == expected, || {
        format!("the install reached request {first:?}, not {expected:?}")
    })?;
    let first = first.unwrap_or(requests);
    for (index, (body, control)) in played.bodies.iter().zip(&control.bodies).enumerate() {
        if index < first {
            same(
                &format!("request {index} beside the summary"),
                control,
                body,
            )?;
            continue;
        }
        let expected = summarized(&history(control)?, kept);
        let sent = history(body)?;
        require(sent == expected, || {
            format!("request {index} carries {sent:?}, not {expected:?}")
        })?;
        let (before, after) = (effort(control)?, effort(body)?);
        require(before == after, || {
            format!("request {index} runs at effort {after}, not {before}")
        })?;
    }
    for (index, usage) in &played.usages {
        let expected = control.usages.get(index);
        require(expected == Some(usage), || {
            format!("turn {index} reports {usage} input tokens, not {expected:?}")
        })?;
    }
    if end.installs() {
        let body = played.summaries.last().ok_or("no summary was requested")?;
        let sent = history(body)?;
        require(sent == all[..kept], || {
            format!("the summary covers {sent:?}, not {:?}", &all[..kept])
        })?;
        require(played.last == Some(SPENT), || {
            format!(
                "the session reports {:?} as its last compaction",
                played.last
            )
        })?;
    } else {
        require(played.last.is_none(), || {
            format!("a lost ticket left {:?} as an installed one", played.last)
        })?;
    }
    if !matches!(
        end,
        End::CrashedBeforeInstall | End::CrashedBeforeNextRequest
    ) {
        settled_once(plan, &played.events)?;
    }
    played
        .bodies
        .pop()
        .ok_or_else(|| "the last request is missing".to_owned())
}

async fn rewound(gates: &Arc<PacedGates>, turn: &str) -> Result<Vec<String>, RewindError> {
    let facts = facts(gates);
    let log = facts.log(SESSION);
    let store = |error: String| {
        RewindError::Store(nanocode_durability_core::StoreError::NotCommitted(error))
    };
    log.claim()
        .await
        .map_err(|error| store(error.to_string()))?;
    let (_, dropped) = Folded::<ClaudeFold>::rewind(&*log, turn, ClaudeFold::rewound).await?;
    log.ack().await.map_err(|error| store(error.to_string()))?;
    Ok(dropped)
}

fn rewinds(run: &Run, plan: &Plan, control: &Played, medium: &Medium, target: usize) -> Checked {
    let gates = medium.gates()?;
    let wire = Wire::new(plan.server);
    let turn = format!("p{target}");
    let dropped = run.act("rewind", async { Ok(rewound(gates, &turn).await) })?;
    if target < plan.cut {
        return match dropped {
            Err(RewindError::Refused(_) | RewindError::UnknownTurn(_)) => Ok(()),
            other => Err(format!(
                "a rewind to {turn}, inside the summary, gave {other:?}"
            )),
        };
    }
    let dropped = dropped.map_err(|error| format!("rewind to {turn}: {error:?}"))?;
    let expected: Vec<String> = (target..=plan.turns.len())
        .map(|index| format!("p{index}"))
        .collect();
    require(dropped == expected, || {
        format!("a rewind to {turn} dropped {dropped:?}, not {expected:?}")
    })?;
    let next = format!("p{}", plan.turns.len() + 1);
    run.act("after the rewind", async {
        let session = open(&wire, medium, plan.reopened(), false).await?;
        session.turn(&next, "").await?;
        session.close().await
    })?;
    let all = control.history()?;
    let mut expected = summarized(&all[..position(&all, &turn)?], plan.kept(&all)?);
    expected.push(next);
    let sent = history(&wire.last(false)?)?;
    require(sent == expected, || {
        format!("after a rewind to {turn} the request carries {sent:?}, not {expected:?}")
    })
}

fn script(seed: u64, name: &str, after: &[Shape], flight: bool) -> Checked<u64> {
    let mut rng = Rng::derive(seed, &format!("prepared_compaction {name}"));
    let model = [
        ClaudeModel::Sonnet46,
        ClaudeModel::Opus55,
        ClaudeModel::Haiku55,
    ][rng.pick(3)];
    let begin = match (rng.pick(3), after.is_empty()) {
        (0, _) => Begin::MidTurn,
        (1, false) => Begin::Threshold,
        _ => Begin::Idle,
    };
    let mut turns = vec![Shape::Plain; rng.range(1, 3) as usize];
    let last = match begin {
        Begin::MidTurn => Shape::Tools(rng.range(1, 4)),
        _ => [Shape::Plain, Shape::Tools(2)][rng.pick(2)],
    };
    turns.push(last);
    let cut = turns.len();
    turns.extend(after);
    let plan = Plan {
        options: Options {
            model,
            instructions: RULES_A,
            project: None,
            thinking: Thinking::High,
            audit: false,
            login: Login::Key,
            searches: false,
            window: None,
            user_settings: None,
            fallback: nanocode::claude::RefusalFallbackScope::ReturnOnce,
            diagnostics: false,
        },
        server: rng.pick(2) == 0,
        store: [Store::Gates, Store::Sql][rng.pick(2)],
        lowers: model == ClaudeModel::Opus55,
        turns,
        cut,
        begin,
        release: match flight {
            true => Release::MidTurn,
            false => Release::Idle,
        },
    };
    let label = |part: &str| format!("{name} {part} {plan:?}");
    let (control, _) = run(seed, label("control"), |run| play(run, &plan, None))?;
    let crash = match flight {
        true => End::CrashedBeforeNextRequest,
        false => End::CrashedAfterInstall,
    };
    let mut requests = control.bodies.len();
    let mut probes = Vec::new();
    for end in [End::Live, End::Closed, crash, End::CrashedBeforeInstall] {
        let target = cut.saturating_sub(1) + rng.pick(plan.turns.len() + 2 - cut);
        let probe = run(seed, label(&format!("{end:?}")), |run| {
            let (played, medium) = play(run, &plan, Some(end))?;
            requests += played.bodies.len() + played.summaries.len();
            let probe = compare(&plan, &control, end, played)?;
            if end == End::Closed && plan.store == Store::Gates {
                rewinds(run, &plan, &control, &medium, target)?;
            }
            Ok(probe)
        })?;
        if end.installs() && end != End::CrashedBeforeNextRequest {
            probes.push(probe);
        }
    }
    for pair in probes.windows(2) {
        same(&label("the reopened session"), &pair[0], &pair[1])?;
    }
    Ok(requests as u64)
}

#[derive(Deserialize)]
struct RawRequest<'a> {
    #[serde(borrow)]
    model: &'a RawValue,
    #[serde(borrow, default)]
    system: Option<&'a RawValue>,
    #[serde(borrow, default)]
    tools: Option<&'a RawValue>,
    #[serde(borrow, default)]
    thinking: Option<&'a RawValue>,
    #[serde(borrow, default)]
    output_config: Option<&'a RawValue>,
    #[serde(borrow, default)]
    tool_choice: Option<&'a RawValue>,
    #[serde(borrow, default)]
    cache_control: Option<&'a RawValue>,
    #[serde(borrow)]
    messages: Vec<RawMessage<'a>>,
}

#[derive(Deserialize)]
struct RawMessage<'a> {
    #[serde(borrow)]
    role: &'a RawValue,
    #[serde(borrow, default)]
    content: Option<&'a RawValue>,
    #[serde(borrow, default)]
    output_config: Option<&'a RawValue>,
}

struct Prefix {
    fixed: Vec<String>,
    blocks: Vec<String>,
    breakpoints: Vec<usize>,
    messages: usize,
}

const BREAKPOINT: &str = ",\"cache_control\":{";

impl Prefix {
    fn of(body: &str) -> Checked<Self> {
        let request: RawRequest<'_> =
            serde_json::from_str(body).map_err(|error| format!("a request: {error}"))?;
        let raw = |value: Option<&RawValue>| value.map_or("", RawValue::get).to_owned();
        let mut blocks = Vec::new();
        let mut breakpoints = Vec::new();
        for message in &request.messages {
            let content = message.content.map_or("[]", RawValue::get);
            let parts: Vec<&str> = match content.starts_with('[') {
                true => serde_json::from_str::<Vec<&RawValue>>(content)
                    .map_err(|error| format!("message content: {error}"))?
                    .into_iter()
                    .map(RawValue::get)
                    .collect(),
                false => vec![content],
            };
            for part in parts {
                let bare = match part.split_once(BREAKPOINT) {
                    Some((head, rest)) => {
                        let (_, tail) = rest.split_once('}').ok_or("an open breakpoint")?;
                        breakpoints.push(blocks.len());
                        format!("{head}{tail}")
                    }
                    None => part.to_owned(),
                };
                blocks.push(format!("{} {bare}", message.role.get()));
            }
            if let Some(config) = message.output_config {
                blocks.push(format!("{} {}", message.role.get(), config.get()));
            }
        }
        if request.cache_control.is_some() {
            breakpoints.extend(blocks.len().checked_sub(1));
        }
        Ok(Self {
            fixed: vec![
                request.model.get().to_owned(),
                raw(request.system),
                raw(request.tools),
                raw(request.thinking),
                raw(request.output_config),
                raw(request.tool_choice),
            ],
            blocks,
            breakpoints,
            messages: request.messages.len(),
        })
    }
}

fn reads_cache(live: &str, summary: &str) -> Checked<Prefix> {
    let (live, summary) = (Prefix::of(live)?, Prefix::of(summary)?);
    for (live, summary) in live.fixed.iter().zip(&summary.fixed) {
        same("the summary's fixed prefix", live, summary)?;
    }
    let written = *live
        .breakpoints
        .last()
        .ok_or("the live request marks no message for the cache")?;
    require(
        summary.blocks.get(..=written) == live.blocks.get(..=written),
        || {
            let at = live
                .blocks
                .iter()
                .zip(&summary.blocks)
                .take_while(|(live, summary)| live == summary)
                .count();
            format!(
                "the summary leaves the live request at block {at} of {written}: {:?} and {:?}",
                live.blocks.get(at),
                summary.blocks.get(at)
            )
        },
    )?;
    require(
        summary
            .breakpoints
            .iter()
            .any(|read| (written..written + CACHE_LOOKBACK).contains(read)),
        || {
            format!(
                "the summary reads the cache at blocks {:?}, the live request wrote {written}",
                summary.breakpoints
            )
        },
    )?;
    Ok(live)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reopen {
    Same,
    System,
    Effort,
    LostTool,
}

fn cached(seed: u64, name: &str, reopen: Option<Reopen>, running: bool) -> Checked<u64> {
    let mut rng = Rng::derive(seed, &format!("prepared_compaction {name}"));
    let options = Options {
        model: [
            ClaudeModel::Sonnet46,
            ClaudeModel::Opus55,
            ClaudeModel::Haiku55,
        ][rng.pick(3)],
        instructions: RULES_A,
        project: None,
        thinking: Thinking::High,
        audit: true,
        login: Login::Key,
        searches: false,
        window: None,
        user_settings: None,
        fallback: nanocode::claude::RefusalFallbackScope::ReturnOnce,
        diagnostics: false,
    };
    let server = rng.pick(2) == 0;
    let store = match (reopen, rng.pick(2)) {
        (Some(Reopen::Effort), _) | (_, 0) => Store::Gates,
        _ => Store::Sql,
    };
    run(
        seed,
        format!("{name} {options:?} {store:?} {server}"),
        |run| {
            let wire = Wire::new(server);
            let medium = run.medium(store, false);
            let live = run.act("turns", async {
                let session = open(&wire, &medium, options, true).await?;
                let long = match reopen {
                    Some(_) => LONG,
                    None => 1,
                };
                for index in 0..long {
                    session
                        .turn(&format!("p{index}"), &format!("{TOOLS}1"))
                        .await?;
                }
                session.turn("p90", &format!("{TOOLS}{WIDE}")).await?;
                if reopen.is_none() && !running {
                    session.compact().await?;
                    return wire.last(false);
                }
                wire.tools.close();
                let turn = session.begun("p91", &format!("{TOOLS}{WIDE}")).await?;
                sleep(REST).await;
                if running {
                    session.compact().await?;
                    let live = wire.last(false)?;
                    wire.tools.open();
                    turn.result()
                        .await
                        .map_err(|error| format!("the running turn: {error}"))?;
                    return Ok(live);
                }
                let late = turn.control();
                late.end_after_tools()
                    .await
                    .map_err(|error| format!("end after the tools: {error}"))?;
                wire.tools.open();
                turn.result()
                    .await
                    .map_err(|error| format!("the ended turn: {error}"))?;
                session.close().await?;
                wire.last(false)
            })?;
            if let Some(reopen) = reopen {
                let options = Options {
                    instructions: match reopen {
                        Reopen::System => RULES_B,
                        _ => options.instructions,
                    },
                    thinking: match reopen {
                        Reopen::Effort => Thinking::Low,
                        _ => options.thinking,
                    },
                    audit: reopen != Reopen::LostTool,
                    ..options
                };
                run.act("reopen", async {
                    let session = open(&wire, &medium, options, false).await?;
                    let ticket = session.compact().await?;
                    receipt(&ticket, "installed").await?;
                    session.close().await
                })?;
            }
            let summaries = wire.sent(true);
            require(!summaries.is_empty(), || {
                "no summary was requested".to_owned()
            })?;
            for summary in &summaries {
                reads_cache(&live, summary)?;
                if reopen.is_some() {
                    let sent = Prefix::of(summary)?;
                    let body = parsed(summary)?;
                    let last = body["messages"]
                        .as_array()
                        .and_then(|messages| {
                            messages.iter().rev().find(|message| {
                                message["content"].to_string().contains("tool_result")
                            })
                        })
                        .is_some();
                    require(sent.messages >= 40 && last, || {
                        format!("the reopened history holds {} messages", sent.messages)
                    })?;
                }
            }
            Ok(wire.calls.get().len() as u64)
        },
    )
}

const fn sonnet() -> Options {
    Options {
        model: ClaudeModel::Sonnet46,
        instructions: RULES_A,
        project: None,
        thinking: Thinking::High,
        audit: false,
        login: Login::Key,
        searches: false,
        window: None,
        user_settings: None,
        fallback: nanocode::claude::RefusalFallbackScope::ReturnOnce,
        diagnostics: false,
    }
}

async fn beside(
    session: &Session,
    wire: &Wire,
    compacts: bool,
) -> Checked<Option<CompactionTicket>> {
    if !compacts {
        return Ok(None);
    }
    wire.summary.close();
    session.compact().await.map(Some)
}

async fn stopped(session: &Session) -> bool {
    let set = session.agent.set_auto_compact_token_limit(Some(TRIGGER));
    matches!(set.await, Err(NanocodeError::AgentStopped))
}

fn untouched(
    seed: u64,
    options: Options,
    name: &str,
    status: &str,
    asks: &[&str],
    check: impl Fn(&CompactionReceipt, &Wire) -> Checked,
) -> Checked<u64> {
    let sent = |compacts: bool| {
        run(seed, format!("{name} compacts={compacts}"), |run| {
            let server = seed.is_multiple_of(2);
            let wire = Wire::new(server);
            let medium = run.medium(Store::Gates, false);
            run.act("turns", async {
                let session = open(&wire, &medium, options, true).await?;
                session.turn("p0", &format!("{TOOLS}1")).await?;
                let ticket = beside(&session, &wire, compacts).await?;
                for (index, asks) in asks.iter().enumerate() {
                    session.turn(&format!("p{}", index + 1), asks).await?;
                }
                if let Some(ticket) = ticket {
                    wire.summary.open();
                    check(&*receipt(&ticket, status).await?, &wire)?;
                }
                session.turn("p9", "").await?;
                session.close().await?;
                Ok(wire.sent(false))
            })
        })
    };
    let (control, sent) = (sent(false)?, sent(true)?);
    require(control.len() == sent.len(), || {
        format!("{} requests, not {}", sent.len(), control.len())
    })?;
    for (index, (control, sent)) in control.iter().zip(&sent).enumerate() {
        same(&format!("{name} request {index}"), control, sent)?;
    }
    Ok(2 * control.len() as u64)
}

fn paid(receipt: &CompactionReceipt, wire: &Wire, exact: bool) -> Checked {
    let expected = SPENT * wire.paid.load(Ordering::SeqCst);
    let reported = receipt.usage.reported().input_tokens();
    require(
        expected > 0 && reported == expected && receipt.usage.is_exact() == exact,
        || {
            format!(
                "the receipt reports {reported} input tokens (exact {}), the provider served {expected} (exact {exact})",
                receipt.usage.is_exact()
            )
        },
    )
}

fn stale_history(seed: u64) -> Checked<u64> {
    untouched(
        seed,
        sonnet(),
        "stale history",
        "stale",
        &[UNSIGNED],
        |receipt, wire| paid(receipt, wire, true),
    )
}

fn stale_model(seed: u64) -> Checked<u64> {
    untouched(
        seed,
        Options {
            fallback: nanocode::claude::RefusalFallbackScope::Session,
            ..sonnet()
        },
        "stale model",
        "stale",
        &[REFUSE, REFUSE],
        |receipt, wire| paid(receipt, wire, true),
    )
}

fn failure(seed: u64, answer: Answer) -> Checked<u64> {
    let sent = |compacts: bool| {
        run(seed, format!("{answer:?} compacts={compacts}"), |run| {
            let wire = Wire::new(seed.is_multiple_of(2));
            wire.answer.set(answer);
            let medium = run.medium(Store::Gates, false);
            run.act("turns", async {
                let session = open(&wire, &medium, sonnet(), true).await?;
                session.turn("p0", &format!("{TOOLS}1")).await?;
                if compacts {
                    let ticket = session.compact().await?;
                    let status = match answer {
                        Answer::Hangs => {
                            ticket.cancel();
                            "cancelled"
                        }
                        _ => "failed",
                    };
                    let receipt = receipt(&ticket, status).await?;
                    paid(&receipt, &wire, answer == Answer::Refused)?;
                }
                session.turn("p1", "").await?;
                session.close().await?;
                Ok(wire.sent(false))
            })
        })
    };
    let (control, sent) = (sent(false)?, sent(true)?);
    require(control.len() == sent.len(), || {
        format!("{} requests, not {}", sent.len(), control.len())
    })?;
    for (index, (control, sent)) in control.iter().zip(&sent).enumerate() {
        same(&format!("{answer:?} request {index}"), control, sent)?;
    }
    Ok(2 * control.len() as u64)
}

fn cut_summary_retried(seed: u64) -> Checked<u64> {
    run(seed, "a summary cut before its retry".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        wire.answer.set(Answer::CutOnce);
        let medium = run.medium(Store::Gates, false);
        run.act("turns", async {
            let options = Options {
                diagnostics: true,
                ..sonnet()
            };
            let session = open(&wire, &medium, options, true).await?;
            session.turn("p0", &format!("{TOOLS}1")).await?;
            let ticket = session.compact().await?;
            paid(&*receipt(&ticket, "installed").await?, &wire, false)?;
            session.turn("p1", "").await?;
            session.close().await?;
            let sent = parsed(&wire.last(false)?)?;
            let previous = &sent["diagnostics"]["previous_message_id"];
            require(previous == "msg_sum1", || {
                format!("the request after the install names {previous}, not the installed summary")
            })?;
            Ok(wire.sent(false).len() as u64)
        })
    })
}

fn threshold_once(seed: u64) -> Checked<u64> {
    run(seed, "threshold once".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        wire.answer.set(Answer::Refused);
        let medium = run.medium(Store::Gates, false);
        run.act("turns", async {
            let mut session = open(&wire, &medium, sonnet(), true).await?;
            session
                .agent
                .set_auto_compact_token_limit(Some(TRIGGER))
                .await
                .map_err(|error| format!("trigger: {error}"))?;
            for index in 0..5 {
                let asks = format!("{TOOLS}1 {SIZE}{OVER_TRIGGER}");
                session.turn(&format!("p{index}"), &asks).await?;
                sleep(REST).await;
            }
            let events = session.seen()?;
            session.close().await?;
            settled_failed(&events)?;
            Ok(wire.calls.get().len() as u64)
        })
    })
}

fn settled_failed(events: &[Value]) -> Checked {
    match events {
        [started, settled]
            if started["trigger"] == "threshold" && settled["status"] == "failed" =>
        {
            Ok(())
        }
        events => Err(format!(
            "an unchanged history over the trigger started {} compactions: {events:?}",
            events
                .iter()
                .filter(|event| event.get("status").is_none())
                .count()
        )),
    }
}

fn tail_refusal(seed: u64) -> Checked<u64> {
    run(seed, "tail refusal".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, false);
        let model = |body: &str| Ok::<_, String>(parsed(body)?["model"].clone());
        run.act("turns", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            let ticket = beside(&session, &wire, true).await?.ok_or("no ticket")?;
            session.turn("p1", REFUSE).await?;
            require(model(&wire.last(false)?)? == FALLBACK_MODEL, || {
                "the refused turn did not fall back".to_owned()
            })?;
            session.turn("p2", "").await?;
            wire.summary.open();
            receipt(&ticket, "installed").await?;
            session.turn("p3", "").await?;
            session.close().await
        })?;
        let gates = medium.gates()?;
        let found = run.act("refusal", async {
            let facts = facts(gates);
            let replay = FactLog::replay(&*facts.log(SESSION))
                .await
                .map_err(|error| format!("replay: {error}"))?;
            refusal(&replay).map_err(|error| format!("refusal: {error}"))
        })?;
        let found = found.ok_or("the installed tail lost its refusal")?;
        require(
            found.turn == "p1" && found.trigger == Trigger::Prompt,
            || format!("the installed tail holds {found:?}"),
        )?;
        let dropped = run.act("rewind", async {
            rewound(gates, "p1")
                .await
                .map_err(|error| format!("rewind: {error:?}"))
        })?;
        require(dropped == ["p1", "p2", "p3"], || {
            format!("the rewind dropped {dropped:?}")
        })?;
        run.act("after the rewind", async {
            let session = open(&wire, &medium, sonnet(), false).await?;
            session.turn("p4", "").await?;
            session.close().await
        })?;
        let body = wire.last(false)?;
        let sent = history(&body)?;
        require(model(&body)? == MAIN_MODEL && sent == ["sum", "p4"], || {
            format!("after the rewind {:?} received {sent:?}", model(&body))
        })?;
        let stale = run.act("refusal after the rewind", async {
            let facts = facts(gates);
            let replay = FactLog::replay(&*facts.log(SESSION))
                .await
                .map_err(|error| format!("replay: {error}"))?;
            refusal(&replay).map_err(|error| format!("refusal: {error}"))
        })?;
        require(stale.is_none(), || {
            format!("a refusal the rewind dropped still reads as {stale:?}")
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn instructions(seed: u64) -> Checked<u64> {
    run(seed, "instructions".to_owned(), |run| {
        let server = seed.is_multiple_of(2);
        let wire = Wire::new(server);
        let medium = run.medium([Store::Gates, Store::Sql][usize::from(seed % 4 > 1)], false);
        let pinned = |system: &str, notice: Option<&str>| {
            let body = parsed(&wire.last(false)?)?;
            let (prefix, messages) = (body["system"].to_string(), body["messages"].to_string());
            let holds = ["RULE_A", "RULE_B", "RULE_C"].iter().all(|rule| {
                prefix.contains(rule) == (*rule == system)
                    && (messages.contains(rule) == (Some(*rule) == notice)
                        || (*rule == system && notice.is_some()))
            });
            require(holds, || {
                format!("expected {system} pinned and {notice:?} announced: {prefix} {messages}")
            })
        };
        run.act("fresh", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            let host = Host::of(&session.agent, RULES_A)?;
            session.turn("p0", "").await?;
            pinned("RULE_A", None)?;
            host.answer_install(&Render::now(RULES_B));
            receipt(&session.compact().await?, "installed").await?;
            session.turn("p1", "").await?;
            pinned("RULE_B", None)?;
            receipt(&session.compact().await?, "installed").await?;
            session.turn("p2", "").await?;
            pinned("RULE_B", None)?;
            session.close().await
        })?;
        run.act("reopened", async {
            let options = Options {
                instructions: RULES_C,
                ..sonnet()
            };
            let session = open(&wire, &medium, options, false).await?;
            session.turn("p3", "").await?;
            pinned("RULE_B", Some("RULE_C"))?;
            receipt(&session.compact().await?, "installed").await?;
            session.turn("p4", "").await?;
            pinned("RULE_C", None)?;
            session.close().await
        })?;
        run.act("edited", async {
            let options = Options {
                instructions: RULES_C,
                ..sonnet()
            };
            let session = open(&wire, &medium, options, false).await?;
            let (host, render) = (Host::of(&session.agent, RULES_C)?, Render::held(RULES_B));
            host.answer_install(&render);
            let during = session.compact().await?;
            host.edit(RULES_A);
            let waiting = session.begun("p5", "").await?;
            sleep(REST).await;
            render.answer();
            receipt(&during, "installed").await?;
            waiting
                .result()
                .await
                .map_err(|error| format!("the waiting turn: {error}"))?;
            pinned("RULE_A", None)?;
            host.edit(RULES_A);
            session.turn("p6", "").await?;
            pinned("RULE_A", None)?;
            wire.tools.close();
            let running = session.begun("p7", &format!("{TOOLS}2")).await?;
            sleep(REST).await;
            host.edit(RULES_B);
            wire.tools.open();
            running
                .result()
                .await
                .map_err(|error| format!("the running turn: {error}"))?;
            pinned("RULE_A", None)?;
            session.turn("p8", "").await?;
            pinned("RULE_A", Some("RULE_B"))?;
            receipt(&session.compact().await?, "installed").await?;
            for (at, edited, rendered, pinned, undone) in [
                (9, RULES_A, RULES_A, "RULE_A", 0),
                (12, RULES_B, RULES_C, "RULE_C", 1),
            ] {
                wire.summary.close();
                let ticket = session.compact().await?;
                host.edit(edited);
                for turn in [at, at + 1] {
                    session.turn(&format!("p{turn}"), "").await?;
                }
                host.answer_install(&Render::now(rendered));
                wire.summary.open();
                receipt(&ticket, "installed").await?;
                session.turn(&format!("p{}", at + 2), "").await?;
                let body = parsed(&wire.last(false)?)?;
                let messages = body["messages"].to_string();
                let told = [nanocode_agent_core::INSTRUCTIONS_CHANGED, UNDONE]
                    .map(|text| messages.matches(text).count());
                let system = body["system"].to_string();
                require(
                    told == [1 + undone, undone] && system.contains(pinned),
                    || format!("a notice kept by an install left {told:?} beside {system}"),
                )?;
            }
            session.close().await
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn notices(seed: u64, store: Store) -> Checked<u64> {
    run(seed, format!("notices {store:?}"), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(store, false);
        let told = |what: &str, expected: [usize; 4]| {
            let body = parsed(&wire.last(false)?)?;
            let (prefix, messages) = (body["system"].to_string(), body["messages"].to_string());
            let told =
                ["RULE_B", UNDONE, PROJECT_B, PROJECT_A].map(|text| messages.matches(text).count());
            require(
                told == expected && prefix.contains("RULE_A") && prefix.contains(PROJECT_A),
                || format!("{what} left {told:?} notices, not {expected:?}, beside {prefix}"),
            )
        };
        let (turns, asks) = match store {
            Store::Snapshots => (6, format!("{TOOLS}1 {}", "sealed ".repeat(SEALED))),
            Store::Gates | Store::Sql | Store::Bounded => (3, format!("{TOOLS}1")),
        };
        for (at, instructions, project, expected) in [
            (0, RULES_A, PROJECT_A, [0, 0, 0, 0]),
            (1, RULES_B, PROJECT_B, [1, 0, 1, 0]),
            (2, RULES_B, PROJECT_B, [1, 0, 1, 0]),
            (3, RULES_A, PROJECT_B, [1, 1, 1, 0]),
            (4, RULES_A, PROJECT_A, [1, 1, 1, 1]),
            (5, RULES_A, PROJECT_A, [1, 1, 1, 1]),
        ] {
            let options = Options {
                instructions,
                project: Some(project),
                ..sonnet()
            };
            run.act("open", async {
                let session = open(&wire, &medium, options, at == 0).await?;
                for turn in 0..turns {
                    let id = format!("p{at}-{turn}");
                    session.turn(&id, &asks).await?;
                    told(&id, expected)?;
                }
                session.close().await
            })?;
        }
        Ok(wire.calls.get().len() as u64)
    })
}

fn bounded_developer_notice(seed: u64) -> Checked<u64> {
    run(seed, "bounded developer notice".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Bounded, false);
        run.act("open", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            session
                .agent
                .downgrade()
                .append_developer_notice(
                    "Runner hand-one status: Ready.".to_owned(),
                    Some("Runner ".to_owned()),
                )
                .await
                .ok_or("session stopped before first notice")?
                .map_err(|error| format!("first developer notice: {error}"))?;
            session.turn("p1", "").await?;
            let body = parsed(&wire.last(false)?)?;
            require(
                body["messages"]
                    .to_string()
                    .contains("Runner hand-one status: Ready."),
                || "first developer notice was not delivered".to_owned(),
            )?;
            session
                .agent
                .downgrade()
                .append_developer_notice(
                    "Runner hand-two status: Ready.".to_owned(),
                    Some("Runner ".to_owned()),
                )
                .await
                .ok_or("session stopped before second notice")?
                .map_err(|error| format!("second developer notice: {error}"))?;
            session.turn("p2", "").await?;
            let body = parsed(&wire.last(false)?)?;
            require(
                body["messages"]
                    .to_string()
                    .contains("Runner hand-two status: Ready."),
                || "second developer notice was not delivered".to_owned(),
            )?;
            session.close().await
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn summarized_notice(seed: u64) -> Checked<u64> {
    run(seed, "summarized notice".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium([Store::Gates, Store::Sql][usize::from(seed % 4 > 1)], false);
        run.act("open", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            let host = Host::of(&session.agent, RULES_A)?;
            session.turn("p0", "").await?;
            for (turn, rules) in [("p1", RULES_B), ("p2", RULES_A)] {
                host.edit(rules);
                if turn == "p2" {
                    session.turn("quiet", "").await?;
                    receipt(&session.compact().await?, "installed").await?;
                }
                session.turn(turn, "").await?;
            }
            session.close().await
        })?;
        let body = parsed(&wire.last(false)?)?;
        let messages = body["messages"].to_string();
        require(
            !messages.contains(nanocode_agent_core::INSTRUCTIONS_CHANGED)
                && body["system"].to_string().contains("RULE_A"),
            || format!("a notice that a summary replaced is still answered: {messages}"),
        )?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn combined_notice(seed: u64) -> Checked<u64> {
    run(seed, "combined notice".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, false);
        let change =
            nanocode_agent_core::instructions_changed((RULES_A, RULES_B), Some(RULES_B), None)
                .ok_or("changed rules read as unchanged")?;
        let notice = format!(
            "{SECTIONS_CHANGED}```\n# AGENTS.md instructions\n\n<INSTRUCTIONS>\n{PROJECT_B}\n</INSTRUCTIONS>\n```{SECTION_CHANGED}```\n{change}\n```"
        );
        for (at, instructions, project) in [(0, RULES_A, PROJECT_A), (1, RULES_B, PROJECT_B)] {
            let options = Options {
                instructions,
                project: Some(project),
                ..sonnet()
            };
            run.act("open", async {
                let session = open(&wire, &medium, options, at == 0).await?;
                session.turn(&format!("p{at}"), "").await?;
                if at == 0 {
                    session
                        .agent
                        .append_developer_message(notice.as_str())
                        .await
                        .map_err(|error| format!("developer message: {error}"))?;
                    session.turn("noticed", "").await?;
                }
                session.close().await
            })?;
        }
        let body = parsed(&wire.last(false)?)?;
        let messages = body["messages"].to_string();
        let told = [SECTION_CHANGED.trim(), PROJECT_B, "RULE_B"]
            .map(|text| messages.matches(text).count());
        require(told == [2, 1, 1], || {
            format!("a session that was told both changes at once carries {told:?} of them")
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Writer {
    TurnEnd,
    Developer,
}

fn race(seed: u64, writer: Writer, store: Store) -> Checked<u64> {
    let queued = writer == Writer::Developer && store == Store::Gates;
    let name = format!("race {writer:?} {store:?}");
    let raced = |crashes: bool| {
        run(seed, format!("{name} crashes={crashes}"), |run| {
            let mut rng = Rng::derive(seed, &format!("prepared_compaction race {writer:?}"));
            let wire = Wire::new(seed.is_multiple_of(2));
            let medium = run.medium(store, true);
            run.act("race", async {
                let session = open(&wire, &medium, sonnet(), true).await?;
                session.turn("p0", "").await?;
                let ticket = beside(&session, &wire, true).await?.ok_or("no ticket")?;
                match writer {
                    Writer::TurnEnd => {
                        session.turn("p1", RELEASE).await?;
                    }
                    Writer::Developer => {
                        session.turn("p1", "").await?;
                        let (release, append) = (rng.below(12), rng.below(12));
                        let released = async {
                            sleep(Duration::from_millis(release)).await;
                            wire.summary.open();
                        };
                        let appended = async {
                            sleep(Duration::from_millis(append)).await;
                            session
                                .agent
                                .append_developer_message("@@d1@@ a note")
                                .await
                                .map_err(|error| format!("developer message: {error}"))
                        };
                        let ((), appended) = nanocode_sync::join!(released, appended);
                        appended?;
                    }
                }
                receipt(&ticket, "installed").await?;
                if queued || !crashes {
                    session.turn("p2", "").await?;
                }
                if crashes {
                    return Ok(());
                }
                session.turn("p3", "").await?;
                session.close().await
            })?;
            if crashes {
                run.act("reopen", async {
                    let session = open(&wire, &medium, sonnet(), false).await?;
                    if !queued {
                        session.turn("p2", "").await?;
                    }
                    session.turn("p3", "").await?;
                    session.close().await
                })?;
            }
            wire.last(false)
        })
    };
    let (live, reopened) = (raced(false)?, raced(true)?);
    let sent = history(&live)?;
    let expected: &[&str] = match writer {
        Writer::TurnEnd => &["sum", "p1", "re-p1", "p2", "re-p2", "p3"],
        Writer::Developer => &["sum", "p1", "re-p1", "d1", "p2", "re-p2", "p3"],
    };
    require(sent == expected, || {
        format!("{name}: the live request carries {sent:?}, not {expected:?}")
    })?;
    same(
        &format!("{name}: the reopened session against the live one"),
        &live,
        &reopened,
    )?;
    Ok(4)
}

struct PostCompactNote {
    note: &'static str,
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl nanocode::claude::ClaudeToolHooks for PostCompactNote {
    fn handles_lifecycle(&self, event: &nanocode::claude::ClaudeLifecycleEvent) -> bool {
        matches!(
            event,
            nanocode::claude::ClaudeLifecycleEvent::PostCompact { .. }
        )
    }

    fn lifecycle<'a>(
        &'a self,
        _invocation: &'a nanocode::claude::ClaudeLifecycleInvocation,
    ) -> nanocode::claude::ClaudeHookFuture<
        'a,
        Result<nanocode::claude::ClaudeLifecycleOutcome, String>,
    > {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let note = self.note.to_owned();
        Box::pin(async move {
            Ok(nanocode::claude::ClaudeLifecycleOutcome {
                additional_context: vec![note],
                ..Default::default()
            })
        })
    }

    fn before<'a>(
        &'a self,
        _name: &'a str,
        _input: &'a Value,
        _invocation: &'a nanocode::claude::ClaudeToolInvocation,
    ) -> nanocode::claude::ClaudeHookFuture<'a, Result<nanocode::claude::ClaudeToolDecision, String>>
    {
        Box::pin(async { Ok(nanocode::claude::ClaudeToolDecision::Allow) })
    }
}

fn post_compact_hook_reopen_and_rewind(seed: u64) -> Checked<u64> {
    let failed_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let failed_hook: Arc<dyn nanocode::claude::ClaudeToolHooks> = Arc::new(PostCompactNote {
        note: "@@hook@@ post-compact note",
        calls: Arc::clone(&failed_calls),
    });
    run(seed, "post_compact_hook failed install".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, true);
        run.act("fenced install", async {
            let session = stage::open_with_hook(
                &wire,
                &medium,
                sonnet(),
                true,
                Some(Arc::clone(&failed_hook)),
            )
            .await?;
            session.turn("p0", "").await?;
            let ticket = beside(&session, &wire, true).await?.ok_or("no ticket")?;
            let rival = stage::facts(medium.gates()?).log(stage::SESSION);
            rival
                .claim()
                .await
                .map_err(|error| format!("rival claim: {error}"))?;
            wire.summary.open();
            receipt(&ticket, "unresolved").await?;
            let calls = failed_calls.load(std::sync::atomic::Ordering::SeqCst);
            require(calls == 0, || {
                format!("PostCompact fired {calls} time(s) despite failed compaction install")
            })?;
            Ok(())
        })
    })?;
    let hook: Arc<dyn nanocode::claude::ClaudeToolHooks> = Arc::new(PostCompactNote {
        note: "@@hook@@ post-compact note",
        calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    });
    let run_case = |reopen: bool| {
        run(seed, format!("post_compact_hook reopen={reopen}"), |run| {
            let wire = Wire::new(seed.is_multiple_of(2));
            let medium = run.medium(Store::Gates, true);
            run.act("compact beside p1", async {
                let session =
                    stage::open_with_hook(&wire, &medium, sonnet(), true, Some(Arc::clone(&hook)))
                        .await?;
                session.turn("p0", "").await?;
                let ticket = beside(&session, &wire, true).await?.ok_or("no ticket")?;
                session.turn("p1", RELEASE).await?;
                receipt(&ticket, "installed").await?;
                if !reopen {
                    session.turn("p2", "").await?;
                    session.close().await?;
                }
                Ok(())
            })?;
            if reopen {
                run.act("reopen after install", async {
                    let session = stage::open_with_hook(
                        &wire,
                        &medium,
                        sonnet(),
                        false,
                        Some(Arc::clone(&hook)),
                    )
                    .await?;
                    session.turn("p2", "").await?;
                    session.close().await
                })?;
            }
            let last = wire.last(false)?;
            if reopen {
                let gates = medium.gates()?;
                let dropped = run
                    .act("rewind p1", async { Ok(rewound(gates, "p1").await) })?
                    .map_err(|error| format!("rewind p1 after PostCompact hook: {error:?}"))?;
                require(dropped == vec!["p1".to_owned(), "p2".to_owned()], || {
                    format!("rewind p1 dropped {dropped:?}, expected [p1, p2]")
                })?;
                let wire_after = Wire::new(seed.is_multiple_of(2));
                run.act("turn after rewind", async {
                    let session = stage::open_with_hook(
                        &wire_after,
                        &medium,
                        sonnet(),
                        false,
                        Some(Arc::clone(&hook)),
                    )
                    .await?;
                    session.turn("p3", "").await?;
                    session.close().await
                })?;
                let after = history(&wire_after.last(false)?)?;
                require(after == ["sum", "hook", "p3"], || {
                    format!(
                        "after rewinding p1 with PostCompact hook: {after:?}, expected [sum, hook, p3]"
                    )
                })?;
            }
            Ok(last)
        })
    };
    let (live, reopened) = (run_case(false)?, run_case(true)?);
    let live_hist = history(&live)?;
    let reopened_hist = history(&reopened)?;
    require(live_hist == ["sum", "hook", "p1", "re-p1", "p2"], || {
        format!("post_compact_hook live history: {live_hist:?}")
    })?;
    require(
        reopened_hist == ["sum", "hook", "p1", "re-p1", "p2"],
        || format!("post_compact_hook reopened history: {reopened_hist:?}"),
    )?;
    same("post_compact_hook reopened against live", &live, &reopened)?;
    Ok(4)
}

fn finished_beside(seed: u64) -> Checked<u64> {
    run(seed, "finished beside an install".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, true);
        run.act("turns", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            let ticket = beside(&session, &wire, true).await?.ok_or("no ticket")?;
            session.turn("p1", RELEASE).await?;
            receipt(&ticket, "installed").await?;
            session.close().await
        })?;
        let gates = medium.gates()?;
        let dropped = run.act("rewind", async {
            rewound(gates, "p1")
                .await
                .map_err(|error| format!("rewind to the finished turn: {error}"))
        })?;
        require(dropped == ["p1"], || {
            format!("the rewind dropped {dropped:?}")
        })?;
        run.act("after the rewind", async {
            let session = open(&wire, &medium, sonnet(), false).await?;
            session.turn("p2", "").await?;
            session.close().await
        })?;
        let sent = history(&wire.last(false)?)?;
        require(sent == ["sum", "p2"], || {
            format!("after the rewind the request carries {sent:?}")
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn transient_fork(seed: u64) -> Checked<u64> {
    run(seed, "transient fork".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium([Store::Gates, Store::Sql][usize::from(seed % 4 > 1)], false);
        run.act("fork", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session
                .turn("p0", &format!("{SIZE}{OVER_DEFAULT_TRIGGER}"))
                .await?;
            let (child, events) = session
                .agent
                .fork(ForkRequest::latest().transient())
                .await
                .map_err(|error| format!("fork: {error}"))?;
            drop(events);
            child
                .prompt(nanocode::PromptRequest::new("@@p1@@ aside").request_id("p1"))
                .await
                .map_err(|error| format!("side prompt: {error}"))?
                .result()
                .await
                .map_err(|error| format!("side turn: {error}"))?;
            sleep(REST).await;
            let summaries = wire.sent(true).len();
            require(summaries == 0, || {
                format!("a transient fork asked for {summaries} summaries")
            })?;
            match child.begin_compaction(None).await {
                Err(NanocodeError::CompactionRefused(CompactionRefusal::TransientSession)) => {}
                Err(error) => return Err(format!("a transient fork refused with {error}")),
                Ok(_) => return Err("a transient fork began a compaction".to_owned()),
            }
            child
                .shutdown()
                .await
                .map_err(|error| format!("shutdown the fork: {error}"))?;
            session.close().await?;
            Ok(wire.calls.get().len() as u64)
        })
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Waits {
    ForTheRender,
    ForTheIdleInstall,
    BehindATurn,
}

fn admitted(seed: u64, waits: Waits) -> Checked<u64> {
    run(seed, format!("admitted {waits:?}"), |run| {
        let mut rng = Rng::derive(seed, &format!("prepared_compaction {waits:?}"));
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, waits == Waits::ForTheIdleInstall);
        let rendered = Render::held(RULES_A);
        run.act("turns", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            wire.summary.close();
            if waits == Waits::ForTheRender {
                Host::of(&session.agent, RULES_A)?.answer_install(&rendered);
            }
            let ticket = session
                .agent
                .begin_compaction(None)
                .await
                .map_err(|error| format!("begin: {error}"))?
                .ok_or("nothing to compact")?;
            sleep(REST).await;
            let next = match waits {
                Waits::ForTheRender => {
                    session.turn("p1", "").await?;
                    wire.summary.open();
                    sleep(REST).await;
                    let next = session.begun("p2", "").await?;
                    sleep(REST).await;
                    rendered.answer();
                    next
                }
                Waits::ForTheIdleInstall => {
                    session.turn("p1", "").await?;
                    let (release, prompt) = (rng.below(12), rng.below(12));
                    let released = async {
                        sleep(Duration::from_millis(release)).await;
                        wire.summary.open();
                    };
                    let prompted = async {
                        sleep(Duration::from_millis(prompt)).await;
                        session.begun("p2", "").await
                    };
                    let ((), next) = nanocode_sync::join!(released, prompted);
                    next?
                }
                Waits::BehindATurn => {
                    wire.tools.close();
                    let running = session.begun("p1", &format!("{TOOLS}2")).await?;
                    sleep(REST).await;
                    let next = session.begun("p2", "").await?;
                    wire.summary.open();
                    sleep(REST).await;
                    wire.tools.open();
                    running
                        .result()
                        .await
                        .map_err(|error| format!("the running turn: {error}"))?;
                    next
                }
            };
            next.result()
                .await
                .map_err(|error| format!("the waiting turn: {error}"))?;
            receipt(&ticket, "installed").await?;
            session.turn("p3", "").await?;
            session.close().await
        })?;
        let live = history(&wire.last(false)?)?;
        let gates = medium.gates()?;
        let tail: &[&str] = match waits {
            Waits::BehindATurn => &["p1", "c-p1-0", "c-p1-1", "r-p1-0", "r-p1-1", "re-r-p1-1"],
            Waits::ForTheRender | Waits::ForTheIdleInstall => &["p1", "re-p1"],
        };
        let expected: Vec<&str> = std::iter::once("sum")
            .chain(tail.iter().copied())
            .chain(["p2", "re-p2", "p3"])
            .collect();
        require(live == expected, || {
            format!("the live request carries {live:?}, not {expected:?}")
        })?;
        if waits == Waits::BehindATurn {
            return Ok(wire.calls.get().len() as u64);
        }
        for (turn, next, dropped, kept) in [
            ("p2", "p4", ["p2", "p3"], tail),
            ("p1", "p5", ["p1", "p4"], &[]),
        ] {
            let found = run.act("rewind", async {
                rewound(gates, turn)
                    .await
                    .map_err(|error| format!("rewind to {turn}: {error}"))
            })?;
            require(found == dropped, || {
                format!("a rewind to {turn} dropped {found:?}, not {dropped:?}")
            })?;
            run.act("after the rewind", async {
                let session = open(&wire, &medium, sonnet(), false).await?;
                session.turn(next, "").await?;
                session.close().await
            })?;
            let expected: Vec<&str> = std::iter::once("sum")
                .chain(kept.iter().copied())
                .chain([next])
                .collect();
            let sent = history(&wire.last(false)?)?;
            require(sent == expected, || {
                format!("after a rewind to {turn} the request carries {sent:?}, not {expected:?}")
            })?;
        }
        Ok(wire.calls.get().len() as u64)
    })
}

fn oversized_fork(seed: u64) -> Checked<u64> {
    run(seed, "oversized fork".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, false);
        run.act("fork", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            let (child, events) = session
                .agent
                .fork(ForkRequest::latest().transient())
                .await
                .map_err(|error| format!("fork: {error}"))?;
            drop(events);
            let mut turn = child
                .prompt(nanocode::PromptRequest::new(format!("@@p1@@ {HUGE}")).request_id("p1"))
                .await
                .map_err(|error| format!("side prompt: {error}"))?;
            let mut failed = false;
            while let Some(event) = nanocode_sync::StreamExt::next(&mut turn).await {
                failed |= event.kind == AgentEventKind::RunFailed;
            }
            let refused = match turn.result().await {
                Ok(_) => return Err("an oversized side question was answered".to_owned()),
                Err(error) => error.to_string(),
            };
            require(refused.contains(TOO_LONG) && failed, || {
                format!("the side turn ended with {refused} (run.failed {failed})")
            })?;
            child
                .shutdown()
                .await
                .map_err(|error| format!("shutdown the fork: {error}"))?;
            session.close().await?;
            Ok(wire.calls.get().len() as u64)
        })
    })
}

fn reopened_boundary(seed: u64) -> Checked<u64> {
    run(seed, "reopened boundary".to_owned(), |run| {
        let wire = Wire::new(false);
        let medium = run.medium(Store::Gates, false);
        run.act("compact", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            receipt(&session.compact().await?, "installed").await?;
            session.close().await
        })?;
        run.act("capture before the first request", async {
            let session = open(&wire, &medium, sonnet(), false).await?;
            let (lent, release) = nanocode::claude::sim::hold_next_loan();
            let turn = session.begun("p1", "").await?;
            lent.wait().await;
            let begun = session.agent.begin_compaction(None).await;
            release.fire();
            turn.result().await.map_err(|error| error.to_string())?;
            let ticket = begun
                .map_err(|error| error.to_string())?
                .ok_or("the reopened summary was not captured")?;
            receipt(&ticket, "installed").await?;
            let sent = history(&wire.last(true)?)?;
            require(sent == ["sum"], || {
                format!("the reopened compaction saw {sent:?}")
            })?;
            session.close().await
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn dropped_session(seed: u64) -> Checked<u64> {
    run(seed, "dropped session".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, false);
        run.act("drop", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            let ticket = beside(&session, &wire, true).await?.ok_or("no ticket")?;
            session
                .agent
                .acknowledge()
                .await
                .map_err(|error| format!("acknowledge: {error}"))?;
            drop(session);
            wire.summary.open();
            receipt(&ticket, "cancelled").await.map(drop)
        })?;
        run.act("reopen", async {
            let session = open(&wire, &medium, sonnet(), false).await?;
            session.turn("p1", "").await?;
            session.close().await
        })?;
        let sent = history(&wire.last(false)?)?;
        require(sent == ["p0", "re-p0", "p1"], || {
            format!("a dropped session compacted: the reopened one carries {sent:?}")
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn unresolved(seed: u64) -> Checked<u64> {
    run(seed, "unresolved".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, false);
        let gates = medium.gates()?;
        run.act("lost store", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            let ticket = beside(&session, &wire, true).await?.ok_or("no ticket")?;
            gates.lost.store(true, Ordering::Release);
            wire.summary.open();
            receipt(&ticket, "unresolved").await?;
            sleep(REST).await;
            require(stopped(&session).await, || {
                "the session runs on after an unresolved install".to_owned()
            })?;
            let begun = session.agent.begin_compaction(None).await;
            require(
                begun.as_ref().is_err_and(|error| {
                    error.execution_policy_disposition() == Some(ExecutionPolicyDisposition::Reopen)
                }),
                || {
                    format!(
                        "after an unresolved install a host compaction is refused with {:?}",
                        begun.err()
                    )
                },
            )?;
            gates.lost.store(false, Ordering::Release);
            session.turn("p1", "").await?;
            session.close().await
        })?;
        let mut live = history(&wire.last(false)?)?;
        require(
            live == ["p0", "re-p0", "p1"] || live == ["sum", "p1"],
            || format!("the session reopened in its runtime carries {live:?}"),
        )?;
        run.act("reopen", async {
            let session = open(&wire, &medium, sonnet(), false).await?;
            session.turn("p2", "").await?;
            session.close().await
        })?;
        live.extend(["re-p1".to_owned(), "p2".to_owned()]);
        let sent = history(&wire.last(false)?)?;
        require(sent == live, || {
            format!("the reopened session carries {sent:?}, not {live:?}")
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn unfinished_turn(seed: u64, store: Store) -> Checked<u64> {
    run(seed, format!("unfinished turn {store:?}"), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(store, false);
        run.act("turns", async {
            let mut session = open(&wire, &medium, sonnet(), true).await?;
            session
                .agent
                .set_auto_compact_token_limit(Some(TRIGGER))
                .await
                .map_err(|error| format!("trigger: {error}"))?;
            session.turn("p0", &format!("{SIZE}{OVER_TRIGGER}")).await?;
            wire.summary.close();
            wire.down.store(true, Ordering::Release);
            let asks = format!("{TOOLS}1 {SIZE}{OVER_TRIGGER}");
            require(session.turn("p1", &asks).await.is_err(), || {
                "a turn finished without its provider".to_owned()
            })?;
            wire.summary.open();
            sleep(REST).await;
            settled_failed(&session.seen()?)?;
            require(!stopped(&session).await, || {
                "an install that met an unfinished turn stopped the session".to_owned()
            })?;
            let begun = session.agent.begin_compaction(None).await;
            let summaries = wire.paid.load(Ordering::SeqCst);
            require(
                matches!(
                    begun,
                    Err(NanocodeError::CompactionRefused(
                        CompactionRefusal::UnfinishedTurn
                    ))
                ) && summaries == 1,
                || format!("a host compacted beside an unfinished turn: {summaries} summaries"),
            )?;
            wire.down.store(false, Ordering::Release);
            session.turn("p1", &asks).await?;
            sleep(REST).await;
            let events = session.seen()?;
            let ends: Vec<&Value> = events
                .iter()
                .filter_map(|event| event.get("status"))
                .collect();
            require(ends == ["installed"], || {
                format!("the retried turn settled the compactions {ends:?}")
            })?;
            session.turn("p2", "").await?;
            session.close().await
        })?;
        let sent = history(&wire.last(false)?)?;
        require(
            sent.first().is_some_and(|first| first == "sum")
                && sent.last().is_some_and(|last| last == "p2"),
            || format!("after the retried turn the request carries {sent:?}"),
        )?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn server_call(seed: u64) -> Checked<u64> {
    run(seed, "server call at the cut".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium([Store::Gates, Store::Sql][usize::from(seed % 4 > 1)], false);
        let options = Options {
            searches: true,
            ..sonnet()
        };
        run.act("turns", async {
            let session = open(&wire, &medium, options, true).await?;
            session
                .agent
                .set_auto_compact_token_limit(Some(TRIGGER))
                .await
                .map_err(|error| format!("trigger: {error}"))?;
            session.turn("p0", "").await?;
            wire.summary.close();
            session
                .turn("p1", &format!("{SEARCH} {SIZE}{OVER_TRIGGER}"))
                .await?;
            let ticket = session
                .agent
                .open_compaction()
                .map_err(|error| format!("open ticket: {error}"))?
                .ok_or("the turn over the trigger began no ticket")?;
            wire.summary.open();
            receipt(&ticket, "installed").await?;
            session.turn("p2", "").await?;
            session.close().await
        })?;
        let mut expected = vec!["sum", "s-p1", "f-p1", "c-p1-0", "r-p1-0", "re-r-p1-0", "p2"];
        let sent = history(&wire.last(false)?)?;
        require(sent == expected, || {
            format!("the live request carries {sent:?}, not {expected:?}")
        })?;
        run.act("reopen", async {
            let session = open(&wire, &medium, options, false).await?;
            session.turn("p3", "").await?;
            session.close().await
        })?;
        expected.extend(["re-p2", "p3"]);
        let sent = history(&wire.last(false)?)?;
        require(sent == expected, || {
            format!("the reopened request carries {sent:?}, not {expected:?}")
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn changed_settings(seed: u64, store: Store) -> Checked<u64> {
    run(seed, format!("changed settings {store:?}"), |run| {
        let wire = Wire::new(false);
        let medium = run.medium(store, false);
        let last = |session: &Session| {
            session
                .agent
                .last_compaction()
                .map(|last| last.map(|last| last.id.to_string()))
                .map_err(|error| format!("last compaction: {error}"))
        };
        let changed = Options {
            user_settings: Some(false),
            ..sonnet()
        };
        let installed = run.act("install", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            receipt(&session.compact().await?, "installed").await?;
            session.turn("p1", "").await?;
            let installed = last(&session)?;
            session.close().await?;
            Ok(installed)
        })?;
        for step in [
            "reopen",
            "reopen before a request",
            "reopen after a request",
        ] {
            run.act(step, async {
                let session = open(&wire, &medium, changed, false).await?;
                let found = last(&session)?;
                require(installed.is_some() && found == installed, || {
                    format!("the session reports {found:?}, not the install {installed:?}")
                })?;
                match step {
                    "reopen" => session
                        .agent
                        .set_thinking(Thinking::Medium)
                        .await
                        .map_err(|error| format!("thinking: {error}"))?,
                    _ => drop(session.turn(step, "").await?),
                }
                session.close().await
            })?;
        }
        Ok(wire.calls.get().len() as u64)
    })
}

fn reopened_developer_notice(seed: u64, store: Store, tool_rounds: bool) -> Checked<u64> {
    const PREFIX: &str = "Runner mounts currently available:";
    const TEXT: &str =
        "Runner mounts currently available: /sim-runner (mode: Alongside, tools: 1).";
    run(
        seed,
        format!("reopened developer notice {store:?} tools={tool_rounds}"),
        |run| {
            let wire = Wire::new(false);
            let medium = run.medium(store, false);
            let append = async |session: &Session, step: &str| -> Checked {
                session
                    .agent
                    .downgrade()
                    .append_developer_notice(TEXT, Some(PREFIX.to_owned()))
                    .await
                    .ok_or_else(|| format!("{step} session dropped before notice"))?
                    .map_err(|error| format!("{step} notice: {error}"))?;
                Ok(())
            };
            run.act("live", async {
                let session = open(&wire, &medium, sonnet(), true).await?;
                append(&session, "live").await?;
                session.turn("p0", "first").await?;
                if tool_rounds {
                    session.turn("t1", &format!("{TOOLS}1")).await?;
                    session.turn("t2", &format!("{TOOLS}1")).await?;
                    append(&session, "live repeat").await?;
                    session.turn("t3", "after").await?;
                }
                session.close().await
            })?;
            run.act("reopen", async {
                let session = open(&wire, &medium, sonnet(), false).await?;
                append(&session, "reopened").await?;
                session.turn("p1", "second").await?;
                session.close().await
            })?;
            let calls = wire.calls.get();
            let last = calls.last().ok_or("no model call after reopen")?;
            let count = last.body.matches(TEXT).count();
            require(count == 1, || {
                format!("the reopened session sent the prefixed notice {count} times")
            })?;
            Ok(calls.len() as u64)
        },
    )
}

fn reopened_budget(seed: u64, store: Store) -> Checked<u64> {
    run(seed, format!("reopened budget {store:?}"), |run| {
        let wire = Wire::new(false);
        let medium = run.medium(store, false);
        let size = async |session: &Session| {
            session
                .agent
                .context_budget()
                .await
                .map(|budget| budget.estimated_input)
                .map_err(|error| format!("context budget: {error}"))
        };
        let live = run.act("live", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", &format!("{SIZE}{OVER_TRIGGER}")).await?;
            let live = size(&session).await?;
            session.close().await?;
            Ok(live)
        })?;
        run.act("reopen", async {
            let session = open(&wire, &medium, sonnet(), false).await?;
            let found = size(&session).await?;
            require(live >= OVER_TRIGGER && found == live, || {
                format!("the reopened session holds {found} tokens, the live one held {live}")
            })?;
            session.close().await
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn recovered_behind_install(seed: u64, store: Store) -> Checked<u64> {
    run(
        seed,
        format!("recovered behind an install {store:?}"),
        |run| {
            let wire = Wire::new(seed.is_multiple_of(2));
            let medium = run.medium(store, false);
            let last = |session: &Session| {
                session
                    .agent
                    .last_compaction()
                    .map(|last| last.map(|last| last.id.to_string()))
                    .map_err(|error| format!("last compaction: {error}"))
            };
            let installed = run.act("crash", async {
                let session = open(&wire, &medium, sonnet(), true).await?;
                session.turn("p0", "").await?;
                let rendered = Render::held(RULES_A);
                Host::of(&session.agent, RULES_A)?.answer_install(&rendered);
                let ticket = session
                    .agent
                    .begin_compaction(None)
                    .await
                    .map_err(|error| format!("begin: {error}"))?
                    .ok_or("nothing to compact")?;
                sleep(REST).await;
                wire.summary.close();
                let _turn = session.begun("p1", HUGE).await?;
                sleep(REST).await;
                rendered.answer();
                receipt(&ticket, "installed").await?;
                sleep(REST).await;
                wire.hangs.store(true, Ordering::Release);
                wire.summary.open();
                sleep(REST).await;
                let paid = wire.paid.load(Ordering::SeqCst);
                require(paid == 2, || {
                    format!("an install and a recovery paid for {paid} summaries")
                })?;
                last(&session)
            })?;
            wire.hangs.store(false, Ordering::Release);
            run.act("reopen", async {
                let session = open(&wire, &medium, sonnet(), false).await?;
                session.turn("p1", HUGE).await?;
                let found = last(&session)?;
                require(installed.is_some() && found == installed, || {
                    format!("the resumed turn reports {found:?}, not the install {installed:?}")
                })?;
                session.close().await
            })?;
            Ok(wire.calls.get().len() as u64)
        },
    )
}

fn pinned_between_requests(seed: u64, store: Store) -> Checked<u64> {
    run(seed, format!("pinned between requests {store:?}"), |run| {
        let wire = Wire::new(false);
        let medium = run.medium(store, false);
        run.act("turn", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            session.close().await
        })?;
        let pinned = parsed(&wire.last(false)?)?;
        run.act("note", async {
            let session = open(&wire, &medium, sonnet(), false).await?;
            session
                .agent
                .append_developer_message("a note without a request")
                .await
                .map_err(|error| format!("note: {error}"))?;
            session.close().await
        })?;
        run.act("another tool", async {
            let options = Options {
                audit: true,
                ..sonnet()
            };
            let session = open(&wire, &medium, options, false).await?;
            session.turn("p1", "").await?;
            session.close().await
        })?;
        let sent = parsed(&wire.last(false)?)?;
        require(sent["tools"] == pinned["tools"], || {
            format!(
                "a checkpoint without a request changed the pinned tools to {}",
                sent["tools"]
            )
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn another_login(seed: u64, first: Login, second: Login) -> Checked<u64> {
    run(seed, format!("{first:?} then {second:?}"), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium([Store::Gates, Store::Sql][usize::from(seed % 4 > 1)], false);
        run.act("first login", async {
            let options = Options {
                login: first,
                ..sonnet()
            };
            let session = open(&wire, &medium, options, true).await?;
            session.turn("p0", "").await?;
            session.close().await
        })?;
        run.act("second login", async {
            let options = Options {
                login: second,
                ..sonnet()
            };
            let session = open(&wire, &medium, options, false).await?;
            let ticket = session.compact().await?;
            receipt(&ticket, "installed").await?;
            session.turn("p1", "").await?;
            session.close().await
        })?;
        let (summary, turn) = (wire.identity(true)?, wire.identity(false)?);
        let signed = match second {
            Login::Key => !turn.oauth && !turn.billing,
            Login::Plan(account) => turn.oauth && turn.billing && turn.metadata.contains(account),
        };
        require(signed, || {
            format!("a turn on {second:?} is sent as {turn:?}")
        })?;
        require(summary == turn, || {
            format!("the summary is sent as {summary:?}, the next turn as {turn:?}")
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn oversized_rounds(seed: u64) -> Checked<u64> {
    run(seed, "oversized rounds".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium([Store::Gates, Store::Sql][usize::from(seed % 4 > 1)], false);
        run.act("turns", async {
            let options = Options {
                window: Some(TINY_WINDOW),
                ..sonnet()
            };
            let session = open(&wire, &medium, options, true).await?;
            session.turn("p0", "").await?;
            wire.oversized_batches.store(LONG as u64, Ordering::Release);
            session.turn("p1", "").await?;
            session.close().await
        })?;
        let rounds = wire.sent(false).len() as u64;
        let paid = wire.paid.load(Ordering::SeqCst);
        require(rounds > LONG as u64 && paid > 0 && paid < rounds, || {
            format!("{rounds} rounds over the window paid for {paid} summaries")
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn resumed_turn(seed: u64) -> Checked<u64> {
    run(seed, "resumed turn".to_owned(), |run| {
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, false);
        let asks = format!("{TOOLS}1 {BATCHES}1");
        run.act("crash", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            wire.tools.close();
            let _turn = session.begun("p1", &asks).await?;
            sleep(REST).await;
            wire.hangs.store(true, Ordering::Release);
            wire.tools.open();
            sleep(REST).await;
            Ok(())
        })?;
        wire.hangs.store(false, Ordering::Release);
        run.act("resume", async {
            let session = open(&wire, &medium, sonnet(), false).await?;
            wire.tools.close();
            let turn = session.begun("p1", &asks).await?;
            sleep(REST).await;
            let ticket = session.compact().await?;
            wire.tools.open();
            turn.result()
                .await
                .map_err(|error| format!("the resumed turn: {error}"))?;
            receipt(&ticket, "installed").await?;
            session.turn("p2", "").await?;
            session.close().await
        })?;
        let live = history(&wire.last(false)?)?;
        require(
            live.first().is_some_and(|mark| mark == "sum") && !live.contains(&"p1".to_owned()),
            || format!("the summary does not cover the resumed prompt: {live:?}"),
        )?;
        let gates = medium.gates()?;
        let refused = run.act("rewind to the resumed turn", async {
            Ok(rewound(gates, "p1").await)
        })?;
        require(matches!(refused, Err(RewindError::Refused(_))), || {
            format!("a rewind to a resumed turn inside the summary gave {refused:?}")
        })?;
        let dropped = run.act("rewind to a later turn", async {
            rewound(gates, "p2")
                .await
                .map_err(|error| format!("rewind to p2: {error}"))
        })?;
        require(dropped == ["p2"], || {
            format!("a rewind to p2 dropped {dropped:?}")
        })?;
        run.act("after the rewind", async {
            let session = open(&wire, &medium, sonnet(), false).await?;
            session.turn("p3", "").await?;
            session.close().await
        })?;
        let mut expected = live[..position(&live, "p2")?].to_vec();
        expected.push("p3".to_owned());
        let sent = history(&wire.last(false)?)?;
        require(sent == expected, || {
            format!("after the rewind the request carries {sent:?}, not {expected:?}")
        })?;
        Ok(wire.calls.get().len() as u64)
    })
}

fn resent_turn(seed: u64, reopen: bool) -> Checked<u64> {
    run(seed, "resent turn".to_owned(), |run| {
        let mut rng = Rng::derive(seed, "prepared_compaction resent turn");
        let wire = Wire::new(seed.is_multiple_of(2));
        let medium = run.medium(Store::Gates, true);
        run.act("turns", async {
            let session = open(&wire, &medium, sonnet(), true).await?;
            session.turn("p0", "").await?;
            let session = if reopen {
                session.close().await?;
                open(&wire, &medium, sonnet(), false).await?
            } else {
                session
            };
            let ticket = beside(&session, &wire, true).await?.ok_or("no ticket")?;
            session.turn("p1", "").await?;
            let (release, resend) = (rng.below(12), rng.below(12));
            let released = async {
                sleep(Duration::from_millis(release)).await;
                wire.summary.open();
            };
            let resent = async {
                sleep(Duration::from_millis(resend)).await;
                session.turn("p0", "").await
            };
            let sent = wire.sent(false).len();
            let ((), _) = nanocode_sync::join!(released, resent);
            require(wire.sent(false).len() == sent, || {
                "a finished turn ran again".to_owned()
            })?;
            receipt(&ticket, "installed").await?;
            session.turn("p2", "").await?;
            session.turn("p3", "").await?;
            session.close().await
        })?;
        let gates = medium.gates()?;
        for (turn, expected) in [("p3", &["p3"][..]), ("p1", &["p1", "p2"])] {
            let dropped = run.act("rewind", async {
                rewound(gates, turn)
                    .await
                    .map_err(|error| format!("rewind to {turn}: {error}"))
            })?;
            require(dropped == expected, || {
                format!("a rewind to {turn} dropped {dropped:?}, not {expected:?}")
            })?;
        }
        Ok(wire.calls.get().len() as u64)
    })
}

pub(crate) fn run_checks(
    seed: u64,
    mutation: PreparedCompactionMutation,
) -> Checked<(u64, PreparedCompactionStats)> {
    mutation.apply();
    let cases: [(&str, Checked<u64>); 72] = [
        ("reopened boundary", reopened_boundary(seed)),
        ("no turn", script(seed, "no turn", &[], false)),
        ("one turn", script(seed, "one turn", &[Shape::Plain], false)),
        (
            "two turns",
            script(seed, "two turns", &[Shape::Tools(2), Shape::Plain], false),
        ),
        (
            "cancelled turn",
            script(
                seed,
                "cancelled turn",
                &[Shape::Plain, Shape::Cancelled, Shape::Plain],
                false,
            ),
        ),
        (
            "in flight",
            script(
                seed,
                "in flight",
                &[Shape::Plain, Shape::Cancelled, Shape::Steered(3)],
                true,
            ),
        ),
        (
            "tool batch",
            script(seed, "tool batch", &[Shape::Tools(3)], true),
        ),
        ("running", cached(seed, "running", None, true)),
        ("idle", cached(seed, "idle", None, false)),
        (
            "reopened",
            cached(seed, "reopened", Some(Reopen::Same), false),
        ),
        (
            "reopened with another prompt",
            cached(seed, "another prompt", Some(Reopen::System), false),
        ),
        (
            "reopened at another effort",
            cached(seed, "another effort", Some(Reopen::Effort), false),
        ),
        (
            "reopened without a tool",
            cached(seed, "lost tool", Some(Reopen::LostTool), false),
        ),
        ("stale history", stale_history(seed)),
        ("stale model", stale_model(seed)),
        ("refused summary", failure(seed, Answer::Refused)),
        ("broken summary", failure(seed, Answer::Broken)),
        ("cancelled summary", failure(seed, Answer::Hangs)),
        ("cut summary retried", cut_summary_retried(seed)),
        ("threshold once", threshold_once(seed)),
        ("tail refusal", tail_refusal(seed)),
        ("instructions", instructions(seed)),
        ("summarized notice", summarized_notice(seed)),
        ("combined notice", combined_notice(seed)),
        ("notices", notices(seed, Store::Gates)),
        ("notices in a checkpoint store", notices(seed, Store::Sql)),
        (
            "notices in a stored snapshot",
            notices(seed, Store::Snapshots),
        ),
        (
            "notices in an unloaded history",
            notices(seed, Store::Bounded),
        ),
        (
            "developer notice in an unloaded history",
            bounded_developer_notice(seed),
        ),
        (
            "post-compact hook reopen and rewind",
            post_compact_hook_reopen_and_rewind(seed),
        ),
        (
            "race with a turn's end",
            race(seed, Writer::TurnEnd, Store::Gates),
        ),
        (
            "race with a turn's end in a checkpoint store",
            race(seed, Writer::TurnEnd, Store::Sql),
        ),
        (
            "race with a developer message",
            race(seed, Writer::Developer, Store::Gates),
        ),
        (
            "race with a developer message in a checkpoint store",
            race(seed, Writer::Developer, Store::Sql),
        ),
        (
            "admitted before a turn's install",
            admitted(seed, Waits::ForTheRender),
        ),
        (
            "admitted beside an idle install",
            admitted(seed, Waits::ForTheIdleInstall),
        ),
        (
            "admitted behind a running turn",
            admitted(seed, Waits::BehindATurn),
        ),
        ("server call at the cut", server_call(seed)),
        (
            "reopened on the plan",
            another_login(seed, Login::Key, Login::Plan("account-a")),
        ),
        (
            "reopened on a key",
            another_login(seed, Login::Plan("account-a"), Login::Key),
        ),
        (
            "reopened on another plan account",
            another_login(seed, Login::Plan("account-a"), Login::Plan("account-b")),
        ),
        (
            "changed settings gates",
            changed_settings(seed, Store::Gates),
        ),
        (
            "reopened developer notice in gates",
            reopened_developer_notice(seed, Store::Gates, false),
        ),
        (
            "reopened developer notice in a checkpoint store",
            reopened_developer_notice(seed, Store::Sql, false),
        ),
        (
            "reopened developer notice in a bounded store",
            reopened_developer_notice(seed, Store::Bounded, true),
        ),
        (
            "reopened budget in gates",
            reopened_budget(seed, Store::Gates),
        ),
        (
            "reopened budget in a checkpoint store",
            reopened_budget(seed, Store::Sql),
        ),
        (
            "recovered behind an install in gates",
            recovered_behind_install(seed, Store::Gates),
        ),
        (
            "recovered behind an install in a checkpoint store",
            recovered_behind_install(seed, Store::Sql),
        ),
        ("changed settings sql", changed_settings(seed, Store::Sql)),
        (
            "pinned between requests gates",
            pinned_between_requests(seed, Store::Gates),
        ),
        (
            "pinned between requests sql",
            pinned_between_requests(seed, Store::Sql),
        ),
        ("oversized rounds", oversized_rounds(seed)),
        ("resumed turn", resumed_turn(seed)),
        ("resent turn", resent_turn(seed, false)),
        ("resent turn after reopen", resent_turn(seed, true)),
        ("finished beside an install", finished_beside(seed)),
        ("transient fork", transient_fork(seed)),
        ("oversized fork", oversized_fork(seed)),
        ("dropped session", dropped_session(seed)),
        ("unresolved", unresolved(seed)),
        ("unfinished turn", unfinished_turn(seed, Store::Gates)),
        (
            "unfinished turn in a checkpoint store",
            unfinished_turn(seed, Store::Sql),
        ),
        (
            "overflow: a refused request",
            overflow::refused_request(seed),
        ),
        (
            "overflow: a response that exhausted the window",
            overflow::exhausted_response(seed),
        ),
        (
            "overflow: a response that exhausted the window again",
            overflow::exhausted_again(seed),
        ),
        (
            "overflow: a request that does not fit",
            overflow::unfit_request(seed),
        ),
        (
            "overflow: over the window after an install",
            overflow::over_after_install(seed),
        ),
        (
            "overflow: stopped during the summary",
            overflow::stopped_summary(seed, false),
        ),
        (
            "overflow: stopped as the summary completes",
            overflow::stopped_summary(seed, true),
        ),
        (
            "overflow: a kept turn after a cancelled ticket",
            overflow::kept_after_cancelled_ticket(seed),
        ),
        (
            "overflow: a turn kept by two installs",
            overflow::kept_twice(seed),
        ),
    ];
    PreparedCompactionMutation::NONE.apply();
    let mut stats = PreparedCompactionStats::default();
    let mut digest = FNV_OFFSET;
    let mut wrong = Vec::new();
    for (name, case) in cases {
        match case {
            Ok(requests) => {
                stats.cases += 1;
                stats.requests += requests;
                digest = fnv(digest, format!("{name} {requests}").as_bytes());
            }
            Err(error) => wrong.push(format!("{name}: {error}")),
        }
    }
    match wrong.is_empty() {
        true => Ok((digest, stats)),
        false => Err(wrong.join(" | ")),
    }
}
