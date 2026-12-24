use std::collections::BTreeMap;

use serde_json::value::RawValue;

use crate::{
    Digest, DurableFold, Fact, FactSink, FoldError, Folded, InputKind, Marker, Outcome, OwnedFact,
    Snapshot, StoreError, StoreFuture, StoredFact, TurnStatus, Values,
};

pub struct Replay {
    pub snapshot: Option<Snapshot>,
    pub facts: Vec<(u64, StoredFact)>,
    pub blobs: BTreeMap<Digest, Box<RawValue>>,
}

pub enum Opening {
    Replayed {
        replay: Replay,
        head: u64,
    },
    Indexed {
        replay: Replay,
        values: Values,
        head: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactToolOutcome {
    Completed,
    Failed,
    Unknown,
}

#[derive(Clone, Debug)]
pub enum FactTranscriptItem {
    User(String),
    Reasoning(String),
    Assistant(String),
    Tool {
        call_id: String,
        name: String,
        arguments: String,
        parent_call_id: Option<String>,
    },
    ToolResult {
        call_id: String,
        output: String,
        outcome: FactToolOutcome,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactTurnStatus {
    Completed,
    Failed,
    Cancelled,
    Pending,
}

#[derive(Clone, Debug)]
pub struct FactTurn {
    pub id: String,
    pub preview: Option<String>,
    pub status: FactTurnStatus,
    pub input: serde_json::Value,
}

#[derive(Clone, Debug)]
pub struct FactHistory {
    pub transcript: Vec<FactTranscriptItem>,
    pub turns: Vec<FactTurn>,
}

pub type Append = Box<dyn FnOnce(Replay, &mut dyn FactSink) -> Result<u64, FoldError> + Send>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptTurn {
    pub request_id: String,
    pub finished: bool,
}

pub type Resolved<'a> = Fact<&'a RawValue, &'a RawValue>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefusalTrigger {
    Prompt,
    Steer,
    AgentMessage,
    ToolResult,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TurnRefusal {
    pub trigger: RefusalTrigger,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fallback: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TailTurn {
    pub request_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<TurnRefusal>,
}

const TAIL_TURNS: &str = "\"tail_turns\"";

fn tail_turns(decision: &RawValue) -> Vec<TailTurn> {
    #[derive(serde::Deserialize)]
    struct Installed {
        #[serde(default)]
        tail_turns: Vec<TailTurn>,
    }
    if !decision.get().contains(TAIL_TURNS)
        || crate::sim::mutated(crate::sim::Mutation::TailTurnsUnread)
    {
        return Vec::new();
    }
    serde_json::from_str::<BTreeMap<String, Installed>>(decision.get())
        .ok()
        .filter(|tagged| tagged.len() == 1)
        .and_then(|tagged| tagged.into_values().next())
        .map(|installed| installed.tail_turns)
        .unwrap_or_default()
}

pub struct Rewinding<'a, F> {
    pub current: &'a F,
    pub boundary: &'a F,
    pub tail: Option<usize>,
    pub refusal: Option<&'a TurnRefusal>,
    pub requested: &'a F,
    pub dropped: &'a [(u64, StoredFact)],
    pub turn: &'a str,
}

impl<F> Rewinding<'_, F> {
    #[must_use]
    pub fn decides(&self, tags: &[&str]) -> bool {
        let tagged = |json: &str| {
            serde_json::from_str::<BTreeMap<String, serde::de::IgnoredAny>>(json)
                .is_ok_and(|tagged| tags.iter().any(|tag| tagged.contains_key(*tag)))
        };
        let mut rewinding: Option<&str> = None;
        self.dropped.iter().any(|(_, fact)| match fact {
            Fact::Input(input) if rewound(&input.turn).is_some() => {
                rewinding = Some(&input.turn);
                false
            }
            Fact::Marker(Marker::Status { turn, .. }) => {
                if rewinding == Some(turn.as_str()) {
                    rewinding = None;
                }
                false
            }
            _ if rewinding.is_some() => false,
            Fact::Input(input) if input.kind == InputKind::Harness => match &input.value {
                crate::Value::Inline(json) => tagged(json.get()),
                crate::Value::Blob(_) => false,
            },
            Fact::Decision(crate::Decision::Backend(decision)) => tagged(decision.get()),
            _ => false,
        })
    }
}

const REWIND: &str = "rewind/";

fn rewind_turn(before: &str) -> String {
    format!("{REWIND}{}/{before}", nanocode_platform::uuid_v7())
}

fn rewound(turn: &str) -> Option<&str> {
    turn.strip_prefix(REWIND)?
        .split_once('/')
        .map(|(_, before)| before)
}

struct Prompted {
    request_id: String,
    prompt: Option<usize>,
    cut: usize,
    tail: Option<usize>,
    refusal: Option<TurnRefusal>,
    finished: Option<usize>,
}

struct Live {
    turns: Vec<Prompted>,
    dead: Vec<std::ops::Range<usize>>,
}

impl Replay {
    #[must_use]
    pub fn prompt_turns(&self) -> Vec<PromptTurn> {
        self.live()
            .turns
            .into_iter()
            .map(|prompted| PromptTurn {
                request_id: prompted.request_id,
                finished: prompted.finished.is_some(),
            })
            .collect()
    }

    fn live(&self) -> Live {
        let mut live = Live {
            turns: Vec::new(),
            dead: Vec::new(),
        };
        for (index, (_, fact)) in self.facts.iter().enumerate() {
            let turn = match fact {
                Fact::Input(input) => Some(&input.turn),
                Fact::Marker(Marker::Status { turn, .. }) => Some(turn),
                _ => None,
            };
            if let Some(before) = turn.and_then(|turn| rewound(turn)) {
                if let Some(at) = live.turns.iter().position(|held| held.request_id == before) {
                    if !crate::sim::mutated(crate::sim::Mutation::RewindLiveKeepsDead) {
                        live.dead.push(live.turns[at].cut..index);
                    }
                    live.turns.truncate(at);
                }
                continue;
            }
            match fact {
                Fact::Input(input) if input.kind == InputKind::Prompt => {
                    match live
                        .turns
                        .iter_mut()
                        .find(|held| held.request_id == input.turn)
                    {
                        Some(held) => drop(held.prompt.get_or_insert(index)),
                        None => live.turns.push(Prompted {
                            request_id: input.turn.clone(),
                            prompt: Some(index),
                            cut: index,
                            tail: None,
                            refusal: None,
                            finished: None,
                        }),
                    }
                }
                Fact::Decision(crate::Decision::Backend(decision)) => {
                    let turns = tail_turns(decision);
                    if turns.is_empty() {
                        continue;
                    }
                    let Some(installed) = self.facts[index..]
                        .iter()
                        .position(|(_, fact)| matches!(fact, Fact::ModelOut(_)))
                        .map(|at| index + at + 1)
                    else {
                        continue;
                    };
                    for turn in turns {
                        let cut = match turn.start {
                            Some(_) => installed,
                            None if self.ran(&turn.request_id, index) => continue,
                            None => self
                                .first(&turn.request_id, installed)
                                .unwrap_or(self.facts.len()),
                        };
                        let held = live
                            .turns
                            .iter()
                            .position(|held| held.request_id == turn.request_id)
                            .map(|at| live.turns.remove(at));
                        live.turns.push(Prompted {
                            request_id: turn.request_id,
                            prompt: held.as_ref().and_then(|held| held.prompt),
                            cut,
                            tail: turn.start.and_then(|start| usize::try_from(start).ok()),
                            refusal: turn.refusal,
                            finished: held
                                .and_then(|held| held.finished)
                                .or_else(|| turn.end.map(|_| usize::MIN)),
                        });
                    }
                }
                Fact::Marker(Marker::Status {
                    turn,
                    status: TurnStatus::Finished { .. },
                }) => {
                    if let Some(held) = live.turns.iter_mut().find(|held| held.request_id == *turn)
                    {
                        held.finished.get_or_insert(index);
                    }
                }
                _ => {}
            }
        }
        live
    }

    fn ran(&self, turn: &str, before: usize) -> bool {
        self.facts[..before].iter().any(|(_, fact)| match fact {
            Fact::Input(input) => input.kind == InputKind::Harness && input.turn == turn,
            Fact::ModelOut(out) => out.turn == turn,
            Fact::Intent(intent) => intent.turn.as_deref() == Some(turn),
            _ => false,
        })
    }

    fn first(&self, turn: &str, from: usize) -> Option<usize> {
        let named = |fact: &StoredFact| match fact {
            Fact::Input(input) => input.turn == turn,
            Fact::ModelOut(out) => out.turn == turn,
            Fact::Intent(intent) => intent.turn.as_deref() == Some(turn),
            Fact::Marker(Marker::Status { turn: held, .. }) => held == turn,
            _ => false,
        };
        self.facts[from..]
            .iter()
            .position(|(_, fact)| named(fact))
            .map(|at| from + at)
    }

    pub fn visit(&self, mut visit: impl FnMut(u64, Resolved<'_>)) -> Result<(), FoldError> {
        if self.snapshot.is_some() {
            return Err(FoldError::Decode {
                seq: 0,
                reason: "a visit resolves blobs from a replay's facts, and this replay starts at a snapshot".to_owned(),
            });
        }
        let dead = self.live().dead;
        let mut values = Values::default();
        for (index, (seq, fact)) in self.facts.iter().enumerate() {
            values.observe(*seq, fact)?;
            if matches!(fact, Fact::Marker(Marker::Blob { .. }))
                || dead.iter().any(|range| range.contains(&index))
            {
                continue;
            }
            let resolved = fact.try_map(
                |value| match value {
                    crate::Value::Inline(json) => Ok(&**json),
                    crate::Value::Blob(reference) => {
                        let digest = values.digest(*reference).ok_or(FoldError::UnknownBlob {
                            seq: *seq,
                            blob: *reference,
                        })?;
                        self.blobs
                            .get(digest)
                            .map(|json| &**json)
                            .ok_or(FoldError::MissingBlob { digest: *digest })
                    }
                },
                |decision| Ok::<_, FoldError>(&**decision),
            )?;
            visit(*seq, resolved);
        }
        Ok(())
    }

    fn before(&self, index: usize) -> Self {
        Self {
            snapshot: None,
            facts: self.facts[..index].to_vec(),
            blobs: self.blobs.clone(),
        }
    }
}

#[derive(Debug)]
pub enum RewindError {
    Store(StoreError),
    Fold(FoldError),
    UnknownTurn(String),
    Unfinished(String),
    Refused(String),
}

impl std::fmt::Display for RewindError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Store(error) => error.fmt(formatter),
            Self::Fold(error) => error.fmt(formatter),
            Self::UnknownTurn(turn) => write!(
                formatter,
                "turn {turn} is not in the session's live context: it never ran, a rewind removed it, or a compaction replaced it"
            ),
            Self::Unfinished(turn) => write!(
                formatter,
                "turn {turn} had not finished where the rewind would cut, so that point is no turn boundary"
            ),
            Self::Refused(reason) => formatter.write_str(reason),
        }
    }
}

impl std::error::Error for RewindError {}

impl From<StoreError> for RewindError {
    fn from(error: StoreError) -> Self {
        Self::Store(error)
    }
}

impl From<FoldError> for RewindError {
    fn from(error: FoldError) -> Self {
        Self::Fold(error)
    }
}

pub trait FactLogs: Send + Sync {
    fn scoped(&self, state: &str, turns: bool) -> std::sync::Arc<dyn FactLog>;

    fn described(
        &self,
        _state: String,
        _summary: crate::StateSummary,
    ) -> StoreFuture<'_, Result<(), StoreError>> {
        Box::pin(async { Ok(()) })
    }

    fn history(
        &self,
        _state: String,
    ) -> StoreFuture<'_, Result<Option<serde_json::Value>, StoreError>> {
        Box::pin(async { Ok(None) })
    }

    fn typed_history(
        &self,
        _state: String,
    ) -> StoreFuture<'_, Result<Option<FactHistory>, StoreError>> {
        Box::pin(async { Ok(None) })
    }

    fn steer_read(
        &self,
        _state: String,
        _message_id: String,
    ) -> StoreFuture<'_, Result<Option<Option<bool>>, StoreError>> {
        Box::pin(async { Ok(None) })
    }

    fn answers_after(
        &self,
        _state: String,
        _request_id: String,
    ) -> StoreFuture<'_, Result<Option<Vec<(String, String)>>, StoreError>> {
        Box::pin(async { Ok(None) })
    }
}

pub trait FactLog: Send + Sync {
    fn replay(&self) -> StoreFuture<'_, Result<Replay, StoreError>>;

    fn replay_cached<'a>(
        &'a self,
        _family: &'a str,
        _format: u32,
    ) -> StoreFuture<'a, Result<Replay, StoreError>> {
        self.replay()
    }

    fn replay_head<'a>(
        &'a self,
        family: &'a str,
        format: u32,
    ) -> StoreFuture<'a, Result<(Replay, u64), StoreError>> {
        Box::pin(async move {
            let replay = self.replay_cached(family, format).await?;
            let fact = replay.facts.last().map_or(0, |(seq, _)| *seq);
            let snapshot = replay.snapshot.as_ref().map_or(0, |snapshot| snapshot.seq);
            let head = fact.max(snapshot);
            Ok((replay, head))
        })
    }

    fn opening<'a>(
        &'a self,
        family: &'a str,
        format: u32,
    ) -> StoreFuture<'a, Result<Opening, StoreError>> {
        Box::pin(async move {
            let (replay, head) = self.replay_head(family, format).await?;
            Ok(Opening::Replayed { replay, head })
        })
    }

    fn append(&self, after: u64, write: Append) -> StoreFuture<'_, Result<u64, StoreError>>;

    fn acknowledge_input(&self) -> StoreFuture<'_, Result<(), StoreError>> {
        self.pin()
    }

    fn pin(&self) -> StoreFuture<'_, Result<(), StoreError>> {
        Box::pin(async { Ok(()) })
    }

    fn logs_facts(&self) -> StoreFuture<'_, Result<bool, StoreError>> {
        Box::pin(async { Ok(false) })
    }

    fn content_refs(&self) -> bool {
        false
    }

    fn resend_turns(&self) -> Option<u64> {
        None
    }

    fn reconciles(&self) -> bool {
        false
    }

    fn holds<'a>(&'a self, _input: &'a InputKind) -> StoreFuture<'a, Result<bool, StoreError>> {
        Box::pin(async { Ok(false) })
    }

    fn remembers(&self) -> bool {
        false
    }

    fn remember(&self, _snapshot: Snapshot) {}

    fn persists(&self) -> bool {
        false
    }

    fn persist(&self, _snapshot: Snapshot) -> StoreFuture<'_, Result<(), StoreError>> {
        Box::pin(async { Ok(()) })
    }

    fn snapshot_due(&self, _gates: u64, _bytes: u64) -> StoreFuture<'_, Result<bool, StoreError>> {
        Box::pin(async { Ok(false) })
    }

    /// Remaining byte budget for Fold sections before a snapshot's written size exceeds
    /// live.stored() when no prior chunks exist; None when unbounded or unknown.
    fn snapshot_budget(&self) -> StoreFuture<'_, Result<Option<u64>, StoreError>> {
        Box::pin(async { Ok(None) })
    }
}

struct Forward<'a>(&'a mut dyn FactSink);

impl FactSink for Forward<'_> {
    fn next(&self) -> u64 {
        self.0.next()
    }

    fn put_blob(&mut self, digest: &Digest, json: &RawValue) -> Result<(), FoldError> {
        self.0.put_blob(digest, json)
    }

    fn put_interned(&mut self, digest: &Digest, json: &RawValue) -> Result<(), FoldError> {
        self.0.put_interned(digest, json)
    }

    fn append(&mut self, fact: StoredFact) -> Result<u64, FoldError> {
        self.0.append(fact)
    }

    fn cache_due(&self) -> bool {
        self.0.cache_due()
    }

    fn values(&self) -> Option<&Values> {
        self.0.values()
    }

    fn cache(&mut self, snapshot: &Snapshot) -> Result<Vec<(u64, StoredFact)>, FoldError> {
        self.0.cache(snapshot)
    }
}

fn folded<F: DurableFold>(replay: Replay) -> Result<Folded<F>, FoldError> {
    let Replay {
        snapshot,
        facts,
        blobs,
    } = replay;
    let blob = |digest: &Digest| {
        blobs
            .get(digest)
            .map(|json| &**json)
            .ok_or(FoldError::MissingBlob { digest: *digest })
    };
    Folded::open(snapshot, facts, blob).map(|(folded, _)| folded)
}

fn indexed<F: DurableFold>(replay: Replay, values: Values) -> Result<Folded<F>, FoldError> {
    let Replay {
        snapshot,
        facts,
        blobs,
    } = replay;
    assert!(
        facts
            .iter()
            .all(|(_, fact)| !matches!(fact, crate::Fact::Marker(crate::Marker::Blob { .. }))),
        "an indexed replay holds its blobs in its values, never as markers"
    );
    let start = match snapshot {
        Some(snapshot) => folded(Replay {
            snapshot: Some(Snapshot { values, ..snapshot }),
            facts: Vec::new(),
            blobs: BTreeMap::new(),
        })?,
        None => Folded::over(values),
    };
    caught_up(
        start,
        Replay {
            snapshot: None,
            facts,
            blobs,
        },
    )
}

fn caught_up<F: DurableFold>(
    mut folded: Folded<F>,
    unseen: Replay,
) -> Result<Folded<F>, FoldError> {
    let Replay {
        snapshot,
        facts,
        blobs,
    } = unseen;
    assert!(
        snapshot.is_none(),
        "the facts a fold has not seen come without a snapshot"
    );
    assert!(
        facts.iter().all(|(seq, _)| *seq > folded.seq()),
        "the facts a fold has not seen follow it"
    );
    let blob = |digest: &Digest| {
        blobs
            .get(digest)
            .map(|json| &**json)
            .ok_or(FoldError::MissingBlob { digest: *digest })
    };
    folded.prepare_replay(&facts);
    let outcome = (|| {
        for (seq, fact) in &facts {
            folded.replay(*seq, fact, &blob)?;
        }
        Ok(())
    })();
    folded.finish_replay();
    outcome?;
    Ok(folded)
}

pub async fn fold_facts<F: DurableFold>(log: &dyn FactLog) -> Result<Folded<F>, StoreError> {
    let (folded, head) = match opened::<F>(log).await? {
        (Err(FoldError::Decode { .. }), _, true) => {
            crate::sim::refused_snapshot();
            let (folded, head, _) = opened::<F>(log).await?;
            (folded.map_err(StoreError::from)?, head)
        }
        (folded, head, _) => (folded.map_err(StoreError::from)?, head),
    };
    if crate::sim::mutated(crate::sim::Mutation::FoldStopsAtOwnFact) {
        return Ok(folded);
    }
    Ok(folded.seen_through(head))
}

async fn opened<F: DurableFold>(
    log: &dyn FactLog,
) -> Result<(Result<Folded<F>, FoldError>, u64, bool), StoreError> {
    Ok(match log.opening(F::FAMILY, F::FORMAT).await? {
        Opening::Replayed { replay, head } => {
            let snapshot = replay.snapshot.is_some();
            (folded(replay), head, snapshot)
        }
        Opening::Indexed {
            replay,
            values,
            head,
        } => {
            let snapshot = replay.snapshot.is_some();
            (indexed(replay, values), head, snapshot)
        }
    })
}

pub async fn commit_fact<F>(
    log: &dyn FactLog,
    folded: Folded<F>,
    fact: OwnedFact<F::Decision>,
) -> Result<(Folded<F>, u64), StoreError>
where
    F: DurableFold + Send + 'static,
    F::Decision: Send + 'static,
{
    let (folded, seq) = commit_fact_with(log, folded, move |_| Ok(Some(fact))).await?;
    Ok((
        folded,
        seq.expect("a fact decided before the append commits"),
    ))
}

pub async fn commit_fact_with<F, D, P>(
    log: &dyn FactLog,
    folded: Folded<F>,
    decide: D,
) -> Result<(Folded<F>, Option<u64>), StoreError>
where
    F: DurableFold + Send + 'static,
    F::Decision: Send + 'static,
    D: FnOnce(&F) -> Result<Option<P>, FoldError> + Send + 'static,
    P: std::borrow::Borrow<OwnedFact<F::Decision>>,
{
    append(log, folded, move |folded, sink| {
        let Some(fact) = decide(folded.state())? else {
            return Ok((folded, None));
        };
        let (folded, seq) = folded.commit(sink, fact.borrow())?;
        Ok((folded, Some(seq)))
    })
    .await
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForkPolicy {
    Ordinary,
    Compactable,
}

impl ForkPolicy {
    #[must_use]
    pub fn compactable() -> Self {
        if crate::sim::mutated(crate::sim::Mutation::CompactableForkOrdinary) {
            Self::Ordinary
        } else {
            Self::Compactable
        }
    }

    fn closes(self, outcome: Outcome) -> bool {
        match outcome {
            Outcome::Completed => true,
            Outcome::Cancelled => {
                self == Self::Ordinary
                    && !crate::sim::mutated(crate::sim::Mutation::CancelledTurnUnforkable)
            }
            Outcome::Failed => {
                self == Self::Ordinary
                    && crate::sim::mutated(crate::sim::Mutation::FailedTurnForkable)
            }
        }
    }
}

pub fn incomplete_turn<'a, V: 'a, D: 'a>(
    facts: impl IntoIterator<Item = &'a Fact<V, D>>,
) -> Option<usize> {
    incomplete_turn_by(facts, ForkPolicy::Compactable)
}

pub fn incomplete_turn_by<'a, V: 'a, D: 'a>(
    facts: impl IntoIterator<Item = &'a Fact<V, D>>,
    policy: ForkPolicy,
) -> Option<usize> {
    let mut pending = None;
    for (index, fact) in facts.into_iter().enumerate() {
        match fact {
            Fact::Input(input) if input.kind == InputKind::Prompt => {
                pending.get_or_insert(index);
            }
            Fact::Marker(Marker::Status {
                status: TurnStatus::Finished { outcome, .. },
                ..
            }) if policy.closes(*outcome) => pending = None,
            _ => {}
        }
    }
    pending
}

impl<F: DurableFold + Send + 'static> Folded<F>
where
    F::Decision: Send + 'static,
{
    pub async fn before_incomplete_turn(log: &dyn FactLog) -> Result<Option<Self>, StoreError> {
        Self::before_incomplete_turn_by(log, ForkPolicy::Compactable).await
    }

    pub async fn before_incomplete_turn_by(
        log: &dyn FactLog,
        policy: ForkPolicy,
    ) -> Result<Option<Self>, StoreError> {
        let mut replay = log.replay().await?;
        let Some(index) = incomplete_turn_by(replay.facts.iter().map(|(_, fact)| fact), policy)
        else {
            return Ok(None);
        };
        replay.facts.truncate(index);
        Ok(Some(folded(replay)?))
    }

    pub async fn rewind<R>(
        log: &dyn FactLog,
        before: &str,
        rewound: R,
    ) -> Result<(Self, Vec<String>), RewindError>
    where
        R: FnOnce(Rewinding<'_, F>) -> Result<Vec<OwnedFact<F::Decision>>, RewindError>,
    {
        let replay = log.replay().await?;
        if replay.snapshot.is_some() {
            return Err(RewindError::Store(StoreError::NotCommitted(
                "a rewind folds the log's facts, and this log replays from a snapshot".to_owned(),
            )));
        }
        let turns = replay.live().turns;
        let Some(start) = turns.iter().position(|turn| turn.request_id == before) else {
            return Err(RewindError::UnknownTurn(before.to_owned()));
        };
        let cut = turns[start].cut;
        let prompt = turns[start].prompt.unwrap_or(cut);
        if let Some(open) = turns[..start]
            .iter()
            .find(|turn| turn.finished.is_none_or(|finished| finished > prompt))
        {
            return Err(RewindError::Unfinished(open.request_id.clone()));
        }
        let dropped = turns[start..]
            .iter()
            .map(|turn| turn.request_id.clone())
            .collect();
        let tail_start = turns[start].tail;
        let refusal = turns[start..]
            .iter()
            .filter_map(|turn| turn.refusal.as_ref())
            .find(|refusal| refusal.fallback);
        let boundary = folded::<F>(replay.before(cut))?;
        let tail = replay.facts[cut..].to_vec();
        let answered = match tail_start {
            Some(_) => cut,
            None => tail
                .iter()
                .position(|(_, fact)| matches!(fact, Fact::ModelOut(_)))
                .map_or(replay.facts.len(), |at| cut + at),
        };
        let requested = folded::<F>(replay.before(answered))?;
        let current = folded::<F>(replay)?;
        let turn = rewind_turn(before);
        let facts = rewound(Rewinding {
            current: current.state(),
            boundary: boundary.state(),
            tail: tail_start,
            refusal,
            requested: requested.state(),
            dropped: &tail,
            turn: &turn,
        })?;
        let folded = current.commit_batch(log, facts, Some(turn)).await?;
        Ok((folded, dropped))
    }

    pub async fn commit_cut(
        self,
        log: &dyn FactLog,
        facts: Vec<OwnedFact<F::Decision>>,
    ) -> Result<Self, StoreError>
    where
        F::Decision: Sync,
    {
        let facts: std::sync::Arc<[_]> = facts.into();
        self.commit_cut_with(log, move |_| Ok(std::sync::Arc::clone(&facts)))
            .await
    }

    pub async fn commit_cut_with<B, P>(
        self,
        log: &dyn FactLog,
        build: B,
    ) -> Result<Self, StoreError>
    where
        B: Fn(&F) -> Result<P, FoldError> + Send + Sync + 'static,
        P: AsRef<[OwnedFact<F::Decision>]> + Send + Sync + 'static,
    {
        let at = self.seq();
        let early = crate::sim::mutated(crate::sim::Mutation::CutBuiltBeforeAppend)
            .then(|| build(self.state()))
            .transpose()?;
        let build = std::sync::Arc::new((build, early));
        let write = move |mut folded: Self, sink: &mut Forward<'_>| {
            let (build, early) = &*build;
            let built = match early {
                Some(_) => None,
                None => Some(build(folded.state())?),
            };
            for fact in early.iter().chain(&built).flat_map(AsRef::as_ref) {
                folded = folded.commit(sink, fact)?.0;
            }
            let seq = folded.seq();
            Ok((folded, Some(seq)))
        };
        let (admit, mut admitted) = nanocode_sync::oneshot::channel();
        let first = write.clone();
        let result = append(log, self, move |folded, sink| {
            let _ = admit.send(());
            first(folded, sink)
        })
        .await;
        match result {
            Err(error @ StoreError::NotCommitted(_)) if admitted.try_recv().is_err() => {
                let current = fold_facts::<F>(log).await?;
                if current.seq() == at {
                    return Err(error);
                }
                append(log, current, write).await.map(|(folded, _)| folded)
            }
            result => result.map(|(folded, _)| folded),
        }
    }

    pub async fn commit_batch(
        self,
        log: &dyn FactLog,
        facts: Vec<OwnedFact<F::Decision>>,
        finish: Option<String>,
    ) -> Result<Self, StoreError> {
        let (folded, _) = append(log, self, move |mut folded, sink| {
            for fact in facts {
                folded = folded.commit(sink, &fact)?.0;
            }
            if let Some(turn) = finish {
                let status = TurnStatus::Finished {
                    last: folded.seq(),
                    outcome: Outcome::Completed,
                    result: RawValue::NULL.to_owned(),
                    cost_usd: None,
                };
                folded = folded
                    .commit(sink, &Fact::Marker(Marker::Status { turn, status }))?
                    .0;
            }
            let seq = folded.seq();
            Ok((folded, Some(seq)))
        })
        .await?;
        Ok(folded)
    }
}

async fn append<F: DurableFold + Send + 'static>(
    log: &dyn FactLog,
    folded: Folded<F>,
    write: impl FnOnce(Folded<F>, &mut Forward<'_>) -> Result<(Folded<F>, Option<u64>), FoldError>
    + Send
    + 'static,
) -> Result<(Folded<F>, Option<u64>), StoreError> {
    let (slot, mut committed) = nanocode_sync::oneshot::channel();
    let after = folded.seq();
    log.append(
        after,
        Box::new(move |unseen, sink| {
            let mut folded = caught_up(folded, unseen)?;
            if let Some(values) = sink.values() {
                folded = folded.indexed_through(sink.next() - 1, values)?;
            }
            let mut forward = Forward(sink);
            let (mut folded, written) = write(folded, &mut forward)?;
            let seq = folded.seq();
            if written.is_some() && forward.cache_due() {
                folded = folded.cache(&mut forward)?;
            }
            drop(slot.send((folded, written)));
            Ok(seq)
        }),
    )
    .await?;
    let committed = committed
        .try_recv()
        .ok()
        .expect("an append that returned a seq committed its fold");
    Ok(committed)
}
