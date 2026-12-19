use std::collections::HashSet;
use std::sync::Arc;

use nanocode_durability_core::{
    Decision, DurableFold, Fact, InputKind, IntentTarget, Marker, Outcome, OwnedFact, TurnStatus,
    incomplete_turn,
};
use nanocode_gatelog::{
    Block, Entry, Hash, Head, LiveContext, Resume, Session, Status, Turn, hash, put_entry,
};
use nanocode_sync::AtomMap;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

use crate::{Extract, GateFacts, GateSession, GatesError, Tools, used};

pub type HistoryFact = OwnedFact<Box<RawValue>>;

type Result<T> = std::result::Result<T, GatesError>;

const CONTINUATION: &str = "nanocode:continuation:";

pub fn continuation_id(id: &str) -> Option<&str> {
    id.strip_prefix(CONTINUATION)
}

pub trait Continuation: DurableFold + Clone + Send + Sync {
    fn history(&self) -> Result<Vec<Hash>>;
    fn compacted_history(&self) -> Result<Vec<Hash>> {
        self.history()
    }
    fn closed_history(&self) -> Result<Vec<Hash>> {
        self.history()
    }
    fn committed_template(&self) -> Result<Option<HistoryFact>>;
    fn prepare(&self, target: &Self, suffix: &mut Vec<HistoryFact>) -> Result<()>;
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateCut {
    epoch: u64,
    root: u64,
    last: u64,
    digest: Hash,
    entries: usize,
    facts: usize,
}

impl GateCut {
    pub const fn compacted_from(self, seed: Self) -> bool {
        self.epoch == seed.epoch && self.root > seed.last
    }
}

pub struct History {
    session: GateSession,
    extract: Arc<dyn Extract>,
    tools: Arc<dyn Tools>,
    cut: GateCut,
    after: Option<GateCut>,
    facts: Vec<HistoryFact>,
}

fn invalid(reason: impl ToString) -> GatesError {
    GatesError::Facts(reason.to_string())
}

fn fingerprint(live: &LiveContext, last: u64) -> Hash {
    let mut digest = Hash::default();
    let mut entries = live.iter().peekable();
    let mut framed = Vec::new();
    for gate in live.gates().iter().take_while(|gate| gate.seq <= last) {
        framed.clear();
        framed.extend(digest);
        framed.extend(gate.seq.to_le_bytes());
        framed.extend(gate.epoch.to_le_bytes());
        framed.extend(gate.turn.to_le_bytes());
        framed.push(gate.kind.byte());
        while let Some(entry) = entries.next_if(|entry| entry.at.seq == gate.seq) {
            put_entry(&mut framed, &mut Vec::new(), &entry.entry);
        }
        digest = hash(&framed);
    }
    digest
}

impl GateFacts {
    async fn settled_log(&self, id: &str, after: Option<GateCut>) -> Result<(GateSession, Hash)> {
        let config = self.config();
        let session = Session::new(id);
        let mut read = Resume::new(session.key());
        let head = config.store.live(&session, &mut read).await?;
        if head.last == 0 || head.deferred_base != 0 {
            return Err(invalid("a continuation requires a settled gate log"));
        }
        let live = read.finish(head)?;
        if let Some(cut) = after
            && (cut.epoch != head.epoch
                || cut.root != head.root
                || cut.last > head.last
                || (!crate::sim::mutated(crate::sim::Mutation::CutPrefixUnchecked)
                    && fingerprint(&live, cut.last) != cut.digest))
        {
            return Err(invalid("the source no longer extends the fork cut"));
        }
        let digest = fingerprint(&live, head.last);
        let session = GateSession::open_resumed(
            config.store.clone(),
            session,
            config.policy,
            live,
            Vec::new(),
            Vec::new(),
        )
        .await?;
        if *session.writer()?.turn() != Turn::Open {
            return Err(invalid("the gate log ends in an unfinished turn"));
        }
        Ok((session, digest))
    }

    pub async fn settled_history(&self, id: &str, after: Option<GateCut>) -> Result<History> {
        let (mut session, digest) = self.settled_log(id, after).await?;
        let head = session.live()?.head();
        let config = self.config();
        let extract = self.log(id).extract();
        session.prefetch().await?;
        for digest in session.live()?.templates() {
            if session.prefetched_template(digest).map(hash).as_ref() != Some(digest) {
                return Err(invalid("a template no longer matches its gate"));
            }
        }
        session.tool_table(&*extract)?;
        let entries = fork_entry(session.live()?);
        if let Some(cut) = after {
            check_entries(session.live()?, cut.entries, &*extract)?;
        }
        let facts = session
            .rebuild_prefix(0, session.live()?.len(), &*extract, &*config.tools)
            .await?;
        Ok(History {
            session,
            after,
            extract,
            tools: Arc::clone(&config.tools),
            cut: GateCut {
                epoch: head.epoch,
                root: head.root,
                last: head.last,
                digest,
                entries,
                facts: fork_fact(&facts),
            },
            facts,
        })
    }
}

fn fork_fact(facts: &[HistoryFact]) -> usize {
    if crate::sim::mutated(crate::sim::Mutation::CutAtLastClose) {
        return facts
            .iter()
            .rposition(|fact| {
                matches!(
                    fact,
                    Fact::Marker(Marker::Status {
                        status: TurnStatus::Finished { .. },
                        ..
                    })
                )
            })
            .map_or(0, |at| at + 1);
    }
    incomplete_turn(facts).unwrap_or(facts.len())
}

fn fork_entry(live: &LiveContext) -> usize {
    live.iter()
        .enumerate()
        .filter(|(_, record)| {
            matches!(
                record.entry,
                Entry::Close(nanocode_gatelog::Outcome::Completed)
                    | Entry::Summary(_)
                    | Entry::Seen(_)
            )
        })
        .last()
        .map_or(0, |(index, _)| index + 1)
}

fn check_entries(live: &LiveContext, from: usize, extract: &dyn Extract) -> Result<()> {
    let mut pending = HashSet::new();
    let mut ids = HashSet::new();
    let mut next = 0;
    for record in live.iter().skip(from) {
        match &record.entry {
            Entry::Summary(_) | Entry::Seen(_) => return Err(invalid("the source was compacted")),
            Entry::Output { call, blocks } => {
                if *call != next || !pending.is_empty() {
                    return Err(invalid("non-contiguous or unsettled model round"));
                }
                next += 1;
                for (index, block) in blocks.iter().enumerate() {
                    if let Some(tool) = used(extract, blocks, index) {
                        if !ids.insert(tool.id) {
                            return Err(invalid("duplicate tool use in the source suffix"));
                        }
                        pending.insert((*call, index as u64));
                    } else if matches!(block, Block::ToolUse { .. } | Block::Retrieve(_)) {
                        return Err(invalid("unsupported source tool or referenced output"));
                    }
                }
            }
            Entry::Result {
                call,
                block,
                status,
                ..
            } => {
                if !matches!(status, Status::Ok | Status::Error)
                    || !pending.remove(&(*call, *block))
                {
                    return Err(invalid(
                        "unpaired or uncertain tool result in the source suffix",
                    ));
                }
            }
            Entry::Close(_) if pending.is_empty() => next = 0,
            Entry::Close(_) => {
                return Err(invalid("a source turn closed with an unpaired tool use"));
            }
            Entry::Tools(_) | Entry::Input { .. } | Entry::Value { .. } | Entry::Template(_) => {}
        }
    }
    if !pending.is_empty() {
        return Err(invalid("the source has pending tools"));
    }
    Ok(())
}

fn apply<F: Continuation>(fold: &mut F, facts: &[HistoryFact], offset: usize) -> Result<()> {
    for (seq, fact) in (offset as u64 + 1..).zip(facts) {
        let fact: OwnedFact<F::Decision> = fact
            .try_map(
                |value| Ok(value.clone()),
                |value| serde_json::from_str(value.get()),
            )
            .map_err(invalid)?;
        fold.apply(seq, fact.seen()).map_err(invalid)?;
    }
    Ok(())
}

fn rebase(facts: &mut [HistoryFact], offset: u64) -> Result<()> {
    let mut output = None;
    for (seq, fact) in (offset + 1..).zip(facts) {
        match fact {
            Fact::Input(input) if input.kind == InputKind::Prompt => input.first = None,
            Fact::ModelOut(_) => output = Some(seq),
            Fact::Intent(intent) => {
                let IntentTarget::ToolUse(block) = &mut intent.target else {
                    return Err(invalid("cannot carry a nested intent"));
                };
                block.model_out = output.ok_or_else(|| invalid("intent without a model output"))?;
            }
            Fact::Marker(Marker::Status {
                status: TurnStatus::Finished { last, .. },
                ..
            }) => {
                *last = seq - 1;
                output = None;
            }
            _ => {}
        }
    }
    Ok(())
}

fn turns<'a>(before: &'a [HistoryFact], facts: &'a [HistoryFact]) -> Result<u64> {
    let mut ids = before
        .iter()
        .filter_map(|fact| match fact {
            Fact::Input(input) if input.kind == InputKind::Prompt => Some(&input.turn),
            _ => None,
        })
        .collect::<HashSet<_>>();
    let initial = ids.len();
    let mut prompt = None;
    let mut answered = false;
    for fact in facts {
        match fact {
            Fact::Input(input) if input.kind == InputKind::Prompt => {
                if prompt.replace(&input.turn).is_some() || !ids.insert(&input.turn) {
                    return Err(invalid("overlapping or duplicate source prompts"));
                }
            }
            Fact::ModelOut(out) => {
                if prompt != Some(&out.turn) {
                    return Err(invalid("model output outside its prompt"));
                }
                answered = true;
            }
            Fact::Marker(Marker::Status {
                turn,
                status: TurnStatus::Finished { outcome, .. },
            }) => {
                let completed = *outcome == Outcome::Completed;
                if let Some(id) = prompt.take()
                    && ((completed && !answered) || id != turn)
                {
                    return Err(invalid(format!(
                        "unanswered or mismatched prompt {id} / {turn}"
                    )));
                }
                answered = false;
            }
            Fact::Marker(Marker::Status { .. }) => return Err(invalid("incomplete source turn")),
            _ => {}
        }
    }
    if prompt.is_some() || (!facts.is_empty() && ids.len() == initial) {
        return Err(invalid("source changes do not form closed turns"));
    }
    Ok((ids.len() - initial) as u64)
}

struct ClosedSuffix<F> {
    turns: u64,
    prefix: F,
    proof: Vec<Hash>,
    added: Vec<Hash>,
}

fn closed_suffix<F: Continuation>(facts: &[HistoryFact], cut: usize) -> Result<ClosedSuffix<F>> {
    let (before, suffix) = facts.split_at(cut);
    let turns = turns(before, suffix)?;
    let mut prefix = F::default();
    apply(&mut prefix, before, 0)?;
    let proof = prefix.history()?;
    let mut current = prefix.clone();
    apply(&mut current, suffix, cut)?;
    let now = current.closed_history()?;
    let Some(added) = now.strip_prefix(proof.as_slice()) else {
        return Err(invalid("a source turn changed history before the cut"));
    };
    let added = added.to_vec();
    Ok(ClosedSuffix {
        turns,
        prefix,
        proof,
        added,
    })
}

impl History {
    pub const fn cut(&self) -> GateCut {
        self.cut
    }

    pub fn head(&self) -> Result<Head> {
        Ok(self.session.live()?.head())
    }

    fn fold<F: Continuation>(&self, facts: usize) -> Result<F> {
        let mut fold = F::default();
        apply(&mut fold, &self.facts[..facts], 0)?;
        Ok(fold)
    }

    /// The settled history before the cut, once the closed turns after it
    /// pass the target-independent checks a carry applies. A failure here
    /// refuses the cut before the host pays for compaction.
    pub fn proof<F: Continuation>(&self) -> Result<Vec<Hash>> {
        check_entries(self.session.live()?, self.cut.entries, &*self.extract)?;
        Ok(closed_suffix::<F>(&self.facts, self.cut.facts)?.proof)
    }

    pub fn messages<F: Continuation>(&self) -> Result<Vec<Hash>> {
        self.fold::<F>(self.facts.len())?.closed_history()
    }

    pub async fn carry<F: Continuation>(mut self, mut source: Self) -> Result<(u64, Vec<Hash>)> {
        let cut = source
            .after
            .ok_or_else(|| invalid("no verified fork cut"))?;
        if self.session.session() == source.session.session() {
            return Err(invalid("a continuation cannot replace its own source"));
        }
        if cut.facts > source.facts.len() {
            return Err(invalid("the source lost facts from the fork cut"));
        }
        let ClosedSuffix {
            turns: count,
            prefix,
            added,
            ..
        } = closed_suffix::<F>(&source.facts, cut.facts)?;
        let mut suffix = source.facts.split_off(cut.facts);
        let mut target = self.fold::<F>(self.facts.len())?;
        let mut expected = target.compacted_history()?;
        expected.extend(added);
        prefix.prepare(&target, &mut suffix)?;
        if !suffix.is_empty() {
            let Some(Fact::Marker(Marker::Status { .. })) = suffix.last() else {
                return Err(invalid("a continuation must finish at a turn boundary"));
            };
            if let Some(template) = target.committed_template()? {
                suffix.insert(suffix.len() - 1, template);
            }
            let id = format!("{CONTINUATION}{}", self.session.session().id());
            suffix.insert(suffix.len() - 1, Fact::Decision(Decision::Id { id }));
            rebase(&mut suffix, self.facts.len() as u64)?;
            apply(&mut target, &suffix, self.facts.len())?;
            if target.closed_history()? != expected {
                return Err(invalid(
                    "the proposed history does not match the carried suffix",
                ));
            }
            self.write(suffix).await?;
        }
        Ok((count, expected))
    }

    async fn write(&mut self, facts: Vec<HistoryFact>) -> Result<()> {
        let keys = AtomMap::new();
        self.session.claim().await?;
        for (seq, fact) in (self.facts.len() as u64 + 1..).zip(facts) {
            if matches!(fact, Fact::Intent(_)) {
                continue;
            }
            self.session
                .fact(seq, fact, &*self.extract, &*self.tools, &keys)
                .await?;
        }
        if *self.session.writer()?.turn() != Turn::Open
            || !self.session.writer()?.pending().is_empty()
        {
            return Err(invalid("the carried history did not close"));
        }
        Ok(())
    }
}
