use crate::control::candidate_id;
use crate::driver::{Inner, Job, OPEN, State, Turn};
use crate::fold::Tail;
use crate::turn::{CutStep, Spent, Summarized};
use nanocode_agent_core::{
    CompactionRefusal, NanocodeError, Result,
    backend::{BackendFuture, CompactionContent},
    compaction::{
        Captured, CompactionCut, CompactionFuture, CompactionInstalled, CompactionRun,
        CompactionTail, Compactor, ContextLoad, Install, Preparation, PreparedCompaction, Round,
        Ticket, TurnMark,
    },
};
use nanocode_backend_antigravity_client::{Auth, Content, Part};
use nanocode_backend_antigravity_tools::system_message;
use nanocode_durability::{agent_error, facts::TailTurn};
use nanocode_sync::Signal;
use std::sync::Arc;
use std::sync::atomic::Ordering;

#[derive(Clone)]
pub(crate) struct Prefix {
    contents: Arc<Vec<Content>>,
    items: usize,
}

impl PartialEq for Prefix {
    fn eq(&self, other: &Self) -> bool {
        self.items == other.items
            && (crate::sim::mutated(crate::sim::Mutation::RevisionIgnored)
                || held(&self.contents, self.items).eq_by(held(&other.contents, other.items)))
    }
}

struct Held<'a> {
    contents: &'a [Content],
    items: usize,
}

const fn held(contents: &[Content], items: usize) -> Held<'_> {
    Held { contents, items }
}

impl<'a> Iterator for Held<'a> {
    type Item = (&'a Content, usize);

    fn next(&mut self) -> Option<Self::Item> {
        if self.items == 0 {
            return None;
        }
        let (content, rest) = self.contents.split_first()?;
        let taken = content.parts.len().min(self.items);
        self.contents = rest;
        self.items -= taken;
        Some((content, taken))
    }
}

impl Held<'_> {
    fn eq_by(mut self, mut other: Held<'_>) -> bool {
        loop {
            match (self.next(), other.next()) {
                (None, None) => return true,
                (Some((left, taken)), Some((right, also)))
                    if taken == also
                        && left.role == right.role
                        && (Arc::ptr_eq(&left.parts, &right.parts)
                            || left.parts[..taken] == right.parts[..also]) => {}
                _ => return false,
            }
        }
    }
}

pub(crate) fn items(contents: &[Content]) -> usize {
    contents.iter().map(|content| content.parts.len()).sum()
}

fn unsent(contents: &[Content]) -> u64 {
    let from = contents
        .iter()
        .rposition(|content| content.role == "model")
        .unwrap_or(0);
    crate::clearing::estimate_tokens(&contents[from..])
}

impl State {
    pub(crate) fn next_input(&self) -> u64 {
        if crate::sim::mutated(crate::sim::Mutation::UnsentUncounted) {
            return self.prompt_tokens;
        }
        self.prompt_tokens.saturating_add(unsent(&self.contents))
    }
}

fn after(contents: &[Content], items: usize) -> Vec<Content> {
    let mut left = items;
    let mut tail = Vec::new();
    for content in contents {
        let before = content.parts.len().min(left);
        if left > 0
            && (before == content.parts.len()
                || crate::sim::mutated(crate::sim::Mutation::CutSplitsContent))
        {
            left -= before;
            continue;
        }
        left -= before;
        tail.push(match before {
            0 => content.clone(),
            before => Content {
                role: content.role.clone(),
                parts: Arc::new(content.parts[before..].to_vec()),
            },
        });
    }
    tail
}

fn position(contents: &[Content], cut: usize, item: usize) -> Result<u32> {
    let mut start = 0;
    let mut position = 1_u32;
    for content in contents {
        let end = start + content.parts.len();
        if start < item && end > cut {
            position = position.checked_add(1).ok_or_else(|| {
                NanocodeError::InvalidRequest("antigravity contents outgrow u32 entries".into())
            })?;
        }
        start = end;
    }
    Ok(position)
}

fn tail_turns(
    contents: &[Content],
    cut: usize,
    marks: Vec<TurnMark>,
    open: Option<&str>,
) -> Result<Vec<TailTurn>> {
    if crate::sim::mutated(crate::sim::Mutation::TailTurnsUnmarked) {
        return Ok(Vec::new());
    }
    marks
        .into_iter()
        .filter(|mark| {
            mark.start.is_none() || mark.end.is_some() || open == Some(mark.request_id.as_str())
        })
        .map(|mark| mark.placed(|item| position(contents, cut, item)))
        .collect()
}

enum Busy {
    Admitting(Arc<Signal>),
    Turn(Arc<Turn>),
}

impl Busy {
    async fn ended(self) {
        match self {
            Self::Admitting(ended) => ended.wait().await,
            Self::Turn(turn) => turn.settled.wait().await,
        }
    }
}

pub(crate) struct Live<'a> {
    state: &'a mut State,
    turn: Option<(&'a Turn, CutStep)>,
}

impl Turn {
    async fn stopped(&self) {
        nanocode_sync::select! {
            () = self.cancel.wait() => {}
            () = self.stop.wait() => {}
        }
    }

    fn running(&self) -> Result<()> {
        match self.cancel.is_fired() || self.stop.is_fired() {
            true => Err(NanocodeError::TurnCancelled),
            false => Ok(()),
        }
    }
}

impl Inner {
    fn account(&self) -> Option<String> {
        match &self.config.client.endpoint().auth {
            Auth::Subscription(auth) => Some(auth.project().to_owned()),
            _ => None,
        }
    }

    fn cut_at(&self, contents: &Arc<Vec<Content>>, items: usize) -> CompactionCut<Prefix> {
        CompactionCut {
            items,
            revision: Prefix {
                contents: Arc::clone(contents),
                items,
            },
            model: self.config.model.as_str().to_owned(),
            account: self.account(),
        }
    }

    fn captured(&self, state: &State) -> Option<Captured<Self>> {
        let items = items(&state.contents);
        (items > 0).then(|| Captured {
            cut: self.cut_at(&state.contents, items),
            snapshot: State {
                transcript: None,
                ..state.clone()
            },
            active_context_tokens: state.next_input(),
        })
    }

    pub(crate) async fn compact_at_boundary(
        self: &Arc<Self>,
        state: &mut State,
        turn: &Turn,
        step: CutStep,
        round: &mut Round,
    ) -> Result<()> {
        if crate::sim::mutated(crate::sim::Mutation::InstallOnlyWhenIdle)
            && self.compactor.is_ready()
        {
            return Ok(());
        }
        let load = ContextLoad {
            input: state.next_input(),
            window: self.profile.get().context_window,
            trigger: self.compaction_trigger(),
        };
        let mut live = Live {
            state,
            turn: Some((turn, step)),
        };
        turn.settling_compaction.store(true, Ordering::Release);
        let reached = round
            .at_boundary(self, &mut live, load, turn.stopped())
            .await;
        turn.settling_compaction.store(false, Ordering::Release);
        reached?;
        turn.running()
    }

    pub(crate) async fn compact_refused(
        self: &Arc<Self>,
        state: &mut State,
        turn: &Turn,
        round: &mut Round,
    ) -> Result<bool> {
        let mut live = Live {
            state,
            turn: Some((turn, CutStep::Overflow)),
        };
        turn.settling_compaction.store(true, Ordering::Release);
        let installed = round.overflow(self, &mut live, turn.stopped()).await;
        turn.settling_compaction.store(false, Ordering::Release);
        let installed = installed?;
        turn.running()?;
        Ok(installed)
    }

    pub(crate) async fn no_unfinished_turn(&self) -> Result<()> {
        let Some(session) = &self.config.keep else {
            return Ok(());
        };
        let journal = session.state().await.map_err(agent_error)?;
        if journal.pending_operations().is_empty()
            || crate::sim::mutated(crate::sim::Mutation::UnfinishedTurnIgnored)
        {
            return Ok(());
        }
        let refusal = CompactionRefusal::UnfinishedTurn;
        Err(
            match crate::sim::mutated(crate::sim::Mutation::UnfinishedTurnUntyped) {
                true => NanocodeError::InvalidRequest(refusal.to_string()),
                false => NanocodeError::CompactionRefused(refusal),
            },
        )
    }

    async fn compaction_content(&self, mut text: String) -> Content {
        if let Some(hook) = &self.config.compaction_hooks.after
            && let Some(context) = hook(self.config.session.clone()).await
            && !context.trim().is_empty()
            && !crate::sim::mutated(crate::sim::Mutation::CompactionContextDropped)
        {
            text.push_str("\n\n");
            text.push_str(&system_message(&context));
        }
        Content::user(vec![Part::text(text)])
    }

    async fn install_idle(&self) -> Result<Option<Busy>> {
        if !self.compactor.is_ready() {
            return Ok(None);
        }
        if self.life() != OPEN {
            return Err(NanocodeError::AgentStopped);
        }
        let _installing = match self.admissions.install() {
            Ok(installing) => installing,
            Err(ended) => return Ok(Some(Busy::Admitting(ended))),
        };
        if let Some(turn) = self.turns.get().values().next()
            && !crate::sim::mutated(crate::sim::Mutation::InstallBesideTurn)
        {
            return Ok(Some(Busy::Turn(Arc::clone(turn))));
        }
        let mut state = self.settled_state();
        let mut live = Live {
            state: &mut state,
            turn: None,
        };
        let installed = Compactor::install_ready(self, &mut live).await;
        if installed.is_err()
            && !crate::sim::mutated(crate::sim::Mutation::UnresolvedInstallKeepsDriver)
        {
            self.stop();
        }
        installed.map(|_| None)
    }
}

impl PreparedCompaction for Inner {
    type Revision = Prefix;
    type Snapshot = State;
    type Summary = Summarized;
    type Live<'a> = Live<'a>;

    fn compactor(&self) -> &Compactor<Self> {
        &self.compactor
    }

    fn cut(&self, live: &Live<'_>, at: usize) -> Option<CompactionCut<Prefix>> {
        let contents = &live.state.contents;
        (at <= items(contents)).then(|| self.cut_at(contents, at))
    }

    fn capture(&self, live: &Live<'_>) -> Option<Captured<Self>> {
        self.captured(live.state)
    }

    fn capture_last_boundary(self: Arc<Self>) -> BackendFuture<Result<Option<Captured<Self>>>> {
        Box::pin(async move {
            if self.life() != OPEN {
                return Err(NanocodeError::AgentStopped);
            }
            if self.turns.get().is_empty() {
                self.no_unfinished_turn().await?;
            }
            let mut state = self.load();
            if state.calling() {
                Arc::make_mut(&mut state.contents).pop();
            }
            Ok(self.captured(&state))
        })
    }

    fn prepare(
        self: Arc<Self>,
        ticket: Arc<Ticket<Self>>,
        run: CompactionRun,
    ) -> BackendFuture<Preparation<Summarized>> {
        Box::pin(async move {
            let spent = Spent::default();
            let origin = self
                .compaction_origin(Some(Arc::from(format!("antigravity-compact-{}", run.id()))));
            let summary = nanocode_sync::select! {
                summary = origin.scope(self.summarize(
                    ticket.snapshot(),
                    run.focus.as_deref(),
                    run.events(),
                    &spent,
                )) => summary,
                () = run.cancelled() => Err(NanocodeError::TurnCancelled),
            };
            if crate::sim::mutated(crate::sim::Mutation::PrepareWritesFact) {
                let _ = self.fact_requests(run.id().as_str(), &[]).await;
            }
            Preparation {
                usage: spent.total(&self.profile.get().model),
                summary,
            }
        })
    }

    fn install<'a>(
        &'a self,
        install: Install<'a, Self>,
        live: &'a mut Live<'_>,
    ) -> CompactionFuture<'a, Result<CompactionInstalled>> {
        Box::pin(async move {
            let Install {
                installed,
                cut,
                summary,
                turns,
                ..
            } = install;
            let turn = live.turn;
            let open = turn.map(|(turn, _)| turn.id.as_str());
            let turns = tail_turns(&live.state.contents, cut.items, turns, open)?;
            let tail = match crate::sim::mutated(crate::sim::Mutation::TailDropped) {
                true => Vec::new(),
                false => after(&live.state.contents, cut.items),
            };
            let size = CompactionTail {
                items: items(&tail) as u64,
                tokens: crate::clearing::estimate_tokens(&tail),
            };
            let mut next = live.state.clone();
            let head = self.compaction_content(summary.text).await;
            if let Some(transcript) = next.transcript.as_mut() {
                transcript.push(head.clone());
            }
            next.contents = Arc::new(std::iter::once(head).chain(tail).collect());
            next.step += 1;
            next.context_step = 0;
            if matches!(turn, Some((_, CutStep::Overflow))) {
                next.progress.calls += 1;
            }
            if crate::sim::mutated(crate::sim::Mutation::TicketUsageInTurn) {
                next.progress.usage.input += installed.usage.reported().input_tokens();
            }
            next.installed = Some(installed);
            self.write_transcript(live.state).await;
            let staged = self.repin(&mut next).await?;
            let input_tokens = self.estimated_input(&next);
            next.prompt_tokens =
                match crate::sim::mutated(crate::sim::Mutation::InstalledUnsentCountedTwice) {
                    true => input_tokens,
                    false => input_tokens - unsent(&next.contents),
                };
            if !crate::sim::mutated(crate::sim::Mutation::InstallUncommitted) {
                self.commit_compaction(&next, turn, turns).await?;
            }
            self.compacted(live.state, next, staged.as_ref());
            if turn.is_none() {
                self.settled.set(live.state.clone());
            }
            Ok(CompactionInstalled {
                tail: size,
                input_tokens,
                content: CompactionContent::Summary(Some(summary.summary)),
                host_binding: staged,
                refusal_fallback: None,
            })
        })
    }

    fn install_when_idle(self: Arc<Self>) -> BackendFuture<Result<()>> {
        Box::pin(async move {
            loop {
                self.compactor.rendered().await;
                let (settled, installed) = nanocode_sync::oneshot::channel();
                let inner = Arc::clone(&self);
                let job: Job = Box::new(move || {
                    Box::pin(async move {
                        let _ = settled.send(inner.install_idle().await);
                    })
                });
                self.jobs
                    .send(job)
                    .map_err(|_| NanocodeError::AgentStopped)?;
                match installed
                    .await
                    .unwrap_or(Err(NanocodeError::AgentStopped))?
                {
                    Some(busy) => busy.ended().await,
                    None => return Ok(()),
                }
            }
        })
    }
}

pub(crate) fn idle_id() -> String {
    candidate_id("compact")
}

pub(crate) fn tail_of(state: &State, turns: Vec<TailTurn>) -> Option<Tail> {
    let installed = state.installed.clone()?;
    let (_, tail) = state.contents.split_first()?;
    Some(Tail::new(installed, tail.to_vec(), turns))
}
