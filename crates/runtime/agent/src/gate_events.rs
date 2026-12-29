use std::collections::VecDeque;
use std::sync::Arc;

use nanocode_gates::{EVENT_SLOTS, Followed, GateFactLog, OpenCall};
use nanocode_sync::Atom;
use serde::Deserialize;
use serde_json::value::RawValue;

use crate::{
    SessionEvent,
    durability::StoreError,
    events::AgentEventKind,
    gate_log::{Paging, paged, sim},
    session_log::{LoggedEvent, now},
};

pub(crate) const RESULT_SLOT: u64 = EVENT_SLOTS / 2;
pub(crate) const RUN_END_SLOT: u64 = RESULT_SLOT + RESULT_SLOT / 2;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum Key {
    Accepted(String),
    Started(String),
    ModelCall(Option<String>),
    Message(String),
    Call(String),
    Result(String),
    Nested,
    Notice,
    Compacted,
    Ended { turn: String, failed: bool },
}

impl Key {
    pub(crate) fn message(text: &str) -> Self {
        Self::Message(text.split_whitespace().collect())
    }

    fn names(&self, logged: &Self) -> bool {
        match (self, logged) {
            (Self::ModelCall(live), Self::ModelCall(logged)) => {
                live.is_none() || logged.is_none() || live == logged
            }
            (Self::Message(live), Self::Message(logged)) => logged.contains(live.as_str()),
            (live, logged) => live == logged,
        }
    }

    fn repeats(&self, filled: &Self) -> bool {
        match (self, filled) {
            (Self::ModelCall(live), Self::ModelCall(filled)) => live.is_some() && live == filled,
            (live, filled) => live.names(filled),
        }
    }

    const fn announced(&self) -> bool {
        matches!(
            self,
            Self::ModelCall(_) | Self::Message(_) | Self::Result(_)
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Cursor {
    last: u64,
    limit: u64,
}

impl Default for Cursor {
    fn default() -> Self {
        Self {
            last: 0,
            limit: EVENT_SLOTS,
        }
    }
}

impl Cursor {
    pub(crate) const fn later(self, other: Self) -> Self {
        if other.last > self.last { other } else { self }
    }

    fn reach(&mut self, seq: u64, limit: u64) {
        self.last = self.last.max(seq);
        self.limit = limit;
    }

    pub(crate) const fn unlogged(&mut self) -> u64 {
        let next = self.last + 1;
        if next >= self.limit {
            return 0;
        }
        self.last = next;
        next
    }
}

#[derive(Default, Deserialize)]
struct Payload {
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    request_id: Option<String>,
    #[serde(default)]
    response_id: Option<String>,
    #[serde(default)]
    call_id: Option<String>,
    #[serde(default)]
    parent_call_id: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    timing: Option<Timing>,
}

#[derive(Deserialize)]
struct Timing {
    #[serde(default)]
    replayed: bool,
}

pub(crate) struct Arrival {
    pub(crate) key: Option<Key>,
    pub(crate) request_id: Option<String>,
    pub(crate) event: Box<RawValue>,
    waited: bool,
    early: bool,
}

impl Arrival {
    pub(crate) const fn new(
        key: Option<Key>,
        request_id: Option<String>,
        event: Box<RawValue>,
    ) -> Self {
        Self {
            early: matches!(key, Some(Key::Message(_))),
            key,
            request_id,
            event,
            waited: false,
        }
    }

    fn at(self, seq: u64) -> LoggedEvent {
        LoggedEvent {
            seq,
            request_id: self.request_id,
            created_at: now(),
            event: self.event,
        }
    }
}

pub(crate) fn key(event: &SessionEvent, turn: Option<&str>) -> Option<Key> {
    #[cfg(feature = "full")]
    let SessionEvent::Agent { event, .. } = event else {
        return None;
    };
    #[cfg(not(feature = "full"))]
    let SessionEvent::Agent { event, .. } = event;
    let payload = || serde_json::from_str::<Payload>(event.payload.get()).unwrap_or_default();
    let turn = || turn.map(str::to_owned);
    match event.kind {
        AgentEventKind::InputAccepted => {
            let Payload {
                kind, request_id, ..
            } = payload();
            match kind.as_deref() {
                Some("steer") => request_id.or_else(turn),
                _ => turn().or(request_id),
            }
            .map(Key::Accepted)
        }
        AgentEventKind::RunStarted => turn().map(Key::Started),
        AgentEventKind::ModelCallCompleted => {
            let Payload {
                response_id,
                timing,
                ..
            } = payload();
            (!timing.is_some_and(|timing| timing.replayed)).then_some(Key::ModelCall(response_id))
        }
        AgentEventKind::AssistantMessage => payload().text.as_deref().map(Key::message),
        AgentEventKind::ToolCall => {
            let Payload {
                call_id,
                parent_call_id,
                ..
            } = payload();
            call_id.filter(|_| parent_call_id.is_none()).map(Key::Call)
        }
        AgentEventKind::ToolResult => payload().call_id.map(Key::Result),
        AgentEventKind::CompactionSettled if payload().status.as_deref() == Some("installed") => {
            Some(Key::Compacted)
        }
        AgentEventKind::RunCompleted => turn().map(|turn| Key::Ended {
            turn,
            failed: false,
        }),
        AgentEventKind::RunFailed => turn().map(|turn| Key::Ended { turn, failed: true }),
        _ => None,
    }
}

enum Place {
    Logged(usize),
    Published(usize),
    Waits,
    Unlogged,
}

#[derive(Default)]
pub(crate) struct Publishing {
    paging: Paging,
    logged: VecDeque<(Key, LoggedEvent)>,
    filled: Vec<Key>,
    held: Vec<Arrival>,
    open: Vec<OpenCall>,
}

impl Publishing {
    pub(crate) async fn open(facts: &Arc<GateFactLog>) -> Result<(Self, Cursor), StoreError> {
        let mut publishing = Self::default();
        let next = publishing.follow(facts).await?;
        let reached = publishing.logged.drain(..).next_back();
        let cursor = match (publishing.paging.open(), reached) {
            (Some(_), Some((_, event))) => Cursor {
                last: event.seq,
                limit: run_end(event.seq / EVENT_SLOTS),
            },
            _ => Cursor {
                last: next.saturating_sub(1) * EVENT_SLOTS,
                limit: next.max(1) * EVENT_SLOTS,
            },
        };
        Ok((publishing, cursor))
    }

    async fn follow(&mut self, facts: &Arc<GateFactLog>) -> Result<u64, StoreError> {
        let extract = facts.extract();
        let state = (std::mem::take(&mut self.paging), Vec::new());
        let ((paging, logged), Followed { next, open }) = facts
            .follow_events(state, move |(paging, logged), entry, fact| {
                logged.extend(paging.derived(None, 0, &*extract, entry, fact));
            })
            .await?;
        self.paging = paging;
        self.logged.extend(logged);
        self.open = open;
        Ok(next)
    }

    pub(crate) async fn publish(
        &mut self,
        facts: &Arc<GateFactLog>,
        cursor: &Atom<Cursor>,
        arrivals: Vec<Arrival>,
    ) -> Result<Vec<LoggedEvent>, StoreError> {
        let mut out = Vec::with_capacity(arrivals.len());
        if sim::mutated(sim::Mutation::PublishedUnplaced)
            || (self.held.is_empty() && arrivals.iter().all(|arrival| arrival.key.is_none()))
        {
            out.extend(
                arrivals
                    .into_iter()
                    .map(|arrival| arrival.at(cursor.update(Cursor::unlogged))),
            );
            return Ok(out);
        }
        self.follow(facts).await?;
        let last = cursor.read(|cursor| cursor.last);
        self.logged.retain(|(_, event)| event.seq > last);
        let mut waiting = std::mem::take(&mut self.held);
        for arrival in arrivals {
            match arrival.key.clone() {
                None => {
                    self.settle(facts, cursor, &mut waiting, false, &mut out)
                        .await?;
                    out.push(arrival.at(cursor.update(Cursor::unlogged)));
                }
                Some(Key::Compacted) => {
                    self.settle(facts, cursor, &mut waiting, true, &mut out)
                        .await?;
                    self.fill_through(facts, cursor, self.logged.len(), &mut out)
                        .await?;
                    out.push(arrival.at(cursor.update(Cursor::unlogged)));
                }
                Some(Key::Ended { turn, failed }) => {
                    self.settle(facts, cursor, &mut waiting, true, &mut out)
                        .await?;
                    self.ended(facts, cursor, (&turn, failed), waiting, arrival, &mut out)
                        .await?;
                    waiting = Vec::new();
                }
                Some(key) => {
                    if matches!(key, Key::ModelCall(_)) {
                        for held in &mut waiting {
                            held.early = false;
                        }
                    }
                    waiting.push(arrival);
                    self.settle(facts, cursor, &mut waiting, false, &mut out)
                        .await?;
                }
            }
        }
        let (late, fresh): (Vec<_>, Vec<_>) = waiting
            .into_iter()
            .partition(|arrival| arrival.waited && !arrival.early);
        waiting = late;
        self.settle(facts, cursor, &mut waiting, true, &mut out)
            .await?;
        out.extend(
            waiting
                .into_iter()
                .map(|arrival| arrival.at(cursor.update(Cursor::unlogged))),
        );
        self.held = fresh;
        for held in &mut self.held {
            held.waited = true;
        }
        Ok(out)
    }

    fn place(&self, key: &Key, late: bool) -> Place {
        if let Some(at) = self.logged.iter().position(|(logged, _)| key.names(logged)) {
            let due = self
                .logged
                .range(..at)
                .any(|(logged, _)| logged.announced());
            return if due && !late {
                Place::Waits
            } else {
                Place::Logged(at)
            };
        }
        if let Some(at) = self.filled.iter().position(|logged| key.repeats(logged)) {
            return Place::Published(at);
        }
        match key {
            Key::ModelCall(_) | Key::Message(_) => Place::Waits,
            Key::Call(id) if !self.paging.called(id) => Place::Waits,
            Key::Result(id) if self.paging.called(id) => Place::Waits,
            _ => Place::Unlogged,
        }
    }

    async fn settle(
        &mut self,
        facts: &Arc<GateFactLog>,
        cursor: &Atom<Cursor>,
        waiting: &mut Vec<Arrival>,
        late: bool,
        out: &mut Vec<LoggedEvent>,
    ) -> Result<(), StoreError> {
        let mut at = 0;
        while let Some(arrival) = waiting.get(at) {
            let Some(key) = &arrival.key else {
                at += 1;
                continue;
            };
            match self.place(key, late) {
                Place::Waits => {
                    at += 1;
                    continue;
                }
                Place::Logged(place) => {
                    self.fill(facts, place, out).await?;
                    let arrival = waiting.remove(at);
                    if let Some((_, logged)) = self.logged.pop_front() {
                        self.reached(cursor, logged.seq);
                        out.push(arrival.at(logged.seq));
                    }
                }
                Place::Published(filled) => {
                    waiting.remove(at);
                    self.filled.remove(filled);
                }
                Place::Unlogged => {
                    let arrival = waiting.remove(at);
                    out.push(arrival.at(cursor.update(Cursor::unlogged)));
                }
            }
            at = 0;
        }
        Ok(())
    }

    async fn fill(
        &mut self,
        facts: &Arc<GateFactLog>,
        through: usize,
        out: &mut Vec<LoggedEvent>,
    ) -> Result<(), StoreError> {
        for (key, event) in self.logged.drain(..through) {
            let event = match &key {
                Key::Result(_) => paged(facts, None, event.seq - 1, 1, None)
                    .await?
                    .events
                    .pop()
                    .unwrap_or(event),
                _ => event,
            };
            out.push(event);
            self.filled.push(key);
        }
        Ok(())
    }

    async fn fill_through(
        &mut self,
        facts: &Arc<GateFactLog>,
        cursor: &Atom<Cursor>,
        through: usize,
        out: &mut Vec<LoggedEvent>,
    ) -> Result<(), StoreError> {
        self.fill(facts, through, out).await?;
        if let Some(event) = out.last().filter(|_| through > 0) {
            self.reached(cursor, event.seq);
        }
        Ok(())
    }

    fn reached(&self, cursor: &Atom<Cursor>, seq: u64) {
        let entry = seq / EVENT_SLOTS;
        let end = run_end(entry);
        let limit = match self.logged.front() {
            Some((_, event)) => event.seq,
            None if seq < end => end,
            None => (entry + 1) * EVENT_SLOTS,
        };
        cursor.update(|cursor| cursor.reach(seq, limit));
    }

    async fn ended(
        &mut self,
        facts: &Arc<GateFactLog>,
        cursor: &Atom<Cursor>,
        (turn, failed): (&str, bool),
        mut waiting: Vec<Arrival>,
        arrival: Arrival,
        out: &mut Vec<LoggedEvent>,
    ) -> Result<(), StoreError> {
        let closed = self
            .logged
            .iter()
            .position(|(key, _)| matches!(key, Key::Ended { turn: logged, .. } if logged == turn));
        let through = closed.unwrap_or(self.logged.len());
        self.fill_through(facts, cursor, through, out).await?;
        self.filled.clear();
        let end = match closed {
            Some(_) => self.logged.front().map(|(_, event)| event.seq),
            None => (self.paging.open() == Some(turn))
                .then(|| run_end(self.settle_open(cursor, failed, &mut waiting, out))),
        };
        out.extend(
            waiting
                .into_iter()
                .map(|held| held.at(cursor.update(Cursor::unlogged))),
        );
        if closed.is_some() {
            self.logged.pop_front();
        }
        let end = end.filter(|end| cursor.read(|cursor| cursor.last < *end));
        out.push(arrival.at(match end {
            Some(end) => {
                self.reached(cursor, end);
                end
            }
            None => cursor.update(Cursor::unlogged),
        }));
        Ok(())
    }

    fn settle_open(
        &mut self,
        cursor: &Atom<Cursor>,
        failed: bool,
        waiting: &mut Vec<Arrival>,
        out: &mut Vec<LoggedEvent>,
    ) -> u64 {
        let mut last = self.paging.last();
        for OpenCall { entry, call_id } in self.open.drain(..).filter(|_| failed) {
            last = entry;
            let result = Key::Result(call_id);
            let Some(at) = waiting
                .iter()
                .position(|held| held.key.as_ref() == Some(&result))
            else {
                continue;
            };
            let seq = entry * EVENT_SLOTS + RESULT_SLOT;
            cursor.update(|cursor| cursor.reach(seq, run_end(entry)));
            out.push(waiting.remove(at).at(seq));
        }
        last
    }
}

pub(crate) const fn run_end(entry: u64) -> u64 {
    entry * EVENT_SLOTS + RUN_END_SLOT
}
