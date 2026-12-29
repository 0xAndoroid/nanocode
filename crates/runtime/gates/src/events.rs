use std::borrow::Cow;
use std::ops::ControlFlow;

use nanocode_durability_core::{Fact, Input, InputKind, StoredFact, Value, pending_after};
use nanocode_gatelog::{ClientId, Cursor, Entry, InputClass, Kind, LiveContext, Turn, ValueKind};
use nanocode_sync::AtomMap;
use serde_json::value::RawValue;

use crate::effects::Tools;
use crate::extract::Extract;
use crate::facts::inlined;
use crate::input::{pending_steer_id, prompt_id};
use crate::open::Walk;
use crate::writer::{GateSession, GatesError};
use nanocode_gatelog::Key;

pub const EVENT_SLOTS: u64 = 1 << 18;

const ANCHOR: &str = "events:";

pub(crate) type EventVisit<'a> = dyn FnMut(Option<u64>, &StoredFact) -> ControlFlow<()> + Send + 'a;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenCall {
    pub entry: u64,
    pub call_id: String,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Followed {
    pub next: u64,
    pub open: Vec<OpenCall>,
}

pub(crate) struct Follow {
    walk: Walk,
    next: u64,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Early {
    last: u64,
    own: usize,
    idle: bool,
    inputs: Vec<(InputKind, String)>,
}

impl Early {
    pub(crate) const fn unwritten(&self) -> bool {
        self.own == 0
    }

    pub(crate) const fn idle(&self) -> bool {
        self.idle
    }

    pub(crate) fn inputs(&self) -> impl Iterator<Item = (&InputKind, &str)> {
        self.inputs.iter().map(|(kind, turn)| (kind, turn.as_str()))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Origin {
    root: u64,
    base: u64,
    copied: usize,
}

impl Origin {
    pub(crate) fn of(live: &LiveContext) -> Self {
        let Some(root) = live.gates().get(0) else {
            return Self::default();
        };
        let mut origin = Self {
            root: root.seq,
            base: 0,
            copied: 0,
        };
        if root.kind != Kind::Compaction {
            return origin;
        }
        let mut cursor = Cursor::default();
        while let Some(held) = live
            .get(origin.copied, &mut cursor)
            .filter(|held| held.at.seq == root.seq)
        {
            origin.base = origin.base.max(anchored(&held.entry).unwrap_or(0));
            origin.copied += 1;
        }
        origin
    }

    pub(crate) const fn compacted(self) -> u64 {
        self.base
    }

    pub(crate) const fn entry(self, index: usize) -> u64 {
        self.base + index as u64 + 1
    }

    fn index(self, entry: u64) -> usize {
        usize::try_from(entry.saturating_sub(self.base + 1)).unwrap_or(usize::MAX)
    }

    pub(crate) fn first(self, index: usize, known: Option<u64>) -> u64 {
        known
            .filter(|first| {
                index < self.copied
                    && self.base > 0
                    && *first > 0
                    && first.is_multiple_of(EVENT_SLOTS)
            })
            .unwrap_or_else(|| self.entry(index) * EVENT_SLOTS)
    }
}

fn anchored(entry: &Entry) -> Option<u64> {
    let Entry::Value {
        what: ValueKind::Id,
        bytes,
    } = entry
    else {
        return None;
    };
    std::str::from_utf8(bytes)
        .ok()?
        .strip_prefix(ANCHOR)?
        .parse()
        .ok()
}

fn turn_start(live: &LiveContext, turn: u64) -> usize {
    let mut cursor = Cursor::default();
    let (mut low, mut high) = (0, live.len());
    while low < high {
        let middle = low + (high - low) / 2;
        if live
            .get(middle, &mut cursor)
            .is_some_and(|held| held.turn < turn)
        {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    low
}

fn opens(entry: &Entry, prompt: &ClientId) -> bool {
    matches!(
        entry,
        Entry::Input {
            class: InputClass::Prompt,
            id,
            ..
        } if id == prompt
    )
}

impl GateSession {
    pub(crate) fn origin(&mut self) -> Result<Origin, GatesError> {
        let root = self
            .writer()?
            .live()
            .gates()
            .get(0)
            .map_or(0, |gate| gate.seq);
        if self.origin.is_none_or(|origin| origin.root != root) {
            self.origin = Some(Origin::of(self.writer()?.live()));
        }
        Ok(self.origin.unwrap_or_default())
    }

    pub(crate) fn anchor(&mut self) -> Result<Entry, GatesError> {
        let base = self.origin()?.base;
        let writer = self.writer()?;
        let events = base + (writer.live().len() + writer.pending().len()) as u64;
        Ok(Entry::Value {
            what: ValueKind::Id,
            bytes: format!("{ANCHOR}{events}").into_bytes(),
        })
    }

    pub(crate) fn open_start(&self) -> Result<usize, GatesError> {
        let writer = self.writer()?;
        Ok(turn_start(writer.live(), writer.ordinal()))
    }

    fn entries(&self) -> Result<usize, GatesError> {
        let writer = self.writer()?;
        Ok(writer.live().len() + writer.pending().len())
    }

    fn prompted(&self, turn: &str) -> Result<usize, GatesError> {
        let writer = self.writer()?;
        let live = writer.live();
        let prompt = prompt_id(turn);
        if let Some(at) = writer
            .pending()
            .iter()
            .position(|entry| opens(entry, &prompt))
        {
            return Ok(live.len() + at);
        }
        if !live.seen(&prompt) {
            return Ok(0);
        }
        let recent = live.recent();
        Ok(recent
            .iter()
            .rposition(|held| opens(&held.entry, &prompt))
            .map(|at| live.len() - recent.len() + at)
            .or_else(|| live.iter().position(|held| opens(&held.entry, &prompt)))
            .unwrap_or(0))
    }

    fn start(&mut self, after: u64, turn: Option<&str>) -> Result<usize, GatesError> {
        let origin = self.origin()?;
        let index = origin.index(after);
        let writer = self.writer()?;
        let live = writer.live();
        let held = match live.get(index, &mut Cursor::default()) {
            Some(held) => turn_start(live, held.turn),
            None => self.open_start()?,
        };
        let start = match turn {
            Some(turn) => held.max(self.prompted(turn)?),
            None => held,
        };
        Ok(if index < origin.copied || start < origin.copied {
            0
        } else {
            start
        })
    }

    fn logged(
        &self,
        origin: Origin,
        index: usize,
        fact: &StoredFact,
    ) -> Result<Option<u64>, GatesError> {
        if let Fact::Input(Input {
            kind: InputKind::Steer {
                message_id: Some(message),
            },
            metadata: Value::Inline(metadata),
            ..
        }) = fact
            && pending_after(metadata).is_none()
            && self.known(&pending_steer_id(message))?
        {
            return Ok(None);
        }
        if crate::sim::mutated(crate::sim::Mutation::EventsRenumbered) {
            return Ok(Some(self.log.last + origin.entry(index)));
        }
        if index >= origin.copied {
            return Ok(Some(origin.entry(index)));
        }
        Ok(match fact {
            Fact::Input(input) => Some(origin.first(index, input.first) / EVENT_SLOTS),
            Fact::ModelOut(_) => Some(origin.entry(index)),
            _ => None,
        })
    }

    pub(crate) fn known(&self, id: &ClientId) -> Result<bool, GatesError> {
        let writer = self.writer()?;
        Ok(writer.live().seen(id)
            || writer
                .pending()
                .iter()
                .any(|entry| matches!(entry, Entry::Input { id: known, .. } if known == id)))
    }

    pub(crate) fn early(&self) -> Option<&Early> {
        let writer = self.writer().ok()?;
        self.early
            .as_ref()
            .filter(|early| early.last == writer.live().head().last)
            .filter(|_| !crate::sim::mutated(crate::sim::Mutation::EventsPlacedWritten))
    }

    async fn place_buffered(
        &mut self,
        extract: &dyn Extract,
        tools: &dyn Tools,
        keys: &AtomMap<String, Key>,
    ) -> Result<(), GatesError> {
        if self.log.buffered.is_empty() {
            return Ok(());
        }
        let writer = self.writer()?;
        let mut early = self.early().cloned().unwrap_or_else(|| Early {
            last: writer.live().head().last,
            own: writer.pending().len(),
            idle: self.facts.turn.is_empty(),
            inputs: Vec::new(),
        });
        early
            .inputs
            .extend(self.log.buffered_facts().filter_map(|fact| match fact {
                Fact::Input(input) => Some((input.kind.clone(), input.turn.clone())),
                _ => None,
            }));
        self.drain(extract, tools, keys).await?;
        self.early = Some(early);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn visited_events(
        &mut self,
        after: u64,
        turn: Option<&str>,
        extract: &dyn Extract,
        tools: &dyn Tools,
        keys: &AtomMap<String, Key>,
        visit: &mut EventVisit<'_>,
    ) -> Result<(), GatesError> {
        self.place_buffered(extract, tools, keys).await?;
        let origin = self.origin()?;
        let count = self.entries()?;
        let start = self.start(after, turn)?.min(count);
        let decoded = self.decoded(start, count).await?;
        let mut walk = Walk::new(0);
        let mut made = Vec::new();
        'walk: for index in start..count {
            self.walked(&mut walk, index, false, extract, tools, None, &mut made)
                .await?;
            for fact in made.drain(..) {
                let fact = inlined(fact);
                if visit(self.logged(origin, index, &fact)?, &fact).is_break() {
                    break 'walk;
                }
            }
        }
        for hash in decoded {
            self.decoded_chunks.remove(&hash);
        }
        Ok(())
    }

    pub(crate) async fn followed_events(
        &mut self,
        extract: &dyn Extract,
        tools: &dyn Tools,
        keys: &AtomMap<String, Key>,
        visit: &mut EventVisit<'_>,
    ) -> Result<Followed, GatesError> {
        self.place_buffered(extract, tools, keys).await?;
        let origin = self.origin()?;
        let count = self.entries()?;
        let (mut walk, start, seen) = match self.follow.take() {
            Some(Follow { walk, next }) if origin.index(next) >= origin.copied => {
                (walk, origin.index(next), 0)
            }
            Some(Follow { next, .. }) => (Walk::new(0), 0, next),
            None => (Walk::new(0), self.open_start()?, 0),
        };
        let mut made = Vec::new();
        for index in start..count {
            let result = self.result_at(index, &mut walk)?;
            let unread = result.then(|| Ok::<Box<RawValue>, String>(RawValue::NULL.to_owned()));
            self.walked(&mut walk, index, false, extract, tools, unread, &mut made)
                .await?;
            for fact in made.drain(..) {
                let fact = inlined(fact);
                let entry = self
                    .logged(origin, index, &fact)?
                    .filter(|entry| *entry >= seen);
                let _ = visit(entry, &fact);
            }
        }
        let next = origin.entry(count);
        self.follow = Some(Follow { walk, next });
        Ok(Followed {
            next,
            open: self.open_calls(next)?,
        })
    }

    fn result_at(&self, index: usize, walk: &mut Walk) -> Result<bool, GatesError> {
        let writer = self.writer()?;
        Ok(match writer.live().get(index, walk.cursor()) {
            Some(Cow::Borrowed(held)) => matches!(held.entry, Entry::Result { .. }),
            Some(Cow::Owned(held)) => matches!(held.entry, Entry::Result { .. }),
            None => writer
                .pending()
                .get(index - writer.live().len())
                .is_some_and(|entry| matches!(entry, Entry::Result { .. })),
        })
    }

    fn open_calls(&self, next: u64) -> Result<Vec<OpenCall>, GatesError> {
        let Turn::Executing { waiting, .. } = self.writer()?.turn() else {
            return Ok(Vec::new());
        };
        Ok((next..)
            .zip(waiting)
            .filter(|(_, call)| !self.facts.resulted.contains(&(call.call, call.block)))
            .filter_map(|(entry, call)| {
                self.facts.id_of(call.call, call.block).map(|id| OpenCall {
                    entry,
                    call_id: id.to_owned(),
                })
            })
            .collect())
    }
}
