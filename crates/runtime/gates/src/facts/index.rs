use std::sync::Arc;

use nanocode_durability_core::{StateSummary, StoreError};
use nanocode_gatelog::{Hash, Session, hash};
#[cfg(not(target_family = "wasm"))]
use nanocode_sync::FutureExt;
use nanocode_sync::{Atom, OrdMap, Signal, future, oneshot};

use super::SharedGates;

struct Replacement {
    expected: Option<Vec<u8>>,
    summary: Option<StateSummary>,
}

#[cfg(not(target_family = "wasm"))]
type Flight = future::Shared<future::BoxFuture<'static, Result<bool, StoreError>>>;

#[derive(Clone)]
enum LocalSummary {
    Described(Arc<StateSummary>),
    Pending {
        edit: Arc<Replacement>,
        #[cfg(not(target_family = "wasm"))]
        flight: Option<Arc<Flight>>,
    },
    Elided {
        base: Hash,
        summary: Arc<StateSummary>,
    },
}

impl LocalSummary {
    fn dirty(edit: &Arc<Replacement>) -> Self {
        Self::Pending {
            edit: Arc::clone(edit),
            #[cfg(not(target_family = "wasm"))]
            flight: None,
        }
    }

    fn overlay(&self, body: Option<&[u8]>) -> Option<Option<StateSummary>> {
        match self {
            Self::Described(summary) if body.is_none() => Some(Some((**summary).clone())),
            Self::Pending { edit, .. } if edit.expected.as_deref() == body => {
                Some(edit.summary.clone())
            }
            Self::Elided { base, summary } if body.map(hash) == Some(*base) => {
                Some(Some((**summary).clone()))
            }
            _ => None,
        }
    }
}

#[derive(Clone, Default)]
struct Sessions {
    local: OrdMap<String, LocalSummary>,
    first: OrdMap<String, Arc<str>>,
    successor: OrdMap<String, Option<Arc<Signal>>>,
    last_write: Option<(u64, String)>,
}

pub(super) struct SessionIndex {
    gates: SharedGates,
    sessions: Atom<Sessions>,
}

pub(super) struct Turn {
    index: Arc<SessionIndex>,
    id: String,
    wait: Option<Arc<Signal>>,
}

impl Drop for Turn {
    fn drop(&mut self) {
        let wake = self.index.sessions.update(|sessions| {
            let slot = sessions
                .successor
                .get_mut(&self.id)
                .expect("a reserved session has an owner");
            let Some(next) = slot.take() else {
                sessions.successor.remove(&self.id);
                return None;
            };
            if self.wait.as_ref().is_some_and(|me| Arc::ptr_eq(me, &next)) {
                return None;
            }
            Some(next)
        });
        if let Some(ready) = wake {
            ready.fire();
        }
    }
}

pub(super) enum Delivery {
    Deferred,
    Durable,
}

enum Driver {
    Host,
    #[cfg(not(target_family = "wasm"))]
    Caller,
}

enum Change {
    Remember(Option<StateSummary>),
    Touch,
}

pub(super) type Settlement = oneshot::Receiver<Result<(), StoreError>>;

pub(super) async fn completed(receipt: Settlement) -> Result<(), StoreError> {
    receipt.await.map_err(|error| {
        StoreError::Backend(format!("session summary write outcome unknown: {error}"))
    })?
}

impl Turn {
    async fn enter(&mut self) -> Result<(), StoreError> {
        if let Some(ready) = &self.wait {
            ready.wait().await;
            self.wait = None;
        }
        #[cfg(not(target_family = "wasm"))]
        if let Some(LocalSummary::Pending {
            edit,
            flight: Some(flight),
        }) = self.index.local(&self.id)
        {
            let result = (*flight).clone().await;
            self.finish(&edit, result)?;
        }
        Ok(())
    }

    async fn accept_prompt(&mut self, prompt: Option<String>) -> Result<(), StoreError> {
        let previous = self.enter().await;
        if let Some(prompt) = prompt {
            let first: Arc<str> = prompt.into();
            self.index.sessions.update(|sessions| {
                sessions
                    .first
                    .entry(self.id.clone())
                    .or_insert_with(|| Arc::clone(&first));
            });
        }
        previous
    }

    pub(super) fn committed(mut self, prompt: Option<String>, delivery: Delivery) -> Settlement {
        let (mut reply, receipt) = oneshot::channel();
        nanocode_platform::spawn(async move {
            let result = async {
                self.accept_prompt(prompt).await?;
                let prepare = self.index.prepare(&self.id, Change::Touch);
                let edit = match delivery {
                    Delivery::Durable => prepare.await?,
                    Delivery::Deferred => {
                        let prepare = std::pin::pin!(prepare);
                        let abandoned = std::pin::pin!(reply.closed());
                        match future::select(prepare, abandoned).await {
                            future::Either::Left((edit, _)) => edit?,
                            future::Either::Right(_) => return Ok(()),
                        }
                    }
                };
                if let Some(edit) = edit {
                    self.write(edit, Driver::Host).await?;
                }
                Ok(())
            }
            .await;
            drop(self);
            drop(reply.send(result));
        });
        receipt
    }

    fn stage(&self, pending: LocalSummary, retired: bool) {
        self.index.sessions.update(|sessions| {
            if sessions
                .last_write
                .as_ref()
                .is_some_and(|(_, last)| last == &self.id)
            {
                sessions.last_write = None;
            }
            if retired {
                sessions.first.remove(&self.id);
            }
            sessions.local.insert(self.id.clone(), pending.clone());
        });
    }

    async fn write(&self, edit: Replacement, driver: Driver) -> Result<(), StoreError> {
        let body = serde_json::to_vec(&edit.summary).map_err(invalid)?;
        let edit = Arc::new(edit);
        let retired = edit.summary.is_none();
        let gates = Arc::clone(&self.index.gates);
        if !gates.keeps_records() || crate::sim::mutated(crate::sim::Mutation::SessionUnindexed) {
            self.stage(LocalSummary::dirty(&edit), retired);
            return Ok(());
        }
        let session = Session::new(&self.id);
        let base = Arc::clone(&edit);
        let write = async move {
            gates
                .compare_record(&session, base.expected.as_deref(), &body)
                .await
        };
        let result = match driver {
            Driver::Host => {
                self.stage(LocalSummary::dirty(&edit), retired);
                write.await
            }
            #[cfg(not(target_family = "wasm"))]
            Driver::Caller => {
                let flight = write.boxed().shared();
                self.stage(
                    LocalSummary::Pending {
                        edit: Arc::clone(&edit),
                        flight: Some(Arc::new(flight.clone())),
                    },
                    retired,
                );
                flight.await
            }
        };
        self.finish(&edit, result)
    }

    fn finish(
        &self,
        edit: &Arc<Replacement>,
        result: Result<bool, StoreError>,
    ) -> Result<(), StoreError> {
        self.index.sessions.update(|sessions| {
            if result.is_err() {
                sessions
                    .local
                    .insert(self.id.clone(), LocalSummary::dirty(edit));
                return;
            }
            sessions.local.remove(&self.id);
            if result == Ok(true) {
                sessions.first.remove(&self.id);
                if let Some(summary) = edit.summary.as_ref().filter(|s| s.facing()) {
                    sessions.last_write = Some((summary.updated_at_ms, self.id.clone()));
                }
            }
        });
        if result? { Ok(()) } else { Err(conflict()) }
    }
}

fn conflict() -> StoreError {
    StoreError::NotCommitted("session summary conflict: the record changed".to_owned())
}

fn invalid(error: serde_json::Error) -> StoreError {
    StoreError::Backend(format!("a session record is invalid: {error}"))
}

fn decoded(body: &[u8]) -> Result<Option<StateSummary>, StoreError> {
    let summary = StateSummary::from_record(body)?;
    if let Some(summary) = &summary {
        serde_json::from_str::<serde_json::Value>(&summary.value).map_err(invalid)?;
    }
    Ok(summary)
}

fn stable(summary: Option<&StateSummary>) -> Result<String, StoreError> {
    let Some(summary) = summary else {
        return Ok(String::new());
    };
    let mut value: serde_json::Value = serde_json::from_str(&summary.value).map_err(invalid)?;
    if let Some(record) = value.as_object_mut() {
        record.remove("updated_at_ms");
    }
    let mut stable = summary.clone();
    stable.updated_at_ms = 0;
    stable.value = serde_json::to_string(&value).map_err(invalid)?;
    serde_json::to_string(&stable).map_err(invalid)
}

fn touched(
    summary: &StateSummary,
    at: u64,
    prompt: Option<String>,
) -> Result<StateSummary, StoreError> {
    let mut next = summary.clone();
    next.updated_at_ms = summary.updated_at_ms.max(at);
    let mut value: serde_json::Value = serde_json::from_str(&summary.value).map_err(invalid)?;
    if let Some(record) = value.as_object_mut() {
        record.insert("updated_at_ms".to_owned(), next.updated_at_ms.into());
    }
    next.value = serde_json::to_string(&value).map_err(invalid)?;
    next.preview = if crate::sim::mutated(crate::sim::Mutation::PreviewForgotten) {
        prompt.or(next.preview)
    } else {
        next.preview.or(prompt)
    };
    Ok(next)
}

impl SessionIndex {
    pub(super) fn new(gates: SharedGates) -> Self {
        Self {
            gates,
            sessions: Atom::default(),
        }
    }

    pub(super) fn reserve(self: &Arc<Self>, state_id: &str) -> Result<Turn, StoreError> {
        let wait = self
            .sessions
            .modify(|sessions| match sessions.successor.get_mut(state_id) {
                None => {
                    sessions.successor.insert(state_id.to_owned(), None);
                    Ok(None)
                }
                Some(slot @ None) => {
                    let ready = Arc::new(Signal::new());
                    *slot = Some(Arc::clone(&ready));
                    Ok(Some(ready))
                }
                Some(Some(_)) => Err(StoreError::Busy),
            })?;
        Ok(Turn {
            index: Arc::clone(self),
            id: state_id.to_owned(),
            wait,
        })
    }

    async fn record(&self, state_id: &str) -> Result<Option<Vec<u8>>, StoreError> {
        if !self.gates.keeps_records() {
            return Ok(None);
        }
        self.gates.record(&Session::new(state_id)).await
    }

    fn local(&self, state_id: &str) -> Option<LocalSummary> {
        self.sessions
            .read(|sessions| sessions.local.get(state_id).cloned())
    }

    pub(super) async fn forget(self: &Arc<Self>, state_id: &str) -> Result<bool, StoreError> {
        let mut turn = self.reserve(state_id)?;
        turn.enter().await?;
        let deleted = self.gates.forget(&Session::new(state_id)).await?;
        self.sessions.update(|sessions| {
            sessions.local.remove(state_id);
            sessions.first.remove(state_id);
            if sessions
                .last_write
                .as_ref()
                .is_some_and(|(_, id)| id == state_id)
            {
                sessions.last_write = None;
            }
        });
        Ok(deleted)
    }

    pub(super) async fn family(&self, state_id: &str) -> Result<Option<String>, StoreError> {
        Ok(self
            .summary(state_id)
            .await?
            .and_then(|mut summary| summary.attributes.remove("family")))
    }

    pub(super) fn family_cached(&self, state_id: &str) -> Option<String> {
        self.local(state_id)?
            .overlay(None)??
            .attributes
            .remove("family")
    }

    pub(super) async fn same_family(
        &self,
        parent: &str,
        child: &StateSummary,
    ) -> Result<bool, StoreError> {
        let Some(family) = child.attributes.get("family") else {
            return Ok(false);
        };
        Ok(self.family(parent).await?.as_ref() == Some(family))
    }

    pub(super) async fn summary(&self, state_id: &str) -> Result<Option<StateSummary>, StoreError> {
        let body = self.record(state_id).await?;
        if let Some(summary) = self
            .local(state_id)
            .and_then(|entry| entry.overlay(body.as_deref()))
        {
            return Ok(summary);
        }
        body.as_deref()
            .map(decoded)
            .transpose()
            .map(Option::flatten)
    }

    pub(super) async fn describe(
        self: &Arc<Self>,
        state_id: &str,
        summary: StateSummary,
    ) -> Result<(), StoreError> {
        let mut turn = self.reserve(state_id)?;
        turn.enter().await?;
        if let Some(body) = self.record(state_id).await? {
            decoded(&body)?;
            return Ok(());
        }
        self.sessions.update(|sessions| {
            sessions
                .local
                .entry(state_id.to_owned())
                .or_insert_with(|| LocalSummary::Described(Arc::new(summary.clone())));
        });
        Ok(())
    }

    async fn newest(&self) -> Result<Option<(u64, String)>, StoreError> {
        if !self.gates.keeps_records() {
            return Ok(None);
        }
        let Some((id, body)) = self.gates.newest_facing().await? else {
            return Ok(None);
        };
        let Some(summary) = decoded(&body)?.filter(StateSummary::facing) else {
            return Err(StoreError::Backend(
                "the newest session is not facing".to_owned(),
            ));
        };
        let at = summary.updated_at_ms;
        if let Some((written, last)) = self.sessions.read(|sessions| sessions.last_write.clone())
            && written == at
            && last != id
            && let Some(body) = self.record(&last).await?
            && let Some(summary) = decoded(&body)?
            && summary.facing()
            && summary.updated_at_ms == at
        {
            return Ok(Some((at, last)));
        }
        Ok(Some((at, id)))
    }

    pub(super) async fn remember(
        self: &Arc<Self>,
        state_id: &str,
        summary: Option<StateSummary>,
    ) -> Result<(), StoreError> {
        let mut turn = self.reserve(state_id)?;
        turn.enter().await?;
        let Some(edit) = self.prepare(state_id, Change::Remember(summary)).await? else {
            return Ok(());
        };
        #[cfg(not(target_family = "wasm"))]
        if nanocode_platform::Handle::try_current().is_err() {
            return turn.write(edit, Driver::Caller).await;
        }
        let (reply, receipt) = oneshot::channel();
        nanocode_platform::spawn(async move {
            let result = turn.write(edit, Driver::Host).await;
            drop(turn);
            drop(reply.send(result));
        });
        completed(receipt).await
    }

    fn current(
        &self,
        id: &str,
        body: Option<&[u8]>,
    ) -> Result<(Option<StateSummary>, bool), StoreError> {
        let local = self.local(id);
        let dirty = matches!(&local, Some(LocalSummary::Pending { .. }));
        let known = match local.and_then(|entry| entry.overlay(body)) {
            Some(summary) => summary,
            None if dirty => {
                self.sessions.update(|sessions| {
                    sessions.local.remove(id);
                    if body.is_none_or(|bytes| bytes.trim_ascii() == b"null") {
                        sessions.first.remove(id);
                    }
                });
                return Err(conflict());
            }
            None => body.map(decoded).transpose()?.flatten(),
        };
        if known.is_none() && (body.is_some() || dirty) {
            self.sessions.update(|sessions| sessions.first.remove(id));
        }
        Ok((known, dirty))
    }

    async fn prepare(&self, id: &str, change: Change) -> Result<Option<Replacement>, StoreError> {
        let body = self.record(id).await?;
        let (known, dirty) = self.current(id, body.as_deref())?;
        let first = self
            .sessions
            .read(|sessions| sessions.first.get(id).map(ToString::to_string));
        let must_write = dirty || body.is_none();
        let (summary, write) = match change {
            Change::Remember(mut summary) => {
                if let Some(next) = &mut summary {
                    next.preview = known
                        .as_ref()
                        .and_then(|s| s.preview.clone())
                        .or(first)
                        .or(next.preview.take());
                }
                let proposed = stable(summary.as_ref())?;
                let changed = must_write || proposed != stable(known.as_ref())?;
                let behind = !changed
                    && summary.as_ref().is_some_and(StateSummary::facing)
                    && self.newest().await?.is_none_or(|(_, newest)| newest != id);
                (summary, changed || behind)
            }
            Change::Touch => {
                let Some(known) = &known else {
                    self.sessions.update(|sessions| sessions.first.remove(id));
                    return Ok(dirty.then_some(Replacement {
                        expected: body,
                        summary: None,
                    }));
                };
                let (next, behind) = self.touch(id, known, first).await?;
                let changed = must_write || next.preview != known.preview;
                (Some(next), changed || behind)
            }
        };
        if !write && let Some(base) = &body {
            self.elide(
                id,
                base,
                summary.filter(|next| Some(next) != known.as_ref()),
            );
            return Ok(None);
        }
        Ok(Some(Replacement {
            expected: body,
            summary,
        }))
    }

    async fn touch(
        &self,
        id: &str,
        known: &StateSummary,
        first: Option<String>,
    ) -> Result<(StateSummary, bool), StoreError> {
        let newest = self.newest().await?;
        let after = match &newest {
            Some((at, newest)) if newest != id => at.checked_add(1).ok_or_else(|| {
                StoreError::Backend("the session timestamp range is exhausted".to_owned())
            })?,
            Some(_) | None => 0,
        };
        let next = touched(known, nanocode_platform::unix_millis().max(after), first)?;
        let behind = known.facing() && newest.is_none_or(|(_, newest)| newest != id);
        Ok((next, behind))
    }

    fn elide(&self, id: &str, base: &[u8], summary: Option<StateSummary>) {
        let elided = summary.map(|summary| LocalSummary::Elided {
            base: hash(base),
            summary: Arc::new(summary),
        });
        self.sessions.update(|sessions| {
            sessions.first.remove(id);
            if let Some(elided) = &elided {
                sessions.local.insert(id.to_owned(), elided.clone());
            }
        });
    }

    pub(super) async fn listed(
        &self,
        scope: Option<&str>,
        limit: usize,
        keep: impl Fn(&str, &StateSummary) -> bool,
    ) -> Result<Vec<(String, StateSummary)>, StoreError> {
        let records = if self.gates.keeps_records() {
            self.gates.records().await?
        } else {
            Vec::new()
        };
        let mut local = self.sessions.read(|sessions| sessions.local.clone());
        let mut listed = Vec::new();
        for (id, body) in records {
            let summary = match local
                .remove(&id)
                .and_then(|entry| entry.overlay(Some(&body)))
            {
                Some(summary) => summary,
                None => decoded(&body)?,
            };
            if let Some(summary) = summary {
                listed.push((id, summary));
            }
        }
        for (id, entry) in &local {
            if let LocalSummary::Pending { edit, .. } = entry
                && edit.expected.is_none()
                && let Some(summary) = &edit.summary
            {
                listed.push((id.clone(), summary.clone()));
            }
        }
        listed.retain(|(id, summary)| {
            scope.is_none_or(|scope| summary.scope.as_deref() == Some(scope)) && keep(id, summary)
        });
        nanocode_sync::sort::sort_unstable_by(&mut listed, |(left_id, left), (right_id, right)| {
            right
                .updated_at_ms
                .cmp(&left.updated_at_ms)
                .then_with(|| right_id.cmp(left_id))
        });
        listed.truncate(limit);
        Ok(listed)
    }
}
