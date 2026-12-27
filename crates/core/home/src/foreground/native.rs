use super::MAX_SESSIONS;
use super::{ForegroundKind, ForegroundReceipt};
use nanocode_sync::{Atom, Notify, future::BoxFuture};
use std::{
    collections::BTreeMap,
    sync::{Arc, Weak},
};

#[derive(Clone, Copy, Debug)]
pub struct Unknown;

impl std::fmt::Display for Unknown {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("foreground settlement unconfirmed")
    }
}

impl std::error::Error for Unknown {}

pub trait ForegroundHandle: Send + Sync {
    fn interactive(&self) -> bool {
        false
    }
    fn drain(&self) -> BoxFuture<'_, Result<Option<(i32, String)>, Unknown>>;
}

pub struct Foreground {
    session_id: String,
    incarnation: String,
    state: Atom<State>,
    changed: Notify,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Phase {
    #[default]
    Open,
    Joining,
    Draining,
    Delivered,
}

#[derive(Clone, Default)]
struct State {
    phase: Phase,
    unknown: bool,
    producers: BTreeMap<String, Arc<Identity>>,
    pending: BTreeMap<String, Pending>,
    bridges: BTreeMap<String, Delivery>,
}

#[derive(Clone)]
enum Delivery {
    Tool,
    Running,
    Terminal(String),
}

#[derive(Clone)]
enum Pending {
    Handle(Arc<Identity>, Arc<dyn ForegroundHandle>, String),
    Following(Arc<dyn ForegroundHandle>),
    Receipt(Arc<ForegroundReceipt>),
}

#[derive(Debug)]
struct Identity {
    call_id: String,
    turn_id: Option<String>,
    launch_id: String,
    kind: ForegroundKind,
}

impl Identity {
    fn receipt(
        &self,
        session_id: &str,
        exit_code: Option<i32>,
        success: bool,
        output: String,
    ) -> ForegroundReceipt {
        ForegroundReceipt {
            session_id: session_id.to_owned(),
            turn_id: self.turn_id.clone(),
            call_id: self.call_id.clone(),
            launch_id: self.launch_id.clone(),
            kind: self.kind,
            exit_code,
            success,
            output,
        }
    }
}

impl Foreground {
    pub(crate) fn new(session_id: &str) -> Self {
        Self {
            session_id: session_id.to_owned(),
            incarnation: nanocode_platform::uuid_v4().to_string(),
            state: Atom::default(),
            changed: Notify::default(),
        }
    }

    pub fn incarnation(&self) -> &str {
        &self.incarnation
    }

    pub fn uncertain(&self) -> bool {
        self.state.read(|state| state.unknown)
    }

    pub fn open(&self) -> bool {
        self.state.read(|state| state.phase == Phase::Open)
    }

    pub fn admit(
        self: &Arc<Self>,
        call_id: &str,
        turn_id: Option<&str>,
        kind: ForegroundKind,
    ) -> Result<Admission, Unknown> {
        self.enter(call_id, turn_id, kind, None)
    }

    pub fn nested(
        self: &Arc<Self>,
        parent: &str,
        call_id: &str,
        turn_id: Option<&str>,
    ) -> Result<Admission, Unknown> {
        self.enter(call_id, turn_id, ForegroundKind::Nested, Some(parent))
    }

    fn enter(
        self: &Arc<Self>,
        call_id: &str,
        turn_id: Option<&str>,
        kind: ForegroundKind,
        parent: Option<&str>,
    ) -> Result<Admission, Unknown> {
        let identity = Arc::new(Identity {
            call_id: call_id.to_owned(),
            turn_id: turn_id.map(str::to_owned),
            launch_id: nanocode_platform::uuid_v4().to_string(),
            kind,
        });
        self.state.modify(|state| {
            let inside = || {
                state.producers.values().any(|active| {
                    active.turn_id == identity.turn_id
                        && match parent {
                            Some(parent) => {
                                active.kind == ForegroundKind::Cell && active.call_id == parent
                            }
                            None => {
                                active.kind == ForegroundKind::Nested && active.call_id == call_id
                            }
                        }
                })
            };
            if call_id.is_empty()
                || (state.phase != Phase::Open && !(state.phase == Phase::Joining && inside()))
            {
                return Err(Unknown);
            }
            if parent.is_some() {
                state
                    .bridges
                    .insert(identity.launch_id.clone(), Delivery::Tool);
            }
            state
                .producers
                .insert(identity.launch_id.clone(), Arc::clone(&identity));
            Ok(())
        })?;
        Ok(Admission {
            owner: Arc::clone(self),
            identity,
        })
    }

    pub fn invalidate(&self) {
        self.state.update(|state| state.unknown = true);
    }

    async fn join(&self) -> Result<Arc<State>, Unknown> {
        self.state.modify(|state| {
            if state.phase != Phase::Open {
                return Err(Unknown);
            }
            state.phase = Phase::Joining;
            Ok(())
        })?;
        loop {
            let mut changed = std::pin::pin!(self.changed.notified());
            changed.as_mut().enable();
            if self
                .state
                .try_update(|state| {
                    if !state.producers.is_empty() {
                        return None;
                    }
                    state.phase = Phase::Draining;
                    Some(())
                })
                .is_some()
            {
                return Ok(self.state.get());
            }
            if self.state.read(|state| {
                let followers_only = state
                    .producers
                    .keys()
                    .all(|id| matches!(state.pending.get(id), Some(Pending::Following(_))));
                followers_only && state.pending.values().any(|pending| {
                    matches!(pending, Pending::Following(handle) if handle.interactive())
                })
            }) {
                return Err(Unknown);
            }
            changed.await;
        }
    }

    pub async fn drain(&self) -> Result<Vec<ForegroundReceipt>, Unknown> {
        let snapshot = self.join().await?;
        let mut receipts = Vec::new();
        for pending in snapshot.pending.values() {
            match pending {
                Pending::Receipt(_) => (),
                Pending::Following(_) => self.invalidate(),
                Pending::Handle(identity, handle, prefix) => match handle.drain().await {
                    Ok(Some((code, output))) => receipts.push(identity.receipt(
                        &self.session_id,
                        Some(code),
                        code == 0,
                        prefix.clone() + &output,
                    )),
                    Ok(None) => (),
                    Err(Unknown) => self.invalidate(),
                },
            }
        }
        self.state
            .modify(|state| {
                if state.unknown {
                    return Err(Unknown);
                }
                state.phase = Phase::Delivered;
                Ok(std::mem::take(&mut state.pending))
            })
            .map(|pending| {
                for entry in pending.into_values() {
                    if let Pending::Receipt(receipt) = entry {
                        receipts.push(Arc::unwrap_or_clone(receipt));
                    }
                }
                receipts
            })
    }
}

pub struct Admission {
    owner: Arc<Foreground>,
    identity: Arc<Identity>,
}

impl Admission {
    pub fn owner(&self) -> Weak<Foreground> {
        Arc::downgrade(&self.owner)
    }

    pub fn consumed(self) {
        self.publish(None);
    }

    pub fn invalidate(&self) {
        self.owner.invalidate();
    }

    pub fn open(&self) -> bool {
        self.owner.open()
    }

    pub fn following(&self) {
        self.running();
        self.owner.state.update(|state| {
            let id = &self.identity.launch_id;
            if let Some(Pending::Handle(_, handle, _)) = state.pending.remove(id) {
                state.pending.insert(id.clone(), Pending::Following(handle));
            } else {
                state.unknown = true;
            }
        });
        self.owner.changed.notify_waiters();
    }

    pub fn release_to_drain(self, output: String) {
        self.owner.state.update(|state| {
            let id = &self.identity.launch_id;
            if let Some(Pending::Following(handle)) = state.pending.remove(id) {
                state.pending.insert(
                    id.clone(),
                    Pending::Handle(Arc::clone(&self.identity), handle, output.clone()),
                );
            } else {
                state.unknown = true;
            }
        });
        self.consumed();
    }

    fn transfer(&self, terminal: Option<(&Identity, i32, String)>) {
        self.owner.state.update(|state| {
            let mut bridges = state.bridges.iter_mut().filter_map(|(id, delivery)| {
                let nested = state.producers.get(id)?;
                (nested.call_id == self.identity.call_id && nested.turn_id == self.identity.turn_id)
                    .then_some(delivery)
            });
            let bridge = bridges.next();
            if bridges.next().is_some() {
                state.unknown = true;
                return;
            }
            match (bridge, &terminal) {
                (Some(delivery @ Delivery::Tool), Some((launch, code, output))) => {
                    let id = &launch.launch_id;
                    let receipt = launch.receipt(
                        &self.owner.session_id,
                        Some(*code),
                        *code == 0,
                        output.clone(),
                    );
                    if !state.pending.contains_key(id) && state.pending.len() >= MAX_SESSIONS {
                        state.unknown = true;
                        return;
                    }
                    state
                        .pending
                        .insert(id.clone(), Pending::Receipt(Arc::new(receipt)));
                    *delivery = Delivery::Terminal(id.clone());
                }
                (Some(delivery @ Delivery::Tool), None) => *delivery = Delivery::Running,
                (Some(_), _) => state.unknown = true,
                (None, Some((launch, _, _))) => {
                    state.pending.remove(&launch.launch_id);
                }
                (None, None) => (),
            }
        });
    }

    pub fn running(&self) {
        self.transfer(None);
    }

    pub fn command(self, code: i32, output: String) {
        self.transfer(Some((&self.identity, code, output)));
        self.consumed();
    }

    pub fn read_terminal(&self, ticket: &Ticket, code: i32, output: String) {
        if ticket.owner.ptr_eq(&Arc::downgrade(&self.owner)) {
            self.transfer(Some((&ticket.identity, code, output)));
        } else {
            self.invalidate();
        }
    }

    pub fn settle_nested(self, delivered: bool, success: bool, output: impl FnOnce() -> String) {
        let delivery = self.owner.state.try_update(|state| {
            let delivery = state.bridges.remove(&self.identity.launch_id)?;
            if delivered && let Delivery::Terminal(id) = &delivery {
                state.pending.remove(id);
            }
            Some(delivery)
        });
        match delivery {
            Some(Delivery::Tool) if !delivered => {
                self.receipt(None, success, output());
            }
            Some(_) => self.consumed(),
            None => (),
        }
    }

    fn ticket(&self) -> Ticket {
        Ticket {
            owner: self.owner(),
            identity: Arc::clone(&self.identity),
        }
    }

    pub fn receipt(self, exit_code: Option<i32>, success: bool, output: String) -> Ticket {
        let receipt = self
            .identity
            .receipt(&self.owner.session_id, exit_code, success, output);
        self.publish(Some(Pending::Receipt(Arc::new(receipt))));
        self.ticket()
    }

    pub fn has_capacity(&self) -> bool {
        self.owner.state.read(|state| {
            let starting = state
                .producers
                .values()
                .filter(|work| {
                    work.kind == ForegroundKind::Command
                        && !state.pending.contains_key(&work.launch_id)
                })
                .count();
            state.pending.len().saturating_add(starting) <= MAX_SESSIONS
        })
    }

    pub fn retain(&self, handle: Arc<dyn ForegroundHandle>) -> Ticket {
        let id = &self.identity.launch_id;
        self.owner.state.update(|state| {
            state.pending.insert(
                id.clone(),
                Pending::Handle(
                    Arc::clone(&self.identity),
                    Arc::clone(&handle),
                    String::new(),
                ),
            );
        });
        self.ticket()
    }

    fn publish(&self, pending: Option<Pending>) {
        let id = &self.identity.launch_id;
        self.owner.state.update(|state| {
            state.producers.remove(id);
            state.bridges.remove(id);
            if let Some(value) = &pending {
                if !state.pending.contains_key(id) && state.pending.len() >= MAX_SESSIONS {
                    state.unknown = true;
                } else {
                    state.pending.insert(id.clone(), value.clone());
                }
            }
        });
        self.owner.changed.notify_waiters();
    }
}

impl Drop for Admission {
    fn drop(&mut self) {
        if self
            .owner
            .state
            .try_update(|state| {
                state.producers.remove(&self.identity.launch_id)?;
                state.bridges.remove(&self.identity.launch_id);
                state.unknown = true;
                Some(())
            })
            .is_some()
        {
            self.owner.changed.notify_waiters();
        }
    }
}

#[derive(Debug)]
pub struct Ticket {
    owner: Weak<Foreground>,
    identity: Arc<Identity>,
}

impl Ticket {
    pub fn delivering(&self) -> Result<Admission, Unknown> {
        let owner = self
            .owner
            .upgrade()
            .filter(|owner| owner.open())
            .ok_or(Unknown)?;
        owner.admit(
            &self.identity.call_id,
            self.identity.turn_id.as_deref(),
            ForegroundKind::Nested,
        )
    }

    pub fn consumed(&self, confirmed: bool) -> bool {
        self.owner.upgrade().is_some_and(|owner| {
            owner.state.update(|state| {
                state.unknown |= !confirmed;
                state.pending.remove(&self.identity.launch_id).is_some()
            })
        })
    }
}
