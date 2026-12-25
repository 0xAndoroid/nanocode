use std::sync::{Arc, Weak};

use nanocode_sync::{Atom, Map, OrdMap, Reservation, Set, Signal, Slot, Vector};
use serde_json::Value;

use super::{
    Adoptions, CallbackState, CellReceipts, Client, CodeModeHostError, Frame, HostFuture, Receipts,
    RemoteDelivery, RemoteLink, error, origin,
};
use crate::{
    ToolOutput,
    remote::{
        answer_key,
        callbacks::{MAX_BUFFERED_FRAMES, REFUSED, RETIRED},
        encode_output,
        wire::BATCH_OUTPUT_FLOOR,
    },
};

const FENCES: usize = BATCH_OUTPUT_FLOOR / size_of::<u64>();
type Key = (String, String);

#[derive(Default)]
pub(super) struct Epoch;

#[derive(Clone, Default)]
pub(super) struct Callbacks {
    pub epoch: Arc<Epoch>,
    pub origins: Map<Key, CallbackState>,
    pub receipts: Receipts,
    pub adoptions: Adoptions,
    seen: Set<u64>,
    closed: Set<[u8; 32]>,
    recovering: Map<u64, Key>,
    live: Map<u64, Call>,
    queued: OrdMap<u64, Queue>,
    sent: Vector<u64>,
}

#[derive(Clone)]
struct Call {
    key: Key,
    nested: String,
    stop: Arc<Signal>,
    phase: Phase,
}

#[derive(Clone)]
enum Phase {
    Running,
    Sending,
    Ready(Arc<Reply>),
}

struct Reply {
    result: Result<Value, String>,
    delivery: RemoteDelivery,
    _bytes: Arc<Reservation>,
}

#[derive(Clone)]
enum Queue {
    Reply(Arc<Signal>, Arc<Reply>),
    Once(Arc<Signal>, Arc<Slot<(Frame, Reservation)>>, RemoteDelivery),
    Refused,
    Retired,
}

pub(super) struct Invocation {
    pub state: CallbackState,
    pub stop: Arc<Signal>,
    pub held: Weak<Atom<CellReceipts>>,
    pub input: Arc<Reservation>,
    pub slot: Arc<Reservation>,
}

fn fence(session: &str, origin: Option<&str>) -> [u8; 32] {
    let key = origin.map_or_else(|| session.to_owned(), |id| answer_key(session, id));
    *nanocode_digest::blake3(key.as_bytes()).as_bytes()
}

impl Callbacks {
    pub fn active(&self, id: u64) -> bool {
        self.live.contains_key(&id)
    }
    pub fn busy(&self, session: Option<&str>) -> bool {
        self.live.values().any(|call| {
            matches!(call.phase, Phase::Running) && session.is_none_or(|id| call.key.0 == id)
        })
    }

    fn retire(&mut self, id: u64) -> Option<Call> {
        self.queued.remove(&id);
        self.sent.retain(|sent| *sent != id);
        self.live.remove(&id)
    }

    fn evict(&mut self) -> Option<()> {
        let id = self.sent.pop_front()?;
        self.live.remove(&id);
        Some(())
    }

    fn sent(&mut self, id: u64, reply: Option<&Arc<Reply>>) -> Option<()> {
        let Some(reply) = reply else {
            return self.live.remove(&id).map(drop);
        };
        self.live.get_mut(&id)?.phase = Phase::Ready(reply.clone());
        if self.sent.len() == MAX_BUFFERED_FRAMES {
            self.evict();
        }
        self.sent.push_back(id);
        Some(())
    }

    fn admit(
        &mut self,
        id: u64,
        key: &Key,
        nested: &str,
        budget: Option<&(Arc<Reservation>, Arc<Reservation>)>,
    ) -> Result<Option<Invocation>, CodeModeHostError> {
        if let Some(call) = self.live.get_mut(&id) {
            if call.key != *key || call.nested != nested {
                return Err(error("callback id belongs to another origin"));
            }
            if let Phase::Ready(reply) = &call.phase {
                self.queued
                    .insert(id, Queue::Reply(call.stop.clone(), reply.clone()));
                self.sent.retain(|sent| *sent != id);
                call.phase = Phase::Sending;
            }
            return Ok(None);
        }
        if self.queued.len() >= MAX_BUFFERED_FRAMES && !self.queued.contains_key(&id) {
            return Err(error("callback status queue exhausted"));
        }
        if self.seen.len() >= FENCES || !self.seen.insert(id) {
            self.queued.insert(id, Queue::Retired);
            return Ok(None);
        }
        let Some(state) = self.origins.get_mut(key) else {
            self.queued.insert(id, Queue::Retired);
            return Ok(None);
        };
        let Some((slot, input)) = budget else {
            self.queued.insert(id, Queue::Refused);
            return Ok(None);
        };
        state.admitted = true;
        let state = state.clone();
        let stop = Arc::new(Signal::new());
        self.live.insert(
            id,
            Call {
                key: key.clone(),
                nested: nested.into(),
                stop: stop.clone(),
                phase: Phase::Running,
            },
        );
        let held = Arc::downgrade(self.receipts.entry(key.clone()).or_default());
        Ok(Some(Invocation {
            state,
            stop,
            held,
            input: input.clone(),
            slot: slot.clone(),
        }))
    }
}

impl Client {
    pub(super) fn epoch(&self) -> Arc<Epoch> {
        self.callbacks.read(|book| book.epoch.clone())
    }

    pub(super) fn register_recovery(&self, request: super::ResumingRequest) {
        let super::ResumingRequest::Origin {
            id,
            session_id,
            call_id,
            turn_id,
        } = request
        else {
            return;
        };
        let generation = self
            .turns
            .read(|turns| turns.get(&session_id).copied().unwrap_or(0));
        let key = (session_id.clone(), call_id.clone());
        let state = CallbackState {
            tools: None,
            context: super::RemoteContext::new(session_id, call_id, turn_id),
            generation,
            observer: Arc::default(),
            admitted: false,
        };
        self.callbacks.try_update(|book| {
            if book.closed.len() >= FENCES
                || book.closed.contains(&fence(&key.0, Some(&key.1)))
                || book.closed.contains(&fence(&key.0, None))
                || book.receipts.contains_key(&key)
                || book.recovering.contains_key(&id)
            {
                return None;
            }
            book.origins.insert(key.clone(), state.clone());
            book.receipts.entry(key.clone()).or_default();
            book.recovering.insert(id, key.clone());
            Some(())
        });
    }

    pub(super) fn take_recovery(&self, id: u64, epoch: &Arc<Epoch>) -> Option<Key> {
        self.callbacks.try_update(|book| {
            if !Arc::ptr_eq(&book.epoch, epoch) {
                return None;
            }
            book.recovering.remove(&id)
        })
    }

    pub(super) fn retire_recovery(
        &self,
        id: u64,
        epoch: &Arc<Epoch>,
    ) -> Option<(String, String, bool)> {
        let (session, origin, admitted, stops) = self.callbacks.try_update(|book| {
            if !Arc::ptr_eq(&book.epoch, epoch) {
                return None;
            }
            let key = book.recovering.remove(&id)?;
            if book.closed.len() < FENCES {
                book.closed.insert(fence(&key.0, Some(&key.1)));
            }
            let admitted = book
                .origins
                .remove(&key)
                .is_some_and(|state| state.admitted);
            book.receipts.remove(&key);
            book.recovering.retain(|_, other| *other != key);
            let mut stops = Vec::new();
            book.live.retain(|live_id, call| {
                if call.key != key {
                    return true;
                }
                book.queued.remove(live_id);
                stops.push(call.stop.clone());
                false
            });
            book.sent.retain(|sent_id| book.live.contains_key(sent_id));
            Some((key.0, key.1, admitted, stops))
        })?;
        for stop in stops {
            stop.fire();
        }
        Some((session, origin, admitted))
    }

    pub(super) fn cancel_turn(&self, session: &str, turn: Option<&str>, epoch: &Arc<Epoch>) {
        let generation = self
            .turns
            .read(|turns| turns.get(session).copied().unwrap_or(0));
        let origins = self.callbacks.read(|book| {
            book.origins
                .iter()
                .filter(|(key, state)| {
                    key.0 == session
                        && match turn {
                            Some(turn) => state.context.turn_id.as_deref() == Some(turn),
                            None => state.generation == generation,
                        }
                })
                .map(|(key, _)| key.1.clone())
                .collect::<Vec<_>>()
        });
        for origin in origins {
            self.close_origins(session, Some(&origin), epoch);
        }
    }

    pub(super) fn delivery_available(&self) -> bool {
        self.delivery.used_bytes() <= self.reply_limit as u64
    }

    pub(super) fn reserve_callback(&self, bytes: usize) -> Option<Arc<Reservation>> {
        loop {
            if let Some(charge) = self.limits.reserve(bytes) {
                return Some(charge);
            }
            self.callbacks.try_update(Callbacks::evict)?;
        }
    }

    pub(super) fn admit(&self, frame: &Frame) -> Result<Option<Invocation>, CodeModeHostError> {
        let Frame::Callback { id, context, .. } = frame else {
            return Err(error("expected callback"));
        };
        let key = (
            context.session_id.clone(),
            origin(&context.call_id).to_owned(),
        );
        let bytes = frame.encode(usize::MAX)?.len();
        let fresh = self.delivery_available()
            && self
                .callbacks
                .read(|book| book.origins.contains_key(&key) && !book.seen.contains(id));
        let budget = fresh
            .then(|| {
                let slot = self.limits.calls.try_reserve(1)?;
                Some((Arc::new(slot), self.reserve_callback(bytes)?))
            })
            .flatten();
        self.callbacks
            .modify(|book| book.admit(*id, &key, &context.call_id, budget.as_ref()))
    }

    pub(super) fn active(&self, id: u64) -> bool {
        self.callbacks.read(|book| book.live.contains_key(&id))
    }

    pub(super) fn cancel_callback(&self, id: u64, retired: bool) {
        let removed = self.callbacks.update(|book| {
            if book.seen.len() < FENCES {
                book.seen.insert(id);
            }
            if retired {
                let removed = book.live.remove(&id)?;
                book.queued.remove(&id);
                book.sent.retain(|sent| *sent != id);
                if book.queued.len() < MAX_BUFFERED_FRAMES {
                    book.queued.insert(id, Queue::Retired);
                }
                Some(removed)
            } else {
                book.retire(id)
            }
        });
        if let Some(call) = removed {
            call.stop.fire();
        }
    }

    pub(super) fn close_origins(
        &self,
        session: &str,
        origin: Option<&str>,
        epoch: &Arc<Epoch>,
    ) -> Option<Arc<Atom<CellReceipts>>> {
        self.retire_origins(session, origin, epoch, false)
    }

    pub(super) fn retire_origins(
        &self,
        session: &str,
        origin: Option<&str>,
        epoch: &Arc<Epoch>,
        delivering: bool,
    ) -> Option<Arc<Atom<CellReceipts>>> {
        let matches = |key: &Key| key.0 == session && origin.is_none_or(|id| key.1 == id);
        let (stops, receipts) = self.callbacks.try_update(|book| {
            if !Arc::ptr_eq(&book.epoch, epoch) {
                return None;
            }
            if book.closed.len() < FENCES {
                book.closed.insert(fence(session, origin));
            }
            let mut held = None;
            if let Some(id) = origin {
                let key = (session.to_owned(), id.to_owned());
                book.origins.remove(&key);
                if !delivering {
                    held = book.receipts.remove(&key);
                }
            } else {
                book.origins.retain(|key, _| !matches(key));
                book.receipts.retain(|key, _| !matches(key));
                book.adoptions.remove(session);
            }
            book.recovering.retain(|_, key| !matches(key));
            let mut stops = Vec::new();
            book.live.retain(|id, call| {
                if !matches(&call.key) {
                    return true;
                }
                book.queued.remove(id);
                stops.push(call.stop.clone());
                false
            });
            book.sent.retain(|id| book.live.contains_key(id));
            Some((stops, held))
        })?;
        for stop in stops {
            stop.fire();
        }
        receipts
    }

    pub(super) fn complete(&self, id: u64, frame: Frame, bytes: usize, delivery: RemoteDelivery) {
        let Some(stop) = self
            .callbacks
            .read(|book| book.live.get(&id).map(|call| call.stop.clone()))
        else {
            return;
        };
        let queued = if let Some(charge) = bytes
            .checked_mul(2)
            .and_then(|len| self.reserve_callback(len))
        {
            let Frame::CallbackResult { result, .. } = frame else {
                return;
            };
            Queue::Reply(
                stop,
                Arc::new(Reply {
                    result,
                    delivery,
                    _bytes: charge,
                }),
            )
        } else {
            let Some(bytes) = self.delivery.try_reserve(bytes as u64) else {
                self.cancel_callback(id, true);
                return;
            };
            Queue::Once(stop, Arc::new(Slot::new(Some((frame, bytes)))), delivery)
        };
        self.callbacks.try_update(|book| {
            book.live.get_mut(&id)?.phase = Phase::Sending;
            book.queued.insert(id, queued.clone());
            Some(())
        });
    }

    pub(super) fn next_callback<'a>(
        self: &Arc<Self>,
        link: &'a impl RemoteLink,
    ) -> Option<HostFuture<'a, Result<(), CodeModeHostError>>> {
        let (id, queued) = self.callbacks.try_update(|book| {
            let id = *book.queued.keys().next()?;
            Some((id, book.queued.remove(&id)?))
        })?;
        let client = Arc::downgrade(self);
        Some(Box::pin(async move {
            let (stop, frame, delivery, reply, _charge) = match queued {
                Queue::Reply(stop, reply) => {
                    let frame = Frame::CallbackResult {
                        id,
                        result: reply.result.clone(),
                    };
                    (stop, frame, reply.delivery, Some(reply), None)
                }
                Queue::Once(stop, frame, delivery) => {
                    let (frame, charge) = frame
                        .take()
                        .ok_or_else(|| error("callback result already sent"))?;
                    (stop, frame, delivery, None, Some(charge))
                }
                status @ (Queue::Refused | Queue::Retired) => {
                    let result = if matches!(status, Queue::Retired) {
                        Ok(encode_output(ToolOutput::outcome_unknown(RETIRED))?)
                    } else {
                        Err(REFUSED.into())
                    };
                    return link
                        .send(
                            vec![Frame::CallbackResult { id, result }],
                            RemoteDelivery::Durable,
                        )
                        .await;
                }
            };
            let send = async { link.send(vec![frame], delivery).await };
            if let nanocode_sync::future::Either::Right((result, _)) =
                nanocode_sync::future::select(std::pin::pin!(stop.wait()), std::pin::pin!(send))
                    .await
            {
                result?;
                if let Some(client) = client.upgrade() {
                    client
                        .callbacks
                        .try_update(|book| book.sent(id, reply.as_ref()));
                }
            }
            Ok(())
        }))
    }
}
