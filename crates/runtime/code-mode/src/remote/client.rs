mod callbacks;

use self::callbacks::{Callbacks, Epoch, Invocation};
use super::callbacks::{Limits, SOCKET_MESSAGE_BYTES, origin};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    future::{Future, poll_fn},
    pin::pin,
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    task::Poll,
    time::Duration,
};

use nanocode_process_contracts::foreground::ForegroundAction;
use nanocode_sync::{Atom, Budget, Signal, Slot};
use nanocode_tool_contracts::{ToolOutput, ToolReceipt};

use nanocode_sync::{
    FutureExt, StreamExt,
    future::{Either, select},
    stream::FuturesUnordered,
};
use nanocode_sync::{mpsc, oneshot, watch};
use serde::Deserialize;
use serde_json::{Value, value::RawValue};

use super::{
    HAND_RESTARTED, LOCAL_TOOLS_UNKNOWN, NOT_RECEIVED, REQUEST_IN_USE, ReceivedCalls,
    RemoteCodeModeHost, RemoteContext, RemoteFrame as Frame, RemoteOperation, RemoteTransport,
    Uptime, compact::output_from_raw, encode_output, hand::fit_images, local_tools_key,
    output_from_wire, oversized,
};
use crate::{
    Tool, ToolDefinition, ToolInput,
    code_mode_spec::{DEFAULT_YIELD, source_yielding, wait_yielding},
    embedded::{
        CodeModeExecution, CodeModeHostError, CodeModeObserver, HandCalls, HostFuture,
        nested_tool_input,
    },
};

pub const PEER_CLOSED: &str = "runner disconnected";
pub const LOCAL_CLOSED: &str = "remote connection closed";

const RESTART_UNSENT: &str = "the hand restarted before the operation was dispatched";
const ACK_DELAY: Duration = Duration::from_millis(10);
const MAX_AWAIT_EXTEND_MS: u64 = 600_000;
const FALLBACK_BASH_TIMEOUT_MS: u64 = MAX_AWAIT_EXTEND_MS;

pub type ResumedReply = HostFuture<'static, Result<Option<Value>, CodeModeHostError>>;

pub type CallReply = HostFuture<'static, Result<Value, CodeModeHostError>>;

pub type RemoteReply = Result<Option<Value>, String>;

#[derive(Clone)]
pub enum ResumingRequest {
    Id(u64),
    Origin {
        id: u64,
        session_id: String,
        call_id: String,
        turn_id: Option<String>,
    },
}

impl ResumingRequest {
    #[must_use]
    pub const fn id(&self) -> u64 {
        match self {
            Self::Id(id) | Self::Origin { id, .. } => *id,
        }
    }
}

pub struct RemoteRequest {
    pub id: u64,
    pub session_id: String,
    pub call_id: String,
    pub turn_id: Option<String>,
}

pub struct Carried {
    pub host: usize,
    pub statements: Vec<(&'static str, Vec<String>)>,
}

pub trait RemoteBarrier: Send + Sync + 'static {
    fn settle(&self) -> HostFuture<'_, Result<(), String>>;
    fn carry(&self, carried: Carried) -> HostFuture<'_, Result<bool, String>>;
    fn ride(&self, _carried: Carried) -> HostFuture<'static, bool> {
        Box::pin(async { false })
    }
}

pub trait RemoteLedger: Send + Sync + 'static {
    fn sent(&self, request: RemoteRequest) -> HostFuture<'_, Result<(), String>>;
    fn sent_after<'a>(
        &'a self,
        request: RemoteRequest,
        barrier: &'a dyn RemoteBarrier,
    ) -> HostFuture<'a, Result<(), String>> {
        Box::pin(async move {
            barrier.settle().await?;
            self.sent(request).await
        })
    }
    fn replied<'a>(&'a self, id: u64, reply: &'a RemoteReply)
    -> HostFuture<'a, Result<(), String>>;
    fn rider(&self, _id: u64, _reply: &RemoteReply) -> Option<Carried> {
        None
    }
    fn rode(&self) {}
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RemoteDelivery {
    Durable,
    Immediate,
}

pub trait RemoteLink: Send + Sync + 'static {
    fn supports_tool_selection(&self) -> bool {
        false
    }

    fn caches_local_tools(&self) -> bool {
        false
    }

    fn send(
        &self,
        frames: Vec<Frame>,
        delivery: RemoteDelivery,
    ) -> HostFuture<'_, Result<(), CodeModeHostError>>;
    fn send_encoded(
        &self,
        frames: Vec<(Frame, Option<String>)>,
        delivery: RemoteDelivery,
    ) -> HostFuture<'_, Result<(), CodeModeHostError>> {
        self.send(
            frames.into_iter().map(|(frame, _)| frame).collect(),
            delivery,
        )
    }
    fn receive(&self) -> HostFuture<'_, Result<Vec<Frame>, CodeModeHostError>>;
    fn receive_raw(&self) -> Option<HostFuture<'_, Result<Vec<String>, CodeModeHostError>>> {
        None
    }
    fn close<'a>(&'a self, reason: &'a str) -> HostFuture<'a, ()>;
    fn changed(&self) {}
    fn max_frame_bytes(&self) -> Option<usize> {
        None
    }
    fn resumes(&self) -> Option<String> {
        None
    }
    fn uptime(&self) -> Option<Uptime> {
        None
    }
}

#[derive(Default)]
struct Observer {
    attached: AtomicBool,
    current: Slot<Box<dyn CodeModeObserver>>,
}

impl Observer {
    fn attach(&self, observer: Box<dyn CodeModeObserver>) {
        self.current.put(observer);
        self.attached.store(true, Ordering::SeqCst);
    }

    fn deliver(&self, update: Value) -> Result<(), CodeModeHostError> {
        let Some(mut observer) = self.current.take() else {
            return Ok(());
        };
        let delivered = ReceivedCalls::default().deliver(Some(observer.as_mut()), update);
        if let Some(newer) = self.current.put(observer) {
            self.current.put(newer);
        }
        delivered
    }
}

#[derive(Clone)]
struct CallbackState {
    tools: Option<Vec<Arc<dyn Tool>>>,
    context: RemoteContext,
    generation: u64,
    observer: Arc<Observer>,
    admitted: bool,
}

#[derive(Clone)]
enum Adoption {
    Awaited(Arc<Signal>),
    Held {
        tools: Vec<Arc<dyn Tool>>,
        context: RemoteContext,
    },
}

type Adoptions = nanocode_sync::Map<String, Adoption>;

#[derive(Clone, Default)]
struct CellReceipts {
    receipts: Vec<(String, Arc<dyn ToolReceipt>)>,
    truncated: bool,
}

type HeldReceipts = Arc<Atom<CellReceipts>>;
type Receipts = nanocode_sync::Map<(String, String), HeldReceipts>;

type Sending<'a> = (
    HostFuture<'a, Result<(), CodeModeHostError>>,
    Vec<u64>,
    Vec<u64>,
);

type Encoded = (Frame, Option<String>);

enum Inbound {
    Frame(Frame),
    RawReply {
        id: u64,
        resume_absent: bool,
        result: Result<Option<Box<RawValue>>, String>,
    },
}

#[derive(Deserialize)]
struct RawReplyEnvelope {
    id: u64,
    #[serde(default)]
    resume_absent: bool,
    result: Result<Option<Box<RawValue>>, String>,
}

fn decode_inbound(text: &str, max_frame_bytes: usize) -> Result<Inbound, CodeModeHostError> {
    if text.len() > max_frame_bytes {
        return Err(oversized(text.len(), max_frame_bytes));
    }
    if text.starts_with("{\"type\":\"reply\",")
        && let Ok(envelope) = serde_json::from_str::<RawReplyEnvelope>(text)
    {
        return Ok(Inbound::RawReply {
            id: envelope.id,
            resume_absent: envelope.resume_absent,
            result: envelope.result,
        });
    }
    Ok(Inbound::Frame(Frame::decode(text, max_frame_bytes)?))
}

fn raw_to_remote_reply(
    result: Result<Option<Box<RawValue>>, String>,
) -> Result<RemoteReply, CodeModeHostError> {
    match result {
        Ok(Some(raw)) => Ok(Ok(Some(
            serde_json::from_str::<Value>(raw.get()).map_err(error)?,
        ))),
        Ok(None) => Ok(Ok(None)),
        Err(message) => Ok(Err(message)),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tracking {
    Ordinary,
    Guarded,
    Resumed,
}

#[derive(Clone)]
struct Waiter {
    tracking: Tracking,
    replies: mpsc::UnboundedSender<(Inbound, bool)>,
    written: Arc<AtomicBool>,
    confirmed: bool,
}

type Waiters = HashMap<u64, Waiter>;

enum Outgoing {
    Send {
        frames: Vec<(Frame, Option<String>)>,
        delivery: RemoteDelivery,
        waiters: Vec<(u64, Waiter)>,
        idle: bool,
        epoch: Option<Arc<Epoch>>,
    },
    Forget(u64),
    Probe(u64),
    Boundary(Frame),
}

impl Outgoing {
    fn frames(frames: Vec<Frame>, delivery: RemoteDelivery) -> Self {
        Self::Send {
            frames: frames.into_iter().map(|frame| (frame, None)).collect(),
            delivery,
            idle: false,
            waiters: Vec::new(),
            epoch: None,
        }
    }
}

fn waiter(frame: Option<&Frame>) -> (Waiter, mpsc::UnboundedReceiver<(Inbound, bool)>) {
    let (replies, receiver) = mpsc::unbounded_channel();
    (
        Waiter {
            tracking: match frame {
                Some(Frame::Request {
                    operation: RemoteOperation::Guarded { .. },
                    ..
                }) => Tracking::Guarded,
                _ => Tracking::Ordinary,
            },
            replies,
            written: Arc::default(),
            confirmed: false,
        },
        receiver,
    )
}

enum Work {
    Execute(String),
    Resumed(String),
    Wait,
    Call,
}

fn works(operation: &RemoteOperation) -> Option<(&str, Work)> {
    let operation = match operation {
        RemoteOperation::Guarded { operation, .. } => operation.as_ref(),
        other => other,
    };
    match operation {
        RemoteOperation::Execute { context, .. } => {
            Some((&context.session_id, Work::Execute(context.call_id.clone())))
        }
        RemoteOperation::Wait { context, .. } => Some((&context.session_id, Work::Wait)),
        RemoteOperation::Call { context, .. } => Some((&context.session_id, Work::Call)),
        _ => None,
    }
}

impl Work {
    fn completed(self, reply: &Inbound) -> Option<String> {
        #[derive(Deserialize)]
        struct Yielded {
            cell: Option<crate::embedded::CodeModeCell>,
        }
        if matches!(self, Self::Call) {
            return None;
        }
        let yielded = match reply {
            Inbound::Frame(Frame::Reply {
                result: Err(issue), ..
            })
            | Inbound::RawReply {
                result: Err(issue), ..
            } if issue == LOCAL_TOOLS_UNKNOWN && !matches!(self, Self::Resumed(_)) => return None,
            Inbound::Frame(Frame::Reply {
                result: Ok(Some(value)),
                ..
            }) => Yielded::deserialize(value).ok(),
            Inbound::RawReply {
                result: Ok(Some(raw)),
                ..
            } => serde_json::from_str::<Yielded>(raw.get()).ok(),
            _ => None,
        };
        match yielded.and_then(|value| value.cell) {
            Some(cell) => (!cell.running).then_some(cell.origin_call_id),
            None => match self {
                Self::Execute(origin) | Self::Resumed(origin) => Some(origin),
                _ => None,
            },
        }
    }
}

fn scoped(operation: &RemoteOperation) -> Option<&str> {
    match operation {
        RemoteOperation::Execute { context, .. }
        | RemoteOperation::Wait { context, .. }
        | RemoteOperation::Call { context, .. } => Some(&context.session_id),
        RemoteOperation::Foreground { session_id, .. }
        | RemoteOperation::Guarded { session_id, .. }
        | RemoteOperation::DetachTurn { session_id }
        | RemoteOperation::RetireTurn { session_id, .. }
        | RemoteOperation::CancelTurn { session_id, .. }
        | RemoteOperation::Cancel { session_id }
        | RemoteOperation::CancelCall { session_id, .. }
        | RemoteOperation::BeginTurn { session_id }
        | RemoteOperation::Preempt { session_id }
        | RemoteOperation::SettlePreempt { session_id }
        | RemoteOperation::EndTurn { session_id, .. }
        | RemoteOperation::Notices { session_id, .. } => Some(session_id),
        RemoteOperation::Capabilities
        | RemoteOperation::RequestCapability { .. }
        | RemoteOperation::HostInfo
        | RemoteOperation::Peer { .. } => None,
    }
}

const fn boundary(operation: &RemoteOperation) -> bool {
    matches!(
        operation,
        RemoteOperation::BeginTurn { .. } | RemoteOperation::SettlePreempt { .. }
    )
}

fn hold(boundaries: &mut HashMap<String, Vec<Frame>>, frame: Frame) {
    let Frame::Request { operation, .. } = &frame else {
        return;
    };
    let Some(session) = scoped(operation) else {
        return;
    };
    let kind = std::mem::discriminant(operation);
    let held = boundaries.entry(session.to_owned()).or_default();
    held.retain(|kept| {
        !matches!(kept, Frame::Request { operation, .. } if std::mem::discriminant(operation) == kind)
    });
    held.push(frame);
}

fn quiet(
    quiet: &mut HashSet<String>,
    cancelling: &mut HashMap<u64, String>,
    frames: Vec<(Frame, Option<String>)>,
    skipped: &mut Vec<u64>,
) -> Vec<(Frame, Option<String>)> {
    frames
        .into_iter()
        .filter(|(frame, _)| {
            let Frame::Request { id, operation, .. } = frame else {
                return true;
            };
            let Some(session) = scoped(operation) else {
                return true;
            };
            if boundary(operation) {
                return true;
            }
            let turn = matches!(operation, RemoteOperation::CancelTurn { turn_id: None, .. });
            if turn && quiet.contains(session) {
                skipped.push(*id);
                return false;
            }
            quiet.remove(session);
            cancelling.retain(|_, cancelled| cancelled != session);
            if turn || matches!(operation, RemoteOperation::Cancel { .. }) {
                cancelling.insert(*id, session.to_owned());
            }
            true
        })
        .collect()
}

fn release(
    boundaries: &mut HashMap<String, Vec<Frame>>,
    frames: Vec<(Frame, Option<String>)>,
) -> Vec<(Frame, Option<String>)> {
    if boundaries.is_empty() {
        return frames;
    }
    let mut released = Vec::with_capacity(frames.len());
    for (frame, key) in frames {
        if let Frame::Request { operation, .. } = &frame
            && let Some(session) = scoped(operation)
            && let Some(held) = boundaries.remove(session)
        {
            released.extend(held.into_iter().map(|held| (held, None)));
        }
        released.push((frame, key));
    }
    released
}

fn stops(operation: &RemoteOperation) -> Option<&str> {
    match operation {
        RemoteOperation::Cancel { session_id }
        | RemoteOperation::CancelTurn {
            session_id,
            turn_id: None,
        } => Some(session_id),
        _ => None,
    }
}

fn answer(ids: &[u64], pending: &mut Waiters) {
    for id in ids {
        if let Some(waiter) = pending.remove(id) {
            let _ = waiter.replies.send((
                Inbound::RawReply {
                    id: *id,
                    resume_absent: false,
                    result: Ok(None),
                },
                false,
            ));
        }
    }
}

fn mark_written(pending: &Waiters, ids: &[u64]) {
    for id in ids {
        if let Some(waiter) = pending.get(id) {
            waiter.written.store(true, Ordering::SeqCst);
        }
    }
}

#[derive(Clone)]
struct WorkOrigin {
    turn: Option<String>,
    sent: Arc<Signal>,
}

struct Admitted {
    epoch: Arc<Epoch>,
    sent: Arc<Signal>,
}

#[derive(Clone)]
struct CallbackWork {
    observer: Arc<Observer>,
    finished: Arc<Signal>,
}

#[derive(Clone)]
struct Attachment {
    epoch: Arc<Epoch>,
    sealed: bool,
    dispatched: HashMap<u64, WorkOrigin>,
    last: Option<WorkOrigin>,
    callbacks: HashMap<u64, CallbackWork>,
}

impl Attachment {
    fn new(epoch: Arc<Epoch>) -> Self {
        Self {
            epoch,
            sealed: false,
            dispatched: HashMap::new(),
            last: None,
            callbacks: HashMap::new(),
        }
    }
}

struct CallbackLease {
    client: Weak<Client>,
    session: String,
    id: u64,
    work: CallbackWork,
}

impl Drop for CallbackLease {
    fn drop(&mut self) {
        if let Some(client) = self.client.upgrade() {
            client
                .attachments
                .try_update(|all| all.get_mut(&self.session)?.callbacks.remove(&self.id));
        }
        self.work.finished.fire();
    }
}

impl Client {
    fn hold_callback(
        self: &Arc<Self>,
        session: &str,
        id: u64,
        observer: &Arc<Observer>,
    ) -> CallbackLease {
        let work = CallbackWork {
            observer: Arc::clone(observer),
            finished: Arc::default(),
        };
        let epoch = self.epoch();
        self.attachments.update(|all| {
            let entry = all
                .entry(session.to_owned())
                .or_insert_with(|| Attachment::new(Arc::clone(&epoch)));
            entry.callbacks.insert(id, work.clone());
        });
        CallbackLease {
            client: Arc::downgrade(self),
            session: session.into(),
            id,
            work,
        }
    }

    fn register_work(
        &self,
        id: u64,
        operation: &RemoteOperation,
    ) -> Result<Option<Admitted>, CodeModeHostError> {
        let operation = match operation {
            RemoteOperation::Guarded { operation, .. } => operation.as_ref(),
            other => other,
        };
        let (session, work) = match operation {
            RemoteOperation::Execute { context, .. }
            | RemoteOperation::Call { context, .. }
            | RemoteOperation::Wait { context, .. } => (
                &context.session_id,
                Some(WorkOrigin {
                    turn: context.turn_id.clone(),
                    sent: Arc::default(),
                }),
            ),
            RemoteOperation::Foreground {
                session_id,
                action: ForegroundAction::Open,
                ..
            } => (session_id, None),
            _ => return Ok(None),
        };
        self.attachments.modify(|all| {
            let epoch = self.epoch();
            let entry = all
                .entry(session.clone())
                .or_insert_with(|| Attachment::new(Arc::clone(&epoch)));
            if entry.sealed {
                return Err(CodeModeHostError::unsent(
                    "old hand attachment unavailable; nothing was dispatched",
                ));
            }
            if !Arc::ptr_eq(&entry.epoch, &epoch) {
                entry.epoch = Arc::clone(&epoch);
                entry.dispatched.clear();
                entry.last = None;
            }
            if let Some(work) = &work {
                entry.dispatched.insert(id, work.clone());
                entry.last = Some(work.clone());
            }
            Ok(work.as_ref().map(|work| Admitted {
                epoch,
                sent: Arc::clone(&work.sent),
            }))
        })
    }
}

struct Binding {
    incarnation: String,
    lost: AtomicBool,
    active: AtomicU64,
    changed: nanocode_sync::Notify,
}

impl Binding {
    async fn join(&self) {
        loop {
            let mut changed = std::pin::pin!(self.changed.notified());
            changed.as_mut().enable();
            if self.active.load(Ordering::Acquire) == 0 {
                return;
            }
            changed.await;
        }
    }
}

struct Dispatch {
    binding: Option<Arc<Binding>>,
    unconfirmed: bool,
}

impl Dispatch {
    const fn callback(&mut self, frame: &Frame) {
        self.unconfirmed = !matches!(frame, Frame::CallbackResult { result: Ok(_), .. });
    }

    fn new(binding: Option<Arc<Binding>>) -> Self {
        if let Some(owner) = &binding {
            owner.active.fetch_add(1, Ordering::AcqRel);
        }
        Self {
            binding,
            unconfirmed: false,
        }
    }

    fn refused(&self, message: impl Into<String>) -> CodeModeHostError {
        if self.binding.is_some() {
            CodeModeHostError::unsent(message)
        } else {
            CodeModeHostError::new(message)
        }
    }

    fn send(
        &mut self,
        client: &Client,
        frame: Encoded,
        delivery: RemoteDelivery,
        waiter: (u64, Waiter),
    ) -> Result<(), CodeModeHostError> {
        client
            .dispatch(frame, delivery, Some(waiter))
            .map_err(|_| {
                self.refused("remote connection closed; the operation was not dispatched")
            })?;
        self.unconfirmed = true;
        Ok(())
    }
}

impl Drop for Dispatch {
    fn drop(&mut self) {
        if let Some(binding) = &self.binding {
            if self.unconfirmed {
                binding.lost.store(true, Ordering::Release);
            }
            if binding.active.fetch_sub(1, Ordering::AcqRel) == 1 {
                binding.changed.notify_waiters();
            }
        }
    }
}

struct Client {
    foreground: Atom<HashMap<String, Arc<Binding>>>,
    attachments: Atom<HashMap<String, Attachment>>,
    outgoing: mpsc::UnboundedSender<Outgoing>,
    callbacks: Atom<Callbacks>,
    limits: Limits,
    delivery: Budget,
    reply_limit: usize,
    next: AtomicU64,
    turns: Atom<nanocode_sync::Map<String, u64>>,
    operation_timeout: Option<Duration>,
    uptime: Option<Uptime>,
    failure: watch::Sender<Option<String>>,
    hands: Atom<Option<Arc<dyn HandCalls>>>,
    max_frame_bytes: Option<usize>,
    resumable: bool,
    settles: bool,
    tool_selection: bool,
    caches_local_tools: bool,
    local_tools_keyed: Atom<Option<(Vec<ToolDefinition>, String)>>,
    ledger: Option<Arc<dyn RemoteLedger>>,
    unacked: Atom<nanocode_sync::Map<u64, ()>>,
    _stop: oneshot::Sender<()>,
}

#[derive(Clone)]
pub struct RemoteClient {
    client: Arc<Client>,
}

#[derive(Clone)]
pub struct RemoteActivity(Weak<Client>);

fn error(value: impl std::fmt::Display) -> CodeModeHostError {
    CodeModeHostError::new(value.to_string())
}

pub(super) fn reserved(message: &str) -> bool {
    matches!(
        message,
        NOT_RECEIVED | REQUEST_IN_USE | RESTART_UNSENT | LOCAL_TOOLS_UNKNOWN
    )
}

pub(super) const UNKNOWN_REPLY: &str = "remote operation outcome unknown; do not retry";

fn check_refusal(reply: &mut Inbound, pending: &Waiters, resuming: bool) {
    let (id, message, absent) = match reply {
        Inbound::RawReply {
            id,
            result: Err(message),
            resume_absent,
        } => (*id, message, *resume_absent),
        Inbound::Frame(Frame::Reply {
            id,
            result: Err(message),
        }) => (*id, message, false),
        _ => return,
    };
    let Some(waiter) = pending.get(&id) else {
        return;
    };
    match waiter.tracking {
        Tracking::Ordinary => return,
        Tracking::Resumed if !resuming && absent && message == NOT_RECEIVED => return,
        _ => {}
    }
    if reserved(message) {
        *message = UNKNOWN_REPLY.into();
    }
}

fn replied(message: String) -> CodeModeHostError {
    if matches!(
        message.as_str(),
        NOT_RECEIVED | REQUEST_IN_USE | RESTART_UNSENT
    ) {
        CodeModeHostError::unsent(message)
    } else {
        CodeModeHostError::new(message)
    }
}

struct Resumed {
    client: Weak<Client>,
    epoch: Arc<Epoch>,
    id: u64,
}

impl Drop for Resumed {
    fn drop(&mut self) {
        if let Some(client) = self.client.upgrade()
            && Arc::ptr_eq(&self.epoch, &client.epoch())
        {
            if let Some((session, origin, admitted)) = client.retire_recovery(self.id, &self.epoch)
                && admitted
            {
                client.cancel_call(session, origin, Arc::clone(&self.epoch));
            }
            let _ = client.outgoing.send(Outgoing::Forget(self.id));
        }
    }
}

fn executed(result: RemoteReply) -> Result<RemoteReply, CodeModeHostError> {
    match result {
        Ok(Some(mut value)) => {
            ReceivedCalls::default().execution(&mut value)?;
            Ok(Ok(Some(value)))
        }
        other => Ok(other),
    }
}

fn orphaned(
    client: Weak<Client>,
    id: u64,
    replies: mpsc::UnboundedReceiver<(Inbound, bool)>,
) -> HostFuture<'static, ()> {
    Box::pin(recovered(client, id, replies, None).map(drop))
}

fn resumed(
    client: &Arc<Client>,
    id: u64,
    replies: mpsc::UnboundedReceiver<(Inbound, bool)>,
    session: Option<String>,
) -> ResumedReply {
    let guard = Resumed {
        client: Arc::downgrade(client),
        epoch: client.epoch(),
        id,
    };
    Box::pin(async move { recovered(guard.client.clone(), id, replies, session).await })
}

async fn recovered(
    client: Weak<Client>,
    id: u64,
    mut replies: mpsc::UnboundedReceiver<(Inbound, bool)>,
    session: Option<String>,
) -> Result<Option<Value>, CodeModeHostError> {
    let mut received = ReceivedCalls::default();
    while let Some((inbound, from_hand)) = replies.recv().await {
        let result = match inbound {
            Inbound::Frame(Frame::Reply { result, .. }) => result,
            Inbound::RawReply { result, .. } => raw_to_remote_reply(result)?,
            Inbound::Frame(Frame::Update { update, .. }) => {
                received.track_completion(&update["completed"]);
                continue;
            }
            _ => return Err(error("unexpected operation reply")),
        };
        let mut result = result;
        if let Ok(Some(value)) = &mut result {
            received.execution(value)?;
        }
        if from_hand && let Some(client) = client.upgrade() {
            client.discard_post_cell(session.as_deref(), &received);
            client.settle_reply_behind(id, &result, None);
        }
        return result.map_err(replied);
    }
    Err(error(
        "remote reply channel closed; operation outcome unknown",
    ))
}

async fn adopted(
    client: &Weak<Client>,
    id: u64,
    session_id: &str,
    name: &str,
) -> Option<(Option<Arc<dyn Tool>>, RemoteContext)> {
    let timeout = client.upgrade()?.operation_timeout;
    let held = async {
        loop {
            let signal = match client.upgrade()?.adoption(session_id, id)? {
                Adoption::Held { tools, context } => {
                    let tool = tools
                        .into_iter()
                        .find(|tool| tool.definition().name() == name);
                    return Some((tool, context));
                }
                Adoption::Awaited(signal) => signal,
            };
            signal.wait().await;
        }
    };
    let Some(timeout) = timeout else {
        return held.await;
    };
    match select(pin!(held), pin!(nanocode_platform::sleep(timeout))).await {
        Either::Left((held, _)) => held,
        Either::Right(_) => None,
    }
}

fn fits(
    frame: &Frame,
    max_frame_bytes: Option<usize>,
) -> Result<Option<String>, CodeModeHostError> {
    max_frame_bytes.map(|limit| frame.encode(limit)).transpose()
}

const fn delivery(operation: &RemoteOperation) -> RemoteDelivery {
    match operation {
        RemoteOperation::Execute { .. } | RemoteOperation::Cancel { .. } => RemoteDelivery::Durable,
        _ => RemoteDelivery::Immediate,
    }
}

fn yield_value_ms(value: &Value) -> Option<u64> {
    value.as_u64().or_else(|| {
        value
            .as_f64()
            .filter(|number| number.is_finite() && *number >= 0.0)
            .map(|number| number.round().min(u64::MAX as f64) as u64)
    })
}

fn requested_yield(operation: &RemoteOperation) -> (Duration, bool) {
    if let RemoteOperation::Call {
        run_time_ms: Some(run_time),
        ..
    } = operation
    {
        return (Duration::from_millis(*run_time), false);
    }
    if let RemoteOperation::Notices { yield_time_ms, .. } = operation {
        return (Duration::from_millis(*yield_time_ms), false);
    }
    let requested = match operation {
        RemoteOperation::Execute { source, .. } => source
            .lines()
            .next()
            .and_then(|line| line.trim_start().strip_prefix("// @exec:"))
            .and_then(|pragma| serde_json::from_str::<Value>(pragma).ok()),
        RemoteOperation::Wait { input, .. } => serde_json::from_str::<Value>(input).ok(),
        RemoteOperation::Call { input, .. } => Some(input.clone()),
        _ => None,
    };
    if matches!(operation, RemoteOperation::Wait { .. })
        && requested
            .as_ref()
            .and_then(|value| value.get("terminate"))
            .and_then(Value::as_bool)
            == Some(true)
    {
        return (Duration::ZERO, false);
    }
    if let RemoteOperation::Call {
        name,
        input,
        context,
        ..
    } = operation
    {
        let explicit = input.get("yield_time_ms").and_then(yield_value_ms);
        if name == "exec_command" || name == "write_stdin" {
            let min_wait = context.tool_settings.min_wait_ms;
            let ms = match (explicit, min_wait) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            if let Some(ms) = ms {
                return (Duration::from_millis(ms.min(MAX_AWAIT_EXTEND_MS)), false);
            }
        } else if name == "bash" {
            let ms = match input.get("timeout").and_then(yield_value_ms) {
                Some(secs) if secs > 0 => secs.saturating_mul(1_000).min(MAX_AWAIT_EXTEND_MS),
                _ => FALLBACK_BASH_TIMEOUT_MS,
            };
            return (Duration::from_millis(ms), false);
        }
    }
    if let Some(ms) = requested
        .as_ref()
        .and_then(|value| value.get("yield_time_ms"))
        .and_then(yield_value_ms)
    {
        return (Duration::from_millis(ms), false);
    }
    if matches!(
        operation,
        RemoteOperation::Execute { .. } | RemoteOperation::Wait { .. }
    ) {
        return (DEFAULT_YIELD, true);
    }
    (Duration::ZERO, false)
}

fn fallback_bash_extend_ms(update: &Value) -> Option<u64> {
    if update.get("completed").is_some() || update.get("notification").is_some() {
        return None;
    }
    let name = update.get("name").and_then(Value::as_str)?;
    let input = update.get("input")?;
    match name {
        "Bash" => {
            if input.get("run_in_background").and_then(Value::as_bool) == Some(true) {
                return None;
            }
            let ms = match input.get("timeout") {
                None => FALLBACK_BASH_TIMEOUT_MS,
                Some(timeout) => yield_value_ms(timeout)
                    .filter(|ms| *ms > 0)?
                    .min(MAX_AWAIT_EXTEND_MS),
            };
            Some(ms)
        }
        "bash" => {
            let ms = match input.get("timeout") {
                None => FALLBACK_BASH_TIMEOUT_MS,
                Some(timeout) => yield_value_ms(timeout)
                    .filter(|secs| *secs > 0)?
                    .saturating_mul(1_000)
                    .min(MAX_AWAIT_EXTEND_MS),
            };
            Some(ms)
        }
        "exec_command" | "write_stdin" => {
            let ms = input
                .get("yield_time_ms")
                .and_then(yield_value_ms)
                .filter(|ms| *ms > 0)?
                .min(MAX_AWAIT_EXTEND_MS);
            Some(ms)
        }
        _ => None,
    }
}

fn extend_deadline(
    deadline_at: &mut Option<nanocode_platform::Instant>,
    client: &Client,
    extra: Duration,
) {
    if let Some(candidate) = client.deadline(extra) {
        *deadline_at = Some(match *deadline_at {
            Some(current) => current.max(candidate),
            None => candidate,
        });
    }
}

async fn recv_within(
    replies: &mut mpsc::UnboundedReceiver<(Inbound, bool)>,
    deadline_at: Option<nanocode_platform::Instant>,
    client: &Client,
    elapsed: &str,
) -> Result<Option<(Inbound, bool)>, CodeModeHostError> {
    let Some(until) = deadline_at else {
        return Ok(replies.recv().await);
    };
    let Some(remaining) = until.checked_duration_since(client.now()) else {
        return Err(error(elapsed));
    };
    let received = match &client.uptime {
        Some(uptime) => match select(pin!(replies.recv()), pin!(uptime.sleep_until(until))).await {
            Either::Left((frame, _)) => Some(frame),
            Either::Right(_) => None,
        },
        None => match select(
            pin!(replies.recv()),
            pin!(nanocode_platform::sleep(remaining)),
        )
        .await
        {
            Either::Left((frame, _)) => Some(frame),
            Either::Right(_) => None,
        },
    };
    received.ok_or_else(|| error(elapsed))
}

impl RemoteActivity {
    #[must_use]
    pub fn belongs_to(&self, client: &RemoteClient) -> bool {
        self.0.ptr_eq(&Arc::downgrade(&client.client))
    }

    pub fn original(&self) -> Result<RemoteClient, CodeModeHostError> {
        self.0
            .upgrade()
            .map(|client| RemoteClient { client })
            .ok_or_else(|| error(PEER_CLOSED))
    }

    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.0.strong_count() > 0
    }

    #[must_use]
    pub fn busy(&self) -> bool {
        self.0.upgrade().is_some_and(|client| {
            client.callbacks.read(|callbacks| {
                callbacks.busy(None)
                    || callbacks
                        .origins
                        .values()
                        .any(|state| state.observer.attached.load(Ordering::SeqCst))
            })
        })
    }
}

impl RemoteClient {
    pub fn new(
        link: impl RemoteLink,
        operation_timeout: Option<Duration>,
    ) -> (Self, HostFuture<'static, String>) {
        let (client, driver, _) = Self::open(link, operation_timeout, Vec::new(), false, None);
        (client, driver)
    }

    pub fn resuming(
        link: impl RemoteLink,
        operation_timeout: Option<Duration>,
        pending: Vec<u64>,
    ) -> (Self, HostFuture<'static, String>, Vec<(u64, ResumedReply)>) {
        Self::resume_requests(
            link,
            operation_timeout,
            pending.into_iter().map(ResumingRequest::Id).collect(),
            None,
        )
    }

    pub fn durable(
        link: impl RemoteLink,
        operation_timeout: Option<Duration>,
        pending: Vec<u64>,
        ledger: Arc<dyn RemoteLedger>,
    ) -> (Self, HostFuture<'static, String>, Vec<(u64, ResumedReply)>) {
        Self::resume_requests(
            link,
            operation_timeout,
            pending.into_iter().map(ResumingRequest::Id).collect(),
            Some(ledger),
        )
    }

    pub fn resume_requests(
        link: impl RemoteLink,
        operation_timeout: Option<Duration>,
        pending: Vec<ResumingRequest>,
        ledger: Option<Arc<dyn RemoteLedger>>,
    ) -> (Self, HostFuture<'static, String>, Vec<(u64, ResumedReply)>) {
        Self::open(link, operation_timeout, pending, true, ledger)
    }

    fn open(
        link: impl RemoteLink,
        operation_timeout: Option<Duration>,
        pending: Vec<ResumingRequest>,
        settles: bool,
        ledger: Option<Arc<dyn RemoteLedger>>,
    ) -> (Self, HostFuture<'static, String>, Vec<(u64, ResumedReply)>) {
        let (outgoing, frames) = mpsc::unbounded_channel();
        let (stop, stopped) = oneshot::channel();
        let max_frame_bytes = link.max_frame_bytes();
        let resumes = link.resumes();
        let uptime = link.uptime();
        let tool_selection = link.supports_tool_selection();
        let caches_local_tools = link.caches_local_tools();
        let reply_limit = max_frame_bytes
            .map_or(2 * SOCKET_MESSAGE_BYTES, |limit| limit as u64)
            .min(2 * SOCKET_MESSAGE_BYTES);
        let client = Arc::new(Client {
            foreground: Atom::default(),
            attachments: Atom::default(),
            outgoing,
            callbacks: Atom::default(),
            limits: Limits {
                bytes: Budget::bounded(4 * SOCKET_MESSAGE_BYTES - reply_limit),
                ..Limits::default()
            },
            delivery: Budget::bounded(2 * reply_limit),
            reply_limit: reply_limit as usize,
            next: AtomicU64::new(nanocode_platform::uuid_v4().as_u64_pair().0 >> 12),
            turns: Atom::default(),
            operation_timeout,
            uptime,
            failure: watch::Sender::default(),
            hands: Atom::default(),
            max_frame_bytes,
            resumable: resumes.is_some(),
            settles,
            tool_selection,
            caches_local_tools,
            local_tools_keyed: Atom::default(),
            ledger,
            unacked: Atom::default(),
            _stop: stop,
        });
        let mut waiters = HashMap::new();
        let mut replies = Vec::with_capacity(pending.len());
        let mut ids = Vec::with_capacity(pending.len());
        for request in pending {
            let id = request.id();
            let session = match &request {
                ResumingRequest::Origin { session_id, .. } => Some(session_id.clone()),
                ResumingRequest::Id(_) => None,
            };
            let (waiter, receiver) = waiter(None);
            if client.resumable {
                client.register_recovery(request);
                ids.push(id);
                waiter.written.store(true, Ordering::SeqCst);
                waiters.insert(id, waiter);
            } else {
                let _ = waiter.replies.send((
                    Inbound::RawReply {
                        id,
                        resume_absent: false,
                        result: Err(HAND_RESTARTED.into()),
                    },
                    false,
                ));
            }
            replies.push((id, resumed(&client, id, receiver, session)));
        }
        let first = if client.resumable {
            Frame::Resume { pending: ids }
        } else {
            Frame::Ack { ids }
        };
        let driver = Box::pin(drive(
            Driver {
                client: Arc::downgrade(&client),
                frames,
            },
            link,
            resumes,
            first,
            stopped,
            waiters,
        ));
        (Self { client }, driver, replies)
    }

    pub fn probe(&self, id: u64) -> Result<(), CodeModeHostError> {
        self.probe_request(ResumingRequest::Id(id))
    }

    pub fn probe_request(&self, request: ResumingRequest) -> Result<(), CodeModeHostError> {
        let id = request.id();
        if self.client.ledger.is_some() && self.client.resumable {
            self.client.register_recovery(request);
        }
        self.client
            .outgoing
            .send(Outgoing::Probe(id))
            .map_err(error)
    }

    pub fn ack(&self, ids: Vec<u64>) -> Result<(), CodeModeHostError> {
        self.client
            .outgoing
            .send(Outgoing::frames(
                vec![Frame::Ack { ids }],
                RemoteDelivery::Immediate,
            ))
            .map_err(error)
    }

    #[must_use]
    pub fn callback_usage_for_sim(&self) -> (u64, u64) {
        (
            self.client.limits.bytes.used_bytes(),
            self.client.delivery.used_bytes(),
        )
    }

    pub fn replace_epoch_for_sim(&self) {
        self.client.clear_callbacks();
    }

    #[must_use]
    pub fn activity(&self) -> RemoteActivity {
        RemoteActivity(Arc::downgrade(&self.client))
    }

    #[must_use]
    pub fn subscribe_failure(&self) -> watch::Receiver<Option<String>> {
        self.client.failure.subscribe()
    }

    #[must_use]
    pub fn failure(&self) -> Option<String> {
        self.client.failure.borrow().clone()
    }

    #[must_use]
    pub fn into_host(self, definitions: Vec<ToolDefinition>) -> RemoteCodeModeHost {
        RemoteCodeModeHost::new(self, definitions)
    }

    pub fn calls(&self, calls: Vec<(u64, RemoteOperation)>) -> Vec<CallReply> {
        if self.client.ledger.is_some() {
            return calls
                .into_iter()
                .map(|_| -> CallReply {
                    Box::pin(async {
                        Err(CodeModeHostError::unsent(
                            "a durable client records each call before it dispatches it; the operation was not dispatched",
                        ))
                    })
                })
                .collect();
        }
        let mut frames = Vec::new();
        let mut waiters = Vec::new();
        let mut replies = Vec::new();
        for (id, operation) in calls {
            match prepare_call(&self.client, id, operation, None) {
                Ok((frame, waiter, reply)) => {
                    frames.push(frame);
                    waiters.push(waiter);
                    replies.push(reply);
                }
                Err(issue) => replies.push(Box::pin(async move { Err(issue) })),
            }
        }
        if !frames.is_empty()
            && self
                .client
                .outgoing
                .send(Outgoing::Send {
                    frames,
                    delivery: RemoteDelivery::Immediate,
                    waiters,
                    idle: false,
                    epoch: None,
                })
                .is_err()
        {
            return replies
                .into_iter()
                .map(|reply| -> CallReply {
                    drop(reply);
                    Box::pin(async {
                        Err(CodeModeHostError::unsent(
                            "remote connection closed; the operation was not dispatched",
                        ))
                    })
                })
                .collect();
        }
        replies
    }
}

fn prepare_call(
    client: &Arc<Client>,
    id: u64,
    operation: RemoteOperation,
    barrier: Option<Arc<dyn RemoteBarrier>>,
) -> Result<(Encoded, (u64, Waiter), CallReply), CodeModeHostError> {
    client.not_dispatched()?;
    let drain = matches!(
        &operation,
        RemoteOperation::Foreground {
            action: ForegroundAction::Drain,
            ..
        }
    );
    let requested = requested_yield(&operation);
    let frame = client.request_frame(id, operation);
    let text = fits(&frame, client.max_frame_bytes).map_err(|issue| {
        CodeModeHostError::unsent(format!("{issue}; the operation was not dispatched"))
    })?;
    let (registered, mut replies) = waiter(Some(&frame));
    let frame = (frame, text);
    let guard = Pending {
        client: Arc::clone(client),
        id,
        session_id: None,
        origin: None,
        epoch: client.epoch(),
        complete: false,
    };
    let reply = Box::pin(async move {
        let mut deadline_at = if drain {
            None
        } else {
            guard.client.deadline(requested.0)
        };
        loop {
            let Some((frame, from_hand)) = recv_within(
                &mut replies,
                deadline_at,
                &guard.client,
                "remote operation deadline elapsed; outcome unknown; no retry",
            )
            .await?
            else {
                return Err(error(
                    "remote reply channel closed; operation outcome unknown",
                ));
            };
            match frame {
                Inbound::Frame(Frame::Reply { result, .. }) => {
                    if from_hand {
                        guard
                            .client
                            .settle_reply_behind(id, &result, barrier.as_deref());
                    }
                    return result
                        .map_err(replied)?
                        .ok_or_else(|| error("hand omitted the tool result"));
                }
                Inbound::RawReply { result, .. } => {
                    let result = raw_to_remote_reply(result)?;
                    if from_hand {
                        guard
                            .client
                            .settle_reply_behind(id, &result, barrier.as_deref());
                    }
                    return result
                        .map_err(replied)?
                        .ok_or_else(|| error("hand omitted the tool result"));
                }
                Inbound::Frame(Frame::Update { update, .. }) => {
                    if let Some(ms) = update.get("await_ms").and_then(Value::as_u64) {
                        extend_deadline(
                            &mut deadline_at,
                            &guard.client,
                            Duration::from_millis(ms.min(MAX_AWAIT_EXTEND_MS)),
                        );
                    }
                }
                _ => return Err(error("unexpected operation reply")),
            }
        }
    });
    Ok((frame, (id, registered), reply))
}

fn recorded(operation: &RemoteOperation) -> Option<(String, String, Option<String>)> {
    match operation {
        RemoteOperation::Execute { context, .. }
        | RemoteOperation::Wait { context, .. }
        | RemoteOperation::Call { context, .. } => Some((
            context.session_id.clone(),
            context.call_id.clone(),
            context.turn_id.clone(),
        )),
        _ => None,
    }
}

impl Client {
    fn now(&self) -> nanocode_platform::Instant {
        self.uptime
            .as_ref()
            .map_or_else(nanocode_platform::now, Uptime::now)
    }

    fn deadline(&self, extra: Duration) -> Option<nanocode_platform::Instant> {
        self.operation_timeout
            .and_then(|timeout| self.now().checked_add(timeout.saturating_add(extra)))
    }

    async fn record(
        &self,
        id: u64,
        recorded: Option<&(String, String, Option<String>)>,
        barrier: Option<&dyn RemoteBarrier>,
    ) -> Result<(), CodeModeHostError> {
        let (Some(ledger), Some((session_id, call_id, turn_id))) = (&self.ledger, recorded) else {
            if let Some(barrier) = barrier {
                barrier.settle().await.map_err(|issue| {
                    CodeModeHostError::unsent(format!(
                        "the turn log was not saved: {issue}; the operation was not dispatched"
                    ))
                })?;
            }
            return Ok(());
        };
        let request = RemoteRequest {
            id,
            session_id: session_id.clone(),
            call_id: call_id.clone(),
            turn_id: turn_id.clone(),
        };
        let sent = match barrier {
            Some(barrier) => ledger.sent_after(request, barrier).await,
            None => ledger.sent(request).await,
        };
        sent.map_err(|issue| {
            CodeModeHostError::unsent(format!(
                "the request was not recorded: {issue}; the operation was not dispatched"
            ))
        })
    }

    fn settle_reply_behind(
        self: &Arc<Self>,
        id: u64,
        reply: &RemoteReply,
        barrier: Option<&dyn RemoteBarrier>,
    ) {
        let Some(ledger) = &self.ledger else {
            return;
        };
        let ride = barrier
            .and_then(|barrier| ledger.rider(id, reply).map(|carried| barrier.ride(carried)));
        let client = Arc::clone(self);
        let reply = reply.clone();
        nanocode_platform::spawn(async move { client.settle_reply(id, &reply, ride).await });
    }

    async fn settle_reply(
        &self,
        id: u64,
        reply: &RemoteReply,
        ride: Option<HostFuture<'static, bool>>,
    ) {
        let Some(ledger) = &self.ledger else {
            return;
        };
        let rode = match ride {
            Some(ride) => ride.await,
            None => false,
        };
        let recorded = if rode {
            ledger.rode();
            Ok(())
        } else {
            ledger.replied(id, reply).await
        };
        match recorded {
            Ok(()) if self.resumable => {
                self.unacked.update(|unacked| unacked.remove(&id));
                let _ = self.outgoing.send(Outgoing::frames(
                    vec![Frame::Ack { ids: vec![id] }],
                    RemoteDelivery::Immediate,
                ));
            }
            Ok(()) => {}
            Err(issue) => {
                nanocode_trace::error!(%issue, id, "remote reply not recorded; the hand keeps it");
            }
        }
    }

    fn orphan(
        self: &Arc<Self>,
        id: u64,
        waiter: &Waiter,
    ) -> Option<(Waiter, HostFuture<'static, ()>)> {
        if self.ledger.is_none() || !self.resumable {
            return None;
        }
        let (replies, receiver) = mpsc::unbounded_channel();
        let kept = Waiter {
            tracking: waiter.tracking,
            replies,
            written: Arc::clone(&waiter.written),
            confirmed: waiter.confirmed,
        };
        Some((kept, orphaned(Arc::downgrade(self), id, receiver)))
    }

    fn probe(
        self: &Arc<Self>,
        id: u64,
        pending: &mut Waiters,
        callbacks: &mut FuturesUnordered<HostFuture<'static, ()>>,
    ) -> Option<Frame> {
        if self.ledger.is_none()
            || !self.resumable
            || pending.contains_key(&id)
            || self.unacked.read(|unacked| unacked.contains_key(&id))
        {
            return None;
        }
        let mut ids: Vec<u64> = pending
            .iter()
            .filter(|(_, waiter)| waiter.written.load(Ordering::SeqCst))
            .map(|(id, _)| *id)
            .collect();
        ids.extend(
            self.unacked
                .read(|unacked| unacked.keys().copied().collect::<Vec<_>>()),
        );
        ids.push(id);
        ids.sort_unstable();
        ids.dedup();
        let (replies, receiver) = mpsc::unbounded_channel();
        pending.insert(
            id,
            Waiter {
                tracking: Tracking::Ordinary,
                replies,
                written: Arc::new(AtomicBool::new(true)),
                confirmed: false,
            },
        );
        callbacks.push(orphaned(Arc::downgrade(self), id, receiver));
        Some(Frame::Resume { pending: ids })
    }

    fn adoption(&self, session_id: &str, id: u64) -> Option<Adoption> {
        self.callbacks.try_update(|book| {
            book.active(id).then(|| {
                book.adoptions
                    .entry(session_id.to_owned())
                    .or_insert_with(|| Adoption::Awaited(Arc::default()))
                    .clone()
            })
        })
    }

    fn dispatch(
        &self,
        frame: (Frame, Option<String>),
        delivery: RemoteDelivery,
        waiter: Option<(u64, Waiter)>,
    ) -> Result<(), CodeModeHostError> {
        let confirmed = waiter.as_ref().is_some_and(|(_, waiter)| waiter.confirmed);
        let attachment = self.epoch();
        let admitted = if let Frame::Request { id, operation, .. } = &frame.0 {
            if confirmed
                && let Some(session) = scoped(operation)
                && self.attachments.read(|all| {
                    all.get(session)
                        .is_some_and(|old| !Arc::ptr_eq(&old.epoch, &attachment))
                })
            {
                return Err(error(HAND_RESTARTED));
            }
            self.register_work(*id, operation)?
        } else {
            None
        };
        let idle = match &frame.0 {
            Frame::Request { operation, .. } if !confirmed => {
                stops(operation).is_some_and(|session_id| {
                    self.callbacks.read(|book| {
                        !book
                            .origins
                            .keys()
                            .any(|(session, _)| session == session_id)
                            && !book.busy(Some(session_id))
                    })
                })
            }
            _ => false,
        };
        let epoch = match &frame.0 {
            Frame::Request { operation, .. } => match operation {
                RemoteOperation::RetireTurn { .. } => Some(attachment),
                RemoteOperation::Cancel { session_id } => {
                    let epoch = attachment;
                    self.close_origins(session_id, None, &epoch);
                    self.turns.update(|turns| turns.remove(session_id));
                    Some(epoch)
                }
                RemoteOperation::CancelTurn {
                    session_id,
                    turn_id,
                } => {
                    let epoch = self.epoch();
                    self.cancel_turn(session_id, turn_id.as_deref(), &epoch);
                    Some(epoch)
                }
                RemoteOperation::CancelCall {
                    session_id,
                    call_id,
                } => {
                    let epoch = self.epoch();
                    self.close_origins(session_id, Some(call_id), &epoch);
                    Some(epoch)
                }
                _ => admitted
                    .as_ref()
                    .filter(|_| {
                        !crate::sim::mutated(crate::sim::Mutation::StaleAdmissionDispatches)
                    })
                    .map(|admitted| Arc::clone(&admitted.epoch)),
            },
            _ => None,
        };
        let result = self
            .outgoing
            .send(Outgoing::Send {
                frames: vec![frame],
                delivery,
                waiters: waiter.into_iter().collect(),
                idle,
                epoch,
            })
            .map_err(error);
        if let Some(admitted) = admitted {
            admitted.sent.fire();
        }
        result
    }

    fn cancel_call(&self, session_id: String, call_id: String, epoch: Arc<Epoch>) {
        if !Arc::ptr_eq(&epoch, &self.epoch()) {
            return;
        }
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let frame = self.request_frame(
            id,
            RemoteOperation::CancelCall {
                session_id,
                call_id,
            },
        );
        let _ = self.outgoing.send(Outgoing::Send {
            frames: vec![(frame, None)],
            delivery: RemoteDelivery::Immediate,
            waiters: Vec::new(),
            idle: false,
            epoch: Some(epoch),
        });
    }

    fn receive_inbound(
        self: &Arc<Self>,
        inbound: Inbound,
        pending: &mut Waiters,
    ) -> Result<Option<HostFuture<'static, ()>>, CodeModeHostError> {
        match inbound {
            reply @ (Inbound::RawReply { id, .. } | Inbound::Frame(Frame::Reply { id, .. })) => {
                self.receive_reply(id, reply, pending);
                Ok(None)
            }
            Inbound::Frame(frame) => self.receive(frame, pending),
        }
    }

    fn finish_resumed(&self, id: u64, reply: &Inbound) {
        let epoch = self.epoch();
        let Some((session_id, call_id)) = self.take_recovery(id, &epoch) else {
            return;
        };
        let Some(origin) = Work::Resumed(call_id).completed(reply) else {
            return;
        };
        let carrying = matches!(
            reply,
            Inbound::Frame(Frame::Reply {
                result: Ok(Some(_)),
                ..
            }) | Inbound::RawReply {
                result: Ok(Some(_)),
                ..
            }
        );
        self.retire_origins(&session_id, Some(&origin), &epoch, carrying);
    }

    fn receive_reply(self: &Arc<Self>, id: u64, reply: Inbound, pending: &mut Waiters) {
        self.finish_resumed(id, &reply);
        let reply = if let Some(waiter) = pending.remove(&id) {
            if self.ledger.is_some() && self.resumable {
                self.unacked.update(|unacked| unacked.insert(id, ()));
            }
            match waiter.replies.send((reply, true)) {
                Ok(()) => return,
                Err(undelivered) => {
                    let (reply, _) = undelivered.0;
                    reply
                }
            }
        } else {
            reply
        };
        if self.unacked.read(|unacked| unacked.contains_key(&id)) {
            let result = match reply {
                Inbound::RawReply { result, .. } => raw_to_remote_reply(result),
                Inbound::Frame(Frame::Reply { result, .. }) => Ok(result),
                Inbound::Frame(_) => return,
            };
            if let Ok(result) = result.and_then(executed) {
                self.settle_reply_behind(id, &result, None);
            }
        }
    }

    fn receive(
        self: &Arc<Self>,
        frame: Frame,
        pending: &mut Waiters,
    ) -> Result<Option<HostFuture<'static, ()>>, CodeModeHostError> {
        match frame {
            Frame::Update { id, .. } => {
                if let Some(waiter) = pending.get(&id) {
                    let _ = waiter.replies.send((Inbound::Frame(frame), true));
                }
            }
            Frame::CallbackCancel { id } => {
                self.cancel_callback(id, false);
            }
            Frame::DetachedUpdate {
                session_id,
                origin_call_id,
                update,
            } => {
                let key = (session_id, origin_call_id);
                if let Some(observer) = self.callbacks.read(|book| {
                    book.origins
                        .get(&key)
                        .map(|state| Arc::clone(&state.observer))
                }) {
                    observer.deliver(update)?;
                }
            }
            Frame::DetachedComplete {
                session_id,
                origin_call_id,
            } => {
                let key = (session_id, origin_call_id);
                self.settle(key.0, key.1, None, None, &self.epoch());
            }
            Frame::Callback { .. } => {
                let Some(invocation) = self.admit(&frame)? else {
                    return Ok(None);
                };
                if let Frame::Callback {
                    id,
                    name,
                    input,
                    freeform,
                    context,
                    hand,
                } = frame
                {
                    return Ok(Some(
                        self.callback(id, name, input, freeform, context, hand, invocation),
                    ));
                }
            }
            _ => return Err(error("unexpected runner frame")),
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn callback(
        self: &Arc<Self>,
        id: u64,
        name: String,
        input: Value,
        freeform: bool,
        context: RemoteContext,
        hand: Option<String>,
        invocation: Invocation,
    ) -> HostFuture<'static, ()> {
        let Invocation {
            state,
            held,
            stop,
            input: charge,
            slot,
        } = invocation;
        let lease = self.hold_callback(&context.session_id, id, &state.observer);
        let local = state.tools.map(|tools| {
            (
                tools
                    .into_iter()
                    .find(|tool| tool.definition().name() == name),
                state.context,
            )
        });
        let adopter = Arc::downgrade(self);
        let hands = Option::clone(&self.hands.get());
        let durable = self.ledger.is_some();
        let delivery = if hand.is_some() {
            RemoteDelivery::Immediate
        } else {
            RemoteDelivery::Durable
        };
        let client = Arc::downgrade(self);
        let nested_call_id = context.call_id.clone();
        let mut callback = Dispatch::new(
            self.foreground
                .read(|sessions| sessions.get(&context.session_id).cloned()),
        );
        callback.unconfirmed = true;
        Box::pin(async move {
            let _lease = lease;
            let local = if let Some(local) = local {
                Some(local)
            } else {
                let waiting = adopted(&adopter, id, &context.session_id, &name);
                let Either::Right((local, _)) = select(pin!(stop.wait()), pin!(waiting)).await
                else {
                    return;
                };
                local
            };
            if stop.is_fired() || !client.upgrade().is_some_and(|client| client.active(id)) {
                return;
            }
            let execution = async move {
                if hand.is_none() && name == crate::embedded::COPY_HOST_TOOL {
                    let (_, mut authoritative) = local.ok_or_else(|| {
                        error("brain callback origin for cross-hand copy unavailable")
                    })?;
                    let hands = hands
                        .or_else(|| {
                            adopter
                                .upgrade()
                                .and_then(|client| Option::clone(&client.hands.get()))
                        })
                        .ok_or_else(|| error("this brain does not route cross-hand copy"))?;
                    let req = super::parse_copy_request(input)?;
                    authoritative.call_id = context.call_id;
                    let owned = authoritative.owned();
                    let output = hands
                        .copy(
                            req.from_hand.as_deref(),
                            &req.from_path,
                            req.to_hand.as_deref(),
                            &req.to_path,
                            owned.as_context().with_deferred_output(),
                        )
                        .await;
                    return Ok(output);
                }
                if let Some(hand) = hand {
                    let (_, mut authoritative) = local.ok_or_else(|| {
                        error(format!(
                            "brain callback origin for `{name}` on hand `{hand}` unavailable"
                        ))
                    })?;
                    let hands = hands
                        .or_else(|| {
                            adopter
                                .upgrade()
                                .and_then(|client| Option::clone(&client.hands.get()))
                        })
                        .ok_or_else(|| error("this brain does not route calls between hands"))?;
                    authoritative.call_id = context.call_id;
                    let owned = authoritative.owned();
                    let output = if durable {
                        hands
                            .call_once(
                                &hand,
                                &name,
                                input,
                                owned.as_context().with_deferred_output(),
                            )
                            .await
                    } else {
                        hands
                            .call(
                                &hand,
                                &name,
                                input,
                                owned.as_context().with_deferred_output(),
                            )
                            .await
                    };
                    return Ok(output);
                }
                let Some((Some(tool), mut authoritative)) = local else {
                    return Err(error(format!("brain callback tool `{name}` unavailable")));
                };
                authoritative.call_id = context.call_id;
                let owned = authoritative.owned();
                let input = if freeform {
                    Ok(ToolInput::Freeform(
                        input
                            .as_str()
                            .ok_or_else(|| error("freeform callback must be a string"))?
                            .into(),
                    ))
                } else {
                    nested_tool_input(&tool.definition(), &name, input)
                };
                let output = match input {
                    Ok(input) => tool
                        .execute(input, owned.as_context().with_deferred_output())
                        .await
                        .map_err(error)?,
                    Err(refused) => refused,
                };
                Ok(output)
            };
            let mut result = execution.await;
            drop((slot, charge));
            let Some(client) = client.upgrade().filter(|client| client.active(id)) else {
                return;
            };
            if let Ok(output) = &mut result {
                let receipts = output.take_receipts();
                if !receipts.is_empty()
                    && let Some(held) = held.upgrade()
                {
                    for receipt in &receipts {
                        receipt.carried_by(None);
                    }
                    held.update(|held| {
                        held.receipts.extend(
                            receipts
                                .iter()
                                .cloned()
                                .map(|r| (nested_call_id.clone(), r)),
                        )
                    });
                }
            }
            let frame = Frame::CallbackResult {
                id,
                result: result
                    .and_then(encode_output)
                    .map_err(|issue: CodeModeHostError| issue.to_string()),
            };
            let limit = client.reply_limit;
            match frame.encode(limit) {
                Ok(text) => {
                    callback.callback(&frame);
                    client.complete(id, frame, text.len(), delivery);
                }
                Err(issue) => {
                    if let Some((fitted, text)) = fit_images(&frame, limit) {
                        callback.callback(&fitted);
                        client.complete(id, fitted, text.len(), delivery);
                    } else {
                        let failure = Frame::CallbackResult {
                            id,
                            result: encode_output(ToolOutput::outcome_unknown(format!(
                                "{issue}; the brain callback's result was not sent"
                            )))
                            .map_err(|issue| issue.to_string()),
                        };
                        match failure.encode(limit) {
                            Ok(text) => client.complete(id, failure, text.len(), delivery),
                            Err(_) => client.cancel_callback(id, true),
                        }
                    }
                }
            }
        })
    }

    const fn confirms_refusal(&self, issue: &CodeModeHostError) -> bool {
        self.resumable && !self.settles && issue.is_unsent()
    }

    fn resume_frame(&self, pending: &mut Waiters) -> Frame {
        let mut ids = Vec::with_capacity(pending.len());
        for (&id, waiter) in pending {
            if waiter.written.load(Ordering::SeqCst) {
                if self.resumable && !self.settles && waiter.tracking == Tracking::Guarded {
                    waiter.tracking = Tracking::Resumed;
                }
                ids.push(id);
            }
        }
        ids.extend(
            self.unacked
                .read(|unacked| unacked.keys().copied().collect::<Vec<_>>()),
        );
        ids.sort_unstable();
        Frame::Resume { pending: ids }
    }

    fn clear_callbacks(&self) {
        self.callbacks.set(Callbacks::default());
    }

    fn terminate(&self, message: &str, pending: &mut Waiters) {
        self.clear_callbacks();
        fail_pending(
            pending,
            &format!(
                "{message}; the dispatched operation has an unknown outcome and was not retried"
            ),
            &format!("{message}; the operation was not dispatched"),
        );
    }

    fn refuse(ids: &[u64], message: &str, pending: &mut Waiters) {
        let refused = format!("{message}; the operation was not dispatched");
        for (id, waiter) in ids
            .iter()
            .filter_map(|id| pending.remove(id).map(|waiter| (*id, waiter)))
        {
            let _ = waiter.replies.send((
                Inbound::RawReply {
                    id,
                    resume_absent: false,
                    result: Err(refused.clone()),
                },
                false,
            ));
        }
    }

    fn discard_post_cell(&self, session: Option<&str>, received: &ReceivedCalls) {
        let Some(session) = session else { return };
        if crate::sim::mutated(crate::sim::Mutation::BindsPostCell) {
            return;
        }
        for id in &received.post_cell {
            let key = (session.to_owned(), origin(id).to_owned());
            if let Some(held) = self.callbacks.read(|book| book.receipts.get(&key).cloned()) {
                held.update(|state| state.receipts.retain(|(nested, _)| nested != id));
            }
        }
    }

    fn mark_truncated(&self, session_id: &str, origin: &str) {
        let key = (session_id.to_owned(), origin.to_owned());
        if let Some(held) = self.callbacks.read(|book| book.receipts.get(&key).cloned()) {
            held.update(|held| held.truncated = true);
        }
    }

    fn settle(
        &self,
        session_id: String,
        origin: String,
        carrier: Option<(&str, Option<&str>)>,
        execution: Option<&CodeModeExecution>,
        epoch: &Arc<Epoch>,
    ) {
        let held = self.close_origins(&session_id, Some(&origin), epoch);
        if let (Some(held), Some((call_id, turn_id)), Some(execution)) = (held, carrier, execution)
        {
            let state = held.update(std::mem::take);
            if execution.success && !execution.truncated && !state.truncated {
                for (_, receipt) in state.receipts {
                    receipt.carried_by_in_turn(call_id, turn_id);
                }
            }
        }
    }

    fn local_tools_key(&self, definitions: &[ToolDefinition]) -> Option<String> {
        let known = self.local_tools_keyed.read(|keyed| {
            keyed
                .as_ref()
                .filter(|(known, _)| known.as_slice() == definitions)
                .map(|(_, key)| key.clone())
        });
        if known.is_some() {
            return known;
        }
        let key = local_tools_key(definitions)?;
        self.local_tools_keyed
            .set(Some((definitions.to_vec(), key.clone())));
        Some(key)
    }

    fn elide_local_tools(
        &self,
        operation: RemoteOperation,
    ) -> (RemoteOperation, Option<RemoteOperation>) {
        let RemoteOperation::Execute {
            source,
            context,
            local_tools,
            local_tools_key: None,
            hand,
            selected_tools,
        } = operation
        else {
            return (operation, None);
        };
        let key = if self.caches_local_tools && !local_tools.is_empty() {
            self.local_tools_key(&local_tools)
        } else {
            None
        };
        let Some(key) = key else {
            return (
                RemoteOperation::Execute {
                    source,
                    context,
                    local_tools,
                    local_tools_key: None,
                    hand,
                    selected_tools,
                },
                None,
            );
        };
        (
            RemoteOperation::Execute {
                source: source.clone(),
                context: context.clone(),
                local_tools: Vec::new(),
                local_tools_key: Some(key.clone()),
                hand: hand.clone(),
                selected_tools: selected_tools.clone(),
            },
            Some(RemoteOperation::Execute {
                source,
                context,
                local_tools,
                local_tools_key: Some(key),
                hand,
                selected_tools,
            }),
        )
    }

    fn binding(&self, operation: &RemoteOperation) -> Option<Arc<Binding>> {
        let session = match operation {
            RemoteOperation::Execute { context, .. }
            | RemoteOperation::Call { context, .. }
            | RemoteOperation::Wait { context, .. } => &context.session_id,
            _ => return None,
        };
        self.foreground
            .read(|sessions| sessions.get(session).cloned())
    }

    fn request_frame(&self, id: u64, operation: RemoteOperation) -> Frame {
        let operation = match (self.binding(&operation), scoped(&operation)) {
            (Some(binding), Some(session_id)) => RemoteOperation::Guarded {
                session_id: session_id.to_owned(),
                incarnation: binding.incarnation.clone(),
                operation: Box::new(operation),
            },
            _ => operation,
        };
        Frame::Request {
            id,
            operation,
            max_frame_bytes: self.max_frame_bytes,
            resumable: self.resumable,
            extend_yield: self.operation_timeout.is_some(),
        }
    }

    fn not_dispatched(&self) -> Result<(), CodeModeHostError> {
        match self.failure.borrow().clone() {
            Some(failure) => Err(error(format!(
                "{failure}; the operation was not dispatched"
            ))),
            None => Ok(()),
        }
    }
}

fn fail_pending(pending: &mut Waiters, uncertain: &str, unsent: &str) {
    let mut ended: Vec<(u64, Waiter)> = pending.drain().collect();
    ended.sort_unstable_by_key(|(id, _)| *id);
    for (id, waiter) in ended {
        let result = if waiter.written.load(Ordering::SeqCst) {
            uncertain
        } else {
            unsent
        };
        let _ = waiter.replies.send((
            Inbound::RawReply {
                id,
                resume_absent: false,
                result: Err(result.to_owned()),
            },
            false,
        ));
    }
}

fn drain_outgoing(frames: &mut mpsc::UnboundedReceiver<Outgoing>, pending: &mut Waiters) {
    while let Ok(next) = frames.try_recv() {
        match next {
            Outgoing::Send { waiters, .. } => pending.extend(waiters),
            Outgoing::Forget(id) => {
                pending.remove(&id);
            }
            Outgoing::Probe(_) | Outgoing::Boundary(_) => {}
        }
    }
}

struct Driver {
    client: Weak<Client>,
    frames: mpsc::UnboundedReceiver<Outgoing>,
}

impl Drop for Driver {
    fn drop(&mut self) {
        if let Some(client) = self.client.upgrade()
            && client.failure.borrow().is_none()
        {
            client.failure.send_replace(Some(LOCAL_CLOSED.into()));
            client.clear_callbacks();
        }
    }
}

async fn drive(
    mut driver: Driver,
    link: impl RemoteLink,
    mut runtime: Option<String>,
    first: Frame,
    mut stopped: oneshot::Receiver<()>,
    mut pending: Waiters,
) -> String {
    let client = &driver.client;
    let frames = &mut driver.frames;
    let mut callbacks = FuturesUnordered::new();
    let mut recorders = FuturesUnordered::new();
    let mut acks = Vec::new();
    let mut ack_due = None;
    let mut dispatched: HashMap<u64, (String, Work)> = HashMap::new();
    let mut controls: HashSet<u64> = HashSet::new();
    let mut boundaries: HashMap<String, Vec<Frame>> = HashMap::new();
    let mut quieted: HashSet<String> = HashSet::new();
    let mut cancelling: HashMap<u64, String> = HashMap::new();
    let result = {
        let limit = link.max_frame_bytes().unwrap_or(usize::MAX);
        enum Receiving<'a> {
            Raw(HostFuture<'a, Result<Vec<String>, CodeModeHostError>>),
            Frames(HostFuture<'a, Result<Vec<Frame>, CodeModeHostError>>),
        }
        let mut receiving = match link.receive_raw() {
            Some(fut) => Receiving::Raw(fut),
            None => Receiving::Frames(link.receive()),
        };
        let mut resuming = Some(link.send(vec![first], RemoteDelivery::Immediate));
        let mut sending: Option<Sending<'_>> = None;
        let result = poll_fn(|cx| {
            loop {
                if stopped.poll_unpin(cx).is_ready() {
                    return Poll::Ready(Ok(()));
                }
                let mut progressed = false;
                if let Some(resume) = resuming.as_mut() {
                    if let Poll::Ready(result) = resume.as_mut().poll(cx) {
                        result?;
                        resuming = None;
                        progressed = true;
                    }
                } else if let Some((send, ids, settled)) = sending.as_mut() {
                    match send.as_mut().poll(cx) {
                        Poll::Ready(Ok(())) => {
                            mark_written(&pending, ids);
                            answer(settled, &mut pending);
                            sending = None;
                            progressed = true;
                        }
                        Poll::Ready(Err(issue))
                            if !issue.refused_requests().is_empty()
                                && issue.refused_requests().iter().all(|id| ids.contains(id)) =>
                        {
                            let refused = issue.refused_requests();
                            let sent: Vec<u64> = ids
                                .iter()
                                .copied()
                                .filter(|id| !refused.contains(id))
                                .collect();
                            mark_written(&pending, &sent);
                            Client::refuse(refused, issue.message(), &mut pending);
                            for id in refused {
                                dispatched.remove(id);
                            }
                            settled.retain(|id| !refused.contains(id));
                            answer(settled, &mut pending);
                            sending = None;
                            progressed = true;
                        }
                        Poll::Ready(Err(issue)) => {
                            if !issue.is_unsent() {
                                mark_written(&pending, ids);
                            }
                            sending = None;
                            return Poll::Ready(Err(issue));
                        }
                        Poll::Pending => {}
                    }
                }
                let polled = match &mut receiving {
                    Receiving::Raw(fut) => match fut.as_mut().poll(cx) {
                        Poll::Ready(Ok(texts)) => {
                            let mut items = Vec::with_capacity(texts.len());
                            for text in texts {
                                match decode_inbound(&text, limit) {
                                    Ok(item) => items.push(item),
                                    Err(issue) => return Poll::Ready(Err(issue)),
                                }
                            }
                            Poll::Ready(Ok(items))
                        }
                        Poll::Ready(Err(issue)) => Poll::Ready(Err(issue)),
                        Poll::Pending => Poll::Pending,
                    },
                    Receiving::Frames(fut) => match fut.as_mut().poll(cx) {
                        Poll::Ready(Ok(frames)) => {
                            Poll::Ready(Ok(frames.into_iter().map(Inbound::Frame).collect()))
                        }
                        Poll::Ready(Err(issue)) => Poll::Ready(Err(issue)),
                        Poll::Pending => Poll::Pending,
                    },
                };
                match polled {
                    Poll::Ready(Ok(received)) => {
                        let Some(client) = client.upgrade() else {
                            return Poll::Ready(Ok(()));
                        };
                        for mut inbound in received {
                            if let Inbound::Frame(Frame::Catalog {
                                runtime_id,
                                resumable,
                                ..
                            }) = inbound
                            {
                                let Some(runtime_id) =
                                    runtime_id.filter(|_| resumable && client.resumable)
                                else {
                                    return Poll::Ready(Err(error(HAND_RESTARTED)));
                                };
                                if runtime.as_ref() != Some(&runtime_id) {
                                    if let Some((_, ids, _)) = sending.take() {
                                        mark_written(&pending, &ids);
                                    }
                                    callbacks = FuturesUnordered::new();
                                    recorders = FuturesUnordered::new();
                                    acks.clear();
                                    ack_due = None;
                                    dispatched.clear();
                                    controls.clear();
                                    boundaries.clear();
                                    quieted.clear();
                                    cancelling.clear();
                                    client.clear_callbacks();
                                    client.unacked.set(nanocode_sync::Map::new());
                                    drain_outgoing(frames, &mut pending);
                                    fail_pending(&mut pending, HAND_RESTARTED, RESTART_UNSENT);
                                    runtime = Some(runtime_id);
                                }
                                resuming = Some(link.send(
                                    vec![client.resume_frame(&mut pending)],
                                    RemoteDelivery::Immediate,
                                ));
                                continue;
                            }
                            check_refusal(&mut inbound, &pending, resuming.is_some());
                            let reply_meta = match &inbound {
                                Inbound::Frame(Frame::Reply { id, result }) => {
                                    Some((*id, result.is_ok()))
                                }
                                Inbound::RawReply { id, result, .. } => Some((*id, result.is_ok())),
                                _ => None,
                            };
                            if let Some((id, ok)) = reply_meta {
                                if let Some(session) = cancelling.remove(&id)
                                    && ok
                                {
                                    quieted.insert(session);
                                }
                                if let Some((session, _)) = dispatched.get(&id) {
                                    client.attachments.try_update(|all| {
                                        all.get_mut(session)?.dispatched.remove(&id)
                                    });
                                }
                                if let Some((session, work)) = dispatched.remove(&id)
                                    && let Some(origin) = work.completed(&inbound)
                                {
                                    client.retire_origins(
                                        &session,
                                        Some(&origin),
                                        &client.epoch(),
                                        true,
                                    );
                                }
                                let control = controls.remove(&id);
                                let unawaited = control || !pending.contains_key(&id);
                                let recorded = client.ledger.is_some() && !control;
                                if client.resumable && !recorded && (!client.settles || unawaited) {
                                    acks.push(id);
                                }
                            }
                            match client.receive_inbound(inbound, &mut pending) {
                                Ok(Some(callback)) => callbacks.push(callback),
                                Ok(None) => {}
                                Err(issue) => return Poll::Ready(Err(issue)),
                            }
                        }
                        link.changed();
                        receiving = match link.receive_raw() {
                            Some(fut) => Receiving::Raw(fut),
                            None => Receiving::Frames(link.receive()),
                        };
                        progressed = true;
                    }
                    Poll::Ready(Err(issue)) => return Poll::Ready(Err(issue)),
                    Poll::Pending => {}
                }
                if resuming.is_none() && sending.is_none() {
                    let mut batch = Vec::new();
                    let mut settled = Vec::new();
                    let mut delivery = RemoteDelivery::Immediate;
                    while let Poll::Ready(next) = frames.poll_recv(cx) {
                        match next {
                            None => return Poll::Ready(Ok(())),
                            Some(Outgoing::Send {
                                frames,
                                delivery: mut needs,
                                waiters,
                                idle,
                                epoch,
                            }) => {
                                if let Some(epoch) = epoch
                                    && client
                                        .upgrade()
                                        .is_none_or(|client| !Arc::ptr_eq(&epoch, &client.epoch()))
                                {
                                    if frames.iter().any(|(frame, _)| {
                                        matches!(frame, Frame::Request { operation, .. } if works(operation).is_some())
                                    }) {
                                        let mut unsent = waiters.into_iter().collect();
                                        fail_pending(&mut unsent, HAND_RESTARTED, RESTART_UNSENT);
                                        continue;
                                    }
                                    let ids: Vec<u64> = waiters.iter().map(|(id, _)| *id).collect();
                                    pending.extend(waiters);
                                    Client::refuse(&ids, HAND_RESTARTED, &mut pending);
                                    continue;
                                }
                                let mut skipped = Vec::new();
                                let frames =
                                    quiet(&mut quieted, &mut cancelling, frames, &mut skipped);
                                let frames = release(&mut boundaries, frames);
                                for (frame, _) in &frames {
                                    let Frame::Request { id, operation, .. } = frame else {
                                        continue;
                                    };
                                    let work = works(operation);
                                    if work.is_none() {
                                        controls.insert(*id);
                                    }
                                    if let Some((session, work)) = work {
                                        dispatched.insert(*id, (session.to_owned(), work));
                                    } else if let Some(session) = stops(operation)
                                        && idle
                                        && waiters.iter().any(|(waiting, _)| waiting == id)
                                        && !dispatched
                                            .values()
                                            .any(|(working, _)| working == session)
                                    {
                                        needs = RemoteDelivery::Immediate;
                                        settled.push(*id);
                                    }
                                }
                                pending.extend(waiters);
                                answer(&skipped, &mut pending);
                                if needs == RemoteDelivery::Durable {
                                    delivery = needs;
                                }
                                batch.extend(frames);
                            }
                            Some(Outgoing::Forget(id)) => {
                                if let Some(waiter) = pending.remove(&id)
                                    && let Some(client) = client.upgrade()
                                    && let Some((kept, recorder)) = client.orphan(id, &waiter)
                                {
                                    pending.insert(id, kept);
                                    recorders.push(recorder);
                                }
                            }
                            Some(Outgoing::Probe(request)) => {
                                if let Some(client) = client.upgrade()
                                    && let Some(resume) =
                                        client.probe(request, &mut pending, &mut recorders)
                                {
                                    batch.push((resume, None));
                                }
                            }
                            Some(Outgoing::Boundary(frame)) => hold(&mut boundaries, frame),
                        }
                    }
                    if !acks.is_empty() {
                        let due = ack_due
                            .get_or_insert_with(|| Box::pin(nanocode_platform::sleep(ACK_DELAY)));
                        if !batch.is_empty() || due.as_mut().poll(cx).is_ready() {
                            ack_due = None;
                            batch.insert(
                                0,
                                (
                                    Frame::Ack {
                                        ids: std::mem::take(&mut acks),
                                    },
                                    None,
                                ),
                            );
                        }
                    }
                    if !batch.is_empty() {
                        let ids = batch
                            .iter()
                            .filter_map(|(frame, _)| match frame {
                                Frame::Request { id, .. } => Some(*id),
                                _ => None,
                            })
                            .collect();
                        sending = Some((link.send_encoded(batch, delivery), ids, settled));
                        continue;
                    }
                    if let Some(send) = client
                        .upgrade()
                        .and_then(|client| client.next_callback(&link))
                    {
                        sending = Some((send, Vec::new(), Vec::new()));
                        continue;
                    }
                }
                while let Poll::Ready(Some(())) = recorders.poll_next_unpin(cx) {
                    progressed = true;
                }
                while client
                    .upgrade()
                    .is_some_and(|client| client.delivery_available())
                    && let Poll::Ready(Some(())) = callbacks.poll_next_unpin(cx)
                {
                    link.changed();
                    progressed = true;
                }
                if !progressed {
                    return Poll::Pending;
                }
            }
        })
        .await;
        if let Some((_, ids, _)) = sending.take() {
            mark_written(&pending, &ids);
        }
        result
    };
    drop(callbacks);
    drop(recorders);
    let message = result.map_or_else(|issue| issue.to_string(), |()| LOCAL_CLOSED.to_owned());
    let client = client.upgrade();
    if let Some(client) = &client {
        client.failure.send_replace(Some(message.clone()));
    }
    frames.close();
    drain_outgoing(frames, &mut pending);
    if let Some(client) = client {
        client.terminate(&message, &mut pending);
    }
    link.close(&message).await;
    message
}

struct Pending {
    client: Arc<Client>,
    id: u64,
    session_id: Option<String>,
    origin: Option<String>,
    epoch: Arc<Epoch>,
    complete: bool,
}

impl Drop for Pending {
    fn drop(&mut self) {
        let _ = self.client.outgoing.send(Outgoing::Forget(self.id));
        if !self.complete
            && Arc::ptr_eq(&self.epoch, &self.client.epoch())
            && let Some(session_id) = self.session_id.take()
        {
            if let Some(origin) = self.origin.take() {
                self.client
                    .close_origins(&session_id, Some(&origin), &self.epoch);
            }
            self.client.cancel_turn(&session_id, None, &self.epoch);
            let id = self.client.next.fetch_add(1, Ordering::Relaxed);
            let _ = self.client.outgoing.send(Outgoing::Send {
                frames: vec![(
                    self.client.request_frame(
                        id,
                        RemoteOperation::CancelTurn {
                            session_id,
                            turn_id: None,
                        },
                    ),
                    None,
                )],
                delivery: RemoteDelivery::Immediate,
                idle: false,
                waiters: Vec::new(),
                epoch: Some(Arc::clone(&self.epoch)),
            });
        }
    }
}

impl RemoteClient {
    async fn retire(&self, session: &str, end: bool) -> Result<(), CodeModeHostError> {
        let epoch = self.client.epoch();
        let snapshot = self.client.attachments.modify(|all| {
            let Some(attachment) = all.get_mut(session) else {
                return Ok(None);
            };
            if !Arc::ptr_eq(&attachment.epoch, &epoch) {
                return Err(error(HAND_RESTARTED));
            }
            if attachment.sealed {
                return Err(error(format!(
                    "hand retirement for {session} is unconfirmed; not retried"
                )));
            }
            attachment.sealed = true;
            Ok(Some(attachment.clone()))
        })?;
        let Some(snapshot) = snapshot else {
            return Ok(());
        };
        let mut turns = std::collections::BTreeSet::new();
        for origin in snapshot.dispatched.values().chain(snapshot.last.iter()) {
            origin.sent.wait().await;
            turns.insert(origin.turn.clone());
        }
        for turn_id in turns {
            let retire = RemoteOperation::RetireTurn {
                session_id: session.into(),
                turn_id: turn_id.clone(),
            };
            self.requested(retire, Vec::new(), None, None, true)
                .await
                .map_err(|cause| error(format!("{session}/{turn_id:?}: {cause}")))?;
        }
        let callbacks = self.client.attachments.read(|all| {
            all.get(session)
                .map(|a| a.callbacks.clone())
                .unwrap_or_default()
        });
        for work in callbacks.values() {
            if end || !work.observer.attached.load(Ordering::Acquire) {
                work.finished.wait().await;
            }
        }
        if !Arc::ptr_eq(&self.client.epoch(), &epoch) || self.ended() {
            return Err(error(HAND_RESTARTED));
        }
        if self.client.foreground.read(|bindings| {
            bindings
                .get(session)
                .is_some_and(|binding| binding.lost.load(Ordering::Acquire))
        }) {
            return Err(error("hand foreground continuity lost"));
        }
        if !end {
            self.client.attachments.try_update(|all| {
                let a = all.get_mut(session)?;
                a.sealed = false;
                a.last = None;
                a.dispatched.clear();
                Some(())
            });
        }
        Ok(())
    }

    async fn requested(
        &self,
        mut operation: RemoteOperation,
        tools: Vec<Arc<dyn Tool>>,
        mut observer: Option<&mut dyn CodeModeObserver>,
        barrier: Option<&dyn RemoteBarrier>,
        confirmed: bool,
    ) -> Result<Option<CodeModeExecution>, CodeModeHostError> {
        let client = &self.client;
        client.not_dispatched()?;
        if client.operation_timeout.is_some()
            && crate::sim::mutated(crate::sim::Mutation::ForceRemote10sYield)
        {
            match &mut operation {
                RemoteOperation::Execute { source, .. } => {
                    if let Cow::Owned(named) = source_yielding(source, DEFAULT_YIELD) {
                        *source = named;
                    }
                }
                RemoteOperation::Wait { input, .. } => {
                    if let Cow::Owned(named) = wait_yielding(input, DEFAULT_YIELD) {
                        *input = named;
                    }
                }
                _ => {}
            }
        }
        let mut dispatch = Dispatch::new(client.binding(&operation));
        let executed = match &operation {
            RemoteOperation::Execute { context, .. } => Some(context.clone()),
            _ => None,
        };
        let origin_call_id = executed.as_ref().map(|context| context.call_id.clone());
        let carrier = match &operation {
            RemoteOperation::Execute { context, .. } | RemoteOperation::Wait { context, .. } => {
                Some((context.call_id.clone(), context.turn_id.clone()))
            }
            _ => None,
        };
        let session_id = match &operation {
            RemoteOperation::Execute { context, .. } | RemoteOperation::Wait { context, .. } => {
                Some(context.session_id.clone())
            }
            _ => None,
        };
        let (requested, default_yield) = requested_yield(&operation);
        let delivery = delivery(&operation);
        let recorded = recorded(&operation);
        let (operation, mut full) = if dispatch.binding.is_some() {
            (operation, None)
        } else {
            client.elide_local_tools(operation)
        };
        let id = client.next.fetch_add(1, Ordering::Relaxed);
        let frame = client.request_frame(id, operation);
        let text = fits(&frame, client.max_frame_bytes).map_err(|issue| {
            dispatch.refused(format!("{issue}; the operation was not dispatched"))
        })?;
        client.record(id, recorded.as_ref(), barrier).await?;
        let epoch = client.epoch();
        if let Some(context) = executed {
            let generation = client
                .turns
                .read(|turns| turns.get(&context.session_id).copied())
                .unwrap_or(0);
            let key = (context.session_id.clone(), context.call_id.clone());
            let state = CallbackState {
                tools: Some(tools),
                context,
                generation,
                observer: Arc::default(),
                admitted: false,
            };
            client.callbacks.modify(|book| {
                if !Arc::ptr_eq(&book.epoch, &epoch) {
                    return Err(dispatch.refused(RESTART_UNSENT));
                }
                if book.receipts.contains_key(&key) {
                    return Err(dispatch.refused("callback origin is already active"));
                }
                book.origins.insert(key.clone(), state.clone());
                book.receipts.entry(key.clone()).or_default();
                Ok(())
            })?;
        }
        let (mut registered, mut replies) = waiter(Some(&frame));
        registered.confirmed = confirmed;
        let mut guard = Pending {
            client: Arc::clone(client),
            id,
            session_id: session_id.clone(),
            origin: origin_call_id.clone(),
            epoch: epoch.clone(),
            complete: false,
        };
        dispatch.send(client, (frame, text), delivery, (id, registered))?;
        let elapsed =
            "remote operation deadline elapsed; outcome unknown; cancellation requested; no retry";
        let mut deadline_at = client.deadline(requested);
        let mut timed_out = false;
        let result: Result<Option<CodeModeExecution>, CodeModeHostError> = async {
            let mut received = ReceivedCalls::default();
            let mut undelivered = None;
            loop {
                let next = match recv_within(&mut replies, deadline_at, client, elapsed).await {
                    Ok(next) => next,
                    Err(issue) => {
                        timed_out = true;
                        return Err(issue);
                    }
                };
                let Some((inbound, from_hand)) = next else {
                    break;
                };
                let frame = match inbound {
                    Inbound::Frame(frame) => frame,
                    Inbound::RawReply { id, result, .. } => Frame::Reply {
                        id,
                        result: raw_to_remote_reply(result)?,
                    },
                };
                match frame {
                    Frame::Reply {
                        result: Err(message),
                        ..
                    } if message == LOCAL_TOOLS_UNKNOWN && full.is_some() => {
                        let Some(operation) = full.take() else {
                            continue;
                        };
                        if from_hand && client.ledger.is_some() {
                            let _ = client.outgoing.send(Outgoing::frames(
                                vec![Frame::Ack {
                                    ids: vec![guard.id],
                                }],
                                RemoteDelivery::Immediate,
                            ));
                        }
                        let id = client.next.fetch_add(1, Ordering::Relaxed);
                        let frame = client.request_frame(id, operation);
                        let text = fits(&frame, client.max_frame_bytes).map_err(|issue| {
                            error(format!("{issue}; the operation was not dispatched"))
                        })?;
                        client.record(id, recorded.as_ref(), barrier).await?;
                        let registered;
                        (registered, replies) = waiter(Some(&frame));
                        guard.id = id;
                        dispatch.send(client, (frame, text), delivery, (id, registered))?;
                    }
                    Frame::Reply { result, .. } => {
                        let result = match result {
                            Ok(Some(mut value)) => {
                                received.execution(&mut value)?;
                                client.discard_post_cell(session_id.as_deref(), &received);
                                Ok(Some(value))
                            }
                            other => other,
                        };
                        if from_hand {
                            client.settle_reply_behind(guard.id, &result, barrier);
                        }
                        let result = result.map_err(replied)?;
                        if let Some(issue) = undelivered {
                            return Err(issue);
                        }
                        return result
                            .map(|value| {
                                serde_json::from_value::<CodeModeExecution>(value).map_err(error)
                            })
                            .transpose();
                    }
                    Frame::Update { update, .. } => {
                        if let Some(ms) = update.get("await_ms").and_then(Value::as_u64) {
                            extend_deadline(
                                &mut deadline_at,
                                client,
                                Duration::from_millis(ms.min(MAX_AWAIT_EXTEND_MS)),
                            );
                            continue;
                        }
                        if default_yield && let Some(ms) = fallback_bash_extend_ms(&update) {
                            extend_deadline(&mut deadline_at, client, Duration::from_millis(ms));
                        }
                        if undelivered.is_none()
                            && let Err(issue) = received.deliver(observer.as_deref_mut(), update)
                        {
                            undelivered = Some(issue);
                        }
                    }
                    _ => return Err(error("unexpected operation reply")),
                }
            }
            Err(error(
                "remote reply channel closed; operation outcome unknown",
            ))
        }
        .await;
        guard.complete = true;
        if matches!(result, Ok(Some(_)))
            || result
                .as_ref()
                .is_err_and(|issue| client.confirms_refusal(issue))
        {
            dispatch.unconfirmed = false;
        }
        if !Arc::ptr_eq(&epoch, &client.epoch()) {
            return result;
        }
        if let (Some(session), Ok(Some(execution))) = (&session_id, &result)
            && let Some(cell) = execution.cell.as_ref().filter(|cell| cell.running)
        {
            let generation = client
                .turns
                .read(|turns| turns.get(session).copied())
                .unwrap_or(0);
            let key = (session.clone(), cell.origin_call_id.clone());
            client.callbacks.update(|callbacks| {
                if let Some(state) = callbacks.origins.get_mut(&key) {
                    state.generation = generation;
                }
            });
        }
        if let Some(session_id) = session_id {
            if let Ok(Some(execution)) = &result
                && execution.truncated
                && let Some(cell) = &execution.cell
                && cell.running
            {
                client.mark_truncated(&session_id, &cell.origin_call_id);
            }
            let completed = match &result {
                Ok(Some(execution)) => match &execution.cell {
                    Some(cell) if cell.running => None,
                    Some(cell) => Some(cell.origin_call_id.clone()),
                    None => origin_call_id,
                },
                Err(_) => origin_call_id,
                Ok(None) => origin_call_id,
            };
            if let Some(origin) = completed {
                let (carrier, execution) = match (&result, &carrier) {
                    (Ok(Some(execution)), Some((call, turn))) => {
                        (Some((call.as_str(), turn.as_deref())), Some(execution))
                    }
                    _ => (None, None),
                };
                client.settle(
                    session_id.clone(),
                    origin.clone(),
                    carrier,
                    execution,
                    &epoch,
                );
                if timed_out {
                    client.cancel_call(session_id, origin, epoch);
                }
            }
        }
        result
    }

    async fn called(
        &self,
        operation: RemoteOperation,
        barrier: Option<Arc<dyn RemoteBarrier>>,
    ) -> Result<Value, CodeModeHostError> {
        let client = &self.client;
        let id = client.next.fetch_add(1, Ordering::Relaxed);
        let recorded = recorded(&operation);
        let mut dispatch = Dispatch::new(client.binding(&operation));
        let tracking = match &operation {
            RemoteOperation::Foreground {
                session_id, action, ..
            } => Some((session_id.clone(), *action)),
            _ => None,
        };
        let (frame, registered, reply) = prepare_call(client, id, operation, barrier.clone())?;
        client
            .record(id, recorded.as_ref(), barrier.as_deref())
            .await?;
        dispatch.send(client, frame, RemoteDelivery::Immediate, registered)?;
        let reply = reply.await;
        if let Some((session, ForegroundAction::Drain)) = &tracking
            && let Some(binding) = client
                .foreground
                .read(|sessions| sessions.get(session).cloned())
        {
            binding.join().await;
        }
        dispatch.unconfirmed = reply
            .as_ref()
            .is_err_and(|issue| !client.confirms_refusal(issue));
        let reply = reply?;
        if let Some((session, action)) = tracking {
            let incarnation = reply["incarnation"]
                .as_str()
                .filter(|id| !id.is_empty())
                .ok_or_else(|| error("missing hand foreground incarnation"))?;
            if action == ForegroundAction::Open {
                let binding = Arc::new(Binding {
                    incarnation: incarnation.to_owned(),
                    lost: AtomicBool::new(false),
                    active: AtomicU64::new(0),
                    changed: nanocode_sync::Notify::default(),
                });
                client.foreground.modify(|sessions| {
                    if sessions.contains_key(&session) {
                        return Err(error("duplicate foreground binding"));
                    }
                    sessions.insert(session.clone(), Arc::clone(&binding));
                    Ok(())
                })?;
            } else if !client.foreground.read(|sessions| {
                sessions.get(&session).is_some_and(|binding| {
                    binding.incarnation == incarnation && !binding.lost.load(Ordering::Acquire)
                })
            }) {
                return Err(error("hand foreground continuity lost"));
            }
        }
        Ok(reply)
    }
}

impl RemoteTransport for RemoteClient {
    fn supports_tool_selection(&self) -> bool {
        self.client.tool_selection
    }
    fn ended(&self) -> bool {
        self.client.failure.borrow().is_some()
    }
    fn adopt(&self, context: &RemoteContext, tools: Vec<Arc<dyn Tool>>) {
        let held = Adoption::Held {
            tools,
            context: RemoteContext {
                history: Arc::default(),
                ..context.clone()
            },
        };
        let previous = self.client.callbacks.update(|book| {
            book.adoptions
                .insert(context.session_id.clone(), held.clone())
        });
        if let Some(Adoption::Awaited(signal)) = previous {
            signal.fire();
        }
    }
    fn delivered(&self, context: &RemoteContext, execution: &CodeModeExecution) {
        let origin = match &execution.cell {
            Some(cell) if cell.running => return,
            Some(cell) => cell.origin_call_id.clone(),
            None => context.call_id.clone(),
        };
        self.client.settle(
            context.session_id.clone(),
            origin,
            Some((&context.call_id, context.turn_id.as_deref())),
            Some(execution),
            &self.client.epoch(),
        );
    }
    fn request<'a>(
        &'a self,
        operation: RemoteOperation,
        tools: Vec<Arc<dyn Tool>>,
        observer: Option<&'a mut dyn CodeModeObserver>,
    ) -> HostFuture<'a, Result<Option<CodeModeExecution>, CodeModeHostError>> {
        let confirmed = matches!(operation, RemoteOperation::RetireTurn { .. });
        Box::pin(self.requested(operation, tools, observer, None, confirmed))
    }

    fn retire_turn<'a>(
        &'a self,
        session_id: &'a str,
    ) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        Box::pin(self.retire(session_id, false))
    }

    fn end_session<'a>(
        &'a self,
        session_id: &'a str,
    ) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        let cancel = RemoteOperation::Cancel {
            session_id: session_id.to_owned(),
        };
        Box::pin(async move {
            self.retire(session_id, true).await?;
            let confirmed = !crate::sim::mutated(crate::sim::Mutation::SessionEndUnconfirmed);
            self.requested(cancel, Vec::new(), None, None, confirmed)
                .await?;
            self.client.attachments.update(|known| {
                known.remove(session_id);
            });
            self.client.foreground.update(|sessions| {
                sessions.remove(session_id);
            });
            Ok(())
        })
    }

    fn request_after<'a>(
        &'a self,
        operation: RemoteOperation,
        tools: Vec<Arc<dyn Tool>>,
        observer: Option<&'a mut dyn CodeModeObserver>,
        barrier: Arc<dyn RemoteBarrier>,
    ) -> HostFuture<'a, Result<Option<CodeModeExecution>, CodeModeHostError>> {
        Box::pin(async move {
            self.requested(operation, tools, observer, Some(&*barrier), false)
                .await
        })
    }

    fn call(&self, operation: RemoteOperation) -> HostFuture<'_, Result<Value, CodeModeHostError>> {
        Box::pin(self.called(operation, None))
    }

    fn call_after(
        &self,
        operation: RemoteOperation,
        barrier: Arc<dyn RemoteBarrier>,
    ) -> HostFuture<'_, Result<Value, CodeModeHostError>> {
        Box::pin(async move { self.called(operation, Some(barrier)).await })
    }

    fn call_output(
        &self,
        operation: RemoteOperation,
        barrier: Option<Arc<dyn RemoteBarrier>>,
    ) -> HostFuture<'_, Result<ToolOutput, CodeModeHostError>> {
        Box::pin(async move {
            let client = &self.client;
            client.not_dispatched()?;
            let id = client.next.fetch_add(1, Ordering::Relaxed);
            let requested = requested_yield(&operation);
            let recorded = recorded(&operation);
            let frame = client.request_frame(id, operation);
            let text = fits(&frame, client.max_frame_bytes).map_err(|issue| {
                CodeModeHostError::unsent(format!("{issue}; the operation was not dispatched"))
            })?;
            let (registered, mut replies) = waiter(Some(&frame));
            let guard = Pending {
                client: Arc::clone(client),
                id,
                session_id: None,
                origin: None,
                epoch: client.epoch(),
                complete: false,
            };
            client
                .record(id, recorded.as_ref(), barrier.as_deref())
                .await?;
            client
                .dispatch(
                    (frame, text),
                    RemoteDelivery::Immediate,
                    Some((id, registered)),
                )
                .map_err(|_| error("remote connection closed; the operation was not dispatched"))?;
            let mut deadline_at = guard.client.deadline(requested.0);
            loop {
                let Some((inbound, from_hand)) = recv_within(
                    &mut replies,
                    deadline_at,
                    &guard.client,
                    "remote operation deadline elapsed; outcome unknown; no retry",
                )
                .await?
                else {
                    return Err(error(
                        "remote reply channel closed; operation outcome unknown",
                    ));
                };
                match inbound {
                    Inbound::RawReply { result, .. } => {
                        if from_hand && guard.client.ledger.is_some() {
                            let val_result = raw_to_remote_reply(result)?;
                            guard
                                .client
                                .settle_reply_behind(id, &val_result, barrier.as_deref());
                            let value = val_result
                                .map_err(replied)?
                                .ok_or_else(|| error("hand omitted the tool result"))?;
                            return output_from_wire(value);
                        }
                        if from_hand {
                            guard
                                .client
                                .settle_reply_behind(id, &Ok(None), barrier.as_deref());
                        }
                        let raw = result
                            .map_err(replied)?
                            .ok_or_else(|| error("hand omitted the tool result"))?;
                        return output_from_raw(raw.get());
                    }
                    Inbound::Frame(Frame::Reply { result, .. }) => {
                        if from_hand {
                            guard
                                .client
                                .settle_reply_behind(id, &result, barrier.as_deref());
                        }
                        let value = result
                            .map_err(replied)?
                            .ok_or_else(|| error("hand omitted the tool result"))?;
                        return output_from_wire(value);
                    }
                    Inbound::Frame(Frame::Update { update, .. }) => {
                        if let Some(ms) = update.get("await_ms").and_then(Value::as_u64) {
                            extend_deadline(
                                &mut deadline_at,
                                &guard.client,
                                Duration::from_millis(ms.min(MAX_AWAIT_EXTEND_MS)),
                            );
                        }
                    }
                    _ => return Err(error("unexpected operation reply")),
                }
            }
        })
    }

    fn route_hands(&self, hands: Arc<dyn HandCalls>) {
        self.client.hands.set(Some(hands));
    }

    fn notify(&self, operation: RemoteOperation) -> Result<(), CodeModeHostError> {
        if let RemoteOperation::BeginTurn { session_id } = &operation {
            self.client.turns.update(|turns| {
                *turns.entry(session_id.clone()).or_default() += 1;
            });
        }
        if let Some(failure) = self.failure() {
            return Err(error(failure));
        }
        let delivery = delivery(&operation);
        let lazy = boundary(&operation);
        let frame = self
            .client
            .request_frame(self.client.next.fetch_add(1, Ordering::Relaxed), operation);
        if lazy {
            return self
                .client
                .outgoing
                .send(Outgoing::Boundary(frame))
                .map_err(|_| error(LOCAL_CLOSED));
        }
        self.client.dispatch((frame, None), delivery, None)
    }

    fn detach_turn(
        &self,
        session_id: &str,
        factory: &mut (dyn FnMut(&str) -> Box<dyn CodeModeObserver> + Send),
    ) -> Result<(), CodeModeHostError> {
        let generation = self
            .client
            .turns
            .read(|turns| turns.get(session_id).copied())
            .unwrap_or(0);
        let callbacks = self.client.callbacks.get();
        for ((session, origin), state) in callbacks.origins.iter() {
            if session == session_id && state.generation == generation {
                state.observer.attach(factory(origin));
            }
        }
        self.notify(RemoteOperation::DetachTurn {
            session_id: session_id.into(),
        })
    }
}
