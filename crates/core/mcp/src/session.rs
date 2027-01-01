use std::{
    collections::HashMap,
    fmt,
    sync::{
        Arc, OnceLock, Weak,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode_sync::{Slot, Swap, SwapOption};

use nanocode_sync::{mpsc, oneshot, unbounded};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use crate::protocol::{
    self, CLIENT_CAPABILITIES_META_KEY, CLIENT_INFO_META_KEY, EVENTS_EXTENSION,
    PROTOCOL_VERSION_META_KEY, SERVER_DISCOVER, STATELESS_PROTOCOL_VERSION,
};
use crate::{
    events::{
        EventOccurrence, EventStreamMessage, EventsActiveParams, EventsErrorParams,
        EventsHeartbeatParams, EventsTerminatedParams, ListEventsResult, PollEventsParams,
        PollEventsResult, StreamEventsParams, SubscribeEventsParams, SubscribeEventsResult,
        UnsubscribeEventsParams,
    },
    jsonrpc::{METHOD_NOT_FOUND, Message, RequestId, RpcError},
    protocol::{
        CANCELLED, CallToolParams, CallToolResult, ELICITATION_CREATE, EVENTS_ACTIVE, EVENTS_ERROR,
        EVENTS_EVENT, EVENTS_HEARTBEAT, EVENTS_LIST, EVENTS_POLL, EVENTS_STREAM, EVENTS_SUBSCRIBE,
        EVENTS_TERMINATED, EVENTS_UNSUBSCRIBE, INITIALIZE, INITIALIZED, Implementation,
        InitializeParams, InitializeResult, ListResourceTemplatesResult, ListResourcesResult,
        ListToolsResult, PING, PaginatedParams, RESOURCE_TEMPLATES_LIST, RESOURCES_LIST,
        RESOURCES_READ, ROOTS_LIST, ReadResourceParams, ReadResourceResult,
        SUBSCRIPTION_ID_META_KEY, SUBSCRIPTIONS_ACKNOWLEDGED, SUBSCRIPTIONS_LISTEN,
        SubscriptionsAcknowledgedParams, SubscriptionsListenParams, TASKS_CANCEL, TASKS_GET,
        TASKS_NOTIFICATION, TASKS_UPDATE, TOOLS_CALL, TOOLS_LIST,
    },
    tasks::{CallToolOutcome, CancelTaskParams, DetailedTask, GetTaskParams, UpdateTaskParams},
};

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    Rpc(RpcError),
    Transport(TransportError),
    Closed,
    Cancelled(Option<String>),
    InvalidResult { method: String, error: String },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rpc(error) => write!(f, "Mcp error: {error}"),
            Self::Transport(error) => write!(f, "Transport send error: {error}"),
            Self::Closed => f.write_str("Transport closed"),
            Self::Cancelled(reason) => write!(
                f,
                "task cancelled for reason {}",
                reason.as_deref().unwrap_or("<unknown>")
            ),
            Self::InvalidResult { method, error } => {
                write!(f, "Unexpected response type for {method}: {error}")
            }
        }
    }
}

impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportErrorKind {
    Transport,
    Local,
    Timeout,
    Cancelled,
    InvalidResponse,
    HttpStatus(u16),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportError {
    message: String,
    unsent: bool,
    kind: TransportErrorKind,
    retry_after: Option<Duration>,
}

impl TransportError {
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            unsent: false,
            kind: TransportErrorKind::Transport,
            retry_after: None,
        }
    }

    #[must_use]
    pub fn unsent(message: impl Into<String>) -> Self {
        Self {
            unsent: true,
            kind: TransportErrorKind::Local,
            ..Self::new(message)
        }
    }

    #[must_use]
    pub fn with_status(message: impl Into<String>, status: u16) -> Self {
        Self {
            kind: TransportErrorKind::HttpStatus(status),
            ..Self::new(message)
        }
    }

    #[must_use]
    pub const fn with_retry_after(mut self, retry_after: Option<Duration>) -> Self {
        self.retry_after = retry_after;
        self
    }

    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    #[must_use]
    pub const fn is_unsent(&self) -> bool {
        self.unsent
    }

    #[must_use]
    pub const fn status(&self) -> Option<u16> {
        match self.kind {
            TransportErrorKind::HttpStatus(status) => Some(status),
            _ => None,
        }
    }

    #[must_use]
    pub const fn kind(&self) -> TransportErrorKind {
        self.kind
    }

    #[must_use]
    pub const fn with_kind(mut self, kind: TransportErrorKind) -> Self {
        self.kind = kind;
        self
    }

    #[must_use]
    pub const fn retry_after(&self) -> Option<Duration> {
        self.retry_after
    }
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TransportError {}

impl From<String> for TransportError {
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

impl From<&str> for TransportError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

fn unsent_closed() -> Error {
    Error::Transport(TransportError::unsent("Transport closed"))
}

const CLIENT_CANCELLED_REASON: &str = "request cancelled by client";
const DEFAULT_STREAM_CHANNEL_CAPACITY: usize = 128;

type Reply = oneshot::Sender<Result<(Value, bool), Error>>;

struct PendingReply {
    channel: Slot<Reply>,
    observe: bool,
    written: OnceLock<u64>,
}

pub type Outgoing = unbounded::Receiver<Message>;

type Pending = HashMap<RequestId, Arc<PendingReply>>;
type Streams = HashMap<RequestId, StreamSender>;

#[derive(Clone)]
struct StreamSender {
    frames: mpsc::Sender<StreamFrame>,
    terminal: Arc<Slot<StreamFrame>>,
}

enum Negotiated {
    Legacy(InitializeResult),
    Modern {
        server: InitializeResult,
        client: Implementation,
    },
}

impl Negotiated {
    const fn server(&self) -> &InitializeResult {
        match self {
            Self::Legacy(server) | Self::Modern { server, .. } => server,
        }
    }
}
type Listeners = Vec<mpsc::Sender<ServerNotification>>;

#[derive(Clone, Debug, PartialEq)]
pub struct ServerNotification {
    pub method: String,
    pub params: Option<Value>,
}

pub trait NotificationObserver: Send + Sync {
    fn notified(&self, notification: &ServerNotification);
    fn closed(&self, cause: Option<&str>);
}

#[derive(Clone, Debug, PartialEq)]
pub enum StreamFrame {
    Notification(ServerNotification),
    Completed(Value),
    Error(Error),
}

pub struct StreamHandle {
    shared: Arc<Shared>,
    id: RequestId,
    receiver: mpsc::Receiver<StreamFrame>,
    terminal: Arc<Slot<StreamFrame>>,
}

impl StreamHandle {
    #[must_use]
    pub const fn id(&self) -> &RequestId {
        &self.id
    }

    pub async fn next(&mut self) -> Option<StreamFrame> {
        self.receiver.recv().await.or_else(|| self.terminal.take())
    }
}

impl Drop for StreamHandle {
    fn drop(&mut self) {
        if self.shared.take_stream(&self.id).is_some() {
            self.shared.cancel(&self.id);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CloseOrigin {
    Client,
    Transport,
    Retired,
}

struct Shared {
    outbound: unbounded::Sender<Message>,
    next_id: AtomicU32,
    child_writes: AtomicU64,
    tools_revision: AtomicU32,
    pending: Swap<Pending>,
    streams: Swap<Streams>,
    event_headers: nanocode_sync::AtomMap<String, Arc<crate::events::HeaderPaths>>,
    listeners: Swap<Listeners>,
    closed: OnceLock<CloseOrigin>,
    close_signal: nanocode_sync::Signal,
    cause: OnceLock<String>,
    server: SwapOption<Negotiated>,
    observation: SwapOption<Observation>,
}

struct Observation {
    observer: Arc<dyn NotificationObserver>,
    cause: OnceLock<String>,
}

impl Drop for Observation {
    fn drop(&mut self) {
        self.observer.closed(self.cause.get().map(String::as_str));
    }
}

impl Shared {
    fn cancel(&self, id: &RequestId) {
        if !self.is_closed() {
            let _ = self.outbound.send(Message::notification(
                CANCELLED,
                Some(json!({"requestId": id, "reason": CLIENT_CANCELLED_REASON})),
            ));
        }
    }

    fn take_pending(&self, id: &RequestId) -> Option<Reply> {
        let numeric = id.numeric_equivalent();
        let mut taken = None;
        self.pending.rcu(|pending| {
            let mut pending = Pending::clone(pending);
            taken = pending
                .remove(id)
                .or_else(|| numeric.as_ref().and_then(|id| pending.remove(id)));
            pending
        });
        taken.and_then(|slot| slot.channel.take())
    }

    fn take_stream(&self, id: &RequestId) -> Option<StreamSender> {
        let numeric = id.numeric_equivalent();
        let mut taken = None;
        self.streams.rcu(|streams| {
            let mut streams = Streams::clone(streams);
            taken = streams
                .remove(id)
                .or_else(|| numeric.as_ref().and_then(|id| streams.remove(id)));
            streams
        });
        taken
    }

    fn find_stream(&self, id: &RequestId) -> Option<StreamSender> {
        let streams = self.streams.load();
        streams
            .get(id)
            .or_else(|| id.numeric_equivalent().and_then(|id| streams.get(&id)))
            .cloned()
    }

    fn is_closed(&self) -> bool {
        self.closed.get().is_some()
    }

    fn close(&self, origin: CloseOrigin) {
        let _ = self.closed.set(origin);
        self.close_signal.fire();
        let pending = self.pending.swap(Arc::default());
        for slot in pending.values() {
            if let Some(reply) = slot.channel.take() {
                let _ = reply.send(Err(Error::Closed));
            }
        }
        let streams = self.streams.swap(Arc::default());
        for sender in streams.values() {
            sender.terminal.put(StreamFrame::Error(Error::Closed));
        }
        drop(self.listeners.swap(Arc::default()));
        self.outbound.close();
        if let Some(observation) = self.observation.swap(None)
            && let Some(cause) = self.cause.get()
        {
            let _ = observation.cause.set(cause.clone());
        }
    }
}

#[derive(Clone)]
pub struct Session {
    shared: Arc<Shared>,
}

#[derive(Clone)]
pub struct Inbound {
    shared: Weak<Shared>,
}

struct PendingGuard<'a> {
    shared: &'a Shared,
    id: Option<RequestId>,
    cancellable: bool,
}

impl Drop for PendingGuard<'_> {
    fn drop(&mut self) {
        let Some(id) = self.id.take() else {
            return;
        };
        if self.shared.take_pending(&id).is_some() && self.cancellable {
            self.shared.cancel(&id);
        }
    }
}

impl Session {
    #[must_use]
    pub fn new() -> (Self, Outgoing, Inbound) {
        Self::observed(None)
    }

    #[must_use]
    pub fn observed(observer: Option<Arc<dyn NotificationObserver>>) -> (Self, Outgoing, Inbound) {
        let (outbound, receiver) = unbounded::channel();
        let shared = Arc::new(Shared {
            outbound,
            next_id: AtomicU32::new(0),
            child_writes: AtomicU64::new(0),
            tools_revision: AtomicU32::new(0),
            pending: Swap::default(),
            streams: Swap::default(),
            event_headers: nanocode_sync::AtomMap::new(),
            listeners: Swap::default(),
            closed: OnceLock::new(),
            close_signal: nanocode_sync::Signal::new(),
            cause: OnceLock::new(),
            server: SwapOption::empty(),
            observation: SwapOption::from_pointee(observer.map(|observer| Observation {
                observer,
                cause: OnceLock::new(),
            })),
        });
        let inbound = Inbound {
            shared: Arc::downgrade(&shared),
        };
        (Self { shared }, receiver, inbound)
    }

    #[must_use]
    pub fn inbound(&self) -> Inbound {
        Inbound {
            shared: Arc::downgrade(&self.shared),
        }
    }

    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.shared.is_closed()
    }

    pub async fn closed(&self) {
        self.shared.close_signal.wait().await;
    }

    pub fn close(&self) {
        self.shared.close(CloseOrigin::Client);
    }

    #[must_use]
    pub fn closed_by_client(&self) -> bool {
        self.shared.closed.get() == Some(&CloseOrigin::Client)
    }

    #[must_use]
    pub fn close_cause(&self) -> Option<&str> {
        self.shared.cause.get().map(String::as_str)
    }

    #[must_use]
    pub fn is_retired(&self) -> bool {
        self.shared.closed.get() == Some(&CloseOrigin::Retired)
    }

    #[must_use]
    pub fn server(&self) -> Option<InitializeResult> {
        self.shared
            .server
            .load()
            .as_ref()
            .map(|state| state.server().clone())
    }

    #[must_use]
    pub fn tools_revision(&self) -> u32 {
        self.shared.tools_revision.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn supports_tools(&self) -> bool {
        self.shared
            .server
            .load()
            .as_ref()
            .is_some_and(|server| server.server().capabilities.supports_tools())
    }

    #[must_use]
    pub fn supports_resources(&self) -> bool {
        self.shared
            .server
            .load()
            .as_ref()
            .is_some_and(|server| server.server().capabilities.supports_resources())
    }

    #[must_use]
    pub fn supports_tasks(&self) -> bool {
        self.shared
            .server
            .load()
            .as_ref()
            .is_some_and(|server| server.server().capabilities.supports_tasks())
    }

    #[must_use]
    pub fn supports_events(&self) -> bool {
        self.shared
            .server
            .load()
            .as_ref()
            .is_some_and(|server| matches!(server.as_ref(), Negotiated::Modern { server, .. } if server.capabilities.supports_events()))
    }

    #[must_use]
    pub fn subscribe_notifications(&self, capacity: usize) -> mpsc::Receiver<ServerNotification> {
        assert!(capacity > 0);
        let (sender, receiver) = mpsc::channel(capacity);
        self.shared.listeners.rcu(|listeners| {
            let mut next = Listeners::clone(listeners);
            next.retain(|listener| !listener.is_closed());
            next.push(sender.clone());
            next
        });
        receiver
    }

    pub fn open_stream(
        &self,
        method: &str,
        params: Option<Value>,
        capacity: usize,
    ) -> Result<StreamHandle, Error> {
        assert!(capacity > 0);
        if self.shared.is_closed() {
            return Err(unsent_closed());
        }
        let params = self.request_params(method, params)?;
        let id = RequestId::Number(i64::from(
            self.shared.next_id.fetch_add(1, Ordering::Relaxed),
        ));
        let (frames, receiver) = mpsc::channel(capacity);
        let sender = StreamSender {
            frames,
            terminal: Arc::default(),
        };
        self.shared.streams.rcu(|streams| {
            let mut streams = Streams::clone(streams);
            streams.insert(id.clone(), sender.clone());
            streams
        });
        if self.shared.is_closed() {
            drop(self.shared.take_stream(&id));
            return Err(unsent_closed());
        }
        if self
            .shared
            .outbound
            .send(Message::request(id.clone(), method, params))
            .is_err()
        {
            drop(self.shared.take_stream(&id));
            return Err(unsent_closed());
        }
        Ok(StreamHandle {
            shared: Arc::clone(&self.shared),
            id,
            receiver,
            terminal: sender.terminal,
        })
    }

    pub async fn request_value(&self, method: &str, params: Option<Value>) -> Result<Value, Error> {
        self.request_value_if(method, params, || Ok(()), false)
            .await
            .map(|(value, _)| value)
    }

    async fn request_value_if<E: From<Error>>(
        &self,
        method: &str,
        params: Option<Value>,
        admit: impl FnOnce() -> Result<(), E>,
        observe: bool,
    ) -> Result<(Value, bool), E> {
        let (reply, response) = oneshot::channel();
        if self.shared.is_closed() {
            return Err(unsent_closed().into());
        }
        let params = self.request_params(method, params)?;
        let id = RequestId::Number(i64::from(
            self.shared.next_id.fetch_add(1, Ordering::Relaxed),
        ));
        let slot = Arc::new(PendingReply {
            channel: Slot::new(Some(reply)),
            observe,
            written: OnceLock::new(),
        });
        self.shared.pending.rcu(|pending| {
            let mut pending = Pending::clone(pending);
            pending.insert(id.clone(), Arc::clone(&slot));
            pending
        });
        if self.shared.is_closed() {
            drop(self.shared.take_pending(&id));
            return Err(unsent_closed().into());
        }
        let mut guard = PendingGuard {
            shared: &self.shared,
            id: Some(id.clone()),
            cancellable: false,
        };
        admit()?;
        self.shared
            .outbound
            .send(Message::request(id, method, params))
            .map_err(|_| unsent_closed())?;
        guard.cancellable = !matches!(method, INITIALIZE | SERVER_DISCOVER);
        let result = response.await.map_err(|_| Error::Closed)?;
        guard.id = None;
        result.map_err(Into::into)
    }

    pub async fn request<P, R>(&self, method: &str, params: &P) -> Result<R, Error>
    where
        P: Serialize + ?Sized,
        R: DeserializeOwned,
    {
        let params = serde_json::to_value(params).map_err(|error| {
            Error::Transport(TransportError::unsent(format!(
                "Serialize error for {method}: {error}"
            )))
        })?;
        let result = self.request_value(method, Some(params)).await?;
        serde_json::from_value(result).map_err(|error| Error::InvalidResult {
            method: method.to_owned(),
            error: error.to_string(),
        })
    }

    pub fn notify(&self, method: &str, params: Option<Value>) -> Result<(), Error> {
        if self.shared.is_closed() {
            return Err(Error::Closed);
        }
        self.shared
            .outbound
            .send(Message::notification(method, params))
            .map_err(|_| Error::Closed)
    }

    pub async fn discover(
        &self,
        client: Implementation,
    ) -> Result<Option<InitializeResult>, Error> {
        let params = modern_params(SERVER_DISCOVER, None, &client)?;
        let value = match self.request_value(SERVER_DISCOVER, Some(params)).await {
            Ok(value) => value,
            Err(Error::Rpc(error)) if legacy_probe_error(&error) => return Ok(None),
            Err(Error::Transport(error)) if matches!(error.status(), Some(400 | 404 | 405)) => {
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        let invalid = |error: String| Error::InvalidResult {
            method: SERVER_DISCOVER.to_owned(),
            error,
        };
        let versions = value
            .get("supportedVersions")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("missing supportedVersions".to_owned()))?;
        if !versions
            .iter()
            .any(|version| version == STATELESS_PROTOCOL_VERSION)
        {
            return Err(invalid(format!(
                "no mutually supported modern version: {versions:?}"
            )));
        }
        let mut value = value;
        value["protocolVersion"] = STATELESS_PROTOCOL_VERSION.into();
        let server: InitializeResult =
            serde_json::from_value(value).map_err(|error| invalid(error.to_string()))?;
        self.shared.server.store(Some(Arc::new(Negotiated::Modern {
            server: server.clone(),
            client,
        })));
        Ok(Some(server))
    }

    fn request_params(&self, method: &str, params: Option<Value>) -> Result<Option<Value>, Error> {
        let negotiated = self.shared.server.load();
        let modern = match negotiated.as_deref() {
            Some(Negotiated::Modern { server, client }) => Some((server, client)),
            _ => None,
        };
        if method.starts_with("events/")
            && !modern.is_some_and(|(server, _)| server.capabilities.supports_events())
        {
            return Err(Error::Transport(TransportError::unsent(
                "server/discover did not advertise MCP Events",
            )));
        }
        match modern {
            Some((_, client)) if !matches!(method, SERVER_DISCOVER | INITIALIZE) => {
                modern_params(method, params, client).map(Some)
            }
            _ => Ok(params),
        }
    }

    pub async fn initialize(&self, client_info: Implementation) -> Result<InitializeResult, Error> {
        let result: InitializeResult = self
            .request(INITIALIZE, &InitializeParams::new(client_info))
            .await?;
        self.shared
            .server
            .store(Some(Arc::new(Negotiated::Legacy(result.clone()))));
        self.notify(INITIALIZED, None)?;
        Ok(result)
    }

    pub async fn list_tools(&self, cursor: Option<String>) -> Result<ListToolsResult, Error> {
        self.paginated(TOOLS_LIST, cursor).await
    }

    pub async fn list_resources(
        &self,
        cursor: Option<String>,
    ) -> Result<ListResourcesResult, Error> {
        self.paginated(RESOURCES_LIST, cursor).await
    }

    pub async fn list_resource_templates(
        &self,
        cursor: Option<String>,
    ) -> Result<ListResourceTemplatesResult, Error> {
        self.paginated(RESOURCE_TEMPLATES_LIST, cursor).await
    }

    pub async fn read_resource(&self, uri: &str) -> Result<ReadResourceResult, Error> {
        self.request(
            RESOURCES_READ,
            &ReadResourceParams {
                uri: uri.to_owned(),
            },
        )
        .await
    }

    pub async fn call_tool(&self, params: &CallToolParams) -> Result<CallToolResult, Error> {
        self.request(TOOLS_CALL, params).await
    }

    pub async fn call_tool_outcome(
        &self,
        params: &CallToolParams,
    ) -> Result<CallToolOutcome, Error> {
        self.call_tool_outcome_if(params, || Ok(())).await
    }

    pub async fn call_tool_outcome_if<E: From<Error>>(
        &self,
        params: &CallToolParams,
        admit: impl FnOnce() -> Result<(), E>,
    ) -> Result<CallToolOutcome, E> {
        self.tool_outcome_with_origin(params, admit, false)
            .await
            .map(|(value, _)| value)
    }

    pub async fn tool_outcome_with_origin<E: From<Error>>(
        &self,
        params: &CallToolParams,
        admit: impl FnOnce() -> Result<(), E>,
        observe: bool,
    ) -> Result<(CallToolOutcome, bool), E> {
        self.tool_reply(params, admit, observe, CallToolOutcome::from_value)
            .await
    }

    pub async fn tool_result_with_origin(
        &self,
        params: &CallToolParams,
        observe: bool,
    ) -> Result<(CallToolResult, bool), Error> {
        self.tool_reply(params, || Ok(()), observe, serde_json::from_value)
            .await
    }

    async fn tool_reply<E: From<Error>, T>(
        &self,
        params: &CallToolParams,
        admit: impl FnOnce() -> Result<(), E>,
        observe: bool,
        decode: impl FnOnce(Value) -> Result<T, serde_json::Error>,
    ) -> Result<(T, bool), E> {
        let encoded = serde_json::to_value(params).map_err(|error| {
            Error::Transport(TransportError::unsent(format!(
                "Serialize error for {TOOLS_CALL}: {error}"
            )))
        })?;
        let observe = observe
            && encoded.get("arguments").and_then(Value::as_object) == params.arguments.as_ref();
        let (value, direct) = self
            .request_value_if(TOOLS_CALL, Some(encoded), admit, observe)
            .await?;
        decode(value)
            .map(|result| (result, direct))
            .map_err(|error| Error::InvalidResult {
                method: TOOLS_CALL.to_owned(),
                error: error.to_string(),
            })
            .map_err(Into::into)
    }

    pub async fn get_task(&self, task_id: &str) -> Result<DetailedTask, Error> {
        self.request(
            TASKS_GET,
            &GetTaskParams {
                task_id: task_id.to_owned(),
            },
        )
        .await
    }

    pub async fn update_task(&self, params: &UpdateTaskParams) -> Result<(), Error> {
        let _: Value = self.request(TASKS_UPDATE, params).await?;
        Ok(())
    }

    pub async fn cancel_task(&self, task_id: &str) -> Result<(), Error> {
        let _: Value = self
            .request(
                TASKS_CANCEL,
                &CancelTaskParams {
                    task_id: task_id.to_owned(),
                },
            )
            .await?;
        Ok(())
    }

    pub async fn list_events(&self, cursor: Option<String>) -> Result<ListEventsResult, Error> {
        let mut page: ListEventsResult = self.paginated(EVENTS_LIST, cursor).await?;
        page.events.retain(|event| match event.header_paths() {
            Ok(paths) => {
                self.shared
                    .event_headers
                    .insert(event.name.clone(), Arc::new(paths));
                true
            }
            Err(error) => {
                self.shared.event_headers.remove_if(&event.name, |_| true);
                nanocode_trace::warn!(%error, "invalid MCP event parameter headers");
                false
            }
        });
        Ok(page)
    }

    pub async fn poll_events(&self, params: &PollEventsParams) -> Result<PollEventsResult, Error> {
        self.request(EVENTS_POLL, params).await
    }

    pub fn stream_events(&self, params: &StreamEventsParams) -> Result<StreamHandle, Error> {
        let encoded = serde_json::to_value(params).map_err(|error| {
            Error::Transport(TransportError::unsent(format!(
                "Serialize error for {EVENTS_STREAM}: {error}"
            )))
        })?;
        self.open_stream(
            EVENTS_STREAM,
            Some(encoded),
            DEFAULT_STREAM_CHANNEL_CAPACITY,
        )
    }

    pub fn listen_subscriptions(
        &self,
        params: &SubscriptionsListenParams,
    ) -> Result<StreamHandle, Error> {
        let encoded = serde_json::to_value(params).map_err(|error| {
            Error::Transport(TransportError::unsent(format!(
                "Serialize error for {SUBSCRIPTIONS_LISTEN}: {error}"
            )))
        })?;
        self.open_stream(
            SUBSCRIPTIONS_LISTEN,
            Some(encoded),
            DEFAULT_STREAM_CHANNEL_CAPACITY,
        )
    }

    pub async fn subscribe_events(
        &self,
        params: &SubscribeEventsParams,
    ) -> Result<SubscribeEventsResult, Error> {
        self.request(EVENTS_SUBSCRIBE, params).await
    }

    pub async fn unsubscribe_events(&self, params: &UnsubscribeEventsParams) -> Result<(), Error> {
        let _: Value = self.request(EVENTS_UNSUBSCRIBE, params).await?;
        Ok(())
    }

    async fn paginated<R: DeserializeOwned>(
        &self,
        method: &str,
        cursor: Option<String>,
    ) -> Result<R, Error> {
        match cursor {
            Some(cursor) => {
                self.request(
                    method,
                    &PaginatedParams {
                        cursor: Some(cursor),
                    },
                )
                .await
            }
            None => {
                let result = self.request_value(method, None).await?;
                serde_json::from_value(result).map_err(|error| Error::InvalidResult {
                    method: method.to_owned(),
                    error: error.to_string(),
                })
            }
        }
    }
}

impl Inbound {
    pub fn deliver(&self, message: Message) -> bool {
        self.deliver_reply(message, None)
    }

    pub fn child_flushed(&self, message: &Message) {
        if let Some(id) = message.request_id()
            && let Some(shared) = self.shared.upgrade()
            && let Some(slot) = shared.pending.load().get(id)
            && slot.observe
        {
            let tick = shared.child_writes.fetch_add(1, Ordering::AcqRel) + 1;
            let _ = slot.written.set(tick);
        }
    }

    #[must_use]
    pub fn child_writes(&self) -> u64 {
        self.shared
            .upgrade()
            .map_or(0, |s| s.child_writes.load(Ordering::Acquire))
    }

    pub fn deliver_child(&self, message: Message, wire: &[u8], writes: u64) -> bool {
        self.deliver_reply(message, Some((wire, Some(writes))))
    }

    pub fn deliver_post(&self, message: Message, wire: &[u8], request: &Message) -> bool {
        let matched =
            request.method() == Some(TOOLS_CALL) && request.request_id() == message.response_id();
        self.deliver_reply(message, matched.then_some((wire, None)))
    }

    fn deliver_reply(&self, message: Message, wire: Option<(&[u8], Option<u64>)>) -> bool {
        let Some(shared) = self.shared.upgrade() else {
            return false;
        };
        match message {
            Message::Response { id, result } => {
                let direct = wire.is_some_and(|(bytes, writes)| {
                    shared.pending.load().get(&id).is_some_and(|pending| {
                        pending.observe
                            && writes.is_none_or(|tick| {
                                pending.written.get().is_some_and(|sent| *sent <= tick)
                            })
                    }) && crate::direct::direct_result(bytes, &id, &result)
                });
                complete(&shared, &id, Ok((result, direct)));
            }
            Message::Error {
                id: Some(id),
                error,
            } => complete(&shared, &id, Err(Error::Rpc(error))),
            Message::Error { id: None, error } => {
                nanocode_trace::debug!(%error, "MCP server sent an error without a request id");
            }
            Message::Request { id, method, .. } => {
                let reply = server_request_reply(id, &method);
                let _ = shared.outbound.send(reply);
            }
            Message::Notification { method, params } if method == CANCELLED => {
                let params = params.unwrap_or_default();
                let reason = params
                    .get("reason")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                if let Some(id) = params
                    .get("requestId")
                    .cloned()
                    .and_then(|id| serde_json::from_value::<RequestId>(id).ok())
                {
                    nanocode_trace::info!(%id, reason, "MCP server cancelled request");
                    complete(&shared, &id, Err(Error::Cancelled(reason)));
                }
            }
            Message::Notification { method, params } => {
                nanocode_trace::trace!(%method, "MCP server notification");
                dispatch_notification(&shared, method, params);
            }
        }
        true
    }

    pub fn send(&self, message: Message) -> bool {
        self.shared
            .upgrade()
            .is_some_and(|shared| shared.outbound.send(message).is_ok())
    }

    #[must_use]
    pub fn is_pending(&self, id: &RequestId) -> bool {
        self.shared.upgrade().is_some_and(|shared| {
            let pending = shared.pending.load();
            let streams = shared.streams.load();
            pending.contains_key(id)
                || streams.contains_key(id)
                || id
                    .numeric_equivalent()
                    .is_some_and(|id| pending.contains_key(&id) || streams.contains_key(&id))
        })
    }

    pub fn fail(&self, id: &RequestId, error: Error) {
        if let Some(shared) = self.shared.upgrade() {
            complete(&shared, id, Err(error));
        }
    }

    pub fn closed(&self) -> impl std::future::Future<Output = ()> + Send + 'static + use<> {
        let waiter = self
            .shared
            .upgrade()
            .map(|shared| shared.close_signal.waiter());
        async move {
            if let Some(waiter) = waiter {
                waiter.await;
            }
        }
    }

    pub fn close(&self) {
        if let Some(shared) = self.shared.upgrade() {
            shared.close(CloseOrigin::Transport);
        }
    }

    pub fn event_headers(
        &self,
        params: &protocol::JsonObject,
    ) -> Result<Vec<(String, String)>, TransportError> {
        let mut headers = Vec::new();
        let Some(name) = params.get("name").and_then(Value::as_str) else {
            return Ok(headers);
        };
        let Some(paths) = self
            .shared
            .upgrade()
            .and_then(|shared| shared.event_headers.get(name))
        else {
            return Ok(headers);
        };
        for (header, path) in paths.iter() {
            let Some(value) = params.get("arguments").and_then(|arguments| {
                path.iter()
                    .try_fold(arguments, |value, segment| value.get(segment))
            }) else {
                continue;
            };
            let text = match value {
                Value::String(text) => crate::events::encode_header_value(text),
                Value::Bool(flag) => flag.to_string(),
                Value::Number(number)
                    if number
                        .as_i64()
                        .is_some_and(|n| n.unsigned_abs() < (1_u64 << 53)) =>
                {
                    number.to_string()
                }
                _ => return Err(TransportError::unsent("invalid MCP event header argument")),
            };
            headers.push((header.clone(), text));
        }
        Ok(headers)
    }

    #[must_use]
    pub fn is_modern(&self) -> bool {
        self.shared.upgrade().is_some_and(|shared| {
            matches!(
                shared.server.load().as_deref(),
                Some(Negotiated::Modern { .. })
            )
        })
    }

    pub fn tools_changed(&self) {
        if let Some(shared) = self.shared.upgrade() {
            shared.tools_revision.fetch_add(1, Ordering::Release);
        }
    }

    pub fn close_because(&self, cause: impl Into<String>) {
        if let Some(shared) = self.shared.upgrade() {
            let _ = shared.cause.set(cause.into());
            shared.close(CloseOrigin::Transport);
        }
    }

    /// Closes the session as retired. `unsent` is the request whose send was refused: it
    /// completes as an unsent transport error, every other pending request as [`Error::Closed`].
    pub fn retire(&self, cause: impl Into<String>, unsent: Option<&RequestId>) {
        if let Some(shared) = self.shared.upgrade() {
            let cause = cause.into();
            // Flags before any completion: a caller woken by its request reads them to decide
            // whether to replace the connection.
            let _ = shared.closed.set(CloseOrigin::Retired);
            let _ = shared.cause.set(cause.clone());
            if let Some(id) = unsent {
                complete(
                    &shared,
                    id,
                    Err(Error::Transport(TransportError::unsent(cause))),
                );
            }
            shared.close(CloseOrigin::Retired);
        }
    }

    #[must_use]
    pub fn is_alive(&self) -> bool {
        self.shared.strong_count() > 0
    }
}

fn legacy_probe_error(error: &RpcError) -> bool {
    !matches!(
        error.code,
        protocol::HEADER_MISMATCH
            | protocol::MISSING_REQUIRED_CLIENT_CAPABILITY
            | protocol::UNSUPPORTED_PROTOCOL_VERSION
    ) && error
        .status()
        .is_none_or(|status| matches!(status, 400 | 404 | 405))
}

fn modern_params(
    method: &str,
    params: Option<Value>,
    client: &Implementation,
) -> Result<Value, Error> {
    let invalid = || Error::Transport(TransportError::unsent(format!("invalid {method} metadata")));
    let mut params = params.unwrap_or_else(|| json!({}));
    let meta = params
        .as_object_mut()
        .ok_or_else(invalid)?
        .entry("_meta")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(invalid)?;
    meta.insert(
        PROTOCOL_VERSION_META_KEY.to_owned(),
        STATELESS_PROTOCOL_VERSION.into(),
    );
    meta.insert(CLIENT_INFO_META_KEY.to_owned(), json!(client));
    let capabilities = meta
        .entry(CLIENT_CAPABILITIES_META_KEY)
        .or_insert_with(|| json!({}));
    let extensions = capabilities
        .as_object_mut()
        .ok_or_else(invalid)?
        .entry("extensions")
        .or_insert_with(|| json!({}));
    extensions
        .as_object_mut()
        .ok_or_else(invalid)?
        .insert(EVENTS_EXTENSION.to_owned(), json!({}));
    Ok(params)
}

fn complete(shared: &Shared, id: &RequestId, result: Result<(Value, bool), Error>) {
    match shared.take_pending(id) {
        Some(reply) => {
            let _ = reply.send(result);
        }
        None => match shared.take_stream(id) {
            Some(stream) => {
                let frame = match result {
                    Ok((value, _)) => StreamFrame::Completed(value),
                    Err(error) => StreamFrame::Error(error),
                };
                stream.terminal.put(frame);
            }
            None => nanocode_trace::debug!(%id, "MCP response did not match a pending request"),
        },
    }
}

fn dispatch_notification(shared: &Shared, method: String, params: Option<Value>) {
    if method == "notifications/tools/list_changed" {
        shared.tools_revision.fetch_add(1, Ordering::Release);
    }
    let subscription_id = params
        .as_ref()
        .and_then(|value| value.get("_meta"))
        .and_then(|meta| meta.get(SUBSCRIPTION_ID_META_KEY))
        .cloned()
        .and_then(|value| serde_json::from_value::<RequestId>(value).ok());
    if subscription_id.is_none()
        && matches!(
            method.as_str(),
            EVENTS_ACTIVE | EVENTS_EVENT | EVENTS_ERROR | EVENTS_HEARTBEAT | EVENTS_TERMINATED
        )
        && matches!(
            shared.server.load().as_deref(),
            Some(Negotiated::Modern { .. })
        )
    {
        let _ = shared
            .cause
            .set("missing or invalid MCP event subscriptionId".to_owned());
        shared.close(CloseOrigin::Transport);
        return;
    }
    let notification = ServerNotification { method, params };
    if let Some(observation) = shared.observation.load_full()
        && !shared.is_closed()
    {
        observation.observer.notified(&notification);
    }
    if let Some(id) = subscription_id
        && let Some(stream) = shared.find_stream(&id)
        && let Err(mpsc::error::TrySendError::Full(_)) = stream
            .frames
            .try_send(StreamFrame::Notification(notification.clone()))
        && let Some(removed) = shared.take_stream(&id)
    {
        removed
            .terminal
            .put(StreamFrame::Error(Error::Transport(TransportError::new(
                "MCP stream overflow; resume from the last committed cursor",
            ))));
        shared.cancel(&id);
    }
    let listeners = shared.listeners.load();
    for listener in listeners.iter() {
        let _ = listener.try_send(notification.clone());
    }
}

pub fn decode_event_stream_message(
    notification: &ServerNotification,
) -> Result<Option<EventStreamMessage>, serde_json::Error> {
    let params = notification.params.clone().unwrap_or(Value::Null);
    match notification.method.as_str() {
        EVENTS_ACTIVE => serde_json::from_value::<EventsActiveParams>(params)
            .map(EventStreamMessage::Active)
            .map(Some),
        EVENTS_EVENT => serde_json::from_value::<EventOccurrence>(params)
            .map(EventStreamMessage::Event)
            .map(Some),
        EVENTS_HEARTBEAT => serde_json::from_value::<EventsHeartbeatParams>(params)
            .map(EventStreamMessage::Heartbeat)
            .map(Some),
        EVENTS_ERROR => serde_json::from_value::<EventsErrorParams>(params)
            .map(EventStreamMessage::Error)
            .map(Some),
        EVENTS_TERMINATED => serde_json::from_value::<EventsTerminatedParams>(params)
            .map(EventStreamMessage::Terminated)
            .map(Some),
        _ => Ok(None),
    }
}

pub fn decode_task_notification(
    notification: &ServerNotification,
) -> Result<Option<DetailedTask>, serde_json::Error> {
    if notification.method != TASKS_NOTIFICATION {
        return Ok(None);
    }
    let params = notification.params.clone().unwrap_or(Value::Null);
    serde_json::from_value::<DetailedTask>(params).map(Some)
}

pub fn decode_subscription_acknowledged(
    notification: &ServerNotification,
) -> Result<Option<SubscriptionsAcknowledgedParams>, serde_json::Error> {
    if notification.method != SUBSCRIPTIONS_ACKNOWLEDGED {
        return Ok(None);
    }
    let params = notification.params.clone().unwrap_or(Value::Null);
    serde_json::from_value::<SubscriptionsAcknowledgedParams>(params).map(Some)
}

#[must_use]
pub fn server_request_reply(id: RequestId, method: &str) -> Message {
    let result = match method {
        PING => json!({}),
        ROOTS_LIST => json!({"roots": []}),
        ELICITATION_CREATE => json!({"action": "decline"}),
        _ => {
            return Message::Error {
                id: Some(id),
                error: RpcError::new(METHOD_NOT_FOUND, method),
            };
        }
    };
    Message::Response { id, result }
}
