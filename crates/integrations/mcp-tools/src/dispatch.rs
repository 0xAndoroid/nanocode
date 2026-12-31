#[cfg(unix)]
mod executable;

use std::{
    collections::{BTreeMap, HashMap},
    fmt::Write as _,
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use nanocode_mcp::{
    CallToolOutcome, CallToolParams,
    protocol::{CLIENT_CAPABILITIES_META_KEY, JsonObject, TASKS_EXTENSION},
};
use nanocode_sync::{Atom, FutureExt, Mailbox, Signal, future::Shared, join_in_order, oneshot};
use nanocode_tool_provider::{DescriptionFuture, DynamicToolProvider, StagedToolDescription};
use nanocode_tools::{
    MCP_DISPATCH_TOOL, Tool, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolResult,
};
use nanocode_trace::{Instrument, info_span};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    McpBuildError, McpCallEffect, McpCallError, NamedServer,
    catalog::{DEFAULT_SEARCH_LIMIT, SearchIndex, ToolEntry},
    client::{self, Client, ToolListing},
    config::{McpSecrets, McpServer, McpToolExposure, McpTransport, StdioEnvironment},
    handle_mcp_task,
    observation::{Attempt, Call},
    pagination::CatalogPass,
    result_output, tools_list_entry,
};

pub trait McpDispatchEvents: Send + Sync {
    fn unavailable(&self) {}

    fn listen<'a>(
        &'a self,
        session: &'a nanocode_mcp::Session,
        timeout: Duration,
    ) -> super::McpFuture<'a, ()>;
}

pub trait McpCatalogObserver: Send + Sync {
    fn observed(&self, server: &str, tools: &[Value]);
}

#[derive(Clone)]
pub struct McpDispatch {
    shared: Arc<Live>,
}

pub type CompactionDescriptionFn = Arc<dyn Fn(String) -> DescriptionFuture<'static> + Send + Sync>;
pub type CommitDescriptionFn = Arc<dyn Fn(&str, &StagedToolDescription) + Send + Sync>;

struct Live {
    state: Arc<Atom<State>>,
    catalogs: Mailbox<Arc<Atom<State>>>,
}

#[derive(Clone)]
struct State {
    active: StagedToolDescription,
    owner: Option<String>,
    session_active: HashMap<String, StagedToolDescription>,
    compaction_description: Option<CompactionDescriptionFn>,
    on_commit: Option<CommitDescriptionFn>,
    routes: Arc<Routes>,
    servers: BTreeMap<String, ServerState>,
    observer: Option<Arc<dyn McpCatalogObserver>>,
}

#[derive(Clone)]
struct Dispatch {
    shared: Arc<Live>,
    routes: Arc<Routes>,
}

struct Routes {
    servers: Arc<[NamedServer]>,
    withheld: BTreeMap<String, String>,
    secrets: Option<Arc<dyn McpSecrets>>,
    start_wait: Option<Duration>,
    oauth_metadata: Arc<nanocode_mcp_http::oauth::OAuthMetadataCache>,
}

#[derive(Clone, Default)]
struct ServerState {
    phase: Phase,
    draining: Vec<Weak<Connection>>,
}

#[derive(Clone, Default)]
enum Phase {
    #[default]
    Stopped,
    Listing(Arc<Listing>),
    Ready(Arc<Running>),
}

enum Admission {
    Stopped,
    Kept,
    Opened,
}

struct Listing {
    previous: Option<Arc<Running>>,
    result: Shared<oneshot::Receiver<Result<Arc<Running>, String>>>,
    stopped: Signal,
}

impl ServerState {
    fn catalog(&self) -> Option<&Arc<Running>> {
        match &self.phase {
            Phase::Stopped => None,
            Phase::Listing(listing) => listing.previous.as_ref(),
            Phase::Ready(kept) => Some(kept),
        }
    }

    fn connection(&self) -> Option<&Arc<Connection>> {
        self.catalog().map(|kept| &kept.connection)
    }

    fn running(&self) -> bool {
        matches!(self.phase, Phase::Listing(_))
            || self
                .connection()
                .is_some_and(|connection| connection.open())
            || self
                .draining
                .iter()
                .filter_map(Weak::upgrade)
                .any(|connection| connection.open())
    }

    fn drained(&self) -> Self {
        let mut draining = self.draining.clone();
        draining.extend(self.connection().map(Arc::downgrade));
        draining.retain(|weak| weak.strong_count() != 0);
        Self {
            phase: Phase::Stopped,
            draining,
        }
    }

    fn cancel_listing(&self) {
        if let Phase::Listing(listing) = &self.phase {
            listing.stopped.fire();
        }
    }

    fn stop(&self) {
        self.cancel_listing();
        if let Some(connection) = self.connection() {
            connection.client.session().close();
        }
        for connection in self.draining.iter().filter_map(Weak::upgrade) {
            connection.client.session().close();
        }
    }

    fn finish(
        &mut self,
        listing: &Arc<Listing>,
        listed: Option<&Arc<Running>>,
    ) -> Option<Admission> {
        if !matches!(&self.phase, Phase::Listing(active) if Arc::ptr_eq(active, listing)) {
            return None;
        }
        self.draining.retain(|weak| weak.strong_count() != 0);
        if let Some(previous) = &listing.previous
            && previous.connection.retired.load(Ordering::Acquire)
        {
            self.draining.push(Arc::downgrade(&previous.connection));
        }
        let Some(ready) = listed
            .or(listing.previous.as_ref())
            .filter(|r| r.connection.available())
        else {
            self.phase = Phase::Stopped;
            return Some(Admission::Stopped);
        };
        self.phase = Phase::Ready(Arc::clone(ready));
        Some(
            if listing
                .previous
                .as_ref()
                .is_some_and(|prior| Arc::ptr_eq(&prior.connection, &ready.connection))
            {
                Admission::Kept
            } else {
                Admission::Opened
            },
        )
    }
}

struct Connection {
    client: Client,
    #[cfg(unix)]
    executables: Option<Vec<executable::Executable>>,
    retired: AtomicBool,
    stop_events: Option<Arc<Signal>>,
}

impl Connection {
    fn retire(&self) {
        self.retired.store(true, Ordering::Release);
        self.cancel_events();
    }

    fn cancel_events(&self) {
        if let Some(stop) = &self.stop_events {
            stop.fire();
        }
    }

    fn listen(&self, config: &McpServer) {
        let (Some(listener), Some(stop)) = (&config.dispatch_listener, &self.stop_events) else {
            return;
        };
        let session = self.client.session();
        if !session.supports_events() {
            return;
        }
        let session = session.clone();
        let listener = Arc::clone(listener);
        let stop = Arc::clone(stop);
        let timeout = config.tool_timeout;
        drop(nanocode_platform::spawn_task(async move {
            if stop.is_fired() {
                return;
            }
            if session.is_closed() {
                if !session.closed_by_client() {
                    listener.unavailable();
                }
                return;
            }
            nanocode_sync::select! {
                () = stop.wait() => (),
                () = session.closed() => (),
                () = async { listener.listen(&session, timeout).await } => (),
            }
        }));
    }

    fn open(&self) -> bool {
        !self.client.session().is_closed()
    }

    fn available(&self) -> bool {
        self.open() && !self.retired.load(Ordering::Acquire)
    }

    #[cfg(unix)]
    async fn unchanged(&self, config: &McpServer, timeout: Duration) -> bool {
        self.executables.is_none()
            || executable::inspect(config, timeout)
                .await
                .is_ok_and(|found| found == self.executables)
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        self.client.session().close();
    }
}

struct Running {
    connection: Arc<Connection>,
    revision: u32,
    entries: BTreeMap<String, Arc<ToolEntry>>,
}

impl Running {
    fn fresh(&self) -> bool {
        self.connection.client.session().tools_revision() == self.revision
    }

    fn permitted(&self, config: &McpServer) -> impl Iterator<Item = &Arc<ToolEntry>> {
        self.entries
            .values()
            .filter(|entry| config.includes_tool(&entry.remote_name))
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Access {
    Discovery,
    Call,
}

enum Started {
    Kept(Arc<Running>),
    Listing(Arc<Listing>),
}

enum Origin {
    Kept,
    Listed,
}

struct CallBudget {
    limit: Duration,
    started: Option<nanocode_platform::Instant>,
    catalog: CatalogPass,
}

impl CallBudget {
    const fn new(server: &NamedServer) -> Self {
        Self {
            limit: server.config.tool_timeout,
            started: None,
            catalog: CatalogPass::Initial,
        }
    }

    fn restart_catalog(&mut self, server: &NamedServer) -> Result<(), DiscoveryError> {
        self.catalog.restart().map_err(|reason| {
            DiscoveryError::Failed(format!("MCP server `{}`: {reason}", server.name))
        })
    }

    fn remaining(&mut self) -> Duration {
        let started = self.started.get_or_insert_with(nanocode_platform::now);
        self.limit
            .saturating_sub(nanocode_platform::elapsed(*started))
    }
}

enum DiscoveryError {
    Starting,
    Failed(String),
}

impl DiscoveryError {
    fn output(self, server: &NamedServer) -> ToolOutput {
        ToolOutput::error(match self {
            Self::Failed(error) => error,
            Self::Starting => still_starting(&server.name),
        })
    }
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    Call {
        tool: String,
        #[serde(default)]
        arguments: Option<Value>,
    },
    Search {
        query: String,
        #[serde(default)]
        server: Option<String>,
        #[serde(default)]
        limit: Option<usize>,
    },
    Describe {
        tool: String,
    },
    List {
        server: String,
    },
}

struct DispatchTool(McpDispatch);

pub(crate) fn dispatch_server_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains("__")
        && !name.starts_with('_')
        && !name.ends_with('_')
        && name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
}

impl McpDispatch {
    pub(crate) fn new(
        servers: BTreeMap<String, McpServer>,
        withheld: BTreeMap<String, String>,
        secrets: Option<Arc<dyn McpSecrets>>,
        start_wait: Option<Duration>,
    ) -> Result<Self, McpBuildError> {
        for name in servers.keys().chain(withheld.keys()) {
            if !dispatch_server_name(name) {
                return Err(McpBuildError::InvalidName(name.clone()));
            }
        }
        if let Some(name) = servers.keys().find(|name| withheld.contains_key(*name)) {
            return Err(McpBuildError::DuplicateServer(name.clone()));
        }
        let namespaces =
            super::catalog::normalized_server_names(servers.keys().map(String::as_str));
        let mut named = Vec::with_capacity(servers.len());
        for (name, mut config) in servers {
            super::validate_server(&name, &config)?;
            if config.tool_exposure != McpToolExposure::default() {
                return Err(McpBuildError::UnsupportedOption {
                    server: name,
                    option: "tool_exposure",
                });
            }
            if matches!(config.transport, McpTransport::Stdio { .. }) {
                config.environment = StdioEnvironment::Cleared;
            }
            let model_namespace = namespaces
                .get(&name)
                .cloned()
                .ok_or(McpBuildError::EmptyName)?;
            named.push(NamedServer {
                name,
                model_namespace,
                config,
            });
        }
        let routes = Routes {
            servers: named.into(),
            withheld,
            secrets,
            start_wait,
            oauth_metadata: Arc::default(),
        };
        let state = Arc::new(Atom::new(State::new(routes)));
        Ok(Self {
            shared: Arc::new(Live {
                catalogs: Mailbox::new(Arc::clone(&state)),
                state,
            }),
        })
    }

    #[must_use]
    pub fn description(&self) -> String {
        self.shared.state.read(|state| state.active.lines.clone())
    }

    #[must_use]
    pub fn with_description(self, lines: String) -> Self {
        self.shared
            .state
            .update(|state| state.active.lines.clone_from(&lines));
        self
    }

    #[must_use]
    pub fn with_host_binding(self, binding: Option<String>) -> Self {
        self.shared
            .state
            .update(|state| state.active.binding.clone_from(&binding));
        self
    }

    #[must_use]
    pub fn with_compaction_description(self, f: CompactionDescriptionFn) -> Self {
        self.shared
            .state
            .update(|state| state.compaction_description = Some(Arc::clone(&f)));
        self
    }

    #[must_use]
    pub fn with_on_commit(self, f: CommitDescriptionFn) -> Self {
        self.shared
            .state
            .update(|state| state.on_commit = Some(Arc::clone(&f)));
        self
    }

    #[must_use]
    pub fn with_catalog_observer(self, observer: Arc<dyn McpCatalogObserver>) -> Self {
        self.shared
            .state
            .update(|state| state.observer = Some(Arc::clone(&observer)));
        self
    }

    pub fn replace(&self, next: Self) {
        if Arc::ptr_eq(&self.shared, &next.shared) {
            return;
        }
        let replacement = next.shared.state.get();
        let routes = Arc::new(replacement.routes.fresh());
        let (replaced, kept) = self.shared.state.update(|state| {
            let previous = std::mem::replace(&mut state.routes, Arc::clone(&routes));
            state.observer.clone_from(&replacement.observer);
            if replacement.compaction_description.is_some() {
                state
                    .compaction_description
                    .clone_from(&replacement.compaction_description);
            }
            if replacement.on_commit.is_some() {
                state.on_commit.clone_from(&replacement.on_commit);
            }
            let mut old = std::mem::take(&mut state.servers);
            let mut kept = Vec::new();
            for server in routes.servers.iter() {
                let current = match old.remove(&server.name) {
                    Some(current) if previous.keeps(server) => {
                        if replacement.observer.is_some()
                            && let Phase::Ready(running) = &current.phase
                            && running.connection.available()
                            && running.fresh()
                        {
                            kept.push((server.name.clone(), Arc::downgrade(running)));
                        }
                        current
                    }
                    Some(current) => {
                        let drained = current.drained();
                        old.insert(server.name.clone(), current);
                        drained
                    }
                    None => ServerState::default(),
                };
                state.servers.insert(server.name.clone(), current);
            }
            for (name, current) in &old {
                if !state.servers.contains_key(name) && current.running() {
                    state.servers.insert(name.clone(), current.drained());
                }
            }
            (old, kept)
        });
        for server in replaced.values() {
            server.cancel_listing();
            if let Some(connection) = server.connection() {
                connection.cancel_events();
            }
        }
        if let Some(observer) = &replacement.observer {
            for (name, catalog) in kept {
                self.shared
                    .reemit(name, catalog, Arc::clone(&routes), Arc::clone(observer));
            }
        }
    }

    pub async fn discover_events(
        &self,
        name: &str,
    ) -> Result<Option<super::McpEventCatalog>, String> {
        let dispatch = Dispatch {
            shared: Arc::clone(&self.shared),
            routes: self.shared.state.read(|state| Arc::clone(&state.routes)),
        };
        let server = dispatch.routes.server(name)?;
        if !server.config.events {
            return Ok(None);
        }
        let (running, _) = dispatch
            .ready(server, &mut CallBudget::new(server), Access::Call, None)
            .await
            .map_err(|error| match error {
                DiscoveryError::Starting => still_starting(name),
                DiscoveryError::Failed(message) => message,
            })?;
        let session = running.connection.client.session();
        super::McpEventCatalog::discover(session, server.config.tool_timeout).await
    }

    pub fn stop(&self) -> Vec<String> {
        let stopped = self.shared.state.update(|state| {
            let mut stopped = Vec::new();
            for (name, current) in &mut state.servers {
                if current.running() {
                    stopped.push((name.clone(), std::mem::take(current)));
                }
            }
            stopped
        });
        for (_, current) in &stopped {
            current.stop();
        }
        stopped.into_iter().map(|(name, _)| name).collect()
    }

    #[must_use]
    pub fn running(&self) -> Vec<String> {
        self.shared.state.read(|state| {
            state
                .servers
                .iter()
                .filter(|(_, current)| current.running())
                .map(|(name, _)| name.clone())
                .collect()
        })
    }
}

impl DynamicToolProvider for McpDispatch {
    fn bind_session(&self, session: &crate::SessionEnvironment) {
        self.shared.state.update(|state| {
            state
                .owner
                .get_or_insert_with(|| session.session_id().to_owned());
            if state.owner.as_deref() != Some(session.session_id()) {
                state
                    .session_active
                    .entry(session.session_id().to_owned())
                    .or_insert_with(|| state.active.clone());
            }
        });
    }

    fn stage_compaction_description(&self, session_id: &str) -> Option<DescriptionFuture<'_>> {
        let stage = self
            .shared
            .state
            .read(|state| state.compaction_description.clone())?;
        Some(stage(session_id.to_owned()))
    }

    fn current_host_binding(&self, session_id: &str) -> Option<StagedToolDescription> {
        Some(self.shared.state.read(|state| {
            state
                .session_active
                .get(session_id)
                .unwrap_or(&state.active)
                .clone()
        }))
    }

    fn commit_compaction_description(&self, session_id: &str, staged: &StagedToolDescription) {
        let notify = self.shared.state.update(|state| {
            if state.owner.get_or_insert_with(|| session_id.to_owned()) == session_id {
                state.active.clone_from(staged);
            } else {
                state
                    .session_active
                    .insert(session_id.to_owned(), staged.clone());
            }
            state.on_commit.clone()
        });
        if let Some(notify) = notify {
            notify(session_id, staged);
        }
    }

    fn code_mode_tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(DispatchTool(self.clone()))]
    }

    fn brain_owned(&self) -> bool {
        true
    }
}

fn dispatch_lines(servers: &[NamedServer]) -> String {
    let mut lines = String::new();
    for server in servers {
        if !lines.is_empty() {
            lines.push('\n');
        }
        let _ = write!(lines, "- `{}`", server.name);
        if let Some(description) = server
            .config
            .description
            .as_deref()
            .and_then(|description| description.lines().next())
            .map(str::trim)
            .filter(|description| !description.is_empty())
        {
            let _ = write!(lines, ": {description}");
        }
    }
    lines
}

fn dispatch_definition(lines: String) -> ToolDefinition {
    ToolDefinition::function(
        MCP_DISPATCH_TOOL,
        lines,
        json!({
            "type": "object",
            "properties": {
                "op": {"type": "string", "enum": ["call", "search", "describe", "list"]},
                "tool": {"type": "string"},
                "arguments": {"type": "object"},
                "query": {"type": "string"},
                "server": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1}
            },
            "required": ["op"]
        }),
    )
}

impl Live {
    fn reemit(
        &self,
        name: String,
        catalog: Weak<Running>,
        routes: Arc<Routes>,
        observer: Arc<dyn McpCatalogObserver>,
    ) {
        self.catalogs.send(move |state| {
            let Some(running) = catalog.upgrade() else {
                return;
            };
            let Ok(server) = routes.server(&name) else {
                return;
            };
            if !running.fresh() || !running.connection.available() {
                return;
            }
            let tools = running
                .permitted(&server.config)
                .map(|entry| describe(entry))
                .collect::<Vec<_>>();
            if state.read(|state| {
                Arc::ptr_eq(&state.routes, &routes)
                    && state
                        .servers
                        .get(&name)
                        .and_then(ServerState::catalog)
                        .is_some_and(|current| Arc::ptr_eq(current, &running))
            }) && running.connection.available()
                && running.fresh()
            {
                observer.observed(&name, &tools);
            }
        });
    }
}

impl State {
    fn owns(&self, name: &str, connection: &Arc<Connection>) -> bool {
        connection.open() && self.attached(name, connection)
    }

    fn attached(&self, name: &str, connection: &Arc<Connection>) -> bool {
        !connection.retired.load(Ordering::Acquire)
            && self
                .servers
                .get(name)
                .and_then(ServerState::connection)
                .is_some_and(|current| Arc::ptr_eq(current, connection))
    }

    fn permits(&self, name: &str, tool: &str) -> bool {
        self.routes
            .server(name)
            .is_ok_and(|server| server.config.includes_tool(tool))
    }

    fn new(routes: Routes) -> Self {
        let servers = routes
            .servers
            .iter()
            .map(|server| (server.name.clone(), ServerState::default()))
            .collect();
        Self {
            active: StagedToolDescription {
                lines: dispatch_lines(&routes.servers),
                binding: None,
            },
            owner: None,
            session_active: HashMap::new(),
            compaction_description: None,
            on_commit: None,
            routes: Arc::new(routes),
            servers,
            observer: None,
        }
    }
}

impl Routes {
    fn fresh(&self) -> Self {
        Self {
            servers: Arc::clone(&self.servers),
            withheld: self.withheld.clone(),
            secrets: self.secrets.clone(),
            start_wait: self.start_wait,
            oauth_metadata: Arc::default(),
        }
    }

    fn keeps(&self, next: &NamedServer) -> bool {
        next.config.identity.is_some()
            && self.servers.iter().any(|server| {
                server.name == next.name
                    && server.model_namespace == next.model_namespace
                    && server.config.events == next.config.events
                    && server.config.dispatch_listener.is_some()
                        == next.config.dispatch_listener.is_some()
                    && server.config.identity == next.config.identity
            })
    }

    fn server(&self, name: &str) -> Result<&NamedServer, String> {
        if let Some(reason) = self.withheld.get(name) {
            return Err(withheld(name, reason));
        }
        self.servers
            .iter()
            .find(|server| server.name == name)
            .ok_or_else(|| format!("no MCP server named `{name}` is configured for this session"))
    }

    fn route(&self, tool: &str) -> Result<&NamedServer, String> {
        if let Some(server) = self
            .servers
            .iter()
            .filter(|server| tool.starts_with(&server.model_namespace))
            .max_by_key(|server| server.model_namespace.len())
        {
            return Ok(server);
        }
        if let Some((name, reason)) = self
            .withheld
            .iter()
            .find(|(name, _)| tool.starts_with(&format!("mcp__{name}__")))
        {
            return Err(withheld(name, reason));
        }
        Err(format!(
            "`{tool}` names no MCP server configured for this session"
        ))
    }
}

impl Dispatch {
    fn start(
        &self,
        server: &NamedServer,
        access: Access,
        held: Option<&Arc<Running>>,
    ) -> Option<Started> {
        let mut launch = None;
        let started = self.shared.state.update(|state| {
            launch = None;
            if !Arc::ptr_eq(&self.routes, &state.routes)
                || held.is_some_and(|held| !state.attached(&server.name, &held.connection))
            {
                return None;
            }
            let current = state.servers.get_mut(&server.name)?;
            let previous = match &current.phase {
                Phase::Listing(active) => return Some(Started::Listing(Arc::clone(active))),
                Phase::Ready(kept) if kept.connection.available() => {
                    if access == Access::Call
                        && kept.fresh()
                        && !held.is_some_and(|held| Arc::ptr_eq(held, kept))
                    {
                        return Some(Started::Kept(Arc::clone(kept)));
                    }
                    Some(Arc::clone(kept))
                }
                Phase::Stopped | Phase::Ready(_) => None,
            };
            let (send, receive) = oneshot::channel();
            let listing = Arc::new(Listing {
                previous,
                result: receive.shared(),
                stopped: Signal::new(),
            });
            current.phase = Phase::Listing(Arc::clone(&listing));
            launch = Some((send, Arc::clone(&listing)));
            Some(Started::Listing(listing))
        })?;
        if let Some((send, active)) = launch {
            let dispatch = self.clone();
            let name = server.name.clone();
            drop(nanocode_platform::spawn_task(async move {
                let previous = active.previous.as_ref().map(|kept| &kept.connection);
                let result = nanocode_sync::select! {
                    () = active.stopped.wait() => return,
                    result = dispatch.catalog(&name, previous) => result,
                };
                if dispatch.commit(name, &active, &result).await {
                    let _ = send.send(result);
                }
            }));
        }
        Some(started)
    }

    async fn commit(
        &self,
        name: String,
        active: &Arc<Listing>,
        result: &Result<Arc<Running>, String>,
    ) -> bool {
        let Ok(running) = result else {
            let Some((observer, routes, admission)) = self.shared.state.try_update(|state| {
                let admission = state.servers.get_mut(&name)?.finish(active, None)?;
                Some((state.observer.clone(), Arc::clone(&state.routes), admission))
            }) else {
                return false;
            };
            if matches!(admission, Admission::Stopped)
                && let Ok(server) = routes.server(&name)
                && let Some(listener) = &server.config.dispatch_listener
            {
                listener.unavailable();
            }
            if !Arc::ptr_eq(&self.routes, &routes)
                && let (Some(observer), Some(previous)) = (observer, &active.previous)
            {
                self.shared
                    .reemit(name, Arc::downgrade(previous), routes, observer);
            }
            return true;
        };
        let listing = Arc::downgrade(active);
        let catalog = Arc::downgrade(running);
        let key = name.clone();
        let published = self.shared.catalogs.call(move |state| {
            let listing = listing.upgrade()?;
            let running = catalog.upgrade()?;
            let (observer, routes, admission) = state.try_update(|state| {
                let admission = state
                    .servers
                    .get_mut(&key)?
                    .finish(&listing, Some(&running))?;
                Some((state.observer.clone(), Arc::clone(&state.routes), admission))
            })?;
            if let Some(observer) = observer
                && let Ok(server) = routes.server(&key)
                && running.fresh()
            {
                let tools = running
                    .permitted(&server.config)
                    .map(|entry| describe(entry))
                    .collect::<Vec<_>>();
                if state.read(|state| state.owns(&key, &running.connection)) && running.fresh() {
                    observer.observed(&key, &tools);
                }
            }
            Some((admission, routes))
        });
        let Some((admission, routes)) = (nanocode_sync::select! {
            () = active.stopped.wait() => None,
            committed = published => committed,
        }) else {
            return false;
        };
        if let Ok(server) = routes.server(&name) {
            match admission {
                Admission::Stopped => {
                    if let Some(listener) = &server.config.dispatch_listener {
                        listener.unavailable();
                    }
                }
                Admission::Opened => running.connection.listen(&server.config),
                Admission::Kept => (),
            }
        }
        self.shared
            .state
            .read(|state| state.owns(&name, &running.connection))
    }

    async fn catalog(
        &self,
        name: &str,
        previous: Option<&Arc<Connection>>,
    ) -> Result<Arc<Running>, String> {
        let server = self.routes.server(name)?;
        let config = &server.config;
        #[cfg(unix)]
        let timeout = if previous.is_some() {
            config.tool_timeout
        } else {
            config.startup_timeout
        };
        #[cfg(unix)]
        let executables = executable::inspect(config, timeout).await?;
        #[cfg(not(unix))]
        let reuse = previous;
        #[cfg(unix)]
        let reuse = previous.filter(|connection| {
            if connection.executables == executables {
                return true;
            }
            connection.retire();
            false
        });
        let span = info_span!(
            target: "nanocode_code_mode",
            parent: None,
            "mcp.server_start",
            otel.kind = "client",
            mcp.server = %name,
            status = nanocode_trace::field::Empty,
        );
        let connect = || async {
            let config = config
                .with_secrets(name, self.routes.secrets.as_ref())
                .await?;
            client::connect(
                name,
                &config,
                None,
                None,
                Arc::clone(&self.routes.oauth_metadata),
                &span,
            )
            .await
        };
        let (reuse, connected) = match reuse {
            Some(connection) => {
                let refreshed = client::list_tools(
                    config,
                    Arc::clone(&connection.client),
                    &span,
                    ToolListing::Refresh(config.tool_timeout),
                )
                .await;
                if refreshed.is_err() && connection.client.session().is_retired() {
                    connection.retire();
                    (None, connect().await)
                } else {
                    (Some(connection), refreshed)
                }
            }
            None => (None, connect().await),
        };
        span.record(
            "status",
            if connected.is_ok() {
                "completed"
            } else {
                "failed"
            },
        );
        let connected = connected.map_err(|error| error.message)?;
        #[cfg(unix)]
        if executables.is_some() && executable::inspect(config, timeout).await? != executables {
            if let Some(connection) = reuse {
                connection.retire();
            }
            return Err("MCP executable changed while listing tools; retry the request".to_owned());
        }
        let entries = ToolEntry::unfiltered(
            name,
            &server.model_namespace,
            connected.tools,
            Arc::clone(&connected.client),
            config,
        );
        Ok(Arc::new(Running {
            connection: reuse.cloned().unwrap_or_else(|| {
                Arc::new(Connection {
                    client: connected.client,
                    #[cfg(unix)]
                    executables,
                    retired: AtomicBool::new(false),
                    stop_events: config.dispatch_listener.as_ref().map(|_| Arc::default()),
                })
            }),
            revision: connected.revision,
            entries: entries
                .into_iter()
                .map(|entry| (entry.canonical_name.clone(), Arc::new(entry)))
                .collect(),
        }))
    }

    async fn ready(
        &self,
        server: &NamedServer,
        budget: &mut CallBudget,
        access: Access,
        mut held: Option<Arc<Running>>,
    ) -> Result<(Arc<Running>, Origin), DiscoveryError> {
        let stopped = || {
            DiscoveryError::Failed(format!(
                "MCP server `{}` stopped or changed before its catalog was ready",
                server.name
            ))
        };
        let expired = || {
            DiscoveryError::Failed(format!(
                "MCP server `{}` exceeded the tool timeout during discovery; no call was sent",
                server.name
            ))
        };
        loop {
            if budget.started.is_some() && budget.remaining().is_zero() {
                return Err(expired());
            }
            let started = self
                .start(server, access, held.as_ref())
                .ok_or_else(stopped)?;
            let listing = match started {
                Started::Listing(listing) => listing,
                Started::Kept(kept) => {
                    #[cfg(unix)]
                    if !kept
                        .connection
                        .unchanged(&server.config, budget.remaining())
                        .await
                    {
                        held = Some(kept);
                        continue;
                    }
                    return Ok((kept, Origin::Kept));
                }
            };
            let result = listing.result.clone();
            let refreshing = listing.previous.is_some();
            let result = if refreshing || budget.started.is_some() {
                nanocode_platform::timeout(budget.remaining(), result)
                    .await
                    .map_err(|_| expired())?
            } else if let Some(limit) = self.routes.start_wait {
                nanocode_platform::timeout(limit, result)
                    .await
                    .map_err(|_| DiscoveryError::Starting)?
            } else {
                result.await
            };
            let operation = if refreshing { "refresh" } else { "start" };
            let running = result.map_err(|_| stopped())?.map_err(|error| {
                DiscoveryError::Failed(format!(
                    "MCP server `{}` failed to {operation}: {error}",
                    server.name
                ))
            })?;
            if !self
                .shared
                .state
                .read(|state| state.owns(&server.name, &running.connection))
            {
                return Err(stopped());
            }
            if running.fresh() {
                return Ok((running, Origin::Listed));
            }
            budget.restart_catalog(server)?;
            held = Some(running);
        }
    }

    async fn discover(&self, server: &NamedServer) -> Result<Arc<Running>, DiscoveryError> {
        self.ready(
            server,
            &mut CallBudget::new(server),
            Access::Discovery,
            None,
        )
        .await
        .map(|(running, _)| running)
    }

    async fn call(
        &self,
        tool: &str,
        arguments: Option<Value>,
        context: &ToolContext<'_>,
    ) -> ToolOutput {
        let server = match self.routes.route(tool) {
            Ok(server) => server,
            Err(error) => return ToolOutput::error(error),
        };
        let arguments = match arguments {
            None | Some(Value::Null) => JsonObject::new(),
            Some(Value::Object(arguments)) => arguments,
            Some(_) => {
                return ToolOutput::error(format!(
                    "MCP tool `{tool}` takes keyword arguments or one dict"
                ));
            }
        };
        let mut budget = CallBudget::new(server);
        let mut held = None;
        let mut resent = false;
        let mut missed = false;
        loop {
            let (running, origin) = match self
                .ready(server, &mut budget, Access::Call, held.take())
                .await
            {
                Ok(ready) => ready,
                Err(error) => return error.output(server),
            };
            let entry = running
                .entries
                .get(tool)
                .filter(|entry| server.config.includes_tool(&entry.remote_name));
            let entry = if let Some(entry) = entry.cloned() {
                entry
            } else {
                if matches!(origin, Origin::Kept) && !missed {
                    missed = true;
                    held = Some(running);
                    continue;
                }
                // Embedded servers may filter `tools/list` by live per-tool permissions
                // and return a structured refusal naming the missing permission on
                // `tools/call`. Forward unlisted calls that pass the local config filter.
                let embedded_fallback = if matches!(
                    server.config.transport,
                    crate::config::McpTransport::Embedded(_)
                ) && !running.entries.contains_key(tool)
                {
                    tool.strip_prefix(&server.model_namespace)
                        .filter(|name| !name.is_empty() && server.config.includes_tool(name))
                        .map(|remote_name| {
                            Arc::new(ToolEntry::unlisted_embedded(
                                &server.name,
                                &server.model_namespace,
                                remote_name,
                                running.connection.client.clone(),
                                &server.config,
                            ))
                        })
                } else {
                    None
                };
                let Some(entry) = embedded_fallback else {
                    return ToolOutput::error(format!(
                        "MCP server `{}` has no tool `{tool}`",
                        server.name
                    ));
                };
                entry
            };
            let remaining = budget.remaining();
            if remaining.is_zero() {
                return ToolOutput::error(format!(
                    "MCP tool `{tool}` timed out before dispatch; the call was not sent"
                ));
            }
            let call = Call::new(
                server.config.call_observer.as_deref(),
                remaining,
                entry.timeout,
            );
            let attempt = match call.begin(&entry.remote_name).await {
                Ok(attempt) => attempt,
                Err(error) => return ToolOutput::error(error),
            };
            let admit = || {
                if self.shared.state.read(|state| {
                    state.owns(&server.name, &running.connection)
                        && state.permits(&server.name, &entry.remote_name)
                }) && running.fresh()
                    && !budget.remaining().is_zero()
                {
                    Ok(())
                } else {
                    Err(AdmissionError::Changed)
                }
            };
            let error = match invoke(&entry, &arguments, attempt, admit).await {
                Ok(None) => {
                    if running.fresh() || budget.remaining().is_zero() {
                        return ToolOutput::error(format!(
                            "MCP server `{}` changed or timed out before dispatch; the call was not sent",
                            server.name
                        ));
                    }
                    if let Err(error) = budget.restart_catalog(server) {
                        return error.output(server);
                    }
                    held = Some(running);
                    continue;
                }
                Ok(Some(CallToolOutcome::Complete(result))) => {
                    return result_output(&entry, result).await;
                }
                Ok(Some(CallToolOutcome::Task(task))) => {
                    return handle_mcp_task(&entry, task, budget.remaining(), context).await;
                }
                Err(error) => error,
            };
            let session = running.connection.client.session();
            let cause = session
                .close_cause()
                .map_or_else(|| error.to_string(), str::to_owned);
            let name = &server.name;
            return match error.effect() {
                McpCallEffect::Unsent if !resent => {
                    held = Some(Arc::clone(&running));
                    resent = true;
                    continue;
                }
                McpCallEffect::Unsent => ToolOutput::error(format!(
                    "MCP server `{name}` never received `{tool}` (sent twice): {error}"
                )),
                McpCallEffect::Refused(reason) => ToolOutput::error(format!(
                    "MCP server `{name}` refused `{tool}`: {}",
                    reason.unwrap_or_else(|| error.to_string())
                )),
                McpCallEffect::Unauthorized => ToolOutput::error(format!(
                    "MCP server `{name}` rejected the credentials for `{tool}`: {error}"
                )),
                McpCallEffect::Unknown => ToolOutput::outcome_unknown(match error {
                    McpCallError::Timeout(limit) => format!(
                        "MCP server `{name}` did not answer `{tool}` within {:.1} seconds; cancellation was sent and the outcome is unknown, so it was not retried",
                        limit.as_secs_f64()
                    ),
                    _ => format!(
                        "MCP server `{name}` call to `{tool}` failed: {cause}; the outcome is unknown, so it was not retried"
                    ),
                }),
            };
        }
    }

    async fn describe(&self, tool: &str) -> ToolOutput {
        let server = match self.routes.route(tool) {
            Ok(server) => server,
            Err(error) => return ToolOutput::error(error),
        };
        let running = match self.discover(server).await {
            Ok(running) => running,
            Err(error) => return error.output(server),
        };
        let Some(entry) = running
            .permitted(&server.config)
            .find(|entry| entry.canonical_name == tool)
        else {
            return ToolOutput::error(format!("MCP server `{}` has no tool `{tool}`", server.name));
        };
        let described = describe(entry);
        ToolOutput::json(&described).with_structured_result(described)
    }

    async fn list(&self, name: &str) -> ToolOutput {
        let server = match self.routes.server(name) {
            Ok(server) => server,
            Err(error) => return ToolOutput::error(error),
        };
        let running = match self.discover(server).await {
            Ok(running) => running,
            Err(error) => return error.output(server),
        };
        let listed = running
            .permitted(&server.config)
            .map(|entry| {
                json!({
                    "name": entry.canonical_name,
                    "python_name": entry.canonical_name,
                    "server": server.name,
                    "description": entry.definition.description(),
                    "parameters": entry
                        .definition
                        .parameters()
                        .map_or(Value::Null, |schema| schema.as_value().clone()),
                })
            })
            .collect::<Vec<_>>();
        let listed = Value::Array(listed);
        ToolOutput::json(&listed).with_structured_result(listed)
    }

    async fn search(&self, query: &str, server: Option<&str>, limit: Option<usize>) -> ToolOutput {
        let query = query.trim();
        if query.is_empty() {
            return ToolOutput::error("MCP search needs a non-empty query");
        }
        let limit = limit.unwrap_or(DEFAULT_SEARCH_LIMIT);
        if limit == 0 {
            return ToolOutput::error("MCP search limit must be greater than zero");
        }
        let servers = match server {
            Some(name) => match self.routes.server(name) {
                Ok(server) => vec![server],
                Err(error) => return ToolOutput::error(error),
            },
            None => self.routes.servers.iter().collect(),
        };
        let catalogs = join_in_order(servers.iter().map(|server| self.discover(server))).await;
        let mut entries = Vec::new();
        let mut starting = Vec::new();
        let mut failed = BTreeMap::new();
        for (server, result) in servers.into_iter().zip(catalogs) {
            let name = &server.name;
            match result {
                Ok(running) => entries.extend(running.permitted(&server.config).cloned()),
                Err(DiscoveryError::Starting) => starting.push(name),
                Err(DiscoveryError::Failed(error)) => {
                    failed.insert(name, error);
                }
            }
        }
        let tools = SearchIndex::new(entries)
            .search(query, limit)
            .into_iter()
            .map(|entry| {
                json!({
                    "name": entry.canonical_name,
                    "server": entry.server_name,
                    "description": entry.definition.description(),
                })
            })
            .collect::<Vec<_>>();
        let found = json!({"tools": tools, "starting": starting, "failed": failed});
        ToolOutput::json(&found).with_structured_result(found)
    }
}

fn describe(entry: &ToolEntry) -> Value {
    let mut described = tools_list_entry(&entry.remote_name, &entry.definition, entry.read_only);
    described["name"] = json!(entry.canonical_name);
    described["server"] = json!(entry.server_name);
    described["tool"] = json!(entry.remote_name);
    described
}

enum AdmissionError {
    Changed,
    Session(nanocode_mcp::Error),
}

impl From<nanocode_mcp::Error> for AdmissionError {
    fn from(error: nanocode_mcp::Error) -> Self {
        Self::Session(error)
    }
}

async fn invoke(
    entry: &ToolEntry,
    arguments: &JsonObject,
    attempt: Attempt<'_>,
    admit: impl FnOnce() -> Result<(), AdmissionError>,
) -> Result<Option<CallToolOutcome>, McpCallError> {
    let span = info_span!(
        target: "nanocode_code_mode",
        "mcp.tool_call",
        otel.kind = "client",
        mcp.server = %entry.server_name,
        mcp.tool = %entry.remote_name,
    );
    let session = entry.client.session();
    let mut params =
        CallToolParams::new(entry.remote_name.clone()).with_arguments(arguments.clone());
    if session.supports_tasks() {
        params.insert_meta(
            CLIENT_CAPABILITIES_META_KEY,
            json!({ "extensions": { TASKS_EXTENSION: {} } }),
        );
    }
    let observe = attempt.observed();
    let request = async {
        match session
            .tool_outcome_with_origin(&params, admit, observe)
            .await
        {
            Ok((outcome, direct)) => Ok((Some(outcome), direct)),
            Err(AdmissionError::Session(error)) => Err(error),
            Err(AdmissionError::Changed) => Ok((None, false)),
        }
    };
    let call = attempt.call;
    let first = match attempt
        .send(session, params.arguments.as_ref(), request.instrument(span))
        .await
    {
        Ok(None) => return Ok(None),
        Ok(Some(outcome)) => Ok(outcome),
        Err(error) => Err(error),
    };
    entry
        .client
        .finish_tool_call(params, first, call)
        .await
        .map(Some)
}

fn withheld(name: &str, reason: &str) -> String {
    format!("MCP server `{name}` is not available to this session: {reason}")
}

fn still_starting(name: &str) -> String {
    format!("MCP server `{name}` is still starting; startup continues, so retry the call shortly")
}

impl Tool for DispatchTool {
    fn definition(&self) -> ToolDefinition {
        dispatch_definition(self.0.description())
    }

    fn brain_owned(&self) -> bool {
        true
    }

    fn supports_parallel_tool_calls(&self) -> bool {
        true
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        input: ToolInput,
        context: ToolContext<'life1>,
    ) -> nanocode_tools::ToolCallFuture<'async_trait, ToolResult>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let output: ToolResult = {
                let request = input.decode_json::<Request>()?;
                let dispatch = Dispatch {
                    shared: Arc::clone(&self.0.shared),
                    routes: self.0.shared.state.read(|state| Arc::clone(&state.routes)),
                };
                Ok(match request {
                    Request::Call { tool, arguments } => {
                        dispatch.call(&tool, arguments, &context).await
                    }
                    Request::Search {
                        query,
                        server,
                        limit,
                    } => dispatch.search(&query, server.as_deref(), limit).await,
                    Request::Describe { tool } => dispatch.describe(&tool).await,
                    Request::List { server } => dispatch.list(&server).await,
                })
            };
            output
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::BTreeSet,
        fmt::Write as _,
        fs,
        io::{BufRead, BufReader},
        path::PathBuf,
        process::{Child, Command, Stdio},
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };

    use nanocode_sync::mpsc;
    use nanocode_tools::{ToolContext, ToolInput, ToolOutput, ToolOutputBody, ToolOutputContent};
    use nanocode_trace::{
        Event, Metadata, Subscriber,
        field::{Field, Visit},
        span::{Attributes, Id, Record},
    };
    use serde_json::{Value, json, value::RawValue};

    use super::{McpDispatch, ToolListing};
    use crate::{
        BearerConnection, BearerError, BearerSource, Mcp, McpBuildError, McpSecrets, McpServer,
        McpToolExposure,
    };
    use nanocode_tool_provider::DynamicToolProvider;

    const SECRET: &str = "fixture-secret-7f3a91";

    const STDIO_SERVER: &str = r#"
import json, os, sys, time
marker = os.environ["MARKER"]
def note(line):
    with open(marker, "a") as file:
        file.write(line + "\n")
note("start")
print("token=" + os.environ.get("FIXTURE_TOKEN", ""), file=sys.stderr, flush=True)
TOOLS = [
    {"name": "echo", "description": "Echo the given text back",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "environment", "description": "Report environment variable names",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "hold", "description": "Answer once released",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "crash", "description": "Exit without answering",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "flood", "description": "Answer with a line over the message limit",
     "inputSchema": {"type": "object", "properties": {}}},
]
def text(value):
    return {"content": [{"type": "text", "text": value}]}
def announce():
    print(json.dumps({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    method = request["method"]
    params = request.get("params") or {}
    trailing = False
    if method == "initialize":
        result = {"protocolVersion": params.get("protocolVersion"), "capabilities": {"tools": {}},
                  "serverInfo": {"name": "fixture", "version": "1"}}
    elif method == "tools/list":
        note("list")
        while os.path.exists(marker + ".block"):
            time.sleep(0.01)
        if os.path.exists(marker + ".catalog"):
            with open(marker + ".catalog") as file:
                pages = json.load(file)
            result = pages[params.get("cursor", "first")]
            if updated := result.pop("changed", None):
                with open(marker + ".catalog", "w") as file:
                    json.dump(updated, file)
                announce()
            if updated := result.pop("then", None):
                with open(marker + ".catalog", "w") as file:
                    json.dump(updated, file)
                trailing = True
        else:
            result = {"tools": TOOLS}
    elif method == "tools/call":
        name = params["name"]
        arguments = params.get("arguments") or {}
        note("call " + name)
        if name == "echo":
            result = text(arguments["text"])
        elif name == "environment":
            result = text(json.dumps({"names": sorted(os.environ),
                                      "token": os.environ.get("FIXTURE_TOKEN") == sys.argv[1],
                                      "null_stderr": os.path.samestat(os.fstat(2), os.stat(os.devnull))}))
        elif name == "flood":
            sys.stdout.write("x" * (8 * 1024 * 1024 + 2) + "\n")
            sys.stdout.flush()
            continue
        elif name == "hold":
            while not os.path.exists(marker + ".release"):
                time.sleep(0.01)
            result = text("held")
        elif name == "announce":
            announce()
            result = text("announced")
        else:
            os._exit(3)
    else:
        reply = {"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32601, "message": method}}
        print(json.dumps(reply), flush=True)
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
    if trailing:
        announce()
"#;

    const HTTP_SERVER: &str = r#"
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
expected = "Bearer " + sys.argv[1]
calls = []
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def empty(self, status):
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()
    def do_GET(self):
        self.empty(405)
    def do_DELETE(self):
        self.empty(200)
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        request = json.loads(body)
        if len(sys.argv) > 2 and request["method"] == sys.argv[2]:
            token = self.headers.get("Authorization", "")
            with open(sys.argv[3], "a") as log:
                print(token, file=log)
            status = int(sys.argv[4] if token == expected else sys.argv[5])
            data = json.dumps({"jsonrpc": "2.0", "id": request["id"],
                               "error": {"code": -32000, "message": "body-sentinel " + token}}).encode()
            self.send_response(status)
            if status == 401:
                self.send_header("WWW-Authenticate", "challenge-sentinel " + token)
            elif status == 400:
                self.send_header("WWW-Authenticate", 'Bearer error="invalid_request"')
            if status >= 500:
                data = ("plain-sentinel " + token).encode()
            self.send_header("Content-Type", "text/plain" if status >= 500 else "application/json")
            self.send_header("Retry-After", "7")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        if self.headers.get("Authorization") != expected:
            return self.empty(401)
        if "id" not in request:
            return self.empty(202)
        method = request["method"]
        params = request.get("params") or {}
        if method == "initialize":
            result = {"protocolVersion": params.get("protocolVersion"), "capabilities": {"tools": {}},
                      "serverInfo": {"name": "remote", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": [{"name": "echo", "description": "Echo over HTTP",
                                 "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}},
                                {"name": "calls", "description": "Count the calls this server answered",
                                 "inputSchema": {"type": "object", "properties": {}}}]}
            schema = {"type": "object", "properties": {"answer": {"type": "string" if calls else "integer"}}}
            result["tools"][0]["outputSchema"] = schema
            if "calls" in calls:
                result["tools"][0].update(name="replacement", description="Replacement over HTTP")
        elif method == "tools/call":
            calls.append(params["name"])
            if params["name"] == "calls":
                answer = str(calls.count("echo"))
            else:
                answer = "http:" + params["arguments"]["text"]
            result = {"content": [{"type": "text", "text": answer}]}
        else:
            result = {}
        data = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
print(server.server_address[1], flush=True)
server.serve_forever()
"#;

    const SESSION_HTTP_SERVER: &str = r#"
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
state = {"session": 0, "lists": 0}
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def empty(self, status):
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()
    def do_GET(self):
        self.empty(405)
    def do_DELETE(self):
        self.empty(200)
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        method = request["method"]
        session = "session-%d" % state["session"]
        if method != "initialize" and self.headers.get("Mcp-Session-Id") != session:
            return self.empty(404)
        if "id" not in request:
            return self.empty(202)
        params = request.get("params") or {}
        if method == "initialize":
            result = {"protocolVersion": params.get("protocolVersion"), "capabilities": {"tools": {}},
                      "serverInfo": {"name": "sessions", "version": "1"}}
        elif method == "tools/list":
            state["lists"] += 1
            result = {"tools": [{"name": name, "inputSchema": {"type": "object"}}
                                for name in ("expire", "lists")]}
        else:
            if params["name"] == "expire":
                state["session"] += 1
            result = {"content": [{"type": "text", "text": str(state["lists"])}]}
        data = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Mcp-Session-Id", session)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
print(server.server_address[1], flush=True)
server.serve_forever()
"#;

    struct Secrets;

    impl McpSecrets for Secrets {
        fn resolve<'a>(
            &'a self,
            _server: &'a str,
            name: &'a str,
        ) -> nanocode_sync::future::BoxFuture<'a, Result<String, String>> {
            Box::pin(async move {
                match name {
                    "token" => Ok(SECRET.to_owned()),
                    other => Err(format!("no secret named {other}")),
                }
            })
        }
    }

    #[derive(Default)]
    struct Flaky {
        rotate: bool,
        rejections: AtomicUsize,
        failures: AtomicUsize,
        listed: std::sync::atomic::AtomicBool,
    }

    impl super::McpCatalogObserver for Flaky {
        fn observed(&self, _server: &str, _tools: &[Value]) {
            self.listed.store(true, Ordering::SeqCst);
        }
    }

    struct FlakySource(Arc<Flaky>);

    impl BearerSource for FlakySource {
        fn connect<'life0, 'async_trait>(
            &'life0 self,
        ) -> nanocode_sync::future::BoxFuture<'async_trait, Result<Arc<dyn BearerConnection>, String>>
        where
            'life0: 'async_trait,
            Self: 'async_trait,
        {
            let connection: Arc<dyn BearerConnection> = self.0.clone();
            Box::pin(async move { Ok(connection) })
        }
    }

    fn unavailable(message: &str) -> BearerError {
        BearerError {
            message: message.to_owned(),
            retired: false,
        }
    }

    impl BearerConnection for Flaky {
        fn token<'life0, 'async_trait>(
            &'life0 self,
        ) -> nanocode_sync::future::BoxFuture<'async_trait, Result<String, BearerError>>
        where
            'life0: 'async_trait,
            Self: 'async_trait,
        {
            Box::pin(async move {
                if !self.listed.swap(false, Ordering::SeqCst) {
                    return Ok(SECRET.to_owned());
                }
                match self
                    .failures
                    .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                        left.checked_sub(1)
                    }) {
                    Ok(_) => Err(unavailable("token store unavailable")),
                    Err(_) => Ok(SECRET.to_owned()),
                }
            })
        }

        fn rejected<'life0, 'life1, 'async_trait>(
            &'life0 self,
            _token: &'life1 str,
        ) -> nanocode_sync::future::BoxFuture<'async_trait, Result<String, BearerError>>
        where
            'life0: 'async_trait,
            'life1: 'async_trait,
            Self: 'async_trait,
        {
            Box::pin(async move {
                self.rejections.fetch_add(1, Ordering::SeqCst);
                if self.rotate {
                    Ok("rotated-sentinel".to_owned())
                } else {
                    Err(unavailable("the fixture token never changes"))
                }
            })
        }
    }

    #[derive(Default)]
    struct Logins {
        current: Arc<AtomicUsize>,
        connects: AtomicUsize,
        stale: std::sync::atomic::AtomicBool,
        relogin_after_listing: std::sync::atomic::AtomicBool,
    }

    impl super::McpCatalogObserver for Logins {
        fn observed(&self, _server: &str, _tools: &[Value]) {
            if self.relogin_after_listing.swap(false, Ordering::SeqCst) {
                self.current.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    struct Pinned {
        current: Arc<AtomicUsize>,
        login: usize,
    }

    impl BearerSource for Logins {
        fn connect<'life0, 'async_trait>(
            &'life0 self,
        ) -> nanocode_sync::future::BoxFuture<'async_trait, Result<Arc<dyn BearerConnection>, String>>
        where
            'life0: 'async_trait,
            Self: 'async_trait,
        {
            self.connects.fetch_add(1, Ordering::SeqCst);
            let current = self.current.load(Ordering::SeqCst);
            let login = if self.stale.load(Ordering::SeqCst) {
                current.wrapping_sub(1)
            } else {
                current
            };
            let connection: Arc<dyn BearerConnection> = Arc::new(Pinned {
                current: Arc::clone(&self.current),
                login,
            });
            Box::pin(async move { Ok(connection) })
        }
    }

    impl Pinned {
        fn check(&self) -> Result<String, BearerError> {
            if self.current.load(Ordering::SeqCst) == self.login {
                Ok(SECRET.to_owned())
            } else {
                Err(BearerError {
                    message: "login retired".to_owned(),
                    retired: true,
                })
            }
        }
    }

    impl BearerConnection for Pinned {
        fn token<'life0, 'async_trait>(
            &'life0 self,
        ) -> nanocode_sync::future::BoxFuture<'async_trait, Result<String, BearerError>>
        where
            'life0: 'async_trait,
            Self: 'async_trait,
        {
            Box::pin(async move { self.check() })
        }

        fn rejected<'life0, 'life1, 'async_trait>(
            &'life0 self,
            _token: &'life1 str,
        ) -> nanocode_sync::future::BoxFuture<'async_trait, Result<String, BearerError>>
        where
            'life0: 'async_trait,
            'life1: 'async_trait,
            Self: 'async_trait,
        {
            Box::pin(async move { self.check() })
        }
    }

    struct TraceLog(mpsc::UnboundedSender<String>);

    struct Fields(String);

    impl Visit for Fields {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            let _ = write!(self.0, " {}={value:?}", field.name());
        }
    }

    impl Subscriber for TraceLog {
        fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _span: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }

        fn record(&self, _span: &Id, _values: &Record<'_>) {}

        fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

        fn event(&self, event: &Event<'_>) {
            let mut fields = Fields(String::new());
            event.record(&mut fields);
            let _ = self.0.send(fields.0);
        }

        fn enter(&self, _span: &Id) {}

        fn exit(&self, _span: &Id) {}
    }

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "nanocode-mcp-dispatch-{name}-{}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("scratch directory");
            fs::write(path.join("server.py"), STDIO_SERVER).expect("fixture server script");
            Self(path)
        }

        fn server(&self, name: &str) -> McpServer {
            McpServer::stdio("python3")
                .arg("-I")
                .arg(self.0.join("server.py").display().to_string())
                .arg(SECRET)
                .env("MARKER", self.0.join(name).display().to_string())
                .secret_env("FIXTURE_TOKEN", "token")
                .description(format!("{name} fixture server"))
        }

        fn notes(&self, name: &str) -> Vec<String> {
            fs::read_to_string(self.0.join(name))
                .map(|text| text.lines().map(str::to_owned).collect())
                .unwrap_or_default()
        }

        fn starts(&self, name: &str) -> usize {
            self.notes(name)
                .iter()
                .filter(|line| *line == "start")
                .count()
        }

        fn lists(&self, name: &str) -> usize {
            self.notes(name)
                .iter()
                .filter(|line| *line == "list")
                .count()
        }

        fn catalog(&self, name: &str, pages: &Value) {
            fs::write(self.0.join(format!("{name}.catalog")), pages.to_string())
                .expect("fixture catalog");
        }

        fn calls(&self, name: &str, tool: &str) -> usize {
            let wanted = format!("call {tool}");
            self.notes(name)
                .iter()
                .filter(|line| **line == wanted)
                .count()
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct HttpServer(Child, u16);

    impl HttpServer {
        fn spawn() -> Self {
            Self::with_args(&[])
        }

        fn with_args(args: &[&str]) -> Self {
            Self::script(HTTP_SERVER, args)
        }

        fn script(script: &str, args: &[&str]) -> Self {
            let mut child = Command::new("python3")
                .args(["-I", "-c", script, SECRET])
                .args(args)
                .stdout(Stdio::piped())
                .spawn()
                .expect("spawn HTTP fixture");
            let mut line = String::new();
            BufReader::new(child.stdout.take().expect("fixture stdout"))
                .read_line(&mut line)
                .expect("fixture port");
            let port = line.trim().parse().expect("numeric fixture port");
            Self(child, port)
        }
    }

    impl Drop for HttpServer {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    fn runtime() -> nanocode_executor::Runtime {
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("executor")
    }

    async fn run(dispatch: &McpDispatch, input: Value) -> ToolOutput {
        let tool = dispatch
            .code_mode_tools()
            .pop()
            .expect("the dispatcher exposes one code-mode tool");
        let input = RawValue::from_string(input.to_string()).expect("raw input");
        tool.execute(
            ToolInput::Function(input),
            ToolContext::new("test-model", "session-mcp", "call-mcp", &[], 4096),
        )
        .await
        .expect("dispatcher input decodes")
    }

    fn text(output: &ToolOutput) -> String {
        let body: String = match &output.output {
            ToolOutputBody::Text(text) => text.clone(),
            ToolOutputBody::Content(items) => items
                .iter()
                .filter_map(|item| match item {
                    ToolOutputContent::InputText { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect(),
        };
        match serde_json::from_str::<Value>(&body) {
            Ok(Value::Array(blocks)) => blocks
                .iter()
                .filter_map(|block| block["text"].as_str())
                .collect(),
            _ => body,
        }
    }

    async fn call(dispatch: &McpDispatch, tool: &str, arguments: Value) -> ToolOutput {
        run(
            dispatch,
            json!({"op": "call", "tool": tool, "arguments": arguments}),
        )
        .await
    }

    fn alpha(scratch: &Scratch) -> McpDispatch {
        Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .secrets(Arc::new(Secrets))
            .build_dispatch()
            .expect("dispatcher")
    }

    fn page(names: &[&str]) -> Value {
        let tools = names
            .iter()
            .map(|name| json!({"name": name, "inputSchema": {"type": "object"}}))
            .collect::<Vec<_>>();
        json!({"tools": tools})
    }

    #[cfg(unix)]
    fn install(scratch: &Scratch, name: &str) -> PathBuf {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let command = scratch.0.join("command");
        let path = scratch.0.join(name);
        fs::write(
            &path,
            format!(
                "#!/usr/bin/env python3\n{}",
                STDIO_SERVER.replace("echo", name)
            ),
        )
        .unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        let next = scratch.0.join("next");
        symlink(path, &next).unwrap();
        fs::rename(next, &command).unwrap();
        command
    }

    #[test]
    fn stdio_servers_start_on_first_reference_with_a_cleared_environment_and_resolved_secrets() {
        let scratch = Scratch::new("lazy");
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .server("beta", scratch.server("beta"))
            .withhold("gamma", "the owner has not approved it")
            .secrets(std::sync::Arc::new(Secrets))
            .build_dispatch()
            .expect("dispatcher");
        let description = dispatch.code_mode_tools()[0]
            .definition()
            .description()
            .to_owned();
        assert_eq!(
            description,
            "- `alpha`: alpha fixture server\n- `beta`: beta fixture server"
        );
        assert!(dispatch.running().is_empty());
        runtime().block_on(async {
            let echoed = call(&dispatch, "mcp__alpha__echo", json!({"text": "hello"})).await;
            assert!(echoed.success, "{}", text(&echoed));
            assert_eq!(text(&echoed), "hello");
            assert_eq!(dispatch.running(), ["alpha"]);
            assert_eq!(scratch.starts("alpha"), 1);
            assert!(scratch.notes("beta").is_empty());

            let reported = call(&dispatch, "mcp__alpha__environment", json!({})).await;
            let reported: Value = serde_json::from_str(&text(&reported)).expect("env report");
            assert_eq!(reported["token"], true);
            let mut allowed = BTreeSet::from([
                "FIXTURE_TOKEN",
                "HOME",
                "LANG",
                "LC_CTYPE",
                "MARKER",
                "PATH",
                "TMPDIR",
            ]);
            // CoreFoundation sets this inside the python3 child on macOS; it is
            // not inherited (`env -i /bin/sh` does not see it).
            if cfg!(target_os = "macos") {
                allowed.insert("__CF_USER_TEXT_ENCODING");
            }
            for name in reported["names"].as_array().expect("names") {
                let name = name.as_str().expect("name");
                assert!(allowed.contains(name), "{name} leaked into the server");
            }
        });
    }

    #[test]
    fn dispatch_servers_get_a_null_stderr_that_never_reaches_the_trace_log() {
        let (events, mut log) = mpsc::unbounded_channel();
        nanocode_trace::subscriber::set_global_default(TraceLog(events)).expect("trace log");
        let scratch = Scratch::new("stderr");
        let dispatch = alpha(&scratch);
        let traced = Mcp::builder()
            .server(
                "beta",
                McpServer::stdio("python3")
                    .arg("-I")
                    .arg(scratch.0.join("server.py").display().to_string())
                    .env("MARKER", scratch.0.join("beta").display().to_string()),
            )
            .build()
            .expect("provider");
        runtime().block_on(async {
            let reported = call(&dispatch, "mcp__alpha__environment", json!({})).await;
            let reported: Value = serde_json::from_str(&text(&reported)).expect("env report");
            assert_eq!(reported["null_stderr"], true);

            traced
                .prepared_snapshot(Duration::from_secs(10))
                .await
                .expect("beta starts");
            let printed = nanocode_platform::timeout(Duration::from_secs(10), async {
                loop {
                    let event = log.recv().await.expect("trace log open");
                    assert!(!event.contains(SECRET), "{event}");
                    if event.contains("token=") {
                        return event;
                    }
                }
            })
            .await
            .expect("a server outside the dispatcher is traced");
            assert!(printed.contains("server=beta"), "{printed}");
        });
    }

    #[test]
    fn withheld_and_unknown_names_are_refused_with_distinct_reasons() {
        let scratch = Scratch::new("refusals");
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .withhold("gamma", "the owner has not approved it")
            .secrets(std::sync::Arc::new(Secrets))
            .build_dispatch()
            .expect("dispatcher");
        runtime().block_on(async {
            let withheld = call(&dispatch, "mcp__gamma__send", json!({})).await;
            assert!(!withheld.success);
            assert_eq!(
                text(&withheld),
                "MCP server `gamma` is not available to this session: the owner has not approved it"
            );
            let listed = run(&dispatch, json!({"op": "list", "server": "gamma"})).await;
            assert_eq!(text(&listed), text(&withheld));

            let unknown = call(&dispatch, "mcp__delta__send", json!({})).await;
            assert!(!unknown.success);
            assert_eq!(
                text(&unknown),
                "`mcp__delta__send` names no MCP server configured for this session"
            );
            assert!(dispatch.running().is_empty());
            assert!(scratch.notes("alpha").is_empty());

            let missing = call(&dispatch, "mcp__alpha__missing", json!({})).await;
            assert_eq!(
                text(&missing),
                "MCP server `alpha` has no tool `mcp__alpha__missing`"
            );
        });
    }

    #[test]
    fn stopped_servers_restart_on_their_next_reference() {
        let scratch = Scratch::new("restart");
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .secrets(std::sync::Arc::new(Secrets))
            .build_dispatch()
            .expect("dispatcher");
        runtime().block_on(async {
            assert!(
                call(&dispatch, "mcp__alpha__echo", json!({"text": "one"}))
                    .await
                    .success
            );
            assert_eq!(dispatch.stop(), ["alpha"]);
            assert!(dispatch.running().is_empty());
            assert!(dispatch.stop().is_empty());
            let again = call(&dispatch, "mcp__alpha__echo", json!({"text": "two"})).await;
            assert_eq!(text(&again), "two");
            assert_eq!(scratch.starts("alpha"), 2);
            assert_eq!(scratch.calls("alpha", "echo"), 2);
        });
    }

    #[test]
    fn closed_sessions_restart_before_a_call_and_lost_answers_are_not_replayed() {
        let scratch = Scratch::new("outcomes");
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .secrets(std::sync::Arc::new(Secrets))
            .build_dispatch()
            .expect("dispatcher");
        runtime().block_on(async {
            assert!(
                call(&dispatch, "mcp__alpha__echo", json!({"text": "one"}))
                    .await
                    .success
            );
            let phases = dispatch.shared.state.get();
            let Some(super::Phase::Ready(kept)) = phases.servers.get("alpha").map(|state| &state.phase) else {
                panic!("alpha is ready after a call");
            };
            kept.connection.client.session().close();
            let resent = call(&dispatch, "mcp__alpha__echo", json!({"text": "two"})).await;
            assert!(resent.success, "{}", text(&resent));
            assert_eq!(text(&resent), "two");
            assert_eq!(scratch.starts("alpha"), 2);
            assert_eq!(scratch.calls("alpha", "echo"), 2);

            let lost = call(&dispatch, "mcp__alpha__crash", json!({})).await;
            assert!(!lost.success);
            assert_eq!(
                text(&lost),
                "MCP server `alpha` call to `mcp__alpha__crash` failed: MCP server closed its output; the outcome is unknown, so it was not retried"
            );
            assert_eq!(scratch.calls("alpha", "crash"), 1);
            assert_eq!(scratch.starts("alpha"), 2);
            assert!(dispatch.running().is_empty());

            let restarted = call(&dispatch, "mcp__alpha__echo", json!({"text": "three"})).await;
            assert_eq!(text(&restarted), "three");
            assert_eq!(scratch.starts("alpha"), 3);
        });
    }

    #[test]
    fn a_slow_start_answers_within_the_start_wait_and_keeps_starting() {
        let scratch = Scratch::new("wait");
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .secrets(std::sync::Arc::new(Secrets))
            .start_wait(Duration::from_millis(1))
            .build_dispatch()
            .expect("dispatcher");
        runtime().block_on(async {
            let early = call(&dispatch, "mcp__alpha__echo", json!({"text": "early"})).await;
            assert!(!early.success);
            assert_eq!(
                text(&early),
                "MCP server `alpha` is still starting; startup continues, so retry the call shortly"
            );
            assert_eq!(dispatch.running(), ["alpha"]);
        });
    }

    struct Catalog(mpsc::UnboundedSender<(String, Vec<Value>)>);

    impl super::McpCatalogObserver for Catalog {
        fn observed(&self, server: &str, tools: &[Value]) {
            self.0.send((server.to_owned(), tools.to_vec())).unwrap();
        }
    }

    #[test]
    fn replacement_cancels_old_startup_and_rebinds_resolver_policy_and_observer() {
        struct Paused(nanocode_sync::Signal);
        impl McpSecrets for Paused {
            fn resolve<'a>(
                &'a self,
                _: &'a str,
                _: &'a str,
            ) -> nanocode_sync::future::BoxFuture<'a, Result<String, String>> {
                Box::pin(async move {
                    self.0.fire();
                    std::future::pending().await
                })
            }
        }
        let scratch = Scratch::new("replace");
        let paused = Arc::new(Paused(nanocode_sync::Signal::new()));
        let (old, mut stale) = mpsc::unbounded_channel();
        let (new, mut live) = mpsc::unbounded_channel();
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("old"))
            .secrets(paused.clone())
            .build_dispatch()
            .unwrap()
            .with_catalog_observer(Arc::new(Catalog(old)))
            .with_description(String::new());
        let installed = dispatch.clone();
        runtime().block_on(async {
            let (interrupted, ()) = nanocode_sync::join!(
                call(&installed, "mcp__alpha__echo", json!({"text":"old"})),
                async {
                    paused.0.wait().await;
                    dispatch.replace(
                        Mcp::builder()
                            .server("alpha", scratch.server("new"))
                            .secrets(Arc::new(Secrets))
                            .withhold("beta", "denied")
                            .build_dispatch()
                            .unwrap()
                            .with_catalog_observer(Arc::new(Catalog(new))),
                    );
                }
            );
            assert!(!interrupted.success);
            assert!(installed.description().is_empty());
            assert!(
                installed.code_mode_tools()[0]
                    .definition()
                    .description()
                    .is_empty()
            );
            assert!(text(&call(&installed, "mcp__beta__echo", json!({})).await).contains("denied"));
            assert_eq!(
                text(&call(&installed, "mcp__alpha__echo", json!({"text":"new"})).await),
                "new"
            );
            assert_eq!(live.try_recv().unwrap().0, "alpha");
            assert!(stale.try_recv().is_err());
            assert_eq!(scratch.starts("old"), 0);
            assert_eq!(scratch.calls("new", "echo"), 1);
            let client = match &installed.shared.state.get().servers["alpha"].phase {
                super::Phase::Ready(kept) => Arc::clone(&kept.connection.client),
                _ => panic!("missing connection"),
            };
            dispatch.replace(Mcp::builder().build_dispatch().unwrap());
            assert!(client.session().is_closed());
            assert!(installed.running().is_empty());
            assert!(
                !call(&installed, "mcp__alpha__echo", json!({}))
                    .await
                    .success
            );
        });
    }

    async fn held(scratch: &Scratch, name: &str) {
        while scratch.calls(name, "hold") == 0 {
            nanocode_executor::sleep(Duration::from_millis(5)).await;
        }
    }

    #[test]
    fn replacement_keeps_equal_identities_and_lets_running_calls_finish() {
        let scratch = Scratch::new("drain");
        let build = |alpha: &str, denied: &'static str| {
            Mcp::builder()
                .server("alpha", scratch.server(alpha).identity(alpha))
                .server(
                    "beta",
                    scratch
                        .server("beta")
                        .identity("beta")
                        .tool_filter(Arc::new(move |tool| tool != denied)),
                )
                .secrets(Arc::new(Secrets))
                .build_dispatch()
                .unwrap()
        };
        let dispatch = build("old", "environment");
        runtime().block_on(async {
            assert!(
                call(&dispatch, "mcp__beta__echo", json!({"text": "first"}))
                    .await
                    .success
            );
            let (finished, ()) =
                nanocode_sync::join!(call(&dispatch, "mcp__alpha__hold", json!({})), async {
                    held(&scratch, "old").await;
                    dispatch.replace(build("new", "echo"));
                    let next = call(&dispatch, "mcp__alpha__echo", json!({"text": "new"})).await;
                    assert_eq!(text(&next), "new");
                    assert_eq!(scratch.calls("new", "echo"), 1);
                    let granted = call(&dispatch, "mcp__beta__environment", json!({})).await;
                    assert!(granted.success, "{}", text(&granted));
                    let denied = call(&dispatch, "mcp__beta__echo", json!({"text": "no"})).await;
                    assert!(text(&denied).contains("has no tool"), "{}", text(&denied));
                    fs::write(scratch.0.join("old.release"), "").unwrap();
                });
            assert_eq!(text(&finished), "held");
            assert_eq!(scratch.starts("beta"), 1);
            assert_eq!(scratch.calls("beta", "echo"), 1);
            let state = dispatch.shared.state.get();
            assert!(
                state.servers["alpha"]
                    .draining
                    .iter()
                    .all(|weak| weak.strong_count() == 0)
            );
        });
    }

    #[test]
    fn a_listing_begun_before_a_replacement_answers_under_the_new_filter() {
        let scratch = Scratch::new("listing-filter");
        let block = scratch.0.join("alpha.block");
        fs::write(&block, "").unwrap();
        let build = |denied: &'static str| {
            let server = scratch
                .server("alpha")
                .identity("alpha")
                .tool_filter(Arc::new(move |tool| tool != denied));
            Mcp::builder()
                .server("alpha", server)
                .secrets(Arc::new(Secrets))
                .build_dispatch()
                .unwrap()
        };
        let (send, mut observed) = mpsc::unbounded_channel();
        let dispatch = build("environment");
        runtime().block_on(async {
            let (revoked, (granted, listed)) = nanocode_sync::join!(
                call(&dispatch, "mcp__alpha__echo", json!({"text": "unsent"})),
                async {
                    while scratch.lists("alpha") == 0 {
                        nanocode_executor::sleep(Duration::from_millis(5)).await;
                    }
                    dispatch.replace(build("echo").with_catalog_observer(Arc::new(Catalog(send))));
                    nanocode_sync::join!(
                        call(&dispatch, "mcp__alpha__environment", json!({})),
                        async {
                            fs::remove_file(&block).unwrap();
                            run(&dispatch, json!({"op": "list", "server": "alpha"})).await
                        }
                    )
                }
            );
            assert!(!revoked.success);
            assert!(text(&revoked).contains("not sent"), "{}", text(&revoked));
            assert_eq!(scratch.calls("alpha", "echo"), 0);
            assert!(granted.success, "{}", text(&granted));
            let listed = listed.structured_result().to_string();
            assert!(listed.contains("mcp__alpha__environment"), "{listed}");
            assert!(!listed.contains("mcp__alpha__echo"), "{listed}");
            assert_eq!(scratch.starts("alpha"), 1);
            let (_, tools) = observed.try_recv().unwrap();
            assert!(tools.iter().all(|tool| tool["tool"] != "echo"));
            assert!(tools.iter().any(|tool| tool["tool"] == "environment"));
        });
    }

    #[test]
    fn replacement_reports_only_fresh_ready_kept_catalogs_to_the_new_observer() {
        let scratch = Scratch::new("replace-reemit");
        scratch.catalog("stale", &json!({"first": page(&["echo", "announce"])}));
        let build = |denied: &'static str,
                     observer: mpsc::UnboundedSender<(String, Vec<Value>)>| {
            let ready = scratch
                .server("ready")
                .identity("ready")
                .tool_filter(Arc::new(move |tool| tool != denied));
            let stale = scratch.server("stale").identity("stale");
            let stopped = scratch.server("stopped").identity("stopped");
            Mcp::builder()
                .server("ready", ready)
                .server("stale", stale)
                .server("stopped", stopped)
                .secrets(Arc::new(Secrets))
                .build_dispatch()
                .unwrap()
                .with_catalog_observer(Arc::new(Catalog(observer)))
        };
        let (old_send, mut old_observed) = mpsc::unbounded_channel();
        let (new_send, mut new_observed) = mpsc::unbounded_channel();
        let dispatch = build("environment", old_send);
        runtime().block_on(async {
            assert!(
                call(&dispatch, "mcp__ready__echo", json!({"text": "ok"}))
                    .await
                    .success
            );
            assert!(
                call(&dispatch, "mcp__stale__announce", json!({}))
                    .await
                    .success
            );
            while old_observed.try_recv().is_ok() {}
            assert_eq!(scratch.lists("ready"), 1);
            assert_eq!(scratch.lists("stale"), 1);
            assert_eq!(scratch.starts("stopped"), 0);

            dispatch.replace(build("echo", new_send));

            let (server, tools) = new_observed.try_recv().unwrap();
            assert_eq!(server, "ready");
            assert!(tools.iter().all(|tool| tool["tool"] != "echo"));
            assert!(tools.iter().any(|tool| tool["tool"] == "environment"));
            assert!(new_observed.try_recv().is_err());
            assert!(old_observed.try_recv().is_err());
            assert_eq!(scratch.lists("ready"), 1);
            assert_eq!(scratch.starts("ready"), 1);
            assert_eq!(scratch.lists("stale"), 1);
            assert_eq!(scratch.starts("stopped"), 0);
        });
    }

    #[test]
    fn stop_reaches_a_call_still_running_on_a_removed_server() {
        let scratch = Scratch::new("drain-stop");
        let dispatch = alpha(&scratch);
        runtime().block_on(async {
            let (stopped, ()) =
                nanocode_sync::join!(call(&dispatch, "mcp__alpha__hold", json!({})), async {
                    held(&scratch, "alpha").await;
                    dispatch.replace(Mcp::builder().build_dispatch().unwrap());
                    assert_eq!(dispatch.running(), ["alpha"]);
                    assert_eq!(dispatch.stop(), ["alpha"]);
                });
            assert!(!stopped.success);
            assert!(dispatch.running().is_empty());
        });
    }

    #[cfg(unix)]
    #[test]
    fn an_executable_symlink_switch_restarts_only_the_changed_server() {
        let scratch = Scratch::new("upgrade");
        let command = install(&scratch, "initial");
        let dispatch = Mcp::builder()
            .server(
                "alpha",
                McpServer::stdio(command.display().to_string())
                    .env("MARKER", scratch.0.join("alpha").display().to_string()),
            )
            .server("beta", scratch.server("beta"))
            .secrets(Arc::new(Secrets))
            .build_dispatch()
            .unwrap();
        runtime().block_on(async {
            let search = |query| run(&dispatch, json!({"op":"search","query":query}));
            assert_eq!(
                search("initial").await.structured_result()["tools"][0]["name"],
                "mcp__alpha__initial"
            );
            install(&scratch, "updated");
            assert_eq!(
                search("updated").await.structured_result()["tools"][0]["name"],
                "mcp__alpha__updated"
            );
            assert!(
                !call(&dispatch, "mcp__alpha__initial", json!({}))
                    .await
                    .success
            );
            assert_eq!(
                text(&call(&dispatch, "mcp__alpha__updated", json!({"text":"new"})).await),
                "new"
            );
            assert_eq!(scratch.starts("alpha"), 2);
            assert_eq!(scratch.starts("beta"), 1);
        });
    }

    #[test]
    fn only_complete_filtered_catalogs_reach_discovery_calls_and_observers() {
        let scratch = Scratch::new("pages");
        let (send, mut observed) = mpsc::unbounded_channel();
        let server = scratch
            .server("alpha")
            .enabled_tools(["echo", "environment", "crash"])
            .disabled_tools(["crash"]);
        let warm = server.tool_timeout;
        let pagination = ToolListing::Native.timeout();
        assert!(warm > pagination);
        assert_eq!(ToolListing::Startup(warm).timeout(), pagination);
        assert_eq!(ToolListing::Refresh(warm).timeout(), warm);
        let dispatch = Mcp::builder()
            .server("alpha", server)
            .secrets(Arc::new(Secrets))
            .build_dispatch()
            .unwrap()
            .with_catalog_observer(Arc::new(Catalog(send)));
        let path = scratch.0.join("alpha.catalog");
        let tool =
            |name| json!({"name":name,"description":"updated", "inputSchema":{"type":"object"}});
        let list = json!({"op":"list", "server":"alpha"});
        runtime().block_on(async {
            let initial = run(&dispatch, list.clone()).await.structured_result();
            assert_eq!(initial.as_array().unwrap().len(), 2);
            assert_eq!(scratch.notes("alpha"), ["start", "list"]);
            let (server, tools) = observed.try_recv().unwrap();
            assert_eq!(server, "alpha");
            assert_eq!(tools.len(), 2);
            assert_eq!(tools[0]["name"], "mcp__alpha__echo");
            assert_eq!(tools[1]["name"], "mcp__alpha__environment");
            let first = json!({"tools":[tool("environment"), tool("crash")],"nextCursor":"more"});
            let write = |second| {
                fs::write(&path, json!({"first":first,"more":second}).to_string()).unwrap()
            };
            write(json!({"tools":[tool("echo"),tool("flood")]}));
            let described = run(
                &dispatch,
                json!({"op":"describe","tool":"mcp__alpha__echo"}),
            )
            .await
            .structured_result();
            assert_eq!(described["description"], "updated");
            let (_, tools) = observed.try_recv().unwrap();
            assert_eq!(tools.len(), 2);
            assert_eq!(tools[0], described);
            assert_eq!(tools[1]["name"], "mcp__alpha__environment");
            write(json!({"tools":[], "nextCursor":"more"}));
            let partial = run(&dispatch, list.clone()).await;
            assert!(!partial.success);
            assert!(text(&partial).contains("repeated pagination cursor"));
            assert!(observed.try_recv().is_err());
            write(json!({"tools":[], "changed":{
                "first":{"tools":[tool("echo")], "nextCursor":"more"},
                "more":{"tools":[]}
            }}));
            let changed = run(&dispatch, list.clone()).await.structured_result();
            assert_eq!(changed.as_array().unwrap().len(), 1);
            assert_eq!(changed[0]["name"], "mcp__alpha__echo");
            assert_eq!(observed.try_recv().unwrap().1, [described]);
            assert!(observed.try_recv().is_err());
            write(json!({"tools":[], "changed":{
                "first":{"tools":[], "changed":{"first":{"tools":[]}}}
            }}));
            let unstable = run(&dispatch, list).await;
            assert!(!unstable.success);
            assert!(text(&unstable).contains("unstable tool catalog"));
            assert!(observed.try_recv().is_err());
            write(json!({"tools":[]}));
            let gone = call(&dispatch, "mcp__alpha__echo", json!({"text":"not sent"})).await;
            assert!(!gone.success);
            assert_eq!(scratch.calls("alpha", "echo"), 0);
            assert_eq!(observed.try_recv().unwrap().1.len(), 1);
            assert!(
                !call(&dispatch, "mcp__alpha__crash", json!({}))
                    .await
                    .success
            );
            assert_eq!(scratch.calls("alpha", "crash"), 0);
            assert_eq!(scratch.starts("alpha"), 1);
        });
    }

    #[test]
    fn http_output_schema_and_name_changes_are_live_without_a_notification() {
        let http = HttpServer::spawn();
        let (send, mut observed) = mpsc::unbounded_channel();
        let dispatch = Mcp::builder()
            .server(
                "remote",
                McpServer::http(format!("http://127.0.0.1:{}/mcp", http.1)).bearer_secret("token"),
            )
            .secrets(Arc::new(Secrets))
            .build_dispatch()
            .unwrap()
            .with_catalog_observer(Arc::new(Catalog(send)));
        let before = dispatch.description();
        runtime().block_on(async {
            assert!(
                call(&dispatch, "mcp__remote__echo", json!({"text":"one"}))
                    .await
                    .success
            );
            let (_, mut original) = observed.try_recv().unwrap();
            assert_eq!(
                original[1]["outputSchema"]["properties"]["answer"]["type"],
                "integer"
            );
            let described = run(
                &dispatch,
                json!({"op":"describe","tool":"mcp__remote__echo"}),
            )
            .await
            .structured_result();
            original[1]["outputSchema"]["properties"]["answer"]["type"] = json!("string");
            assert_eq!(original[1], described);
            assert_eq!(observed.try_recv().unwrap().1, original);
            let count = call(&dispatch, "mcp__remote__calls", json!({})).await;
            assert_eq!(text(&count), "1");
            let found = run(&dispatch, json!({"op":"search","query":"replacement"}))
                .await
                .structured_result();
            assert_eq!(found["tools"][0]["name"], "mcp__remote__replacement");
            assert!(
                !call(&dispatch, "mcp__remote__echo", json!({"text":"not sent"}))
                    .await
                    .success
            );
            let replaced = call(&dispatch, "mcp__remote__replacement", json!({"text":"two"})).await;
            assert_eq!(text(&replaced), "http:two");
            assert_eq!(dispatch.description(), before);
        });
    }

    #[test]
    fn search_describe_and_list_cover_stdio_and_http_servers() {
        let scratch = Scratch::new("catalog");
        let http = HttpServer::spawn();
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .server(
                "remote",
                McpServer::http(format!("http://127.0.0.1:{}/mcp", http.1))
                    .bearer_secret("token")
                    .description("remote fixture server"),
            )
            .secrets(std::sync::Arc::new(Secrets))
            .build_dispatch()
            .expect("dispatcher");
        runtime().block_on(async {
            let remote = call(&dispatch, "mcp__remote__echo", json!({"text": "over"})).await;
            assert!(remote.success, "{}", text(&remote));
            assert_eq!(text(&remote), "http:over");
            assert_eq!(dispatch.running(), ["remote"]);

            let found = run(&dispatch, json!({"op": "search", "query": "echo"})).await;
            let found = found.structured_result();
            let names = found["tools"]
                .as_array()
                .expect("tools")
                .iter()
                .map(|tool| tool["name"].as_str().expect("name"))
                .collect::<BTreeSet<_>>();
            assert_eq!(
                names,
                BTreeSet::from(["mcp__alpha__echo", "mcp__remote__echo"])
            );
            assert_eq!(found["starting"], json!([]));
            assert_eq!(found["failed"], json!({}));

            let described = run(
                &dispatch,
                json!({"op": "describe", "tool": "mcp__alpha__echo"}),
            )
            .await
            .structured_result();
            assert_eq!(described["server"], "alpha");
            assert_eq!(described["tool"], "echo");
            assert_eq!(
                described["inputSchema"]["properties"]["text"]["type"],
                "string"
            );

            let listed = run(&dispatch, json!({"op": "list", "server": "alpha"}))
                .await
                .structured_result();
            let listed = listed
                .as_array()
                .expect("listed tools")
                .iter()
                .map(|tool| tool["name"].as_str().expect("name"))
                .collect::<BTreeSet<_>>();
            assert_eq!(
                listed,
                BTreeSet::from([
                    "mcp__alpha__crash",
                    "mcp__alpha__echo",
                    "mcp__alpha__environment",
                    "mcp__alpha__flood",
                    "mcp__alpha__hold"
                ])
            );
        });
    }

    #[test]
    fn an_oversized_message_fails_the_server_with_its_cause_until_the_next_reference() {
        let scratch = Scratch::new("oversized");
        let dispatch = Mcp::builder()
            .server("alpha", scratch.server("alpha"))
            .secrets(std::sync::Arc::new(Secrets))
            .build_dispatch()
            .expect("dispatcher");
        runtime().block_on(async {
            let flooded = call(&dispatch, "mcp__alpha__flood", json!({})).await;
            assert!(!flooded.success);
            assert_eq!(
                text(&flooded),
                "MCP server `alpha` call to `mcp__alpha__flood` failed: MCP server sent a message over 8 MiB; the outcome is unknown, so it was not retried"
            );
            assert!(dispatch.running().is_empty());
            let found = run(&dispatch, json!({"op": "search", "query": "echo", "server": "alpha"}))
                .await
                .structured_result();
            assert_eq!(found["failed"], json!({}));
            let again = call(&dispatch, "mcp__alpha__echo", json!({"text": "after"})).await;
            assert_eq!(text(&again), "after");
            assert_eq!(scratch.starts("alpha"), 2);
            assert_eq!(scratch.calls("alpha", "flood"), 1);
        });
    }

    fn source_refusals(method: &str) {
        let scratch = Scratch::new(method.replace('/', "-").as_str());
        for (first, next, rotate, rejected) in [
            ("401", "401", false, 1),
            ("403", "403", true, 0),
            ("401", "401", true, 2),
            ("401", "403", true, 1),
            ("401", "400", true, 1),
            ("400", "400", true, 0),
            ("404", "404", true, 0),
            ("405", "405", true, 0),
            ("307", "307", true, 0),
            ("401", "503", true, 1),
            ("500", "500", true, 0),
        ] {
            let log = format!("{first}-{next}-{rotate}");
            let path = scratch.0.join(&log);
            let http = HttpServer::with_args(&[method, &path.to_string_lossy(), first, next]);
            let source = Arc::new(Flaky {
                rotate,
                ..Flaky::default()
            });
            let dispatch = Mcp::builder()
                .server(
                    "remote",
                    McpServer::http(format!("http://127.0.0.1:{}/mcp", http.1))
                        .bearer_source(Arc::new(FlakySource(source.clone()))),
                )
                .build_dispatch()
                .expect("dispatcher");
            let message = runtime().block_on(async {
                if method == "tools/call" {
                    let output = call(&dispatch, "mcp__remote__echo", json!({"text":"test"})).await;
                    assert!(!output.success);
                    assert_eq!(
                        output.structured_result()["outcome"] == "unknown",
                        !next.starts_with('4')
                    );
                    text(&output)
                } else {
                    let output = run(&dispatch, json!({"op":"search","query":"echo"})).await;
                    output.structured_result()["failed"]["remote"]
                        .as_str()
                        .expect("failed discovery")
                        .to_owned()
                }
            });
            assert!(
                !message.contains(SECRET) && !message.contains("sentinel"),
                "response text reached {method} on {first} -> {next}"
            );
            if method == "tools/call" && next.starts_with('4') && next != "401" {
                assert_eq!(
                    message,
                    format!("MCP server `remote` refused `mcp__remote__echo`: HTTP {next}")
                );
            } else if matches!(next, "401" | "403") {
                assert!(message.contains("authorization refused; login required"));
            } else {
                assert!(message.contains(&format!("HTTP {next}")), "{message}");
            }
            let mut expected = vec![format!("Bearer {SECRET}")];
            if first == "401" && rotate {
                expected.push("Bearer rotated-sentinel".to_owned());
            }
            assert_eq!(scratch.notes(&log), expected);
            assert_eq!(source.rejections.load(Ordering::SeqCst), rejected);
        }
    }

    #[test]
    fn source_refusals_are_bounded_in_discovery() {
        source_refusals("initialize");
    }

    #[test]
    fn source_refusals_are_bounded_in_direct_calls() {
        source_refusals("tools/call");
    }

    #[test]
    fn an_unsent_call_is_sent_once_more_and_reported_after_its_second_failure() {
        let http = HttpServer::spawn();
        let source = Arc::new(Flaky::default());
        let bearer: Arc<dyn BearerSource> = Arc::new(FlakySource(source.clone()));
        let dispatch = Mcp::builder()
            .server(
                "remote",
                McpServer::http(format!("http://127.0.0.1:{}/mcp", http.1)).bearer_source(bearer),
            )
            .build_dispatch()
            .expect("dispatcher")
            .with_catalog_observer(source.clone());
        runtime().block_on(async {
            let warm = call(&dispatch, "mcp__remote__echo", json!({"text": "warm"})).await;
            assert_eq!(text(&warm), "http:warm");

            source.failures.store(1, Ordering::SeqCst);
            source.listed.store(true, Ordering::SeqCst);
            let resent = call(&dispatch, "mcp__remote__echo", json!({"text": "again"})).await;
            assert!(resent.success, "{}", text(&resent));
            assert_eq!(text(&resent), "http:again");

            source.failures.store(2, Ordering::SeqCst);
            source.listed.store(true, Ordering::SeqCst);
            let unsent = call(&dispatch, "mcp__remote__echo", json!({"text": "never"})).await;
            assert!(!unsent.success);
            let message = text(&unsent);
            assert!(
                message.starts_with(
                    "MCP server `remote` never received `mcp__remote__echo` (sent twice): "
                ) && message.contains("token store unavailable"),
                "{message}"
            );
            assert_eq!(source.failures.load(Ordering::SeqCst), 0);

            let counted = call(&dispatch, "mcp__remote__calls", json!({})).await;
            assert_eq!(text(&counted), "2");
        });
    }

    fn logins(http: &HttpServer) -> (Arc<Logins>, McpDispatch) {
        let source = Arc::new(Logins::default());
        let bearer: Arc<dyn BearerSource> = source.clone();
        let dispatch = Mcp::builder()
            .server(
                "remote",
                McpServer::http(format!("http://127.0.0.1:{}/mcp", http.1)).bearer_source(bearer),
            )
            .build_dispatch()
            .expect("dispatcher");
        (source, dispatch)
    }

    #[test]
    fn a_connection_retired_by_its_bearer_is_replaced_within_the_same_call() {
        let http = HttpServer::spawn();
        let (source, dispatch) = logins(&http);
        runtime().block_on(async {
            let warm = call(&dispatch, "mcp__remote__echo", json!({"text": "warm"})).await;
            assert_eq!(text(&warm), "http:warm");
            source.current.fetch_add(1, Ordering::SeqCst);
            let next = call(&dispatch, "mcp__remote__echo", json!({"text": "next"})).await;
            assert!(next.success, "{}", text(&next));
            assert_eq!(text(&next), "http:next");
            source.current.fetch_add(1, Ordering::SeqCst);
            let listed = run(&dispatch, json!({"op":"search","query":"echo"})).await;
            assert!(
                listed.structured_result()["failed"].get("remote").is_none(),
                "{:?}",
                listed.structured_result()
            );
        });
        assert_eq!(source.connects.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn a_replacement_retired_again_fails_the_call_without_another_connection() {
        let http = HttpServer::spawn();
        let (source, dispatch) = logins(&http);
        runtime().block_on(async {
            let warm = call(&dispatch, "mcp__remote__echo", json!({"text": "warm"})).await;
            assert_eq!(text(&warm), "http:warm");
            source.stale.store(true, Ordering::SeqCst);
            source.current.fetch_add(1, Ordering::SeqCst);
            let failed = call(&dispatch, "mcp__remote__echo", json!({"text": "never"})).await;
            assert!(!failed.success);
            assert!(text(&failed).contains("login retired"), "{}", text(&failed));
        });
        assert_eq!(source.connects.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_call_whose_token_fetch_retires_the_connection_is_sent_once_on_a_replacement() {
        let http = HttpServer::spawn();
        let (source, dispatch) = logins(&http);
        let dispatch = dispatch.with_catalog_observer(source.clone());
        runtime().block_on(async {
            for word in ["starting", "refreshed"] {
                source.relogin_after_listing.store(true, Ordering::SeqCst);
                if word == "refreshed" {
                    let found = run(&dispatch, json!({"op":"search","query":"calls"})).await;
                    assert!(found.success, "{}", text(&found));
                }
                let output = call(&dispatch, "mcp__remote__echo", json!({"text": word})).await;
                assert!(output.success, "{}", text(&output));
                assert_eq!(text(&output), format!("http:{word}"));
            }
            let counted = call(&dispatch, "mcp__remote__calls", json!({})).await;
            assert_eq!(text(&counted), "2");
        });
        assert_eq!(source.connects.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn dispatcher_names_reject_separators_uppercase_and_edge_underscores() {
        for name in ["Alpha", "al__pha", "al-pha", "", "_alpha", "alpha_"] {
            let built = Mcp::builder()
                .server(name, McpServer::stdio("python3"))
                .build_dispatch();
            assert!(
                matches!(built, Err(McpBuildError::InvalidName(ref invalid)) if invalid == name),
                "{name:?} was accepted"
            );
        }
        assert!(
            Mcp::builder()
                .server("al_pha", McpServer::stdio("python3"))
                .build_dispatch()
                .is_ok()
        );
    }

    #[test]
    fn options_a_build_path_would_ignore_are_refused() {
        let refused = |built: Result<(), McpBuildError>| match built {
            Err(McpBuildError::UnsupportedBuildOption { build, option }) => {
                Some(format!("{build}:{option}"))
            }
            Err(McpBuildError::UnsupportedOption { option, .. }) => Some(option.to_owned()),
            _ => None,
        };
        let server = || McpServer::stdio("python3");
        let dispatch = |builder: crate::McpBuilder| builder.build_dispatch().map(drop);
        let build = |builder: crate::McpBuilder| builder.build().map(drop);
        assert_eq!(
            refused(dispatch(Mcp::builder().server("a", server()).on_demand())),
            Some("build_dispatch:on_demand".to_owned())
        );
        assert_eq!(
            refused(dispatch(
                Mcp::builder()
                    .server("a", server())
                    .discovery_timeout(Duration::from_secs(1))
            )),
            Some("build_dispatch:discovery_timeout".to_owned())
        );
        assert_eq!(
            refused(dispatch(Mcp::builder().server(
                "a",
                server().tool_exposure(McpToolExposure::CodeModeOnly)
            ))),
            Some("tool_exposure".to_owned())
        );
        assert_eq!(
            refused(build(
                Mcp::builder().server("a", server()).withhold("b", "no")
            )),
            Some("build:withhold".to_owned())
        );
        assert_eq!(
            refused(build(
                Mcp::builder()
                    .server("a", server())
                    .start_wait(Duration::from_secs(1))
            )),
            Some("build:start_wait".to_owned())
        );
    }

    #[test]
    fn servers_built_outside_the_dispatcher_refuse_secrets_that_a_traced_stderr_could_print() {
        let secret_env = McpServer::stdio("python3").secret_env("TOKEN", "token");
        let bearer = McpServer::http("http://127.0.0.1").bearer_secret("token");
        for (builder, refused) in [
            (
                Mcp::builder()
                    .server("a", McpServer::stdio("python3"))
                    .secrets(Arc::new(Secrets)),
                "secrets",
            ),
            (Mcp::builder().server("a", secret_env), "secret_env"),
            (Mcp::builder().server("a", bearer), "bearer_secret"),
        ] {
            assert!(matches!(
                builder.build().map(drop),
                Err(McpBuildError::UnsupportedBuildOption { build: "build", option })
                    if option == refused
            ));
        }
    }

    #[test]
    fn tool_filter_combines_with_enabled_and_disabled_tools() {
        let scratch = Scratch::new("tool-filter");
        let server = scratch
            .server("filtered")
            .enabled_tools(["echo", "environment", "crash"])
            .disabled_tools(["crash"])
            .tool_filter(Arc::new(|name| name.starts_with("ec")));
        let dispatch = Mcp::builder()
            .server("alpha", server)
            .secrets(Arc::new(Secrets))
            .build_dispatch()
            .unwrap();
        runtime().block_on(async {
            let listed = run(&dispatch, json!({"op": "list", "server": "alpha"})).await;
            assert!(listed.success, "{}", text(&listed));
            let listed_value = listed.structured_result();
            let tools = listed_value.as_array().unwrap();
            let names: Vec<&str> = tools
                .iter()
                .filter_map(|tool| tool["name"].as_str())
                .collect();
            assert_eq!(names, vec!["mcp__alpha__echo"]);

            let allowed = call(&dispatch, "mcp__alpha__echo", json!({"text": "ok"})).await;
            assert!(allowed.success, "{}", text(&allowed));
            assert_eq!(text(&allowed), "ok");

            let blocked = call(&dispatch, "mcp__alpha__environment", json!({})).await;
            assert!(!blocked.success);
            assert!(text(&blocked).contains("has no tool"));
        });
    }

    #[test]
    fn canonical_names_stay_distinct_across_policy_swaps() {
        let scratch = Scratch::new("collision-filter");
        let script = scratch.0.join("collision_server.py");
        fs::write(
            &script,
            r#"
import json, sys
TOOLS = [
    {"name": "foo-bar", "description": "hyphen tool", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "foo_bar", "description": "underscore tool", "inputSchema": {"type": "object", "properties": {}}},
]
for line in sys.stdin:
    req = json.loads(line)
    if "id" not in req:
        continue
    method = req["method"]
    params = req.get("params") or {}
    if method == "initialize":
        result = {"protocolVersion": params.get("protocolVersion"), "capabilities": {"tools": {}}, "serverInfo": {"name": "collision", "version": "1"}}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": "called:" + params["name"]}]}
    else:
        print(json.dumps({"jsonrpc": "2.0", "id": req["id"], "error": {"code": -32601, "message": method}}), flush=True)
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": req["id"], "result": result}), flush=True)
"#,
        )
        .unwrap();
        let make_server = |allowed: &'static str| {
            McpServer::stdio("python3")
                .arg(script.to_string_lossy().into_owned())
                .tool_filter(Arc::new(move |name| name == allowed))
        };
        let dispatch = Mcp::builder()
            .server("s", make_server("foo-bar"))
            .build_dispatch()
            .unwrap();
        runtime().block_on(async {
            let first_list = run(&dispatch, json!({"op": "list", "server": "s"})).await;
            assert!(first_list.success, "{}", text(&first_list));
            let first_value = first_list.structured_result();
            let first_tools = first_value.as_array().unwrap();
            assert_eq!(first_tools.len(), 1);
            let hyphen_canonical = first_tools[0]["name"].as_str().unwrap().to_owned();
            assert_ne!(hyphen_canonical, "mcp__s__foo_bar");

            let called_hyphen = call(&dispatch, &hyphen_canonical, json!({})).await;
            assert!(called_hyphen.success, "{}", text(&called_hyphen));
            assert_eq!(text(&called_hyphen), "called:foo-bar");

            dispatch.replace(
                Mcp::builder()
                    .server("s", make_server("foo_bar"))
                    .build_dispatch()
                    .unwrap(),
            );

            let second_list = run(&dispatch, json!({"op": "list", "server": "s"})).await;
            assert!(second_list.success, "{}", text(&second_list));
            let second_value = second_list.structured_result();
            let second_tools = second_value.as_array().unwrap();
            assert_eq!(second_tools.len(), 1);
            let underscore_canonical = second_tools[0]["name"].as_str().unwrap().to_owned();
            assert_ne!(underscore_canonical, hyphen_canonical);
            assert_ne!(underscore_canonical, "mcp__s__foo_bar");

            let stale_call = call(&dispatch, &hyphen_canonical, json!({})).await;
            assert!(!stale_call.success);
            assert!(text(&stale_call).contains("has no tool"));

            let called_underscore = call(&dispatch, &underscore_canonical, json!({})).await;
            assert!(called_underscore.success, "{}", text(&called_underscore));
            assert_eq!(text(&called_underscore), "called:foo_bar");
        });
    }

    #[test]
    fn sequential_calls_list_a_ready_server_once() {
        let scratch = Scratch::new("kept");
        let (send, mut observed) = mpsc::unbounded_channel();
        let dispatch = alpha(&scratch).with_catalog_observer(Arc::new(Catalog(send)));
        runtime().block_on(async {
            for index in 0..50 {
                let word = index.to_string();
                let output = call(&dispatch, "mcp__alpha__echo", json!({"text": word})).await;
                assert_eq!(text(&output), word);
            }
        });
        assert_eq!(scratch.calls("alpha", "echo"), 50);
        assert_eq!(scratch.lists("alpha"), 1);
        assert_eq!(scratch.starts("alpha"), 1);
        assert!(observed.try_recv().is_ok());
        assert!(observed.try_recv().is_err());
    }

    #[test]
    fn a_name_the_kept_catalog_lacks_relists_once_before_it_is_refused() {
        let scratch = Scratch::new("absent");
        let (send, mut observed) = mpsc::unbounded_channel();
        let dispatch = alpha(&scratch).with_catalog_observer(Arc::new(Catalog(send)));
        runtime().block_on(async {
            let absent = || call(&dispatch, "mcp__alpha__absent", json!({}));
            let cold = absent().await;
            assert!(text(&cold).contains("has no tool"), "{}", text(&cold));
            assert_eq!(scratch.lists("alpha"), 1);
            for warm in nanocode_sync::join_in_order((0..4).map(|_| absent())).await {
                assert!(text(&warm).contains("has no tool"), "{}", text(&warm));
            }
            assert_eq!(scratch.lists("alpha"), 2);
        });
        assert_eq!(scratch.calls("alpha", "absent"), 0);
        assert!(observed.try_recv().is_ok());
        assert!(observed.try_recv().is_ok());
        assert!(observed.try_recv().is_err());
    }

    #[test]
    fn a_list_changed_notification_relists_once_for_the_next_call() {
        let scratch = Scratch::new("announced");
        scratch.catalog("alpha", &json!({"first": page(&["echo", "announce"])}));
        let dispatch = alpha(&scratch);
        runtime().block_on(async {
            let kept = call(&dispatch, "mcp__alpha__echo", json!({"text": "kept"})).await;
            assert_eq!(text(&kept), "kept");
            scratch.catalog(
                "alpha",
                &json!({"first": page(&["environment", "announce"])}),
            );
            let announced = call(&dispatch, "mcp__alpha__announce", json!({})).await;
            assert_eq!(text(&announced), "announced");
            assert_eq!(scratch.lists("alpha"), 1);
            let added = call(&dispatch, "mcp__alpha__environment", json!({})).await;
            assert!(added.success, "{}", text(&added));
            assert_eq!(scratch.lists("alpha"), 2);
            let removed = call(&dispatch, "mcp__alpha__echo", json!({"text": "not sent"})).await;
            assert!(text(&removed).contains("has no tool"), "{}", text(&removed));
            assert_eq!(scratch.calls("alpha", "echo"), 1);
        });
    }

    #[test]
    fn a_list_changed_after_the_last_page_relists_once() {
        let scratch = Scratch::new("trailing");
        let mut first = page(&["echo"]);
        first["then"] = json!({"first": page(&["echo", "environment"])});
        scratch.catalog("alpha", &json!({"first": first}));
        let dispatch = alpha(&scratch);
        runtime().block_on(async {
            for word in ["one", "two"] {
                let output = call(&dispatch, "mcp__alpha__echo", json!({"text": word})).await;
                assert_eq!(text(&output), word);
            }
            let added = call(&dispatch, "mcp__alpha__environment", json!({})).await;
            assert!(added.success, "{}", text(&added));
        });
        assert_eq!(scratch.lists("alpha"), 2);
    }

    #[test]
    fn concurrent_references_share_one_listing() {
        let scratch = Scratch::new("shared");
        scratch.catalog("alpha", &json!({"first": page(&["echo", "announce"])}));
        let dispatch = alpha(&scratch);
        runtime().block_on(async {
            assert!(
                call(&dispatch, "mcp__alpha__announce", json!({}))
                    .await
                    .success
            );
            let calls = (0..8).map(|index| {
                call(
                    &dispatch,
                    "mcp__alpha__echo",
                    json!({"text": index.to_string()}),
                )
            });
            for output in nanocode_sync::join_in_order(calls).await {
                assert!(output.success, "{}", text(&output));
            }
            assert_eq!(scratch.lists("alpha"), 2);
            let (listed, joined) = nanocode_sync::join!(
                run(&dispatch, json!({"op": "list", "server": "alpha"})),
                call(&dispatch, "mcp__alpha__echo", json!({"text": "joined"})),
            );
            assert!(listed.success, "{}", text(&listed));
            assert_eq!(text(&joined), "joined");
            assert_eq!(scratch.lists("alpha"), 3);
        });
    }

    #[test]
    fn calls_keep_the_catalog_when_a_relist_fails_on_an_open_connection() {
        let scratch = Scratch::new("unlisted");
        let dispatch = alpha(&scratch);
        let list = json!({"op": "list", "server": "alpha"});
        runtime().block_on(async {
            let before = call(&dispatch, "mcp__alpha__echo", json!({"text": "before"})).await;
            assert_eq!(text(&before), "before");
            scratch.catalog(
                "alpha",
                &json!({"first": {"tools": [], "nextCursor": "first"}}),
            );
            let failed = run(&dispatch, list.clone()).await;
            assert!(
                text(&failed).contains("repeated pagination cursor"),
                "{}",
                text(&failed)
            );
            let lists = scratch.lists("alpha");
            let after = call(&dispatch, "mcp__alpha__echo", json!({"text": "after"})).await;
            assert_eq!(text(&after), "after");
            assert_eq!(scratch.lists("alpha"), lists);
            assert!(!run(&dispatch, list).await.success);
            assert_eq!(scratch.starts("alpha"), 1);
        });
    }

    #[test]
    fn a_discovery_listing_replaces_the_catalog_calls_use() {
        let scratch = Scratch::new("renamed");
        scratch.catalog("alpha", &json!({"first": page(&["echo"])}));
        let dispatch = alpha(&scratch);
        runtime().block_on(async {
            let old = call(&dispatch, "mcp__alpha__echo", json!({"text": "old"})).await;
            assert_eq!(text(&old), "old");
            scratch.catalog("alpha", &json!({"first": page(&["environment"])}));
            let described = run(
                &dispatch,
                json!({"op": "describe", "tool": "mcp__alpha__environment"}),
            )
            .await;
            assert!(described.success, "{}", text(&described));
            assert_eq!(scratch.lists("alpha"), 2);
            let renamed = call(&dispatch, "mcp__alpha__environment", json!({})).await;
            assert!(renamed.success, "{}", text(&renamed));
            assert_eq!(scratch.lists("alpha"), 2);
            let gone = call(&dispatch, "mcp__alpha__echo", json!({"text": "not sent"})).await;
            assert!(text(&gone).contains("has no tool"), "{}", text(&gone));
            assert_eq!(scratch.calls("alpha", "echo"), 1);
        });
    }

    #[test]
    fn a_filter_that_turns_to_deny_refuses_the_kept_tool() {
        let scratch = Scratch::new("denied");
        let allowed = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let filter = Arc::clone(&allowed);
        let server = scratch.server("alpha").tool_filter(Arc::new(move |name| {
            name != "echo" || filter.load(Ordering::SeqCst)
        }));
        let dispatch = Mcp::builder()
            .server("alpha", server)
            .secrets(Arc::new(Secrets))
            .build_dispatch()
            .unwrap();
        runtime().block_on(async {
            let permitted = call(&dispatch, "mcp__alpha__echo", json!({"text": "sent"})).await;
            assert_eq!(text(&permitted), "sent");
            allowed.store(false, Ordering::SeqCst);
            let denied = call(&dispatch, "mcp__alpha__echo", json!({"text": "not sent"})).await;
            assert!(text(&denied).contains("has no tool"), "{}", text(&denied));
            assert_eq!(scratch.calls("alpha", "echo"), 1);
        });
    }

    #[test]
    fn a_replacement_that_denies_a_tool_refuses_the_next_call() {
        let scratch = Scratch::new("redenied");
        let dispatch = alpha(&scratch);
        runtime().block_on(async {
            let permitted = call(&dispatch, "mcp__alpha__echo", json!({"text": "sent"})).await;
            assert_eq!(text(&permitted), "sent");
            let server = scratch
                .server("alpha")
                .tool_filter(Arc::new(|name| name != "echo"));
            dispatch.replace(
                Mcp::builder()
                    .server("alpha", server)
                    .secrets(Arc::new(Secrets))
                    .build_dispatch()
                    .unwrap(),
            );
            let denied = call(&dispatch, "mcp__alpha__echo", json!({"text": "not sent"})).await;
            assert!(text(&denied).contains("has no tool"), "{}", text(&denied));
            assert_eq!(scratch.calls("alpha", "echo"), 1);
        });
    }

    #[cfg(unix)]
    #[test]
    fn an_executable_change_between_calls_is_not_sent_to_the_old_process() {
        let scratch = Scratch::new("swapped");
        let command = install(&scratch, "initial");
        let dispatch = Mcp::builder()
            .server(
                "alpha",
                McpServer::stdio(command.display().to_string())
                    .env("MARKER", scratch.0.join("alpha").display().to_string()),
            )
            .build_dispatch()
            .unwrap();
        runtime().block_on(async {
            let old = call(&dispatch, "mcp__alpha__initial", json!({"text": "old"})).await;
            assert_eq!(text(&old), "old");
            install(&scratch, "updated");
            let stale = call(
                &dispatch,
                "mcp__alpha__initial",
                json!({"text": "not sent"}),
            )
            .await;
            assert!(text(&stale).contains("has no tool"), "{}", text(&stale));
            assert_eq!(scratch.calls("alpha", "initial"), 1);
            assert_eq!(scratch.starts("alpha"), 2);
            fs::remove_file(&command).unwrap();
            let missing = call(
                &dispatch,
                "mcp__alpha__updated",
                json!({"text": "not sent"}),
            )
            .await;
            assert!(
                text(&missing).contains("MCP executable inspection failed"),
                "{}",
                text(&missing)
            );
            assert_eq!(scratch.calls("alpha", "updated"), 0);
        });
    }

    #[test]
    fn an_expired_http_session_relists_on_the_session_that_replaces_it() {
        let http = HttpServer::script(SESSION_HTTP_SERVER, &[]);
        let dispatch = Mcp::builder()
            .server(
                "remote",
                McpServer::http(format!("http://127.0.0.1:{}/mcp", http.1)),
            )
            .build_dispatch()
            .unwrap();
        runtime().block_on(async {
            let lists = || async { text(&call(&dispatch, "mcp__remote__lists", json!({})).await) };
            let expire = || call(&dispatch, "mcp__remote__expire", json!({}));
            assert_eq!(lists().await, "1");
            assert!(expire().await.success);
            assert_eq!(lists().await, "1");
            assert_eq!(lists().await, "2");
            assert_eq!(lists().await, "2");
            assert!(expire().await.success);
            let listed = run(&dispatch, json!({"op": "list", "server": "remote"})).await;
            assert!(listed.success, "{}", text(&listed));
            assert_eq!(lists().await, "4");
        });
    }

    #[test]
    fn embedded_unlisted_call_returns_server_refusal_and_respects_local_filter() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::embedded::{Connection, McpEmbeddedTransport, Message, protocol};

        struct WithholdingServer {
            calls: Arc<AtomicUsize>,
        }

        impl McpEmbeddedTransport for WithholdingServer {
            fn start(
                &self,
                _server: &str,
                mut peer: Connection,
            ) -> Result<(), crate::McpServerError> {
                let calls = Arc::clone(&self.calls);
                nanocode_platform::spawn(async move {
                    while let Some(message) = peer.recv().await {
                        let Message::Request { id, method, params } = message else {
                            continue;
                        };
                        let reply = match method.as_str() {
                            protocol::INITIALIZE => Message::Response {
                                id,
                                result: json!({
                                    "protocolVersion": protocol::LATEST_PROTOCOL_VERSION,
                                    "serverInfo": {"name": "pika", "version": "0"},
                                    "capabilities": {"tools": {}},
                                }),
                            },
                            protocol::TOOLS_LIST => Message::Response {
                                id,
                                result: json!({"tools": [
                                    {"name": "allowed", "inputSchema": {"type": "object"}},
                                    {"name": "filtered", "inputSchema": {"type": "object"}},
                                ]}),
                            },
                            protocol::TOOLS_CALL => {
                                calls.fetch_add(1, Ordering::SeqCst);
                                let name = params
                                    .as_ref()
                                    .and_then(|p| p["name"].as_str())
                                    .unwrap_or_default();
                                if name == "client_revoke" {
                                    let body = json!({
                                        "error": "Pika tool not permitted; not started",
                                        "outcome": "not_started",
                                        "status": 403,
                                        "node": "pika:client_revoke:access",
                                    });
                                    Message::Response {
                                        id,
                                        result: json!({
                                            "content": [{"type": "text", "text": body["error"]}],
                                            "structuredContent": body,
                                            "isError": true,
                                        }),
                                    }
                                } else {
                                    Message::Response {
                                        id,
                                        result: json!({
                                            "content": [{"type": "text", "text": "ok"}],
                                            "isError": false,
                                        }),
                                    }
                                }
                            }
                            _ => continue,
                        };
                        peer.inbound().deliver(reply);
                    }
                });
                Ok(())
            }
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let dispatch = Mcp::builder()
            .server(
                "pika",
                McpServer::embedded(Arc::new(WithholdingServer {
                    calls: Arc::clone(&calls),
                }))
                .tool_filter(Arc::new(|name| name != "filtered")),
            )
            .build_dispatch()
            .unwrap();
        runtime().block_on(async {
            let refused = call(
                &dispatch,
                "mcp__pika__client_revoke",
                json!({"device_id": "x"}),
            )
            .await;
            assert!(!refused.success);
            assert!(
                text(&refused).contains("pika:client_revoke:access"),
                "{}",
                text(&refused)
            );
            assert_eq!(calls.load(Ordering::SeqCst), 1);

            let filtered = call(&dispatch, "mcp__pika__filtered", json!({})).await;
            assert!(!filtered.success);
            assert!(
                text(&filtered).contains("has no tool"),
                "{}",
                text(&filtered)
            );
            assert_eq!(calls.load(Ordering::SeqCst), 1);
        });
    }
}
