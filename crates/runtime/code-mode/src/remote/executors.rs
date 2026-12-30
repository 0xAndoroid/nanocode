use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, Weak},
};

use nanocode_sync::Atom;

use serde_json::{Value, json};

use super::{HandDescription, HandEnvironment, HandFacts, HandPermission};
use crate::{
    Tool, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolResult,
    embedded::{
        CodeModeExecution, CodeModeHost, CodeModeHostError, CodeModeObserver, CodeModeUpdate,
        EmbeddedToolMode, HandCalls, HostFuture, NestedToolCall, NestedToolRoute,
    },
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExecutorSelection {
    Local,
    Executor(Arc<str>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExecutorReason {
    ExplicitSession,
    PromptHand,
    OnlyHand,
    Inherited,
    Default,
    Fallback,
    Local,
}

impl fmt::Display for ExecutorReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::ExplicitSession => "explicit session",
            Self::PromptHand => "prompt hand",
            Self::OnlyHand => "only eligible script hand",
            Self::Inherited => "inherited",
            Self::Default => "default",
            Self::Fallback => "fallback",
            Self::Local => "local",
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExecutorReadiness {
    Ready,
    WaitingForReplacement,
    Disconnected,
    ToolsOnly,
}

impl fmt::Display for ExecutorReadiness {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Ready => "ready",
            Self::WaitingForReplacement => "waiting for a replacement hand",
            Self::Disconnected => "disconnected",
            Self::ToolsOnly => "tools only",
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutorSnapshot {
    target: Option<ExecutorSelection>,
    reason: ExecutorReason,
    readiness: ExecutorReadiness,
}

impl ExecutorSnapshot {
    #[must_use]
    pub const fn target(&self) -> Option<&ExecutorSelection> {
        self.target.as_ref()
    }

    #[must_use]
    pub const fn reason(&self) -> ExecutorReason {
        self.reason
    }

    #[must_use]
    pub const fn readiness(&self) -> ExecutorReadiness {
        self.readiness
    }
}

#[derive(Clone)]
pub struct HandRoute {
    pub name: Arc<str>,
    pub host: Option<Arc<dyn CodeModeHost>>,
}

#[derive(Clone)]
pub enum Placement {
    Local,
    Hand(HandRoute),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HandRequestDecision {
    Allow,
    Pending(String),
    Deny(String),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HandCallDecision {
    Allow,
    Refuse(String),
}

pub trait HandAuthorizer: Send + Sync + 'static {
    fn authorize_request<'a>(
        &'a self,
        _session_id: &'a str,
        _hand: &'a str,
        _capability: &'a str,
        _reason: &'a str,
    ) -> HostFuture<'a, HandRequestDecision> {
        Box::pin(async { HandRequestDecision::Allow })
    }

    fn authorize_call<'a>(
        &'a self,
        _session_id: &'a str,
        _hand: &'a str,
        _name: &'a str,
        _input: &'a Value,
    ) -> HostFuture<'a, HandCallDecision> {
        Box::pin(async { HandCallDecision::Allow })
    }
}

#[derive(Clone, Default)]
pub struct CodeModeExecutors {
    state: Arc<Atom<State>>,
    changed: Arc<nanocode_sync::Notify>,
    session: Option<Arc<Entered>>,
}

#[derive(Clone, Copy)]
enum Stop {
    Cancel,
    Preempt,
}

struct Entered {
    session_id: Box<str>,
    root: Option<Box<str>>,
    backend: Option<Box<str>>,
}

impl Entered {
    fn entered(&self, state: &State) -> bool {
        state.idle()
            || state
                .sessions
                .get(&*self.session_id)
                .is_some_and(|session| {
                    session.root == self.root
                        && (self.backend.is_none() || session.backend == self.backend)
                })
    }

    fn enter(&self, state: &mut State) {
        let session = state.sessions.entry(self.session_id.clone()).or_default();
        session.root.clone_from(&self.root);
        if self.backend.is_some() {
            session.backend.clone_from(&self.backend);
        }
    }
}

#[derive(Clone, Default)]
struct State {
    pins: nanocode_sync::Map<Box<str>, Pin>,
    executors: BTreeMap<Arc<str>, Arc<dyn CodeModeHost>>,
    selections: nanocode_sync::Map<Box<str>, SessionSelection>,
    default: Option<Arc<str>>,
    required: Option<Arc<Replacement>>,
    revision: u64,
    fallback: Option<Arc<str>>,
    awaiting: bool,
    sessions: nanocode_sync::Map<Box<str>, Session>,
    authorizer: Option<Arc<dyn HandAuthorizer>>,
}

#[derive(Clone)]
enum Pin {
    Foreground(Weak<dyn CodeModeHost>),
    Fork,
}

impl Pin {
    fn admits(&self, host: &Arc<dyn CodeModeHost>) -> bool {
        match self {
            Self::Foreground(pinned) => pinned.ptr_eq(&Arc::downgrade(host)),
            Self::Fork => false,
        }
    }
}

#[derive(Debug)]
pub enum AttachRefusal {
    Unbound,
    Connected,
    HandChanged,
    Unfit(CodeModeHostError),
}

impl fmt::Display for AttachRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unbound => formatter.write_str("this session was not opened with a hand"),
            Self::Connected => formatter.write_str("this session's hand is still connected"),
            Self::HandChanged => {
                formatter.write_str("the hand's workspace or platform is not this session's")
            }
            Self::Unfit(error) => error.fmt(formatter),
        }
    }
}

struct Replacement {
    name: Arc<str>,
    advertised: Option<Arc<str>>,
    workspace: String,
    facts: HandFacts,
}

impl Replacement {
    fn new(
        name: Arc<str>,
        advertised: Option<&str>,
        host: &dyn CodeModeHost,
    ) -> Result<Self, CodeModeHostError> {
        let facts = host
            .facts()
            .filter(|facts| !facts.description().tools_only && host.runs_cells())
            .ok_or_else(|| CodeModeHostError::unsent("replacement hand must run Code Mode"))?;
        let workspace = facts
            .description()
            .workspace
            .clone()
            .filter(|path| !path.trim().is_empty())
            .ok_or_else(|| {
                CodeModeHostError::unsent("replacement hand must advertise its workspace")
            })?;
        Ok(Self {
            name,
            advertised: advertised.map(Arc::from),
            workspace,
            facts,
        })
    }

    const fn environment(&self) -> Option<&HandEnvironment> {
        self.facts.description().environment.as_ref()
    }

    fn platform(&self) -> Option<&str> {
        self.environment()?.platform.as_deref()
    }

    fn same_hand(&self, other: &Self) -> bool {
        self.name == other.name && self.advertised == other.advertised && self.same_place(other)
    }

    fn same_place(&self, other: &Self) -> bool {
        self.workspace == other.workspace && self.platform() == other.platform()
    }
}

#[derive(Clone)]
enum SessionSelection {
    Explicit(ExecutorSelection),
    PromptHand(Arc<str>),
    OnlyHand(Arc<str>),
}

impl SessionSelection {
    const fn reason(&self) -> ExecutorReason {
        match self {
            Self::Explicit(_) => ExecutorReason::ExplicitSession,
            Self::PromptHand(_) => ExecutorReason::PromptHand,
            Self::OnlyHand(_) => ExecutorReason::OnlyHand,
        }
    }

    const fn executor(&self) -> Option<&Arc<str>> {
        match self {
            Self::Explicit(ExecutorSelection::Local) => None,
            Self::Explicit(ExecutorSelection::Executor(name))
            | Self::PromptHand(name)
            | Self::OnlyHand(name) => Some(name),
        }
    }
}

#[derive(Clone, Default)]
struct Session {
    brain_web: bool,
    root: Option<Box<str>>,
    backend: Option<Box<str>>,
    touched: Vec<Arc<str>>,
    lost: bool,
    cells: Vec<(Box<str>, Option<Arc<str>>)>,
}

impl State {
    fn default_name(&self) -> Option<&Arc<str>> {
        self.required
            .as_ref()
            .map(|binding| &binding.name)
            .or(self.default.as_ref())
    }

    fn idle(&self) -> bool {
        self.executors.is_empty()
            && self.selections.is_empty()
            && self.default.is_none()
            && self.required.is_none()
            && self.fallback.is_none()
            && !self.awaiting
    }

    fn root(&self, session_id: &str) -> Option<&str> {
        self.sessions.get(session_id)?.root.as_deref()
    }

    fn brain_web(&self, session_id: &str) -> bool {
        self.sessions
            .get(session_id)
            .is_some_and(|session| session.brain_web)
    }

    fn backend(&self, session_id: &str) -> Option<Box<str>> {
        self.sessions.get(session_id)?.backend.clone()
    }

    fn session_selection(
        &self,
        session_id: Option<&str>,
        root: Option<&str>,
    ) -> Option<(&SessionSelection, ExecutorReason)> {
        if let Some(selection) = session_id.and_then(|id| self.selections.get(id)) {
            return Some((selection, selection.reason()));
        }
        Some((self.selections.get(root?)?, ExecutorReason::Inherited))
    }

    fn resolve_selection(
        &self,
        selection: Option<(&SessionSelection, ExecutorReason)>,
    ) -> (ExecutorSelection, ExecutorReason) {
        if let Some(required) = &self.required {
            return (
                ExecutorSelection::Executor(Arc::clone(&required.name)),
                ExecutorReason::Default,
            );
        }
        if let Some((selection, reason)) = selection {
            let selection = selection
                .executor()
                .map_or(ExecutorSelection::Local, |name| {
                    ExecutorSelection::Executor(Arc::clone(name))
                });
            return (selection, reason);
        }
        if let Some(name) = self.default.as_ref().filter(|name| {
            self.executors
                .get(*name)
                .is_none_or(|host| host.runs_cells())
        }) {
            return (
                ExecutorSelection::Executor(Arc::clone(name)),
                ExecutorReason::Default,
            );
        }
        if let Some(name) = &self.fallback {
            return (
                ExecutorSelection::Executor(Arc::clone(name)),
                ExecutorReason::Fallback,
            );
        }
        (ExecutorSelection::Local, ExecutorReason::Local)
    }

    fn resolve(&self, session_id: &str) -> ExecutorSelection {
        self.resolve_selection(self.session_selection(Some(session_id), self.root(session_id)))
            .0
    }

    fn awaits_replacement(&self, has_session_selection: bool) -> bool {
        self.awaiting
            && self.required.is_none()
            && !has_session_selection
            && self
                .default
                .as_ref()
                .is_none_or(|name| !self.executors.contains_key(name))
    }

    fn admits(&self, session_id: &str, host: &Arc<dyn CodeModeHost>) -> bool {
        self.pins.get(session_id).is_none_or(|pin| pin.admits(host))
    }

    fn reach(
        &self,
        session_id: &str,
        hand: &str,
    ) -> Result<(Arc<str>, Arc<dyn CodeModeHost>), String> {
        if let Some(required) = &self.required
            && *required.name != *hand
        {
            return Err(format!(
                "only replacement hand `{}` is available",
                required.name
            ));
        }
        let Some((name, host)) = self.executors.get_key_value(hand) else {
            return Err(self.attached());
        };
        if !self.admits(session_id, host) {
            return Err("this session began on another connection".to_owned());
        }
        Ok((Arc::clone(name), Arc::clone(host)))
    }

    fn release_foreground(&mut self) {
        if crate::sim::mutated(crate::sim::Mutation::ForegroundPinKept) {
            return;
        }
        self.pins.retain(|_, pin| matches!(pin, Pin::Fork));
    }

    fn placement(&self, session_id: &str) -> Placement {
        match self.resolve(session_id) {
            ExecutorSelection::Local => Placement::Local,
            ExecutorSelection::Executor(name) => Placement::Hand(HandRoute {
                host: self
                    .executors
                    .get(&name)
                    .filter(|host| self.admits(session_id, host))
                    .cloned(),
                name,
            }),
        }
    }

    fn attached(&self) -> String {
        if self.executors.is_empty() {
            return "no hands are attached".into();
        }
        let names = self
            .executors
            .keys()
            .map(|name| &**name)
            .collect::<Vec<_>>()
            .join(", ");
        format!("attached hands: {names}")
    }

    fn forget_executor(&mut self, name: &str) {
        for (_, places) in self.sessions.iter_mut() {
            places.lost |= places.touched.iter().any(|touched| &**touched == name);
            places.touched.retain(|touched| &**touched != name);
            places
                .cells
                .retain(|(_, place)| place.as_deref() != Some(name));
        }
    }
}

struct Delivered<'o> {
    observer: Option<&'o mut dyn CodeModeObserver>,
    printed: String,
    returned: Vec<String>,
    running: Vec<(String, String)>,
}

impl<'o> Delivered<'o> {
    #[must_use]
    fn new(observer: Option<&'o mut dyn CodeModeObserver>) -> Self {
        Self {
            observer,
            printed: String::new(),
            returned: Vec::new(),
            running: Vec::new(),
        }
    }

    fn returned(call: &NestedToolCall) -> String {
        let result = &call.structured_result;
        let outcome =
            if result["outcome_unknown"] == true && call.route() == NestedToolRoute::McpDispatch {
                "outcome unknown; do not retry".to_owned()
            } else if result["outcome"] == "committed_result_unavailable"
                && call.route() == NestedToolRoute::McpDispatch
            {
                "committed; result unavailable; do not retry".to_owned()
            } else {
                match result.get("exit_code").and_then(Value::as_i64) {
                    Some(code) => format!("exit code {code}"),
                    None if call.success => "returned".to_owned(),
                    None => "failed".to_owned(),
                }
            };
        let output = match &call.output {
            crate::ToolOutputBody::Text(text) => text.clone(),
            crate::ToolOutputBody::Content(content) => content
                .iter()
                .filter_map(|item| match item {
                    crate::ToolOutputContent::InputText { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        };
        format!(
            "\n- {} {outcome} after {:.1} s:\n{}",
            call.name,
            std::time::Duration::from_nanos(call.duration_ns).as_secs_f64(),
            output.trim_end()
        )
    }

    #[must_use]
    fn summary(&self) -> String {
        let mut text = String::new();
        if !self.printed.is_empty() {
            text.push_str("\nThe script printed before this:\n");
            text.push_str(self.printed.trim_end());
        }
        if !self.returned.is_empty() {
            text.push_str(&format!(
                "\n{} nested call(s) returned before this:",
                self.returned.len()
            ));
            for returned in &self.returned {
                text.push_str(returned);
            }
        }
        if !self.running.is_empty() {
            let names = self
                .running
                .iter()
                .map(|(_, name)| name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            text.push_str(&format!(
                "\nStill running, with an unknown outcome: {names}. Check what each did before calling it again."
            ));
        }
        text
    }
}

impl CodeModeObserver for Delivered<'_> {
    fn update(&mut self, update: CodeModeUpdate<'_>) {
        self.update_routed(update, NestedToolRoute::Direct);
    }

    fn update_routed(&mut self, update: CodeModeUpdate<'_>, route: NestedToolRoute) {
        match &update {
            CodeModeUpdate::NestedCallStarted { call_id, name, .. } => {
                self.running
                    .push(((*call_id).to_owned(), (*name).to_owned()));
            }
            CodeModeUpdate::NestedCallCompleted(call) => {
                self.running.retain(|(call_id, _)| *call_id != call.call_id);
                self.returned.push(Self::returned(call));
            }
            CodeModeUpdate::Notification(notification) => {
                if !self.printed.is_empty() {
                    self.printed.push('\n');
                }
                self.printed.push_str(&notification.text);
            }
        }
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.update_routed(update, route);
        }
    }

    fn completed(&mut self) {
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.completed();
        }
    }

    fn cell_terminated(&mut self, origin_call_id: &str, output: &str) {
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.cell_terminated(origin_call_id, output);
        }
    }
}

fn disconnected(name: &str) -> CodeModeHostError {
    CodeModeHostError::new(format!(
        "hand `{name}` selected for this session is not connected; nothing was dispatched"
    ))
}

pub const PLACEMENT_INSTRUCTIONS: &str = "Code Mode scripts run on one machine: the hand that sent the prompt, the only attached hand, or the session's configured executor. Inside a script any tool call runs on another attached hand when its arguments include hand: \"<name>\", so one script can work on several machines at once, for example with Promise.all; tools.hands() lists them. Use `await copy(\"handA:/src\", \"handB:/dst\")` (or `await copy(\"./local\", \"handB:/dst\")`) to stream files or directories directly between hands at network speed with SHA-256 verification. Relative paths resolve from each hand's working directory; query pwd through the shell when an absolute path is needed.";

const HANDS_DESCRIPTION: &str = "In a cell, call `tools.hands()` to list attached hands. Each hand is a machine with its own files, processes and tools. `hands` names them, `here` names the hand this script runs on, or is null on the brain's own machine, and `about` describes each: its platform, shell and OS version, working directory, tools, and capabilities such as a phone's photos or a browser's location, each with a `permission` of granted, prompt or denied. For a hand with reported permissions, `permission_source` is `live` after a successful refresh or `last_advertised` when a failed refresh leaves the catalog permissions in use. In a cell, any tool call runs on another hand when its arguments include `hand=\"<name>\"`, for example `[tools.<tool>(..., hand=name) for name in names]`; a freeform tool takes `input=` and `hand=`. Calls without `hand` run where the script runs. Naming a hand that is not attached fails without running anything, and a hand lost mid-call leaves that call's outcome unknown. A capability whose permission is prompt needs the hand's user to allow it: `tools.hands(request={\"hand\": ..., \"capability\": ..., \"reason\": ...})` asks them, with `reason` shown to them, and answers the new permission; a capability's tools may also ask on their first call. A hand whose `about` says `tools_only`, such as a browser tab or a phone, runs no scripts: call its tools with `hand` from a script that runs elsewhere. A machine that only runs scripts and has no tools or capabilities of its own is not a hand to call: it is listed only when it is `here`.";

struct ExecutorCalls {
    state: Weak<Atom<State>>,
    session: Option<Arc<Entered>>,
}

impl HandCalls for ExecutorCalls {
    fn here(&self, _hand: &str) -> bool {
        false
    }

    fn call<'a>(
        &'a self,
        hand: &'a str,
        name: &'a str,
        input: Value,
        context: ToolContext<'a>,
    ) -> HostFuture<'a, ToolOutput> {
        Box::pin(async move {
            match self.state.upgrade() {
                Some(state) => {
                    CodeModeExecutors {
                        state,
                        changed: Arc::default(),
                        session: self.session.clone(),
                    }
                    .call_on(hand, name, input, context)
                    .await
                }
                None => ToolOutput::error("this session's hands are gone; nothing was dispatched"),
            }
        })
    }

    fn recover<'a>(
        &'a self,
        hand: &'a str,
        context: ToolContext<'a>,
    ) -> HostFuture<'a, Option<ToolOutput>> {
        Box::pin(async move {
            let state = self.state.upgrade()?;
            let (_, host) = state
                .read(|state| state.reach(context.session_id(), hand))
                .ok()?;
            match host.recover_call(context).await {
                Ok(output) => output,
                Err(error) if error.is_unsent() => {
                    Some(ToolOutput::error(format!("hand `{hand}`: {error}")))
                }
                Err(_) => None,
            }
        })
    }

    fn call_once<'a>(
        &'a self,
        hand: &'a str,
        name: &'a str,
        input: Value,
        context: ToolContext<'a>,
    ) -> HostFuture<'a, ToolOutput> {
        Box::pin(async move {
            let host = self.state.upgrade().and_then(|state| {
                state
                    .read(|state| state.reach(context.session_id(), hand))
                    .ok()
            });
            if let Some((_, host)) = host {
                match host.recover_call(context).await {
                    Ok(Some(output)) => return output,
                    Ok(None) => {
                        return ToolOutput::error(format!(
                            "hand `{hand}`: an earlier brain dispatched this call and its outcome is unknown; it was not retried"
                        ));
                    }
                    Err(error) if error.is_unsent() => {}
                    Err(error) => return ToolOutput::error(format!("hand `{hand}`: {error}")),
                }
            }
            self.call(hand, name, input, context).await
        })
    }

    fn copy<'a>(
        &'a self,
        from_hand: Option<&'a str>,
        from_path: &'a str,
        to_hand: Option<&'a str>,
        to_path: &'a str,
        context: ToolContext<'a>,
    ) -> HostFuture<'a, ToolOutput> {
        Box::pin(async move {
            let Some(state) = self.state.upgrade() else {
                return ToolOutput::error("this session's hands are gone; nothing was copied");
            };
            let resolved = state.read(|state| {
                let default_name = state.default_name().map(AsRef::as_ref).or_else(|| {
                    (state.executors.len() == 1)
                        .then(|| state.executors.keys().next().map(AsRef::<str>::as_ref))
                        .flatten()
                });
                let from_name = from_hand.or(default_name);
                let to_name = to_hand.or(default_name);
                let (Some(from_name), Some(to_name)) = (from_name, to_name) else {
                    return Err(
                        "copy requires explicit hand names when multiple hands are attached"
                            .to_owned(),
                    );
                };
                let reach = |name: &str| match state.reach(context.session_id(), name) {
                    Ok((_, host)) => Ok(host),
                    Err(reason) => Err(format!(
                        "hand `{name}` is not attached ({reason}); nothing was dispatched"
                    )),
                };
                Ok((reach(from_name)?, reach(to_name)?, from_name == to_name))
            });
            let (from_host, to_host, same_hand) = match resolved {
                Ok(pair) => pair,
                Err(message) => {
                    return ToolOutput::error(message.clone())
                        .with_structured_result(serde_json::json!(message));
                }
            };
            match super::copy_between(
                from_host.as_ref(),
                from_path,
                to_host.as_ref(),
                to_path,
                same_hand,
            )
            .await
            {
                Ok(result) => result.into_tool_output(),
                Err(error) => {
                    let msg = format!("cross-hand copy failed: {error}");
                    ToolOutput::error(msg.clone()).with_structured_result(serde_json::json!(msg))
                }
            }
        })
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum PermissionSource {
    Live,
    LastAdvertised,
}

#[derive(serde::Serialize)]
struct HandInventory {
    #[serde(flatten)]
    description: HandDescription,
    #[serde(skip_serializing_if = "Option::is_none")]
    permission_source: Option<PermissionSource>,
}

impl HandInventory {
    async fn describe(host: &dyn CodeModeHost) -> Option<Self> {
        let mut description = host.describe()?;
        let permission_source = if description.capabilities.is_empty() {
            None
        } else {
            let source = match host.capabilities().await {
                Ok(capabilities) => {
                    description.capabilities = capabilities;
                    PermissionSource::Live
                }
                Err(_) => PermissionSource::LastAdvertised,
            };
            (!description.capabilities.is_empty()).then_some(source)
        };
        Some(Self {
            description,
            permission_source,
        })
    }
}

async fn hand_inventory(
    executors: &BTreeMap<Arc<str>, Arc<dyn CodeModeHost>>,
    here: Value,
    brain_web: bool,
) -> Value {
    let described =
        nanocode_sync::future::join_all(executors.iter().map(|(name, host)| async move {
            let mut inventory = HandInventory::describe(&**host).await;
            if brain_web && let Some(item) = &mut inventory {
                item.description.tools.retain(|name| !super::web_tool(name));
                for capability in &mut item.description.capabilities {
                    capability.tools.retain(|name| !super::web_tool(name));
                }
            }
            (name.to_string(), inventory)
        }))
        .await;
    let described = described
        .into_iter()
        .filter(|(name, inventory)| {
            here.as_str() == Some(name.as_str())
                || inventory.as_ref().is_none_or(|inventory| {
                    let description = &inventory.description;
                    !description.tools.is_empty() || !description.capabilities.is_empty()
                })
        })
        .collect::<Vec<_>>();
    let names = described
        .iter()
        .map(|(name, _)| Value::String(name.clone()))
        .collect::<Vec<_>>();
    let about = described
        .into_iter()
        .filter_map(|(name, inventory)| Some((name, serde_json::to_value(inventory?).ok()?)))
        .collect::<serde_json::Map<_, _>>();
    if about.is_empty() {
        json!({"hands": names, "here": here})
    } else {
        json!({"hands": names, "here": here, "about": about})
    }
}

pub struct HandsTool(CodeModeExecutors);

impl Tool for HandsTool {
    fn brain_owned(&self) -> bool {
        true
    }

    fn definition(&self) -> ToolDefinition {
        static DEFINITION: std::sync::LazyLock<ToolDefinition> = std::sync::LazyLock::new(|| {
            ToolDefinition::function(
                "hands",
                HANDS_DESCRIPTION,
                nanocode_tools::json_schema!({
                    "type": "object",
                    "properties": {
                        "request": {
                            "type": "object",
                            "description": "Ask a hand's user to allow one of its capabilities",
                            "properties": {
                                "hand": {"type": "string"},
                                "capability": {"type": "string"},
                                "reason": {"type": "string", "description": "Why the task needs it, shown to the user"}
                            },
                            "required": ["hand", "capability", "reason"],
                            "additionalProperties": false
                        }
                    },
                    "additionalProperties": false
                }),
            )
        });
        DEFINITION.clone()
    }

    fn supports_parallel_tool_calls(&self) -> bool {
        true
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        input: ToolInput,
        context: ToolContext<'life1>,
    ) -> HostFuture<'async_trait, ToolResult>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        let session_id = context.session_id().to_owned();
        let (here, executors, authorizer, brain_web) = self.0.read(&session_id, |state| {
            let here = match state.resolve(&session_id) {
                ExecutorSelection::Executor(name) => Value::String(name.to_string()),
                ExecutorSelection::Local => Value::Null,
            };
            let mut executors = state.executors.clone();
            executors.retain(|name, _| state.reach(&session_id, name).is_ok());
            (
                here,
                executors,
                state.authorizer.clone(),
                state.brain_web(&session_id),
            )
        });
        let input = match &input {
            ToolInput::Function(raw) => serde_json::from_str::<Value>(raw.get()).ok(),
            ToolInput::SharedFunction(raw) => serde_json::from_str::<Value>(raw.get()).ok(),
            ToolInput::Freeform(text) => serde_json::from_str::<Value>(text).ok(),
        }
        .unwrap_or(Value::Null);
        Box::pin(async move {
            if let Some(request) = input.get("request") {
                let field =
                    |key: &str| request.get(key).and_then(Value::as_str).unwrap_or_default();
                let (hand, capability, reason) =
                    (field("hand"), field("capability"), field("reason"));
                let host = executors.get(hand).ok_or_else(|| {
                    format!("hand `{hand}` is not attached; nothing was requested")
                })?;
                if let Some(authorizer) = &authorizer {
                    match authorizer
                        .authorize_request(&session_id, hand, capability, reason)
                        .await
                    {
                        HandRequestDecision::Allow => {}
                        HandRequestDecision::Pending(pending) => {
                            let result = json!({"hand": hand, "capability": capability, "permission": HandPermission::Prompt, "reason": pending});
                            return Ok(ToolOutput::json(&result).with_structured_result(result));
                        }
                        HandRequestDecision::Deny(denied) => return Err(denied.into()),
                    }
                }
                let permission = host
                    .request_capability(capability, reason)
                    .await
                    .map_err(|issue| issue.to_string())?;
                let result =
                    json!({"hand": hand, "capability": capability, "permission": permission});
                return Ok(ToolOutput::json(&result).with_structured_result(result));
            }
            let result = hand_inventory(&executors, here, brain_web).await;
            Ok(ToolOutput::json(&result).with_structured_result(result))
        })
    }
}

impl CodeModeExecutors {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(
        &self,
        name: impl Into<Arc<str>>,
        host: Arc<dyn CodeModeHost>,
    ) -> Option<Arc<dyn CodeModeHost>> {
        match self.register(name.into(), Arc::clone(&host), None, false) {
            Ok(previous) => previous,
            Err(error) => {
                nanocode_trace::warn!(%error, "Code Mode executor registration refused");
                Some(host)
            }
        }
    }

    pub fn register(
        &self,
        name: Arc<str>,
        host: Arc<dyn CodeModeHost>,
        advertised: Option<&str>,
        replace: bool,
    ) -> Result<Option<Arc<dyn CodeModeHost>>, CodeModeHostError> {
        let binding = replace
            .then(|| Replacement::new(Arc::clone(&name), advertised, host.as_ref()).map(Arc::new))
            .transpose()?;
        host.route_hands(&name, self.calls());
        let previous = self
            .state
            .try_update(|state| {
                if let Some(required) = &state.required
                    && (replace || required.name == name)
                    && !binding
                        .as_deref()
                        .is_some_and(|binding| binding.same_hand(required))
                {
                    return None;
                }
                if let Some(binding) = &binding {
                    state.required = Some(Arc::clone(binding));
                    state.revision += 1;
                }
                let previous = state.executors.insert(Arc::clone(&name), Arc::clone(&host));
                if previous.is_some() {
                    state.forget_executor(&name);
                }
                Some(previous)
            })
            .ok_or_else(|| {
                CodeModeHostError::unsent(
                    "replacement hand identity or workspace changed; open a new binding",
                )
            })?;
        self.changed.notify_waiters();
        Ok(previous)
    }

    pub fn set_authorizer(&self, authorizer: Option<Arc<dyn HandAuthorizer>>) {
        self.state
            .update(|state| state.authorizer.clone_from(&authorizer));
    }

    pub fn await_replacement(&self, awaiting: bool) {
        self.state.update(|state| state.awaiting = awaiting);
        self.changed.notify_waiters();
    }

    #[must_use]
    pub fn awaiting_replacement(&self) -> bool {
        self.state.read(|state| state.awaits_replacement(false))
    }

    pub async fn replacement(&self) -> Option<(Arc<str>, Arc<dyn CodeModeHost>)> {
        loop {
            let notified = self.changed.notified();
            let mut notified = std::pin::pin!(notified);
            notified.as_mut().enable();
            let (awaiting, connected) = self.state.read(|state| {
                (
                    state.awaiting && state.required.is_none(),
                    state.default_name().and_then(|name| {
                        state
                            .executors
                            .get(name)
                            .map(|host| (Arc::clone(name), Arc::clone(host)))
                    }),
                )
            });
            if connected.is_some() || !awaiting {
                return connected;
            }
            notified.await;
        }
    }

    pub async fn ready_placement(&self, session_id: &str) -> Placement {
        loop {
            let notified = self.changed.notified();
            let mut notified = std::pin::pin!(notified);
            notified.as_mut().enable();
            if !self.read(session_id, |state| {
                let selection = state.session_selection(Some(session_id), state.root(session_id));
                state.awaits_replacement(selection.is_some())
            }) {
                return self.placement(session_id);
            }
            notified.await;
        }
    }

    pub fn remove(&self, name: &str) -> Option<Arc<dyn CodeModeHost>> {
        self.state.update(|state| {
            let removed = state.executors.remove(name);
            if removed.is_some() {
                state.forget_executor(name);
            }
            removed
        })
    }

    pub fn remove_host(&self, name: &str, host: &Arc<dyn CodeModeHost>) -> bool {
        self.state
            .try_update(|state| {
                state
                    .executors
                    .get(name)
                    .is_some_and(|current| Arc::ptr_eq(current, host))
                    .then(|| {
                        state.executors.remove(name);
                        state.forget_executor(name);
                    })
            })
            .is_some()
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<Arc<dyn CodeModeHost>> {
        self.state.read(|state| state.executors.get(name).cloned())
    }

    pub fn connected(&self, name: &str) -> Result<Arc<dyn CodeModeHost>, CodeModeHostError> {
        self.get(name).ok_or_else(|| disconnected(name))
    }

    pub fn reachable(
        &self,
        session_id: &str,
        name: &str,
    ) -> Result<Arc<dyn CodeModeHost>, CodeModeHostError> {
        self.state
            .read(|state| state.reach(session_id, name))
            .map(|(_, host)| host)
            .map_err(|_| disconnected(name))
    }

    #[must_use]
    pub fn names(&self) -> Vec<Arc<str>> {
        self.state
            .read(|state| state.executors.keys().cloned().collect())
    }

    #[must_use]
    pub fn calls(&self) -> Arc<dyn HandCalls> {
        Arc::new(ExecutorCalls {
            state: Arc::downgrade(&self.state),
            session: self.session.clone(),
        })
    }

    #[must_use]
    pub fn for_session(
        &self,
        session_id: &str,
        root_session_id: &str,
        backend: Option<&str>,
    ) -> Self {
        Self {
            state: Arc::clone(&self.state),
            changed: Arc::clone(&self.changed),
            session: Some(Arc::new(Entered {
                session_id: session_id.into(),
                root: (session_id != root_session_id).then(|| root_session_id.into()),
                backend: backend.map(Into::into),
            })),
        }
    }

    fn entered_session(&self, session_id: &str) -> Option<&Entered> {
        self.session
            .as_deref()
            .filter(|session| *session.session_id == *session_id)
    }

    fn read<R>(&self, session_id: &str, read: impl Fn(&State) -> R) -> R {
        let Some(session) = self.entered_session(session_id) else {
            return self.state.read(read);
        };
        loop {
            if let Some(output) = self
                .state
                .read(|state| session.entered(state).then(|| read(state)))
            {
                return output;
            }
            self.state.update(|state| session.enter(state));
        }
    }

    #[must_use]
    pub fn tool(&self) -> HandsTool {
        HandsTool(self.clone())
    }

    pub async fn call_on(
        &self,
        hand: &str,
        name: &str,
        input: Value,
        context: ToolContext<'_>,
    ) -> ToolOutput {
        let session_id = context.session_id();
        let authorizer = self.state.read(|state| {
            state
                .authorizer
                .clone()
                .filter(|_| state.executors.contains_key(hand))
        });
        if let Some(authorizer) = authorizer
            && let HandCallDecision::Refuse(refusal) = authorizer
                .authorize_call(session_id, hand, name, &input)
                .await
        {
            return ToolOutput::error(refusal);
        }
        let host: Result<_, String> = self.state.modify(|state| {
            let (hand, host) = state.reach(session_id, hand)?;
            let places = state.sessions.entry(session_id.into()).or_default();
            if !places.touched.contains(&hand) {
                places.touched.push(hand);
            }
            Ok(host)
        });
        let host = match host {
            Ok(host) => host,
            Err(attached) => {
                return ToolOutput::error(format!(
                    "hand `{hand}` is not attached ({attached}); nothing was dispatched"
                ));
            }
        };
        host.bind_brain_web(
            session_id,
            self.read(session_id, |state| state.brain_web(session_id)),
        );
        if let Some(backend) = self.read(session_id, |state| state.backend(session_id)) {
            host.bind_session(session_id, &backend);
        }
        match host.call(name, input, context).await {
            Ok(output) => output,
            Err(error) => ToolOutput::error(format!("hand `{hand}`: {error}")),
        }
    }

    pub fn select(&self, session_id: &str, selection: Option<ExecutorSelection>) {
        self.state.update(|state| match &selection {
            Some(selection) => {
                state.selections.insert(
                    session_id.into(),
                    SessionSelection::Explicit(selection.clone()),
                );
            }
            None => {
                state.selections.remove(session_id);
            }
        });
        self.changed.notify_waiters();
    }

    pub fn select_prompt_hand(&self, session_id: &str, sender: Option<&str>) {
        self.state.update(|state| {
            let runs = |name: &str| {
                state
                    .executors
                    .get(name)
                    .is_none_or(|host| host.runs_cells())
            };
            let selection = sender
                .filter(|sender| runs(sender))
                .map(|name| SessionSelection::PromptHand(Arc::from(name)))
                .or_else(|| {
                    let mut cells = state
                        .executors
                        .keys()
                        .filter(|name| runs(name) && state.fallback.as_deref() != Some(&***name));
                    match (state.default.is_none(), cells.next(), cells.next()) {
                        (true, Some(only), None) => {
                            Some(SessionSelection::OnlyHand(Arc::clone(only)))
                        }
                        _ => None,
                    }
                });
            match selection {
                Some(selection) => {
                    state.selections.insert(session_id.into(), selection);
                }
                None => {
                    state.selections.remove(session_id);
                }
            }
        });
        self.changed.notify_waiters();
    }

    #[must_use]
    pub fn selection(&self, session_id: &str) -> ExecutorSelection {
        self.read(session_id, |state| state.resolve(session_id))
    }

    #[must_use]
    pub fn selection_snapshot(&self, session_id: Option<&str>) -> ExecutorSnapshot {
        self.state.read(|state| {
            let root = session_id.and_then(|id| match self.entered_session(id) {
                Some(session) => session.root.as_deref(),
                None => state.root(id),
            });
            let override_selection = state.session_selection(session_id, root);
            let (selection, reason) = state.resolve_selection(override_selection);
            let readiness = if state.awaits_replacement(override_selection.is_some()) {
                ExecutorReadiness::WaitingForReplacement
            } else {
                match &selection {
                    ExecutorSelection::Local => ExecutorReadiness::Ready,
                    ExecutorSelection::Executor(name) => match state.executors.get(name) {
                        Some(host) if host.runs_cells() => ExecutorReadiness::Ready,
                        Some(_) => ExecutorReadiness::ToolsOnly,
                        None => ExecutorReadiness::Disconnected,
                    },
                }
            };
            let target = match (readiness, reason) {
                (
                    ExecutorReadiness::WaitingForReplacement,
                    ExecutorReason::Local | ExecutorReason::Fallback,
                ) => None,
                _ => Some(selection),
            };
            ExecutorSnapshot {
                target,
                reason,
                readiness,
            }
        })
    }

    #[must_use]
    pub fn placement(&self, session_id: &str) -> Placement {
        let (placement, backend, brain_web) = self.read(session_id, |state| {
            (
                state.placement(session_id),
                state.backend(session_id),
                state.brain_web(session_id),
            )
        });
        if let Placement::Hand(HandRoute {
            host: Some(host), ..
        }) = &placement
        {
            host.bind_brain_web(session_id, brain_web);
            if let Some(backend) = backend {
                host.bind_session(session_id, &backend);
            }
        }
        placement
    }

    pub fn set_default(&self, name: Option<Arc<str>>) {
        self.state.update(|state| state.default.clone_from(&name));
        self.changed.notify_waiters();
    }

    pub fn set_fallback(&self, name: Option<Arc<str>>) {
        self.state.update(|state| state.fallback.clone_from(&name));
        self.changed.notify_waiters();
    }

    #[must_use]
    pub fn default_executor(&self) -> Option<Arc<str>> {
        self.state.read(|state| state.default_name().cloned())
    }

    pub fn pin_foreground(
        &self,
        session_id: &str,
    ) -> Result<Arc<dyn CodeModeHost>, CodeModeHostError> {
        let Placement::Hand(HandRoute {
            name,
            host: Some(host),
        }) = self.placement(session_id)
        else {
            return Err(self.unselected());
        };
        self.state.modify(|state| {
            if !state
                .reach(session_id, &name)
                .is_ok_and(|(_, current)| Arc::ptr_eq(&current, &host))
            {
                return Err(disconnected(&name));
            }
            if !matches!(state.pins.get(session_id), Some(Pin::Fork)) {
                state
                    .pins
                    .insert(session_id.into(), Pin::Foreground(Arc::downgrade(&host)));
            }
            let session = state.sessions.entry(session_id.into()).or_default();
            if !session.touched.contains(&name) {
                session.touched.push(Arc::clone(&name));
            }
            Ok(Arc::clone(&host))
        })
    }

    #[must_use]
    pub fn hand_connected(&self) -> bool {
        self.state.read(|state| {
            state
                .required
                .as_ref()
                .and_then(|required| state.executors.get(&required.name))
                .is_some_and(|host| {
                    !host.ended() || crate::sim::mutated(crate::sim::Mutation::EndedHandConnected)
                })
        })
    }

    pub fn pin_fork(&self, session_id: &str) {
        if crate::sim::mutated(crate::sim::Mutation::ForkReachesNewHand) {
            return;
        }
        self.state.update(|state| {
            state.pins.insert(session_id.into(), Pin::Fork);
        });
    }

    #[must_use]
    pub fn is_execution_denied(&self, session_id: &str) -> bool {
        self.state
            .read(|state| matches!(state.pins.get(session_id), Some(Pin::Fork)))
    }

    pub fn inherit_pin(&self, session_id: &str, parent_session_id: &str) {
        self.state.try_update(|state| {
            let pin = state
                .pins
                .get(parent_session_id)
                .filter(|pin| matches!(pin, Pin::Fork))?
                .clone();
            state.pins.insert(session_id.into(), pin);
            Some(())
        });
    }

    pub async fn quiesce(&self) -> Result<(), CodeModeHostError> {
        self.quiesce_revision(self.hand_revision()).await
    }

    pub async fn quiesce_revision(&self, revision: Option<u64>) -> Result<(), CodeModeHostError> {
        if crate::sim::mutated(crate::sim::Mutation::DetachLeavesRunning) {
            return Ok(());
        }
        let running = self.state.read(|state| {
            if revision != Some(state.revision) {
                return None;
            }
            let name = &state.required.as_ref()?.name;
            let host = state.executors.get(name)?;
            let sessions = state
                .sessions
                .iter()
                .filter(|(_, session)| session.touched.contains(name))
                .map(|(id, _)| id.clone())
                .collect::<Vec<_>>();
            Some((Arc::clone(host), sessions))
        });
        let Some((host, sessions)) = running else {
            return Ok(());
        };
        if host.ended() {
            return Ok(());
        }
        for session in sessions {
            host.end_session(&session).await?;
        }
        Ok(())
    }

    pub fn detach(&self) {
        self.detach_revision(self.hand_revision());
    }

    pub fn detach_revision(&self, revision: Option<u64>) -> bool {
        self.state.update(|state| {
            let Some(required) = state.required.clone() else {
                return revision.is_none();
            };
            if revision != Some(state.revision) {
                return false;
            }
            state.executors.remove(&required.name);
            state.forget_executor(&required.name);
            for (_, session) in state.sessions.iter_mut() {
                session.lost = false;
            }
            state.release_foreground();
            if crate::sim::mutated(crate::sim::Mutation::DetachClearsBinding) {
                state.required = None;
            }
            true
        })
    }

    pub fn attach(
        &self,
        name: Arc<str>,
        host: Arc<dyn CodeModeHost>,
        advertised: Option<&str>,
    ) -> Result<(), AttachRefusal> {
        let binding = Replacement::new(Arc::clone(&name), advertised, host.as_ref())
            .map(Arc::new)
            .map_err(AttachRefusal::Unfit)?;
        host.route_hands(&name, self.calls());
        self.state.modify(|state| {
            let required = state.required.as_ref().ok_or(AttachRefusal::Unbound)?;
            if state.executors.contains_key(&required.name) {
                return Err(AttachRefusal::Connected);
            }
            if !binding.same_place(required)
                && !crate::sim::mutated(crate::sim::Mutation::AttachIgnoresPlace)
            {
                return Err(AttachRefusal::HandChanged);
            }
            state.required = Some(
                if crate::sim::mutated(crate::sim::Mutation::AttachKeepsFacts) {
                    Arc::new(Replacement {
                        name: Arc::clone(&name),
                        advertised: binding.advertised.clone(),
                        workspace: binding.workspace.clone(),
                        facts: required.facts.clone(),
                    })
                } else {
                    Arc::clone(&binding)
                },
            );
            state.revision += 1;
            state.executors.insert(Arc::clone(&name), Arc::clone(&host));
            state.release_foreground();
            Ok(())
        })?;
        self.changed.notify_waiters();
        Ok(())
    }

    pub async fn require_replacement(&self) -> Result<HandDescription, CodeModeHostError> {
        let (name, host) = self
            .replacement()
            .await
            .ok_or_else(|| CodeModeHostError::unsent("no replacement hand connected"))?;
        self.state
            .read(|state| {
                let binding = state.required.as_ref().filter(|binding| {
                    binding.name == name
                        && state
                            .executors
                            .get(&name)
                            .is_some_and(|current| Arc::ptr_eq(current, &host))
                })?;
                Some(binding.facts.description().clone())
            })
            .ok_or_else(|| disconnected(&name))
    }

    fn binding(&self) -> Option<Arc<Replacement>> {
        if crate::sim::mutated(crate::sim::Mutation::HandFactsFromHost) {
            return None;
        }
        self.state.read(|state| state.required.clone())
    }

    #[must_use]
    pub fn hand_revision(&self) -> Option<u64> {
        self.state
            .read(|state| state.required.is_some().then_some(state.revision))
    }

    #[must_use]
    pub fn required_shell(&self) -> Option<String> {
        self.binding()?.environment()?.shell.clone()
    }

    #[must_use]
    pub fn required_hand(&self) -> Option<HandDescription> {
        Some(self.binding()?.facts.description().clone())
    }

    #[must_use]
    pub fn hand_description(&self, name: &str) -> Option<HandDescription> {
        match self.binding().filter(|binding| *binding.name == *name) {
            Some(binding) => Some(binding.facts.description().clone()),
            None => self.get(name)?.describe(),
        }
    }

    #[must_use]
    pub fn required_executor(&self) -> Option<Arc<str>> {
        self.state.read(|state| {
            state
                .required
                .as_ref()
                .map(|binding| Arc::clone(&binding.name))
        })
    }

    #[must_use]
    pub fn required_workspace(&self) -> Option<(String, Option<String>)> {
        self.state.read(|state| {
            let binding = state.required.as_ref()?;
            Some((
                binding.workspace.clone(),
                binding.platform().map(str::to_owned),
            ))
        })
    }

    pub fn clear_selections(&self, name: &str) {
        self.state.update(|state| {
            state
                .selections
                .retain(|_, selection| selection.executor().map(AsRef::as_ref) != Some(name));
            if state.default.as_deref() == Some(name) {
                state.default = None;
            }
            if state.fallback.as_deref() == Some(name) {
                state.fallback = None;
            }
        });
    }

    pub fn link(&self, session_id: &str, root_session_id: &str) {
        if session_id != root_session_id {
            self.state.update(|state| {
                state.sessions.entry(session_id.into()).or_default().root =
                    Some(root_session_id.into());
            });
        }
    }

    pub fn forget(&self, session_id: &str) {
        if !self.state.read(|state| {
            state.sessions.contains_key(session_id)
                || state.selections.contains_key(session_id)
                || matches!(state.pins.get(session_id), Some(Pin::Fork))
        }) {
            return;
        }
        self.state.update(|state| {
            state.selections.remove(session_id);
            state.sessions.remove(session_id);
            if matches!(state.pins.get(session_id), Some(Pin::Fork)) {
                state.pins.remove(session_id);
            }
        });
    }

    fn dispatch_to(
        &self,
        session_id: &str,
        name: &Arc<str>,
        host: &Arc<dyn CodeModeHost>,
    ) -> Result<(), CodeModeHostError> {
        self.state.modify(|state| {
            if !state
                .reach(session_id, name)
                .is_ok_and(|(_, current)| Arc::ptr_eq(&current, host))
            {
                return Err(disconnected(name));
            }
            let session = state.sessions.entry(session_id.into()).or_default();
            if !session.touched.contains(name) {
                session.touched.push(Arc::clone(name));
            }
            Ok(())
        })
    }

    pub fn record(
        &self,
        session_id: &str,
        executor: Option<&Arc<str>>,
        execution: &CodeModeExecution,
    ) {
        let host = executor.and_then(|name| self.get(name));
        self.record_from(session_id, executor.zip(host.as_ref()), execution);
    }

    fn record_from(
        &self,
        session_id: &str,
        remote: Option<(&Arc<str>, &Arc<dyn CodeModeHost>)>,
        execution: &CodeModeExecution,
    ) {
        let Some(cell) = &execution.cell else {
            return;
        };
        self.state.try_update(|state| {
            if let Some((name, host)) = remote
                && !Arc::ptr_eq(state.executors.get(name)?, host)
            {
                return None;
            }
            let executor = remote.map(|(name, _)| name);
            let places = state.sessions.entry(session_id.into()).or_default();
            places.cells.retain(|(origin, place)| {
                **origin != *cell.origin_call_id || place.as_ref() != executor
            });
            if cell.running {
                places
                    .cells
                    .push((cell.origin_call_id.as_str().into(), executor.cloned()));
            }
            Some(())
        });
    }

    pub async fn wait_on(
        &self,
        name: &Arc<str>,
        input: &str,
        context: ToolContext<'_>,
        observer: &mut dyn CodeModeObserver,
    ) -> Result<CodeModeExecution, CodeModeHostError> {
        let session = context.session_id();
        let host = self.reachable(session, name)?;
        self.dispatch_to(session, name, &host)?;
        let execution = host.wait_with_updates(input, context, observer).await?;
        self.record_from(session, Some((name, &host)), &execution);
        Ok(execution)
    }

    #[must_use]
    pub fn wait_route(&self, session_id: &str) -> Vec<Option<Arc<str>>> {
        self.read(session_id, |state| {
            if let Some(required) = &state.required {
                return vec![Some(Arc::clone(&required.name))];
            }
            let mut places = Vec::new();
            if let Some(session) = state.sessions.get(session_id) {
                for (_, place) in session.cells.iter().rev() {
                    if !places.contains(place) {
                        places.push(place.clone());
                    }
                }
            }
            let current = match state.resolve(session_id) {
                ExecutorSelection::Local => None,
                ExecutorSelection::Executor(name) => Some(name),
            };
            if !places.contains(&current) {
                places.push(current);
            }
            if state.fallback.is_some() && !places.contains(&state.fallback) {
                places.push(state.fallback.clone());
            }
            places
        })
    }

    #[must_use]
    pub const fn missing_cell(execution: &CodeModeExecution) -> bool {
        !execution.success && execution.cell.is_none()
    }

    #[must_use]
    pub fn failed(error: &CodeModeHostError) -> CodeModeExecution {
        CodeModeExecution {
            cell: None,
            output: crate::ToolOutputBody::Text(format!("Script failed\nOutput:\n{error}")),
            success: false,
            nested_calls: Vec::new(),
            notifications: Vec::new(),
            truncated: false,
            provider_media: false,
        }
    }

    fn failed_after(error: &CodeModeHostError, delivered: &Delivered<'_>) -> CodeModeExecution {
        let mut execution = Self::failed(error);
        if let crate::ToolOutputBody::Text(text) = &mut execution.output
            && !crate::sim::mutated(crate::sim::Mutation::FailureDropsDelivered)
        {
            text.push_str(&delivered.summary());
        }
        execution
    }

    fn unselected(&self) -> CodeModeHostError {
        CodeModeHostError::new(format!(
            "no hand is selected to run this session's scripts ({}); nothing was dispatched",
            self.state.read(State::attached)
        ))
    }

    #[must_use]
    pub fn identity(&self) -> usize {
        Arc::as_ptr(&self.state) as usize
    }

    fn retirement_hosts(
        &self,
        session_id: &str,
    ) -> Result<Vec<Arc<dyn CodeModeHost>>, CodeModeHostError> {
        let hosts = self.touched(session_id);
        let lost = self.state.read(|state| {
            state
                .sessions
                .get(session_id)
                .is_some_and(|session| session.lost)
        });
        if lost {
            return Err(CodeModeHostError::new(format!(
                "hand lost during {session_id}; old work unconfirmed"
            )));
        }
        Ok(hosts)
    }

    #[must_use]
    pub fn touched(&self, session_id: &str) -> Vec<Arc<dyn CodeModeHost>> {
        self.state.read(|state| {
            state
                .sessions
                .get(session_id)
                .map(|session| {
                    session
                        .touched
                        .iter()
                        .filter_map(|name| state.executors.get(name).cloned())
                        .collect()
                })
                .unwrap_or_default()
        })
    }

    fn stoppable(&self, session_id: &str, stop: Stop) -> Vec<Arc<dyn CodeModeHost>> {
        let mut hosts = self.touched(session_id);
        if let Stop::Preempt = stop
            && crate::sim::mutated(crate::sim::Mutation::PreemptSkipsFirstHand)
        {
            return hosts;
        }
        let Placement::Hand(HandRoute {
            name,
            host: Some(host),
        }) = self.placement(session_id)
        else {
            return hosts;
        };
        if hosts.iter().any(|touched| Arc::ptr_eq(touched, &host)) {
            return hosts;
        }
        if let Stop::Preempt = stop
            && !crate::sim::mutated(crate::sim::Mutation::PreemptForgetsHand)
        {
            self.state.try_update(|state| {
                if !Arc::ptr_eq(state.executors.get(&name)?, &host) {
                    return None;
                }
                let session = state.sessions.entry(session_id.into()).or_default();
                if !session.touched.contains(&name) {
                    session.touched.push(Arc::clone(&name));
                }
                Some(())
            });
        }
        hosts.push(host);
        hosts
    }

    pub fn settle_cells(&self, session_id: &str) {
        if !self.state.read(|state| {
            state
                .sessions
                .get(session_id)
                .is_some_and(|session| !session.cells.is_empty())
        }) {
            return;
        }
        self.state.update(|state| {
            if let Some(session) = state.sessions.get_mut(session_id) {
                session.cells.clear();
            }
        });
    }

    pub async fn execute_on(
        &self,
        hand: HandRoute,
        tools: Vec<Arc<dyn Tool>>,
        source: &str,
        context: ToolContext<'_>,
        observer: Option<&mut dyn CodeModeObserver>,
    ) -> CodeModeExecution {
        let Some(host) = hand.host else {
            return Self::failed(&disconnected(&hand.name));
        };
        if let Err(error) = self.dispatch_to(context.session_id(), &hand.name, &host) {
            return Self::failed(&error);
        }
        let mut delivered = Delivered::new(observer);
        let dispatch = tools
            .iter()
            .any(|tool| tool.definition().name() == crate::MCP_DISPATCH_TOOL);
        let result = if host.supports_local_tools(context.session_id()) {
            host.execute_with_local_tools(source, context, tools, Some(&mut delivered))
                .await
        } else {
            host.execute_with_updates(source, context, &mut delivered)
                .await
        };
        match result {
            Ok(execution) => {
                self.record_from(context.session_id(), Some((&hand.name, &host)), &execution);
                execution
            }
            Err(error) => {
                let mut execution = Self::failed_after(&error, &delivered);
                if dispatch
                    && !crate::sim::mutated(crate::sim::Mutation::LostDispatchWarning)
                    && !error.is_unsent()
                    && let crate::ToolOutputBody::Text(text) = &mut execution.output
                {
                    text.insert_str(0, crate::code_mode::pyrepl::DISPATCH_UNCERTAIN);
                }
                execution
            }
        }
    }

    async fn execute_routed(
        &self,
        source: &str,
        context: ToolContext<'_>,
        tools: Vec<Arc<dyn Tool>>,
        observer: Option<&mut dyn CodeModeObserver>,
    ) -> Result<CodeModeExecution, CodeModeHostError> {
        Ok(match self.ready_placement(context.session_id()).await {
            Placement::Local => Self::failed(&self.unselected()),
            Placement::Hand(hand) => {
                self.execute_on(hand, tools, source, context, observer)
                    .await
            }
        })
    }

    async fn wait_routed(
        &self,
        input: &str,
        context: ToolContext<'_>,
        observer: &mut dyn CodeModeObserver,
    ) -> Result<CodeModeExecution, CodeModeHostError> {
        let session_id = context.session_id();
        let places = self.wait_route(session_id);
        let remaining = places.len();
        let failure = self.unselected();
        let mut lost = None;
        let mut missing = None;
        let mut delivered = Delivered::new(Some(observer));
        for (index, place) in places.into_iter().enumerate() {
            let Some(name) = place else {
                continue;
            };
            match self.wait_on(&name, input, context, &mut delivered).await {
                Ok(execution)
                    if Self::missing_cell(&execution)
                        && (lost.is_some() || index + 1 < remaining) =>
                {
                    missing.get_or_insert(execution);
                }
                Ok(execution) => return Ok(execution),
                Err(error) => {
                    lost.get_or_insert(error);
                }
            }
        }
        Ok(match lost {
            Some(error) => Self::failed_after(&error, &delivered),
            None => missing.unwrap_or_else(|| Self::failed(&failure)),
        })
    }

    fn recovery_routes(&self, session_id: &str, placement: Placement) -> RecoveryRoutes {
        let mut routes = Vec::new();
        let mut uncertain = match placement {
            Placement::Hand(HandRoute {
                name,
                host: Some(host),
            }) => {
                routes.push((name, host));
                false
            }
            Placement::Hand(HandRoute { host: None, .. }) | Placement::Local => true,
        };
        self.state.read(|state| {
            if state.required.is_some() {
                return;
            }
            if let Some(name) = &state.fallback
                && !routes.iter().any(|(queued, _)| queued == name)
            {
                match state.reach(session_id, name) {
                    Ok(route) => routes.push(route),
                    Err(_) => uncertain = true,
                }
            }
            if let Some(name) = &state.default
                && !routes.iter().any(|(queued, _)| queued == name)
                && !state.executors.contains_key(name)
            {
                uncertain = true;
            }
            for (name, host) in &state.executors {
                if state.admits(session_id, host)
                    && host.runs_cells()
                    && !routes.iter().any(|(queued, _)| queued == name)
                {
                    routes.push((Arc::clone(name), Arc::clone(host)));
                }
            }
        });
        RecoveryRoutes { routes, uncertain }
    }
}

struct RecoveryRoutes {
    routes: Vec<(Arc<str>, Arc<dyn CodeModeHost>)>,
    uncertain: bool,
}

impl CodeModeHost for CodeModeExecutors {
    fn notices<'a>(
        &'a self,
        session_id: &'a str,
        wait: std::time::Duration,
    ) -> HostFuture<'a, Result<crate::embedded::JobNotices, CodeModeHostError>> {
        Box::pin(async move {
            match self.placement(session_id) {
                Placement::Hand(HandRoute {
                    host: Some(host), ..
                }) => host.notices(session_id, wait).await,
                _ => Ok(crate::embedded::JobNotices::default()),
            }
        })
    }

    fn tool_mode(&self) -> EmbeddedToolMode {
        EmbeddedToolMode::CodeOnly
    }

    fn working_directory(&self, session_id: &str) -> Option<String> {
        if let Some(binding) = self.binding() {
            return Some(binding.workspace.clone());
        }
        match self.read(session_id, |state| state.placement(session_id)) {
            Placement::Hand(HandRoute {
                host: Some(host), ..
            }) => host.working_directory(session_id),
            Placement::Hand(_) | Placement::Local => None,
        }
    }

    fn shell(&self, session_id: &str) -> Option<String> {
        if let Some(binding) = self.binding() {
            return binding.environment()?.shell.clone();
        }
        match self.read(session_id, |state| state.placement(session_id)) {
            Placement::Hand(HandRoute {
                host: Some(host), ..
            }) => host.shell(session_id),
            Placement::Hand(_) | Placement::Local => None,
        }
    }

    fn environment(&self, session_id: &str) -> Option<HandEnvironment> {
        if let Some(binding) = self.binding() {
            return binding.environment().cloned();
        }
        match self.read(session_id, |state| state.placement(session_id)) {
            Placement::Hand(HandRoute {
                host: Some(host), ..
            }) => host.environment(session_id),
            Placement::Hand(_) | Placement::Local => None,
        }
    }

    fn supports_local_tools(&self, session_id: &str) -> bool {
        if self.binding().is_some() {
            return true;
        }
        match self.placement(session_id) {
            Placement::Hand(HandRoute {
                host: Some(host), ..
            }) => host.supports_local_tools(session_id),
            Placement::Hand(_) | Placement::Local => false,
        }
    }

    fn forwards_mcp(&self, session_id: &str) -> bool {
        if let Some(binding) = self.binding() {
            return binding.facts.forwards_mcp();
        }
        match self.placement(session_id) {
            Placement::Hand(HandRoute {
                host: Some(host), ..
            }) => host.forwards_mcp(session_id),
            Placement::Hand(_) | Placement::Local => false,
        }
    }

    fn supports_cells(&self) -> bool {
        true
    }

    fn requires_hand(&self, session_id: &str) -> bool {
        matches!(
            self.read(session_id, |state| state.placement(session_id)),
            Placement::Hand(_)
        )
    }

    fn tool_definitions(&self, session_id: &str) -> Result<Vec<ToolDefinition>, CodeModeHostError> {
        if let Some(binding) = self.binding() {
            let (backend, brain_web) = self.read(session_id, |state| {
                (state.backend(session_id), state.brain_web(session_id))
            });
            return binding
                .facts
                .tools(session_id, backend.as_deref(), brain_web);
        }
        match self.placement(session_id) {
            Placement::Hand(HandRoute {
                host: Some(host), ..
            }) => host.tool_definitions(session_id),
            Placement::Hand(HandRoute {
                name, host: None, ..
            }) => Err(disconnected(&name)),
            Placement::Local => Ok(Vec::new()),
        }
    }

    fn execute<'a>(
        &'a self,
        source: &'a str,
        context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(self.execute_routed(source, context, Vec::new(), None))
    }

    fn execute_with_updates<'a>(
        &'a self,
        source: &'a str,
        context: ToolContext<'a>,
        observer: &'a mut dyn CodeModeObserver,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(self.execute_routed(source, context, Vec::new(), Some(observer)))
    }

    fn execute_with_local_tools<'a>(
        &'a self,
        source: &'a str,
        context: ToolContext<'a>,
        tools: Vec<Arc<dyn Tool>>,
        observer: Option<&'a mut dyn CodeModeObserver>,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(self.execute_routed(source, context, tools, observer))
    }

    fn wait_with_updates<'a>(
        &'a self,
        input: &'a str,
        context: ToolContext<'a>,
        observer: &'a mut dyn CodeModeObserver,
    ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(self.wait_routed(input, context, observer))
    }

    fn call<'a>(
        &'a self,
        name: &'a str,
        input: Value,
        context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<ToolOutput, CodeModeHostError>> {
        Box::pin(async move {
            match self.ready_placement(context.session_id()).await {
                Placement::Local => Err(self.unselected()),
                Placement::Hand(hand) => Ok(self.call_on(&hand.name, name, input, context).await),
            }
        })
    }

    fn recover<'a>(
        &'a self,
        context: ToolContext<'a>,
    ) -> HostFuture<'a, Result<Option<CodeModeExecution>, CodeModeHostError>> {
        Box::pin(async move {
            let placement = self.ready_placement(context.session_id()).await;
            let RecoveryRoutes {
                routes,
                mut uncertain,
            } = self.recovery_routes(context.session_id(), placement);
            let mut refusal = None;
            let mut unrecorded = None;
            let mut non_unsent = None;
            for (name, host) in routes {
                let recovered = match self.dispatch_to(context.session_id(), &name, &host) {
                    Ok(()) => host.recover(context).await,
                    Err(error) => Err(error),
                };
                match recovered {
                    Ok(Some(execution)) => {
                        self.record_from(context.session_id(), Some((&name, &host)), &execution);
                        return Ok(Some(execution));
                    }
                    Ok(None) => uncertain = true,
                    Err(error) if error.is_unsent() => {
                        if crate::sim::mutated(crate::sim::Mutation::RecoverShortCircuitsUnsent) {
                            return Err(error);
                        }
                        if error.is_unrecorded() {
                            unrecorded.get_or_insert(error);
                        } else {
                            refusal.get_or_insert(error);
                        }
                    }
                    Err(error) => {
                        uncertain = true;
                        non_unsent.get_or_insert(error);
                    }
                }
            }
            if !uncertain {
                if let Some(error) = refusal
                    && !crate::sim::mutated(crate::sim::Mutation::CompositeRefusalReturnsUnknown)
                {
                    return Err(error);
                }
                if crate::sim::mutated(crate::sim::Mutation::CompositeMissReturnsUnsent)
                    && let Some(error) = unrecorded
                {
                    return Err(error);
                }
            }
            if let Some(error) = non_unsent {
                return Err(error);
            }
            Ok(None)
        })
    }

    fn adopt<'a>(
        &'a self,
        context: ToolContext<'a>,
        tools: Vec<Arc<dyn Tool>>,
    ) -> HostFuture<'a, ()> {
        Box::pin(async move {
            let hosts = self.state.read(|state| {
                state
                    .executors
                    .values()
                    .filter(|host| host.runs_cells())
                    .cloned()
                    .collect::<Vec<_>>()
            });
            for host in hosts {
                host.adopt(context, tools.clone()).await;
            }
        })
    }

    fn recover_with_local_tools<'a>(
        &'a self,
        context: ToolContext<'a>,
        tools: Vec<Arc<dyn Tool>>,
    ) -> HostFuture<'a, Result<Option<CodeModeExecution>, CodeModeHostError>> {
        Box::pin(async move {
            self.ready_placement(context.session_id()).await;
            self.adopt(context, tools).await;
            self.recover(context).await
        })
    }

    fn bind_brain_web(&self, session_id: &str, enabled: bool) {
        if self.state.read(|state| state.brain_web(session_id)) != enabled {
            self.state.update(|state| {
                state
                    .sessions
                    .entry(session_id.into())
                    .or_default()
                    .brain_web = enabled
            });
        }
    }
    fn bind_session(&self, session_id: &str, backend: &str) {
        self.state.update(|state| {
            state.sessions.entry(session_id.into()).or_default().backend = Some(backend.into());
        });
    }
    fn link_session(&self, session_id: &str, root_session_id: &str) {
        self.link(session_id, root_session_id);
    }

    fn begin_turn(&self, session_id: &str) {
        for host in self.touched(session_id) {
            host.begin_turn(session_id);
        }
    }

    fn detach_turn(
        &self,
        session_id: &str,
        observer: &mut (dyn FnMut(&str) -> Box<dyn CodeModeObserver> + Send),
    ) {
        for host in self.touched(session_id) {
            host.detach_turn(session_id, observer);
        }
    }

    fn preempt_turn<'a>(
        &'a self,
        session_id: &'a str,
    ) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        Box::pin(async move {
            let mut outcome = Ok(());
            for host in self.stoppable(session_id, Stop::Preempt) {
                let result = host.preempt_turn(session_id).await;
                outcome = outcome.and(result);
            }
            outcome
        })
    }

    fn settle_preempt(&self, session_id: &str) {
        for host in self.touched(session_id) {
            host.settle_preempt(session_id);
        }
    }

    fn retire_turn<'a>(
        &'a self,
        session_id: &'a str,
    ) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        Box::pin(async move {
            let mut outcome = Ok(());
            for host in self.retirement_hosts(session_id)? {
                outcome = outcome.and(host.retire_turn(session_id).await);
            }
            outcome
        })
    }

    fn end_session<'a>(
        &'a self,
        session_id: &'a str,
    ) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        Box::pin(async move {
            let mut outcome = Ok(());
            for host in self.touched(session_id) {
                outcome = outcome.and(host.end_session(session_id).await);
            }
            outcome
        })
    }

    fn cancel_turn<'a>(
        &'a self,
        session_id: &'a str,
    ) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        Box::pin(async move {
            let mut outcome = Ok(());
            for host in self.stoppable(session_id, Stop::Cancel) {
                let result = host.cancel_turn(session_id).await;
                outcome = outcome.and(result);
            }
            self.settle_cells(session_id);
            outcome
        })
    }

    fn cancel_turn_with_updates<'a>(
        &'a self,
        session_id: &'a str,
        observer: &'a mut dyn CodeModeObserver,
    ) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        Box::pin(async move {
            let mut outcome = Ok(());
            for host in self.stoppable(session_id, Stop::Cancel) {
                let result = host.cancel_turn_with_updates(session_id, observer).await;
                outcome = outcome.and(result);
            }
            self.settle_cells(session_id);
            outcome
        })
    }

    fn cancel_with_updates<'a>(
        &'a self,
        session_id: &'a str,
        observer: &'a mut dyn CodeModeObserver,
    ) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        Box::pin(async move {
            let mut outcome = Ok(());
            for host in self.stoppable(session_id, Stop::Cancel) {
                let result = host.cancel_with_updates(session_id, observer).await;
                outcome = outcome.and(result);
            }
            self.settle_cells(session_id);
            outcome
        })
    }

    fn cancel<'a>(&'a self, session_id: &'a str) -> HostFuture<'a, Result<(), CodeModeHostError>> {
        Box::pin(async move {
            let mut outcome = Ok(());
            for host in self.stoppable(session_id, Stop::Cancel) {
                let result = host.cancel(session_id).await;
                outcome = outcome.and(result);
            }
            self.settle_cells(session_id);
            outcome
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StaticHost(Vec<ToolDefinition>);

    impl CodeModeHost for StaticHost {
        fn tool_definitions(
            &self,
            _session_id: &str,
        ) -> Result<Vec<ToolDefinition>, CodeModeHostError> {
            Ok(self.0.clone())
        }

        fn execute<'a>(
            &'a self,
            _source: &'a str,
            _context: ToolContext<'a>,
        ) -> HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
            Box::pin(async { Err(CodeModeHostError::new("unused")) })
        }
    }

    #[test]
    fn transient_pins_end_per_session_not_per_family() {
        let executors = CodeModeExecutors::new();
        executors.pin_fork("fork");
        executors.inherit_pin("child", "fork");
        executors.forget("fork");
        assert!(!executors.is_execution_denied("fork"));
        assert!(executors.is_execution_denied("child"));
        executors.inherit_pin("grandchild", "child");
        executors.forget("child");
        assert!(executors.is_execution_denied("grandchild"));
        executors.forget("grandchild");
        assert!(!executors.is_execution_denied("grandchild"));
    }

    #[test]
    fn disconnected_pinned_hand_preserves_dispositions_and_recovers_on_attach() {
        let executors = CodeModeExecutors::new();
        executors.select_prompt_hand("sess-1", Some("sandbox"));
        assert!(executors.requires_hand("sess-1"));
        assert!(!executors.requires_hand("sess-local"));

        let err = executors
            .tool_definitions("sess-1")
            .expect_err("disconnected pinned hand must fail tool_definitions");
        assert!(
            err.to_string()
                .contains("hand `sandbox` selected for this session is not connected"),
            "unexpected error: {err}"
        );

        let route = NestedToolRoute::McpDispatch;
        for (structured_result, expected) in [
            (
                json!({"outcome_unknown":true}),
                "outcome unknown; do not retry",
            ),
            (
                json!({"outcome":"committed_result_unavailable"}),
                "committed; result unavailable; do not retry",
            ),
        ] {
            let call = NestedToolCall {
                call_id: "py/code-m1".into(),
                name: "mcp__alpha__echo".into(),
                input: Value::Null,
                output: crate::ToolOutputBody::Text(String::new()),
                structured_result,
                metadata: Some(
                    serde_json::value::to_raw_value(&route.receipt(Value::Null)).unwrap(),
                ),
                success: false,
                started_after_ns: 0,
                duration_ns: 0,
                settled_after_script: false,
            };
            let mut delivered = Delivered::new(None);
            delivered.update_routed(
                CodeModeUpdate::NestedCallStarted {
                    call_id: &call.call_id,
                    name: &call.name,
                    input: &call.input,
                },
                route,
            );
            assert!(delivered.summary().contains("unknown outcome"));
            delivered.update(CodeModeUpdate::NestedCallCompleted(&call));
            let failure = CodeModeExecutors::failed_after(&err, &delivered);
            let crate::ToolOutputBody::Text(summary) = failure.output else {
                panic!()
            };
            assert!(summary.contains(expected));
            assert_eq!(summary.matches(&call.name).count(), 1);
            assert!(failure.nested_calls.is_empty());
        }

        // Unpinned local session still returns Ok(vec![]).
        assert!(executors.tool_definitions("sess-local").unwrap().is_empty());

        // Attaching the hand immediately restores its tool definitions.
        let def = ToolDefinition::function(
            "bash",
            "run shell",
            serde_json::json!({"type": "object", "properties": {}}),
        );
        executors.insert("sandbox", Arc::new(StaticHost(vec![def])));
        let defs = executors
            .tool_definitions("sess-1")
            .expect("attached hand returns defs");
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].name(), "bash");
    }
}
