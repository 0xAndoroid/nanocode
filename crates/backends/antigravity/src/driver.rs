use crate::nanotools::NanoTools;
use crate::profile::Profile;
use crate::request::{Ids, Prefix};
use nanocode_agent_core::{
    Agent, AgentSessionContext, Capabilities, ForkRequest, HarnessFamily, Lineage, ModelSelection,
    ModelTransport, NanocodeError, Persistence, Result, ServiceTier, SessionCheckpoint, SideAnswer,
    SpawnOptions, SteerPriority, SteerReceiptStatus, Thinking,
    backend::{
        BackendFuture, BackendPrompt, BackendPromptRoute, BackendTurn, BackendTurnKey,
        ContextBudget, LifecycleBackend, ParkedCall, TurnBegun, TurnBoundary,
    },
    compaction::{CompactionOwner, Compactor, InstalledCompaction, LiveInstructions},
    events::{AgentEventKind, AgentEventPublisher, AgentEvents},
    input::{Prompt, PromptInput},
};
use nanocode_backend_antigravity_client::{Client, Content, FunctionCall, Part, Route};
use nanocode_durability::{DurableOwner, EncodedPayload, agent_error};
use nanocode_sync::{Atom, Notify, Signal, watch};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::RawValue};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

pub const USAGE_LOG: &str = "usage.jsonl";
pub(crate) const INSTALLED: &str = "installed_compaction";

pub struct Config {
    pub transient: bool,
    pub client: Client,
    pub profile: Profile,
    pub ids: Ids,
    pub nano: NanoTools,
    pub model: ModelSelection,
    pub thinking: Thinking,
    pub session: String,
    pub host_context: Option<Arc<str>>,
    pub logs: Option<PathBuf>,
    pub notice: Option<String>,
    pub durable: Option<DurableOwner>,
    pub lineage: Lineage,
    pub workspace: String,
    pub events: AgentEventPublisher,
    pub keep: Option<nanocode_durability::DurableSession>,
    pub handle: nanocode_agent_core::AgentHandle,
    pub committed: bool,
    pub facts: Option<crate::facts::AntigravityFacts>,
    pub host_reinvokes_root: bool,
    pub steer_preempts_model: bool,
    pub images: nanocode_tool_host::image::ImageHistory,
    pub pinned_template: crate::fold::PinnedTemplate,
    pub replaced_template: Option<crate::fold::PinnedTemplate>,
    pub live: crate::fold::PinnedTemplate,
    pub(crate) system: crate::prompts::Layout,
    pub instructions: Option<Arc<str>>,
    pub session_context: Arc<nanocode_home::SessionContext>,
    pub(crate) compaction_hooks: crate::harness::CompactionHooks,
}

pub(crate) struct Pinned {
    pub(crate) template: crate::fold::PinnedTemplate,
    pub(crate) prefix: Prefix,
}

impl Pinned {
    pub(crate) fn new(template: crate::fold::PinnedTemplate) -> Self {
        let prefix = Prefix::new(&template.system, &template.declarations);
        Self { template, prefix }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) enum Charge {
    Estimated(nanocode_agent_core::EstimatedUsdCost),
    Unpriced,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Usage {
    pub(crate) input: u64,
    pub(crate) cached: u64,
    pub(crate) output: u64,
    pub(crate) reasoning: u64,
    pub(crate) total: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) priority: Option<nanocode_agent_core::GeminiTokens>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) charge: Option<Charge>,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub(crate) struct Progress {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) instruction_revision: Option<u64>,
    #[serde(default)]
    pub(crate) usage: Usage,
    #[serde(default)]
    pub(crate) calls: u32,
    #[serde(default)]
    pub(crate) steers: Vec<(u32, u32)>,
    #[serde(default)]
    pub(crate) responses: Vec<Part>,
    #[serde(default)]
    pub(crate) message: String,
    #[serde(skip)]
    pub(crate) words_before_tools: Option<String>,
    #[serde(skip)]
    pub(crate) refuse_before_words: Option<String>,
}

#[derive(Clone, Default)]
pub struct State {
    pub(crate) pinned_template: Option<crate::fold::PinnedTemplate>,
    pub(crate) contents: Arc<Vec<Content>>,
    pub(crate) step: u64,
    pub(crate) calls: u64,
    pub(crate) streak: u32,
    pub(crate) requests: Vec<String>,
    pub(crate) settings_sent: bool,
    pub(crate) prompt_tokens: u64,
    pub(crate) context_step: u8,
    pub(crate) last_execution: Option<String>,
    pub(crate) executions: u64,
    pub(crate) operation: Option<String>,
    pub(crate) progress: Progress,
    pub(crate) transcript: Option<Vec<Content>>,
    pub(crate) installed: Option<InstalledCompaction>,
}

pub(crate) const OPEN: u8 = 0;
pub(crate) const CLOSING: u8 = 1;
pub(crate) const STOPPED: u8 = 2;

pub(crate) type Job = Box<dyn FnOnce() -> BackendFuture<()> + Send>;

#[derive(Clone)]
pub(crate) struct Steer {
    pub(crate) index: Option<u32>,
    pub(crate) after: Option<u32>,
    pub(crate) bound: Option<u32>,
    pub(crate) id: Option<String>,
    pub(crate) prompt: Prompt,
    pub(crate) due: Option<nanocode_platform::Instant>,
    pub(crate) cuts: bool,
}

pub(crate) struct Turn {
    pub(crate) settling_compaction: AtomicBool,
    pub(crate) key: u64,
    pub(crate) id: String,
    pub(crate) host_context: Arc<str>,
    pub(crate) pending: bool,
    pub(crate) automatic: bool,
    pub(crate) cancel: Signal,
    pub(crate) stop: Signal,
    pub(crate) started: AtomicBool,
    pub(crate) accepting: AtomicBool,
    pub(crate) ending: AtomicBool,
    pub(crate) calls: AtomicU32,
    pub(crate) steered: AtomicU32,
    pub(crate) spent: Atom<Usage>,
    pub(crate) recovered: Atom<Usage>,
    pub(crate) steers: Atom<Vec<Steer>>,
    pub(crate) preempt: watch::Sender<u64>,
    pub(crate) cut: watch::Sender<u64>,
    pub(crate) carried: Vec<(String, Prompt)>,
    pub(crate) begun: Option<TurnBegun>,
    pub(crate) opened: Signal,
    pub(crate) settled: Signal,
    pub(crate) events: AgentEventPublisher,
}

impl Turn {
    pub(crate) async fn open(&self) -> Result<()> {
        if let Some(begun) = &self.begun {
            begun().await?;
        }
        self.opened.fire();
        Ok(())
    }
}

pub(crate) struct Inner {
    pub(crate) config: Config,
    pub(crate) state: Atom<State>,
    pub(crate) settled: Atom<State>,
    pre_compaction: Atom<Option<State>>,
    pub(crate) profile: Atom<Profile>,
    pub(crate) thinking: Atom<Thinking>,
    fast_mode: AtomicBool,
    pub(crate) turns: Atom<BTreeMap<u64, Arc<Turn>>>,
    pub(crate) jobs: nanocode_sync::mpsc::UnboundedSender<Job>,
    pub(crate) steer_jobs: nanocode_sync::mpsc::UnboundedSender<Job>,
    pub(crate) life: AtomicU8,
    pub(crate) noticed: AtomicBool,
    pub(crate) notices: Atom<Vec<String>>,
    pub(crate) persistence_ready: Notify,
    pub(crate) pinned: Atom<Pinned>,
    pub(crate) replaced_pin: Atom<Option<Pinned>>,
    pub(crate) compactor: Compactor<Self>,
    pub(crate) admissions: crate::admission::Admissions,
    pub(crate) initialized: AtomicBool,
    pub(crate) pages: nanocode_sync::Slot<crate::pages::Pages>,
    pub(crate) auto_compact: Atom<Option<u64>>,
    pub(crate) unplaced: nanocode_sync::Slot<Vec<(String, String)>>,
}

struct PreCompaction<'a>(&'a Atom<Option<State>>);

impl Drop for PreCompaction<'_> {
    fn drop(&mut self) {
        drop(self.0.set(None));
    }
}

pub struct Driver {
    pub(crate) inner: Arc<Inner>,
    _compactions: CompactionOwner<Inner>,
}

pub(crate) fn emit(events: &AgentEventPublisher, kind: AgentEventKind, mut value: Value) {
    if let Some(map) = value.as_object_mut()
        && !map.contains_key("turn_id")
    {
        map.insert(
            "turn_id".to_owned(),
            Value::String(events.turn_id().unwrap_or(events.request_id()).to_owned()),
        );
    }
    if let Ok(raw) = RawValue::from_string(value.to_string()) {
        drop(events.publish_next(kind, raw.into()));
    }
}

pub(crate) fn prompt_text(input: &PromptInput) -> String {
    crate::images::prompt_text(input)
}

pub(crate) fn response(call: &FunctionCall, key: &str, body: String) -> Part {
    response_with_parts(call, key, body, Vec::new())
}

pub(crate) fn response_with_parts(
    call: &FunctionCall,
    key: &str,
    body: String,
    parts: Vec<Part>,
) -> Part {
    let mut part = Part::response_with_parts(call.name.clone(), key, body, parts);
    if let Some(response) = part.function_response.as_mut() {
        response.id.clone_from(&call.id);
    }
    part
}

impl State {
    pub(crate) fn push(&mut self, content: Content) {
        if let Some(transcript) = self.transcript.as_mut() {
            transcript.push(content.clone());
        }
        let contents = Arc::make_mut(&mut self.contents);
        if crate::sim::mutated(crate::sim::Mutation::ContentsCopied) {
            for content in contents.iter_mut() {
                let parts = (*content.parts).clone();
                content.parts = Arc::new(parts);
            }
        }
        contents.push(content);
    }

    pub(crate) fn settle(&mut self) {
        self.operation = None;
        self.progress = Progress::default();
    }

    pub(crate) fn restored_in(
        payload: &Value,
        settings: &nanocode_home::SessionSettings,
        workspace: &str,
    ) -> Result<Self> {
        let mut state = Self::restored(payload)?;
        if let Some(prior) = payload.get("workspace").and_then(Value::as_str)
            && prior != workspace
            && !settings.exact_instructions
            && let Some(template) = &mut state.pinned_template
        {
            crate::prompts::relocate(&mut template.system, prior, workspace);
        }
        Ok(state)
    }

    pub(crate) fn restored(payload: &Value) -> Result<Self> {
        let invalid =
            |error: serde_json::Error| NanocodeError::InvalidCheckpoint(error.to_string());
        if crate::pages::paged(payload) {
            return Err(NanocodeError::InvalidCheckpoint(
                "an antigravity checkpoint was restored before its pages were loaded".into(),
            ));
        }
        let contents: Vec<Content> = payload
            .get("contents")
            .map(Vec::<Content>::deserialize)
            .transpose()
            .map_err(invalid)?
            .unwrap_or_default();
        let number = |field: &str| payload.get(field).and_then(Value::as_u64).unwrap_or(0);
        let text = |field: &str| {
            payload
                .get(field)
                .and_then(Value::as_str)
                .map(str::to_owned)
        };
        let requests = payload
            .get("requests")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(invalid)?
            .unwrap_or_default();
        let progress = payload
            .get("progress")
            .filter(|progress| !progress.is_null())
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(invalid)?
            .unwrap_or_default();
        let streak = u32::try_from(number("streak")).map_err(|_| {
            NanocodeError::InvalidCheckpoint("antigravity streak exceeds u32".into())
        })?;
        let settings_sent = payload
            .get("settings_sent")
            .and_then(Value::as_bool)
            .unwrap_or(!contents.is_empty());
        Ok(Self {
            pinned_template: payload
                .get("pinned_template")
                .map(Option::deserialize)
                .transpose()
                .map_err(invalid)?
                .flatten(),
            settings_sent,
            transcript: None,
            contents: Arc::new(contents),
            step: number("step"),
            calls: number("calls"),
            streak,
            requests,
            prompt_tokens: number("prompt_tokens"),
            context_step: payload
                .get("context_step")
                .map(u8::deserialize)
                .transpose()
                .map_err(invalid)?
                .unwrap_or_default(),
            last_execution: text("last_execution"),
            executions: number("executions"),
            operation: text("operation"),
            progress,
            installed: installed_in(payload)?,
        })
    }
}

fn installed_in(payload: &Value) -> Result<Option<InstalledCompaction>> {
    payload
        .get(INSTALLED)
        .map(InstalledCompaction::deserialize)
        .transpose()
        .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))
}

pub(crate) fn payload_model(payload: &Value) -> Option<ModelSelection> {
    match payload.get("model")? {
        Value::String(model) if !model.trim().is_empty() => {
            Some(crate::harness::AntigravityHarness::selection(model.clone()))
        }
        model @ Value::Object(_) => serde_json::from_value(model.clone()).ok(),
        _ => None,
    }
}

impl crate::fold::PinnedTemplate {
    pub(crate) fn matches_settings(
        &self,
        live: &Self,
        settings: &nanocode_home::SessionSettings,
    ) -> bool {
        !(crate::sim::mutated(crate::sim::Mutation::PinDropsOnSettings)
            && settings.overrides_prefix())
            && (crate::sim::mutated(crate::sim::Mutation::SettingsChangeKeepsPin)
                || crate::sim::mutated(crate::sim::Mutation::PythonOnlyStaleTools)
                || !nanocode_agent_core::settings_repin(
                    self.settings.as_deref(),
                    live.settings.as_deref(),
                ))
    }
}

impl Inner {
    pub(crate) fn now() -> std::time::SystemTime {
        nanocode_platform::system_time()
    }

    pub(crate) fn load(&self) -> State {
        State::clone(&self.state.get())
    }

    pub(crate) fn restore_state(&self, payload: &Value) -> Result<State> {
        let settings = &self.config.session_context.settings;
        let mut state = State::restored_in(payload, settings, &self.config.workspace)?;
        if let Some(template) = &mut state.pinned_template
            && !template.matches_settings(&self.config.live, settings)
        {
            *template = self.live_template();
        }
        self.restore_pin(&mut state);
        Ok(state)
    }

    pub(crate) fn live_template(&self) -> crate::fold::PinnedTemplate {
        crate::fold::PinnedTemplate {
            system: self
                .config
                .system
                .render(self.compactor.instructions().as_deref()),
            ..self.config.live.clone()
        }
    }

    pub(crate) fn restore_pin(&self, state: &mut State) {
        self.replaced_pin.set(None);
        if let Some(template) = &state.pinned_template {
            self.pinned.set(Pinned::new(template.clone()));
        } else {
            state.pinned_template = Some(self.pinned.get().template.clone());
        }
    }

    pub(crate) fn save(&self, state: &State) {
        self.state.set(state.clone());
    }

    pub(crate) fn life(&self) -> u8 {
        self.life.load(Ordering::SeqCst)
    }

    pub(crate) fn stop(&self) {
        self.life.store(STOPPED, Ordering::SeqCst);
        self.compactor.close();
        self.persistence_ready.notify_waiters();
    }

    pub(crate) fn compaction_trigger(&self) -> Option<u64> {
        if self.config.session_context.settings.auto_compact == Some(false) {
            return None;
        }
        let limit = self.profile.get().compaction_limit;
        Some(match *self.auto_compact.get() {
            Some(trigger) if crate::sim::mutated(crate::sim::Mutation::TriggerClamped) => {
                trigger.min(limit)
            }
            Some(trigger) => trigger,
            None => limit,
        })
    }

    pub(crate) fn thinking(&self) -> Thinking {
        *self.thinking.get()
    }

    pub(crate) fn fast_mode(&self) -> bool {
        self.fast_mode.load(Ordering::Acquire)
    }

    const fn priority_route(&self) -> bool {
        matches!(
            self.config.client.endpoint().route,
            Route::GeminiApi | Route::Gateway
        )
    }

    pub(crate) fn set_fast_mode(&self, enabled: bool) -> Result<()> {
        self.config
            .model
            .capabilities(ModelTransport::Native)
            .check_fast_mode(enabled)?;
        if enabled && !self.priority_route() {
            return Err(NanocodeError::InvalidRequest(
                "Gemini priority requires the Gemini API or a compatible gateway".into(),
            ));
        }
        self.fast_mode.store(enabled, Ordering::Release);
        Ok(())
    }

    pub(crate) fn set_thinking(&self, thinking: Thinking) {
        self.thinking.set(thinking);
        self.profile.set(
            Profile::clone(&self.profile.get())
                .with_level(crate::harness::level(&self.config.model, thinking)),
        );
    }

    pub(crate) fn payload(&self, state: &State) -> Value {
        let mut payload = self.head(state);
        payload.insert(
            "contents".to_owned(),
            serde_json::to_value(&state.contents).expect("antigravity contents encode as JSON"),
        );
        Value::Object(payload)
    }

    pub(crate) fn head(&self, state: &State) -> serde_json::Map<String, Value> {
        let Value::Object(mut head) = json!({
            "format": crate::durability::FORMAT,
            "provider": crate::harness::FAMILY,
            "model": self.config.model,
            "thinking": self.thinking(),
            "workspace": self.config.workspace,
            "pinned_template": state.pinned_template.as_ref().unwrap_or(&self.pinned.get().template),
            "step": state.step,
            "settings_sent": state.settings_sent,
            "calls": state.calls,
            "streak": state.streak,
            "requests": state.requests,
            "prompt_tokens": state.prompt_tokens,
            "executions": state.executions,
            "last_execution": state.last_execution,
            "operation": state.operation,
            "progress": state.operation.as_ref().map(|_| &state.progress),
        }) else {
            unreachable!("a JSON object literal is an object");
        };
        if self.fast_mode() {
            head.insert("fast_mode".to_owned(), Value::Bool(true));
        }
        if state.context_step != 0 {
            head.insert("context_step".into(), state.context_step.into());
        }
        if let Some(installed) = &state.installed {
            head.insert(INSTALLED.to_owned(), json!(installed));
        }
        head
    }

    pub(crate) fn keep_pages(&self, pages: Option<crate::pages::Pages>) {
        if let Some(pages) = pages {
            drop(self.pages.put(pages));
        }
    }

    pub(crate) fn facts_only(&self) -> bool {
        self.config
            .facts
            .as_ref()
            .is_some_and(crate::facts::AntigravityFacts::keeps_only_facts)
    }

    pub(crate) async fn pin_facts(&self) -> Result<()> {
        let Some(facts) = self
            .config
            .facts
            .as_ref()
            .filter(|facts| facts.keeps_only_facts())
        else {
            return Ok(());
        };
        facts.pin().await
    }

    pub(crate) async fn write<T, F, Fut>(
        &self,
        state: &State,
        write: F,
    ) -> Result<nanocode_durability::Result<T>>
    where
        F: FnOnce(EncodedPayload) -> Fut,
        Fut: std::future::Future<Output = nanocode_durability::Result<T>>,
    {
        if self.facts_only() {
            let unset = EncodedPayload::encode(&Value::Null).map_err(agent_error)?;
            return Ok(write(unset).await);
        }
        let (mut pages, held) = match self.pages.take() {
            Some(pages) => (pages, true),
            None => (crate::pages::Pages::default(), false),
        };
        let payload = match pages.encode(self.head(state), &state.contents) {
            Ok(payload) => payload,
            Err(error) => {
                if held {
                    drop(self.pages.put(crate::pages::Pages::default()));
                }
                return Err(agent_error(error));
            }
        };
        let written = write(payload).await;
        if held {
            if written.is_ok() {
                pages.committed();
            }
            drop(self.pages.put(pages));
        }
        Ok(written)
    }

    pub(crate) async fn persist(&self, state: &State) -> Result<()> {
        self.save(state);
        if self.facts_only() && !crate::sim::mutated(crate::sim::Mutation::FactsPersistAdvances) {
            return Ok(());
        }
        let (Some(durable), Some(operation)) = (&self.config.durable, &state.operation) else {
            return Ok(());
        };
        self.write(state, |payload| durable.advance(operation.clone(), payload))
            .await?
            .map_err(agent_error)
    }

    pub(crate) fn checkpoint_of(&self, state: &State) -> SessionCheckpoint {
        SessionCheckpoint::native(
            self.config.session.clone(),
            self.config.model.clone(),
            self.thinking(),
            self.config.lineage.clone(),
            self.config.session.clone(),
            None,
            true,
            self.payload(state),
        )
        .with_service_tier(Some(ServiceTier::from_fast_mode(self.fast_mode())))
    }

    pub(crate) async fn before_compaction(&self, state: &State) {
        let Some(hook) = &self.config.compaction_hooks.before else {
            return;
        };
        let _scope =
            (!crate::sim::mutated(crate::sim::Mutation::CompactionSnapshotMissing)).then(|| {
                let mut snapshot = state.clone();
                snapshot.settle();
                let previous = self.pre_compaction.set(Some(snapshot));
                assert!(previous.is_none());
                PreCompaction(&self.pre_compaction)
            });
        hook(self.config.session.clone()).await;
    }

    pub(crate) fn at_latest_boundary<T>(&self, read: impl FnOnce(&State) -> T) -> T {
        let pre_compaction = self.pre_compaction.get();
        match pre_compaction.as_ref() {
            Some(state) => read(state),
            None => read(&self.settled.get()),
        }
    }

    pub(crate) fn checkpoint(&self) -> SessionCheckpoint {
        self.at_latest_boundary(|state| self.checkpoint_of(state))
    }

    pub(crate) fn boundary(&self) -> TurnBoundary {
        TurnBoundary::portable(self.checkpoint_of(&self.settled.get()))
    }
}

impl Driver {
    pub fn new(config: Config) -> Self {
        let (jobs, mut queue) = nanocode_sync::mpsc::unbounded_channel::<Job>();
        nanocode_platform::spawn(async move {
            while let Some(job) = queue.recv().await {
                job().await;
            }
        });
        let (steer_jobs, mut steer_queue) = nanocode_sync::mpsc::unbounded_channel::<Job>();
        nanocode_platform::spawn(async move {
            while let Some(job) = steer_queue.recv().await {
                job().await;
            }
        });
        let profile = config.profile.clone();
        let thinking = config.thinking;
        let pinned = Pinned::new(config.pinned_template.clone());
        let replaced_pin = config.replaced_template.clone().map(Pinned::new);
        let compactor = Compactor::new(
            config.session.clone(),
            config.events.clone(),
            LiveInstructions::new(config.instructions.clone()),
        );
        let fresh = State {
            pinned_template: Some(config.pinned_template.clone()),
            transcript: config.logs.is_some().then(Vec::new),
            ..State::default()
        };
        let inner = Arc::new(Inner {
            config,
            state: Atom::new(fresh.clone()),
            settled: Atom::new(fresh),
            pre_compaction: Atom::default(),
            profile: Atom::new(profile),
            thinking: Atom::new(thinking),
            fast_mode: AtomicBool::new(false),
            turns: Atom::default(),
            jobs,
            steer_jobs,
            life: AtomicU8::new(OPEN),
            pinned: Atom::new(pinned),
            replaced_pin: Atom::new(replaced_pin),
            compactor,
            admissions: crate::admission::Admissions::default(),
            noticed: AtomicBool::new(false),
            notices: Atom::default(),
            persistence_ready: Notify::new(),
            initialized: AtomicBool::new(false),
            pages: nanocode_sync::Slot::new(Some(crate::pages::Pages::default())),
            auto_compact: Atom::default(),
            unplaced: nanocode_sync::Slot::default(),
        });
        Self {
            _compactions: CompactionOwner::new(&inner),
            inner,
        }
    }

    pub(crate) fn restore_payload(self, payload: &Value, mut state: State) -> Result<Self> {
        state.pinned_template = Some(self.inner.pinned.get().template.clone());
        state.settle();
        state.transcript = self
            .inner
            .config
            .logs
            .is_some()
            .then(|| state.contents.to_vec());
        if let Some(thinking) = payload
            .get("thinking")
            .filter(|thinking| !thinking.is_null())
            .cloned()
            .map(serde_json::from_value::<Thinking>)
            .transpose()
            .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))?
        {
            self.inner.set_thinking(thinking);
        }
        self.inner.compactor.restored(state.installed.clone());
        self.inner.state.set(state.clone());
        self.inner.settled.set(state);
        Ok(self)
    }

    pub(crate) async fn restore_unfinished(&self) -> Result<()> {
        let (Some(owner), Some(session)) = (&self.inner.config.durable, &self.inner.config.keep)
        else {
            return Ok(());
        };
        let journal = session.state().await.map_err(agent_error)?;
        let Some(continuation) = journal
            .pending_operations()
            .into_iter()
            .find_map(|(_, operation)| operation.continuation.clone())
        else {
            return Ok(());
        };
        let payload = owner
            .load_payload(continuation)
            .await
            .map_err(agent_error)?
            .decode::<Value>()
            .map_err(agent_error)?;
        if let Some(installed) = installed_in(&payload)?
            && !crate::sim::mutated(crate::sim::Mutation::UnfinishedInstallUnread)
        {
            self.inner.compactor.restored(Some(installed));
        }
        Ok(())
    }

    pub(crate) fn restore_facts(self, mut resumed: crate::fold::Resumed) -> Self {
        self.inner.unplaced.put(std::mem::take(&mut resumed.steers));
        let state = self.inner.folded(resumed, None);
        self.inner.compactor.restored(state.installed.clone());
        self.inner.state.set(state.clone());
        self.inner.settled.set(state);
        self
    }

    pub fn seed_notice(&self, text: &str) {
        let mut state = self.inner.settled_state();
        state.step += 1;
        state.push(Content::user(vec![Part::text(
            nanocode_backend_antigravity_tools::system_message(text),
        )]));
        self.inner.state.set(state.clone());
        self.inner.settled.set(state);
    }

    pub async fn import(&self) -> Result<()> {
        let (Some(owner), Some(session)) = (&self.inner.config.durable, &self.inner.config.keep)
        else {
            return Ok(());
        };
        if !session
            .state()
            .await
            .map_err(agent_error)?
            .pending_operations()
            .is_empty()
        {
            return Ok(());
        }
        let settled = self.inner.settled.get();
        if self.inner.facts_only() {
            let turn = crate::control::candidate_id("fork");
            self.inner.sync_inherited(&turn, &settled).await?;
            return self.inner.sync_facts(&turn, &settled.contents).await;
        }
        self.inner
            .write(&settled, |payload| owner.commit_checkpoint(payload))
            .await?
            .map_err(agent_error)
    }
}

fn unsupported<T: Send + 'static>(capability: &'static str) -> BackendFuture<Result<T>> {
    Box::pin(async move { Err(NanocodeError::UnsupportedCapability { capability }) })
}

fn done() -> BackendFuture<Result<()>> {
    Box::pin(async { Ok(()) })
}

impl LifecycleBackend for Driver {
    fn harness_family(&self) -> HarnessFamily {
        HarnessFamily::new(crate::harness::FAMILY)
    }

    fn capabilities(&self) -> Capabilities {
        let mut capabilities = Capabilities::NONE;
        capabilities.checkpoint = true;
        capabilities.compaction = true;
        capabilities.resume = self.inner.config.durable.is_some();
        capabilities.steering = true;
        capabilities.identified_steering = true;
        capabilities.side_question = true;
        capabilities.fork = true;
        capabilities.fork_at = true;
        capabilities.side_conversation = true;
        capabilities.spawn = true;
        capabilities.developer_messages = true;
        capabilities.thinking = nanocode_agent_core::Mutability::BetweenTurns;
        if self.inner.config.model.supports_fast_mode() && self.inner.priority_route() {
            capabilities.service_tier = nanocode_agent_core::Mutability::BetweenTurns;
        }
        capabilities
    }

    fn persistence(&self) -> Option<Persistence> {
        self.inner
            .config
            .durable
            .as_ref()
            .map(|_| Persistence::durable(self.inner.config.session.clone()))
    }

    fn supports_attempt_gate(&self) -> bool {
        true
    }

    fn submit(&self, mut prompt: BackendPrompt) -> BackendFuture<Result<BackendTurn>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            crate::images::store_prompt_images(&inner.config.images, &mut prompt.prompt).await?;
            for (_, carried) in &mut prompt.carried_steers {
                crate::images::store_prompt_images(&inner.config.images, carried).await?;
            }
            inner.admit(prompt).await
        })
    }

    fn route(&self, mut prompt: BackendPrompt) -> BackendFuture<Result<BackendPromptRoute>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            crate::images::store_prompt_images(&inner.config.images, &mut prompt.prompt).await?;
            for (_, carried) in &mut prompt.carried_steers {
                crate::images::store_prompt_images(&inner.config.images, carried).await?;
            }
            inner.route(prompt).await
        })
    }

    fn steer(&self, key: BackendTurnKey, mut prompt: Prompt) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            crate::images::store_prompt_images(&inner.config.images, &mut prompt).await?;
            inner.steer(key.0, None, prompt, SteerPriority::Next).await
        })
    }

    fn steer_with_id(
        &self,
        key: BackendTurnKey,
        id: String,
        mut prompt: Prompt,
    ) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            crate::images::store_prompt_images(&inner.config.images, &mut prompt).await?;
            inner
                .steer(key.0, Some(id), prompt, SteerPriority::Next)
                .await
        })
    }

    fn steer_with_priority(
        &self,
        key: BackendTurnKey,
        id: String,
        mut prompt: Prompt,
        priority: SteerPriority,
    ) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            crate::images::store_prompt_images(&inner.config.images, &mut prompt).await?;
            inner.steer(key.0, Some(id), prompt, priority).await
        })
    }

    fn withdraw_steer(&self, key: BackendTurnKey, id: String) -> BackendFuture<Result<bool>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.withdraw_steer(key.0, &id).await })
    }

    fn steer_receipt(
        &self,
        id: String,
        mut prompt: Prompt,
    ) -> BackendFuture<Result<SteerReceiptStatus>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            crate::images::store_prompt_images(&inner.config.images, &mut prompt).await?;
            match (&inner.config.durable, &inner.config.facts) {
                (Some(owner), Some(facts)) if facts.keeps_only_facts() => {
                    crate::steers::receipt(owner, facts, id, &prompt).await
                }
                (Some(owner), _) => owner.steer_receipt(id, &prompt).await.map_err(agent_error),
                (None, _) => Ok(SteerReceiptStatus::Unknown),
            }
        })
    }

    fn unfinished_request(&self, id: String) -> BackendFuture<Result<bool>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            match &inner.config.durable {
                Some(owner) => owner.unfinished_operation(id).await.map_err(agent_error),
                None => Ok(false),
            }
        })
    }

    fn finished_request(&self, id: String) -> BackendFuture<Result<bool>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            match &inner.config.durable {
                Some(owner) => owner.finished_operation(id).await.map_err(agent_error),
                None => Ok(false),
            }
        })
    }

    fn cancel(&self, key: BackendTurnKey) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.cancel(key.0).await })
    }

    fn end_after_tools(&self, key: BackendTurnKey) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            inner.end_after_tools(key.0);
            Ok(())
        })
    }

    fn cancel_active(&self) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.cancel_active().await })
    }

    fn persist_initial(&self) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.persist_initial().await })
    }

    fn discard_initial(&self) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.discard_initial().await })
    }

    fn set_harness_model(&self, model: ModelSelection) -> BackendFuture<Result<()>> {
        let same = model == self.inner.config.model;
        Box::pin(async move {
            match same {
                true => Ok(()),
                false => Err(NanocodeError::InvalidRequest(
                    "the model is fixed for this thread; start a new thread to use another model"
                        .into(),
                )),
            }
        })
    }

    fn set_thinking(&self, thinking: Thinking) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            inner
                .config
                .model
                .capabilities(ModelTransport::Native)
                .check_thinking(thinking)?;
            inner.set_thinking(thinking);
            Ok(())
        })
    }

    fn set_auto_compact_token_limit(&self, limit: Option<u64>) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            if inner.life() != OPEN {
                return Err(NanocodeError::AgentStopped);
            }
            if let Some(trigger) = limit {
                ContextBudget::check_trigger(trigger, inner.profile.get().context_window)?;
            }
            inner.auto_compact.set(limit);
            Ok(())
        })
    }

    fn settings(
        &self,
    ) -> BackendFuture<Result<(ModelSelection, Thinking, nanocode_agent_core::ReasoningMode)>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            if inner.life() != OPEN {
                return Err(NanocodeError::AgentStopped);
            }
            Ok((
                inner.config.model.clone(),
                inner.thinking(),
                nanocode_agent_core::ReasoningMode::Standard,
            ))
        })
    }

    fn set_fast_mode(&self, enabled: bool) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            if inner.life() != OPEN {
                return Err(NanocodeError::AgentStopped);
            }
            inner.set_fast_mode(enabled)
        })
    }

    fn compactions(&self) -> Result<Box<dyn nanocode_agent_core::compaction::Compactions>> {
        Ok(nanocode_agent_core::compaction::prepared(&self.inner))
    }

    fn side_question(&self, question: String) -> BackendFuture<Result<SideAnswer>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.side_question(question).await })
    }

    fn generate_title_with_model(
        &self,
        content: String,
        model: ModelSelection,
    ) -> BackendFuture<Result<Option<String>>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.generate_title(content, model).await })
    }

    fn context_budget(&self) -> BackendFuture<Result<ContextBudget>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            if inner.life() != OPEN {
                return Err(NanocodeError::AgentStopped);
            }
            Ok(ContextBudget {
                window: inner.profile.get().context_window,
                trigger: inner.compaction_trigger(),
                estimated_input: inner.settled.get().next_input(),
            })
        })
    }

    fn transcript(&self) -> BackendFuture<Result<Vec<nanocode_agent_core::input::PromptMessage>>> {
        let settled = self.inner.settled.get();
        Box::pin(async move { Ok(crate::durability::prompt_messages(&settled.contents)) })
    }

    fn append_developer_message(&self, text: String) -> BackendFuture<Result<AgentSessionContext>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            inner.append_notice(text, None).await?;
            Ok(AgentSessionContext::from_backend(
                inner.config.workspace.clone(),
                Vec::new(),
            ))
        })
    }

    fn append_developer_notice(
        &self,
        text: String,
        prefix: Option<String>,
    ) -> BackendFuture<Result<bool>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.append_notice(text, prefix).await })
    }

    fn context(&self) -> BackendFuture<Result<AgentSessionContext>> {
        unsupported("context")
    }

    fn checkpoint(&self) -> BackendFuture<Result<SessionCheckpoint>> {
        let checkpoint = self.inner.checkpoint();
        Box::pin(async move { Ok(checkpoint) })
    }

    fn spawn(&self, options: SpawnOptions) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        let handle = self.inner.config.handle.clone();
        Box::pin(async move { handle.spawn_with(options).await })
    }

    fn fork(&self, request: ForkRequest) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        let handle = self.inner.config.handle.clone();
        Box::pin(async move { handle.fork(request).await })
    }

    fn flush(&self) -> BackendFuture<Result<()>> {
        done()
    }

    fn shutdown(&self) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.shutdown().await })
    }

    fn set_parking(&self, _parking: bool) {}

    fn parked(&self, _after: u64) -> BackendFuture<u64> {
        Box::pin(std::future::pending())
    }

    fn park(&self) -> BackendFuture<Result<Option<Arc<dyn ParkedCall>>>> {
        Box::pin(async { Ok(None) })
    }

    fn unpark(&self, _call: Arc<dyn ParkedCall>) {}

    fn is_stopped(&self) -> bool {
        self.inner.life() != OPEN
    }
}
