use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
};

use nanocode_agent_core::backend::ChildJournal;
use nanocode_agent_core::compaction::InstalledCompaction;
use nanocode_agent_core::{NanocodeError, Result as AgentResult, SteerReceiptStatus};
use nanocode_durability::{
    Admission, BeginStep, DurableSession, EncodedPayload, SharedStore, StateStore, StepRecovery,
    StepStatus, agent_error, agent_store_error,
    facts::{FactLog, Folded},
};
use nanocode_sync::SwapOption;
use serde_json::Value;

use crate::{
    CodexBuilder,
    client::{
        responses::{ResponseHistory, ResponseItem},
        tower::{CodeCall, qualified_tool_name},
    },
    execution::{
        ExecutionAdmission, ExecutionContinuation, ExecutionFuture, ExecutionOutput,
        ExecutionPolicy, ExecutionSteer, ExecutionStepAdmission, IdentifiedExecutionSteer,
    },
    session::{SessionId, SessionSnapshot},
};

use super::{
    CodexFacts, CodexFold, DurableExecution, StagedModel,
    fold::{OpenRound, RoundStep},
    raw, steers,
};

struct Resumed {
    snapshot: SessionSnapshot,
    settings: Option<super::Settings>,
    prompt_cache_retention: Option<crate::client::PromptCacheRetention>,
    prompt_cache_ttl: Option<crate::client::PromptCacheTtl>,
    open: Option<String>,
    logical_turn: (u64, Option<String>),
    round: Option<Round>,
    steers: Vec<(String, String, u32)>,
    last_compaction: Option<InstalledCompaction>,
}

struct Round {
    model: StagedModel,
    steps: BTreeMap<String, RoundStep>,
}

fn replayed(round: OpenRound, held: usize) -> Round {
    let recorded = serde_json::json!({
        "response": {
            "id": round.id,
            "status": "completed",
            "end_turn": null,
            "output_items": round.output,
            "usage": null,
            "time_to_first_event_ns": 0,
            "time_to_first_output_ns": null,
        },
        "attempt": 0,
        "connection_generation": 0,
        "server_reasoning_included": false,
        "duration_ns": 0,
    })
    .to_string();
    Round {
        model: StagedModel {
            recorded,
            held: round.history.len()..held,
            continuation: round.continuation,
        },
        steps: round.steps.into_iter().collect(),
    }
}

fn invalid(reason: &str) -> NanocodeError {
    NanocodeError::InvalidCheckpoint(format!("a facts-only Codex session {reason}"))
}

fn resumed(fold: &CodexFold, state_id: &str) -> AgentResult<Option<Resumed>> {
    let history = fold.resumable_history();
    if history.is_empty() {
        return Ok(None);
    }
    let open = fold.open_turn().map(str::to_owned);
    let round = fold
        .open_round()
        .filter(|_| {
            open.is_some() && !crate::sim::mutated(crate::sim::Mutation::FactsRoundUnreplayed)
        })
        .map(|round| replayed(round, history.len()));
    let template = fold.template().map(|(template, _)| template);
    let model = template
        .and_then(|template| template.get("model"))
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| invalid("holds history without its request template"))?;
    let rendered = fold.rendered_template();
    let lineage_id = (!crate::sim::mutated(crate::sim::Mutation::FactsSessionIdUnrestored))
        .then(|| {
            rendered
                .map(|(template, _)| template.session_id())
                .filter(|value| !value.is_empty())
                .or_else(|| {
                    template
                        .and_then(|template| template.get("client_metadata"))
                        .and_then(|metadata| metadata.get("session_id"))
                        .and_then(serde_json::Value::as_str)
                        .filter(|value| !value.is_empty())
                })
        })
        .flatten()
        .unwrap_or(state_id);
    let Some((workspace, context)) = fold.context() else {
        if fold.open_round().is_none() && fold.continuation().is_none() {
            return Ok(None);
        }
        return Err(invalid("holds history without its canonical context"));
    };
    let prompt_cache_key = (!crate::sim::mutated(crate::sim::Mutation::FactsCacheKeyUnrestored))
        .then(|| {
            rendered
                .map(|(template, _)| template.prompt_cache_key())
                .filter(|value| !value.is_empty())
                .or_else(|| {
                    template
                        .and_then(|template| template.get("prompt_cache_key"))
                        .and_then(serde_json::Value::as_str)
                        .filter(|value| !value.is_empty())
                })
        })
        .flatten()
        .unwrap_or(state_id);
    let continuation_policy =
        (!crate::sim::mutated(crate::sim::Mutation::ResumedContinuationPolicyUnseeded))
            .then(|| {
                rendered.and_then(|(template, _)| {
                    let raw_model = template.model();
                    let parsed_model = crate::client::Model::known(raw_model)
                        .or_else(|| {
                            raw_model
                                .rsplit_once('/')
                                .and_then(|(_, suffix)| crate::client::Model::known(suffix))
                        })
                        .or_else(|| raw_model.parse::<crate::client::Model>().ok())?;
                    let thinking = template
                        .reasoning_effort()
                        .parse::<crate::client::Thinking>()
                        .ok()?;
                    let service_tier = match template.service_tier() {
                        None => crate::client::pricing::ServiceTier::Standard,
                        Some("priority") => {
                            if let Some(settings) = fold.settings()
                                && matches!(
                                    settings.service_tier,
                                    crate::client::pricing::ServiceTier::Fast
                                        | crate::client::pricing::ServiceTier::Priority
                                )
                            {
                                settings.service_tier
                            } else {
                                crate::client::pricing::ServiceTier::Priority
                            }
                        }
                        Some("ultrafast") => crate::client::pricing::ServiceTier::Ultrafast,
                        Some("fast") => crate::client::pricing::ServiceTier::Fast,
                        _ => crate::client::pricing::ServiceTier::Standard,
                    };
                    Some(crate::model::run::ContinuationPolicy {
                        model: parsed_model,
                        thinking,
                        service_tier,
                        reasoning_effort_updates: template.reasoning_effort_updates(),
                    })
                })
            })
            .flatten();
    let prompt_cache_retention =
        rendered.and_then(|(template, _)| template.prompt_cache_retention());
    let prompt_cache_ttl = rendered.and_then(|(template, _)| template.prompt_cache_ttl());
    let logical_turn = fold
        .logical_turn()
        .map_or((0, None), |(turn, owner)| (turn, owner.map(str::to_owned)));
    let prefix = (!fold.prefix().is_empty()).then(|| Arc::from(fold.prefix().to_vec()));
    Ok(Some(Resumed {
        snapshot: SessionSnapshot::from_facts(
            model.to_owned(),
            lineage_id.to_owned(),
            prompt_cache_key.to_owned(),
            workspace.to_owned(),
            prefix,
            fold.prefix_settings().map(str::to_owned),
            context.clone(),
            ResponseHistory::new(history),
            fold.client_authored().clone(),
            fold.settings(),
            fold.reasoning().cloned().unwrap_or_default(),
            fold.context_step,
            fold.context_tokens()
                .filter(|_| !crate::sim::mutated(crate::sim::Mutation::FactsUsageUnrestored)),
        )
        .with_cut(fold.host_binding().cloned(), fold.baseline.clone())
        .continuing(
            fold.continuation()
                .filter(|_| !crate::sim::mutated(crate::sim::Mutation::ContinuationUnrestored)),
        )
        .with_continuation_policy(continuation_policy)
        .with_force_compaction(
            fold.force_compaction()
                && !crate::sim::mutated(crate::sim::Mutation::FactsOverflowUnrestored),
        ),
        settings: fold
            .settings()
            .filter(|_| !crate::sim::mutated(crate::sim::Mutation::SettingsUnrestored)),
        prompt_cache_retention,
        prompt_cache_ttl,
        open,
        logical_turn,
        round,
        steers: fold.pending_steers(),
        last_compaction: fold.last_compaction().cloned(),
    }))
}

impl SessionSnapshot {
    pub(crate) async fn fork_boundary(
        store: &SharedStore,
        parent: &str,
    ) -> AgentResult<Option<Self>> {
        let logs = store
            .facts()
            .ok_or_else(|| invalid("has no parent fact log"))?;
        let log = logs.scoped(parent, true);
        let Some(folded) = Folded::<CodexFold>::before_incomplete_turn(&*log)
            .await
            .map_err(agent_store_error)?
        else {
            return Ok(None);
        };
        let committed =
            resumed(folded.state(), parent)?.ok_or(NanocodeError::ForkBeforeCompletedTurn)?;
        Ok(Some(committed.snapshot))
    }
}

pub(crate) struct FactsOpened {
    pub(crate) policy: Arc<dyn ExecutionPolicy>,
    pub(crate) snapshot: Option<SessionSnapshot>,
    has_started: bool,
    pub(crate) settings: Option<super::Settings>,
    pub(crate) prompt_cache_retention: Option<crate::client::PromptCacheRetention>,
    pub(crate) prompt_cache_ttl: Option<crate::client::PromptCacheTtl>,
    pub(crate) origin: Option<crate::Origin>,
}

#[derive(Clone, Copy)]
pub(crate) enum InitialFacts {
    Template,
    InheritedHistory,
}

async fn opened(
    state: &DurableSession,
    log: Arc<dyn FactLog>,
    explicit_prompt_cache_key: Option<String>,
    pinned_settings: Option<String>,
    initial_facts: InitialFacts,
) -> AgentResult<FactsOpened> {
    let state_id = state.state_id().to_owned();
    let facts = CodexFacts::open(log)?.keeping_only_facts(true);
    let (resumed, has_started) = facts
        .read({
            let state_id = state_id.clone();
            move |fold| (resumed(fold, &state_id), fold.has_started())
        })
        .await?;
    let resumed = resumed?;
    let (
        snapshot,
        settings,
        prompt_cache_retention,
        prompt_cache_ttl,
        open,
        logical_turn,
        round,
        steers,
        last_compaction,
    ) = match resumed {
        Some(resumed) => (
            Some(resumed.snapshot),
            resumed.settings,
            resumed.prompt_cache_retention,
            resumed.prompt_cache_ttl,
            resumed.open,
            resumed.logical_turn,
            resumed.round,
            resumed.steers,
            resumed.last_compaction,
        ),
        None => (
            None,
            None,
            None,
            None,
            None,
            (0, None),
            None,
            Vec::new(),
            None,
        ),
    };
    let steps = round.map(|round| {
        facts.stage_model(Some(round.model));
        round.steps
    });
    let scratch = DurableSession::open_scratch(
        nanocode_durability::MemoryStore::owned().map_err(agent_error)?,
        state_id.clone(),
        None,
    )
    .await
    .map_err(agent_error)?;
    let (owner, _) = scratch.acquire_agent().await.map_err(agent_error)?;
    let policy = FactsExecution {
        journal: DurableExecution::ready(owner, scratch, state_id.clone(), None),
        store: state.shared_store(),
        state_id,
        facts,
        open: SwapOption::empty(),
        logical_turn,
        last_compaction,
        round: SwapOption::from_pointee(steps),
        model_calls: AtomicU32::new(0),
        pending: nanocode_sync::Slot::new(Some(steers)),
        explicit_prompt_cache_key,
        pinned_settings,
        initial_facts,
    };
    if let Some(open) = open {
        policy.open.store(Some(Arc::new(open)));
    }
    Ok(FactsOpened {
        policy: Arc::new(policy),
        snapshot,
        has_started,
        settings,
        prompt_cache_retention,
        prompt_cache_ttl,
        origin: None,
    })
}

pub(crate) async fn open_child(
    mut store: SharedStore,
    child: String,
    record: Option<nanocode_durability::SessionRecord>,
    explicit_prompt_cache_key: Option<String>,
    settings: &nanocode_home::SessionSettings,
    initial_facts: InitialFacts,
) -> AgentResult<(FactsOpened, ChildJournal)> {
    let stored = store
        .read_summary(&child)
        .await
        .map_err(agent_store_error)?
        .map(|summary| serde_json::from_str::<nanocode_durability::SessionRecord>(&summary.value))
        .transpose()
        .map_err(|error| invalid(&format!("has an invalid child record: {error}")))?;
    let stored_origin = stored.as_ref().map(|record| record.lineage.origin);
    let recorded_fork = stored
        .as_ref()
        .zip(record.as_ref())
        .is_some_and(|(stored, requested)| {
            stored.session_id == child && stored.lineage == requested.lineage
        });
    let record = stored.or(record);
    let state = DurableSession::open_shared_described(store, child, None, record)
        .await
        .map_err(agent_error)?;
    let log = state
        .facts()
        .ok_or_else(|| invalid("spawned a child on a store that keeps no facts"))?;
    let mut opened = opened(
        &state,
        log,
        explicit_prompt_cache_key,
        nanocode_agent_core::pinned_settings(settings),
        initial_facts,
    )
    .await?;
    if matches!(initial_facts, InitialFacts::InheritedHistory)
        && (opened.has_started || (opened.snapshot.is_some() && !recorded_fork))
        && !crate::sim::mutated(crate::sim::Mutation::FactsForkOverHistory)
    {
        return Err(NanocodeError::InvalidCheckpoint(
            "a fork opened on a session that already holds history".into(),
        ));
    }
    opened.origin = stored_origin;
    Ok((opened, state.child_journal()))
}

pub(super) async fn keep_only_facts<F>(
    mut builder: CodexBuilder<F>,
    state: &DurableSession,
    log: Arc<dyn FactLog>,
) -> AgentResult<CodexBuilder<F>> {
    let state_id = state.state_id().to_owned();
    let explicit_prompt_cache_key = builder.explicit_prompt_cache_key().map(str::to_owned);
    let pinned_settings = nanocode_agent_core::pinned_settings(&builder.session_context().settings);
    builder = builder
        .child_journal(state.child_journal())
        .inlined_images();
    if builder.explicit_session_id().is_none()
        && let Ok(session_id) = state_id.parse::<SessionId>()
    {
        builder = builder.session_id(session_id);
    }
    builder = builder.default_prompt_cache_key(state_id);
    let opened = opened(
        state,
        log,
        explicit_prompt_cache_key,
        pinned_settings,
        InitialFacts::Template,
    )
    .await?;
    if !builder.prompt_cache_retention_explicit
        && let Some(retention) = opened.prompt_cache_retention
    {
        builder.config.prompt_cache_retention = Some(retention);
    }
    if !builder.prompt_cache_ttl_explicit
        && let Some(ttl) = opened.prompt_cache_ttl
    {
        builder.config.prompt_cache_ttl = Some(ttl);
    }
    if let Some(snapshot) = opened.snapshot {
        builder = builder.resume_native_snapshot(snapshot);
        if let Some(settings) = opened.settings {
            builder = builder.folded_settings(settings);
        }
    }
    Ok(builder.execution_policy(opened.policy))
}

struct FactsExecution {
    state_id: String,
    store: SharedStore,
    facts: CodexFacts,
    open: SwapOption<String>,
    logical_turn: (u64, Option<String>),
    last_compaction: Option<InstalledCompaction>,
    round: SwapOption<BTreeMap<String, RoundStep>>,
    model_calls: AtomicU32,
    journal: DurableExecution,
    pending: nanocode_sync::Slot<Vec<(String, String, u32)>>,
    explicit_prompt_cache_key: Option<String>,
    pinned_settings: Option<String>,
    initial_facts: InitialFacts,
}

impl FactsExecution {
    fn model_step(&self) -> ExecutionStepAdmission {
        if let Some(model) = self.facts.take_staged() {
            return ExecutionStepAdmission::Replay(model.recorded.clone());
        }
        self.round.store(None);
        ExecutionStepAdmission::Execute
    }

    fn tool_step(&self, input_json: &str) -> AgentResult<ExecutionStepAdmission> {
        let Some(round) = self.round.load_full() else {
            return Ok(ExecutionStepAdmission::Execute);
        };
        let call: CodeCall = serde_json::from_str(input_json)
            .map_err(|error| invalid(&format!("began a tool step it cannot read: {error}")))?;
        Ok(match round.get(&call.call_id) {
            Some(RoundStep::Settled { items, success }) => ExecutionStepAdmission::Replay(
                serde_json::json!({
                    "cell": null,
                    "call_id": call.call_id,
                    "tool": qualified_tool_name(&call.name, call.namespace.as_deref()),
                    "success": success,
                    "duration_ns": 0,
                    "work_duration_ns": 0,
                    "metadata": null,
                    "response_items": items,
                })
                .to_string(),
            ),
            Some(RoundStep::Undispatched)
                if call.namespace.is_none()
                    && call.name == nanocode_tool_host::code_mode::PYTHON_TOOL_NAME =>
            {
                ExecutionStepAdmission::Interrupted
            }
            Some(RoundStep::Intended)
                if !self.facts.reconciles()
                    || crate::sim::mutated(crate::sim::Mutation::UndispatchedUnknown) =>
            {
                ExecutionStepAdmission::Interrupted
            }
            Some(RoundStep::Intended | RoundStep::Undispatched) | None => {
                ExecutionStepAdmission::Execute
            }
        })
    }

    async fn admitted(
        &self,
        operation_id: String,
        input_json: String,
    ) -> AgentResult<Admission<Value, Value>> {
        self.journal
            .owner
            .admit_typed::<_, Value, Value>(operation_id, &raw(input_json)?)
            .await
            .map_err(agent_error)
    }

    async fn completed_model_calls(&self, operation_id: &str) -> AgentResult<u32> {
        let state = self.journal.session.state().await.map_err(agent_error)?;
        let Some(operation) = state.operation(operation_id) else {
            return Ok(0);
        };
        let completed = operation
            .steps
            .iter()
            .filter(|(_, step)| {
                step.kind == "model_call" && matches!(step.status, StepStatus::Completed(_))
            })
            .filter_map(|(id, _)| id.strip_prefix("model-")?.parse::<u32>().ok())
            .fold(operation.retired_model_calls, u32::max);
        Ok(completed)
    }

    async fn refolded(&self, operation_id: &str) -> AgentResult<Option<SessionSnapshot>> {
        let state_id = self.state_id.clone();
        let Some(resumed) = self
            .facts
            .read(move |fold| resumed(fold, &state_id))
            .await??
            .filter(|resumed| resumed.open.as_deref() == Some(operation_id))
        else {
            return Ok(None);
        };
        let completed = self.completed_model_calls(operation_id).await?;
        let model_calls = match resumed.round {
            Some(round) => {
                self.facts.stage_model(Some(round.model));
                self.round.store(Some(Arc::new(round.steps)));
                completed.saturating_sub(1)
            }
            None => {
                self.facts.stage_model(None);
                self.round.store(None);
                completed
            }
        };
        self.model_calls.store(model_calls, Ordering::Release);
        self.open.store(Some(Arc::new(operation_id.to_owned())));
        Ok(Some(resumed.snapshot))
    }

    fn unstage(&self) {
        self.facts.stage_model(None);
        self.round.store(None);
        self.open.store(None);
        self.model_calls.store(0, Ordering::Release);
        drop(self.pending.take());
    }

    async fn admission(
        &self,
        operation_id: &str,
        input_json: String,
    ) -> AgentResult<ExecutionAdmission> {
        self.admitted(operation_id.to_owned(), input_json).await?;
        Ok(match self.resumes(operation_id) {
            true => ExecutionAdmission::Resume,
            false => ExecutionAdmission::Execute,
        })
    }

    async fn pend(&self, operation_id: &str) -> AgentResult<()> {
        if !self.resumes(operation_id) {
            return Ok(());
        }
        for (message_id, input, after) in self.pending.take().unwrap_or_default() {
            self.journal
                .accept_identified_steer(operation_id.to_owned(), message_id, after, input)
                .await?;
        }
        Ok(())
    }

    fn resumes(&self, operation_id: &str) -> bool {
        !crate::sim::mutated(crate::sim::Mutation::FactsResumeExecutes)
            && self
                .open
                .load_full()
                .is_some_and(|open| *open == operation_id)
    }
}

fn done<'a>() -> ExecutionFuture<'a, AgentResult<()>> {
    Box::pin(async { Ok(()) })
}

fn unset() -> AgentResult<EncodedPayload> {
    EncodedPayload::encode(&Value::Null).map_err(agent_error)
}

impl ExecutionPolicy for FactsExecution {
    fn durable_state_id(&self) -> Option<String> {
        Some(self.state_id.clone())
    }

    fn facts(&self) -> Option<&CodexFacts> {
        Some(&self.facts)
    }

    fn facts_store(&self) -> Option<SharedStore> {
        (!crate::sim::mutated(crate::sim::Mutation::FactsChildInMemory)).then(|| self.store.clone())
    }

    fn logical_turn(&self) -> Option<(u64, Option<String>)> {
        if crate::sim::mutated(crate::sim::Mutation::FactsTurnUnseeded) {
            return None;
        }
        Some(self.logical_turn.clone())
    }

    fn last_compaction(&self) -> Option<InstalledCompaction> {
        self.last_compaction.clone()
    }

    fn commit_checkpoint<'a>(
        &'a self,
        _snapshot: SessionSnapshot,
    ) -> ExecutionFuture<'a, AgentResult<()>> {
        done()
    }

    fn commits_initial(&self) -> bool {
        true
    }

    fn commit_initial_checkpoint<'a>(
        &'a self,
        snapshot: Option<SessionSnapshot>,
        settings: crate::execution::InitialSettings,
    ) -> ExecutionFuture<'a, AgentResult<()>> {
        Box::pin(async move {
            if self.facts.read(|fold| fold.template().is_some()).await? {
                return Ok(());
            }
            match (self.initial_facts, snapshot) {
                (InitialFacts::InheritedHistory, _)
                    if crate::sim::mutated(crate::sim::Mutation::FactsForkSeedSkipped) => {}
                (InitialFacts::InheritedHistory, None) => {
                    return Err(invalid("forked without a checkpoint"));
                }
                (_, Some(snapshot)) => return self.facts.seed(snapshot, self.initial_facts).await,
                (InitialFacts::Template, None) => {}
            }
            let mut template = serde_json::Map::new();
            template.insert("model".into(), Value::from(settings.model.as_str()));
            template.insert(
                "service_tier".into(),
                Value::from(settings.service_tier.as_str()),
            );
            if let Some(prompt_cache_key) = self.explicit_prompt_cache_key.as_deref() {
                template.insert("prompt_cache_key".into(), Value::from(prompt_cache_key));
            }
            let decision = super::CodexDecision::Template {
                host_binding: settings.host_binding,
                request: serde_json::value::to_raw_value(&template).map_err(|error| {
                    invalid(&format!(
                        "holds a request template that does not encode: {error}"
                    ))
                })?,
                tool_output_tokens: crate::model::run::spawned_tool_output_tokens(settings.model),
                settings: self.pinned_settings.clone(),
            };
            let fact = crate::model::run::facts::decided_by(true, &self.state_id, decision)?;
            self.facts.commit(fact).await.map(drop)
        })
    }

    fn admit<'a>(
        &'a self,
        operation_id: String,
        input_json: String,
    ) -> ExecutionFuture<'a, AgentResult<ExecutionAdmission>> {
        Box::pin(async move { self.admission(&operation_id, input_json).await })
    }

    fn admit_automatic<'a>(
        &'a self,
        candidate_operation_id: String,
        input_json: String,
    ) -> ExecutionFuture<'a, AgentResult<(String, ExecutionAdmission)>> {
        Box::pin(async move {
            let admission = self.admission(&candidate_operation_id, input_json).await?;
            Ok((candidate_operation_id, admission))
        })
    }

    fn refold<'a>(
        &'a self,
        operation_id: String,
    ) -> ExecutionFuture<'a, AgentResult<Option<SessionSnapshot>>> {
        Box::pin(async move { self.refolded(&operation_id).await })
    }

    fn release<'a>(&'a self, operation_id: String) -> ExecutionFuture<'a, ()> {
        self.journal.release(operation_id)
    }

    fn cancel<'a>(
        &'a self,
        operation_id: String,
        snapshot: Option<SessionSnapshot>,
    ) -> ExecutionFuture<'a, AgentResult<()>> {
        Box::pin(async move {
            let checkpoint = (snapshot.is_some()
                || crate::sim::mutated(crate::sim::Mutation::CancelQueuedNeedsAttempt))
            .then(unset)
            .transpose()?;
            self.journal
                .owner
                .cancel(operation_id, checkpoint)
                .await
                .map_err(agent_error)
        })
    }

    fn begin_attempt<'a>(&'a self, operation_id: String) -> ExecutionFuture<'a, AgentResult<()>> {
        self.journal.begin_attempt(operation_id)
    }

    fn accept_steer<'a>(
        &'a self,
        operation_id: String,
        accepted_after_model_call_index: u32,
        input_json: String,
    ) -> ExecutionFuture<'a, AgentResult<u32>> {
        self.journal
            .accept_steer(operation_id, accepted_after_model_call_index, input_json)
    }

    fn supports_steer_receipts(&self) -> bool {
        !crate::sim::mutated(crate::sim::Mutation::FactsSteerReceiptsUnsupported)
    }

    fn identified_steer_accepted<'a>(
        &'a self,
        message_id: String,
        input_json: String,
    ) -> ExecutionFuture<'a, AgentResult<bool>> {
        self.journal
            .identified_steer_accepted(message_id, input_json)
    }

    fn unfinished_operation<'a>(&'a self, id: String) -> ExecutionFuture<'a, AgentResult<bool>> {
        self.journal.unfinished_operation(id)
    }

    fn steer_receipt<'a>(
        &'a self,
        message_id: String,
        input_json: String,
    ) -> ExecutionFuture<'a, AgentResult<SteerReceiptStatus>> {
        Box::pin(steers::receipt(
            &self.journal.owner,
            &self.facts,
            message_id,
            input_json,
        ))
    }

    fn carry_steers<'a>(
        &'a self,
        operation_id: String,
        steers: Vec<(String, String)>,
    ) -> ExecutionFuture<'a, AgentResult<Vec<Option<(u32, u32)>>>> {
        Box::pin(steers::carry(
            &self.journal.owner,
            &self.facts,
            operation_id,
            steers,
        ))
    }

    fn accept_identified_steer<'a>(
        &'a self,
        operation_id: String,
        message_id: String,
        accepted_after_model_call_index: u32,
        input_json: String,
    ) -> ExecutionFuture<'a, AgentResult<Option<u32>>> {
        Box::pin(async move {
            let accepted = self
                .journal
                .accept_identified_steer(
                    operation_id.clone(),
                    message_id.clone(),
                    accepted_after_model_call_index,
                    input_json.clone(),
                )
                .await?;
            if accepted.is_some() && self.facts.reconciles() {
                steers::write(
                    &self.facts,
                    operation_id,
                    message_id,
                    input_json,
                    accepted_after_model_call_index,
                )
                .await?;
            }
            Ok(accepted)
        })
    }

    fn retained_steers<'a>(
        &'a self,
        operation_id: String,
    ) -> ExecutionFuture<'a, AgentResult<Vec<ExecutionSteer>>> {
        Box::pin(async move {
            self.pend(&operation_id).await?;
            self.journal.retained_steers(operation_id).await
        })
    }

    fn retained_identified_steers<'a>(
        &'a self,
        operation_id: String,
    ) -> ExecutionFuture<'a, AgentResult<Vec<IdentifiedExecutionSteer>>> {
        Box::pin(async move {
            self.pend(&operation_id).await?;
            self.journal.retained_identified_steers(operation_id).await
        })
    }

    fn withdraw_steer<'a>(
        &'a self,
        operation_id: String,
        steer_index: u32,
    ) -> ExecutionFuture<'a, AgentResult<()>> {
        self.journal.withdraw_steer(operation_id, steer_index)
    }

    fn bind_steer<'a>(
        &'a self,
        operation_id: String,
        steer_index: u32,
        model_call_index: u32,
    ) -> ExecutionFuture<'a, AgentResult<()>> {
        Box::pin(steers::bind(
            &self.journal.owner,
            &self.facts,
            operation_id,
            steer_index,
            model_call_index,
        ))
    }

    fn continuation<'a>(
        &'a self,
        operation_id: String,
    ) -> ExecutionFuture<'a, AgentResult<Option<ExecutionContinuation>>> {
        Box::pin(async move {
            if !self.resumes(&operation_id) {
                self.unstage();
                return Ok(None);
            }
            self.open.store(None);
            Ok(Some(ExecutionContinuation {
                state_json: self.model_calls.swap(0, Ordering::AcqRel).to_string(),
                history: Vec::new(),
                prefix: Vec::new(),
            }))
        })
    }

    fn advance<'a>(
        &'a self,
        _operation_id: String,
        _continuation: ExecutionContinuation,
    ) -> ExecutionFuture<'a, AgentResult<()>> {
        done()
    }

    fn advance_history<'a>(
        &'a self,
        _operation_id: String,
        _state_json: String,
        _history: ResponseHistory,
        _prefix: Arc<[ResponseItem]>,
        _next_step: Option<(String, String, String)>,
        _rejected_model: Option<String>,
    ) -> ExecutionFuture<'a, AgentResult<Option<ExecutionStepAdmission>>> {
        Box::pin(async { Ok(None) })
    }

    fn begin_step<'a>(
        &'a self,
        operation_id: String,
        step_id: String,
        kind: String,
        input_json: String,
    ) -> ExecutionFuture<'a, AgentResult<ExecutionStepAdmission>> {
        Box::pin(async move {
            match kind.as_str() {
                "model_call" => {
                    let admission = self.model_step();
                    let step = self
                        .journal
                        .owner
                        .admit_step(
                            operation_id.clone(),
                            Vec::new(),
                            step_id.clone(),
                            kind.clone(),
                            unset()?,
                            StepRecovery::Rerun,
                        )
                        .await
                        .map_err(agent_error)?;
                    if matches!(admission, ExecutionStepAdmission::Replay(_))
                        && !matches!(step, BeginStep::Replay(_))
                    {
                        self.journal
                            .owner
                            .complete_step(operation_id, step_id, &Value::Null)
                            .await
                            .map_err(agent_error)?;
                    }
                    Ok(admission)
                }
                "tool_call" => self.tool_step(&input_json),
                _ => Ok(ExecutionStepAdmission::Execute),
            }
        })
    }

    fn complete_step<'a>(
        &'a self,
        _operation_id: String,
        _step_id: String,
        _output_json: String,
    ) -> ExecutionFuture<'a, AgentResult<()>> {
        done()
    }

    fn complete_model_step<'a>(
        &'a self,
        operation_id: String,
        step_id: String,
        _output_json: String,
    ) -> ExecutionFuture<'a, AgentResult<()>> {
        Box::pin(async move {
            self.journal
                .owner
                .complete_step(operation_id, step_id, &Value::Null)
                .await
                .map_err(agent_error)
        })
    }

    fn complete<'a>(
        &'a self,
        operation_id: String,
        _snapshot: SessionSnapshot,
        _output: ExecutionOutput,
    ) -> ExecutionFuture<'a, AgentResult<()>> {
        Box::pin(async move {
            self.journal
                .owner
                .complete(operation_id, unset()?, &Value::Null)
                .await
                .map_err(agent_error)
        })
    }

    fn fail_attempt<'a>(
        &'a self,
        operation_id: String,
        error: String,
    ) -> ExecutionFuture<'a, AgentResult<()>> {
        self.journal.fail_attempt(operation_id, error)
    }

    fn fail_unsaved<'a>(
        &'a self,
        operation_id: String,
        error: String,
    ) -> ExecutionFuture<'a, AgentResult<bool>> {
        Box::pin(async move {
            if crate::sim::mutated(crate::sim::Mutation::FactsFailureLeftPending) {
                return self.fail_attempt(operation_id, error).await.map(|()| false);
            }
            let owner = &self.journal.owner;
            match owner.begin_attempt(operation_id.clone()).await {
                Ok(()) | Err(nanocode_durability::Error::AttemptActive { .. }) => {}
                Err(error) => return Err(agent_error(error)),
            }
            owner
                .fail(operation_id, unset()?, error)
                .await
                .map(|()| true)
                .map_err(agent_error)
        })
    }

    fn fail<'a>(
        &'a self,
        operation_id: String,
        _snapshot: SessionSnapshot,
        error: String,
    ) -> ExecutionFuture<'a, AgentResult<()>> {
        Box::pin(async move {
            self.journal
                .owner
                .fail(operation_id, unset()?, error)
                .await
                .map_err(agent_error)
        })
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use std::num::NonZeroU32;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use nanocode_agent_core::{NanocodeError, PromptRequest};
    use nanocode_durability::{DurableAgentExt, DurableSession, SharedStore};
    use nanocode_durability_core::{Fact, Marker, Outcome, TurnStatus};
    use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
    use nanocode_gates::{
        GateConfig, GateFacts, GateStateStore, Policy, SharedGates, Tools as GateTools, Window,
    };
    use nanocode_http::{
        StatusCode,
        layer::{BoxFuture, Error as HttpError, Layer, Next, Request, Response},
    };
    use nanocode_sync::{Atom, Notify, stream};
    use nanocode_tool_host::{
        Tool, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolResult, Tools,
        effects::{EffectCall, EffectClass, EffectGate},
        embedded::HostFuture,
    };
    use nanocode_tools::ToolCallFuture;

    use crate::{
        Agent, CodexBuilder, OpenAi,
        client::{OpenAiAuth, transport::ResponsesTransport},
        durability::CodexExtract,
    };

    struct NoEffects;

    impl GateTools for NoEffects {
        fn effect(&self, _: &str) -> EffectClass {
            EffectClass::None
        }
    }

    struct CountedTool(Arc<AtomicUsize>);

    impl Tool for CountedTool {
        fn definition(&self) -> ToolDefinition {
            ToolDefinition::function(
                "probe",
                "probe",
                serde_json::json!({"type": "object", "properties": {}, "additionalProperties": false}),
            )
        }

        fn execute<'a, 'b, 'c>(
            &'a self,
            _: ToolInput,
            _: ToolContext<'b>,
        ) -> ToolCallFuture<'c, ToolResult>
        where
            'a: 'c,
            'b: 'c,
            Self: 'c,
        {
            self.0.fetch_add(1, Ordering::AcqRel);
            Box::pin(async { Ok(ToolOutput::text("tool-ok")) })
        }
    }

    struct ScriptedLayer {
        calls: Arc<AtomicUsize>,
        fail_after_first: Arc<std::sync::atomic::AtomicBool>,
        bodies: Arc<Atom<Vec<String>>>,
    }

    impl Layer for ScriptedLayer {
        fn send<'a>(
            &'a self,
            request: Request,
            _next: Next<'a>,
        ) -> BoxFuture<'a, Result<Response, HttpError>> {
            let n = self.calls.fetch_add(1, Ordering::AcqRel);
            let fail = self.fail_after_first.load(Ordering::Acquire);
            let bodies = Arc::clone(&self.bodies);
            Box::pin(async move {
                let bytes = request.body.collect().await?;
                let text = String::from_utf8_lossy(&bytes).into_owned();
                bodies.update(|recorded| recorded.push(text.clone()));
                if n == 0 {
                    let sse = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"output\":[{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"probe\",\"arguments\":\"{}\"}],\"usage\":{\"input_tokens\":10,\"output_tokens\":5,\"total_tokens\":15}}}\n\n";
                    Ok(Response::new(
                        StatusCode::OK,
                        Default::default(),
                        Box::pin(stream::iter([Ok(sse.as_bytes().to_vec())])),
                    ))
                } else if fail {
                    Ok(Response::new(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Default::default(),
                        Box::pin(stream::iter([Ok(
                            br#"{"error":{"message":"boom","type":"server_error"}}"#.to_vec(),
                        )])),
                    ))
                } else {
                    let sse = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_2\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"id\":\"msg_2\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":\"done\"}]}],\"usage\":{\"input_tokens\":20,\"output_tokens\":5,\"total_tokens\":25}}}\n\n";
                    Ok(Response::new(
                        StatusCode::OK,
                        Default::default(),
                        Box::pin(stream::iter([Ok(sse.as_bytes().to_vec())])),
                    ))
                }
            })
        }
    }

    struct HeldTool(Arc<Notify>);

    impl Tool for HeldTool {
        fn definition(&self) -> ToolDefinition {
            CountedTool(Arc::default()).definition()
        }

        fn execute<'a, 'b, 'c>(
            &'a self,
            _: ToolInput,
            _: ToolContext<'b>,
        ) -> ToolCallFuture<'c, ToolResult>
        where
            'a: 'c,
            'b: 'c,
            Self: 'c,
        {
            self.0.notify_one();
            Box::pin(std::future::pending())
        }
    }

    struct RefusedAbandon;

    impl EffectGate for RefusedAbandon {
        fn effect(&self, _: &str) -> EffectClass {
            EffectClass::External
        }

        fn before<'a>(&'a self, _: EffectCall<'a>) -> HostFuture<'a, Result<(), String>> {
            Box::pin(async { Ok(()) })
        }

        fn after<'a>(&'a self, _: &'a str, _: &'a ToolOutput) -> HostFuture<'a, ()> {
            Box::pin(async {})
        }

        fn abandon<'a>(&'a self, _: &'a str) -> HostFuture<'a, Result<Option<ToolOutput>, String>> {
            Box::pin(async { Err("the store did not answer".to_owned()) })
        }
    }

    fn only(tool: impl Tool + 'static) -> Tools {
        Tools::builder()
            .without_defaults()
            .tool(tool)
            .build()
            .unwrap()
    }

    const SESSION: &str = "0190f5a2-7c1e-7000-8100-000000000001";

    async fn open_agent(
        gates: Arc<MemoryGates>,
        tools: Tools,
        layer: impl Layer,
    ) -> (Agent, Arc<GateFacts>) {
        let facts = Arc::new(GateFacts::new(GateConfig {
            store: gates as SharedGates,
            policy: Policy {
                codec: Codec::Plain,
                at_risk: Default::default(),
                seen: Window::Turns(8),
                thinking: ThinkingRetention::Session,
            },
            extract: Arc::new(CodexExtract::new(false, vec!["probe".to_owned()])),
            tools: Arc::new(NoEffects),
            workspace: None,
        }));
        let store = SharedStore::new(GateStateStore::new(Arc::clone(&facts))).unwrap();
        facts.log(SESSION).claim().await.unwrap();
        let durable = DurableSession::open_shared(store, SESSION.to_owned(), None)
            .await
            .unwrap();
        let openai = OpenAi::builder(OpenAiAuth::api_key("sk-test"))
            .api_base_url("http://model.test/v1")
            .transport(ResponsesTransport::Https)
            .store(false)
            .max_attempts(NonZeroU32::MIN)
            .http_layer(layer)
            .build()
            .unwrap();
        let session_context = Arc::new(nanocode_home::SessionContext::new(
            std::env::temp_dir(),
            nanocode_home::SessionSettings::default(),
            Vec::new(),
            nanocode_home::SessionShell::Disabled,
            None,
        ));
        let (agent, _events) = CodexBuilder::new(openai, session_context)
            .workspace(std::env::temp_dir())
            .tools(tools)
            .durability(durable)
            .await
            .unwrap()
            .build()
            .unwrap();
        (agent, facts)
    }

    #[test]
    fn codex_image_window_keeps_only_the_retry_the_provider_accepted() {
        struct Retry(ScriptedLayer);
        impl Layer for Retry {
            fn send<'a>(
                &'a self,
                request: Request,
                next: Next<'a>,
            ) -> BoxFuture<'a, Result<Response, HttpError>> {
                if matches!(self.0.calls.load(Ordering::Acquire), 2 | 3) {
                    self.0.calls.fetch_add(1, Ordering::AcqRel);
                    return Box::pin(async {
                        let sse = "event: response.incomplete\ndata: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"output\":[]}}\n\n";
                        Ok(Response::new(
                            StatusCode::OK,
                            Default::default(),
                            Box::pin(stream::iter([Ok(sse.as_bytes().to_vec())])),
                        ))
                    });
                }
                self.0.send(request, next)
            }
        }
        nanocode_executor::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                let bodies = Arc::new(Atom::new(Vec::new()));
                let layer = Retry(ScriptedLayer {
                    calls: Arc::new(AtomicUsize::new(1)),
                    fail_after_first: Arc::default(),
                    bodies: bodies.clone(),
                });
                let (agent, facts) = open_agent(
                    Arc::new(MemoryGates::new()),
                    only(CountedTool(Arc::default())),
                    layer,
                )
                .await;
                for (count, id) in [(500, "first"), (1, "next")] {
                    let frame = nanocode_types::UserInput::ImageFile {
                        file_id: "file-frame".into(),
                        detail: None,
                    };
                    let request =
                        PromptRequest::new(nanocode_types::Prompt::content(vec![frame; count]))
                            .request_id(id);
                    agent.prompt(request).await.unwrap().await.unwrap();
                }
                let accepted = serde_json::to_string(&last_input(&bodies)).unwrap();
                assert!(!accepted.contains("\"file_id\""));
                let log = facts.log(SESSION);
                let folded = nanocode_durability::facts::fold_facts::<super::CodexFold>(&*log)
                    .await
                    .unwrap();
                let history = serde_json::to_string(folded.state().history()).unwrap();
                prompt(&agent, "follow up", "third").await;
                let live = serde_json::to_string(&last_input(&bodies)).unwrap();
                assert_eq!(
                    (
                        history.matches("\"file_id\"").count(),
                        live.matches("\"file_id\"").count()
                    ),
                    (0, 0)
                );
            });
    }

    #[test]
    fn codex_image_window_commits_omissions_only_with_the_response() {
        nanocode_executor::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                let gates = Arc::new(MemoryGates::new());
                let fail = Arc::new(std::sync::atomic::AtomicBool::new(false));
                let bodies = Arc::new(Atom::new(Vec::new()));
                let layer = ScriptedLayer {
                    calls: Arc::new(AtomicUsize::new(1)),
                    fail_after_first: fail.clone(),
                    bodies: bodies.clone(),
                };
                let (agent, facts) =
                    open_agent(gates, only(CountedTool(Arc::default())), layer).await;
                let submit = async |count, id: &str| {
                    let frame = nanocode_types::UserInput::ImageFile {
                        file_id: "file-frame".into(),
                        detail: None,
                    };
                    let prompt = nanocode_types::Prompt::content(vec![frame; count]);
                    let request = PromptRequest::new(prompt).request_id(id.to_owned());
                    agent.prompt(request).await.unwrap().await
                };
                let omitted = async || {
                    let log = facts.log(SESSION);
                    let fold = nanocode_durability::facts::fold_facts::<super::CodexFold>(&*log)
                        .await
                        .unwrap();
                    serde_json::to_string(fold.state().history())
                        .unwrap()
                        .matches("older images dropped together")
                        .count()
                };
                let sent = || serde_json::to_string(&last_input(&bodies)).unwrap();
                submit(500, "first").await.unwrap();
                assert_eq!(sent().matches("file-frame").count(), 500);
                fail.store(true, Ordering::Release);
                assert!(submit(1, "next").await.is_err());
                assert_eq!(sent().matches("older images dropped together").count(), 250);
                assert_eq!(omitted().await, 0);
                fail.store(false, Ordering::Release);
                submit(1, "next").await.unwrap();
                assert_eq!(omitted().await, 250);
                assert_eq!(sent().matches("older images dropped together").count(), 250);
            });
    }

    #[test]
    fn retry_same_request_after_tool_batch_resumes_from_facts() {
        nanocode_executor::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                let gates = Arc::new(MemoryGates::new());
                let tool_calls = Arc::new(AtomicUsize::new(0));
                let http_calls = Arc::new(AtomicUsize::new(0));
                let fail_after_first = Arc::new(std::sync::atomic::AtomicBool::new(true));
                let bodies = Arc::new(Atom::new(Vec::new()));
                let (agent, _facts) = open_agent(
                    gates,
                    only(CountedTool(Arc::clone(&tool_calls))),
                    ScriptedLayer {
                        calls: Arc::clone(&http_calls),
                        fail_after_first: Arc::clone(&fail_after_first),
                        bodies: Arc::clone(&bodies),
                    },
                )
                .await;

                let first = agent
                    .prompt(PromptRequest::new("run probe").request_id("req-1"))
                    .await
                    .unwrap()
                    .await;
                assert!(
                    first.is_err(),
                    "first attempt must fail on second model request 500"
                );
                assert_eq!(tool_calls.load(Ordering::Acquire), 1);
                let calls_before_retry = http_calls.load(Ordering::Acquire);
                fail_after_first.store(false, Ordering::Release);

                let second = agent
                    .prompt(PromptRequest::new("run probe").request_id("req-1"))
                    .await
                    .unwrap()
                    .await
                    .expect("retry with same request_id must succeed");
                assert_eq!(second.final_message, "done");
                assert_eq!(
                    tool_calls.load(Ordering::Acquire),
                    1,
                    "already-completed tool must not run again on retry"
                );
                assert_eq!(http_calls.load(Ordering::Acquire), calls_before_retry + 1);
                let recorded = bodies.read(Clone::clone);
                let last = recorded.last().unwrap();
                assert!(
                    last.contains("tool-ok"),
                    "retry request must include settled tool output, got: {last}"
                );
            });
    }

    fn last_input(bodies: &Atom<Vec<String>>) -> Vec<serde_json::Value> {
        let body: serde_json::Value =
            serde_json::from_str(bodies.read(Clone::clone).last().unwrap()).unwrap();
        body["input"].as_array().unwrap().clone()
    }

    fn position(input: &[serde_json::Value], kind: &str, text: &str) -> usize {
        let found = input
            .iter()
            .enumerate()
            .filter(|(_, item)| item["type"] == kind && item.to_string().contains(text))
            .map(|(at, _)| at)
            .collect::<Vec<_>>();
        assert_eq!(found.len(), 1, "one {kind} with {text:?} in {input:?}");
        found[0]
    }

    fn assert_unknown_round_before(input: &[serde_json::Value], prompt: &str) {
        let call = position(input, "function_call", "probe");
        let output = position(input, "function_call_output", "outcome unknown");
        let prompt = position(input, "message", prompt);
        assert!(
            call < output && output < prompt,
            "misplaced round: {input:?}"
        );
    }

    async fn interrupt_first_request(gates: &Arc<MemoryGates>, layer: ScriptedLayer) {
        let started = Arc::new(Notify::new());
        let (agent, facts) = open_agent(
            Arc::clone(gates),
            only(HeldTool(Arc::clone(&started))),
            layer,
        )
        .await;
        let interrupted = agent
            .prompt(PromptRequest::new("first prompt").request_id("req-1"))
            .await
            .unwrap();
        started.notified().await;
        agent.shutdown().await.unwrap();
        assert!(interrupted.await.is_err());
        facts.log(SESSION).ack().await.unwrap();
    }

    async fn next_request_after_interrupted_round(
        cancel_interrupted: bool,
    ) -> (Agent, Arc<Atom<Vec<String>>>) {
        let gates = Arc::new(MemoryGates::new());
        let http_calls = Arc::new(AtomicUsize::new(0));
        let bodies = Arc::new(Atom::new(Vec::new()));
        let layer = || ScriptedLayer {
            calls: Arc::clone(&http_calls),
            fail_after_first: Arc::default(),
            bodies: Arc::clone(&bodies),
        };
        interrupt_first_request(&gates, layer()).await;

        let tool_calls = Arc::new(AtomicUsize::new(0));
        let (agent, facts) = open_agent(
            Arc::clone(&gates),
            only(CountedTool(Arc::clone(&tool_calls))),
            layer(),
        )
        .await;
        if cancel_interrupted {
            let cancelled = agent
                .prompt(
                    PromptRequest::new("first prompt")
                        .request_id("req-1")
                        .cancel_on_admission(),
                )
                .await
                .unwrap()
                .await;
            assert!(matches!(cancelled, Err(NanocodeError::TurnCancelled)));
        }
        assert_eq!(http_calls.load(Ordering::Acquire), 1);

        prompt(&agent, "second prompt", "req-2").await;
        assert_eq!(http_calls.load(Ordering::Acquire), 2);
        assert_unknown_round_before(&last_input(&bodies), "second prompt");
        agent.shutdown().await.unwrap();
        facts.log(SESSION).ack().await.unwrap();

        let (agent, _facts) =
            open_agent(gates, only(CountedTool(Arc::clone(&tool_calls))), layer()).await;
        prompt(&agent, "third prompt", "req-3").await;
        assert_unknown_round_before(&last_input(&bodies), "second prompt");
        assert_eq!(tool_calls.load(Ordering::Acquire), 0);
        (agent, bodies)
    }

    async fn prompt(agent: &Agent, text: &str, id: &str) {
        let answered = agent
            .prompt(PromptRequest::new(text).request_id(id))
            .await
            .unwrap()
            .await
            .unwrap();
        assert_eq!(answered.final_message, "done");
    }

    #[test]
    fn cancelled_request_leaves_its_round_settled_for_the_next() {
        nanocode_executor::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                next_request_after_interrupted_round(true).await;
            });
    }

    #[test]
    fn request_after_reopen_settles_another_requests_round() {
        nanocode_executor::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                let (agent, bodies) = next_request_after_interrupted_round(false).await;
                prompt(&agent, "first prompt", "req-1").await;
                let last = last_input(&bodies).pop().unwrap();
                assert!(last.to_string().contains("first prompt"), "got: {last}");
            });
    }

    #[test]
    fn round_left_by_a_live_failure_stays_in_the_next_requests_history() {
        nanocode_executor::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                let gates = Arc::new(MemoryGates::new());
                let http_calls = Arc::new(AtomicUsize::new(0));
                let bodies = Arc::new(Atom::new(Vec::new()));
                let layer = || ScriptedLayer {
                    calls: Arc::clone(&http_calls),
                    fail_after_first: Arc::default(),
                    bodies: Arc::clone(&bodies),
                };
                let started = Arc::new(Notify::new());
                let tools = Tools::builder()
                    .without_defaults()
                    .tool(HeldTool(Arc::clone(&started)))
                    .effect_gate(Arc::new(RefusedAbandon))
                    .build()
                    .unwrap();
                let (agent, facts) = open_agent(Arc::clone(&gates), tools, layer()).await;
                let failed = agent
                    .prompt(PromptRequest::new("first prompt").request_id("req-1"))
                    .await
                    .unwrap();
                started.notified().await;
                drop(failed.cancel().await);
                let failed = failed.await;
                assert!(
                    matches!(failed, Err(NanocodeError::InvalidExecutionPolicy(_))),
                    "the turn must fail inside its round, got: {failed:?}"
                );
                facts
                    .log(SESSION)
                    .append_at_tip(Box::new(|_, sink| {
                        let last = sink.next().saturating_sub(1);
                        sink.append(Fact::Marker(Marker::Status {
                            turn: "req-1".to_owned(),
                            status: TurnStatus::Finished {
                                last,
                                outcome: Outcome::Failed,
                                result: serde_json::value::to_raw_value(&()).unwrap(),
                                cost_usd: None,
                            },
                        }))
                    }))
                    .await
                    .unwrap();

                prompt(&agent, "second prompt", "req-2").await;
                assert_eq!(http_calls.load(Ordering::Acquire), 2);
                assert_unknown_round_before(&last_input(&bodies), "second prompt");
                agent.shutdown().await.unwrap();
                facts.log(SESSION).ack().await.unwrap();

                let (agent, _facts) =
                    open_agent(gates, only(CountedTool(Arc::default())), layer()).await;
                prompt(&agent, "third prompt", "req-3").await;
                assert_unknown_round_before(&last_input(&bodies), "second prompt");
            });
    }

    #[test]
    fn resumed_request_replays_its_round_once_after_a_developer_message() {
        nanocode_executor::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(async {
                let gates = Arc::new(MemoryGates::new());
                let http_calls = Arc::new(AtomicUsize::new(0));
                let bodies = Arc::new(Atom::new(Vec::new()));
                let layer = || ScriptedLayer {
                    calls: Arc::clone(&http_calls),
                    fail_after_first: Arc::default(),
                    bodies: Arc::clone(&bodies),
                };
                interrupt_first_request(&gates, layer()).await;

                let tool_calls = Arc::new(AtomicUsize::new(0));
                let (agent, _facts) =
                    open_agent(gates, only(CountedTool(Arc::clone(&tool_calls))), layer()).await;
                agent.append_developer_message("host note").await.unwrap();
                prompt(&agent, "first prompt", "req-1").await;
                assert_eq!(http_calls.load(Ordering::Acquire), 2);
                assert_eq!(tool_calls.load(Ordering::Acquire), 1);
                let input = last_input(&bodies);
                assert_eq!(
                    position(&input, "message", "host note") + 1,
                    position(&input, "function_call", "probe")
                );
                assert_eq!(
                    position(&input, "function_call_output", "tool-ok") + 1,
                    input.len()
                );
            });
    }
}
