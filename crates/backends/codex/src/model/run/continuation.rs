use super::*;
use crate::builtin_tools::{CodexWebMode, codex_web_mode};
use crate::client::responses::DEFAULT_FUNCTION_NAMESPACE;
use crate::model::telemetry::UsageCost;

#[derive(Deserialize, Serialize)]
struct CurrentExecution {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    host_binding: Option<StagedToolDescription>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prefix_settings: Option<Arc<str>>,
    phase: ExecutionPhase,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    standalone_native: bool,
    #[serde(default)]
    instruction_revision: Option<u64>,
    workspace: String,
    canonical_context: ResponseItem,
    #[serde(default)]
    client_authored: std::collections::BTreeSet<String>,
    context_baseline: ContextBaseline,
    #[serde(default)]
    reasoning: crate::reasoning::ReasoningState,
    #[serde(
        default,
        skip_serializing_if = "nanocode_tool_host::context_steps::is_initial"
    )]
    context_step: u8,
    #[serde(default)]
    context_usage: Option<Usage>,
    #[serde(default)]
    server_reasoning_included: bool,
    #[serde(default)]
    context_usage_is_estimate: bool,
    prompt_cache_key: String,
    model: String,
    effort: Thinking,
    #[serde(flatten, with = "crate::service_tier_serde")]
    service_tier: ServiceTier,
    reasoning_mode: String,
    model_id_prefix: Option<String>,
    store_responses: bool,
    #[serde(with = "stored_stats")]
    stats: RunStats,
    #[serde(default)]
    operation_started_at: Option<Duration>,
    usage_reported: bool,
    usage_cost: Option<crate::client::pricing::EstimatedUsdCost>,
    warmup_reported: bool,
    warmup_cost: Option<crate::client::pricing::EstimatedUsdCost>,
    context_window_tokens: u64,
    force_compaction: bool,
    tool_call_indices: std::collections::BTreeMap<Box<str>, u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    previous_response_id: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero")]
    delta_start: usize,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if passes field references"
)]
const fn is_zero(value: &usize) -> bool {
    *value == 0
}

fn prefix_tools(prefix: &[ResponseItem]) -> impl Iterator<Item = &ToolDefinition> {
    prefix.iter().flat_map(|item| match item {
        ResponseItem::AdditionalTools { tools, .. } => tools.as_slice(),
        _ => &[],
    })
}

fn prefix_has_code_mode_tools(prefix: &[ResponseItem]) -> bool {
    prefix_tools(prefix).any(|tool| {
        matches!(
            tool,
            ToolDefinition::Custom { name, .. } | ToolDefinition::Function { name, .. }
                if matches!(name.as_ref(), "python" | "exec")
        )
    })
}

fn restricted(namespace: &str, name: &str) -> bool {
    use crate::builtin_tools::CODE_MODE_ONLY_TOOLS;

    let qualified = if namespace == DEFAULT_FUNCTION_NAMESPACE {
        if CODE_MODE_ONLY_TOOLS.contains(&name) {
            return true;
        }
        name.split_once('.')
    } else {
        Some((namespace, name))
    };
    qualified.is_some_and(|pair| {
        CODE_MODE_ONLY_TOOLS
            .iter()
            .any(|tool| tool.split_once("__") == Some(pair))
    })
}

impl ConversationState {
    pub(super) fn restore_tool_prefix(&mut self, prefix: &mut [ResponseItem]) {
        for item in prefix {
            let ResponseItem::AdditionalTools { tools, .. } = item else {
                continue;
            };
            let mut changed = false;
            tools.retain_mut(|tool| {
                if let ToolDefinition::Namespace { name, tools, .. } = tool {
                    let before = tools.len();
                    tools.retain(|child| !restricted(name, child.name()));
                    changed |= tools.len() != before;
                    return before == 0 || !tools.is_empty();
                }
                let remove = restricted(DEFAULT_FUNCTION_NAMESPACE, tool.name());
                changed |= remove;
                !remove
            });
            if changed {
                item.set_id(None);
                assign_missing_response_item_id(item);
                self.reset_for_full_request();
            }
        }
    }
}

mod stored_stats {
    use serde::{Deserialize as _, Deserializer, Serialize as _, Serializer, de, ser};
    use serde_json::Value;

    use super::RunStats;

    pub(super) fn serialize<S: Serializer>(
        stats: &RunStats,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut value = serde_json::to_value(stats).map_err(ser::Error::custom)?;
        prune(&mut value);
        value.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<RunStats, D::Error> {
        let mut stats = serde_json::to_value(RunStats::default()).map_err(de::Error::custom)?;
        merge(&mut stats, Value::deserialize(deserializer)?);
        serde_json::from_value(stats).map_err(de::Error::custom)
    }

    fn prune(value: &mut Value) -> bool {
        match value {
            Value::Null => true,
            Value::Number(number) => number.as_f64() == Some(0.0),
            Value::Object(fields) => {
                fields.retain(|_, field| !prune(field));
                fields.is_empty()
            }
            Value::Bool(_) | Value::String(_) | Value::Array(_) => false,
        }
    }

    fn merge(base: &mut Value, overlay: Value) {
        match (base, overlay) {
            (Value::Object(base), Value::Object(overlay)) => {
                for (key, value) in overlay {
                    match base.get_mut(&key) {
                        Some(field) => merge(field, value),
                        None => {
                            base.insert(key, value);
                        }
                    }
                }
            }
            (base, overlay) => *base = overlay,
        }
    }
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
pub(super) enum ExecutionPhase {
    Warmup,
    PrepareTurn,
    Generate,
    Compact,
}

impl ModelRun {
    pub(super) async fn restore_execution(
        &mut self,
        requested_workspace: Option<&str>,
        logical_turn: u64,
    ) -> Result<Option<(ModelSessionState, ExecutionPhase)>> {
        let Some(steps) = &self.execution_steps else {
            return Ok(None);
        };
        if steps
            .facts()
            .is_some_and(crate::durability::CodexFacts::keeps_only_facts)
        {
            let Some(continuation) = steps.facts_continuation().await? else {
                return Ok(None);
            };
            let unprepared = match steps.facts() {
                Some(facts) => facts.read(crate::durability::CodexFold::unprepared).await?,
                None => false,
            };
            let mut session = match continuation {
                Some(continuation) => {
                    self.stats.model_calls = continuation.model_calls;
                    self.restore_facts_snapshot(continuation.snapshot)?
                }
                None => self.session.take().ok_or_else(|| {
                    NanocodeError::InvalidExecutionPolicy(
                        "a facts-only Codex turn resumed without the session its facts rebuilt"
                            .into(),
                    )
                })?,
            };
            session.validate_workspace(requested_workspace)?;
            session.factory = session.factory.for_logical_turn(logical_turn);
            session
                .conversation
                .prepare_request_policy(self.continuation_policy());
            if unprepared {
                session.context.require_full_reinjection();
                return Ok(Some((session, ExecutionPhase::PrepareTurn)));
            }
            return Ok(Some((session, ExecutionPhase::Generate)));
        }
        let Some((mut saved, history, prefix)) = steps.continuation::<CurrentExecution>().await?
        else {
            return Ok(None);
        };
        if saved.stats.model_calls == u32::MAX {
            return Err(NanocodeError::InvalidExecutionPolicy(
                "invalid execution continuation".into(),
            ));
        }
        saved.reasoning.validate(&history)?;
        let restored_model = saved
            .model
            .parse::<crate::Model>()
            .map_err(NanocodeError::InvalidExecutionPolicy)?;
        if self.context_source.session_context().settings.python_only == Some(true) {
            self.model = restored_model;
            Arc::make_mut(&mut self.config).model = restored_model;
        }
        let mut session = self.empty_session(Some(&saved.workspace))?;
        session.validate_workspace(requested_workspace)?;
        let mut prefix_changed = false;
        let mut history_changed = false;
        let context = self.context_source.session_context();
        let settings = &context.settings;
        let mode_changed = !crate::sim::mutated(crate::sim::Mutation::LegacyPythonOnlyStaleTools)
            && settings.python_only.is_some_and(|only| {
                let is_search =
                    |tool: &ToolDefinition| matches!(tool, ToolDefinition::WebSearch { .. });
                let saved_only = prefix_tools(&prefix)
                    .filter(|tool| !is_search(tool))
                    .map(ToolDefinition::name)
                    .eq(["python"]);
                let mode = codex_web_mode(
                    session.tools.web_search_enabled(),
                    &self.config,
                    restored_model,
                    settings,
                );
                let search_changed = prefix_tools(&prefix).any(is_search)
                    != (mode == CodexWebMode::NativeResponsesSearch);
                let standalone_changed =
                    saved.standalone_native != (mode == CodexWebMode::StandaloneNative);
                only != saved_only || (only && (search_changed || standalone_changed))
            });
        let (history, mut prefix) = if session.tools.is_code_only() || mode_changed {
            let mut history = history;
            history_changed = session.tools.is_code_only() && clear_code_only_schemas(&mut history);

            let mut prefix = prefix;
            let preserve_saved_tools = !mode_changed
                && !crate::sim::mutated(crate::sim::Mutation::LegacyRestoreSplicesLiveTools)
                && prefix_has_code_mode_tools(&prefix);
            if !preserve_saved_tools {
                let tools_at = prefix
                    .iter()
                    .position(|item| matches!(item, ResponseItem::AdditionalTools { .. }))
                    .unwrap_or(prefix.len());
                prefix.retain(|item| !matches!(item, ResponseItem::AdditionalTools { .. }));
                clear_code_only_schemas(&mut prefix);
                let current_tools =
                    if crate::sim::mutated(crate::sim::Mutation::LegacyRestoreSplicesLiveTools) {
                        session
                            .factory
                            .profile()
                            .prefix()
                            .iter()
                            .filter(|item| matches!(item, ResponseItem::AdditionalTools { .. }))
                            .cloned()
                            .collect::<Vec<_>>()
                    } else {
                        let tool_specs = model_tools(
                            &session.tools,
                            &self.config,
                            restored_model,
                            &self.provider_session_id,
                            settings,
                        );
                        request_profile(
                            &self.provider_session_id,
                            &saved.prompt_cache_key,
                            tool_specs,
                            &self.config.base_system_prompt(),
                            restored_model,
                            self.config.lean_custom_tool_arguments,
                            self.config.headless_tuning(),
                        )?
                        .shared_prefix()
                        .iter()
                        .filter(|item| matches!(item, ResponseItem::AdditionalTools { .. }))
                        .cloned()
                        .collect::<Vec<_>>()
                    };
                prefix.splice(tools_at..tools_at, current_tools);
                prefix_changed = true;
            }
            (history, prefix)
        } else {
            (history, prefix)
        };
        self.model = restored_model;
        self.thinking = saved.effort;
        self.service_tier = saved.service_tier;
        let config = Arc::make_mut(&mut self.config);
        config.reasoning_mode = saved
            .reasoning_mode
            .parse::<crate::ReasoningMode>()
            .map_err(NanocodeError::InvalidExecutionPolicy)?;
        config.model_id_prefix = saved.model_id_prefix.clone().map(Arc::from);
        config.store_responses = saved.store_responses;
        config.context_window_tokens = saved.context_window_tokens;
        session.host_binding = saved.host_binding;
        session.prefix_settings = saved.prefix_settings;
        self.force_compaction = saved.force_compaction;
        self.instruction_revision = saved.instruction_revision;
        let restored_continuation =
            (!prefix_changed && !history_changed && self.config.store_responses)
                .then(|| {
                    saved
                        .previous_response_id
                        .as_deref()
                        .map(|id| (id, saved.delta_start))
                })
                .flatten();
        session.conversation = if history.is_empty() && saved.phase == ExecutionPhase::Compact {
            ConversationState::empty(saved.canonical_context)
        } else {
            ConversationState::resume(
                saved.canonical_context,
                history,
                None,
                restored_continuation,
                Some(self.continuation_policy()),
                saved.context_step,
            )?
        };
        session.conversation.restore_tool_prefix(&mut prefix);
        session.factory = session
            .factory
            .with_request_content(
                saved.prompt_cache_key,
                prefix.into(),
                saved.model_id_prefix,
                self.config.reasoning_mode,
                saved.store_responses,
            )
            .for_logical_turn(logical_turn);
        session
            .conversation
            .managed
            .restore_client_authored(saved.client_authored);
        session.conversation.managed.restore_context_usage(
            saved.context_usage.as_ref(),
            saved.server_reasoning_included,
            saved.context_usage_is_estimate,
        );
        session.conversation.reasoning = saved.reasoning;
        session
            .conversation
            .prepare_request_policy(self.continuation_policy());
        if restored_continuation.is_none() {
            session.conversation.reset_for_full_request();
        }
        session.preserve_inherited_delta =
            !crate::sim::mutated(crate::sim::Mutation::ResumedDeltaCleared)
                && session
                    .conversation
                    .managed
                    .previous_response_id()
                    .is_some()
                && session.conversation.managed.delta_start()
                    < session.conversation.managed.history().len();
        session.context = ContextState::new(
            self.context_source
                .project_instructions(&saved.workspace)
                .map(Arc::<str>::from),
            saved.context_baseline,
        );
        session
            .context
            .restore_host_instructions(&session.conversation.managed, &self.config);
        saved.stats.last_response_id = None;
        saved.stats.usage.cost = UsageCost::restored(saved.usage_reported, saved.usage_cost);
        saved.stats.warmup_usage.cost =
            UsageCost::restored(saved.warmup_reported, saved.warmup_cost);
        self.stats = saved.stats;
        if let Some(origin) = saved.operation_started_at {
            self.elapsed_before_attempt = self
                .operation_started_at
                .and_then(|started_at| started_at.checked_sub(origin))
                .unwrap_or_default();
            self.operation_started_at = Some(origin);
        }
        self.tool_call_indices = saved.tool_call_indices;
        self.active_tools
            .as_ref()
            .expect("restored tools")
            .begin_turn();
        Ok(Some((session, saved.phase)))
    }

    pub(super) fn restore_runtime(
        &mut self,
        configured: (Arc<ModelConfig>, Model),
        logical_turn: u64,
    ) -> Result<()> {
        let recovered_settings = !Arc::ptr_eq(&self.config, &configured.0);
        let rebind = self.context_source.session_context().settings.python_only == Some(true)
            && self.model.uses_responses_lite() != configured.1.uses_responses_lite();
        self.config = configured.0;
        self.model = configured.1;
        if !recovered_settings {
            return Ok(());
        }

        if let Some(mut session) = self.session.take() {
            let current = if rebind {
                let (tools, factory) = self.session_tools(&session.workspace)?;
                self.active_tools = Some(tools.control());
                session.tools = Arc::new(tools);
                session.preserve_inherited_delta = false;
                factory
            } else {
                self.attempt_factory(&session.tools)?
            };
            session.factory = session
                .factory
                .with_request_content(
                    current.profile().prompt_cache_key().to_owned(),
                    current.profile().shared_prefix(),
                    self.config.model_id_prefix.as_deref().map(str::to_owned),
                    self.config.reasoning_mode,
                    self.config.store_responses,
                )
                .for_logical_turn(logical_turn);
            session.prefix_settings = live_prefix_settings(
                &self.config,
                &self.context_source.session_context().settings,
            );
            self.session = Some(session);
        }
        Ok(())
    }

    pub(super) fn record_transport(&mut self) {
        self.stats
            .apply_transport(self.transport_stats.since(self.transport_baseline));
        self.transport_baseline = self.transport_stats.snapshot();
    }

    pub(super) async fn retain_execution(
        &mut self,
        session: &mut ModelSessionState,
        phase: ExecutionPhase,
    ) -> Result<()> {
        self.retain_then_begin::<()>(session, phase, None, None)
            .await
            .map(drop)
    }

    pub(super) async fn retain_before_model_call(
        &mut self,
        session: &mut ModelSessionState,
        call_index: u32,
    ) -> Result<Option<crate::agent::ExecutionStep<RecordedModelStep>>> {
        self.retain_then_begin(
            session,
            ExecutionPhase::Generate,
            Some((model_step_id(call_index), "model_call")),
            None,
        )
        .await
    }

    pub(super) async fn retain_cut(
        &mut self,
        session: &mut ModelSessionState,
        phase: ExecutionPhase,
        rejected_model: Option<String>,
    ) -> Result<()> {
        self.retain_then_begin::<()>(session, phase, None, Some(rejected_model))
            .await
            .map(drop)
    }

    async fn retain_then_begin<O: serde::de::DeserializeOwned>(
        &mut self,
        session: &mut ModelSessionState,
        phase: ExecutionPhase,
        next_step: Option<(String, &str)>,
        cut: Option<Option<String>>,
    ) -> Result<Option<crate::agent::ExecutionStep<O>>> {
        session.conversation.commit_tail();
        if self.execution_steps.is_none() {
            return Ok(None);
        }
        self.record_transport();
        let steps = self.execution_steps.as_ref().expect("durable execution");
        let saved = CurrentExecution {
            host_binding: session.host_binding.clone(),
            prefix_settings: session.prefix_settings.clone(),
            phase,
            standalone_native: codex_web_mode(
                session.tools.web_search_enabled(),
                &self.config,
                self.model,
                &self.context_source.session_context().settings,
            ) == CodexWebMode::StandaloneNative,
            instruction_revision: self.instruction_revision,
            workspace: session.workspace.clone(),
            canonical_context: (*session.conversation.canonical_context).clone(),
            client_authored: session.conversation.managed.client_authored().clone(),
            context_baseline: session.context.baseline(),
            reasoning: session.conversation.reasoning.clone(),
            context_step: session.conversation.context_step,
            context_usage: session.conversation.managed.context_usage().0.cloned(),
            server_reasoning_included: session.conversation.managed.context_usage().1,
            context_usage_is_estimate: session.conversation.managed.context_usage_is_estimate(),
            prompt_cache_key: session.factory.profile().prompt_cache_key().to_owned(),
            model: self.model.as_str().to_owned(),
            effort: self.thinking,
            service_tier: self.service_tier,
            reasoning_mode: self.config.reasoning_mode.as_str().to_owned(),
            model_id_prefix: self.config.model_id_prefix.as_deref().map(str::to_owned),
            store_responses: self.config.store_responses,
            stats: self.stats.clone(),
            operation_started_at: self.operation_started_at,
            usage_reported: self.stats.usage.cost.reported(),
            usage_cost: self.stats.usage.cost.estimated().cloned(),
            warmup_reported: self.stats.warmup_usage.cost.reported(),
            warmup_cost: self.stats.warmup_usage.cost.estimated().cloned(),
            context_window_tokens: self.config.context_window_tokens,
            force_compaction: cut.is_none() && self.force_compaction,
            tool_call_indices: self.tool_call_indices.clone(),
            previous_response_id: session
                .conversation
                .managed
                .previous_response_id()
                .map(str::to_owned),
            delta_start: session.conversation.managed.delta_start(),
        };
        if cut.is_none() && phase == ExecutionPhase::PrepareTurn && next_step.is_none() {
            steps
                .advance_deferred(
                    &saved,
                    session.conversation.shared_history(),
                    session.factory.profile().shared_prefix(),
                )
                .await?;
            return Ok(None);
        }
        steps
            .advance(
                &saved,
                session.conversation.shared_history(),
                session.factory.profile().shared_prefix(),
                next_step.map(|(step_id, kind)| (step_id, kind, &())),
                cut.flatten(),
            )
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::responses::{ResponsesInput, render_json_for_sim};

    #[test]
    fn saved_execution_only_loses_its_delta_when_the_prefix_changes() {
        let user = ResponseItem::message(MessageRole::User, [ContentItem::input_text("hello")]);
        let python = ToolDefinition::function("python", "old description", serde_json::json!({}));
        let mut prefix = [ResponseItem::additional_tools(vec![
            python.clone(),
            ToolDefinition::function("image_gen__imagegen", "old adapter", serde_json::json!({})),
        ])];
        for previous in [None, Some("resp_saved")] {
            let mut conversation = ConversationState::resume(
                user.clone(),
                vec![user.clone()],
                None,
                Some(("resp_saved", 1)),
                None,
                0,
            )
            .expect("execution history");
            conversation.restore_tool_prefix(&mut prefix);
            assert_eq!(conversation.managed.previous_response_id(), previous);
            assert!(
                matches!(&prefix[0], ResponseItem::AdditionalTools {tools, ..} if tools == std::slice::from_ref(&python))
            );
        }
    }

    #[test]
    fn resumed_requests_keep_pinned_tools_but_drop_incompatible_names_and_delta() {
        let function = |name: &str| ToolDefinition::function(name, "pinned", serde_json::json!({}));
        let saved = vec![
            function("python"),
            function("exec_command"),
            ToolDefinition::namespace("image_gen", "", [function("imagegen")]),
            ToolDefinition::namespace("web", "", [function("run"), function("other")]),
            function("web__run"),
        ];
        let prefix = shared_request_prefix("key", saved, "original").expect("saved prefix");
        let user = ResponseItem::message(MessageRole::User, [ContentItem::input_text("hello")]);
        let checkpoint = ModelCheckpoint::resume_history(
            ".".into(),
            "session".into(),
            prefix,
            "key".into(),
            user.clone(),
            ResponseHistory::new(vec![user]),
            Default::default(),
            None,
            None,
            Some(("resp_old", 1)),
            None,
            0,
        )
        .expect("resume");
        let managed = &checkpoint.conversation.managed;
        let profile = RequestProfile::new("session", "key", checkpoint.request_prefix);
        let config = ModelConfig::for_sim(Model::Luna);
        for (request, tail) in [
            (managed.generation_request(), None),
            (
                managed.compaction_request(),
                Some(ResponseItem::compaction_trigger()),
            ),
        ] {
            assert_eq!(request.previous_response_id(), None);
            assert_eq!(request.incremental_start(), 0);
            let input = ResponsesInput::history(profile.prefix(), request.full(), tail.as_ref());
            let body =
                render_json_for_sim(&config, Model::Luna, input, None, &profile).expect("request");
            let groups = body["input"][0]["tools"].as_array().expect("tool groups");
            assert_eq!(groups.len(), 2);
            let functions = groups
                .iter()
                .find(|g| g["name"] == "functions")
                .expect("functions");
            assert_eq!(functions["tools"][0]["name"], "python");
            assert_eq!(functions["tools"][0]["description"], "pinned");
            assert_eq!(functions["tools"].as_array().expect("functions").len(), 2);
            let web = groups
                .iter()
                .find(|g| g["name"] == "web")
                .expect("preserved namespace");
            assert_eq!(web["tools"].as_array().expect("web tools").len(), 1);
            assert_eq!(web["tools"][0]["name"], "other");
        }
    }
}
