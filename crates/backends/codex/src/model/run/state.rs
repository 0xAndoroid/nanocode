use super::*;

pub(super) struct PreparedSession {
    pub(super) workspace: String,
    pub(super) config: Arc<ModelConfig>,
    pub(super) instructions: Option<Arc<str>>,
    pub(super) model: Model,
    pub(super) request_id: String,
    pub(super) catalog: Vec<u64>,
    pub(super) tools: ToolRuntime,
    pub(super) factory: ResponsesAttemptFactory,
}

pub(super) struct ModelSessionState {
    pub(super) workspace: String,
    pub(super) host_binding: Option<StagedToolDescription>,
    pub(super) tools: Arc<ToolRuntime>,
    pub(super) factory: ResponsesAttemptFactory,
    pub(super) prefix_settings: Option<Arc<str>>,
    pub(super) conversation: ConversationState,
    pub(super) context: ContextState,
    pub(super) preserve_inherited_delta: bool,
    pub(super) sent_prefix: Option<Arc<[ResponseItem]>>,
}

struct ExecHistory(ResponseHistory);

impl HistorySource for ExecHistory {
    fn items(&self) -> Vec<ResponseItem> {
        self.0.iter().cloned().collect()
    }
}

impl ModelSessionState {
    pub(super) fn exec_history(&mut self) -> Arc<SharedHistory> {
        self.conversation.commit_tail();
        Arc::new(SharedHistory::from_source(ExecHistory(
            self.conversation.shared_history(),
        )))
    }

    pub(super) fn validate_workspace(&self, requested: Option<&str>) -> Result<()> {
        let Some(requested) = requested else {
            return Ok(());
        };
        if requested != self.workspace {
            return Err(NanocodeError::WorkspaceChanged {
                current: self.workspace.clone(),
                requested: requested.to_owned(),
            });
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(crate) struct ContinuationPolicy {
    pub(crate) model: Model,
    pub(crate) thinking: Thinking,
    pub(crate) service_tier: ServiceTier,
    pub(crate) reasoning_effort_updates: bool,
}

#[derive(Clone)]
pub(super) struct ConversationState {
    pub(super) canonical_context: Arc<ResponseItem>,
    pub(super) managed: ManagedSessionState,
    pub(super) continuation_policy: Option<ContinuationPolicy>,
    pub(super) context_step: u8,
    pub(super) reasoning: crate::reasoning::ReasoningState,
}

impl ConversationState {
    pub(super) fn empty(canonical_context: ResponseItem) -> Self {
        Self::new(canonical_context, Vec::new())
    }

    pub(super) fn new(canonical_context: ResponseItem, history: Vec<ResponseItem>) -> Self {
        Self {
            canonical_context: Arc::new(canonical_context),
            managed: ManagedSessionState::new(history),
            continuation_policy: None,
            context_step: 0,
            reasoning: Default::default(),
        }
    }

    pub(super) fn resume(
        mut canonical_context: ResponseItem,
        history: Vec<ResponseItem>,
        loaded: Option<ResponseHistory>,
        continuation: Option<(&str, usize)>,
        continuation_policy: Option<ContinuationPolicy>,
        context_step: u8,
    ) -> Result<Self> {
        if !canonical_context.is_user_message() {
            return Err(NanocodeError::InvalidCheckpoint(
                "canonical context must be a user message".to_owned(),
            ));
        }
        assign_missing_response_item_id(&mut canonical_context);
        let restore_after_images =
            crate::sim::mutated(crate::sim::Mutation::ContinuationRestoredAfterImageRewrite);
        let initial_continuation = (!restore_after_images).then_some(continuation).flatten();
        let managed = if context_step == 0 {
            ManagedSessionState::resume_loaded_with_continuation(
                history,
                loaded,
                initial_continuation,
            )
        } else {
            ManagedSessionState::resume_rendered(
                ResponseHistory::new(history),
                initial_continuation,
            )
        }
        .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))?;
        let mut state = Self {
            canonical_context: Arc::new(canonical_context),
            managed,
            continuation_policy,
            context_step,
            reasoning: Default::default(),
        };
        state.prepare_replay_images();
        if restore_after_images && let Some((previous_response_id, delta_start)) = continuation {
            state
                .managed
                .resume_continuation(previous_response_id, delta_start)
                .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))?;
        }
        Ok(state)
    }

    pub(super) fn resume_history(
        mut canonical_context: ResponseItem,
        loaded: ResponseHistory,
        continuation: Option<(&str, usize)>,
        continuation_policy: Option<ContinuationPolicy>,
        context_step: u8,
    ) -> Result<Self> {
        if !canonical_context.is_user_message() {
            return Err(NanocodeError::InvalidCheckpoint(
                "canonical context must be a user message".to_owned(),
            ));
        }
        assign_missing_response_item_id(&mut canonical_context);
        let restore_after_images =
            crate::sim::mutated(crate::sim::Mutation::ContinuationRestoredAfterImageRewrite);
        let initial_continuation = (!restore_after_images).then_some(continuation).flatten();
        let managed = if context_step == 0 {
            ManagedSessionState::resume_history_with_continuation(loaded, initial_continuation)
        } else {
            ManagedSessionState::resume_rendered(loaded, initial_continuation)
        }
        .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))?;
        let mut state = Self {
            canonical_context: Arc::new(canonical_context),
            managed,
            continuation_policy,
            context_step,
            reasoning: Default::default(),
        };
        state.prepare_replay_images();
        if restore_after_images && let Some((previous_response_id, delta_start)) = continuation {
            state
                .managed
                .resume_continuation(previous_response_id, delta_start)
                .map_err(|error| NanocodeError::InvalidCheckpoint(error.to_string()))?;
        }
        Ok(state)
    }

    pub(super) fn prepare_replay_images(&mut self) -> bool {
        // Copy the history only when it holds an image to prepare: a resumed
        // history is otherwise held twice while the agent opens.
        let mut history = nanocode_code_mode::image::history_has_images(self.managed.history())
            .then(|| self.managed.flattened_history());
        let history_changed = history
            .as_mut()
            .is_some_and(|history| nanocode_code_mode::image::prepare_history_images(history));
        let context_changed = nanocode_code_mode::image::prepare_history_images(
            std::slice::from_mut(Arc::make_mut(&mut self.canonical_context)),
        );
        let changed = history_changed || context_changed;
        if changed {
            let history = history.unwrap_or_else(|| self.managed.flattened_history());
            self.managed.replace_prepared_history(history);
        }
        changed
    }

    pub(super) fn flattened_history(&self) -> Vec<ResponseItem> {
        self.managed.flattened_history()
    }

    pub(super) fn clear_delta(&mut self) {
        self.managed.clear_delta();
    }

    pub(super) fn append(&mut self, items: impl IntoIterator<Item = ResponseItem>) {
        self.managed.append(items);
    }

    pub(super) fn append_client(&mut self, items: impl IntoIterator<Item = ResponseItem>) {
        self.managed.append_client(items);
    }

    pub(super) const fn observe_server_reasoning(&mut self, included: bool) {
        self.managed.observe_server_reasoning(included);
    }

    pub(super) fn active_context_tokens(&self) -> u64 {
        self.managed.active_context_tokens()
    }

    pub(super) fn shared_history(&self) -> ResponseHistory {
        self.managed.shared_history()
    }

    pub(super) fn set_previous_response_id(&mut self, response_id: impl Into<String>) {
        self.managed.set_previous_response_id(response_id);
    }

    pub(super) fn install_compaction(
        &mut self,
        item: ResponseItem,
        initial_context: Option<[ResponseItem; 2]>,
        request_prefix: &[ResponseItem],
    ) {
        if let Some([_, context]) = &initial_context {
            self.canonical_context = Arc::new(context.clone());
        }
        self.retire_instruction_notices(self.managed.history_len());
        self.managed.install_compaction(
            item,
            initial_context.into_iter().flatten(),
            request_prefix,
        );
        self.context_step = 0;
        if !crate::sim::mutated(crate::sim::Mutation::CompactionKeepsReasoning) {
            self.reasoning.compacted();
        }
    }

    pub(super) fn install_prepared(
        &mut self,
        cut: usize,
        item: ResponseItem,
        initial_context: &[ResponseItem],
        request_prefix: &[ResponseItem],
    ) -> InstalledTail {
        self.retire_instruction_notices(cut);
        let tail = self
            .managed
            .install_prepared(cut, item, initial_context, request_prefix);
        self.context_step = 0;
        if crate::sim::mutated(crate::sim::Mutation::TailLosesEffort) {
            self.reasoning.compacted();
        } else if !crate::sim::mutated(crate::sim::Mutation::CompactionKeepsReasoning) {
            self.reasoning.compacted_before(&tail);
        }
        tail
    }

    fn retire_instruction_notices(&mut self, items: usize) {
        if !crate::sim::mutated(crate::sim::Mutation::InstallKeepsNotice) {
            self.managed.retire_client_authored(items, |item| {
                super::notice(item, nanocode_agent_core::INSTRUCTIONS_CHANGED).is_some()
            });
        }
    }

    pub(super) fn append_canonical_context(
        &mut self,
        canonical_developer_context: ResponseItem,
        canonical_context: ResponseItem,
    ) {
        self.canonical_context = Arc::new(canonical_context.clone());
        self.managed
            .append([canonical_developer_context, canonical_context]);
    }

    pub(super) fn set_canonical_context(&mut self, canonical_context: ResponseItem) {
        self.canonical_context = Arc::new(canonical_context);
    }

    pub(super) fn reset_for_full_request(&mut self) {
        self.managed.reset_for_full_request();
    }

    pub(super) fn prepare_request_policy(&mut self, policy: ContinuationPolicy) {
        if self.continuation_policy.is_some_and(|previous| {
            previous.model != policy.model
                || previous.service_tier != policy.service_tier
                || previous.reasoning_effort_updates != policy.reasoning_effort_updates
                || (previous.thinking != policy.thinking && !policy.reasoning_effort_updates)
        }) {
            self.reset_for_full_request();
        }
        self.continuation_policy = Some(policy);
    }

    pub(super) fn commit(&mut self) -> Result<()> {
        self.managed
            .commit()
            .map_err(|_| NanocodeError::MalformedResponse {
                detail: "completed turn did not have a response ID",
            })
    }

    pub(super) fn commit_interrupted(&mut self) {
        self.managed.commit_interrupted();
    }

    pub(super) fn commit_tail(&mut self) {
        self.managed.commit_tail();
    }
}
