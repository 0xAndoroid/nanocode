use super::*;
use nanocode_sync::{mpsc, oneshot};

pub(super) type Write = Box<dyn FnOnce() -> BackendFuture<()> + Send>;

#[derive(Clone)]
pub(super) struct LocalHistory {
    pub(super) messages: Vec<PiMessage>,
    pub(super) completed: Option<ForkBoundary>,
    pub(super) steps: ContextSteps,
    pub(super) last_input_tokens: u64,
    pub(super) last_est_tokens: u64,
}

pub(super) enum History {
    Gate(Box<Folded<PiFold>>),
    Local(LocalHistory),
}

impl History {
    pub(super) fn messages(&self) -> &[PiMessage] {
        match self {
            Self::Gate(folded) => &folded.state().messages,
            Self::Local(local) => &local.messages,
        }
    }

    pub(super) fn estimated_input(&self, model: &str) -> u64 {
        let (input, estimate) = match self {
            Self::Gate(folded) => (
                folded.state().last_input_tokens,
                folded.state().last_est_tokens,
            ),
            Self::Local(local) => (local.last_input_tokens, local.last_est_tokens),
        };
        calibrated_tokens(
            estimate_model_messages_tokens(model, self.messages()),
            input,
            estimate,
        )
    }

    pub(super) fn steps(&self) -> ContextSteps {
        match self {
            Self::Gate(folded) => folded.state().steps,
            Self::Local(local) => local.steps,
        }
    }

    pub(super) fn fold(&self) -> Option<&Folded<PiFold>> {
        match self {
            Self::Gate(folded) => Some(folded),
            Self::Local(_) => None,
        }
    }
}

pub(super) struct Replacement {
    pub(super) turn: Option<String>,
    pub(super) cut: CompactionCut<Hash>,
    pub(super) summary: String,
    pub(super) installed: Option<InstalledCompaction>,
    pub(super) template: Option<PiPinnedTemplate>,
    pub(super) staged: Option<StagedToolDescription>,
}

pub(super) struct Writer(Arc<Inner>);

impl std::ops::Deref for Writer {
    type Target = Inner;

    fn deref(&self) -> &Inner {
        &self.0
    }
}

impl Inner {
    pub(super) fn check_turn(&self) -> Result<()> {
        self.active
            .read(|active| match active.as_ref().map(|turn| &turn.progress) {
                Some(TurnProgress::RolledBack(error)) => Err(agent_error(error.clone().into())),
                _ => Ok(()),
            })
    }

    pub(super) async fn write<T, F>(
        &self,
        action: impl FnOnce(Writer) -> F + Send + 'static,
    ) -> Result<T>
    where
        T: Send + 'static,
        F: Future<Output = Result<T>> + nanocode_platform::MaybeSend + 'static,
    {
        let jobs = self.writer.get_or_init(|| {
            let (jobs, mut receiver) = mpsc::unbounded_channel::<Write>();
            nanocode_platform::spawn(async move {
                while let Some(job) = receiver.recv().await {
                    job().await;
                }
            });
            jobs
        });
        let writer = Writer(self.owner.upgrade().ok_or(NanocodeError::AgentStopped)?);
        let (reply, receipt) = oneshot::channel();
        jobs.send(Box::new(move || {
            Box::pin(async move {
                if crate::sim::mutated(crate::sim::Mutation::AbandonedQueuedNote)
                    && reply.is_closed()
                {
                    return;
                }
                let result = action(writer).await;
                let _ = reply.send(result);
            })
        }))
        .map_err(|_| NanocodeError::AgentStopped)?;
        receipt.await.map_err(|_| NanocodeError::AgentStopped)?
    }

    pub(super) async fn local_update(
        &self,
        change: impl FnOnce(&mut LocalHistory) + Send + 'static,
    ) -> Result<()> {
        self.write(move |writer| async move {
            let mut local = writer.local()?;
            change(&mut local);
            writer.history.set(History::Local(local));
            Ok(())
        })
        .await
    }

    pub(super) async fn record_user_message(
        &self,
        content: Vec<PiContent>,
        steered: bool,
    ) -> Result<()> {
        if self.config.fact_log.is_some() {
            self.commit_input(PiDecision::UserMessage { content }, steered)
                .await
        } else {
            self.local_update(move |local| local.messages.push(PiMessage::User { content }))
                .await
        }
    }

    pub(super) async fn insert_tool_result(
        &self,
        result: PiMessage,
        step: Option<u8>,
    ) -> Result<()> {
        self.local_update(move |local| {
            let end = before_trailing_users(&local.messages);
            local.messages.insert(end, result);
            if let Some(step) = step {
                local.steps.context_step = step;
            }
        })
        .await
    }

    pub(super) async fn commit_input(&self, decision: PiDecision, steered: bool) -> Result<()> {
        self.write(move |writer| async move {
            writer
                .commit(Fact::Decision(Decision::Backend(decision)))
                .await?;
            if steered {
                writer.acknowledge().await?;
            }
            Ok(())
        })
        .await
    }

    pub(super) async fn commit_pi_fact(&self, fact: OwnedFact<PiDecision>) -> Result<Option<u64>> {
        if self.config.fact_log.is_none() {
            return Ok(None);
        }
        self.write(move |writer| async move { writer.commit(fact).await })
            .await
    }

    pub(super) async fn refresh_history(&self) -> Result<Arc<History>> {
        self.write(|writer| async move {
            writer.refresh(None).await?;
            Ok(writer.history.get())
        })
        .await
    }

    pub(crate) async fn persist_checkpoint(&self) -> Result<()> {
        if crate::sim::mutated(crate::sim::Mutation::SaveSnapshotsEarly)
            && let Some(durable) = self.config.durable.clone()
        {
            let writer = Writer(self.owner.upgrade().ok_or(NanocodeError::AgentStopped)?);
            let payload = writer.checkpoint_payload().await?;
            return self
                .write(move |_| async move {
                    let encoded =
                        EncodedPayload::encode(&payload.to_value()).map_err(agent_error)?;
                    durable
                        .commit_checkpoint(encoded)
                        .await
                        .map_err(agent_error)
                })
                .await;
        }
        self.write(|writer| async move { writer.persist().await })
            .await
    }

    pub(super) async fn append_message(
        &self,
        text: String,
        prefix: Option<String>,
    ) -> Result<bool> {
        if self.config.fact_log.is_none()
            && crate::sim::mutated(crate::sim::Mutation::NoteDrivenByCaller)
        {
            return Writer(self.owner.upgrade().ok_or(NanocodeError::AgentStopped)?)
                .note(text, prefix)
                .await;
        }
        self.write(move |writer| async move { writer.note(text, prefix).await })
            .await
    }

    pub(crate) async fn start_history(&self, imported: Option<PiCheckpointPayload>) -> Result<()> {
        self.write(move |writer| async move {
            if let Some(imported) = imported
                .filter(|_| !crate::sim::mutated(crate::sim::Mutation::CheckpointImportSkipped))
            {
                if crate::sim::mutated(crate::sim::Mutation::SeedAfterMetadata) {
                    writer
                        .commit(Fact::Decision(Decision::Id {
                            id: PI_TOOL_LOG_FORMAT.to_owned(),
                        }))
                        .await?;
                    writer
                        .standalone(PiDecision::Settings {
                            thinking: writer.thinking(),
                        })
                        .await?;
                }
                writer.seed(imported).await?;
            } else {
                writer
                    .commit(Fact::Decision(Decision::Id {
                        id: PI_TOOL_LOG_FORMAT.to_owned(),
                    }))
                    .await?;
            }
            Ok(())
        })
        .await
    }
}

impl Writer {
    fn local(&self) -> Result<LocalHistory> {
        match self.history.get().as_ref() {
            History::Local(local) => Ok(local.clone()),
            History::Gate(_) => Err(NanocodeError::InvalidCheckpoint(
                "expected a local Pi history".into(),
            )),
        }
    }

    fn publish(&self, folded: Folded<PiFold>) {
        self.history.set(History::Gate(Box::new(folded)));
    }

    async fn seed(&self, imported: PiCheckpointPayload) -> Result<()> {
        let Some(log) = &self.config.fact_log else {
            return Ok(());
        };
        let seed = PiCompacted {
            format: PI_TOOL_LOG_FORMAT.to_owned(),
            steps: imported.steps,
            completed: imported.completed,
            output_limits: None,
            messages: imported.messages,
            settling: Settling::default(),
        };
        let compacting = PiDecision::Compacting {
            active_turn: None,
            tail_turns: Vec::new(),
            installed: None,
        };
        let template = Some(imported.template.unwrap_or_default());
        let facts = compaction_facts("", template, compacting, &seed).map_err(pi_fold_error)?;
        let current = self.current(log.as_ref()).await?;
        let updated = current
            .commit_batch(log.as_ref(), facts, None)
            .await
            .map_err(|error| agent_error(error.into()))?;
        self.publish(updated);
        self.standalone(PiDecision::Settings {
            thinking: self.thinking(),
        })
        .await?;
        self.persist().await
    }

    async fn refresh(&self, rollback: Option<&StoreError>) -> Result<()> {
        if let Some(log) = &self.config.fact_log {
            let folded = fold_facts::<PiFold>(log.as_ref()).await.map_err(|error| {
                if rollback.is_some() {
                    self.reject_turn(&error);
                }
                agent_error(error.into())
            })?;
            if let Some(error) = rollback
                && let Some(before) = self.history.get().fold()
                && !folded.state().retains_turn(before.state())
            {
                self.reject_turn(error);
            }
            self.pinned_template.set(folded.state().template.clone());
            self.publish(folded);
        }
        Ok(())
    }

    async fn current(&self, log: &dyn FactLog) -> Result<Folded<PiFold>> {
        match self.history.get().fold() {
            Some(current) => Ok(current.clone()),
            None => fold_facts::<PiFold>(log)
                .await
                .map_err(|error| agent_error(error.into())),
        }
    }
    fn base_payload(&self) -> PiCheckpointPayload {
        let mut payload =
            PiCheckpointPayload::new(self.model_name().to_owned(), self.thinking(), Vec::new());
        payload.cache_one_hour = self.cache_retention == CacheRetention::Long;
        payload.cache_retention = Some(self.cache_retention);
        payload
    }

    fn local_payload(&self, local: &LocalHistory) -> PiCheckpointPayload {
        let mut payload = self.base_payload();
        payload.messages.clone_from(&local.messages);
        payload.completed.clone_from(&local.completed);
        payload.steps = local.steps;
        payload.template = (*self.pinned_template.get()).clone();
        payload.last_request_unix_ms = self.last_request_unix_ms.load(Ordering::Acquire);
        payload.last_input_tokens = local.last_input_tokens;
        payload.last_est_tokens = local.last_est_tokens;
        payload
    }

    pub(super) async fn checkpoint_payload(&self) -> Result<PiCheckpointPayload> {
        if let Some(log) = &self.config.fact_log {
            let mut payload = self.base_payload();
            let mut folded = if crate::sim::mutated(crate::sim::Mutation::CheckpointReadsStaleFold)
            {
                self.current(log.as_ref()).await?
            } else {
                fold_facts::<PiFold>(log.as_ref())
                    .await
                    .map_err(|error| agent_error(error.into()))?
            };
            let state = folded.state_mut();
            payload.messages = std::mem::take(&mut state.messages);
            payload.completed = state.completed.take();
            payload.steps = state.steps;
            payload.template = state.template.take();
            payload.last_request_unix_ms = state.last_request_unix_ms;
            payload.last_input_tokens = state.last_input_tokens;
            payload.last_est_tokens = state.last_est_tokens;
            return Ok(payload);
        }
        Ok(self.local_payload(&self.local()?))
    }

    async fn publish_local(&self, local: LocalHistory) -> Result<()> {
        if let Some(durable) = &self.config.durable {
            let payload = self.local_payload(&local);
            let encoded = EncodedPayload::encode(&payload.to_value()).map_err(agent_error)?;
            durable
                .commit_checkpoint(encoded)
                .await
                .map_err(agent_error)?;
        }
        self.history.set(History::Local(local));
        Ok(())
    }

    pub(super) async fn persist(&self) -> Result<()> {
        if let Some(durable) = &self.config.durable {
            let payload = self.checkpoint_payload().await?;
            let encoded = EncodedPayload::encode(&payload.to_value()).map_err(agent_error)?;
            durable
                .commit_checkpoint(encoded)
                .await
                .map_err(agent_error)?;
        }
        Ok(())
    }

    pub(super) async fn commit(&self, fact: OwnedFact<PiDecision>) -> Result<Option<u64>> {
        self.check_turn()?;
        let Some(log) = &self.config.fact_log else {
            return Ok(None);
        };
        let mut current = self.current(log.as_ref()).await?;
        let pending = Arc::new(Slot::new(Some(fact)));
        let committed = loop {
            let at = current.seq();
            let write = Arc::clone(&pending);
            let commit = commit_fact_with(log.as_ref(), current, move |_| Ok(write.take())).await;
            match (commit, pending.take()) {
                (Err(error @ StoreError::NotCommitted(_)), Some(fact)) => {
                    current = self.refolded(log.as_ref(), at, error).await?;
                    pending.put(fact);
                }
                (other, _) => break other,
            }
        };
        let (updated, seq) = committed.map_err(|error| agent_error(error.into()))?;
        self.publish(updated);
        Ok(seq)
    }

    async fn refolded(
        &self,
        log: &dyn FactLog,
        at: u64,
        lost: StoreError,
    ) -> Result<Folded<PiFold>> {
        let current = fold_facts::<PiFold>(log)
            .await
            .map_err(|error| agent_error(error.into()))?;
        if current.seq() == at || crate::sim::mutated(crate::sim::Mutation::LostAppendReturned) {
            self.publish(current);
            return Err(agent_error(lost.into()));
        }
        Ok(current)
    }

    fn reject_turn(&self, error: &StoreError) {
        if crate::sim::mutated(crate::sim::Mutation::RollbackKeepsTurn) {
            return;
        }
        let cancel = self.active.update(|active| {
            let turn = active.as_mut()?;
            if matches!(turn.progress, TurnProgress::RolledBack(_)) {
                return None;
            }
            turn.progress = TurnProgress::RolledBack(error.clone());
            Some(turn.clone())
        });
        if let Some(turn) = cancel {
            turn.cancel();
        }
    }

    pub(super) async fn acknowledge(&self) -> Result<()> {
        if let Some(log) = &self.config.fact_log
            && let Err(error) = log.acknowledge_input().await
        {
            self.refresh(Some(&error)).await?;
            return Err(agent_error(error.into()));
        }
        Ok(())
    }

    pub(super) async fn standalone(&self, decision: PiDecision) -> Result<()> {
        let Some(log) = &self.config.fact_log else {
            return Ok(());
        };
        let null = serde_json::value::to_raw_value(&Value::Null)
            .map_err(|e| NanocodeError::InvalidRequest(e.to_string()))?;
        let turn = format!("idle-{}", nanocode_platform::uuid_v7());
        let input = Fact::Input(nanocode_durability::facts::Input {
            turn: turn.clone(),
            kind: nanocode_durability::facts::InputKind::Harness,
            value: null.clone(),
            metadata: null,
            hand: None,
            first: None,
            session_id: None,
            item_id: None,
        });
        let decision = Fact::Decision(Decision::Backend(decision));
        let mut current = self.current(log.as_ref()).await?;
        let pending = Arc::new(Slot::new(Some((input, decision))));
        let committed = loop {
            let at = current.seq();
            let (write, turn) = (Arc::clone(&pending), turn.clone());
            let commit = current.commit_batch_with(log.as_ref(), move |state: &PiFold| {
                let (input, decision) = write.take().expect("an append writes its facts once");
                if crate::sim::mutated(crate::sim::Mutation::RefusedAppendRetried) {
                    write.put((input.clone(), decision.clone()));
                }
                match state.holds_open_turn()
                    && !crate::sim::mutated(crate::sim::Mutation::NoteClosesOpenTurn)
                {
                    true => (vec![decision], None),
                    false => (vec![input, decision], Some(turn)),
                }
            });
            match (commit.await, pending.take()) {
                (Err(error @ StoreError::NotCommitted(_)), Some(facts)) => {
                    current = self.refolded(log.as_ref(), at, error).await?;
                    pending.put(facts);
                }
                (other, _) => break other,
            }
        };
        let updated = committed.map_err(|error| agent_error(error.into()))?;
        if updated.state().holds_open_turn() {
            self.acknowledge().await?;
        }
        self.publish(updated);
        Ok(())
    }

    fn notice_known(&self, text: &str, prefix: &str) -> bool {
        self.history.read(|history| {
            history
                .messages()
                .iter()
                .rev()
                .find_map(|message| match message {
                    PiMessage::User { content } => {
                        content.iter().rev().find_map(|part| match part {
                            PiContent::Text { text } if text.starts_with(prefix) => {
                                Some(text.as_str())
                            }
                            _ => None,
                        })
                    }
                    _ => None,
                })
                .is_some_and(|latest| latest.ends_with(text))
        })
    }

    async fn note(&self, text: String, prefix: Option<String>) -> Result<bool> {
        if prefix
            .as_deref()
            .is_some_and(|prefix| self.notice_known(&text, prefix))
        {
            return Ok(false);
        }
        let content = vec![PiContent::Text { text }];
        if self.config.fact_log.is_none() {
            let mut local = self.local()?;
            let message = PiMessage::User { content };
            local.messages.push(message);
            self.publish_local(local).await?;
        } else if !crate::sim::mutated(crate::sim::Mutation::ResumeDropsDeveloperMessage) {
            self.standalone(PiDecision::UserMessage { content }).await?;
            self.persist().await?;
        }
        Ok(true)
    }

    pub(super) async fn close(
        &self,
        close: TurnClose,
        outcome: &mut Result<TurnResult>,
    ) -> Result<()> {
        if let Err(error) = close.finish(outcome).await {
            self.refresh(None).await?;
            if let NanocodeError::Backend { source, .. } = &error
                && let Some(store) = source.downcast_ref::<StoreError>()
            {
                return Err(agent_error(store.clone().into()));
            }
            return Err(error);
        }
        Ok(())
    }

    pub(super) async fn finish(
        &self,
        end: TurnEnd,
        events: &AgentEventPublisher,
    ) -> Result<TurnResult> {
        let TurnEnd {
            request_id,
            finished,
            outcome,
        } = end;
        if finished && self.config.fact_log.is_some() {
            self.commit(Fact::Decision(Decision::Backend(
                PiDecision::TurnFinished { request_id },
            )))
            .await?;
        }
        if finished
            && self.config.fact_log.is_none()
            && (outcome.is_ok()
                || !crate::sim::mutated(crate::sim::Mutation::CancelledTurnUnforkable))
        {
            let mut local = self.local()?;
            let len = local.messages.len();
            local.steps.completed_context_step = local.steps.context_step;
            local.completed = Some(ForkBoundary::Prefix(len));
            self.publish_local(local).await?;
        } else {
            self.persist().await?;
        }
        let mut result = outcome?;
        if events.attempt_finished() {
            let mut payload = self.checkpoint_payload().await?;
            payload.steps.completed_context_step = payload.steps.context_step;
            payload.completed = Some(ForkBoundary::Prefix(payload.messages.len()));
            result.boundary = Some(TurnBoundary::portable(self.checkpoint_with(payload)));
        }
        Ok(result)
    }

    pub(super) async fn install(
        &self,
        replacement: Replacement,
    ) -> Result<Option<StagedToolDescription>> {
        let Replacement {
            turn,
            cut,
            summary,
            installed,
            template,
            staged,
        } = replacement;
        self.check_turn()?;
        let changed = || NanocodeError::InvalidRequest(HISTORY_CHANGED.into());
        if let Some(log) = &self.config.fact_log {
            let current = self.current(log.as_ref()).await?;
            let turn = turn.unwrap_or_default();
            let (split, revision) = (cut.items, cut.revision);
            let template = template.clone();
            let pinned = (*self.pinned_template.get()).clone().unwrap_or_default();
            let updated = current
                .commit_cut_with(log.as_ref(), move |state: &PiFold| {
                    let (compacting, compacted) = (history_revision(&state.messages, split)
                        == Some(revision))
                    .then(|| state.compacted(split, &summary, installed.clone()))
                    .flatten()
                    .ok_or_else(|| {
                        FoldError::Sink(StoreError::NotCommitted(HISTORY_CHANGED.to_owned()))
                    })?;
                    let template = template
                        .clone()
                        .or_else(|| (!state.has_template()).then(|| pinned.clone()));
                    compaction_facts(&turn, template, compacting, &compacted)
                })
                .await
                .map_err(|error| agent_error(error.into()))?;
            self.publish(updated);
        } else {
            let local = self.local()?;
            if history_revision(&local.messages, cut.items) != Some(cut.revision) {
                return Err(changed());
            }
            let tail = local.messages.get(cut.items..).ok_or_else(changed)?;
            let messages = compacted_messages(&summary, tail);
            let completed = compacted_boundary(
                local.completed.as_ref(),
                &local.messages,
                messages.len(),
                turn.is_some(),
            );
            let steps = compacted_steps(completed.as_ref(), local.steps);
            let local = LocalHistory {
                messages,
                completed,
                steps,
                last_input_tokens: 0,
                last_est_tokens: 0,
            };
            if let Some(durable) = &self.config.durable {
                let mut payload = self.local_payload(&local);
                payload.template = template.clone().or(payload.template);
                let encoded = EncodedPayload::encode(&payload.to_value()).map_err(agent_error)?;
                durable
                    .commit_checkpoint(encoded)
                    .await
                    .map_err(agent_error)?;
            }
            self.history.set(History::Local(local));
        }
        let Some(template) = template else {
            return Ok(None);
        };
        self.last_announced_date.set(template.date.clone());
        self.pinned_template.set(Some(template));
        if let Some(staged) = &staged {
            self.config
                .runtime
                .commit_compaction_mcp_description(&self.config.session_id, staged);
        }
        if self.config.fact_log.is_some()
            && let Err(error) = self.persist().await
        {
            emit_event(
                &self.config.events,
                AgentEventKind::ContextNotice,
                json!({"role":"system", "after_model_call_index": self.model_calls.load(Ordering::Acquire), "text":format!("Pi derivative checkpoint failed: {error}")}),
            );
        }
        Ok(staged)
    }
}
