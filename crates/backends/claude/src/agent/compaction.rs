use super::*;
use nanocode_agent_core::{
    CompactionRefusal,
    backend::CompactionContent,
    compaction::{
        AtBoundary, Captured, CompactionCut, CompactionFuture, CompactionInstalled, CompactionRun,
        CompactionTail, CompactionTrigger, ContextLoad, Install, Preparation, PreparedCompaction,
        Round, SummaryUsage, Ticket,
    },
};

#[derive(Clone, Copy)]
pub(super) struct Sent {
    items: usize,
    last: u64,
}

impl Sent {
    pub(super) fn of(messages: &[HistoryMessage]) -> Option<Self> {
        messages.last().map(|last| Self {
            items: messages.len(),
            last: last.wire(),
        })
    }

    fn within(self, messages: &[HistoryMessage]) -> Option<usize> {
        messages
            .get(self.items.checked_sub(1)?)
            .is_some_and(|last| last.wire() == self.last)
            .then_some(self.items)
    }
}

pub(super) struct FoldedRequest {
    request: side::SideRequest,
    unstripped: Option<(Sent, Vec<HistoryMessage>)>,
}

impl FoldedRequest {
    pub(super) const fn new(request: side::SideRequest) -> Self {
        Self {
            request,
            unstripped: None,
        }
    }

    pub(super) fn strip(self: &Arc<Self>, messages: &mut history::History) -> Arc<Self> {
        let sent = messages.to_vec();
        strip_tool_changes(messages);
        let unstripped = (sent.len() != messages.len())
            .then(|| Sent::of(messages))
            .flatten()
            .map(|live| (live, sent));
        Arc::new(Self {
            request: self.request.clone(),
            unstripped,
        })
    }

    fn history_of<'a>(&'a self, messages: &'a [HistoryMessage]) -> &'a [HistoryMessage] {
        match &self.unstripped {
            Some((live, sent)) if live.within(messages) == Some(messages.len()) => sent,
            _ => messages,
        }
    }
}

pub(super) struct Live<'a> {
    pub(super) conversation: &'a mut Conversation,
    pub(super) cursor: &'a mut Cursor,
    pub(super) journal: &'a mut Journal,
    pub(super) place: Place<'a>,
    pub(super) exhausted: bool,
}

pub(super) enum Place<'a> {
    Rest,
    TurnStart,
    Round {
        pending: &'a mut history::History,
        sent: Option<Sent>,
    },
}

impl Live<'_> {
    const fn messages(&self) -> &history::History {
        match &self.place {
            Place::Round { pending, .. } => pending,
            Place::Rest | Place::TurnStart => &self.conversation.messages,
        }
    }
}

pub(super) struct Summarized {
    messages: Vec<HistoryMessage>,
    live: Vec<HistoryMessage>,
    template: MessagesRequest,
    wire_profile: Option<crate::FrozenWireProfile>,
    boundary: CompactionBoundary,
    active_context_tokens: u64,
    rounds: Option<history::Rounds>,
}

impl Summarized {
    pub(super) fn share_wire(&self) {
        for (live, read) in self.live.iter().zip(&self.messages) {
            live.adopt_rendered(read);
        }
    }
}

enum SummaryForm {
    Block(ContentBlock),
    Text(String),
}

pub(super) struct Summary {
    response: crate::MessageResponse,
    text: String,
    form: SummaryForm,
    stripped_thinking: bool,
    hooks: crate::ClaudeLifecycleOutcome,
}

const fn trigger_name(trigger: CompactionTrigger) -> &'static str {
    match trigger {
        CompactionTrigger::Threshold | CompactionTrigger::Overflow => "auto",
        CompactionTrigger::Host => "manual",
    }
}

fn without_thinking(messages: &[HistoryMessage]) -> history::History {
    let mut messages = history::History::from(messages);
    history::strip_thinking(&mut messages);
    messages
}

fn effort_in_effect(messages: &[HistoryMessage]) -> Option<crate::Effort> {
    messages
        .iter()
        .rev()
        .find_map(HistoryMessage::output_config)
        .and_then(|config| config.effort)
}

impl Conversation {
    pub(super) fn unpack_loaded_summary(&mut self) {
        let mut messages = self.with_summary(history::History::default());
        history::strip_thinking(&mut messages);
        self.messages = messages;
        self.summary.clear();
    }
}

impl State {
    pub(super) async fn at_boundary(
        &self,
        live: &mut Live<'_>,
        incoming: u64,
        cancel: &Cancellation,
    ) -> Result<AtBoundary> {
        let load = ContextLoad {
            input: live
                .conversation
                .active_context_tokens
                .saturating_add(incoming),
            window: self.context_window_tokens,
            trigger: live
                .conversation
                .compaction_trigger(live.cursor.threshold, &self.session_context.settings),
        };
        if self.compactor.is_ready() || load.trigger.is_some_and(|trigger| load.input >= trigger) {
            self.refresh_account().await;
        }
        let mut round = Round::resumed(live.cursor.context_recovery_attempted);
        let reached = round
            .at_boundary(&self.shared(), live, load, cancel.cancelled())
            .await;
        live.cursor.context_recovery_attempted = round.summarized();
        reached
    }

    pub(super) async fn overflow(
        &self,
        live: &mut Live<'_>,
        cancel: &Cancellation,
    ) -> Result<bool> {
        self.refresh_account().await;
        let mut round = Round::resumed(live.cursor.context_recovery_attempted);
        let installed = round
            .overflow(&self.shared(), live, cancel.cancelled())
            .await;
        live.cursor.context_recovery_attempted = round.summarized();
        match installed {
            Ok(false) if cancel.is_cancelled() => Err(NanocodeError::TurnCancelled),
            installed => installed,
        }
    }

    pub(super) fn recovers_context(&self) -> bool {
        self.session_context.settings.auto_compact != Some(false)
            && !self.compactor.never_compacts()
    }

    async fn refresh_account(&self) {
        self.account.set(self.client.account().await);
    }

    pub(super) async fn unpack_summary(&self, conversation: &mut Conversation) -> Result<()> {
        if conversation.summary.is_empty() {
            return Ok(());
        }
        self.load_all(&[&conversation.messages]).await?;
        conversation.unpack_loaded_summary();
        Ok(())
    }

    pub(super) fn unlatch(&self, next: &mut Conversation, kept: &[HistoryMessage]) {
        let refused = *self.refused.get();
        let held = refused.is_some_and(|refused| kept.iter().any(|kept| kept.wire() == refused))
            && !crate::sim::mutated(crate::sim::Mutation::TailRefusalUnlatches);
        if !held && !crate::sim::mutated(crate::sim::Mutation::CompactionKeepsLatch) {
            next.fallback_latch = FallbackLatch::Main;
        }
    }

    pub(super) fn unlatched_model(
        &self,
        was: &Conversation,
        next: &Conversation,
    ) -> Option<String> {
        (was.fallback_latch.model().is_some() && next.fallback_latch.is_main())
            .then(|| self.standing_template(self.speed(), next).model)
    }

    fn cut_at(&self, messages: &[HistoryMessage], model: &str) -> CompactionCut<Vec<u64>> {
        CompactionCut {
            items: messages.len(),
            revision: messages.iter().map(HistoryMessage::wire).collect(),
            model: model.to_owned(),
            account: Option::clone(&self.account.get()),
        }
    }

    fn captured(
        &self,
        messages: &[HistoryMessage],
        (template, wire_profile): (&MessagesRequest, Option<&crate::FrozenWireProfile>),
        boundary: CompactionBoundary,
        active_context_tokens: u64,
    ) -> Option<Captured<Self>> {
        let (messages, boundary) = match unfinished_server_turn_start(messages) {
            Some(start) if !crate::sim::mutated(crate::sim::Mutation::CutSplitsServerCall) => {
                (&messages[..start], CompactionBoundary::End)
            }
            _ => (messages, boundary),
        };
        if messages.is_empty() {
            return None;
        }
        let cut = self.cut_at(messages, &template.model);
        let sent = Option::clone(&self.side_request.get());
        let folded = Option::clone(&self.folded_request.get());
        let same = |request: &side::SideRequest| {
            request.0.model == template.model
                && !crate::sim::mutated(crate::sim::Mutation::SummaryRepins)
        };
        let (template, wire_profile, messages) = match (&sent, &folded) {
            (Some(sent), _) if same(sent) => (&sent.0, sent.1.as_ref(), messages),
            (None, Some(folded)) if same(&folded.request) => {
                let wire_profile =
                    match crate::sim::mutated(crate::sim::Mutation::SummaryKeepsLogin) {
                        true => folded.request.1.as_ref(),
                        false => wire_profile,
                    };
                (&folded.request.0, wire_profile, folded.history_of(messages))
            }
            _ => (template, wire_profile, messages),
        };
        Some(Captured {
            cut,
            snapshot: Summarized {
                messages: messages.iter().map(HistoryMessage::snapshot).collect(),
                live: messages.to_vec(),
                template: template.clone(),
                wire_profile: wire_profile.cloned(),
                boundary,
                active_context_tokens,
                rounds: None,
            },
            active_context_tokens,
        })
    }

    fn captured_at_rest(&self, conversation: &Conversation) -> Option<Captured<Self>> {
        let messages = &conversation.messages;
        let unanswered = conversation.unresolved.as_ref().and_then(|_| {
            messages
                .iter()
                .rposition(|message| message.role() == Role::Assistant)
        });
        let (end, boundary) = match unanswered {
            Some(at) => (at, CompactionBoundary::End),
            None => (messages.len(), CompactionBoundary::BeforeReply),
        };
        let template = self.standing_template(self.speed(), conversation);
        let wire_profile = self
            .client
            .freeze_wire_profile(template.cache_control.is_some());
        self.captured(
            &messages[..end],
            (&template, Some(&wire_profile)),
            boundary,
            conversation.active_context_tokens,
        )
    }

    async fn summarize_apart(
        &self,
        cut: &Summarized,
        run: &CompactionRun,
        cancel: &Cancellation,
        side: &SideRender,
        usage: &mut Usage,
    ) -> Result<Summary> {
        let hooks = self.precompact(cut, run, cancel).await?;
        let threshold = run.trigger() == CompactionTrigger::Threshold;
        let overflow = run.trigger() == CompactionTrigger::Overflow;
        let mut template = cut.template.clone();
        if overflow {
            template.effort_updates = false;
            let (thinking, effort) = match recovery_thinking(&template.model) {
                RecoveryThinking::Disabled => (json!({"type":"disabled"}), None),
                RecoveryThinking::AdaptiveLow => (
                    json!({
                        "type":"adaptive",
                        "block_binding":{"prefix_mismatch_behavior":"drop_block"},
                    }),
                    Some(crate::Effort::Low),
                ),
                RecoveryThinking::BetweenTools => {
                    (json!({"type":"between_tools"}), Some(crate::Effort::Low))
                }
            };
            template.thinking = Some(thinking);
            template.output_config = effort.map(|effort| crate::OutputConfig {
                effort: Some(effort),
                format: None,
            });
        }
        if threshold {
            if crate::sim::mutated(crate::sim::Mutation::CompactionDropsEffortUpdates) {
                template.effort_updates = false;
            }
            if !template.effort_updates
                && (crate::sim::mutated(crate::sim::Mutation::CompactionLowersEffort)
                    || crate::sim::mutated(crate::sim::Mutation::CompactionLowersTopLevelEffort))
                && let Some(config) = &mut template.output_config
            {
                config.effort = Some(crate::Effort::Low);
            }
        }
        let mut messages = history::History::from(cut.messages.clone());
        let claude = template
            .model
            .parse::<ModelSelection>()
            .ok()
            .and_then(|model| model.as_claude())
            .is_some();
        let mut request = turn::SummaryRequest {
            side,
            trim: cut.rounds.filter(|_| overflow),
            cancel,
            template,
            wire_profile: cut.wire_profile.as_ref(),
            origin: self
                .host_context
                .clone()
                .or_else(|| Some(Arc::from(run.id().as_str()))),
            boundary: cut.boundary,
            low_effort: threshold,
            instructions: run.focus.as_deref().and_then(|text| {
                (!crate::sim::mutated(crate::sim::Mutation::CompactionDropsInstructions)).then(
                    || format!("{COMPACTION_INSTRUCTIONS}\n\n## Compact Instructions\n{text}"),
                )
            }),
        };
        if claude
            && !overflow
            && !self.summary_refused.load(Ordering::SeqCst)
            && !self.holds_back_formats()
            && let Some((response, block)) = self
                .summarized_by_server(&request, &messages, usage)
                .await?
        {
            let text = match &block {
                ContentBlock::Compaction { content, .. } => content.clone(),
                _ => String::new(),
            };
            return Ok(Summary {
                response,
                text,
                form: SummaryForm::Block(block),
                stripped_thinking: false,
                hooks,
            });
        }
        if self.summary_refused.load(Ordering::SeqCst) {
            plain_summaries(&mut messages);
        }
        if crate::sim::mutated(crate::sim::Mutation::CompactionDropsFallbackContext) {
            request.template.context_management = None;
        }
        if overflow || crate::sim::mutated(crate::sim::Mutation::CompactionRewritesCachedMedia) {
            history::media_placeholders(&mut messages);
        }
        if matches!(request.boundary, CompactionBoundary::End) {
            request.boundary = CompactionBoundary::BeforeInstructions;
        }
        let text = turn::summarize_text(self, request, &mut messages, usage).await?;
        Ok(Summary {
            response: text.response,
            text: text.summary,
            form: SummaryForm::Text(text.continued),
            stripped_thinking: text.stripped_thinking,
            hooks,
        })
    }

    async fn precompact(
        &self,
        cut: &Summarized,
        run: &CompactionRun,
        cancel: &Cancellation,
    ) -> Result<crate::ClaudeLifecycleOutcome> {
        let event = crate::ClaudeLifecycleEvent::PreCompact {
            trigger: trigger_name(run.trigger()).into(),
            custom_instructions: run.focus.clone().unwrap_or_default(),
        };
        if !self
            .tool_hooks
            .iter()
            .any(|hook| hook.handles_lifecycle(&event))
        {
            return Ok(crate::ClaudeLifecycleOutcome::default());
        }
        let invocation = crate::ClaudeLifecycleInvocation {
            session_id: self.session_id.clone(),
            root_session_id: self.lineage.root_session_id.clone(),
            turn_id: run.id().to_string(),
            event_id: format!("{}:pre", run.id()),
            model: cut.template.model.clone(),
            instruction_revision: None,
            event,
        };
        let outcome = nanocode_sync::select! {
            outcome = crate::hooks::run_lifecycle_hooks(&self.tool_hooks, &invocation, None) => outcome?,
            () = cancel.cancelled() => return Err(NanocodeError::TurnCancelled),
        };
        turn::precompact_admits(&outcome)?;
        Ok(outcome)
    }

    async fn install_summary(
        &self,
        install: Install<'_, Self>,
        live: &mut Live<'_>,
    ) -> Result<CompactionInstalled> {
        let Summary {
            response,
            text,
            form,
            stripped_thinking,
            hooks,
        } = install.summary;
        self.stage_cursor(live.cursor, live.conversation, live.journal)
            .await?;
        self.flush_journal(live.journal).await?;
        let messages = live.messages().clone();
        self.load_all(&[&messages]).await?;
        let operation = live.cursor.operation.clone().unwrap_or_default();
        let unpinned = match self.facts() {
            Some(facts) => {
                !crate::sim::mutated(crate::sim::Mutation::CompactionWithoutTemplate)
                    && facts.read(|fold| fold.template().is_none()).await?
            }
            None => false,
        };
        if unpinned || matches!(live.place, Place::Round { .. }) {
            self.sync_facts(
                &operation,
                (&live.cursor.template, live.cursor.wire_profile.as_ref()),
                (
                    live.conversation.container.as_deref(),
                    live.conversation.previous_message_id.as_deref(),
                ),
                &messages,
                live.conversation,
            )
            .await?;
        }
        if unpinned {
            self.pin_facts().await?;
        }
        self.render_round(&operation, &messages).await?;

        let (summarized, after) = messages.split_at(install.cut.items);
        let plain = self.summary_refused.load(Ordering::SeqCst);
        let strips = stripped_thinking || matches!(form, SummaryForm::Text(_));
        let closes = match (install.trigger, live.exhausted) {
            (CompactionTrigger::Overflow, true) => Closes::Response,
            (CompactionTrigger::Overflow, false) => Closes::Request,
            (CompactionTrigger::Threshold | CompactionTrigger::Host, _) => Closes::Nothing,
        };
        let mut next = live.conversation.clone();
        if matches!(closes, Closes::Request) {
            next.pending_continuation = false;
        }
        self.unlatch(&mut next, after);
        let mut template = live.cursor.template.clone();
        if let Some(own) = self.unlatched_model(live.conversation, &next) {
            self.retarget_template_model(&mut template, &own);
        }
        let mut tail = match strips {
            _ if crate::sim::mutated(crate::sim::Mutation::InstallDropsTail) => {
                history::History::default()
            }
            true => without_thinking(after),
            false => history::History::from(after),
        };
        if plain {
            plain_summaries(&mut tail);
        }
        let resume = matches!(live.place, Place::Round { .. }).then_some(COMPACT_RESUME);
        let kept = (!tail.is_empty()).then_some(COMPACT_KEPT);
        let unfinished = unfinished_server_turn_start(&tail).is_some();
        let mut notice = Vec::new();
        let content = match form {
            SummaryForm::Block(block) => {
                let mut notes = [resume, kept]
                    .into_iter()
                    .flatten()
                    .map(ContentBlock::text)
                    .collect::<Vec<_>>();
                let mut content = vec![block];
                if resume.is_some()
                    && kept.is_some()
                    && !crate::sim::mutated(crate::sim::Mutation::CompactionPrependsResume)
                {
                    if !unfinished {
                        notice = notes;
                    }
                } else {
                    content.append(&mut notes);
                }
                content
            }
            SummaryForm::Text(continued) => {
                let resume = resume.map_or_else(String::new, |text| format!("\n{text}"));
                let kept = kept.map_or_else(String::new, |text| format!("\n\n{text}"));
                vec![ContentBlock::text(format!(
                    "{COMPACT_CONTINUED}\n\n{continued}{resume}{kept}"
                ))]
            }
        };
        let mut head = vec![HistoryMessage::from(Message {
            role: Role::User,
            content,
            output_config: None,
        })];
        let pinned = template
            .output_config
            .as_ref()
            .and_then(|config| config.effort);
        if template.effort_updates
            && let Some(effort) = effort_in_effect(summarized)
            && Some(effort) != pinned
            && !crate::sim::mutated(crate::sim::Mutation::InstallForgetsEffort)
        {
            head.push(Message::effort(effort).into());
        }
        let hook_at = if install.trigger == CompactionTrigger::Threshold
            && !unfinished
            && !crate::sim::mutated(crate::sim::Mutation::PostCompactContextBeforeRetained)
        {
            head.len() + tail.len() + usize::from(!notice.is_empty())
        } else {
            head.len()
        };
        let place = |at: usize| -> Result<u32> {
            let offset = at.saturating_sub(install.cut.items);
            let before = after
                .get(..offset)
                .ok_or_else(|| provider_error("a turn mark falls outside the live history"))?;
            let before = match strips {
                true => without_thinking(before).len(),
                false => before.len(),
            };
            u32::try_from(head.len() + before).map_err(provider_error)
        };
        let turns = install
            .turns
            .into_iter()
            .map(|turn| turn.placed(place))
            .collect::<Result<Vec<_>>>()?;
        install.kept.clone_from(&turns);

        Self::hook_context(&mut next, &hooks);
        next.recovery_notices
            .retain(|notice| !Conversation::tells(summarized, notice));
        let installed = CompactionTail {
            items: tail.len() as u64,
            tokens: tail
                .iter()
                .map(|message| message_tokens(&template.model, message))
                .fold(0, u64::saturating_add),
        };
        head.extend(tail);
        if !notice.is_empty() {
            head.push(
                Message {
                    role: Role::User,
                    content: notice,
                    output_config: None,
                }
                .into(),
            );
        }
        next.messages = head.into();
        next.summary.clear();
        next.main_cached_prefix = None;
        if self.archives_compacted() {
            let mut replaced = match stripped_thinking {
                true => without_thinking(summarized),
                false => history::History::from(summarized),
            };
            if plain {
                plain_summaries(&mut replaced);
            }
            next.compacted.extend(
                replaced
                    .into_iter()
                    .filter(|message| !summary_message(message)),
            );
        } else {
            next.admitted_tool_ids = next.admitted_tool_ids.listed(&next.messages);
        }
        next.previous_message_id = Some(response.id.clone());
        next.context_step = 0;
        next.rapid_compactions = match install.trigger {
            CompactionTrigger::Host => 0,
            CompactionTrigger::Overflow
                if crate::sim::mutated(crate::sim::Mutation::RecoveryForgetsRapid) =>
            {
                1
            }
            CompactionTrigger::Threshold | CompactionTrigger::Overflow
                if next.rounds_since_compaction < 3 =>
            {
                next.rapid_compactions.saturating_add(1)
            }
            CompactionTrigger::Threshold | CompactionTrigger::Overflow => 1,
        };
        next.rounds_since_compaction = 0;
        next.auto_compaction_suppressed = true;

        let step = format!("compact-{}", install.installed.id);
        let settling = Settling {
            ticket: install.installed,
            turns,
            idle: matches!(live.place, Place::Rest),
            trigger: trigger_name(install.trigger),
            hook_at,
            closes,
        };
        let (summary, host_binding) = Box::pin(self.settle_compaction(
            live.conversation,
            live.cursor,
            (next, text, response),
            settling,
            &step,
            install.kept,
        ))
        .await?;
        if let Place::Round { pending, .. } = &mut live.place {
            **pending = live.conversation.packed_messages();
        }
        self.clear_side_view();
        self.publish_round_boundary(live.conversation).await;
        Ok(CompactionInstalled {
            tail: installed,
            input_tokens: live.conversation.active_context_tokens,
            content: CompactionContent::Summary(Some(summary)),
            host_binding,
            refusal_fallback: Some((&live.conversation.fallback_latch).into()),
        })
    }

    async fn holds_unfinished_turn(self: &Arc<Self>) -> Result<bool> {
        let Some(policy) = self.policy.clone() else {
            return Ok(false);
        };
        let state = Arc::clone(self);
        self.session()
            .admit(move || {
                Box::pin(async move {
                    match state.cancellations.get().is_empty() {
                        true => policy.holds_unfinished_operation().await,
                        false => Ok(false),
                    }
                })
            })
            .await
            .and_then(std::convert::identity)
    }

    async fn install_at_rest(self: Arc<Self>) -> Result<()> {
        let mut conversation = self.lend_conversation().await?;
        self.unpack_summary(&mut conversation).await?;
        self.refresh_account().await;
        let mut operation = None;
        let mut _attempt = None;
        if let Some(policy) = &self.policy {
            let (id, admission) = policy
                .admit(
                    durable::candidate_id("compact"),
                    json!({"provider":"claude","kind":"compact"}),
                    true,
                )
                .await
                .map_err(held_by_turn)?;
            if !matches!(admission, Admission::Execute | Admission::Resume) {
                return Err(durable::recovery_error(
                    "a new Claude compaction was already settled",
                ));
            }
            if let Err(error) = policy.begin_attempt(id.clone()).await {
                retire_unstarted(policy.as_ref(), id).await;
                return Err(error);
            }
            _attempt = Some(AttemptGuard::begin(Arc::clone(&self)));
            operation = Some(id);
        }
        let installed = self
            .install_held(&mut conversation, operation.as_deref())
            .await;
        if let (Some(policy), Some(id), Ok(false)) = (&self.policy, operation, &installed) {
            let checkpoint = serde_json::to_value(self.snapshot(&conversation).await?)
                .map_err(provider_error)?;
            policy.cancel(id, checkpoint).await?;
        }
        installed.map(drop)
    }

    async fn install_once_idle(self: &Arc<Self>) -> Result<()> {
        loop {
            self.wait_idle().await;
            self.compactor.rendered().await;
            let state = Arc::clone(self);
            let rested = self
                .session()
                .admit(move || {
                    Box::pin(async move {
                        if !state.cancellations.get().is_empty() {
                            return Ok(false);
                        }
                        if state.compactor.is_ready() {
                            state.install_at_rest().await?;
                        }
                        Ok(true)
                    })
                })
                .await
                .and_then(std::convert::identity)?;
            if rested {
                return Ok(());
            }
        }
    }

    async fn install_held(
        &self,
        conversation: &mut Conversation,
        operation: Option<&str>,
    ) -> Result<bool> {
        let mut journal = Journal::default();
        let resumed = conversation.resumed_usage.take();
        let mut cursor = self
            .cursor(
                conversation,
                operation,
                self.speed(),
                None,
                HashSet::new(),
                &mut journal,
            )
            .await?;
        conversation.resumed_usage = resumed;
        let mut live = Live {
            conversation,
            cursor: &mut cursor,
            journal: &mut journal,
            place: Place::Rest,
            exhausted: false,
        };
        Compactor::install_ready(self, &mut live)
            .await
            .map(|installed| installed.is_some())
    }
}

fn held_by_turn(error: NanocodeError) -> NanocodeError {
    match &error {
        NanocodeError::ExecutionPolicy { source, .. }
            if matches!(
                source.downcast_ref::<nanocode_durability_core::Error>(),
                Some(nanocode_durability_core::Error::OperationBlocked { .. })
            ) && !crate::sim::mutated(crate::sim::Mutation::BlockedInstallStops) =>
        {
            NanocodeError::CompactionRefused(CompactionRefusal::UnfinishedTurn)
        }
        _ => error,
    }
}

impl PreparedCompaction for State {
    type Revision = Vec<u64>;
    type Snapshot = Summarized;
    type Summary = Summary;
    type Live<'a> = Live<'a>;

    fn compactor(&self) -> &Compactor<Self> {
        &self.compactor
    }

    fn cut(&self, live: &Live<'_>, items: usize) -> Option<CompactionCut<Vec<u64>>> {
        let messages = live.messages().get(..items)?;
        Some(self.cut_at(messages, &live.cursor.template.model))
    }

    fn capture(&self, live: &Live<'_>) -> Option<Captured<Self>> {
        let messages = live.messages();
        let sent = match &live.place {
            Place::Round { sent, .. } => sent.and_then(|sent| sent.within(messages)),
            Place::Rest | Place::TurnStart => None,
        };
        let (end, boundary) = match sent {
            Some(sent) => (sent, CompactionBoundary::End),
            None => (messages.len(), CompactionBoundary::BeforeReply),
        };
        self.captured(
            &messages[..end],
            (&live.cursor.template, live.cursor.wire_profile.as_ref()),
            boundary,
            live.conversation.active_context_tokens,
        )
    }

    fn capture_overflow(&self, live: &Live<'_>) -> Option<Captured<Self>> {
        let messages = live.messages();
        let split = (live.exhausted || images::unread_tool_image(messages))
            && !crate::sim::mutated(crate::sim::Mutation::OverflowCutsReply);
        let (end, boundary) = match split {
            true => (
                unfinished_server_turn_start(messages)
                    .or_else(|| current_server_turn_start(messages))
                    .or_else(|| {
                        messages
                            .iter()
                            .rposition(|message| message.role() == Role::Assistant)
                    })
                    .unwrap_or(messages.len()),
                CompactionBoundary::BeforeInstructions,
            ),
            false => (messages.len(), CompactionBoundary::BeforeReply),
        };
        let mut captured = self.captured(
            &messages[..end],
            (&live.cursor.template, live.cursor.wire_profile.as_ref()),
            boundary,
            live.conversation.active_context_tokens,
        )?;
        captured.snapshot.rounds = Some(history::Rounds {
            index: live.cursor.index,
            steers: live.cursor.steers,
        });
        Some(captured)
    }

    fn capture_last_boundary(self: Arc<Self>) -> BackendFuture<Result<Option<Captured<Self>>>> {
        Box::pin(async move {
            if self.life.stopped() {
                return Err(NanocodeError::AgentStopped);
            }
            if self.holds_unfinished_turn().await?
                && !crate::sim::mutated(crate::sim::Mutation::UnfinishedTurnIgnored)
            {
                return Err(NanocodeError::CompactionRefused(
                    CompactionRefusal::UnfinishedTurn,
                ));
            }
            self.refresh_account().await;
            if let Some(mut conversation) = self.conversation.try_lend().await? {
                self.restore_deferred(&mut conversation).await?;
                self.unpack_summary(&mut conversation).await?;
                return Ok(self.captured_at_rest(&conversation));
            }
            let view = Option::clone(&self.side_view.get());
            let request = Option::clone(&self.side_request.get());
            let Some((view, request)) = view.zip(request) else {
                let boundary: Arc<Snapshot> = self.round_boundary.read(Arc::clone);
                return Ok(self.captured_at_rest(&boundary.conversation));
            };
            let sent = match view.split_last() {
                Some((last, sent)) if last.role() == Role::Assistant => sent,
                _ => &view[..],
            };
            let tokens = self
                .round_boundary
                .read(|boundary| boundary.conversation.active_context_tokens);
            Ok(self.captured(
                sent,
                (&request.0, request.1.as_ref()),
                CompactionBoundary::End,
                tokens,
            ))
        })
    }

    fn prepare(
        self: Arc<Self>,
        ticket: Arc<Ticket<Self>>,
        run: CompactionRun,
    ) -> BackendFuture<Preparation<Summary>> {
        Box::pin(async move {
            let cut = ticket.snapshot();
            let cancel = Cancellation::for_turn(run.events());
            let side = SideRender {
                fallback: Atom::default(),
                cache: self.wire_cache.fresh_empty(),
                elided_memo: Atom::default(),
                cut_off: Atom::default(),
                ticket: Some(Arc::clone(&ticket)),
            };
            let mut usage = Usage::default();
            let span = telemetry::compaction_span(&telemetry::CompactionLabels {
                session_id: &self.session_id,
                model: &cut.template.model,
                trigger: trigger_name(run.trigger()),
                step: run.id().as_str(),
                active_context_tokens: cut.active_context_tokens,
                threshold: self.compaction_threshold(),
            });
            let started = nanocode_platform::now();
            let summary = {
                let work = async {
                    let loaded = self.load_stored(&cut.messages).await?;
                    let summary = self
                        .summarize_apart(cut, &run, &cancel, &side, &mut usage)
                        .await;
                    Self::unload_stored(loaded);
                    summary
                }
                .instrument(span.clone());
                let mut work = std::pin::pin!(work);
                nanocode_sync::select! {
                    summary = &mut work => summary,
                    () = run.cancelled() => {
                        cancel.cancel();
                        work.await
                    }
                }
            };
            let mut total = usage;
            let usage = match side.cut_off.update(Option::take) {
                Some(cut_off) => {
                    add_usage(&mut total, &cut_off);
                    SummaryUsage::AtLeast(turn_usage(&total))
                }
                None => SummaryUsage::Exact(turn_usage(&total)),
            };
            match side.fallback.get().as_ref() {
                Some(SummaryFallback::Requested(model)) => {
                    span.record("model", *model);
                }
                Some(SummaryFallback::Started { model, id }) => {
                    span.record("model", model.as_str());
                    span.record("model.response.id", id.as_str());
                }
                None => {}
            }
            telemetry::record_compaction(&span, &total);
            telemetry::finish_compaction(
                &span,
                telemetry::elapsed_ns(started),
                summary.as_ref().err(),
            );
            Preparation { usage, summary }
        })
    }

    fn install<'a>(
        &'a self,
        install: Install<'a, Self>,
        live: &'a mut Live<'_>,
    ) -> CompactionFuture<'a, Result<CompactionInstalled>> {
        Box::pin(self.install_summary(install, live))
    }

    fn install_when_idle(self: Arc<Self>) -> BackendFuture<Result<()>> {
        Box::pin(async move {
            let installed = self.install_once_idle().await;
            if let Err(error) = &installed
                && error.execution_policy_disposition().is_some()
                && !crate::sim::mutated(crate::sim::Mutation::UnresolvedInstallRunsOn)
            {
                self.life.stop();
            }
            installed
        })
    }
}
