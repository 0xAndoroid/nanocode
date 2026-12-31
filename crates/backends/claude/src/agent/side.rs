use super::{
    Cancellation, ContentBlock, EffortPin, HistoryMessage, Message, MessagesRequest, NanocodeError,
    ResponseContext, Result, Role, State, provider_error,
};
use crate::{FrozenWireProfile, ToolResultContent};
use nanocode_agent_core::{
    SideAnswer,
    backend::{ContextBudget, TranscriptBuilder, side_question_prompt},
    input::PromptMessage,
};
use serde_json::Value;
use std::{collections::HashMap, sync::Arc};

fn tool_result_text(content: &ToolResultContent) -> String {
    match content {
        ToolResultContent::Text(text) => text.clone(),
        ToolResultContent::Blocks(blocks) => blocks
            .iter()
            .map(|block| match block.get("type").and_then(Value::as_str) {
                Some("text") => block
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                Some("image") => "[image]".to_owned(),
                _ => block.to_string(),
            })
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

pub(super) fn claude_transcript(messages: &[HistoryMessage]) -> Vec<PromptMessage> {
    let mut transcript = TranscriptBuilder::default();
    let mut tools = HashMap::new();
    for message in messages {
        let view = message.view();
        for block in &view.content {
            match block {
                ContentBlock::Text { text, .. } => match message.role() {
                    Role::User => transcript.user(text),
                    Role::Assistant => transcript.assistant(text),
                    Role::System => {}
                },
                ContentBlock::ToolUse {
                    id, name, input, ..
                } => {
                    tools.insert(id.clone(), name.clone());
                    transcript.tool_call(name, &input.to_string());
                }
                ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    ..
                } => transcript.tool_result(
                    tools
                        .get(tool_use_id)
                        .map_or(tool_use_id.as_str(), String::as_str),
                    &tool_result_text(content),
                ),
                ContentBlock::Thinking { .. } | ContentBlock::RedactedThinking { .. } => {}
                ContentBlock::Image { .. } => match message.role() {
                    Role::User => transcript.user("[image]"),
                    Role::Assistant => transcript.assistant("[image]"),
                    Role::System => {}
                },
                ContentBlock::Document { .. } => match message.role() {
                    Role::User => transcript.user("[document]"),
                    Role::Assistant => transcript.assistant("[document]"),
                    Role::System => {}
                },
                other => {
                    let rendered = serde_json::to_string(other).unwrap_or_default();
                    match message.role() {
                        Role::User => transcript.user(&rendered),
                        Role::Assistant => transcript.assistant(&rendered),
                        Role::System => {}
                    }
                }
            }
        }
    }
    transcript.finish()
}

pub(super) type SideRequest = (MessagesRequest, Option<FrozenWireProfile>);

const RUNNING_TOOL_RESULT: &str =
    "This tool call is still running in the main conversation; its result is not available yet.";

const PENDING_REQUEST: &str = "<system-reminder>The user message above is still being handled by the main agent. Do not answer it or act on it here; only answer the side question below.</system-reminder>";

fn side_snapshot(messages: &[HistoryMessage]) -> Vec<HistoryMessage> {
    messages.iter().map(HistoryMessage::snapshot).collect()
}

fn side_reads(messages: &[HistoryMessage], cache: bool) -> Vec<HistoryMessage> {
    let mut needed = Vec::new();
    for (offset, message) in messages.iter().rev().enumerate() {
        let landing = cache && crate::WireMessage::layout(message).has_cacheable_block();
        if (landing || offset == 0 && message.role() != Role::System) && message.is_unloaded() {
            needed.push(message.clone());
        }
        if !cache || landing {
            break;
        }
    }
    needed
}

fn side_messages(mut messages: Vec<HistoryMessage>, question: &str) -> Vec<HistoryMessage> {
    let running = messages
        .last()
        .filter(|message| message.role() == Role::Assistant)
        .map(|message| {
            message
                .view()
                .content
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::ToolUse { id, .. } => {
                        Some(ContentBlock::tool_result(id, RUNNING_TOOL_RESULT, false))
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let text = ContentBlock::text(side_question_prompt(question));
    match messages.last_mut() {
        Some(message) if message.role() == Role::User => {
            let mut message = message.make_mut();
            if !message
                .content
                .iter()
                .all(|block| matches!(block, ContentBlock::ToolResult { .. }))
            {
                message.content.push(ContentBlock::text(PENDING_REQUEST));
            }
            message.content.push(text);
        }
        _ => messages.push(
            Message {
                role: Role::User,
                content: running.into_iter().chain([text]).collect(),
                output_config: None,
            }
            .into(),
        ),
    }
    messages
}

impl State {
    pub(super) async fn transcript(&self) -> Result<Vec<PromptMessage>> {
        if self.life.stopped() {
            return Err(NanocodeError::AgentStopped);
        }
        let snapshot = self.latest_boundary().await?;
        Ok(claude_transcript(&snapshot.conversation.packed_messages()))
    }

    pub(super) async fn context_budget(&self) -> Result<ContextBudget> {
        if self.life.stopped() {
            return Err(NanocodeError::AgentStopped);
        }
        let conversation = self.latest_boundary().await?.conversation;
        Ok(ContextBudget {
            window: self.context_window_tokens,
            trigger: (!conversation.auto_compaction_suppressed
                && self.session_context.settings.auto_compact != Some(false))
            .then(|| self.compaction_threshold()),
            estimated_input: conversation.active_context_tokens,
        })
    }

    pub(super) fn clear_side_view(&self) {
        self.keep_side_spare(self.side_view.set(None));
    }

    pub(super) fn publish_side_view(
        &self,
        pending: &super::history::History,
        assistant: Option<&HistoryMessage>,
    ) {
        let mut spares = self.side_spares.take().unwrap_or_default();
        let spare = spares.pop();
        self.side_spares.put(spares);
        let mut view = spare
            .and_then(|spare| Arc::try_unwrap(spare).ok())
            .unwrap_or_default();
        view.refill(pending);
        view.extend(assistant.cloned());
        assert_eq!(
            view.len(),
            pending.len() + usize::from(assistant.is_some()),
            "a side view holds the pending history and the answer"
        );
        self.keep_side_spare(self.side_view.set(Some(Arc::new(view))));
    }

    fn keep_side_spare(&self, previous: Arc<Option<Arc<super::history::History>>>) {
        if let Some(view) = Arc::try_unwrap(previous).ok().flatten() {
            let mut spares = self.side_spares.take().unwrap_or_default();
            spares.push(view);
            self.side_spares.put(spares);
        }
    }

    pub(super) fn publish_side_request(
        &self,
        template: &MessagesRequest,
        wire_profile: Option<&FrozenWireProfile>,
    ) {
        let published = self.side_request.read(|latest| {
            latest
                .as_ref()
                .is_some_and(|latest| latest.0 == *template && latest.1.as_ref() == wire_profile)
        });
        if !published {
            self.side_request
                .set(Some(Arc::new((template.clone(), wire_profile.cloned()))));
        }
        if self.folded_request.read(Option::is_some) {
            self.folded_request.set(None);
        }
    }

    fn side_template(&self) -> SideRequest {
        let latest = Option::clone(&self.side_request.get());
        if let Some(latest) = latest {
            return SideRequest::clone(&latest);
        }
        let template = self.request_template(self.speed(), EffortPin::Unpinned);
        let wire_profile = self
            .client
            .freeze_wire_profile(template.cache_control.is_some());
        (template, Some(wire_profile))
    }

    async fn side_transcript(&self) -> Result<Vec<HistoryMessage>> {
        let live = self
            .conversation
            .busy()
            .then(|| Option::clone(&self.side_view.get()));
        if let Some(Some(messages)) = live {
            return Ok(side_snapshot(&messages));
        }
        let conversation = self.latest_boundary().await?.conversation;
        let packed = conversation.with_summary(super::history::History::default());
        let mut messages = super::history::History::from(side_snapshot(&packed));
        if !conversation.summary.is_empty() {
            let end = messages.len();
            self.strip_stored_thinking(&mut messages, end, None).await?;
        }
        conversation.append_recovery_notices(&mut messages);
        Ok(messages.into_vec())
    }
}

impl State {
    fn prepare_side_messages(
        &self,
        transcript: Vec<HistoryMessage>,
        question: &str,
        template: &mut MessagesRequest,
        wire_profile: Option<&FrozenWireProfile>,
    ) -> Result<Vec<HistoryMessage>> {
        let breakpoint = template
            .cache_control
            .as_ref()
            .and_then(|_| crate::cache_tail(&transcript));
        let mut messages = side_messages(transcript, question);
        if let (Some(control), Some((message, block))) =
            (template.cache_control.clone(), breakpoint)
        {
            let subscription = wire_profile
                .map_or_else(
                    || self.client.wire_profile(),
                    crate::FrozenWireProfile::view,
                )
                .uses_subscription()
                && !crate::openai_responses::is_openai_model(&template.model);
            template
                .cache_system_prefix_for(&messages, subscription)
                .map_err(provider_error)?;
            template.cache_control = None;
            messages[message].make_mut().content[block]
                .set_cache_control(&control)
                .map_err(provider_error)?;
        }
        Ok(messages)
    }

    pub(super) async fn side_question(&self, question: String) -> Result<SideAnswer> {
        if self.life.stopped() {
            return Err(NanocodeError::AgentStopped);
        }
        let transcript = self.side_transcript().await?;
        let (mut template, wire_profile) = self.side_template();
        let stored_transcript = transcript.clone();
        let reads = side_reads(&transcript, template.cache_control.is_some());
        let loaded = self.load_stored(&reads).await?;
        let prepared =
            self.prepare_side_messages(transcript, &question, &mut template, wire_profile.as_ref());
        Self::unload_stored(loaded);
        let messages = prepared?;
        let render = super::SideRender {
            fallback: Default::default(),
            cache: self.wire_cache.fresh_empty(),
            elided_memo: Default::default(),
            cut_off: Default::default(),
            ticket: None,
        };
        let response = self
            .response(
                &messages,
                None,
                &Cancellation::default(),
                None,
                0,
                ResponseContext {
                    paid: None,
                    origin: self.host_context.clone(),
                    compaction: None,
                    force_text: false,
                    container: None,
                    previous_message_id: None,
                    template: Some(&template),
                    wire_profile: wire_profile.as_ref(),
                    effect: None,
                    journal: None,
                    threaded: false,
                    preempt: None,
                    scope: super::WireScope::Side(&render),
                    stored: Some(&stored_transcript),
                    main_cached_prefix: None,
                },
            )
            .await
            .map_err(|failure| failure.error)?
            .message;
        let text = response
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        if text.trim().is_empty() {
            return Err(provider_error(
                if response
                    .content
                    .iter()
                    .any(|block| matches!(block, ContentBlock::ToolUse { .. }))
                {
                    "the side question response called a tool instead of answering directly"
                } else {
                    "the side question response contained no text"
                },
            ));
        }
        Ok(SideAnswer::new(
            text,
            Some(super::turn_usage(&response.usage)),
        ))
    }
}
