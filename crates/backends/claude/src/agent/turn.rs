use super::*;
use serde_json::json;

pub(super) fn call_tool<'a>(
    state: &'a State,
    id: &'a str,
    name: &'a str,
    input: (Value, Option<nanocode_sync::SharedStr>),
    handler: &'a Handler,
    events: &'a AgentEventPublisher,
    control: (&'a Cursor, &'a Cancellation, Option<ClaudeToolReply>, bool),
) -> AgentFuture<'a, Result<ContentBlock>> {
    Box::pin(async move {
        let (cursor, cancel, recovered, cell) = control;
        let index = cursor.index;
        let (input, recorded) = input;
        let call = |arguments| event::ToolCall {
            call_id: id,
            tool: name,
            arguments,
            model_call_index: index,
            mcp_dispatch: false,
            parent_call_id: None,
        };
        // A recorded input's bytes already lie in the response record, so the event shares them
        // rather than encoding a second copy of a large call's arguments.
        let shared = recorded.as_ref().is_some_and(|recorded| {
            state.emit_shared(
                events,
                AgentEventKind::ToolCall,
                call(std::borrow::Cow::Owned(event::spliced_arguments())),
                recorded,
            )
        });
        if !shared {
            state.emit(
                events,
                AgentEventKind::ToolCall,
                call(std::borrow::Cow::Borrowed(&input)),
            );
        }
        let began = nanocode_platform::now();
        let mut started = StartedToolCall {
            state,
            events,
            id,
            name,
            began,
            open: true,
        };
        let mut invocation = state.invocation(id, events, cursor);
        invocation.recorded_input = recorded;

        let mut live = LiveNestedCalls {
            state,
            events,
            model_call_index: index,
            fallback_parent: id,
            open: Vec::new(),
            completed: HashSet::new(),
            unknown: Vec::new(),
        };
        let mut stopped = false;
        let mut agent_outputs = Vec::new();
        if recovered.is_none() {
            state
                .fact_intent(cursor.operation.as_deref(), id, cell)
                .await?;
        }
        let outcome = if let Some(reply) = recovered {
            Ok(reply)
        } else if matches!(name, "python" | "exec" | "wait") {
            let dispatch = name == "python"
                && state
                    .nested_tools
                    .as_ref()
                    .is_none_or(|has| has(nanocode_tools::MCP_DISPATCH_TOOL));
            let (sender, mut updates) = nanocode_sync::mpsc::unbounded_channel();
            let stopper = sender.clone();
            let mut invocation = invocation;
            let settled = Arc::default();
            invocation.progress = Some(ClaudeToolProgress(sender, Some(Arc::clone(&settled))));
            let mut call = handler(input, invocation);
            let outcome = loop {
                nanocode_sync::select! {
                    Some(update) = updates.recv() => live.publish(update),
                    outcome = &mut call => break Some(outcome),
                    () = cancel.cancelled() => {
                        if cancel.stopped() {
                            return Ok(ContentBlock::tool_result_content(
                                id,
                                ToolResultContent::Text(if dispatch {
                                    StartedToolCall::stopped_dispatch()
                                } else {
                                    StartedToolCall::session_stopped(nanocode_platform::elapsed(began))
                                }),
                                true,
                            ));
                        }
                        break None;
                    }
                }
            };
            while let Ok(update) = updates.try_recv() {
                live.publish(update);
            }
            match outcome {
                Some(outcome) => {
                    agent_outputs = settled.take().unwrap_or_default();
                    outcome
                }
                None => {
                    drop(call);
                    stopped = true;
                    let mut stopped_unknown = false;
                    let stop = state.stop_code_cells(&stopper);
                    drop(stopper);
                    let mut stop = std::pin::pin!(stop);
                    let mut partial = Vec::new();
                    let mut collect = |update: &ClaudeNestedToolUpdate| {
                        if let ClaudeNestedToolUpdate::Terminated { call_id, output } = update {
                            partial.push((call_id.clone(), output.clone()));
                        }
                    };
                    loop {
                        nanocode_sync::select! {
                            Some(update) = updates.recv() => {
                                stopped_unknown |= update.0.outcome_unknown();
                                collect(&update.0);
                                live.publish(update);
                            }
                            () = &mut stop => break,
                        }
                    }
                    while let Ok(update) = updates.try_recv() {
                        stopped_unknown |= update.0.outcome_unknown();
                        collect(&update.0);
                        live.publish(update);
                    }
                    stopped_unknown |= !live.open.is_empty();
                    let mut text = if dispatch {
                        StartedToolCall::stopped_dispatch()
                    } else if stopped_unknown {
                        StartedToolCall::STOPPED_UNKNOWN.to_owned()
                    } else {
                        StartedToolCall::STOPPED.to_owned()
                    };
                    let own = partial
                        .iter()
                        .position(|(origin, _)| origin == id)
                        .or_else(|| (name == "wait" && !partial.is_empty()).then_some(0));
                    if let Some(index) = own {
                        text.push_str(" Output before it stopped:\n");
                        text.push_str(&partial[index].1);
                    }
                    let reason = dispatch.then(|| text.clone());
                    let (content, is_error) = match state.abandoned_with_reason(id, reason).await? {
                        Some(ContentBlock::ToolResult {
                            content, is_error, ..
                        }) => (content, is_error.unwrap_or(false)),
                        _ => (ToolResultContent::Text(text), true),
                    };
                    Ok(ClaudeToolReply {
                        content,
                        is_error,
                        metadata: None,
                        structured_result: None,
                    })
                }
            }
        } else {
            handler(input, invocation).await
        };
        let (mut content, is_error, metadata, structured_result) = match outcome {
            Ok(reply) => (
                reply.content,
                reply.is_error,
                reply.metadata,
                reply.structured_result,
            ),
            Err(reason) if reason == ClaudeTools::HOST_INTERRUPTED => {
                live.settle_unknown();
                return Err(durable::recovery_error(
                    "Claude tool host execution interrupted",
                ));
            }
            Err(reason) => {
                live.settle_unknown();
                (ToolResultContent::Text(reason), true, None, None)
            }
        };
        let tool_duration_ns = u64::try_from(nanocode_platform::elapsed(began).as_nanos()).ok();
        images::prepare_tool_images(
            &mut content,
            crate::prompt::ImageResolution::of(&cursor.template.model),
            &state.images,
        )
        .await?;
        let structured_result = structured_result.filter(|value| {
            !matches!((&content, value), (ToolResultContent::Text(text), Value::String(value)) if text == value)
        });
        state
            .fact_result(
                id,
                &content,
                is_error,
                metadata.as_ref(),
                Some(name),
                tool_duration_ns,
                structured_result.as_ref(),
            )
            .await?;

        started.open = false;

        if matches!(name, "python" | "exec" | "wait")
            && let Some(code) = metadata
                .as_ref()
                .and_then(|value| value.get("_nanocode_code"))
            && let Some(calls) = code.get("calls").and_then(Value::as_array)
        {
            let parent = json!(code.get("origin_call_id"));
            for call in calls {
                if call
                    .get("call_id")
                    .and_then(Value::as_str)
                    .is_some_and(|call_id| live.completed.contains(call_id))
                {
                    continue;
                }
                state.publish_nested_receipt(events, index, call, &parent);
            }
        }

        if metadata
            .as_ref()
            .and_then(|value| value.get("_nanocode_code"))
            .is_some_and(|code| code.get("running").and_then(Value::as_bool) != Some(false))
        {
            live.release_running();
        }
        live.settle_unknown();
        if matches!(name, "python" | "exec" | "wait") {
            let mut calls = metadata
                .as_ref()
                .and_then(|value| value.get("_nanocode_code"))
                .and_then(|code| code.get("calls"))
                .and_then(Value::as_array)
                .map(|calls| {
                    calls
                        .iter()
                        .filter_map(nested_call_summary)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            calls.append(&mut live.unknown);
            if !calls.is_empty() {
                state.code_call_summaries.update(|summaries| {
                    summaries.insert(id.to_owned(), calls.clone());
                });
            }
        }
        let code_truncated = metadata
            .as_ref()
            .and_then(|value| value.get("_nanocode_code"))
            .and_then(|code| code.get("truncated"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if let Some(report) = &structured_result {
            agent_outputs.extend(AgentOutput::reported(name, report));
        }
        let result = event::ToolResult::new(
            event::Call {
                call_id: id,
                tool: name,
                status: if stopped {
                    "cancelled"
                } else if is_error {
                    "failed"
                } else {
                    "completed"
                },
                duration_ns: nanocode_platform::elapsed(began)
                    .as_nanos()
                    .min(u128::from(u64::MAX)) as u64,
            },
            &content,
            code_truncated,
            structured_result.as_ref(),
            metadata.as_ref(),
        );
        let payload = nanocode_agent_core::events::exact_raw_value(&event::InTurn {
            payload: result,
            turn_id: events.turn_id().unwrap_or(events.request_id()),
        });
        let code_tokens = state
            .tool_result_tokens
            .map_or(TOOL_RESULT_TOKEN_LIMIT, std::num::NonZeroU64::get);
        let (content, cut) = match tool_result_limit(
            name,
            code_tokens,
            state.session_context.settings.tool_output_max_chars,
        ) {
            None => (content, None),
            Some(limit) => bound_tool_result(content, limit),
        };
        if let Ok(raw) = payload {
            if cut.is_some() {
                agent_outputs.clear();
            }
            let payload = EventPayload::with_agent_outputs(raw, agent_outputs);
            let _ = events.publish_next(AgentEventKind::ToolResult, payload);
        }
        let content = match super::async_tools::result(
            state,
            (events, cursor),
            id,
            name,
            content,
            is_error,
            metadata.as_ref(),
        ) {
            Ok(block) => return Ok(block),
            Err(content) => content,
        };
        Ok(ContentBlock::ToolResult {
            tool_use_id: id.to_owned(),
            content,
            is_error: (is_error || name == "Bash").then_some(is_error),
            extra: std::collections::BTreeMap::new(),
        })
    })
}

#[derive(Serialize)]
struct Packed<'a> {
    messages: &'a [HistoryMessage],
    system: Option<&'a Arc<Value>>,
    tools: &'a [ClaudeToolSpec],
}

struct Utf16Counter(u64);

impl std::io::Write for Utf16Counter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 += utf16_units(buf) as u64;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(super) fn packed_tokens_with(
    model: &str,
    system: Option<&Arc<Value>>,
    tools: &[ClaudeToolSpec],
    messages: &[HistoryMessage],
    elision: ImageElision,
) -> u64 {
    let mut counter = Utf16Counter(0);
    serde_json::to_writer(
        &mut counter,
        &Packed {
            messages,
            system,
            tools,
        },
    )
    .expect("a packed context encodes");
    let elide_end = match elision {
        ImageElision::Off => 0,
        ImageElision::FinishedTurns => history::finished_turns_end(messages),
    };
    messages
        .iter()
        .enumerate()
        .fold(counter.0, |units, (index, message)| {
            adjust_media_units_eliding(model, units, message, index < elide_end)
        })
        .div_ceil(4)
}

pub(super) enum SummaryScope<'a> {
    Foreground {
        cursor: &'a Cursor,
        conversation: &'a Conversation,
        step: &'a str,
    },
    Prepared(&'a SideRender),
}

pub(super) struct SummaryRequest<'a> {
    pub(super) scope: SummaryScope<'a>,
    pub(super) cancel: &'a Cancellation,
    pub(super) template: MessagesRequest,
    pub(super) wire_profile: Option<&'a crate::FrozenWireProfile>,
    pub(super) origin: Option<Arc<str>>,
    pub(super) boundary: CompactionBoundary,
    pub(super) low_effort: bool,
    pub(super) focus: Option<&'a str>,
}

pub(super) struct Summarized {
    pub(super) response: crate::MessageResponse,
    pub(super) summary: String,
    pub(super) continued: String,
    pub(super) stripped_thinking: bool,
    pub(super) notices: Vec<String>,
}

pub(super) fn summarize_text<'a>(
    state: &'a State,
    mut request: SummaryRequest<'a>,
    messages: &'a mut history::History,
    usage: &'a mut CompactionUsage,
) -> AgentFuture<'a, Result<Summarized>> {
    Box::pin(async move {
        let mut notices = Vec::new();
        let mut request_only_tail = 1usize;
        if request.low_effort && request.template.effort_updates {
            messages.push(Message::effort(crate::Effort::Low).into());
            request_only_tail += 1;
        }
        let prompt = request.focus.map_or_else(
            || COMPACTION_INSTRUCTIONS.to_owned(),
            |text| format!("{COMPACTION_INSTRUCTIONS}\n\n{text}"),
        );
        let role = match messages.last() {
            Some(last)
                if last.role() == Role::System
                    && !last.is_effort_update()
                    && !crate::sim::mutated(crate::sim::Mutation::SummaryPromptMovesNotice) =>
            {
                Role::System
            }
            _ => Role::User,
        };
        messages.push(Message::text(role, prompt).into());
        let mut response = None;
        let mut stripped_thinking = false;
        let mut stripped_binding = false;
        let mut dropped_rounds = 0_u64;
        for force_text in [false, true] {
            let outcome = loop {
                let forced;
                let (scope, effect, container, previous_message_id) = match &request.scope {
                    SummaryScope::Foreground {
                        cursor,
                        conversation,
                        step,
                    } => {
                        let step = if force_text {
                            forced = format!("{step}-text");
                            forced.as_str()
                        } else {
                            step
                        };
                        usage.retry(state, request.cancel, conversation, cursor);
                        let effect = cursor.effect(state, step).map(|effect| {
                            let effect = if dropped_rounds == 0
                                || crate::sim::mutated(crate::sim::Mutation::ReuseRecoveryScope)
                            {
                                effect
                            } else {
                                effect.scoped(&format!("drop-{dropped_rounds}"))
                            };
                            match (stripped_thinking, stripped_binding) {
                                (true, true) => {
                                    effect.scoped("unsigned-thinking-no-thinking-binding")
                                }
                                (true, false) => effect.scoped("unsigned-thinking"),
                                (false, true) => effect.scoped("no-thinking-binding"),
                                (false, false) => effect,
                            }
                        });
                        (
                            WireScope::Main(None),
                            effect,
                            conversation.container.as_deref(),
                            conversation.previous_message_id.as_deref(),
                        )
                    }
                    SummaryScope::Prepared(side) => (WireScope::Side(side), None, None, None),
                };
                let stored_len = messages.len().saturating_sub(request_only_tail);
                let outcome = state
                    .response(
                        messages,
                        None,
                        request.cancel,
                        None,
                        0,
                        ResponseContext {
                            paid: Some(&mut usage.current),
                            origin: request.origin.clone(),
                            compaction: Some(request.boundary),
                            force_text,
                            container,
                            previous_message_id,
                            template: Some(&request.template),
                            wire_profile: request.wire_profile,
                            effect,
                            journal: None,
                            threaded: false,
                            preempt: None,
                            scope,
                            stored: Some(&messages[..stored_len]),
                        },
                    )
                    .await;
                match outcome {
                    Err(failure) if !stripped_thinking && unsigned_thinking(&failure.error) => {
                        history::strip_thinking(messages);
                        stripped_thinking = true;
                    }
                    Err(failure)
                        if !stripped_binding
                            && refused_thinking_binding(&failure.error)
                            && strip_thinking_binding(&mut request.template.thinking) =>
                    {
                        stripped_binding = true;
                    }
                    Err(failure)
                        if let SummaryScope::Foreground { cursor, .. } = &request.scope
                            && failure.recovery.is_none()
                            && request_too_large(&failure.error)
                            && !crate::sim::mutated(crate::sim::Mutation::SkipRecoveryTrim)
                            && history::trim_recovery_summary(messages, cursor) =>
                    {
                        dropped_rounds += 1;
                        nanocode_trace::warn!(
                            target: "nanocode_claude",
                            session_id = %state.session_id,
                            dropped_rounds,
                            "Recovery summary too large; omitting the oldest exchange"
                        );
                    }
                    outcome => break outcome.map_err(|failure| failure.error)?,
                }
            };
            if let Some(upgrade) = outcome.upgrade {
                notices.push(upgrade.notice);
            }
            let calls_tools = outcome
                .message
                .content
                .iter()
                .any(|block| matches!(block, ContentBlock::ToolUse { .. }));
            response = Some(outcome.message);
            if !calls_tools {
                break;
            }
        }
        let response = response.ok_or_else(|| provider_error("compaction made no request"))?;
        if response.stop_reason != Some(StopReason::EndTurn) || response.role != Role::Assistant {
            return Err(provider_error("compaction summary did not end normally"));
        }
        let summary = response
            .content
            .iter()
            .map(|block| match block {
                ContentBlock::Text { text, .. } => Ok(Some(text.as_str())),
                ContentBlock::Thinking { .. } | ContentBlock::RedactedThinking { .. } => Ok(None),
                _ => Err(provider_error("compaction returned a tool block")),
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join("");
        if summary.trim().is_empty() {
            return Err(provider_error("compaction returned empty summary"));
        }
        let continued = format!(
            "{COMPACT_TOOLS_OPEN}{}{COMPACT_TOOLS_CLOSE}\n{}",
            tools_used(messages),
            compact_summary(&summary)
        );
        Ok(Summarized {
            response,
            summary,
            continued,
            stripped_thinking,
            notices,
        })
    })
}

pub(super) fn summarize_locked<'a>(
    state: &'a State,
    context: &'a Conversation,
    cancel: &'a Cancellation,
    cursor: &'a Cursor,
    step: &'a str,
    usage: &'a mut CompactionUsage,
) -> AgentFuture<'a, Result<(Conversation, String, crate::MessageResponse)>> {
    Box::pin(async move {
        state.load_all(&[&context.messages]).await?;
        let mut messages = context.packed_messages();
        if messages.is_empty() {
            return Err(unsupported("Claude cannot compact empty history"));
        }
        let operation = cursor.operation.as_deref().unwrap_or_default();
        if let Some(facts) = state.facts()
            && facts.read(|fold| fold.template().is_none()).await?
        {
            state
                .sync_facts(
                    operation,
                    (&cursor.template, cursor.wire_profile.as_ref()),
                    (
                        context.container.as_deref(),
                        context.previous_message_id.as_deref(),
                    ),
                    &messages,
                    context,
                )
                .await?;
            state.pin_facts().await?;
        }
        if !crate::sim::mutated(crate::sim::Mutation::CompactionUnrendered) {
            state.render_round(operation, &messages).await?;
        }
        let outcome = state
            .lifecycle(
                cursor,
                cancel,
                &format!("{step}-pre"),
                crate::ClaudeLifecycleEvent::PreCompact {
                    trigger: "auto".into(),
                    custom_instructions: String::new(),
                },
            )
            .await?;
        precompact_admits(&outcome)?;

        let split_round = context.pending_continuation || images::unread_tool_image(&messages);
        let mut retained = if split_round {
            let start = unfinished_server_turn_start(&messages)
                .or_else(|| current_server_turn_start(&messages))
                .or_else(|| {
                    messages
                        .iter()
                        .rposition(|message| message.role() == Role::Assistant)
                })
                .unwrap_or(messages.len());
            messages.vec_mut().split_off(start)
        } else {
            Vec::new()
        };
        let retained_count = retained.len();
        let mut template = cursor.template.clone();
        template.effort_updates = false;
        match recovery_thinking(&template.model) {
            RecoveryThinking::Disabled => {
                template.thinking = Some(json!({"type":"disabled"}));
                template.output_config = None;
            }
            RecoveryThinking::AdaptiveLow => {
                template.thinking = Some(json!({
                    "type":"adaptive",
                    "block_binding":{"prefix_mismatch_behavior":"drop_block"},
                }));
                template.output_config = Some(crate::OutputConfig {
                    effort: Some(crate::Effort::Low),
                    format: None,
                });
            }
            RecoveryThinking::BetweenTools => {
                template.thinking = Some(json!({"type":"between_tools"}));
                template.output_config = Some(crate::OutputConfig {
                    effort: Some(crate::Effort::Low),
                    format: None,
                });
            }
        }
        let plain = state.summary_refused.load(Ordering::SeqCst);
        if plain {
            plain_summaries(&mut messages);
            plain_summaries(&mut retained);
        }
        history::media_placeholders(&mut messages);
        let Summarized {
            response,
            summary,
            mut continued,
            stripped_thinking,
            notices,
        } = summarize_text(
            state,
            SummaryRequest {
                scope: SummaryScope::Foreground {
                    cursor,
                    conversation: context,
                    step,
                },
                cancel,
                template,
                wire_profile: cursor.wire_profile.as_ref(),
                origin: cursor.host_context(state),
                boundary: if split_round {
                    CompactionBoundary::BeforeInstructions
                } else {
                    CompactionBoundary::BeforeReply
                },
                low_effort: false,
                focus: None,
            },
            &mut messages,
            usage,
        )
        .await?;
        if stripped_thinking {
            let mut held = history::History::from(retained);
            history::strip_thinking(&mut held);
            retained = held.into_vec();
        }
        continued.push('\n');
        continued.push_str(COMPACT_RESUME);
        if !retained.is_empty() {
            continued.push_str("\n\n");
            continued.push_str(COMPACT_KEPT);
        }

        drop(messages);
        let mut next = context.clone();
        state.unlatch(&mut next, &retained);
        State::hook_context(&mut next, &outcome);
        next.recovery_notices
            .drain(..context.recovery_notices.len());
        next.recovery_notices.extend(notices);
        let mut replaced = std::mem::replace(&mut next.messages, retained.into());
        if state.archives_compacted() {
            if plain {
                plain_summaries(&mut replaced);
            }
            if stripped_thinking {
                history::strip_thinking(&mut replaced);
            }
            let dropped = replaced.len().saturating_sub(retained_count);
            next.compacted.extend(
                replaced
                    .into_iter()
                    .take(dropped)
                    .filter(|message| !summary_message(message)),
            );
        } else {
            next.admitted_tool_ids = next.admitted_tool_ids.listed(&next.messages);
        }
        next.previous_message_id = Some(response.id.clone());
        next.summary = continued;
        next.context_step = 0;
        next.rapid_compactions = match next.rounds_since_compaction < 3 {
            true if !crate::sim::mutated(crate::sim::Mutation::RecoveryForgetsRapid) => {
                next.rapid_compactions.saturating_add(1)
            }
            _ => 1,
        };
        next.rounds_since_compaction = 0;
        next.auto_compaction_suppressed = true;
        Ok((next, summary, response))
    })
}

pub(super) fn precompact_admits(outcome: &crate::ClaudeLifecycleOutcome) -> Result<()> {
    match &outcome.decision {
        crate::ClaudeLifecycleDecision::Block(reason)
        | crate::ClaudeLifecycleDecision::Stop(reason) => Err(unsupported(&format!(
            "PreCompact hook blocked compaction: {reason}"
        ))),
        crate::ClaudeLifecycleDecision::Continue => Ok(()),
    }
}

pub(super) fn carry_steers<'a>(
    state: &'a State,
    turn: &'a mut TurnSteering,
    policy: &'a dyn ClaudeExecutionPolicy,
    operation: &'a str,
    carried: &'a [(String, Prompt)],
) -> AgentFuture<'a, Result<()>> {
    Box::pin(async move {
        if carried.is_empty() {
            return Ok(());
        }
        let mut frozen = Vec::with_capacity(carried.len());
        let mut steers = Vec::with_capacity(carried.len());
        for (id, prompt) in carried {
            let input_json = serde_json::to_string(prompt).map_err(provider_error)?;
            let prompt = crate::prompt::freeze(prompt.clone(), turn.images, &state.images).await?;
            let journaled = serde_json::to_string(&prompt).map_err(provider_error)?;
            steers.push((id.clone(), input_json, journaled));
            frozen.push(prompt);
        }
        let accepted = policy
            .carry_steers(operation.to_owned(), steers.clone())
            .await?;
        assert_eq!(
            accepted.len(),
            carried.len(),
            "the store answers every carried steer"
        );
        let turn_id = turn
            .events
            .turn_id()
            .unwrap_or(turn.events.request_id())
            .to_owned();
        for (((id, input_json, _), prompt), accepted) in
            steers.into_iter().zip(frozen).zip(accepted)
        {
            let Some((index, after)) = accepted else {
                continue;
            };
            turn.next_index = turn.next_index.max(index);
            turn.receipts.insert(id.clone(), (input_json, false));
            State::publish(
                &turn.events,
                AgentEventKind::InputAccepted,
                &event::InputAccepted {
                    session_id: &state.session_id,
                    turn_id: &turn_id,
                    item_id: format!("{turn_id}:steer:{id}"),
                    kind: "steer",
                    request_id: Some(&id),
                    input: &prompt.instruction,
                },
            );
            turn.pending.push_back(PendingSteer {
                prompt,
                message_id: Some(id),
                index,
                after,
                boundary: None,
                durable: true,
                cuts: false,
            });
        }
        Ok(())
    })
}

pub(super) fn accept_steer<'a>(
    state: &'a State,
    turn: &'a mut TurnSteering,
    id: Option<String>,
    prompt: Prompt,
) -> AgentFuture<'a, Result<bool>> {
    Box::pin(async move {
        if id.as_ref().is_some_and(|id| id.is_empty()) {
            return Err(NanocodeError::InvalidRequest(
                "steer identity must not be empty".into(),
            ));
        }
        let input_json = serde_json::to_string(&prompt).map_err(provider_error)?;
        if state.policy.is_none()
            && let Some(id) = &id
            && let Some((input, withdrawn)) = turn.receipts.get(id)
        {
            if input != &input_json {
                return Err(NanocodeError::InvalidRequest(format!(
                    "steering message `{id}` already has different input"
                )));
            }
            if *withdrawn {
                return Err(NanocodeError::InvalidRequest(format!(
                    "steering message `{id}` was withdrawn"
                )));
            }
            return Ok(false);
        }
        if !turn.accepting {
            return Err(NanocodeError::TurnNotSteerable);
        }
        let frozen = crate::prompt::freeze(prompt, turn.images, &state.images).await?;
        let local_index = || {
            turn.next_index
                .checked_add(1)
                .ok_or_else(|| unsupported("Claude steer counter exhausted"))
        };
        let (index, durable) = if let (Some(policy), Some(operation)) =
            (&state.policy, &turn.operation)
            && policy.supports_steering()
        {
            let journaled = serde_json::to_string(&frozen).map_err(provider_error)?;
            let Some(index) = policy
                .accept_steer(
                    operation.clone(),
                    id.clone(),
                    turn.model_call_index,
                    input_json.clone(),
                    journaled,
                )
                .await?
            else {
                return Ok(false);
            };
            (index, true)
        } else {
            if state.policy.is_some() && id.is_some() {
                return Err(NanocodeError::InvalidRequest(
                    "Claude execution policy does not support identified steering receipts".into(),
                ));
            }
            (local_index()?, false)
        };
        turn.next_index = index;
        if let Some(id) = &id {
            turn.receipts.insert(id.clone(), (input_json, false));
        }
        let turn_id = turn
            .events
            .turn_id()
            .unwrap_or(turn.events.request_id())
            .to_owned();
        let item = id
            .clone()
            .unwrap_or_else(|| nanocode_platform::uuid_v7().to_string());
        State::publish(
            &turn.events,
            AgentEventKind::InputAccepted,
            &event::InputAccepted {
                session_id: &state.session_id,
                turn_id: &turn_id,
                item_id: format!("{turn_id}:steer:{item}"),
                kind: "steer",
                request_id: id.as_deref(),
                input: &frozen.instruction,
            },
        );
        turn.pending.push_back(PendingSteer {
            prompt: frozen,
            message_id: id,
            index,
            after: turn.model_call_index,
            boundary: None,
            durable,
            cuts: false,
        });
        turn.preempt
            .send_modify(|generation| *generation = generation.wrapping_add(1));
        Ok(true)
    })
}
