use super::*;
use nanocode_agent_core::{
    ServiceTier,
    events::{StreamStart, WithheldToolInput},
};
use nanocode_types::events::{ModelCallBilling, ModelCallCost};
use serde_json::json;

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn emit_model_call_completed(
    state: &State,
    events: Option<&AgentEventPublisher>,
    index: u32,
    started: nanocode_platform::Instant,
    requested_model: &str,
    response: &crate::MessageResponse,
    attempt: u32,
    first_event: u64,
    first_output: Option<u64>,
    dispatch: Option<u64>,
    mut timing: telemetry::CallTiming,
    thread: Option<ThreadMode>,
    hedge: HedgeOutcome,
    speed: Option<crate::Speed>,
    outgoing: &[HistoryMessage],
) {
    let Some(events) = events else { return };
    let tool_results = intact_tool_results(outgoing);
    let duration_ns =
        u64::try_from(nanocode_platform::elapsed(started).as_nanos()).unwrap_or(u64::MAX);
    timing.total_ns = duration_ns;
    telemetry::record_model_response(
        &nanocode_trace::Span::current(),
        response,
        &telemetry::ModelCallTiming {
            attempt,
            first_event_ns: first_event,
            first_output_ns: first_output,
            dispatch_ns: dispatch,
        },
    );
    let reported = response
        .usage
        .cost
        .filter(|_| !crate::sim::mutated(crate::sim::Mutation::ReportedCallPriceIgnored));
    let cost = match (reported, &response.usage.estimated_cost) {
        (Some(amount), _) => ModelCallCost::ReportedByProvider(amount.nano_usd()),
        (None, Some(estimate)) => ModelCallCost::EstimatedFromUsage(estimate.amount().nano_usd()),
        (None, None) => ModelCallCost::Unpriced,
    };
    state.emit(
        events,
        AgentEventKind::ModelCallCompleted,
        event::ModelCallCompleted {
            call_index: index.saturating_add(1),
            model: requested_model,
            reported_model: (!response.model.trim().is_empty()).then_some(response.model.trim()),
            response_id: &response.id,
            attempt,
            connection_generation: 0,
            status: response.stop_reason.unwrap_or(StopReason::Unknown),
            duration_ns,
            time_to_first_event_ns: first_event,
            time_to_first_output_ns: first_output,
            time_to_dispatch_ns: dispatch,
            tool_calls: response
                .content
                .iter()
                .filter(|block| matches!(block, ContentBlock::ToolUse { .. }))
                .count(),
            usage: event::ModelCallUsage::from(&response.usage),
            billing: (!timing.replayed).then(|| ModelCallBilling {
                service_tier: ServiceTier::from_fast_mode(response.usage.served_fast(speed)),
                cost,
            }),
            speed: match speed {
                Some(crate::Speed::Fast) => "fast",
                Some(crate::Speed::Standard) | None => "standard",
            },
            timing,
            message_thread: thread.map(|mode| event::MessageThread {
                mode: mode.as_str(),
                create_reason: mode.create_reason().map(CreateReason::as_str),
            }),
            hedge,
            tool_results: &tool_results,
        },
    );
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn process_stream_event(
    state: &State,
    events: Option<&AgentEventPublisher>,
    index: u32,
    started: nanocode_platform::Instant,
    next: Option<std::result::Result<StreamEvent, ClaudeError>>,
    pipeline: &mut telemetry::CallPipeline,
    first_event: &mut Option<u64>,
    first_output: &mut Option<u64>,
    response_completed_ns: &mut Option<u64>,
    recovery: &mut Option<ServerRecovery>,
    shown: &mut Option<String>,
    message_id: &mut Option<String>,
    reasoning_started: &mut bool,
    thinking_item: &mut Option<(usize, String)>,
    tool_blocks: &mut HashMap<usize, (String, String)>,
    withheld_input: &mut WithheldToolInput,
    accumulator: &mut Option<MessageAccumulator>,
) -> Option<std::result::Result<crate::MessageResponse, ClaudeError>> {
    let event = match next {
        Some(Ok(event)) => event,
        Some(Err(error)) => return Some(Err(error)),
        None => return Some(Err(ClaudeError::IncompleteStream)),
    };
    let elapsed_ns =
        || u64::try_from(nanocode_platform::elapsed(started).as_nanos()).unwrap_or(u64::MAX);
    pipeline.event_count = pipeline.event_count.saturating_add(1);
    let start = StreamStart {
        model_call_index: index.saturating_add(1),
    };
    if first_event.is_none() {
        *first_event = Some(elapsed_ns());
        if let Some(events) = events {
            state.emit(events, AgentEventKind::ModelResponseStarted, start);
        }
    }
    if !*reasoning_started
        && let StreamEvent::ContentBlockStart {
            content_block: ContentBlock::Thinking { .. } | ContentBlock::RedactedThinking { .. },
            ..
        } = &event
        && let Some(events) = events
    {
        *reasoning_started = true;
        state.emit(events, AgentEventKind::ReasoningStarted, start);
    }
    if let Some(recovery) = recovery.as_mut() {
        recovery.observe(&event);
    }
    if let StreamEvent::MessageStart { message } = &event {
        let displayed =
            events.is_some() || crate::sim::mutated(crate::sim::Mutation::SummaryKeepsCutId);
        *message_id = Some(match displayed {
            true => shown.get_or_insert_with(|| message.id.clone()).clone(),
            false => message.id.clone(),
        });
    }
    if let StreamEvent::ContentBlockStart {
        index: block,
        content_block: ContentBlock::ToolUse { id, name, .. },
    } = &event
    {
        tool_blocks.insert(*block, (id.clone(), name.clone()));
    }
    if !state.tool_input_deltas
        && let StreamEvent::ContentBlockDelta {
            index: block,
            delta: ContentDelta::InputJsonDelta { .. },
        } = &event
        && let Some((id, name)) = tool_blocks.get(block)
        && let Some(events) = events
        && !crate::sim::mutated(crate::sim::Mutation::WithheldInputSilent)
    {
        let _ = withheld_input.signal(events, index.saturating_add(1), id, name);
    }
    if let StreamEvent::ContentBlockStop { index: block } = &event
        && let Some(events) = events
        && accumulator
            .as_ref()
            .is_some_and(|message| message.has_text(*block))
    {
        state.emit(
            events,
            AgentEventKind::AssistantTextBlockEnd,
            nanocode_agent_core::events::AssistantTextBlockEnd {
                model_call_index: index.saturating_add(1),
                item_id: message_id.clone(),
                phase: None,
            },
        );
    }
    let delta = match &event {
        StreamEvent::ContentBlockStart {
            index: block,
            content_block: ContentBlock::Thinking { thinking, .. },
        } if !thinking.is_empty() => {
            Some((AgentEventKind::ReasoningSummaryDelta, *block, thinking))
        }
        StreamEvent::ContentBlockStart {
            index: block,
            content_block: ContentBlock::Text { text, .. },
        }
        | StreamEvent::ContentBlockDelta {
            index: block,
            delta: ContentDelta::TextDelta { text },
        } if !text.is_empty() => Some((AgentEventKind::AssistantDelta, *block, text)),
        StreamEvent::ContentBlockDelta {
            index: block,
            delta: ContentDelta::ThinkingDelta { thinking },
        } if !thinking.is_empty() => {
            Some((AgentEventKind::ReasoningSummaryDelta, *block, thinking))
        }
        StreamEvent::ContentBlockDelta {
            index: block,
            delta: ContentDelta::InputJsonDelta { partial_json },
        } if state.tool_input_deltas
            && !partial_json.is_empty()
            && tool_blocks.contains_key(block) =>
        {
            Some((AgentEventKind::ToolInputDelta, *block, partial_json))
        }
        _ => None,
    };
    if let Some((kind, block, text)) = delta {
        let model_elapsed_ns = elapsed_ns();
        first_output.get_or_insert(model_elapsed_ns);
        if let Some(events) = events {
            if kind == AgentEventKind::ReasoningSummaryDelta
                && let Some(id) = message_id.as_ref()
                && thinking_item
                    .as_ref()
                    .is_none_or(|(cached, _)| *cached != block)
            {
                *thinking_item = Some((block, format!("{id}:thinking:{block}")));
            }
            let tool = (kind == AgentEventKind::ToolInputDelta)
                .then(|| tool_blocks.get(&block))
                .flatten();
            let item_id = match (kind, thinking_item.as_ref()) {
                (AgentEventKind::ToolInputDelta, _) => None,
                (AgentEventKind::ReasoningSummaryDelta, Some((_, item))) => Some(item.as_str()),
                _ => message_id.as_deref(),
            };
            let emit_started = nanocode_platform::now();
            let _ = events.emit_text_delta(
                kind,
                TextDeltaRef {
                    model_call_index: index.saturating_add(1),
                    item_id: item_id.map(std::borrow::Cow::Borrowed),
                    call_id: tool.map(|(id, _)| std::borrow::Cow::Borrowed(id.as_str())),
                    tool: tool.map(|(_, name)| std::borrow::Cow::Borrowed(name.as_str())),
                    phase: None,
                    text: std::borrow::Cow::Borrowed(text),
                    model_elapsed_ns: Some(model_elapsed_ns),
                },
                None,
            );
            pipeline.display_delta_emit_ns = pipeline
                .display_delta_emit_ns
                .saturating_add(telemetry::elapsed_ns(emit_started));
            pipeline.display_delta_count = pipeline.display_delta_count.saturating_add(1);
            pipeline.display_delta_bytes = pipeline
                .display_delta_bytes
                .saturating_add(u64::try_from(text.len()).unwrap_or(u64::MAX));
        }
    }
    let pushed = match accumulator.as_mut() {
        Some(accumulator) => accumulator.push(event),
        None => MessageAccumulator::new(event).map(|started| {
            *accumulator = Some(started);
            false
        }),
    };
    match pushed {
        Err(error) => Some(Err(error)),
        Ok(true) => {
            *response_completed_ns = Some(elapsed_ns());
            let collect_started = nanocode_platform::now();
            let collected = accumulator.take().map_or(
                Err(ClaudeError::IncompleteStream),
                MessageAccumulator::finish,
            );
            pipeline.collect_ns = telemetry::elapsed_ns(collect_started);
            Some(collected)
        }
        Ok(false) => None,
    }
}

fn cut_off(
    state: &State,
    scope: WireScope<'_>,
    request: &MessagesRequest,
    started: Option<&MessageAccumulator>,
) {
    let WireScope::Side(side) = scope else {
        return;
    };
    if crate::sim::mutated(crate::sim::Mutation::SummaryCutOffExact) {
        return;
    }
    let mut usage = started.map_or_else(Usage::default, |started| started.usage().clone());
    usage.estimated_cost =
        state.estimate_cost_as(Some(request), &usage, scope.fallback_model().as_deref());
    side.cut_off
        .update(|cut| add_usage(cut.get_or_insert_with(Usage::default), &usage));
}

pub(super) fn request_response<'a>(
    state: &'a State,
    messages: &'a [HistoryMessage],
    tools: Option<Vec<ClaudeToolSpec>>,
    cancel: &'a Cancellation,
    events: Option<&'a AgentEventPublisher>,
    index: u32,
    mut context: ResponseContext<'a>,
) -> AgentFuture<'a, std::result::Result<ResponseOutcome, ResponseFailure>> {
    Box::pin(async move {
        let started = nanocode_platform::now();
        let elapsed_ns =
            || u64::try_from(nanocode_platform::elapsed(started).as_nanos()).unwrap_or(u64::MAX);
        let completed = |request: &MessagesRequest,
                         response: &mut crate::MessageResponse,
                         attempt: u32,
                         first_event: u64,
                         first_output: Option<u64>,
                         dispatch: Option<u64>,
                         timing: telemetry::CallTiming,
                         thread: Option<ThreadMode>,
                         hedge: HedgeOutcome,
                         speed: Option<crate::Speed>,
                         outgoing: &[HistoryMessage]| {
            state.price_response(
                Some(request),
                &mut response.usage,
                hedge,
                (!response.model.trim().is_empty()).then_some(response.model.trim()),
            );
            emit_model_call_completed(
                state,
                events,
                index,
                started,
                &request.model,
                response,
                attempt,
                first_event,
                first_output,
                dispatch,
                timing,
                thread,
                hedge,
                speed,
                outgoing,
            );
        };
        let cache_key = if crate::sim::mutated(crate::sim::Mutation::OpenAiForkChangesCacheKey)
            || state.conversation_id.is_empty()
        {
            state.session_id.as_str()
        } else {
            state.conversation_id.as_str()
        };
        let client = state
            .client
            .restore_wire_profile(context.wire_profile)
            .for_session(&state.session_id)
            .with_prompt_cache_key(cache_key);
        let mut request = context
            .template
            .cloned()
            .unwrap_or_else(|| state.request_template(state.speed(), EffortPin::Unpinned));
        if let Some(tools) = tools {
            request.tools = tools;
        }
        let compacting = context.compaction.is_some();
        let mut recovery = (!compacting
            && request
                .tools
                .iter()
                .any(|tool| matches!(tool, ClaudeToolSpec::Server(_))))
        .then(ServerRecovery::default);

        let mut suffix: Vec<HistoryMessage> = Vec::new();
        request.container = context.container.map(str::to_owned);
        if request.diagnostics.is_some() {
            request.diagnostics = Some(json!({"previous_message_id":context.previous_message_id}));
        }
        request.tool_choice = context.force_text.then(|| json!({"type":"none"}));

        let policy = state.render_policy();
        let main = matches!(context.scope, WireScope::Main(_));
        let apart = compacting && !main;
        let main_cache_messages = if main && !compacting {
            policy.main_cache_messages(&request, context.main_cached_prefix)
        } else {
            None
        };
        let (cache, memo_store) = match context.scope {
            WireScope::Main(_) => (&state.wire_cache, &state.elided_memo),
            WireScope::Side(side) => (&side.cache, &side.elided_memo),
        };
        let stored = if crate::sim::mutated(crate::sim::Mutation::ImageElisionIncludesRequestOnly) {
            messages
        } else {
            context.stored.unwrap_or(messages)
        };
        let elision_active = policy.image_elision == ImageElision::FinishedTurns
            || crate::sim::mutated(crate::sim::Mutation::ImageElisionOffStillElides);
        let elided_memo = if elision_active {
            let memo = memo_store.get();
            if !memo.is_empty() {
                let hits = stored
                    .iter()
                    .filter(|msg| memo.contains_key(&msg.wire()))
                    .count();
                if hits < memo.len() {
                    let live: HashSet<u64> = stored.iter().map(HistoryMessage::wire).collect();
                    memo_store.update(|map| {
                        map.retain(|id, _| live.contains(id));
                    });
                    Some(memo_store.get())
                } else {
                    Some(memo)
                }
            } else {
                Some(memo)
            }
        } else {
            None
        };
        let elision = if elision_active {
            let need_load =
                images::plan_elision_loads(policy.image_elision, stored, elided_memo.as_deref());
            let loaded = if need_load.is_empty() {
                Vec::new()
            } else {
                state.load_stored(&need_load).await?
            };
            crate::sim::record_elision_plan_loads(loaded.len() as u64);
            let plan =
                images::plan_stored_elision(policy.image_elision, stored, elided_memo.as_deref());
            State::unload_stored(loaded);
            plan
        } else {
            images::StoredElision::default()
        };

        let cleared = state
            .wire_cleared(
                messages,
                context.scope,
                &suffix,
                request.effort_updates,
                request.cache_control.as_ref(),
                &elision,
                main_cache_messages,
            )
            .await?;
        let blob_sizes = images::stored_sizes(&state.images, &cleared.sent).await?;
        let window = request_images(&request.model, state.context_window_tokens);
        let render = Render {
            images: if client.first_party()
                && !crate::sim::mutated(crate::sim::Mutation::ApiImageBudgetIgnored)
            {
                window.on_claude_api()
            } else {
                window
            },
            cache,
            profile: client.wire_profile(),
            blob_sizes: Some(&blob_sizes),
            elided_memo: Some(memo_store),
        };
        let prefix = context.compaction.map_or(Prefix::Live, Prefix::Compaction);
        let wire_loaded = state
            .load_for_elision_wire(
                &cleared,
                stored,
                &elision,
                elided_memo.as_deref(),
                request.cache_control.is_some(),
            )
            .await?;
        crate::sim::record_elision_wire_loads(wire_loaded.len() as u64);
        let rendered = render.prepare(
            &mut request,
            cleared,
            prefix,
            stored,
            &elision,
            elided_memo.as_deref(),
        );
        State::unload_stored(wire_loaded);
        let (mut sent, mut imaged) = rendered?;
        let mut wire = render
            .request_body(
                state,
                &client,
                &request,
                &sent,
                Some(sent.sent.wire_stamp()),
            )
            .await?;
        match context.scope {
            WireScope::Main(_) => state.sync_wire_lineage(&sent),
            WireScope::Side(side) => side.share_wire(),
        }
        if events.is_some() {
            telemetry::record_prompt(
                &nanocode_trace::Span::current(),
                &request,
                &sent,
                client.wire_profile(),
                cache,
            );
        }
        if cancel.is_cancelled() && context.effect.is_none() {
            return Err(NanocodeError::TurnCancelled.into());
        }
        let needs_upgrade = state.code_only && !durable::is_code_only_catalog(&request.tools);

        let mut journal = context.journal;
        let mut preempt = context.preempt;
        let admitted = match &context.effect {
            Some(effect) => {
                let writes = journal
                    .as_deref_mut()
                    .map(Journal::take)
                    .unwrap_or_default();
                let advanced = writes
                    .iter()
                    .any(|write| matches!(write, crate::execution::JournalWrite::Advance(_)));
                let admitted = effect.begin_model(&wire, writes).await?;
                if advanced {
                    state.persistence_ready.notify_waiters();
                }
                admitted
            }
            None => Step::Execute,
        };
        let upgrade = match admitted {
            Step::Interrupted => {
                return Err(durable::recovery_error(
                    "model step was admitted with an interrupted tool outcome",
                )
                .into());
            }
            Step::Replay(mut value) if value.get("refused").is_some() => {
                return Err(durable::replay_refusal(value["refused"].take())?.into());
            }
            Step::Replay(value) if value.get("code_only_tools").is_some() => Some(
                serde_json::from_value::<durable::CodeOnlyUpgrade>(value)
                    .map_err(durable::recovery_error)?,
            ),
            Step::Replay(value) => {
                let mut response: crate::MessageResponse =
                    serde_json::from_value(value).map_err(durable::recovery_error)?;
                if let Some(paid) = context.paid.as_deref_mut() {
                    add_usage(paid, &response.usage);
                }
                completed(
                    &request,
                    &mut response,
                    0,
                    0,
                    None,
                    None,
                    telemetry::CallTiming {
                        replayed: true,
                        ..telemetry::CallTiming::default()
                    },
                    None,
                    HedgeOutcome::Unneeded,
                    None,
                    &sent,
                );
                return Ok(ResponseOutcome {
                    message: response,
                    record: None,
                    upgrade: None,
                    replayed: true,
                    duration_ns: None,
                    attempt: None,
                    time_to_first_event_ns: None,
                    time_to_first_output_ns: None,
                });
            }
            Step::Execute if needs_upgrade => {
                let upgrade = durable::CodeOnlyUpgrade::new(state.code_only_tools(), compacting);
                if let Some(effect) = &context.effect {
                    effect
                        .complete(serde_json::to_value(&upgrade).map_err(provider_error)?)
                        .await?;
                }
                Some(upgrade)
            }
            Step::Execute => None,
        };

        let replacement_effect = upgrade.as_ref().and_then(|_| {
            context
                .effect
                .as_ref()
                .map(|effect| effect.scoped("code-only"))
        });
        let active_effect = replacement_effect.as_ref().or(context.effect.as_ref());
        if let Some(upgrade) = &upgrade {
            request.tools = upgrade.code_only_tools.clone();
            suffix.push(Message::text(Role::User, &upgrade.notice).into());
            let upgrade_combined;
            let (upgrade_stored, upgrade_elision) =
                if crate::sim::mutated(crate::sim::Mutation::ImageElisionIncludesRequestOnly) {
                    upgrade_combined = messages.iter().chain(&suffix).cloned().collect::<Vec<_>>();
                    let plan = images::plan_stored_elision(
                        policy.image_elision,
                        &upgrade_combined,
                        elided_memo.as_deref(),
                    );
                    (upgrade_combined.as_slice(), plan)
                } else {
                    (stored, elision.clone())
                };
            let cleared = state
                .wire_cleared(
                    messages,
                    context.scope.without_stamp(),
                    &suffix,
                    request.effort_updates,
                    request.cache_control.as_ref(),
                    &upgrade_elision,
                    None,
                )
                .await?;
            let wire_loaded = state
                .load_for_elision_wire(
                    &cleared,
                    upgrade_stored,
                    &upgrade_elision,
                    elided_memo.as_deref(),
                    request.cache_control.is_some(),
                )
                .await?;
            let rendered = render.prepare(
                &mut request,
                cleared,
                Prefix::Upgrade,
                upgrade_stored,
                &upgrade_elision,
                elided_memo.as_deref(),
            );
            State::unload_stored(wire_loaded);
            (sent, imaged) = rendered?;
            wire = render
                .request_body(
                    state,
                    &client,
                    &request,
                    &sent,
                    Some(sent.sent.wire_stamp()),
                )
                .await?;
            if main {
                state.sync_wire_lineage(&sent);
            }

            recovery = Some(ServerRecovery {
                retirement_notice: Some(upgrade.notice.clone()),
                ..ServerRecovery::default()
            });
            if let Some(effect) = &replacement_effect
                && let Step::Replay(value) = effect.begin_model(&wire, Vec::new()).await?
            {
                let mut response: crate::MessageResponse =
                    serde_json::from_value(value).map_err(durable::recovery_error)?;
                if let Some(paid) = context.paid.as_deref_mut() {
                    add_usage(paid, &response.usage);
                }
                completed(
                    &request,
                    &mut response,
                    0,
                    0,
                    None,
                    None,
                    telemetry::CallTiming {
                        replayed: true,
                        ..telemetry::CallTiming::default()
                    },
                    None,
                    HedgeOutcome::Unneeded,
                    None,
                    &sent,
                );
                return Ok(ResponseOutcome {
                    message: response,
                    record: None,
                    upgrade: Some(upgrade.clone()),
                    replayed: true,
                    duration_ns: None,
                    attempt: None,
                    time_to_first_event_ns: None,
                    time_to_first_output_ns: None,
                });
            }
        }

        if !context.force_text
            && state.is_execution_denied()
            && request
                .tools
                .iter()
                .any(|tool| matches!(tool, ClaudeToolSpec::Server(_)))
        {
            return Err(NanocodeError::InvalidRequest(
                "transient no-exec fork cannot send server-executed tools".into(),
            )
            .into());
        }
        let inlined = match imaged {
            true => images::inline_images(&state.images, &sent).await?,
            false => None,
        };
        if let Some(inlined) = &inlined {
            wire = render
                .request_body(state, &client, &request, inlined, None)
                .await?;
        }
        if crate::sim::request_bodies_verified() {
            let outgoing = inlined.as_deref().unwrap_or(&sent);
            let assembled = render
                .request_body(state, &client, &request, outgoing, None)
                .await?
                .resolved()
                .await
                .map_err(provider_error)?;
            let written = wire.resolved().await.map_err(provider_error)?;
            if written.body() != assembled.body() {
                return Err(provider_error(
                    "a planned request body differs from the assembled bytes",
                )
                .into());
            }
            if written.durable_input().map_err(provider_error)?.get()
                != assembled.durable_input().map_err(provider_error)?.get()
            {
                return Err(provider_error(
                    "a planned request body durable input differs from the assembled input",
                )
                .into());
            }
            if written.wire_digests() != assembled.wire_digests() {
                return Err(provider_error(
                    "a planned request body digests differ from the assembled digests",
                )
                .into());
            }
        }
        if crate::sim::mutated(crate::sim::Mutation::BufferRequestBody) {
            wire = wire.resolved().await.map_err(provider_error)?;
        }
        let request = Arc::new(request);
        let sent = Arc::new(sent);
        if main {
            state.recycle_wire(&sent);
        }
        let outgoing = inlined.as_deref().unwrap_or(&sent);
        let thread = state.message_thread.as_ref().filter(|_| {
            context.threaded
                && !client.uses_subscription()
                && !crate::openai_responses::is_openai_model(&request.model)
        });
        let max_attempts = if compacting { 3 } else { 11 };
        let mut attempt = 0;
        let mut waited = Duration::ZERO;
        let mut stalled = false;
        let mut dispatched: Option<u64> = None;
        let mut shown: Option<String> = None;
        loop {
            if cancel.is_cancelled() {
                return Err(ResponseFailure {
                    error: NanocodeError::TurnCancelled,
                    recovery: if upgrade.is_some() { recovery } else { None },
                });
            }
            attempt += 1;
            let attempt_span =
                telemetry::attempt_span(index.saturating_add(1), attempt, max_attempts);
            let attempt_started = nanocode_platform::now();
            let attempt_started_ns = elapsed_ns();
            let mut accepted = false;
            let mut first_event = None;
            let mut first_output = None;
            let mut response_headers_ns = None;
            let mut send_ns = None;
            let mut response_completed_ns = None;
            let mut pipeline = telemetry::CallPipeline::default();

            let mut message_id: Option<String> = None;

            let turn = match thread {
                Some(thread) => {
                    let turn = thread
                        .read(|thread| thread.plan(&request, outgoing, nanocode_platform::now()))
                        .map_err(provider_error)?;
                    // A continuation writes its new messages whole, so the ones only indexed
                    // are read for it; a creation plans the conversation from its records.
                    let loaded = match turn.mode() {
                        ThreadMode::Continue => state
                            .load_stored(turn.new_messages(outgoing))
                            .await
                            .map_err(|error| ResponseFailure {
                                error,
                                recovery: None,
                            })?,
                        _ => Vec::new(),
                    };
                    let attached =
                        client.attach_thread(&mut wire, &request, outgoing, &turn, Some(cache));
                    State::unload_stored(loaded);
                    attached.map_err(provider_error)?;
                    if let ThreadMode::Create(reason) = turn.mode() {
                        nanocode_trace::debug!(
                            target: "nanocode_claude",
                            session_id = %state.session_id,
                            model_call_index = index.saturating_add(1),
                            reason = reason.as_str(),
                            "Claude sends the whole conversation to create a message thread"
                        );
                    }
                    Some(turn)
                }
                None => None,
            };
            dispatched.get_or_insert_with(&elapsed_ns);

            let parked = active_effect
                .filter(|_| {
                    cancel.attempts.is_none()
                        && state.parking.enabled()
                        && matches!(state.lineage.origin, Origin::Subagent)
                })
                .and_then(|effect| {
                    let request = wire.durable_input().ok()?;
                    let (operation, step) = effect.key();
                    let key = parked::Key {
                        operation: operation.to_owned(),
                        step: step.to_owned(),
                        request: request.get().into(),
                    };
                    state.parking.enter(key, |key| {
                        parked::ModelCall::start(
                            client.clone(),
                            wire.clone(),
                            key,
                            attempt_span.clone(),
                        )
                    })
                });
            let hedging = state.hedging.as_deref().filter(|_| {
                turn.is_none()
                    && (!compacting || crate::sim::mutated(crate::sim::Mutation::CompactionHedged))
            });
            let mut before_rate_limit = client.rate_limit_seq();
            let sending = AtomicBool::new(cancel.attempts.is_none());
            let opening = async {
                if let Some(host) = &cancel.attempts {
                    let opened = client
                        .stream_prepared_gated(&wire, || {
                            if let Some(observed) = client.rate_limit_since(before_rate_limit) {
                                before_rate_limit = client.rate_limit_seq();
                                state.emit(host, AgentEventKind::RateLimitObserved, observed);
                            }
                            let admission = host.before_attempt();
                            async {
                                let admitted = admission.await;
                                sending.store(admitted, Ordering::Release);
                                admitted
                            }
                        })
                        .await;
                    return (HedgeOutcome::Unneeded, opened);
                }
                match (&parked, hedging) {
                    (Some((call, _)), _) => (
                        HedgeOutcome::Unneeded,
                        call.opened().await.map(|()| call.stream()),
                    ),
                    (None, Some(hedging)) => {
                        let permit = client.admit().await;
                        let hedged = hedging
                            .race_when(
                                &request.model,
                                client.stream_admitted(&wire, permit),
                                || {
                                    client
                                        .try_admit()
                                        .map(|permit| client.stream_hedge(&wire, permit))
                                },
                            )
                            .await;
                        (hedged.outcome, hedged.result)
                    }
                    (None, None) => (HedgeOutcome::Unneeded, client.stream_prepared(&wire).await),
                }
            };
            let (hedge, opened) = nanocode_sync::select! {
                () = cancel.cancelled() => {
                    telemetry::cancel_attempt(&attempt_span);
                    if sending.load(Ordering::Acquire) {
                        cut_off(state, context.scope, &request, None);
                    }
                    return Err(ResponseFailure { error: NanocodeError::TurnCancelled, recovery });
                }
                () = steered(preempt.as_deref_mut().filter(|_| preemptible(recovery.as_ref()))) => {
                    telemetry::cancel_attempt(&attempt_span);
                    return Err(ResponseFailure { error: NanocodeError::TurnCancelled, recovery: None });
                }
                result = opening.instrument(attempt_span.clone()) => result,
            };
            telemetry::record_hedge(&attempt_span, hedge);
            if let Some(host) = &cancel.attempts
                && host.attempt_gate().is_some_and(|gate| gate.blocked())
            {
                if cancel.is_cancelled() {
                    telemetry::cancel_attempt(&attempt_span);
                    return Err(ResponseFailure {
                        error: NanocodeError::TurnCancelled,
                        recovery,
                    });
                }
                let error = NanocodeError::InvalidAttemptState {
                    detail: "host did not admit the attempt",
                };
                if let Some(effect) = active_effect {
                    effect.refuse(&error).await?;
                }
                return Err(error.into());
            }
            if let Some(observed) = client.rate_limit_since(before_rate_limit)
                && let Some(events) = events.or(cancel.attempts.as_ref())
            {
                state.emit(events, AgentEventKind::RateLimitObserved, observed);
            }
            let mut keep_reach = None;
            if opened.is_ok() {
                response_headers_ns = Some(elapsed_ns());
                let reach = nanocode_platform::elapsed(attempt_started);
                send_ns = Some(u64::try_from(reach.as_nanos()).unwrap_or(u64::MAX));
                keep_reach = Some(reach);
                if !apart {
                    state.kept.set(None);
                    state.requested.set(Some(attempt_started));
                    state
                        .requested_at
                        .store(nanocode_platform::unix_millis() / 1000, Ordering::SeqCst);
                }
            }
            let result = match opened {
                Err(error) => {
                    if matches!(&error, ClaudeError::Transport(error) if !error.is_unsent()) {
                        cut_off(state, context.scope, &request, None);
                    }
                    Err(error)
                }
                Ok(mut stream) => {
                    accepted = true;
                    let cancelled = cancel.cancelled();
                    let mut cancelled = std::pin::pin!(cancelled);
                    let mut accumulator: Option<MessageAccumulator> = None;
                    let mut reasoning_started = false;
                    let mut thinking_item: Option<(usize, String)> = None;
                    let mut tool_blocks: HashMap<usize, (String, String)> = HashMap::new();
                    let mut withheld_input = WithheldToolInput::since(nanocode_platform::now());
                    loop {
                        let receive_started = nanocode_platform::now();
                        let idle_limit = if first_output.is_some() {
                            nanocode_backend_claude_client::MESSAGES_STREAM_IDLE_TIMEOUT
                        } else {
                            nanocode_backend_claude_client::MESSAGES_HEAD_TIMEOUT
                        };
                        let mut next = nanocode_sync::select! {
                            () = &mut cancelled => {
                                telemetry::cancel_attempt(&attempt_span);
                                cut_off(state, context.scope, &request, accumulator.as_ref());
                                return Err(ResponseFailure { error: NanocodeError::TurnCancelled, recovery });
                            }
                            () = steered(preempt.as_deref_mut().filter(|_| preemptible(recovery.as_ref()))) => {
                                telemetry::cancel_attempt(&attempt_span);
                                return Err(ResponseFailure { error: NanocodeError::TurnCancelled, recovery: None });
                            }
                            () = sleep(idle_limit) => {
                                cut_off(state, context.scope, &request, accumulator.as_ref());
                                break Err(ClaudeError::Transport(
                                    crate::transport::HttpError::Transport {
                                        detail: format!(
                                            "Messages stream stalled without progress for {}s",
                                            idle_limit.as_secs()
                                        ),
                                        retryable: true,
                                        timeout: true,
                                        unsent: false,
                                    },
                                ));
                            }
                            event = stream.next().instrument(attempt_span.clone()) => event,
                        };
                        pipeline.receive_decode_ns = pipeline
                            .receive_decode_ns
                            .saturating_add(telemetry::elapsed_ns(receive_started));
                        let ended = loop {
                            if let Some(Ok(StreamEvent::MessageStart { message })) = &next
                                && let WireScope::Side(side) = context.scope
                                && side.fallback.get().is_some()
                            {
                                side.fallback.set(Some(SummaryFallback::Started {
                                    model: if message.model.is_empty() {
                                        request.model.clone()
                                    } else {
                                        message.model.clone()
                                    },
                                    id: message.id.clone(),
                                }));
                            }
                            if let Some(finished) = process_stream_event(
                                state,
                                events,
                                index,
                                started,
                                next,
                                &mut pipeline,
                                &mut first_event,
                                &mut first_output,
                                &mut response_completed_ns,
                                &mut recovery,
                                &mut shown,
                                &mut message_id,
                                &mut reasoning_started,
                                &mut thinking_item,
                                &mut tool_blocks,
                                &mut withheld_input,
                                &mut accumulator,
                            ) {
                                break Some(finished);
                            }
                            let receive_started = nanocode_platform::now();
                            let ready = stream.next().now_or_never();
                            pipeline.receive_decode_ns = pipeline
                                .receive_decode_ns
                                .saturating_add(telemetry::elapsed_ns(receive_started));
                            match ready {
                                Some(ready) => next = ready,
                                None => break None,
                            }
                        };
                        if let Some(events) = events {
                            let flush_started = nanocode_platform::now();
                            let _ = events.flush_deltas();
                            pipeline.display_delta_emit_ns = pipeline
                                .display_delta_emit_ns
                                .saturating_add(telemetry::elapsed_ns(flush_started));
                        }
                        if let Some(ended) = ended {
                            if ended.is_err() {
                                cut_off(state, context.scope, &request, accumulator.as_ref());
                            }
                            break ended;
                        }
                    }
                }
            };
            if let Some((_, parked)) = parked
                && !parked.leave()
            {
                cancel.cancelled().await;
                telemetry::cancel_attempt(&attempt_span);
                return Err(ResponseFailure {
                    error: NanocodeError::TurnCancelled,
                    recovery,
                });
            }
            telemetry::record_attempt(
                &attempt_span,
                &telemetry::AttemptTiming {
                    accepted,
                    first_event_ns: first_event,
                    first_output_ns: first_output,
                    duration_ns: u64::try_from(
                        nanocode_platform::elapsed(attempt_started).as_nanos(),
                    )
                    .unwrap_or(u64::MAX),
                },
            );
            let error = match result {
                Ok(mut response) => {
                    if let Some(paid) = context.paid.as_deref_mut() {
                        add_usage(paid, &response.usage);
                    }
                    telemetry::complete_attempt(&attempt_span);
                    if let Some(reach) = keep_reach
                        && cancel.attempts.is_none()
                        && events.is_some()
                        && request.cache_control.is_some()
                        && !crate::openai_responses::is_openai_model(&request.model)
                        && turn.is_none()
                    {
                        state.keep(keep::KeptRequest {
                            request: Arc::clone(&request),
                            sent: Arc::clone(&sent),
                            wire_profile: context.wire_profile.cloned(),
                            origin: context.origin.clone(),
                            reach,
                        });
                    }
                    let blank = |block: &ContentBlock| matches!(block, ContentBlock::Text { text, .. } if text.trim().is_empty());
                    if !response.content.iter().all(blank) {
                        response.content.retain(|block| !blank(block));
                    }
                    if state.upstream_context {
                        upstream_tool_defaults(&mut response.content);
                    }
                    if let (Some(thread), Some(turn)) = (thread, &turn) {
                        let completed_at = nanocode_platform::now();
                        thread
                            .modify(|thread| thread.complete(turn, &response, completed_at))
                            .map_err(provider_error)?;
                    }
                    if let Some(shown) = shown.take() {
                        response.id = shown;
                    }
                    if !apart {
                        state
                            .client
                            .clone()
                            .for_session(&state.session_id)
                            .clear_root_region();
                    }
                    let mut record = None;
                    if let Some(effect) = active_effect
                        && !effect.hold(&response)
                    {
                        let (completion, owner) =
                            effect.model_completion(&mut response, state.pages_messages())?;
                        record = owner;
                        match journal.as_deref_mut() {
                            Some(journal) => journal.complete(completion),
                            None => state.policy_writes(effect, vec![completion]).await?,
                        }
                    }
                    completed(
                        &request,
                        &mut response,
                        attempt,
                        first_event.unwrap_or_default(),
                        first_output,
                        dispatched,
                        telemetry::CallTiming {
                            replayed: false,
                            preparation_ns: dispatched,
                            attempt_started_ns: Some(attempt_started_ns),
                            send_ns,
                            response_headers_ns,
                            first_event_ns: first_event,
                            first_output_ns: first_output,
                            response_completed_ns,
                            total_ns: 0,
                            pipeline: Some(pipeline),
                        },
                        turn.as_ref().map(ThreadTurn::mode),
                        hedge,
                        request.speed,
                        outgoing,
                    );
                    let response_duration_ns = elapsed_ns();
                    return Ok(ResponseOutcome {
                        message: response,
                        record,
                        upgrade,
                        replayed: false,
                        duration_ns: Some(response_duration_ns),
                        attempt: Some(attempt),
                        time_to_first_event_ns: first_event.map(|ns| ns),
                        time_to_first_output_ns: first_output,
                    });
                }
                Err(error) => error,
            };
            if matches!(
                &error,
                ClaudeError::Transport(crate::transport::HttpError::Interrupted { .. })
            ) {
                telemetry::fail_attempt(&attempt_span, &error, None, false);
                return Err(ResponseFailure {
                    error: NanocodeError::TurnStopped,
                    recovery: None,
                });
            }
            if let (Some(thread), Some(turn)) = (thread, &turn)
                && thread.update(|thread| thread.recover(turn, &error)) == ThreadRecovery::Resend
            {
                telemetry::fail_attempt(&attempt_span, &error, Some(0), false);
                nanocode_trace::debug!(
                    target: "nanocode_claude",
                    session_id = %state.session_id,
                    model_call_index = index.saturating_add(1),
                    %error,
                    "Claude could not use the conversation's message thread; sending the request again"
                );
                attempt -= 1;
                continue;
            }

            let patient = !accepted
                && !compacting
                && matches!(&error, ClaudeError::Http { status, body, .. } if retry::patient_status_with_body(*status, body));
            let uncertain = !patient
                && (accepted
                    || matches!(&error, ClaudeError::Transport(error) if !error.is_unsent())
                    || matches!(
                        &error,
                        ClaudeError::StreamError { .. } | ClaudeError::IncompleteStream
                    )
                    || matches!(&error, ClaudeError::Http { status, .. } if *status >= 500));
            let retry_after = match &error {
                ClaudeError::Http { retry_after, .. } => *retry_after,
                _ => None,
            };
            let jitter = 100
                + (u64::from(index) * 31 + u64::from(attempt) * 17) % (RETRY_JITTER_PERCENT + 1);
            let backoff = Duration::from_millis(
                RETRY_BASE_MS
                    .saturating_mul(2_u64.saturating_pow(attempt - 1))
                    .min(RETRY_CAP_MS)
                    * jitter
                    / 100,
            );
            let delay = retry_after.map_or(backoff, |delay| delay.max(backoff));
            let throttled = error.is_throttled() && !compacting;
            let attempts = if throttled {
                THROTTLED_ATTEMPTS
            } else {
                max_attempts
            };

            let stall = accepted
                && (matches!(
                    &error,
                    ClaudeError::Transport(crate::transport::HttpError::Transport {
                        timeout: true,
                        unsent: false,
                        ..
                    })
                ) || (first_output.is_none()
                    && matches!(&error, ClaudeError::IncompleteStream)));
            let stalled_again = stall && stalled;
            stalled |= stall;
            let delay = if patient {
                retry::patient_delay(delay, waited, attempts.saturating_sub(attempt))
            } else {
                delay
            };
            let exhausted = if patient {
                attempt >= attempts || waited + delay > retry::PATIENCE
            } else {
                attempt >= attempts
                    || delay > Duration::from_secs(60)
                    || (throttled && waited + delay > THROTTLED_WAIT)
                    || stalled_again
            };

            if exhausted || !error.is_transient() || (uncertain && recovery.is_some()) {
                telemetry::fail_attempt(&attempt_span, &error, None, retry_after.is_some());
                let error = match error {
                    ClaudeError::Transport(crate::transport::HttpError::Transport {
                        detail,
                        unsent,
                        ..
                    }) if stalled_again => {
                        ClaudeError::Transport(crate::transport::HttpError::Transport {
                            detail: format!("{detail}, twice in a row"),
                            retryable: false,
                            timeout: false,
                            unsent,
                        })
                    }
                    error => error,
                };
                let error =
                    NanocodeError::Response(nanocode_agent_core::BackendError(Box::new(error)));
                if let Some(effect) = active_effect
                    && (unsigned_thinking(&error)
                        || refused_thinking_binding(&error)
                        || request_too_large(&error)
                        || refused_pdf(&error)
                        || (refused_summary(&error)
                            && (request.compaction.is_some()
                                || error.to_string().contains("compaction")))
                        || (refused_tool_changes(&error)
                            && sent.iter().any(|message| {
                                message.role() == Role::System && message.any_block(tool_change)
                            })))
                {
                    effect.refuse(&error).await?;
                }
                return Err(ResponseFailure {
                    error,
                    recovery: if uncertain || upgrade.is_some() {
                        recovery
                    } else {
                        None
                    },
                });
            }
            let delay_ns = u64::try_from(delay.as_nanos()).unwrap_or(u64::MAX);
            telemetry::fail_attempt(&attempt_span, &error, Some(delay_ns), retry_after.is_some());
            drop(attempt_span);
            if let Some(events) = events {
                state.emit(
                    events,
                    AgentEventKind::ModelAttemptRetrying,
                    json!({
                        "model_call_index": index.saturating_add(1),
                        "error_class": telemetry::retry_class(&error),
                        "attempt": attempt,
                        "next_attempt": attempt + 1,
                        "max_attempts": attempts,
                        "delay_ns": delay_ns,
                        "server_requested_delay": retry_after.is_some(),
                        "throttled": throttled,
                        "error": error.to_string(),
                    }),
                );
            }
            waited += delay;

            nanocode_sync::select! {
                () = cancel.cancelled() => {}
                () = sleep(delay) => {}
            }
        }
    })
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingRetention {
    #[default]
    Session,
    Turn,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageElision {
    #[default]
    Off,
    FinishedTurns,
}

impl ImageElision {
    #[must_use]
    pub const fn is_off(&self) -> bool {
        matches!(self, Self::Off)
    }
}

#[doc(hidden)]
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct RenderPolicy {
    pub(crate) model: String,
    pub(super) context_window_tokens: u64,
    pub(super) omit_custom_model_thinking: bool,
    pub(super) thinking: ThinkingRetention,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) total_tokens_reminder: bool,
    #[serde(default, skip_serializing_if = "ImageElision::is_off")]
    pub(crate) image_elision: ImageElision,
}

impl RenderPolicy {
    fn main_cache_messages(
        &self,
        request: &MessagesRequest,
        prefix: Option<MainCachedPrefix>,
    ) -> Option<usize> {
        prefix
            .filter(|p| {
                p.stale
                    && !crate::sim::mutated(crate::sim::Mutation::DropMainCachePin)
                    && p.messages > 0
                    && request.cache_control.is_some()
                    && request.model == self.model
                    && !crate::openai_responses::is_openai_model(&request.model)
            })
            .map(|p| p.messages)
    }

    pub(super) fn thinking_end(&self, messages: &[HistoryMessage]) -> usize {
        if self.omit_custom_model_thinking
            && self
                .model
                .parse::<nanocode_agent_core::ClaudeModel>()
                .is_err()
            && !crate::openai_responses::is_openai_model(&self.model)
        {
            messages.len()
        } else if self.thinking == ThinkingRetention::Turn {
            history::closed_turns_end(messages)
        } else {
            0
        }
    }

    pub(super) fn prepared_tracking(
        &self,
        mut messages: history::History,
        sources: Option<&mut Vec<u64>>,
    ) -> history::History {
        let end = self.thinking_end(&messages);
        history::strip_thinking_before(&mut messages, end, sources);
        messages
    }

    pub(super) fn render<'a>(
        &self,
        cache: &'a crate::WireCache,
        profile: crate::WireProfile<'a>,
    ) -> Render<'a> {
        Render {
            images: request_images(&self.model, self.context_window_tokens),
            cache,
            profile,
            blob_sizes: None,
            elided_memo: None,
        }
    }
}

pub(crate) fn rendered_body(
    policy: &RenderPolicy,
    profile: &crate::FrozenWireProfile,
    request: MessagesRequest,
    messages: Vec<Message>,
    prefix: Option<MainCachedPrefix>,
) -> Result<String> {
    rendered_wire(policy, profile, request, messages, prefix).map(|wire| wire.body().to_owned())
}

pub(crate) fn rendered_wire(
    policy: &RenderPolicy,
    profile: &crate::FrozenWireProfile,
    mut request: MessagesRequest,
    messages: Vec<Message>,
    prefix: Option<MainCachedPrefix>,
) -> Result<crate::PreparedWire> {
    let messages = messages
        .into_iter()
        .map(HistoryMessage::from)
        .collect::<Vec<_>>();
    let elision = images::plan_stored_elision(policy.image_elision, &messages, None);
    let main_cache_messages = policy.main_cache_messages(&request, prefix);
    let track = elision.policy == ImageElision::FinishedTurns || main_cache_messages.is_some();
    let cache = crate::WireCache::default();
    let (mut wire_list, mut wire_sources) =
        wire_messages_tracked(&messages, &[], request.effort_updates, track);
    for message in &mut wire_list {
        if message.has_companions(has_result_companions) {
            *message = separated_result_companions(message);
        }
    }
    let cleared = policy.prepared_tracking(
        history::History::from(wire_list),
        track.then_some(&mut wire_sources),
    );
    let mut scratch = WireScratch::from_history_with_sources(cleared, wire_sources);
    scratch.main_cache_floor = main_cache_messages
        .and_then(|len| resolve_main_cache_floor_idx(&messages, len, &scratch.wire_sources));
    let render = policy.render(&cache, profile.view());
    let (sent, _) = render.prepare(
        &mut request,
        scratch,
        Prefix::Live,
        &messages,
        &elision,
        None,
    )?;
    render.body(&request, &sent, Some(sent.sent.wire_stamp()))
}

pub(super) struct Render<'a> {
    images: ImageWindow,
    cache: &'a crate::WireCache,
    profile: crate::WireProfile<'a>,
    blob_sizes: Option<&'a HashMap<String, usize>>,
    elided_memo: Option<&'a Atom<HashMap<u64, HistoryMessage>>>,
}

enum Prefix {
    Live,
    Compaction(CompactionBoundary),
    Upgrade,
}

impl CompactionBoundary {
    fn breakpoint(self, sent: &[HistoryMessage]) -> Option<(usize, usize)> {
        let prefix = match self {
            Self::End => sent,
            Self::BeforeInstructions => sent.split_last()?.1,
            Self::BeforeReply => {
                let reply = sent.iter().rposition(|m| m.role() == Role::Assistant)?;
                &sent[..reply]
            }
        };
        crate::cache_tail(prefix)
    }
}

impl Render<'_> {
    fn apply_elision(
        &self,
        cleared: &mut WireScratch,
        stored: &[HistoryMessage],
        elision: &images::StoredElision,
        memo: Option<&HashMap<u64, HistoryMessage>>,
    ) {
        if elision.policy != ImageElision::FinishedTurns {
            return;
        }
        assert_eq!(cleared.sent.len(), cleared.wire_sources.len());
        let apply_from = if cleared.elision_policy == ImageElision::FinishedTurns {
            cleared.elision_boundary
        } else {
            0
        };
        let needs_apply = elision
            .elided
            .iter()
            .any(|entry| entry.stored_index >= apply_from);
        if needs_apply {
            let mut wire_pos = HashMap::with_capacity(cleared.wire_sources.len());
            for (wire_idx, &source_id) in cleared.wire_sources.iter().enumerate() {
                if source_id != 0 {
                    wire_pos.entry(source_id).or_insert(wire_idx);
                }
            }
            let use_index = crate::sim::mutated(crate::sim::Mutation::ImageElisionUsesIndexLookup);
            let mut new_memo = Vec::new();
            for entry in &elision.elided {
                if entry.stored_index < apply_from {
                    continue;
                }
                let wire_idx = if use_index {
                    if entry.stored_index >= cleared.sent.len() {
                        continue;
                    }
                    entry.stored_index
                } else {
                    let Some(&wire_idx) = wire_pos.get(&entry.message_id) else {
                        continue;
                    };
                    wire_idx
                };
                let elided_msg = if let Some(cached) = memo.and_then(|m| m.get(&entry.message_id)) {
                    cached.clone()
                } else {
                    assert!(
                        !entry.placeholders.is_empty(),
                        "an unmemoized elided message carries placeholders"
                    );
                    let source_msg = stored
                        .get(entry.stored_index)
                        .filter(|msg| {
                            msg.wire() == entry.message_id && !msg.reaches_wire_uncleared()
                        })
                        .unwrap_or(&cleared.sent[wire_idx]);
                    assert!(
                        !source_msg.is_unloaded(),
                        "an elided tool-result message is resident before rewriting"
                    );
                    let rewritten =
                        images::elide_tool_result_images(source_msg, &entry.placeholders);
                    let wire_msg = separated_result_companions(&rewritten);
                    wire_msg.mark_wire_cleared();
                    new_memo.push((entry.message_id, wire_msg.clone()));
                    wire_msg
                };
                cleared.sent.replace_at(wire_idx, elided_msg);
            }
            if !new_memo.is_empty()
                && let Some(memo_atom) = self.elided_memo
            {
                memo_atom.update(|map| {
                    for (id, msg) in &new_memo {
                        map.insert(*id, msg.clone());
                    }
                });
            }
        }
        cleared.elision_policy = ImageElision::FinishedTurns;
        cleared.elision_boundary = elision.finished_end;
    }

    fn prepare(
        &self,
        request: &mut MessagesRequest,
        mut cleared: WireScratch,
        prefix: Prefix,
        stored: &[HistoryMessage],
        elision: &images::StoredElision,
        memo: Option<&HashMap<u64, HistoryMessage>>,
    ) -> Result<(WireScratch, bool)> {
        let openai = crate::openai_responses::is_openai_model(&request.model);
        let subscription = self.profile.uses_subscription() && !openai;
        self.apply_elision(&mut cleared, stored, elision, memo);
        let (sent, kept, total, evicted) = images::evict_images_cached_with(
            self.images,
            cleared.sent,
            Some(self.cache),
            self.blob_sizes,
        );
        cleared.sent = sent;
        if evicted > 0 {
            cleared.mark_dirty();
        }
        if openai {
            return Ok((cleared, total > 0));
        }
        let elision_floor_idx = resolve_elision_floor_idx(&cleared, elision, stored);
        let floors = [
            cleared.main_cache_floor,
            elision_floor_idx,
            kept[0],
            kept[1],
        ];
        if floors.iter().any(Option::is_some) {
            let layout = self
                .cache
                .layout_stamped(&cleared.sent, Some(cleared.sent.wire_stamp()));
            let floor_edited = std::cell::Cell::new(false);
            let first_edited = std::cell::Cell::new(usize::MAX);
            let marked = std::cell::RefCell::new(Vec::new());
            cleared
                .sent
                .edit_in_place_tracked(|messages, changed| {
                    let base = messages.as_ptr() as usize;
                    let result = request.cache_floors_editing(
                        layout,
                        messages,
                        floors,
                        subscription,
                        |message: &mut HistoryMessage, edit| {
                            floor_edited.set(true);
                            let idx = (std::ptr::from_ref(message) as usize - base)
                                / std::mem::size_of::<HistoryMessage>();
                            first_edited.set(first_edited.get().min(idx));
                            let mut edited = message.make_mut();
                            let before: Vec<bool> = edited
                                .content
                                .iter()
                                .map(crate::ContentBlock::has_cache_control)
                                .collect();
                            let res = edit(&mut edited);
                            if res.is_ok() {
                                for (block_idx, block) in edited.content.iter().enumerate() {
                                    if block.has_cache_control()
                                        && !before.get(block_idx).copied().unwrap_or(false)
                                    {
                                        marked.borrow_mut().push((idx, block_idx));
                                    }
                                }
                            }
                            res
                        },
                    );
                    *changed = floor_edited.get();
                    (result, first_edited.get())
                })
                .map_err(provider_error)?;
            if floor_edited.get() {
                let has_window_floor = kept.iter().any(Option::is_some);
                let dirty = has_window_floor
                    || crate::sim::mutated(crate::sim::Mutation::ImageElisionRebuildsEveryRequest);
                cleared.record_floor_edit(
                    request.cache_control.as_ref(),
                    dirty,
                    first_edited.get(),
                    marked.into_inner(),
                );
            }
        }
        cleared.elision_floor =
            if elision.policy == ImageElision::FinishedTurns && request.cache_control.is_some() {
                elision.floor
            } else {
                None
            };
        if !matches!(prefix, Prefix::Upgrade) {
            let layout = self
                .cache
                .layout_stamped(&cleared.sent, Some(cleared.sent.wire_stamp()));
            request
                .cache_prefix_with(layout, subscription)
                .map_err(provider_error)?;
        }
        if let Prefix::Compaction(boundary) = prefix
            && !crate::sim::mutated(crate::sim::Mutation::CompactionCachesTail)
            && let Some(control) = &request.cache_control
            && let Some((message, block)) = boundary.breakpoint(&cleared)
        {
            cleared.sent.vec_mut()[message].make_mut().content[block]
                .set_cache_control(control)
                .map_err(provider_error)?;
            request.cache_control = None;
            cleared.mark_dirty();
        }
        Ok((cleared, total > 0))
    }

    fn body(
        &self,
        request: &MessagesRequest,
        sent: &[HistoryMessage],
        stamp: Option<crate::WireStamp>,
    ) -> Result<crate::PreparedWire> {
        let fresh = stamp.is_none().then(|| self.cache.fresh_empty());
        self.profile
            .prepare_cached_wire_stamped(
                request,
                sent,
                true,
                Some(fresh.as_ref().unwrap_or(self.cache)),
                stamp,
            )
            .map_err(provider_error)
    }

    async fn request_body(
        &self,
        state: &State,
        client: &crate::ClaudeClient,
        request: &MessagesRequest,
        sent: &[HistoryMessage],
        stamp: Option<crate::WireStamp>,
    ) -> Result<crate::PreparedWire> {
        if !self.cache.has_record_source() && sent.iter().any(HistoryMessage::is_unloaded) {
            return Err(NanocodeError::InvalidRequest(
                "unloaded Claude messages need a record source before encoding".into(),
            ));
        }
        let mut messages = std::borrow::Cow::Borrowed(sent);
        if self.profile.uses_subscription()
            && !crate::openai_responses::is_openai_model(&request.model)
        {
            for (index, message) in sent.iter().enumerate() {
                if message.is_unloaded() {
                    let read = message.snapshot();
                    let loaded = state.load_stored(std::slice::from_ref(&read)).await?;
                    let encoded = read.subscription_message(client);
                    State::unload_stored(loaded);
                    messages.to_mut()[index] = encoded.map_err(provider_error)?;
                }
            }
        }
        self.body(request, &messages, stamp)
    }
}

pub async fn cache_wires_for_sim(
    claude: Claude,
    subscription: bool,
    mut template: MessagesRequest,
    cached: usize,
    elision_at: Option<usize>,
) -> Result<Vec<String>> {
    let (state, _agent, _events) =
        assemble::build_inner(ClaudeBuilder::new(claude).headless(true))?;
    let conversation = Conversation {
        summary: "summary".into(),
        messages: std::mem::take(&mut template.messages)
            .into_iter()
            .map(HistoryMessage::from)
            .collect(),
        ..Conversation::default()
    };
    let mut messages = conversation.packed_messages();
    let profile = crate::FrozenWireProfile::for_sim(subscription, state.session_id.clone());
    let policy = state.render_policy();
    let render = policy.render(&state.wire_cache, profile.view());
    let elision = match elision_at {
        Some(at) => images::StoredElision {
            policy: ImageElision::FinishedTurns,
            floor: Some(messages[at].wire()),
            ..Default::default()
        },
        None => images::StoredElision::default(),
    };
    let mut bodies = Vec::new();
    for stale in [true, true, false] {
        let mut request = template.clone();
        let prefix = Some(MainCachedPrefix {
            messages: cached,
            stale,
        });
        let cleared = state
            .wire_cleared(
                &messages,
                WireScope::Main(Some(messages.wire_stamp())),
                &[],
                request.effort_updates,
                request.cache_control.as_ref(),
                &elision,
                policy.main_cache_messages(&request, prefix),
            )
            .await?;
        if bodies.len() == 1 && !cleared.floor_edited {
            return Err(provider_error(
                "expected retained message markers on append",
            ));
        }
        let (sent, _) = render.prepare(
            &mut request,
            cleared,
            Prefix::Live,
            &messages,
            &elision,
            None,
        )?;
        let wire = render.body(&request, &sent, Some(sent.sent.wire_stamp()))?;
        bodies.push(wire.sent_body().to_owned());
        state.sync_wire_lineage(&sent);
        state.recycle_wire(&Arc::new(sent));
        messages.push(Message::text(Role::User, "steer").into());
    }
    Ok(bodies)
}

fn resolve_elision_floor_idx(
    cleared: &WireScratch,
    elision: &images::StoredElision,
    stored: &[HistoryMessage],
) -> Option<usize> {
    if elision.policy != ImageElision::FinishedTurns {
        return None;
    }
    if crate::sim::mutated(crate::sim::Mutation::ImageElisionUsesIndexLookup) {
        elision
            .floor
            .and_then(|floor_id| stored.iter().position(|m| m.wire() == floor_id))
            .filter(|&idx| idx < cleared.sent.len())
    } else {
        elision.floor.and_then(|floor_id| {
            cleared
                .wire_sources
                .iter()
                .position(|&source_id| source_id == floor_id)
        })
    }
}

impl State {
    async fn load_for_elision_wire(
        &self,
        cleared: &WireScratch,
        stored: &[HistoryMessage],
        elision: &images::StoredElision,
        memo: Option<&HashMap<u64, HistoryMessage>>,
        has_cache_control: bool,
    ) -> Result<Vec<HistoryMessage>> {
        let mut indices = Vec::new();
        if elision.policy == ImageElision::FinishedTurns {
            let has_unmemoized = elision
                .elided
                .iter()
                .any(|entry| !memo.is_some_and(|m| m.contains_key(&entry.message_id)));
            if has_unmemoized {
                let mut wire_pos = HashMap::with_capacity(cleared.wire_sources.len());
                for (wire_idx, &source_id) in cleared.wire_sources.iter().enumerate() {
                    if source_id != 0 {
                        wire_pos.entry(source_id).or_insert(wire_idx);
                    }
                }
                for entry in &elision.elided {
                    if memo.is_some_and(|m| m.contains_key(&entry.message_id)) {
                        continue;
                    }
                    if let Some(&wire_idx) = wire_pos.get(&entry.message_id)
                        && cleared.sent[wire_idx].is_unloaded()
                    {
                        indices.push(wire_idx);
                    }
                }
            }
        }
        if has_cache_control {
            for floor in [
                cleared.main_cache_floor,
                resolve_elision_floor_idx(cleared, elision, stored),
            ]
            .into_iter()
            .flatten()
            {
                if let Some(landing) = cleared.sent[..floor]
                    .iter()
                    .rposition(|message| crate::WireMessage::layout(message).has_cacheable_block())
                    && cleared.sent[landing].is_unloaded()
                    && crate::WireMessage::layout(&cleared.sent[landing]).last_cacheable_unmarked()
                {
                    indices.push(landing);
                }
            }
        }
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        indices.sort_unstable();
        indices.dedup();
        let need: Vec<HistoryMessage> = indices
            .into_iter()
            .map(|wire_idx| cleared.sent[wire_idx].clone())
            .collect();
        self.load_stored(&need).await
    }
}

fn intact_tool_results(messages: &[HistoryMessage]) -> Vec<String> {
    let mut ids = Vec::new();
    for message in messages.iter().rev() {
        if message.role() == Role::Assistant {
            break;
        }
        if message.role() != Role::User || message.is_cleared() {
            continue;
        }
        if let Some(intact) = message.intact_results() {
            ids.extend(intact);
            continue;
        }
        let view = message.view();
        for block in &view.content {
            if let ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
                ..
            } = block
                && *is_error != Some(true)
                && !is_cleared_tool_result(content)
            {
                ids.push(tool_use_id.clone());
            }
        }
    }
    ids
}

fn is_cleared_tool_result(content: &ToolResultContent) -> bool {
    match content {
        ToolResultContent::Text(text) => text == clearing::CLEARED,
        ToolResultContent::Blocks(blocks) => {
            blocks.len() == 1 && blocks[0]["text"].as_str() == Some(clearing::CLEARED)
        }
    }
}
