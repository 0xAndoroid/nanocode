use super::*;
use crate::durability::{CodexDecision, CodexFacts, CodexFold, Settings};
use nanocode_durability::facts::{
    Decision, EffectResult, Fact, FoldError, Input, InputKind, Intent, IntentTarget, ModelOut,
    OwnedFact,
};
use nanocode_tool_host::context_steps::ContextStepHeader;
use nanocode_tool_host::contract::ToolOutputWire;

fn raw(value: &impl Serialize) -> Result<Box<RawValue>> {
    serde_json::value::to_raw_value(value).map_err(|error| {
        NanocodeError::InvalidExecutionPolicy(format!("a Codex fact does not encode: {error}"))
    })
}

fn decided(
    facts: &CodexFacts,
    turn: &str,
    decision: CodexDecision,
) -> Result<OwnedFact<CodexDecision>> {
    decided_by(facts.keeps_only_facts(), turn, decision)
}

pub(crate) fn decided_by(
    only: bool,
    turn: &str,
    decision: CodexDecision,
) -> Result<OwnedFact<CodexDecision>> {
    Ok(match decision {
        CodexDecision::Template { .. } | CodexDecision::Render(_) => {
            Fact::Decision(Decision::Backend(decision))
        }
        decision if only => Fact::Input(Input {
            turn: turn.to_owned(),
            kind: InputKind::Harness,
            value: raw(&decision)?,
            metadata: raw(&())?,
            hand: None,
            first: None,
            session_id: None,
            item_id: None,
        }),
        decision => Fact::Decision(Decision::Backend(decision)),
    })
}

fn same(left: &ResponseItem, right: &ResponseItem) -> bool {
    let encoded = |item: &ResponseItem| {
        serde_json::to_vec(item).expect("a Codex response item encodes as JSON")
    };
    encoded(left) == encoded(right)
}

fn same_all(left: &[ResponseItem], right: &[ResponseItem]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| same(left, right))
}

fn index(at: usize) -> Result<u32> {
    u32::try_from(at).map_err(|_| {
        NanocodeError::InvalidExecutionPolicy("a Codex history outgrows u32 items".into())
    })
}

fn synced_history(fold: &CodexFold, sent: &[&ResponseItem]) -> Result<Option<CodexDecision>> {
    let history = fold.history();
    let from = history
        .iter()
        .zip(sent)
        .take_while(|(left, right)| same(left, right))
        .count();
    let kept = history[from..]
        .iter()
        .rev()
        .zip(sent[from..].iter().rev())
        .take_while(|(left, right)| same(left, right))
        .count();
    let to = history.len();
    let owned = |items: &[&ResponseItem]| items.iter().map(|item| (*item).clone()).collect();
    if from == to && fold.ready() {
        return Ok((sent.len() > from).then(|| CodexDecision::Items(owned(&sent[from..]))));
    }
    Ok(Some(CodexDecision::Splice {
        from: index(from)?,
        to: index(to - kept)?,
        items: owned(&sent[from..sent.len() - kept]),
    }))
}

struct Synced {
    history: Result<Option<CodexDecision>>,
    template: bool,
    prefix: bool,
    held: bool,
    pinned: bool,
    render: (bool, bool),
    context: bool,
    settings: bool,
    reasoning: bool,
    continued: bool,
}

pub(super) struct FactRequest {
    pub(super) host_binding: Option<StagedToolDescription>,
    pub(super) template: serde_json::Map<String, Value>,
    pub(super) tool_output_tokens: usize,
    pub(super) prefix: Arc<[ResponseItem]>,
    pub(super) prefix_settings: Option<Arc<str>>,
    pub(super) sent: ResponseHistory,
    pub(super) render: Option<(RenderTemplate, u64)>,
    pub(super) context: Option<(String, ResponseItem)>,
    pub(super) settings: Option<Settings>,
    pub(super) reasoning: Option<crate::reasoning::ReasoningState>,
    pub(super) continued: Option<Option<(String, usize)>>,
    pub(super) turn: String,
}

pub(super) async fn sync_facts(facts: &CodexFacts, request: FactRequest) -> Result<()> {
    let FactRequest {
        host_binding,
        template,
        tool_output_tokens,
        prefix,
        prefix_settings,
        sent,
        render,
        context,
        settings,
        reasoning,
        continued,
        turn,
    } = request;
    let render = render
        .map(|(template, turn)| raw(&template).map(|encoded| (template, encoded, turn)))
        .transpose()?;
    let checked_binding = host_binding.clone();
    let (synced, template, prefix, prefix_settings, sent, render, context, reasoning, continued) =
        facts
            .read(move |fold| {
                let items = sent.iter().collect::<Vec<_>>();
                let synced = Synced {
                    history: synced_history(fold, &items),
                    template: fold.template() != Some((&template, tool_output_tokens)),
                    prefix: !same_all(fold.prefix(), &prefix),
                    held: !fold.prefix().is_empty(),
                    pinned: fold.prefix_settings() != prefix_settings.as_deref()
                        || fold.host_binding() != checked_binding.as_ref(),
                    render: render
                        .as_ref()
                        .map_or((false, false), |(_, encoded, turn)| {
                            let held = fold.rendered_template();
                            (
                                held.is_none_or(|(held, _)| {
                                    serde_json::to_string(held).ok().as_deref()
                                        != Some(encoded.get())
                                }),
                                held.is_none_or(|(_, held)| held != *turn),
                            )
                        }),
                    context: context.as_ref().is_some_and(|(workspace, item)| {
                        fold.context()
                            .is_none_or(|(held, context)| held != workspace || !same(context, item))
                    }),
                    settings: settings.is_some() && fold.settings() != settings,
                    reasoning: reasoning.is_some() && fold.reasoning() != reasoning.as_ref(),
                    continued: continued.as_ref().is_some_and(|continued| {
                        fold.continued()
                            != continued.as_ref().map(|(id, sent)| (id.as_str(), *sent))
                    }),
                };
                drop(items);
                (
                    synced,
                    template,
                    prefix,
                    prefix_settings,
                    sent,
                    render,
                    context,
                    reasoning,
                    continued,
                )
            })
            .await?;
    let pinned_template = |settings: Option<&str>| -> Result<CodexDecision> {
        Ok(CodexDecision::Template {
            host_binding: host_binding.clone(),
            request: raw(&template)?,
            tool_output_tokens,
            settings: settings.map(str::to_owned),
        })
    };
    let repinned = synced.pinned && synced.prefix && synced.held;
    if synced.template {
        let settings = prefix_settings.as_deref().filter(|_| !repinned);
        facts
            .commit(decided(facts, &turn, pinned_template(settings)?)?)
            .await?;
    }
    if synced.prefix {
        facts
            .commit(decided(
                facts,
                &turn,
                CodexDecision::Prefix(prefix.to_vec()),
            )?)
            .await?;
    }
    if synced.pinned && (repinned || !synced.template) {
        facts
            .commit(decided(
                facts,
                &turn,
                pinned_template(prefix_settings.as_deref())?,
            )?)
            .await?;
    }
    if synced.context
        && let Some((workspace, item)) = context
    {
        facts
            .commit(decided(
                facts,
                &turn,
                CodexDecision::Context { workspace, item },
            )?)
            .await?;
    }
    if synced.settings
        && let Some(settings) = settings
    {
        facts
            .commit(decided(facts, &turn, CodexDecision::Settings(settings))?)
            .await?;
    }
    if synced.reasoning
        && let Some(reasoning) = reasoning
    {
        facts
            .commit(decided(facts, &turn, CodexDecision::Reasoning(reasoning))?)
            .await?;
    }
    let turn_id = turn.clone();
    if let Some((template, _, logical)) = render {
        if synced.render.0 {
            facts
                .commit(decided(
                    facts,
                    &turn,
                    CodexDecision::Render(Box::new(template)),
                )?)
                .await?;
        }
        if synced.render.1 {
            facts
                .commit(decided(
                    facts,
                    &turn_id,
                    CodexDecision::LogicalTurn(logical),
                )?)
                .await?;
        }
    }
    if synced.continued
        && let Some(continued) = continued
    {
        facts
            .commit(decided(facts, &turn, CodexDecision::Continued(continued))?)
            .await?;
    }
    let Some(stale) = synced.history? else {
        return Ok(());
    };
    if crate::sim::mutated(crate::sim::Mutation::HistoryDiffedStale) {
        return facts.commit(decided(facts, &turn, stale)?).await.map(drop);
    }
    drop(stale);
    let only = facts.keeps_only_facts();
    facts
        .commit_with(move |fold| {
            let sent = sent.iter().collect::<Vec<_>>();
            synced_history(fold, &sent)
                .and_then(|decision| {
                    decision
                        .map(|decision| decided_by(only, &turn, decision))
                        .transpose()
                })
                .map_err(|error| FoldError::Encode(error.to_string()))
        })
        .await
        .map(drop)
}

pub(super) async fn append_interrupted(
    steps: Option<(&ExecutionSteps, usize)>,
    conversation: &mut ConversationState,
    outputs: Vec<ResponseItem>,
) -> Result<()> {
    let durable =
        steps.and_then(|(steps, appended)| steps.facts().map(|facts| (steps, facts, appended)));
    let Some((steps, facts, appended)) = durable.filter(|(_, facts, _)| {
        facts.keeps_only_facts()
            && !crate::sim::mutated(crate::sim::Mutation::InterruptedResultDropped)
    }) else {
        conversation.append(outputs);
        conversation.append([turn_aborted()]);
        return Ok(());
    };
    append_interrupted_facts(facts, steps.operation_id(), conversation, outputs, appended).await
}

async fn append_interrupted_facts(
    facts: &CodexFacts,
    turn_id: &str,
    conversation: &mut ConversationState,
    outputs: Vec<ResponseItem>,
    appended: usize,
) -> Result<()> {
    let turn = turn_id.to_owned();
    let start = Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
    let recorded = Arc::clone(&start);
    facts
        .commit_with(move |fold| {
            let round_start = fold
                .round_outputs_start()
                .ok_or_else(|| FoldError::Encode("missing Codex tool round start".to_owned()))?;
            let tail_start = round_start.checked_add(appended).ok_or_else(|| {
                FoldError::Encode("Codex interrupted tail index overflow".to_owned())
            })?;
            recorded.store(tail_start, std::sync::atomic::Ordering::Release);
            let mut items = fold.interrupted_tail(&outputs)?;
            let mut marker = turn_aborted();
            assign_missing_response_item_id(&mut marker);
            items.push(marker);
            let end = fold.history().len();
            let from = if crate::sim::mutated(crate::sim::Mutation::InterruptedTailTruncated) {
                tail_start.min(end)
            } else {
                end
            };
            index(from)
                .and_then(|from| {
                    let decision = CodexDecision::Splice {
                        from,
                        to: index(end)?,
                        items,
                    };
                    decided_by(true, &turn, decision).map(Some)
                })
                .map_err(|error| FoldError::Encode(error.to_string()))
        })
        .await?;
    let start = start.load(std::sync::atomic::Ordering::Acquire);
    let (tail, continued, step) = facts
        .read(move |fold| {
            (
                fold.history().get(start..).map(<[_]>::to_vec),
                fold.continuation().is_some(),
                fold.context_step,
            )
        })
        .await?;
    if continued {
        let reset = decided(facts, turn_id, CodexDecision::Continued(None))?;
        facts.commit(reset).await?;
    }
    conversation
        .managed
        .append_rendered(tail.ok_or(NanocodeError::InvalidAttemptState {
            detail: "missing interrupted Codex history",
        })?);
    conversation.context_step = step;
    Ok(())
}

pub(super) async fn fact_compaction(
    steps: Option<&ExecutionSteps>,
    logical_turn: u64,
    settings: Option<Settings>,
    history: &RequestHistory,
    pre_turn: bool,
    candidate: crate::durability::CutTemplate,
) -> Result<()> {
    let Some(steps) = steps else {
        return Ok(());
    };
    let Some(facts) = steps.facts() else {
        return Ok(());
    };
    let turn = steps.operation_id().to_owned();
    let compacting = facts
        .read({
            let turn = turn.clone();
            move |fold| fold.staged_cut(candidate, logical_turn, turn, settings, pre_turn)
        })
        .await?;
    let output = history.full().iter().collect::<Vec<_>>();
    let fact = Fact::ModelOut(ModelOut {
        turn,
        response: raw(&serde_json::json!({ "output": output }))?,
        content: None,
        duration_ns: None,
        attempt: None,
        time_to_first_event_ns: None,
        time_to_first_output_ns: None,
        replayed: false,
    });
    facts
        .compaction(CodexDecision::Compacting(Box::new(compacting)), fact)
        .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn fact_model(
    facts: &CodexFacts,
    turn: &str,
    id: &str,
    model: Option<&str>,
    status: Option<&str>,
    output: &[ResponseItem],
    usage: Option<&Usage>,
    replayed: bool,
    duration_ns: Option<u64>,
    attempt: Option<u32>,
    time_to_first_event_ns: Option<u64>,
    time_to_first_output_ns: Option<u64>,
) -> Result<()> {
    if replayed
        && facts
            .read({
                let id = id.to_owned();
                move |fold| fold.previous_response_id() == Some(id.as_str())
            })
            .await?
    {
        return Ok(());
    }
    let mut response = serde_json::Map::new();
    response.insert("id".to_owned(), serde_json::Value::String(id.to_owned()));
    if let Some(model) = model {
        response.insert(
            "model".to_owned(),
            serde_json::Value::String(model.to_owned()),
        );
    }
    if let Some(status) = status.filter(|s| !s.is_empty()) {
        response.insert(
            "status".to_owned(),
            serde_json::Value::String(status.to_owned()),
        );
    }
    response.insert(
        "output".to_owned(),
        serde_json::to_value(output).map_err(|error| {
            NanocodeError::InvalidExecutionPolicy(format!("a Codex fact does not encode: {error}"))
        })?,
    );
    if let Some(usage) = usage {
        response.insert(
            "usage".to_owned(),
            serde_json::to_value(usage).map_err(|error| {
                NanocodeError::InvalidExecutionPolicy(format!(
                    "a Codex fact does not encode: {error}"
                ))
            })?,
        );
    }
    let fact = Fact::ModelOut(ModelOut {
        turn: turn.to_owned(),
        response: raw(&serde_json::Value::Object(response))?,
        content: None,
        duration_ns,
        attempt: attempt.map(|a| format!("{a}")),
        time_to_first_event_ns,
        time_to_first_output_ns,
        replayed,
    });
    facts.commit(fact).await.map(drop)
}

pub(super) async fn fact_intent(
    steps: &ExecutionSteps,
    call_id: &str,
    tool: &str,
    cell: bool,
) -> Result<()> {
    let Some(facts) = steps.facts() else {
        return Ok(());
    };
    let id = call_id.to_owned();
    let reconciled = facts.keeps_only_facts() && facts.reconciles();
    let open = facts
        .read(move |fold| {
            fold.open_call(&id)
                .map(|call| (call.block, call.intended, call.output))
        })
        .await?;
    let block = match open {
        Some((block, false, _)) => Some(block),
        Some((_, true, false)) if reconciled => return Ok(()),
        Some(_) | None => None,
    };
    let Some(block) = block else {
        return Err(NanocodeError::InvalidExecutionPolicy(
            "the Codex fact log holds no open call for a tool about to run".into(),
        ));
    };
    let fact = Fact::Intent(Intent {
        turn: Some(steps.operation_id().to_owned()),
        call_id: call_id.to_owned(),
        tool: tool.to_owned(),
        target: IntentTarget::ToolUse(block),
        cell,
    });
    facts.commit(fact).await.map(drop)
}

pub(super) async fn fact_result(
    steps: &ExecutionSteps,
    completed: &CompletedToolCall,
) -> Result<()> {
    let Some(facts) = steps.facts() else {
        return Ok(());
    };
    let id = completed.call_id.clone();
    let only = facts.keeps_only_facts();
    let (open, tokens) = facts
        .read(move |fold| {
            (
                fold.open_call(&id)
                    .is_some_and(|call| (call.intended || only) && !call.output),
                fold.tool_output_tokens(),
            )
        })
        .await?;
    if !open {
        return Ok(());
    }
    let output = match &completed.output {
        nanocode_code_mode::contract::ToolOutputBody::Text(text)
            if only && !crate::sim::mutated(crate::sim::Mutation::ResultUntruncated) =>
        {
            crate::client::session::truncated_output(
                &crate::client::FunctionOutputBody::Text(text.as_str().into()),
                tokens,
            )
            .and_then(|truncated| match truncated {
                crate::client::FunctionOutputBody::Text(text) => Some(
                    nanocode_code_mode::contract::ToolOutputBody::Text(text.as_ref().into()),
                ),
                crate::client::FunctionOutputBody::Content(_) => None,
            })
            .unwrap_or_else(|| completed.output.clone())
        }
        _ => completed.output.clone(),
    };
    let wire = ToolOutputWire {
        output,
        success: completed.success,
        structured_result: None,
        metadata: completed.metadata.clone(),
        process_trace: None,
    };
    let status_str = if completed.success {
        "completed"
    } else {
        "failed"
    };
    let derived = match (&completed.output, &completed.structured_result) {
        (ToolOutputBody::Text(text), serde_json::Value::String(value)) => text == value,
        (ToolOutputBody::Text(_), _) => false,
        (ToolOutputBody::Content(_), value) => completed.output.structured_result() == *value,
    };
    let structured_raw = match &completed.structured_result {
        serde_json::Value::Null => None,
        _ if derived => None,
        value => Some(std::sync::Arc::from(raw(value)?)),
    };
    let fact = Fact::EffectResult(EffectResult {
        call_id: completed.call_id.clone(),
        output: raw(&wire)?,
        duration_ns: Some(completed.duration_ns),
        status: Some(status_str.to_owned()),
        tool: Some(completed.tool.clone()),
        structured_result: structured_raw,
    });
    facts.commit(fact).await.map(drop)
}

pub(crate) fn primary_output_mut<'a>(
    items: &'a mut [ResponseItem],
    id: &str,
) -> Option<&'a mut FunctionOutputBody> {
    items.iter_mut().rev().find_map(|item| match item {
        ResponseItem::FunctionCallOutput {
            call_id, output, ..
        }
        | ResponseItem::CustomToolCallOutput {
            call_id,
            name: None,
            output,
            ..
        } if call_id.as_ref() == id => Some(output),
        _ => None,
    })
}

pub(crate) fn prepend(body: &mut FunctionOutputBody, header: &ContextStepHeader) {
    match body {
        FunctionOutputBody::Text(text) => *text = header.prefixed(text).into(),
        FunctionOutputBody::Content(parts) => parts.insert(
            0,
            crate::client::responses::FunctionOutputContent::InputText {
                text: header.line.clone().into(),
            },
        ),
    }
}

pub(super) async fn fact_context_prefix(
    steps: &ExecutionSteps,
    call_id: String,
    header: ContextStepHeader,
) -> Result<()> {
    let Some(facts) = steps.facts() else {
        return Ok(());
    };
    let decision = CodexDecision::ContextPrefix { call_id, header };
    facts
        .commit(decided(facts, steps.operation_id(), decision)?)
        .await?;
    crate::sim::committed().await;
    Ok(())
}

pub(super) async fn fact_rendered(
    steps: &ExecutionSteps,
    call_id: &str,
    items: &[ResponseItem],
) -> Result<()> {
    let Some(facts) = steps.facts() else {
        return Ok(());
    };
    let decision = CodexDecision::Rendered {
        call_id: call_id.to_owned(),
        items: items.to_vec(),
    };
    let fact = decided(facts, steps.operation_id(), decision)?;
    facts.commit(fact).await?;
    crate::sim::committed().await;
    Ok(())
}

pub(super) async fn settled_output(
    steps: &ExecutionSteps,
    call_id: &str,
) -> Result<Option<ResponseItem>> {
    let Some(facts) = steps.facts() else {
        return Ok(None);
    };
    facts
        .read({
            let id = call_id.to_owned();
            move |fold| fold.settled_output(&id).cloned()
        })
        .await
}

pub(super) async fn settled_aborts(
    steps: &ExecutionSteps,
    tools: Option<&ToolRuntime>,
    open: Vec<String>,
) -> Result<HashMap<String, ResponseItem>> {
    let Some(facts) = steps.facts() else {
        return Ok(HashMap::new());
    };
    let reconciles = facts.reconciles();
    let unanswered = facts
        .read(move |fold| {
            open.into_iter()
                .filter(|id| {
                    fold.open_call(id)
                        .is_some_and(|call| (call.intended || reconciles) && !call.output)
                })
                .collect::<Vec<_>>()
        })
        .await?;
    if unanswered.is_empty() {
        return Ok(HashMap::new());
    }
    let mut abandoned = Vec::new();
    if let Some(tools) = tools {
        for id in &unanswered {
            if tools
                .abandon(id)
                .await
                .map_err(NanocodeError::InvalidExecutionPolicy)?
                .is_some()
            {
                abandoned.push(id.clone());
            }
        }
    }
    facts.refresh().await?;
    let settled = facts
        .read(move |fold| {
            unanswered
                .iter()
                .filter_map(|id| Some((id.clone(), fold.settled_output(id).cloned()?)))
                .collect::<HashMap<_, _>>()
        })
        .await?;
    if abandoned.iter().any(|id| !settled.contains_key(id)) {
        return Err(NanocodeError::InvalidExecutionPolicy(
            "a Codex call the runtime abandoned has no result in its fact log".into(),
        ));
    }
    Ok(settled)
}

pub(super) fn named_outputs(
    call_id: &str,
    tokens: usize,
    items: Vec<ResponseItem>,
) -> Vec<ResponseItem> {
    items
        .into_iter()
        .enumerate()
        .filter_map(|(at, item)| {
            crate::client::session::folded_item(item, tokens, &format!("{call_id}:{at}"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::responses::{ContentItem, MessageRole};
    use crate::durability::CodexExtract;
    use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
    use nanocode_gates::{GateConfig, GateFacts, Policy, SharedGates, Window};
    use nanocode_types::turn_types::EffectClass;

    struct ReadOnlyTools;

    impl nanocode_gates::Tools for ReadOnlyTools {
        fn effect(&self, _tool: &str) -> EffectClass {
            EffectClass::None
        }
    }

    fn canonical_user(text: &str) -> ResponseItem {
        ResponseItem::message(MessageRole::User, [ContentItem::input_text(text)])
    }

    fn reasoning_item(id: &str) -> ResponseItem {
        serde_json::from_value(serde_json::json!({
            "type": "reasoning",
            "id": id,
            "summary": [{"type": "summary_text", "text": "thinking"}]
        }))
        .unwrap()
    }

    fn function_call_item(call_id: &str) -> ResponseItem {
        serde_json::from_value(serde_json::json!({
            "type": "function_call",
            "id": format!("fc_{call_id}"),
            "call_id": call_id,
            "name": "probe",
            "arguments": "{}"
        }))
        .unwrap()
    }

    fn is_turn_aborted(item: &ResponseItem) -> bool {
        serde_json::to_string(item)
            .unwrap()
            .contains("<turn_aborted>")
    }

    #[test]
    fn interrupted_cancel_preserves_output_and_marker_when_custom_reasoning_is_omitted() {
        let rt = nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let model = Model::Custom(nanocode_types::CustomModel::new("custom-model"));
            let mut config = ModelConfig::for_sim(model);
            config.omit_custom_model_reasoning = true;

            for reasoning_count in [1usize, 2, 3] {
                let store: SharedGates = Arc::new(MemoryGates::new());
                let gate_facts = GateFacts::new(GateConfig {
                    store,
                    policy: Policy {
                        codec: Codec::Plain,
                        at_risk: Default::default(),
                        seen: Window::Turns(16),
                        thinking: ThinkingRetention::Session,
                    },
                    extract: Arc::new(CodexExtract::new(false, Vec::new())),
                    tools: Arc::new(ReadOnlyTools),
                    workspace: None,
                });
                let log = gate_facts.log(&format!("session-{reasoning_count}"));
                let facts = CodexFacts::open(log.clone())
                    .unwrap()
                    .keeping_only_facts(true);

                let mut history = vec![canonical_user("turn 1")];
                for index in 0..reasoning_count {
                    history.push(reasoning_item(&format!("rs_{index}")));
                }
                history.push(ResponseItem::message(
                    MessageRole::Assistant,
                    [ContentItem::output_text("done")],
                ));
                let mut conversation = ConversationState::new(canonical_user("context"), history);
                let initial_sent = conversation.managed.generation_request().full().clone();
                sync_facts(
                    &facts,
                    FactRequest {
                        host_binding: None,
                        template: serde_json::Map::new(),
                        tool_output_tokens: 10_000,
                        prefix: Arc::from([]),
                        prefix_settings: None,
                        sent: initial_sent,
                        render: None,
                        context: None,
                        settings: None,
                        reasoning: None,
                        continued: None,
                        turn: "turn-1".to_owned(),
                    },
                )
                .await
                .unwrap();

                conversation.append([canonical_user("turn 2")]);
                let request = conversation.managed.generation_request();
                let sent = super::super::responses::sent_history(&request, model, &config);
                sync_facts(
                    &facts,
                    FactRequest {
                        host_binding: None,
                        template: serde_json::Map::new(),
                        tool_output_tokens: 10_000,
                        prefix: Arc::from([]),
                        prefix_settings: None,
                        sent: sent.full().clone(),
                        render: None,
                        context: None,
                        settings: None,
                        reasoning: None,
                        continued: None,
                        turn: "turn-2".to_owned(),
                    },
                )
                .await
                .unwrap();

                let fold_len = facts.read(|fold| fold.history().len()).await.unwrap();
                assert_eq!(
                    fold_len + reasoning_count,
                    conversation.managed.history_len()
                );

                let call = function_call_item("call_1");
                conversation.append([call.clone()]);
                fact_model(
                    &facts,
                    "turn-2",
                    "resp_2",
                    Some("custom-model"),
                    Some("completed"),
                    &[call],
                    None,
                    false,
                    None,
                    None,
                    None,
                    None,
                )
                .await
                .unwrap();

                let aborted = function_tool_output(
                    "call_1".to_owned(),
                    nanocode_code_mode::contract::ToolOutputBody::Text(
                        "aborted by user after 0.1s".into(),
                    ),
                );
                append_interrupted_facts(&facts, "turn-2", &mut conversation, vec![aborted], 0)
                    .await
                    .unwrap();

                let live: Vec<_> = conversation.managed.history().cloned().collect();
                let live_tail = &live[live.len() - 2..];
                assert!(
                    matches!(
                        &live_tail[0],
                        ResponseItem::FunctionCallOutput { call_id, .. } if call_id.as_ref() == "call_1"
                    ),
                    "R={reasoning_count}: live history dropped tool output: {live_tail:?}"
                );
                assert!(
                    is_turn_aborted(&live_tail[1]),
                    "R={reasoning_count}: live history dropped turn_aborted: {live_tail:?}"
                );

                let reopened = nanocode_durability::facts::fold_facts::<CodexFold>(&*log)
                    .await
                    .unwrap();
                let reopened_history = reopened.state().resumable_history();
                let reopened_tail = &reopened_history[reopened_history.len() - 2..];
                assert!(
                    matches!(
                        &reopened_tail[0],
                        ResponseItem::FunctionCallOutput { call_id, .. } if call_id.as_ref() == "call_1"
                    ),
                    "R={reasoning_count}: reopened fold dropped tool output: {reopened_tail:?}"
                );
                assert!(
                    is_turn_aborted(&reopened_tail[1]),
                    "R={reasoning_count}: reopened fold dropped turn_aborted: {reopened_tail:?}"
                );
            }
        });
    }
}
