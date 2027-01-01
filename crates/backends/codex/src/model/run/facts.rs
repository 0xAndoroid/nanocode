use super::*;
use crate::durability::{CodexDecision, CodexFacts, CodexFold, Settings};
use nanocode_durability::facts::{
    Decision, EffectResult, Fact, Input, InputKind, Intent, IntentTarget, ModelOut, OwnedFact,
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

pub(crate) fn index(at: usize) -> Result<u32> {
    u32::try_from(at).map_err(|_| {
        NanocodeError::InvalidExecutionPolicy("a Codex history outgrows u32 items".into())
    })
}

fn synced_history(
    fold: &CodexFold,
    sent: &[&ResponseItem],
    client_authored: &std::collections::BTreeSet<String>,
) -> Result<Vec<CodexDecision>> {
    let history = fold.history();
    let is_client = |item: &ResponseItem| {
        item.id()
            .is_some_and(|id| !id.is_empty() && client_authored.contains(id.as_str()))
    };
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
    let push_runs = |items: &[&ResponseItem], out: &mut Vec<CodexDecision>| {
        let mut at = 0;
        while at < items.len() {
            let client = is_client(items[at]);
            let end = at
                + items[at..]
                    .iter()
                    .take_while(|item| is_client(item) == client)
                    .count();
            let chunk = owned(&items[at..end]);
            out.push(if client {
                CodexDecision::ClientItems(chunk)
            } else {
                CodexDecision::Items(chunk)
            });
            at = end;
        }
    };
    if from == to && fold.ready() {
        let mut decisions = Vec::new();
        push_runs(&sent[from..], &mut decisions);
        return Ok(decisions);
    }
    let inserted = &sent[from..sent.len() - kept];
    if !inserted.iter().any(|item| is_client(item)) {
        return Ok(vec![CodexDecision::Splice {
            from: index(from)?,
            to: index(to - kept)?,
            items: owned(inserted),
        }]);
    }
    let leading = sent[from..]
        .iter()
        .take_while(|item| !is_client(item))
        .count();
    let mut decisions = vec![CodexDecision::Splice {
        from: index(from)?,
        to: index(to)?,
        items: owned(&sent[from..from + leading]),
    }];
    push_runs(&sent[from + leading..], &mut decisions);
    Ok(decisions)
}

struct Synced {
    history: Result<Vec<CodexDecision>>,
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
    pub(super) client_authored: std::collections::BTreeSet<String>,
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
        client_authored,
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
    let (
        synced,
        template,
        prefix,
        prefix_settings,
        sent,
        client_authored,
        render,
        context,
        reasoning,
        continued,
    ) = facts
        .read(move |fold| {
            let items = sent.iter().collect::<Vec<_>>();
            let synced = Synced {
                history: synced_history(fold, &items, &client_authored),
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
                                serde_json::to_string(held).ok().as_deref() != Some(encoded.get())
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
                    fold.continued() != continued.as_ref().map(|(id, sent)| (id.as_str(), *sent))
                }),
            };
            drop(items);
            (
                synced,
                template,
                prefix,
                prefix_settings,
                sent,
                client_authored,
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
    let stale = synced.history?;
    if stale.is_empty() {
        return Ok(());
    }
    if crate::sim::mutated(crate::sim::Mutation::HistoryDiffedStale) {
        for decision in stale {
            facts.commit(decided(facts, &turn, decision)?).await?;
        }
        return Ok(());
    }
    if crate::sim::mutated(crate::sim::Mutation::SplitHistorySync) {
        for (index, decision) in stale.into_iter().enumerate() {
            if index > 0 {
                nanocode_platform::sleep(std::time::Duration::from_millis(1)).await;
            }
            facts.commit(decided(facts, &turn, decision)?).await?;
        }
        return Ok(());
    }
    drop(stale);
    let only = facts.keeps_only_facts();
    facts
        .commit_batch_with(move |fold| {
            let sent = sent.iter().collect::<Vec<_>>();
            synced_history(fold, &sent, &client_authored)?
                .into_iter()
                .map(|decision| decided_by(only, &turn, decision))
                .collect()
        })
        .await
}

pub(super) async fn fact_context_overflow(
    steps: Option<&ExecutionSteps>,
    defaults: Option<Settings>,
) -> Result<()> {
    let Some(steps) = steps else {
        return Ok(());
    };
    let Some(facts) = steps.facts().filter(|facts| facts.keeps_only_facts()) else {
        return Ok(());
    };
    let settings = defaults.ok_or_else(|| {
        NanocodeError::InvalidExecutionPolicy("a Codex turn has no session settings".into())
    })?;
    let decision = CodexDecision::Settings(settings.with_force_compaction(true));
    facts
        .commit(decided(facts, steps.operation_id(), decision)?)
        .await?;
    Ok(())
}

fn model_response(
    id: Option<&str>,
    model: Option<&str>,
    status: Option<&str>,
    output: &(impl Serialize + ?Sized),
    usage: Option<&Usage>,
) -> Result<Box<RawValue>> {
    let mut response = serde_json::Map::new();
    if let Some(id) = id {
        response.insert("id".to_owned(), serde_json::Value::String(id.to_owned()));
    }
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
    raw(&serde_json::Value::Object(response))
}

pub(super) struct CompactionFact {
    pub(super) model: Model,
    pub(super) status: String,
    pub(super) usage: Option<Usage>,
}

pub(super) async fn fact_compaction(
    steps: Option<&ExecutionSteps>,
    logical_turn: u64,
    settings: Option<Settings>,
    history: &ResponseHistory,
    candidate: crate::durability::CutTemplate,
    meta: CompactionFact,
) -> Result<()> {
    let Some(steps) = steps else {
        return Ok(());
    };
    let Some(facts) = steps.facts() else {
        return Ok(());
    };
    let turn = steps.operation_id().to_owned();
    let output = history.iter().collect::<Vec<_>>();
    let response = model_response(
        None,
        Some(meta.model.as_str()),
        Some(&meta.status),
        &output,
        meta.usage
            .as_ref()
            .filter(|_| !crate::sim::mutated(crate::sim::Mutation::CompactionUsageDropped)),
    )?;
    facts
        .compaction(move |fold| {
            let compacting =
                fold.staged_cut(candidate.clone(), logical_turn, turn.clone(), settings)?;
            Ok([
                Fact::Decision(Decision::Backend(CodexDecision::Compacting(Box::new(
                    compacting,
                )))),
                Fact::ModelOut(ModelOut {
                    turn: turn.clone(),
                    response: response.clone(),
                    content: None,
                    duration_ns: None,
                    attempt: None,
                    time_to_first_event_ns: None,
                    time_to_first_output_ns: None,
                    replayed: false,
                }),
            ])
        })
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
    accepted: Option<ResponseHistory>,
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
    let fact = Fact::ModelOut(ModelOut {
        turn: turn.to_owned(),
        response: model_response(Some(id), model, status, output, usage)?,
        content: None,
        duration_ns,
        attempt: attempt.map(|a| format!("{a}")),
        time_to_first_event_ns,
        time_to_first_output_ns,
        replayed,
    });
    let Some(accepted) = accepted else {
        return facts.commit(fact).await.map(drop);
    };
    let only = facts.keeps_only_facts();
    let turn = turn.to_owned();
    facts
        .commit_batch_with(move |fold| {
            let mut batch = Vec::new();
            let mut changed = accepted.iter().enumerate().filter_map(|(at, item)| {
                fold.history()
                    .get(at)
                    .is_none_or(|old| !same(old, item))
                    .then_some(at)
            });
            if let Some(from) = changed.next() {
                let end = changed.last().unwrap_or(from) + 1;
                let splice = CodexDecision::Splice {
                    from: index(from)?,
                    to: index(end.min(fold.history().len()))?,
                    items: accepted.iter_from(from).take(end - from).cloned().collect(),
                };
                batch.push(decided_by(only, &turn, splice)?);
            }
            batch.push(fact);
            Ok(batch)
        })
        .await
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
        .await
        .map(drop)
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
    facts.commit(fact).await.map(drop)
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

pub(super) async fn abandon_open_calls(
    steps: &ExecutionSteps,
    tools: Option<&ToolRuntime>,
    open: Vec<String>,
) -> Result<()> {
    let (Some(facts), Some(tools)) = (steps.facts(), tools) else {
        return Ok(());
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
    let mut abandoned = Vec::new();
    for id in unanswered {
        if tools
            .abandon(&id)
            .await
            .map_err(NanocodeError::InvalidExecutionPolicy)?
            .is_some()
        {
            abandoned.push(id);
        }
    }
    if abandoned.is_empty() {
        return Ok(());
    }
    facts.refresh().await?;
    let settled = facts
        .read(move |fold| abandoned.iter().all(|id| fold.settled_output(id).is_some()))
        .await?;
    if !settled {
        return Err(NanocodeError::InvalidExecutionPolicy(
            "a Codex call the runtime abandoned has no result in its fact log".into(),
        ));
    }
    Ok(())
}

pub(crate) enum StoppedCall {
    Completed {
        call_id: String,
        items: Vec<ResponseItem>,
    },
    Aborted {
        call_id: String,
        tool: String,
        kind: CodeCallKind,
        output: ToolOutputBody,
        duration_ns: u64,
    },
}

impl StoppedCall {
    pub(super) fn into_items(self) -> Vec<ResponseItem> {
        match self {
            Self::Completed { items, .. } => items,
            Self::Aborted {
                call_id,
                kind,
                output,
                ..
            } => vec![tool_output(kind, call_id, &output)],
        }
    }

    fn settled(self, fold: &CodexFold) -> Vec<ResponseItem> {
        let (call_id, items) = match self {
            Self::Completed { call_id, items } => (call_id, items),
            Self::Aborted {
                call_id,
                kind,
                output,
                ..
            } => {
                let item = fold
                    .settled_output(&call_id)
                    .cloned()
                    .unwrap_or_else(|| tool_output(kind, call_id.clone(), &output));
                (call_id, vec![item])
            }
        };
        named_outputs(&call_id, fold.tool_output_tokens(), items)
    }
}

async fn fact_result_unknown(facts: &CodexFacts, turn: &str, call: &StoppedCall) -> Result<()> {
    let StoppedCall::Aborted {
        call_id,
        tool,
        kind,
        output,
        duration_ns,
    } = call
    else {
        return Ok(());
    };
    let id = call_id.clone();
    let open = facts
        .read(move |fold| {
            fold.open_call(&id)
                .is_some_and(|call| call.intended && !call.output)
        })
        .await?;
    if !open {
        return Ok(());
    }
    let wire = ToolOutputWire {
        output: output.clone(),
        success: false,
        structured_result: None,
        metadata: None,
        process_trace: None,
    };
    let fact = Fact::EffectResult(EffectResult {
        call_id: call_id.clone(),
        output: raw(&wire)?,
        duration_ns: Some(*duration_ns),
        status: Some("unknown".to_owned()),
        tool: Some(tool.clone()),
        structured_result: None,
    });
    facts.commit(fact).await?;
    if matches!(kind, CodeCallKind::ToolSearch) {
        let rendered = CodexDecision::Rendered {
            call_id: call_id.clone(),
            items: vec![tool_search_output(call_id.clone(), Vec::new())],
        };
        facts.commit(decided(facts, turn, rendered)?).await?;
    }
    Ok(())
}

pub(super) async fn fact_interrupted(
    facts: &CodexFacts,
    turn: &str,
    history: ResponseHistory,
    client_authored: std::collections::BTreeSet<String>,
    stopped: Vec<StoppedCall>,
) -> Result<Vec<ResponseItem>> {
    if !facts.reconciles() && !crate::sim::mutated(crate::sim::Mutation::CancelLeavesToolUnsettled)
    {
        for call in &stopped {
            fact_result_unknown(facts, turn, call).await?;
        }
    }
    let kept = history.len();
    let only = facts.keeps_only_facts();
    let turn = turn.to_owned();
    facts
        .commit_batch_with(move |fold| {
            let mut marker = turn_aborted();
            assign_missing_response_item_id(&mut marker);
            let outputs = stopped
                .into_iter()
                .flat_map(|call| call.settled(fold))
                .chain([marker])
                .collect::<Vec<_>>();
            let sent = history.iter().chain(&outputs).collect::<Vec<_>>();
            synced_history(fold, &sent, &client_authored)?
                .into_iter()
                .map(|decision| decided_by(only, &turn, decision))
                .collect()
        })
        .await?;
    facts
        .read(move |fold| fold.history().get(kept..).map(<[ResponseItem]>::to_vec))
        .await?
        .ok_or_else(|| {
            NanocodeError::InvalidExecutionPolicy(
                "an interrupted Codex turn is missing from its fact log".into(),
            )
        })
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
