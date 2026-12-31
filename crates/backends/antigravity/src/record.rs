use crate::driver::Inner;
use crate::facts::AntigravityFacts;
use crate::fold::{AntigravityDecision, Compaction, Counters, Summary, Tail};
use nanocode_agent_core::{NanocodeError, Result};
use nanocode_backend_antigravity_client::{Content, InlineData, Part};
use nanocode_durability::facts::{
    Base, Decision, EffectResult, Fact, FoldError, Input, InputKind, Intent, IntentTarget,
    ModelOut, OwnedFact,
};
use nanocode_tool_host::{
    ToolOutput,
    context_steps::ContextStepHeader,
    contract::{ToolOutputBody, ToolOutputContent},
};
use nanocode_types::ImageDetail;
use serde::Serialize;
use serde_json::{Value, json, value::RawValue};
use std::sync::Arc;

fn policy(error: impl std::fmt::Display) -> NanocodeError {
    NanocodeError::InvalidExecutionPolicy(error.to_string())
}

fn raw(value: &impl Serialize) -> Result<Box<RawValue>> {
    serde_json::value::to_raw_value(value)
        .map_err(|error| policy(format!("an antigravity fact does not encode: {error}")))
}

const fn steer_input(
    turn: String,
    id: String,
    value: Box<RawValue>,
    metadata: Box<RawValue>,
) -> OwnedFact<AntigravityDecision> {
    Fact::Input(Input {
        turn,
        kind: InputKind::Steer {
            message_id: Some(id),
        },
        value,
        metadata,
        hand: None,
        first: None,
        session_id: None,
        item_id: None,
    })
}

fn decided(
    facts: &AntigravityFacts,
    turn: &str,
    decision: AntigravityDecision,
) -> Result<OwnedFact<AntigravityDecision>> {
    decided_by(facts.keeps_only_facts(), turn, decision)
}

pub(crate) fn decided_by(
    only: bool,
    turn: &str,
    decision: AntigravityDecision,
) -> Result<OwnedFact<AntigravityDecision>> {
    let gated = matches!(
        decision,
        AntigravityDecision::Settings { .. }
            | AntigravityDecision::Compacting(_)
            | AntigravityDecision::CompactingTail(_)
            | AntigravityDecision::Template(_)
    ) && !crate::sim::mutated(crate::sim::Mutation::FactsCompactionSpliced);
    if !only || gated {
        return Ok(Fact::Decision(Decision::Backend(decision)));
    }
    Ok(Fact::Input(Input {
        turn: turn.to_owned(),
        kind: InputKind::Harness,
        value: raw(&decision)?,
        metadata: raw(&())?,
        hand: None,
        first: None,
        session_id: None,
        item_id: None,
    }))
}

fn index(at: usize) -> Result<u32> {
    u32::try_from(at).map_err(|_| policy("antigravity contents outgrow u32 entries"))
}

fn prompted(text: &str, added: &[Content]) -> Option<AntigravityDecision> {
    if crate::sim::mutated(crate::sim::Mutation::FactsPromptTwice) {
        return None;
    }
    added.iter().enumerate().find_map(|(at, content)| {
        let [part] = content.parts.as_slice() else {
            return None;
        };
        let rendered = part.text.as_deref().filter(|_| content.role == "user")?;
        if *part != Part::text(rendered.to_owned()) {
            return None;
        }
        let (time, settings) = crate::prompts::request_parts(text, rendered)?;
        Some(AntigravityDecision::Prompted {
            before: added[..at].to_vec(),
            time,
            settings,
            after: added[at + 1..].to_vec(),
        })
    })
}

fn body(part: &Part) -> Option<&str> {
    part.function_response
        .as_ref()?
        .response
        .as_object()?
        .values()
        .next()?
        .as_str()
}

fn appended(
    held: &Content,
    sent: &Content,
    after: &[Content],
    prefix: Option<&ContextStepHeader>,
) -> Option<AntigravityDecision> {
    if crate::sim::mutated(crate::sim::Mutation::FactsRoundSpliced)
        || held.role != sent.role
        || held.parts.len() != sent.parts.len()
    {
        return None;
    }
    let mut rebuilt = held.clone();
    if let Some(header) = prefix
        && !crate::turn::prepend(Arc::make_mut(&mut rebuilt.parts).as_mut_slice(), header)
    {
        return None;
    }
    let (last, earlier) = rebuilt.parts.split_last()?;
    let (now, before) = sent.parts.split_last()?;
    if earlier != before {
        return None;
    }
    let suffix = body(now)?.strip_prefix(body(last)?)?;
    let mut extended = last.clone();
    crate::turn::append(
        &mut extended,
        &nanocode_backend_antigravity_tools::system_message(
            nanocode_backend_antigravity_tools::REMINDER,
        ),
    );
    let reminder = body(&extended)?.strip_prefix(body(last)?)?;
    let (text, reminder) = match suffix.strip_suffix(reminder) {
        Some(text) => (text, true),
        None => (suffix, false),
    };
    let same = crate::fold::appended_to(&mut rebuilt, text, reminder) && rebuilt == *sent;
    same.then(|| AntigravityDecision::Appended {
        prefix: prefix.cloned(),
        text: text.to_owned(),
        reminder,
        after: after.to_vec(),
    })
}

pub(crate) fn decision(
    (contents, prompt): (&[Content], Option<&str>),
    sent: &[Content],
    ready: bool,
) -> Result<Option<AntigravityDecision>> {
    let from = contents
        .iter()
        .zip(sent)
        .take_while(|(left, right)| left == right)
        .count();
    if ready
        && from + 1 == contents.len()
        && let (Some(held), Some(now)) = (contents.get(from), sent.get(from))
        && let Some(decision) = appended(held, now, &sent[from + 1..], None)
    {
        return Ok(Some(decision));
    }
    if from == contents.len() && ready {
        let added = &sent[from..];
        if added.is_empty() {
            return Ok(None);
        }
        return Ok(Some(
            prompt
                .and_then(|text| prompted(text, added))
                .unwrap_or_else(|| AntigravityDecision::Contents(added.to_vec())),
        ));
    }
    let kept = contents[from..]
        .iter()
        .rev()
        .zip(sent[from..].iter().rev())
        .take_while(|(left, right)| left == right)
        .count();
    Ok(Some(AntigravityDecision::Splice {
        context_step: None,
        from: index(from)?,
        to: index(contents.len() - kept)?,
        contents: sent[from..sent.len() - kept].to_vec(),
    }))
}

pub(crate) fn call_ids(turn: &str, call_index: u64, parts: &[Part]) -> Vec<String> {
    parts
        .iter()
        .filter_map(|part| part.function_call.as_ref())
        .enumerate()
        .map(|(position, call)| {
            call.id
                .clone()
                .unwrap_or_else(|| format!("{turn}-{call_index}-{position}"))
        })
        .collect()
}

pub(crate) async fn import_base(
    facts: &AntigravityFacts,
    state: &str,
    payload: &Value,
) -> Result<()> {
    if facts.seq().await? != 0 {
        return Ok(());
    }
    let base = Fact::Base(Base {
        state: state.to_owned(),
        revision: 0,
        checkpoint: raw(payload)?,
    });
    facts.commit(base).await.map(drop)
}

pub(crate) struct SettledResult {
    pub(crate) key: &'static str,
    pub(crate) body: String,
    pub(crate) parts: Vec<Part>,
    pub(crate) raw: bool,
}

pub(crate) fn answer(part: &Part) -> Option<(&'static str, String)> {
    let response = part.function_response.as_ref()?;
    let (key, body) = response.response.as_object()?.iter().next()?;
    let body = body
        .as_str()
        .map_or_else(|| body.to_string(), str::to_owned);
    Some((if key == "error" { "error" } else { "output" }, body))
}

fn tool_output(key: &str, text: &str, parts: &[Part]) -> ToolOutput {
    if parts.is_empty() {
        return match key {
            "error" => ToolOutput::error(text),
            _ => ToolOutput::text(text),
        };
    }
    let mut items = Vec::with_capacity(parts.len() + 1);
    if !text.is_empty() {
        items.push(ToolOutputContent::InputText {
            text: text.to_owned(),
        });
    }
    for part in parts {
        if let Some(inline) = &part.inline_data {
            items.push(media(&inline.mime_type, media_url(inline)));
        }
    }
    let mut output = match key {
        "error" => ToolOutput::error(""),
        _ => ToolOutput::text(""),
    };
    output.output = ToolOutputBody::Content(items);
    output
}

fn media_url(inline: &InlineData) -> String {
    if nanocode_durability::BlobUrl::is_blob_url(&inline.data) {
        inline.data.clone()
    } else {
        format!("data:{};base64,{}", inline.mime_type, inline.data)
    }
}

fn media(mime_type: &str, url: String) -> ToolOutputContent {
    if mime_type.starts_with("image/") {
        ToolOutputContent::InputImage {
            image_url: url,
            detail: ImageDetail::Auto,
        }
    } else {
        ToolOutputContent::InputFile {
            file_data: url,
            filename: None,
            detail: None,
        }
    }
}

pub(crate) fn event_result(text: &str, parts: &[Part], mask_images: bool) -> Value {
    if parts.is_empty() || crate::sim::mutated(crate::sim::Mutation::ToolResultPartsDropped) {
        return Value::String(text.to_owned());
    }
    let mut items = Vec::with_capacity(parts.len() + 1);
    if !text.is_empty() {
        items.push(event_text(text));
    }
    for part in parts {
        if let Some(text) = &part.text {
            items.push(event_text(text));
        }
        if let Some(inline) = &part.inline_data {
            items.push(event_media(inline, mask_images));
        }
    }
    Value::Array(items)
}

fn event_text(text: &str) -> Value {
    json!(ToolOutputContent::InputText {
        text: text.to_owned(),
    })
}

fn event_media(inline: &InlineData, mask_images: bool) -> Value {
    let bytes = inline.data.len();
    let provider_only = mask_images
        && inline.mime_type.starts_with("image/")
        && !crate::sim::mutated(crate::sim::Mutation::ProviderImageExposed);
    let omitted = (provider_only || bytes > crate::event_media::EVENT_INLINE_BYTES)
        && !nanocode_durability::BlobUrl::is_blob_url(&inline.data)
        && !crate::sim::mutated(crate::sim::Mutation::ToolResultBase64Kept);
    let url = match omitted {
        true => crate::event_media::redacted_data_url(&inline.mime_type, bytes),
        false => media_url(inline),
    };
    let mut item = json!(media(&inline.mime_type, url));
    if omitted && let Some(object) = item.as_object_mut() {
        object.insert("encoded_bytes".to_owned(), Value::from(bytes));
    }
    item
}

impl Inner {
    pub(crate) async fn recorded(&self, turn: &str, call: u32) -> Result<bool> {
        let Some(facts) = &self.config.facts else {
            return Ok(false);
        };
        let turn = turn.to_owned();
        facts.read(move |fold| fold.answered(&turn, call)).await
    }

    pub(crate) async fn fact_context_result(
        &self,
        turn: &str,
        content: &Content,
        header: ContextStepHeader,
    ) -> Result<()> {
        let Some(facts) = &self.config.facts else {
            return Ok(());
        };
        let sent = content.clone();
        let only = facts.keeps_only_facts();
        let turn = turn.to_owned();
        facts
            .commit_with(Arc::new(move |fold| {
                let Some((last, earlier)) = fold.contents().split_last().filter(|_| fold.ready())
                else {
                    return Err(FoldError::Encode(
                        "antigravity context prefix needs a settled result".into(),
                    ));
                };
                if last == &sent && fold.context_step() == header.step {
                    return Ok(None);
                }
                let decision = match appended(last, &sent, &[], Some(&header)) {
                    Some(decision) => decision,
                    _ => AntigravityDecision::Splice {
                        context_step: Some(header.step),
                        from: index(earlier.len())
                            .map_err(|error| FoldError::Encode(error.to_string()))?,
                        to: index(fold.contents().len())
                            .map_err(|error| FoldError::Encode(error.to_string()))?,
                        contents: vec![sent.clone()],
                    },
                };
                decided_by(only, &turn, decision)
                    .map(Some)
                    .map_err(|error| FoldError::Encode(error.to_string()))
            }))
            .await
            .map(drop)
    }

    pub(crate) async fn sync_facts(&self, turn: &str, contents: &Arc<Vec<Content>>) -> Result<()> {
        let Some(facts) = &self.config.facts else {
            return Ok(());
        };
        if crate::sim::mutated(crate::sim::Mutation::FactSyncSkipped) {
            return Ok(());
        }
        self.sync_template(facts, turn).await?;
        if facts.keeps_only_facts() {
            self.sync_settings(facts, turn).await?;
        }
        let sent = Arc::clone(contents);
        let stale = Arc::clone(contents);
        let changed = facts
            .read(move |fold| {
                decision((fold.contents(), None), &stale, fold.ready()).map(|now| now.is_some())
            })
            .await??;
        if !changed {
            return Ok(());
        }
        let only = facts.keeps_only_facts();
        let turn = turn.to_owned();
        facts
            .commit_batch_with(move |fold| {
                let prompt = fold.prompted(&turn).filter(|_| only);
                let Some(now) = decision((fold.contents(), prompt), &sent, fold.ready())
                    .map_err(|error| FoldError::Encode(error.to_string()))?
                else {
                    return Ok(Vec::new());
                };
                let mut batch = Vec::new();
                if only {
                    for (id, input) in fold.placing(&sent) {
                        let value = RawValue::from_string(input)
                            .map_err(|error| FoldError::Encode(error.to_string()))?;
                        batch.push(steer_input(
                            turn.clone(),
                            id,
                            value,
                            RawValue::NULL.to_owned(),
                        ));
                    }
                }
                batch.push(
                    decided_by(only, &turn, now)
                        .map_err(|error| FoldError::Encode(error.to_string()))?,
                );
                Ok(batch)
            })
            .await
    }

    pub(crate) async fn fact_summary(
        &self,
        turn: &str,
        template: crate::fold::PinnedTemplate,
        (text, counters): (String, Counters),
        requests: Vec<String>,
        within: bool,
        tail: Option<Tail>,
    ) -> Result<()> {
        let Some(facts) = &self.config.facts else {
            return Ok(());
        };
        let only = facts.keeps_only_facts();
        let head = decided_by(only, turn, AntigravityDecision::Template(template))?;
        let summary = Fact::ModelOut(ModelOut {
            turn: turn.to_owned(),
            response: raw(&Summary {
                text,
                counters: Some(counters),
            })?,
            content: None,
            duration_ns: None,
            attempt: None,
            time_to_first_event_ns: None,
            time_to_first_output_ns: None,
            replayed: false,
        });
        let settings = (self.config.model.clone(), self.thinking());
        let fast_mode = self.fast_mode();
        let turn = turn.to_owned();
        let window = facts.resend_turns;
        facts
            .commit_batch_with(move |fold| {
                let call = within.then(|| fold.answered_call(&turn)).flatten();
                let mut compaction = Compaction::new(
                    requests.clone(),
                    settings.clone(),
                    fast_mode,
                    (within.then(|| turn.clone()), call),
                    fold.placed_steers(window),
                );
                compaction.retain_withdrawn(fold, window);
                let decision = match &tail {
                    Some(tail) => AntigravityDecision::CompactingTail(Box::new(
                        crate::fold::TailCompaction::new(compaction, tail.clone()),
                    )),
                    None => AntigravityDecision::Compacting(compaction),
                };
                let cut = decided_by(only, &turn, decision)
                    .map_err(|error| FoldError::Encode(error.to_string()))?;
                Ok(vec![head.clone(), cut, summary.clone()])
            })
            .await
    }

    async fn sync_template(&self, facts: &AntigravityFacts, turn: &str) -> Result<()> {
        let pinned = self.pinned.get();
        let held = Arc::clone(&pinned);
        let recorded = facts
            .read(move |fold| fold.template() == Some(&held.template))
            .await?;
        if recorded {
            return Ok(());
        }
        let decision = AntigravityDecision::Template(pinned.template.clone());
        facts
            .commit(decided(facts, turn, decision)?)
            .await
            .map(drop)
    }

    async fn sync_settings(&self, facts: &AntigravityFacts, turn: &str) -> Result<()> {
        let model = self.config.model.clone();
        let thinking = self.thinking();
        let fast_mode = self.fast_mode();
        let held = model.clone();
        let changed = facts
            .read(move |fold| {
                fold.settings() != Some(&(held, thinking)) || fold.fast_mode() != fast_mode
            })
            .await?;
        if !changed {
            return Ok(());
        }
        let decision = AntigravityDecision::Settings {
            model,
            thinking,
            fast_mode,
        };
        facts
            .commit(decided(facts, turn, decision)?)
            .await
            .map(drop)
    }

    pub(crate) async fn seed_fork(&self) -> Result<()> {
        use crate::sim::{Mutation, mutated};
        if mutated(Mutation::FactsForkSeedSkipped) {
            return Ok(());
        }
        let facts = self
            .config
            .facts
            .as_ref()
            .filter(|facts| facts.keeps_only_facts())
            .ok_or(NanocodeError::BackendContract {
                detail: "a facts-only fork carries a fact log",
            })?;
        let settled = self.settled.get();
        if settled.contents.is_empty() {
            return Err(NanocodeError::ForkBeforeCompletedTurn);
        }
        let template = AntigravityDecision::Template(self.pinned.get().template.clone());
        let settings = AntigravityDecision::Settings {
            model: self.config.model.clone(),
            thinking: self.thinking(),
            fast_mode: self.fast_mode(),
        };
        let mut seed = vec![
            decided(facts, "", template)?,
            decided(facts, "", settings)?,
            decided(facts, "", Self::fork_contents(&settled))?,
        ];
        let requests = self.inherited_requests(&settled);
        if !requests.is_empty() {
            let requests = AntigravityDecision::Requests(requests.to_vec());
            seed.push(decided(facts, "", requests)?);
        }
        facts
            .commit_batch_with(move |fold| {
                if !fold.inherits() && !mutated(Mutation::FactsForkOverHistory) {
                    return Err(FoldError::Encode(
                        "a fork opened on a session that already holds history".to_owned(),
                    ));
                }
                Ok(seed.clone())
            })
            .await?;
        facts.seal_initial().await
    }

    fn fork_contents(state: &crate::driver::State) -> AntigravityDecision {
        AntigravityDecision::Splice {
            context_step: (state.context_step != 0).then_some(state.context_step),
            from: 0,
            to: 0,
            contents: state.contents.as_ref().clone(),
        }
    }

    fn inherited_requests<'a>(&self, state: &'a crate::driver::State) -> &'a [String] {
        if crate::sim::mutated(crate::sim::Mutation::FactsForkRequestsDropped) {
            return &[];
        }
        let inherited = crate::fold::inherited(&state.requests, &state.contents);
        let keep = self.profile.get().max_user_requests;
        &inherited[inherited.len().saturating_sub(keep)..]
    }

    pub(crate) async fn sync_inherited(
        &self,
        turn: &str,
        state: &crate::driver::State,
    ) -> Result<()> {
        if !self.facts_only() {
            return Ok(());
        }
        let kept = self.inherited_requests(state);
        let Some(facts) = self
            .config
            .facts
            .as_ref()
            .filter(|_| !kept.is_empty() || state.context_step != 0)
        else {
            return Ok(());
        };
        if !facts.read(crate::fold::AntigravityFold::inherits).await? {
            return Ok(());
        }
        if state.context_step != 0 {
            let seed = Self::fork_contents(state);
            facts.commit(decided(facts, turn, seed)?).await?;
        }
        if !kept.is_empty() {
            self.fact_requests(turn, kept).await?;
        }
        Ok(())
    }

    pub(crate) async fn fact_requests(&self, turn: &str, requests: &[String]) -> Result<()> {
        let Some(facts) = self
            .config
            .facts
            .as_ref()
            .filter(|facts| facts.keeps_only_facts())
        else {
            return Ok(());
        };
        let decision = AntigravityDecision::Requests(requests.to_vec());
        facts
            .commit(decided(facts, turn, decision)?)
            .await
            .map(drop)
    }

    pub(crate) async fn fact_steer(
        &self,
        turn: &str,
        message_id: &str,
        after: u32,
        prompt: &nanocode_agent_core::input::Prompt,
    ) -> Result<()> {
        let Some(facts) = self
            .config
            .facts
            .as_ref()
            .filter(|facts| facts.keeps_only_facts())
        else {
            return Ok(());
        };
        if crate::sim::mutated(crate::sim::Mutation::FactsSteerUnwritten) {
            return Ok(());
        }
        if matches!(
            crate::steers::held(facts, message_id).await?,
            Some(crate::steers::Held::Seen)
        ) {
            return Ok(());
        }
        let message_id = message_id.to_owned();
        let turn = turn.to_owned();
        let value = raw(prompt)?;
        let metadata = raw(&json!({"staged": true,"accepted_after_model_call_index": after}))?;
        facts
            .commit_with(Arc::new(move |fold| match fold.steer(&message_id) {
                None | Some(crate::fold::SteerReceipt::Withdrawn(_)) => Ok(Some(steer_input(
                    turn.clone(),
                    message_id.clone(),
                    value.clone(),
                    metadata.clone(),
                ))),
                Some(_) => Ok(None),
            }))
            .await
            .map(drop)
    }

    pub(crate) async fn fact_model(
        &self,
        turn: &str,
        call: u32,
        parts: &[Part],
        ids: &[String],
        (counters, output_tokens): (Counters, u64),
        model_duration_ns: Option<u64>,
        model_time_to_first_event_ns: Option<u64>,
        model_time_to_first_output_ns: Option<u64>,
    ) -> Result<()> {
        let Some(facts) = &self.config.facts else {
            return Ok(());
        };
        let reply = match facts.keeps_only_facts() {
            true => json!({
                "call": call,
                "parts": parts,
                "ids": ids,
                "counters": counters,
                "output_tokens": output_tokens,
            }),
            false => json!({"call": call, "parts": parts, "ids": ids}),
        };
        let fact = Fact::ModelOut(ModelOut {
            turn: turn.to_owned(),
            response: raw(&reply)?,
            content: None,
            duration_ns: model_duration_ns,
            attempt: Some("1".to_owned()),
            time_to_first_event_ns: model_time_to_first_event_ns,
            time_to_first_output_ns: model_time_to_first_output_ns,
            replayed: false,
        });
        facts.commit(fact).await.map(drop)
    }

    pub(crate) async fn undispatched(&self, call_id: &str, tool: &str) -> Result<bool> {
        let Some(facts) = &self.config.facts else {
            return Ok(false);
        };
        let intended = self.intended(call_id).await?;
        Ok(match intended {
            Some(false) => true,
            Some(true) => !self.config.nano.is_cell(tool) && facts.proves_undispatched(),
            None => false,
        })
    }

    pub(crate) async fn intended(&self, call_id: &str) -> Result<Option<bool>> {
        let Some(facts) = &self.config.facts else {
            return Ok(None);
        };
        let id = call_id.to_owned();
        facts
            .read(move |fold| fold.open_call(&id).map(|call| call.intended))
            .await
    }

    pub(crate) async fn fact_intent(
        &self,
        turn: &str,
        call_id: &str,
        tool: &str,
        allow_intended: bool,
    ) -> Result<()> {
        let cell = self.config.nano.is_cell(tool);
        let Some(facts) = &self.config.facts else {
            return Ok(());
        };
        let id = call_id.to_owned();
        let open = facts
            .read(move |fold| fold.open_call(&id).map(|call| (call.block, call.intended)))
            .await?;
        let block = match open {
            Some((block, false)) => block,
            Some((_, true)) if allow_intended || (!cell && facts.proves_undispatched()) => {
                return Ok(());
            }
            Some((_, true)) | None => {
                return Err(policy(
                    "the antigravity fact log holds no open call for a tool about to run",
                ));
            }
        };
        let fact = Fact::Intent(Intent {
            turn: Some(turn.to_owned()),
            call_id: call_id.to_owned(),
            tool: tool.to_owned(),
            target: IntentTarget::ToolUse(block),
            cell,
        });
        facts.commit(fact).await.map(drop)
    }

    pub(crate) async fn fact_result(
        &self,
        call_id: &str,
        (key, body): (&str, &str),
        parts: &[Part],
        wrapped: Option<&(String, crate::fold::Wrap)>,
        tool_name: Option<&str>,
        tool_duration_ns: Option<u64>,
    ) -> Result<()> {
        let Some(facts) = &self.config.facts else {
            return Ok(());
        };
        let id = call_id.to_owned();
        let only = facts.keeps_only_facts();
        let open = facts
            .read(move |fold| {
                fold.open_call(&id)
                    .is_some_and(|call| (only || call.intended) && !call.answered)
            })
            .await?;
        if !open {
            return Ok(());
        }
        let wrapped = wrapped
            .filter(|_| only && !crate::sim::mutated(crate::sim::Mutation::FactsResultFormatted));
        let text = wrapped.map_or(body, |(raw, _)| raw.as_str());
        let output = tool_output(key, text, parts);
        let mut wire = output.into_wire().map_err(policy)?;
        wire.metadata = match wrapped {
            Some((_, wrap)) => Some(wrap.metadata().map_err(policy)?),
            None if only => {
                Some(RawValue::from_string(crate::fold::FORMATTED.to_owned()).map_err(policy)?)
            }
            None => None,
        };
        let status_str = match key {
            "error" => "failed",
            _ => "completed",
        };
        let fact = Fact::EffectResult(EffectResult {
            call_id: call_id.to_owned(),
            output: raw(&wire)?,
            duration_ns: tool_duration_ns,
            status: Some(status_str.to_owned()),
            tool: tool_name.map(str::to_owned),
            structured_result: None,
        });
        facts.commit(fact).await.map(drop)
    }

    pub(crate) async fn settled_result(&self, call_id: &str) -> Result<Option<SettledResult>> {
        let Some(facts) = &self.config.facts else {
            return Ok(None);
        };
        let id = call_id.to_owned();
        facts
            .read(move |fold| {
                let raw = fold.raw(&id);
                let settled = fold.settled(&id)?;
                let (key, body) = answer(settled)?;
                let parts = settled
                    .function_response
                    .as_ref()
                    .map(|response| response.parts.clone())
                    .unwrap_or_default();
                Some(SettledResult {
                    key,
                    body,
                    parts,
                    raw,
                })
            })
            .await
    }

    pub(crate) async fn abandon_calls(&self, ids: Vec<String>) -> Result<Vec<Option<Part>>> {
        let Some(facts) = self.config.facts.as_ref().filter(|_| !ids.is_empty()) else {
            return Ok(Vec::new());
        };
        let reconciles = facts.reconciles()
            && !crate::sim::mutated(crate::sim::Mutation::FactsQueuedAbandonSkipped);
        let open = facts
            .read(move |fold| {
                ids.into_iter()
                    .map(|id| {
                        let call = fold
                            .open_call(&id)
                            .filter(|call| (call.intended || reconciles) && !call.answered);
                        (id, call)
                    })
                    .collect::<Vec<_>>()
            })
            .await?;
        let mut abandoned = std::collections::BTreeSet::new();
        for (id, call) in &open {
            if call.is_some()
                && self
                    .config
                    .nano
                    .abandon(id)
                    .await
                    .map_err(policy)?
                    .is_some()
            {
                abandoned.insert(id.clone());
            }
        }
        if reconciles || !abandoned.is_empty() {
            facts.refresh().await?;
        }
        for (id, call) in &open {
            if call.as_ref().is_some_and(|call| call.intended) && !abandoned.contains(id) {
                self.fact_result(
                    id,
                    ("error", crate::turn::INTERRUPTED),
                    &[],
                    None,
                    None,
                    None,
                )
                .await?;
            }
        }
        let results = facts
            .read(move |fold| {
                open.into_iter()
                    .map(|(id, _)| {
                        let result = fold.settled(&id);
                        if result.is_none() && abandoned.contains(&id) {
                            return Err(policy(
                                "an abandoned Gemini call has no result in its fact log",
                            ));
                        }
                        Ok(result.map(|part| (part.clone(), fold.raw(&id))))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .await??;
        Ok(results
            .into_iter()
            .map(|result| result.map(|(part, raw)| if raw { self.reformatted(part) } else { part }))
            .collect())
    }
}
