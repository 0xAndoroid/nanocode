use nanocode_agent_core::{ModelSelection, Thinking, compaction::InstalledCompaction};
use nanocode_backend_antigravity_client::{Content, FunctionCall, Part};
use nanocode_durability::facts::{
    Base, BlockRef, Decision, DurableFold, EffectResult, Fact, FoldError, Input, InputKind, Intent,
    IntentTarget, Marker, ModelOut, Seen, TailTurn, TurnStatus,
};
use nanocode_tool_host::{ToolOutput, context_steps::ContextStepHeader, contract::ToolOutputWire};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct PinnedTemplate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_binding: Option<nanocode_agent_core::backend::StagedToolDescription>,
    pub system: String,
    pub declarations: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clearing: Option<(u32, u64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AntigravityDecision {
    Contents(Vec<Content>),
    Splice {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        context_step: Option<u8>,
        from: u32,
        to: u32,
        contents: Vec<Content>,
    },
    Settings {
        model: ModelSelection,
        thinking: Thinking,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        fast_mode: bool,
    },
    Requests(Vec<String>),
    Prompted {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        before: Vec<Content>,
        time: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        settings: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        after: Vec<Content>,
    },
    Compacting(Compaction),
    CompactingTail(Box<TailCompaction>),
    Appended {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prefix: Option<ContextStepHeader>,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        text: String,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        reminder: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        after: Vec<Content>,
    },
    Template(PinnedTemplate),
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Compaction {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    fast_mode: bool,
    requests: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    settings: Option<(ModelSelection, Thinking)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    turn: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    call: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    placed_steers: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    withdrawn: BTreeMap<String, (String, u64)>,
}

impl Compaction {
    pub(crate) fn new(
        requests: Vec<String>,
        settings: (ModelSelection, Thinking),
        fast_mode: bool,
        (turn, call): (Option<String>, Option<u32>),
        placed_steers: Vec<String>,
    ) -> Self {
        Self {
            requests,
            settings: Some(settings),
            fast_mode,
            turn,
            call,
            placed_steers,
            withdrawn: BTreeMap::new(),
        }
    }

    pub(crate) fn retain_withdrawn(&mut self, fold: &AntigravityFold, window: Option<u64>) {
        for (id, steer) in &fold.steers {
            if steer.withdrawn && window.is_none_or(|turns| steer.age < turns) {
                self.withdrawn
                    .insert(id.clone(), (steer.input.clone(), steer.age));
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Tail {
    installed: InstalledCompaction,
    contents: Vec<Content>,
    turns: Vec<TailTurn>,
}

impl Tail {
    pub(crate) const fn new(
        installed: InstalledCompaction,
        contents: Vec<Content>,
        turns: Vec<TailTurn>,
    ) -> Self {
        Self {
            installed,
            contents,
            turns,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TailCompaction {
    compaction: Compaction,
    installed: InstalledCompaction,
    tail: Vec<Content>,
    tail_turns: Vec<TailTurn>,
}

impl TailCompaction {
    pub(crate) fn new(compaction: Compaction, tail: Tail) -> Self {
        Self {
            compaction,
            installed: tail.installed,
            tail: tail.contents,
            tail_turns: tail.turns,
        }
    }
}

#[derive(Clone, Deserialize, Serialize)]
struct Replacing {
    compaction: Compaction,
    tail: Vec<Content>,
    installed: Option<InstalledCompaction>,
}

#[derive(Deserialize, Serialize)]
pub(crate) struct Summary {
    pub(crate) text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) counters: Option<Counters>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
pub struct AntigravityFold {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    fast_mode: bool,
    contents: Vec<Content>,
    answered: Option<(String, u32)>,
    nested: BTreeSet<String>,
    abandoned: BTreeSet<String>,
    settled: Vec<(String, Part)>,
    phase: Phase,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    open: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    counters: Option<Counters>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    settings: Option<(ModelSelection, Thinking)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    requests: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    steers: BTreeMap<String, Steer>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    raw: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prompted: Option<(String, String)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    compacting: Option<Replacing>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    installed: Option<InstalledCompaction>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    instruction_revision: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    template: Option<PinnedTemplate>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub(crate) struct Counters {
    pub(crate) step: u64,
    pub(crate) calls: u64,
    pub(crate) executions: u64,
    pub(crate) streak: u32,
    pub(crate) prompt_tokens: u64,
    #[serde(
        default,
        skip_serializing_if = "nanocode_tool_host::context_steps::is_initial"
    )]
    pub(crate) context_step: u8,
    pub(crate) settings_sent: bool,
    pub(crate) usage: crate::driver::Usage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) call_cost: Option<nanocode_agent_core::UsdAmount>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reported_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) instruction_revision: Option<u64>,
}

#[derive(Clone, Deserialize, Serialize)]
struct Steer {
    input: String,
    text: String,
    placed: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    withdrawn: bool,
    #[serde(default)]
    age: u64,
    #[serde(default)]
    admitted: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    turn: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    revision: Option<u64>,
}

pub(crate) enum SteerReceipt<'a> {
    Placed(&'a str),
    Unplaced(&'a str),
    Withdrawn(&'a str),
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Phase {
    #[default]
    Ready,
    Tools {
        model_out: u64,
        calls: Vec<Call>,
    },
}

pub(crate) const FORMATTED: &str = r#"{"antigravity":"formatted"}"#;

#[derive(Clone, Deserialize, Serialize)]
pub(crate) struct Wrap {
    prefix: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    cut: bool,
}

#[derive(Deserialize, Serialize)]
struct Wrapped {
    antigravity: Wrap,
}

impl Wrap {
    pub(crate) fn external(success: bool) -> Self {
        if success {
            Self::new(String::new(), true)
        } else {
            Self::new("Encountered error in tool execution: ".to_owned(), false)
        }
    }

    pub(crate) const fn new(prefix: String, cut: bool) -> Self {
        Self { prefix, cut }
    }

    pub(crate) fn render(&self, body: &str) -> String {
        self.render_checked(body).0
    }

    pub(crate) fn render_checked(&self, body: &str) -> (String, bool) {
        let joined = format!("{}{body}", self.prefix);
        match self.cut {
            true => {
                let truncated = joined.len() > nanocode_backend_antigravity_tools::TRUNCATE_LIMIT;
                (
                    nanocode_backend_antigravity_tools::truncate(&joined, None),
                    truncated,
                )
            }
            false => (joined, false),
        }
    }

    pub(crate) fn metadata(&self) -> Result<Box<RawValue>, serde_json::Error> {
        serde_json::value::to_raw_value(&Wrapped {
            antigravity: self.clone(),
        })
    }

    fn of(metadata: Option<&RawValue>) -> Option<Self> {
        serde_json::from_str::<Wrapped>(metadata?.get())
            .ok()
            .map(|wrapped| wrapped.antigravity)
    }
}

pub(crate) fn appended_to(content: &mut Content, text: &str, reminder: bool) -> bool {
    if content.role != "user" {
        return false;
    }
    let Some(last) = std::sync::Arc::make_mut(&mut content.parts).last_mut() else {
        return false;
    };
    let Some(serde_json::Value::String(body)) = last
        .function_response
        .as_mut()
        .and_then(|response| response.response.as_object_mut())
        .and_then(|map| map.values_mut().next())
    else {
        return false;
    };
    body.push_str(text);
    if reminder {
        crate::turn::append(
            last,
            &nanocode_backend_antigravity_tools::system_message(
                nanocode_backend_antigravity_tools::REMINDER,
            ),
        );
    }
    true
}

#[derive(Clone, Deserialize, Serialize)]
struct Call {
    id: String,
    call: FunctionCall,
    block: u32,
    intended: bool,
    response: Option<Part>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    raw: bool,
}

pub(crate) struct Seed {
    pub(crate) template: Option<PinnedTemplate>,
    pub(crate) fast_mode: bool,
    pub(crate) settings: Option<(ModelSelection, Thinking)>,
    pub(crate) requests: Vec<String>,
    pub(crate) contents: Vec<Content>,
    pub(crate) counters: Option<Counters>,
}

#[derive(Deserialize, Serialize)]
pub(crate) struct Reply {
    pub(crate) call: u32,
    pub(crate) parts: Vec<Part>,
    pub(crate) ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) counters: Option<Counters>,
}

#[derive(Deserialize)]
struct Checkpoint {
    #[serde(default)]
    pinned_template: Option<PinnedTemplate>,
    #[serde(default)]
    fast_mode: bool,
    #[serde(default)]
    contents: Vec<Content>,
    #[serde(default)]
    thinking: Option<Thinking>,
    #[serde(default)]
    requests: Vec<String>,
    #[serde(default)]
    step: u64,
    #[serde(default)]
    calls: u64,
    #[serde(default)]
    executions: u64,
    #[serde(default)]
    streak: u32,
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    context_step: u8,
    #[serde(default)]
    settings_sent: Option<bool>,
}

pub(crate) struct OpenCall {
    pub(crate) block: BlockRef,
    pub(crate) intended: bool,
    pub(crate) answered: bool,
}

pub(crate) struct Resumed {
    pub(crate) contents: Vec<Content>,
    pub(crate) round: Option<Vec<(Part, bool)>>,
    pub(crate) counters: Option<Counters>,
    pub(crate) answered: Option<(String, u32)>,
    pub(crate) requests: Vec<String>,
    pub(crate) steers: Vec<(String, String)>,
    pub(crate) instruction_revision: Option<u64>,
    pub(crate) installed: Option<InstalledCompaction>,
}

fn rejected(seq: u64, reason: impl Into<String>) -> FoldError {
    FoldError::Rejected {
        seq,
        reason: reason.into(),
    }
}

fn decode<T: serde::de::DeserializeOwned>(
    seq: u64,
    what: &str,
    json: &RawValue,
) -> Result<T, FoldError> {
    serde_json::from_str(json.get()).map_err(|error| FoldError::Decode {
        seq,
        reason: format!("antigravity {what} does not decode: {error}"),
    })
}

pub(crate) struct FoldAnswer {
    pub(crate) key: &'static str,
    pub(crate) body: String,
    pub(crate) parts: Vec<Part>,
}

pub(crate) fn answer(output: ToolOutput) -> FoldAnswer {
    let (body, parts) = crate::nanotools::body_parts(&output.output);
    match output.success {
        true => FoldAnswer {
            key: "output",
            body,
            parts,
        },
        false => FoldAnswer {
            key: "error",
            body,
            parts,
        },
    }
}

pub(crate) fn inherited<'a>(requests: &'a [String], contents: &[Content]) -> &'a [String] {
    let visible = requested(contents).count();
    requests
        .len()
        .checked_sub(visible)
        .and_then(|end| requests.get(..end))
        .unwrap_or_default()
}

fn requested(contents: &[Content]) -> impl Iterator<Item = String> + '_ {
    contents
        .iter()
        .filter(|content| content.role == "user")
        .flat_map(|content| content.parts.iter())
        .filter_map(|part| part.text.as_deref())
        .filter_map(crate::prompts::request_text)
        .map(str::to_owned)
}

impl DurableFold for AntigravityFold {
    const FAMILY: &'static str = crate::harness::FAMILY;
    const FORMAT: u32 = 6;
    type Decision = AntigravityDecision;

    fn apply(&mut self, seq: u64, fact: Seen<'_, AntigravityDecision>) -> Result<(), FoldError> {
        match fact {
            Fact::Base(base) => self.base(seq, &base),
            Fact::ModelOut(out) => self.model_out(seq, &out),
            Fact::Intent(intent) => self.intent(seq, &intent),
            Fact::EffectResult(result) => self.effect_result(seq, &result),
            Fact::Decision(Decision::Backend(decision)) => self.backend(seq, decision),
            Fact::Input(input) => self.input(seq, &input),
            Fact::Marker(Marker::Status {
                turn,
                status: TurnStatus::Finished { outcome, .. },
            }) => {
                for steer in self.steers.values_mut() {
                    if outcome == nanocode_durability::facts::Outcome::Cancelled
                        && !steer.placed
                        && steer.turn.as_deref() == Some(turn.as_str())
                    {
                        steer.withdrawn = true;
                    }
                    if steer.withdrawn || steer.placed {
                        steer.age += 1;
                    }
                }
                if self
                    .prompted
                    .as_ref()
                    .is_some_and(|(prompted, _)| *prompted == turn)
                {
                    self.prompted = None;
                }
                if self.open.as_ref() == Some(&turn) {
                    self.open = None;
                    self.instruction_revision = None;
                    if let Some(counters) = self.counters.as_mut() {
                        counters.executions += 1;
                    }
                }
                Ok(())
            }
            Fact::Decision(_) | Fact::Marker(_) => Ok(()),
        }
    }

    fn request(&self) -> Result<Vec<u8>, FoldError> {
        serde_json::to_vec(&self.contents).map_err(|error| FoldError::Encode(error.to_string()))
    }
}

impl AntigravityFold {
    pub(crate) fn context_step(&self) -> u8 {
        self.counters
            .as_ref()
            .map_or(0, |counters| counters.context_step)
    }

    pub(crate) fn contents(&self) -> &[Content] {
        &self.contents
    }

    pub const fn template(&self) -> Option<&PinnedTemplate> {
        self.template.as_ref()
    }

    pub(crate) const fn ready(&self) -> bool {
        matches!(self.phase, Phase::Ready)
    }

    pub(crate) fn inherits(&self) -> bool {
        self.contents.is_empty() && self.requests.is_empty() && self.compacting.is_none()
    }

    pub(crate) fn open_turn(&self) -> Option<&str> {
        self.open.as_deref()
    }

    pub(crate) fn placed_steers(&self, window: Option<u64>) -> Vec<String> {
        self.steers
            .iter()
            .filter(|(_, steer)| steer.placed && window.is_none_or(|turns| steer.age < turns))
            .map(|(id, _)| id.clone())
            .collect()
    }

    pub(crate) fn answered_call(&self, turn: &str) -> Option<u32> {
        self.answered
            .as_ref()
            .filter(|(answered, _)| answered == turn)
            .map(|(_, call)| *call)
    }

    pub(crate) fn prompted(&self, turn: &str) -> Option<&str> {
        self.prompted
            .as_ref()
            .filter(|(prompted, _)| prompted == turn)
            .map(|(_, text)| text.as_str())
    }

    pub(crate) const fn fast_mode(&self) -> bool {
        self.fast_mode
    }

    pub(crate) const fn settings(&self) -> Option<&(ModelSelection, Thinking)> {
        self.settings.as_ref()
    }

    pub(crate) fn steer(&self, message_id: &str) -> Option<SteerReceipt<'_>> {
        self.steers
            .get(message_id)
            .map(|steer| match (steer.placed, steer.withdrawn) {
                (true, _) => SteerReceipt::Placed(&steer.input),
                (false, true) => SteerReceipt::Withdrawn(&steer.input),
                (false, false) => SteerReceipt::Unplaced(&steer.input),
            })
    }

    fn just_settled(&self) -> bool {
        !self.settled.is_empty()
            && self.contents.last().is_some_and(|last| {
                last.role == "user"
                    && last.parts.len() == self.settled.len()
                    && last
                        .parts
                        .iter()
                        .zip(&self.settled)
                        .all(|(held, (_, settled))| held == settled)
            })
    }

    pub(crate) fn resumed(&self) -> Resumed {
        let mut contents = self.contents.clone();
        let round = match &self.phase {
            Phase::Tools { calls, .. } => Some(
                calls
                    .iter()
                    .map_while(|call| Some((call.response.clone()?, call.raw)))
                    .collect(),
            ),
            Phase::Ready if self.just_settled() => {
                contents.pop();
                Some(
                    self.settled
                        .iter()
                        .map(|(id, part)| (part.clone(), self.raw.contains(id)))
                        .collect(),
                )
            }
            Phase::Ready => None,
        };
        Resumed {
            contents,
            round,
            counters: self.counters.clone(),
            steers: self
                .steers
                .iter()
                .filter(|(_, steer)| !steer.placed && !steer.withdrawn && self.open.is_some())
                .map(|(id, steer)| (id.clone(), steer.input.clone()))
                .collect(),
            answered: self.answered.clone(),
            requests: self
                .requests
                .iter()
                .cloned()
                .chain(requested(&self.contents))
                .collect(),
            instruction_revision: self.instruction_revision,
            installed: self.installed.clone(),
        }
    }

    pub(crate) fn unanswered(&self) -> Vec<String> {
        match &self.phase {
            Phase::Tools { calls, .. } => calls
                .iter()
                .filter(|call| call.response.is_none())
                .map(|call| call.id.clone())
                .collect(),
            Phase::Ready => Vec::new(),
        }
    }

    pub(crate) fn answered(&self, turn: &str, call: u32) -> bool {
        self.answered
            .as_ref()
            .is_some_and(|(answered, index)| answered == turn && *index == call)
    }

    pub(crate) fn open_call(&self, id: &str) -> Option<OpenCall> {
        let Phase::Tools { model_out, calls } = &self.phase else {
            return None;
        };
        calls
            .iter()
            .find(|call| call.id == id)
            .map(|call| OpenCall {
                block: BlockRef {
                    model_out: *model_out,
                    block: call.block,
                },
                intended: call.intended,
                answered: call.response.is_some(),
            })
    }

    pub(crate) fn settled(&self, id: &str) -> Option<&Part> {
        if let Phase::Tools { calls, .. } = &self.phase {
            return calls
                .iter()
                .find(|call| call.id == id)
                .and_then(|call| call.response.as_ref());
        }
        self.settled
            .iter()
            .find(|(settled, _)| settled == id)
            .map(|(_, part)| part)
    }

    pub(crate) fn raw(&self, id: &str) -> bool {
        match &self.phase {
            Phase::Tools { calls, .. } => calls.iter().any(|call| call.id == id && call.raw),
            Phase::Ready => self.raw.contains(id),
        }
    }

    fn base(&mut self, seq: u64, base: &Base<&RawValue>) -> Result<(), FoldError> {
        if !self.contents.is_empty() || !self.ready() {
            return Err(rejected(
                seq,
                "an antigravity base seeds only an empty fold",
            ));
        }
        let checkpoint: Checkpoint = decode(seq, "checkpoint", base.checkpoint)?;
        let payload: serde_json::Value = decode(seq, "checkpoint", base.checkpoint)?;
        if let (Some(model), Some(thinking)) =
            (crate::driver::payload_model(&payload), checkpoint.thinking)
        {
            self.settings = Some((model, thinking));
            self.fast_mode = checkpoint.fast_mode;
        }
        self.counters = Some(Counters {
            step: checkpoint.step,
            calls: checkpoint.calls,
            executions: checkpoint.executions,
            streak: checkpoint.streak,
            prompt_tokens: checkpoint.prompt_tokens,
            context_step: checkpoint.context_step,
            settings_sent: checkpoint
                .settings_sent
                .unwrap_or(!checkpoint.contents.is_empty()),
            usage: crate::driver::Usage::default(),
            call_cost: None,
            reported_model: None,
            instruction_revision: None,
        });
        self.template = checkpoint.pinned_template;
        self.contents = checkpoint.contents;
        self.requests = checkpoint.requests;
        Ok(())
    }

    pub fn rewound(
        rewinding: nanocode_durability::facts::Rewinding<'_, Self>,
    ) -> Result<
        Vec<nanocode_durability::facts::OwnedFact<AntigravityDecision>>,
        nanocode_durability::facts::RewindError,
    > {
        use nanocode_durability::facts::RewindError;
        if rewinding.decides(&["compacting", "compacting_tail"]) {
            return Err(RewindError::Refused(
                "a compaction since that turn rewrote the context a rewind would cut".into(),
            ));
        }
        let nanocode_durability::facts::Rewinding {
            current,
            boundary,
            tail,
            turn,
            ..
        } = rewinding;
        if current.open.is_some() || current.compacting.is_some() {
            return Err(RewindError::Refused(
                "the Antigravity session holds an open turn or compaction".into(),
            ));
        }
        let index = |at: usize| {
            u32::try_from(at).map_err(|_| {
                RewindError::Refused("Antigravity contents outgrow u32 entries".into())
            })
        };
        let (from, to) = (
            tail.unwrap_or(boundary.contents.len()),
            current.contents.len(),
        );
        if from > to {
            return Err(RewindError::Refused(
                "the Antigravity contents are shorter than they were before that turn".into(),
            ));
        }
        if from > 0 && current.contents.get(from - 1) != boundary.contents.get(from - 1) {
            return Err(RewindError::Refused(
                "the Antigravity contents before that turn changed since, so the cut would not land on its boundary".into(),
            ));
        }
        crate::record::decided_by(
            true,
            turn,
            AntigravityDecision::Splice {
                context_step: (current.context_step() != boundary.context_step())
                    .then(|| boundary.context_step()),
                from: index(from)?,
                to: index(to)?,
                contents: Vec::new(),
            },
        )
        .map(|fact| vec![fact])
        .map_err(|error| RewindError::Fold(FoldError::Encode(error.to_string())))
    }

    pub(crate) fn seeded(checkpoint: &RawValue) -> Result<Seed, FoldError> {
        let mut fold = Self::default();
        fold.base(
            0,
            &Base {
                state: String::new(),
                revision: 0,
                checkpoint,
            },
        )?;
        assert!(fold.steers.is_empty(), "a based fold holds no steer");
        assert!(fold.ready(), "a based fold opens no round");
        Ok(Seed {
            template: fold.template,
            settings: fold.settings,
            fast_mode: fold.fast_mode,
            requests: fold.requests,
            contents: fold.contents,
            counters: fold.counters,
        })
    }

    fn input(&mut self, seq: u64, input: &Input<&RawValue>) -> Result<(), FoldError> {
        match &input.kind {
            InputKind::Steer {
                message_id: Some(message_id),
            } => {
                let prompt: nanocode_agent_core::input::Prompt = decode(seq, "steer", input.value)?;
                if !self
                    .steers
                    .get(message_id)
                    .is_some_and(|steer| !steer.withdrawn)
                {
                    let text = crate::driver::prompt_text(&prompt.instruction);
                    let revision = prompt.instruction_revision();
                    self.steers.insert(
                        message_id.clone(),
                        Steer {
                            input: input.value.get().to_owned(),
                            placed: false,
                            withdrawn: false,
                            age: 0,
                            admitted: seq,
                            turn: Some(input.turn.clone()),
                            text,
                            revision,
                        },
                    );
                }
                Ok(())
            }
            InputKind::Steer { message_id: None } => Ok(()),
            InputKind::Harness => {
                let decision: AntigravityDecision = decode(seq, "harness decision", input.value)?;
                self.open = Some(input.turn.clone());
                if let AntigravityDecision::Prompted { .. } = &decision {
                    return self.prompt(seq, &input.turn, &decision);
                }
                self.backend(seq, &decision)
            }
            InputKind::Prompt => {
                let prompt: nanocode_agent_core::input::Prompt =
                    decode(seq, "prompt", input.value)?;
                let text = crate::driver::prompt_text(&prompt.instruction);
                self.instruction_revision = prompt.instruction_revision();
                self.prompted = Some((input.turn.clone(), text));
                if crate::sim::mutated(crate::sim::Mutation::FactsPromptOpens) {
                    self.open = Some(input.turn.clone());
                }
                Ok(())
            }
            InputKind::Edit { .. } | InputKind::AgentMessage(_) => {
                self.open = Some(input.turn.clone());
                Ok(())
            }
        }
    }

    fn prompt(
        &mut self,
        seq: u64,
        turn: &str,
        decision: &AntigravityDecision,
    ) -> Result<(), FoldError> {
        let AntigravityDecision::Prompted {
            before,
            time,
            settings,
            after,
        } = decision
        else {
            return self.backend(seq, decision);
        };
        if !self.ready() {
            return Err(rejected(
                seq,
                "an antigravity prompt arrived inside a tool round",
            ));
        }
        let text = match self.prompted.take() {
            Some((prompted, text)) if prompted == turn => text,
            _ => {
                return Err(rejected(
                    seq,
                    "an antigravity prompt decision names no prompt input of its turn",
                ));
            }
        };
        let previous = self.before_placement();
        let request = crate::prompts::user_request(&text, time, settings.as_deref());
        self.contents.extend(before.iter().cloned());
        self.contents.push(Content::user(vec![Part::text(request)]));
        self.contents.extend(after.iter().cloned());
        self.place(previous);
        Ok(())
    }

    fn before_placement(&self) -> Option<usize> {
        self.steers
            .values()
            .any(|steer| !steer.placed && !steer.withdrawn)
            .then(|| requested(&self.contents).count())
    }

    fn placements(&self, previous: Option<usize>, contents: &[Content]) -> Vec<String> {
        let Some(previous) = previous else {
            return Vec::new();
        };
        let mut added = requested(contents).skip(previous).collect::<Vec<_>>();
        let mut pending = self
            .steers
            .iter()
            .filter(|(_, steer)| !steer.placed && !steer.withdrawn)
            .collect::<Vec<_>>();
        pending.sort_unstable_by_key(|(_, steer)| steer.admitted);
        let mut ids = Vec::new();
        for (id, steer) in pending {
            if let Some(at) = added.iter().position(|text| text == &steer.text) {
                added.swap_remove(at);
                ids.push(id.clone());
            }
        }
        ids
    }

    pub(crate) fn placing(&self, contents: &[Content]) -> Vec<(String, String)> {
        self.placements(self.before_placement(), contents)
            .into_iter()
            .map(|id| (id.clone(), self.steers[&id].input.clone()))
            .collect()
    }

    fn place(&mut self, previous: Option<usize>) {
        for id in self.placements(previous, &self.contents) {
            let steer = self.steers.get_mut(&id).expect("matched steer");
            steer.placed = true;
            if let Some(revision) = steer.revision
                && !crate::sim::mutated(crate::sim::Mutation::SteerRevisionIgnored)
            {
                self.instruction_revision = Some(revision);
            }
        }
    }

    fn install(&mut self, seq: u64, out: &ModelOut<&RawValue>) -> Result<bool, FoldError> {
        let Some(Replacing {
            compaction,
            tail,
            installed,
        }) = self.compacting.take()
        else {
            return Ok(false);
        };
        if !self.ready() {
            return Err(rejected(
                seq,
                "an antigravity compaction arrived inside a tool round",
            ));
        }
        let summary: Summary = decode(seq, "compaction summary", out.response)?;
        self.contents = std::iter::once(Content::user(vec![Part::text(summary.text)]))
            .chain(tail)
            .collect();
        self.installed = installed;
        self.settled.clear();
        self.raw.clear();
        if let Some(counters) = summary.counters {
            if let Some(revision) = counters.instruction_revision {
                self.instruction_revision = Some(revision);
            }
            self.counters = Some(counters);
        }
        if let Some(counters) = &mut self.counters {
            counters.context_step = 0;
        }
        if let Some(settings) = compaction.settings {
            self.settings = Some(settings);
            self.fast_mode = compaction.fast_mode;
        }
        if let Some(turn) = compaction.turn {
            self.answered = compaction.call.map(|call| (turn.clone(), call));
            self.open = Some(turn);
        }
        self.prompted = None;
        self.steers.retain(|id, steer| {
            if steer.withdrawn {
                return false;
            }
            if compaction.placed_steers.contains(id) {
                steer.placed = true;
                return true;
            }
            !steer.placed
        });
        for (id, (input, age)) in compaction.withdrawn {
            self.steers.entry(id).or_insert(Steer {
                input,
                age,
                admitted: seq,
                placed: false,
                withdrawn: true,
                turn: None,
                text: String::new(),
                revision: None,
            });
        }
        self.requests = compaction.requests;
        Ok(true)
    }

    fn model_out(&mut self, seq: u64, out: &ModelOut<&RawValue>) -> Result<(), FoldError> {
        if self.install(seq, out)? {
            return Ok(());
        }
        if out.content.is_some() {
            return Err(rejected(
                seq,
                "an antigravity reply names its content by reference, which it never writes",
            ));
        }
        if !self.ready() {
            return Err(rejected(
                seq,
                "an antigravity reply arrived before its round settled",
            ));
        }
        let reply: Reply = decode(seq, "reply", out.response)?;
        let found = reply
            .parts
            .iter()
            .enumerate()
            .filter_map(|(block, part)| Some((block, part.function_call.clone()?)))
            .collect::<Vec<_>>();
        if found.len() != reply.ids.len() {
            return Err(rejected(
                seq,
                "an antigravity reply names another number of call ids than it has calls",
            ));
        }
        let mut calls = Vec::with_capacity(found.len());
        for ((block, call), id) in found.into_iter().zip(reply.ids) {
            let block = u32::try_from(block).map_err(|_| {
                rejected(seq, "an antigravity reply holds more parts than u32 counts")
            })?;
            calls.push(Call {
                id,
                call,
                block,
                intended: false,
                response: None,
                raw: false,
            });
        }
        self.contents.push(Content::model(reply.parts));
        self.answered = Some((out.turn.clone(), reply.call));
        self.open = Some(out.turn.clone());
        if let Some(counters) = reply.counters {
            if let Some(revision) = counters.instruction_revision {
                self.instruction_revision = Some(revision);
            }
            self.counters = Some(counters);
        }
        self.settled.clear();
        if !calls.is_empty() {
            self.phase = Phase::Tools {
                model_out: seq,
                calls,
            };
        }
        Ok(())
    }

    fn call(&mut self, seq: u64, id: &str) -> Result<(u64, &mut Call), FoldError> {
        let Phase::Tools { model_out, calls } = &mut self.phase else {
            return Err(rejected(
                seq,
                "an antigravity tool call arrived outside a tool round",
            ));
        };
        let model_out = *model_out;
        calls
            .iter_mut()
            .find(|call| call.id == id)
            .map(|call| (model_out, call))
            .ok_or_else(|| rejected(seq, "an antigravity tool call names no call of its round"))
    }

    fn intent(&mut self, seq: u64, intent: &Intent<&RawValue>) -> Result<(), FoldError> {
        let block = match &intent.target {
            IntentTarget::Nested { .. } => {
                if !self.nested.insert(intent.call_id.clone()) {
                    return Err(rejected(seq, "a nested antigravity call is intended twice"));
                }
                return Ok(());
            }
            IntentTarget::ToolUse(block) => *block,
        };
        let (model_out, call) = self.call(seq, &intent.call_id)?;
        if (BlockRef {
            model_out,
            block: call.block,
        }) != block
        {
            return Err(rejected(
                seq,
                "an antigravity intent names another part than its call",
            ));
        }
        if call.call.name != intent.tool {
            return Err(rejected(
                seq,
                "an antigravity intent names another tool than its call",
            ));
        }
        if call.intended {
            return Err(rejected(seq, "an antigravity call is intended twice"));
        }
        call.intended = true;
        Ok(())
    }

    fn effect_result(
        &mut self,
        seq: u64,
        result: &EffectResult<&RawValue>,
    ) -> Result<(), FoldError> {
        if self.nested.remove(&result.call_id) || self.abandoned.remove(&result.call_id) {
            return Ok(());
        }
        let wire: ToolOutputWire = decode(seq, "tool output", result.output)?;
        let wrap = Wrap::of(wire.metadata.as_deref());
        let raw = wrap.is_none()
            && wire
                .metadata
                .as_deref()
                .is_none_or(|metadata| metadata.get() != FORMATTED);
        let output =
            ToolOutput::from_wire(wire).map_err(|error| rejected(seq, error.to_string()))?;
        let (_, call) = self.call(seq, &result.call_id)?;
        if call.response.is_some() {
            return Err(rejected(seq, "an antigravity tool result arrived twice"));
        }
        let answer = answer(output);
        let body = wrap.map_or(answer.body.clone(), |wrap| wrap.render(&answer.body));
        call.response = Some(crate::driver::response_with_parts(
            &call.call,
            answer.key,
            body,
            answer.parts,
        ));
        call.raw = raw;
        self.settle();
        Ok(())
    }

    fn settle(&mut self) {
        let Phase::Tools { calls, .. } = &self.phase else {
            return;
        };
        if calls.iter().any(|call| call.response.is_none()) {
            return;
        }
        let Phase::Tools { calls, .. } = std::mem::take(&mut self.phase) else {
            return;
        };
        self.raw = calls
            .iter()
            .filter(|call| call.raw)
            .map(|call| call.id.clone())
            .collect();
        self.settled = calls
            .into_iter()
            .map(|call| {
                let response = call
                    .response
                    .expect("a settled antigravity call has its response");
                (call.id, response)
            })
            .collect();
        self.contents.push(Content::user(
            self.settled.iter().map(|(_, part)| part.clone()).collect(),
        ));
    }

    fn backend(&mut self, seq: u64, decision: &AntigravityDecision) -> Result<(), FoldError> {
        match decision {
            AntigravityDecision::Contents(contents) => {
                if !self.ready() {
                    return Err(rejected(
                        seq,
                        "antigravity contents arrived inside a tool round",
                    ));
                }
                let previous = self.before_placement();
                self.contents.extend(contents.iter().cloned());
                self.place(previous);
                Ok(())
            }
            AntigravityDecision::Splice {
                from,
                to,
                contents,
                context_step,
            } => {
                let previous = self.before_placement();
                self.splice(seq, *from, *to, contents)?;
                if let Some(step) = context_step {
                    self.counters.get_or_insert_default().context_step = *step;
                }
                self.place(previous);
                Ok(())
            }
            AntigravityDecision::Settings {
                model,
                thinking,
                fast_mode,
            } => {
                self.fast_mode = *fast_mode;
                self.settings = Some((model.clone(), *thinking));
                Ok(())
            }
            AntigravityDecision::Requests(requests) => {
                self.requests.clone_from(requests);
                Ok(())
            }
            AntigravityDecision::Prompted { .. } => Err(rejected(
                seq,
                "an antigravity prompt decision arrived outside a harness input",
            )),
            AntigravityDecision::Appended {
                prefix,
                text,
                reminder,
                after,
            } => {
                let previous = self.before_placement();
                self.appended(seq, prefix.as_ref(), text, *reminder)?;
                self.contents.extend(after.iter().cloned());
                self.place(previous);
                Ok(())
            }
            AntigravityDecision::Compacting(compaction) => self.replace(
                seq,
                Replacing {
                    compaction: compaction.clone(),
                    tail: Vec::new(),
                    installed: None,
                },
            ),
            AntigravityDecision::CompactingTail(tailed) => self.replace(
                seq,
                Replacing {
                    compaction: tailed.compaction.clone(),
                    tail: tailed.tail.clone(),
                    installed: Some(tailed.installed.clone()),
                },
            ),
            AntigravityDecision::Template(pinned) => {
                self.template = Some(pinned.clone());
                Ok(())
            }
        }
    }

    fn replace(&mut self, seq: u64, replacing: Replacing) -> Result<(), FoldError> {
        if self.compacting.is_some() {
            return Err(rejected(seq, "an antigravity compaction began twice"));
        }
        self.compacting = Some(replacing);
        Ok(())
    }

    fn appended(
        &mut self,
        seq: u64,
        prefix: Option<&ContextStepHeader>,
        text: &str,
        reminder: bool,
    ) -> Result<(), FoldError> {
        if !self.ready() {
            return Err(rejected(
                seq,
                "antigravity notices arrived inside a tool round",
            ));
        }
        let appended = self.contents.last_mut().is_some_and(|last| {
            prefix.is_none_or(|header| {
                crate::turn::prepend(
                    std::sync::Arc::make_mut(&mut last.parts).as_mut_slice(),
                    header,
                )
            }) && appended_to(last, text, reminder)
        });
        if !appended {
            return Err(rejected(seq, "antigravity notices name no settled round"));
        }
        if let Some(header) = prefix {
            self.counters.get_or_insert_default().context_step = header.step;
        }
        Ok(())
    }

    fn splice(
        &mut self,
        seq: u64,
        from: u32,
        to: u32,
        contents: &[Content],
    ) -> Result<(), FoldError> {
        let from = usize::try_from(from).expect("u32 fits usize");
        let to = usize::try_from(to).expect("u32 fits usize");
        if from > to || to > self.contents.len() {
            return Err(rejected(
                seq,
                "an antigravity splice falls outside the contents",
            ));
        }
        if let Phase::Tools { calls, .. } = std::mem::take(&mut self.phase) {
            self.abandoned.extend(
                calls
                    .into_iter()
                    .filter(|call| call.intended && call.response.is_none())
                    .map(|call| call.id),
            );
        }
        self.settled.clear();
        self.contents.splice(from..to, contents.iter().cloned());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nanocode_agent_core::input::Prompt;
    use nanocode_durability::facts::{
        DurableFold, Fact, Input, InputKind, Marker, Outcome, TurnStatus,
    };

    #[test]
    fn cancelled_turn_withdraws_unplaced_steer_and_keeps_placed_steer() {
        let mut fold = AntigravityFold::default();
        let prompt = serde_json::value::to_raw_value(&Prompt::new("placed steer")).expect("prompt");
        let null = serde_json::value::to_raw_value(&serde_json::Value::Null).expect("null");
        fold.contents.push(Content::user(vec![Part::text(
            crate::prompts::user_request("placed steer", "2026-12-25", None),
        )]));
        fold.apply(
            1,
            Fact::Input(Input {
                turn: "turn-1".to_owned(),
                kind: InputKind::Steer {
                    message_id: Some("steer-placed".to_owned()),
                },
                value: prompt.as_ref(),
                metadata: null.as_ref(),
                hand: None,
                first: None,
                session_id: None,
                item_id: None,
            }),
        )
        .expect("placed steer");
        fold.backend(2, &AntigravityDecision::Contents(fold.contents.clone()))
            .expect("new occurrence of the placed steer");
        fold.apply(
            3,
            Fact::Input(Input {
                turn: "turn-1".to_owned(),
                kind: InputKind::Steer {
                    message_id: Some("steer-unread".to_owned()),
                },
                value: prompt.as_ref(),
                metadata: null.as_ref(),
                hand: None,
                first: None,
                session_id: None,
                item_id: None,
            }),
        )
        .expect("unread steer");
        fold.open = Some("turn-1".to_owned());
        fold.apply(
            4,
            Fact::Marker(Marker::Status {
                turn: "turn-1".to_owned(),
                status: TurnStatus::Finished {
                    outcome: Outcome::Cancelled,
                    last: 3,
                    result: null,
                    cost_usd: None,
                },
            }),
        )
        .expect("cancel marker");

        assert!(matches!(
            fold.steer("steer-placed"),
            Some(SteerReceipt::Placed(_))
        ));
        assert!(matches!(
            fold.steer("steer-unread"),
            Some(SteerReceipt::Withdrawn(_))
        ));
        assert!(fold.resumed().steers.is_empty());
    }
}
