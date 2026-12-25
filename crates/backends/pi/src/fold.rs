use crate::durability::{FAMILY, PiCheckpointPayload, parse_thinking};
use crate::types::{
    CacheRetention, PiContent, PiMessage, PiModelResponse, PiToolCall, ProviderKind,
};
use nanocode_agent_core::Thinking;
use nanocode_agent_core::compaction::{InstalledCompaction, TurnMark};
use nanocode_durability::facts::{
    Decision, DurableFold, Fact, FoldError, InputKind, Marker, Outcome, Seen, TailTurn, TurnStatus,
};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PiPinnedTemplate {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_binding: Option<nanocode_agent_core::backend::StagedToolDescription>,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub tools: Vec<crate::types::PiToolSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<ProviderKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub date: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub settings: Option<String>,
}
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PiDecision {
    Template(PiPinnedTemplate),
    TurnStarted {
        request_id: String,
        prompt: Vec<PiContent>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        steers: Vec<Vec<PiContent>>,
    },
    UserMessage {
        content: Vec<PiContent>,
    },
    Compacted {
        #[serde(
            default,
            skip_serializing_if = "nanocode_tool_host::context_steps::is_initial"
        )]
        context_step: u8,
        messages: Vec<PiMessage>,
    },
    Compacting {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_turn: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tail_turns: Vec<TailTurn>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        installed: Option<InstalledCompaction>,
    },
    TurnFinished {
        request_id: String,
    },
    CacheState {
        #[serde(default)]
        cache_one_hour: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_retention: Option<CacheRetention>,
        #[serde(default)]
        last_request_unix_ms: u64,
    },
    Settings {
        thinking: Thinking,
    },
    ContextPrefix {
        call_id: String,
        header: nanocode_tool_host::context_steps::ContextStepHeader,
    },
}

pub(crate) fn prepend_context(
    content: &mut Vec<PiContent>,
    header: &nanocode_tool_host::context_steps::ContextStepHeader,
) {
    if let Some(PiContent::Text { text }) = content.first_mut() {
        *text = header.prefixed(text);
    } else {
        content.insert(
            0,
            PiContent::Text {
                text: header.line.clone(),
            },
        );
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ForkBoundary {
    Prefix(usize),
    BeforeCompaction(Vec<PiMessage>),
}

impl ForkBoundary {
    pub(crate) fn history<'a>(&'a self, messages: &'a [PiMessage]) -> Option<&'a [PiMessage]> {
        match self {
            Self::Prefix(len) => messages.get(..*len),
            Self::BeforeCompaction(history) => Some(history),
        }
    }

    pub(crate) fn ends(
        &self,
        ends: Option<Vec<TurnEnd>>,
        boundary_ends: Option<Vec<TurnEnd>>,
    ) -> Option<Vec<TurnEnd>> {
        match self {
            Self::Prefix(len) => TurnEnd::within(ends?, *len),
            Self::BeforeCompaction(history) => TurnEnd::within(boundary_ends?, history.len()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Completion {
    Answered,
    Unanswered {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stop_reason: Option<String>,
    },
    ToolCallPending,
    Failed {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stop_reason: Option<String>,
    },
    Cancelled,
    Unrecorded,
}

impl Completion {
    fn refusal(&self) -> Option<String> {
        match self {
            Self::Answered | Self::Cancelled => None,
            Self::Unrecorded => None,
            Self::Unanswered { stop_reason } => Some(format!(
                "a completed Pi turn lacks a successful provider answer \
                 (stop_reason={stop_reason:?})"
            )),
            Self::ToolCallPending => {
                Some("a completed Pi turn ended with a pending tool call".to_owned())
            }
            Self::Failed { stop_reason } => Some(format!(
                "a failed Pi turn left retained output (stop_reason={stop_reason:?})"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct TurnEnd {
    pub(crate) at: usize,
    pub(crate) completion: Completion,
}

impl TurnEnd {
    pub(crate) fn recorded(ends: Option<Vec<Self>>, len: usize) -> Vec<Self> {
        ends.unwrap_or_else(|| {
            (len > 0)
                .then_some(Self {
                    at: len,
                    completion: Completion::Unrecorded,
                })
                .into_iter()
                .collect()
        })
    }

    fn within(ends: Vec<Self>, len: usize) -> Option<Vec<Self>> {
        if ends
            .iter()
            .any(|end| end.at > len && end.completion == Completion::Unrecorded)
        {
            return None;
        }
        Some(ends.into_iter().filter(|end| end.at <= len).collect())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub(crate) struct ContextSteps {
    #[serde(
        default,
        skip_serializing_if = "nanocode_tool_host::context_steps::is_initial"
    )]
    pub(crate) context_step: u8,
    #[serde(
        default,
        skip_serializing_if = "nanocode_tool_host::context_steps::is_initial"
    )]
    pub(crate) completed_context_step: u8,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PiCompacted {
    pub(crate) format: String,
    pub messages: Vec<PiMessage>,
    #[serde(flatten)]
    pub(crate) steps: ContextSteps,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) completed: Option<ForkBoundary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) output_limits: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) ends: Option<Vec<TurnEnd>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) boundary_ends: Option<Vec<TurnEnd>>,
    #[serde(flatten)]
    pub(crate) settling: Settling,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub(crate) struct Settling {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tail_stop: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    empty_answer: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    ended_after_tools: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    awaiting_outcome: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum PiToolLog {
    #[default]
    Unmarked,
    Compaction,
    Current,
}

impl PiToolLog {
    fn unmarked(&self) -> bool {
        *self == Self::Unmarked
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct PiFold {
    #[serde(default, skip_serializing_if = "PiToolLog::unmarked")]
    log_format: PiToolLog,
    pub messages: Vec<PiMessage>,
    #[serde(flatten)]
    pub(crate) steps: ContextSteps,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) completed: Option<ForkBoundary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) ends: Vec<TurnEnd>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) boundary_ends: Option<Vec<TurnEnd>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_turn: Option<String>,
    #[serde(default)]
    pub(crate) tail_stop: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    empty_answer: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    ended_after_tools: bool,
    #[serde(default)]
    pub(crate) output_limits: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    awaiting_outcome: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    turns: Vec<TailTurn>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) installed: Option<InstalledCompaction>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub answered_calls: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub(crate) intended_calls: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    has_template: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    compacting: Option<Option<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<PiPinnedTemplate>,
    #[serde(default)]
    pub cache_one_hour: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_retention: Option<CacheRetention>,
    #[serde(default)]
    pub last_request_unix_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<Thinking>,
    #[serde(default)]
    pub last_input_tokens: u64,
    #[serde(default)]
    pub last_est_tokens: u64,
}

pub(crate) const PI_TOOL_LOG_FORMAT: &str = "nanocode:pi:tool-log/1";
const COMPACTED_FORK_POINT: &str = "nanocode:pi:compacted-fork-point";
pub(crate) const ENDED_AFTER_TOOLS: &str = "nanocode:pi:ended-after-tools";

pub(crate) const MAX_OUTPUT_CONTINUATIONS: u32 = 3;
pub(crate) const OUTPUT_CONTINUATION_PROMPT: &str =
    "Output token limit hit. Resume directly — no apology, no recap of what you already wrote.";

pub(crate) fn successful_stop(provider: Option<ProviderKind>, stop: Option<&str>) -> bool {
    matches!(
        (provider, stop),
        (Some(ProviderKind::OpenAi), Some("completed"))
            | (Some(ProviderKind::Google), Some("stop"))
            | (
                Some(ProviderKind::Anthropic),
                Some("end_turn" | "stop_sequence")
            )
    )
}

pub(crate) fn output_limit(stop: &str) -> bool {
    matches!(stop, "maxtokens" | "max_tokens" | "incomplete" | "length")
}

pub(crate) fn compacted_messages(summary: &str, tail: &[PiMessage]) -> Vec<PiMessage> {
    let mut messages = Vec::with_capacity(tail.len() + 1);
    messages.push(PiMessage::user_text(format!(
        "The conversation history before this point was compacted into the following summary:\n\n<summary>\n{summary}\n</summary>"
    )));
    messages.extend_from_slice(tail);
    messages
}

pub(crate) fn compacted_boundary(
    completed: Option<&ForkBoundary>,
    previous: &[PiMessage],
    compacted: usize,
    running: bool,
) -> Option<ForkBoundary> {
    match completed? {
        ForkBoundary::Prefix(len) if *len == previous.len() && !running => {
            Some(ForkBoundary::Prefix(compacted))
        }
        boundary => boundary
            .history(previous)
            .map(|history| ForkBoundary::BeforeCompaction(history.to_vec())),
    }
}

pub(crate) fn compacted_steps(
    completed: Option<&ForkBoundary>,
    previous: ContextSteps,
) -> ContextSteps {
    let mut steps = ContextSteps::default();
    if matches!(completed, Some(ForkBoundary::BeforeCompaction(_))) {
        steps.completed_context_step = previous.completed_context_step;
    }
    steps
}

pub(crate) fn before_trailing_users(messages: &[PiMessage]) -> usize {
    messages
        .iter()
        .rposition(|message| !matches!(message, PiMessage::User { .. }))
        .map_or(0, |index| index + 1)
}

impl PiFold {
    pub fn rewound(
        rewinding: nanocode_durability::facts::Rewinding<'_, Self>,
    ) -> Result<
        Vec<nanocode_durability::facts::OwnedFact<PiDecision>>,
        nanocode_durability::facts::RewindError,
    > {
        use nanocode_durability::facts::{Input, InputKind, RewindError};
        if rewinding.decides(&["compacting", "compacted"]) {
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
        if !crate::sim::mutated(crate::sim::Mutation::OldToolLogRewound)
            && (!current.format_ready() || !boundary.format_ready())
        {
            return Err(RewindError::Refused(
                "Pi session has no current tool-log format".into(),
            ));
        }
        if current.active_turn.is_some() || current.compacting.is_some() {
            return Err(RewindError::Refused(
                "the Pi session holds an open turn or compaction".into(),
            ));
        }
        let kept = tail
            .filter(|_| !crate::sim::mutated(crate::sim::Mutation::TailRewindKeepsTurn))
            .unwrap_or(boundary.messages.len());
        let messages = boundary.messages.get(..kept).ok_or_else(|| {
            RewindError::Refused("the turn starts past the Pi history that holds it".into())
        })?;
        let null = serde_json::value::to_raw_value(&Value::Null)
            .map_err(|error| RewindError::Fold(FoldError::Encode(error.to_string())))?;
        Ok(vec![
            Fact::Input(Input {
                turn: turn.to_owned(),
                kind: InputKind::Harness,
                value: null.clone(),
                metadata: null,
                hand: None,
                first: None,
                session_id: None,
                item_id: None,
            }),
            Fact::Decision(Decision::Backend(PiDecision::Compacted {
                context_step: boundary.steps.context_step,
                messages: messages.to_vec(),
            })),
        ])
    }

    fn admit(&mut self, request_id: &str) {
        if !self.turns.iter().any(|turn| turn.request_id == request_id) {
            self.turns.push(TailTurn {
                request_id: request_id.to_owned(),
                start: None,
                end: None,
                refusal: None,
            });
        }
    }

    pub(crate) fn holds_open_turn(&self) -> bool {
        self.active_turn.is_some()
            || self.awaiting_outcome.is_some()
            || self.turns.iter().any(|turn| turn.end.is_none())
    }

    pub(crate) fn compacted(
        &self,
        split: usize,
        summary: &str,
        installed: Option<InstalledCompaction>,
        turns: &[TurnMark],
    ) -> Option<(PiDecision, PiCompacted)> {
        let tail = if crate::sim::mutated(crate::sim::Mutation::InstallRepeatsItem) {
            self.messages.get(split.checked_sub(1)?..)?
        } else if crate::sim::mutated(crate::sim::Mutation::InstallDropsItem) {
            self.messages.get(split + 1..)?
        } else {
            self.messages.get(split..)?
        };
        let completed = compacted_boundary(
            self.completed.as_ref(),
            &self.messages,
            tail.len() + 1,
            self.active_turn.is_some(),
        );
        let boundary_ends = match (&completed, &self.completed) {
            (Some(ForkBoundary::BeforeCompaction(_)), _)
                if crate::sim::mutated(crate::sim::Mutation::BoundaryCompletionDropped) =>
            {
                Some(Vec::new())
            }
            (Some(ForkBoundary::BeforeCompaction(_)), Some(boundary)) => {
                boundary.ends(Some(self.ends.clone()), self.boundary_ends.clone())
            }
            _ => None,
        };
        let ends = if crate::sim::mutated(crate::sim::Mutation::CompactionCompletionDropped) {
            Vec::new()
        } else {
            self.ends
                .iter()
                .filter(|end| end.at > split)
                .map(|end| TurnEnd {
                    at: end.at - split + 1,
                    completion: end.completion.clone(),
                })
                .collect()
        };
        let moved = |at: u32| {
            let at = usize::try_from(at).ok()?.checked_sub(split)?;
            u32::try_from(at.checked_add(1)?).ok()
        };
        let waiting = turns.iter().filter(|turn| {
            turn.start.is_none()
                && !self
                    .turns
                    .iter()
                    .any(|held| held.request_id == turn.request_id)
        });
        let tail_turns = self
            .turns
            .iter()
            .filter_map(|turn| {
                let start = match (turn.start, turn.end) {
                    (None, None) => None,
                    (start, _) => Some(moved(start?)?),
                };
                Some(TailTurn {
                    request_id: turn.request_id.clone(),
                    start,
                    end: turn.end.and_then(moved),
                    refusal: turn.refusal.clone(),
                })
            })
            .chain(waiting.map(|turn| TailTurn {
                request_id: turn.request_id.clone(),
                start: None,
                end: None,
                refusal: None,
            }))
            .collect();
        let settling = if crate::sim::mutated(crate::sim::Mutation::InstallForgetsTurnEnd) {
            Settling::default()
        } else {
            Settling {
                tail_stop: self.tail_stop.clone(),
                empty_answer: self.empty_answer,
                ended_after_tools: self.ended_after_tools,
                awaiting_outcome: self.awaiting_outcome.clone(),
            }
        };
        Some((
            PiDecision::Compacting {
                active_turn: self.active_turn.clone(),
                tail_turns,
                installed: installed
                    .filter(|_| !crate::sim::mutated(crate::sim::Mutation::InstallIdUnstored))
                    .or_else(|| self.installed.clone()),
            },
            PiCompacted {
                format: PI_TOOL_LOG_FORMAT.to_owned(),
                messages: compacted_messages(summary, tail),
                steps: compacted_steps(completed.as_ref(), self.steps),
                completed,
                output_limits: self.active_turn.as_ref().map(|_| self.output_limits),
                ends: Some(ends),
                boundary_ends,
                settling,
            },
        ))
    }

    #[must_use]
    pub const fn has_template(&self) -> bool {
        self.has_template
    }

    #[must_use]
    pub fn resolved_cache_retention(&self) -> Option<CacheRetention> {
        self.cache_retention
            .or_else(|| self.cache_one_hour.then_some(CacheRetention::Long))
    }

    pub(crate) fn format_ready(&self) -> bool {
        self.log_format == PiToolLog::Current
    }

    fn enter_format(&mut self, seq: u64, fact: &Seen<'_, PiDecision>) -> Result<bool, FoldError> {
        match (self.log_format, fact) {
            (PiToolLog::Current, _) | (_, Fact::Base(_)) => Ok(false),
            (PiToolLog::Unmarked, Fact::Decision(Decision::Id { id }))
                if id == PI_TOOL_LOG_FORMAT =>
            {
                self.log_format = PiToolLog::Current;
                Ok(true)
            }
            (
                PiToolLog::Unmarked,
                Fact::Decision(Decision::Backend(
                    PiDecision::Template(_) | PiDecision::Compacting { .. },
                )),
            ) => {
                self.log_format = PiToolLog::Compaction;
                Ok(false)
            }
            (PiToolLog::Compaction, Fact::ModelOut(_)) if self.compacting.is_none() => {
                Err(FoldError::Rejected {
                    seq,
                    reason: "Pi session uses a retired tool-log format; only new Pi histories open"
                        .to_owned(),
                })
            }
            (PiToolLog::Compaction, _) => Ok(false),
            _ if crate::sim::mutated(crate::sim::Mutation::OldToolLogAccepted) => {
                self.log_format = PiToolLog::Current;
                Ok(false)
            }
            _ => Err(FoldError::Rejected {
                seq,
                reason: "Pi session uses a retired tool-log format; only new Pi histories open"
                    .to_owned(),
            }),
        }
    }

    fn decode_result(
        &self,
        seq: u64,
        result: &nanocode_durability::facts::EffectResult<&serde_json::value::RawValue>,
    ) -> Result<(String, Vec<PiContent>, bool), FoldError> {
        let value: Value =
            serde_json::from_str(result.output.get()).map_err(|error| FoldError::Decode {
                seq,
                reason: format!("Pi tool result does not decode: {error}"),
            })?;
        let fields = value.as_object().ok_or_else(|| FoldError::Decode {
            seq,
            reason: "Pi tool result must hold content and is_error".to_owned(),
        })?;
        let content = fields.get("content").ok_or_else(|| FoldError::Decode {
            seq,
            reason: "Pi tool result has no content".to_owned(),
        })?;
        let content: Vec<PiContent> =
            serde_json::from_value(content.clone()).map_err(|error| FoldError::Decode {
                seq,
                reason: format!("Pi tool result content does not decode: {error}"),
            })?;
        let is_error = fields
            .get("is_error")
            .and_then(Value::as_bool)
            .ok_or_else(|| FoldError::Decode {
                seq,
                reason: "Pi tool result has no boolean is_error".to_owned(),
            })?;
        // Gates omits both name fields when replaying recovered outputs. Only a
        // decoded Pi envelope authorizes the matching assistant call as its name.
        let tool_name = match fields.get("tool_name") {
            Some(Value::String(name)) => name.as_str(),
            None => result
                .tool
                .as_deref()
                .or_else(|| self.tool_name_for_call(&result.call_id))
                .unwrap_or_default(),
            Some(_) => {
                return Err(FoldError::Decode {
                    seq,
                    reason: "Pi tool result has an invalid tool_name".to_owned(),
                });
            }
        };
        Ok((tool_name.to_owned(), content, is_error))
    }

    fn tool_name_for_call(&self, call_id: &str) -> Option<&str> {
        self.messages
            .iter()
            .rev()
            .find_map(|message| match message {
                PiMessage::Assistant { content, .. } => {
                    content.iter().find_map(|block| match block {
                        PiContent::ToolCall { id, name, .. } if id == call_id => {
                            Some(name.as_str())
                        }
                        _ => None,
                    })
                }
                _ => None,
            })
    }

    #[must_use]
    pub fn pending_tool_calls(&self) -> Vec<PiToolCall> {
        let mut answered = BTreeSet::new();
        let mut idx = self.messages.len();
        while idx > 0 {
            match &self.messages[idx - 1] {
                PiMessage::ToolResult { tool_call_id, .. } => {
                    answered.insert(tool_call_id.as_str());
                    idx -= 1;
                }
                PiMessage::User { .. } => idx -= 1,
                PiMessage::Assistant { .. } => break,
            }
        }
        let Some(PiMessage::Assistant { content, .. }) =
            idx.checked_sub(1).and_then(|i| self.messages.get(i))
        else {
            return Vec::new();
        };
        content
            .iter()
            .filter_map(|block| match block {
                PiContent::ToolCall {
                    id,
                    name,
                    arguments,
                } if !answered.contains(id.as_str()) && !self.answered_calls.contains(id) => {
                    Some(PiToolCall {
                        id: id.clone(),
                        name: name.clone(),
                        arguments: arguments.clone(),
                    })
                }
                _ => None,
            })
            .collect()
    }

    #[must_use]
    pub fn completed_tail_text(&self) -> Option<String> {
        let PiMessage::Assistant {
            content, provider, ..
        } = self.messages.last()?
        else {
            return None;
        };
        if !successful_stop(*provider, self.tail_stop.as_deref()) {
            return None;
        }
        if content
            .iter()
            .any(|block| matches!(block, PiContent::ToolCall { .. }))
        {
            return None;
        }
        let text = content
            .iter()
            .filter_map(|block| match block {
                PiContent::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("");
        (!text.trim().is_empty()).then_some(text)
    }

    fn completion(&self) -> Completion {
        if self.empty_answer || self.ended_after_tools || self.completed_tail_text().is_some() {
            return Completion::Answered;
        }
        match self.messages.last() {
            Some(PiMessage::Assistant { content, .. })
                if content
                    .iter()
                    .any(|block| matches!(block, PiContent::ToolCall { .. })) =>
            {
                Completion::ToolCallPending
            }
            _ => Completion::Unanswered {
                stop_reason: self.tail_stop.clone(),
            },
        }
    }

    fn index(seq: u64, at: usize) -> Result<u32, FoldError> {
        u32::try_from(at).map_err(|_| FoldError::Rejected {
            seq,
            reason: format!("a Pi turn at message {at} is past what its mark can hold"),
        })
    }

    fn mark(&mut self, seq: u64, request_id: &str) -> Result<(), FoldError> {
        let start = Self::index(seq, self.messages.len())?;
        match self
            .turns
            .iter_mut()
            .find(|turn| turn.request_id == request_id)
        {
            Some(turn) => drop(turn.start.get_or_insert(start)),
            None => self.turns.push(TailTurn {
                request_id: request_id.to_owned(),
                start: Some(start),
                end: None,
                refusal: None,
            }),
        }
        Ok(())
    }

    fn finish(&mut self, outcome: Outcome, finished: bool) {
        let completion = match outcome {
            Outcome::Completed if finished => {
                self.completed = Some(ForkBoundary::Prefix(self.messages.len()));
                self.steps.completed_context_step = self.steps.context_step;
                self.boundary_ends = None;
                self.completion()
            }
            Outcome::Cancelled
                if finished
                    && !crate::sim::mutated(crate::sim::Mutation::CancelledTurnUnforkable) =>
            {
                self.completed = Some(ForkBoundary::Prefix(self.messages.len()));
                self.steps.completed_context_step = self.steps.context_step;
                self.boundary_ends = None;
                Completion::Cancelled
            }
            Outcome::Cancelled => Completion::Cancelled,
            Outcome::Completed | Outcome::Failed => {
                if crate::sim::mutated(crate::sim::Mutation::FailedTurnUnrecorded) {
                    return;
                }
                Completion::Failed {
                    stop_reason: self.tail_stop.clone(),
                }
            }
        };
        self.empty_answer = false;
        self.ended_after_tools = false;
        self.ends.push(TurnEnd {
            at: self.messages.len(),
            completion,
        });
    }
}

impl nanocode_gates::Continuation for PiFold {
    fn history(&self) -> Result<Vec<nanocode_gatelog::Hash>, nanocode_gates::GatesError> {
        if !matches!(self.completed, Some(ForkBoundary::Prefix(n)) if n == self.messages.len()) {
            return Err(nanocode_gates::GatesError::Facts(
                "Pi source has uncommitted inputs".into(),
            ));
        }
        self.compacted_history()
    }

    fn compacted_history(&self) -> Result<Vec<nanocode_gatelog::Hash>, nanocode_gates::GatesError> {
        let history = self.closed_history()?;
        if !crate::sim::mutated(crate::sim::Mutation::ContinuationAnswerUnchecked) {
            self.validate_completions()?;
        }
        Ok(history)
    }

    fn closed_history(&self) -> Result<Vec<nanocode_gatelog::Hash>, nanocode_gates::GatesError> {
        use nanocode_gates::GatesError;
        if !self.format_ready() {
            return Err(GatesError::Facts(
                "Pi history has no current tool-log format".into(),
            ));
        }
        if self.active_turn.is_some()
            || self.awaiting_outcome.is_some()
            || self.compacting.is_some()
            || !self.intended_calls.is_empty()
            || self.completed.is_none()
        {
            return Err(GatesError::Facts(
                "Pi history is not at a closed boundary".into(),
            ));
        }
        if !crate::sim::mutated(crate::sim::Mutation::ContinuationRoundUnpaired) {
            self.validate_tool_rounds()?;
        }
        self.messages
            .iter()
            .map(|message| {
                serde_json::to_vec(message)
                    .map(|bytes| nanocode_gatelog::hash(&bytes))
                    .map_err(|error| GatesError::Facts(error.to_string()))
            })
            .collect()
    }

    fn committed_template(
        &self,
    ) -> Result<Option<nanocode_gates::HistoryFact>, nanocode_gates::GatesError> {
        self.template
            .clone()
            .map(|template| {
                serde_json::value::to_raw_value(&PiDecision::Template(template))
                    .map(|value| Fact::Decision(Decision::Backend(value)))
                    .map_err(|error| nanocode_gates::GatesError::Facts(error.to_string()))
            })
            .transpose()
    }

    fn prepare(
        &self,
        target: &Self,
        suffix: &mut Vec<nanocode_gates::HistoryFact>,
    ) -> Result<(), nanocode_gates::GatesError> {
        use nanocode_gates::GatesError;
        enum Turn {
            Idle,
            Running(String),
            Finished(String),
        }
        let mut turn = Turn::Idle;
        for fact in suffix.iter() {
            match fact {
                Fact::Decision(Decision::Backend(body)) => {
                    let decision = serde_json::from_str::<PiDecision>(body.get())
                        .map_err(|error| GatesError::Facts(error.to_string()))?;
                    match decision {
                        PiDecision::TurnStarted { request_id, .. }
                            if matches!(turn, Turn::Idle) =>
                        {
                            turn = Turn::Running(request_id);
                        }
                        PiDecision::TurnFinished { request_id } => {
                            if !matches!(&turn, Turn::Running(id) if id == &request_id) {
                                return Err(GatesError::Facts("mismatched Pi turn".into()));
                            }
                            turn = Turn::Finished(request_id);
                        }
                        PiDecision::UserMessage { .. }
                        | PiDecision::Template(_)
                        | PiDecision::CacheState { .. }
                        | PiDecision::Settings { .. }
                        | PiDecision::ContextPrefix { .. } => {}
                        _ => {
                            return Err(GatesError::Facts(
                                "unsupported Pi source transition".into(),
                            ));
                        }
                    }
                }
                Fact::Marker(Marker::Status { turn: id, status }) => {
                    let completed = matches!(
                        status,
                        TurnStatus::Finished {
                            outcome: Outcome::Completed,
                            ..
                        }
                    );
                    match &turn {
                        Turn::Idle if completed && id.starts_with("idle-") => {}
                        Turn::Idle if !completed => {}
                        Turn::Finished(request) if request == id => turn = Turn::Idle,
                        Turn::Running(request) if request == id && !completed => {
                            turn = Turn::Idle;
                        }
                        _ => return Err(GatesError::Facts("unfinished Pi turn".into())),
                    }
                }
                Fact::ModelOut(out) if !matches!(&turn, Turn::Running(id) if id == &out.turn) => {
                    return Err(GatesError::Facts("Pi output outside its turn".into()));
                }
                _ => {}
            }
        }
        self.restore_standing(target, suffix)
    }
}

impl PiFold {
    fn validate_completions(&self) -> Result<(), nanocode_gates::GatesError> {
        match self.ends.iter().find_map(|end| end.completion.refusal()) {
            Some(reason) => Err(nanocode_gates::GatesError::Facts(reason)),
            None => Ok(()),
        }
    }

    fn validate_tool_rounds(&self) -> Result<(), nanocode_gates::GatesError> {
        use nanocode_gates::GatesError;
        let mut pending = std::collections::BTreeMap::new();
        for message in &self.messages {
            match message {
                PiMessage::ToolResult {
                    tool_call_id,
                    tool_name,
                    ..
                } => {
                    if pending.remove(tool_call_id.as_str()) != Some(tool_name.as_str()) {
                        return Err(GatesError::Facts("unmatched Pi tool result".into()));
                    }
                }
                _ if !pending.is_empty() => {
                    return Err(GatesError::Facts("missing Pi tool result".into()));
                }
                PiMessage::Assistant { content, .. } => {
                    for block in content {
                        if let PiContent::ToolCall { id, name, .. } = block
                            && (id.is_empty()
                                || name.is_empty()
                                || pending.insert(id.as_str(), name.as_str()).is_some())
                        {
                            return Err(GatesError::Facts(
                                "invalid or duplicate Pi tool call".into(),
                            ));
                        }
                    }
                }
                PiMessage::User { .. } => {}
            }
        }
        if !pending.is_empty() {
            return Err(GatesError::Facts("unfinished Pi tool round".into()));
        }
        Ok(())
    }

    fn restore_standing(
        &self,
        target: &Self,
        suffix: &mut Vec<nanocode_gates::HistoryFact>,
    ) -> Result<(), nanocode_gates::GatesError> {
        use nanocode_gates::GatesError;
        let mut decisions = Vec::new();
        if !suffix.is_empty() && self.template != target.template {
            let template = self
                .template
                .clone()
                .ok_or_else(|| GatesError::Facts("missing Pi source template".into()))?;
            decisions.push(PiDecision::Template(template));
        }
        if let Some(thinking) = self.thinking
            && target.thinking != self.thinking
        {
            decisions.push(PiDecision::Settings { thinking });
        }
        if self.resolved_cache_retention() != target.resolved_cache_retention()
            || self.last_request_unix_ms > target.last_request_unix_ms
        {
            decisions.push(PiDecision::CacheState {
                cache_one_hour: self.cache_one_hour,
                cache_retention: self.cache_retention,
                last_request_unix_ms: self.last_request_unix_ms.max(target.last_request_unix_ms),
            });
        }
        let before_compaction = matches!(target.completed, Some(ForkBoundary::BeforeCompaction(_)));
        if suffix.is_empty() && (!decisions.is_empty() || before_compaction) {
            let turn = format!("idle-{}", nanocode_platform::uuid_v7());
            let null = serde_json::value::RawValue::NULL;
            suffix.push(Fact::Input(nanocode_durability::facts::Input {
                turn: turn.clone(),
                kind: nanocode_durability::facts::InputKind::Harness,
                value: null.to_owned(),
                metadata: null.to_owned(),
                hand: None,
                first: None,
                session_id: None,
                item_id: None,
            }));
            suffix.push(Fact::Marker(Marker::Status {
                turn,
                status: TurnStatus::Finished {
                    last: 0,
                    outcome: Outcome::Completed,
                    result: null.to_owned(),
                    cost_usd: None,
                },
            }));
        }
        let prefix = decisions
            .iter()
            .map(|d| {
                serde_json::value::to_raw_value(d)
                    .map(|value| Fact::Decision(Decision::Backend(value)))
            })
            .collect::<serde_json::Result<Vec<_>>>()
            .map_err(|error| GatesError::Facts(error.to_string()))?;
        suffix.splice(..0, prefix);
        let at_last_close = crate::sim::mutated(crate::sim::Mutation::ForkPointAtLastClose);
        if before_compaction || (at_last_close && !suffix.is_empty()) {
            let at = if at_last_close { suffix.len() - 1 } else { 0 };
            suffix.insert(
                at,
                Fact::Decision(Decision::Id {
                    id: COMPACTED_FORK_POINT.to_owned(),
                }),
            );
        }
        Ok(())
    }
}

impl DurableFold for PiFold {
    const FAMILY: &'static str = FAMILY;
    const FORMAT: u32 = 6;
    type Decision = PiDecision;

    fn apply(&mut self, seq: u64, fact: Seen<'_, Self::Decision>) -> Result<(), FoldError> {
        if self.enter_format(seq, &fact)? {
            return Ok(());
        }
        match fact {
            Fact::Base(base) => {
                let value: Value =
                    serde_json::from_str(base.checkpoint.get()).map_err(|error| {
                        FoldError::Decode {
                            seq,
                            reason: format!("Pi base checkpoint does not decode: {error}"),
                        }
                    })?;
                let payload = PiCheckpointPayload::from_value(value)
                    .map_err(|reason| FoldError::Decode { seq, reason })?;
                self.log_format = PiToolLog::Current;
                self.messages = payload.messages;
                self.empty_answer = false;
                self.ended_after_tools = false;
                self.tail_stop = None;
                self.active_turn = None;
                self.answered_calls.clear();
                self.intended_calls.clear();
                self.ends = TurnEnd::recorded(payload.ends, self.messages.len());
                self.turns.clear();
                self.installed = None;
                self.completed = payload.completed;
                self.steps = payload.steps;
                self.boundary_ends = payload.boundary_ends;
                self.template = payload.template;
                self.cache_one_hour = payload.cache_one_hour;
                self.cache_retention = payload
                    .cache_retention
                    .or_else(|| payload.cache_one_hour.then_some(CacheRetention::Long));
                self.last_request_unix_ms = payload.last_request_unix_ms;
                self.thinking = parse_thinking(&payload.thinking);
                self.last_input_tokens = payload.last_input_tokens;
                self.last_est_tokens = payload.last_est_tokens;
            }
            Fact::Decision(Decision::Backend(decision)) => match decision {
                PiDecision::Template(pinned) => {
                    self.has_template = true;
                    if !pinned.system_prompt.is_empty() || !pinned.tools.is_empty() {
                        self.template = Some(pinned.clone());
                    }
                }
                PiDecision::TurnStarted {
                    request_id,
                    prompt,
                    steers,
                } => {
                    self.active_turn = Some(request_id.clone());
                    self.empty_answer = false;
                    self.ended_after_tools = false;
                    self.tail_stop = None;
                    self.output_limits = 0;
                    self.answered_calls.clear();
                    self.intended_calls.clear();
                    self.mark(seq, request_id)?;
                    self.messages.push(PiMessage::User {
                        content: prompt.clone(),
                    });
                    for steer in steers {
                        self.messages.push(PiMessage::User {
                            content: steer.clone(),
                        });
                    }
                }
                PiDecision::UserMessage { content } => {
                    self.empty_answer = false;
                    self.ended_after_tools = false;
                    if let [PiContent::Text { text }] = content.as_slice()
                        && text == OUTPUT_CONTINUATION_PROMPT
                        && self.output_limits <= MAX_OUTPUT_CONTINUATIONS
                    {
                        self.tail_stop = None;
                    }
                    self.messages.push(PiMessage::User {
                        content: content.clone(),
                    });
                }
                PiDecision::Compacted {
                    messages,
                    context_step,
                } => {
                    self.steps = ContextSteps {
                        context_step: *context_step,
                        completed_context_step: *context_step,
                    };
                    self.empty_answer = false;
                    self.ended_after_tools = false;
                    self.tail_stop = None;
                    self.ends = TurnEnd::recorded(None, messages.len());
                    self.boundary_ends = None;
                    self.turns.retain(|turn| {
                        turn.start
                            .is_some_and(|start| (start as usize) < messages.len())
                    });
                    self.messages.clone_from(messages);
                    self.completed = Some(ForkBoundary::Prefix(messages.len()));
                    self.last_input_tokens = 0;
                    self.last_est_tokens = 0;
                }
                PiDecision::Compacting {
                    active_turn,
                    tail_turns,
                    installed,
                } => {
                    if self.compacting.is_some() {
                        return Err(FoldError::Rejected {
                            seq,
                            reason: "a Pi compaction opened twice".to_owned(),
                        });
                    }
                    self.compacting = Some(active_turn.clone());
                    self.turns.clone_from(tail_turns);
                    self.installed.clone_from(installed);
                }
                PiDecision::TurnFinished { request_id } => {
                    self.awaiting_outcome = Some(request_id.clone());
                    self.active_turn = None;
                    self.answered_calls.clear();
                    self.intended_calls.clear();
                }
                PiDecision::CacheState {
                    cache_one_hour,
                    cache_retention,
                    last_request_unix_ms,
                } => {
                    let resolved =
                        cache_retention.or_else(|| cache_one_hour.then_some(CacheRetention::Long));
                    self.cache_retention = resolved;
                    self.cache_one_hour = resolved == Some(CacheRetention::Long);
                    self.last_request_unix_ms = *last_request_unix_ms;
                }
                PiDecision::Settings { thinking } => {
                    self.thinking = Some(*thinking);
                }
                PiDecision::ContextPrefix { call_id, header } => {
                    if header.step <= self.steps.context_step || header.step > 100 {
                        return Err(FoldError::Rejected {
                            seq,
                            reason: "a Pi context step must advance".to_owned(),
                        });
                    }
                    let content = self
                        .messages
                        .iter_mut()
                        .rev()
                        .find_map(|message| match message {
                            PiMessage::ToolResult {
                                tool_call_id,
                                content,
                                ..
                            } if tool_call_id == call_id => Some(content),
                            _ => None,
                        })
                        .ok_or_else(|| FoldError::Rejected {
                            seq,
                            reason: "a Pi context prefix names no tool result".to_owned(),
                        })?;
                    prepend_context(content, header);
                    self.steps.context_step = header.step;
                }
            },
            Fact::ModelOut(out) => {
                if let Some(active_turn) = self.compacting.take() {
                    let compacted: PiCompacted =
                        serde_json::from_str(out.response.get()).map_err(|error| {
                            FoldError::Decode {
                                seq,
                                reason: format!("pi compacted history does not decode: {error}"),
                            }
                        })?;
                    if compacted.format != PI_TOOL_LOG_FORMAT {
                        return Err(FoldError::Rejected {
                            seq,
                            reason: "Pi compaction uses a retired tool-log format".to_owned(),
                        });
                    }
                    self.log_format = PiToolLog::Current;
                    self.ends = TurnEnd::recorded(compacted.ends, compacted.messages.len());
                    self.boundary_ends = compacted.boundary_ends;
                    self.messages = compacted.messages;
                    self.completed = compacted.completed;
                    self.steps = compacted.steps;
                    self.active_turn = active_turn;
                    self.empty_answer = compacted.settling.empty_answer;
                    self.ended_after_tools = compacted.settling.ended_after_tools;
                    self.tail_stop = compacted.settling.tail_stop;
                    self.awaiting_outcome = compacted.settling.awaiting_outcome;
                    self.output_limits = compacted.output_limits.unwrap_or_default();
                    self.answered_calls.clear();
                    self.intended_calls.clear();
                    self.last_input_tokens = 0;
                    self.last_est_tokens = 0;
                    return Ok(());
                }
                let response: PiModelResponse =
                    serde_json::from_str(out.response.get()).map_err(|error| {
                        FoldError::Decode {
                            seq,
                            reason: format!("pi model output does not decode: {error}"),
                        }
                    })?;
                let provider = response
                    .provider
                    .or_else(|| {
                        self.template
                            .as_ref()
                            .and_then(|template| template.provider)
                    })
                    .or_else(|| {
                        response
                            .reported_model
                            .as_deref()
                            .map(crate::types::ProviderKind::for_model)
                    });
                let reported_context = response.usage.context_tokens();
                let has_tools = response
                    .content
                    .iter()
                    .any(|item| matches!(item, PiContent::ToolCall { .. }));
                let has_visible = !response.text().trim().is_empty() || has_tools;
                self.empty_answer = !has_visible && response.is_empty_answer();
                self.ended_after_tools = false;
                self.tail_stop = response.stop_reason.as_deref().map(str::to_ascii_lowercase);
                if has_tools {
                    self.tail_stop = None;
                    self.output_limits = 0;
                } else if self.tail_stop.as_deref().is_some_and(output_limit) {
                    self.output_limits += 1;
                } else if !has_visible {
                    self.tail_stop = None;
                }
                let has_reasoning =
                    provider.is_some_and(|p| {
                        crate::types::has_preservable_reasoning(&response.content, p)
                    }) || crate::types::has_preservable_reasoning(
                        &response.content,
                        crate::types::ProviderKind::Anthropic,
                    ) || crate::types::has_preservable_reasoning(
                        &response.content,
                        crate::types::ProviderKind::OpenAi,
                    ) || crate::types::has_preservable_reasoning(
                        &response.content,
                        crate::types::ProviderKind::Google,
                    );
                let estimated_model = response.reported_model.clone();
                if !response.content.is_empty() && (has_visible || has_reasoning) {
                    self.messages.push(PiMessage::Assistant {
                        content: response.content,
                        model: response.reported_model,
                        provider,
                    });
                    self.answered_calls.clear();
                    self.intended_calls.clear();
                }
                if reported_context > 0 {
                    self.last_input_tokens = reported_context;
                    self.last_est_tokens = match estimated_model.as_deref() {
                        Some(model) => {
                            crate::types::estimate_model_messages_tokens(model, &self.messages)
                        }
                        None => crate::types::estimate_messages_tokens(&self.messages),
                    };
                }
            }
            Fact::Intent(intent) => {
                self.empty_answer = false;
                self.ended_after_tools = false;
                self.intended_calls.insert(intent.call_id);
            }
            Fact::EffectResult(result) => {
                let (tool_name, content, is_error) = self.decode_result(seq, &result)?;
                self.empty_answer = false;
                self.ended_after_tools = false;
                self.intended_calls.remove(&result.call_id);
                if self.answered_calls.insert(result.call_id.clone()) {
                    self.messages.insert(
                        before_trailing_users(&self.messages),
                        PiMessage::ToolResult {
                            tool_call_id: result.call_id,
                            tool_name,
                            content,
                            is_error,
                        },
                    );
                }
            }
            Fact::Marker(Marker::Status {
                turn,
                status: TurnStatus::Finished { outcome, .. },
            }) => {
                let finished = self.awaiting_outcome.as_ref() == Some(&turn);
                let running = self.active_turn.as_ref() == Some(&turn);
                if finished {
                    self.awaiting_outcome = None;
                }
                if running {
                    self.active_turn = None;
                }
                if finished || running {
                    self.finish(outcome, finished);
                }
                let end = Self::index(seq, self.messages.len())?;
                if let Some(ended) = self.turns.iter_mut().find(|held| held.request_id == turn) {
                    ended.end = Some(end);
                }
            }
            Fact::Decision(Decision::Id { id }) if id == ENDED_AFTER_TOOLS => {
                self.ended_after_tools = true;
            }
            Fact::Decision(Decision::Id { id }) if id == COMPACTED_FORK_POINT => {
                self.completed = Some(ForkBoundary::Prefix(self.messages.len()));
                self.steps.completed_context_step = self.steps.context_step;
                self.boundary_ends = None;
            }
            Fact::Decision(Decision::Id { id })
                if nanocode_gates::continuation_id(&id).is_some() =>
            {
                self.last_input_tokens = 0;
                self.last_est_tokens = 0;
            }
            Fact::Input(input)
                if input.kind == InputKind::Prompt
                    && !crate::sim::mutated(crate::sim::Mutation::UnstartedPromptUnheld) =>
            {
                self.admit(&input.turn);
            }
            Fact::Input(_) | Fact::Decision(_) | Fact::Marker(_) => {}
        }
        Ok(())
    }

    fn request(&self) -> Result<Vec<u8>, FoldError> {
        serde_json::to_vec(&self.messages).map_err(|error| FoldError::Encode(error.to_string()))
    }
}
