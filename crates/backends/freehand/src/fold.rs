use crate::durability::{FAMILY, FreehandCheckpoint};
use crate::prompts::BASH;
use crate::wire::Wire;
use nanocode_agent_core::Thinking;
use nanocode_durability::facts::{Decision, DurableFold, Fact, FoldError, Seen};
use nanocode_model_wire::types::{PiContent, PiMessage, PiModelResponse, PiToolCall, PiUsage};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Template {
    pub system_prompt: String,
    pub wire: Wire,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Synced {
    pub sum: String,
    pub items: usize,
    pub tail_start: usize,
    pub canonical: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FreehandDecision {
    Template(Template),
    TurnStarted {
        request_id: String,
        items: Vec<Value>,
        at_unix_ms: u64,
    },
    Appended {
        items: Vec<Value>,
    },
    Metered {
        items: Vec<Value>,
    },
    Edited {
        items: Vec<Value>,
        kept: usize,
        synced: Synced,
    },
    EditRejected,
    TurnFinished {
        request_id: String,
    },
    Settings {
        thinking: Thinking,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepOut {
    #[serde(flatten)]
    pub response: PiModelResponse,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_nano_usd: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolOut {
    pub tool_name: String,
    pub content: Vec<PiContent>,
    pub is_error: bool,
    pub success: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synced: Option<Synced>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub spent_nano_usd: u64,
}

impl ToolOut {
    pub(crate) fn failed(tool: &str, text: String) -> Self {
        Self {
            tool_name: tool.to_owned(),
            content: vec![PiContent::Text { text }],
            is_error: true,
            success: false,
            synced: None,
            spent_nano_usd: 0,
        }
    }

    fn foreign(tool: Option<&str>, output: &serde_json::value::RawValue) -> Self {
        let text = serde_json::from_str::<String>(output.get())
            .unwrap_or_else(|_| output.get().to_owned());
        Self::failed(tool.unwrap_or(BASH), text)
    }
}

const fn is_zero(value: &u64) -> bool {
    *value == 0
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FreehandFold {
    pub items: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_edit: Option<Vec<Value>>,
    #[serde(default)]
    pub step_start: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synced: Option<Synced>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<Template>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_turn: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub open_calls: Vec<PiToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<Thinking>,
    #[serde(default)]
    pub turn: u64,
    #[serde(default)]
    pub metered_turn: u64,
    #[serde(default)]
    pub usage: PiUsage,
    #[serde(default)]
    pub context_tokens: u64,
    #[serde(default)]
    pub spent_nano_usd: u64,
    #[serde(default)]
    pub last_step_nano_usd: u64,
    #[serde(default)]
    pub unpriced: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_unix_ms: Option<u64>,
}

fn decoded<T: serde::de::DeserializeOwned>(
    seq: u64,
    what: &str,
    raw: &serde_json::value::RawValue,
) -> Result<T, FoldError> {
    serde_json::from_str(raw.get()).map_err(|error| FoldError::Decode {
        seq,
        reason: format!("a freehand {what} does not decode: {error}"),
    })
}

impl FreehandFold {
    fn append(&mut self, items: &[Value]) {
        self.items.extend_from_slice(items);
        if let Some(before) = &mut self.before_edit {
            before.extend_from_slice(items);
        }
    }

    fn wire(&self, seq: u64) -> Result<Wire, FoldError> {
        self.template
            .as_ref()
            .map(|template| template.wire.clone())
            .ok_or_else(|| FoldError::Rejected {
                seq,
                reason: "a freehand step came before its template".to_owned(),
            })
    }

    fn decide(&mut self, seq: u64, decision: &FreehandDecision) -> Result<(), FoldError> {
        match decision {
            FreehandDecision::Template(template) => self.template = Some(template.clone()),
            FreehandDecision::TurnStarted {
                request_id,
                items,
                at_unix_ms,
            } => {
                self.active_turn = Some(request_id.clone());
                self.reply = None;
                self.started_unix_ms.get_or_insert(*at_unix_ms);
                self.append(items);
            }
            FreehandDecision::Appended { items } => self.append(items),
            FreehandDecision::Metered { items } => {
                self.metered_turn = self.turn;
                self.append(items);
            }
            FreehandDecision::Edited {
                items,
                kept,
                synced,
            } => {
                let step_start =
                    items
                        .len()
                        .checked_sub(*kept)
                        .ok_or_else(|| FoldError::Rejected {
                            seq,
                            reason: format!(
                                "a freehand edit keeps {kept} of its {} items",
                                items.len()
                            ),
                        })?;
                let before = std::mem::replace(&mut self.items, items.clone());
                self.before_edit.get_or_insert(before);
                self.step_start = step_start;
                self.synced = Some(synced.clone());
            }
            FreehandDecision::EditRejected => {
                let before = self.before_edit.take().ok_or_else(|| FoldError::Rejected {
                    seq,
                    reason: "a freehand edit was rejected without one pending".to_owned(),
                })?;
                self.items = before;
                self.step_start = self.items.len();
                if let Some(synced) = &mut self.synced {
                    synced.items = self.items.len();
                    synced.tail_start = self.items.len();
                    synced.canonical = false;
                }
            }
            FreehandDecision::TurnFinished { .. } => {
                self.active_turn = None;
                self.open_calls.clear();
            }
            FreehandDecision::Settings { thinking } => self.thinking = Some(*thinking),
        }
        Ok(())
    }

    fn step(&mut self, seq: u64, out: StepOut) -> Result<(), FoldError> {
        let wire = self.wire(seq)?;
        self.before_edit = None;
        self.turn = self.turn.saturating_add(1);
        let usage = &out.response.usage;
        self.usage.accumulate(usage);
        self.context_tokens = crate::meter::input_tokens(usage);
        match out.cost_nano_usd {
            Some(cost) => {
                self.spent_nano_usd = self.spent_nano_usd.saturating_add(cost);
                self.last_step_nano_usd = cost;
            }
            None => self.unpriced = true,
        }
        self.step_start = self.items.len();
        self.open_calls = out.response.tool_calls();
        let text = out.response.text();
        let empty = self.open_calls.is_empty() && text.trim().is_empty();
        self.reply = (self.open_calls.is_empty() && !empty).then_some(text);
        if !empty {
            let items = wire.native(&[PiMessage::Assistant {
                content: out.response.content,
                model: out.response.reported_model,
                provider: out.response.provider,
            }]);
            self.append(&items);
        }
        Ok(())
    }

    fn tool_result(&mut self, seq: u64, call_id: &str, out: ToolOut) -> Result<(), FoldError> {
        let Some(at) = self.open_calls.iter().position(|call| call.id == call_id) else {
            return Ok(());
        };
        let wire = self.wire(seq)?;
        self.open_calls.remove(at);
        self.spent_nano_usd = self.spent_nano_usd.saturating_add(out.spent_nano_usd);
        if let Some(synced) = out.synced {
            self.synced = Some(synced);
        }
        let items = wire.native(&[PiMessage::ToolResult {
            tool_call_id: call_id.to_owned(),
            tool_name: out.tool_name,
            content: out.content,
            is_error: out.is_error,
        }]);
        self.append(&items);
        Ok(())
    }
}

impl DurableFold for FreehandFold {
    const FAMILY: &'static str = FAMILY;
    const FORMAT: u32 = 1;
    type Decision = FreehandDecision;

    fn apply(&mut self, seq: u64, fact: Seen<'_, Self::Decision>) -> Result<(), FoldError> {
        match fact {
            Fact::Base(base) => {
                let checkpoint: FreehandCheckpoint = decoded(seq, "checkpoint", base.checkpoint)?;
                *self = checkpoint.state;
                Ok(())
            }
            Fact::Decision(Decision::Backend(decision)) => self.decide(seq, decision),
            Fact::ModelOut(out) => self.step(seq, decoded(seq, "model reply", out.response)?),
            Fact::EffectResult(result) => {
                let out = serde_json::from_str(result.output.get())
                    .unwrap_or_else(|_| ToolOut::foreign(result.tool.as_deref(), result.output));
                self.tool_result(seq, &result.call_id, out)
            }
            Fact::Input(_) | Fact::Intent(_) | Fact::Decision(_) | Fact::Marker(_) => Ok(()),
        }
    }

    fn request(&self) -> Result<Vec<u8>, FoldError> {
        serde_json::to_vec(&self.items).map_err(|error| FoldError::Encode(error.to_string()))
    }
}
