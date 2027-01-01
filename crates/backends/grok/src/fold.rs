use crate::durability::{FAMILY, GrokCheckpoint};
use crate::sim::{Mutation, mutated};
use nanocode_agent_core::Thinking;
use nanocode_backend_grok_client::{ContentPart, GrokItem, GrokResponse, GrokToolCall, GrokUsage};
use nanocode_backend_grok_tools::TodoItem;
use nanocode_durability::facts::{Decision, DurableFold, Fact, FoldError, Seen};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrokPinnedTemplate {
    pub system_prompt: String,
    pub user_info: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agents_md_reminder: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GrokCompacted {
    pub items: Vec<GrokItem>,
    #[serde(default)]
    pub usage: GrokUsage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_nano_usd: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrokDecision {
    Template(GrokPinnedTemplate),
    TurnStarted {
        request_id: String,
        items: Vec<GrokItem>,
        at_unix_ms: u64,
    },
    Appended {
        items: Vec<GrokItem>,
    },
    Compacted(GrokCompacted),
    TurnFinished {
        request_id: String,
    },
    Settings {
        thinking: Thinking,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GrokStepOut {
    #[serde(flatten)]
    pub response: GrokResponse,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_nano_usd: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GrokToolOut {
    pub tool_name: String,
    pub output: String,
    pub is_error: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ContentPart>,
    #[serde(default)]
    pub todo_written: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub todos: Option<Vec<TodoItem>>,
}

impl GrokToolOut {
    #[must_use]
    pub fn failed(tool: &str, text: String) -> Self {
        Self {
            tool_name: tool.to_owned(),
            output: text,
            is_error: true,
            images: Vec::new(),
            todo_written: false,
            todos: None,
        }
    }

    fn foreign(tool: Option<&str>, raw: &serde_json::value::RawValue) -> Self {
        let text =
            serde_json::from_str::<String>(raw.get()).unwrap_or_else(|_| raw.get().to_owned());
        Self::failed(tool.unwrap_or("run_terminal_command"), text)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GrokFold {
    pub items: Vec<GrokItem>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub template: Option<GrokPinnedTemplate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_turn: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub open_calls: Vec<GrokToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<Thinking>,
    #[serde(default)]
    pub turn: u64,
    #[serde(default)]
    pub turns_since_todo: u64,
    #[serde(default)]
    pub turns_since_todo_reminder: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub todos: Vec<TodoItem>,
    #[serde(default)]
    pub usage: GrokUsage,
    #[serde(default)]
    pub context_tokens: u64,
    #[serde(default)]
    pub compactions: u64,
    #[serde(default)]
    pub spent_nano_usd: u64,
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
        reason: format!("a grok {what} does not decode: {error}"),
    })
}

impl GrokFold {
    fn decide(&mut self, decision: &GrokDecision) {
        match decision {
            GrokDecision::Template(template) => {
                self.template = Some(template.clone());
                if self.items.is_empty() {
                    self.items
                        .push(GrokItem::system(template.system_prompt.clone()));
                    self.items
                        .push(GrokItem::user_meta(template.user_info.clone()));
                    if let Some(agents) = &template.agents_md_reminder {
                        self.items.push(GrokItem::user_meta(agents.clone()));
                    }
                }
            }
            GrokDecision::TurnStarted {
                request_id,
                items,
                at_unix_ms,
            } => {
                self.active_turn = Some(request_id.clone());
                self.reply = None;
                self.started_unix_ms.get_or_insert(*at_unix_ms);
                self.items.extend_from_slice(items);
            }
            GrokDecision::Appended { items } => {
                if !mutated(Mutation::TodoReminderNotReset)
                    && items
                        .iter()
                        .any(|item| item.user_text_joined() == crate::prompts::TODO_REMINDER)
                {
                    self.turns_since_todo_reminder = 0;
                }
                self.items.extend_from_slice(items);
            }
            GrokDecision::Compacted(compacted) => {
                self.items = compacted.items.clone();
                self.open_calls.clear();
                self.compactions = self.compactions.saturating_add(1);
                self.usage.add_assign(compacted.usage);
                if let Some(cost) = compacted.cost_nano_usd {
                    self.spent_nano_usd = self.spent_nano_usd.saturating_add(cost);
                }
                self.context_tokens =
                    nanocode_backend_grok_client::estimate_items_tokens(&self.items);
            }
            GrokDecision::TurnFinished { .. } => {
                self.active_turn = None;
                self.open_calls.clear();
            }
            GrokDecision::Settings { thinking } => {
                self.thinking = Some(*thinking);
            }
        }
    }

    fn step(&mut self, out: GrokStepOut) {
        self.turn = self.turn.saturating_add(1);
        self.turns_since_todo = self.turns_since_todo.saturating_add(1);
        self.turns_since_todo_reminder = self.turns_since_todo_reminder.saturating_add(1);
        self.usage.add_assign(out.response.usage);
        self.context_tokens = out.response.usage.context_tokens();
        if let Some(cost) = out.cost_nano_usd {
            self.spent_nano_usd = self.spent_nano_usd.saturating_add(cost);
        }
        self.items.extend(out.response.items);
        let has_tools = !out.response.tool_calls.is_empty();
        let text = out.response.text;
        self.open_calls = out.response.tool_calls;
        self.reply = (!has_tools && !text.trim().is_empty()).then_some(text);
    }

    fn tool_result(&mut self, call_id: &str, out: GrokToolOut) {
        let Some(at) = self.open_calls.iter().position(|call| call.id == call_id) else {
            return;
        };
        self.open_calls.remove(at);
        if (out.tool_name == "todo_write" && !out.is_error) || out.todo_written {
            self.turns_since_todo = 0;
        }
        if let Some(todos) = out.todos {
            self.todos = todos;
        }
        let images = if mutated(Mutation::ToolImageDropped) {
            Vec::new()
        } else {
            out.images
        };
        self.items.push(GrokItem::ToolResult {
            call_id: call_id.to_owned(),
            tool_name: out.tool_name,
            content: out.output,
            images,
            is_error: out.is_error,
        });
    }
}

impl DurableFold for GrokFold {
    const FAMILY: &'static str = FAMILY;
    const FORMAT: u32 = 1;
    type Decision = GrokDecision;

    fn apply(&mut self, seq: u64, fact: Seen<'_, Self::Decision>) -> Result<(), FoldError> {
        match fact {
            Fact::Base(base) => {
                let checkpoint: GrokCheckpoint = decoded(seq, "checkpoint", base.checkpoint)?;
                *self = checkpoint.state;
                Ok(())
            }
            Fact::Decision(Decision::Backend(decision)) => {
                self.decide(decision);
                Ok(())
            }
            Fact::ModelOut(out) => {
                self.step(decoded(seq, "model reply", out.response)?);
                Ok(())
            }
            Fact::EffectResult(result) => {
                let out = serde_json::from_str(result.output.get()).unwrap_or_else(|_| {
                    GrokToolOut::foreign(result.tool.as_deref(), result.output)
                });
                self.tool_result(&result.call_id, out);
                Ok(())
            }
            Fact::Input(_) | Fact::Intent(_) | Fact::Decision(_) | Fact::Marker(_) => Ok(()),
        }
    }

    fn request(&self) -> Result<Vec<u8>, FoldError> {
        serde_json::to_vec(&self.items).map_err(|error| FoldError::Encode(error.to_string()))
    }
}
