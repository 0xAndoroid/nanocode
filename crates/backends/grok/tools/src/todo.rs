use crate::path::lenient_bool;
use nanocode_sync::Atom;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    Pending,
    InProgress,
    Completed,
    Cancelled,
}

impl TodoStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
        }
    }

    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "pending" => Some(Self::Pending),
            "in_progress" => Some(Self::InProgress),
            "completed" => Some(Self::Completed),
            "cancelled" => Some(Self::Cancelled),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TodoItem {
    pub id: String,
    pub content: String,
    pub status: TodoStatus,
}

struct TodoUpdate {
    id: String,
    content: Option<String>,
    status: Option<TodoStatus>,
}

fn resolved_new_content(update: &TodoUpdate) -> String {
    update
        .content
        .as_deref()
        .filter(|text| !text.is_empty())
        .map_or_else(|| update.id.clone(), str::to_owned)
}

pub fn run(state: &Atom<Vec<TodoItem>>, args: &Value) -> Result<String, String> {
    let merge = lenient_bool(args.get("merge")).unwrap_or(true);
    let raw_todos = args
        .get("todos")
        .and_then(Value::as_array)
        .ok_or_else(|| "todo_write requires todos array".to_owned())?;

    let mut updates = Vec::with_capacity(raw_todos.len());
    let mut seen_ids = BTreeSet::new();
    for entry in raw_todos {
        let id = entry
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| "each todo item requires a string id".to_owned())?
            .to_owned();
        if !seen_ids.insert(id.clone()) {
            return Err(format!(
                "Duplicate todo ID in request: \"{id}\". Each todo item must have a unique ID."
            ));
        }
        let content = entry
            .get("content")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let status = match entry.get("status").and_then(Value::as_str) {
            Some(raw) => Some(
                TodoStatus::parse(raw).ok_or_else(|| format!("invalid todo status: {raw:?}"))?,
            ),
            None => None,
        };
        updates.push(TodoUpdate {
            id,
            content,
            status,
        });
    }

    let snapshot = state.update(|items| {
        let auto_merge = !items.is_empty()
            && !updates.is_empty()
            && updates.iter().all(|update| {
                update.content.as_deref().is_none_or(str::is_empty)
                    && items.iter().any(|existing| existing.id == update.id)
            });
        if merge || auto_merge {
            for update in &updates {
                if let Some(existing) = items.iter_mut().find(|item| item.id == update.id) {
                    if let Some(content) = update.content.as_deref().filter(|text| !text.is_empty())
                    {
                        existing.content = content.to_owned();
                    }
                    if let Some(status) = update.status {
                        existing.status = status;
                    }
                } else {
                    items.push(TodoItem {
                        id: update.id.clone(),
                        content: resolved_new_content(update),
                        status: update.status.unwrap_or(TodoStatus::Pending),
                    });
                }
            }
        } else {
            items.clear();
            for update in &updates {
                items.push(TodoItem {
                    id: update.id.clone(),
                    content: resolved_new_content(update),
                    status: update.status.unwrap_or(TodoStatus::Pending),
                });
            }
        }
        items.clone()
    });

    Ok(format_todo_summary(&snapshot))
}

#[must_use]
pub fn format_todo_summary(todos: &[TodoItem]) -> String {
    if todos.is_empty() {
        return "No tasks currently tracked.".to_owned();
    }
    let mut out = String::new();
    for (index, item) in todos.iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        let _ = write!(
            &mut out,
            "- [{}] {}: {}",
            item.status.as_str(),
            item.id,
            item.content
        );
    }
    out
}
