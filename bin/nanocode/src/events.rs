use std::{
    borrow::Cow,
    collections::{HashMap, HashSet, VecDeque},
    time::{Duration, Instant},
};

use nanocode::agent::events::{AgentEvent, AgentEventKind, TextDeltaRef};
use nanocode_agent_host::tool_display::{
    self, CodeStatus, ToolInputBody, cell_id_argument, patch_files, patch_text, yielded_cell,
};
use nanocode_observability::TUI_TARGET;
use nanocode_tui::{
    format::{escape_terminal_controls_inline, shorten_home},
    transcript::{CellKind, NoticeLevel, ToolBody, ToolCell, ToolStatus, Transcript},
};
use serde_json::Value;

const ROUTED_TOOLS: [&str; 6] = [
    "exec_command",
    "write_stdin",
    "Bash",
    "TaskOutput",
    "TaskStop",
    "apply_patch",
];

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RunnerRoute {
    pub name: String,
    pub replace: bool,
}

struct CodeLink {
    cell_id: String,
    latest: String,
}

pub const COMPACTED: &str = "context compacted";

const RECAP_PARTS: usize = 3;
const STILL_RUNNING: &str = "still running";
const SECONDS_PER_MINUTE: i64 = 60;
const SECONDS_PER_HOUR: i64 = 3_600;
const SECONDS_PER_DAY: i64 = 86_400;

pub struct Retry {
    pub reason: String,
    pub at: Instant,
    pub attempt: u64,
    pub attempts: Option<u64>,
}

#[derive(Default)]
struct Work {
    edited: Vec<String>,
    edits: u64,
    writes: u64,
    commands: u64,
    mcp: u64,
    code: u64,
    subagents: u64,
    web_searches: u64,
    pages: u64,
    reads: u64,
    searches: u64,
    other: u64,
}

impl Work {
    fn note(&mut self, name: &str, arguments: &Value) {
        match name {
            "apply_patch" | "Edit" | "MultiEdit" | "Write" | "NotebookEdit" => {
                self.edits += 1;
                if name == "Write" {
                    self.writes += 1;
                }
                let files = match name {
                    "apply_patch" => patch_files(&patch_text(arguments)),
                    _ => ["file_path", "notebook_path"]
                        .into_iter()
                        .filter_map(|key| arguments.get(key).and_then(Value::as_str))
                        .map(str::to_owned)
                        .collect(),
                };
                for file in files {
                    if !self.edited.contains(&file) {
                        self.edited.push(file);
                    }
                }
            }
            "exec_command" | "Bash" | "shell" | "run_command" => self.commands += 1,
            "python" | "exec" | "code_mode" | "js" => self.code += 1,
            "spawn_agent" => self.subagents += 1,
            "WebSearch" | "web_search" => self.web_searches += 1,
            "WebFetch" => self.pages += 1,
            "Read" | "view_image" => self.reads += 1,
            "Grep" | "Glob" => self.searches += 1,
            name if name.starts_with("mcp__") => self.mcp += 1,
            "write_stdin" | "wait" | "TaskOutput" | "TaskStop" | "update_plan" | "TodoWrite"
            | "submit_result" | "send_agent_message" | "wait_agent" | "list_agents"
            | "close_agent" | "interrupt_agent" => {}
            _ => self.other += 1,
        }
    }

    fn recap(&self) -> String {
        let counted = |count: u64, verb: &str, one: &str, many: &str| {
            format!("{verb} {count} {}", if count == 1 { one } else { many })
        };
        let edited = u64::try_from(self.edited.len())
            .unwrap_or(u64::MAX)
            .max(self.edits.min(1));
        let verb = if self.writes == self.edits {
            "wrote"
        } else {
            "edited"
        };
        let mut parts = vec![
            (
                self.commands,
                counted(self.commands, "ran", "command", "commands"),
            ),
            (self.mcp, counted(self.mcp, "made", "MCP call", "MCP calls")),
            (
                self.code,
                counted(self.code, "ran", "code cell", "code cells"),
            ),
            (
                self.subagents,
                counted(self.subagents, "started", "subagent", "subagents"),
            ),
            (
                self.web_searches,
                counted(self.web_searches, "ran", "web search", "web searches"),
            ),
            (
                self.pages,
                counted(self.pages, "read", "web page", "web pages"),
            ),
            (self.reads, counted(self.reads, "read", "file", "files")),
            (
                self.searches,
                counted(self.searches, "ran", "search", "searches"),
            ),
            (
                self.other,
                counted(self.other, "made", "other tool call", "other tool calls"),
            ),
        ];
        parts.retain(|(count, _)| *count > 0);
        parts.sort_by(|(left, _), (right, _)| right.cmp(left));
        if self.edits > 0 {
            parts.insert(0, (edited, counted(edited, verb, "file", "files")));
        }
        let more = parts.len() > RECAP_PARTS;
        let mut recap = parts
            .into_iter()
            .take(RECAP_PARTS)
            .map(|(_, part)| part)
            .collect::<Vec<_>>()
            .join(", ");
        if more {
            recap.push_str(" and more");
        }
        recap
    }
}

pub fn plain_error(error: &str, class: Option<&str>, throttled: bool) -> String {
    let class = class.unwrap_or_default();
    let reason = match class {
        _ if class.contains("overloaded") => "the provider is overloaded",
        _ if throttled || class.contains("rate_limit") => "rate limited",
        _ if class.contains("timeout") => "the request timed out",
        _ if class.contains("server") || class.contains("api") => "the provider had a server error",
        "incomplete_stream" | "stream" => "the reply was cut off",
        "transport" | "send" | "receive" | "closed" | "premature_close" | "reconnect"
        | "handshake" | "handshake_rejected" | "host_unavailable" | "websocket_fallback" => {
            "the connection dropped"
        }
        "authorization" | "auth_unavailable" | "invalid_authorization" => "sign-in failed",
        _ => "",
    };
    if !reason.is_empty() {
        return reason.to_owned();
    }
    let message = error
        .split_once("\"message\":\"")
        .and_then(|(_, rest)| rest.split_once('"'))
        .map_or(error, |(message, _)| message);
    message.lines().next().unwrap_or_default().trim().to_owned()
}

fn wall_clock() -> String {
    let now = nanocode_platform::system_time();
    let unix = now
        .duration_since(nanocode_platform::UNIX_EPOCH)
        .map_or(0, |since| {
            i64::try_from(since.as_secs()).unwrap_or(i64::MAX)
        });
    let local =
        (unix + i64::from(nanocode_platform::utc_offset_seconds(now))).rem_euclid(SECONDS_PER_DAY);
    format!(
        "{:02}:{:02}:{:02}",
        local / SECONDS_PER_HOUR,
        local % SECONDS_PER_HOUR / SECONDS_PER_MINUTE,
        local % SECONDS_PER_MINUTE
    )
}

fn model_call_line(payload: &Value) -> String {
    let mut parts = vec![wall_clock()];
    if let Some(model) = payload["model"].as_str() {
        parts.push(model.to_owned());
    }
    if let Some(duration) = payload["duration_ns"].as_u64() {
        parts.push(nanocode_tui::format::format_duration(duration));
    }
    let usage = &payload["usage"];
    if let Some(input) = usage["input_tokens"].as_u64() {
        parts.push(format!("{} in", tokens(input)));
    }
    if let Some(cached) = usage["input_tokens_details"]["cached_tokens"]
        .as_u64()
        .filter(|cached| *cached > 0)
    {
        parts.push(format!("{} cached", tokens(cached)));
    }
    if let Some(output) = usage["output_tokens"].as_u64() {
        parts.push(format!("{} out", tokens(output)));
    }
    if let Some(id) = payload["response_id"].as_str().filter(|id| !id.is_empty()) {
        parts.push(id.to_owned());
    }
    parts.join(" · ")
}

#[derive(Default)]
pub struct EventMapper {
    assistant: HashMap<String, usize>,
    calls: HashMap<String, Option<u64>>,
    restarted: Vec<(Option<u64>, usize)>,
    reasoning: HashMap<u64, usize>,
    tools: HashMap<String, usize>,
    active_tools: Vec<(String, &'static str)>,
    links: HashMap<String, CodeLink>,
    waits: HashMap<String, String>,
    agents: HashMap<String, String>,
    runners: Vec<RunnerRoute>,
    names: HashMap<String, String>,
    usage: Usage,
    last: Usage,
    session: Usage,
    turn_start: usize,
    compaction_start: usize,
    reported: bool,
    subagent: bool,
    replayed: Option<String>,
    undelivered: VecDeque<String>,
    work: Work,
    retry: Option<Retry>,
    sessions: HashMap<i64, String>,
    stdin: HashMap<String, i64>,
    background: HashSet<String>,
}

pub fn subagent_prompt_display(text: &str) -> String {
    let Some(rest) = text.strip_prefix("A directed message from ") else {
        return text.to_owned();
    };
    let rest = rest
        .split_once(&format!(
            "\n\n{}",
            nanocode::subagents::COMPLETION_INSTRUCTIONS_LEAD
        ))
        .map_or(rest, |(messages, _)| messages);
    let mut shown = Vec::new();
    for message in rest.split("\n\nA directed message from ") {
        let (Some((sender, _)), Some((_, body))) = (
            message.split_once(" was delivered by the sub-agent runtime."),
            message.split_once("\n\nMessage body:\n"),
        ) else {
            return text.to_owned();
        };
        shown.push(if sender == "the user" {
            body.to_owned()
        } else {
            format!("from {sender}: {body}")
        });
    }
    shown.join("\n\n")
}

#[derive(Clone, Copy, Default)]
pub struct Usage {
    pub input: u64,
    pub cached: u64,
    pub output: u64,
    pub tool_calls: u64,
    pub turns: u64,
    pub cost: Option<(f64, bool)>,
    pub unpriced: bool,
}

fn retry_reason(payload: &Value, error: &str) -> String {
    plain_error(
        error,
        payload["error_class"].as_str(),
        payload["throttled"].as_bool() == Some(true),
    )
}

pub fn retry_notice(payload: &Value) -> String {
    let error = payload["error"].as_str().unwrap_or_default();
    format_retry_notice(payload, &retry_reason(payload, error), error)
}

fn retry_error_detail(error: &str) -> Option<String> {
    let error = error.trim_start();
    let (prefix, body) = if error.starts_with('{') {
        ("", error)
    } else {
        error.split_once(": ")?
    };
    let body: Value = serde_json::from_str(body).ok()?;
    let message = body["error"]["message"]
        .as_str()
        .or_else(|| body["message"].as_str())
        .or_else(|| body["error"].as_str())
        .and_then(|message| {
            message
                .lines()
                .rev()
                .map(str::trim)
                .find(|line| !line.is_empty())
        });
    let status = prefix
        .rsplit_once("HTTP ")
        .and_then(|(_, status)| status.parse::<u16>().ok());
    Some(match (status, message) {
        (Some(status), Some(message)) => format!("HTTP {status}: {message}"),
        (Some(status), None) => format!("HTTP {status}"),
        (None, Some(message)) => message.to_owned(),
        (None, None) => prefix.to_owned(),
    })
}

fn format_retry_notice(payload: &Value, reason: &str, error: &str) -> String {
    let attempt = payload["attempt"].as_u64().unwrap_or_default();
    let delay = Duration::from_nanos(payload["delay_ns"].as_u64().unwrap_or_default());
    let tries = match payload["max_attempts"].as_u64() {
        Some(max) => format!("attempt {attempt} of {max}"),
        None => format!("attempt {attempt}"),
    };
    let detail = error.lines().next().unwrap_or_default().trim();
    let detail = if detail.is_empty() || detail == reason {
        String::new()
    } else {
        format!(": {detail}")
    };
    format!(
        "{reason}, retrying in {:.1}s ({tries}){detail}",
        delay.as_secs_f64()
    )
    .trim_start_matches([',', ' '])
    .to_owned()
}

fn completion_agent(text: &str) -> Option<&str> {
    text.rsplit_once("<subagent_completion agent_id=\"")
        .and_then(|(_, rest)| rest.split_once('"'))
        .map(|(agent, _)| agent)
}

pub fn background_notices(text: &str) -> Option<Vec<(NoticeLevel, String)>> {
    const OPEN: &str = "<task-notification>";
    let rest = text.trim_start().strip_prefix(OPEN)?;
    let tag = |notification: &str, name: &str| {
        notification
            .split_once(&format!("<{name}>"))
            .and_then(|(_, rest)| rest.split_once(&format!("</{name}>")))
            .map(|(value, _)| {
                value
                    .replace("&lt;", "<")
                    .replace("&gt;", ">")
                    .replace("&amp;", "&")
            })
    };
    Some(
        rest.split(OPEN)
            .map(|notification| {
                let level = match tag(notification, "status").as_deref() {
                    Some("completed") => NoticeLevel::Info,
                    _ => NoticeLevel::Warning,
                };
                let summary = tag(notification, "summary").unwrap_or_else(|| {
                    tag(notification, "task-id").map_or_else(
                        || "background task finished".to_owned(),
                        |id| format!("background task {id} finished"),
                    )
                });
                (level, summary)
            })
            .collect(),
    )
}

pub fn text_payload<'a>(
    event: &'a AgentEvent,
    delta: Option<TextDeltaRef<'a>>,
) -> Option<TextDeltaRef<'a>> {
    if !matches!(
        event.kind,
        AgentEventKind::AssistantDelta
            | AgentEventKind::AssistantMessage
            | AgentEventKind::ReasoningSummaryDelta
    ) {
        return None;
    }
    delta.or_else(|| serde_json::from_str(event.payload.get()).ok())
}

pub enum Accepted {
    Prompt { request_id: Option<String> },
    Steer { id: Option<String>, text: String },
}

pub struct Mapped {
    pub accepted: Option<Accepted>,
    pub changed: bool,
}

impl EventMapper {
    pub fn subagent() -> Self {
        Self {
            subagent: true,
            ..Self::default()
        }
    }

    pub fn reset(&mut self) {
        self.assistant.clear();
        self.calls.clear();
        self.restarted.clear();
        self.reasoning.clear();
        self.tools.clear();
        self.active_tools.clear();
        self.names.clear();
    }

    pub(crate) fn reset_usage(&mut self) {
        self.usage = Usage::default();
        self.last = Usage::default();
        self.session = Usage::default();
    }

    pub fn set_runners(&mut self, runners: Vec<RunnerRoute>) {
        self.runners = runners;
    }

    pub fn learn_agent(&mut self, id: impl ToString, role: impl Into<String>) {
        self.agents.insert(id.to_string(), role.into());
    }

    pub fn replay_tool_call(
        &mut self,
        transcript: &mut Transcript,
        call_id: &str,
        name: &str,
        arguments: &str,
        parent_call_id: Option<&str>,
    ) {
        let arguments = serde_json::from_str::<Value>(arguments)
            .unwrap_or_else(|_| Value::String(arguments.to_owned()));
        self.tool_call(
            transcript,
            &serde_json::json!({
                "call_id": call_id,
                "tool": name,
                "arguments": arguments,
                "parent_call_id": parent_call_id,
            }),
        );
        self.usage.tool_calls -= 1;
    }

    pub fn replay_tool_result(
        &mut self,
        transcript: &mut Transcript,
        call_id: &str,
        output: String,
        failed: bool,
    ) {
        let Some(name) = self.names.get(call_id).cloned() else {
            return;
        };
        let status_str = if failed { "failed" } else { "completed" };
        if output.trim_start().starts_with('[')
            && let Ok(content @ Value::Array(_)) = serde_json::from_str::<Value>(&output)
        {
            self.tool_result(
                transcript,
                &serde_json::json!({
                    "call_id": call_id,
                    "tool": name,
                    "status": status_str,
                    "result": content,
                }),
            );
            return;
        }
        self.active_tools.retain(|(id, _)| id != call_id);
        let Some(index) = self.index(transcript, call_id) else {
            return;
        };
        let outcome = outcome_from_raw(&name, output, &Value::Null);
        let status = outcome.status.unwrap_or(if failed {
            ToolStatus::Failed
        } else {
            ToolStatus::Completed
        });
        self.apply_outcome(transcript, index, call_id, &name, outcome, status, None);
    }

    pub const fn retry(&self) -> Option<&Retry> {
        self.retry.as_ref()
    }

    pub fn tool_activity(&self) -> Option<&'static str> {
        self.active_tools.last().map(|(_, activity)| *activity)
    }

    pub fn take_undelivered(&mut self) -> Vec<String> {
        self.undelivered.drain(..).collect()
    }

    pub const fn begin_turn(&mut self) {
        self.reported = false;
    }

    pub const fn reported(&self) -> bool {
        self.reported
    }

    pub const fn session_usage(&self) -> Usage {
        self.session
    }

    pub const fn last_usage(&self) -> Usage {
        self.last
    }

    pub const fn turn_start(&self) -> usize {
        self.turn_start
    }

    pub const fn mark_turn_start(&mut self, index: usize) {
        self.turn_start = index;
    }

    pub fn replayed_prompt(&mut self, request_id: String) {
        self.replayed = Some(request_id);
    }

    pub fn apply(
        &mut self,
        transcript: &mut Transcript,
        event: &AgentEvent,
        delta: Option<TextDeltaRef<'_>>,
    ) -> Mapped {
        let _span = nanocode_trace::info_span!(target: TUI_TARGET, "nc.transcript.apply", event.kind = ?event.kind, event.bytes = event.payload.get().len(), cells = transcript.len()).entered();
        let mut mapped = Mapped {
            accepted: None,
            changed: false,
        };
        if let Some(delta) = text_payload(event, delta) {
            self.retry = None;
            mapped.changed = match event.kind {
                AgentEventKind::ReasoningSummaryDelta => {
                    self.reasoning(transcript, delta.model_call_index.into(), &delta.text)
                }
                kind => {
                    let key = delta
                        .item_id
                        .unwrap_or_else(|| Cow::Owned(format!("call-{}", delta.model_call_index)));
                    self.assistant(
                        transcript,
                        (&key, Some(u64::from(delta.model_call_index))),
                        kind == AgentEventKind::AssistantMessage,
                        &delta.text,
                    )
                }
            };
            return mapped;
        }
        let Ok(payload) = serde_json::from_str::<Value>(event.payload.get()) else {
            transcript.push(CellKind::Notice(
                NoticeLevel::Error,
                format!("undecodable {:?} event", event.kind),
            ));
            mapped.changed = true;
            return mapped;
        };
        mapped.changed = match event.kind {
            AgentEventKind::InputAccepted => {
                let text = prompt_text(&payload["input"]);
                let text = if self.subagent {
                    subagent_prompt_display(&text)
                } else {
                    text
                };
                let shown = text.as_str();
                let replayed = payload["kind"] != "steer"
                    && self
                        .replayed
                        .take_if(|id| payload["request_id"].as_str() == Some(id.as_str()))
                        .is_some();
                if !replayed {
                    match (completion_agent(shown), background_notices(shown)) {
                        (Some(agent), _) => {
                            transcript.push(CellKind::Notice(
                                NoticeLevel::Info,
                                format!("subagent #{agent} completed · continuing"),
                            ));
                        }
                        (None, Some(notices)) => {
                            for (level, notice) in notices {
                                transcript.push(CellKind::Notice(level, notice));
                            }
                        }
                        (None, None) => {
                            transcript.push(CellKind::User(
                                crate::side::prompt_display(shown).to_owned(),
                            ));
                        }
                    }
                }
                self.reasoning.clear();
                if payload["kind"] == "steer" {
                    self.undelivered.push_back(text.clone());
                }
                mapped.accepted = Some(match payload["kind"].as_str() {
                    Some("steer") => Accepted::Steer {
                        id: payload["item_id"]
                            .as_str()
                            .and_then(|item| item.rsplit_once(":steer:"))
                            .map(|(_, id)| id.to_owned()),
                        text,
                    },
                    _ => Accepted::Prompt {
                        request_id: payload["request_id"].as_str().map(str::to_owned),
                    },
                });
                true
            }
            AgentEventKind::RunSteered => {
                self.undelivered.pop_front();
                false
            }
            AgentEventKind::RunStarted => {
                self.reset();
                self.undelivered.clear();
                self.usage = Usage::default();
                self.work = Work::default();
                self.retry = None;
                self.reported = false;
                self.turn_start = transcript.len();
                false
            }
            AgentEventKind::ModelCallCompleted => {
                let usage = &payload["usage"];
                self.usage.input += usage["input_tokens"].as_u64().unwrap_or_default();
                self.usage.output += usage["output_tokens"].as_u64().unwrap_or_default();
                self.usage.cached += usage["input_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap_or_default();
                self.retry = None;
                transcript.push_detail(model_call_line(&payload));
                true
            }
            AgentEventKind::AssistantDelta | AgentEventKind::AssistantMessage => {
                let key = payload["item_id"].as_str().map_or_else(
                    || Cow::Owned(format!("call-{}", payload["model_call_index"])),
                    Cow::Borrowed,
                );
                self.assistant(
                    transcript,
                    (&key, payload["model_call_index"].as_u64()),
                    event.kind == AgentEventKind::AssistantMessage,
                    payload["text"].as_str().unwrap_or_default(),
                )
            }
            AgentEventKind::ReasoningSummaryDelta => self.reasoning(
                transcript,
                payload["model_call_index"].as_u64().unwrap_or_default(),
                payload["text"].as_str().unwrap_or_default(),
            ),
            AgentEventKind::ToolCall => {
                self.retry = None;
                self.tool_call(transcript, &payload);
                self.work.note(
                    payload["tool"].as_str().unwrap_or_default(),
                    &arguments(&payload),
                );
                true
            }
            AgentEventKind::ToolResult => {
                self.tool_result(transcript, &payload);
                true
            }
            AgentEventKind::ToolNotification => self.tool_notification(transcript, &payload),
            AgentEventKind::RunError => {
                let full = payload["message"].as_str().unwrap_or("run error");
                let message = plain_error(full, None, false);
                let fresh =
                    !transcript.has_notice_since(self.turn_start, NoticeLevel::Error, &message);
                if fresh {
                    let detailed = message != full.trim();
                    transcript.push(CellKind::Notice(NoticeLevel::Error, message));
                    if detailed {
                        transcript.push_detail(full.to_owned());
                    }
                }
                fresh
            }
            AgentEventKind::ModelCallFailed => {
                self.retry = None;
                let full = payload["error"].as_str().unwrap_or_default();
                let message = plain_error(full, None, false);
                transcript.push(CellKind::Notice(
                    NoticeLevel::Warning,
                    format!("model call failed: {message}"),
                ));
                if message != full.trim() {
                    transcript.push_detail(full.to_owned());
                }
                true
            }
            AgentEventKind::ModelAttemptRetrying => {
                self.restart(payload["model_call_index"].as_u64());
                let delay = Duration::from_nanos(payload["delay_ns"].as_u64().unwrap_or_default());
                let error = payload["error"].as_str().unwrap_or_default();
                let message = retry_error_detail(error);
                let detail = message.as_deref().unwrap_or(error);
                let reason = retry_reason(&payload, detail);
                let notice = format_retry_notice(&payload, &reason, detail);
                self.retry = Some(Retry {
                    reason: message
                        .as_deref()
                        .filter(|message| !message.is_empty())
                        .map_or(reason, |message| {
                            escape_terminal_controls_inline(message).into_owned()
                        }),
                    at: Instant::now() + delay,
                    attempt: payload["attempt"].as_u64().unwrap_or_default(),
                    attempts: payload["max_attempts"].as_u64(),
                });
                transcript.push(CellKind::Notice(NoticeLevel::Warning, notice));
                true
            }
            AgentEventKind::CompactionStarted => {
                let held = payload["trigger"] == "overflow";
                self.compaction_start = match held {
                    true => transcript.push(CellKind::Notice(
                        NoticeLevel::Info,
                        "compacting context…".into(),
                    )),
                    false => transcript.len(),
                };
                held
            }
            AgentEventKind::CompactionSettled if payload["status"] != "installed" => false,
            AgentEventKind::CompactionSettled => {
                let fresh = !transcript.has_notice_since(
                    self.compaction_start,
                    NoticeLevel::Info,
                    COMPACTED,
                );
                if fresh {
                    transcript.push(CellKind::Notice(NoticeLevel::Info, COMPACTED.into()));
                }
                fresh
            }
            AgentEventKind::RunCompleted | AgentEventKind::RunFailed => {
                let status = payload["status"].as_str().unwrap_or("failed");
                let tool_status = match status {
                    "completed" => ToolStatus::Completed,
                    "cancelled" => ToolStatus::Cancelled,
                    _ => ToolStatus::Failed,
                };
                transcript.finish_running_tools(tool_status);
                self.retry = None;
                transcript.push(CellKind::Summary(summary(
                    &payload,
                    status,
                    self.usage,
                    &self.work.recap(),
                )));
                self.last = self.usage;
                self.session.input += self.usage.input;
                self.session.cached += self.usage.cached;
                self.session.output += self.usage.output;
                self.session.tool_calls += self.usage.tool_calls;
                self.session.turns += 1;
                self.session.unpriced |= payload["cost_status"] == "unpriced";
                if let Some(cost) = payload["cost_usd"].as_f64() {
                    let reported = payload["cost_status"] == "reported_by_provider";
                    let (total, all) = self.session.cost.unwrap_or((0.0, true));
                    self.session.cost = Some((total + cost, all && reported));
                }
                self.reported = true;
                self.reset();
                true
            }
            _ => false,
        };
        mapped
    }

    fn restart(&mut self, call: Option<u64>) {
        let dead: Vec<String> = self
            .calls
            .iter()
            .filter(|(_, owner)| **owner == call)
            .map(|(key, _)| key.clone())
            .collect();
        for key in dead {
            self.calls.remove(&key);
            if let Some(index) = self.assistant.remove(&key) {
                self.restarted.push((call, index));
            }
        }
    }

    fn assistant(
        &mut self,
        transcript: &mut Transcript,
        (key, call): (&str, Option<u64>),
        final_message: bool,
        text: &str,
    ) -> bool {
        if !self.assistant.contains_key(key)
            && !text.is_empty()
            && let Some(position) = self.restarted.iter().position(|(owner, _)| *owner == call)
        {
            let (_, index) = self.restarted.remove(position);
            self.assistant.insert(key.to_owned(), index);
            self.calls.insert(key.to_owned(), call);
            return transcript.update(index, |cell| {
                if let CellKind::Assistant(existing) = cell {
                    text.clone_into(existing);
                }
            });
        }
        if self.calls.get(key) != Some(&call) {
            self.calls.insert(key.to_owned(), call);
        }
        match self.assistant.get(key).copied() {
            Some(_) if text.is_empty() && !final_message => false,
            Some(index) if !final_message => transcript.append(index, text),
            Some(index) => match transcript.get(index) {
                Some(CellKind::Assistant(existing)) if text.starts_with(existing.as_str()) => {
                    let start = existing.len();
                    start < text.len() && transcript.append(index, &text[start..])
                }
                _ => transcript.update(index, |cell| {
                    if let CellKind::Assistant(existing) = cell {
                        text.clone_into(existing);
                    }
                }),
            },
            None if !text.is_empty() => {
                let index = transcript.push(CellKind::Assistant(text.to_owned()));
                self.assistant.insert(key.to_owned(), index);
                self.reasoning.clear();
                true
            }
            None => false,
        }
    }

    fn reasoning(&mut self, transcript: &mut Transcript, call: u64, text: &str) -> bool {
        match self.reasoning.get(&call).copied() {
            Some(index) if transcript.last().is_some_and(|(last, _)| last == index) => {
                !text.is_empty() && transcript.append(index, text)
            }
            _ if !text.is_empty() => {
                let index = transcript.push(CellKind::Reasoning(text.to_owned()));
                self.reasoning.insert(call, index);
                true
            }
            _ => false,
        }
    }

    fn tool_call(&mut self, transcript: &mut Transcript, payload: &Value) {
        self.usage.tool_calls += 1;
        let call_id = payload["call_id"].as_str().unwrap_or_default().to_owned();
        let name = payload["tool"].as_str().unwrap_or("tool").to_owned();
        let parent = payload["parent_call_id"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| {
                call_id
                    .rsplit_once('/')
                    .map(|(parent, _)| parent.to_owned())
            });
        let arguments = arguments(payload);
        if name == "write_stdin"
            && let Some(session) = arguments["session_id"].as_i64()
        {
            self.stdin.insert(call_id.clone(), session);
        }
        if arguments["run_in_background"].as_bool() == Some(true) {
            self.background.insert(call_id.clone());
        }
        let mut cell = ToolCell::new(call_id.clone(), name.clone());
        describe_tool(&mut cell, &name, &arguments);
        self.annotate(&mut cell, &name, &arguments);
        let activity = match cell.name.as_str() {
            "run" => "Running a command",
            "code" => "Running a code cell",
            "patch" | "edit" | "write" => "Editing files",
            "read" => "Reading files",
            _ => "Running a tool",
        };
        self.active_tools.push((call_id.clone(), activity));
        self.reasoning.clear();
        self.names.insert(call_id.clone(), name.clone());
        if name == "wait"
            && let Some(cell_id) = cell_id_argument(&arguments)
            && let Some((origin, link)) = self
                .links
                .iter_mut()
                .find(|(_, link)| link.cell_id == cell_id)
        {
            link.latest.clone_from(&call_id);
            self.waits.insert(call_id.clone(), origin.clone());
        }
        if let Some(parent) = parent
            && let Some(target) = self.target(&parent)
            && let Some(index) = self.index(transcript, &target)
        {
            let pushed = transcript.update(index, |kind| {
                if let CellKind::Tool(tool) = kind
                    && let Some(owner) = tool.find_mut(&target)
                {
                    owner.children.push(cell.clone());
                }
            });
            if pushed {
                self.tools.insert(call_id, index);
                return;
            }
        }
        let index = transcript.push(CellKind::Tool(cell));
        self.tools.insert(call_id, index);
    }

    fn target(&self, parent: &str) -> Option<String> {
        if let Some(link) = self.links.get(parent) {
            return Some(link.latest.clone());
        }
        self.names.contains_key(parent).then(|| parent.to_owned())
    }

    fn index(&self, transcript: &Transcript, call_id: &str) -> Option<usize> {
        self.tools
            .get(call_id)
            .copied()
            .or_else(|| transcript.find_tool(call_id))
    }

    fn annotate(&self, cell: &mut ToolCell, name: &str, arguments: &Value) {
        let agent = |id: &Value| {
            let id = match id {
                Value::String(id) => id.clone(),
                Value::Null => return None,
                other => other.to_string(),
            };
            Some(match self.agents.get(&id) {
                Some(role) => format!("#{id} {role}"),
                None => format!("#{id}"),
            })
        };
        match name {
            "send_agent_message" | "close_agent" | "interrupt_agent" => {
                if let Some(label) = agent(&arguments["agent_id"]) {
                    cell.title = label;
                }
            }
            "wait_agent" => {
                if let Some(ids) = arguments["agent_ids"].as_array() {
                    cell.title = ids.iter().filter_map(agent).collect::<Vec<_>>().join(", ");
                }
            }
            _ => {}
        }
        if let Some(runner) = self.runner(name, arguments) {
            cell.details.push(format!("on {runner}"));
        }
    }

    fn runner(&self, name: &str, arguments: &Value) -> Option<String> {
        let mut paths = ["workdir", "cwd", "path", "file_path", "notebook_path"]
            .into_iter()
            .filter_map(|key| arguments.get(key).and_then(Value::as_str))
            .map(str::to_owned)
            .collect::<Vec<_>>();
        if name == "apply_patch" {
            paths.extend(patch_files(&patch_text(arguments)));
        }
        self.runners
            .iter()
            .find(|runner| {
                let mount = format!("/{}", runner.name);
                paths.iter().any(|path| {
                    path == &mount
                        || path
                            .strip_prefix(&mount)
                            .is_some_and(|rest| rest.starts_with('/'))
                })
            })
            .or_else(|| {
                (!paths.is_empty() || ROUTED_TOOLS.contains(&name))
                    .then(|| self.runners.iter().find(|runner| runner.replace))
                    .flatten()
            })
            .map(|runner| runner.name.clone())
    }

    fn tool_result(&mut self, transcript: &mut Transcript, payload: &Value) {
        let call_id = payload["call_id"].as_str().unwrap_or_default();
        self.active_tools.retain(|(id, _)| id != call_id);
        let name = payload["tool"]
            .as_str()
            .map(str::to_owned)
            .or_else(|| self.names.get(call_id).cloned())
            .unwrap_or_else(|| "tool".to_owned());
        let Some(index) = self.index(transcript, call_id) else {
            self.tool_call(
                transcript,
                &serde_json::json!({
                    "call_id": call_id,
                    "tool": name,
                    "parent_call_id": payload["parent_call_id"],
                }),
            );
            self.usage.tool_calls -= 1;
            if self.index(transcript, call_id).is_some() {
                self.tool_result(transcript, payload);
            }
            return;
        };
        let outcome = outcome(&name, payload);
        self.learn_agents(&name, payload);
        let duration = payload["duration_ns"].as_u64().map(Duration::from_nanos);
        let status = outcome.status.unwrap_or(match payload["status"].as_str() {
            Some("completed") => ToolStatus::Completed,
            Some("cancelled") => ToolStatus::Cancelled,
            _ => ToolStatus::Failed,
        });
        self.apply_outcome(transcript, index, call_id, &name, outcome, status, duration);
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_outcome(
        &mut self,
        transcript: &mut Transcript,
        index: usize,
        call_id: &str,
        name: &str,
        mut outcome: Outcome,
        mut status: ToolStatus,
        duration: Option<Duration>,
    ) {
        let raw_ref = if outcome.raw.is_empty() {
            outcome.text.as_str()
        } else {
            outcome.raw.as_str()
        };
        let yielded = matches!(name, "exec" | "code_mode" | "js")
            .then(|| yielded_cell(raw_ref))
            .flatten();
        if let Some(cell_id) = &yielded {
            self.links.insert(
                call_id.to_owned(),
                CodeLink {
                    cell_id: cell_id.clone(),
                    latest: call_id.to_owned(),
                },
            );
            outcome.status = Some(ToolStatus::Yielded);
            status = ToolStatus::Yielded;
        }
        let flagged = self.background.remove(call_id);
        let background = (outcome.background || flagged)
            && name != "write_stdin"
            && status == ToolStatus::Completed;
        let status = if background {
            ToolStatus::Yielded
        } else {
            status
        };
        if background && let Some(session) = outcome.session {
            self.sessions.insert(session, call_id.to_owned());
        }
        if name == "write_stdin"
            && outcome.session.is_none()
            && let Some(session) = self.stdin.remove(call_id)
            && let Some(origin) = self.sessions.remove(&session)
            && let Some(index) = self.index(transcript, &origin)
        {
            let exit_code = outcome.exit_code;
            transcript.update(index, |cell| {
                if let CellKind::Tool(top) = cell
                    && let Some(tool) = top.find_mut(&origin)
                    && tool.status == ToolStatus::Yielded
                {
                    tool.status = ToolStatus::Completed;
                    tool.exit_code = exit_code;
                    if tool.name == STILL_RUNNING {
                        "run".clone_into(&mut tool.name);
                    }
                    tool.details.push("finished below".to_owned());
                }
            });
        }
        let raw_output = if outcome.raw == outcome.text {
            String::new()
        } else {
            outcome.raw
        };
        transcript.update(index, |cell| {
            if let CellKind::Tool(top) = cell
                && let Some(tool) = top.find_mut(call_id)
            {
                tool.status = status;
                if background && tool.name == "run" {
                    STILL_RUNNING.clone_into(&mut tool.name);
                }
                tool.duration = duration;
                if tool.output_body == ToolBody::Text && looks_like_diff(&outcome.text) {
                    tool.output_body = ToolBody::Diff;
                }
                if let Some(cell_id) = &yielded {
                    tool.title = format!("cell {cell_id}");
                }
                tool.exit_code = outcome.exit_code;
                tool.details.extend(outcome.details);
                if outcome.text.capacity() > outcome.text.len() + 1024 {
                    outcome.text.shrink_to_fit();
                }
                tool.output = outcome.text;
                tool.raw_output = raw_output;
            }
        });
        if status != ToolStatus::Yielded
            && let Some(origin) = self.waits.get(call_id).cloned()
        {
            self.links.remove(&origin);
            if let Some(index) = self.index(transcript, &origin) {
                transcript.update(index, |cell| {
                    if let CellKind::Tool(top) = cell
                        && let Some(tool) = top.find_mut(&origin)
                        && tool.status == ToolStatus::Yielded
                    {
                        tool.status = status;
                        tool.details.push("finished below".to_owned());
                    }
                });
            }
        }
    }

    fn tool_notification(&self, transcript: &mut Transcript, payload: &Value) -> bool {
        let call_id = payload["call_id"].as_str().unwrap_or_default();
        let text = payload["text"].as_str().unwrap_or_default();
        let Some(target) = self.target(call_id) else {
            return false;
        };
        let Some(index) = self.index(transcript, &target) else {
            return false;
        };
        transcript.update(index, |cell| {
            if let CellKind::Tool(top) = cell
                && let Some(tool) = top.find_mut(&target)
                && tool.status == ToolStatus::Running
            {
                text.clone_into(&mut tool.output);
            }
        })
    }

    fn learn_agents(&mut self, name: &str, payload: &Value) {
        if !matches!(
            name,
            "spawn_agent" | "wait_agent" | "list_agents" | "close_agent" | "interrupt_agent"
        ) {
            return;
        }
        let mut texts = Vec::new();
        collect_text(&payload["result"], &mut texts);
        let parsed = serde_json::from_str::<Value>(texts.concat().trim()).ok();
        for value in [parsed.as_ref(), Some(&payload["structured_result"])]
            .into_iter()
            .flatten()
        {
            self.learn_agent_values(value);
        }
    }

    fn learn_agent_values(&mut self, value: &Value) {
        match value {
            Value::Object(map) => {
                if let (Some(id), Some(role)) =
                    (map.get("agent_id"), map.get("role").and_then(Value::as_str))
                {
                    let id = id.as_str().map_or_else(|| id.to_string(), str::to_owned);
                    self.agents.insert(id, role.to_owned());
                }
                map.values()
                    .for_each(|value| self.learn_agent_values(value));
            }
            Value::Array(items) => items.iter().for_each(|item| self.learn_agent_values(item)),
            _ => {}
        }
    }
}

#[derive(Default)]
struct Outcome {
    text: String,
    raw: String,
    exit_code: Option<i64>,
    details: Vec<String>,
    status: Option<ToolStatus>,
    session: Option<i64>,
    background: bool,
}

fn outcome(name: &str, payload: &Value) -> Outcome {
    let mut texts = Vec::new();
    collect_text(&payload["result"], &mut texts);
    outcome_from_raw(name, joined(texts), &payload["structured_result"])
}

fn joined(mut texts: Vec<String>) -> String {
    if texts.len() <= 1 {
        return texts.pop().unwrap_or_default();
    }
    let mut raw = String::new();
    for text in texts.iter().filter(|text| !text.is_empty()) {
        if !raw.is_empty() && !raw.ends_with('\n') && !text.starts_with('\n') {
            raw.push('\n');
        }
        raw.push_str(text);
    }
    raw
}

fn outcome_from_raw(name: &str, raw: String, structured: &Value) -> Outcome {
    if name == "python" {
        return Outcome {
            text: raw,
            ..Outcome::default()
        };
    }
    let parsed = tool_display::parse_tool_outcome(name, &raw, structured, false);
    let status = parsed.code_status.map(|code| match code {
        CodeStatus::Completed => ToolStatus::Completed,
        CodeStatus::Failed => ToolStatus::Failed,
        CodeStatus::Cancelled => ToolStatus::Cancelled,
        CodeStatus::Yielded => ToolStatus::Yielded,
    });
    let (text, saved_raw) = if parsed.formatted {
        let keep_raw = if matches!(name, "exec_command" | "write_stdin") {
            String::new()
        } else {
            raw
        };
        (parsed.text, keep_raw)
    } else if parsed.raw_preserved && !parsed.text.trim_start().starts_with('{') {
        (raw, String::new())
    } else {
        (humanize(&parsed.text), raw)
    };
    Outcome {
        text,
        raw: saved_raw,
        exit_code: parsed.exit_code,
        details: parsed.details,
        status,
        session: parsed.session_id,
        background: parsed.background,
    }
}

fn arguments(payload: &Value) -> Value {
    match &payload["arguments"] {
        Value::String(text) => {
            serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.clone()))
        }
        other => other.clone(),
    }
}

pub fn tool_label(name: &str, arguments: &Value) -> String {
    if name == "python" {
        return name.to_owned();
    }
    tool_display::tool_label(name, arguments)
}

pub fn describe_tool(cell: &mut ToolCell, name: &str, arguments: &Value) {
    let summary = if name == "python" {
        tool_display::ToolSummary {
            name: name.to_owned(),
            input: tool_display::extract_code(arguments),
            input_body: ToolInputBody::Code,
            language: name.to_owned(),
            output_preview: true,
            ..Default::default()
        }
    } else {
        tool_display::describe_tool(name, arguments)
    };
    cell.name = summary.name;
    cell.title = summary.title;
    cell.input = summary.input;
    cell.input_body = match summary.input_body {
        ToolInputBody::Text => ToolBody::Text,
        ToolInputBody::Code => ToolBody::Code,
        ToolInputBody::Diff => ToolBody::Diff,
    };
    cell.language = summary.language;
    cell.files = summary.files;
    cell.details = summary.details;
    cell.output_preview = summary.output_preview;
    if let Some(workdir) = arguments.get("workdir").and_then(Value::as_str) {
        cell.details.push(format!(
            "in {}",
            shorten_home(std::path::Path::new(workdir))
        ));
    }
}

pub fn runner_routes(runtime: &nanocode::Nanocode) -> Vec<RunnerRoute> {
    runtime
        .list_runners()
        .into_iter()
        .filter(|runner| runner.protocol == nanocode::RunnerProtocol::Tools)
        .map(|runner| RunnerRoute {
            replace: runner.mode == nanocode::code_mode::attachment::RemoteMode::Replace,
            name: runner.name,
        })
        .collect()
}

fn prompt_text(input: &Value) -> String {
    match input {
        Value::String(text) => crate::rex_mentions::prompt_display(text).to_owned(),
        other => {
            let mut texts = Vec::new();
            collect_text(other, &mut texts);
            if texts.is_empty() {
                other.to_string()
            } else {
                texts.join("\n")
            }
        }
    }
}

fn collect_text(value: &Value, texts: &mut Vec<String>) {
    match value {
        Value::String(text) => texts.push(text.clone()),
        Value::Array(items) => items.iter().for_each(|item| collect_text(item, texts)),
        Value::Object(map) => {
            let kind = map.get("type").and_then(Value::as_str);
            if let Some(Value::String(text)) = map.get("text") {
                texts.push(crate::rex_mentions::prompt_display(text).to_owned());
            } else if kind.is_some_and(|kind| kind.contains("image")) {
                texts.push(media_label("image", map, &["path", "image_url", "file_id"]));
            } else if matches!(kind, Some("input_file" | "file" | "document")) {
                if let Some(text) = map
                    .get("source")
                    .and_then(Value::as_object)
                    .filter(|source| source.get("type").and_then(Value::as_str) == Some("text"))
                    .and_then(|source| source.get("data").and_then(Value::as_str))
                {
                    texts.push(crate::rex_mentions::prompt_display(text).to_owned());
                } else {
                    let keys = ["filename", "path", "file_data", "file_url", "file_id"];
                    texts.push(media_label("file", map, &keys));
                }
            } else if kind.is_some_and(|kind| kind.contains("audio")) {
                texts.push(media_label("audio", map, &["path", "audio_url", "file_id"]));
            } else if kind == Some("encrypted_content") {
                texts.push("[encrypted content]".to_owned());
            } else {
                map.values().for_each(|item| collect_text(item, texts));
            }
        }
        _ => {}
    }
}

fn media_label(kind: &str, map: &serde_json::Map<String, Value>, keys: &[&str]) -> String {
    let source = map.get("source").and_then(Value::as_object);
    let name = keys
        .iter()
        .filter_map(|key| map.get(*key).and_then(Value::as_str))
        .chain(source.into_iter().flat_map(|source| {
            ["url", "file_id"]
                .into_iter()
                .filter_map(|key| source.get(key).and_then(Value::as_str))
        }))
        .find_map(media_name)
        .or_else(|| {
            source
                .and_then(|source| source.get("media_type").and_then(Value::as_str))
                .filter(|mime| !mime.is_empty())
        })
        .unwrap_or("attached");
    format!("[{kind}: {name}]")
}

fn media_name(source: &str) -> Option<&str> {
    let data = source
        .split_at_checked(5)
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("data:"))
        .map(|(_, rest)| rest);
    let name = match data.or_else(|| source.strip_prefix("nanocode-blob:")) {
        Some(rest) => rest.split([';', ',']).next().unwrap_or(rest),
        None => source.rsplit('/').next().unwrap_or(source),
    };
    (!name.is_empty()).then_some(name)
}

pub fn humanize(text: &str) -> String {
    let trimmed = text.trim();
    if !trimmed.starts_with('{') {
        return text.to_owned();
    }
    let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
        return text.to_owned();
    };
    match &value {
        Value::Object(map) if map.contains_key("stdout") || map.contains_key("stderr") => {
            let mut parts = Vec::new();
            for key in ["stdout", "stderr", "output"] {
                if let Some(text) = map
                    .get(key)
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())
                {
                    parts.push(text.trim_end().to_owned());
                }
            }
            if let Some(code) = map
                .get("exit_code")
                .and_then(Value::as_i64)
                .filter(|code| *code != 0)
            {
                parts.push(format!("exit code {code}"));
            }
            parts.join("\n")
        }
        Value::Object(map)
            if map.contains_key("agents")
                || map.contains_key("agent_id")
                || map.contains_key("spawned") =>
        {
            let mut lines = Vec::new();
            agent_lines(&value, &mut lines);
            if lines.is_empty() {
                text.to_owned()
            } else {
                lines.join("\n")
            }
        }
        Value::Object(map) => map
            .iter()
            .map(|(key, value)| match value {
                Value::String(text) => format!("{key}: {text}"),
                other => format!("{key}: {other}"),
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => text.to_owned(),
    }
}

fn agent_lines(value: &Value, lines: &mut Vec<String>) {
    match value {
        Value::Object(map) if map.contains_key("agent_id") => {
            let id = map
                .get("agent_id")
                .map(Value::to_string)
                .unwrap_or_default();
            let role = map.get("role").and_then(Value::as_str).unwrap_or("agent");
            let status = &value["status"];
            let state = status["state"].as_str().unwrap_or("unknown");
            let mut line = format!("#{id} {role} · {state}");
            match &status["output"] {
                Value::Null => {}
                Value::String(output) => {
                    line.push_str(&format!(" · {}", output.lines().next().unwrap_or_default()));
                }
                other => line.push_str(&format!(" · {other}")),
            }
            if let Some(error) = status["error"].as_str() {
                line.push_str(&format!(" · {error}"));
            }
            let usage = &value["usage"];
            let reported = usage["estimated_cost_turns"].as_u64().is_none();
            let cost = usage["cost_usd"]
                .as_str()
                .and_then(|cost| cost.parse::<f64>().ok());
            let unpriced = usage["unpriced_turns"].as_u64().unwrap_or_default() != 0;
            if let Some(label) = cost_label(cost.map(|cost| (cost, reported)), unpriced) {
                line.push_str(&format!(" · {label}"));
            }
            lines.push(line);
        }
        Value::Object(map) => map.values().for_each(|value| agent_lines(value, lines)),
        Value::Array(items) => items.iter().for_each(|item| agent_lines(item, lines)),
        _ => {}
    }
}

pub fn looks_like_diff(text: &str) -> bool {
    text.starts_with("diff --git") || text.starts_with("--- ") && text.contains("\n+++ ")
}

fn summary(payload: &Value, status: &str, observed: Usage, recap: &str) -> String {
    let mut parts = Vec::new();
    if status != "completed" {
        parts.push(status.to_owned());
    }
    if let Some(duration) = payload["duration_ns"].as_u64() {
        parts.push(nanocode_tui::format::format_duration(duration));
    }
    let tools = payload["tool_calls"]
        .as_u64()
        .unwrap_or(observed.tool_calls);
    if !recap.is_empty() {
        parts.push(recap.to_owned());
    } else if tools > 0 {
        parts.push(format!(
            "{tools} tool call{}",
            if tools == 1 { "" } else { "s" }
        ));
    }
    let usage = &payload["usage"];
    let (input, output, cached) = match (
        usage["input_tokens"].as_u64(),
        usage["output_tokens"].as_u64(),
    ) {
        (Some(input), Some(output)) => (
            input,
            output,
            usage["cached_input_tokens"].as_u64().unwrap_or_default(),
        ),
        _ => (observed.input, observed.output, observed.cached),
    };
    if input > 0 || output > 0 {
        let mut usage_text = format!("{} in · {} out", tokens(input), tokens(output));
        if cached > 0 {
            usage_text.push_str(&format!(" · {} cached", tokens(cached)));
        }
        parts.push(usage_text);
    }
    let reported = payload["cost_status"] == "reported_by_provider";
    let cost = payload["cost_usd"].as_f64().map(|cost| (cost, reported));
    if let Some(label) = cost_label(cost, payload["cost_status"] == "unpriced") {
        parts.push(label);
    }
    parts.join(" · ")
}

pub(crate) fn cost_label(cost: Option<(f64, bool)>, unpriced: bool) -> Option<String> {
    match (cost, unpriced) {
        (Some((cost, reported)), false) => Some(dollars(cost, reported)),
        (Some((cost, reported)), true) => Some(format!("{} (partial)", dollars(cost, reported))),
        (None, true) => Some("cost unknown".to_owned()),
        (None, false) => None,
    }
}

fn dollars(cost: f64, reported: bool) -> String {
    match reported {
        true => format!("{}{cost:.6}", '$'),
        false => format!("~{}{cost:.4}", '$'),
    }
}

pub(crate) fn tokens(count: u64) -> String {
    if count >= 1_000_000 {
        format!("{:.1}M", count as f64 / 1_000_000.0)
    } else if count >= 1_000 {
        format!("{:.1}k", count as f64 / 1_000.0)
    } else {
        count.to_string()
    }
}
