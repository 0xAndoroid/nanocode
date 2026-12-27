use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use serde_json::Value;

const MAX_PREVIEW_CHARS: usize = 72;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ToolInputBody {
    #[default]
    Text,
    Code,
    Diff,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ToolCategory {
    Read,
    Edit,
    Delete,
    Move,
    Search,
    Execute,
    Think,
    Fetch,
    #[default]
    Other,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CodeStatus {
    Completed,
    Failed,
    Cancelled,
    Yielded,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PatchChunk {
    pub old_lines: Vec<String>,
    pub new_lines: Vec<String>,
    pub is_end_of_file: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PatchHunk {
    Add {
        path: String,
        content: String,
    },
    Delete {
        path: String,
    },
    Update {
        path: String,
        move_to: Option<String>,
        chunks: Vec<PatchChunk>,
    },
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ToolOutcomeView {
    pub text: String,
    pub exit_code: Option<i64>,
    pub session_id: Option<i64>,
    pub background: bool,
    pub details: Vec<String>,
    pub code_status: Option<CodeStatus>,
    pub yielded_cell_id: Option<String>,
    pub raw_preserved: bool,
    pub formatted: bool,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ToolSummary {
    pub name: String,
    pub title: String,
    pub acp_title: String,
    pub category: ToolCategory,
    pub input: String,
    pub input_body: ToolInputBody,
    pub language: String,
    pub files: Vec<String>,
    pub line: Option<u32>,
    pub details: Vec<String>,
    pub output_preview: bool,
    pub workdir: Option<String>,
    pub is_command: bool,
    pub is_edit: bool,
}

pub fn humanize_tool(name: &str) -> String {
    name.trim_start_matches("mcp__")
        .replace("__", " · ")
        .replace('_', " ")
}

pub fn first_line(text: &str) -> (String, bool) {
    let mut lines = text.trim().lines();
    (
        lines.next().unwrap_or_default().into(),
        lines.next().is_some(),
    )
}

pub fn cell_id_argument(args: &Value) -> Option<String> {
    match &args["cell_id"] {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

pub fn extract_code(args: &Value) -> String {
    match args {
        Value::String(code) => code.clone(),
        Value::Null => String::new(),
        other => str_field(other, "code").unwrap_or_else(|| other.to_string()),
    }
}

pub fn extract_edit_pairs(args: &Value) -> (String, Vec<(String, String)>) {
    let path = any_str(args, &["file_path", "notebook_path", "Path", "path"]).unwrap_or_default();
    let pair = |v: &Value, ok: &[&str], nk: &[&str]| {
        (
            any_str(v, ok).unwrap_or_default(),
            any_str(v, nk).unwrap_or_default(),
        )
    };
    let edits = match args["edits"].as_array() {
        Some(list) => list
            .iter()
            .map(|e| pair(e, &["old_string", "oldText"], &["new_string", "newText"]))
            .collect(),
        None => vec![pair(
            args,
            &["old_string", "oldText", "Target"],
            &["new_string", "newText", "new_source", "Replacement"],
        )],
    };
    (path, edits)
}

pub fn extract_write_target(args: &Value) -> (String, String) {
    (
        any_str(args, &["file_path", "Path", "path"]).unwrap_or_default(),
        any_str(args, &["content", "Content"]).unwrap_or_default(),
    )
}

pub fn extract_text_from_value(value: &Value) -> String {
    let (mut parts, mut stack) = (Vec::new(), vec![value]);
    while let Some(cur) = stack.pop() {
        match cur {
            Value::String(t) if !t.is_empty() => parts.push(t.as_str()),
            Value::Array(items) => stack.extend(items.iter().rev()),
            Value::Object(m) => {
                if let Some(v) = ["text", "content_blocks", "content", "output"]
                    .into_iter()
                    .find_map(|k| m.get(k))
                {
                    stack.push(v);
                }
            }
            _ => {}
        }
    }
    let mut out = String::new();
    for p in parts {
        if !out.is_empty() && !out.ends_with('\n') && !p.starts_with('\n') {
            out.push('\n');
        }
        out.push_str(p);
    }
    out
}

pub fn patch_text(args: &Value) -> String {
    match args {
        Value::String(p) => p.clone(),
        other => any_str(other, &["input", "patch"]).unwrap_or_else(|| other.to_string()),
    }
}

pub fn patch_files(patch: &str) -> Vec<String> {
    const P: [&str; 4] = [
        "*** Add File: ",
        "*** Update File: ",
        "*** Delete File: ",
        "*** Move to: ",
    ];
    patch
        .lines()
        .filter_map(|l| P.iter().find_map(|p| l.strip_prefix(p)))
        .map(|p| p.trim().into())
        .collect()
}

pub fn parse_patch_hunks(patch: &str) -> Vec<PatchHunk> {
    let lines: Vec<&str> = patch.trim().lines().collect();
    let (mut s, mut e) = (0, lines.len());
    if lines.len() >= 2
        && matches!(lines[0], "<<EOF" | "<<'EOF'" | "<<\"EOF\"")
        && lines[e - 1].trim().ends_with("EOF")
    {
        s = 1;
        e -= 1;
    }
    if lines.get(s) == Some(&"*** Begin Patch") {
        s += 1;
    }
    if e > s && lines.get(e - 1) == Some(&"*** End Patch") {
        e -= 1;
    }
    let body = &lines[s..e];
    let (mut hunks, mut i) = (Vec::new(), 0);
    while i < body.len() && body[i] != "*** End Patch" {
        if let Some(p) = body[i].strip_prefix("*** Add File: ") {
            i += 1;
            let mut added = Vec::new();
            while i < body.len() && !is_hunk_hdr(body[i]) {
                if let Some(c) = body[i].strip_prefix('+') {
                    added.push(c);
                }
                i += 1;
            }
            let mut content = added.join("\n");
            if !added.is_empty() {
                content.push('\n');
            }
            hunks.push(PatchHunk::Add {
                path: p.trim().into(),
                content,
            });
        } else if let Some(p) = body[i].strip_prefix("*** Delete File: ") {
            hunks.push(PatchHunk::Delete {
                path: p.trim().into(),
            });
            i += 1;
        } else if let Some(p) = body[i].strip_prefix("*** Update File: ") {
            i += 1;
            let move_to = body
                .get(i)
                .and_then(|n| n.strip_prefix("*** Move to: "))
                .map(|d| {
                    i += 1;
                    d.trim().into()
                });
            let mut chunks = Vec::new();
            while i < body.len() && !is_hunk_hdr(body[i]) {
                if body[i].starts_with("@@") {
                    i += 1;
                }
                let mut c = PatchChunk::default();
                while i < body.len() && !is_hunk_hdr(body[i]) && !body[i].starts_with("@@") {
                    let l = body[i];
                    i += 1;
                    if l == "*** End of File" {
                        c.is_end_of_file = true;
                        break;
                    }
                    if let Some(r) = l.strip_prefix(' ') {
                        c.old_lines.push(r.into());
                        c.new_lines.push(r.into());
                    } else if let Some(r) = l.strip_prefix('-') {
                        c.old_lines.push(r.into());
                    } else if let Some(r) = l.strip_prefix('+') {
                        c.new_lines.push(r.into());
                    } else if l.is_empty() {
                        c.old_lines.push(String::new());
                        c.new_lines.push(String::new());
                    }
                }
                if !c.old_lines.is_empty() || !c.new_lines.is_empty() {
                    chunks.push(c);
                }
            }
            hunks.push(PatchHunk::Update {
                path: p.trim().into(),
                move_to,
                chunks,
            });
        } else {
            i += 1;
        }
    }
    hunks
}

fn is_hunk_hdr(l: &str) -> bool {
    l == "*** End Patch"
        || l.starts_with("*** Add File: ")
        || l.starts_with("*** Delete File: ")
        || l.starts_with("*** Update File: ")
}

fn parse_shell_text(text: &str) -> (&str, Option<i64>, Option<i64>) {
    let (header, output) = text.split_once("Output:\n").unwrap_or(("", text));
    let (mut code, mut sid) = (None, None);
    for line in header.lines() {
        if let Some(c) = line
            .strip_prefix("Process exited with code ")
            .and_then(|v| v.trim().parse().ok())
        {
            code = Some(c);
        }
        if let Some(id) = line
            .strip_prefix("Process running with session ID ")
            .and_then(|v| v.trim().parse().ok())
        {
            sid = Some(id);
        }
    }
    (output, code, sid)
}

fn strip_code_header(text: &str, acp: bool) -> &str {
    let Some(rest) = text
        .split_once('\n')
        .filter(|(s, r)| s.starts_with("Script ") && r.starts_with("Wall time"))
        .map(|(_, r)| r)
    else {
        return text;
    };
    let rest = rest
        .strip_prefix("Wall time")
        .and_then(|r| r.split_once('\n'))
        .map_or(rest, |(_, r)| r);
    let rest = if acp {
        rest.strip_prefix("Original token count")
            .and_then(|r| r.split_once('\n'))
            .map_or(rest, |(_, r)| r)
    } else {
        rest
    };
    rest.strip_prefix("Output:\n").unwrap_or(rest)
}

pub fn yielded_cell(text: &str) -> Option<String> {
    text.lines()
        .next()?
        .strip_prefix("Script running with cell ID ")
        .map(|id| id.trim().to_owned())
}

pub fn parse_tool_outcome(name: &str, raw: &str, structured: &Value, acp: bool) -> ToolOutcomeView {
    let mut out = ToolOutcomeView::default();
    match name {
        "exec_command" | "write_stdin" => {
            out.formatted = true;
            if let Some(s) = structured.get("output").and_then(Value::as_str) {
                (out.text, out.exit_code, out.session_id) = (
                    s.into(),
                    structured["exit_code"].as_i64(),
                    structured["session_id"].as_i64(),
                );
            } else {
                let (body, code, sid) = parse_shell_text(raw);
                (out.exit_code, out.session_id, out.text, out.raw_preserved) =
                    (code, sid, body.into(), body.len() == raw.len());
            }
            if let Some(sid) = out.session_id {
                out.details.push(format!("session {sid}"));
                out.background = true;
            }
            return out;
        }
        "exec" | "code_mode" | "js" | "wait" => {
            out.code_status = match raw.lines().next() {
                Some("Script completed") => Some(CodeStatus::Completed),
                Some("Script failed") => Some(CodeStatus::Failed),
                Some("Script error:" | "Script failed:") if acp => Some(CodeStatus::Failed),
                Some("Script terminated") => Some(CodeStatus::Cancelled),
                Some("Script cancelled") if acp => Some(CodeStatus::Cancelled),
                Some(f) if f.starts_with("Script running with cell ID ") => {
                    Some(CodeStatus::Yielded)
                }
                _ => None,
            };
            out.yielded_cell_id = yielded_cell(raw).filter(|id| !id.is_empty());
            let s = strip_code_header(raw, acp);
            (out.raw_preserved, out.text) = (s.len() == raw.len(), s.into());
            return out;
        }
        "Bash" if acp && parse_claude_bash(raw, structured, &mut out) => return out,
        "bash" | "shell" if acp && parse_pi_bash(raw, &mut out) => return out,
        "run_command" if acp && parse_ag_cmd(raw, &mut out) => return out,
        _ => {}
    }
    if let Some(s) = structured.get("output").and_then(Value::as_str) {
        out.text = s.into();
        out.formatted = true;
        if acp {
            out.exit_code = structured["exit_code"].as_i64();
        }
        return out;
    }
    if parse_claude_json(raw, &mut out) {
        out.formatted = true;
        return out;
    }
    let s = strip_code_header(raw, acp);
    (out.raw_preserved, out.text) = (s.len() == raw.len(), s.into());
    out
}

fn parse_claude_bash(raw: &str, structured: &Value, out: &mut ToolOutcomeView) -> bool {
    if parse_claude_json(raw, out) {
        out.formatted = true;
        return true;
    }
    if let Some(m) = structured.as_object()
        && (m.contains_key("stdout")
            || m.contains_key("stderr")
            || m.contains_key("exit_code")
            || m.contains_key("background"))
    {
        out.exit_code = m.get("exit_code").and_then(Value::as_i64);
        out.background = m.get("background").and_then(Value::as_bool) == Some(true);
        let joined = ["stdout", "stderr", "output"]
            .into_iter()
            .filter_map(|k| m.get(k).and_then(Value::as_str))
            .filter(|p| !p.is_empty())
            .map(str::trim_end)
            .collect::<Vec<_>>()
            .join("\n");
        out.text = if !joined.is_empty() {
            joined
        } else if raw.trim() == "(Bash completed with no output)" {
            String::new()
        } else {
            raw.into()
        };
        out.formatted = true;
        return true;
    }
    if raw.trim() == "(Bash completed with no output)" {
        (out.exit_code, out.formatted) = (Some(0), true);
        return true;
    }
    if let Some(rest) = raw.strip_prefix("Exit code ") {
        let (first, tail) = rest.split_once('\n').unwrap_or((rest, ""));
        if let Ok(code) = first.trim().parse::<i64>() {
            (out.exit_code, out.text, out.formatted) = (Some(code), tail.into(), true);
            return true;
        }
    }
    false
}

fn parse_claude_json(raw: &str, out: &mut ToolOutcomeView) -> bool {
    let trimmed = raw.trim();
    if !trimmed.starts_with('{') {
        return false;
    }
    let Ok(Value::Object(m)) = serde_json::from_str::<Value>(trimmed) else {
        return false;
    };
    if !m.contains_key("stdout") && !m.contains_key("stderr") && !m.contains_key("background") {
        return false;
    }
    out.text = ["stdout", "stderr", "output"]
        .into_iter()
        .filter_map(|k| m.get(k).and_then(Value::as_str))
        .filter(|p| !p.is_empty())
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n");
    out.exit_code = m.get("exit_code").and_then(Value::as_i64);
    if m.get("background").and_then(Value::as_bool) == Some(true) {
        out.details.push(format!(
            "background task {}",
            m.get("task_id").and_then(Value::as_str).unwrap_or_default()
        ));
        out.background = true;
    }
    if m.get("interrupted").and_then(Value::as_bool) == Some(true) {
        out.details.push("interrupted".into());
    }
    if m.get("truncated").and_then(Value::as_bool) == Some(true) {
        out.details.push("output truncated".into());
    }
    true
}

fn parse_pi_bash(raw: &str, out: &mut ToolOutcomeView) -> bool {
    let (t, mut body) = (raw.trim_end(), raw);
    if let Some((b, s)) = t.rsplit_once("\n\nCommand exited with code ")
        && let Ok(c) = s.trim().parse::<i64>()
    {
        (out.exit_code, body) = (Some(c), b);
    } else if let Some(s) = t.strip_prefix("Command exited with code ")
        && let Ok(c) = s.trim().parse::<i64>()
    {
        (out.exit_code, body) = (Some(c), "");
    }
    out.text = if body.trim() == "(no output)" {
        String::new()
    } else {
        body.into()
    };
    out.formatted = true;
    true
}

fn parse_ag_cmd(raw: &str, out: &mut ToolOutcomeView) -> bool {
    let mut body = raw;
    if let Some((_, a)) = body
        .strip_prefix("Created At: ")
        .and_then(|s| s.split_once('\n'))
        && let Some((_, b)) = a
            .strip_prefix("Completed At: ")
            .and_then(|s| s.split_once('\n'))
    {
        body = b;
    }
    if let Some((cs, tail)) = body
        .strip_prefix("Command exited with code ")
        .and_then(|r| r.split_once('.'))
        && let Ok(c) = cs.trim().parse::<i64>()
    {
        out.exit_code = Some(c);
        out.text = if let Some((_, x)) = tail.split_once("Command output:\n") {
            x.into()
        } else if tail.contains("No output from the command.") {
            String::new()
        } else {
            tail.trim_start().into()
        };
        out.formatted = true;
        return true;
    }
    if body.starts_with("Command is still running") || body.starts_with("Command started") {
        (out.background, out.text, out.formatted) = (true, body.into(), true);
        return true;
    }
    false
}

fn visible_input(chars: &str) -> String {
    chars
        .chars()
        .map(|c| match c {
            '\n' => "⏎\n".into(),
            '\u{1b}' => "⎋".into(),
            c if c.is_control() && (c as u32) < 0x20 => format!("^{}", char::from(b'@' + c as u8)),
            c => c.to_string(),
        })
        .collect()
}

fn lines_patch(action: &str, path: &str, old: &str, new: &str) -> String {
    let mut p = format!("*** {action}: {path}\n");
    if action == "Update File" {
        p.push_str("@@\n");
    }
    for l in old.lines() {
        p.push('-');
        p.push_str(l);
        p.push('\n');
    }
    for l in new.lines() {
        p.push('+');
        p.push_str(l);
        p.push('\n');
    }
    p
}

fn steps(items: &Value, key: &str) -> String {
    items
        .as_array()
        .into_iter()
        .flatten()
        .map(|item| {
            let m = match item["status"].as_str() {
                Some("completed") => "✓",
                Some("in_progress") => "▸",
                _ => "○",
            };
            format!("{m} {}", item[key].as_str().unwrap_or_default())
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn tool_label(name: &str, args: &Value) -> String {
    let s = describe_tool(name, args);
    if s.title.is_empty() {
        s.name
    } else {
        format!("{} {}", s.name, first_line(&s.title).0)
    }
}

pub fn describe_tool(name: &str, args: &Value) -> ToolSummary {
    describe_tool_in(name, args, None, &BTreeMap::new())
}

pub fn describe_tool_in(
    name: &str,
    args: &Value,
    cwd: Option<&Path>,
    roles: &BTreeMap<String, String>,
) -> ToolSummary {
    let acp = cwd.is_some();
    let mut s = ToolSummary {
        name: name.into(),
        output_preview: true,
        workdir: any_str(args, &["workdir", "Cwd", "cwd"]),
        ..Default::default()
    };
    let f = |k| str_field(args, k);
    let ff = |ks: &[&str]| any_str(args, ks);
    if !acp && !is_tui_known(name) {
        s.title = compact(args);
        return s;
    }
    match name {
        "exec" | "code_mode" | "js" => {
            s.input = extract_code(args);
            (s.name, s.input_body, s.language, s.acp_title) = (
                "code".into(),
                ToolInputBody::Code,
                "js".into(),
                script_title(&s.input),
            );
        }
        "wait" => {
            let (id, term) = (
                cell_id_argument(args).unwrap_or_default(),
                args["terminate"].as_bool() == Some(true),
            );
            s.name = "code".into();
            s.title = format!("cell {id} · {}", if term { "terminate" } else { "wait" });
            s.acp_title = format!(
                "{} {id}",
                if term {
                    "Stop script"
                } else {
                    "Wait for script"
                }
            )
            .trim()
            .into();
        }
        "exec_command" | "Bash" | "bash" | "shell" | "run_command" => {
            let cmd = if name == "exec_command" {
                if acp {
                    ff(&["cmd", "command"])
                } else {
                    f("cmd")
                }
            } else if acp {
                ff(&["command", "CommandLine", "cmd"])
            } else {
                ff(&["command", "cmd"])
            }
            .unwrap_or_default();
            let (first, more) = first_line(&cmd);
            (s.name, s.title, s.category, s.is_command) =
                ("run".into(), first, ToolCategory::Execute, true);
            s.acp_title = if cmd.trim().is_empty() {
                "Run command".into()
            } else {
                cmd.trim().into()
            };
            if more {
                (s.input, s.input_body, s.language) = (cmd, ToolInputBody::Code, "bash".into());
            }
            if name == "exec_command" && args["tty"].as_bool() == Some(true) {
                s.details.push("tty".into());
            }
            if name != "exec_command" && args["run_in_background"].as_bool() == Some(true) {
                s.details.push("background".into());
            }
        }
        "write_stdin" => {
            let (sid, chars) = (
                args.get("session_id")
                    .map(Value::to_string)
                    .unwrap_or_default(),
                f("chars").unwrap_or_default(),
            );
            (s.title, s.category) = (format!("session {sid}"), ToolCategory::Execute);
            if chars.is_empty() {
                (s.name, s.acp_title) =
                    ("poll".into(), format!("Wait for command (session {sid})"));
            } else {
                (s.name, s.input, s.acp_title) = (
                    "stdin".into(),
                    visible_input(&chars),
                    format!("Send input to session {sid}"),
                );
            }
        }
        "apply_patch" => {
            s.input = patch_text(args);
            s.files = patch_files(&s.input);
            (s.name, s.title, s.input_body, s.is_edit) = (
                "patch".into(),
                s.files.join(", "),
                ToolInputBody::Diff,
                true,
            );
            (s.acp_title, s.category) = patch_summary(cwd, &parse_patch_hunks(&s.input), &s.files);
        }
        "Edit" | "edit_file" | "MultiEdit" | "edit" | "NotebookEdit" | "Write" | "write"
        | "write_file" => {
            let path = if matches!(name, "Write" | "write" | "write_file") {
                let (p, c) = extract_write_target(args);
                (s.name, s.input, s.acp_title) = (
                    "write".into(),
                    lines_patch("Add File", &p, "", &c),
                    file_verb(
                        if args["Append"].as_bool() == Some(true) {
                            "Append to"
                        } else {
                            "Write"
                        },
                        cwd,
                        &p,
                        "file",
                    ),
                );
                p
            } else if name == "MultiEdit" {
                let p = f("file_path").unwrap_or_default();
                s.input = args["edits"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|e| {
                        lines_patch(
                            "Update File",
                            &p,
                            e["old_string"].as_str().unwrap_or_default(),
                            e["new_string"].as_str().unwrap_or_default(),
                        )
                    })
                    .collect();
                (s.name, s.acp_title) = ("edit".into(), file_verb("Edit", cwd, &p, "file"));
                p
            } else {
                let (p, edits) = extract_edit_pairs(args);
                s.input = edits
                    .iter()
                    .map(|(o, n)| lines_patch("Update File", &p, o, n))
                    .collect();
                if args["replace_all"].as_bool() == Some(true) {
                    s.details.push("all occurrences".into());
                }
                (s.name, s.acp_title) = ("edit".into(), file_verb("Edit", cwd, &p, "file"));
                p
            };
            (s.input_body, s.category, s.is_edit, s.files, s.title) = (
                ToolInputBody::Diff,
                ToolCategory::Edit,
                true,
                vec![path.clone()],
                path,
            );
        }
        "Read" | "read" | "read_file" | "view_file" | "view_image" => {
            let img = name == "view_image";
            let path = if img {
                f("path")
            } else if acp {
                ff(&["file_path", "Path", "path", "AbsolutePath"])
            } else {
                f("file_path")
            }
            .unwrap_or_default();
            let (n, v, fb) = if img {
                ("view image", "View image", "image")
            } else {
                ("read", "Read", "file")
            };
            (s.name, s.title, s.files, s.output_preview, s.category) = (
                n.into(),
                path.clone(),
                vec![path.clone()],
                false,
                ToolCategory::Read,
            );
            let (range, pages) = if img {
                (String::new(), String::new())
            } else {
                let off = args["offset"]
                    .as_u64()
                    .or_else(|| acp.then(|| args["StartLine"].as_u64()).flatten());
                let end = acp.then(|| args["EndLine"].as_u64()).flatten();
                s.line = Some(
                    off.map(|n| u32::try_from(n.max(1)).unwrap_or(u32::MAX))
                        .unwrap_or(1),
                );
                let r = read_range(off, args["limit"].as_u64(), end, &mut s.details);
                let p = f("pages")
                    .map(|p| {
                        s.details.push(format!("pages {p}"));
                        if p.trim().is_empty() {
                            String::new()
                        } else {
                            format!(" (pages {p})")
                        }
                    })
                    .unwrap_or_default();
                (r, p)
            };
            s.acp_title = format!("{}{range}{pages}", file_verb(v, cwd, &path, fb));
        }
        "Glob" | "Grep" | "find_by_name" | "grep_search" => {
            let glob = matches!(name, "Glob" | "find_by_name");
            let (pat, path) = (
                ff(&["pattern", "Pattern", "Query"]).unwrap_or_default(),
                ff(&["path", "SearchDirectory", "SearchPath"]),
            );
            (s.name, s.output_preview, s.category) = (
                if glob { "glob" } else { "grep" }.into(),
                false,
                ToolCategory::Search,
            );
            s.title = path
                .as_ref()
                .map_or_else(|| pat.clone(), |p| format!("{pat} in {p}"));
            for k in ["glob", "type", "output_mode"] {
                if let Some(v) = f(k) {
                    s.details.push(format!("{k} {v}"));
                }
            }
            let verb = if glob { "Find" } else { "Search" };
            let mut acp_t = if pat.is_empty() {
                verb.into()
            } else {
                format!("{verb} {}", bt_inline(&pat, MAX_PREVIEW_CHARS))
            };
            if let Some(p) = path.as_deref().filter(|p| !p.trim().is_empty()) {
                acp_t.push_str(&format!(" in {}", disp_opt(cwd, p)));
                if acp {
                    s.files = vec![p.into()];
                }
            }
            if let Some(g) = f("glob").filter(|g| !g.trim().is_empty()) {
                acp_t.push_str(&format!(" ({})", bt_inline(&g, 40)));
            }
            s.acp_title = acp_t;
        }
        "WebSearch" | "web_search" | "search_web" => {
            let q = ff(&["query", "Query"]).unwrap_or_default();
            (s.name, s.title, s.output_preview, s.category) =
                ("search".into(), q.clone(), false, ToolCategory::Search);
            s.acp_title = if q.is_empty() {
                "Search web".into()
            } else {
                format!("Search web: {}", bt_inline(&q, MAX_PREVIEW_CHARS))
            };
        }
        "WebFetch" => {
            let u = f("url").unwrap_or_default();
            (s.name, s.title, s.output_preview, s.category) =
                ("fetch".into(), u.clone(), false, ToolCategory::Fetch);
            s.acp_title = if u.is_empty() {
                "Fetch URL".into()
            } else {
                format!("Fetch {u}")
            };
        }
        "spawn_agent" | "Agent" => {
            let role = if acp {
                ff(&["role", "subagent_type", "description"])
            } else {
                f("role")
            }
            .unwrap_or_default();
            (s.name, s.title, s.input, s.acp_title) = (
                "spawn agent".into(),
                role.clone(),
                ff(&["task", "prompt"]).unwrap_or_default(),
                prefixed("Spawn agent", &role),
            );
            s.details = ["model", "thinking", "harness"]
                .into_iter()
                .filter_map(f)
                .collect();
        }
        "send_agent_message" => {
            s.title = args
                .get("agent_id")
                .map(|id| {
                    format!(
                        "#{}",
                        id.as_str().map_or_else(|| id.to_string(), str::to_owned)
                    )
                })
                .unwrap_or_default();
            (s.name, s.input) = ("message agent".into(), f("message").unwrap_or_default());
            s.details = ["purpose", "priority"].into_iter().filter_map(f).collect();
            s.acp_title = format!(
                "Message {}",
                agent_label(id_str(&args["agent_id"]).as_deref(), roles)
            );
        }
        "wait_agent" => {
            s.name = "wait for agents".into();
            let ids: Vec<_> = args["agent_ids"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(id_str)
                .collect();
            s.acp_title = if ids.is_empty() {
                "Wait for agents".into()
            } else {
                format!(
                    "Wait for {}",
                    ids.iter()
                        .map(|i| agent_label(Some(i), roles))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
        }
        "close_agent" | "interrupt_agent" => {
            let v = if name == "close_agent" {
                "Close"
            } else {
                "Interrupt"
            };
            (s.name, s.acp_title) = (
                format!("{} agent", v.to_ascii_lowercase()),
                format!(
                    "{v} {}",
                    agent_label(id_str(&args["agent_id"]).as_deref(), roles)
                ),
            );
        }
        "submit_result" => {
            (s.name, s.acp_title) = ("submit result".into(), "Submit result".into());
            s.input = match &args["output"] {
                Value::String(t) => t.clone(),
                Value::Null => String::new(),
                o => serde_json::to_string_pretty(o).unwrap_or_else(|_| o.to_string()),
            };
        }
        "update_plan" | "TodoWrite" => {
            s.category = ToolCategory::Think;
            if name == "update_plan" {
                (s.name, s.title, s.input) = (
                    "plan".into(),
                    f("explanation").unwrap_or_default(),
                    steps(&args["plan"], "step"),
                );
            } else {
                (s.name, s.input) = ("todos".into(), steps(&args["todos"], "content"));
            }
            s.acp_title = prefixed("Update plan", &first_line(&s.title).0);
        }
        n if n.starts_with("mcp__") => {
            s.name = humanize_tool(n);
            let rest = n.trim_start_matches("mcp__");
            let (srv, tool) = rest.split_once("__").unwrap_or((rest, ""));
            let mut lbl = if tool.is_empty() {
                srv.replace('_', " ")
            } else {
                format!("{}: {}", srv.replace('_', " "), tool.replace('_', " "))
            };
            if let Some(code) = f("code") {
                (s.title, s.input, s.input_body, s.language) = (
                    f("title").unwrap_or_default(),
                    code,
                    ToolInputBody::Code,
                    "js".into(),
                );
            } else {
                s.title = compact(args);
            }
            if let Some(t) = f("title").filter(|t| !t.trim().is_empty()) {
                lbl.push_str(&format!(" — {}", truncate_chars(&t, MAX_PREVIEW_CHARS)));
            }
            s.acp_title = lbl;
        }
        _ => describe_simple(name, args, &mut s),
    }
    s
}

fn is_tui_known(name: &str) -> bool {
    name.starts_with("mcp__")
        || matches!(
            name,
            "exec"
                | "code_mode"
                | "js"
                | "wait"
                | "exec_command"
                | "Bash"
                | "shell"
                | "run_command"
                | "write_stdin"
                | "TaskOutput"
                | "TaskStop"
                | "apply_patch"
                | "Edit"
                | "MultiEdit"
                | "Write"
                | "Read"
                | "view_image"
                | "Glob"
                | "Grep"
                | "WebSearch"
                | "web_search"
                | "WebFetch"
                | "spawn_agent"
                | "send_agent_message"
                | "wait_agent"
                | "list_agents"
                | "close_agent"
                | "interrupt_agent"
                | "submit_result"
                | "runners"
                | "update_plan"
                | "TodoWrite"
        )
}

fn describe_simple(name: &str, args: &Value, s: &mut ToolSummary) {
    let (tui, verb, tgt) = match name {
        "list_agents" => ("list agents", "List agents", String::new()),
        "TaskOutput" => (
            "task output",
            "Read task output",
            str_field(args, "task_id").unwrap_or_default(),
        ),
        "TaskStop" => (
            "stop task",
            "Stop task",
            str_field(args, "task_id").unwrap_or_default(),
        ),
        "TaskCreate" => (
            "create task",
            "Create task",
            str_field(args, "subject").unwrap_or_default(),
        ),
        "TaskUpdate" => (
            "update task",
            "Update task",
            any_str(args, &["taskId", "subject"]).unwrap_or_default(),
        ),
        "TaskList" => ("list tasks", "List tasks", String::new()),
        "TaskGet" => (
            "get task",
            "Get task",
            str_field(args, "taskId").unwrap_or_default(),
        ),
        "manage_task" => (
            "task",
            "Manage task",
            join_fields(args, &["Action", "TaskId"]),
        ),
        "schedule" => (
            "schedule",
            "Schedule",
            str_field(args, "CronExpression")
                .or_else(|| args["DurationSeconds"].as_i64().map(|n| format!("{n}s")))
                .unwrap_or_default(),
        ),
        "runners" => (
            "runner",
            "Runner",
            join_fields(args, &["action", "name", "url", "address"]),
        ),
        "ask_question" => {
            let q = args["questions"]
                .as_array()
                .and_then(|a| a.first())
                .and_then(|q| q["question"].as_str())
                .unwrap_or_default()
                .to_owned();
            (s.name, s.acp_title, s.title) = (
                "ask".into(),
                if q.is_empty() {
                    "Ask question".into()
                } else {
                    prefixed("Ask", &first_line(&q).0)
                },
                q,
            );
            return;
        }
        _ => {
            s.title = compact(args);
            s.acp_title = prefixed(
                &humanize_tool(name),
                &any_str(
                    args,
                    &["query", "path", "file_path", "url", "title", "name"],
                )
                .unwrap_or_default(),
            );
            return;
        }
    };
    (s.name, s.acp_title, s.title) = (tui.into(), prefixed(verb, &tgt), tgt);
}

fn read_range(
    off: Option<u64>,
    lim: Option<u64>,
    end: Option<u64>,
    details: &mut Vec<String>,
) -> String {
    let (det, lbl) = match (off, lim, end) {
        (Some(s), Some(c), _) => {
            let e = s.saturating_add(c.saturating_sub(1));
            (
                format!("lines {s}–{e}"),
                if c > 0 {
                    format!(" (lines {s}-{e})")
                } else {
                    String::new()
                },
            )
        }
        (Some(s), None, Some(e)) => (format!("lines {s}–{e}"), format!(" (lines {s}-{e})")),
        (Some(s), None, None) => (format!("from line {s}"), format!(" (from line {s})")),
        (None, Some(c), _) => (
            format!("first {c} lines"),
            if c > 0 {
                format!(" (lines 1-{c})")
            } else {
                String::new()
            },
        ),
        (None, None, Some(e)) => (format!("first {e} lines"), format!(" (lines 1-{e})")),
        _ => return String::new(),
    };
    details.push(det);
    lbl
}

pub fn script_title(code: &str) -> String {
    match code
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("//"))
    {
        Some(line) => format!("Run script: {}", bt_inline(line, MAX_PREVIEW_CHARS)),
        None => "Run script".into(),
    }
}

pub fn resolve_path(cwd: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw.trim());
    let joined = if p.is_absolute() {
        p.to_path_buf()
    } else {
        cwd.join(p)
    };
    let mut out = PathBuf::new();
    for c in joined.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                _ => out.push(c.as_os_str()),
            },
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn disp_opt(cwd: Option<&Path>, raw: &str) -> String {
    let t = raw.trim();
    let Some(dir) = cwd.filter(|d| !d.as_os_str().is_empty()) else {
        return t.into();
    };
    if t.is_empty() {
        return String::new();
    }
    let abs = resolve_path(dir, t);
    if let Ok(rel) = abs.strip_prefix(resolve_path(dir, "")) {
        let s = rel.display().to_string();
        return if s.is_empty() { ".".into() } else { s };
    }
    abs.display().to_string()
}

fn patch_summary(
    cwd: Option<&Path>,
    hunks: &[PatchHunk],
    files: &[String],
) -> (String, ToolCategory) {
    let (mut parts, mut del, mut mov) = (Vec::new(), !hunks.is_empty(), !hunks.is_empty());
    for h in hunks {
        match h {
            PatchHunk::Add { path, .. } => {
                (del, mov) = (false, false);
                parts.push(format!("Create {}", disp_opt(cwd, path)));
            }
            PatchHunk::Delete { path } => {
                mov = false;
                parts.push(format!("Delete {}", disp_opt(cwd, path)));
            }
            PatchHunk::Update {
                path,
                move_to: Some(d),
                ..
            } => {
                del = false;
                parts.push(format!(
                    "Move {} to {}",
                    disp_opt(cwd, path),
                    disp_opt(cwd, d)
                ));
            }
            PatchHunk::Update {
                path,
                move_to: None,
                ..
            } => {
                (del, mov) = (false, false);
                parts.push(format!("Edit {}", disp_opt(cwd, path)));
            }
        }
    }
    let title = if parts.is_empty() {
        if files.is_empty() {
            "Edit files".into()
        } else {
            format!(
                "Edit {}",
                files
                    .iter()
                    .map(|f| disp_opt(cwd, f))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
    } else if parts.len() <= 3 {
        parts.join(", ")
    } else {
        format!("{}, +{} more", parts[..2].join(", "), parts.len() - 2)
    };
    (
        title,
        if del {
            ToolCategory::Delete
        } else if mov {
            ToolCategory::Move
        } else {
            ToolCategory::Edit
        },
    )
}

fn prefixed(verb: &str, target: &str) -> String {
    let t = target.trim();
    if t.is_empty() {
        verb.into()
    } else {
        format!("{verb}: {}", truncate_chars(t, MAX_PREVIEW_CHARS))
    }
}

fn file_verb(verb: &str, cwd: Option<&Path>, raw: &str, fb: &str) -> String {
    if raw.trim().is_empty() {
        format!("{verb} {fb}")
    } else {
        format!("{verb} {}", disp_opt(cwd, raw))
    }
}

fn agent_label(id: Option<&str>, roles: &BTreeMap<String, String>) -> String {
    match id {
        Some(r) => roles
            .get(r)
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("agent #{r}"), |role| format!("{role} (#{r})")),
        None => "agent".into(),
    }
}

fn bt_inline(text: &str, max_chars: usize) -> String {
    let bt = char::from(b'`');
    format!(
        "{bt}{}{bt}",
        truncate_chars(text.trim(), max_chars).replace(bt, "'")
    )
}

pub fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

fn str_field(args: &Value, key: &str) -> Option<String> {
    args.get(key).and_then(Value::as_str).map(str::to_owned)
}
fn any_str(args: &Value, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|k| str_field(args, k))
}
fn join_fields(args: &Value, keys: &[&str]) -> String {
    keys.iter()
        .filter_map(|k| str_field(args, k))
        .collect::<Vec<_>>()
        .join(" ")
}
fn id_str(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}
fn compact(args: &Value) -> String {
    match args {
        Value::Object(m) if m.is_empty() => String::new(),
        Value::Null => String::new(),
        o => o.to_string(),
    }
}
