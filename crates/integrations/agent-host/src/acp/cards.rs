use std::path::Path;

use serde_json::Value;

use super::protocol::{ContentBlock, ToolCallContent, ToolCallLocation, ToolKind};
use crate::tool_display::{
    PatchChunk, PatchHunk, ToolCategory, extract_edit_pairs, extract_text_from_value,
    extract_write_target, parse_patch_hunks, patch_text, resolve_path, truncate_chars,
};

const MAX_ERROR_TITLE_CHARS: usize = 96;

pub(crate) const fn tool_kind(cat: ToolCategory) -> ToolKind {
    match cat {
        ToolCategory::Read => ToolKind::Read,
        ToolCategory::Edit => ToolKind::Edit,
        ToolCategory::Delete => ToolKind::Delete,
        ToolCategory::Move => ToolKind::Move,
        ToolCategory::Search => ToolKind::Search,
        ToolCategory::Execute => ToolKind::Execute,
        ToolCategory::Think => ToolKind::Think,
        ToolCategory::Fetch => ToolKind::Fetch,
        ToolCategory::Other => ToolKind::Other,
    }
}

pub(crate) fn tool_locations(
    files: &[String],
    line: Option<u32>,
    cwd: &Path,
) -> Vec<ToolCallLocation> {
    let mut out: Vec<ToolCallLocation> = Vec::new();
    for raw in files {
        if !raw.trim().is_empty() {
            let path = resolve_path(cwd, raw).display().to_string();
            if !out.iter().any(|l| l.path == path) {
                out.push(ToolCallLocation { path, line });
            }
        }
    }
    out
}

pub(crate) fn parent_cell_id(call_id: &str, explicit: Option<&str>) -> Option<String> {
    if let Some(p) = explicit.filter(|p| !p.is_empty()) {
        return Some(p.into());
    }
    let (pre, suf) = call_id.rsplit_once("/code-")?;
    (!pre.is_empty() && !suf.is_empty() && suf.bytes().all(|b| b.is_ascii_digit()))
        .then(|| pre.into())
}

pub(crate) const fn text_block(text: String) -> ToolCallContent {
    ToolCallContent::Content {
        content: ContentBlock::Text { text },
    }
}

pub(crate) fn unwrap_transcript_arguments(raw: &str) -> Value {
    let t = raw.trim();
    if t.is_empty() {
        return Value::Null;
    }
    let Ok(v) = serde_json::from_str::<Value>(t) else {
        return Value::String(raw.into());
    };
    let Some(m) = v.as_object() else {
        return v;
    };
    let inner = match m.get("type").and_then(Value::as_str) {
        Some("function_call" | "toolCall") => m.get("arguments"),
        Some("custom_tool_call" | "tool_use" | "server_tool_use" | "mcp_tool_use") => {
            m.get("input")
        }
        _ => m
            .get("functionCall")
            .or_else(|| m.get("function_call"))
            .and_then(|f| f.get("args")),
    };
    match inner {
        Some(Value::String(s)) if matches!(s.trim().as_bytes().first(), Some(b'{' | b'[')) => {
            serde_json::from_str(s.trim()).unwrap_or_else(|_| Value::String(s.clone()))
        }
        Some(other) => other.clone(),
        None => v,
    }
}

pub(crate) fn unwrap_transcript_result(raw: &str, raw_failed: bool) -> (String, Value, bool) {
    let t = raw.trim();
    if t.starts_with('{')
        && let Ok(Value::Object(m)) = serde_json::from_str::<Value>(t)
    {
        match m.get("type").and_then(Value::as_str) {
            Some("function_call_output" | "custom_tool_call_output") => {
                if let Some(o) = m.get("output") {
                    return (extract_text_from_value(o), Value::Null, raw_failed);
                }
            }
            Some("tool_result") => {
                let err = m.get("is_error").and_then(Value::as_bool).unwrap_or(false);
                return (
                    m.get("content")
                        .map(extract_text_from_value)
                        .unwrap_or_default(),
                    Value::Null,
                    raw_failed || err,
                );
            }
            _ => {}
        }
        if m.contains_key("output")
            && (m.contains_key("success") || m.contains_key("structured_result"))
        {
            let text = m
                .get("output")
                .map(extract_text_from_value)
                .unwrap_or_default();
            let structured = m.get("structured_result").cloned().unwrap_or(Value::Null);
            let err = m.get("success").and_then(Value::as_bool) == Some(false);
            return (text, structured, raw_failed || err);
        }
        if m.contains_key("tool_name") && m.contains_key("content") {
            let text = m
                .get("content")
                .map(extract_text_from_value)
                .unwrap_or_default();
            let err = m.get("is_error").and_then(Value::as_bool) == Some(true)
                || m.get("success").and_then(Value::as_bool) == Some(false);
            return (text, Value::Null, raw_failed || err);
        }
    }
    (raw.into(), Value::Null, raw_failed)
}

pub(crate) fn script_card_content(code: &str, output: &str, failed: bool) -> Vec<ToolCallContent> {
    let mut parts = Vec::new();
    if !code.trim_end().is_empty() {
        parts.push(fenced("js", code.trim_end()));
    }
    let out = output.trim_start_matches('\n');
    let out = if failed {
        out.strip_prefix("Script error:\n")
            .or_else(|| out.strip_prefix("Script failed:\n"))
            .unwrap_or(out)
    } else {
        out
    };
    if !out.trim().is_empty() {
        let hdr = if failed { "Error:" } else { "Output:" };
        parts.push(format!("{hdr}\n{}", fenced("", out.trim())));
    }
    if parts.is_empty() {
        Vec::new()
    } else {
        vec![text_block(parts.join("\n\n"))]
    }
}

fn fenced(lang: &str, body: &str) -> String {
    let bt = char::from(b'`');
    let n = body
        .split(|c| c != bt)
        .map(str::len)
        .max()
        .unwrap_or(0)
        .max(2)
        + 1;
    let f: String = std::iter::repeat_n(bt, n).collect();
    format!("{f}{lang}\n{body}\n{f}")
}

fn lang_for_path(path: &str) -> &'static str {
    match Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
    {
        "rs" => "rust",
        "py" => "python",
        "js" | "mjs" | "cjs" => "js",
        "ts" | "tsx" => "ts",
        "json" => "json",
        "toml" => "toml",
        "yaml" | "yml" => "yaml",
        "md" => "markdown",
        "sh" | "bash" => "bash",
        "html" => "html",
        "css" => "css",
        "sql" => "sql",
        "go" => "go",
        _ => "",
    }
}

pub(crate) fn failed_edit_title(base: &str, err: &str) -> Option<String> {
    let r = err.lines().map(str::trim).find(|l| !l.is_empty())?;
    Some(format!(
        "{base} — {}",
        truncate_chars(r, MAX_ERROR_TITLE_CHARS)
    ))
}

pub(crate) fn build_edit_content(
    name: &str,
    args: &Value,
    cwd: &Path,
    structured: &Value,
) -> Vec<ToolCallContent> {
    let diff = |path: String, old_text: Option<String>, new_text: String| ToolCallContent::Diff {
        path,
        old_text,
        new_text,
    };
    match name {
        "apply_patch" => {
            let mut out = Vec::new();
            for h in parse_patch_hunks(&patch_text(args)) {
                match h {
                    PatchHunk::Add { path, content } => out.push(diff(
                        resolve_path(cwd, &path).display().to_string(),
                        None,
                        content,
                    )),
                    PatchHunk::Delete { .. } => {}
                    PatchHunk::Update {
                        path,
                        move_to,
                        chunks,
                    } => {
                        let p = resolve_path(cwd, move_to.as_deref().unwrap_or(&path))
                            .display()
                            .to_string();
                        for c in &chunks {
                            let (o, n) = format_chunk(c);
                            out.push(diff(p.clone(), Some(o), n));
                        }
                    }
                }
            }
            out
        }
        "Edit" | "edit_file" | "MultiEdit" | "edit" | "NotebookEdit" => {
            let (path, edits) = extract_edit_pairs(args);
            if path.trim().is_empty() {
                return Vec::new();
            }
            let p = resolve_path(cwd, &path).display().to_string();
            edits
                .into_iter()
                .filter(|(o, n)| !o.is_empty() || !n.is_empty())
                .map(|(o, n)| diff(p.clone(), Some(o), n))
                .collect()
        }
        "Write" | "write" | "write_file" => {
            let (path, content) = extract_write_target(args);
            if path.trim().is_empty() {
                return Vec::new();
            }
            let p = resolve_path(cwd, &path).display().to_string();
            let append = args["Append"].as_bool() == Some(true);
            if !append {
                if let Some(orig) = structured["originalFile"]
                    .as_str()
                    .or_else(|| structured["old_content"].as_str())
                {
                    return vec![diff(p, Some(orig.to_owned()), content)];
                }
                if structured["type"].as_str() == Some("create") {
                    return vec![diff(p, None, content)];
                }
            }
            if content.is_empty() {
                Vec::new()
            } else {
                vec![text_block(fenced(lang_for_path(&path), content.trim_end()))]
            }
        }
        _ => Vec::new(),
    }
}

fn format_chunk(c: &PatchChunk) -> (String, String) {
    let (mut o, mut n) = (c.old_lines.join("\n"), c.new_lines.join("\n"));
    if !c.old_lines.is_empty() && !c.is_end_of_file {
        o.push('\n');
    }
    if !c.new_lines.is_empty() && !c.is_end_of_file {
        n.push('\n');
    }
    (o, n)
}
