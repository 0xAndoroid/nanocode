use crate::path::{lenient_bool, lenient_u64, resolve_workspace_path};
use nanocode_process_contracts::{
    ExecCommand, OutputUnit, SessionEnvironment, ShellExecutor, WriteStdin,
};
use serde_json::Value;
use std::fmt::Write as _;
use std::path::Path;

const CONTENT_LINE_DEFAULT: usize = 200;
const CONTENT_LINE_LIMIT: usize = 2_000;
const DEFAULT_MAX_OUTPUT_BYTES: usize = 40 * 1024;
const DEFAULT_MAX_CHARS_PER_LINE: usize = 1_000;
const GREP_TIMEOUT_MS: u64 = 20_000;
const POLL_WINDOW_MS: u64 = 5_000;

pub async fn run(
    shell: &dyn ShellExecutor,
    workspace: &Path,
    environment: Option<&SessionEnvironment>,
    args: &Value,
) -> Result<String, String> {
    let pattern = args
        .get("pattern")
        .and_then(Value::as_str)
        .ok_or_else(|| "grep requires pattern".to_owned())?;
    let target = args
        .get("path")
        .and_then(Value::as_str)
        .map(|raw| resolve_workspace_path(workspace, raw))
        .unwrap_or_else(|| workspace.to_path_buf());
    let head_limit = lenient_u64(args.get("head_limit"))
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(CONTENT_LINE_DEFAULT)
        .min(CONTENT_LINE_LIMIT);
    let output_mode = args
        .get("output_mode")
        .and_then(Value::as_str)
        .unwrap_or("content");

    let mut command = String::from(
        "rg --with-filename --color=never --max-columns 1000 --max-columns-preview --max-filesize 5M",
    );
    match output_mode {
        "content" => command.push_str(" --heading --line-number"),
        "files_with_matches" => command.push_str(" -l"),
        "count" => command.push_str(" -c"),
        other => {
            return Err(format!(
                "Invalid grep output_mode {other:?}: expected \"content\", \"files_with_matches\", or \"count\""
            ));
        }
    }
    if lenient_bool(args.get("-i")).unwrap_or(false) {
        command.push_str(" -i");
    }
    if lenient_bool(args.get("multiline")).unwrap_or(false) {
        command.push_str(" -U --multiline-dotall");
    }
    if let Some(before) = lenient_u64(args.get("-B")).filter(|value| *value > 0) {
        let _ = write!(&mut command, " -B {before}");
    }
    if let Some(after) = lenient_u64(args.get("-A")).filter(|value| *value > 0) {
        let _ = write!(&mut command, " -A {after}");
    }
    if let Some(context) = lenient_u64(args.get("-C")).filter(|value| *value > 0) {
        let _ = write!(&mut command, " -C {context}");
    }
    if let Some(file_type) = args.get("type").and_then(Value::as_str) {
        command.push_str(" --type ");
        command.push_str(&shell_quote(file_type));
    }
    if let Some(glob) = args.get("glob").and_then(Value::as_str) {
        command.push_str(" --glob ");
        command.push_str(&shell_quote(glob));
    }
    command.push_str(" --regexp ");
    command.push_str(&shell_quote(pattern));
    command.push_str(" -- ");
    command.push_str(&shell_quote(&target.display().to_string()));

    let caller = environment
        .map(SessionEnvironment::session_id)
        .unwrap_or("grok");
    let started = nanocode_platform::now();
    let mut request = ExecCommand::new(
        command,
        Some(workspace.to_string_lossy().into_owned()),
        None,
        Some(false),
        false,
        Some(POLL_WINDOW_MS),
        Some(usize::MAX),
    )
    .with_output_unit(OutputUnit::Chars)
    .from_caller(caller);
    if let Some(env) = environment {
        request = request.with_session(env.clone());
    }
    let mut result = shell.execute(request, workspace).await;
    let mut output = std::mem::take(&mut result.output);
    while result.exit_code.is_none()
        && let Some(session) = result.session_id
    {
        let elapsed_ms =
            u64::try_from(nanocode_platform::elapsed(started).as_millis()).unwrap_or(u64::MAX);
        if elapsed_ms >= GREP_TIMEOUT_MS {
            shell.terminate(session, Some(caller.to_owned())).await;
            return Err("grep timed out".to_owned());
        }
        let session = i32::try_from(session).map_err(|error| error.to_string())?;
        let poll = WriteStdin::new(
            session,
            String::new(),
            Some(
                GREP_TIMEOUT_MS
                    .saturating_sub(elapsed_ms)
                    .clamp(1, POLL_WINDOW_MS),
            ),
            Some(usize::MAX),
        )
        .with_output_unit(OutputUnit::Chars)
        .from_caller(caller);
        result = shell.write_stdin(poll).await;
        output.push_str(&result.output);
    }
    let Some(code) = result.exit_code else {
        return Err(result.error.unwrap_or_else(|| "grep failed".to_owned()));
    };
    if code == 1 && output.trim().is_empty() {
        return Ok("No matches found.".to_owned());
    }
    if code == 2 && output.contains("No files were searched") {
        return Ok("No matches found.".to_owned());
    }
    if code > 1 && output.trim().is_empty() {
        return Err(format!("grep exited with code {code}"));
    }
    Ok(cap_grep_output(
        &output,
        head_limit,
        DEFAULT_MAX_OUTPUT_BYTES,
        DEFAULT_MAX_CHARS_PER_LINE,
    ))
}

fn cap_grep_output(raw: &str, max_lines: usize, max_bytes: usize, max_line_chars: usize) -> String {
    let mut out = String::new();
    let mut emitted_lines = 0_usize;
    let mut truncated = false;
    for line in raw.lines() {
        if emitted_lines >= max_lines {
            truncated = true;
            break;
        }
        let clipped: String = if line.chars().count() > max_line_chars {
            let prefix: String = line.chars().take(max_line_chars).collect();
            format!("{prefix}...")
        } else {
            line.to_owned()
        };
        if out.len() + clipped.len() + 1 > max_bytes && emitted_lines > 0 {
            truncated = true;
            break;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&clipped);
        emitted_lines += 1;
    }
    if truncated {
        let _ = write!(
            &mut out,
            "\n... [output capped at {emitted_lines} lines; at least {} total lines]",
            raw.lines().count()
        );
    }
    out
}

fn shell_quote(value: &str) -> String {
    let escaped = value.replace('\'', "'\"'\"'");
    format!("'{escaped}'")
}
