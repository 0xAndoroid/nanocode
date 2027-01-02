use crate::path::{lenient_bool, lenient_u64, normalize_path};
use nanocode_process_contracts::{
    ExecCommand, OutputUnit, SessionEnvironment, ShellExecutor, WriteStdin,
};
use serde_json::Value;
use std::path::Path;

pub const DEFAULT_BLOCK_UNTIL_MS: u64 = 30_000;
pub const MAX_TIMEOUT_MS: u64 = 300_000;
pub const DEFAULT_TOOL_OUTPUT_CHARS: usize = 20_000;
const POLL_WINDOW_MS: u64 = 10_000;

pub async fn run(
    shell: &dyn ShellExecutor,
    workspace: &Path,
    environment: Option<&SessionEnvironment>,
    args: &Value,
) -> Result<String, String> {
    let command = args
        .get("command")
        .and_then(Value::as_str)
        .ok_or_else(|| "run_terminal_command requires command".to_owned())?;
    let raw_block_until = lenient_u64(args.get("block_until_ms"));
    let is_background =
        raw_block_until == Some(0) || lenient_bool(args.get("is_background")) == Some(true);
    let limit_ms = if is_background {
        raw_block_until
            .or_else(|| lenient_u64(args.get("timeout")))
            .unwrap_or(0)
            .min(MAX_TIMEOUT_MS)
    } else {
        raw_block_until
            .or_else(|| lenient_u64(args.get("timeout")))
            .filter(|value| *value > 0)
            .unwrap_or(DEFAULT_BLOCK_UNTIL_MS)
            .min(MAX_TIMEOUT_MS)
    };
    let caller = environment
        .map(SessionEnvironment::session_id)
        .unwrap_or("grok");
    let cwd = normalize_path(workspace);
    let window = |elapsed_ms: u64| limit_ms.saturating_sub(elapsed_ms).clamp(1, POLL_WINDOW_MS);
    let started = nanocode_platform::now();
    let mut request = ExecCommand::new(
        command.to_owned(),
        Some(cwd.to_string_lossy().into_owned()),
        None,
        Some(false),
        false,
        Some(window(0)),
        Some(usize::MAX),
    )
    .with_output_unit(OutputUnit::Chars)
    .from_caller(caller);
    if let Some(env) = environment {
        request = request.with_session(env.clone());
    }
    let mut result = shell.execute(request, &cwd).await;
    let mut output = std::mem::take(&mut result.output);
    let mut timed_out = false;
    let mut background_session: Option<i64> = None;
    while result.exit_code.is_none()
        && let Some(session) = result.session_id
    {
        let elapsed_ms =
            u64::try_from(nanocode_platform::elapsed(started).as_millis()).unwrap_or(u64::MAX);
        if elapsed_ms >= limit_ms {
            if is_background {
                background_session = Some(session);
            } else {
                shell.terminate(session, Some(caller.to_owned())).await;
                timed_out = true;
            }
            break;
        }
        let session = i32::try_from(session).map_err(|error| error.to_string())?;
        let poll = WriteStdin::new(
            session,
            String::new(),
            Some(window(elapsed_ms)),
            Some(usize::MAX),
        )
        .with_output_unit(OutputUnit::Chars)
        .from_caller(caller);
        result = shell.write_stdin(poll).await;
        output.push_str(&result.output);
    }
    if let Some(session) = background_session {
        let bounded = truncate_middle(&output, DEFAULT_TOOL_OUTPUT_CHARS);
        if bounded.is_empty() {
            return Ok(format!("status: running (background session {session})"));
        }
        return Ok(format!(
            "status: running (background session {session})\n{bounded}"
        ));
    }
    if timed_out {
        let bounded = truncate_middle(&output, DEFAULT_TOOL_OUTPUT_CHARS);
        return Ok(format!("exit: killed (timeout)\n{bounded}"));
    }
    let Some(code) = result.exit_code else {
        return Err(result
            .error
            .unwrap_or_else(|| "Command failed to execute".to_owned()));
    };
    let bounded = truncate_middle(&output, DEFAULT_TOOL_OUTPUT_CHARS);
    Ok(format!("exit: {code}\n{bounded}"))
}

#[must_use]
pub fn truncate_middle(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_owned();
    }
    let head = max_chars / 2;
    let tail = max_chars - head;
    let head_str: String = text.chars().take(head).collect();
    let tail_str: String = text.chars().skip(total - tail).collect();
    let omitted = total.saturating_sub(head + tail);
    format!("{head_str}\n... [{omitted} characters truncated from middle] ...\n{tail_str}")
}
