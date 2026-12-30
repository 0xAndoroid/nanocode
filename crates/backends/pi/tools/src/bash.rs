use crate::truncate::{DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES, truncate_tail};
use nanocode_process_contracts::{
    ExecCommand, FileHost, OutputUnit, SessionEnvironment, ShellExecutor, WriteStdin,
};
use serde_json::Value;
use std::path::Path;
use std::time::Duration;

const POLL_WINDOW_MS: u64 = 10_000;

fn timeout_seconds(args: &Value) -> Option<f64> {
    args.get("timeout")
        .and_then(Value::as_f64)
        .filter(|secs| secs.is_finite() && *secs > 0.0)
}

pub async fn run(
    shell: &dyn ShellExecutor,
    files: &dyn FileHost,
    cwd: &Path,
    environment: Option<&SessionEnvironment>,
    caller: &str,
    args: &Value,
) -> Result<String, String> {
    let command = args
        .get("command")
        .and_then(Value::as_str)
        .ok_or_else(|| "Missing required parameter: command".to_owned())?;
    let timeout_secs = timeout_seconds(args);
    let timeout_ms = timeout_secs.map(|secs| (secs * 1000.0).ceil() as u64);
    let initial_wait = timeout_ms.map_or(POLL_WINDOW_MS, |limit| limit.clamp(1, POLL_WINDOW_MS));

    let started = nanocode_platform::now();
    let mut request = ExecCommand::new(
        command.to_owned(),
        Some(cwd.to_string_lossy().into_owned()),
        None,
        Some(false),
        false,
        Some(initial_wait),
        None,
    )
    .with_output_unit(OutputUnit::Chars)
    .from_caller(caller.to_owned());

    if let Some(env) = environment {
        request = request.with_session(env.clone());
    }

    let mut result = shell
        .execute_with_tail(
            request,
            cwd,
            timeout_ms.map(Duration::from_millis),
            DEFAULT_MAX_BYTES,
            DEFAULT_MAX_LINES,
        )
        .await;
    let mut full_output = std::mem::take(&mut result.output);
    let mut timed_out = false;

    loop {
        if result.exit_code.is_some() {
            break;
        }
        let Some(shell_session) = result.session_id else {
            break;
        };
        let elapsed_ms =
            u64::try_from(nanocode_platform::elapsed(started).as_millis()).unwrap_or(u64::MAX);
        if let Some(limit) = timeout_ms
            && elapsed_ms >= limit
        {
            shell
                .terminate(shell_session, Some(caller.to_owned()))
                .await;
            timed_out = true;
            break;
        }
        let next_wait = timeout_ms.map_or(POLL_WINDOW_MS, |limit| {
            limit.saturating_sub(elapsed_ms).clamp(1, POLL_WINDOW_MS)
        });
        result = shell
            .write_stdin(
                WriteStdin::new(
                    i32::try_from(shell_session).unwrap_or_default(),
                    String::new(),
                    Some(next_wait),
                    None,
                )
                .with_output_unit(OutputUnit::Chars)
                .from_caller(caller.to_owned()),
            )
            .await;
        full_output.push_str(&result.output);
    }

    if !shell.streams_tail() {
        let tail = truncate_tail(&full_output, DEFAULT_MAX_LINES, DEFAULT_MAX_BYTES);
        if tail.truncated {
            let path =
                Path::new("/tmp").join(format!("pi-bash-{}.log", nanocode_platform::uuid_v4()));
            let note = if environment.is_none_or(SessionEnvironment::allow_spill) {
                match files.write(&path, &full_output).await {
                    Ok(()) => format!("Full output: {}", path.display()),
                    Err(_) => "Full output could not be saved to disk".to_owned(),
                }
            } else {
                "Output truncated and not saved to disk.".to_owned()
            };
            full_output = format!(
                "{}\n\n[Showing last {} of {} bytes. {note}]",
                tail.content, tail.output_bytes, tail.total_bytes
            );
        }
    }

    if timed_out {
        let secs = timeout_secs.unwrap_or(0.0);
        let secs_display = if (secs.fract()).abs() < f64::EPSILON {
            format!("{}", secs as u64)
        } else {
            format!("{secs}")
        };
        let message = if full_output.is_empty() {
            format!("Command timed out after {secs_display} seconds")
        } else {
            format!("{full_output}\n\nCommand timed out after {secs_display} seconds")
        };
        return Err(message);
    }

    match result.exit_code {
        Some(0) => Ok(if full_output.is_empty() {
            "(no output)".to_owned()
        } else {
            full_output
        }),
        Some(code) => {
            let message = if full_output.is_empty() {
                format!("Command exited with code {code}")
            } else {
                format!("{full_output}\n\nCommand exited with code {code}")
            };
            Err(message)
        }
        None => Err(result
            .error
            .unwrap_or_else(|| "Command failed to execute".to_owned())),
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use nanocode_process_contracts::{ExecCommandResult, ProcessFuture};
    use std::{path::PathBuf, sync::OnceLock};

    struct Output(String);

    impl ShellExecutor for Output {
        fn execute<'a>(
            &'a self,
            _: ExecCommand,
            _: &'a Path,
        ) -> ProcessFuture<'a, ExecCommandResult> {
            Box::pin(async {
                ExecCommandResult {
                    error: None,
                    chunk_id: None,
                    wall_time_seconds: 0.0,
                    exit_code: Some(0),
                    session_id: None,
                    original_token_count: None,
                    output: self.0.clone(),
                    time_left_seconds: None,
                }
            })
        }

        fn write_stdin(&self, _: WriteStdin) -> ProcessFuture<'_, ExecCommandResult> {
            unreachable!()
        }

        fn terminate_all(&self) -> ProcessFuture<'_, ()> {
            Box::pin(async {})
        }
    }

    struct Files(Option<OnceLock<(PathBuf, String)>>);

    impl FileHost for Files {
        fn read<'a>(&'a self, _: &'a Path) -> ProcessFuture<'a, Result<Option<String>, String>> {
            unreachable!()
        }

        fn write<'a>(
            &'a self,
            path: &'a Path,
            text: &'a str,
        ) -> ProcessFuture<'a, Result<(), String>> {
            Box::pin(async move {
                let file = self.0.as_ref().ok_or("read-only")?;
                file.set((path.to_owned(), text.to_owned()))
                    .map_err(|_| "already exists".to_owned())
            })
        }

        fn remove<'a>(&'a self, _: &'a Path) -> ProcessFuture<'a, Result<(), String>> {
            unreachable!()
        }
    }

    fn preview(files: &Files, text: &str) -> String {
        nanocode_platform::block_on(run(
            &Output(text.to_owned()),
            files,
            Path::new("/workspace"),
            None,
            "pi",
            &serde_json::json!({"command": "print"}),
        ))
        .expect("successful shell")
    }

    #[test]
    fn nested_tail_does_not_write_to_a_writable_host() {
        let files = Files(Some(OnceLock::new()));
        let text = "first\n".to_owned() + &"last\n".repeat(DEFAULT_MAX_LINES);
        let session = SessionEnvironment::root("pi").with_deferred_output(true);
        let result = nanocode_platform::block_on(run(
            &Output(text),
            &files,
            Path::new("/workspace"),
            Some(&session),
            "pi",
            &serde_json::json!({"command": "print"}),
        ))
        .expect("successful shell");
        assert!(files.0.unwrap().get().is_none());
        assert!(!result.contains("first"));
        assert!(result.contains("last"));
        assert!(result.contains("truncated and not saved"));
    }

    #[test]
    fn writable_host_saves_full_output_behind_tail() {
        let files = Files(Some(OnceLock::new()));
        let text = "first\n".to_owned() + &"last\n".repeat(DEFAULT_MAX_LINES);
        let result = preview(&files, &text);
        let (path, stored) = files.0.expect("writable").into_inner().expect("full file");
        assert_eq!(stored, text);
        assert!(path.is_absolute());
        assert!(result.contains(&format!("Full output: {}", path.display())));
        assert!(!result.contains("first"));
    }

    #[test]
    fn read_only_host_reports_failed_spill_without_a_path() {
        let result = preview(&Files(None), &"x".repeat(DEFAULT_MAX_BYTES + 1));
        assert!(result.contains("Full output could not be saved"));
        assert!(!result.contains("Full output:"));
    }
}
