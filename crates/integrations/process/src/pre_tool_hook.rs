use std::{path::Path, process::Stdio};

use nanocode_io::AsyncWriteExt as _;
use nanocode_sync::Atom;
use serde_json::Value;

#[derive(Clone, Debug, Eq, PartialEq)]
enum GlobalPolicy {
    Unset,
    AllowAll,
    Hook(String),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ActiveCommandPolicy {
    Scoped,
    AllowAll,
    Hook(String),
}

enum ResolvedPolicy {
    Scoped(crate::CommandPolicy),
    AllowAll,
    Hook(String),
}

static PRE_TOOL_HOOK: std::sync::LazyLock<Atom<GlobalPolicy>> =
    std::sync::LazyLock::new(|| Atom::new(GlobalPolicy::Unset));

pub fn set_pre_tool_hook(command: Option<String>) {
    PRE_TOOL_HOOK.set(match command {
        Some(command) => GlobalPolicy::Hook(command),
        None => GlobalPolicy::Unset,
    });
}

pub fn set_allow_all_commands() {
    PRE_TOOL_HOOK.set(GlobalPolicy::AllowAll);
}

fn resolve_policy() -> Result<ResolvedPolicy, String> {
    if let Some(scope) = crate::SessionScope::current() {
        return match scope.pre_tool_hook.clone() {
            Some(policy) => Ok(ResolvedPolicy::Scoped(policy)),
            None => Err("command refused: session has no command policy".to_owned()),
        };
    }
    match PRE_TOOL_HOOK.get().as_ref() {
        GlobalPolicy::Hook(command) => {
            if command.trim().is_empty() {
                Err("command refused: pre-tool hook command is empty".to_owned())
            } else {
                Ok(ResolvedPolicy::Hook(command.clone()))
            }
        }
        GlobalPolicy::AllowAll => Ok(ResolvedPolicy::AllowAll),
        GlobalPolicy::Unset => {
            Err("command refused: no active session context or command policy".to_owned())
        }
    }
}

pub fn active_command_policy() -> Result<ActiveCommandPolicy, String> {
    match resolve_policy()? {
        ResolvedPolicy::Scoped(_) => Ok(ActiveCommandPolicy::Scoped),
        ResolvedPolicy::AllowAll => Ok(ActiveCommandPolicy::AllowAll),
        ResolvedPolicy::Hook(command) => Ok(ActiveCommandPolicy::Hook(command)),
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Decision {
    Allow,
    Deny(String),
}

pub fn parse_stdout(stdout: &[u8]) -> Decision {
    let Ok(value) = serde_json::from_slice::<Value>(stdout) else {
        return Decision::Deny("invalid pre-tool hook response".to_owned());
    };
    let Some(output) = value.get("hookSpecificOutput").and_then(Value::as_object) else {
        return Decision::Deny("invalid pre-tool hook response".to_owned());
    };
    match output.get("permissionDecision").and_then(Value::as_str) {
        Some("allow") => Decision::Allow,
        Some("deny") => {
            let reason = output
                .get("permissionDecisionReason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|reason| !reason.is_empty())
                .or_else(|| {
                    value
                        .get("systemMessage")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|message| !message.is_empty())
                })
                .unwrap_or("denied by pre-tool hook");
            Decision::Deny(reason.to_owned())
        }
        _ => Decision::Deny("invalid pre-tool hook response".to_owned()),
    }
}

pub async fn run(hook_command: &str, command: &str, cwd: &Path) -> Decision {
    let payload = serde_json::json!({
        "tool_name": "Bash",
        "tool_input": { "command": command },
        "cwd": cwd.to_string_lossy(),
    });
    let body = match serde_json::to_vec(&payload) {
        Ok(bytes) => bytes,
        Err(error) => {
            return Decision::Deny(format!("pre-tool hook input encoding failed: {error}"));
        }
    };
    #[cfg(unix)]
    let mut process = {
        let mut cmd = nanocode_executor::process::Command::new("/bin/sh");
        cmd.arg("-c").arg(hook_command);
        cmd
    };
    #[cfg(not(unix))]
    let mut process = {
        let mut cmd = nanocode_executor::process::Command::new("sh");
        cmd.arg("-c").arg(hook_command);
        cmd
    };
    if let Some(environment) = crate::child_environment() {
        process.env_clear().envs(environment.iter().cloned());
    }
    process
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match process.spawn() {
        Ok(child) => child,
        Err(error) => return Decision::Deny(format!("pre-tool hook failed to start: {error}")),
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(&body).await;
        let _ = stdin.shutdown().await;
    }
    let output = match child.wait_with_output().await {
        Ok(output) => output,
        Err(error) => return Decision::Deny(format!("pre-tool hook failed: {error}")),
    };
    if !output.status.success() {
        return Decision::Deny(format!(
            "pre-tool hook exited with status {}",
            output.status
        ));
    }
    match parse_stdout(&output.stdout) {
        Decision::Deny(reason) => Decision::Deny(crate::redact_output(reason)),
        Decision::Allow => Decision::Allow,
    }
}

pub async fn check(command: &str, cwd: &Path) -> Result<(), String> {
    match resolve_policy()? {
        ResolvedPolicy::Scoped(policy) => {
            let cwd = cwd.to_path_buf();
            let command = command.to_owned();
            nanocode_platform::spawn_blocking(move || policy(&command, &cwd))
                .await
                .map_err(|error| format!("command policy failed: {error}"))?
                .map_err(crate::redact_output)
        }
        ResolvedPolicy::AllowAll => Ok(()),
        ResolvedPolicy::Hook(hook) => match run(&hook, command, cwd).await {
            Decision::Allow => Ok(()),
            Decision::Deny(reason) => Err(reason),
        },
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::{
        ExecCommand, ForegroundCommand, NativeProcessExecutors, ProcessExecutors,
        set_allow_all_commands, set_pre_tool_hook, set_redacted_environment,
    };
    use std::{ffi::OsString, os::unix::fs::PermissionsExt, time::Duration};

    fn run_async<F: std::future::Future>(future: F) -> F::Output {
        if let Some(shell) = nanocode_home::shell::requested("/bin/bash", None)
            .or_else(|| nanocode_home::shell::requested("/bin/sh", None))
        {
            let _ = nanocode_home::shell::choose(shell);
        }
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime")
            .block_on(future)
    }

    #[test]
    fn parse_stdout_matches_deny_contract() {
        let deny = br#"{"hookSpecificOutput":{"permissionDecision":"deny","permissionDecisionReason":"bare rm forbidden"}}"#;
        assert_eq!(
            parse_stdout(deny),
            Decision::Deny("bare rm forbidden".to_owned())
        );

        let fallback_sys = br#"{"systemMessage":"blocked by policy","hookSpecificOutput":{"permissionDecision":"deny"}}"#;
        assert_eq!(
            parse_stdout(fallback_sys),
            Decision::Deny("blocked by policy".to_owned())
        );

        let fallback_default = br#"{"hookSpecificOutput":{"permissionDecision":"deny"}}"#;
        assert_eq!(
            parse_stdout(fallback_default),
            Decision::Deny("denied by pre-tool hook".to_owned())
        );

        assert_eq!(
            parse_stdout(b""),
            Decision::Deny("invalid pre-tool hook response".to_owned())
        );
        assert_eq!(
            parse_stdout(b"   \n"),
            Decision::Deny("invalid pre-tool hook response".to_owned())
        );
        assert_eq!(
            parse_stdout(b"not json"),
            Decision::Deny("invalid pre-tool hook response".to_owned())
        );
        assert_eq!(
            parse_stdout(b"{}"),
            Decision::Deny("invalid pre-tool hook response".to_owned())
        );
        assert_eq!(
            parse_stdout(br#"{"hookSpecificOutput":{"permissionDecision":"ask"}}"#),
            Decision::Deny("invalid pre-tool hook response".to_owned())
        );
        assert_eq!(
            parse_stdout(br#"{"hookSpecificOutput":{"permissionDecision":"allow"}}"#),
            Decision::Allow
        );
    }

    #[test]
    fn command_without_session_context_or_policy_is_refused() {
        let dir = std::env::temp_dir().join(format!(
            "nanocode-fail-closed-test-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let marker = dir.join("must-not-exist");
        let cmd = format!("touch {}", marker.display());
        set_pre_tool_hook(None);

        run_async(async {
            let executors = NativeProcessExecutors::default();
            let fg = executors.foreground();
            let shell = executors.shell(Vec::new());

            let no_scope_fg = fg
                .execute(ForegroundCommand {
                    workspace: &dir,
                    command: &cmd,
                    timeout: Duration::from_secs(5),
                    max_stdout: 4096,
                    max_stderr: 4096,
                    session: None,
                    output: None,
                })
                .await;
            assert!(
                no_scope_fg.is_err(),
                "expected refusal without session scope"
            );
            assert!(!marker.exists());

            let no_scope_shell = shell
                .execute(
                    ExecCommand::new(
                        cmd.clone(),
                        None,
                        None,
                        Some(false),
                        false,
                        Some(2000),
                        None,
                    ),
                    &dir,
                )
                .await;
            assert!(
                no_scope_shell.error.is_some(),
                "expected shell refusal without session scope"
            );
            assert!(!marker.exists());

            let scope_without_policy = std::sync::Arc::new(crate::SessionScope {
                settings: std::sync::Arc::default(),
                nanocode_home: dir.clone(),
                environment: std::env::vars_os().collect(),
                pass_env: Vec::new(),
                pyrepl_bin: None,
                pre_tool_hook: None,
            });
            scope_without_policy
                .run(async {
                    let fg_res = fg
                        .execute(ForegroundCommand {
                            workspace: &dir,
                            command: &cmd,
                            timeout: Duration::from_secs(5),
                            max_stdout: 4096,
                            max_stderr: 4096,
                            session: None,
                            output: None,
                        })
                        .await;
                    assert!(
                        fg_res.is_err(),
                        "expected refusal for session without policy"
                    );
                    assert!(!marker.exists());

                    let shell_res = shell
                        .execute(
                            ExecCommand::new(
                                cmd.clone(),
                                None,
                                None,
                                Some(false),
                                false,
                                Some(2000),
                                None,
                            ),
                            &dir,
                        )
                        .await;
                    assert!(
                        shell_res.error.is_some(),
                        "expected shell refusal for session without policy"
                    );
                    assert!(!marker.exists());
                })
                .await;

            let mut env: Vec<_> = std::env::vars_os().collect();
            if !env.iter().any(|(key, _)| key == "SHELL") {
                env.push((
                    OsString::from("SHELL"),
                    OsString::from(nanocode_home::shell::default_shell_path()),
                ));
            }
            let scope_with_policy = std::sync::Arc::new(crate::SessionScope {
                settings: std::sync::Arc::default(),
                nanocode_home: dir.clone(),
                environment: env,
                pass_env: Vec::new(),
                pyrepl_bin: None,
                pre_tool_hook: Some(std::sync::Arc::new(|command, _| {
                    if command.contains("DENY_ME") {
                        Err("policy denied".to_owned())
                    } else {
                        Ok(())
                    }
                })),
            });
            scope_with_policy
                .run(async {
                    let denied = fg
                        .execute(ForegroundCommand {
                            workspace: &dir,
                            command: "echo DENY_ME",
                            timeout: Duration::from_secs(5),
                            max_stdout: 4096,
                            max_stderr: 4096,
                            session: None,
                            output: None,
                        })
                        .await;
                    assert_eq!(denied.err().as_deref(), Some("policy denied"));

                    let allowed = fg
                        .execute(ForegroundCommand {
                            workspace: &dir,
                            command: &cmd,
                            timeout: Duration::from_secs(5),
                            max_stdout: 4096,
                            max_stderr: 4096,
                            session: None,
                            output: None,
                        })
                        .await
                        .expect("allowed command should succeed");
                    assert_eq!(allowed.exit_code, 0);
                    assert!(marker.exists());
                })
                .await;
        });

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hook_blocks_and_allows_commands_across_foreground_and_shell_executors() {
        let dir = std::env::temp_dir().join(format!(
            "nanocode-hook-test-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let hook_script = dir.join("hook.sh");
        let seen_stdin = dir.join("seen.json");
        let forbidden_marker = dir.join("should-not-exist");
        let allowed_marker = dir.join("should-exist");
        std::fs::write(
            &hook_script,
            format!(
                "#!/bin/sh\nbody=$(cat)\ncase \"$body\" in\n  *FORBIDDEN_CMD*) printf '%s' \"$body\" > '{}'; printf '{{\"hookSpecificOutput\":{{\"permissionDecision\":\"deny\",\"permissionDecisionReason\":\"denied by test hook\"}}}}' ;;\n  *CRASH_HOOK*) echo 'hook exploded' >&2; exit 2 ;;\n  *EMPTY_HOOK*) exit 0 ;;\n  *MALFORMED_HOOK*) printf 'not-json'; exit 0 ;;\n  *) printf '{{\"hookSpecificOutput\":{{\"permissionDecision\":\"allow\"}}}}' ;;\nesac\n",
                seen_stdin.display()
            ),
        )
        .expect("write hook");
        std::fs::set_permissions(&hook_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod hook");

        let hook_cmd = hook_script.to_string_lossy().into_owned();
        set_pre_tool_hook(Some(hook_cmd));

        run_async(async {
            let executors = NativeProcessExecutors::default();
            let fg = executors.foreground();

            let denied = fg
                .execute_hooked(
                    ForegroundCommand {
                        workspace: &dir,
                        command: &format!(
                            "eval 'touch {} # FORBIDDEN_CMD' < /dev/null 2>&1",
                            forbidden_marker.display()
                        ),
                        timeout: Duration::from_secs(5),
                        max_stdout: 4096,
                        max_stderr: 4096,
                        session: None,
                        output: None,
                    },
                    &format!("touch {} # FORBIDDEN_CMD", forbidden_marker.display()),
                )
                .await;
            assert_eq!(denied.err().as_deref(), Some("denied by test hook"));
            assert!(!forbidden_marker.exists());

            let seen: Value =
                serde_json::from_slice(&std::fs::read(&seen_stdin).expect("read seen stdin"))
                    .expect("valid hook JSON");
            assert_eq!(seen["tool_name"], "Bash");
            assert_eq!(
                seen["tool_input"]["command"],
                format!("touch {} # FORBIDDEN_CMD", forbidden_marker.display())
            );
            assert_eq!(seen["cwd"], dir.to_string_lossy().as_ref());

            let shell = executors.shell(Vec::new());
            let crashed = shell
                .execute(
                    ExecCommand::new(
                        format!("touch {} # CRASH_HOOK", forbidden_marker.display()),
                        None,
                        None,
                        Some(false),
                        false,
                        Some(2000),
                        None,
                    ),
                    &dir,
                )
                .await;
            assert!(crashed.error.is_some_and(
                |reason| reason.contains("status") && !reason.contains("hook exploded")
            ));
            assert!(!forbidden_marker.exists());

            let empty_out = shell
                .execute(
                    ExecCommand::new(
                        format!("touch {} # EMPTY_HOOK", forbidden_marker.display()),
                        None,
                        None,
                        Some(false),
                        false,
                        Some(2000),
                        None,
                    ),
                    &dir,
                )
                .await;
            assert!(
                empty_out
                    .error
                    .as_deref()
                    .is_some_and(|reason| reason.contains("invalid pre-tool hook response"))
            );
            assert!(!forbidden_marker.exists());

            let malformed_out = shell
                .execute(
                    ExecCommand::new(
                        format!("touch {} # MALFORMED_HOOK", forbidden_marker.display()),
                        None,
                        None,
                        Some(false),
                        false,
                        Some(2000),
                        None,
                    ),
                    &dir,
                )
                .await;
            assert!(
                malformed_out
                    .error
                    .as_deref()
                    .is_some_and(|reason| reason.contains("invalid pre-tool hook response"))
            );
            assert!(!forbidden_marker.exists());

            let allowed = shell
                .execute(
                    ExecCommand::new(
                        format!("touch {}", allowed_marker.display()),
                        None,
                        None,
                        Some(false),
                        false,
                        Some(2000),
                        None,
                    ),
                    &dir,
                )
                .await;
            assert!(
                allowed.error.is_none(),
                "unexpected error: {:?}",
                allowed.error
            );
            assert!(allowed_marker.exists());

            set_allow_all_commands();

            let secret_val = "fixture-super-secret-value-42";
            let vars = vec![(
                OsString::from("FIXTURE_CUSTOM_CRED"),
                OsString::from(secret_val),
            )];
            set_redacted_environment(vars.clone());
            let env_executors = NativeProcessExecutors::with_environment(vars);
            let env_fg = env_executors.foreground();
            let output = env_fg
                .execute(ForegroundCommand {
                    workspace: &dir,
                    command: "test \"$FIXTURE_CUSTOM_CRED\" = 'fixture-super-secret-value-42' && echo \"leaked:$FIXTURE_CUSTOM_CRED\"",
                    timeout: Duration::from_secs(5),
                    max_stdout: 4096,
                    max_stderr: 4096,
                    session: None,
                    output: None,
                })
                .await
                .expect("command should succeed");
            assert_eq!(output.exit_code, 0);
            assert!(
                !output.stdout.contains(secret_val),
                "secret leaked in stdout: {}",
                output.stdout
            );
            assert!(
                output.stdout.contains("[REDACTED]"),
                "expected [REDACTED] in stdout: {}",
                output.stdout
            );
            set_redacted_environment(Vec::new());
            set_pre_tool_hook(None);
        });

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hook_errors_omit_diagnostics_and_redact_explicit_values() {
        let cwd = Path::new("/");
        set_redacted_environment(vec![
            ("SAMPLE".into(), "abcde".into()),
            ("SHORT".into(), "xy".into()),
        ]);
        let redactor = crate::output_redactor(&[]);
        assert_eq!(
            crate::redact_bytes(b"abcde xy", &redactor),
            b"[REDACTED] [REDACTED]"
        );
        let failure = run_async(run(
            "cat >/dev/null; echo arbitrary-private-output >&2; exit 17",
            "test",
            cwd,
        ));
        assert!(
            matches!(failure,Decision::Deny(reason) if !reason.contains("arbitrary-private-output") && reason.contains("17"))
        );
        let denied = run_async(run(
            r#"cat >/dev/null; echo '{"hookSpecificOutput":{"permissionDecision":"deny","permissionDecisionReason":"no abcde"}}'"#,
            "test",
            cwd,
        ));
        assert_eq!(denied, Decision::Deny("no [REDACTED]".into()));
        set_redacted_environment(Vec::new());
    }
}
