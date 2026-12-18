use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ActiveCommandPolicy {
    Scoped,
    AllowAll,
}

enum ResolvedPolicy {
    Scoped(crate::CommandPolicy),
    AllowAll,
}

static ALLOW_UNSCOPED_COMMANDS: AtomicBool = AtomicBool::new(false);

pub fn set_allow_all_commands() {
    ALLOW_UNSCOPED_COMMANDS.store(true, Ordering::Release);
}

fn resolve_policy() -> Result<ResolvedPolicy, String> {
    if let Some(scope) = crate::SessionScope::current() {
        return match scope.pre_tool_hook.clone() {
            Some(policy) => Ok(ResolvedPolicy::Scoped(policy)),
            None => Err("command refused: session has no command policy".to_owned()),
        };
    }
    if ALLOW_UNSCOPED_COMMANDS.load(Ordering::Acquire) {
        Ok(ResolvedPolicy::AllowAll)
    } else {
        Err("command refused: no active session context or command policy".to_owned())
    }
}

pub fn active_command_policy() -> Result<ActiveCommandPolicy, String> {
    match resolve_policy()? {
        ResolvedPolicy::Scoped(_) => Ok(ActiveCommandPolicy::Scoped),
        ResolvedPolicy::AllowAll => Ok(ActiveCommandPolicy::AllowAll),
    }
}

pub async fn check(command: &str, cwd: &Path) -> Result<(), String> {
    check_command(crate::PolicyCommand::Script(command.to_owned()), cwd).await
}

pub async fn check_command(command: crate::PolicyCommand, cwd: &Path) -> Result<(), String> {
    match resolve_policy()? {
        ResolvedPolicy::Scoped(policy) => {
            let cwd = cwd.to_path_buf();
            nanocode_platform::spawn_blocking(move || policy(command, &cwd))
                .await
                .map_err(|error| format!("command policy failed: {error}"))?
                .map_err(crate::redact_output)
        }
        ResolvedPolicy::AllowAll => Ok(()),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use crate::{ExecCommand, ForegroundCommand, NativeProcessExecutors, ProcessExecutors};
    use std::{ffi::OsString, time::Duration};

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

    fn scoped_environment() -> Vec<(OsString, OsString)> {
        let mut env: Vec<_> = std::env::vars_os()
            .filter(|(key, value)| key != "SHELL" || std::path::Path::new(value).is_absolute())
            .collect();
        if !env.iter().any(|(key, _)| key == "SHELL") {
            env.push((
                OsString::from("SHELL"),
                OsString::from(nanocode_home::shell::default_shell_path()),
            ));
        }
        env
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
                environment: scoped_environment(),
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

            let scope_with_policy = std::sync::Arc::new(crate::SessionScope {
                settings: std::sync::Arc::default(),
                nanocode_home: dir.clone(),
                environment: scoped_environment(),
                pass_env: Vec::new(),
                pyrepl_bin: None,
                pre_tool_hook: Some(std::sync::Arc::new(|command, _| match command {
                    crate::PolicyCommand::Script(script) if script.contains("DENY_ME") => {
                        Err("policy denied".to_owned())
                    }
                    _ => Ok(()),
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
    fn scoped_commands_check_the_original_command_and_redact_output() {
        let dir = std::env::temp_dir().join(format!(
            "nanocode-policy-test-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let forbidden_marker = dir.join("should-not-exist");
        let allowed_marker = dir.join("should-exist");
        let secret_val = "fixture-super-secret-value-42";
        let vars = vec![(
            OsString::from("FIXTURE_CUSTOM_CRED"),
            OsString::from(secret_val),
        )];
        let scope = std::sync::Arc::new(crate::SessionScope {
            settings: std::sync::Arc::default(),
            nanocode_home: dir.clone(),
            environment: scoped_environment(),
            pass_env: vars.clone(),
            pyrepl_bin: None,
            pre_tool_hook: Some(std::sync::Arc::new(move |command, _| match command {
                crate::PolicyCommand::Script(script)
                    if script.starts_with("touch ") && script.ends_with("# FORBIDDEN_CMD") =>
                {
                    Err(format!("policy denied {secret_val}"))
                }
                _ => Ok(()),
            })),
        });
        run_async(scope.run(async {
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
            assert_eq!(denied.err().as_deref(), Some("policy denied [REDACTED]"));
            assert!(!forbidden_marker.exists());

            let shell = executors.shell(Vec::new());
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
        }));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn redact_explicit_values() {
        crate::set_redacted_environment(vec![
            ("SAMPLE".into(), "abcde".into()),
            ("SHORT".into(), "xy".into()),
        ]);
        let redactor = crate::output_redactor(&[]);
        assert_eq!(
            crate::redact_bytes(b"abcde xy", &redactor),
            b"[REDACTED] [REDACTED]"
        );
        crate::set_redacted_environment(Vec::new());
    }
}
