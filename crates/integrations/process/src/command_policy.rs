use std::path::Path;

pub async fn check(
    context: &crate::SessionContext,
    command: &str,
    cwd: &Path,
) -> Result<(), String> {
    check_command(
        context,
        crate::PolicyCommand::Script(command.to_owned()),
        cwd,
    )
    .await
}

pub async fn check_command(
    context: &crate::SessionContext,
    command: crate::PolicyCommand,
    cwd: &Path,
) -> Result<(), String> {
    let Some(policy) = context.commands.clone() else {
        return Err("command refused: session has no command policy".to_owned());
    };
    let cwd = cwd.to_path_buf();
    let verdict = nanocode_platform::spawn_blocking(move || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| policy(command, &cwd)))
    })
    .await;
    match verdict {
        Ok(Ok(Ok(()))) => Ok(()),
        Ok(Ok(Err(reason))) => Err(crate::redact_output(context, reason)),
        Ok(Err(_)) => Err("command refused: the command policy panicked".to_owned()),
        Err(error) => Err(format!(
            "command refused: the command policy did not run: {error}"
        )),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::{
        CommandPolicy, ExecCommand, ForegroundCommand, ForegroundOutput, NativeProcessExecutors,
        ProcessExecutors, SessionContext, SessionShell,
    };
    use std::{ffi::OsString, sync::Arc, time::Duration};

    fn run_async<F: std::future::Future>(future: F) -> F::Output {
        nanocode_executor::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime")
            .block_on(future)
    }

    fn context(dir: &Path, shell: SessionShell, commands: Option<CommandPolicy>) -> SessionContext {
        SessionContext::from_process_env(dir.to_path_buf(), Default::default(), shell, commands)
    }

    fn bash() -> SessionShell {
        SessionShell::System("/bin/bash".into())
    }

    fn allow() -> Option<CommandPolicy> {
        Some(Arc::new(|_, _| Ok(())))
    }

    fn denying(word: &'static str, reason: &'static str) -> Option<CommandPolicy> {
        Some(Arc::new(move |command, _| match command {
            crate::PolicyCommand::Script(script) if script.contains(word) => Err(reason.to_owned()),
            crate::PolicyCommand::Argv(argv) if argv.iter().any(|arg| arg.contains(word)) => {
                Err(reason.to_owned())
            }
            _ => Ok(()),
        }))
    }

    fn temp(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("nanocode-{name}-{}", nanocode_platform::uuid_v4()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    async fn foreground(
        executors: &NativeProcessExecutors,
        dir: &Path,
        command: &str,
    ) -> Result<ForegroundOutput, String> {
        executors
            .foreground()
            .execute(ForegroundCommand {
                workspace: dir,
                command,
                timeout: Duration::from_secs(5),
                max_stdout: 4096,
                max_stderr: 4096,
                session: None,
                output: None,
            })
            .await
    }

    async fn shell(
        executors: &NativeProcessExecutors,
        dir: &Path,
        command: String,
    ) -> Option<String> {
        let command = ExecCommand::new(command, None, None, Some(false), false, Some(2000), None);
        executors
            .shell(Vec::new())
            .execute(command, dir)
            .await
            .error
    }

    #[test]
    fn command_without_policy_is_refused() {
        let dir = temp("fail-closed");
        let marker = dir.join("must-not-exist");
        let cmd = format!("touch {}", marker.display());
        run_async(async {
            let refused = NativeProcessExecutors::with_environment(
                Arc::new(context(&dir, bash(), None)),
                Vec::new(),
            );
            let reason = "command refused: session has no command policy";
            assert_eq!(
                foreground(&refused, &dir, &cmd).await.err().as_deref(),
                Some(reason)
            );
            assert_eq!(
                shell(&refused, &dir, cmd.clone()).await.as_deref(),
                Some(reason)
            );
            assert!(!marker.exists());

            let judged = NativeProcessExecutors::with_environment(
                Arc::new(context(&dir, bash(), denying("DENY_ME", "policy denied"))),
                Vec::new(),
            );
            let denied = foreground(&judged, &dir, "echo DENY_ME").await;
            assert_eq!(denied.err().as_deref(), Some("policy denied"));
            let allowed = foreground(&judged, &dir, &cmd)
                .await
                .expect("allowed command");
            assert_eq!(allowed.exit_code, 0);
            assert!(marker.exists());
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
        let mut session = context(
            &dir,
            bash(),
            Some(Arc::new(move |command, _| match command {
                crate::PolicyCommand::Script(script) if script.contains("PANIC_CMD") => {
                    panic!("panic-payload-must-not-leak");
                }
                crate::PolicyCommand::Script(script)
                    if script.starts_with("touch ") && script.ends_with("# FORBIDDEN_CMD") =>
                {
                    Err(format!("policy denied {secret_val}"))
                }
                _ => Ok(()),
            })),
        );
        session.pass_env = vars.clone();
        let session = Arc::new(session);
        run_async(async {
            let executors =
                NativeProcessExecutors::with_environment(Arc::clone(&session), Vec::new());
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

            let panicked = fg
                .execute(ForegroundCommand {
                    workspace: &dir,
                    command: &format!("touch {} # PANIC_CMD", forbidden_marker.display()),
                    timeout: Duration::from_secs(5),
                    max_stdout: 4096,
                    max_stderr: 4096,
                    session: None,
                    output: None,
                })
                .await;
            assert_eq!(
                panicked.err().as_deref(),
                Some("command refused: the command policy panicked")
            );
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

            let env_executors = NativeProcessExecutors::with_environment(session, vars);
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
        });

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn redact_explicit_values() {
        let mut session = context(Path::new("/"), bash(), None);
        session.pass_env = vec![
            ("SAMPLE".into(), "abcde".into()),
            ("SHORT".into(), "xy".into()),
        ];
        let redactor = crate::output_redactor(&session, &[]);
        assert_eq!(
            crate::redact_bytes(b"abcde xy", &redactor),
            b"[REDACTED] [REDACTED]"
        );
    }

    #[test]
    fn concurrent_sessions_have_isolated_policies_environments_and_secrets() {
        let dir = temp("concurrent-ctx");
        let mut alpha = context(&dir, bash(), denying("ONLY_BETA", "denied by alpha"));
        alpha
            .environment
            .push(("SESSION_TAG".into(), "alpha".into()));
        alpha
            .pass_env
            .push(("ALPHA_SECRET".into(), "secret-alpha-111".into()));
        alpha.register_output_secret("registered-alpha-333");
        let mut beta = context(&dir, bash(), denying("ONLY_ALPHA", "denied by beta"));
        beta.environment.push(("SESSION_TAG".into(), "beta".into()));
        beta.pass_env
            .push(("BETA_SECRET".into(), "secret-beta-222".into()));
        let alpha = NativeProcessExecutors::with_environment(Arc::new(alpha), Vec::new());
        let beta = NativeProcessExecutors::with_environment(Arc::new(beta), Vec::new());
        let probe = "printf '%s|%s|%s|registered-alpha-333' \"$SESSION_TAG\" \"${ALPHA_SECRET:-unset}\" \"${BETA_SECRET:-unset}\"";

        run_async(async {
            let (dir_a, dir_b) = (dir.clone(), dir.clone());
            let task_a = nanocode_platform::spawn_task(async move {
                let denied = foreground(&alpha, &dir_a, "echo ONLY_BETA").await;
                assert_eq!(denied.err().as_deref(), Some("denied by alpha"));
                let ok = foreground(&alpha, &dir_a, probe)
                    .await
                    .expect("alpha command");
                assert_eq!(ok.stdout, "alpha|[REDACTED]|unset|[REDACTED]");
            });
            let task_b = nanocode_platform::spawn_task(async move {
                let denied = foreground(&beta, &dir_b, "echo ONLY_ALPHA").await;
                assert_eq!(denied.err().as_deref(), Some("denied by beta"));
                let ok = foreground(&beta, &dir_b, probe)
                    .await
                    .expect("beta command");
                assert_eq!(ok.stdout, "beta|unset|[REDACTED]|registered-alpha-333");
            });
            task_a.await.expect("task a");
            task_b.await.expect("task b");
        });
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn disabled_shell_refuses_commands_without_env_fallback() {
        let dir = temp("disabled-shell");
        let mut disabled = context(&dir, SessionShell::Disabled, allow());
        disabled
            .environment
            .push(("SHELL".into(), "/bin/bash".into()));
        let executors = NativeProcessExecutors::with_environment(Arc::new(disabled), Vec::new());
        run_async(async {
            let refused = foreground(&executors, &dir, "echo should-not-run").await;
            assert_eq!(
                refused.err().as_deref(),
                Some("session has no absolute SHELL configured")
            );
            let refused = shell(&executors, &dir, "echo should-not-run".to_owned()).await;
            assert!(
                refused.is_some_and(
                    |reason| reason.contains("session has no absolute SHELL configured")
                ),
            );
        });
        let _ = std::fs::remove_dir_all(&dir);
    }
}
