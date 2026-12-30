use super::{CaptureText, command_output::CommandOutput, process, selection, spill::Preview};
use nanocode_io::{AsyncRead, AsyncReadExt};
use std::{
    ffi::OsString,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

pub use nanocode_process_contracts::{ForegroundOutput, OutputSink};

pub(crate) const MARK_VARIABLE: &str = "NANOCODE_COMMAND_ID";
const SHELL_JOB: &str = "psh, running part of the command";
const SURVIVORS_NOTE: &str = "The command exited, and these processes it started are still running in the background. Nothing reports when they end:";

static COMMANDS: AtomicU64 = AtomicU64::new(0);

pub fn run_bash<'call>(
    context: &'call crate::SessionContext,
    request: crate::ForegroundCommand<'call>,
) -> std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<ForegroundOutput, String>> + Send + 'call>,
> {
    run_bash_with_environment(
        context,
        request.workspace,
        request.command,
        None,
        request.timeout,
        request.max_stdout,
        request.max_stderr,
        request.session,
        &[],
        None,
        request.output,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_bash_with_environment<'call>(
    context: &'call crate::SessionContext,
    workspace: &'call Path,
    command: &'call str,
    hook_command: Option<&'call str>,
    timeout: Duration,
    max_stdout: usize,
    max_stderr: usize,
    session: Option<&'call crate::SessionEnvironment>,
    environment: &'call [(OsString, OsString)],
    descendants: Option<&'call nanocode_sync::Atom<Vec<Arc<process::Workload>>>>,
    output: Option<&'call dyn OutputSink>,
) -> std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<ForegroundOutput, String>> + Send + 'call>,
> {
    Box::pin(async move {
        let tracked = session.is_some_and(|session| {
            session.origin().is_some() && context.foreground(session.session_id()).is_some()
        });
        if let Err(reason) =
            super::command_policy::check(context, hook_command.unwrap_or(command), workspace).await
        {
            if tracked && let Some(output) = output {
                output.refused();
            }
            return Err(reason);
        }
        let mark = format!(
            "{}-{}",
            std::process::id(),
            COMMANDS.fetch_add(1, Ordering::Relaxed)
        );
        let overrides: Vec<_> = environment
            .iter()
            .cloned()
            .chain(
                session
                    .map(crate::SessionEnvironment::os_variables)
                    .unwrap_or_default(),
            )
            .chain([(OsString::from(MARK_VARIABLE), OsString::from(&mark))])
            .collect();
        super::force_prepare(context);
        let (mut environment, secrets) = process::sanitized_environment(context, &overrides, &[]);
        let bash = OsString::from(selection::default_shell_path());
        if !environment.iter().any(|(name, _)| name == "SHELL") {
            environment.push((OsString::from("SHELL"), bash.clone()));
        }
        environment.push((OsString::from("PSH_NAME"), bash));
        let shell = context
            .chosen_shell()
            .ok_or("session has no absolute SHELL configured")?;
        #[cfg(unix)]
        let warm = if matches!(context.shell, crate::SessionShell::Bundled(_)) {
            match super::embedded::spawn(
                command,
                workspace,
                &environment,
                false,
                super::embedded::Streams::Apart,
            ) {
                Some(spawned) => Some(spawned),
                None => super::warm::spawn(command, workspace, &shell, false, &environment).await,
            }
        } else {
            None
        };
        #[cfg(not(unix))]
        let warm = None;
        let mut spawned = match warm {
            Some(spawned) => spawned,
            None => process::spawn(command, workspace, &shell, false, false, &environment)
                .map_err(|error| error.to_string())?,
        };
        let group = spawned.child.group();
        struct Cleanup(process::SharedProcessGroup);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                self.0.terminate_and_disarm();
            }
        }
        let cleanup = Cleanup(spawned.process_group);
        let timeout = context
            .bash_timeout_ms()
            .map_or(timeout, |ms| timeout.min(Duration::from_millis(ms)));
        let workload = Arc::new(process::Workload::new(&spawned.child, Some(timeout)));
        let outcome = nanocode_platform::timeout(timeout, async {
            match spawned.output {
                process::ProcessOutput::Pipes { stdout, stderr } => {
                    let captures = (
                        Capture::new(stdout, max_stdout, &secrets),
                        Capture::new(stderr, max_stderr, &secrets),
                    );
                    collect(
                        context,
                        &mut spawned.child,
                        captures,
                        output,
                        tracked,
                        session.is_none_or(crate::SessionEnvironment::allow_spill),
                    )
                    .await
                }
                #[cfg(unix)]
                process::ProcessOutput::Streams { stdout, stderr } => {
                    let captures = (
                        Capture::new(Some(stdout), max_stdout, &secrets),
                        Capture::new(Some(stderr), max_stderr, &secrets),
                    );
                    collect(
                        context,
                        &mut spawned.child,
                        captures,
                        output,
                        tracked,
                        session.is_none_or(crate::SessionEnvironment::allow_spill),
                    )
                    .await
                }
                _ => Err(std::io::Error::other("foreground execution requires pipes")),
            }
        })
        .await;
        drop(cleanup);
        match outcome {
            Ok(Ok(mut output)) if !spawned.child.timed_out() => {
                if let Some(owners) = descendants
                    && workload.has_descendants()
                {
                    owners.update(|owners| {
                        owners.retain(|owner| owner.has_descendants());
                        owners.push(Arc::clone(&workload));
                    });
                }
                let found = nanocode_platform::spawn_blocking(move || {
                    nanocode_executor::process::survivors(group, (MARK_VARIABLE, &mark))
                })
                .await;
                match found
                    .map_err(|error| error.to_string())
                    .and_then(|found| found.map_err(|error| error.to_string()))
                {
                    Ok(survivors) if survivors.is_empty() => {}
                    Ok(survivors) => noted(&mut output, &survivors, (shell.path(), max_stderr)),
                    Err(error) => {
                        nanocode_trace::debug!(%error, "the processes a command left running were not listed");
                    }
                }
                Ok(output)
            }
            Ok(Err(error)) => Err(error.to_string()),
            Err(_) | Ok(Ok(_)) => {
                let _ = spawned.child.wait().await;
                Err(context
                    .bash_timeout_error(timeout)
                    .unwrap_or_else(|| "Bash command timed out".into()))
            }
        }
    })
}

fn noted(
    output: &mut ForegroundOutput,
    survivors: &[(u32, String)],
    (shell, limit): (&Path, usize),
) {
    let shell = shell.to_string_lossy();
    let mut note = SURVIVORS_NOTE.to_owned();
    let tail = format!("\nand {} more", survivors.len()).len();
    let mut listed = 0;
    for (id, command) in survivors {
        let command = match command.strip_prefix(shell.as_ref()) {
            Some(rest) if rest.is_empty() || rest.starts_with(' ') => SHELL_JOB,
            _ => command,
        };
        let reserved = if listed + 1 == survivors.len() {
            0
        } else {
            tail
        };
        let Some(line) = [format!("\nPID {id} ({command})"), format!("\nPID {id}")]
            .into_iter()
            .find(|line| note.len() + line.len() + reserved <= limit)
        else {
            break;
        };
        note.push_str(&line);
        listed += 1;
    }
    if listed < survivors.len() {
        note.push_str(&format!("\nand {} more", survivors.len() - listed));
    }
    let room = limit.saturating_sub(note.len() + 1);
    if output.stderr.len() > room {
        output
            .stderr
            .truncate(output.stderr.floor_char_boundary(room));
        output.truncated = true;
    }
    if !output.stderr.is_empty() && !output.stderr.ends_with('\n') {
        output.stderr.push('\n');
    }
    output.stderr.push_str(&note);
}

async fn collect<O: Pipe, E: Pipe>(
    context: &crate::SessionContext,
    child: &mut process::ProcessChild,
    (mut stdout, mut stderr): (Capture<O>, Capture<E>),
    output: Option<&dyn OutputSink>,
    tracked: bool,
    allow_spill: bool,
) -> std::io::Result<ForegroundOutput> {
    let mut spill = context
        .settings
        .tool_output_max_chars
        .map(|limit| Preview::head(limit, context.temp_dir(), allow_spill));
    let mut out = vec![0; crate::output::READ_BUFFER_LENGTH];
    let mut err = vec![0; crate::output::READ_BUFFER_LENGTH];
    let mut code = None;
    let exit_code = loop {
        if let Some(code) = code
            && stdout.pipe.is_none()
            && stderr.pipe.is_none()
        {
            break code;
        }
        nanocode_sync::select! {
            status = child.wait(), if code.is_none() => {
                let status = status?;
                if !tracked { break status; }
                code = Some(status);
            },
            n = stdout.read(&mut out), if stdout.pipe.is_some() => stdout.keep(&out[..n?], output, &mut spill),
            n = stderr.read(&mut err), if stderr.pipe.is_some() => stderr.keep(&err[..n?], output, &mut spill),
        }
    };
    if tracked && !child.exited().settled().await {
        return Err(std::io::Error::other("unconfirmed shell process group"));
    }
    stdout.rest(output, &mut spill)?;
    stderr.rest(output, &mut spill)?;
    let (stdout, truncated) = match spill {
        Some(preview) => preview.finish(output),
        None => (stdout.text, stdout.truncated || stderr.truncated),
    };
    Ok(ForegroundOutput {
        truncated,
        stdout,
        stderr: stderr.text,
        exit_code,
    })
}

trait Pipe: AsyncRead + process::Ready + Unpin + Send + 'static {}

impl<P: AsyncRead + process::Ready + Unpin + Send + 'static> Pipe for P {}

struct Capture<P> {
    pipe: Option<P>,
    text: String,
    decoder: CommandOutput,
    limit: usize,
    truncated: bool,
    _open: crate::output::Open,
}

impl<P: Pipe> Capture<P> {
    fn new(pipe: Option<P>, limit: usize, secrets: &nanocode_process_contracts::Redactor) -> Self {
        Self {
            _open: pipe
                .as_ref()
                .map_or_else(crate::output::Open::none, process::Ready::open),
            pipe,
            text: String::new(),
            decoder: CommandOutput::new(secrets, false),
            limit,
            truncated: false,
        }
    }

    fn keep(&mut self, chunk: &[u8], output: Option<&dyn OutputSink>, spill: &mut Option<Preview>) {
        if chunk.is_empty() {
            self.pipe = None;
        }
        let text = self.decoder.chunk(chunk, output);
        if let Some(spill) = spill {
            spill.write(text);
        } else if !self.truncated {
            let keep = text
                .floor_char_boundary(self.limit.saturating_sub(self.text.len()).min(text.len()));
            self.text.push_str(&text[..keep]);
            self.truncated = keep < text.len();
        }
    }

    async fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        self.pipe.as_mut().expect("open pipe").read(bytes).await
    }

    fn rest(
        &mut self,
        output: Option<&dyn OutputSink>,
        spill: &mut Option<Preview>,
    ) -> std::io::Result<()> {
        let mut buffer = vec![0_u8; crate::output::READ_BUFFER_LENGTH];
        while let Some(mut pipe) = self.pipe.take() {
            match pipe.ready(&mut buffer)? {
                None => {
                    self.keep(&[], output, spill);
                    let open = pipe.open();
                    drop(nanocode_platform::spawn_task(crate::output::discard(
                        pipe, open,
                    )));
                }
                Some(0) => self.keep(&[], output, spill),
                Some(read) => {
                    self.keep(&buffer[..read], output, spill);
                    self.pipe = Some(pipe);
                }
            }
        }
        Ok(())
    }
}
