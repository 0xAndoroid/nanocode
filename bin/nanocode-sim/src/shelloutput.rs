use std::{
    io::{self, Write},
    process::ExitCode,
    sync::Arc,
    time::Duration,
};

use nanocode_process::{SessionScope, ShellSessions, run_bash};
use nanocode_process_contracts::ExecCommand;

use crate::memory::Heap;

const LINE: usize = 1 << 20;
const PREVIEW: usize = 30_000;

async fn check(mutation: Option<&str>) -> io::Result<Vec<&'static str>> {
    let dir = std::env::temp_dir();
    let sessions = ShellSessions::with_environment(Arc::default());
    let command = ExecCommand::new(
        r"printf 'waiting\r\033[32mName: \033[0m'; read -r answer".into(),
        None,
        None,
        Some(false),
        true,
        Some(1500),
        None,
    )
    .with_task("prompt".into());
    let mut prompt = sessions.execute(command, &dir).await;
    sessions.terminate_all().await;
    if prompt.session_id.is_none() {
        return Err(io::Error::other(format!(
            "prompt did not yield: {:?}",
            prompt.error
        )));
    }
    if mutation == Some("hide_prompt") {
        prompt.output.clear();
    }
    let mut failures = Vec::new();
    if prompt.output != "Name: " {
        failures.push("hide_prompt");
    }

    let limit = if mutation == Some("hold_line") {
        LINE
    } else {
        PREVIEW
    };
    let start = Heap::reset_peak();
    let output = run_bash(
        &dir,
        &format!("printf '%{LINE}s' x"),
        Duration::from_secs(10),
        limit,
        PREVIEW,
        None,
        None,
    )
    .await
    .map_err(io::Error::other)?;
    let peak = Heap::count().peak.saturating_sub(start);
    if output.exit_code != 0 || output.stdout.len() != limit {
        return Err(io::Error::other("long line was not captured"));
    }
    if peak >= LINE {
        failures.push("hold_line");
    }
    writeln!(
        io::stderr(),
        "task prompt={:?}, {LINE} bytes without LF: peak growth {peak} bytes",
        prompt.output
    )?;
    Ok(failures)
}

pub fn run(args: &[String]) -> ExitCode {
    let mutation = args
        .windows(2)
        .find(|pair| pair[0] == "--mutation")
        .map(|pair| pair[1].as_str());
    Heap::start();
    let scope = Arc::new(SessionScope {
        settings: Arc::default(),
        nanocode_home: std::env::temp_dir(),
        environment: vec![("SHELL".into(), "/bin/bash".into())],
        pass_env: Vec::new(),
        pyrepl_bin: None,
        pre_tool_hook: Some(Arc::new(|_, _| Ok(()))),
    });
    match nanocode_executor::Runtime::new()
        .and_then(|runtime| runtime.block_on(scope.run(check(mutation))))
    {
        Ok(failures) if failures.as_slice() == mutation.as_slice() => {
            if let Some(name) = mutation {
                let _ = writeln!(io::stdout(), "MUTATION {name} caught by 1 seeds");
            } else {
                let _ = writeln!(
                    io::stdout(),
                    "RESULT scenario=shell_output passed=1 failed=0"
                );
            }
            ExitCode::SUCCESS
        }
        result => {
            let _ = writeln!(
                io::stderr(),
                "FAIL shell_output: expected {mutation:?}, got {result:?}"
            );
            ExitCode::FAILURE
        }
    }
}
