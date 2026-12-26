use std::{
    io::{self, Write},
    process::ExitCode,
    sync::Arc,
    time::Duration,
};

use nanocode_process::{ForegroundCommand, ShellSessions, run_bash};
use nanocode_process_contracts::ExecCommand;

use crate::memory::Heap;

const LINE: usize = 1 << 20;
const PREVIEW: usize = 30_000;

fn shell(settings: nanocode_home::SessionSettings) -> Arc<nanocode_home::SessionContext> {
    Arc::new(nanocode_home::SessionContext::new(
        std::env::temp_dir(),
        settings,
        vec![("SHELL".into(), "/bin/bash".into())],
        nanocode_home::SessionShell::System("/bin/bash".into()),
        Some(Arc::new(|_, _| Ok(()))),
    ))
}

async fn check(mutation: Option<&str>) -> io::Result<Vec<&'static str>> {
    let dir = std::env::temp_dir();
    let context = shell(nanocode_home::SessionSettings {
        disable_background_tasks_tool: Some(true),
        ..Default::default()
    });
    let sessions = ShellSessions::with_environment(Arc::clone(&context), Arc::default());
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
        &context,
        ForegroundCommand {
            workspace: &dir,
            command: &format!("printf '%{LINE}s' x"),
            timeout: Duration::from_secs(10),
            max_stdout: limit,
            max_stderr: PREVIEW,
            session: None,
            output: None,
        },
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
    if !foreground_bash(mutation, Arc::clone(&context)).await? {
        failures.push("background_stripped");
    }
    if !timeout_cap(mutation).await? {
        failures.push("timeout_cap");
    }
    Ok(failures)
}

async fn timeout_cap(mutation: Option<&str>) -> io::Result<bool> {
    let dir = std::env::temp_dir();
    let session = shell(nanocode_home::SessionSettings {
        disable_background_tasks_tool: Some(true),
        tool_timeout_max_ms: Some(10_000),
        tool_output_max_chars: (mutation != Some("timeout_cap")).then_some(2),
        ..Default::default()
    });
    let tools = nanocode::claude::hand_tools(dir.clone(), Arc::clone(&session))
        .map_err(io::Error::other)?;
    let runtime =
        nanocode_tool_host::runtime::ToolRuntime::new_with_tools(dir, Vec::new(), &tools, session);
    let context = nanocode_tool_host::ToolContext::new("", "session", "cell/code-2", &[], PREVIEW);
    let input = serde_json::json!({"command": "printf 'é🌎z'; exec sleep 30", "timeout": 1500});
    let output = runtime.execute_nested_tool("Bash", input, context).await;
    runtime.control().cancel().await;
    let result = output.structured_result();
    let Some(path) = result["output_file"].as_str() else {
        return Ok(false);
    };
    let saved = nanocode_executor::fs::read_to_string(path).await?;
    nanocode_executor::fs::remove_file(path).await?;
    Ok(result["stdout"]
        .as_str()
        .is_some_and(|text| text.contains("timed out") && text.ends_with("\né🌎"))
        && result["truncated"] == true
        && result["output_bytes"] == saved.len()
        && saved == "é🌎z")
}

async fn foreground_bash(
    mutation: Option<&str>,
    session_context: Arc<nanocode_home::SessionContext>,
) -> io::Result<bool> {
    let dir = std::env::temp_dir();
    let tools = nanocode::claude::hand_tools(dir.clone(), Arc::clone(&session_context))
        .map_err(io::Error::other)?;
    let runtime = nanocode_tool_host::runtime::ToolRuntime::new_with_tools(
        dir,
        Vec::new(),
        &tools,
        session_context,
    );
    let offered = runtime.registered_code_mode_definitions();
    let bash = offered
        .iter()
        .find(|spec| spec.name() == "Bash")
        .ok_or_else(|| io::Error::other("no Bash on the hand"))?;
    let mut input = serde_json::json!({"command": "true"});
    if mutation != Some("background_stripped") {
        input["run_in_background"] = true.into();
    }
    let context = nanocode_tool_host::ToolContext::new("", "session", "cell/code-1", &[], PREVIEW);
    let output = runtime.execute_nested_tool("Bash", input, context).await;
    runtime.control().cancel().await;
    Ok(!output.success
        && output.structured_result().to_string().contains("disabled")
        && !bash.description().contains("run_in_background")
        && bash.parameters().is_some_and(|schema| {
            schema.as_value()["properties"]
                .get("run_in_background")
                .is_none()
        }))
}

pub fn run(args: &[String]) -> ExitCode {
    let mutation = args
        .windows(2)
        .find(|pair| pair[0] == "--mutation")
        .map(|pair| pair[1].as_str());
    Heap::start();
    match nanocode_executor::Runtime::new().and_then(|runtime| runtime.block_on(check(mutation))) {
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
