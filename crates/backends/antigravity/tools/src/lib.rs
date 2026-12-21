mod engine;
mod files;
mod format;
mod host;
mod schedule;
pub mod sim;
mod validate;

use nanocode_process_contracts::ShellCommands;

pub use engine::{Engine, Outcome, WebSearch, WebSearchFuture};
pub use files::LocalFiles;
pub use format::{
    REMINDER, TRUNCATE_LIMIT, local_timestamp, system_message, timestamp, truncate,
    truncate_output, with_header,
};
pub use host::{HOST_TOOLS, default_tools, host_tools, normalize_schema};
pub use validate::validate;

enum Execution {
    Text(Outcome),
    Media {
        mime: &'static str,
        bytes: std::sync::Arc<[u8]>,
        detail: nanocode_image::ImageDetail,
    },
}

pub const DECLARATIONS: &str = include_str!("tools.jsonl");
pub const READ_FILE_CLAUDE: &str = include_str!("read_file.claude.json");

const BACKGROUND_NOTICE: &str = " Commands that do not finish within the specified wait time \
    continue running in the background as tasks; the system will notify you when they finish, \
    so do not poll their status or set timers to check on them.";

static RUN_COMMAND_FOREGROUND: std::sync::LazyLock<Option<String>> =
    std::sync::LazyLock::new(|| {
        let mut tool: serde_json::Value = serde_json::from_str(declaration("run_command")?).ok()?;
        let description = tool["description"]
            .as_str()?
            .strip_suffix(BACKGROUND_NOTICE)?;
        tool["description"] = description.into();
        let params = &mut tool["parameters"];
        let properties = params["properties"].as_object_mut()?;
        properties.remove("IsDaemon")?;
        properties.remove("WaitMsBeforeAsync")?;
        params["required"]
            .as_array_mut()?
            .retain(|name| name != "WaitMsBeforeAsync");
        Some(tool.to_string())
    });

pub fn declaration(name: &str) -> Option<&'static str> {
    DECLARATIONS.lines().find(|line| {
        line.strip_prefix("{\"name\":\"")
            .and_then(|rest| rest.split_once('"'))
            .is_some_and(|(found, _)| found == name)
    })
}

pub fn session_declaration(name: &str, commands: ShellCommands) -> Option<&'static str> {
    match (name, commands) {
        ("run_command", ShellCommands::Foreground) => RUN_COMMAND_FOREGROUND.as_deref(),
        _ => declaration(name),
    }
}

pub const NAMES: [&str; 8] = [
    "read_file",
    "run_command",
    "manage_task",
    "schedule",
    "write_file",
    "edit_file",
    "search_web",
    "ask_question",
];
