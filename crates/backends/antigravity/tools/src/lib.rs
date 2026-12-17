mod engine;
mod files;
mod format;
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
pub use validate::validate;

enum Execution {
    Text(Outcome),
    Media { mime: &'static str, bytes: Vec<u8> },
}

pub const DECLARATIONS: &str = include_str!("tools.jsonl");
pub const READ_FILE_CLAUDE: &str = include_str!("read_file.claude.json");
pub const RUN_COMMAND_FOREGROUND: &str = include_str!("run_command.foreground.json");

pub fn declaration(name: &str) -> Option<&'static str> {
    DECLARATIONS.lines().find(|line| {
        line.strip_prefix("{\"name\":\"")
            .and_then(|rest| rest.split_once('"'))
            .is_some_and(|(found, _)| found == name)
    })
}

pub fn session_declaration(name: &str, commands: &ShellCommands) -> Option<&'static str> {
    match (name, commands) {
        ("run_command", ShellCommands::Foreground { .. }) => Some(RUN_COMMAND_FOREGROUND),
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
