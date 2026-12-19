//! `nanocode climb` and `/climb`: the `nanoclimb` optimization runner, built into this binary.
//!
//! `nanoclimb` runs `nanocode exec` workers in a loop against one number and keeps the best
//! result. `nanocode climb <arguments>` runs it in this process. `/climb <arguments>` runs that
//! same subcommand of this executable in a transcript cell, as `!command` does: the run is a
//! process of its own, so escape stops it and its workers, and a run that fails cannot take the
//! session with it.

use std::{io, process::ExitCode, time::Duration};

use nanocode_tui::transcript::NoticeLevel;

use crate::app::App;

/// The subcommand of this executable that the library's worker shims call back into.
const SUBCOMMAND: &str = "climb";

/// A climb runs until its budget is spent, which can be days.
const TIMEOUT: Duration = Duration::from_secs(14 * 24 * 60 * 60);

const USAGE: &str = "usage: /climb init --keep FILE --eval \"COMMAND\" --min|--max GOAL, then \
/climb run --budget-usd USD; /climb status shows the best result and /climb --help every option";

/// Runs `nanocode climb <arguments>`: `nanoclimb`'s command line, in this process.
pub(crate) fn main() -> ExitCode {
    nanoclimb::embed(SUBCOMMAND);
    let mut stdout = io::stdout();
    let mut stderr = io::stderr();
    match nanoclimb::dispatch(std::env::args().skip(2), &mut stdout, &mut stderr) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("nanocode climb: {error}");
            ExitCode::FAILURE
        }
    }
}

/// The shell command that runs `arguments` as a climb of the executable at `exe`.
fn command_line(exe: &str, arguments: &str) -> String {
    format!("'{}' {SUBCOMMAND} {arguments}", exe.replace('\'', "'\\''"))
}

impl App {
    pub(crate) fn climb(&mut self, arguments: &str) {
        let arguments = arguments.trim();
        if arguments.is_empty() {
            self.notice(NoticeLevel::Info, USAGE);
            return;
        }
        let exe = match std::env::current_exe() {
            Ok(exe) => exe,
            Err(error) => {
                self.notice(
                    NoticeLevel::Error,
                    format!("cannot find this executable to run the climb: {error}"),
                );
                return;
            }
        };
        self.run_shell_titled(
            format!("climb {arguments}"),
            command_line(&exe.to_string_lossy(), arguments),
            TIMEOUT,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::command_line;

    #[test]
    fn the_command_line_quotes_the_executable_and_keeps_the_arguments() {
        assert_eq!(
            command_line("/opt/nano code/it's", "run --budget-usd 5"),
            "'/opt/nano code/it'\\''s' climb run --budget-usd 5"
        );
    }
}
