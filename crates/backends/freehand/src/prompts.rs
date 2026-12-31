use nanocode_model_wire::types::PiToolSpec;
use serde_json::json;

pub const SYSTEM_PROMPT: &str = include_str!("prompt.md");

pub const BASH: &str = "bash";

pub const BASH_DESCRIPTION: &str = "Run a bash command (bash -lc) as the current user in the workdir from config.json. Returns combined stdout+stderr and the exit code; the process group is killed after timeout_s seconds (default from config.json). For a job that should keep running, start it detached and log to a file: nohup CMD > LOG 2>&1 &  then read LOG later.";

pub const BASH_TIMEOUT_SECS: u64 = 120;
pub const BASH_TIMEOUT_SECS_MAX: u64 = 86_400;
pub const TOOL_OUTPUT_MAX_CHARS: usize = 40_000;
pub const TURNS_MAX: u32 = 1_000;
pub const EMPTY_REPLIES_MAX: u32 = 3;

pub(crate) const NO_RESULT: &str =
    "[harness] this tool call has no result: the agent process stopped before it returned";
pub(crate) const INTERRUPTED_RESULT: &str = "[interrupted by the user before this finished]";
pub(crate) const INTERRUPTED_NOTE: &str = "[harness] the user interrupted your previous turn.";
pub(crate) const CUT_OFF_RESULT: &str =
    "the response was cut off before this call was complete; it was not run";

#[must_use]
pub fn system_prompt(
    transcript_path: &str,
    image_part: &str,
    instructions: Option<&str>,
) -> String {
    let prompt = SYSTEM_PROMPT
        .replace("{transcript_path}", transcript_path)
        .replace("{image_part}", image_part);
    match instructions {
        Some(instructions) => format!("{prompt}\n{instructions}"),
        None => prompt,
    }
}

#[must_use]
pub fn bash_spec() -> PiToolSpec {
    PiToolSpec {
        name: BASH.to_owned(),
        description: BASH_DESCRIPTION.to_owned(),
        parameters: json!({
            "type": "object",
            "properties": {
                "command": { "type": "string" },
                "timeout_s": {
                    "type": "integer",
                    "description": "seconds before the command is killed"
                }
            },
            "required": ["command"],
            "additionalProperties": false
        }),
    }
}

pub(crate) fn no_result_note(calls: usize) -> String {
    format!(
        "[harness] {calls} tool call(s) had no result because the agent process stopped before \
         they returned; each got an error result. Re-run them if still needed."
    )
}
