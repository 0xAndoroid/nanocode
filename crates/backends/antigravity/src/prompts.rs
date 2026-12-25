use std::path::Path;

pub const SYSTEM: &str = include_str!("../prompts/system.md");
pub const SKILLS: &str = include_str!("../prompts/skills.md");
pub const MESSAGING: &str = include_str!("../prompts/messaging.md");
pub const SLASH_COMMANDS: &str = include_str!("../prompts/slash_commands.md");
pub const SEARCH: &str = include_str!("../prompts/search_web.md");
const LOGS: &str = "<appDataDir>/brain/<conversation-id>/.system_generated/logs";
pub const COMPACTION: &str = include_str!("../prompts/compaction.md");

pub struct Environment<'a> {
    pub os: &'a str,
    pub workspace: &'a Path,
    pub skills: &'a [(String, String, String)],
    pub messaging: bool,
    pub slash_commands: bool,
}

#[derive(Clone)]
pub(crate) enum Layout {
    Exact,
    Around { before: String, after: String },
}

impl Layout {
    pub(crate) fn render(&self, instructions: Option<&str>) -> String {
        let text = instructions.unwrap_or_default();
        match self {
            Self::Exact => text.to_owned(),
            Self::Around { before, after } if text.trim().is_empty() => format!("{before}{after}"),
            Self::Around { before, after } => format!("{before}\n{text}{after}"),
        }
    }
}

pub(crate) fn relocate(system: &mut String, prior: &str, workspace: &str) {
    let location =
        |path: &str| format!("Active Workspaces:\n- {path}\nCommand Working Directory: {path}\n");
    if let Some((before, after)) = system.split_once(&location(prior)) {
        *system = format!("{before}{}{after}", location(workspace));
    }
}

pub fn system(environment: &Environment<'_>) -> String {
    assert!(!environment.os.is_empty());
    assert!(!environment.workspace.as_os_str().is_empty());
    let skills = match environment.skills.is_empty() {
        true => String::new(),
        false => SKILLS.replace(
            "{{skill_list}}",
            &environment
                .skills
                .iter()
                .map(|(name, path, description)| format!("- {name} ({path}): {description}"))
                .collect::<Vec<_>>()
                .join("\n"),
        ),
    };
    let messaging = match environment.messaging {
        true => MESSAGING,
        false => "",
    };
    let slash_commands = match environment.slash_commands {
        true => SLASH_COMMANDS,
        false => "",
    };
    SYSTEM
        .replace("{{slash_commands}}", slash_commands)
        .replace("{{messaging}}", messaging)
        .replace("{{skills}}", &skills)
        .replace("{{os}}", environment.os)
        .replace(
            "{{workspaces}}",
            &format!("- {}", environment.workspace.display()),
        )
        .replace("{{cwd}}", &environment.workspace.display().to_string())
}

pub fn session_information(app_data: &Path, conversation: &str) -> String {
    assert!(!app_data.as_os_str().is_empty());
    assert!(!conversation.is_empty());
    let artifacts = app_data.join("brain").join(conversation);
    format!(
        "<session_information>\nApp Data Directory: {}\nConversation ID: {conversation}\nArtifact Directory Path: {}\n</session_information>",
        app_data.display(),
        artifacts.display()
    )
}

#[cfg(not(target_family = "wasm"))]
const USER_RULES_HEAD: &str = concat!(
    "<user_rules>\n",
    "The following are user-defined rules that you MUST ALWAYS FOLLOW WITHOUT ANY EXCEPTION.\n",
);
#[cfg(not(target_family = "wasm"))]
const USER_RULES_TAIL: &str = "</user_rules>";
#[cfg(not(target_family = "wasm"))]
const RULE_GLOBAL_OPEN: &str = "<RULE[user_global]>\n";
#[cfg(not(target_family = "wasm"))]
const RULE_GLOBAL_CLOSE: &str = "\n</RULE[user_global]>\n";
#[cfg(not(target_family = "wasm"))]
const RULE_WORKSPACE_OPEN: &str = "<RULE[workspace]>\n";
#[cfg(not(target_family = "wasm"))]
const RULE_WORKSPACE_CLOSE: &str = "\n</RULE[workspace]>\n";

#[cfg(not(target_family = "wasm"))]
pub(crate) fn user_rules(global: Option<&str>, project: Option<&str>) -> Option<String> {
    let global = global
        .map(str::trim_end)
        .filter(|text| !text.trim().is_empty());
    let project = project
        .map(str::trim_end)
        .filter(|text| !text.trim().is_empty())
        .filter(|text| {
            crate::sim::mutated(crate::sim::Mutation::UserRulesDedupeDropped)
                || global != Some(*text)
        });
    if global.is_none() && project.is_none() {
        return None;
    }
    let mut out = String::from(USER_RULES_HEAD);
    if let Some(text) = global {
        out.push_str(RULE_GLOBAL_OPEN);
        out.push_str(text);
        out.push_str(RULE_GLOBAL_CLOSE);
    }
    if let Some(text) = project {
        out.push_str(RULE_WORKSPACE_OPEN);
        out.push_str(text);
        out.push_str(RULE_WORKSPACE_CLOSE);
    }
    out.push_str(USER_RULES_TAIL);
    assert!(out.starts_with(USER_RULES_HEAD));
    assert!(out.ends_with(USER_RULES_TAIL));
    Some(out)
}

const REQUEST_HEAD: &str = "<USER_REQUEST>\n";
const REQUEST_TIME: &str = "\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nThe current local time is: ";
const REQUEST_TAIL: &str = ".\n</ADDITIONAL_METADATA>";
const SETTINGS_HEAD: &str =
    "\n<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to ";
const SETTINGS_TAIL: &str = ". No need to comment on this change if the user doesn't ask about it. If reporting what model you are, please use a human readable name instead of the exact string.\n</USER_SETTINGS_CHANGE>";

pub fn user_request(text: &str, local_time: &str, settings_change: Option<&str>) -> String {
    let mut out = format!("{REQUEST_HEAD}{text}{REQUEST_TIME}{local_time}{REQUEST_TAIL}");
    if let Some(model) = settings_change {
        out.push_str(SETTINGS_HEAD);
        out.push_str(model);
        out.push_str(SETTINGS_TAIL);
    }
    out
}

pub(crate) fn request_text(rendered: &str) -> Option<&str> {
    let (text, _) = rendered
        .strip_prefix(REQUEST_HEAD)?
        .rsplit_once(REQUEST_TIME)?;
    request_parts(text, rendered).map(|_| text)
}

pub(crate) fn request_parts(text: &str, rendered: &str) -> Option<(String, Option<String>)> {
    let rest = rendered
        .strip_prefix(REQUEST_HEAD)?
        .strip_prefix(text)?
        .strip_prefix(REQUEST_TIME)?;
    let end = rest.find(REQUEST_TAIL)?;
    let time = rest.get(..end)?;
    let tail = rest.get(end + REQUEST_TAIL.len()..)?;
    let settings = match tail.is_empty() {
        true => None,
        false => Some(
            tail.strip_prefix(SETTINGS_HEAD)?
                .strip_suffix(SETTINGS_TAIL)?,
        ),
    };
    let parts = (time.to_owned(), settings.map(str::to_owned));
    (user_request(text, &parts.0, parts.1.as_deref()) == rendered).then_some(parts)
}

pub fn context_summary(generated: &str, requests: &[String], summary: &str, logs: bool) -> String {
    let requests = requests
        .iter()
        .enumerate()
        .map(|(index, request)| format!("{}. {request}", index + 1))
        .collect::<Vec<_>>()
        .join("\n");
    let mut out = format!(
        "<CONTEXT_SUMMARY>\nThe following is a summary of the conversation history that has been truncated to fit within the context window:\n\nThis summary was generated at {generated}.\n\n# User Requests\nThe following were the most recent user requests in chronological order:\n{requests}\n\n# Previous Session Summary:\n{summary}\n"
    );
    if !logs {
        out.push_str("</CONTEXT_SUMMARY>");
        return out;
    }
    out.push_str(&format!(
        "\n# Conversation Logs\nStart with the compact transcript; if a step has `truncated_fields`, read only that specific line in `transcript_full.jsonl`:\n- `{}/transcript.jsonl`\n- `{}/transcript_full.jsonl`\n</CONTEXT_SUMMARY>",
        LOGS,
        LOGS
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slash_commands_section_follows_host_capability() {
        let with_slash = system(&Environment {
            os: "linux",
            workspace: Path::new("/tmp/ws"),
            skills: &[],
            messaging: false,
            slash_commands: true,
        });
        assert!(with_slash.contains(&format!(
            "</communication_style>\n{SLASH_COMMANDS}<subagents>"
        )));

        let without_slash = system(&Environment {
            os: "linux",
            workspace: Path::new("/tmp/ws"),
            skills: &[],
            messaging: false,
            slash_commands: false,
        });
        assert!(!without_slash.contains("<slash_commands>"));
        assert!(!without_slash.contains("</slash_commands>"));
        assert!(without_slash.contains("</communication_style>\n<subagents>"));
        assert_eq!(with_slash.replace(SLASH_COMMANDS, ""), without_slash);
    }
}
