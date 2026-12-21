use crate::agent::backend::sim;

pub const INSTRUCTIONS_CHANGED: &str = "Updated session context (preserving cached system prefix)";

const SERIALIZES: &str = "a struct of bools, string lists and a unit enum serializes";

#[derive(serde::Serialize)]
struct PinnedSettings<'a> {
    exact_instructions: bool,
    no_subagents: Option<bool>,
    #[serde(skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    hidden_tools: std::collections::BTreeSet<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    python_environment_note: Option<&'a str>,
    disable_background_tasks_tool: Option<bool>,
    web_fetch_command: Option<&'a [String]>,
    web_search_command: Option<&'a [String]>,
    load_project_instructions: Option<bool>,
    load_user_settings: Option<bool>,
    python_only: Option<bool>,
    shell_commands: nanocode_home::ShellCommands,
}

#[must_use]
pub fn pinned_settings(settings: &nanocode_home::SessionSettings) -> Option<String> {
    settings.overrides_prefix().then(|| {
        let pinned = PinnedSettings {
            exact_instructions: settings.exact_instructions,
            no_subagents: settings.no_subagents,
            hidden_tools: settings.hidden_tools.iter().map(String::as_str).collect(),
            python_environment_note: settings.python_environment_note(),
            disable_background_tasks_tool: settings.disable_background_tasks_tool,
            web_fetch_command: settings.web_fetch_command.as_deref(),
            web_search_command: settings.web_search_command.as_deref(),
            load_project_instructions: settings.load_project_instructions,
            load_user_settings: settings.load_user_settings,
            python_only: settings.python_only,
            shell_commands: settings.shell_commands,
        };
        if sim::mutated(sim::Mutation::FingerprintMapOrder) {
            let value = serde_json::to_value(&pinned).expect(SERIALIZES);
            let sorted = value
                .as_object()
                .into_iter()
                .flatten()
                .collect::<std::collections::BTreeMap<_, _>>();
            return serde_json::to_string(&sorted).expect(SERIALIZES);
        }
        serde_json::to_string(&pinned).expect(SERIALIZES)
    })
}

#[must_use]
pub fn settings_repin(pinned: Option<&str>, live: Option<&str>) -> bool {
    if sim::mutated(sim::Mutation::RepinWithoutSettings) {
        return pinned != live;
    }
    live.is_some_and(|live| pinned != Some(live))
}

#[must_use]
pub fn instructions_changed(pinned: &str, live: &str) -> Option<String> {
    if pinned == live {
        return None;
    }
    let pinned = pinned.lines().collect::<Vec<_>>();
    let live = live.lines().collect::<Vec<_>>();
    let head = pinned
        .iter()
        .zip(&live)
        .take_while(|(pinned, live)| pinned == live)
        .count();
    let tail = pinned[head..]
        .iter()
        .rev()
        .zip(live[head..].iter().rev())
        .take_while(|(pinned, live)| pinned == live)
        .count();
    let added = live[head..live.len() - tail].join("\n");
    let removed = pinned[head..pinned.len() - tail].join("\n");
    Some(match (added.trim().is_empty(), removed.trim().is_empty()) {
        (false, true) => format!("{INSTRUCTIONS_CHANGED}:\n{}", added.trim()),
        (false, false) => format!(
            "{INSTRUCTIONS_CHANGED}:\n{}\n\nThis replaces:\n{}",
            added.trim(),
            removed.trim()
        ),
        (true, false) => format!(
            "{INSTRUCTIONS_CHANGED}; these lines no longer apply:\n{}",
            removed.trim()
        ),
        (true, true) => format!("{INSTRUCTIONS_CHANGED}."),
    })
}
