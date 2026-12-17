pub const INSTRUCTIONS_CHANGED: &str = "Updated session context (preserving cached system prefix)";

#[must_use]
pub fn pinned_settings(settings: &nanocode_home::SessionSettings) -> Option<String> {
    settings.overrides_prefix().then(|| {
        serde_json::json!({
            "exact_instructions": settings.exact_instructions,
            "no_subagents": settings.no_subagents,
            "disable_todo_tool": settings.disable_todo_tool,
            "disable_background_tasks_tool": settings.disable_background_tasks_tool,
            "web_fetch_command": settings.web_fetch_command,
            "web_search_command": settings.web_search_command,
            "load_project_instructions": settings.load_project_instructions,
            "load_user_settings": settings.load_user_settings,
            "python_only": settings.python_only,
        })
        .to_string()
    })
}

#[must_use]
pub fn settings_repin(pinned: Option<&str>, live: Option<&str>) -> bool {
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
