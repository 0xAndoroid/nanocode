pub const INSTRUCTIONS_CHANGED: &str = "Updated session context (preserving cached system prefix)";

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
