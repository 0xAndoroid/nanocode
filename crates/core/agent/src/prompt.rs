use crate::agent::backend::sim;

pub const INSTRUCTIONS_CHANGED: &str = "Updated session context (preserving cached system prefix)";
const SUPERSEDES: &str = "\n\nThis replaces every earlier update of the session context.";
const AS_WRITTEN: &str =
    ": the session context at the start of this conversation applies as it is written.";
const VERSION: &str = "\n\nSession context version: ";

const TOOL_SCHEMA: &str = "python-description:";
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
    let settings = settings.overrides_prefix().then(|| {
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
    });
    Some(format!("{TOOL_SCHEMA}{}", settings.unwrap_or_default()))
}

#[must_use]
pub fn settings_repin(pinned: Option<&str>, live: Option<&str>) -> bool {
    if sim::mutated(sim::Mutation::RepinWithoutSettings) {
        return pinned != live;
    }
    live.is_some_and(|live| {
        if live == TOOL_SCHEMA {
            !pinned.is_some_and(|pin| pin.starts_with(TOOL_SCHEMA))
        } else {
            pinned != Some(live)
        }
    })
}

struct Edit {
    pinned: std::ops::Range<usize>,
    live: std::ops::Range<usize>,
}

fn unique_lines<'a>(
    lines: &[&'a str],
    range: std::ops::Range<usize>,
) -> std::collections::HashMap<&'a str, Option<usize>> {
    let mut unique = std::collections::HashMap::new();
    for at in range {
        unique
            .entry(lines[at])
            .and_modify(|seen| *seen = None)
            .or_insert(Some(at));
    }
    unique
}

fn kept_lines(pinned: &[&str], live: &[&str], edit: &Edit) -> Vec<(usize, usize)> {
    let before = unique_lines(pinned, edit.pinned.clone());
    let after = unique_lines(live, edit.live.clone());
    let common = edit
        .live
        .clone()
        .filter_map(|at| {
            let line = live[at];
            (*after.get(line)?)?;
            Some(((*before.get(line)?)?, at))
        })
        .collect::<Vec<_>>();
    let mut ends = Vec::<usize>::new();
    let mut previous = vec![None; common.len()];
    for (at, (line, _)) in common.iter().enumerate() {
        let length = ends.partition_point(|end| common[*end].0 < *line);
        previous[at] = length.checked_sub(1).map(|shorter| ends[shorter]);
        if length == ends.len() {
            ends.push(at);
        } else {
            ends[length] = at;
        }
    }
    let mut kept = std::iter::successors(ends.last().copied(), |at| previous[*at])
        .map(|at| common[at])
        .collect::<Vec<_>>();
    kept.reverse();
    kept
}

fn edits(pinned: &[&str], live: &[&str]) -> Vec<Edit> {
    let mut found = Vec::new();
    let mut pending = vec![Edit {
        pinned: 0..pinned.len(),
        live: 0..live.len(),
    }];
    while let Some(mut edit) = pending.pop() {
        let head = pinned[edit.pinned.clone()]
            .iter()
            .zip(&live[edit.live.clone()])
            .take_while(|(pinned, live)| pinned == live)
            .count();
        edit.pinned.start += head;
        edit.live.start += head;
        let tail = pinned[edit.pinned.clone()]
            .iter()
            .rev()
            .zip(live[edit.live.clone()].iter().rev())
            .take_while(|(pinned, live)| pinned == live)
            .count();
        edit.pinned.end -= tail;
        edit.live.end -= tail;
        if edit.pinned.is_empty() && edit.live.is_empty() {
            continue;
        }
        let kept = if sim::mutated(sim::Mutation::NoticeSpansEdits) {
            Vec::new()
        } else {
            kept_lines(pinned, live, &edit)
        };
        if kept.is_empty() {
            found.push(edit);
            continue;
        }
        let mut gaps = Vec::with_capacity(kept.len() + 1);
        let (mut before, mut after) = (edit.pinned.start, edit.live.start);
        for (old, new) in kept {
            gaps.push(Edit {
                pinned: before..old,
                live: after..new,
            });
            (before, after) = (old + 1, new + 1);
        }
        gaps.push(Edit {
            pinned: before..edit.pinned.end,
            live: after..edit.live.end,
        });
        pending.extend(gaps.into_iter().rev());
    }
    found
}

fn version(live: &str) -> String {
    let digest = nanocode_digest::blake3(live.as_bytes());
    let digest = digest.as_bytes()[..4]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    format!("{VERSION}{digest}.")
}

fn said(notice: &str) -> &str {
    let said = notice.rsplit_once(VERSION).map_or(notice, |(said, _)| said);
    said.strip_suffix(SUPERSEDES).unwrap_or(said)
}

#[must_use]
pub fn instructions_changed(
    (pinned, live): (&str, &str),
    _text: Option<&str>,
    told: Option<&str>,
) -> Option<String> {
    let version = version(live);
    let change = instructions_change(pinned, live);
    let mut notice = match (change, told) {
        (None, None) => return None,
        (None, Some(told))
            if (told.ends_with(&version)
                && !sim::mutated(sim::Mutation::StandingNoticeWithdrawn))
                || sim::mutated(sim::Mutation::UndoneInstructionsSilent) =>
        {
            return None;
        }
        (None, Some(_)) => format!("{INSTRUCTIONS_CHANGED}{AS_WRITTEN}{SUPERSEDES}"),
        (Some(change), Some(told)) if said(told) == change => return None,
        (Some(change), Some(_)) if !sim::mutated(sim::Mutation::EarlierNoticeStands) => {
            format!("{change}{SUPERSEDES}")
        }
        (Some(change), Some(_) | None) => change,
    };
    notice.push_str(&version);
    Some(notice)
}

fn instructions_change(pinned: &str, live: &str) -> Option<String> {
    if pinned == live {
        return None;
    }
    let pinned = pinned.lines().collect::<Vec<_>>();
    let live = live.lines().collect::<Vec<_>>();
    let sections = edits(&pinned, &live)
        .into_iter()
        .filter_map(|edit| {
            let place = live[..edit.live.start]
                .iter()
                .rfind(|line| line.starts_with('#'))
                .map_or_else(
                    || "Before the first heading".to_owned(),
                    |heading| format!("Under \"{heading}\""),
                );
            let added = live[edit.live].join("\n");
            let removed = pinned[edit.pinned].join("\n");
            match (added.trim().is_empty(), removed.trim().is_empty()) {
                (false, true) => Some(format!("{place}, added:\n{}", added.trim())),
                (false, false) => Some(format!(
                    "{place}:\n{}\n\nThis replaces:\n{}",
                    added.trim(),
                    removed.trim()
                )),
                (true, false) => Some(format!(
                    "{place}, these lines no longer apply:\n{}",
                    removed.trim()
                )),
                (true, true) => None,
            }
        })
        .collect::<Vec<_>>();
    Some(if sections.is_empty() {
        format!("{INSTRUCTIONS_CHANGED}.")
    } else {
        format!("{INSTRUCTIONS_CHANGED}:\n{}", sections.join("\n\n"))
    })
}
