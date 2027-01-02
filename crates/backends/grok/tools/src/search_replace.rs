use crate::path::{lenient_bool, resolve_workspace_path};
use nanocode_process_contracts::FileHost;
use nanocode_sync::Atom;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::{Component, Path};

const MAX_PATH_COMPONENT_BYTES: usize = 255;
const MAX_HINT_LINE_CHARS: usize = 120;

pub async fn run(
    files: &dyn FileHost,
    workspace: &Path,
    edited_paths: &Atom<BTreeSet<String>>,
    args: &Value,
) -> Result<String, String> {
    let file_path = args
        .get("file_path")
        .and_then(Value::as_str)
        .ok_or_else(|| "search_replace requires file_path".to_owned())?;
    let old_string = args
        .get("old_string")
        .and_then(Value::as_str)
        .ok_or_else(|| "search_replace requires old_string".to_owned())?;
    let new_string = args
        .get("new_string")
        .and_then(Value::as_str)
        .ok_or_else(|| "search_replace requires new_string".to_owned())?;
    let replace_all = lenient_bool(args.get("replace_all")).unwrap_or(false);

    if old_string == new_string {
        return Err("old_string and new_string must be different".to_owned());
    }
    let resolved = resolve_workspace_path(workspace, file_path);
    validate_path_components(&resolved)?;

    if old_string.is_empty() {
        files.write(&resolved, new_string).await?;
        record_edited(edited_paths, &resolved);
        return Ok(format!("Successfully wrote {}", resolved.display()));
    }

    let Some(current) = files.read(&resolved).await? else {
        return Err(format!("File not found: {}", resolved.display()));
    };
    let had_crlf = current.contains("\r\n");
    let normalized_current = if had_crlf {
        current.replace("\r\n", "\n")
    } else {
        current
    };
    let normalized_old = old_string.replace("\r\n", "\n");
    let normalized_new = new_string.replace("\r\n", "\n");
    if normalized_old == normalized_new {
        return Err("old_string and new_string must be different".to_owned());
    }

    let matches = normalized_current.matches(&normalized_old).count();
    if matches == 0 {
        if let Some((line_no, snippet)) = closest_line_hint(&normalized_current, &normalized_old) {
            return Err(format!(
                "old_string not found in {}. Closest match near line {line_no}: `{snippet}`. Re-read the file to verify its current contents.",
                resolved.display()
            ));
        }
        return Err(format!(
            "old_string not found in {}. Re-read the file to verify its current contents.",
            resolved.display()
        ));
    }
    if matches > 1 && !replace_all {
        return Err(format!(
            "old_string matched {matches} occurrences in {}; provide more surrounding context or set replace_all=true",
            resolved.display()
        ));
    }

    let updated = if replace_all {
        normalized_current.replace(&normalized_old, &normalized_new)
    } else {
        normalized_current.replacen(&normalized_old, &normalized_new, 1)
    };
    let final_content = if had_crlf {
        updated.replace('\n', "\r\n")
    } else {
        updated
    };
    files.write(&resolved, &final_content).await?;
    record_edited(edited_paths, &resolved);
    let count = if replace_all { matches } else { 1 };
    Ok(format!(
        "Successfully replaced {count} occurrence(s) in {}",
        resolved.display()
    ))
}

fn validate_path_components(path: &Path) -> Result<(), String> {
    for component in path.components() {
        if let Component::Normal(segment) = component {
            let len = segment.as_encoded_bytes().len();
            if len > MAX_PATH_COMPONENT_BYTES {
                return Err(format!(
                    "Path component exceeds {MAX_PATH_COMPONENT_BYTES} bytes ({len} bytes): {}",
                    segment.to_string_lossy()
                ));
            }
        }
    }
    Ok(())
}

fn closest_line_hint(content: &str, old_string: &str) -> Option<(usize, String)> {
    let needle = old_string
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())?;
    let mut best: Option<(usize, &str, usize)> = None;
    for (index, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let score = line_similarity_score(needle, trimmed);
        if score == 0 {
            continue;
        }
        if best.is_none_or(|(_, _, prev)| score > prev) {
            best = Some((index + 1, trimmed, score));
        }
    }
    let (line_no, snippet, score) = best?;
    if score < 40 {
        return None;
    }
    let clipped = if snippet.chars().count() > MAX_HINT_LINE_CHARS {
        let prefix: String = snippet.chars().take(MAX_HINT_LINE_CHARS).collect();
        format!("{prefix}...")
    } else {
        snippet.to_owned()
    };
    Some((line_no, clipped))
}

fn line_similarity_score(needle: &str, candidate: &str) -> usize {
    if needle == candidate {
        return 100;
    }
    if candidate.contains(needle) || needle.contains(candidate) {
        let shorter = needle.len().min(candidate.len());
        let longer = needle.len().max(candidate.len()).max(1);
        return 60 + (shorter * 35) / longer;
    }
    let needle_bytes = needle.as_bytes();
    let cand_bytes = candidate.as_bytes();
    if needle_bytes.len() < 2 || cand_bytes.len() < 2 {
        return 0;
    }
    let mut matched = 0_usize;
    let total = (needle_bytes.len() - 1) + (cand_bytes.len() - 1);
    for pair in needle_bytes.windows(2) {
        if cand_bytes.windows(2).any(|other| other == pair) {
            matched += 1;
        }
    }
    (matched * 200) / total.max(1)
}

fn record_edited(edited_paths: &Atom<BTreeSet<String>>, path: &Path) {
    let display = path.display().to_string();
    edited_paths.update(|set| {
        set.insert(display.clone());
    });
}
