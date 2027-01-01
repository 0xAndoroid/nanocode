use crate::path::resolve_workspace_path;
use serde_json::Value;
use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const DEFAULT_MAX_OUTPUT_CHARS: usize = 10_000;
const TOP_K_EXTENSIONS: usize = 3;
const MAX_DIR_DEPTH: usize = 4;

pub async fn run(workspace: &Path, args: &Value) -> Result<String, String> {
    let target = args
        .get("target_directory")
        .and_then(Value::as_str)
        .unwrap_or(".");
    let resolved = resolve_workspace_path(workspace, target);
    let metadata = std::fs::metadata(&resolved)
        .map_err(|_| format!("Directory not found: {}", resolved.display()))?;
    if !metadata.is_dir() {
        return Err(format!("Path is not a directory: {}", resolved.display()));
    }
    let ignored = load_root_gitignore(workspace);
    Ok(render_bfs_tree(
        &resolved,
        &ignored,
        DEFAULT_MAX_OUTPUT_CHARS,
    ))
}

fn load_root_gitignore(workspace: &Path) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(workspace.join(".gitignore")) else {
        return Vec::new();
    };
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#') && !line.starts_with('!'))
        .map(|line| line.trim_end_matches('/').to_owned())
        .collect()
}

fn is_ignored(name: &str, ignored: &[String]) -> bool {
    if name.starts_with('.') {
        return true;
    }
    ignored.iter().any(|pattern| {
        if let Some(suffix) = pattern.strip_prefix('*') {
            name.ends_with(suffix)
        } else {
            pattern == name
        }
    })
}

fn render_bfs_tree(root: &Path, ignored: &[String], budget: usize) -> String {
    let mut output = format!("{}/\n", root.display());
    let mut queue: VecDeque<(PathBuf, usize)> = VecDeque::new();
    queue.push_back((root.to_path_buf(), 0));
    let mut truncated = false;

    while let Some((dir, depth)) = queue.pop_front() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut children: Vec<(String, PathBuf, bool)> = entries
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name().to_str()?.to_owned();
                if is_ignored(&name, ignored) {
                    return None;
                }
                let path = entry.path();
                let is_dir = entry.file_type().ok().is_some_and(|ft| ft.is_dir());
                Some((name, path, is_dir))
            })
            .collect();
        children.sort_by(|left, right| right.2.cmp(&left.2).then_with(|| left.0.cmp(&right.0)));

        let indent = "  ".repeat(depth + 1);
        for (name, path, is_dir) in children {
            let line = if is_dir {
                if depth + 1 >= MAX_DIR_DEPTH {
                    format!("{indent}{name}/ ({})\n", summarize_dir(&path, ignored))
                } else {
                    queue.push_back((path, depth + 1));
                    format!("{indent}{name}/\n")
                }
            } else {
                format!("{indent}{name}\n")
            };
            if output.len() + line.len() > budget {
                truncated = true;
                break;
            }
            output.push_str(&line);
        }
        if truncated {
            break;
        }
    }

    if truncated {
        output.push_str(
            "    ...\n\nNote: this directory is too large to list fully. Try list_dir on a narrower path, or use grep / run_terminal_command.",
        );
    }
    output
}

fn summarize_dir(dir: &Path, ignored: &[String]) -> String {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return "unreadable".to_owned();
    };
    let mut files = 0_u64;
    let mut dirs = 0_u64;
    let mut extensions: BTreeMap<String, u64> = BTreeMap::new();
    for entry in entries.filter_map(Result::ok) {
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if is_ignored(&name, ignored) {
            continue;
        }
        if entry.file_type().ok().is_some_and(|ft| ft.is_dir()) {
            dirs += 1;
        } else {
            files += 1;
            let ext = entry
                .path()
                .extension()
                .and_then(|ext| ext.to_str())
                .map_or_else(|| "other".to_owned(), |ext| format!(".{ext}"));
            *extensions.entry(ext).or_insert(0) += 1;
        }
    }
    let mut ranked: Vec<(String, u64)> = extensions.into_iter().collect();
    ranked.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    let mut summary = format!("{files} files, {dirs} dirs");
    if !ranked.is_empty() {
        summary.push_str(": ");
        for (index, (ext, count)) in ranked.into_iter().take(TOP_K_EXTENSIONS).enumerate() {
            if index > 0 {
                summary.push_str(", ");
            }
            let _ = write!(&mut summary, "{count} {ext}");
        }
    }
    summary
}
