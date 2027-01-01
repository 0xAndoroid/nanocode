use crate::path::resolve_workspace_path;
use nanocode_process_contracts::{
    ExecCommand, FileHost, OutputUnit, SessionEnvironment, ShellExecutor, WriteStdin,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const DEFAULT_MAX_OUTPUT_CHARS: usize = 10_000;
const TOP_K_EXTENSIONS: usize = 3;
const MAX_DIR_DEPTH: usize = 4;
const LIST_TIMEOUT_MS: u64 = 15_000;
const POLL_WINDOW_MS: u64 = 5_000;

pub async fn run(
    shell: &dyn ShellExecutor,
    files: &dyn FileHost,
    workspace: &Path,
    environment: Option<&SessionEnvironment>,
    args: &Value,
) -> Result<String, String> {
    let target = args
        .get("target_directory")
        .and_then(Value::as_str)
        .unwrap_or(".");
    let resolved = resolve_workspace_path(workspace, target);
    let ignored = load_root_gitignore(files, workspace).await;
    let command = build_find_command(&resolved, &ignored);
    let caller = environment
        .map(SessionEnvironment::session_id)
        .unwrap_or("grok");
    let started = nanocode_platform::now();
    let mut request = ExecCommand::new(
        command,
        Some(workspace.to_string_lossy().into_owned()),
        None,
        Some(false),
        false,
        Some(POLL_WINDOW_MS),
        Some(usize::MAX),
    )
    .with_output_unit(OutputUnit::Chars)
    .from_caller(caller);
    if let Some(env) = environment {
        request = request.with_session(env.clone());
    }
    let mut result = shell.execute(request, workspace).await;
    let mut output = std::mem::take(&mut result.output);
    while result.exit_code.is_none()
        && let Some(session) = result.session_id
    {
        let elapsed_ms =
            u64::try_from(nanocode_platform::elapsed(started).as_millis()).unwrap_or(u64::MAX);
        if elapsed_ms >= LIST_TIMEOUT_MS {
            shell.terminate(session, Some(caller.to_owned())).await;
            return Err("list_dir timed out".to_owned());
        }
        let session = i32::try_from(session).map_err(|error| error.to_string())?;
        let poll = WriteStdin::new(
            session,
            String::new(),
            Some(
                LIST_TIMEOUT_MS
                    .saturating_sub(elapsed_ms)
                    .min(POLL_WINDOW_MS),
            ),
            Some(usize::MAX),
        )
        .with_output_unit(OutputUnit::Chars)
        .from_caller(caller);
        result = shell.write_stdin(poll).await;
        output.push_str(&result.output);
    }
    let trimmed = output.trim();
    if trimmed.contains("__MISSING__") {
        return Err(format!("Directory not found: {}", resolved.display()));
    }
    if trimmed.contains("__NOT_DIR__") {
        return Err(format!("Path is not a directory: {}", resolved.display()));
    }
    if result.exit_code.unwrap_or(0) != 0 && !trimmed.contains("__DIRS__") {
        return Err(format!(
            "Failed to list directory {}: {}",
            resolved.display(),
            trimmed
        ));
    }
    let tree = parse_find_output(&resolved, &output, &ignored);
    Ok(render_bfs_tree(&resolved, &tree, DEFAULT_MAX_OUTPUT_CHARS))
}

async fn load_root_gitignore(files: &dyn FileHost, workspace: &Path) -> Vec<String> {
    let Ok(Some(text)) = files.read(&workspace.join(".gitignore")).await else {
        return Vec::new();
    };
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#') && !line.starts_with('!'))
        .map(|line| line.trim_end_matches('/').to_owned())
        .collect()
}

fn build_find_command(resolved: &Path, ignored: &[String]) -> String {
    let quoted_root = shell_quote(&resolved.display().to_string());
    let mut prune_expr = String::from("-name '.*'");
    let mut seen = BTreeSet::new();
    for pattern in ignored {
        if pattern.is_empty() || pattern.contains('/') || !seen.insert(pattern.as_str()) {
            continue;
        }
        let _ = write!(&mut prune_expr, " -o -name {}", shell_quote(pattern));
    }
    format!(
        "if [ ! -e {quoted_root} ]; then printf '__MISSING__\\n'; exit 1; fi; \
if [ ! -d {quoted_root} ]; then printf '__NOT_DIR__\\n'; exit 1; fi; \
printf '__DIRS__\\n'; \
find {quoted_root} -mindepth 1 \\( {prune_expr} \\) -prune -o -type d -print 2>/dev/null || true; \
printf '__FILES__\\n'; \
find {quoted_root} -mindepth 1 \\( {prune_expr} \\) -prune -o ! -type d -print 2>/dev/null || true"
    )
}

fn shell_quote(text: &str) -> String {
    let mut quoted = String::with_capacity(text.len() + 2);
    quoted.push('\'');
    for ch in text.chars() {
        if ch == '\'' {
            quoted.push_str("'\\''");
        } else {
            quoted.push(ch);
        }
    }
    quoted.push('\'');
    quoted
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

struct DirIndex {
    children: BTreeMap<PathBuf, Vec<(String, PathBuf, bool)>>,
}

fn parse_find_output(root: &Path, output: &str, ignored: &[String]) -> DirIndex {
    let mut children: BTreeMap<PathBuf, Vec<(String, PathBuf, bool)>> = BTreeMap::new();
    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    let mut in_files = false;
    let mut started = false;
    for raw_line in output.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line == "__DIRS__" {
            started = true;
            in_files = false;
            continue;
        }
        if line == "__FILES__" {
            started = true;
            in_files = true;
            continue;
        }
        if !started || line.is_empty() {
            continue;
        }
        let path = PathBuf::from(line);
        if path == root {
            continue;
        }
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let mut ignored_any = false;
        for component in rel.components() {
            let name = component.as_os_str().to_string_lossy();
            if is_ignored(&name, ignored) {
                ignored_any = true;
                break;
            }
        }
        if ignored_any {
            continue;
        }
        let Some(parent) = path.parent().map(Path::to_path_buf) else {
            continue;
        };
        let Some(name) = path.file_name().and_then(|value| value.to_str()) else {
            continue;
        };
        if !seen.insert(path.clone()) {
            continue;
        }
        let is_dir = !in_files;
        children
            .entry(parent)
            .or_default()
            .push((name.to_owned(), path, is_dir));
    }
    for entries in children.values_mut() {
        entries.sort_by(|left, right| right.2.cmp(&left.2).then_with(|| left.0.cmp(&right.0)));
    }
    DirIndex { children }
}

struct TreeNode {
    line: String,
    path: PathBuf,
    depth: usize,
    is_dir: bool,
    expanded: bool,
    children: Vec<usize>,
}

fn render_bfs_tree(root: &Path, index: &DirIndex, budget: usize) -> String {
    let header = format!("{}/\n", root.display());
    let mut nodes = vec![TreeNode {
        line: header.clone(),
        path: root.to_path_buf(),
        depth: 0,
        is_dir: true,
        expanded: false,
        children: Vec::new(),
    }];
    let mut used = header.len();
    let mut queue: VecDeque<usize> = VecDeque::new();
    queue.push_back(0);
    let mut truncated = false;

    while let Some(node_idx) = queue.pop_front() {
        let dir = nodes[node_idx].path.clone();
        let depth = nodes[node_idx].depth;
        let children = index.children.get(&dir).cloned().unwrap_or_default();

        let indent = "  ".repeat(depth + 1);
        let mut child_indices = Vec::with_capacity(children.len());
        for (name, path, is_dir) in children {
            let line = if is_dir {
                if depth + 1 >= MAX_DIR_DEPTH {
                    format!("{indent}- {name}/ {}\n", summarize_dir(&path, index))
                } else {
                    format!("{indent}- {name}/\n")
                }
            } else {
                format!("{indent}- {name}\n")
            };
            if used + line.len() > budget {
                truncated = true;
                break;
            }
            used += line.len();
            let idx = nodes.len();
            let can_expand = is_dir && depth + 1 < MAX_DIR_DEPTH;
            nodes.push(TreeNode {
                line,
                path,
                depth: depth + 1,
                is_dir,
                expanded: false,
                children: Vec::new(),
            });
            child_indices.push(idx);
            if can_expand {
                queue.push_back(idx);
            }
        }
        nodes[node_idx].expanded = true;
        nodes[node_idx].children = child_indices;
        if truncated {
            break;
        }
    }

    let mut output = String::with_capacity(used + 160);
    let mut stack = vec![0_usize];
    while let Some(idx) = stack.pop() {
        let node = &nodes[idx];
        if idx > 0 && node.is_dir && !node.expanded && node.depth < MAX_DIR_DEPTH {
            let indent = "  ".repeat(node.depth);
            let name = node
                .path
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or("");
            let _ = writeln!(
                &mut output,
                "{indent}- {name}/ {}",
                summarize_dir(&node.path, index)
            );
        } else {
            output.push_str(&node.line);
        }
        for &child in node.children.iter().rev() {
            stack.push(child);
        }
    }

    if truncated {
        output.push_str(
            "    ...\n\nNote: this directory is too large to list fully. Try list_dir on a narrower path, or use grep / run_terminal_command.",
        );
    }
    output
}

fn summarize_dir(dir: &Path, index: &DirIndex) -> String {
    let mut queue = VecDeque::new();
    queue.push_back(dir.to_path_buf());
    let mut files = 0_u64;
    let mut extensions: BTreeMap<String, u64> = BTreeMap::new();

    while let Some(current) = queue.pop_front() {
        let Some(entries) = index.children.get(&current) else {
            continue;
        };
        for (_, path, is_dir) in entries {
            if *is_dir {
                queue.push_back(path.clone());
            } else {
                files += 1;
                let ext = path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .map_or_else(|| "other".to_owned(), |ext| format!("*.{ext}"));
                *extensions.entry(ext).or_insert(0) += 1;
            }
        }
    }

    let mut ranked: Vec<(String, u64)> = extensions.into_iter().collect();
    ranked.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    let mut summary = format!("[{files} files in subtree");
    if !ranked.is_empty() {
        summary.push_str(": ");
        for (index, (ext, count)) in ranked.into_iter().take(TOP_K_EXTENSIONS).enumerate() {
            if index > 0 {
                summary.push_str(", ");
            }
            let _ = write!(&mut summary, "{count} {ext}");
        }
    }
    summary.push(']');
    summary
}
