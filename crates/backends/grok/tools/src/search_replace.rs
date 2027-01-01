use crate::path::{lenient_bool, resolve_workspace_path};
use nanocode_process_contracts::FileHost;
use nanocode_sync::Atom;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;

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

    if old_string.is_empty() {
        files.write(&resolved, new_string).await?;
        record_edited(edited_paths, &resolved);
        return Ok(format!("Successfully wrote {}", resolved.display()));
    }

    let Some(current) = files.read(&resolved).await? else {
        return Err(format!("File not found: {}", resolved.display()));
    };
    let matches = current.matches(old_string).count();
    if matches == 0 {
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
        current.replace(old_string, new_string)
    } else {
        current.replacen(old_string, new_string, 1)
    };
    files.write(&resolved, &updated).await?;
    record_edited(edited_paths, &resolved);
    let count = if replace_all { matches } else { 1 };
    Ok(format!(
        "Successfully replaced {count} occurrence(s) in {}",
        resolved.display()
    ))
}

fn record_edited(edited_paths: &Atom<BTreeSet<String>>, path: &Path) {
    let display = path.display().to_string();
    edited_paths.update(|set| {
        set.insert(display.clone());
    });
}
