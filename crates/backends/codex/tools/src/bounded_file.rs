use std::path::Path;

use nanocode_io::AsyncReadExt;
use nanocode_tools::ToolOutput;

const INITIAL_READ_CAPACITY_BYTES: u64 = 64 * 1024;

pub(crate) async fn read(
    path: &Path,
    kind: &str,
    limit: u64,
    oversized: fn(&Path, u64, u64) -> ToolOutput,
) -> Result<Vec<u8>, ToolOutput> {
    let missing = |error: std::io::Error| {
        ToolOutput::error(format!(
            "unable to locate {kind} file at `{}`: {error}",
            path.display()
        ))
    };
    let mut file = nanocode_executor::fs::File::open(path)
        .await
        .map_err(missing)?;
    let metadata = file.metadata().await.map_err(missing)?;
    if !metadata.is_file() {
        return Err(ToolOutput::error(format!(
            "{kind} path `{}` is not a file",
            path.display()
        )));
    }
    if metadata.len() > limit {
        return Err(oversized(path, metadata.len(), limit));
    }
    let read_limit = limit.saturating_add(1);
    let initial_capacity =
        usize::try_from(metadata.len().min(INITIAL_READ_CAPACITY_BYTES)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(initial_capacity);
    file.take(read_limit)
        .read_to_end(&mut bytes)
        .await
        .map_err(|error| {
            ToolOutput::error(format!(
                "unable to read {kind} file at `{}`: {error}",
                path.display()
            ))
        })?;
    if bytes.len() as u64 > limit {
        return Err(oversized(path, read_limit, limit));
    }
    Ok(bytes)
}
