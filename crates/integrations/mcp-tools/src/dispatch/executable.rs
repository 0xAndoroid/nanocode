use std::{
    env, fs,
    os::unix::fs::MetadataExt,
    path::PathBuf,
    time::{Duration, SystemTime},
};

use super::{McpServer, McpTransport};
use crate::config::SecretUse;

#[derive(Eq, PartialEq)]
pub(super) struct Executable {
    path: PathBuf,
    size: u64,
    modified: SystemTime,
    identity: (u64, u64),
}

impl Executable {
    fn read(path: PathBuf, metadata: &fs::Metadata) -> std::io::Result<Self> {
        Ok(Self {
            path,
            size: metadata.len(),
            modified: metadata.modified()?,
            identity: (metadata.dev(), metadata.ino()),
        })
    }
}

pub(super) async fn inspect(
    server: &McpServer,
    timeout: Duration,
) -> Result<Option<Vec<Executable>>, String> {
    let McpTransport::Stdio {
        command, cwd, env, ..
    } = &server.transport
    else {
        return Ok(None);
    };
    let cwd = cwd.clone().unwrap_or_default();
    let explicit = command.contains('/');
    let paths = if explicit {
        vec![cwd.join(command)]
    } else {
        if server
            .secrets
            .iter()
            .any(|(usage, _)| matches!(usage, SecretUse::Env(key) if key == "PATH"))
        {
            return Ok(None);
        }
        let Some(path) = env
            .get("PATH")
            .map(Into::into)
            .or_else(|| env::var_os("PATH"))
        else {
            return Ok(None);
        };
        env::split_paths(&path)
            .map(|dir| cwd.join(dir).join(command))
            .collect()
    };
    let read = nanocode_platform::spawn_blocking(move || {
        let mut candidates = Vec::new();
        for path in paths {
            let metadata = match fs::metadata(&path) {
                Ok(metadata) => metadata,
                Err(error) if explicit => return Err(error),
                Err(_) => continue,
            };
            if metadata.is_file() && metadata.mode() & 0o111 != 0 {
                candidates.push(Executable::read(path, &metadata)?);
            }
        }
        Ok(candidates)
    });
    nanocode_platform::timeout(timeout, read)
        .await
        .map_err(|_| "MCP executable inspection timed out".to_owned())?
        .map_err(|error| error.to_string())?
        .map(Some)
        .map_err(|error| format!("MCP executable inspection failed: {error}"))
}
