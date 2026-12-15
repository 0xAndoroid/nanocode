#![cfg(not(target_family = "wasm"))]

#[cfg(unix)]
pub mod browser;

use std::path::{Path, PathBuf};

const EMBEDDED_DRIVER: &str = "nanocode-cua-driver";

#[must_use]
pub fn browser_socket(home: &Path) -> PathBuf {
    let dir = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            nanocode_home::nanocode_home_override()
                .or_else(|| std::env::var_os("NANOCODE_HOME").map(PathBuf::from))
                .unwrap_or_else(|| home.join(".nanocode"))
        });
    dir.join("browser.sock")
}

#[must_use]
pub fn embedded_driver() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("CUA_DRIVER_PATH")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        && path.is_file()
    {
        return Some(path);
    }
    let exe = std::env::current_exe().ok()?;
    let beside = exe.parent()?.join(EMBEDDED_DRIVER);
    beside.is_file().then_some(beside)
}
