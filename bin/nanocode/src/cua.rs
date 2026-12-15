#[cfg(target_os = "macos")]
use std::process::Command;
use std::path::{Path, PathBuf};

use nanocode_computer_repl::{browser, browser_socket};

use crate::{
    cli::{CuaArgs, CuaCommand},
    host::{self, Result},
};

mod command;
mod repl;
mod run;

fn home() -> Result<PathBuf> {
    Ok(std::env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or("HOME is not set")?)
}

fn state() -> Result<PathBuf> {
    Ok(host::home_dir(None)?.join("browser"))
}

fn selected(home: &Path, names: &[String]) -> Result<Vec<browser::Browser>> {
    if names.is_empty() {
        return Ok(browser::browsers(home));
    }
    Ok(names
        .iter()
        .map(|name| browser::browser(home, name))
        .collect::<std::io::Result<_>>()?)
}

#[cfg(target_os = "macos")]
fn embedded_driver() -> Result<PathBuf> {
    Ok(nanocode_computer_repl::embedded_driver().ok_or_else(|| {
        format!(
            "the built-in cua-driver, nanocode-cua-driver, is missing beside {}; reinstall nanocode",
            std::env::current_exe()
                .map(|path| path.display().to_string())
                .unwrap_or_default()
        )
    })?)
}

#[cfg(target_os = "macos")]
fn run(command: &mut Command) -> Result<()> {
    let status = command.status()?;
    if !status.success() {
        return Err(format!("{command:?} failed ({status})").into());
    }
    Ok(())
}

pub async fn cua(args: CuaArgs) -> Result<()> {
    command::cua(args).await
}
