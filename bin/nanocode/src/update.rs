use std::{path::PathBuf, time::Duration};

use nanocode_sync::mpsc::UnboundedSender;
use nanocode_tui::transcript::NoticeLevel;
use serde::Deserialize;

use crate::{app::AppEvent, host::Result};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const VERSION: &str = env!("CARGO_PKG_VERSION");
#[cfg(unix)]
const INSTALLER: &str = "install.sh";
#[cfg(windows)]
const INSTALLER: &str = "install.ps1";

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    html_url: String,
    assets: Vec<ReleaseAsset>,
}

#[derive(Deserialize)]
struct ReleaseAsset {
    name: String,
    browser_download_url: String,
}

struct Update {
    version: String,
    page: String,
    installer: String,
}

pub fn notify(tx: UnboundedSender<AppEvent>) {
    if std::env::var_os("NANOCODE_SKIP_VERSION_CHECK").is_some() {
        return;
    }
    nanocode_platform::spawn_task(async move {
        let installed = nanocode_platform::spawn_blocking(install_dir);
        let Ok(Ok(Some(update))) = nanocode_platform::timeout(REQUEST_TIMEOUT, newer()).await
        else {
            return;
        };
        let action = match installed.await {
            #[cfg(unix)]
            Ok(Some(_)) => " Run nanocode update.".to_owned(),
            #[cfg(windows)]
            Ok(Some(_)) => format!(" Run irm {} | iex.", update.installer),
            _ => String::new(),
        };
        drop(tx.send(AppEvent::Notice(
            NoticeLevel::Warning,
            format!(
                "nanocode {} is available (this is {VERSION}).{action} Release: {}",
                update.version, update.page
            ),
        )));
    });
}

#[cfg(unix)]
pub async fn update() -> Result<()> {
    let installed = nanocode_platform::spawn_blocking(install_dir);
    let Some(update) = nanocode_platform::timeout(REQUEST_TIMEOUT, newer()).await?? else {
        println!("no published nanocode release is newer than {VERSION}");
        return Ok(());
    };
    let bin = installed.await?.ok_or(
        "this nanocode was not installed by the nanocode installer; update it the way it was installed",
    )?;
    let script = nanocode_platform::timeout(REQUEST_TIMEOUT, async {
        client()?
            .get(&update.installer)
            .send()
            .await?
            .error_for_status()?
            .text()
            .await
    })
    .await??;
    let mut command = std::process::Command::new("sh");
    command
        .arg("-c")
        .arg(script)
        .env_remove("NANOCODE_RELEASE")
        .env("NANOCODE_BIN", bin)
        .env("NANOCODE_NO_MODIFY_PATH", "1");
    eprintln!("nanocode: updating {VERSION} to {}", update.version);
    let status = nanocode_platform::spawn_blocking(move || command.status()).await??;
    if status.success() {
        Ok(())
    } else {
        Err(format!(
            "the {VERSION} to {} installer exited with {status}",
            update.version
        )
        .into())
    }
}

fn install_dir() -> Option<PathBuf> {
    let mut dir = std::env::current_exe().ok()?.canonicalize().ok()?;
    dir.pop();
    [".nanocode.sha256", ".nanocode-agent.sha256"]
        .iter()
        .any(|stamp| dir.join(stamp).is_file())
        .then_some(dir)
}

fn client() -> nanocode_http::Result<nanocode_http::Client> {
    nanocode_http::Client::builder()
        .user_agent(concat!("nanocode/", env!("CARGO_PKG_VERSION")))
        .build()
}

async fn newer() -> Result<Option<Update>> {
    let release: Release = client()?
        .get("https://api.github.com/repos/nanocodexyz/nanocode/releases/latest")
        .header(nanocode_http::header::ACCEPT, "application/vnd.github+json")
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let version = release
        .tag_name
        .strip_prefix('v')
        .unwrap_or(&release.tag_name);
    let latest = numbers(version)
        .ok_or_else(|| format!("the latest release tag {} is not vX.Y.Z", release.tag_name))?;
    let current = numbers(VERSION).ok_or(concat!(
        "this build's version ",
        env!("CARGO_PKG_VERSION"),
        " is not X.Y.Z"
    ))?;
    if latest <= current {
        return Ok(None);
    }
    let asset = release
        .assets
        .into_iter()
        .find(|asset| asset.name == INSTALLER)
        .ok_or_else(|| format!("nanocode {version} is released without {INSTALLER}"))?;
    Ok(Some(Update {
        version: version.to_owned(),
        page: release.html_url,
        installer: asset.browser_download_url,
    }))
}

fn numbers(version: &str) -> Option<[u64; 3]> {
    let mut parts = version.split('.').map(str::parse);
    let numbers = [
        parts.next()?.ok()?,
        parts.next()?.ok()?,
        parts.next()?.ok()?,
    ];
    parts.next().is_none().then_some(numbers)
}
