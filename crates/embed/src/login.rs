use std::{
    io::{IsTerminal, Write},
    path::Path,
    sync::Arc,
};

use nanocode::{
    antigravity::{
        Client, SUBSCRIPTION_REDIRECT_URI, SubscriptionLogin, SubscriptionStore,
        antigravity_account_file_in,
    },
    claude::{ClaudeHomeLogin, subscription::ClaudeSubscriptionStatus},
    codex::auth::{ChatGptLogin, chatgpt_account_file, chatgpt_auth_file},
};
use nanocode_sync::mpsc::{Receiver, channel};

use crate::{host::Result, quota::QuotaHarness};

const ANTIGRAVITY_WARNING: &str = "Warning: Google consumer subscription access through third-party clients is unsupported and can restrict Antigravity or Gemini CLI access for your account. Continue only if you accept that risk. This is not Vertex AI billing setup.";

pub fn over_ssh() -> bool {
    ["SSH_TTY", "SSH_CONNECTION", "SSH_CLIENT"]
        .into_iter()
        .any(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty()))
}

pub fn open_url(url: &str) -> bool {
    let mut command = if cfg!(target_os = "macos") {
        nanocode_executor::process::Command::new("open")
    } else if cfg!(windows) {
        let mut command = nanocode_executor::process::Command::new("rundll32");
        command.arg("url.dll,FileProtocolHandler");
        command
    } else {
        nanocode_executor::process::Command::new("xdg-open")
    };
    command
        .arg(url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .is_ok()
}

pub fn opens_browser(no_browser: bool) -> bool {
    !no_browser && !over_ssh()
}

pub fn browse(page: &str, url: &str) -> String {
    browse_if(page, url, opens_browser(false))
}

pub fn browse_if(page: &str, url: &str, open: bool) -> String {
    browser_notice(page, url, open && open_url(url))
}

pub fn browser_notice(page: &str, url: &str, opened: bool) -> String {
    if opened {
        format!("Opened {page} in your browser. If it did not appear, visit\n{url}")
    } else {
        format!("Visit this URL for {page}\n{url}")
    }
}

fn spawn_stdin_line_reader() -> Receiver<String> {
    let (tx, rx) = channel(1);
    std::thread::Builder::new()
        .name("nanocode-login-stdin".to_owned())
        .spawn(move || {
            let stdin = std::io::stdin();
            let mut line = String::new();
            loop {
                line.clear();
                match stdin.read_line(&mut line) {
                    Ok(0) => return,
                    Ok(_) => {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            let _ = tx.blocking_send(trimmed.to_owned());
                            return;
                        }
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => return,
                }
            }
        })
        .ok();
    rx
}

async fn ask_terminal(question: String) -> Option<String> {
    if !std::io::stdin().is_terminal() {
        return None;
    }
    nanocode_platform::spawn_blocking(move || {
        eprint!("{question} ");
        drop(std::io::stderr().flush());
        let mut line = String::new();
        std::io::stdin().read_line(&mut line).ok()?;
        Some(line.trim().to_owned())
    })
    .await
    .ok()
    .flatten()
}

fn lookup_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

pub async fn terminal_antigravity(
    home: &Path,
    account: Option<&str>,
    open_browser: bool,
) -> Result<String> {
    eprintln!("{ANTIGRAVITY_WARNING}");
    let target_path = antigravity_account_file_in(home, account)?;
    let login = SubscriptionLogin::new(SUBSCRIPTION_REDIRECT_URI.to_owned())?;
    let url = login.authorization_url()?;
    eprintln!(
        "{}",
        browse_if("Antigravity subscription sign-in", &url, open_browser)
    );
    let callback = ask_terminal("Paste the authorization code or full callback URL:".to_owned())
        .await
        .filter(|value| !value.is_empty())
        .ok_or(
            "no subscription authorization code provided; run nanocode login google in a terminal or use /login google",
        )?;
    let sender = Client::native_sender()?;
    let credentials = login.exchange(&callback, Arc::clone(&sender)).await?;
    let project = credentials.project.clone();
    let store = SubscriptionStore::locate(Some(target_path), &lookup_env)?;
    store.save(&credentials).await?;
    match account {
        Some(name) => eprintln!(
            "Saved Antigravity subscription credentials for account {name:?} at {}.",
            store.path().display()
        ),
        None => eprintln!(
            "Saved Antigravity subscription credentials separately from Google Cloud Application Default Credentials."
        ),
    }
    Ok(project)
}

pub async fn login_at(home: &Path, provider: QuotaHarness, account: Option<&str>) -> Result<()> {
    if !home.is_absolute() {
        return Err("login requires an absolute home directory".into());
    }
    let account = account.map(str::to_owned);
    match provider {
        QuotaHarness::Claude => cli_claude(home, account, true).await,
        QuotaHarness::Codex => cli_codex(home, account, true).await,
        QuotaHarness::Antigravity => {
            terminal_antigravity(home, account.as_deref(), false).await?;
            Ok(())
        }
    }
}

pub async fn cli_claude(home: &Path, account: Option<String>, no_browser: bool) -> Result<()> {
    let login = match &account {
        Some(name) => ClaudeHomeLogin::start_account_with_paste_fallback(home, name).await?,
        None => ClaudeHomeLogin::start_with_paste_fallback(home).await?,
    };
    let url = login.authorization_url().to_owned();
    let opened = opens_browser(no_browser) && open_url(&url);
    println!("{url}");
    let _ = std::io::Write::flush(&mut std::io::stdout());
    if login.requires_paste() {
        eprintln!(
            "{}\nLocal callback server is unavailable. Paste the callback URL or code#state on stdin and press Enter:",
            browser_notice("Claude sign-in", &url, opened)
        );
    } else {
        eprintln!(
            "{}\nWaiting for localhost callback, or paste the callback URL or code#state on stdin and press Enter:",
            browser_notice("Claude sign-in", &url, opened)
        );
    }
    let mut pasted = spawn_stdin_line_reader();
    let requires_paste = login.requires_paste();
    let status = if requires_paste {
        let Some(callback) = pasted.recv().await else {
            return Err(
                "login claude cancelled: stdin closed before a callback URL or code was pasted"
                    .into(),
            );
        };
        login
            .complete_with_paste(async move { Some(callback) })
            .await?
    } else {
        login
            .complete_with_paste(async move {
                match pasted.recv().await {
                    Some(callback) => Some(callback),
                    None => std::future::pending().await,
                }
            })
            .await?
    };
    match status {
        ClaudeSubscriptionStatus::Authenticated { .. } => {
            match &account {
                Some(name) => eprintln!("Signed in to Claude (account: {name})."),
                None => eprintln!("Signed in to Claude."),
            }
            Ok(())
        }
        other => Err(format!("login claude ended as {other:?}").into()),
    }
}

pub async fn cli_codex(home: &Path, account: Option<String>, no_browser: bool) -> Result<()> {
    let path = match &account {
        Some(name) => chatgpt_account_file(home, name)?,
        None => chatgpt_auth_file(home),
    };
    let login = ChatGptLogin::start_with_paste_fallback(path).await?;
    let url = login.authorization_url().to_owned();
    let opened = opens_browser(no_browser) && open_url(&url);
    println!("{url}");
    let _ = std::io::Write::flush(&mut std::io::stdout());
    if login.requires_paste() {
        eprintln!(
            "{}\nLocal callback ports (1455/1457) are unavailable. Paste the localhost callback URL on stdin and press Enter:",
            browser_notice("ChatGPT sign-in", &url, opened)
        );
    } else {
        eprintln!(
            "{}\nWaiting for localhost callback, or paste the callback URL on stdin and press Enter:",
            browser_notice("ChatGPT sign-in", &url, opened)
        );
    }
    let mut pasted = spawn_stdin_line_reader();
    let requires_paste = login.requires_paste();
    let status = if requires_paste {
        let Some(callback) = pasted.recv().await else {
            return Err(
                "login codex cancelled: stdin closed before a callback URL was pasted".into(),
            );
        };
        login
            .complete_with_paste(async move { Some(callback) })
            .await?
    } else {
        login
            .complete_with_paste(async move {
                match pasted.recv().await {
                    Some(callback) => Some(callback),
                    None => std::future::pending().await,
                }
            })
            .await?
    };
    match &account {
        Some(name) => eprintln!(
            "Signed in to ChatGPT (account: {name}, id: {}).",
            status.account_id
        ),
        None => eprintln!("Signed in to ChatGPT (id: {}).", status.account_id),
    }
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
pub struct ProviderLoginStatus {
    pub signed_in: bool,
    pub accounts: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
pub struct ProvidersLoginStatus {
    pub claude: ProviderLoginStatus,
    pub codex: ProviderLoginStatus,
    pub antigravity: ProviderLoginStatus,
    pub google_ai_plan: ProviderLoginStatus,
}

#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
pub struct LoginStatusReport {
    pub home: String,
    pub providers: ProvidersLoginStatus,
}

pub async fn collect_status(home: &Path) -> Result<LoginStatusReport> {
    let claude_accounts = nanocode::claude::claude_home_accounts(home)?;
    let codex_accounts = nanocode::codex::auth::chatgpt_signed_in_accounts(home)?;
    let agy_accounts = nanocode::antigravity::antigravity_signed_in_accounts(home)?;
    let plan_path = home.join(nanocode::antigravity::PLAN_STATE_FILE);
    let plan_signed_in = plan_path.is_file()
        && nanocode::antigravity::PlanStore::new(plan_path)
            .load()
            .await
            .is_ok();
    Ok(LoginStatusReport {
        home: home.display().to_string(),
        providers: ProvidersLoginStatus {
            claude: ProviderLoginStatus {
                signed_in: !claude_accounts.is_empty(),
                accounts: claude_accounts,
            },
            codex: ProviderLoginStatus {
                signed_in: !codex_accounts.is_empty(),
                accounts: codex_accounts,
            },
            antigravity: ProviderLoginStatus {
                signed_in: !agy_accounts.is_empty(),
                accounts: agy_accounts,
            },
            google_ai_plan: ProviderLoginStatus {
                signed_in: plan_signed_in,
                accounts: if plan_signed_in {
                    vec!["default".to_owned()]
                } else {
                    Vec::new()
                },
            },
        },
    })
}

pub async fn cli_status(home: &Path, json: bool) -> Result<()> {
    let report = collect_status(home).await?;
    let mut out = std::io::stdout().lock();
    if json {
        serde_json::to_writer(&mut out, &report)?;
        std::io::Write::write_all(&mut out, b"\n")?;
    } else {
        writeln!(out, "home: {}", report.home)?;
        for (label, status) in [
            ("claude", &report.providers.claude),
            ("codex", &report.providers.codex),
            ("antigravity", &report.providers.antigravity),
            ("google-ai-plan", &report.providers.google_ai_plan),
        ] {
            if status.signed_in {
                writeln!(out, "{label}: signed in ({})", status.accounts.join(", "))?;
            } else {
                writeln!(out, "{label}: not signed in")?;
            }
        }
    }
    std::io::Write::flush(&mut out)?;
    Ok(())
}
