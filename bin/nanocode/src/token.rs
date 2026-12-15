use std::{io::Write, path::Path};

use nanocode::{
    antigravity::{Client, SubscriptionStore, antigravity_account_file_in},
    claude::subscription::ClaudeSubscription,
    codex::auth::chatgpt_home_token_at,
};
use serde::Serialize;

use crate::{
    host::Result,
    quota::{QuotaHarness, account_label},
};

#[derive(Serialize)]
struct PlanToken<'a> {
    harness: QuotaHarness,
    account: &'a str,
    access_token: String,
    expires_at: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    account_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    project_id: Option<String>,
}

pub async fn run(
    harness: QuotaHarness,
    account: Option<&str>,
    home: &Path,
    min_ttl_secs: u64,
) -> Result<()> {
    let account = account_label(account);
    let mut account_id = None;
    let mut project_id = None;
    let (access_token, expires_at) = match harness {
        QuotaHarness::Claude => {
            ClaudeSubscription::home_token_at(home, account, min_ttl_secs).await?
        }
        QuotaHarness::Codex => {
            let (snapshot, expiry) = chatgpt_home_token_at(home, account, min_ttl_secs)
                .await
                .map_err(|_| "Codex plan login missing or refresh failed")?;
            account_id = Some(
                snapshot
                    .account_id()
                    .ok_or("missing ChatGPT account ID")?
                    .to_owned(),
            );
            (snapshot.bearer().to_owned(), expiry)
        }
        QuotaHarness::Antigravity => {
            let path = antigravity_account_file_in(home, Some(account))?;
            let sender = Client::native_sender().map_err(|_| "Antigravity client unavailable")?;
            let token = SubscriptionStore::new(path)
                .access_token(sender, min_ttl_secs)
                .await
                .map_err(|_| "Antigravity plan login missing or refresh failed")?;
            if !token.project.is_empty() {
                project_id = Some(token.project);
            }
            (token.access_token, token.expires_at)
        }
    };
    if access_token.trim().is_empty() || expires_at <= nanocode_platform::unix_millis() / 1000 {
        return Err("plan access token is empty or expired".into());
    }
    let token = PlanToken {
        harness,
        account,
        access_token,
        expires_at,
        account_id,
        project_id,
    };
    let mut stdout = std::io::stdout().lock();
    serde_json::to_writer(&mut stdout, &token)?;
    stdout.write_all(b"\n")?;
    stdout.flush()?;
    Ok(())
}
