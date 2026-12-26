use nanocode::{
    antigravity::{Client, SubscriptionStore, antigravity_account_file_in},
    claude::{ClaudeClient, claude_home_access_token_at, subscription::ClaudeIdentity},
    codex::auth::load_chatgpt_home_account_from,
};
use std::{
    env,
    io::{self, Read},
};

fn main() -> io::Result<()> {
    let args = env::args().collect::<Vec<_>>();
    let [_, provider, account] = args.as_slice() else {
        return Err(io::Error::other("expected provider and account"));
    };
    let home = env::current_dir()?;
    let name = account.as_str();
    let account = Some(name);
    let runtime = nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let observed = match provider.as_str() {
        "invalid-claude" => {
            let identity = ClaudeIdentity {
                account: "A".into(),
                organization: "org".into(),
            };
            if nanocode_tls::rustls::crypto::CryptoProvider::get_default().is_some()
                || runtime
                    .block_on(claude_home_access_token_at(&home, account))
                    .is_ok()
                || ClaudeClient::home_subscription_held_at(&home, name, identity).is_ok()
                || nanocode_tls::rustls::crypto::CryptoProvider::get_default().is_some()
            {
                return Err(io::Error::other(
                    "invalid account opened a Claude client or installed TLS",
                ));
            }
            return Ok(());
        }
        "claude" => runtime
            .block_on(claude_home_access_token_at(&home, account))
            .map_err(io::Error::other)?,
        "codex" => {
            let auth = load_chatgpt_home_account_from(&home, account).map_err(io::Error::other)?;
            let snapshot = runtime
                .block_on(auth.snapshot())
                .map_err(io::Error::other)?;
            if snapshot.account_id() != Some("account-one") {
                return Err(io::Error::other("wrong fixture account"));
            }
            snapshot.bearer().to_owned()
        }
        "antigravity" => {
            let path = antigravity_account_file_in(&home, account).map_err(io::Error::other)?;
            let sender = Client::native_sender().map_err(io::Error::other)?;
            let auth = runtime
                .block_on(SubscriptionStore::new(path).load_auth(sender))
                .map_err(io::Error::other)?;
            if auth.project() != "project-one" {
                return Err(io::Error::other("wrong fixture project"));
            }
            runtime.block_on(auth.token()).map_err(io::Error::other)?
        }
        _ => return Err(io::Error::other("unknown fixture provider")),
    };
    let mut expected = String::new();
    io::stdin().read_to_string(&mut expected)?;
    if observed != expected || expected.is_empty() {
        return Err(io::Error::other("unexpected fixture credential"));
    }
    Ok(())
}
