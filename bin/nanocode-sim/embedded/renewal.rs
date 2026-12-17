use nanocode::{
    antigravity::{Client, SubscriptionStore, antigravity_account_file_in},
    claude::subscription::ClaudeSubscription,
    codex::auth::chatgpt_home_token_at,
};
use std::{
    env,
    io::{self, Read, Write},
};

async fn exercise(provider: &str, account: &str, ttl: u64) -> io::Result<(String, u64)> {
    let home = env::current_dir()?;
    match provider {
        "claude" => ClaudeSubscription::home_token_at(&home, account, ttl)
            .await
            .map_err(io::Error::other),
        "codex" => {
            let (snapshot, expiry) = chatgpt_home_token_at(&home, account, ttl)
                .await
                .map_err(io::Error::other)?;
            if snapshot.account_id() != Some("account-one") {
                return Err(io::Error::other("wrong fixture account"));
            }
            Ok((snapshot.bearer().to_owned(), expiry))
        }
        "antigravity" => {
            let path =
                antigravity_account_file_in(&home, Some(account)).map_err(io::Error::other)?;
            let sender = Client::native_sender().map_err(io::Error::other)?;
            let renewed = SubscriptionStore::new(path)
                .access_token(sender, ttl)
                .await
                .map_err(io::Error::other)?;
            if renewed.project != "project-one" {
                return Err(io::Error::other("wrong fixture project"));
            }
            Ok((renewed.access_token, renewed.expires_at))
        }
        _ => Err(io::Error::other("unknown fixture provider")),
    }
}

fn main() -> io::Result<()> {
    let args = env::args().collect::<Vec<_>>();
    let [_, provider, account, ttl] = args.as_slice() else {
        return Err(io::Error::other("expected provider, account and TTL"));
    };
    let ttl = ttl.parse().map_err(io::Error::other)?;
    let runtime = nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let (observed, expiry) = runtime.block_on(exercise(provider, account, ttl))?;
    writeln!(io::stdout(), "{expiry}")?;
    let mut expected = String::new();
    io::stdin().read_to_string(&mut expected)?;
    if observed != expected || expected.is_empty() {
        return Err(io::Error::other("unexpected fixture credential"));
    }
    Ok(())
}
