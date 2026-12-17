use nanocode::{
    antigravity::{Client, SubscriptionStore, antigravity_account_file_in},
    claude::claude_home_access_token_at,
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
    let account = Some(account.as_str());
    let runtime = nanocode_executor::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let observed = match provider.as_str() {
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
