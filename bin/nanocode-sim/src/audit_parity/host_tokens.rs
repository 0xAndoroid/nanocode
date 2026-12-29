use std::{fs, os::unix::fs::DirBuilderExt as _, path::Path, sync::Arc};

use nanocode_backend_codex::client::auth::load_chatgpt_auth;
use nanocode_sys::base64::URL_SAFE_NO_PAD;
use serde_json::json;

use crate::{
    executor::{Clock, Ended},
    steercarry::epoch,
};

pub(super) fn check(seed: u64, clock: &Arc<Clock>) -> Result<(), String> {
    let root =
        std::env::temp_dir().join(format!("nanocode-sim-tokens-{}-{seed}", std::process::id()));
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .map_err(|error| format!("create login directory: {error}"))?;
    let (ended, result) = epoch(
        seed,
        clock,
        "host-managed tokens",
        check_login(&root.join("auth.json")),
    );
    fs::remove_dir_all(root).map_err(|error| format!("remove login directory: {error}"))?;
    match (ended, result) {
        (Ended::Finished, Some(result)) => result,
        _ => Err(format!(
            "host-managed token checks did not finish: {ended:?}"
        )),
    }
}

fn publish_mismatch(path: &Path) -> Result<(), String> {
    let claims = json!({"https://api.openai.com/auth":{"chatgpt_account_id":"other"}});
    let payload = URL_SAFE_NO_PAD.encode(claims.to_string());
    let mismatch = json!({"auth_mode":"chatgptAuthTokens","tokens":{
        "access_token":"different","account_id":"account","id_token":format!("sim.{payload}.sim")
    }});
    fs::write(path, mismatch.to_string()).map_err(|error| error.to_string())
}

async fn check_login(path: &Path) -> Result<(), String> {
    let publish = |mode: Option<&str>, access: &str, refresh: Option<&str>| {
        let mut document = json!({"tokens": {
            "access_token": access, "account_id": "account", "id_token": "sim.e30.sim"
        }});
        if let Some(mode) = mode {
            document["auth_mode"] = json!(mode);
        }
        if let Some(token) = refresh {
            document["tokens"]["refresh_token"] = json!(token);
        }
        fs::write(path, document.to_string()).map_err(|error| error.to_string())
    };
    let host = Some("chatgptAuthTokens");
    for (mode, refresh, valid) in [
        (None, None, false),
        (None, Some(""), false),
        (Some("chatgpt"), None, false),
        (Some("chatgpt"), Some(""), false),
        (Some("chatgpt"), Some("refresh"), true),
        (host, Some("refresh"), false),
        (host, Some(" "), false),
        (host, None, true),
        (host, Some(""), true),
    ] {
        publish(mode, "first", refresh)?;
        if load_chatgpt_auth(path).is_ok() != valid {
            return Err(format!(
                "unexpected login acceptance for {mode:?}, refresh {refresh:?}"
            ));
        }
    }
    let load = || load_chatgpt_auth(path).map_err(|error| error.to_string());
    let expired = "sim.eyJleHAiOjF9.sim";
    publish(Some("chatgpt"), expired, Some("refresh"))?;
    load()?.validate().map_err(|error| error.to_string())?;
    publish(host, "first", Some(""))?;
    let auth = load()?;
    auth.validate().map_err(|error| error.to_string())?;
    let first = auth.snapshot().await.map_err(|error| error.to_string())?;
    publish(host, "first", None)?;
    if first.bearer() != "first"
        || auth.recover_unauthorized(&first).await.is_ok()
        || auth.snapshot().await.is_ok()
    {
        return Err("a metadata change revived a rejected host token".to_owned());
    }
    publish(host, expired, None)?;
    let stale = load()?;
    if stale.validate().is_ok() {
        return Err("an expired host token passed the subscription check".to_owned());
    }
    if stale.snapshot().await.is_ok() || auth.snapshot().await.is_ok() {
        return Err("an expired host token was served".to_owned());
    }
    publish_mismatch(path)?;
    if load().is_ok() || auth.snapshot().await.is_ok() {
        return Err("accepted contradictory host account IDs".to_owned());
    }
    publish(host, "second", None)?;
    let renewed = auth.snapshot().await.map_err(|error| error.to_string())?;
    if renewed.bearer() != "second" {
        return Err("a renewed host token was ignored".to_owned());
    }
    Ok(())
}
