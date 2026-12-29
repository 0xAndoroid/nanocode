use std::{
    fs,
    os::unix::fs::{DirBuilderExt as _, symlink},
    path::{Path, PathBuf},
    sync::Arc,
};

use nanocode::codex::{OpenAiAuth, OpenAiAuthError};
use nanocode_backend_claude_client::subscription::ClaudeSubscriptionConfig;
use nanocode_digest::Sha256;
use nanocode_sys::base64::URL_SAFE_NO_PAD;
use serde_json::json;

use super::{
    ClaudeClient, ClaudeError, Clock, Ended, HttpError, HttpFuture, HttpRequest, HttpResponse,
    HttpTransport, Verdict, epoch, fnv, request, respond,
};

pub(super) fn check(seed: u64, clock: &Arc<Clock>, digest: u64) -> Result<u64, String> {
    let root =
        std::env::temp_dir().join(format!("nanocode-sim-auth-{}-{seed}", std::process::id()));
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&root)
        .map_err(|error| format!("create subscription directory: {error}"))?;
    let (ended, result) = epoch(seed, clock, "subscription files", refuse_links(&root));
    fs::remove_dir_all(&root).map_err(|error| format!("remove subscription directory: {error}"))?;
    match (ended, result) {
        (Ended::Finished, Some(Ok(()))) => Ok(fnv(digest, b"subscription_files")),
        (_, Some(Err(error))) => Err(error),
        _ => Err(format!(
            "subscription file checks did not finish: {ended:?}"
        )),
    }
}

async fn refuse_links(root: &Path) -> Result<(), String> {
    let io = |error: std::io::Error| format!("subscription fixture: {error}");
    let source = root.join("invalid");
    fs::write(&source, b"{").map_err(io)?;
    symlink(&source, root.join("auth.json")).map_err(io)?;
    match OpenAiAuth::chatgpt_in(root).snapshot().await {
        Err(OpenAiAuthError::Unavailable(reason))
            if reason.contains("original ChatGPT login files") => {}
        _ => return Err("Codex must reject a linked auth.json before parsing it".to_owned()),
    }
    for (file, reason) in [
        ("claude.json", "original Claude login files"),
        (".credentials.json", "original Claude Code login file"),
    ] {
        let path = root.join(file);
        symlink(&source, &path).map_err(io)?;
        match ClaudeClient::subscription_in(root).create(&request()).await {
            Err(ClaudeError::AuthUnavailable(error)) if error.reason().contains(reason) => {}
            _ => {
                return Err(format!(
                    "Claude must reject a linked {file} before parsing it"
                ));
            }
        }
        fs::remove_file(path).map_err(io)?;
    }
    let path = root.join("auth.json");
    fs::remove_file(&path).map_err(io)?;
    fs::write(
        &path,
        br#"{"tokens":{"id_token":"a.e30.b","access_token":"a","account_id":"sim","refresh_token":"b"}}"#,
    ).map_err(io)?;
    let auth = OpenAiAuth::chatgpt_in(root);
    let issued = auth.snapshot().await.map_err(|error| error.to_string())?;
    fs::remove_file(&path).map_err(io)?;
    symlink(&source, &path).map_err(io)?;
    match auth.recover_unauthorized(&issued).await {
        Err(OpenAiAuthError::Unavailable(reason))
            if reason.contains("original ChatGPT login files") => {}
        _ => return Err("Codex followed a linked login on refresh".to_owned()),
    }
    refuse_claude_reload(root).await
}

struct LinkOnRejection(PathBuf);

impl HttpTransport for LinkOnRejection {
    fn post(&self, _: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let original = self.0.with_extension("original");
            fs::rename(&self.0, &original)
                .and_then(|()| symlink(&original, &self.0))
                .map_err(|error| HttpError::Interrupted {
                    detail: error.to_string(),
                })?;
            Ok(respond(Verdict::Revoke))
        })
    }
}

async fn refuse_claude_reload(root: &Path) -> Result<(), String> {
    let path = root.join("claude.json");
    let config = serde_json::to_vec(&ClaudeSubscriptionConfig::default())
        .map_err(|error| error.to_string())?;
    let payload = json!({
        "version": 1, "binding": URL_SAFE_NO_PAD.encode(Sha256::digest(&config)),
        "state": {"kind":"Ready",
            "token":{"access":"a","refresh":"b","expires_at":u64::MAX,"scopes":[]},
            "identity":{"account":"sim","organization":"sim"}}
    });
    let store = json!({"claude":{"revision":1,"payload":payload.to_string()}});
    fs::write(&path, store.to_string()).map_err(|error| error.to_string())?;
    let client = ClaudeClient::subscription_in(root).with_transport(LinkOnRejection(path.clone()));
    let response = client.create(&request()).await;
    if !matches!(response, Err(ClaudeError::AuthUnavailable(_)))
        || !path.is_symlink()
        || path.with_added_extension("1").exists()
    {
        return Err("Claude must not update a linked login on rejection".to_owned());
    }
    Ok(())
}
