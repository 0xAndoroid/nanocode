use std::{
    collections::VecDeque,
    fs::{self, File, TryLockError},
    io,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use nanocode::{
    antigravity::{SubscriptionAuth, SubscriptionCredentials, SubscriptionStore},
    claude::{
        self,
        subscription::{ClaudeIdentity, ClaudeSubscriptionConfig},
    },
    codex::auth,
};
use nanocode_digest::Sha256;
use nanocode_embed::{quota::PlanError, sim};
use nanocode_http::{Client, ClientSender, Connect, Connecting, Method, layer, wire};
use nanocode_sync::Atom;
use nanocode_sys::base64::URL_SAFE_NO_PAD;
use serde_json::{Value, json};

use super::CredentialPoolMutation;
use crate::{
    executor::{Clock, Ended},
    httpd,
    rng::{Rng, fnv},
    socket,
    steercarry::epoch,
};

const SLOT: &str = "default";
const GOOGLE_FILE: &str = "antigravity-subscription.json";

struct Home(PathBuf);

impl Home {
    fn new(seed: u64) -> Result<Self, String> {
        let home =
            std::env::temp_dir().join(format!("nanocode-login-{}-{seed}", std::process::id()));
        let mut dir = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt as _;
            dir.mode(0o700);
        }
        dir.create(&home)
            .map_err(|error| format!("login home: {error}"))?;
        Ok(Self(home))
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Call {
    ClaudeRenew,
    Profile,
    ClaudeUsage,
    CodexRenew,
    CodexUsage,
    GoogleRenew,
    GoogleUsage,
}

impl Call {
    fn check(self, home: &Path, host: &str, request: &httpd::Incoming) -> Result<(), String> {
        let (domain, method, path) = match self {
            Self::ClaudeRenew => ("platform.claude.com", Method::POST, "/v1/oauth/token"),
            Self::Profile => ("api.anthropic.com", Method::GET, "/api/oauth/profile"),
            Self::ClaudeUsage => ("api.anthropic.com", Method::GET, "/api/oauth/usage"),
            Self::CodexRenew => ("auth.openai.com", Method::POST, "/oauth/token"),
            Self::CodexUsage => ("chatgpt.com", Method::GET, "/backend-api/wham/usage"),
            Self::GoogleRenew => ("oauth2.googleapis.com", Method::POST, "/token"),
            Self::GoogleUsage => (
                "daily-cloudcode-pa.googleapis.com",
                Method::POST,
                "/v1internal:retrieveUserQuotaSummary",
            ),
        };
        let head = &request.head;
        if host != domain || head.method != method || head.target != path {
            return Err(format!("expected {self:?}, received a different request"));
        }
        let header = |name: &str| head.headers.get(name).and_then(|value| value.to_str().ok());
        let lock = match self {
            Self::ClaudeRenew => "claude.exchange.lock",
            Self::CodexRenew => "auth.json.refresh.lock",
            Self::GoogleRenew => "antigravity-subscription.json.refresh.lock",
            Self::Profile | Self::ClaudeUsage | Self::CodexUsage | Self::GoogleUsage => {
                if header("authorization") != Some("Bearer renewed")
                    || (self == Self::CodexUsage && header("chatgpt-account-id") != Some("A"))
                    || (self == Self::ClaudeUsage
                        && header("anthropic-beta") != Some("oauth-2025-04-20"))
                {
                    return Err(format!("{self:?} used the wrong authentication"));
                }
                return Ok(());
            }
        };
        let file =
            File::open(home.join(lock)).map_err(|error| format!("missing {lock}: {error}"))?;
        if !matches!(file.try_lock(), Err(TryLockError::WouldBlock)) {
            return Err(format!("{self:?} did not hold {lock}"));
        }
        Ok(())
    }
}

#[derive(Clone)]
struct Reply {
    call: Call,
    status: u16,
    body: Value,
    replacement: Option<(&'static str, Value)>,
}

impl Reply {
    const fn new(call: Call, body: Value) -> Self {
        Self {
            call,
            status: 200,
            body,
            replacement: None,
        }
    }

    fn replacing(mut self, file: &'static str, value: Value) -> Self {
        self.replacement = Some((file, value));
        self
    }
}

struct Script {
    seed: u64,
    home: PathBuf,
    replies: Atom<VecDeque<Reply>>,
    failed: Atom<Option<String>>,
    digest: Atom<u64>,
}

impl Script {
    fn expect(&self, reply: Reply) {
        self.replies.update(|queue| queue.push_back(reply.clone()));
    }

    async fn serve(&self, host: &str, side: &socket::ServerSide) -> Result<(), String> {
        let request = httpd::request(side, &mut Vec::new(), Duration::from_secs(30))
            .await?
            .ok_or("missing request")?;
        let reply = self
            .replies
            .update(VecDeque::pop_front)
            .ok_or("unexpected login or quota request")?;
        reply.call.check(&self.home, host, &request)?;
        self.digest
            .update(|digest| *digest = fnv(*digest, request.head.target.as_bytes()));
        if let Some((file, value)) = reply.replacement {
            write(&self.home, file, &value)?;
        }
        let body = reply.body.to_string();
        let message = format!(
            "HTTP/1.1 {} Reply\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            reply.status,
            body.len()
        );
        side.write(message.as_bytes())
            .map_err(|error| error.to_string())
    }

    fn done(&self) -> Result<(), String> {
        if let Some(error) = self.failed.read(Clone::clone) {
            return Err(error);
        }
        if let Some(call) = self
            .replies
            .read(|queue| queue.front().map(|reply| reply.call))
        {
            return Err(format!("expected {call:?} was not sent"));
        }
        Ok(())
    }
}

struct Connector(Arc<Script>);

impl Connect for Connector {
    fn connect(&self, host: &str, port: u16, secure: bool) -> Connecting {
        let script = Arc::clone(&self.0);
        let host = host.to_owned();
        Box::pin(async move {
            if port != 443 || !secure {
                script.failed.set(Some("non-HTTPS connection".to_owned()));
                return Err(io::Error::other("expected HTTPS"));
            }
            let (client, side) = socket::pair(
                Rng::derive(script.seed, &host),
                wire::READ_BYTES,
                wire::READ_BYTES,
            );
            nanocode_platform::spawn(async move {
                if let Err(error) = script.serve(&host, &side).await {
                    script.failed.set(Some(error));
                }
            });
            Ok(Box::new(client) as wire::Io)
        })
    }
}

struct Google(Client);

impl layer::Sender for Google {
    fn send(
        &self,
        request: layer::Request,
    ) -> layer::BoxFuture<'_, Result<layer::Response, layer::Error>> {
        Box::pin(async move { ClientSender::new(&self.0).send(request).await })
    }
}

fn write(home: &Path, name: &str, document: &Value) -> Result<(), String> {
    fs::write(home.join(name), document.to_string()).map_err(|error| error.to_string())
}

fn jwt(claims: &Value) -> String {
    format!("e30.{}.sim", URL_SAFE_NO_PAD.encode(claims.to_string()))
}

fn now() -> u64 {
    nanocode_platform::unix_millis() / 1000
}

fn claude_refresh(script: &Script, organization: &str) {
    script.expect(Reply::new(
        Call::ClaudeRenew,
        json!({"access_token":"renewed", "expires_in":3600, "scope":"user:profile user:inference"}),
    ));
    script.expect(Reply::new(
        Call::Profile,
        json!({"account":{"uuid":"A"},"organization":{"uuid":organization}}),
    ));
}

fn save_claude(home: &Path, state: &Value) -> Result<(), String> {
    let binding = URL_SAFE_NO_PAD.encode(Sha256::digest(
        &serde_json::to_vec(&ClaudeSubscriptionConfig::default())
            .map_err(|error| error.to_string())?,
    ));
    let payload = json!({"version":1,"binding":binding,"state":state});
    let store = nanocode_platform::Revisioned::new(home.join("claude.json"));
    let revision = store.current().map_err(|error| error.to_string())?;
    let doc = json!({"claude":{"revision":revision+1,"payload":payload.to_string()}});
    match store
        .commit(revision, doc.to_string().as_bytes())
        .map_err(|error| error.to_string())?
    {
        nanocode_platform::Committed::Landed(_) => Ok(()),
        nanocode_platform::Committed::Conflict => Err("unexpected Claude fixture writer".into()),
    }
}

fn expired_claude() -> Value {
    json!({"kind":"Ready","identity":{"account":"A","organization":"org"},
        "token":{"access":"old","refresh":"rotate","expires_at":1,"scopes":["user:inference","user:profile"]}})
}

async fn reject_claude_token(script: &Script, http: &Client) -> Result<(), String> {
    let identity = ClaudeIdentity {
        account: "A".into(),
        organization: "org".into(),
    };
    let held = claude::claude_home_auth_held_for_sim(&script.home, SLOT, identity, http.clone())
        .map_err(|error| error.to_string())?;
    if held.headers().await.is_ok() {
        return Err("Claude issued headers for a conflicting token".into());
    }
    script.done()
}

async fn claude_assertions(
    script: &Script,
    http: &Client,
    mutation: CredentialPoolMutation,
) -> Result<(), String> {
    let home = &script.home;
    let original = expired_claude();
    for (field, other) in [("account", "B"), ("organization", "other")] {
        save_claude(home, &original)?;
        let mut response = json!({"access_token":"renewed", "refresh_token":"second-refresh",
            "expires_in":3600, "scope":"user:profile user:inference"});
        if mutation != CredentialPoolMutation::DropRenewalIdentity {
            response[field] = json!({"uuid":other});
        }
        script.expect(Reply::new(Call::ClaudeRenew, response));
        if sim::fetch_claude_held(home, SLOT, "A", "org", http.clone())
            .await
            .is_ok()
        {
            return Err("Claude accepted a conflicting renewal".into());
        }
        script.done()?;
        if claude::claude_home_identity(home, SLOT)
            .map_err(|error| error.to_string())?
            .is_some()
        {
            return Err("Claude saved a conflicting renewal or restored a spent token".into());
        }
        reject_claude_token(script, http).await?;

        let mut token = original["token"].clone();
        token[format!("expected_{field}")] = json!(other);
        let identity = &original["identity"];
        for expiry in [1, nanocode_platform::unix_millis() + 3_600_000] {
            token["expires_at"] = json!(expiry);
            for state in [
                json!({"kind":"Ready", "identity":identity, "token":token}),
                json!({"kind":"Exchanging", "restore":{"identity":identity,"token":token}}),
                json!({"kind":"Validating", "prior":identity,"token":token}),
                json!({"kind":"Validating", "prior":null,"token":token}),
            ] {
                save_claude(home, &state)?;
                reject_claude_token(script, http).await?;
            }
        }
    }
    Ok(())
}

async fn claude_login(
    script: &Script,
    http: &Client,
    mutation: CredentialPoolMutation,
) -> Result<(), String> {
    let home = &script.home;
    claude_assertions(script, http, mutation).await?;
    save_claude(home, &expired_claude())?;
    let wrong_org = if mutation == CredentialPoolMutation::IgnoreOrganization {
        "org"
    } else {
        "other"
    };
    for (account, organization) in [("A", wrong_org), ("B", "org"), ("A", " ")] {
        if sim::fetch_claude_held(home, SLOT, account, organization, http.clone())
            .await
            .is_ok()
        {
            return Err("Claude quota accepted an unproved login".into());
        }
        script.done()?;
    }
    claude_refresh(script, "org");
    script.expect(Reply::new(
        Call::ClaudeUsage,
        json!({
            "five_hour":{"utilization":0,"resets_at":null},
            "seven_day":{"utilization":100,"resets_at":"2027-01-01T00:00:00Z"}
        }),
    ));
    let quota = || sim::fetch_claude_held(home, SLOT, "A", "org", http.clone());
    let evidence = quota()
        .await
        .map_err(|error| format!("Claude quota: {error}"))?;
    if !evidence.five_hour_explicit_zero_null_reset
        || !evidence.seven_day_valid
        || !evidence
            .report
            .buckets
            .iter()
            .any(|bucket| bucket.remaining_fraction == Some(0.0))
    {
        return Err("Claude usage lost window evidence".into());
    }
    if mutation == CredentialPoolMutation::RepeatUsage {
        let _ = quota().await;
    }
    script.done()?;
    claude_rejection(script, http).await
}

async fn claude_rejection(script: &Script, http: &Client) -> Result<(), String> {
    let home = &script.home;
    let quota = || sim::fetch_claude_held(home, SLOT, "A", "org", http.clone());
    script.expect(Reply {
        status: 401,
        ..Reply::new(Call::ClaudeUsage, json!({}))
    });
    if !matches!(quota().await, Err(PlanError::Http { status: 401, .. })) {
        return Err("Claude usage hid a 401".into());
    }
    script.expect(Reply::new(Call::ClaudeUsage, json!({})));
    let unknown = quota().await.map_err(|error| error.to_string())?;
    if unknown.five_hour_dated_valid
        || unknown.five_hour_explicit_zero_null_reset
        || unknown.seven_day_valid
    {
        return Err("missing quota windows counted as valid".into());
    }
    let identity = ClaudeIdentity {
        account: "A".into(),
        organization: "org".into(),
    };
    let held = claude::claude_home_auth_held_for_sim(home, SLOT, identity, http.clone())
        .map_err(|error| error.to_string())?;
    let issued = held.headers().await.map_err(|error| error.to_string())?;
    if !held
        .recover_unauthorized(&issued)
        .await
        .map_err(|error| error.to_string())?
    {
        return Err("Claude rejected its own authorization".into());
    }
    claude_refresh(script, "other");
    if held.headers().await.is_ok() {
        return Err("Claude renewal switched organizations".into());
    }
    script.done()
}

fn claims(account: Option<&str>) -> String {
    jwt(&json!({"https://api.openai.com/auth":{"chatgpt_account_id":account}}))
}

fn document(stored: Option<&str>, claimed: Option<&str>, life: u64) -> Value {
    json!({"auth_mode":"chatgpt", "tokens":{
        "access_token":"old", "refresh_token":"rotate", "account_id":stored,
        "id_token":claims(claimed), "expires_at": now() + life
    }})
}

async fn codex_login(
    script: &Script,
    http: &Client,
    clock: &Clock,
    mutation: CredentialPoolMutation,
) -> Result<(), String> {
    let home = &script.home;
    let load = || auth::load_chatgpt_home_account_held_for_sim(home, SLOT, "A", http.clone());
    let quota = || sim::fetch_codex_held(home, SLOT, "A", http.clone());
    let save = |value: Value| write(home, "auth.json", &value);
    save(document(Some("A"), Some("B"), 3600))?;
    let ordinary = auth::load_chatgpt_home_account_held_from(home, SLOT, "A");
    if ordinary.is_err() {
        return Err("the ordinary Codex loader changed policy".into());
    }
    let strict = if mutation == CredentialPoolMutation::TrustStoredId {
        ordinary
    } else {
        load()
    };
    if strict.is_ok() || quota().await.is_ok() {
        return Err("Codex accepted conflicting stored and claimed accounts".into());
    }
    for (stored, claimed) in [(None, Some("A")), (Some("A"), None), (Some("B"), Some("B"))] {
        save(document(Some("A"), Some("A"), 301))?;
        let auth = load().map_err(|error| error.to_string())?;
        let cached = auth.snapshot().await.map_err(|error| error.to_string())?;
        clock.skip(Duration::from_secs(1));
        save(document(stored, claimed, 3600))?;
        let mut snapshot = auth.snapshot().await;
        if mutation == CredentialPoolMutation::CachedAfterConflict {
            snapshot = snapshot.or(Ok(cached));
        }
        if snapshot.is_ok() || load().is_ok() || quota().await.is_ok() {
            return Err("Codex used an unproved login on reload".into());
        }
    }
    save(document(Some("A"), Some("A"), 3600))?;
    let fresh = load().map_err(|error| error.to_string())?;
    let rejected = fresh.snapshot().await.map_err(|error| error.to_string())?;
    save(document(Some("B"), Some("B"), 3600))?;
    if fresh.recover_unauthorized(&rejected).await.is_ok() || fresh.snapshot().await.is_ok() {
        return Err("Codex reused a rejected credential after a changed login".into());
    }
    script.done()?;
    codex_renewal(script, http).await
}

async fn codex_renewal(script: &Script, http: &Client) -> Result<(), String> {
    let home = &script.home;
    let load = || auth::load_chatgpt_home_account_held_for_sim(home, SLOT, "A", http.clone());
    let quota = || sim::fetch_codex_held(home, SLOT, "A", http.clone());
    let save = |value: Value| write(home, "auth.json", &value);
    for invalid in [Value::Null, json!(claims(None)), json!(claims(Some("B")))] {
        let renew = || {
            Reply::new(
                Call::CodexRenew,
                json!({"access_token":"renewed","expires_in":3600,"id_token":invalid}),
            )
        };
        save(document(Some("A"), Some("A"), 240))?;
        script.expect(renew());
        if quota().await.is_ok() {
            return Err("Codex usage followed an unproved renewal".into());
        }
        script.done()?;
        script.expect(renew());
        if load()
            .map_err(|error| error.to_string())?
            .snapshot()
            .await
            .is_ok()
        {
            return Err("Codex returned cached model auth after a renewal conflict".into());
        }
        script.done()?;
    }
    let renew = || {
        Reply::new(
            Call::CodexRenew,
            json!({"access_token":"renewed", "expires_in":3600, "id_token":claims(Some("A"))}),
        )
    };
    script.expect(renew().replacing("auth.json", document(Some("A"), Some("B"), 3600)));
    if quota().await.is_ok() {
        return Err("Codex quota adopted a changed login".into());
    }
    script.done()?;
    save(document(Some("A"), Some("A"), 240))?;
    script.expect(renew());
    script.expect(Reply::new(
        Call::CodexUsage,
        json!({"rate_limit":{"primary_window":{"used_percent":100}}}),
    ));
    let report = quota()
        .await
        .map_err(|error| format!("Codex quota: {error}"))?;
    if report
        .buckets
        .first()
        .and_then(|bucket| bucket.remaining_fraction)
        != Some(0.0)
    {
        return Err("Codex quota lost the exhausted window".into());
    }
    let snapshot = load()
        .map_err(|error| error.to_string())?
        .snapshot()
        .await
        .map_err(|error| error.to_string())?;
    if snapshot.bearer() != "renewed" || snapshot.account_id() != Some("A") {
        return Err("Codex renewal did not persist the held credentials".into());
    }
    script.done()
}

fn google_credentials(subject: Option<&str>, lifetime: u64) -> SubscriptionCredentials {
    SubscriptionCredentials {
        access_token: "old".into(),
        refresh_token: "rotate".into(),
        expires_at: now() + lifetime,
        project: "same-project".into(),
        subject: subject.map(str::to_owned),
    }
}

async fn google_login(
    script: &Script,
    http: &Client,
    clock: &Clock,
    mutation: CredentialPoolMutation,
) -> Result<(), String> {
    let store = SubscriptionStore::new(script.home.join(GOOGLE_FILE));
    let sender: Arc<dyn layer::Sender> = Arc::new(Google(http.clone()));
    let load = || store.load_auth_for_subject(Arc::clone(&sender), "A");
    let renew = || {
        Reply::new(
            Call::GoogleRenew,
            json!({"access_token":"renewed", "expires_in":3600}),
        )
    };
    for subject in [None, Some("  "), Some("B")] {
        let next = google_credentials(subject, 3600);
        store.save(&next).await?;
        if load().await.is_ok() {
            return Err("Google accepted a missing or different subject".into());
        }
        if subject.is_none() && store.load_auth(Arc::clone(&sender)).await?.token().await? != "old"
        {
            return Err("unheld Google auth lost project-only credentials".into());
        }
        store.save(&google_credentials(Some("A"), 61)).await?;
        let auth = if mutation == CredentialPoolMutation::AdoptByProject {
            store.load_auth(Arc::clone(&sender)).await?
        } else {
            load().await?
        };
        clock.skip(Duration::from_secs(1));
        store.save(&next).await?;
        if auth.token().await.is_ok() {
            return Err("Google adopted a replacement by project".into());
        }
        store.save(&google_credentials(Some("A"), 60)).await?;
        let auth = load().await?;
        script.expect(renew().replacing(GOOGLE_FILE, json!(next)));
        if auth.token().await.is_ok() || auth.token().await.is_ok() || store.load().await? != next {
            return Err("Google adopted or overwrote a conflicting login on persistence".into());
        }
        script.done()?;
    }
    let original = google_credentials(Some("A"), 60);
    store.save(&original).await?;
    let mut conflict = renew();
    conflict.body["id_token"] = json!(jwt(&json!({"sub":"B"})));
    script.expect(conflict);
    if load().await?.quota_summary().await.is_ok() || store.load().await? != original {
        return Err("Google accepted a changed renewal subject".into());
    }
    script.done()?;
    let auth = if mutation == CredentialPoolMutation::SkipRefreshLock {
        SubscriptionAuth::new(original, Arc::clone(&sender))
    } else {
        load().await?
    };
    script.expect(renew());
    script.expect(Reply::new(Call::GoogleUsage, json!({"groups":[]})));
    let quota = auth.quota_summary().await;
    script.done()?;
    if quota? != json!({"groups":[]})
        || store.load().await?.subject.as_deref() != Some("A")
        || load().await?.token().await? != "renewed"
    {
        return Err("Google lost the subject on a locked renewal without an ID token".into());
    }
    Ok(())
}

pub(super) fn check(
    seed: u64,
    clock: &Arc<Clock>,
    mutation: CredentialPoolMutation,
    digest: u64,
) -> Result<u64, String> {
    let home = Home::new(seed)?;
    let script = Arc::new(Script {
        seed,
        home: home.0.clone(),
        replies: Atom::default(),
        failed: Atom::default(),
        digest: Atom::new(digest),
    });
    let http = Client::builder()
        .no_proxy()
        .connector(Connector(Arc::clone(&script)))
        .build()
        .map_err(|error| error.to_string())?;
    let (ended, result) = epoch(seed, clock, "held credentials", async {
        claude_login(&script, &http, mutation).await?;
        codex_login(&script, &http, clock, mutation).await?;
        google_login(&script, &http, clock, mutation).await?;
        script.done()
    });
    if !matches!(ended, Ended::Finished) {
        return Err(format!("held credentials ended {ended:?}"));
    }
    result.ok_or("held credentials did not finish")??;
    Ok(*script.digest.get())
}
