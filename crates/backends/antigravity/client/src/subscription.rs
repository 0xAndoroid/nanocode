pub(crate) mod storage;
mod wire;

#[cfg(not(target_family = "wasm"))]
pub use storage::antigravity_account_subject;
pub use storage::{
    SubscriptionStorage, SubscriptionStore, antigravity_account_file_in,
    antigravity_signed_in_accounts, validate_account_name,
};

use storage::ReplaceOutcome;

use crate::sim::{Mutation, mutated};
use nanocode_digest::Sha256;
use nanocode_http::layer::Sender;
use nanocode_sync::{Atom, FutureExt as _, SingleFlight, future::Shared, oneshot};
use nanocode_sys::base64::URL_SAFE_NO_PAD;
use nanocode_url::Url;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub const SUBSCRIPTION_REDIRECT_URI: &str = "https://antigravity.google/oauth-callback";
pub const SUBSCRIPTION_STATE_FILE: &str = "antigravity-subscription.json";
pub const SUBSCRIPTION_ACCOUNTS_DIR: &str = "antigravity-accounts";
pub const SUBSCRIPTION_CLIENT_ID: &str =
    "1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com";
const CLIENT_SECRET: &str = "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";
const AUTHORIZE_URL: &str = "https://accounts.google.com/o/oauth2/auth";
const TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
const SCOPES: &str = "https://www.googleapis.com/auth/cloud-platform https://www.googleapis.com/auth/userinfo.email https://www.googleapis.com/auth/userinfo.profile https://www.googleapis.com/auth/cclog https://www.googleapis.com/auth/experimentsandconfigs https://www.googleapis.com/auth/aicode openid";
pub const ACCOUNT_CHANGED: &str = "Antigravity login changed; reload credentials";
const REFRESH_MARGIN_SECONDS: u64 = 60;
const REFRESH_ATTEMPTS_MAX: u32 = 2;
const PERSIST_CAS_ATTEMPTS_MAX: u32 = 3;
const INVALID_GRANT_RECHECK_DELAYS_MS: [u64; 4] = [25, 75, 200, 500];
const STATE_RANDOM_BYTES: usize = 16;
const PKCE_RANDOM_BYTES: usize = 32;

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubscriptionCredentials {
    pub access_token: String,
    pub refresh_token: String,
    pub expires_at: u64,
    pub project: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject: Option<String>,
}

impl fmt::Debug for SubscriptionCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubscriptionCredentials")
            .field("project", &self.project)
            .field("expires_at", &self.expires_at)
            .finish_non_exhaustive()
    }
}

impl SubscriptionCredentials {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.access_token.trim().is_empty()
            || self.refresh_token.trim().is_empty()
            || self.expires_at == 0
        {
            return Err(
                "Antigravity subscription credentials are incomplete; sign in again".into(),
            );
        }
        Ok(())
    }

    fn fresh(&self) -> bool {
        self.expires_at.saturating_sub(now()) > REFRESH_MARGIN_SECONDS
    }
}

pub struct SubscriptionLogin {
    redirect_uri: String,
    state: String,
    verifier: String,
    exchanged: AtomicBool,
}

impl fmt::Debug for SubscriptionLogin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubscriptionLogin")
            .field("redirect_uri", &self.redirect_uri)
            .finish_non_exhaustive()
    }
}

impl SubscriptionLogin {
    pub fn new(redirect_uri: String) -> Result<Self, String> {
        if redirect_uri != SUBSCRIPTION_REDIRECT_URI {
            return Err(format!(
                "Antigravity OAuth requires redirect URI {SUBSCRIPTION_REDIRECT_URI}"
            ));
        }
        Ok(Self {
            redirect_uri,
            state: random_secret::<STATE_RANDOM_BYTES>()?,
            verifier: random_secret::<PKCE_RANDOM_BYTES>()?,
            exchanged: AtomicBool::new(false),
        })
    }

    pub fn authorization_url(&self) -> Result<String, String> {
        let mut url = Url::parse(AUTHORIZE_URL).map_err(|_| "invalid OAuth authorization URL")?;
        let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(self.verifier.as_bytes()));
        url.query_pairs_mut().extend_pairs([
            ("access_type", "offline"),
            ("client_id", SUBSCRIPTION_CLIENT_ID),
            ("code_challenge", challenge.as_str()),
            ("code_challenge_method", "S256"),
            ("prompt", "consent"),
            ("redirect_uri", self.redirect_uri.as_str()),
            ("response_type", "code"),
            ("scope", SCOPES),
            ("state", self.state.as_str()),
        ]);
        Ok(url.into())
    }

    pub fn state(&self) -> &str {
        &self.state
    }

    pub fn redirect_uri(&self) -> &str {
        &self.redirect_uri
    }

    fn callback_code(&self, callback: &str) -> Result<String, String> {
        let callback = callback.trim();
        if callback.is_empty()
            || callback
                .chars()
                .any(|ch| ch.is_whitespace() || ch.is_control())
        {
            return Err("paste the Antigravity authorization code or full callback URL".into());
        }
        if !callback.contains([':', '?', '#', '&', '=']) {
            return Ok(callback.to_owned());
        }
        let callback = Url::parse(callback)
            .map_err(|_| "paste the Antigravity authorization code or full callback URL")?;
        let redirect = Url::parse(&self.redirect_uri).map_err(|_| "invalid redirect URI")?;
        if callback.scheme() != redirect.scheme()
            || callback.host_str() != redirect.host_str()
            || callback.port_or_known_default() != redirect.port_or_known_default()
            || callback.path() != redirect.path()
            || !callback.username().is_empty()
            || callback.password().is_some()
            || callback.fragment().is_some()
        {
            return Err("the Antigravity callback URL does not match this login".into());
        }
        let mut state = None;
        let mut code = None;
        let mut error = None;
        for (key, value) in callback.query_pairs() {
            let field = match key.as_ref() {
                "state" => &mut state,
                "code" => &mut code,
                "error" => &mut error,
                _ => continue,
            };
            if field.replace(value.into_owned()).is_some() {
                return Err("the Antigravity callback contains duplicate OAuth parameters".into());
            }
        }
        if state.as_deref() != Some(self.state.as_str()) {
            return Err("Antigravity OAuth state mismatch; start a new login".into());
        }
        if error.is_some() {
            return Err("Google declined or cancelled the Antigravity OAuth login".into());
        }
        code.filter(|code| !code.trim().is_empty())
            .ok_or_else(|| "the Antigravity callback has no authorization code".into())
    }

    pub async fn exchange(
        &self,
        authorization_response: &str,
        sender: Arc<dyn Sender>,
    ) -> Result<SubscriptionCredentials, String> {
        let code = self.callback_code(authorization_response)?;
        if self.exchanged.swap(true, Ordering::AcqRel) {
            return Err("this Antigravity login was already exchanged or has an uncertain outcome; start a new login".into());
        }
        let started = now();
        let token = wire::token(
            sender.as_ref(),
            &[
                ("client_id", SUBSCRIPTION_CLIENT_ID),
                ("client_secret", CLIENT_SECRET),
                ("grant_type", "authorization_code"),
                ("code", &code),
                ("redirect_uri", &self.redirect_uri),
                ("code_verifier", &self.verifier),
            ],
        )
        .await
        .map_err(wire::WireError::into_message)?;
        let refresh_token = token
            .refresh_token
            .clone()
            .filter(|token| !token.trim().is_empty())
            .ok_or_else(|| {
                "Google returned no refresh token; start a new login with consent".to_owned()
            })?;
        let expires_at = token
            .expiry(started)
            .map_err(wire::WireError::into_message)?;
        let subject = token.subject()?;
        let project = wire::discover_project(sender.as_ref(), &token.access_token).await?;
        let credentials = SubscriptionCredentials {
            access_token: token.access_token,
            refresh_token,
            expires_at,
            project,
            subject,
        };
        credentials.validate()?;
        Ok(credentials)
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct ResolvedAuth {
    pub(crate) access_token: String,
    pub(crate) project: String,
}

impl ResolvedAuth {
    fn from_credentials(credentials: &SubscriptionCredentials) -> Self {
        Self {
            access_token: credentials.access_token.clone(),
            project: credentials.project.clone(),
        }
    }
}

enum PersistOutcome {
    Token(ResolvedAuth),
    Retry(SubscriptionCredentials),
}

type Pending = Shared<oneshot::Receiver<Result<ResolvedAuth, String>>>;

#[derive(Clone)]
enum TokenState {
    Ready(SubscriptionCredentials),
    Rejected(SubscriptionCredentials),
    Refreshing(Pending),
    Unsaved {
        previous: SubscriptionCredentials,
        credentials: SubscriptionCredentials,
    },
    Refused {
        credentials: SubscriptionCredentials,
        error: String,
    },
}

pub(crate) enum SearchModelError {
    Fetch(String),
    Missing,
}

enum SubjectBinding {
    Compatible(Option<String>),
    Required(String),
}

struct Inner {
    project: String,
    state: Atom<TokenState>,
    sender: Arc<dyn Sender>,
    flight: SingleFlight<Result<ResolvedAuth, String>>,
    search_model: Atom<Option<(String, String)>>,
    store: Atom<Option<SubscriptionStore>>,
    subject: SubjectBinding,
}

#[derive(Clone)]
pub struct SubscriptionAuth {
    inner: Arc<Inner>,
}

impl PartialEq for SubscriptionAuth {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Eq for SubscriptionAuth {}

impl fmt::Debug for SubscriptionAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubscriptionAuth")
            .field("project", &self.inner.project)
            .finish_non_exhaustive()
    }
}

impl SubscriptionAuth {
    pub fn new(credentials: SubscriptionCredentials, sender: Arc<dyn Sender>) -> Self {
        Self::bound(credentials, sender, SubjectBinding::Compatible(None))
    }

    fn bound(
        credentials: SubscriptionCredentials,
        sender: Arc<dyn Sender>,
        subject: SubjectBinding,
    ) -> Self {
        Self {
            inner: Arc::new(Inner {
                project: credentials.project.clone(),
                state: Atom::new(TokenState::Ready(credentials)),
                sender,
                flight: SingleFlight::default(),
                search_model: Atom::new(None),
                store: Atom::new(None),
                subject,
            }),
        }
    }

    fn subject<'a>(&'a self, credentials: &'a SubscriptionCredentials) -> Option<&'a str> {
        match &self.inner.subject {
            SubjectBinding::Required(subject) => Some(subject),
            SubjectBinding::Compatible(held) => credentials.subject.as_deref().or(held.as_deref()),
        }
    }

    #[must_use]
    pub fn with_store(self, store: SubscriptionStore) -> Self {
        self.inner.store.set(Some(store));
        self
    }

    pub async fn discover(
        configured: Option<PathBuf>,
        lookup: &(dyn Fn(&str) -> Option<String> + Sync),
        sender: Arc<dyn Sender>,
    ) -> Result<Self, String> {
        Self::discover_held(configured, None, lookup, sender).await
    }

    pub(crate) async fn discover_held(
        configured: Option<PathBuf>,
        subject: Option<String>,
        lookup: &(dyn Fn(&str) -> Option<String> + Sync),
        sender: Arc<dyn Sender>,
    ) -> Result<Self, String> {
        SubscriptionStore::locate(configured, lookup)?
            .load_auth_held(sender, subject)
            .await
    }

    pub fn project(&self) -> &str {
        &self.inner.project
    }

    pub async fn available_models(&self) -> Result<serde_json::Value, String> {
        let resolved = self.resolve_auth().await?;
        wire::available_models(
            self.inner.sender.as_ref(),
            &resolved.access_token,
            &resolved.project,
        )
        .await
    }

    pub async fn quota_summary(&self) -> Result<serde_json::Value, String> {
        let resolved = self.resolve_auth().await?;
        wire::quota_summary(
            self.inner.sender.as_ref(),
            &resolved.access_token,
            &resolved.project,
        )
        .await
    }

    pub(crate) async fn web_search_model(&self) -> Result<String, SearchModelError> {
        let resolved = self.resolve_auth().await.map_err(SearchModelError::Fetch)?;
        if let Some(model) = self.inner.search_model.read(|cached| {
            cached
                .as_ref()
                .filter(|(project, _)| *project == resolved.project)
                .map(|(_, model)| model.clone())
        }) {
            return Ok(model);
        }
        let catalog = wire::available_models(
            self.inner.sender.as_ref(),
            &resolved.access_token,
            &resolved.project,
        )
        .await
        .map_err(SearchModelError::Fetch)?;
        let model = catalog
            .get("webSearchModelIds")
            .and_then(|ids| ids.get(0))
            .and_then(serde_json::Value::as_str)
            .filter(|id| !id.trim().is_empty())
            .map(str::to_owned)
            .ok_or(SearchModelError::Missing)?;
        self.inner
            .search_model
            .set(Some((resolved.project, model.clone())));
        Ok(model)
    }

    pub async fn token(&self) -> Result<String, String> {
        self.resolve_auth()
            .await
            .map(|resolved| resolved.access_token)
    }

    pub(crate) async fn resolve_auth(&self) -> Result<ResolvedAuth, String> {
        self.inner.flight.run(|| self.resolve()).await
    }

    fn store(&self) -> Option<SubscriptionStore> {
        self.inner.store.read(Clone::clone)
    }

    async fn resolve(&self) -> Result<ResolvedAuth, String> {
        let (known, refused) = match self.inner.state.read(Clone::clone) {
            TokenState::Ready(credentials) => {
                credentials.validate()?;
                if credentials.fresh()
                    && let Some(resolved) = self.check_ready_reload(&credentials).await?
                {
                    return Ok(resolved);
                }
                (credentials, None)
            }
            TokenState::Rejected(credentials) => (credentials, None),
            TokenState::Unsaved {
                previous,
                credentials,
            } => match self.persist(previous, credentials).await? {
                PersistOutcome::Token(resolved) => return Ok(resolved),
                PersistOutcome::Retry(disk) => {
                    self.inner.state.set(TokenState::Rejected(disk.clone()));
                    (disk, None)
                }
            },
            TokenState::Refreshing(pending) => return joined(pending).await,
            TokenState::Refused { credentials, error } => (credentials, Some(error)),
        };
        self.refresh_or_reload(known, refused).await
    }

    async fn refresh_or_reload(
        &self,
        known: SubscriptionCredentials,
        refused: Option<String>,
    ) -> Result<ResolvedAuth, String> {
        let store = self.store();
        #[cfg(not(target_family = "wasm"))]
        let lock = match &store {
            Some(store) => store.refresh_lock().await?,
            None => None,
        };
        let skip_reload = mutated(Mutation::SubscriptionCasDeadlocks)
            || (refused.is_some() && mutated(Mutation::SubscriptionLoginReloadSkipped));
        let credentials = match store {
            Some(store) if !skip_reload => self.same_account(&known, store.load().await?)?,
            _ => known.clone(),
        };
        if credentials != known && credentials.fresh() && self.adopt(&credentials) {
            return Ok(ResolvedAuth::from_credentials(&credentials));
        }
        if let Some(error) = refused
            && credentials.refresh_token == known.refresh_token
        {
            return Err(error);
        }
        let (send, receive) = oneshot::channel();
        let pending = receive.shared();
        self.inner
            .state
            .set(TokenState::Refreshing(pending.clone()));
        if mutated(Mutation::SubscriptionCancelDeadlocks)
            || mutated(Mutation::SubscriptionCancelDropsRotation)
        {
            if mutated(Mutation::SubscriptionCancelDropsRotation) {
                self.inner
                    .state
                    .set(TokenState::Rejected(credentials.clone()));
            }
            return self.refresh(credentials).await;
        }
        let auth = self.clone();
        crate::detach(async move {
            #[cfg(not(target_family = "wasm"))]
            let _lock = lock;
            let _ = send.send(auth.refresh(credentials).await);
        });
        joined(pending).await
    }

    fn ready(&self, credentials: SubscriptionCredentials) -> ResolvedAuth {
        let resolved = ResolvedAuth::from_credentials(&credentials);
        self.inner.state.set(TokenState::Ready(credentials));
        resolved
    }

    async fn check_ready_reload(
        &self,
        credentials: &SubscriptionCredentials,
    ) -> Result<Option<ResolvedAuth>, String> {
        if !mutated(Mutation::SubscriptionLoginReloadSkipped)
            && let Some(store) = self.store()
        {
            let disk = self.same_account(credentials, store.load().await?)?;
            if should_adopt_over_ready(credentials, &disk) {
                return Ok(self
                    .adopt(&disk)
                    .then(|| ResolvedAuth::from_credentials(&disk)));
            }
            if !disk.fresh() && disk.refresh_token != credentials.refresh_token {
                return Ok(None);
            }
        }
        let still_ready = self.inner.state.read(|state| {
            matches!(state, TokenState::Ready(current) if current.access_token == credentials.access_token)
        });
        Ok(
            (still_ready || mutated(Mutation::SubscriptionReadyInvalidateRace))
                .then(|| ResolvedAuth::from_credentials(credentials)),
        )
    }

    fn adopt(&self, disk: &SubscriptionCredentials) -> bool {
        self.inner.state.update(|state| match state {
            TokenState::Ready(_) => {
                *state = TokenState::Ready(disk.clone());
                true
            }
            TokenState::Rejected(rejected)
            | TokenState::Refused {
                credentials: rejected,
                ..
            } if rejected.access_token != disk.access_token => {
                *state = TokenState::Ready(disk.clone());
                true
            }
            _ => false,
        })
    }

    fn same_account(
        &self,
        held: &SubscriptionCredentials,
        stored: SubscriptionCredentials,
    ) -> Result<SubscriptionCredentials, String> {
        let same = match (self.subject(held), stored.subject.as_deref()) {
            (Some(held), Some(stored)) => held == stored,
            _ if matches!(self.inner.subject, SubjectBinding::Required(_)) => false,
            _ => stored.project == self.inner.project,
        };
        if same {
            Ok(stored)
        } else {
            Err(ACCOUNT_CHANGED.into())
        }
    }

    async fn refresh(
        &self,
        mut credentials: SubscriptionCredentials,
    ) -> Result<ResolvedAuth, String> {
        for _ in 0..REFRESH_ATTEMPTS_MAX {
            let outcome = match self.renew(&credentials).await {
                Ok(renewed) => self.persist(credentials, renewed).await?,
                Err(wire::WireError::InvalidGrant(error)) => {
                    match self.recheck_invalid_grant(&credentials).await {
                        Ok(Some(outcome)) => outcome,
                        result => {
                            self.inner.state.set(TokenState::Refused {
                                credentials,
                                error: error.clone(),
                            });
                            return Err(result.err().unwrap_or(error));
                        }
                    }
                }
                Err(wire::WireError::Refused(error)) => {
                    self.inner.state.set(TokenState::Refused {
                        credentials,
                        error: error.clone(),
                    });
                    return Err(error);
                }
                Err(
                    wire::WireError::Transient(error) | wire::WireError::InvalidResponse(error),
                ) => {
                    if mutated(Mutation::SubscriptionTransientLatched) {
                        self.inner.state.set(TokenState::Refused {
                            credentials,
                            error: error.clone(),
                        });
                    } else {
                        self.inner.state.set(TokenState::Rejected(credentials));
                    }
                    return Err(error);
                }
            };
            match outcome {
                PersistOutcome::Token(resolved) => return Ok(resolved),
                PersistOutcome::Retry(disk) => credentials = disk,
            }
        }
        self.inner.state.set(TokenState::Rejected(credentials));
        Err("Antigravity credentials kept changing in another session; retry the request".into())
    }

    async fn recheck_invalid_grant(
        &self,
        credentials: &SubscriptionCredentials,
    ) -> Result<Option<PersistOutcome>, String> {
        let Some(store) = self.store() else {
            return Ok(None);
        };
        let mut delays = INVALID_GRANT_RECHECK_DELAYS_MS.into_iter();
        loop {
            let disk = self.same_account(credentials, store.load().await?)?;
            if adoptable_fresh(&disk, &credentials.access_token) {
                return Ok(Some(PersistOutcome::Token(self.ready(disk))));
            }
            if disk.refresh_token != credentials.refresh_token {
                return Ok(Some(PersistOutcome::Retry(disk)));
            }
            let Some(delay_ms) = delays.next() else {
                return Ok(None);
            };
            if mutated(Mutation::SubscriptionInvalidGrantPremature) {
                return Ok(None);
            }
            nanocode_platform::sleep(Duration::from_millis(delay_ms)).await;
        }
    }

    async fn renew(
        &self,
        credentials: &SubscriptionCredentials,
    ) -> Result<SubscriptionCredentials, wire::WireError> {
        let started = now();
        let token = wire::token(
            self.inner.sender.as_ref(),
            &[
                ("client_id", SUBSCRIPTION_CLIENT_ID),
                ("client_secret", CLIENT_SECRET),
                ("grant_type", "refresh_token"),
                ("refresh_token", &credentials.refresh_token),
            ],
        )
        .await?;
        let expires_at = token.expiry(started)?;
        let subject = match (
            token.subject().map_err(wire::WireError::InvalidResponse)?,
            self.subject(credentials),
        ) {
            (Some(answered), Some(held)) if answered != held => {
                return Err(wire::WireError::Refused(ACCOUNT_CHANGED.into()));
            }
            (answered, _) => answered.or_else(|| credentials.subject.clone()),
        };
        let renewed = SubscriptionCredentials {
            access_token: token.access_token,
            refresh_token: token
                .refresh_token
                .filter(|refresh_token| !refresh_token.trim().is_empty())
                .unwrap_or_else(|| credentials.refresh_token.clone()),
            expires_at,
            project: credentials.project.clone(),
            subject,
        };
        renewed
            .validate()
            .map_err(wire::WireError::InvalidResponse)?;
        Ok(renewed)
    }

    async fn persist(
        &self,
        previous: SubscriptionCredentials,
        credentials: SubscriptionCredentials,
    ) -> Result<PersistOutcome, String> {
        let Some(store) = self.store() else {
            return Ok(PersistOutcome::Token(self.ready(credentials)));
        };
        let mut expected = previous.clone();
        let saved = async {
            for _ in 0..PERSIST_CAS_ATTEMPTS_MAX {
                match store
                    .replace(&expected, &credentials, &self.inner.subject)
                    .await?
                {
                    ReplaceOutcome::Saved => return Ok(None),
                    ReplaceOutcome::Conflict => {
                        if mutated(Mutation::SubscriptionCasDeadlocks) {
                            return Err(
                                "Antigravity credentials changed in another session".to_owned()
                            );
                        }
                        let disk = self.same_account(&credentials, store.load().await?)?;
                        if !mutated(Mutation::SubscriptionCasDropsRotation)
                            && should_overwrite_conflict(&previous, &credentials, &disk)
                        {
                            expected = disk;
                            continue;
                        }
                        return Ok(Some(disk));
                    }
                }
            }
            Err(
                "Antigravity credentials kept changing in another session; retry the request"
                    .into(),
            )
        }
        .await;
        let saved = match saved {
            Ok(None) if credentials.expires_at > now() => credentials,
            Ok(None) => return Ok(PersistOutcome::Retry(credentials)),
            Ok(Some(disk)) if adoptable_fresh(&disk, &previous.access_token) => disk,
            Ok(Some(disk)) => return Ok(PersistOutcome::Retry(disk)),
            Err(error) => {
                self.inner.state.set(TokenState::Unsaved {
                    previous: expected,
                    credentials,
                });
                return Err(error);
            }
        };
        Ok(PersistOutcome::Token(self.ready(saved)))
    }

    pub fn invalidate(&self, rejected: &str) {
        self.inner.state.update(|state| {
            if let TokenState::Ready(credentials) = state
                && credentials.access_token == rejected
            {
                *state = TokenState::Rejected(credentials.clone());
            }
        });
    }
}

async fn joined(pending: Pending) -> Result<ResolvedAuth, String> {
    pending.await.unwrap_or_else(|_| {
        Err(
            "Antigravity token refresh was interrupted and its outcome is unknown; sign in again"
                .into(),
        )
    })
}

fn random_secret<const N: usize>() -> Result<String, String> {
    let mut bytes = [0; N];
    nanocode_platform::fill_random(&mut bytes)
        .map_err(|_| "could not generate secure Antigravity OAuth randomness".to_owned())?;
    Ok(URL_SAFE_NO_PAD.encode(bytes))
}

fn adoptable_fresh(disk: &SubscriptionCredentials, rejected_access_token: &str) -> bool {
    disk.fresh() && rejected_access_token != disk.access_token
}

fn should_adopt_over_ready(
    current: &SubscriptionCredentials,
    disk: &SubscriptionCredentials,
) -> bool {
    disk.fresh()
        && disk != current
        && (disk.refresh_token != current.refresh_token
            || disk.project != current.project
            || disk.expires_at >= current.expires_at)
}

fn should_overwrite_conflict(
    previous: &SubscriptionCredentials,
    proposed: &SubscriptionCredentials,
    disk: &SubscriptionCredentials,
) -> bool {
    if proposed.refresh_token == previous.refresh_token {
        return false;
    }
    if disk.project != previous.project || (disk.subject.is_some() && proposed.subject.is_none()) {
        return false;
    }
    if disk.refresh_token == previous.refresh_token {
        return true;
    }
    proposed.expires_at > disk.expires_at
}

fn now() -> u64 {
    nanocode_platform::unix_millis() / 1000
}
