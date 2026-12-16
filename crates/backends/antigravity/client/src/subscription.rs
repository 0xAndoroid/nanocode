pub(crate) mod storage;
mod wire;

pub use storage::{
    SubscriptionStorage, SubscriptionStore, SubscriptionToken, antigravity_account_file,
    antigravity_account_file_in, antigravity_signed_in_accounts, validate_account_name,
};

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

pub const SUBSCRIPTION_REDIRECT_URI: &str = "https://antigravity.google/oauth-callback";
pub const SUBSCRIPTION_STATE_FILE: &str = "antigravity-subscription.json";
pub const SUBSCRIPTION_ACCOUNTS_DIR: &str = "antigravity-accounts";
pub const SUBSCRIPTION_CLIENT_ID: &str =
    "1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com";
const CLIENT_SECRET: &str = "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";
const AUTHORIZE_URL: &str = "https://accounts.google.com/o/oauth2/auth";
const TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
const SCOPES: &str = "https://www.googleapis.com/auth/cloud-platform https://www.googleapis.com/auth/userinfo.email https://www.googleapis.com/auth/userinfo.profile https://www.googleapis.com/auth/cclog https://www.googleapis.com/auth/experimentsandconfigs https://www.googleapis.com/auth/aicode openid";
const REFRESH_MARGIN_SECONDS: u64 = 60;
const STATE_RANDOM_BYTES: usize = 16;
const PKCE_RANDOM_BYTES: usize = 32;

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubscriptionCredentials {
    pub access_token: String,
    pub refresh_token: String,
    pub expires_at: u64,
    pub project: String,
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

    fn remaining(&self) -> u64 {
        self.expires_at.saturating_sub(now())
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
        .await?;
        let refresh_token = token
            .refresh_token
            .clone()
            .filter(|token| !token.trim().is_empty())
            .ok_or_else(|| {
                "Google returned no refresh token; start a new login with consent".to_owned()
            })?;
        let expires_at = token.expiry(started)?;
        let project = wire::discover_project(sender.as_ref(), &token.access_token).await?;
        let credentials = SubscriptionCredentials {
            access_token: token.access_token,
            refresh_token,
            expires_at,
            project,
        };
        credentials.validate()?;
        Ok(credentials)
    }
}

type Injected = Arc<dyn Fn() -> Result<(String, String), String> + Send + Sync>;
type Pending = Shared<oneshot::Receiver<Result<(String, u64), String>>>;

#[derive(Clone)]
enum TokenState {
    Injected(Injected),
    Ready(SubscriptionCredentials),
    Rejected(SubscriptionCredentials),
    Refreshing(Pending),
    Unsaved {
        previous: SubscriptionCredentials,
        credentials: SubscriptionCredentials,
    },
    Failed(String),
}

struct Inner {
    project: String,
    state: Atom<TokenState>,
    sender: Arc<dyn Sender>,
    flight: SingleFlight<Result<(String, u64), String>>,
    store: Atom<Option<SubscriptionStore>>,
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
        Self::from_state(
            credentials.project.clone(),
            TokenState::Ready(credentials),
            sender,
        )
    }

    pub fn injected(
        sender: Arc<dyn Sender>,
        snapshot: impl Fn() -> Result<(String, String), String> + Send + Sync + 'static,
    ) -> Self {
        Self::from_state(
            String::new(),
            TokenState::Injected(Arc::new(snapshot)),
            sender,
        )
    }

    fn from_state(project: String, state: TokenState, sender: Arc<dyn Sender>) -> Self {
        Self {
            inner: Arc::new(Inner {
                project,
                state: Atom::new(state),
                sender,
                flight: SingleFlight::default(),
                store: Atom::new(None),
            }),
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
        SubscriptionStore::locate(configured, lookup)?
            .load_auth(sender)
            .await
    }

    pub fn project(&self) -> &str {
        &self.inner.project
    }

    pub async fn available_models(&self) -> Result<serde_json::Value, String> {
        let (token, project) = self.snapshot().await?;
        wire::available_models(self.inner.sender.as_ref(), &token, &project).await
    }

    pub(crate) fn is_injected(&self) -> bool {
        self.inner
            .state
            .read(|state| matches!(state, TokenState::Injected(_)))
    }

    pub(crate) async fn snapshot(&self) -> Result<(String, String), String> {
        if let TokenState::Injected(snapshot) = &*self.inner.state.get() {
            return snapshot();
        }
        let (token, _) = self.inner.flight.run(|| self.resolve()).await?;
        Ok((token, self.project().to_owned()))
    }

    pub async fn token(&self) -> Result<String, String> {
        self.snapshot().await.map(|(token, _)| token)
    }

    async fn resolve(&self) -> Result<(String, u64), String> {
        let credentials = match self.inner.state.read(Clone::clone) {
            TokenState::Injected(_) => return Err("cannot refresh an injected token".into()),
            TokenState::Ready(credentials) => {
                credentials.validate()?;
                if credentials.remaining() > REFRESH_MARGIN_SECONDS {
                    return Ok((credentials.access_token, credentials.expires_at));
                }
                credentials
            }
            TokenState::Rejected(credentials) => credentials,
            TokenState::Unsaved {
                previous,
                credentials,
            } => return self.persist(previous, credentials).await,
            TokenState::Refreshing(pending) => return joined(pending).await,
            TokenState::Failed(error) => return Err(error),
        };
        #[cfg(not(target_family = "wasm"))]
        let lock = if let Some(store) = self.inner.store.read(Clone::clone) {
            let lock = store.refresh_lock().await?;
            if lock.is_some() {
                let current = store.load().await?;
                if current != credentials {
                    if current.project != credentials.project || current.remaining() == 0 {
                        return Err("Antigravity login changed; reload credentials".into());
                    }
                    self.inner.state.set(TokenState::Ready(current.clone()));
                    return Ok((current.access_token, current.expires_at));
                }
            }
            lock
        } else {
            None
        };
        let (send, receive) = oneshot::channel();
        let pending = receive.shared();
        self.inner
            .state
            .set(TokenState::Refreshing(pending.clone()));
        let auth = self.clone();
        crate::detach(async move {
            #[cfg(not(target_family = "wasm"))]
            let _lock = lock;
            let _ = send.send(auth.refresh(credentials).await);
        });
        joined(pending).await
    }

    async fn refresh(&self, credentials: SubscriptionCredentials) -> Result<(String, u64), String> {
        let started = now();
        let result = wire::token(
            self.inner.sender.as_ref(),
            &[
                ("client_id", SUBSCRIPTION_CLIENT_ID),
                ("client_secret", CLIENT_SECRET),
                ("grant_type", "refresh_token"),
                ("refresh_token", &credentials.refresh_token),
            ],
        )
        .await;
        let refreshed = result.and_then(|token| {
            let expires_at = token.expiry(started)?;
            let refreshed = SubscriptionCredentials {
                access_token: token.access_token,
                refresh_token: token
                    .refresh_token
                    .unwrap_or_else(|| credentials.refresh_token.clone()),
                expires_at,
                project: credentials.project.clone(),
            };
            refreshed.validate()?;
            Ok(refreshed)
        });
        match refreshed {
            Ok(refreshed) => {
                self.inner.state.set(TokenState::Unsaved {
                    previous: credentials.clone(),
                    credentials: refreshed.clone(),
                });
                self.persist(credentials, refreshed).await
            }
            Err(error) => {
                if error.contains("invalid_grant") || error.contains("sign in again") {
                    self.inner.state.set(TokenState::Failed(error.clone()));
                } else {
                    self.inner.state.set(TokenState::Rejected(credentials));
                }
                Err(error)
            }
        }
    }

    async fn persist(
        &self,
        previous: SubscriptionCredentials,
        credentials: SubscriptionCredentials,
    ) -> Result<(String, u64), String> {
        if let Some(store) = self.inner.store.read(Clone::clone) {
            store.replace(&previous, &credentials).await?;
        }
        self.inner.state.set(TokenState::Ready(credentials.clone()));
        Ok((credentials.access_token, credentials.expires_at))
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

async fn joined(pending: Pending) -> Result<(String, u64), String> {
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

fn now() -> u64 {
    nanocode_platform::unix_millis() / 1000
}
