use std::{
    fmt,
    future::{Future, ready},
    pin::Pin,
    sync::Arc,
    time::Duration,
};

#[cfg(not(target_family = "wasm"))]
mod chatgpt;
mod pool;
mod subscription;

#[cfg(not(target_family = "wasm"))]
pub use chatgpt::{
    ChatGptAuthError, ChatGptAuthStatus, ChatGptLogin, chatgpt_access_token, chatgpt_auth_status,
    chatgpt_stored_account_id, load_chatgpt_auth, logout_chatgpt, resolve_chatgpt_auth_status,
};
pub use subscription::{
    ChatGptCredential, ChatGptCredentialSeed, ChatGptLoginStatus, ChatGptSubscription,
    ChatGptSubscriptionError, ChatGptSubscriptionHost, SubscriptionCommit, SubscriptionFuture,
    SubscriptionHostError, SubscriptionHttpRequest, SubscriptionHttpResponse,
    SubscriptionStoreValue,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OpenAiAuthMode {
    ApiKey,

    ChatGpt,
}

impl OpenAiAuthMode {
    #[must_use]
    pub const fn supports_stored_responses(self) -> bool {
        matches!(self, Self::ApiKey)
    }

    #[must_use]
    pub const fn default_api_base_url(self) -> &'static str {
        match self {
            Self::ApiKey => "https://api.openai.com/v1",
            Self::ChatGpt => "https://chatgpt.com/backend-api/codex",
        }
    }

    #[must_use]
    pub const fn default_websocket_url(self) -> &'static str {
        match self {
            Self::ApiKey => "wss://api.openai.com/v1/responses",
            Self::ChatGpt => "wss://chatgpt.com/backend-api/codex/responses",
        }
    }
}

#[derive(Clone)]
pub struct OpenAiAuthSnapshot {
    mode: OpenAiAuthMode,
    bearer: Arc<str>,
    account_id: Option<Arc<str>>,
    fedramp: bool,
    revision: u64,
}

impl OpenAiAuthSnapshot {
    #[doc(hidden)]
    #[must_use]
    pub fn new(
        mode: OpenAiAuthMode,
        bearer: impl Into<Arc<str>>,
        account_id: Option<impl Into<Arc<str>>>,
        fedramp: bool,
        revision: u64,
    ) -> Self {
        Self {
            mode,
            bearer: bearer.into(),
            account_id: account_id.map(Into::into),
            fedramp,
            revision,
        }
    }

    #[must_use]
    pub const fn mode(&self) -> OpenAiAuthMode {
        self.mode
    }

    #[doc(hidden)]
    #[must_use]
    pub fn bearer(&self) -> &str {
        &self.bearer
    }

    pub(crate) const fn shared_bearer(&self) -> &Arc<str> {
        &self.bearer
    }

    #[must_use]
    pub fn sends_bearer(&self) -> bool {
        !self.bearer.is_empty()
    }

    #[must_use]
    pub fn account_id(&self) -> Option<&str> {
        self.account_id.as_deref()
    }

    #[must_use]
    pub const fn is_fedramp(&self) -> bool {
        self.fedramp
    }

    #[doc(hidden)]
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }
}

impl fmt::Debug for OpenAiAuthSnapshot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiAuthSnapshot")
            .field("mode", &self.mode)
            .field("bearer", &"[redacted]")
            .field("account_id", &self.account_id)
            .field("fedramp", &self.fedramp)
            .field("revision", &self.revision)
            .finish()
    }
}

#[derive(Clone, Debug)]
pub enum OpenAiAuthError {
    Empty,

    Unavailable(Arc<str>),

    AccountChanged,

    LoginRequired(Arc<str>),

    Refresh(Arc<str>),
}

impl std::fmt::Display for OpenAiAuthError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => formatter.write_str("OpenAI credentials are empty"),
            Self::Unavailable(value) => {
                write!(formatter, "OpenAI credentials are unavailable: {value}")
            }
            Self::AccountChanged => {
                formatter.write_str("the stored ChatGPT account changed while the agent was active")
            }
            Self::LoginRequired(value) => write!(
                formatter,
                "ChatGPT authorization must be refreshed by logging in again: {value}"
            ),
            Self::Refresh(value) => write!(
                formatter,
                "failed to refresh ChatGPT authorization: {value}"
            ),
        }
    }
}

impl std::error::Error for OpenAiAuthError {}

#[cfg(not(target_family = "wasm"))]
pub type OpenAiAuthFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
#[cfg(target_family = "wasm")]
pub type OpenAiAuthFuture<'a, T> = Pin<Box<dyn Future<Output = T> + 'a>>;

#[doc(hidden)]
pub trait OpenAiAuthSource: Send + Sync {
    fn validate(&self) -> Result<(), OpenAiAuthError>;

    fn snapshot(&self) -> OpenAiAuthFuture<'_, Result<OpenAiAuthSnapshot, OpenAiAuthError>>;

    fn recover_unauthorized(
        &self,
        rejected: &OpenAiAuthSnapshot,
    ) -> OpenAiAuthFuture<'_, Result<(), OpenAiAuthError>>;

    fn recover_throttled(
        &self,
        _rejected: &OpenAiAuthSnapshot,
        _wait: Option<Duration>,
    ) -> OpenAiAuthFuture<'_, Result<bool, OpenAiAuthError>> {
        Box::pin(ready(Ok(false)))
    }
}

#[derive(Clone)]
pub struct OpenAiAuth {
    mode: OpenAiAuthMode,
    source: Arc<dyn OpenAiAuthSource>,
    gateway_managed: bool,
}

impl OpenAiAuth {
    #[must_use]
    pub fn api_key(api_key: impl Into<Arc<str>>) -> Self {
        let source = ApiKeyAuth {
            api_key: api_key.into(),
        };
        Self {
            mode: OpenAiAuthMode::ApiKey,
            source: Arc::new(source),
            gateway_managed: false,
        }
    }

    #[doc(hidden)]
    #[must_use]
    pub fn managed_api_key(source: Arc<dyn OpenAiAuthSource>) -> Self {
        Self {
            mode: OpenAiAuthMode::ApiKey,
            source,
            gateway_managed: false,
        }
    }

    #[must_use]
    pub fn gateway_managed() -> Self {
        Self {
            mode: OpenAiAuthMode::ApiKey,
            source: Arc::new(GatewayManagedAuth(OpenAiAuthMode::ApiKey)),
            gateway_managed: true,
        }
    }

    #[must_use]
    pub fn host_managed_chatgpt() -> Self {
        Self {
            mode: OpenAiAuthMode::ChatGpt,
            source: Arc::new(GatewayManagedAuth(OpenAiAuthMode::ChatGpt)),
            gateway_managed: true,
        }
    }

    #[must_use]
    pub const fn is_gateway_managed(&self) -> bool {
        self.gateway_managed
    }

    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn chatgpt() -> Self {
        Self::managed_chatgpt(Arc::new(ChatGptHomeAuth::default()))
    }

    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn chatgpt_in(path: impl Into<std::path::PathBuf>) -> Self {
        Self::managed_chatgpt(Arc::new(ChatGptHomeAuth {
            home: Some(path.into()),
            ..ChatGptHomeAuth::default()
        }))
    }

    #[doc(hidden)]
    #[must_use]
    pub fn managed_chatgpt(source: Arc<dyn OpenAiAuthSource>) -> Self {
        Self {
            mode: OpenAiAuthMode::ChatGpt,
            source,
            gateway_managed: false,
        }
    }

    #[must_use]
    pub const fn mode(&self) -> OpenAiAuthMode {
        self.mode
    }

    pub fn validate(&self) -> Result<(), OpenAiAuthError> {
        self.source.validate()
    }

    pub async fn snapshot(&self) -> Result<OpenAiAuthSnapshot, OpenAiAuthError> {
        self.source.snapshot().await
    }

    pub async fn recover_unauthorized(
        &self,
        rejected: &OpenAiAuthSnapshot,
    ) -> Result<(), OpenAiAuthError> {
        self.source.recover_unauthorized(rejected).await
    }

    pub async fn recover_throttled(
        &self,
        rejected: &OpenAiAuthSnapshot,
        wait: Option<Duration>,
    ) -> Result<bool, OpenAiAuthError> {
        self.source.recover_throttled(rejected, wait).await
    }

    pub fn pool(members: Vec<Self>, cooldown: Duration) -> Result<Self, OpenAiAuthError> {
        let Some(mode) = members.first().map(Self::mode) else {
            return Err(OpenAiAuthError::Unavailable(Arc::from(
                nanocode_credential_pool::EmptyPool.to_string(),
            )));
        };
        if members.iter().any(|member| member.mode != mode) {
            return Err(OpenAiAuthError::Unavailable(Arc::from(
                "a credential pool cannot mix API keys and ChatGPT logins",
            )));
        }
        if members.iter().any(Self::is_gateway_managed) {
            return Err(OpenAiAuthError::Unavailable(Arc::from(
                "a credential pool cannot hold gateway-managed credentials",
            )));
        }
        Ok(Self {
            mode,
            source: Arc::new(pool::OpenAiAuthPool::new(members, cooldown)?),
            gateway_managed: false,
        })
    }
}

impl fmt::Debug for OpenAiAuth {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpenAiAuth")
            .field("mode", &self.mode)
            .field("gateway_managed", &self.gateway_managed)
            .finish_non_exhaustive()
    }
}

impl From<String> for OpenAiAuth {
    fn from(api_key: String) -> Self {
        Self::api_key(api_key)
    }
}

impl From<&str> for OpenAiAuth {
    fn from(api_key: &str) -> Self {
        Self::api_key(api_key.to_owned())
    }
}

#[cfg(not(target_family = "wasm"))]
const CHATGPT_AUTH_FILE: &str = "auth.json";

#[cfg(not(target_family = "wasm"))]
const CHATGPT_ACCOUNTS_DIR: &str = "chatgpt-accounts";

#[cfg(not(target_family = "wasm"))]
#[must_use]
pub fn chatgpt_auth_file(home: &std::path::Path) -> std::path::PathBuf {
    home.join(CHATGPT_AUTH_FILE)
}

#[cfg(not(target_family = "wasm"))]
pub fn chatgpt_account_file(
    home: &std::path::Path,
    name: &str,
) -> std::io::Result<std::path::PathBuf> {
    if name == "default" {
        return Ok(home.join(CHATGPT_AUTH_FILE));
    }
    if !nanocode_credential_pool::is_account_name(name) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "a ChatGPT account name uses only letters, digits, '-' and '_'",
        ));
    }
    Ok(home.join(CHATGPT_ACCOUNTS_DIR).join(format!("{name}.json")))
}

#[cfg(not(target_family = "wasm"))]
pub fn chatgpt_signed_in_accounts(home: &std::path::Path) -> std::io::Result<Vec<String>> {
    let mut accounts = Vec::new();
    let default_path = home.join(CHATGPT_AUTH_FILE);
    if default_path.try_exists()? && load_chatgpt_auth(&default_path).is_ok() {
        accounts.push("default".to_owned());
    }
    for (name, path) in chatgpt_accounts(&home.join(CHATGPT_ACCOUNTS_DIR))? {
        if load_chatgpt_auth(path).is_ok() {
            accounts.push(name);
        }
    }
    Ok(accounts)
}

#[cfg(not(target_family = "wasm"))]
pub fn load_chatgpt_home_account_from(
    home: &std::path::Path,
    account: Option<&str>,
) -> Result<OpenAiAuth, OpenAiAuthError> {
    let Some(name) = account else {
        return load_chatgpt_home_from(home, false);
    };
    load_named_chatgpt_account(home, name).map(|(auth, _)| auth)
}

#[cfg(not(target_family = "wasm"))]
pub fn load_chatgpt_home_account_held_from(
    home: &std::path::Path,
    name: &str,
    expected_id: &str,
) -> Result<OpenAiAuth, OpenAiAuthError> {
    let (auth, account_id) = load_named_chatgpt_account(home, name)?;
    if account_id.as_deref() != Some(expected_id) {
        return Err(OpenAiAuthError::AccountChanged);
    }
    Ok(auth)
}

#[cfg(not(target_family = "wasm"))]
pub fn load_chatgpt_home_account_strict_from(
    home: &std::path::Path,
    name: &str,
    expected_id: &str,
) -> Result<OpenAiAuth, OpenAiAuthError> {
    load_named_chatgpt_account_with(home, name, Some(expected_id), None).map(|(auth, _)| auth)
}

#[cfg(not(target_family = "wasm"))]
pub fn load_chatgpt_home_account_held_for_sim(
    home: &std::path::Path,
    name: &str,
    expected_id: &str,
    http: nanocode_http::Client,
) -> Result<OpenAiAuth, OpenAiAuthError> {
    load_named_chatgpt_account_with(home, name, Some(expected_id), Some(http)).map(|(auth, _)| auth)
}

#[cfg(not(target_family = "wasm"))]
fn load_named_chatgpt_account(
    home: &std::path::Path,
    name: &str,
) -> Result<(OpenAiAuth, Option<Arc<str>>), OpenAiAuthError> {
    load_named_chatgpt_account_with(home, name, None, None)
}

#[cfg(not(target_family = "wasm"))]
fn load_named_chatgpt_account_with(
    home: &std::path::Path,
    name: &str,
    expected_id: Option<&str>,
    http: Option<nanocode_http::Client>,
) -> Result<(OpenAiAuth, Option<Arc<str>>), OpenAiAuthError> {
    let path = chatgpt_account_file(home, name)
        .map_err(|error| OpenAiAuthError::Unavailable(Arc::from(error.to_string())))?;
    chatgpt::load_chatgpt_auth_with_id(path, expected_id, http, false).map_err(|error| {
        OpenAiAuthError::LoginRequired(Arc::from(format!(
            "ChatGPT account '{name}' is not signed in ({error}); run `nc login codex --account {name}`"
        )))
    })
}

#[cfg(not(target_family = "wasm"))]
fn chatgpt_accounts(
    directory: &std::path::Path,
) -> std::io::Result<Vec<(String, std::path::PathBuf)>> {
    let entries = match std::fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut accounts = Vec::new();
    for entry in entries {
        let path = entry?.path();
        if path
            .extension()
            .is_some_and(|extension| extension == "json")
            && let Some(name) = path.file_stem().and_then(|stem| stem.to_str())
            && nanocode_credential_pool::is_account_name(name)
        {
            accounts.push((name.to_owned(), path));
        }
    }
    accounts.sort_unstable();
    Ok(accounts)
}

#[cfg(not(target_family = "wasm"))]
fn load_chatgpt_home(home: Option<std::path::PathBuf>) -> Result<OpenAiAuth, OpenAiAuthError> {
    if let Some(home) = home {
        return load_chatgpt_home_from(&home, true);
    }
    let home = nanocode_home::AgentHome::from_env()
        .map_err(|error| OpenAiAuthError::Unavailable(Arc::from(error.to_string())))?;
    load_chatgpt_home_from(home.nanocode_home(), false)
}

#[cfg(not(target_family = "wasm"))]
fn load_chatgpt_home_from(
    home: &std::path::Path,
    explicit: bool,
) -> Result<OpenAiAuth, OpenAiAuthError> {
    let unavailable =
        |error: &dyn fmt::Display| OpenAiAuthError::Unavailable(Arc::from(error.to_string()));
    let hint = if explicit {
        "check the selected ChatGPT credentials directory"
    } else {
        "sign in with /login codex"
    };
    let explicit =
        explicit && !crate::sim::mutated(crate::sim::Mutation::ExplicitLoginSymlinkFollowed);
    let path = home.join(CHATGPT_AUTH_FILE);
    let directory = home.join(CHATGPT_ACCOUNTS_DIR);
    if explicit && (path.is_symlink() || directory.is_symlink()) {
        return Err(unavailable(
            &"use the directory containing the original ChatGPT login files",
        ));
    }
    let accounts = chatgpt_accounts(&directory).map_err(|error| unavailable(&error))?;
    if explicit && accounts.iter().any(|(_, path)| path.is_symlink()) {
        return Err(unavailable(
            &"use original ChatGPT account files instead of symbolic links",
        ));
    }
    let default = chatgpt::load_file(path.clone(), explicit);
    if accounts.is_empty() {
        return default.map_err(|error| {
            OpenAiAuthError::LoginRequired(Arc::from(format!("{error}; {hint}")))
        });
    }
    let mut members = Vec::with_capacity(accounts.len() + 1);
    match default {
        Ok(auth) => members.push(auth),
        Err(error) if path.exists() => {
            nanocode_trace::warn!(target: "nanocode_codex", error = %error, "skipping the default ChatGPT login");
        }
        Err(_) => {}
    }
    for (name, path) in accounts {
        match chatgpt::load_file(path, explicit) {
            Ok(auth) => members.push(auth),
            Err(error) => {
                nanocode_trace::warn!(target: "nanocode_codex", account = %name, error = %error, "skipping a ChatGPT account login");
            }
        }
    }
    match members.len() {
        0 => Err(OpenAiAuthError::LoginRequired(Arc::from(format!(
            "no ChatGPT login could be loaded; {hint}"
        )))),
        1 => Ok(members.remove(0)),
        _ => OpenAiAuth::pool(members, nanocode_credential_pool::UNHINTED_COOLDOWN),
    }
}

#[cfg(not(target_family = "wasm"))]
#[derive(Default)]
struct ChatGptHomeAuth {
    home: Option<std::path::PathBuf>,
    loaded: nanocode_sync::OnceCell<OpenAiAuth>,
}

#[cfg(not(target_family = "wasm"))]
impl ChatGptHomeAuth {
    async fn load(&self) -> Result<&OpenAiAuth, OpenAiAuthError> {
        self.loaded
            .get_or_try_init(|| async {
                let home = self.home.clone();
                nanocode_platform::spawn_blocking(move || load_chatgpt_home(home))
                    .await
                    .map_err(|error| OpenAiAuthError::Unavailable(Arc::from(error.to_string())))?
            })
            .await
    }
}

#[cfg(not(target_family = "wasm"))]
impl OpenAiAuthSource for ChatGptHomeAuth {
    fn validate(&self) -> Result<(), OpenAiAuthError> {
        Ok(())
    }

    fn snapshot(&self) -> OpenAiAuthFuture<'_, Result<OpenAiAuthSnapshot, OpenAiAuthError>> {
        Box::pin(async move { self.load().await?.snapshot().await })
    }

    fn recover_unauthorized(
        &self,
        rejected: &OpenAiAuthSnapshot,
    ) -> OpenAiAuthFuture<'_, Result<(), OpenAiAuthError>> {
        let rejected = rejected.clone();
        Box::pin(async move { self.load().await?.recover_unauthorized(&rejected).await })
    }

    fn recover_throttled(
        &self,
        rejected: &OpenAiAuthSnapshot,
        wait: Option<Duration>,
    ) -> OpenAiAuthFuture<'_, Result<bool, OpenAiAuthError>> {
        let rejected = rejected.clone();
        Box::pin(async move { self.load().await?.recover_throttled(&rejected, wait).await })
    }
}

struct GatewayManagedAuth(OpenAiAuthMode);

impl OpenAiAuthSource for GatewayManagedAuth {
    fn validate(&self) -> Result<(), OpenAiAuthError> {
        Ok(())
    }

    fn snapshot(&self) -> OpenAiAuthFuture<'_, Result<OpenAiAuthSnapshot, OpenAiAuthError>> {
        Box::pin(ready(Ok(OpenAiAuthSnapshot::new(
            self.0,
            "",
            None::<Arc<str>>,
            false,
            0,
        ))))
    }

    fn recover_unauthorized(
        &self,
        _rejected: &OpenAiAuthSnapshot,
    ) -> OpenAiAuthFuture<'_, Result<(), OpenAiAuthError>> {
        Box::pin(ready(Err(OpenAiAuthError::LoginRequired(Arc::from(
            match self.0 {
                OpenAiAuthMode::ApiKey => "the gateway rejected its configured credentials",
                OpenAiAuthMode::ChatGpt => "the host transport rejected its ChatGPT authorization",
            },
        )))))
    }
}

struct ApiKeyAuth {
    api_key: Arc<str>,
}

impl std::fmt::Debug for ApiKeyAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiKeyAuth")
            .field("api_key", &"[REDACTED]")
            .finish()
    }
}

impl OpenAiAuthSource for ApiKeyAuth {
    fn validate(&self) -> Result<(), OpenAiAuthError> {
        if self.api_key.trim().is_empty() {
            Err(OpenAiAuthError::Empty)
        } else {
            Ok(())
        }
    }

    fn snapshot(&self) -> OpenAiAuthFuture<'_, Result<OpenAiAuthSnapshot, OpenAiAuthError>> {
        let result = self.validate().map(|()| {
            OpenAiAuthSnapshot::new(
                OpenAiAuthMode::ApiKey,
                Arc::clone(&self.api_key),
                None::<Arc<str>>,
                false,
                0,
            )
        });
        Box::pin(ready(result))
    }

    fn recover_unauthorized(
        &self,
        _rejected: &OpenAiAuthSnapshot,
    ) -> OpenAiAuthFuture<'_, Result<(), OpenAiAuthError>> {
        Box::pin(ready(Err(OpenAiAuthError::LoginRequired(Arc::from(
            "the API key was rejected",
        )))))
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
#[test]
fn explicit_default_login_uses_the_primary_auth_file() {
    let home = std::env::temp_dir().join(format!("default-{}", nanocode_platform::uuid_v4()));
    assert_eq!(
        chatgpt_account_file(&home, "default").unwrap(),
        chatgpt_auth_file(&home)
    );
    assert_eq!(
        chatgpt_account_file(&home, "work").unwrap(),
        home.join("chatgpt-accounts/work.json")
    );
}
