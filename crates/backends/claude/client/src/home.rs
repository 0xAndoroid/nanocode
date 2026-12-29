use std::{
    collections::BTreeMap,
    io,
    net::Ipv4Addr,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock},
    time::Duration,
};

use nanocode_credential_pool::{UNHINTED_COOLDOWN, is_account_name};
use nanocode_executor::{TcpListener, TcpStream};
use nanocode_home::claim::lock_file;
use nanocode_http::types::header::HeaderMap;
use nanocode_io::{AsyncReadExt as _, AsyncWriteExt as _};
use nanocode_platform::Revisioned;
use nanocode_sync::Atom;
use serde::{Deserialize, Serialize};

use crate::{
    ClaudeAuthFuture, ClaudeAuthPool, ClaudeAuthProvider, ClaudeAuthUnavailable,
    subscription::{
        ClaudeIdentity, ClaudeLoginMode, ClaudeSubscription, ClaudeSubscriptionCommit,
        ClaudeSubscriptionConfig, ClaudeSubscriptionError, ClaudeSubscriptionHost,
        ClaudeSubscriptionHostError, ClaudeSubscriptionHttpRequest, ClaudeSubscriptionHttpResponse,
        ClaudeSubscriptionLock, ClaudeSubscriptionStatus, ClaudeSubscriptionStoreValue,
        ResolveError, WeakClaudeSubscription, now,
    },
};

mod login;

const FILE: &str = "claude.json";
const KEY: &str = "claude";
const ACCOUNT_PREFIX: &str = "claude/";
const CALLBACK_PATH: &str = "/callback";
const MAX_CALLBACK_BYTES: usize = 16 * 1024;
const SIGNED_IN: &str = "<!doctype html><title>nanocode</title><p>Signed in to Claude. You can close this tab and return to nanocode.</p>";
const FAILED: &str = "<!doctype html><title>nanocode</title><p>Claude sign-in failed. Return to nanocode for details.</p>";

type Subscriptions = BTreeMap<(PathBuf, String, bool), WeakClaudeSubscription>;

static SUBSCRIPTIONS: LazyLock<Atom<Subscriptions>> = LazyLock::new(Atom::default);

#[derive(Default, Deserialize, Serialize)]
struct Entry {
    revision: u64,
    payload: Option<String>,
}

pub(crate) struct HomeHost {
    path: PathBuf,
    http: nanocode_http::Client,
    pin: Option<ClaudeIdentity>,
    explicit: bool,
}

impl HomeHost {
    fn store(path: &Path, explicit: bool) -> io::Result<Revisioned> {
        let store = Revisioned::new(path);
        if explicit && !crate::sim::mutated(crate::sim::Mutation::LoginReloadSymlinkFollowed) {
            Self::check_links(path, store.current()?)?;
        }
        Ok(store)
    }

    fn check_links(path: &Path, current: u64) -> io::Result<()> {
        if path.is_symlink()
            || (current != 0 && path.with_added_extension(current.to_string()).is_symlink())
        {
            return Err(io::Error::other(
                "use the directory containing the original Claude login files",
            ));
        }
        Ok(())
    }

    fn read(path: &Path, explicit: bool) -> io::Result<BTreeMap<String, Entry>> {
        Self::parse(Self::store(path, explicit)?.read()?.bytes.as_deref())
    }

    fn parse(bytes: Option<&[u8]>) -> io::Result<BTreeMap<String, Entry>> {
        bytes.map_or_else(
            || Ok(BTreeMap::new()),
            |bytes| serde_json::from_slice(bytes).map_err(io::Error::other),
        )
    }

    fn swap(
        path: &Path,
        explicit: bool,
        key: &str,
        expected: u64,
        payload: &str,
    ) -> io::Result<ClaudeSubscriptionCommit> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        Self::store(path, explicit)?.update(|bytes| {
            let mut entries = Self::parse(bytes)?;
            let current = entries.get(key).map_or(0, |entry| entry.revision);
            if current != expected {
                return Ok((None, ClaudeSubscriptionCommit::Conflict(current)));
            }
            let revision = expected.saturating_add(1);
            entries.insert(
                key.to_owned(),
                Entry {
                    revision,
                    payload: Some(payload.to_owned()),
                },
            );
            let bytes = serde_json::to_vec(&entries).map_err(io::Error::other)?;
            Ok((Some(bytes), ClaudeSubscriptionCommit::Committed(revision)))
        })
    }
}

impl ClaudeSubscriptionHost for HomeHost {
    fn load<'a>(
        &'a self,
        key: &'a str,
    ) -> ClaudeAuthFuture<'a, Result<ClaudeSubscriptionStoreValue, ClaudeSubscriptionHostError>>
    {
        let (path, explicit) = (self.path.clone(), self.explicit);
        Box::pin(async move {
            let mut entries =
                nanocode_platform::spawn_blocking(move || Self::read(&path, explicit))
                    .await
                    .map_err(|_| ClaudeSubscriptionHostError)?
                    .map_err(|_| ClaudeSubscriptionHostError)?;
            Ok(entries
                .remove(key)
                .map_or_else(ClaudeSubscriptionStoreValue::default, |entry| {
                    ClaudeSubscriptionStoreValue {
                        revision: entry.revision,
                        payload: entry.payload,
                    }
                }))
        })
    }

    fn compare_and_swap<'a>(
        &'a self,
        key: &'a str,
        expected_revision: u64,
        payload: &'a str,
    ) -> ClaudeAuthFuture<'a, Result<ClaudeSubscriptionCommit, ClaudeSubscriptionHostError>> {
        let (path, key, payload) = (self.path.clone(), key.to_owned(), payload.to_owned());
        let explicit = self.explicit;
        Box::pin(async move {
            nanocode_platform::spawn_blocking(move || {
                Self::swap(&path, explicit, &key, expected_revision, &payload)
            })
            .await
            .map_err(|_| ClaudeSubscriptionHostError)?
            .map_err(|_| ClaudeSubscriptionHostError)
        })
    }

    fn request(
        &self,
        request: ClaudeSubscriptionHttpRequest,
    ) -> ClaudeAuthFuture<'_, Result<ClaudeSubscriptionHttpResponse, ClaudeSubscriptionHostError>>
    {
        Box::pin(async move {
            let method = nanocode_http::Method::from_bytes(request.method().as_bytes())
                .map_err(|_| ClaudeSubscriptionHostError)?;
            let mut builder = self
                .http
                .request(method, request.url())
                .headers(request.headers().clone())
                .timeout(Duration::from_millis(request.timeout_millis()));
            if !request.body().is_empty() {
                builder = builder
                    .header(nanocode_http::header::CONTENT_TYPE, request.content_type())
                    .body(request.body().to_owned());
            }
            let response = builder
                .send()
                .await
                .map(nanocode_http::decode_flate_response)
                .map_err(|_| ClaudeSubscriptionHostError)?;
            let status = response.status().as_u16();
            let body = response
                .bytes()
                .await
                .map_err(|_| ClaudeSubscriptionHostError)?;
            if body.len() > request.max_response_bytes() {
                return Err(ClaudeSubscriptionHostError);
            }
            Ok(ClaudeSubscriptionHttpResponse {
                status,
                body: String::from_utf8_lossy(&body).into_owned(),
            })
        })
    }

    fn exchange_lock<'a>(
        &'a self,
        key: &'a str,
    ) -> ClaudeAuthFuture<'a, Result<Option<ClaudeSubscriptionLock>, ClaudeSubscriptionHostError>>
    {
        let path = self.path.with_file_name(key.replace(
            |c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'),
            "-",
        ));
        Box::pin(async move {
            nanocode_platform::spawn_blocking(move || lock_file(&path, ".exchange.lock"))
                .await
                .map_err(|_| ClaudeSubscriptionHostError)?
                .map(|held| Some(ClaudeSubscriptionLock::new(held)))
                .map_err(|_| ClaudeSubscriptionHostError)
        })
    }
}

impl HomeHost {
    pub(crate) fn at(home: &Path) -> Arc<Self> {
        Self::in_directory(home, false)
    }

    fn http() -> nanocode_http::Client {
        nanocode_tls::install_default_rustls_crypto_provider();
        nanocode_http::client()
    }

    pub(crate) fn in_directory(directory: &Path, explicit: bool) -> Arc<Self> {
        Arc::new(Self {
            path: directory.join(FILE),
            http: Self::http(),
            pin: None,
            explicit,
        })
    }

    fn signed_in_keys(
        path: &Path,
        known: Option<u64>,
        explicit: bool,
    ) -> io::Result<Option<(u64, Vec<String>)>> {
        let revisioned = Revisioned::new(path);
        let current = revisioned.current()?;
        if explicit && !crate::sim::mutated(crate::sim::Mutation::ExplicitLoginSymlinkFollowed) {
            Self::check_links(path, current)?;
        }
        if known == Some(current) {
            return Ok(None);
        }
        let revision = revisioned.read()?;
        let keys = Self::parse(revision.bytes.as_deref())?
            .into_iter()
            .filter(|(key, entry)| {
                entry.payload.is_some() && (key == KEY || key.starts_with(ACCOUNT_PREFIX))
            })
            .map(|(key, _)| key)
            .collect();
        Ok(Some((revision.number, keys)))
    }

    pub(crate) fn subscription(
        self: &Arc<Self>,
        key: String,
    ) -> Result<ClaudeSubscription, ClaudeSubscriptionError> {
        if let Some(pin) = &self.pin {
            return ClaudeSubscription::bound(
                Arc::clone(self) as Arc<dyn ClaudeSubscriptionHost>,
                key,
                ClaudeSubscriptionConfig::default(),
                Some(pin.clone()),
            );
        }
        let id = (self.path.clone(), key, self.explicit);
        SUBSCRIPTIONS.modify(|live| {
            if let Some(shared) = live.get(&id).and_then(WeakClaudeSubscription::upgrade) {
                return Ok(shared);
            }
            let created = ClaudeSubscription::new(
                Arc::clone(self) as Arc<dyn ClaudeSubscriptionHost>,
                id.1.clone(),
                ClaudeSubscriptionConfig::default(),
            )?;
            live.insert(id.clone(), created.downgrade());
            Ok(created)
        })
    }
}

impl ClaudeSubscription {
    pub fn home(home: &Path) -> Result<Self, ClaudeSubscriptionError> {
        HomeHost::at(home).subscription(KEY.to_owned())
    }

    pub fn home_account(home: &Path, name: &str) -> Result<Self, ClaudeSubscriptionError> {
        HomeHost::at(home).subscription(account_key(name)?)
    }
}

pub struct ClaudeHomeLogin {
    subscription: ClaudeSubscription,
    callback: Option<LoopbackCallback>,
    authorization_url: String,
    expires_at: u64,
}

struct LoopbackCallback {
    listener: TcpListener,
    origin: String,
}

impl ClaudeHomeLogin {
    pub async fn start(home: &Path) -> Result<Self, ClaudeSubscriptionError> {
        login::start(ClaudeSubscription::home(home)?, false).await
    }

    pub async fn start_with_paste_fallback(home: &Path) -> Result<Self, ClaudeSubscriptionError> {
        login::start(ClaudeSubscription::home(home)?, true).await
    }

    pub async fn start_account_with_paste_fallback(
        home: &Path,
        name: &str,
    ) -> Result<Self, ClaudeSubscriptionError> {
        login::start(ClaudeSubscription::home_account(home, name)?, true).await
    }

    pub fn requires_paste(&self) -> bool {
        self.callback.is_none()
    }

    #[must_use]
    pub fn authorization_url(&self) -> &str {
        &self.authorization_url
    }

    pub async fn complete(self) -> Result<ClaudeSubscriptionStatus, ClaudeSubscriptionError> {
        if self.requires_paste() {
            return Err(ClaudeSubscriptionError::Host);
        }
        self.complete_with_paste(std::future::pending()).await
    }

    pub async fn complete_with_paste(
        self,
        pasted: impl std::future::Future<Output = Option<String>> + Send,
    ) -> Result<ClaudeSubscriptionStatus, ClaudeSubscriptionError> {
        login::complete(self, Box::pin(pasted)).await
    }
}

async fn callback(listener: &TcpListener) -> io::Result<(TcpStream, String)> {
    loop {
        let (mut stream, _) = listener.accept().await?;
        let mut request = Vec::new();
        let mut buffer = [0; 2048];
        while !request.windows(4).any(|window| window == b"\r\n\r\n")
            && request.len() < MAX_CALLBACK_BYTES
        {
            let read = stream.read(&mut buffer).await?;
            if read == 0 {
                break;
            }
            request.extend_from_slice(&buffer[..read]);
        }
        let target = String::from_utf8_lossy(&request)
            .lines()
            .next()
            .and_then(|line| line.strip_prefix("GET "))
            .and_then(|rest| rest.split(' ').next())
            .unwrap_or_default()
            .to_owned();
        if target.split('?').next() == Some(CALLBACK_PATH) {
            return Ok((stream, target));
        }
        reply(&mut stream, 404, "").await;
    }
}

async fn reply(stream: &mut TcpStream, status: u16, body: &str) {
    let reason = if status == 200 { "OK" } else { "Not Found" };
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    drop(stream.write_all(response.as_bytes()).await);
    drop(stream.shutdown().await);
}

type Opened = Arc<Atom<Option<ClaudeIdentity>>>;

struct OpenedOn {
    subscription: ClaudeSubscription,
    opened: Opened,
}

impl ClaudeAuthProvider for OpenedOn {
    fn headers(&self) -> ClaudeAuthFuture<'_, Result<HeaderMap, ClaudeAuthUnavailable>> {
        Box::pin(async move {
            let expected = self.opened.read(Clone::clone);
            let (headers, identity) = self
                .subscription
                .resolve_headers(expected.as_ref())
                .await
                .map_err(ResolveError::into_unavailable)?;
            self.opened.modify(|opened| match opened {
                Some(opened) if *opened != identity => {
                    Err(ClaudeAuthUnavailable::account_changed())
                }
                Some(_) => Ok(()),
                None => {
                    *opened = Some(identity.clone());
                    Ok(())
                }
            })?;
            Ok(headers)
        })
    }

    fn recover_unauthorized<'a>(
        &'a self,
        rejected: &'a HeaderMap,
    ) -> ClaudeAuthFuture<'a, Result<bool, ClaudeAuthUnavailable>> {
        Box::pin(async move {
            let expected = self.opened.read(Clone::clone);
            self.subscription
                .reject(rejected, expected.as_ref())
                .await
                .map_err(ResolveError::into_unavailable)
        })
    }
}

struct HomeMembers {
    keys: Vec<String>,
    subscriptions: Vec<ClaudeSubscription>,
    pool: ClaudeAuthPool,
}

impl HomeMembers {
    fn new(
        host: &Arc<HomeHost>,
        keys: Vec<String>,
        opened: Option<&Opened>,
    ) -> Result<Self, ClaudeAuthUnavailable> {
        let subscriptions = keys
            .iter()
            .map(|key| {
                host.subscription(key.clone())
                    .map_err(|error| ClaudeAuthUnavailable::new(format!("{key}: {error}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let members = subscriptions
            .iter()
            .map(|subscription| match opened {
                Some(opened) => Arc::new(OpenedOn {
                    subscription: subscription.clone(),
                    opened: Arc::clone(opened),
                }) as Arc<dyn ClaudeAuthProvider>,
                None => Arc::new(subscription.clone()),
            })
            .collect();
        Ok(Self {
            keys,
            subscriptions,
            pool: ClaudeAuthPool::new(members, UNHINTED_COOLDOWN)?,
        })
    }

    async fn signed_in(&self) -> bool {
        for subscription in &self.subscriptions {
            if matches!(
                subscription.status().await,
                Ok(ClaudeSubscriptionStatus::Authenticated { .. })
            ) {
                return true;
            }
        }
        false
    }

    fn account(&self) -> Option<String> {
        self.keys.get(self.pool.active()).cloned()
    }

    fn issued(&self, rejected: &HeaderMap) -> bool {
        self.pool.member_of(rejected).is_some()
    }
}

#[derive(Default)]
struct HomeAccounts {
    revision: Option<u64>,
    members: Option<Arc<HomeMembers>>,
}

pub(crate) struct HomeFirst {
    home: Arc<HomeHost>,
    accounts: Atom<HomeAccounts>,
    fallback: Arc<dyn ClaudeAuthProvider>,
}

impl HomeFirst {
    pub(crate) fn new(home: Arc<HomeHost>, fallback: Arc<dyn ClaudeAuthProvider>) -> Self {
        Self {
            home,
            accounts: Atom::default(),
            fallback,
        }
    }

    async fn members(
        host: &Arc<HomeHost>,
        accounts: &Atom<HomeAccounts>,
        only: Option<(&str, &Opened)>,
    ) -> Result<Option<Arc<HomeMembers>>, ClaudeAuthUnavailable> {
        let current = accounts.get();
        let (path, known, explicit) = (host.path.clone(), current.revision, host.explicit);
        let scanned = nanocode_platform::spawn_blocking(move || {
            HomeHost::signed_in_keys(&path, known, explicit)
        })
        .await
        .map_err(|error| ClaudeAuthUnavailable::new(error.to_string()))?
        .map_err(|error| {
            ClaudeAuthUnavailable::new(format!("{} is unreadable: {error}", host.path.display()))
        })?;
        let Some((revision, mut keys)) = scanned else {
            return Ok(current.members.clone());
        };
        if let Some((only, _)) = only {
            keys.retain(|key| key == only);
        }
        let members = match &current.members {
            _ if keys.is_empty() => None,
            Some(members) if members.keys == keys => Some(Arc::clone(members)),
            _ => Some(Arc::new(HomeMembers::new(
                host,
                keys,
                only.map(|(_, opened)| opened),
            )?)),
        };
        accounts.set(HomeAccounts {
            revision: Some(revision),
            members: members.clone(),
        });
        Ok(members)
    }

    fn known(&self) -> Option<Arc<HomeMembers>> {
        self.accounts.get().members.clone()
    }
}

pub fn claude_home_accounts(home: &Path) -> io::Result<Vec<String>> {
    let entries = HomeHost::read(&home.join(FILE), false)?;
    let mut accounts = Vec::new();
    for (key, entry) in entries {
        let Some(payload) = entry.payload.as_deref() else {
            continue;
        };
        if !crate::subscription::is_authenticated_payload(payload) {
            continue;
        }
        if key == KEY {
            accounts.push("default".to_owned());
        } else if let Some(name) = key.strip_prefix(ACCOUNT_PREFIX)
            && is_account_name(name)
        {
            accounts.push(name.to_owned());
        }
    }
    Ok(accounts)
}

pub fn claude_home_identity(home: &Path, account: &str) -> io::Result<Option<ClaudeIdentity>> {
    let key = account_key(account).map_err(io::Error::other)?;
    let Some(payload) = HomeHost::read(&home.join(FILE), false)?
        .remove(&key)
        .and_then(|entry| entry.payload)
    else {
        return Ok(None);
    };
    crate::subscription::stored_identity(&payload).map_err(io::Error::other)
}

fn account_key(account: &str) -> Result<String, ClaudeSubscriptionError> {
    if account == "default" {
        return Ok(KEY.to_owned());
    }
    if !is_account_name(account) {
        return Err(ClaudeSubscriptionError::Invalid);
    }
    Ok(format!("{ACCOUNT_PREFIX}{account}"))
}

pub(crate) struct HomeOnly {
    home: Arc<HomeHost>,
    key: Option<String>,
    accounts: Atom<HomeAccounts>,
    opened: Opened,
}

impl HomeOnly {
    pub(crate) fn at(home: &Path, account: Option<&str>) -> Result<Self, ClaudeSubscriptionError> {
        let key = account.map(account_key).transpose()?;
        Ok(Self {
            home: HomeHost::at(home),
            key,
            accounts: Atom::default(),
            opened: Opened::default(),
        })
    }

    pub(crate) fn held(
        home: &Path,
        account: &str,
        identity: ClaudeIdentity,
    ) -> Result<Self, ClaudeSubscriptionError> {
        let held = Self::at(home, Some(account))?;
        held.opened.set(Some(identity));
        Ok(held)
    }

    async fn members(&self) -> Result<Option<Arc<HomeMembers>>, ClaudeAuthUnavailable> {
        let only = self.key.as_deref().zip(Some(&self.opened));
        HomeFirst::members(&self.home, &self.accounts, only).await
    }

    fn known(&self) -> Option<Arc<HomeMembers>> {
        self.accounts.get().members.clone()
    }
}

impl ClaudeAuthProvider for HomeOnly {
    fn headers(&self) -> ClaudeAuthFuture<'_, Result<HeaderMap, ClaudeAuthUnavailable>> {
        Box::pin(async move {
            let Some(members) = self.members().await? else {
                return Err(ClaudeAuthUnavailable::new(match &self.key {
                    Some(key) => format!(
                        "Claude account {key} is not signed in at {}; run `nc login claude`",
                        self.home.path.display()
                    ),
                    None => format!(
                        "no Claude subscription login found in {}; run `nc login claude`",
                        self.home.path.display()
                    ),
                }));
            };
            members.pool.headers().await
        })
    }

    fn recover_unauthorized<'a>(
        &'a self,
        rejected: &'a HeaderMap,
    ) -> ClaudeAuthFuture<'a, Result<bool, ClaudeAuthUnavailable>> {
        Box::pin(async move {
            match self.known() {
                Some(members) if members.issued(rejected) => {
                    members.pool.recover_unauthorized(rejected).await
                }
                _ => Ok(false),
            }
        })
    }

    fn recover_throttled<'a>(
        &'a self,
        rejected: &'a HeaderMap,
        response: &'a HeaderMap,
    ) -> ClaudeAuthFuture<'a, Result<bool, ClaudeAuthUnavailable>> {
        Box::pin(async move {
            match self.known() {
                Some(members) if members.issued(rejected) => {
                    members.pool.recover_throttled(rejected, response).await
                }
                _ => Ok(false),
            }
        })
    }

    fn account(&self) -> ClaudeAuthFuture<'_, Option<String>> {
        Box::pin(async move { self.members().await.ok().flatten()?.account() })
    }
}

impl crate::ClaudeClient {
    pub fn home_subscription_only_at(
        home: &Path,
        account: Option<&str>,
    ) -> Result<Self, ClaudeSubscriptionError> {
        let http = Self::http_client();
        let login = Arc::new(HomeOnly::at(home, account)?);
        let client = Self::subscription(http, login);
        Ok(match account {
            Some(name) => client.with_account(name),
            None => client,
        })
    }

    pub fn home_subscription_held_at(
        home: &Path,
        account: &str,
        identity: ClaudeIdentity,
    ) -> Result<Self, ClaudeSubscriptionError> {
        let login = Arc::new(HomeOnly::held(home, account, identity)?);
        Ok(Self::subscription(Self::http_client(), login).with_account(account))
    }
}

pub fn claude_home_auth_held_at(
    home: &Path,
    name: &str,
    identity: ClaudeIdentity,
) -> Result<Arc<dyn ClaudeAuthProvider>, ClaudeSubscriptionError> {
    held_provider(home, name, identity, None)
}

pub fn claude_home_auth_held_for_sim(
    home: &Path,
    name: &str,
    identity: ClaudeIdentity,
    http: nanocode_http::Client,
) -> Result<Arc<dyn ClaudeAuthProvider>, ClaudeSubscriptionError> {
    held_provider(home, name, identity, Some(http))
}

fn held_provider(
    home: &Path,
    name: &str,
    identity: ClaudeIdentity,
    http: Option<nanocode_http::Client>,
) -> Result<Arc<dyn ClaudeAuthProvider>, ClaudeSubscriptionError> {
    if identity.account.trim().is_empty() || identity.organization.trim().is_empty() {
        return Err(ClaudeSubscriptionError::Invalid);
    }
    let key = account_key(name)?;
    Ok(Arc::new(HomeOnly {
        home: Arc::new(HomeHost {
            path: home.join(FILE),
            http: http.unwrap_or_else(HomeHost::http),
            pin: Some(identity.clone()),
            explicit: false,
        }),
        key: Some(key),
        accounts: Atom::default(),
        opened: Arc::new(Atom::new(Some(identity))),
    }))
}

pub async fn claude_home_access_token_at(
    home: &Path,
    account: Option<&str>,
) -> Result<String, ClaudeAuthUnavailable> {
    let login = HomeOnly::at(home, account)
        .map_err(|error| ClaudeAuthUnavailable::new(error.to_string()))?;
    let headers = login.headers().await?;
    let value = headers
        .get(nanocode_http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| {
            ClaudeAuthUnavailable::new("Claude home login produced no authorization header")
        })?;
    let token = value
        .strip_prefix("Bearer ")
        .or_else(|| value.strip_prefix("bearer "))
        .unwrap_or(value)
        .trim();
    if token.is_empty() {
        return Err(ClaudeAuthUnavailable::new(
            "Claude home login produced an empty bearer token",
        ));
    }
    Ok(token.to_owned())
}

impl ClaudeAuthProvider for HomeFirst {
    fn headers(&self) -> ClaudeAuthFuture<'_, Result<HeaderMap, ClaudeAuthUnavailable>> {
        Box::pin(async move {
            if let Some(members) = Self::members(&self.home, &self.accounts, None).await? {
                match members.pool.headers().await {
                    Ok(headers) => return Ok(headers),
                    Err(error) if members.signed_in().await => return Err(error),
                    Err(_) => {}
                }
            }
            let result = self.fallback.headers().await;
            if self.home.explicit {
                return result;
            }
            result.map_err(|error| {
                ClaudeAuthUnavailable::new(format!(
                    "{}; sign in with /login claude or set ANTHROPIC_API_KEY",
                    error.reason()
                ))
            })
        })
    }

    fn recover_unauthorized<'a>(
        &'a self,
        rejected: &'a HeaderMap,
    ) -> ClaudeAuthFuture<'a, Result<bool, ClaudeAuthUnavailable>> {
        Box::pin(async move {
            match self.known() {
                Some(members) if members.issued(rejected) => {
                    members.pool.recover_unauthorized(rejected).await
                }
                _ => self.fallback.recover_unauthorized(rejected).await,
            }
        })
    }

    fn recover_throttled<'a>(
        &'a self,
        rejected: &'a HeaderMap,
        response: &'a HeaderMap,
    ) -> ClaudeAuthFuture<'a, Result<bool, ClaudeAuthUnavailable>> {
        Box::pin(async move {
            match self.known() {
                Some(members) if members.issued(rejected) => {
                    members.pool.recover_throttled(rejected, response).await
                }
                _ => self.fallback.recover_throttled(rejected, response).await,
            }
        })
    }

    fn account(&self) -> ClaudeAuthFuture<'_, Option<String>> {
        Box::pin(async move {
            let members = Self::members(&self.home, &self.accounts, None).await;
            match members.ok().flatten() {
                Some(members) => members.account(),
                None => self.fallback.account().await,
            }
        })
    }
}
