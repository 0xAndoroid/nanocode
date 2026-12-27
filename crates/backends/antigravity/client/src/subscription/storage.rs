use super::{
    SUBSCRIPTION_ACCOUNTS_DIR, SUBSCRIPTION_STATE_FILE, SubjectBinding, SubscriptionAuth,
    SubscriptionCredentials,
};
use nanocode_http::layer::{BoxFuture, Sender};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub fn validate_account_name(name: &str) -> Result<&str, String> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || !trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(format!(
            "invalid Antigravity account name {name:?}; use letters, digits, '-', '_' or '.'"
        ));
    }
    Ok(trimmed)
}

pub fn antigravity_account_file_in(home: &Path, account: Option<&str>) -> Result<PathBuf, String> {
    match account.map(str::trim).filter(|name| !name.is_empty()) {
        None | Some("default") => Ok(home.join(SUBSCRIPTION_STATE_FILE)),
        Some(name) => {
            let valid = validate_account_name(name)?;
            Ok(home
                .join(SUBSCRIPTION_ACCOUNTS_DIR)
                .join(format!("{valid}.json")))
        }
    }
}

#[cfg(not(target_family = "wasm"))]
fn valid_subscription_file(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    let Ok(creds) = serde_json::from_slice::<SubscriptionCredentials>(&bytes) else {
        return false;
    };
    creds.validate().is_ok()
}

#[cfg(target_family = "wasm")]
fn valid_subscription_file(_path: &Path) -> bool {
    false
}

pub fn antigravity_signed_in_accounts(home: &Path) -> Result<Vec<String>, String> {
    let mut accounts = Vec::new();
    let default_path = home.join(SUBSCRIPTION_STATE_FILE);
    if valid_subscription_file(&default_path) {
        accounts.push("default".to_owned());
    }
    let dir = home.join(SUBSCRIPTION_ACCOUNTS_DIR);
    if dir.is_dir() {
        let mut named = Vec::new();
        let entries = std::fs::read_dir(&dir)
            .map_err(|error| format!("could not read {}: {error}", dir.display()))?;
        for entry in entries {
            let entry =
                entry.map_err(|error| format!("could not read {}: {error}", dir.display()))?;
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
                continue;
            };
            if validate_account_name(stem).is_err() || stem == "default" {
                continue;
            }
            if valid_subscription_file(&path) {
                named.push(stem.to_owned());
            }
        }
        named.sort();
        named.dedup();
        accounts.extend(named);
    }
    Ok(accounts)
}

#[cfg(not(target_family = "wasm"))]
pub fn antigravity_account_subject(
    home: &Path,
    account: Option<&str>,
) -> Result<Option<String>, String> {
    let path = antigravity_account_file_in(home, account)?;
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("could not read {}: {error}", path.display())),
    };
    let credentials: SubscriptionCredentials = serde_json::from_slice(&bytes)
        .map_err(|_| format!("{} is not a saved Antigravity login", path.display()))?;
    if credentials.validate().is_err() {
        return Ok(None);
    }
    Ok(credentials.subject)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReplaceOutcome {
    Saved,
    Conflict,
}

pub trait SubscriptionStorage: Send + Sync {
    fn read<'a>(&'a self, path: &'a Path) -> BoxFuture<'a, Result<Vec<u8>, String>>;
    fn write<'a>(&'a self, path: &'a Path, bytes: Vec<u8>) -> BoxFuture<'a, Result<(), String>>;
    fn compare_and_swap<'a>(
        &'a self,
        path: &'a Path,
        expected: SubscriptionCredentials,
        bytes: Vec<u8>,
    ) -> BoxFuture<'a, Result<bool, String>>;
}

#[derive(Clone)]
pub struct SubscriptionStore {
    path: PathBuf,
    storage: Option<Arc<dyn SubscriptionStorage>>,
}

impl fmt::Debug for SubscriptionStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubscriptionStore")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl SubscriptionStore {
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            storage: None,
        }
    }

    #[must_use]
    pub fn with_storage(mut self, storage: Arc<dyn SubscriptionStorage>) -> Self {
        self.storage = Some(storage);
        self
    }

    fn storage(&self) -> &dyn SubscriptionStorage {
        self.storage.as_deref().unwrap_or(&FileStorage)
    }

    #[cfg(not(target_family = "wasm"))]
    pub(super) async fn refresh_lock(&self) -> Result<Option<std::fs::File>, String> {
        if self.storage.is_some() {
            return Ok(None);
        }
        nanocode_home::claim::refresh_lock(self.path.clone())
            .await
            .map(Some)
            .map_err(|error| error.to_string())
    }

    pub fn locate(
        configured: Option<PathBuf>,
        lookup: &dyn Fn(&str) -> Option<String>,
    ) -> Result<Self, String> {
        let path = match configured {
            Some(path) => path,
            None => nanocode_home::AgentHome::from_vars(|name| lookup(name).map(Into::into))
                .map_err(|error| error.to_string())?
                .nanocode_home()
                .join(SUBSCRIPTION_STATE_FILE),
        };
        Ok(Self::new(path))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub async fn load(&self) -> Result<SubscriptionCredentials, String> {
        let bytes = self.storage().read(&self.path).await?;
        let credentials: SubscriptionCredentials =
            serde_json::from_slice(&bytes).map_err(|_| {
                "Antigravity subscription credentials file is invalid; sign in again".to_owned()
            })?;
        credentials.validate()?;
        Ok(credentials)
    }

    pub async fn save(&self, credentials: &SubscriptionCredentials) -> Result<(), String> {
        credentials.validate()?;
        let bytes = serde_json::to_vec(credentials)
            .map_err(|_| "could not encode Antigravity credentials")?;
        self.storage().write(&self.path, bytes).await
    }

    pub(super) async fn replace(
        &self,
        expected: &SubscriptionCredentials,
        credentials: &SubscriptionCredentials,
        binding: &SubjectBinding,
    ) -> Result<ReplaceOutcome, String> {
        credentials.validate()?;
        if let SubjectBinding::Required(subject) = binding
            && credentials.subject.as_ref() != Some(subject)
        {
            return Err(super::ACCOUNT_CHANGED.into());
        }
        let bytes = serde_json::to_vec(credentials)
            .map_err(|error| format!("could not encode Antigravity credentials: {error}"))?;
        #[cfg(not(target_family = "wasm"))]
        if matches!(binding, SubjectBinding::Required(_)) && self.storage.is_none() {
            if let Some(current) =
                write_native(self.path.clone(), bytes, Some(expected.clone())).await?
            {
                current.validate()?;
                if current.subject != credentials.subject {
                    return Err(super::ACCOUNT_CHANGED.into());
                }
                return Ok(ReplaceOutcome::Conflict);
            }
            return Ok(ReplaceOutcome::Saved);
        }
        if self
            .storage()
            .compare_and_swap(&self.path, expected.clone(), bytes)
            .await?
        {
            Ok(ReplaceOutcome::Saved)
        } else {
            Ok(ReplaceOutcome::Conflict)
        }
    }

    pub async fn load_auth(&self, sender: Arc<dyn Sender>) -> Result<SubscriptionAuth, String> {
        self.load_auth_held(sender, None).await
    }

    pub async fn load_auth_for_subject(
        &self,
        sender: Arc<dyn Sender>,
        subject: &str,
    ) -> Result<SubscriptionAuth, String> {
        let credentials = self.load().await?;
        if subject.trim().is_empty() || credentials.subject.as_deref() != Some(subject) {
            return Err(super::ACCOUNT_CHANGED.into());
        }
        Ok(SubscriptionAuth::bound(
            credentials,
            sender,
            SubjectBinding::Required(subject.to_owned()),
        )
        .with_store(self.clone()))
    }

    pub(crate) async fn load_auth_held(
        &self,
        sender: Arc<dyn Sender>,
        subject: Option<String>,
    ) -> Result<SubscriptionAuth, String> {
        let credentials = self.load().await?;
        if let (Some(held), Some(saved)) = (&subject, &credentials.subject)
            && held != saved
        {
            return Err(super::ACCOUNT_CHANGED.into());
        }
        Ok(
            SubscriptionAuth::bound(credentials, sender, SubjectBinding::Compatible(subject))
                .with_store(self.clone()),
        )
    }
}

struct FileStorage;

impl SubscriptionStorage for FileStorage {
    fn read<'a>(&'a self, path: &'a Path) -> BoxFuture<'a, Result<Vec<u8>, String>> {
        Box::pin(read(path.to_owned()))
    }

    fn write<'a>(&'a self, path: &'a Path, bytes: Vec<u8>) -> BoxFuture<'a, Result<(), String>> {
        Box::pin(async move {
            write::<SubscriptionCredentials>(path.to_owned(), bytes, None)
                .await
                .map(drop)
        })
    }
    fn compare_and_swap<'a>(
        &'a self,
        path: &'a Path,
        expected: SubscriptionCredentials,
        bytes: Vec<u8>,
    ) -> BoxFuture<'a, Result<bool, String>> {
        Box::pin(write(path.to_owned(), bytes, Some(expected)))
    }
}

#[cfg(not(target_family = "wasm"))]
pub(crate) async fn read(path: PathBuf) -> Result<Vec<u8>, String> {
    nanocode_platform::spawn_blocking(move || {
        use std::io::Read;
        #[cfg(unix)]
        let mut file = nanocode_home::private::open(&path).map_err(|error| error.to_string())?;
        #[cfg(not(unix))]
        let mut file = std::fs::File::open(&path).map_err(|error| error.to_string())?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|error| error.to_string())?;
        Ok(bytes)
    })
    .await
    .map_err(|error| error.to_string())?
}

#[cfg(not(target_family = "wasm"))]
pub(crate) async fn write<T>(
    path: PathBuf,
    bytes: Vec<u8>,
    expected: Option<T>,
) -> Result<bool, String>
where
    T: serde::de::DeserializeOwned + PartialEq + Send + 'static,
{
    Ok(write_native(path, bytes, expected).await?.is_none())
}

#[cfg(not(target_family = "wasm"))]
async fn write_native<T>(
    path: PathBuf,
    bytes: Vec<u8>,
    expected: Option<T>,
) -> Result<Option<T>, String>
where
    T: serde::de::DeserializeOwned + PartialEq + Send + 'static,
{
    nanocode_platform::spawn_blocking(move || {
        use std::io::Write;
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(parent)
                .map_err(|error| error.to_string())?;
        }
        #[cfg(not(unix))]
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        let _lock =
            nanocode_home::claim::lock_file(&path, ".lock").map_err(|error| error.to_string())?;
        if let Some(expected) = expected {
            let current_bytes = std::fs::read(&path).map_err(|error| error.to_string())?;
            let current: T = serde_json::from_slice(&current_bytes)
                .map_err(|_| "saved credentials changed or became invalid".to_owned())?;
            let proposed: T = serde_json::from_slice(&bytes)
                .map_err(|_| "invalid proposed credentials".to_owned())?;
            if current != expected && current != proposed {
                return Ok(Some(current));
            }
        }
        let mut staged =
            nanocode_platform::TemporaryFile::new_in(parent).map_err(|error| error.to_string())?;
        staged
            .write_all(&bytes)
            .map_err(|error| error.to_string())?;
        staged
            .as_file()
            .sync_all()
            .map_err(|error| error.to_string())?;
        staged.persist(&path).map_err(|error| error.to_string())?;
        #[cfg(unix)]
        std::fs::File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(|error| error.to_string())?;
        Ok(None)
    })
    .await
    .map_err(|error| error.to_string())?
}

#[cfg(target_family = "wasm")]
pub(crate) async fn read(_path: PathBuf) -> Result<Vec<u8>, String> {
    Err("install a credential storage host to load Google credentials in WASM".into())
}

#[cfg(target_family = "wasm")]
pub(crate) async fn write<T>(
    _path: PathBuf,
    _bytes: Vec<u8>,
    _expected: Option<T>,
) -> Result<bool, String> {
    Err("install a credential storage host to save Google credentials in WASM".into())
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    fn sample_creds(project: &str) -> SubscriptionCredentials {
        SubscriptionCredentials {
            access_token: format!("ya29.{project}"),
            refresh_token: format!("1//refresh-{project}"),
            expires_at: 9_999_999_999,
            project: project.to_owned(),
            subject: None,
        }
    }

    #[test]
    fn endpoint_discovers_named_subscription_instead_of_default() {
        use crate::{AuthMethod, Client, Endpoint, GoogleConfig, Route};

        let home = std::env::temp_dir().join(nanocode_platform::uuid_v4().to_string());
        let named = home.join("antigravity-accounts/gemini1.json");
        let config = GoogleConfig {
            method: Some(AuthMethod::Antigravity),
            state: Some(named.clone()),
            ..GoogleConfig::default()
        };
        let endpoint = nanocode_platform::block_on(async {
            SubscriptionStore::new(home.join(SUBSCRIPTION_STATE_FILE))
                .save(&sample_creds("default"))
                .await
                .unwrap();
            SubscriptionStore::new(named)
                .save(&sample_creds("gemini1"))
                .await
                .unwrap();
            Endpoint::discover(
                &config,
                &|key| matches!(key, "HOME" | "NANOCODE_HOME").then(|| home.display().to_string()),
                Client::native_sender().unwrap(),
                "gemini-3-pro-high",
            )
            .await
        });
        std::fs::remove_dir_all(home).unwrap();
        assert_eq!(
            endpoint.unwrap().route,
            Route::Antigravity {
                project: "gemini1".into()
            }
        );
    }

    #[test]
    fn multi_account_paths_and_listing_support_default_and_named_accounts() {
        let dir = std::env::temp_dir().join(format!(
            "nanocode-agy-accounts-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir_all(dir.join(SUBSCRIPTION_ACCOUNTS_DIR)).expect("create dir");

        assert_eq!(
            antigravity_account_file_in(&dir, None).unwrap(),
            dir.join(SUBSCRIPTION_STATE_FILE)
        );
        assert_eq!(
            antigravity_account_file_in(&dir, Some("default")).unwrap(),
            dir.join(SUBSCRIPTION_STATE_FILE)
        );
        assert_eq!(
            antigravity_account_file_in(&dir, Some("gemini0")).unwrap(),
            dir.join(SUBSCRIPTION_ACCOUNTS_DIR).join("gemini0.json")
        );
        assert!(antigravity_account_file_in(&dir, Some("../evil")).is_err());
        assert!(antigravity_account_file_in(&dir, Some("a/b")).is_err());

        std::fs::write(
            dir.join(SUBSCRIPTION_STATE_FILE),
            serde_json::to_vec(&sample_creds("proj-default")).unwrap(),
        )
        .unwrap();
        for name in ["gemini3", "gemini0", "gemini2", "gemini1"] {
            let path = antigravity_account_file_in(&dir, Some(name)).unwrap();
            std::fs::write(&path, serde_json::to_vec(&sample_creds(name)).unwrap()).unwrap();
        }
        std::fs::write(
            dir.join(SUBSCRIPTION_ACCOUNTS_DIR).join("corrupt.json"),
            b"{invalid",
        )
        .unwrap();

        let listed = antigravity_signed_in_accounts(&dir).unwrap();
        assert_eq!(
            listed,
            vec!["default", "gemini0", "gemini1", "gemini2", "gemini3"]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
