use std::{
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Child, Command, ExitCode, Stdio},
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use nanocode::{Model, ModelSelection};
use nanocode_digest::Sha256;
use nanocode_http::types::header::{ACCEPT_ENCODING, RANGE};
use serde::{Deserialize, Serialize};

const MODEL_ID: &str = "offline";
const INKLING_ID: &str = "offline:inkling";
pub(crate) const PROVIDER_NAME: &str = "offline";

const INKLING_GGUF: &str = "Inkling-2-Mini-IQ4_NL.gguf";
const INKLING_ENGINE_FLAG: &str = "--loop-count";
const VERIFIED_FILE: &str = ".verified.json";
const SERVER_FILE: &str = "server.json";
const SERVER_LOCK: &str = "server.lock";
const DOWNLOAD_LOCK: &str = "download.lock";
const ENGINE_LOCK: &str = "engine.lock";
const SUPERVISOR_LOCK: &str = "supervisor.lock";
const LEASES_DIR: &str = "leases";
const ENGINE_LOG: &str = "engine.log";
const ENGINE_LOG_PREVIOUS: &str = "engine.log.1";
const ENGINE_PID_FILE: &str = "engine.pid";
const SERVER_BIN_NAME: &str = "nc-offline-server";
const METALLIB_NAME: &str = "qwen4.metallib";

const ENV_ROOT: &str = "NANOCODE_OFFLINE_DIR";
const ENV_SERVER_BIN: &str = "NANOCODE_OFFLINE_SERVER_BIN";
const ENV_METALLIB: &str = "NANOCODE_OFFLINE_METALLIB";
const ENV_GRACE_SECS: &str = "NANOCODE_OFFLINE_GRACE_SECS";
const ENV_IDLE_RELEASE_SECS: &str = "NANOCODE_OFFLINE_IDLE_RELEASE_SECS";
const ENV_IDLE_RELEASE: &str = "NANOCODE_OFFLINE_IDLE_RELEASE";
const ENV_MAX_CONCURRENT: &str = "NANOCODE_OFFLINE_MAX_CONCURRENT";
const ENV_ANE: &str = "NANOCODE_OFFLINE_ANE";
const ENV_DFLASH: &str = "NANOCODE_OFFLINE_DFLASH";
const ENV_LOG_BYTES: &str = "NANOCODE_OFFLINE_LOG_BYTES";

const ENV_SUPERVISOR: &str = "NANOCODE_OFFLINE_SUPERVISOR";
const ENV_SUP_PORT: &str = "NANOCODE_OFFLINE_SUP_PORT";
const ENV_SUP_ROOT: &str = "NANOCODE_OFFLINE_SUP_ROOT";
const ENV_SUP_SERVER_BIN: &str = "NANOCODE_OFFLINE_SUP_SERVER_BIN";
const ENV_SUP_METALLIB: &str = "NANOCODE_OFFLINE_SUP_METALLIB";
const ENV_SUP_MODEL: &str = "NANOCODE_OFFLINE_SUP_MODEL";
const ENV_SUP_GRACE: &str = "NANOCODE_OFFLINE_SUP_GRACE";
const ENV_SUP_IDLE_SECS: &str = "NANOCODE_OFFLINE_SUP_IDLE_SECS";
const ENV_SUP_CONCURRENT: &str = "NANOCODE_OFFLINE_SUP_CONCURRENT";
const ENV_SUP_ANE: &str = "NANOCODE_OFFLINE_SUP_ANE";
const ENV_SUP_DFLASH: &str = "NANOCODE_OFFLINE_SUP_DFLASH";
const ENV_SUP_LOG_BYTES: &str = "NANOCODE_OFFLINE_SUP_LOG_BYTES";
const ENV_GUARD: &str = "NANOCODE_OFFLINE_GUARD";

const DEFAULT_GRACE_SECS: u64 = 0;
const DEFAULT_IDLE_RELEASE_SECS: u64 = 1_800;
const DEFAULT_MAX_CONCURRENT: u32 = 8;
const DEFAULT_ANE: &str = "off";
const DEFAULT_DFLASH: &str = "on";
const DEFAULT_LOG_BYTES: u64 = 64 * 1024 * 1024;
const STALL_TIMEOUT_SECS: u64 = 300;
const READY_TIMEOUT_SECS: u64 = 300;
const PROBE_TIMEOUT_SECS: u64 = 2;
const READY_POLL_MS: u64 = 100;
const SUPERVISOR_TICK_SECS: u64 = 1;
const TERM_TIMEOUT_SECS: u64 = 20;
const KILL_TIMEOUT_SECS: u64 = 5;
const STOP_POLL_MS: u64 = 100;
const LOG_TAIL_LINES: usize = 12;
const LOG_TAIL_BYTES: u64 = 16 * 1024;
const PROGRESS_INTERVAL_MS: u64 = 500;
const HASH_BUFFER_BYTES: usize = 4 * 1024 * 1024;
const MAX_RESTARTS_PER_WINDOW: u32 = 5;
const RESTART_WINDOW_SECS: u64 = 60;

struct ModelFile {
    rel_path: &'static str,
    url: &'static str,
    size: u64,
    sha256: &'static str,
}

const QWEN_FILES: [ModelFile; 4] = [
    ModelFile {
        rel_path: "draft/config.json",
        url: "https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/resolve/c5a9152602aa9af9165e518f1df3aa09688217fe/config.json",
        size: 2_072,
        sha256: "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
    },
    ModelFile {
        rel_path: "draft/model.safetensors",
        url: "https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/resolve/c5a9152602aa9af9165e518f1df3aa09688217fe/model.safetensors",
        size: 790_326_328,
        sha256: "9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1",
    },
    ModelFile {
        rel_path: "Qwen4-35B-A3B-uncensored-IQ4_XS-no-ple.gguf",
        url: "https://huggingface.co/spellbreak/Qwen4-35B-A3B-uncensored-GGUF/resolve/78ee65098cb95e2d150def04d6f16ec98f467e79/no-ple/Qwen4-35B-A3B-uncensored-IQ4_XS-no-ple.gguf",
        size: 20_855_962_272,
        sha256: "18954a377509110a0f66d25e9b7a0d99c8cbdea0126dc80580b8320bca1dfed9",
    },
    ModelFile {
        rel_path: "ple-Qwen4-35B-A3B-uncensored-Q4_0.gguf",
        url: "https://huggingface.co/spellbreak/Qwen4-35B-A3B-uncensored-GGUF/resolve/78ee65098cb95e2d150def04d6f16ec98f467e79/ple/ple-Qwen4-35B-A3B-uncensored-Q4_0.gguf",
        size: 11_520_261_440,
        sha256: "95d4e14316226e877102edc40cac6f555588cc3fbcb879cd67ede715ad9a190b",
    },
];

const INKLING_FILES: [ModelFile; 1] = [ModelFile {
    rel_path: INKLING_GGUF,
    url: "https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/0bdc580634ceac4c4d921f452777bf44228de9af/Inkling-2-Mini-IQ4_NL.gguf",
    size: 17_627_940_768,
    sha256: "cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4",
}];

#[derive(Clone, Copy, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum OfflineModel {
    #[default]
    Qwen,
    Inkling,
}

impl OfflineModel {
    pub(crate) const ALL: [Self; 2] = [Self::Qwen, Self::Inkling];

    pub(crate) fn named(value: &str) -> Option<Self> {
        let value = value.trim();
        Self::ALL
            .into_iter()
            .find(|model| value.eq_ignore_ascii_case(model.id()))
    }

    pub(crate) const fn id(self) -> &'static str {
        match self {
            Self::Qwen => MODEL_ID,
            Self::Inkling => INKLING_ID,
        }
    }

    pub(crate) const fn title(self) -> &'static str {
        match self {
            Self::Qwen => "Qwen4-35B-A3B",
            Self::Inkling => "Inkling 2 Mini",
        }
    }

    pub(crate) fn selection(self) -> ModelSelection {
        ModelSelection::Codex(Model::Custom(nanocode::CustomModel::new(self.id())))
    }

    const fn files(self) -> &'static [ModelFile] {
        match self {
            Self::Qwen => &QWEN_FILES,
            Self::Inkling => &INKLING_FILES,
        }
    }

    fn dir(self, root: &Path) -> PathBuf {
        root.join("models").join(match self {
            Self::Qwen => "spellbreaker-v2-qwen4-35b-a3b-iq4-xs",
            Self::Inkling => "inkling-2-mini-iq4-nl",
        })
    }

    fn engine_path(self, root: &Path) -> PathBuf {
        let dir = self.dir(root);
        match self {
            Self::Qwen => dir,
            Self::Inkling => dir.join(INKLING_GGUF),
        }
    }
}

#[derive(Clone)]
pub(crate) struct OfflineServer {
    model: OfflineModel,
    base_url: Arc<str>,
    context_window: Option<u64>,
    _lease: Arc<LeaseGuard>,
}

impl OfflineServer {
    pub(crate) const fn model(&self) -> OfflineModel {
        self.model
    }

    pub(crate) fn serves(&self, model: &ModelSelection) -> bool {
        OfflineModel::named(model.as_str()) == Some(self.model)
    }

    pub(crate) fn openai(&self) -> nanocode::codex::OpenAiBuilder {
        nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("offline"))
            .chat_gateway(
                nanocode::codex::transport::ChatGateway::custom(self.base_url.to_string())
                    .stall_timeout(Duration::from_secs(STALL_TIMEOUT_SECS)),
            )
            .api_base_url(self.base_url.to_string())
    }

    pub(crate) fn claude(&self) -> nanocode::claude::ClaudeClient {
        let url = format!("{}/messages", self.base_url);
        nanocode::claude::ClaudeClient::with_auth_headers(
            nanocode::claude::ClaudeClient::http_client(),
            url,
            nanocode_http::types::header::HeaderMap::new(),
        )
    }

    pub(crate) const fn context_window(&self) -> Option<u64> {
        self.context_window
    }
}

struct LeaseGuard {
    path: PathBuf,
    file: File,
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
        let _ = fs::remove_file(&self.path);
    }
}

struct EnginePaths {
    server_bin: PathBuf,
    metallib: PathBuf,
}

struct ResolvedBinary {
    raw: PathBuf,
    canonical: PathBuf,
}

#[derive(Serialize, Deserialize)]
struct VerifiedManifest {
    files: Vec<VerifiedFile>,
}

#[derive(Serialize, Deserialize)]
struct VerifiedFile {
    rel_path: String,
    size: u64,
    mtime_secs: u64,
    sha256: String,
}

#[derive(Eq, PartialEq, Serialize, Deserialize)]
struct FileStamp {
    path: PathBuf,
    bytes: u64,
    modified_secs: u64,
    modified_subsec_ns: u32,
}

impl FileStamp {
    fn of(path: &Path) -> std::result::Result<Self, String> {
        let meta = fs::metadata(path)
            .map_err(|error| format!("offline: cannot stat {}: {error}", path.display()))?;
        let modified = meta_modified(&meta)?;
        Ok(Self {
            path: path.to_path_buf(),
            bytes: meta.len(),
            modified_secs: modified.as_secs(),
            modified_subsec_ns: modified.subsec_nanos(),
        })
    }
}

#[derive(Eq, PartialEq, Serialize, Deserialize)]
struct EngineStamp {
    server_bin: FileStamp,
    metallib: FileStamp,
}

impl EngineStamp {
    fn of(server_bin: &Path, metallib: &Path) -> std::result::Result<Self, String> {
        Ok(Self {
            server_bin: FileStamp::of(server_bin)?,
            metallib: FileStamp::of(metallib)?,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct ServerRecord {
    port: u16,
    base_url: String,
    supervisor_pid: u32,
    engine_pid: Option<u32>,
    context_window: Option<u64>,
    started_at_ms: u64,
    #[serde(default)]
    model: OfflineModel,
    #[serde(default)]
    server_bin_mtime_secs: Option<u64>,
    #[serde(default)]
    metallib_mtime_secs: Option<u64>,
    #[serde(default)]
    engine: Option<EngineStamp>,
}

impl ServerRecord {
    fn supervised(port: u16, model: OfflineModel, engine: EngineStamp) -> Self {
        Self {
            port,
            base_url: base_url(port),
            supervisor_pid: std::process::id(),
            engine_pid: None,
            context_window: None,
            started_at_ms: now_millis(),
            model,
            server_bin_mtime_secs: Some(engine.server_bin.modified_secs),
            metallib_mtime_secs: Some(engine.metallib.modified_secs),
            engine: Some(engine),
        }
    }

    fn runs(&self, wanted: &EngineStamp) -> bool {
        match &self.engine {
            Some(engine) => engine == wanted,
            None => {
                self.server_bin_mtime_secs == Some(wanted.server_bin.modified_secs)
                    && self.metallib_mtime_secs == Some(wanted.metallib.modified_secs)
            }
        }
    }
}

fn base_url(port: u16) -> String {
    format!("http://127.0.0.1:{port}/v1")
}

#[derive(Clone)]
struct RunDir(PathBuf);

impl RunDir {
    fn of(root: &Path) -> Self {
        Self(root.join("run"))
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn record(&self) -> Option<ServerRecord> {
        read_server_record(&self.file(SERVER_FILE))
    }

    fn supervised_record(&self) -> Option<ServerRecord> {
        self.record().filter(|record| record.engine.is_some())
    }

    fn engine_stopped(&self) -> std::result::Result<bool, String> {
        Ok(claim(&self.file(ENGINE_LOCK))?.is_some())
    }

    fn supervisor_stopped(&self) -> std::result::Result<bool, String> {
        Ok(claim(&self.file(SUPERVISOR_LOCK))?.is_some())
    }

    fn log_tail(&self) -> String {
        read_log_tail(&self.file(ENGINE_LOG), LOG_TAIL_LINES)
    }
}

enum WorkerEvent<T> {
    Notice(String),
    Done(std::result::Result<T, String>),
}

pub(crate) async fn ensure_ready(
    model: &ModelSelection,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<OfflineServer> {
    let model = OfflineModel::named(model.as_str())
        .ok_or_else(|| format!("offline: {} is not a local model", model.as_str()))?;
    nanocode::codex::transport::install_default_rustls_crypto_provider();
    let root = std::path::absolute(offline_root()?)
        .map_err(|error| format!("offline: cannot resolve the offline directory: {error}"))?;
    let run = RunDir::of(&root);
    let leases_dir = run.file(LEASES_DIR);
    let model_dir = model.dir(&root);
    let prefix_cache_dir = root.join("cache").join("prefix");
    fs::create_dir_all(&leases_dir).map_err(|error| {
        format!(
            "offline: failed to create {}: {error}",
            leases_dir.display()
        )
    })?;
    fs::create_dir_all(&model_dir)
        .map_err(|error| format!("offline: failed to create {}: {error}", model_dir.display()))?;
    fs::create_dir_all(&prefix_cache_dir).map_err(|error| {
        format!(
            "offline: failed to create {}: {error}",
            prefix_cache_dir.display()
        )
    })?;

    let engine = resolve_engine_paths(&root)?;
    if model == OfflineModel::Inkling {
        check_inkling_engine(engine.server_bin.clone()).await?;
    }
    ensure_weights(&run, model, &model_dir, notify).await?;
    let launch = Launch {
        root,
        run,
        engine,
        model,
    };
    let (ready, lease) = ensure_server(&launch, notify).await?;
    Ok(OfflineServer {
        model,
        base_url: Arc::from(base_url(ready.port)),
        context_window: ready.context_window,
        _lease: Arc::new(lease),
    })
}

fn offline_root() -> std::result::Result<PathBuf, String> {
    if let Ok(path) = std::env::var(ENV_ROOT) {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    let home = std::env::var_os("HOME")
        .ok_or_else(|| "offline: HOME is not set; set NANOCODE_OFFLINE_DIR".to_owned())?;
    Ok(PathBuf::from(home)
        .join(".cache")
        .join("nanocode")
        .join("offline"))
}

fn resolve_engine_paths(root: &Path) -> std::result::Result<EnginePaths, String> {
    let binary = find_server_bin(root)?;
    let metallib = find_metallib(&binary)?;
    Ok(EnginePaths {
        server_bin: binary.canonical,
        metallib,
    })
}

async fn check_inkling_engine(server_bin: PathBuf) -> crate::host::Result<()> {
    on_worker(move || {
        let output = Command::new(&server_bin)
            .arg("--help")
            .stdin(Stdio::null())
            .output()
            .map_err(|error| format!("offline: cannot run {}: {error}", server_bin.display()))?;
        if String::from_utf8_lossy(&output.stdout).contains(INKLING_ENGINE_FLAG) {
            return Ok(());
        }
        Err(format!(
            "offline: {} is too old for {INKLING_ID}: it has no Inkling backend; \
             update {SERVER_BIN_NAME} and {METALLIB_NAME}",
            server_bin.display()
        ))
    })
    .await
}

fn find_server_bin(root: &Path) -> std::result::Result<ResolvedBinary, String> {
    if let Ok(value) = std::env::var(ENV_SERVER_BIN) {
        let trimmed = value.trim();
        if !trimmed.is_empty() {
            let explicit = PathBuf::from(trimmed);
            if is_executable_file(&explicit) {
                return resolve_binary(explicit);
            }
            if explicit.components().count() == 1
                && let Some(found) = find_on_path(trimmed)
            {
                return resolve_binary(found);
            }
            return Err(format!(
                "offline: {ENV_SERVER_BIN} not found or not executable: {}",
                explicit.display()
            ));
        }
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(SERVER_BIN_NAME));
        }
        if let Ok(real_exe) = fs::canonicalize(&exe)
            && real_exe.parent() != exe.parent()
            && let Some(dir) = real_exe.parent()
        {
            candidates.push(dir.join(SERVER_BIN_NAME));
        }
    }
    candidates.push(root.join("bin").join(SERVER_BIN_NAME));
    for candidate in &candidates {
        if is_executable_file(candidate) {
            return resolve_binary(candidate.clone());
        }
    }
    if let Some(found) = find_on_path(SERVER_BIN_NAME) {
        return resolve_binary(found);
    }
    let searched = candidates
        .iter()
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "offline: {SERVER_BIN_NAME} not found in [{searched}] or PATH; set {ENV_SERVER_BIN}"
    ))
}

fn find_metallib(binary: &ResolvedBinary) -> std::result::Result<PathBuf, String> {
    if let Ok(value) = std::env::var(ENV_METALLIB) {
        let trimmed = value.trim();
        if !trimmed.is_empty() {
            let explicit = PathBuf::from(trimmed);
            if explicit.is_file() {
                return canonicalize_path(&explicit);
            }
            return Err(format!(
                "offline: {ENV_METALLIB} not found: {}",
                explicit.display()
            ));
        }
    }
    let mut candidates = Vec::new();
    if let Some(dir) = binary.raw.parent() {
        candidates.push(dir.join(METALLIB_NAME));
    }
    if binary.canonical.parent() != binary.raw.parent()
        && let Some(dir) = binary.canonical.parent()
    {
        candidates.push(dir.join(METALLIB_NAME));
    }
    for candidate in &candidates {
        if candidate.is_file() {
            return canonicalize_path(candidate);
        }
    }
    let searched = candidates
        .iter()
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "offline: {METALLIB_NAME} not found in [{searched}]; set {ENV_METALLIB}"
    ))
}

fn resolve_binary(raw: PathBuf) -> std::result::Result<ResolvedBinary, String> {
    let canonical = canonicalize_path(&raw)?;
    Ok(ResolvedBinary { raw, canonical })
}

fn canonicalize_path(path: &Path) -> std::result::Result<PathBuf, String> {
    fs::canonicalize(path)
        .map_err(|error| format!("offline: cannot resolve {}: {error}", path.display()))
}

fn find_on_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

async fn ensure_weights(
    run: &RunDir,
    model: OfflineModel,
    model_dir: &Path,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<()> {
    if is_manifest_valid(model, model_dir) {
        return Ok(());
    }
    let lock_path = run.file(DOWNLOAD_LOCK);
    let _lock = acquire_exclusive_lock(
        &lock_path,
        "offline: waiting for another nanocode instance to finish downloading weights…",
        notify,
    )
    .await?;
    if is_manifest_valid(model, model_dir) {
        return Ok(());
    }
    let mut verified = Vec::with_capacity(model.files().len());
    for file in model.files() {
        let dest = model_dir.join(file.rel_path);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                format!("offline: failed to create {}: {error}", parent.display())
            })?;
        }
        let need_download = match fs::metadata(&dest) {
            Ok(meta) if meta.len() == file.size => {
                let label = file_label(file.rel_path);
                let digest = hash_file_async(&dest, file.size, &label, notify).await?;
                if digest == file.sha256 {
                    false
                } else {
                    notify(&format!(
                        "offline: {label} checksum mismatch, re-downloading…"
                    ))?;
                    let _ = fs::remove_file(&dest);
                    true
                }
            }
            Ok(_) => {
                let _ = fs::remove_file(&dest);
                true
            }
            Err(_) => true,
        };
        if need_download {
            download_and_verify(file, &dest, notify).await?;
        }
        let mtime_secs = file_mtime_secs(&dest)?;
        verified.push(VerifiedFile {
            rel_path: file.rel_path.to_owned(),
            size: file.size,
            mtime_secs,
            sha256: file.sha256.to_owned(),
        });
    }
    write_manifest(model_dir, &VerifiedManifest { files: verified })?;
    Ok(())
}

fn is_manifest_valid(model: OfflineModel, model_dir: &Path) -> bool {
    let manifest_path = model_dir.join(VERIFIED_FILE);
    let Ok(bytes) = fs::read(&manifest_path) else {
        return false;
    };
    let Ok(manifest) = serde_json::from_slice::<VerifiedManifest>(&bytes) else {
        return false;
    };
    if manifest.files.len() != model.files().len() {
        return false;
    }
    for pinned in model.files() {
        let Some(entry) = manifest
            .files
            .iter()
            .find(|entry| entry.rel_path == pinned.rel_path)
        else {
            return false;
        };
        if entry.size != pinned.size || entry.sha256 != pinned.sha256 {
            return false;
        }
        let path = model_dir.join(pinned.rel_path);
        let Ok(meta) = fs::metadata(&path) else {
            return false;
        };
        let Ok(mtime) = meta_mtime_secs(&meta) else {
            return false;
        };
        if meta.len() != pinned.size || mtime != entry.mtime_secs {
            return false;
        }
    }
    true
}

fn write_manifest(
    model_dir: &Path,
    manifest: &VerifiedManifest,
) -> std::result::Result<(), String> {
    let encoded = serde_json::to_vec_pretty(manifest)
        .map_err(|error| format!("offline: failed to encode manifest: {error}"))?;
    let tmp = model_dir.join(".verified.json.tmp");
    let final_path = model_dir.join(VERIFIED_FILE);
    fs::write(&tmp, encoded)
        .map_err(|error| format!("offline: failed to write {}: {error}", tmp.display()))?;
    fs::rename(&tmp, &final_path)
        .map_err(|error| format!("offline: failed to move {}: {error}", final_path.display()))
}

async fn download_and_verify(
    file: &ModelFile,
    dest: &Path,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<()> {
    let part = part_path(dest);
    let label = file_label(file.rel_path);
    let existing = fs::metadata(&part).map_or(0, |meta| meta.len());
    let resume_from = if existing > file.size {
        let _ = fs::remove_file(&part);
        0
    } else {
        existing
    };
    if resume_from < file.size {
        fetch_range(file, &part, resume_from, &label, notify).await?;
    }
    let digest = hash_file_async(&part, file.size, &label, notify).await?;
    if digest != file.sha256 {
        let _ = fs::remove_file(&part);
        return Err(format!(
            "offline: integrity check failed for {label}: expected {}, got {digest}",
            file.sha256
        )
        .into());
    }
    fs::rename(&part, dest)
        .map_err(|error| format!("offline: failed to move {}: {error}", dest.display()))?;
    Ok(())
}

fn check_offer(
    response: &nanocode_http::Response,
    wanted: u64,
    label: &str,
) -> std::result::Result<(), String> {
    match response.content_length() {
        Some(offered) if offered != wanted => Err(format!(
            "offline: download of {label} offered {offered} bytes instead of {wanted}; \
             something between this machine and the model host answered for it"
        )),
        _ => Ok(()),
    }
}

async fn request_file(
    file: &ModelFile,
    resume_from: u64,
    label: &str,
) -> std::result::Result<nanocode_http::Response, String> {
    let mut request = nanocode_http::client()
        .get(file.url)
        .header(ACCEPT_ENCODING, "identity");
    if resume_from > 0 {
        request = request.header(RANGE, format!("bytes={resume_from}-"));
    }
    let response = request.send().await.map_err(|error| {
        format!(
            "offline: failed to download {label}: {}",
            nanocode_http::error_detail(&error)
        )
    })?;
    let status = response.status();
    if status.is_success() {
        Ok(response)
    } else {
        Err(format!(
            "offline: download of {label} returned HTTP {status}"
        ))
    }
}

async fn fetch_range(
    file: &ModelFile,
    part: &Path,
    resume_from: u64,
    label: &str,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<()> {
    notify(&format!(
        "offline: downloading {label} ({})…",
        format_bytes(file.size)
    ))?;
    let mut response = request_file(file, resume_from, label).await?;
    let appending =
        resume_from > 0 && response.status() == nanocode_http::StatusCode::PARTIAL_CONTENT;
    let start_offset = if appending { resume_from } else { 0 };
    check_offer(&response, file.size - start_offset, label)?;
    let mut writer = BufWriter::with_capacity(
        256 * 1024,
        open_part_file(part, appending)
            .map_err(|error| format!("offline: failed to open {}: {error}", part.display()))?,
    );
    let mut written = start_offset;
    let started = Instant::now();
    let mut last_report = Instant::now();
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        format!(
            "offline: interrupted downloading {label}: {}",
            nanocode_http::error_detail(&error)
        )
    })? {
        writer
            .write_all(&chunk)
            .map_err(|error| format!("offline: write failed for {}: {error}", part.display()))?;
        written = written.saturating_add(chunk.len() as u64);
        if written > file.size {
            remove(part)?;
            return Err(format!(
                "offline: download of {label} ran past its {} bytes",
                file.size
            )
            .into());
        }
        if last_report.elapsed() >= Duration::from_millis(PROGRESS_INTERVAL_MS) {
            let line = format_progress(label, written, file.size, start_offset, started.elapsed());
            notify(&line)?;
            last_report = Instant::now();
        }
    }
    writer
        .flush()
        .map_err(|error| format!("offline: flush failed for {}: {error}", part.display()))?;
    if written != file.size {
        let total = file.size;
        return Err(format!(
            "offline: incomplete {label}: got {written}/{total} bytes (re-run to resume)"
        )
        .into());
    }
    notify(&format!(
        "offline: downloaded {label} ({})",
        format_bytes(file.size)
    ))?;
    Ok(())
}

fn open_part_file(path: &Path, append: bool) -> std::io::Result<File> {
    if append {
        OpenOptions::new().create(true).append(true).open(path)
    } else {
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(path)
    }
}

async fn hash_file_async(
    path: &Path,
    expected_size: u64,
    label: &str,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<String> {
    let path = path.to_path_buf();
    let label = label.to_owned();
    let (tx, mut rx) = nanocode_sync::mpsc::channel(32);
    std::thread::Builder::new()
        .name("nanocode-offline-hash".to_owned())
        .spawn(move || {
            let result = hash_file_blocking(&path, expected_size, &label, &tx);
            let _ = tx.blocking_send(WorkerEvent::Done(result));
        })
        .map_err(|error| format!("offline: failed to spawn verifier thread: {error}"))?;
    while let Some(event) = rx.recv().await {
        match event {
            WorkerEvent::Notice(message) => notify(&message)?,
            WorkerEvent::Done(result) => return result.map_err(Into::into),
        }
    }
    Err("offline: verifier thread ended without a result".into())
}

fn hash_file_blocking(
    path: &Path,
    expected_size: u64,
    label: &str,
    tx: &nanocode_sync::mpsc::Sender<WorkerEvent<String>>,
) -> std::result::Result<String, String> {
    let file = File::open(path)
        .map_err(|error| format!("offline: cannot open {}: {error}", path.display()))?;
    let mut reader = BufReader::with_capacity(HASH_BUFFER_BYTES, file);
    let mut buffer = vec![0u8; HASH_BUFFER_BYTES];
    let mut hasher = Sha256::default();
    let mut bytes_done: u64 = 0;
    let mut last_report = Instant::now();
    loop {
        let count = reader
            .read(&mut buffer)
            .map_err(|error| format!("offline: read failed for {}: {error}", path.display()))?;
        if count == 0 {
            break;
        }
        if let Some(slice) = buffer.get(..count) {
            hasher.update(slice);
        }
        bytes_done = bytes_done.saturating_add(count as u64);
        if expected_size >= 64 * 1024 * 1024
            && last_report.elapsed() >= Duration::from_millis(PROGRESS_INTERVAL_MS)
        {
            let percent = percent_of(bytes_done, expected_size);
            let _ = tx.blocking_send(WorkerEvent::Notice(format!(
                "offline: verifying {label} · {percent}%"
            )));
            last_report = Instant::now();
        }
    }
    reader
        .into_inner()
        .sync_all()
        .map_err(|error| format!("offline: cannot sync {}: {error}", path.display()))?;
    Ok(hex_lower(&hasher.finalize()))
}

async fn acquire_exclusive_lock(
    path: &Path,
    wait_message: &str,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<File> {
    let file = open_lock_file(path)?;
    match file.try_lock() {
        Ok(()) => return Ok(file),
        Err(std::fs::TryLockError::WouldBlock) => {
            notify(wait_message)?;
        }
        Err(std::fs::TryLockError::Error(error)) => {
            return Err(format!("offline: failed to lock {}: {error}", path.display()).into());
        }
    }
    let path_owned = path.to_path_buf();
    let (tx, mut rx) = nanocode_sync::mpsc::channel(2);
    std::thread::Builder::new()
        .name("nanocode-offline-lock".to_owned())
        .spawn(move || {
            let outcome = file.lock().map(|()| file).map_err(|error| {
                format!("offline: failed to lock {}: {error}", path_owned.display())
            });
            let _ = tx.blocking_send(outcome);
        })
        .map_err(|error| format!("offline: failed to spawn lock thread: {error}"))?;
    rx.recv()
        .await
        .ok_or_else(|| "offline: lock waiter stopped unexpectedly".to_owned())?
        .map_err(Into::into)
}

fn open_lock_file(path: &Path) -> std::result::Result<File, String> {
    OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(path)
        .map_err(|error| format!("offline: failed to open {}: {error}", path.display()))
}

fn acquire_lease(leases_dir: &Path) -> std::result::Result<LeaseGuard, String> {
    let pid = std::process::id();
    let nonce = nanocode::platform::uuid_v7();
    let path = leases_dir.join(format!("{pid}-{nonce}.lease"));
    let unlocked = path.with_extension("new");
    let file = open_lock_file(&unlocked)?;
    file.lock()
        .and_then(|()| fs::rename(&unlocked, &path))
        .map_err(|error| format!("offline: failed to lock lease {}: {error}", path.display()))?;
    Ok(LeaseGuard { path, file })
}

struct Launch {
    root: PathBuf,
    run: RunDir,
    engine: EnginePaths,
    model: OfflineModel,
}

struct ReadyServer {
    port: u16,
    context_window: Option<u64>,
}

enum Found {
    Stopped,
    Supervised(ServerRecord),
    Orphaned(ServerRecord),
    Unlocked(ServerRecord, UnlockedEngine),
}

struct UnlockedEngine {
    pid: u32,
    supervised: bool,
}

enum Waited {
    Ready(ReadyServer),
    Stopped,
    TimedOut,
}

async fn ensure_server(
    launch: &Launch,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<(ReadyServer, LeaseGuard)> {
    let run = &launch.run;
    let _starting = acquire_exclusive_lock(
        &run.file(SERVER_LOCK),
        "offline: waiting for another nanocode instance to start the local engine…",
        notify,
    )
    .await?;
    let leases_dir = run.file(LEASES_DIR);
    let shared = count_active_leases(&leases_dir)
        .map_err(|error| format!("offline: cannot read {}: {error}", leases_dir.display()))?
        > 0;
    let found = find_server(run).await?;
    if let Some(running) = run.record().map(|record| record.model)
        && shared
        && running != launch.model
    {
        return Err(format!(
            "offline: other sessions still use the local engine with {}; \
             close them first, or use --model {}",
            running.title(),
            running.id()
        )
        .into());
    }
    let lease = acquire_lease(&leases_dir)?;
    if let Some(ready) = join_server(launch, &found, shared, notify).await? {
        return Ok((ready, lease));
    }
    let port = run.record().map(|record| record.port);
    stop_server(run, found).await?;
    Ok((start_server(launch, port, notify).await?, lease))
}

async fn find_server(run: &RunDir) -> crate::host::Result<Found> {
    let deadline = Instant::now() + Duration::from_secs(TERM_TIMEOUT_SECS);
    while !run.engine_stopped()? {
        if let Some(record) = run.supervised_record() {
            return Ok(if run.supervisor_stopped()? {
                Found::Orphaned(record)
            } else {
                Found::Supervised(record)
            });
        }
        if Instant::now() >= deadline {
            let lock = run.file(ENGINE_LOCK);
            return Err(format!(
                "offline: a running engine holds {0} but left no record; \
                 find it with `lsof {0}` and stop it",
                lock.display()
            )
            .into());
        }
        nanocode_platform::sleep(Duration::from_millis(READY_POLL_MS)).await;
    }
    let Some(record) = run.record().filter(|record| record.engine.is_none()) else {
        return Ok(Found::Stopped);
    };
    Ok(match unlocked_engine(run, &record)? {
        Some(engine) => Found::Unlocked(record, engine),
        None => Found::Stopped,
    })
}

async fn join_server(
    launch: &Launch,
    found: &Found,
    shared: bool,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<Option<ReadyServer>> {
    let (record, supervised) = match found {
        Found::Stopped | Found::Orphaned(_) => return Ok(None),
        Found::Supervised(record) => (record, true),
        Found::Unlocked(record, engine) => (record, engine.supervised),
    };
    let wanted = EngineStamp::of(&launch.engine.server_bin, &launch.engine.metallib)?;
    if !(supervised && record.model == launch.model && record.runs(&wanted)) {
        if !shared {
            return Ok(None);
        }
        notify("offline: joining the running engine, which other sessions still use…")?;
    }
    if matches!(found, Found::Unlocked(..)) {
        return Ok(probe_ready_model(record.port)
            .await
            .map(|context_window| ReadyServer {
                port: record.port,
                context_window,
            }));
    }
    match wait_for_ready(&launch.run, notify).await? {
        Waited::Ready(ready) => Ok(Some(ready)),
        Waited::TimedOut if shared => Err(not_ready(&launch.run)),
        Waited::Stopped | Waited::TimedOut => Ok(None),
    }
}

async fn start_server(
    launch: &Launch,
    previous_port: Option<u16>,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<ReadyServer> {
    let run = &launch.run;
    let lock = claim_engine(run).await?;
    let port = usable_port(previous_port)?;
    let log_path = run.file(ENGINE_LOG);
    if log_path.exists() {
        fs::rename(&log_path, run.file(ENGINE_LOG_PREVIOUS))
            .map_err(|error| format!("offline: failed to move {}: {error}", log_path.display()))?;
    }
    for stale in [SERVER_FILE, ENGINE_PID_FILE] {
        remove(&run.file(stale))?;
    }
    notify(&format!(
        "offline: starting local {} engine…",
        launch.model.title()
    ))?;
    let supervisor_pid = spawn_supervisor(launch, port, lock)?;
    match wait_for_ready(run, notify).await? {
        Waited::Ready(ready) => Ok(ready),
        Waited::Stopped => Err(format!(
            "offline: local engine exited before becoming ready:\n{}",
            run.log_tail()
        )
        .into()),
        Waited::TimedOut => {
            let error = not_ready(run);
            let run = run.clone();
            on_worker(move || stop_group(&run, supervisor_pid)).await?;
            Err(error)
        }
    }
}

async fn claim_engine(run: &RunDir) -> crate::host::Result<File> {
    let path = run.file(ENGINE_LOCK);
    let deadline = Instant::now() + Duration::from_secs(KILL_TIMEOUT_SECS);
    while Instant::now() < deadline {
        if let Some(lock) = claim(&path)? {
            return Ok(lock);
        }
        nanocode_platform::sleep(Duration::from_millis(READY_POLL_MS)).await;
    }
    Err(format!("offline: {} is still held", path.display()).into())
}

fn not_ready(run: &RunDir) -> crate::host::Error {
    format!(
        "offline: local engine did not become ready within {READY_TIMEOUT_SECS}s:\n{}",
        run.log_tail()
    )
    .into()
}

fn spawn_supervisor(launch: &Launch, port: u16, lock: File) -> std::result::Result<u32, String> {
    let exe = std::env::current_exe()
        .map_err(|error| format!("offline: cannot locate nanocode binary: {error}"))?;
    let max_concurrent = env_u32(ENV_MAX_CONCURRENT, DEFAULT_MAX_CONCURRENT);
    let log_bytes_max = env_u64(ENV_LOG_BYTES, DEFAULT_LOG_BYTES);
    let mut command = Command::new(exe);
    command
        .env(ENV_SUPERVISOR, "1")
        .env(ENV_SUP_PORT, port.to_string())
        .env(ENV_SUP_ROOT, &launch.root)
        .env(ENV_SUP_SERVER_BIN, &launch.engine.server_bin)
        .env(ENV_SUP_METALLIB, &launch.engine.metallib)
        .env(ENV_SUP_MODEL, launch.model.id())
        .env(ENV_SUP_GRACE, resolve_grace_secs().to_string())
        .env(ENV_SUP_IDLE_SECS, resolve_idle_release_secs().to_string())
        .env(ENV_SUP_CONCURRENT, max_concurrent.to_string())
        .env(ENV_SUP_ANE, env_on_off(ENV_ANE, DEFAULT_ANE))
        .env(ENV_SUP_DFLASH, env_on_off(ENV_DFLASH, DEFAULT_DFLASH))
        .env(ENV_SUP_LOG_BYTES, log_bytes_max.to_string())
        .current_dir(&launch.root)
        .stdin(Stdio::from(lock))
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    lead_group(&mut command);
    let child = command
        .spawn()
        .map_err(|error| format!("offline: failed to spawn supervisor: {error}"))?;
    Ok(child.id())
}

#[cfg(unix)]
fn lead_group(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
}

#[cfg(not(unix))]
fn lead_group(_command: &mut Command) {}

async fn wait_for_ready(
    run: &RunDir,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<Waited> {
    let log_path = run.file(ENGINE_LOG);
    let deadline = Instant::now() + Duration::from_secs(READY_TIMEOUT_SECS);
    let mut last_line = String::new();
    while Instant::now() < deadline {
        let record = run.supervised_record();
        if let Some(record) = &record
            && let Some(context_window) = probe_ready_model(record.port).await
        {
            return Ok(Waited::Ready(ReadyServer {
                port: record.port,
                context_window,
            }));
        }
        if run.engine_stopped()? || record.is_some() && run.supervisor_stopped()? {
            return Ok(Waited::Stopped);
        }
        if let Some(line) = last_meaningful_log_line(&log_path)
            && line != last_line
        {
            notify(&format!("offline: {line}"))?;
            last_line = line;
        }
        nanocode_platform::sleep(Duration::from_millis(READY_POLL_MS)).await;
    }
    Ok(Waited::TimedOut)
}

async fn probe_ready_model(port: u16) -> Option<Option<u64>> {
    #[derive(Deserialize)]
    struct ReadyResponse {
        ready: bool,
    }
    #[derive(Deserialize)]
    struct ModelsResponse {
        data: Vec<ModelEntry>,
    }
    #[derive(Deserialize)]
    struct ModelEntry {
        id: String,
        context_window: Option<u64>,
        context_length: Option<u64>,
        max_model_len: Option<u64>,
    }

    let timeout = Duration::from_secs(PROBE_TIMEOUT_SECS);
    let ready_url = format!("http://127.0.0.1:{port}/ready");
    let ready = nanocode_http::client()
        .get(&ready_url)
        .timeout(timeout)
        .send()
        .await
        .ok()?;
    if !ready.status().is_success() {
        return None;
    }
    let ready_body: ReadyResponse = ready.json().await.ok()?;
    if !ready_body.ready {
        return None;
    }
    let models_url = format!("http://127.0.0.1:{port}/v1/models");
    let models = nanocode_http::client()
        .get(&models_url)
        .timeout(timeout)
        .send()
        .await
        .ok()?;
    if !models.status().is_success() {
        return None;
    }
    let listed: ModelsResponse = models.json().await.ok()?;
    let entry = listed.data.iter().find(|entry| entry.id == MODEL_ID)?;
    Some(
        entry
            .context_window
            .or(entry.context_length)
            .or(entry.max_model_len),
    )
}

pub(crate) fn supervise_if_requested() -> Option<ExitCode> {
    let outcome = if let Ok(group) = std::env::var(ENV_GUARD) {
        run_guard(&group)
    } else if std::env::var_os(ENV_SUPERVISOR).as_deref() == Some(std::ffi::OsStr::new("1")) {
        run_supervisor()
    } else {
        return None;
    };
    Some(match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::FAILURE,
    })
}

struct SupervisorConfig {
    port: u16,
    root: PathBuf,
    server_bin: PathBuf,
    metallib: PathBuf,
    model: OfflineModel,
    grace: Option<Duration>,
    idle_release_secs: u64,
    max_concurrent: u32,
    ane: String,
    dflash: String,
    log_bytes_max: u64,
}

impl SupervisorConfig {
    fn from_env() -> std::result::Result<Self, String> {
        let port: u16 = std::env::var(ENV_SUP_PORT)
            .map_err(|error| error.to_string())?
            .parse()
            .map_err(|error: std::num::ParseIntError| error.to_string())?;
        let root = PathBuf::from(std::env::var(ENV_SUP_ROOT).map_err(|error| error.to_string())?);
        let server_bin =
            PathBuf::from(std::env::var(ENV_SUP_SERVER_BIN).map_err(|error| error.to_string())?);
        let metallib =
            PathBuf::from(std::env::var(ENV_SUP_METALLIB).map_err(|error| error.to_string())?);
        let model = std::env::var(ENV_SUP_MODEL).map_err(|error| error.to_string())?;
        let model = OfflineModel::named(&model)
            .ok_or_else(|| format!("offline: {ENV_SUP_MODEL}: unknown model {model}"))?;
        let grace_secs = env_u64(ENV_SUP_GRACE, DEFAULT_GRACE_SECS);
        let idle_release_secs = env_u64(ENV_SUP_IDLE_SECS, DEFAULT_IDLE_RELEASE_SECS);
        let max_concurrent = env_u32(ENV_SUP_CONCURRENT, DEFAULT_MAX_CONCURRENT);
        Ok(Self {
            port,
            root,
            server_bin,
            metallib,
            model,
            grace: (grace_secs > 0).then(|| Duration::from_secs(grace_secs)),
            idle_release_secs,
            max_concurrent,
            ane: env_on_off(ENV_SUP_ANE, DEFAULT_ANE),
            dflash: env_on_off(ENV_SUP_DFLASH, DEFAULT_DFLASH),
            log_bytes_max: env_u64(ENV_SUP_LOG_BYTES, DEFAULT_LOG_BYTES),
        })
    }
}

fn run_supervisor() -> std::result::Result<(), String> {
    let config = SupervisorConfig::from_env()?;
    let run = RunDir::of(&config.root);
    let supervising = open_lock_file(&run.file(SUPERVISOR_LOCK))?;
    supervising
        .lock()
        .map_err(|error| format!("offline: cannot lock {SUPERVISOR_LOCK}: {error}"))?;
    let outcome = supervise(&config, &run);
    if let Err(error) = &outcome {
        append_log(&run, error);
    }
    outcome.and(remove(&run.file(SERVER_FILE)))
}

fn supervise(config: &SupervisorConfig, run: &RunDir) -> std::result::Result<(), String> {
    let mut guard = spawn_guard()?;
    let mut port = config.port;
    let mut engine = launch_engine(config, run, port);
    let mut idle_since: Option<Instant> = None;
    let mut restarts: Vec<Instant> = Vec::new();
    loop {
        std::thread::sleep(Duration::from_secs(SUPERVISOR_TICK_SECS));
        bound_log(run, config.log_bytes_max);
        if matches!(guard.try_wait(), Ok(Some(_))) {
            match spawn_guard() {
                Ok(spawned) => guard = spawned,
                Err(error) => append_log(run, &error),
            }
        }
        let unused = matches!(count_active_leases(&run.file(LEASES_DIR)), Ok(0));
        let running = engine
            .as_mut()
            .and_then(|child| (!matches!(child.try_wait(), Ok(Some(_)))).then_some(child));
        let Some(child) = running else {
            if unused {
                return Ok(());
            }
            if !record_restart(&mut restarts) {
                return Err("offline: local engine exited repeatedly".to_owned());
            }
            port = usable_port(Some(port))?;
            engine = launch_engine(config, run, port);
            continue;
        };
        let Some(grace) = config.grace.filter(|_| unused) else {
            idle_since = None;
            continue;
        };
        if idle_since.get_or_insert_with(Instant::now).elapsed() < grace {
            continue;
        }
        if try_shutdown_idle(run, child) {
            return Ok(());
        }
        idle_since = None;
    }
}

fn spawn_guard() -> std::result::Result<Child, String> {
    let exe = std::env::current_exe()
        .map_err(|error| format!("offline: cannot locate nanocode binary: {error}"))?;
    let mut command = Command::new(exe);
    command
        .env_remove(ENV_SUPERVISOR)
        .env(ENV_GUARD, std::process::id().to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    lead_group(&mut command);
    command
        .spawn()
        .map_err(|error| format!("offline: failed to spawn the engine guard: {error}"))
}

fn run_guard(group: &str) -> std::result::Result<(), String> {
    let group: u32 = group
        .parse()
        .map_err(|error| format!("offline: {ENV_GUARD}: {error}"))?;
    let root = std::env::var(ENV_SUP_ROOT).map_err(|error| error.to_string())?;
    std::io::copy(&mut std::io::stdin(), &mut std::io::sink())
        .map_err(|error| format!("offline: the engine guard lost its supervisor: {error}"))?;
    let run = RunDir::of(Path::new(&root));
    let owned = run
        .supervised_record()
        .is_some_and(|record| record.supervisor_pid == group);
    if !owned || run.engine_stopped()? {
        return Ok(());
    }
    append_log(&run, "offline: the supervisor died; stopping its engine");
    stop_group(&run, group)
}

fn append_log(run: &RunDir, message: &str) {
    let written = OpenOptions::new()
        .create(true)
        .append(true)
        .open(run.file(ENGINE_LOG))
        .and_then(|mut log| writeln!(log, "{message}"));
    drop(written);
}

fn bound_log(run: &RunDir, bytes_max: u64) {
    let log_path = run.file(ENGINE_LOG);
    if fs::metadata(&log_path).map_or(0, |meta| meta.len()) <= bytes_max {
        return;
    }
    let kept = fs::copy(&log_path, run.file(ENGINE_LOG_PREVIOUS)).map(drop);
    let emptied = OpenOptions::new()
        .write(true)
        .open(&log_path)
        .and_then(|log| log.set_len(0));
    if let Err(error) = kept.and(emptied) {
        append_log(
            run,
            &format!("offline: cannot rotate the engine log: {error}"),
        );
    }
}

fn record_restart(restarts: &mut Vec<Instant>) -> bool {
    let now = Instant::now();
    let window = Duration::from_secs(RESTART_WINDOW_SECS);
    restarts.retain(|stamp| now.duration_since(*stamp) < window);
    if u32::try_from(restarts.len()).unwrap_or(u32::MAX) >= MAX_RESTARTS_PER_WINDOW {
        return false;
    }
    restarts.push(now);
    true
}

fn try_shutdown_idle(run: &RunDir, child: &mut Child) -> bool {
    let Ok(Some(_starting)) = claim(&run.file(SERVER_LOCK)) else {
        return false;
    };
    if !matches!(count_active_leases(&run.file(LEASES_DIR)), Ok(0)) {
        return false;
    }
    stop_child(child).is_ok()
}

fn launch_engine(config: &SupervisorConfig, run: &RunDir, port: u16) -> Option<Child> {
    let launched = EngineStamp::of(&config.server_bin, &config.metallib)
        .map(|engine| ServerRecord::supervised(port, config.model, engine))
        .and_then(|record| write_server_record(&run.file(SERVER_FILE), &record))
        .and_then(|()| spawn_engine_process(config, port, &run.file(ENGINE_LOG)));
    match launched {
        Ok(child) => Some(child),
        Err(error) => {
            append_log(run, &error);
            None
        }
    }
}

fn spawn_engine_process(
    config: &SupervisorConfig,
    port: u16,
    log_path: &Path,
) -> std::result::Result<Child, String> {
    let stdout_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .map_err(|error| format!("offline: cannot open {}: {error}", log_path.display()))?;
    let stderr_file = stdout_file
        .try_clone()
        .map_err(|error| format!("offline: cannot clone log handle: {error}"))?;

    let prefix_cache_dir = config.root.join("cache").join("prefix");
    let _ = fs::create_dir_all(&prefix_cache_dir);
    let mut command = Command::new(&config.server_bin);
    command
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--model-dir")
        .arg(config.model.engine_path(&config.root))
        .arg("--metallib")
        .arg(&config.metallib)
        .arg("--prefix-cache-dir")
        .arg(&prefix_cache_dir)
        .arg("--max-concurrent")
        .arg(config.max_concurrent.to_string())
        .arg("--idle-release-secs")
        .arg(config.idle_release_secs.to_string())
        .arg("--ane")
        .arg(&config.ane)
        .arg("--dflash")
        .arg(&config.dflash)
        .stdin(Stdio::inherit())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file));
    command
        .spawn()
        .map_err(|error| format!("offline: failed to launch {SERVER_BIN_NAME}: {error}"))
}

fn count_active_leases(leases_dir: &Path) -> std::io::Result<u32> {
    let mut active: u32 = 0;
    for entry in fs::read_dir(leases_dir)? {
        let path = entry?.path();
        if path.extension().and_then(std::ffi::OsStr::to_str) != Some("lease") {
            continue;
        }
        let file = match OpenOptions::new().read(true).write(true).open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        match file.try_lock() {
            Ok(()) => {
                let _ = fs::remove_file(&path);
            }
            Err(std::fs::TryLockError::WouldBlock) => {
                active = active.saturating_add(1);
            }
            Err(std::fs::TryLockError::Error(error)) => return Err(error),
        }
    }
    Ok(active)
}

fn claim(path: &Path) -> std::result::Result<Option<File>, String> {
    let file = open_lock_file(path)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(error)) => Err(format!(
            "offline: failed to lock {}: {error}",
            path.display()
        )),
    }
}

fn remove(path: &Path) -> std::result::Result<(), String> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(format!(
            "offline: failed to remove {}: {error}",
            path.display()
        )),
        _ => Ok(()),
    }
}

#[derive(Clone, Copy)]
enum StopSignal {
    Term,
    Kill,
}

impl StopSignal {
    const ALL: [Self; 2] = [Self::Term, Self::Kill];

    const fn patience(self) -> Duration {
        match self {
            Self::Term => Duration::from_secs(TERM_TIMEOUT_SECS),
            Self::Kill => Duration::from_secs(KILL_TIMEOUT_SECS),
        }
    }
}

#[cfg(unix)]
impl StopSignal {
    const fn number(self) -> i32 {
        match self {
            Self::Term => nanocode_sys::libc::SIGTERM,
            Self::Kill => nanocode_sys::libc::SIGKILL,
        }
    }

    fn group(self, group: u32) {
        if let Ok(group) = i32::try_from(group) {
            drop(nanocode_sys::unix::signal_group(group, self.number()));
        }
    }

    fn process(self, pid: u32) {
        if let Ok(pid) = i32::try_from(pid) {
            drop(nanocode_sys::unix::signal_process(pid, self.number()));
        }
    }
}

#[cfg(not(unix))]
impl StopSignal {
    fn group(self, _group: u32) {}

    fn process(self, _pid: u32) {}
}

fn stop(
    what: &str,
    signal: impl Fn(StopSignal),
    mut stopped: impl FnMut() -> std::result::Result<bool, String>,
) -> std::result::Result<(), String> {
    for sent in StopSignal::ALL {
        if stopped()? {
            return Ok(());
        }
        signal(sent);
        let deadline = Instant::now() + sent.patience();
        while Instant::now() < deadline {
            if stopped()? {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(STOP_POLL_MS));
        }
    }
    Err(format!("offline: {what} did not stop"))
}

fn stop_group(run: &RunDir, group: u32) -> std::result::Result<(), String> {
    stop(
        &format!("the local engine in process group {group}"),
        |signal| signal.group(group),
        || run.engine_stopped(),
    )
}

fn stop_child(child: &mut Child) -> std::result::Result<(), String> {
    let pid = child.id();
    stop(
        "the local engine",
        |signal| signal.process(pid),
        || {
            child
                .try_wait()
                .map(|status| status.is_some())
                .map_err(|error| error.to_string())
        },
    )
}

async fn stop_server(run: &RunDir, found: Found) -> crate::host::Result<()> {
    let run = run.clone();
    on_worker(move || match found {
        Found::Stopped => Ok(()),
        Found::Supervised(record) | Found::Orphaned(record) => {
            stop_group(&run, record.supervisor_pid)
        }
        Found::Unlocked(record, engine) => stop(
            &format!("the local engine {}", engine.pid),
            |signal| {
                if engine.supervised {
                    signal.process(record.supervisor_pid);
                }
                signal.process(engine.pid);
            },
            || Ok(engine_parent(engine.pid, record.port)?.is_none()),
        ),
    })
    .await
}

fn unlocked_engine(
    run: &RunDir,
    record: &ServerRecord,
) -> std::result::Result<Option<UnlockedEngine>, String> {
    let recorded = fs::read_to_string(run.file(ENGINE_PID_FILE))
        .ok()
        .and_then(|pid| pid.trim().parse::<u32>().ok())
        .or(record.engine_pid);
    let Some(pid) = recorded else {
        return Ok(None);
    };
    let parent = engine_parent(pid, record.port)?;
    Ok(parent.map(|parent| UnlockedEngine {
        pid,
        supervised: parent == record.supervisor_pid,
    }))
}

fn engine_parent(pid: u32, port: u16) -> std::result::Result<Option<u32>, String> {
    let output = Command::new("ps")
        .args(["-ww", "-o", "ppid=,command=", "-p", &pid.to_string()])
        .stdin(Stdio::null())
        .output()
        .map_err(|error| format!("offline: cannot inspect process {pid}: {error}"))?;
    let listed = String::from_utf8_lossy(&output.stdout);
    let Some((parent, command)) = listed.trim().split_once(' ') else {
        return Ok(None);
    };
    if !command.contains(&format!("--port {port} --model-dir")) {
        return Ok(None);
    }
    parent
        .parse()
        .map(Some)
        .map_err(|error| format!("offline: cannot read the parent of process {pid}: {error}"))
}

async fn on_worker<T: Send + 'static>(
    work: impl FnOnce() -> std::result::Result<T, String> + Send + 'static,
) -> crate::host::Result<T> {
    let (tx, mut rx) = nanocode_sync::mpsc::channel(1);
    std::thread::Builder::new()
        .name("nanocode-offline-stop".to_owned())
        .spawn(move || drop(tx.blocking_send(work())))
        .map_err(|error| format!("offline: failed to spawn a worker thread: {error}"))?;
    rx.recv()
        .await
        .ok_or_else(|| "offline: a worker thread ended without a result".to_owned())?
        .map_err(Into::into)
}

fn read_server_record(path: &Path) -> Option<ServerRecord> {
    let bytes = fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn write_server_record(path: &Path, record: &ServerRecord) -> std::result::Result<(), String> {
    let bytes = serde_json::to_vec_pretty(record)
        .map_err(|error| format!("offline: failed to encode server record: {error}"))?;
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, bytes)
        .map_err(|error| format!("offline: failed to write {}: {error}", tmp.display()))?;
    fs::rename(&tmp, path)
        .map_err(|error| format!("offline: failed to rename {}: {error}", path.display()))
}

fn usable_port(preferred: Option<u16>) -> std::result::Result<u16, String> {
    if let Some(port) = preferred.filter(|port| *port != 0)
        && TcpListener::bind(("127.0.0.1", port)).is_ok()
    {
        return Ok(port);
    }
    TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .map(|address| address.port())
        .map_err(|error| format!("offline: cannot allocate local port: {error}"))
}

fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.as_os_str().to_os_string();
    name.push(".part");
    PathBuf::from(name)
}

fn file_label(rel_path: &str) -> String {
    Path::new(rel_path)
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or(rel_path)
        .to_owned()
}

fn file_mtime_secs(path: &Path) -> std::result::Result<u64, String> {
    let meta = fs::metadata(path)
        .map_err(|error| format!("offline: cannot stat {}: {error}", path.display()))?;
    meta_mtime_secs(&meta)
}

fn meta_mtime_secs(meta: &fs::Metadata) -> std::result::Result<u64, String> {
    Ok(meta_modified(meta)?.as_secs())
}

fn meta_modified(meta: &fs::Metadata) -> std::result::Result<Duration, String> {
    let modified = meta
        .modified()
        .map_err(|error| format!("offline: cannot read mtime: {error}"))?;
    Ok(modified.duration_since(UNIX_EPOCH).unwrap_or_default())
}

fn now_millis() -> u64 {
    u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis(),
    )
    .unwrap_or(u64::MAX)
}

fn resolve_grace_secs() -> u64 {
    if let Ok(value) = std::env::var(ENV_GRACE_SECS)
        && let Some(secs) = parse_duration_secs(&value)
    {
        return secs;
    }
    DEFAULT_GRACE_SECS
}

fn resolve_idle_release_secs() -> u64 {
    if let Ok(value) = std::env::var(ENV_IDLE_RELEASE_SECS)
        && let Some(secs) = parse_duration_secs(&value)
    {
        return secs;
    }
    if let Ok(value) = std::env::var(ENV_IDLE_RELEASE)
        && let Some(secs) = parse_duration_secs(&value)
    {
        return secs;
    }
    DEFAULT_IDLE_RELEASE_SECS
}

fn parse_duration_secs(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed.eq_ignore_ascii_case("never")
        || trimmed.eq_ignore_ascii_case("forever")
    {
        return Some(0);
    }
    if let Ok(secs) = trimmed.parse::<u64>() {
        return Some(secs);
    }
    if let Some(prefix) = trimmed.strip_suffix('s') {
        return prefix.trim().parse::<u64>().ok();
    }
    if let Some(prefix) = trimmed.strip_suffix('m') {
        return prefix
            .trim()
            .parse::<u64>()
            .ok()
            .map(|mins| mins.saturating_mul(60));
    }
    if let Some(prefix) = trimmed.strip_suffix('h') {
        return prefix
            .trim()
            .parse::<u64>()
            .ok()
            .map(|hours| hours.saturating_mul(3600));
    }
    None
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(default)
}

fn env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse().ok())
        .unwrap_or(default)
}

fn env_on_off(name: &str, default: &str) -> String {
    let Ok(value) = std::env::var(name) else {
        return default.to_owned();
    };
    let trimmed = value.trim();
    if trimmed.eq_ignore_ascii_case("on")
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
        || trimmed == "1"
    {
        "on".to_owned()
    } else if trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("no")
        || trimmed == "0"
    {
        "off".to_owned()
    } else {
        default.to_owned()
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const DIGITS: [u8; 16] = *b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        if let Some(&hi) = DIGITS.get(usize::from(byte >> 4)) {
            out.push(char::from(hi));
        }
        if let Some(&lo) = DIGITS.get(usize::from(byte & 0x0f)) {
            out.push(char::from(lo));
        }
    }
    out
}

fn percent_of(done: u64, total: u64) -> u64 {
    if total == 0 {
        return 100;
    }
    u64::try_from(u128::from(done).saturating_mul(100) / u128::from(total)).unwrap_or(100)
}

fn format_bytes(bytes: u64) -> String {
    const GIB: u128 = 1024 * 1024 * 1024;
    const MIB: u128 = 1024 * 1024;
    let count = u128::from(bytes);
    if count >= GIB {
        let scaled = (count.saturating_mul(100) + GIB / 2) / GIB;
        format!("{}.{:02} GiB", scaled / 100, scaled % 100)
    } else if count >= MIB {
        let scaled = (count.saturating_mul(10) + MIB / 2) / MIB;
        format!("{}.{} MiB", scaled / 10, scaled % 10)
    } else {
        format!("{bytes} B")
    }
}

fn format_progress(
    label: &str,
    done: u64,
    total: u64,
    start_offset: u64,
    elapsed: Duration,
) -> String {
    const MIB: u128 = 1024 * 1024;
    let pct = percent_of(done, total);
    let elapsed_ms = elapsed.as_millis();
    let delta = u128::from(done.saturating_sub(start_offset));
    if elapsed_ms > 250 && delta > 0 {
        let bytes_per_sec = delta.saturating_mul(1_000) / elapsed_ms;
        let mb_tenths = delta.saturating_mul(10_000) / elapsed_ms.saturating_mul(MIB);
        let remaining = u128::from(total.saturating_sub(done))
            .saturating_add(bytes_per_sec / 2)
            .checked_div(bytes_per_sec)
            .unwrap_or(0);
        format!(
            "offline: downloading {label} · {} / {} ({pct}%) · {}.{} MB/s · ETA {remaining}s",
            format_bytes(done),
            format_bytes(total),
            mb_tenths / 10,
            mb_tenths % 10
        )
    } else {
        format!(
            "offline: downloading {label} · {} / {} ({pct}%)",
            format_bytes(done),
            format_bytes(total)
        )
    }
}

fn read_tail(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let bytes = file.metadata()?.len();
    file.seek(SeekFrom::Start(bytes.saturating_sub(LOG_TAIL_BYTES)))?;
    let mut tail = Vec::new();
    file.take(LOG_TAIL_BYTES).read_to_end(&mut tail)?;
    Ok(String::from_utf8_lossy(&tail).into_owned())
}

fn last_meaningful_log_line(path: &Path) -> Option<String> {
    read_tail(path)
        .ok()?
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_owned)
}

fn read_log_tail(path: &Path, count: usize) -> String {
    let Ok(content) = read_tail(path) else {
        return "(no engine log yet)".to_owned();
    };
    let lines = content.lines().collect::<Vec<_>>();
    let start = lines.len().saturating_sub(count);
    lines
        .get(start..)
        .map(|slice| slice.join("\n"))
        .unwrap_or_default()
}
