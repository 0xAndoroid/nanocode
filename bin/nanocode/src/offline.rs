use std::{
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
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

pub(crate) const MODEL_ID: &str = "offline";
pub(crate) const PROVIDER_NAME: &str = "offline";

const MODEL_DIR_NAME: &str = "spellbreaker-v2-qwen4-35b-a3b-iq4-xs";
const VERIFIED_FILE: &str = ".verified.json";
const SERVER_FILE: &str = "server.json";
const SERVER_LOCK: &str = "server.lock";
const DOWNLOAD_LOCK: &str = "download.lock";
const ENGINE_LOG: &str = "engine.log";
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

const ENV_SUPERVISOR: &str = "NANOCODE_OFFLINE_SUPERVISOR";
const ENV_SUP_PORT: &str = "NANOCODE_OFFLINE_SUP_PORT";
const ENV_SUP_ROOT: &str = "NANOCODE_OFFLINE_SUP_ROOT";
const ENV_SUP_SERVER_BIN: &str = "NANOCODE_OFFLINE_SUP_SERVER_BIN";
const ENV_SUP_METALLIB: &str = "NANOCODE_OFFLINE_SUP_METALLIB";
const ENV_SUP_MODEL_DIR: &str = "NANOCODE_OFFLINE_SUP_MODEL_DIR";
const ENV_SUP_GRACE: &str = "NANOCODE_OFFLINE_SUP_GRACE";
const ENV_SUP_IDLE_SECS: &str = "NANOCODE_OFFLINE_SUP_IDLE_SECS";
const ENV_SUP_CONCURRENT: &str = "NANOCODE_OFFLINE_SUP_CONCURRENT";
const ENV_SUP_ANE: &str = "NANOCODE_OFFLINE_SUP_ANE";
const ENV_SUP_DFLASH: &str = "NANOCODE_OFFLINE_SUP_DFLASH";

const DEFAULT_GRACE_SECS: u64 = 0;
const DEFAULT_IDLE_RELEASE_SECS: u64 = 1_800;
const DEFAULT_MAX_CONCURRENT: u32 = 8;
const DEFAULT_ANE: &str = "off";
const DEFAULT_DFLASH: &str = "on";
const STALL_TIMEOUT_SECS: u64 = 300;
const READY_TIMEOUT_SECS: u64 = 300;
const PROBE_TIMEOUT_SECS: u64 = 2;
const READY_POLL_MS: u64 = 100;
const SUPERVISOR_TICK_SECS: u64 = 1;
const CHILD_STOP_TIMEOUT_SECS: u64 = 20;
const CHILD_STOP_POLL_MS: u64 = 200;
const PID_STOP_TIMEOUT_SECS: u64 = 5;
const PID_STOP_POLL_MS: u64 = 150;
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

const PINNED_FILES: [ModelFile; 4] = [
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

pub(crate) fn model() -> ModelSelection {
    ModelSelection::Codex(Model::Custom(nanocode::CustomModel::new(MODEL_ID)))
}

pub(crate) fn is_offline_name(value: &str) -> bool {
    value.trim().eq_ignore_ascii_case(MODEL_ID)
}

#[derive(Clone)]
pub(crate) struct OfflineServer {
    base_url: Arc<str>,
    context_window: Option<u64>,
    _lease: Arc<LeaseGuard>,
}

impl OfflineServer {
    pub(crate) fn openai(&self) -> nanocode::codex::OpenAiBuilder {
        nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("offline"))
            .chat_gateway(
                nanocode::codex::transport::ChatGateway::opencode_go()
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

#[derive(Serialize, Deserialize)]
struct ServerRecord {
    port: u16,
    base_url: String,
    supervisor_pid: u32,
    engine_pid: Option<u32>,
    context_window: Option<u64>,
    started_at_ms: u64,
    #[serde(default)]
    server_bin_mtime_secs: Option<u64>,
    #[serde(default)]
    metallib_mtime_secs: Option<u64>,
}

enum WorkerEvent<T> {
    Notice(String),
    Done(std::result::Result<T, String>),
}

pub(crate) async fn ensure_ready(
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<OfflineServer> {
    nanocode::codex::transport::install_default_rustls_crypto_provider();
    let root = offline_root()?;
    let run_dir = root.join("run");
    let leases_dir = run_dir.join("leases");
    let model_dir = root.join("models").join(MODEL_DIR_NAME);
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
    ensure_weights(&run_dir, &model_dir, notify).await?;
    let lease = Arc::new(acquire_lease(&leases_dir)?);
    let (base_url, context_window) =
        ensure_server(&root, &run_dir, &engine, &model_dir, notify).await?;
    Ok(OfflineServer {
        base_url: Arc::from(base_url),
        context_window,
        _lease: lease,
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
    run_dir: &Path,
    model_dir: &Path,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<()> {
    if is_manifest_valid(model_dir) {
        return Ok(());
    }
    let lock_path = run_dir.join(DOWNLOAD_LOCK);
    let _lock = acquire_exclusive_lock(
        &lock_path,
        "offline: waiting for another nanocode instance to finish downloading weights…",
        notify,
    )
    .await?;
    if is_manifest_valid(model_dir) {
        return Ok(());
    }
    let mut verified = Vec::with_capacity(PINNED_FILES.len());
    for file in &PINNED_FILES {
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

fn is_manifest_valid(model_dir: &Path) -> bool {
    let manifest_path = model_dir.join(VERIFIED_FILE);
    let Ok(bytes) = fs::read(&manifest_path) else {
        return false;
    };
    let Ok(manifest) = serde_json::from_slice::<VerifiedManifest>(&bytes) else {
        return false;
    };
    if manifest.files.len() != PINNED_FILES.len() {
        return false;
    }
    for pinned in &PINNED_FILES {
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

async fn fetch_range(
    file: &ModelFile,
    part: &Path,
    resume_from: u64,
    label: &str,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<()> {
    let mut request = nanocode_http::client()
        .get(file.url)
        .header(ACCEPT_ENCODING, "identity");
    if resume_from > 0 {
        request = request.header(RANGE, format!("bytes={resume_from}-"));
    }
    notify(&format!(
        "offline: downloading {label} ({})…",
        format_bytes(file.size)
    ))?;
    let mut response = request.send().await.map_err(|error| {
        format!(
            "offline: failed to download {label}: {}",
            nanocode_http::error_detail(&error)
        )
    })?;
    let status = response.status();
    let appending = resume_from > 0 && status == nanocode_http::StatusCode::PARTIAL_CONTENT;
    if !status.is_success() {
        return Err(format!("offline: download of {label} returned HTTP {status}").into());
    }
    let mut writer = BufWriter::with_capacity(
        256 * 1024,
        open_part_file(part, appending)
            .map_err(|error| format!("offline: failed to open {}: {error}", part.display()))?,
    );
    let mut written = if appending { resume_from } else { 0 };
    let started = Instant::now();
    let start_offset = written;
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
    let file = open_lock_file(&path)?;
    file.lock()
        .map_err(|error| format!("offline: failed to lock lease {}: {error}", path.display()))?;
    Ok(LeaseGuard { path, file })
}

async fn ensure_server(
    root: &Path,
    run_dir: &Path,
    engine: &EnginePaths,
    model_dir: &Path,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<(String, Option<u64>)> {
    let lock_path = run_dir.join(SERVER_LOCK);
    let _lock = acquire_exclusive_lock(
        &lock_path,
        "offline: waiting for another nanocode instance to start the local engine…",
        notify,
    )
    .await?;

    let server_bin_mtime = file_mtime_secs(&engine.server_bin).ok();
    let metallib_mtime = file_mtime_secs(&engine.metallib).ok();
    let record_path = run_dir.join(SERVER_FILE);
    if let Some(existing) = read_server_record(&record_path) {
        let binary_matches = existing.server_bin_mtime_secs == server_bin_mtime
            && existing.metallib_mtime_secs == metallib_mtime;
        if binary_matches && let Some(window) = probe_ready_model(existing.port).await {
            return Ok((existing.base_url, window.or(existing.context_window)));
        }
        cleanup_stale_server(&existing);
        let _ = fs::remove_file(&record_path);
    }

    let port = pick_free_port()?;
    let log_path = run_dir.join(ENGINE_LOG);
    let _ = fs::remove_file(&log_path);
    let engine_pid_path = run_dir.join(ENGINE_PID_FILE);
    let _ = fs::remove_file(&engine_pid_path);

    notify("offline: starting local Qwen4-35B-A3B engine…")?;
    let supervisor_pid = spawn_supervisor(root, engine, model_dir, port)?;
    let window = wait_for_ready(port, supervisor_pid, &log_path, notify).await?;
    let engine_pid = fs::read_to_string(&engine_pid_path)
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok());
    let base_url = format!("http://127.0.0.1:{port}/v1");
    let record = ServerRecord {
        port,
        base_url: base_url.clone(),
        supervisor_pid,
        engine_pid,
        context_window: window,
        started_at_ms: now_millis(),
        server_bin_mtime_secs: server_bin_mtime,
        metallib_mtime_secs: metallib_mtime,
    };
    write_server_record(&record_path, &record)?;
    Ok((base_url, window))
}

fn spawn_supervisor(
    root: &Path,
    engine: &EnginePaths,
    model_dir: &Path,
    port: u16,
) -> std::result::Result<u32, String> {
    let exe = std::env::current_exe()
        .map_err(|error| format!("offline: cannot locate nanocode binary: {error}"))?;
    let grace_secs = resolve_grace_secs();
    let idle_release_secs = resolve_idle_release_secs();
    let max_concurrent = env_u32(ENV_MAX_CONCURRENT, DEFAULT_MAX_CONCURRENT);
    let ane = env_on_off(ENV_ANE, DEFAULT_ANE);
    let dflash = env_on_off(ENV_DFLASH, DEFAULT_DFLASH);

    let mut command = Command::new(exe);
    command
        .env(ENV_SUPERVISOR, "1")
        .env(ENV_SUP_PORT, port.to_string())
        .env(ENV_SUP_ROOT, root)
        .env(ENV_SUP_SERVER_BIN, &engine.server_bin)
        .env(ENV_SUP_METALLIB, &engine.metallib)
        .env(ENV_SUP_MODEL_DIR, model_dir)
        .env(ENV_SUP_GRACE, grace_secs.to_string())
        .env(ENV_SUP_IDLE_SECS, idle_release_secs.to_string())
        .env(ENV_SUP_CONCURRENT, max_concurrent.to_string())
        .env(ENV_SUP_ANE, ane)
        .env(ENV_SUP_DFLASH, dflash)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let child = command
        .spawn()
        .map_err(|error| format!("offline: failed to spawn supervisor: {error}"))?;
    Ok(child.id())
}

async fn wait_for_ready(
    port: u16,
    supervisor_pid: u32,
    log_path: &Path,
    notify: &mut (dyn FnMut(&str) -> crate::host::Result<()> + Send),
) -> crate::host::Result<Option<u64>> {
    let deadline = Instant::now() + Duration::from_secs(READY_TIMEOUT_SECS);
    let mut last_line = String::new();
    while Instant::now() < deadline {
        if let Some(window) = probe_ready_model(port).await {
            return Ok(window);
        }
        if !pid_alive(supervisor_pid) {
            let tail = read_log_tail(log_path, 12);
            return Err(
                format!("offline: local engine exited before becoming ready:\n{tail}").into(),
            );
        }
        if let Some(line) = last_meaningful_log_line(log_path)
            && line != last_line
        {
            notify(&format!("offline: {line}"))?;
            last_line = line;
        }
        nanocode_platform::sleep(Duration::from_millis(READY_POLL_MS)).await;
    }
    stop_pid(supervisor_pid);
    let tail = read_log_tail(log_path, 12);
    Err(
        format!("offline: local engine did not become ready within {READY_TIMEOUT_SECS}s:\n{tail}")
            .into(),
    )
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
    if std::env::var_os(ENV_SUPERVISOR).as_deref() != Some(std::ffi::OsStr::new("1")) {
        return None;
    }
    Some(match run_supervisor() {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::FAILURE,
    })
}

struct SupervisorConfig {
    port: u16,
    root: PathBuf,
    server_bin: PathBuf,
    metallib: PathBuf,
    model_dir: PathBuf,
    grace: Option<Duration>,
    idle_release_secs: u64,
    max_concurrent: u32,
    ane: String,
    dflash: String,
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
        let model_dir =
            PathBuf::from(std::env::var(ENV_SUP_MODEL_DIR).map_err(|error| error.to_string())?);
        let grace_secs = env_u64(ENV_SUP_GRACE, DEFAULT_GRACE_SECS);
        let idle_release_secs = env_u64(ENV_SUP_IDLE_SECS, DEFAULT_IDLE_RELEASE_SECS);
        let max_concurrent = env_u32(ENV_SUP_CONCURRENT, DEFAULT_MAX_CONCURRENT);
        Ok(Self {
            port,
            root,
            server_bin,
            metallib,
            model_dir,
            grace: (grace_secs > 0).then(|| Duration::from_secs(grace_secs)),
            idle_release_secs,
            max_concurrent,
            ane: env_on_off(ENV_SUP_ANE, DEFAULT_ANE),
            dflash: env_on_off(ENV_SUP_DFLASH, DEFAULT_DFLASH),
        })
    }
}

fn run_supervisor() -> std::result::Result<(), String> {
    let config = SupervisorConfig::from_env()?;
    let run_dir = config.root.join("run");
    let leases_dir = run_dir.join("leases");
    let log_path = run_dir.join(ENGINE_LOG);
    let pid_path = run_dir.join(ENGINE_PID_FILE);
    let server_file = run_dir.join(SERVER_FILE);
    let server_lock = run_dir.join(SERVER_LOCK);

    let mut child = spawn_engine_process(&config, &log_path)?;
    let _ = fs::write(&pid_path, child.id().to_string());
    let mut idle_since: Option<Instant> = None;
    let mut restarts: Vec<Instant> = Vec::new();

    loop {
        std::thread::sleep(Duration::from_secs(SUPERVISOR_TICK_SECS));
        let active = count_active_leases(&leases_dir);
        if let Ok(Some(_)) = child.try_wait() {
            if active == 0 {
                clear_runtime_files(&server_file, &pid_path);
                return Ok(());
            }
            if !record_restart(&mut restarts) {
                clear_runtime_files(&server_file, &pid_path);
                return Err("offline: local engine exited repeatedly".to_owned());
            }
            child = spawn_engine_process(&config, &log_path)?;
            let _ = fs::write(&pid_path, child.id().to_string());
            continue;
        }
        if active > 0 {
            idle_since = None;
            continue;
        }
        let Some(grace) = config.grace else {
            idle_since = None;
            continue;
        };
        if idle_since.get_or_insert_with(Instant::now).elapsed() < grace {
            continue;
        }
        if try_shutdown_idle(
            &server_lock,
            &leases_dir,
            &server_file,
            &pid_path,
            &mut child,
        ) {
            return Ok(());
        }
        idle_since = None;
    }
}

fn clear_runtime_files(server_file: &Path, pid_path: &Path) {
    let _ = fs::remove_file(server_file);
    let _ = fs::remove_file(pid_path);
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

fn try_shutdown_idle(
    server_lock: &Path,
    leases_dir: &Path,
    server_file: &Path,
    pid_path: &Path,
    child: &mut Child,
) -> bool {
    let Ok(lock_file) = open_lock_file(server_lock) else {
        return false;
    };
    if lock_file.try_lock().is_err() {
        return false;
    }
    if count_active_leases(leases_dir) > 0 {
        let _ = lock_file.unlock();
        return false;
    }
    clear_runtime_files(server_file, pid_path);
    stop_child(child);
    let _ = lock_file.unlock();
    true
}

fn spawn_engine_process(
    config: &SupervisorConfig,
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
        .arg(config.port.to_string())
        .arg("--model-dir")
        .arg(&config.model_dir)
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
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file));
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    command
        .spawn()
        .map_err(|error| format!("offline: failed to launch {SERVER_BIN_NAME}: {error}"))
}

fn count_active_leases(leases_dir: &Path) -> u32 {
    let Ok(entries) = fs::read_dir(leases_dir) else {
        return 0;
    };
    let mut active: u32 = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(std::ffi::OsStr::to_str) != Some("lease") {
            continue;
        }
        let Ok(file) = OpenOptions::new().read(true).write(true).open(&path) else {
            continue;
        };
        match file.try_lock() {
            Ok(()) => {
                let _ = file.unlock();
                let _ = fs::remove_file(&path);
            }
            Err(std::fs::TryLockError::WouldBlock) => {
                active = active.saturating_add(1);
            }
            Err(std::fs::TryLockError::Error(_)) => {}
        }
    }
    active
}

fn stop_child(child: &mut Child) {
    let pid = child.id();
    let pgrp = format!("-{pid}");
    let _ = Command::new("/bin/kill")
        .args(["-TERM", &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let deadline = Instant::now() + Duration::from_secs(CHILD_STOP_TIMEOUT_SECS);
    while Instant::now() < deadline {
        if matches!(child.try_wait(), Ok(Some(_))) {
            let _ = Command::new("/bin/kill")
                .args(["-TERM", &pgrp])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            return;
        }
        std::thread::sleep(Duration::from_millis(CHILD_STOP_POLL_MS));
    }
    let _ = Command::new("/bin/kill")
        .args(["-KILL", &pgrp])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let _ = child.kill();
    let _ = child.wait();
}

fn cleanup_stale_server(record: &ServerRecord) {
    stop_pid(record.supervisor_pid);
    if let Some(pid) = record.engine_pid {
        stop_pid(pid);
    }
}

fn stop_pid(pid: u32) {
    let pgrp = format!("-{pid}");
    if !pid_alive(pid) {
        let _ = Command::new("/bin/kill")
            .args(["-KILL", &pgrp])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        return;
    }
    let _ = Command::new("/bin/kill")
        .args(["-TERM", &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let deadline = Instant::now() + Duration::from_secs(PID_STOP_TIMEOUT_SECS);
    while Instant::now() < deadline {
        if !pid_alive(pid) {
            let _ = Command::new("/bin/kill")
                .args(["-TERM", &pgrp])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            return;
        }
        std::thread::sleep(Duration::from_millis(PID_STOP_POLL_MS));
    }
    let _ = Command::new("/bin/kill")
        .args(["-KILL", &pgrp])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    let _ = Command::new("/bin/kill")
        .args(["-KILL", &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn pid_alive(pid: u32) -> bool {
    Command::new("/bin/kill")
        .args(["-0", &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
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

fn pick_free_port() -> std::result::Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|error| format!("offline: cannot allocate local port: {error}"))?;
    let port = listener
        .local_addr()
        .map_err(|error| format!("offline: cannot read local port: {error}"))?
        .port();
    drop(listener);
    Ok(port)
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
    let modified = meta
        .modified()
        .map_err(|error| format!("offline: cannot read mtime: {error}"))?;
    Ok(modified
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs())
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

fn last_meaningful_log_line(path: &Path) -> Option<String> {
    let content = fs::read_to_string(path).ok()?;
    content
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_owned)
}

fn read_log_tail(path: &Path, count: usize) -> String {
    let Ok(content) = fs::read_to_string(path) else {
        return "(no engine log yet)".to_owned();
    };
    let lines = content.lines().collect::<Vec<_>>();
    let start = lines.len().saturating_sub(count);
    lines
        .get(start..)
        .map(|slice| slice.join("\n"))
        .unwrap_or_default()
}
