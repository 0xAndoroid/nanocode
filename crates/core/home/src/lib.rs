#[cfg(unix)]
pub mod account;
#[cfg(not(target_family = "wasm"))]
pub mod claim;
mod fs_util;
mod instructions;
#[cfg(not(target_family = "wasm"))]
pub mod machine;
#[cfg(unix)]
pub mod private;
mod project;
#[cfg(unix)]
pub mod release;
mod scoped;
#[cfg(unix)]
pub mod service;
mod session_environment;
#[cfg(not(target_family = "wasm"))]
mod session_scope;
#[cfg(not(target_family = "wasm"))]
pub mod shell;
mod skills;

use std::{
    ffi::OsString,
    fmt,
    path::{Path, PathBuf},
    time::Duration,
};

use serde::Serialize;

pub use instructions::{
    GlobalInstructions, InstructionKind, InstructionSource, MAX_INSTRUCTION_FILE_BYTES,
    PROJECT_DOC_SEPARATOR, combine_instructions, global_instructions,
};
#[cfg(not(target_family = "wasm"))]
pub use instructions::{INSTRUCTION_CACHE_TTL, global_instructions_cached};
#[cfg(not(target_family = "wasm"))]
pub use project::project_instructions_cached;
pub use project::{InstructionFile, ProjectHome, ProjectInstructions};
pub use scoped::{PROJECT_INSTRUCTION_FILES, instruction_candidates, instruction_scopes};
pub use session_environment::SessionEnvironment;
#[cfg(not(target_family = "wasm"))]
pub use session_scope::{CommandPolicy, PythonLease, PythonWorker, SessionScope};
pub use skills::{SkillEntry, SkillRoot, SkillSet, resolve_skills};

pub const NANOCODE_HOME_ENV: &str = "NANOCODE_HOME";

pub const CLAUDE_CONFIG_DIR_ENV: &str = "CLAUDE_CONFIG_DIR";

#[derive(Default, serde::Deserialize)]
pub struct SessionSettings {
    #[serde(default)]
    pub exact_instructions: bool,
    pub auto_compact: Option<bool>,
    pub persistence_nudge: Option<bool>,
    pub no_subagents: Option<bool>,
    pub tool_timeout_max_ms: Option<u64>,
    pub tool_timeout_error: Option<String>,
    pub tool_output_max_chars: Option<usize>,
    pub disable_todo_tool: Option<bool>,
    pub disable_background_tasks_tool: Option<bool>,
    pub web_fetch_command: Option<Vec<String>>,
    pub web_search_command: Option<Vec<String>>,
    pub load_project_instructions: Option<bool>,
    pub load_user_settings: Option<bool>,
    pub python_only: Option<bool>,
    #[serde(default)]
    pub shell_commands: ShellCommands,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ShellCommands {
    #[default]
    Background,
    Foreground,
}

impl SessionSettings {
    #[must_use]
    pub fn file_read_bytes(&self, native: usize) -> usize {
        self.tool_output_max_chars
            .map_or(native, |cap| cap.min(native))
    }

    #[must_use]
    pub const fn overrides_prefix(&self) -> bool {
        self.exact_instructions
            || self.no_subagents.is_some()
            || self.disable_todo_tool.is_some()
            || self.disable_background_tasks_tool.is_some()
            || self.web_fetch_command.is_some()
            || self.web_search_command.is_some()
            || self.load_project_instructions.is_some()
            || self.load_user_settings.is_some()
            || self.python_only.is_some()
    }
}

#[cfg(not(target_family = "wasm"))]
static SETTINGS: std::sync::LazyLock<nanocode_sync::Atom<SessionSettings>> =
    std::sync::LazyLock::new(nanocode_sync::Atom::default);

#[cfg(not(target_family = "wasm"))]
pub fn set_session_settings(settings: SessionSettings) {
    SETTINGS.set(settings);
}

#[must_use]
pub fn session_settings() -> std::sync::Arc<SessionSettings> {
    #[cfg(not(target_family = "wasm"))]
    return SessionScope::current().map_or_else(|| SETTINGS.get(), |scope| scope.settings.clone());
    #[cfg(target_family = "wasm")]
    std::sync::Arc::default()
}

#[must_use]
pub fn var_os(name: &str) -> Option<OsString> {
    #[cfg(not(target_family = "wasm"))]
    if let Some(scope) = SessionScope::current() {
        return scope.var_os(name);
    }
    std::env::var_os(name)
}

#[must_use]
pub fn bash_timeout_error(timeout: Duration) -> Option<String> {
    if Duration::from_millis(bash_timeout_ms()?) != timeout {
        return None;
    }
    session_settings().tool_timeout_error.clone()
}

#[must_use]
pub fn bash_timeout_ms() -> Option<u64> {
    if let Some(limit) = session_settings().tool_timeout_max_ms {
        return Some(limit);
    }
    var_os("NANOCODE_TOOL_TIMEOUT_MAX_MS")?
        .to_str()?
        .trim()
        .parse()
        .ok()
        .filter(|ms| *ms > 0)
}

#[cfg(not(target_family = "wasm"))]
static NANOCODE_HOME_OVERRIDE: std::sync::LazyLock<nanocode_sync::Atom<Option<PathBuf>>> =
    std::sync::LazyLock::new(|| nanocode_sync::Atom::new(None));

#[cfg(not(target_family = "wasm"))]
pub fn set_nanocode_home_override(path: Option<PathBuf>) {
    NANOCODE_HOME_OVERRIDE.set(path);
}

#[cfg(target_family = "wasm")]
pub fn set_nanocode_home_override(_path: Option<PathBuf>) {}

#[cfg(not(target_family = "wasm"))]
#[must_use]
pub fn nanocode_home_override() -> Option<PathBuf> {
    match SessionScope::current() {
        Some(scope) => Some(scope.nanocode_home.clone()),
        None => NANOCODE_HOME_OVERRIDE.get().as_ref().clone(),
    }
}

#[cfg(target_family = "wasm")]
#[must_use]
pub const fn nanocode_home_override() -> Option<PathBuf> {
    None
}

#[derive(Debug)]
pub enum HomeError {
    Unavailable(&'static str),
}

impl std::fmt::Display for HomeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(value) => write!(
                formatter,
                "home directory is unavailable; set HOME (or {value})"
            ),
        }
    }
}

impl std::error::Error for HomeError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    User,

    Project,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    Info,

    Warning,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Diagnostic {
    pub level: Level,
    pub path: PathBuf,
    pub message: String,
}

impl Diagnostic {
    pub(crate) fn info(path: impl Into<PathBuf>, message: impl Into<String>) -> Self {
        Self {
            level: Level::Info,
            path: path.into(),
            message: message.into(),
        }
    }
    pub(crate) fn warning(path: impl Into<PathBuf>, message: impl Into<String>) -> Self {
        Self {
            level: Level::Warning,
            path: path.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let level = match self.level {
            Level::Info => "info",
            Level::Warning => "warning",
        };
        write!(f, "{level}: {}: {}", self.path.display(), self.message)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AgentHome {
    nanocode_home: PathBuf,
    claude_home: PathBuf,
    user_home: Option<PathBuf>,
}

impl AgentHome {
    pub fn new(nanocode_home: impl Into<PathBuf>, claude_home: impl Into<PathBuf>) -> Self {
        Self {
            nanocode_home: nanocode_home.into(),
            claude_home: claude_home.into(),
            user_home: None,
        }
    }

    #[must_use]
    pub fn with_user_home(mut self, user_home: Option<PathBuf>) -> Self {
        self.user_home = user_home;
        self
    }

    pub fn from_env() -> Result<Self, HomeError> {
        let override_home = nanocode_home_override();
        let home = Self::from_vars(|name| {
            if name == NANOCODE_HOME_ENV
                && let Some(path) = &override_home
            {
                return Some(path.as_os_str().to_owned());
            }
            var_os(name)
        })?;
        #[cfg(not(target_family = "wasm"))]
        if let Some(scope) = SessionScope::current() {
            if scope.nanocode_home.is_relative() {
                return Err(HomeError::Unavailable(NANOCODE_HOME_ENV));
            }
            if home.user_home().is_some_and(Path::is_relative) {
                return Err(HomeError::Unavailable("HOME"));
            }
            if home.claude_home().is_relative() {
                return Err(HomeError::Unavailable(CLAUDE_CONFIG_DIR_ENV));
            }
        }
        Ok(home)
    }

    pub fn from_vars(var: impl Fn(&str) -> Option<OsString>) -> Result<Self, HomeError> {
        let get = |name: &str| {
            var(name)
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
        };
        let user_home = get("HOME").or_else(|| get("USERPROFILE"));
        let nanocode_home = match get(NANOCODE_HOME_ENV) {
            Some(path) => path,
            None => user_home
                .as_ref()
                .ok_or(HomeError::Unavailable(NANOCODE_HOME_ENV))?
                .join(".nanocode"),
        };
        if session_settings().load_user_settings == Some(false) {
            return Ok(Self::new(&nanocode_home, nanocode_home.join("claude")));
        }
        let claude_home = match get(CLAUDE_CONFIG_DIR_ENV) {
            Some(path) => path,
            None => user_home
                .as_ref()
                .ok_or(HomeError::Unavailable(CLAUDE_CONFIG_DIR_ENV))?
                .join(".claude"),
        };
        Ok(Self {
            nanocode_home,
            claude_home,
            user_home,
        })
    }

    pub fn nanocode_home(&self) -> &Path {
        &self.nanocode_home
    }

    pub fn claude_home(&self) -> &Path {
        &self.claude_home
    }

    pub fn user_home(&self) -> Option<&Path> {
        self.user_home.as_deref()
    }

    pub fn project(&self, workspace: impl AsRef<Path>) -> ProjectHome {
        ProjectHome::discover(workspace)
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    #[test]
    fn nanocode_home_override_wins_in_from_env() {
        let custom = PathBuf::from("/tmp/nanocode-custom-home-test");
        set_nanocode_home_override(Some(custom.clone()));
        let resolved = AgentHome::from_env().expect("AgentHome::from_env should succeed");
        set_nanocode_home_override(None);
        assert_eq!(resolved.nanocode_home(), custom.as_path());
    }
}
