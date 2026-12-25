#[cfg(unix)]
pub mod account;
#[cfg(not(target_family = "wasm"))]
pub mod claim;
pub mod foreground;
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
mod session_context;
mod session_environment;
#[cfg(not(target_family = "wasm"))]
pub mod shell;
mod skills;

use std::{
    ffi::OsString,
    fmt,
    num::NonZeroU64,
    path::{Path, PathBuf},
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
pub use session_context::SessionContext;
#[cfg(not(target_family = "wasm"))]
pub use session_context::{
    CommandPolicy, PolicyCommand, ProcessGroup, Python, PythonHost, PythonLease, PythonWorker,
    SessionShell,
};
pub use session_environment::SessionEnvironment;
pub use skills::{SkillEntry, SkillRoot, SkillSet, resolve_skills};

pub const NANOCODE_HOME_ENV: &str = "NANOCODE_HOME";

pub const CLAUDE_CONFIG_DIR_ENV: &str = "CLAUDE_CONFIG_DIR";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, serde::Deserialize)]
pub struct ContextStepPolicy {
    pub steps: Vec<u8>,
    pub hint_from_percent: Option<u8>,
    pub hint_text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<NonZeroU64>,
}

impl ContextStepPolicy {
    pub fn validate_and_normalize(&mut self) -> Result<(), String> {
        if self.steps.iter().any(|step| !(1..=100).contains(step)) {
            return Err("context steps must be percentages from 1 to 100".into());
        }
        self.steps.sort_unstable();
        self.steps.dedup();
        if let Some(percent) = self.hint_from_percent
            && !(1..=100).contains(&percent)
        {
            return Err("context hint_from_percent must be a percentage from 1 to 100".into());
        }
        let has_hint_text = self
            .hint_text
            .as_deref()
            .is_some_and(|text| !text.trim().is_empty());
        match (self.hint_from_percent.is_some(), has_hint_text) {
            (true, false) => {
                return Err("context hint_from_percent requires non-empty hint_text".into());
            }
            (false, true) => {
                return Err("context hint_text requires hint_from_percent".into());
            }
            (true, true) | (false, false) => {}
        }
        Ok(())
    }
}

#[derive(Default, serde::Deserialize)]
pub struct SessionSettings {
    #[serde(default)]
    pub exact_instructions: bool,
    #[serde(default)]
    pub capture_tool_descriptions: bool,
    pub auto_compact: Option<bool>,
    pub persistence_nudge: Option<bool>,
    pub context_steps: Option<ContextStepPolicy>,
    pub no_subagents: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hidden_tools: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python_environment_note: Option<String>,
    #[serde(skip)]
    pub python_binding_allowed: Option<fn(&str) -> bool>,
    pub tool_timeout_max_ms: Option<u64>,
    pub tool_timeout_error: Option<String>,
    pub tool_output_max_chars: Option<usize>,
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
    pub fn is_tool_hidden(&self, name: &str) -> bool {
        self.hidden_tools.iter().any(|hidden| hidden == name)
    }

    #[must_use]
    pub const fn python_environment_note(&self) -> Option<&str> {
        match &self.python_environment_note {
            Some(note) if !note.is_empty() => Some(note.as_str()),
            _ => None,
        }
    }

    #[must_use]
    pub fn file_read_bytes(&self, native: usize) -> usize {
        self.tool_output_max_chars
            .map_or(native, |cap| cap.min(native))
    }

    #[must_use]
    pub const fn overrides_prefix(&self) -> bool {
        self.exact_instructions
            || self.no_subagents.is_some()
            || !self.hidden_tools.is_empty()
            || self.python_environment_note().is_some()
            || self.disable_background_tasks_tool.is_some()
            || self.web_fetch_command.is_some()
            || self.web_search_command.is_some()
            || self.load_project_instructions.is_some()
            || self.load_user_settings.is_some()
            || self.python_only.is_some()
    }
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
        Self::from_vars(|name| std::env::var_os(name))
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

    fn policy(
        steps: &[u8],
        hint_from_percent: Option<u8>,
        hint_text: Option<&str>,
    ) -> ContextStepPolicy {
        ContextStepPolicy {
            steps: steps.to_vec(),
            hint_from_percent,
            hint_text: hint_text.map(str::to_owned),
            window: None,
        }
    }

    #[test]
    fn context_step_policy_sorts_dedups_and_accepts_a_blank_hint_without_percent() {
        let mut with_hint = policy(&[50, 25, 50, 100, 1], Some(55), Some("save progress"));
        with_hint.validate_and_normalize().expect("valid policy");
        assert_eq!(
            with_hint,
            policy(&[1, 25, 50, 100], Some(55), Some("save progress"))
        );

        let mut blank_hint = policy(&[25], None, Some("   "));
        blank_hint
            .validate_and_normalize()
            .expect("a blank hint_text without hint_from_percent is accepted");
        assert_eq!(blank_hint.steps, [25]);
    }

    #[test]
    fn context_step_policy_rejects_invalid_values() {
        for mut invalid in [
            policy(&[0, 50], None, None),
            policy(&[50, 101], None, None),
            policy(&[25], Some(0), Some("save")),
            policy(&[25], Some(101), Some("save")),
            policy(&[25], Some(50), None),
            policy(&[25], Some(50), Some("   ")),
            policy(&[25], None, Some("save")),
        ] {
            assert!(invalid.validate_and_normalize().is_err(), "{invalid:?}");
        }
    }
}
