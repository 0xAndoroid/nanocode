#[cfg(not(target_family = "wasm"))]
use std::sync::Arc;
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

use crate::{AgentHome, CLAUDE_CONFIG_DIR_ENV, HomeError, SessionSettings};

#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(untagged)]
pub enum PolicyCommand {
    Script(String),
    Argv(Vec<String>),
}

#[cfg(not(target_family = "wasm"))]
pub type CommandPolicy = Arc<dyn Fn(PolicyCommand, &Path) -> Result<(), String> + Send + Sync>;

/// Ownership of the file that keeps a Python interpreter alive.
#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PythonLease {
    /// The engine creates and retires the file under its session home.
    Session,
    /// The caller opens a regular file at this absolute path before dispatch,
    /// may reuse it across sessions, and deletes it to retire the interpreter.
    /// The engine never creates or removes the file.
    Inherited(PathBuf),
}

/// Embedded sessions and configured Hands supply an absolute client executable
/// and its lease. The standalone CLI finds the client via `NANOCODE_PYREPL_BIN` or `PATH`.
///
/// `arguments` precede the client's own, so an interpreter can run a client that the
/// platform cannot execute.
///
/// Only the client receives `PYREPL_LEASE`. It maps the file identity to a worker
/// directory and manages cleanup. With `--report-directory` it writes the absolute
/// directory as a newline-terminated JSON string on stdout before reading the cell on stdin.
#[cfg(not(target_family = "wasm"))]
pub struct PythonWorker {
    pub executable: PathBuf,
    pub arguments: Vec<OsString>,
    pub lease: PythonLease,
}

#[cfg(not(target_family = "wasm"))]
impl PythonWorker {
    #[must_use]
    pub fn absolute_paths(&self) -> bool {
        self.executable.is_absolute()
            && match &self.lease {
                PythonLease::Session => true,
                PythonLease::Inherited(path) => path.is_absolute(),
            }
    }
}

#[cfg(not(target_family = "wasm"))]
pub trait ProcessGroup: Send {
    fn disarm(&mut self);
}

#[cfg(not(target_family = "wasm"))]
pub trait PythonHost: Send + Sync {
    fn environment(&self, context: &SessionContext) -> Vec<(OsString, OsString)>;

    fn process_group(&self, process_id: u32) -> Box<dyn ProcessGroup>;

    fn redact(
        &self,
        context: &SessionContext,
        extra: &[(OsString, OsString)],
        stdout: &[u8],
        stderr: &[u8],
    ) -> (Vec<u8>, Vec<u8>);

    fn capture(
        &self,
        context: &SessionContext,
        extra: &[(OsString, OsString)],
        limit: usize,
        stdout: nanocode_io::BufReader<nanocode_executor::process::ChildStdout>,
        stderr: nanocode_executor::process::ChildStderr,
    ) -> nanocode_sync::future::BoxFuture<'static, std::io::Result<(String, bool)>>;

    fn check_command<'a>(
        &'a self,
        context: &'a SessionContext,
        command: PolicyCommand,
        cwd: &'a Path,
    ) -> nanocode_sync::future::BoxFuture<'a, Result<(), String>>;
}

#[cfg(not(target_family = "wasm"))]
pub struct Python {
    pub worker: PythonWorker,
    pub host: Arc<dyn PythonHost>,
}

#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionShell {
    Bundled(crate::shell::Shell),
    System(PathBuf),
    Disabled,
}

pub struct SessionContext {
    #[cfg(not(target_family = "wasm"))]
    stored_workspace: bool,
    pub settings: SessionSettings,
    pub nanocode_home: PathBuf,
    pub environment: Vec<(OsString, OsString)>,
    #[cfg(not(target_family = "wasm"))]
    pub pass_env: Vec<(OsString, OsString)>,
    #[cfg(not(target_family = "wasm"))]
    pub pyrepl: Result<Python, String>,
    #[cfg(not(target_family = "wasm"))]
    pub shell: SessionShell,
    #[cfg(not(target_family = "wasm"))]
    pub commands: Option<CommandPolicy>,
    #[cfg(not(target_family = "wasm"))]
    output_secrets: nanocode_sync::Atom<Vec<Arc<str>>>,
    #[cfg(not(target_family = "wasm"))]
    foreground: nanocode_sync::Atom<
        std::collections::BTreeMap<String, std::sync::Weak<crate::foreground::Foreground>>,
    >,
}

impl std::fmt::Debug for SessionContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionContext")
            .field("nanocode_home", &self.nanocode_home)
            .finish_non_exhaustive()
    }
}

impl SessionContext {
    #[cfg(not(target_family = "wasm"))]
    pub fn track_foreground(
        &self,
        session_id: &str,
    ) -> Result<Arc<crate::foreground::Foreground>, crate::foreground::Unknown> {
        let owner = Arc::new(crate::foreground::Foreground::new(session_id));
        self.foreground.modify(|sessions| {
            sessions.retain(|_, existing| existing.strong_count() > 0);
            if session_id.is_empty() || sessions.contains_key(session_id) {
                return Err(crate::foreground::Unknown);
            }
            sessions.insert(session_id.to_owned(), Arc::downgrade(&owner));
            Ok(())
        })?;
        Ok(owner)
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn foreground(&self, session_id: &str) -> Option<Arc<crate::foreground::Foreground>> {
        self.foreground
            .read(|sessions| sessions.get(session_id)?.upgrade())
    }

    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn new(
        nanocode_home: PathBuf,
        settings: SessionSettings,
        environment: Vec<(OsString, OsString)>,
        shell: SessionShell,
        commands: Option<CommandPolicy>,
    ) -> Self {
        Self {
            stored_workspace: false,
            settings,
            nanocode_home,
            environment,
            pass_env: Vec::new(),
            pyrepl: Err("session requires an absolute pyrepl executable path".to_owned()),
            shell,
            commands,
            output_secrets: nanocode_sync::Atom::default(),
            foreground: nanocode_sync::Atom::default(),
        }
    }

    #[cfg(target_family = "wasm")]
    #[must_use]
    pub fn new(
        nanocode_home: PathBuf,
        settings: SessionSettings,
        environment: Vec<(OsString, OsString)>,
    ) -> Self {
        Self {
            settings,
            nanocode_home,
            environment,
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn transient_fork(home: PathBuf, settings: SessionSettings) -> Self {
        Self {
            stored_workspace: true,
            ..Self::new(home, settings, Vec::new(), SessionShell::Disabled, None)
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub const fn uses_stored_workspace(&self) -> bool {
        self.stored_workspace
    }

    #[cfg(target_family = "wasm")]
    #[must_use]
    pub const fn uses_stored_workspace(&self) -> bool {
        false
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn validate_tool_environment(
        environment: &[(OsString, OsString)],
        pass_env: &[(OsString, OsString)],
    ) -> Result<(PathBuf, PathBuf), &'static str> {
        if pass_env.iter().any(|(name, _)| {
            ["HOME", "NANOCODE_HOME", "PATH", "SHELL"]
                .iter()
                .any(|reserved| name.eq_ignore_ascii_case(reserved))
        }) {
            return Err("pass_env cannot override the home or shell environment");
        }
        let absolute = |name: &str| {
            environment
                .iter()
                .rev()
                .find(|(key, _)| key == name)
                .map(|(_, value)| PathBuf::from(value))
                .filter(|path| path.is_absolute())
        };
        let home = absolute("HOME").ok_or("tools require an absolute HOME")?;
        let shell = absolute("SHELL").ok_or("tools require an absolute SHELL")?;
        Ok((home, shell))
    }

    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn from_process_env(
        nanocode_home: PathBuf,
        settings: SessionSettings,
        shell: SessionShell,
        commands: Option<CommandPolicy>,
    ) -> Self {
        Self::new(
            nanocode_home,
            settings,
            std::env::vars_os().collect(),
            shell,
            commands,
        )
    }

    #[must_use]
    pub fn var_os(&self, name: &str) -> Option<OsString> {
        self.environment
            .iter()
            .rev()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone())
    }

    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn temp_dir(&self) -> PathBuf {
        self.var_os("TMPDIR")
            .filter(|directory| !directory.is_empty())
            .map_or_else(std::env::temp_dir, PathBuf::from)
    }

    pub fn agent_home(&self) -> Result<AgentHome, HomeError> {
        if self.settings.load_user_settings == Some(false) {
            return Ok(AgentHome::new(
                &self.nanocode_home,
                self.nanocode_home.join("claude"),
            ));
        }
        let home = AgentHome::from_vars(|name| match name {
            crate::NANOCODE_HOME_ENV => Some(self.nanocode_home.clone().into_os_string()),
            name => self.var_os(name),
        })?;
        if home.user_home().is_some_and(Path::is_relative) {
            return Err(HomeError::Unavailable("HOME"));
        }
        if home.claude_home().is_relative() {
            return Err(HomeError::Unavailable(CLAUDE_CONFIG_DIR_ENV));
        }
        Ok(home)
    }

    #[must_use]
    pub fn bash_timeout_error(&self, timeout: std::time::Duration) -> Option<String> {
        if std::time::Duration::from_millis(self.bash_timeout_ms()?) != timeout {
            return None;
        }
        self.settings.tool_timeout_error.clone()
    }

    #[must_use]
    pub const fn bash_timeout_ms(&self) -> Option<u64> {
        self.settings.tool_timeout_max_ms
    }

    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn global_instructions_cached(&self) -> Arc<crate::GlobalInstructions> {
        if self.settings.load_user_settings == Some(false) {
            return Arc::default();
        }
        crate::global_instructions_cached(&self.nanocode_home)
    }

    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn project_instructions_cached(
        &self,
        workspace: impl AsRef<Path>,
    ) -> Arc<crate::ProjectInstructions> {
        if self.stored_workspace || self.settings.load_project_instructions == Some(false) {
            return Arc::default();
        }
        crate::project_instructions_cached(workspace)
    }

    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn chosen_shell(&self) -> Option<crate::shell::Shell> {
        match &self.shell {
            SessionShell::Bundled(shell) => Some(shell.clone()),
            SessionShell::System(path) => Some(crate::shell::Shell::psh(path.clone(), Vec::new())),
            SessionShell::Disabled => None,
        }
    }

    #[cfg(unix)]
    #[must_use]
    pub fn login_shell(&self) -> Option<PathBuf> {
        match &self.shell {
            SessionShell::Bundled(_) => crate::shell::login_shell(),
            SessionShell::System(path) => Some(path.clone()).filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| matches!(name, "zsh" | "bash" | "sh"))
                    && path.is_file()
            }),
            SessionShell::Disabled => None,
        }
    }

    #[cfg(unix)]
    #[must_use]
    pub fn requested_shell(
        &self,
        shell: &str,
        search: Option<&std::ffi::OsStr>,
    ) -> Option<crate::shell::Shell> {
        let session = match &self.shell {
            SessionShell::Bundled(_) => return crate::shell::requested(shell, search),
            SessionShell::System(path) => path,
            SessionShell::Disabled => return None,
        };
        let path = Path::new(shell.trim());
        let name = path.file_name().and_then(|name| name.to_str())?;
        if path.components().count() > 1 && path.is_file() {
            return Some(crate::shell::Shell::psh(path.to_path_buf(), Vec::new()));
        }
        let program = Some(session.clone())
            .filter(|session| session.file_stem().and_then(|stem| stem.to_str()) == Some(name))
            .or_else(|| {
                search
                    .into_iter()
                    .flat_map(std::env::split_paths)
                    .chain([PathBuf::from("/bin"), PathBuf::from("/usr/bin")])
                    .map(|directory| directory.join(name))
                    .find(|path| path.is_file())
            })
            .unwrap_or_else(|| PathBuf::from("/bin/sh"));
        Some(crate::shell::Shell::psh(program, Vec::new()))
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn register_output_secret(&self, value: &str) {
        self.output_secrets.update(|secrets| {
            if !value.is_empty() && !secrets.iter().any(|known| known.as_ref() == value) {
                secrets.push(value.into());
            }
        });
    }

    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn output_secrets(&self) -> Arc<Vec<Arc<str>>> {
        self.output_secrets.get()
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    fn context(environment: Vec<(OsString, OsString)>) -> SessionContext {
        SessionContext::new(
            PathBuf::from("/session/nanocode"),
            SessionSettings::default(),
            environment,
            SessionShell::Disabled,
            None,
        )
    }

    #[test]
    fn homes_and_output_secrets_come_only_from_the_context() {
        let home = context(vec![("HOME".into(), "/session/user".into())])
            .agent_home()
            .expect("session home");
        assert_eq!(home.nanocode_home(), Path::new("/session/nanocode"));
        assert_eq!(home.claude_home(), Path::new("/session/user/.claude"));
        assert!(matches!(
            context(Vec::new()).agent_home(),
            Err(HomeError::Unavailable(CLAUDE_CONFIG_DIR_ENV))
        ));
        let (alpha, beta) = (context(Vec::new()), context(Vec::new()));
        alpha.register_output_secret("alpha-secret");
        assert_eq!(alpha.output_secrets().len(), 1);
        assert!(beta.output_secrets().is_empty());
    }
}
