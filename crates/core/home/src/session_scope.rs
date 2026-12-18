use std::{
    ffi::OsString,
    future::Future,
    path::{Path, PathBuf},
    sync::Arc,
};

use nanocode_sync::TaskContext;

use crate::SessionSettings;

#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(untagged)]
pub enum PolicyCommand {
    Script(String),
    Argv(Vec<String>),
}

pub type CommandPolicy = Arc<dyn Fn(PolicyCommand, &Path) -> Result<(), String> + Send + Sync>;

/// Ownership of the file that keeps a Python interpreter alive.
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
/// Only the client receives `PYREPL_LEASE`. It maps the file identity to a worker
/// directory and manages cleanup. With `--report-directory` it writes the absolute
/// directory as a newline-terminated JSON string on stdout before reading the cell on stdin.
pub struct PythonWorker {
    pub executable: PathBuf,
    pub lease: PythonLease,
}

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

pub struct SessionScope {
    pub settings: Arc<SessionSettings>,
    pub nanocode_home: PathBuf,
    pub environment: Vec<(OsString, OsString)>,
    pub pass_env: Vec<(OsString, OsString)>,
    pub pyrepl_bin: Option<PythonWorker>,
    pub pre_tool_hook: Option<CommandPolicy>,
}

impl SessionScope {
    #[must_use]
    pub fn current() -> Option<Arc<Self>> {
        TaskContext::get()
    }

    pub fn enter<R>(self: &Arc<Self>, work: impl FnOnce() -> R) -> R {
        TaskContext::with(self.clone()).enter(work)
    }

    pub fn run<F: Future>(self: &Arc<Self>, future: F) -> impl Future<Output = F::Output> + use<F> {
        TaskContext::with(self.clone()).run(future)
    }

    #[must_use]
    pub fn var_os(&self, name: &str) -> Option<OsString> {
        self.environment
            .iter()
            .rev()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone())
    }

    pub(crate) fn shell(&self) -> Option<PathBuf> {
        self.var_os("SHELL")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
    }
}
