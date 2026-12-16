use std::{
    ffi::OsString,
    future::Future,
    path::{Path, PathBuf},
    sync::Arc,
};

use nanocode_sync::TaskContext;

use crate::SessionSettings;

pub type CommandPolicy = Arc<dyn Fn(&str, &Path) -> Result<(), String> + Send + Sync>;

pub struct SessionScope {
    pub settings: Arc<SessionSettings>,
    pub nanocode_home: PathBuf,
    pub environment: Vec<(OsString, OsString)>,
    pub pass_env: Vec<(OsString, OsString)>,
    pub pyrepl_bin: Option<PathBuf>,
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
