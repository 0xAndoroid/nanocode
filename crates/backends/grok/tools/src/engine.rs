use crate::read_file::ReadOutput;
use crate::todo::TodoItem;
use nanocode_process_contracts::{FileHost, SessionEnvironment, ShellExecutor};
use nanocode_sync::Atom;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolRunOutput {
    Text(String),
    Image {
        text: String,
        mime: &'static str,
        data_base64: String,
    },
    Pdf {
        text: String,
        data_base64: String,
        filename: Option<String>,
    },
}

#[derive(Clone)]
pub struct Engine {
    shell: Arc<dyn ShellExecutor>,
    files: Arc<dyn FileHost>,
    workspace: PathBuf,
    edited_paths: Arc<Atom<BTreeSet<String>>>,
    todos: Arc<Atom<Vec<TodoItem>>>,
}

impl Engine {
    #[must_use]
    pub fn new(
        shell: Arc<dyn ShellExecutor>,
        files: Arc<dyn FileHost>,
        workspace: PathBuf,
    ) -> Self {
        Self {
            shell,
            files,
            workspace,
            edited_paths: Arc::new(Atom::new(BTreeSet::new())),
            todos: Arc::new(Atom::new(Vec::new())),
        }
    }

    #[must_use]
    pub const fn workspace(&self) -> &PathBuf {
        &self.workspace
    }

    #[must_use]
    pub fn edited_paths(&self) -> Vec<String> {
        self.edited_paths.read(|set| set.iter().cloned().collect())
    }

    #[must_use]
    pub fn todos(&self) -> Vec<TodoItem> {
        self.todos.read(Clone::clone)
    }

    pub async fn run(
        &self,
        environment: Option<&SessionEnvironment>,
        name: &str,
        args: &Value,
    ) -> Result<ToolRunOutput, String> {
        match name {
            "run_terminal_command" => {
                crate::bash::run(self.shell.as_ref(), &self.workspace, environment, args)
                    .await
                    .map(ToolRunOutput::Text)
            }
            "read_file" => {
                match crate::read_file::run(self.files.as_ref(), &self.workspace, args).await? {
                    ReadOutput::Text(text) => Ok(ToolRunOutput::Text(text)),
                    ReadOutput::Image {
                        text,
                        mime,
                        data_base64,
                    } => Ok(ToolRunOutput::Image {
                        text,
                        mime,
                        data_base64,
                    }),
                    ReadOutput::Pdf {
                        text,
                        data_base64,
                        filename,
                    } => Ok(ToolRunOutput::Pdf {
                        text,
                        data_base64,
                        filename,
                    }),
                }
            }
            "search_replace" => crate::search_replace::run(
                self.files.as_ref(),
                &self.workspace,
                &self.edited_paths,
                args,
            )
            .await
            .map(ToolRunOutput::Text),
            "list_dir" => crate::list_dir::run(&self.workspace, args)
                .await
                .map(ToolRunOutput::Text),
            "grep" => crate::grep::run(self.shell.as_ref(), &self.workspace, environment, args)
                .await
                .map(ToolRunOutput::Text),
            "todo_write" => crate::todo::run(&self.todos, args).map(ToolRunOutput::Text),
            other => Err(format!("Unknown Grok tool: {other}")),
        }
    }
}
