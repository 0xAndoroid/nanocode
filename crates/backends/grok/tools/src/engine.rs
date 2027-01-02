use crate::media::MediaClient;
use crate::read_file::ReadOutput;
use crate::todo::TodoItem;
use nanocode_process_contracts::{FileHost, SessionEnvironment, ShellExecutor};
use nanocode_sync::Atom;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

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
    media: Option<Arc<dyn MediaClient>>,
    image_counter: Arc<AtomicU64>,
    video_counter: Arc<AtomicU64>,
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
            media: None,
            image_counter: Arc::new(AtomicU64::new(0)),
            video_counter: Arc::new(AtomicU64::new(0)),
        }
    }

    #[must_use]
    pub fn with_media(mut self, media: Arc<dyn MediaClient>) -> Self {
        self.media = Some(media);
        self
    }

    #[must_use]
    pub fn with_todos(self, todos: Vec<TodoItem>) -> Self {
        if !todos.is_empty() {
            self.todos.update(|items| *items = todos.clone());
        }
        self
    }

    #[must_use]
    pub const fn has_media(&self) -> bool {
        self.media.is_some()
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
            "list_dir" => crate::list_dir::run(
                self.shell.as_ref(),
                self.files.as_ref(),
                &self.workspace,
                environment,
                args,
            )
            .await
            .map(ToolRunOutput::Text),
            "grep" => crate::grep::run(self.shell.as_ref(), &self.workspace, environment, args)
                .await
                .map(ToolRunOutput::Text),
            "todo_write" => crate::todo::run(&self.todos, args).map(ToolRunOutput::Text),
            "image_gen" => {
                let media = self.media.as_deref().ok_or_else(|| {
                    "Media client is not configured for tool: image_gen".to_owned()
                })?;
                crate::media::run_image_gen(
                    media,
                    self.files.as_ref(),
                    &self.workspace,
                    &self.edited_paths,
                    &self.image_counter,
                    args,
                )
                .await
            }
            "image_edit" => {
                let media = self.media.as_deref().ok_or_else(|| {
                    "Media client is not configured for tool: image_edit".to_owned()
                })?;
                crate::media::run_image_edit(
                    media,
                    self.files.as_ref(),
                    &self.workspace,
                    &self.edited_paths,
                    &self.image_counter,
                    args,
                )
                .await
            }
            "image_to_video" => {
                let media = self.media.as_deref().ok_or_else(|| {
                    "Media client is not configured for tool: image_to_video".to_owned()
                })?;
                crate::media::run_image_to_video(
                    media,
                    self.files.as_ref(),
                    &self.workspace,
                    &self.edited_paths,
                    &self.video_counter,
                    args,
                )
                .await
            }
            "reference_to_video" => {
                let media = self.media.as_deref().ok_or_else(|| {
                    "Media client is not configured for tool: reference_to_video".to_owned()
                })?;
                crate::media::run_reference_to_video(
                    media,
                    self.files.as_ref(),
                    &self.workspace,
                    &self.edited_paths,
                    &self.video_counter,
                    args,
                )
                .await
            }
            other => Err(format!("Unknown Grok tool: {other}")),
        }
    }
}
