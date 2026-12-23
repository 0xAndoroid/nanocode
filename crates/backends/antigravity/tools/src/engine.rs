use crate::files;
use crate::format::{
    Preview, TRUNCATE_LIMIT, duration_label, go_json, system_message, timestamp, with_header,
};
use crate::schedule::Cron;
use nanocode_process_contracts::{
    ExecCommand, ExecCommandResult, FileHost, MAX_EXEC_YIELD_MS, MAX_POLL_YIELD_MS, OutputUnit,
    SessionContext, SessionEnvironment, ShellCommands, ShellExecutor, WriteStdin,
};
use nanocode_sync::{Atom, Notify};
use nanocode_sys::base64::STANDARD;
use nanocode_types_core::tools::{ToolOutput, ToolOutputBody, ToolOutputContent};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

#[cfg(not(target_family = "wasm"))]
pub type WebSearchFuture<'a> = Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'a>>;
#[cfg(target_family = "wasm")]
pub type WebSearchFuture<'a> = Pin<Box<dyn Future<Output = Result<String, String>> + 'a>>;

pub trait WebSearch: Send + Sync {
    fn search<'a>(&'a self, query: &'a str, domain: Option<&'a str>) -> WebSearchFuture<'a>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Output(String),
    Image { mime: &'static str, bytes: Vec<u8> },
    Pdf(Vec<u8>),
    Background(String),
    Error(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunOutput {
    Text(String),
    Pdf {
        text: String,
        bytes: Vec<u8>,
    },
    Image {
        text: String,
        mime: &'static str,
        bytes: Vec<u8>,
    },
}

const MEDIA_REQUIRES_CONTENT: &str = "media reads require Engine::run_with_content";

const MAX_IMAGE_DATA_URL_BYTES: usize = 5 * 1024 * 1024;

fn media_output(text: String, attachment: ToolOutputContent) -> ToolOutput {
    if crate::sim::mutated(crate::sim::Mutation::ReadImageDropped) {
        return ToolOutput::text(text);
    }
    let mut output = ToolOutput::content(vec![
        ToolOutputContent::InputText { text: text.clone() },
        attachment,
    ])
    .with_metadata(json!({"forward_file_attachments": !crate::sim::mutated(crate::sim::Mutation::NestedPdfHidden)}));
    if !crate::sim::mutated(crate::sim::Mutation::ReadImageStructuredDropped) {
        output = output.with_structured_result(Value::String(text.clone()));
    }
    output.event_text = Some(text);
    output
}

#[derive(Clone, Debug)]
struct Message {
    #[cfg(not(target_family = "wasm"))]
    receipt: Option<Arc<nanocode_home::foreground::Ticket>>,
    at: SystemTime,
    sender: String,
    high: bool,
    content: String,
    seen: bool,
}

impl Message {
    fn deliver(&self) -> bool {
        #[cfg(not(target_family = "wasm"))]
        if let Some(ticket) = &self.receipt {
            return ticket.consumed(true);
        }
        true
    }

    fn render(&self) -> String {
        let priority = match self.high {
            true => "MESSAGE_PRIORITY_HIGH",
            false => "MESSAGE_PRIORITY_LOW",
        };
        format!(
            "[Message] timestamp={} sender={} priority={priority} content={}",
            timestamp(self.at),
            self.sender,
            self.content
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Running,
    Done,
    Canceled,
}

#[derive(Clone)]
enum Kind {
    Process,
    Timer { condition: Option<String> },
    Cron,
}

#[derive(Clone)]
struct Task {
    id: String,
    tool: &'static str,
    summary: String,
    description: String,
    started: SystemTime,
    progress: SystemTime,
    log: PathBuf,
    daemon: bool,
    kind: Kind,
    state: State,
    output: Preview,
    input: Vec<String>,
}

#[derive(Clone)]
enum Commands {
    Open(Vec<i64>),
    Closed,
}

impl Default for Commands {
    fn default() -> Self {
        Self::Open(Vec::new())
    }
}

#[derive(Clone, Default)]
struct Board {
    tasks: Vec<Arc<Task>>,
    messages: Vec<Message>,
    closed: bool,
}

impl Board {
    fn task(&mut self, id: &str) -> Option<&mut Task> {
        self.tasks
            .iter_mut()
            .find(|task| task.id == id)
            .map(Arc::make_mut)
    }

    fn post(&mut self, message: Message) {
        for task in &mut self.tasks {
            let Kind::Timer {
                condition: Some(condition),
            } = &task.kind
            else {
                continue;
            };
            let cancels = task.state == State::Running
                && task.id != message.sender
                && (condition == "any" || *condition == message.sender);
            if cancels {
                Arc::make_mut(task).state = State::Canceled;
            }
        }
        self.messages.push(message);
    }

    fn urgent(&self) -> bool {
        self.messages.iter().any(|message| message.high)
    }

    fn blocking(&self) -> bool {
        self.tasks
            .iter()
            .any(|task| task.state == State::Running && !task.daemon)
    }
}

struct Session {
    conversation: String,
    brain: PathBuf,
    owner: String,
    board: Atom<Board>,
    commands: Atom<Commands>,
    notify: Notify,
}

struct Inner {
    shell: Arc<dyn ShellExecutor>,
    files: Arc<dyn FileHost>,
    workspace: PathBuf,
    app_data: PathBuf,
    web: Option<Arc<dyn WebSearch>>,
    context: Arc<SessionContext>,
    sessions: Atom<BTreeMap<String, Arc<Session>>>,
}

#[derive(Clone)]
pub struct Engine {
    inner: Arc<Inner>,
}

const UNLIMITED: usize = 1 << 30;

fn now() -> SystemTime {
    nanocode_platform::system_time()
}

fn next_step() -> u128 {
    if crate::sim::mutated(crate::sim::Mutation::StepsRepeat) {
        return 1;
    }
    u128::from_be_bytes(*nanocode_platform::uuid_v4().as_bytes())
}

fn text<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

fn integer(args: &Value, key: &str) -> Option<i64> {
    args.get(key).and_then(|value| {
        value
            .as_i64()
            .or_else(|| value.as_f64().map(|number| number as i64))
    })
}

fn flag(args: &Value, key: &str) -> bool {
    args.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn command_body(code: i32, output: &str) -> String {
    match output.is_empty() {
        true => format!("Command exited with code {code}.\n\nNo output from the command."),
        false => format!("Command exited with code {code}.\n\nCommand output:\n{output}"),
    }
}

fn ended(result: &ExecCommandResult) -> bool {
    if crate::sim::mutated(crate::sim::Mutation::FailedPollReleases) {
        return result.exit_code.is_some() || result.session_id.is_none();
    }
    result.error.is_none() && result.exit_code.is_some()
}

impl Session {
    fn new(conversation: &str, app_data: &Path) -> Self {
        Self {
            conversation: conversation.to_owned(),
            brain: app_data.join("brain").join(conversation),
            owner: if crate::sim::mutated(crate::sim::Mutation::OwnerIsConversation) {
                conversation.to_owned()
            } else {
                nanocode_platform::uuid_v4().to_string()
            },
            board: Atom::default(),
            commands: Atom::default(),
            notify: Notify::new(),
        }
    }

    fn step_file(&self, step: u128) -> PathBuf {
        self.brain
            .join(".system_generated")
            .join("steps")
            .join(step.to_string())
            .join("output.txt")
    }

    fn task_log(&self, step: u128) -> PathBuf {
        self.brain
            .join(".system_generated")
            .join("tasks")
            .join(format!("task-{step}.log"))
    }

    fn tasks(&self) -> Vec<Arc<Task>> {
        self.board.read(|board| board.tasks.clone())
    }

    fn closed(&self) -> bool {
        self.commands
            .read(|commands| matches!(commands, Commands::Closed))
    }

    fn own(&self, session: i64) -> bool {
        self.commands.update(|commands| match commands {
            Commands::Open(sessions) => {
                sessions.push(session);
                true
            }
            Commands::Closed => crate::sim::mutated(crate::sim::Mutation::CloseForgetsLateCommand),
        })
    }

    fn release(&self, session: i64) {
        self.commands.update(|commands| {
            if let Commands::Open(sessions) = commands {
                sessions.retain(|owned| *owned != session);
            }
        });
    }

    fn add_task(&self, task: Task) -> Result<(), String> {
        let task = Arc::new(task);
        let added = self.board.update(|board| {
            if board.closed {
                return false;
            }
            board.tasks.push(Arc::clone(&task));
            true
        });
        match added {
            true => Ok(()),
            false => Err("the agent closed while the task started".to_owned()),
        }
    }

    fn with_task<T>(&self, id: &str, mut update: impl FnMut(&mut Task) -> T) -> Option<T> {
        self.board
            .try_update(|board| board.task(id).map(&mut update))
    }

    fn settle(&self, id: &str, state: State, message: impl Fn(&Task) -> Message) -> bool {
        let posted = self.board.update(|board| {
            let task = board.task(id).filter(|task| task.state == State::Running)?;
            let message = message(task);
            if state != State::Running {
                task.state = state;
                if state == State::Canceled && matches!(task.kind, Kind::Process) {
                    task.input.push("".to_owned());
                }
            }
            let high = message.high;
            board.post(message);
            Some(high)
        });
        if posted == Some(true) {
            self.notify.notify_waiters();
        }
        posted.is_some()
    }

    fn take_messages(&self) -> Vec<Message> {
        self.board.update(|board| {
            let (ready, mut waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut board.messages)
                .into_iter()
                .partition(|message| message.high || message.seen);
            for message in &mut waiting {
                message.seen = true;
            }
            board.messages = waiting;
            ready
        })
    }

    fn busy(&self) -> bool {
        self.board.read(|board| board.urgent() || board.blocking())
    }

    fn fire(&self, id: &str, content: &str, last: bool) {
        let state = match last {
            true => State::Done,
            false => State::Running,
        };
        self.settle(id, state, |_| Message {
            #[cfg(not(target_family = "wasm"))]
            receipt: None,
            at: now(),
            sender: id.to_owned(),
            high: true,
            content: content.to_owned(),
            seen: false,
        });
    }

    async fn tick(&self, id: &str, cron: Cron, prompt: String, limit: Option<u64>) {
        let mut iteration = 0;
        loop {
            let Some(wait) = cron.next_after(now()) else {
                self.fire(id, "Cron schedule has no further runs.", true);
                return;
            };
            nanocode_platform::sleep(wait).await;
            if self.with_task(id, |task| task.state) != Some(State::Running) {
                return;
            }
            iteration += 1;
            self.fire(id, &format!("{prompt} (iteration {iteration})"), false);
            if limit.is_some_and(|limit| iteration >= limit) {
                self.fire(
                    id,
                    &format!(
                        "Cron schedule completed after reaching its maximum of {iteration} iterations."
                    ),
                    true,
                );
                return;
            }
        }
    }
}

impl Engine {
    pub fn new(
        shell: Arc<dyn ShellExecutor>,
        files: Arc<dyn FileHost>,
        workspace: PathBuf,
        app_data: PathBuf,
        web: Option<Arc<dyn WebSearch>>,
        context: Arc<SessionContext>,
    ) -> Self {
        Self {
            inner: Arc::new(Inner {
                shell,
                files,
                workspace,
                app_data,
                web,
                context,
                sessions: Atom::default(),
            }),
        }
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn tracks_foreground(&self, conversation: &str) -> bool {
        self.inner.context.foreground(conversation).is_some()
    }

    fn session(&self, conversation: &str) -> Arc<Session> {
        if let Some(session) = self.existing(conversation) {
            return session;
        }
        let fresh = Arc::new(Session::new(conversation, &self.inner.app_data));
        self.inner.sessions.update(|sessions| {
            Arc::clone(
                sessions
                    .entry(conversation.to_owned())
                    .or_insert_with(|| Arc::clone(&fresh)),
            )
        })
    }

    fn existing(&self, conversation: &str) -> Option<Arc<Session>> {
        self.inner
            .sessions
            .read(|sessions| sessions.get(conversation).cloned())
    }

    pub async fn call(&self, conversation: &str, name: &str, args: &Value) -> Outcome {
        let session = self.session(conversation);
        self.outcome(&session, None, name, args, next_step()).await
    }

    pub async fn run(
        &self,
        environment: &SessionEnvironment,
        name: &str,
        args: &Value,
    ) -> Result<String, String> {
        self.run_with_output(environment, name, args)
            .await
            .map(|(text, _)| text)
    }

    pub async fn run_with_output(
        &self,
        environment: &SessionEnvironment,
        name: &str,
        args: &Value,
    ) -> Result<(String, Option<String>), String> {
        let output = self.run_with_content(environment, name, args).await?;
        match output.output {
            ToolOutputBody::Text(text) => Ok((text, output.event_text)),
            ToolOutputBody::Content(_) => Err(MEDIA_REQUIRES_CONTENT.to_owned()),
        }
    }

    pub async fn run_with_content(
        &self,
        environment: &SessionEnvironment,
        name: &str,
        args: &Value,
    ) -> Result<ToolOutput, String> {
        let (result, event) = self.run_with_event(environment, name, args).await?;
        match result {
            RunOutput::Text(text) => {
                let mut output = ToolOutput::text(text);
                output.event_text = event;
                Ok(output)
            }
            RunOutput::Pdf { text, bytes } => {
                if crate::sim::mutated(crate::sim::Mutation::ReadPdfDropped) {
                    return Ok(ToolOutput::text(text));
                }
                let mut file_data = String::from("data:application/pdf;base64,");
                STANDARD.encode_string(bytes, &mut file_data);
                Ok(media_output(
                    text,
                    ToolOutputContent::InputFile {
                        file_data,
                        filename: None,
                        detail: None,
                    },
                ))
            }
            RunOutput::Image {
                text: summary,
                mime,
                bytes,
            } => {
                let path = Path::new(text(args, "Path").unwrap_or_default());
                let detail = nanocode_image::parse_image_detail(text(args, "Detail"))?;
                let bounds = nanocode_image::ImageBounds {
                    max_edge: u32::MAX,
                    max_bytes: (MAX_IMAGE_DATA_URL_BYTES - "data:image/jpeg;base64,".len()) / 4 * 3,
                };
                let image = nanocode_image::prepare_file(path, bytes, detail, Some(bounds))
                    .await
                    .map_err(|error| format!("Encountered error in tool execution: {error}"))?;
                let summary = summary.replace(mime, image.mime);
                Ok(media_output(
                    summary,
                    ToolOutputContent::InputImage {
                        image_url: image.into_data_url(),
                        detail,
                    },
                ))
            }
        }
    }

    pub async fn run_output(
        &self,
        environment: &SessionEnvironment,
        name: &str,
        args: &Value,
    ) -> Result<RunOutput, String> {
        self.run_with_event(environment, name, args)
            .await
            .map(|(result, _)| result)
    }

    async fn run_with_event(
        &self,
        environment: &SessionEnvironment,
        name: &str,
        args: &Value,
    ) -> Result<(RunOutput, Option<String>), String> {
        let session = self.session(environment.session_id());
        let step = next_step();
        let created = now();
        let result = match self
            .outcome(&session, Some(environment), name, args, step)
            .await
        {
            Outcome::Output(body) => {
                let full = with_header(created, now(), &body);
                let (text, event) = self.finish_output(&session, name, step, full).await;
                return Ok((RunOutput::Text(text), event));
            }
            Outcome::Image { mime, bytes } => {
                let body = format!("Showing binary file of type {mime}");
                let text = with_header(created, now(), &body);
                RunOutput::Image { text, mime, bytes }
            }
            Outcome::Pdf(bytes) => {
                let text = with_header(
                    created,
                    now(),
                    &format!("Read application/pdf ({} bytes)", bytes.len()),
                );
                RunOutput::Pdf { text, bytes }
            }
            Outcome::Background(text) => RunOutput::Text(text),
            Outcome::Error(error) => return Err(error),
        };
        Ok((result, None))
    }

    async fn finish_output(
        &self,
        session: &Session,
        tool: &str,
        step: u128,
        full: String,
    ) -> (String, Option<String>) {
        if tool == "read_file"
            || full.len() <= TRUNCATE_LIMIT
            || (matches!(tool, "run_command" | "search_web")
                && self.inner.context.settings.tool_output_max_chars.is_some())
        {
            return (full, None);
        }
        let file = session.step_file(step);
        let preview = match self.inner.files.write(&file, &full).await {
            Ok(()) => crate::format::truncate(&full, Some(&file.to_string_lossy())),
            Err(_) => crate::format::truncate(&full, None),
        };
        (preview, Some(full))
    }

    async fn outcome(
        &self,
        session: &Arc<Session>,
        environment: Option<&SessionEnvironment>,
        name: &str,
        args: &Value,
        step: u128,
    ) -> Outcome {
        let commands = self.inner.context.settings.shell_commands;
        if let Some(declaration) = crate::session_declaration(name, commands)
            && let Err(error) = crate::validate::validate(declaration, args)
        {
            return Outcome::Error(format!("Encountered error in tool validation: {error}"));
        }
        let failed =
            |error| Outcome::Error(format!("Encountered error in tool execution: {error}"));
        if name == "read_file" {
            return files::read_file(
                &self.inner.context,
                self.inner.files.as_ref(),
                &self
                    .inner
                    .workspace
                    .join(text(args, "Path").unwrap_or_default()),
                integer(args, "StartLine"),
                integer(args, "EndLine"),
                integer(args, "ByteOffset"),
                text(args, "Detail"),
            )
            .await
            .map(|content| match content {
                files::FileContent::Text(text) => Outcome::Output(text),
                files::FileContent::Image { mime, bytes } => Outcome::Image { mime, bytes },
                files::FileContent::Pdf(bytes) => Outcome::Pdf(bytes),
            })
            .unwrap_or_else(failed);
        }
        let result = match name {
            "write_file" => files::write_file(
                self.inner.files.as_ref(),
                text(args, "Path").unwrap_or_default(),
                text(args, "Content").unwrap_or_default(),
                flag(args, "Overwrite"),
                flag(args, "Append"),
            )
            .await
            .map(Outcome::Output),
            "edit_file" => files::edit_file(
                self.inner.files.as_ref(),
                text(args, "Path").unwrap_or_default(),
                text(args, "Target").unwrap_or_default(),
                text(args, "Replacement").unwrap_or_default(),
            )
            .await
            .map(Outcome::Output),
            "run_command" => self.run_command(session, environment, args, step).await,
            "manage_task" => Self::manage_task(session, args),
            "schedule" => self.schedule(session, args, step).await,
            "search_web" => self.search_web(args).await,
            "ask_question" => Ok(Outcome::Output(ask_question(args))),
            _ => Err(format!("unknown tool {name:?}")),
        };
        result.unwrap_or_else(failed)
    }

    async fn search_web(&self, args: &Value) -> Result<Outcome, String> {
        let query = text(args, "query").unwrap_or_default();
        #[cfg(not(target_family = "wasm"))]
        if let Some(argv) = &self.inner.context.settings.web_search_command {
            if self.inner.web.is_none()
                && let Some(key) = args
                    .as_object()
                    .and_then(|args| args.keys().find(|key| key.as_str() != "query"))
            {
                return Err(format!("unsupported search_web option: {key}"));
            }
            return nanocode_process::run_web_commands(
                &self.inner.context,
                &self.inner.workspace,
                &[nanocode_process::WebCommand {
                    argv,
                    input: query,
                    question: None,
                }],
            )
            .await
            .map(Outcome::Output);
        }
        let web = self
            .inner
            .web
            .as_ref()
            .ok_or("no summary returned from GenerateContent")?;
        web.search(
            query,
            text(args, "domain").filter(|domain| !domain.is_empty()),
        )
        .await
        .map(Outcome::Output)
    }

    async fn run_command(
        &self,
        session: &Arc<Session>,
        environment: Option<&SessionEnvironment>,
        args: &Value,
        step: u128,
    ) -> Result<Outcome, String> {
        let command = text(args, "CommandLine").unwrap_or_default().to_owned();
        let summary = text(args, "toolSummary").unwrap_or_default().to_owned();
        let wait = match self.inner.context.settings.shell_commands {
            ShellCommands::Background => Some(
                u64::try_from(
                    integer(args, "WaitMsBeforeAsync")
                        .unwrap_or(500)
                        .clamp(500, 10_000),
                )
                .unwrap_or(500),
            ),
            ShellCommands::Foreground => None,
        };
        let daemon = flag(args, "IsDaemon");
        let workspace = self.inner.workspace.clone();
        let started = nanocode_platform::now();
        let task = format!("{}/task-{step}", session.conversation);
        let request = ExecCommand::new(
            command.clone(),
            Some(workspace.to_string_lossy().into_owned()),
            None,
            Some(false),
            true,
            Some(wait.unwrap_or(MAX_EXEC_YIELD_MS)),
            Some(UNLIMITED),
        )
        .with_output_unit(OutputUnit::Chars)
        .from_caller(session.owner.clone())
        .with_task(task.clone());
        let request = match environment {
            Some(environment) if !crate::sim::mutated(crate::sim::Mutation::EnvironmentDropped) => {
                request.with_session(environment.clone())
            }
            _ => request,
        };
        #[cfg(not(target_family = "wasm"))]
        let (mut result, mut follower_work) =
            if !daemon && let Some(owner) = self.inner.context.foreground(&session.conversation) {
                let (call, turn) = environment
                    .and_then(SessionEnvironment::origin)
                    .ok_or("missing foreground call identity")?;
                let command = owner
                    .admit(
                        call,
                        turn,
                        nanocode_home::foreground::ForegroundKind::Command,
                    )
                    .map_err(|issue| issue.to_string())?;
                (
                    self.inner
                        .shell
                        .execute_tracked(request, &workspace, None, &command)
                        .await,
                    Some(command),
                )
            } else {
                (self.inner.shell.execute(request, &workspace).await, None)
            };
        #[cfg(target_family = "wasm")]
        let mut result = self.inner.shell.execute(request, &workspace).await;
        let owned = result.session_id.filter(|_| result.exit_code.is_none());
        if let Some(shell_session) = owned
            && !session.own(shell_session)
        {
            self.inner
                .shell
                .terminate(shell_session, Some(session.owner.clone()))
                .await;
            return Err("the agent closed while the command started".to_owned());
        }
        let mut output = String::new();
        while let (None, Some(shell_session)) = (result.exit_code, result.session_id) {
            let poll = if let Some(wait) = wait {
                let elapsed = u64::try_from(nanocode_platform::elapsed(started).as_millis())
                    .unwrap_or(u64::MAX);
                if elapsed >= wait {
                    break;
                }
                wait - elapsed
            } else {
                MAX_POLL_YIELD_MS
            };
            output.push_str(&result.output);
            result = self
                .inner
                .shell
                .write_stdin(
                    WriteStdin::new(
                        i32::try_from(shell_session).unwrap_or_default(),
                        String::new(),
                        Some(poll),
                        Some(UNLIMITED),
                    )
                    .with_output_unit(OutputUnit::Chars)
                    .from_caller(session.owner.clone()),
                )
                .await;
        }
        if let Some(shell_session) = owned
            && ended(&result)
        {
            session.release(shell_session);
        }
        #[cfg(not(target_family = "wasm"))]
        if result.session_id.is_none()
            && let Some(work) = follower_work.take()
        {
            if let Some(code) = result.exit_code
                && result.error.is_none()
            {
                work.command(code, output.clone() + &result.output);
            } else {
                work.consumed();
            }
        }
        if wait.is_none()
            && let Some(error) = result.error.take()
        {
            if result.output != error {
                output.push_str(&result.output);
            }
            if output.is_empty() {
                return Err(error);
            }
            let (preview, _) = self
                .finish_output(session, "run_command", step, output)
                .await;
            return Err(format!("{error}\n{preview}"));
        }
        output.push_str(&result.output);
        match (result.exit_code, result.session_id) {
            (Some(code), _) => {
                if let Some(error) = result.error.filter(|_| output.is_empty()) {
                    return Err(error);
                }
                Ok(Outcome::Output(command_body(code, &output)))
            }
            (None, None) => Err(result
                .error
                .unwrap_or_else(|| "command failed to start".to_owned())),
            (None, Some(shell_session)) => {
                let shell_session = i32::try_from(shell_session).unwrap_or_default();
                let id = task;
                let log = session.task_log(step);
                let _ = self.inner.files.write(&log, &output).await;
                let mut preview = Preview::default();
                preview.push(&output);
                let shown = preview.render(None);
                let at = now();
                session.add_task(Task {
                    id: id.clone(),
                    tool: "run_command",
                    summary,
                    description: command,
                    started: at,
                    progress: at,
                    log: log.clone(),
                    daemon,
                    kind: Kind::Process,
                    state: State::Running,
                    output: preview,
                    input: Vec::new(),
                })?;
                #[cfg(not(target_family = "wasm"))]
                if let Some(work) = &follower_work {
                    work.following();
                }
                let engine = self.clone();
                let follower = Arc::clone(session);
                let task = id.clone();
                nanocode_platform::spawn(async move {
                    engine
                        .follow(
                            &follower,
                            task,
                            shell_session,
                            #[cfg(not(target_family = "wasm"))]
                            follower_work,
                        )
                        .await;
                });
                let mut text = format!(
                    "Tool is running as a background task with task id: {id}\nTask logs are available at: file://{}",
                    log.display()
                );
                if !output.is_empty() {
                    text.push_str(&format!("\nLog output:\n{shown}"));
                }
                Ok(Outcome::Background(text))
            }
        }
    }

    async fn follow(
        &self,
        session: &Session,
        id: String,
        shell_session: i32,
        #[cfg(not(target_family = "wasm"))] foreground: Option<
            nanocode_home::foreground::Admission,
        >,
    ) {
        loop {
            if session.closed() && !crate::sim::mutated(crate::sim::Mutation::CloseKeepsPolling) {
                return;
            }
            #[cfg(not(target_family = "wasm"))]
            if foreground.as_ref().is_some_and(|work| !work.open()) {
                if let Some(work) = foreground
                    && let Some(output) = session.with_task(&id, |task| task.output.render(None))
                {
                    work.release_to_drain(output);
                }
                return;
            }
            let pending = session
                .with_task(&id, |task| std::mem::take(&mut task.input).concat())
                .unwrap_or_default();
            let result = self
                .inner
                .shell
                .write_stdin(
                    WriteStdin::new(shell_session, pending, Some(250), Some(UNLIMITED))
                        .with_output_unit(OutputUnit::Chars)
                        .from_caller(session.owner.clone()),
                )
                .await;
            let chunk = &result.output;
            let log = session.with_task(&id, |task| {
                if !chunk.is_empty() {
                    task.output.push(chunk);
                    task.progress = now();
                }
                task.log.clone()
            });
            if let Some(log) = &log
                && !chunk.is_empty()
            {
                match crate::sim::mutated(crate::sim::Mutation::LogRewritten) {
                    true => {
                        let mut whole = match self.inner.files.read(log).await {
                            Ok(Some(whole)) => whole,
                            Ok(None) | Err(_) => String::new(),
                        };
                        whole.push_str(chunk);
                        let _ = self.inner.files.write(log, &whole).await;
                    }
                    false => {
                        let _ = self.inner.files.append(log, chunk).await;
                    }
                }
            }
            let finished = result.exit_code.is_some() || result.session_id.is_none();
            if !finished {
                continue;
            }
            if ended(&result) {
                session.release(i64::from(shell_session));
            }
            #[cfg(not(target_family = "wasm"))]
            let receipt = if let (Some(work), Some(code), None) =
                (foreground, result.exit_code, &result.error)
                && let Some(output) = session.with_task(&id, |task| task.output.render(None))
            {
                Some(Arc::new(work.receipt(Some(code), code == 0, output)))
            } else {
                None
            };
            let code = result.exit_code.unwrap_or(-1);
            session.settle(&id, State::Done, |task| Message {
                #[cfg(not(target_family = "wasm"))]
                receipt: receipt.clone(),
                at: now(),
                sender: id.clone(),
                high: true,
                content: format!(
                    "Task id \"{id}\" finished with result:\n{}\nLog: file://{}",
                    command_body(code, &task.output.render(None)),
                    task.log.display()
                ),
                seen: false,
            });
            return;
        }
    }

    async fn schedule(
        &self,
        session: &Arc<Session>,
        args: &Value,
        step: u128,
    ) -> Result<Outcome, String> {
        let prompt = text(args, "Prompt").unwrap_or_default().to_owned();
        let duration = integer(args, "DurationSeconds");
        let cron = text(args, "CronExpression").filter(|cron| !cron.trim().is_empty());
        let id = format!("{}/task-{step}", session.conversation);
        let log = session.task_log(step);
        let _ = self.inner.files.write(&log, "").await;
        let at = now();
        let task = |summary: String, description: String, daemon: bool, kind: Kind| Task {
            id: id.clone(),
            tool: "schedule",
            summary,
            description,
            started: at,
            progress: at,
            log: log.clone(),
            daemon,
            kind,
            state: State::Running,
            output: Preview::default(),
            input: Vec::new(),
        };
        match (duration, cron) {
            (Some(seconds), None) => {
                let seconds = u64::try_from(seconds.max(0)).unwrap_or_default();
                let label = duration_label(seconds);
                let condition = text(args, "TimerCondition")
                    .filter(|condition| !condition.is_empty() && *condition != "never")
                    .map(str::to_owned);
                session.add_task(task(
                    format!("{label} timer"),
                    format!("Timer: {label}, Prompt: {prompt}"),
                    false,
                    Kind::Timer { condition },
                ))?;
                let timer = Arc::clone(session);
                let sender = id.clone();
                nanocode_platform::spawn(async move {
                    nanocode_platform::sleep(Duration::from_secs(seconds)).await;
                    timer.fire(&sender, &prompt, true);
                });
            }
            (None, Some(expression)) => {
                let cron = Cron::parse(expression)?;
                let limit =
                    integer(args, "MaxIterations").and_then(|limit| u64::try_from(limit).ok());
                session.add_task(task(
                    format!("cron ({})", cron.label()),
                    format!("Cron: {expression}, Prompt: {prompt}"),
                    flag(args, "IsDaemon"),
                    Kind::Cron,
                ))?;
                let ticker = Arc::clone(session);
                let sender = id.clone();
                nanocode_platform::spawn(async move {
                    ticker.tick(&sender, cron, prompt, limit).await;
                });
            }
            _ => {
                return Err(
                    "exactly one of DurationSeconds or CronExpression must be set".to_owned(),
                );
            }
        }
        Ok(Outcome::Background(format!(
            "Tool is running as a background task with task id: {id}\nTask logs are available at: file://{}",
            log.display()
        )))
    }

    fn manage_task(session: &Session, args: &Value) -> Result<Outcome, String> {
        let action = text(args, "Action").unwrap_or_default();
        if action == "list" {
            return Ok(Outcome::Output(list(session)));
        }
        if !matches!(action, "status" | "kill" | "send_input") {
            return Err(format!("unknown action {action:?}"));
        }
        let id = text(args, "TaskId")
            .ok_or_else(|| format!("TaskId is required for action {action:?}"))?;
        let prefix = format!("{}/task-", session.conversation);
        let valid = id
            .strip_prefix(&prefix)
            .is_some_and(|step| !step.is_empty() && step.bytes().all(|byte| byte.is_ascii_digit()));
        if !valid {
            return Err(format!("invalid task ID format: {id:?}"));
        }
        let task = session
            .tasks()
            .iter()
            .find(|task| task.id == id)
            .cloned()
            .ok_or_else(|| format!("task not found: {id:?}"))?;
        match action {
            "status" => {
                let status = match task.state {
                    State::Running => "RUNNING",
                    State::Done => "DONE",
                    State::Canceled => "CANCELLED",
                };
                let mut out = format!(
                    "Task: {id}\nStatus: {status}\nLog: file://{}\n",
                    task.log.display()
                );
                if !task.output.is_empty() {
                    let quiet = now()
                        .duration_since(task.progress)
                        .unwrap_or_default()
                        .as_secs();
                    out.push_str(&format!(
                        "Log output:\n{}\n\nLast progress: {quiet}s ago\n",
                        task.output.render(None)
                    ));
                }
                Ok(Outcome::Output(out))
            }
            "send_input" => {
                let input =
                    text(args, "Input").ok_or("Input is required for action \"send_input\"")?;
                if task.state != State::Running || !matches!(task.kind, Kind::Process) {
                    return Err(format!("task {id:?} is not running"));
                }
                session.with_task(id, |task| task.input.push(input.to_owned()));
                Ok(Outcome::Output(format!("Input sent to task \"{id}\".")))
            }
            _ => {
                session.settle(id, State::Canceled, |task| Message {
                    #[cfg(not(target_family = "wasm"))]
                    receipt: None,
                    at: now(),
                    sender: id.to_owned(),
                    high: false,
                    content: format!(
                        "Task id \"{id}\" was canceled with result:\nTool execution was canceled\nLog: file://{}",
                        task.log.display()
                    ),
                    seen: false,
                });
                Ok(Outcome::Output(format!("Task \"{id}\" cancelled.")))
            }
        }
    }

    pub fn take_notices(&self, conversation: &str) -> Vec<String> {
        self.existing(conversation)
            .map(|session| {
                session
                    .take_messages()
                    .iter()
                    .filter(|message| message.deliver())
                    .map(|message| system_message(&message.render()))
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn busy(&self, conversation: &str) -> bool {
        self.existing(conversation)
            .is_some_and(|session| session.busy())
    }

    pub async fn noticed(&self, conversation: &str) {
        let session = self.session(conversation);
        loop {
            let notified = session.notify.notified();
            if session.board.read(Board::urgent) {
                return;
            }
            notified.await;
        }
    }

    pub async fn close(&self, conversation: &str) {
        let removed = self
            .inner
            .sessions
            .update(|sessions| sessions.remove(conversation));
        let Some(session) = removed else {
            return;
        };
        session.board.update(|board| {
            board.closed = true;
            for task in &mut board.tasks {
                if task.state == State::Running {
                    Arc::make_mut(task).state = State::Canceled;
                }
            }
        });
        if crate::sim::mutated(crate::sim::Mutation::CloseEndsWholeShell) {
            self.inner.shell.terminate_all().await;
            return;
        }
        let owned = session.commands.update(|commands| {
            match std::mem::replace(commands, Commands::Closed) {
                Commands::Open(sessions) => sessions,
                Commands::Closed => Vec::new(),
            }
        });
        for shell_session in owned {
            self.inner
                .shell
                .terminate(shell_session, Some(session.owner.clone()))
                .await;
        }
    }
}

fn list(session: &Session) -> String {
    let tasks = session.tasks();
    let running = tasks
        .iter()
        .filter(|task| task.state == State::Running)
        .map(|task| {
            let mut entry = serde_json::Map::new();
            entry.insert("taskId".into(), json!(task.id));
            entry.insert("toolName".into(), json!(task.tool));
            entry.insert("toolSummary".into(), json!(task.summary));
            entry.insert("description".into(), json!(task.description));
            entry.insert("startTime".into(), json!(timestamp(task.started)));
            entry.insert(
                "logUri".into(),
                json!(format!("file://{}", task.log.display())),
            );
            if task.daemon {
                entry.insert("isDaemon".into(), json!(true));
            }
            ordered(&entry)
        })
        .collect::<Vec<_>>();
    match running.is_empty() {
        true => "No background tasks are currently running.".to_owned(),
        false => format!(
            "You have {} background task(s) currently running:\n[{}]",
            running.len(),
            running.join(",")
        ),
    }
}

fn ordered(entry: &serde_json::Map<String, Value>) -> String {
    let order = [
        "taskId",
        "toolName",
        "toolSummary",
        "description",
        "startTime",
        "logUri",
        "isDaemon",
    ];
    let fields = order
        .iter()
        .filter_map(|key| {
            entry
                .get(*key)
                .map(|value| format!("{}:{}", go_json(&json!(key)), go_json(value)))
        })
        .collect::<Vec<_>>();
    format!("{{{}}}", fields.join(","))
}

fn ask_question(args: &Value) -> String {
    let count = args
        .get("questions")
        .and_then(Value::as_array)
        .map_or(1, |questions| questions.len().max(1));
    (1..=count)
        .map(|index| format!("A{index}: "))
        .collect::<Vec<_>>()
        .join("\n")
}
