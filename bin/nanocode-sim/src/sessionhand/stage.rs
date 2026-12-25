use std::{
    collections::VecDeque,
    net::{Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use nanocode::{
    HandEnvironment,
    claude::transport::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport},
    hand::HandEvent,
    http::{BoxFuture, Error, Layer, Next, Request, Response, Sender},
};
use nanocode_embed::{
    embedded::{AttemptDecision, CloseCompaction, Hand, OpenOptions, Session, SessionSettings},
    host::EmbedClients,
};
use nanocode_home::{Python, PythonLease, PythonWorker};
use nanocode_sync::{Atom, Signal, oneshot, watch};
use serde_json::{Value, json};

use crate::{
    pythononly::wire::{anthropic, gemini, responses},
    steercarry::event_stream,
};

pub(super) type Checked<T = ()> = Result<T, String>;

pub(super) const REFUSED: &str = "nothing was dispatched";
const TOKEN: &str = "sim-hand-token";
const BASE_URL: &str = "http://model.sim/v1";
const CLAUDE: &str = "claude-opus-5-5";
pub(super) const WITHIN: Duration = Duration::from_secs(30);

pub(super) fn require(holds: bool, wrong: impl FnOnce() -> String) -> Checked {
    match holds {
        true => Ok(()),
        false => Err(wrong()),
    }
}

async fn until(what: &str, done: impl Fn() -> bool) -> Checked {
    let waited = async {
        while !done() {
            nanocode_platform::sleep(Duration::from_millis(1)).await;
        }
    };
    nanocode_platform::timeout(WITHIN, waited)
        .await
        .map_err(|_| format!("{what} did not happen within {WITHIN:?}"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Harness {
    Claude,
    Codex,
    Pi,
    Gemini,
}

impl Harness {
    pub(super) const ALL: [Self; 4] = [Self::Claude, Self::Codex, Self::Pi, Self::Gemini];

    const fn name(self) -> &'static str {
        match self {
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Pi => "pi",
            Self::Gemini => "antigravity",
        }
    }

    fn model(self) -> String {
        match self {
            Self::Claude | Self::Pi => CLAUDE.to_owned(),
            Self::Codex => nanocode::codex::Model::Astra63.as_str().to_owned(),
            Self::Gemini => "gemini-4-neon".to_owned(),
        }
    }

    const fn key(self) -> &'static str {
        match self {
            Self::Claude | Self::Pi => "ANTHROPIC_API_KEY",
            Self::Codex => "OPENAI_API_KEY",
            Self::Gemini => "GEMINI_API_KEY",
        }
    }
}

fn uncached(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            fields.remove("cache_control");
            fields.values_mut().for_each(uncached);
        }
        Value::Array(items) => items.iter_mut().for_each(uncached),
        _ => {}
    }
}

pub(super) fn prompt(harness: Harness, body: &str) -> Checked<Value> {
    let mut body: Value =
        serde_json::from_str(body).map_err(|error| format!("a request is not JSON: {error}"))?;
    uncached(&mut body);
    Ok(match harness {
        Harness::Claude | Harness::Pi => json!([body["tools"], body["system"]]),
        Harness::Codex => {
            let items = body["input"].as_array().into_iter().flatten();
            let tools = items
                .clone()
                .find(|item| item["type"] == "additional_tools");
            let system = items.clone().find(|item| item["role"] == "developer");
            json!([
                tools.ok_or("a Codex request has no tools")?["tools"],
                system.ok_or("a Codex request has no instructions")?["content"],
            ])
        }
        Harness::Gemini => json!([body["tools"], body["systemInstruction"]]),
    })
}

pub(super) fn same_request(harness: Harness, what: &str, sent: &str, live: &str) -> Checked {
    if harness == Harness::Pi {
        return Ok(());
    }
    same_prompt(what, &prompt(harness, sent)?, &prompt(harness, live)?)?;
    let (sent, live) = (history(harness, sent)?, history(harness, live)?);
    require(
        live.iter().zip(&sent).all(|(live, sent)| live == sent) && sent.len() >= live.len(),
        || format!("{what} does not continue the last live request"),
    )
}

fn history(harness: Harness, body: &str) -> Checked<Vec<Value>> {
    let mut body: Value =
        serde_json::from_str(body).map_err(|error| format!("a request is not JSON: {error}"))?;
    uncached(&mut body);
    let items = match harness {
        Harness::Claude | Harness::Pi => &body["messages"],
        Harness::Codex => &body["input"],
        Harness::Gemini => &body["contents"],
    };
    items
        .as_array()
        .cloned()
        .ok_or_else(|| "a request has no history".to_owned())
}

pub(super) fn same_prompt(what: &str, stored: &Value, live: &Value) -> Checked {
    let (stored, live) = (stored.to_string(), live.to_string());
    let lost = live
        .split("\\n")
        .filter(|line| !stored.contains(line))
        .collect::<Vec<_>>();
    require(stored == live, || {
        format!(
            "{what} stored {} bytes of prompt, live {}, without {} lines, the first {:?}",
            stored.len(),
            live.len(),
            lost.len(),
            lost.first().unwrap_or(&"")
        )
    })
}

pub(super) struct Directory(PathBuf);

impl Directory {
    fn new(label: &str) -> Checked<Self> {
        let path = std::env::temp_dir().join(format!(
            "nanocode-sim-{label}-{}",
            nanocode_platform::uuid_v4()
        ));
        std::fs::create_dir_all(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        path.canonicalize()
            .map(Self)
            .map_err(|error| error.to_string())
    }

    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(super) type Call = (&'static str, Value);

#[derive(Clone)]
pub(super) enum Move {
    Reply,
    Summary,
    Call(Call),
}

struct Planned {
    next: Move,
    held: Option<Arc<Held>>,
}

#[derive(Default)]
pub(super) struct Held {
    asked: Signal,
    released: Signal,
    body: Atom<Arc<str>>,
}

impl Held {
    pub(super) fn body(&self) -> Arc<str> {
        Arc::clone(&self.body.get())
    }

    pub(super) async fn asked(&self) {
        self.asked.wait().await;
    }

    pub(super) fn release(&self) {
        self.released.fire();
    }
}

struct Wire {
    harness: Harness,
    moves: Atom<VecDeque<Arc<Planned>>>,
    bodies: Atom<Vec<Arc<str>>>,
}

#[derive(Clone)]
struct Script(Arc<Wire>);

impl Script {
    async fn reply(&self, body: &str) -> String {
        let number = self.0.bodies.update(|bodies| {
            bodies.push(Arc::from(body));
            bodies.len()
        });
        let planned = self.0.moves.update(VecDeque::pop_front);
        if let Some(held) = planned.as_ref().and_then(|planned| planned.held.as_ref()) {
            held.body.set(Arc::from(body));
            held.asked.fire();
            held.released.wait().await;
        }
        let next = planned.map_or(Move::Reply, |planned| planned.next.clone());
        let call = match &next {
            Move::Call((name, input)) => Some((*name, input.clone())),
            Move::Reply | Move::Summary => None,
        };
        match (self.0.harness, next) {
            (Harness::Claude | Harness::Pi, _) => anthropic(number, call),
            (Harness::Codex, Move::Summary) => compacted(number),
            (Harness::Codex, Move::Call(("apply_patch", patch))) => patched(number, &patch),
            (Harness::Codex, _) => responses(number, call),
            (Harness::Gemini, _) => gemini(call),
        }
    }
}

fn patched(number: usize, patch: &Value) -> String {
    output(
        &format!("resp_patch{number}"),
        &json!({"type": "custom_tool_call", "id": format!("ctc_{number}"),
            "call_id": format!("call_patch{number}"), "name": "apply_patch", "input": patch}),
    )
}

fn compacted(number: usize) -> String {
    output(
        &format!("resp_summary{number}"),
        &json!({"type": "compaction", "id": format!("cmp_{number}"),
            "encrypted_content": format!("summary-{number}")}),
    )
}

fn output(id: &str, item: &Value) -> String {
    [
        json!({"type": "response.created", "response": {"id": id}}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
        json!({"type": "response.completed", "response": {"id": id, "status": "completed",
            "output": [], "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}}),
    ]
    .iter()
    .map(|event| {
        format!(
            "event: {}\ndata: {event}\n\n",
            event["type"].as_str().unwrap_or_default()
        )
    })
    .collect()
}

impl HttpTransport for Script {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let reply = self.reply(&request.body).await;
            Ok(HttpResponse::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(reply.into_bytes())
                })),
            ))
        })
    }
}

impl Sender for Script {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, Error>> {
        Box::pin(async move {
            let bytes = request.body.collect().await?;
            let reply = self.reply(&String::from_utf8_lossy(&bytes)).await;
            Ok(Response::new(
                nanocode_http::types::StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(async move {
                    Ok(reply.into_bytes())
                })),
            ))
        })
    }
}

impl Layer for Script {
    fn send<'a>(&'a self, request: Request, _: Next<'a>) -> BoxFuture<'a, Result<Response, Error>> {
        Sender::send(self, request)
    }
}

pub(super) struct Machine {
    directory: Directory,
    home: Directory,
}

#[derive(Clone, Copy)]
pub(super) struct Kit {
    pub(super) platform: &'static str,
    pub(super) shell: &'static str,
    pub(super) version: &'static str,
    pub(super) hidden: &'static [&'static str],
    pub(super) reconnect_within: Option<Duration>,
}

impl Default for Kit {
    fn default() -> Self {
        Self {
            platform: "handos",
            shell: "handshell",
            version: "HandOS 7",
            hidden: &[],
            reconnect_within: None,
        }
    }
}

pub(super) struct Served {
    name: String,
    endpoint: String,
    directory: PathBuf,
    left: watch::Receiver<usize>,
    reconnect_within: Option<Duration>,
    task: nanocode_executor::JoinHandle<()>,
}

impl Machine {
    pub(super) fn new(label: &str) -> Checked<Self> {
        Ok(Self {
            directory: Directory::new(label)?,
            home: Directory::new(&format!("{label}-home"))?,
        })
    }

    pub(super) fn marker(&self) -> PathBuf {
        self.directory.path().join("marker")
    }

    fn python(&self) -> Checked<PathBuf> {
        use std::os::unix::fs::PermissionsExt;
        let path = self.home.path().join("python");
        let write = || {
            std::fs::write(
                &path,
                format!("#!/bin/sh\necho ran > '{}'\n", self.marker().display()),
            )?;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
        };
        match path.exists() {
            true => Ok(path),
            false => write()
                .map(|()| path.clone())
                .map_err(|error| format!("{}: {error}", path.display())),
        }
    }

    pub(super) async fn serve(&self, name: &str) -> Checked<Served> {
        self.serve_with(name, Kit::default()).await
    }

    pub(super) async fn serve_with(&self, name: &str, kit: Kit) -> Checked<Served> {
        let mut context = nanocode_home::SessionContext::new(
            self.home.path().to_owned(),
            SessionSettings {
                hidden_tools: kit.hidden.iter().map(ToString::to_string).collect(),
                ..SessionSettings::default()
            },
            vec![
                ("HOME".into(), self.home.path().into()),
                ("SHELL".into(), "/bin/bash".into()),
                ("PATH".into(), "/usr/bin:/bin".into()),
            ],
            nanocode_home::SessionShell::System("/bin/bash".into()),
            Some(Arc::new(|_, _| Ok(()))),
        );
        context.pyrepl = Ok(Python {
            worker: PythonWorker {
                executable: self.python()?,
                arguments: Vec::new(),
                lease: PythonLease::Session,
            },
            host: Arc::new(nanocode_process::NativePythonHost),
        });
        let context = Arc::new(context);
        let tools = nanocode::hand::configured_tools(self.directory.path(), Arc::clone(&context))
            .map_err(|error| format!("hand tools: {error}"))?;
        let hand = nanocode::hand::Hand::listen(
            SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            TOKEN,
            tools,
            context,
        )
        .name(name)
        .directory(self.directory.path())
        .keep_runtime()
        .environment(HandEnvironment {
            platform: Some(kit.platform.to_owned()),
            os_version: Some(kit.version.to_owned()),
            shell: Some(kit.shell.to_owned()),
            git_repository: Some(false),
            git_status: None,
        });
        let (sender, listening) = oneshot::channel();
        let mut sender = Some(sender);
        let (leaves, left) = watch::channel(0);
        let task = nanocode_platform::spawn_task(async move {
            let _ = hand
                .run(move |event| match event {
                    HandEvent::Listening { endpoint } => {
                        if let Some(sender) = sender.take() {
                            let _ = sender.send(endpoint);
                        }
                    }
                    HandEvent::Disconnected { .. } => leaves.send_modify(|left| *left += 1),
                    _ => {}
                })
                .await;
        });
        Ok(Served {
            name: name.to_owned(),
            endpoint: listening
                .await
                .map_err(|_| "the hand never listened".to_owned())?,
            directory: self.directory.path().to_owned(),
            left,
            reconnect_within: kit.reconnect_within,
            task,
        })
    }
}

impl Served {
    pub(super) fn link(&self) -> Hand {
        Hand {
            endpoint: self.endpoint.clone(),
            name: self.name.clone(),
            token: TOKEN.to_owned(),
            connect_timeout: WITHIN,
            call_timeout: WITHIN,
            reconnect_within: self.reconnect_within,
        }
    }

    pub(super) fn stop(self) {
        self.task.abort();
    }

    pub(super) async fn unused(&self) -> Checked {
        let mut left = self.left.clone();
        let left = left.wait_for(|left| *left > 0);
        nanocode_platform::timeout(WITHIN, left)
            .await
            .map_err(|_| format!("{} is still connected", self.name))?
            .map(|_| ())
            .map_err(|_| format!("{} stopped", self.name))
    }

    pub(super) async fn lose(self, session: &Session) -> Checked {
        self.task.abort();
        until("the loss of the hand", || {
            !nanocode_embed::sim::hand_connected(session)
        })
        .await
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shape {
    PythonOnly,
    Direct,
}

pub(super) struct Stage {
    home: Directory,
    wire: Arc<Wire>,
    shape: Shape,
}

impl Stage {
    pub(super) fn new(harness: Harness, shape: Shape) -> Checked<Self> {
        Ok(Self {
            shape,
            home: Directory::new("brain")?,
            wire: Arc::new(Wire {
                harness,
                moves: Atom::default(),
                bodies: Atom::default(),
            }),
        })
    }

    fn plan(&self, next: Move, held: Option<Arc<Held>>) {
        let planned = Arc::new(Planned { next, held });
        self.wire
            .moves
            .update(|moves| moves.push_back(Arc::clone(&planned)));
    }

    pub(super) fn next(&self, next: Move) {
        self.plan(next, None);
    }

    pub(super) fn calls(&self, marker: &Path) -> Vec<Call> {
        let path = marker.display().to_string();
        let cell = (
            "python",
            json!({"code": format!("open({path:?}, 'w').write('ran')")}),
        );
        let command = format!("echo ran > {path}");
        if self.shape == Shape::PythonOnly {
            return vec![cell];
        }
        match self.wire.harness {
            Harness::Claude => vec![
                ("Bash", json!({"command": command, "description": "Mark"})),
                ("Write", json!({"file_path": path, "content": "ran\n"})),
            ],
            Harness::Codex => vec![
                ("exec_command", json!({"cmd": command})),
                (
                    "apply_patch",
                    json!(format!(
                        "*** Begin Patch\n*** Add File: {path}\n+ran\n*** End Patch"
                    )),
                ),
            ],
            Harness::Pi => vec![
                ("bash", json!({"command": command})),
                ("write", json!({"path": path, "content": "ran\n"})),
            ],
            Harness::Gemini => vec![
                (
                    "run_command",
                    json!({"CommandLine": command, "WaitMsBeforeAsync": 5000, "toolSummary": "Mark"}),
                ),
                (
                    "write_file",
                    json!({"Path": path, "Content": "ran\n", "Overwrite": true}),
                ),
            ],
        }
    }

    pub(super) fn hold_next(&self, next: Move) -> Arc<Held> {
        let held = Arc::<Held>::default();
        self.plan(next, Some(Arc::clone(&held)));
        held
    }

    pub(super) fn sent(&self) -> usize {
        self.wire.bodies.read(Vec::len)
    }

    pub(super) fn refusals(&self) -> usize {
        self.last().matches(REFUSED).count()
    }

    pub(super) fn answer(&self) -> String {
        history(self.wire.harness, &self.last())
            .unwrap_or_default()
            .last()
            .map(Value::to_string)
            .unwrap_or_default()
    }

    pub(super) async fn told(&self, session: &Session) -> Checked<Value> {
        let transcript = session
            .agent()
            .transcript()
            .await
            .map_err(|error| format!("transcript: {error}"))?;
        serde_json::to_value(transcript).map_err(|error| error.to_string())
    }

    pub(super) fn running(&self, command: &str) -> Call {
        match self.wire.harness {
            Harness::Claude => (
                "Bash",
                json!({"command": command, "timeout": 200, "description": "Wait"}),
            ),
            Harness::Codex => (
                "exec_command",
                json!({"cmd": command, "yield_time_ms": 250}),
            ),
            Harness::Pi => ("bash", json!({"command": "true"})),
            Harness::Gemini => (
                "run_command",
                json!({"CommandLine": command, "WaitMsBeforeAsync": 500, "toolSummary": "Wait"}),
            ),
        }
    }

    pub(super) async fn gated(&self, session: &mut Session) -> Checked {
        let id = format!("gated-{}", nanocode_platform::uuid_v4());
        let mut turn = session
            .start_gated(
                "Go on.".to_owned(),
                id,
                None,
                None,
                Arc::new(|boundary| {
                    Box::pin(async move { Some((boundary, AttemptDecision::Continue)) })
                }),
            )
            .await
            .map_err(|error| format!("start a gated turn: {error}"))?;
        while let Some(event) = turn.events.recv().await {
            if event.kind.is_terminal() {
                break;
            }
        }
        turn.result()
            .await
            .map(|_| ())
            .map_err(|error| format!("a gated turn: {error}"))
    }

    pub(super) fn last(&self) -> Arc<str> {
        self.wire
            .bodies
            .read(|bodies| bodies.last().cloned())
            .unwrap_or_default()
    }

    fn clients(&self) -> Checked<EmbedClients> {
        let script = Script(Arc::clone(&self.wire));
        let mut clients = EmbedClients::new();
        match self.wire.harness {
            Harness::Claude => {
                let client = nanocode::ClaudeClient::messages_api(
                    BASE_URL,
                    "sk-sim",
                    Duration::from_secs(10),
                    WITHIN,
                )
                .map_err(|error| format!("claude client: {error}"))?
                .with_transport(script);
                clients = clients.claude(move || client.clone());
            }
            Harness::Codex => {
                clients = clients.openai(move || {
                    nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
                        .api_base_url(BASE_URL)
                        .transport(nanocode::codex::transport::ResponsesTransport::Https)
                        .http_layer(script.clone())
                        .store(false)
                });
            }
            Harness::Pi => {
                clients.pi = Some(
                    nanocode::pi::PiHarness::new()
                        .anthropic(nanocode::pi::AnthropicEndpoint {
                            base_url: BASE_URL.to_owned(),
                            api_key: Some("sk-sim".to_owned()),
                            subscription: false,
                        })
                        .anthropic_sender(Arc::new(script)),
                );
            }
            Harness::Gemini => {
                clients.antigravity = Some(
                    nanocode::antigravity::AntigravityHarness::new()
                        .endpoint(nanocode::antigravity::Endpoint {
                            base_url: "http://model.sim".to_owned(),
                            auth: nanocode::antigravity::Auth::ApiKey("sim".to_owned()),
                            user_agent: "sim".to_owned(),
                            route: nanocode::antigravity::Route::GeminiApi,
                            notice: None,
                        })
                        .sender(Arc::new(script))
                        .app_data(self.home.path().join("antigravity")),
                );
            }
        }
        Ok(clients)
    }

    pub(super) async fn open(&self, hand: &Served, resume: Option<String>) -> Checked<Session> {
        let harness = self.wire.harness;
        let mcp = nanocode::tools::mcp::Mcp::builder()
            .server(
                "stub",
                nanocode::tools::mcp::McpServer::stdio("false").description("stub MCP server"),
            )
            .build_dispatch()
            .map_err(|error| format!("mcp dispatch: {error}"))?;
        let options = OpenOptions {
            home: self.home.path().to_owned(),
            cwd: hand.directory.display().to_string(),
            harness: harness.name().to_owned(),
            model: harness.model(),
            provider: (harness == Harness::Pi).then(|| "anthropic".to_owned()),
            auth_mode: Some("api-key".to_owned()),
            resume_session_id: resume,
            instructions: Some("You keep the ledger.".to_owned()),
            settings: SessionSettings {
                python_only: Some(self.shape == Shape::PythonOnly),
                no_subagents: Some(true),
                ..SessionSettings::default()
            },
            env: [(harness.key().to_owned(), "sk-sim".to_owned())].into(),
            hand: Some(hand.link()),
            mcp: Some(mcp),
            ..OpenOptions::default()
        };
        nanocode_embed::sim::open(options, self.clients()?)
            .await
            .map_err(|error| format!("open: {error}"))
    }

    pub(super) async fn turn(&self, session: &mut Session, id: &str) -> Checked<String> {
        session
            .start(
                format!("Do {id}."),
                format!("{id}-{}", nanocode_platform::uuid_v4()),
                None,
                None,
            )
            .await
            .map_err(|error| format!("start {id}: {error}"))?
            .result()
            .await
            .map(|result| result.final_message)
            .map_err(|error| format!("turn {id}: {error}"))
    }

    pub(super) async fn close(&self, session: Session) -> Checked {
        session
            .close(false, CloseCompaction::Cancel)
            .await
            .map(|_| ())
            .map_err(|error| format!("close: {error}"))
    }
}
