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
    embedded::{CloseCompaction, Hand, OpenOptions, Session, SessionSettings},
    host::EmbedClients,
};
use nanocode_sync::{Atom, Signal, oneshot};
use serde_json::{Value, json};

use crate::{
    pythononly::wire::{anthropic, gemini, responses},
    steercarry::event_stream,
};

pub(super) type Checked<T = ()> = Result<T, String>;

pub(super) const HAND: &str = "hand-one";
const TOKEN: &str = "sim-hand-token";
const BASE_URL: &str = "http://model.sim/v1";
const CLAUDE: &str = "claude-opus-5-5";
const WITHIN: Duration = Duration::from_secs(30);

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
    let system = match harness {
        Harness::Claude | Harness::Pi => &body["system"],
        Harness::Codex => &body["instructions"],
        Harness::Gemini => &body["systemInstruction"],
    };
    Ok(json!({"tools": body["tools"], "system": system}))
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

#[derive(Clone)]
pub(super) enum Move {
    Summary,
}

struct Planned {
    next: Move,
    held: Option<Arc<Held>>,
}

#[derive(Default)]
pub(super) struct Held {
    asked: Signal,
    released: Signal,
}

impl Held {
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
            held.asked.fire();
            held.released.wait().await;
        }
        let summary = matches!(
            planned.as_deref(),
            Some(Planned {
                next: Move::Summary,
                ..
            })
        );
        match self.0.harness {
            Harness::Claude | Harness::Pi => anthropic(number, None),
            Harness::Codex if summary => compacted(number),
            Harness::Codex => responses(number, None),
            Harness::Gemini => gemini(None),
        }
    }
}

fn compacted(number: usize) -> String {
    let id = format!("resp_summary{number}");
    let item = json!({"type": "compaction", "id": format!("cmp_{number}"),
        "encrypted_content": format!("summary-{number}")});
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

pub(super) struct Served {
    name: String,
    endpoint: String,
    directory: PathBuf,
    task: nanocode_executor::JoinHandle<()>,
}

impl Machine {
    pub(super) fn new(label: &str) -> Checked<Self> {
        Ok(Self {
            directory: Directory::new(label)?,
            home: Directory::new(&format!("{label}-home"))?,
        })
    }

    pub(super) async fn serve(&self, name: &str) -> Checked<Served> {
        let context = Arc::new(nanocode_home::SessionContext::new(
            self.home.path().to_owned(),
            SessionSettings::default(),
            vec![
                ("HOME".into(), self.home.path().into()),
                ("SHELL".into(), "/bin/bash".into()),
                ("PATH".into(), "/usr/bin:/bin".into()),
            ],
            nanocode_home::SessionShell::System("/bin/bash".into()),
            Some(Arc::new(|_, _| Ok(()))),
        ));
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
        .environment(HandEnvironment {
            platform: Some("handos".to_owned()),
            os_version: Some("HandOS 7".to_owned()),
            shell: Some("handshell".to_owned()),
            git_repository: Some(false),
            git_status: None,
        });
        let (sender, listening) = oneshot::channel();
        let mut sender = Some(sender);
        let task = nanocode_platform::spawn_task(async move {
            let _ = hand
                .run(move |event| {
                    if let HandEvent::Listening { endpoint } = event
                        && let Some(sender) = sender.take()
                    {
                        let _ = sender.send(endpoint);
                    }
                })
                .await;
        });
        Ok(Served {
            name: name.to_owned(),
            endpoint: listening
                .await
                .map_err(|_| "the hand never listened".to_owned())?,
            directory: self.directory.path().to_owned(),
            task,
        })
    }
}

impl Served {
    fn link(&self) -> Hand {
        Hand {
            endpoint: self.endpoint.clone(),
            name: self.name.clone(),
            token: TOKEN.to_owned(),
            connect_timeout: WITHIN,
            call_timeout: WITHIN,
            reconnect_within: None,
        }
    }

    pub(super) async fn lose(self, session: &Session) -> Checked {
        self.task.abort();
        until("the loss of the hand", || {
            !nanocode_embed::sim::hand_connected(session)
        })
        .await
    }
}

pub(super) struct Stage {
    home: Directory,
    wire: Arc<Wire>,
}

impl Stage {
    pub(super) fn new(harness: Harness) -> Checked<Self> {
        Ok(Self {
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

    pub(super) fn hold_next(&self, next: Move) -> Arc<Held> {
        let held = Arc::<Held>::default();
        self.plan(next, Some(Arc::clone(&held)));
        held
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
                python_only: Some(true),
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
            .start(format!("Do {id}."), id.to_owned(), None, None)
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
