use super::*;
use nanocode::compaction::{
    CompactionOutcome, CompactionReceipt, CompactionTicket, CompactionTrigger,
};
use nanocode::{Agent, AgentEvents, SteerPriority};
use nanocode_agent_core::{CompactionRefusal, NanocodeError};
use nanocode_durability_core::{FactLogs, Replay};
use nanocode_gatelog::Fault;
use nanocode_home::{SessionContext, SessionSettings, SessionShell};
use nanocode_http::layer::{self, Response};

const ASK: &str = "Write a continuation summary";
const SUMMARY: &str = "PREPAREDSUMMARY";
const FIRST: &str = "turn-first";
const FLIGHT: &str = "turn-flight";
const CANCELLED: &str = "turn-cancelled";
const LAST: &str = "turn-last";
const STEER: &str = "STEERMARK take the short way";
const NOTE: &str = "NOTEMARK the host wrote this";
const STEPS: [&str; 2] = ["prepared_look", "prepared_wait"];
const EXTRA_TOOL: &str = "prepared_extra";
const EARLY_POLLS: u64 = 8;
const SETTLE: Duration = Duration::from_secs(2);
const TRIGGER: u64 = 100_000;
const WINDOW: u64 = 200_000;
const TINY_WINDOW: u64 = 100;
const ROUNDS: usize = 12;
const SMALL: u64 = 100;
const TIME: &str = "The current local time is: ";
const TIME_END: &str = ".\\n</ADDITIONAL_METADATA>";
const SUMMARY_USAGE: (u64, u64) = (700, 20);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Answer {
    Text(u64),
    Calls(u64),
    Held(u64),
    Hang,
    Broken,
    TooLarge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Summed {
    Text,
    Empty,
    Refused,
    Cut,
}

#[derive(Default)]
struct Script {
    answers: Atom<VecDeque<Answer>>,
    summed: Atom<VecDeque<Summed>>,
    turns: Atom<Vec<Value>>,
    asked: Atom<Vec<Value>>,
    signed: Atom<Vec<(bool, String)>>,
    held: Atom<Option<Arc<Signal>>>,
    paused: Atom<Option<(Arc<Signal>, Arc<Signal>)>>,
    calls: AtomicU64,
}

impl Script {
    fn plan(&self, answers: &[Answer]) {
        self.answers.set(answers.iter().copied().collect());
    }

    fn hold(&self) -> Arc<Signal> {
        let release = Arc::new(Signal::new());
        self.held.set(Some(Arc::clone(&release)));
        release
    }

    fn pause(&self) -> (Arc<Signal>, Arc<Signal>) {
        let pause = (Arc::new(Signal::new()), Arc::new(Signal::new()));
        self.paused.set(Some(pause.clone()));
        pause
    }

    async fn passed(&self) {
        if let Some((reached, resume)) = self.paused.update(Option::take) {
            reached.fire();
            resume.wait().await;
        }
    }

    async fn turns_sent(&self, count: usize) {
        while self.turns.read(Vec::len) < count {
            nanocode_platform::sleep(POLL).await;
        }
    }

    async fn asked(&self, count: usize) {
        while self.asked.read(Vec::len) < count {
            nanocode_platform::sleep(POLL).await;
        }
    }
}

struct Model(Arc<Script>);

fn usage(input: u64, output: u64) -> Value {
    json!({
        "promptTokenCount": input,
        "candidatesTokenCount": output,
        "totalTokenCount": input + output,
    })
}

fn status(code: nanocode_http::types::StatusCode, message: &str) -> Response {
    let body = json!({"error": {"code": code.as_u16(), "message": message}}).to_string();
    Response::new(
        code,
        nanocode_http::types::HeaderMap::new(),
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(body.into_bytes()) },
        )),
    )
}

impl layer::Sender for Model {
    fn send(
        &self,
        request: layer::Request,
    ) -> layer::BoxFuture<'_, Result<Response, layer::Error>> {
        Box::pin(async move {
            let script = &self.0;
            let number = script.calls.fetch_add(1, Ordering::AcqRel);
            let bearer = format!("{:?}", request.headers.get("authorization"));
            let body = String::from_utf8_lossy(&request.body.collect().await?).into_owned();
            let parsed = timeless(&body);
            let plan = parsed["project"].is_string();
            script.signed.update(|signed| {
                signed.push((
                    body.contains(ASK),
                    format!("{bearer} {}", parsed["project"]),
                ));
            });
            if body.contains(ASK) {
                script.asked.update(|asked| asked.push(parsed.clone()));
                let held = script.held.get();
                if let Some(release) = held.as_ref() {
                    release.wait().await;
                }
                let (input, output) = SUMMARY_USAGE;
                return match script
                    .summed
                    .update(VecDeque::pop_front)
                    .unwrap_or(Summed::Text)
                {
                    Summed::Text => Ok(model_response_usage_for(
                        vec![json!({"text": format!("{SUMMARY}-{number}")})],
                        true,
                        plan,
                        usage(input, output),
                    )),
                    Summed::Empty => Ok(model_response_usage(
                        vec![json!({"text": " "})],
                        true,
                        usage(input, output),
                    )),
                    Summed::Refused => Ok(status(
                        nanocode_http::types::StatusCode::BAD_REQUEST,
                        "the summary was refused",
                    )),
                    Summed::Cut => Err(layer::Error::new("the stream was cut")),
                };
            }
            let turn = script.turns.update(|turns| {
                turns.push(parsed.clone());
                turns.len()
            });
            let answer = script
                .answers
                .update(VecDeque::pop_front)
                .unwrap_or(Answer::Text(SMALL));
            if let Answer::Held(_) = answer {
                script.passed().await;
            }
            match answer {
                Answer::Text(tokens) | Answer::Held(tokens) => Ok(model_response_usage_for(
                    vec![
                        json!({"text": "weighing it", "thought": true}),
                        json!({"text": format!("reply-{turn}"), "thoughtSignature": "c2lnbmVk"}),
                    ],
                    true,
                    plan,
                    usage(tokens, 1),
                )),
                Answer::Calls(tokens) => Ok(model_response_usage(
                    STEPS
                        .iter()
                        .map(|name| {
                            json!({
                                "functionCall": {"name": name, "args": {"n": turn}},
                                "thoughtSignature": "c2lnbmVkY2FsbA==",
                            })
                        })
                        .collect(),
                    true,
                    usage(tokens, 1),
                )),
                Answer::Hang => {
                    std::future::pending::<()>().await;
                    Err(layer::Error::new("a hung request ended"))
                }
                Answer::Broken => Err(layer::Error::new("connection reset")),
                Answer::TooLarge => Ok(status(
                    nanocode_http::types::StatusCode::BAD_REQUEST,
                    "The input token count exceeds the maximum number of tokens allowed.",
                )),
            }
        })
    }
}

fn timeless(body: &str) -> Value {
    let mut pieces = body.split(TIME);
    let mut plain = pieces.next().unwrap_or_default().to_owned();
    for piece in pieces {
        plain.push_str(TIME);
        plain.push_str(piece.find(TIME_END).map_or(piece, |end| &piece[end..]));
    }
    let mut value: Value = serde_json::from_str(&plain).unwrap_or(Value::Null);
    if let Some(labels) = value["labels"].as_object_mut() {
        labels.remove("last_execution_id");
    }
    value
}

struct Step(Arc<Script>);

impl nanocode::FunctionHandler for Step {
    fn call<'a>(
        &'a self,
        name: &'a str,
        _input: Value,
        _context: nanocode::tools::ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            if name == STEPS[1] {
                self.0.passed().await;
            }
            Ok(json!(format!("{name} finished {}", "x".repeat(80))))
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Host {
    instructions: Option<&'static str>,
    exact: bool,
    extra_tool: bool,
    settings: bool,
    clearing: Option<(u32, u64)>,
    window: Option<u64>,
    auto_compact: Option<bool>,
    login: Option<&'static str>,
}

struct World {
    media: Media,
    memory: Arc<MemoryGates>,
    store: Store,
    host: Host,
    script: Arc<Script>,
}

struct Session {
    runtime: Nanocode,
    agent: Agent,
    facts: Option<Arc<GateFacts>>,
    events: AgentEvents,
}

fn failed(what: &str) -> impl Fn(nanocode::NanocodeError) -> String + '_ {
    move |error| format!("{what}: {error}")
}

impl World {
    async fn open(&self, fresh: bool, host: Host) -> Result<Session, String> {
        let (store, facts) = self.media.open(self.store).await?;
        let mut tools = Tools::builder().without_defaults();
        for name in STEPS
            .into_iter()
            .chain(host.extra_tool.then_some(EXTRA_TOOL))
        {
            tools = tools.tool(nanocode::FunctionTool::new(
                name,
                "Run a simulated step",
                json!({"type": "object", "properties": {"n": {"type": "integer"}}}),
                Arc::new(Step(Arc::clone(&self.script))),
            ));
        }
        let settings = SessionSettings {
            exact_instructions: host.exact,
            load_project_instructions: Some(false),
            load_user_settings: host.settings.then_some(false),
            auto_compact: host.auto_compact,
            ..SessionSettings::default()
        };
        let context = Arc::new(SessionContext::new(
            std::env::temp_dir(),
            settings,
            Vec::new(),
            SessionShell::Disabled,
            None,
        ));
        let mut builder = Nanocode::builder(context)
            .tools(tools.build().map_err(|error| error.to_string())?)
            .runner_management(false)
            .thinking(Thinking::Low)
            .workspace(std::env::temp_dir());
        if let Some(text) = host.instructions {
            builder = builder.instructions(text);
        }
        let builder = match &facts {
            Some(facts) => builder.gates(Arc::clone(facts)),
            None => builder.durability(store),
        };
        let mut google = harness(Arc::new(Model(Arc::clone(&self.script))), true)
            .context_window_tokens(host.window);
        if let Some(login) = host.login {
            google = google.endpoint(Endpoint {
                base_url: "http://model.sim".to_owned(),
                auth: Auth::Bearer(format!("token-{login}")),
                user_agent: "sim".to_owned(),
                route: Route::Antigravity {
                    project: format!("project-{login}"),
                },
                notice: None,
            });
        }
        if let Some((keep, least)) = host.clearing {
            google = google.tool_result_clearing(keep, least);
        }
        let runtime = builder
            .google(google)
            .for_backend::<Gemini>()
            .model(MODEL)
            .build()
            .map_err(failed("build"))?;
        let (agent, events) = match fresh {
            true => runtime.spawn().session_id(SESSION).build().await,
            false => runtime.open_session(SESSION).await,
        }
        .map_err(failed("open"))?;
        Ok(Session {
            runtime,
            agent,
            facts,
            events,
        })
    }

    async fn replay(&self) -> Result<Replay, String> {
        let (_, facts) = self.media.open(Store::GateLog).await?;
        facts
            .ok_or("a gate store serves no facts")?
            .scoped(SESSION, true)
            .replay()
            .await
            .map_err(|error| format!("replay: {error}"))
    }

    async fn rewind(&self, before: &str) -> Result<Vec<String>, String> {
        let (_, facts) = self.media.open(Store::GateLog).await?;
        let log = facts.ok_or("a gate store serves no facts")?.log(SESSION);
        log.claim()
            .await
            .map_err(|error| format!("claim: {error}"))?;
        let (_, dropped) =
            Folded::<AntigravityFold>::rewind(&*log, before, AntigravityFold::rewound)
                .await
                .map_err(|error| format!("rewind before {before}: {error}"))?;
        log.ack().await.map_err(|error| format!("ack: {error}"))?;
        Ok(dropped)
    }

    fn last(&self) -> Result<Value, String> {
        self.script
            .turns
            .get()
            .last()
            .cloned()
            .ok_or_else(|| "no turn request was sent".to_owned())
    }
}

impl Session {
    async fn prompt(&self, id: &str, text: &str) -> Result<nanocode::Turn, String> {
        self.agent
            .prompt(PromptRequest::new(text).request_id(id))
            .await
            .map_err(failed(id))
    }

    async fn turn(&self, id: &str, text: &str) -> Result<nanocode::TurnResult, String> {
        self.prompt(id, text)
            .await?
            .result()
            .await
            .map_err(failed(id))
    }

    async fn begin(&self) -> Result<CompactionTicket, String> {
        self.agent
            .begin_compaction(None)
            .await
            .map_err(failed("begin"))?
            .ok_or_else(|| "nothing to compact".to_owned())
    }

    async fn kept(&self) -> Result<(), String> {
        self.agent.flush().await.map_err(failed("flush"))?;
        if let Some(facts) = &self.facts {
            facts
                .log(SESSION)
                .ack()
                .await
                .map_err(|error| format!("ack: {error}"))?;
        }
        Ok(())
    }

    async fn close(self) -> Result<(), String> {
        self.kept().await?;
        self.agent.shutdown().await.map_err(failed("shutdown"))?;
        drop(self.events);
        self.runtime
            .shutdown()
            .await
            .map_err(failed("runtime shutdown"))
    }
}

fn contents(body: &Value) -> Vec<Value> {
    body["contents"].as_array().cloned().unwrap_or_default()
}

fn holding(contents: &[Value], text: &str) -> Vec<usize> {
    contents
        .iter()
        .enumerate()
        .filter(|(_, content)| content.to_string().contains(text))
        .map(|(at, _)| at)
        .collect()
}

fn summarized(sent: &[Value], listed: &[&str], tail: &[Value]) -> Result<(), String> {
    let Some((summary, kept)) = sent.split_first() else {
        return Err("a request after the install held nothing".to_owned());
    };
    let summary = summary.to_string();
    if !summary.contains(SUMMARY) {
        return Err(format!(
            "the request does not open with the summary: {summary}"
        ));
    }
    for (at, text) in listed.iter().enumerate() {
        if summary.matches(&format!("{}. {text}\\n", at + 1)).count() != 1 {
            return Err(format!(
                "the summary does not list {text:?} once as request {}: {summary}",
                at + 1
            ));
        }
    }
    if summary.contains(&format!("{}. ", listed.len() + 1)) {
        return Err(format!(
            "the summary lists requests after its cut: {summary}"
        ));
    }
    if kept != tail {
        return Err(format!(
            "the installed tail differs:\n sent {}\n want {}",
            Value::from(kept),
            Value::from(tail)
        ));
    }
    Ok(())
}

fn extends(sent: &Value, asked: &Value) -> Result<(), String> {
    for field in ["systemInstruction", "tools", "generationConfig"] {
        let (mut sent, mut asked) = (sent[field].clone(), asked[field].clone());
        for value in [&mut sent, &mut asked] {
            if let Some(map) = value.as_object_mut() {
                map.remove("maxOutputTokens");
            }
        }
        if sent != asked {
            return Err(format!(
                "a summary sent another {field} than the session's last request"
            ));
        }
    }
    let (before, after) = (contents(sent), contents(asked));
    if !after.starts_with(&before) {
        return Err("a summary does not extend the session's last request".to_owned());
    }
    Ok(())
}

fn receipt_is(receipt: &CompactionReceipt, status: &str, reported: bool) -> Result<(), String> {
    let (input, output) = match reported {
        true => SUMMARY_USAGE,
        false => (0, 0),
    };
    let usage = receipt.usage.reported();
    if receipt.status() != status
        || (usage.input_tokens(), usage.output_tokens()) != (input, output)
    {
        let detail = match &receipt.outcome {
            CompactionOutcome::Failed(failure) => failure.to_string(),
            _ => String::new(),
        };
        return Err(format!(
            "the receipt is {} with {:?} {detail}, not {status} with ({input}, {output})",
            receipt.status(),
            (usage.input_tokens(), usage.output_tokens()),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct Tail {
    completed: usize,
    cancelled: bool,
    reopened: bool,
}

const LATER: [(&str, &str); 2] = [("turn-one", "ASKONE"), ("turn-two", "ASKTWO")];

async fn tail_run(world: &World, tail: Tail, compacts: bool) -> Result<Vec<String>, String> {
    let script = &world.script;
    let session = world.open(true, world.host).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    let ticket = match compacts {
        true => {
            let ticket = session.begin().await?;
            script.asked(1).await;
            Some(ticket)
        }
        false => None,
    };
    let mut usage = Vec::new();
    for (id, text) in LATER.into_iter().take(tail.completed) {
        let done = session.turn(id, text).await?;
        usage.push(format!("{:?}", done.usage()));
    }
    if tail.cancelled {
        script.plan(&[Answer::Hang]);
        let sent = script.turns.read(Vec::len);
        let turn = session
            .agent
            .prompt(PromptRequest::new("ASKCANCEL").request_id(CANCELLED))
            .await
            .map_err(failed(CANCELLED))?;
        script.turns_sent(sent + 1).await;
        turn.cancel().await.map_err(failed("cancel"))?;
        if turn.result().await.is_ok() {
            return Err("the cancelled turn completed".to_owned());
        }
    }
    script.plan(&[
        Answer::Calls(SMALL),
        Answer::Calls(SMALL),
        Answer::Text(SMALL),
    ]);
    let (reached, resume) = script.pause();
    let turn = session
        .agent
        .prompt(PromptRequest::new("ASKFLIGHT").request_id(FLIGHT))
        .await
        .map_err(failed(FLIGHT))?;
    let control = turn.control();
    let steered = async {
        reached.wait().await;
        control
            .steer_with_id("steer-one".to_owned(), Prompt::new(STEER))
            .await
            .map_err(failed("steer"))?;
        release.fire();
        nanocode_platform::sleep(SETTLE).await;
        resume.fire();
        Ok::<_, String>(())
    };
    let (done, steered) = nanocode_sync::join!(turn.result(), steered);
    steered?;
    let done = done.map_err(failed(FLIGHT))?;
    usage.push(format!("{:?}", done.usage()));
    if let Some(ticket) = &ticket {
        let receipt = ticket.receipt().await;
        receipt_is(&receipt, "installed", true)?;
        if receipt.trigger != CompactionTrigger::Host || !receipt.usage.is_exact() {
            return Err(format!("a host ticket settled as {:?}", receipt.trigger));
        }
    }
    let last = session.agent.last_compaction().map_err(failed("last"))?;
    let session = match tail.reopened {
        true => {
            session.close().await?;
            let session = world.open(false, Host::default()).await?;
            let stored = session.agent.last_compaction().map_err(failed("stored"))?;
            if stored != last || last.is_some() != compacts {
                return Err(format!(
                    "the open reports {stored:?}, the session had {last:?}"
                ));
            }
            session
        }
        false => session,
    };
    session.turn(LAST, "ASKLAST").await?;
    session.close().await?;
    Ok(usage)
}

fn tail_check(
    tail: Tail,
    plain: &[Value],
    prepared: &[Value],
    asked: &[Value],
) -> Result<(), String> {
    extends(&plain[0], asked.first().ok_or("no summary was asked for")?)?;
    if plain.len() != prepared.len() {
        return Err(format!(
            "the turns sent {} requests beside a summary and {} without",
            prepared.len(),
            plain.len()
        ));
    }
    let cut = contents(&plain[0]).len() + 1;
    let installed = 2 + tail.completed + usize::from(tail.cancelled);
    for (at, (plain, prepared)) in plain.iter().zip(prepared).enumerate() {
        if at < installed {
            if plain != prepared {
                return Err(format!(
                    "turn request {at} changed while a summary ran:\n {plain}\n {prepared}"
                ));
            }
            continue;
        }
        let whole = contents(plain);
        summarized(&contents(prepared), &["ASKFIRST"], &whole[cut..])
            .map_err(|error| format!("turn request {at}: {error}"))?;
        for text in [
            "ASKONE",
            "ASKTWO",
            "ASKCANCEL",
            "ASKFLIGHT",
            STEER,
            "finished",
        ] {
            let held = holding(&contents(prepared), text).len();
            if held != holding(&whole, text).len() {
                return Err(format!("turn request {at} holds {text:?} {held} times"));
            }
        }
    }
    Ok(())
}

async fn rewind_check(world: &World, tail: Tail, plain: &[Value], pick: u64) -> Result<(), String> {
    let mut turns: Vec<(&str, &str)> = LATER.into_iter().take(tail.completed).collect();
    if tail.cancelled {
        turns.push((CANCELLED, "ASKCANCEL"));
    }
    turns.push((FLIGHT, "ASKFLIGHT"));
    let listed: Vec<String> = world
        .replay()
        .await?
        .prompt_turns()
        .into_iter()
        .map(|turn| turn.request_id)
        .collect();
    let want: Vec<&str> = turns.iter().map(|(id, _)| *id).chain([LAST]).collect();
    if listed != want {
        return Err(format!("the log lists turns {listed:?}, not {want:?}"));
    }
    let at = usize::try_from(pick).map_err(|error| error.to_string())? % turns.len();
    let (before, text) = turns[at];
    let dropped = world.rewind(before).await?;
    if dropped != want[at..] {
        return Err(format!("rewinding before {before} dropped {dropped:?}"));
    }
    let session = world.open(false, Host::default()).await?;
    session.turn("turn-rewound", "ASKREWOUND").await?;
    session.close().await?;
    let sent = contents(&world.last()?);
    let whole = contents(plain.last().ok_or("no plain request")?);
    let cut = contents(&plain[0]).len() + 1;
    let end = *holding(&whole, text)
        .first()
        .ok_or("the turn left no prompt")?;
    let (asked, kept) = sent.split_last().ok_or("the rewound request is empty")?;
    if !asked.to_string().contains("ASKREWOUND") {
        return Err(format!("the rewound request ends with {asked}"));
    }
    summarized(kept, &["ASKFIRST"], &whole[cut..end])
        .map_err(|error| format!("after a rewind before {before}: {error}"))
}

async fn crash_before(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    session.begin().await?;
    script.asked(1).await;
    script.plan(&[Answer::Hang]);
    let sent = script.turns.read(Vec::len);
    let _turn = session
        .agent
        .prompt(PromptRequest::new("ASKFLIGHT").request_id(FLIGHT))
        .await
        .map_err(failed(FLIGHT))?;
    script.turns_sent(sent + 1).await;
    session.kept().await?;
    let before = world.replay().await?.facts.len();
    release.fire();
    nanocode_platform::sleep(SETTLE).await;
    session.kept().await?;
    let after = world.replay().await?.facts.len();
    if before != after {
        return Err(format!(
            "a summary that is not installed changed the log from {before} to {after} facts"
        ));
    }
    Ok(())
}

async fn crash_between(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    session.begin().await?;
    script.asked(1).await;
    script.plan(&[Answer::Calls(SMALL), Answer::Hang]);
    let (reached, resume) = script.pause();
    let _turn = session
        .agent
        .prompt(PromptRequest::new("ASKFLIGHT").request_id(FLIGHT))
        .await
        .map_err(failed(FLIGHT))?;
    reached.wait().await;
    release.fire();
    nanocode_platform::sleep(SETTLE).await;
    resume.fire();
    script.turns_sent(3).await;
    if session
        .agent
        .last_compaction()
        .map_err(failed("last"))?
        .is_none()
    {
        return Err("the summary did not install at the turn's boundary".to_owned());
    }
    Ok(())
}

async fn resumed(world: &World, installed: bool) -> Result<(), String> {
    let session = world.open(false, Host::default()).await?;
    let last = session.agent.last_compaction().map_err(failed("last"))?;
    if last.is_some() != installed {
        return Err(format!("after a crash the open reports {last:?}"));
    }
    if let Some(last) = last
        && last.usage.reported().input_tokens() != SUMMARY_USAGE.0
    {
        return Err(format!("the stored compaction reports {:?}", last.usage));
    }
    let hung = world.last()?;
    let prompt = session
        .runtime
        .durable_prompt(&session.agent, FLIGHT)
        .await
        .map_err(failed("durable prompt"))?
        .ok_or("the crashed turn's prompt is not stored")?;
    session
        .agent
        .prompt(PromptRequest::new(prompt).request_id(FLIGHT))
        .await
        .map_err(failed("resume"))?
        .result()
        .await
        .map_err(failed("resume"))?;
    let sent = world.last()?;
    if contents(&sent) != contents(&hung) {
        return Err(format!(
            "a resumed turn sent other contents than the one that crashed:\n {}\n {}",
            sent["contents"], hung["contents"]
        ));
    }
    session.close().await
}

async fn stale(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    script.plan(
        &[Answer::Calls(SMALL)]
            .into_iter()
            .chain([Answer::Broken; 64])
            .collect::<Vec<_>>(),
    );
    let (reached, resume) = script.pause();
    let turn = session
        .agent
        .prompt(PromptRequest::new("ASKFLIGHT").request_id(FLIGHT))
        .await
        .map_err(failed(FLIGHT))?;
    reached.wait().await;
    let ticket = session.begin().await?;
    script.asked(1).await;
    let refused = session
        .agent
        .set_harness_model(AntigravityHarness::selection("gemini-4-carbon"))
        .await;
    if refused.is_ok() {
        return Err("a Gemini session changed its model beside a summary".to_owned());
    }
    resume.fire();
    if turn.result().await.is_ok() {
        return Err("the broken turn completed".to_owned());
    }
    script.plan(&[]);
    release.fire();
    receipt_is(&*ticket.receipt().await, "stale", true)?;
    session.close().await?;
    let session = world.open(false, Host::default()).await?;
    session.turn(FLIGHT, "ASKFLIGHT").await?;
    let sent = contents(&world.last()?);
    if holding(&sent, "ASKFIRST") != [0] || !holding(&sent, SUMMARY).is_empty() {
        return Err(format!(
            "a stale summary changed the history: {}",
            Value::from(sent)
        ));
    }
    session.close().await
}

async fn unfinished_refused(session: &Session) -> Result<(), String> {
    match session.agent.begin_compaction(None).await {
        Err(NanocodeError::CompactionRefused(CompactionRefusal::UnfinishedTurn)) => Ok(()),
        Err(error) => Err(format!(
            "a compaction beside an unfinished turn was refused as {error:?}"
        )),
        Ok(_) => Err("a summary was asked for beside an unfinished turn".to_owned()),
    }
}

async fn overtaken(world: &World, earlier: bool) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session
        .agent
        .set_auto_compact_token_limit(Some(TRIGGER))
        .await
        .map_err(failed("trigger"))?;
    let release = script.hold();
    script.plan(match earlier {
        true => &[Answer::Calls(TRIGGER), Answer::Text(TRIGGER)],
        false => &[Answer::Text(TRIGGER)],
    });
    session.turn(FIRST, "ASKFIRST").await?;
    script.plan(&[Answer::Broken; 64]);
    if session.turn(FLIGHT, "ASKFLIGHT").await.is_ok() {
        return Err("the broken turn completed".to_owned());
    }
    let ticket = session
        .agent
        .open_compaction()
        .map_err(failed("open ticket"))?
        .ok_or("no ticket is open")?;
    release.fire();
    let status = if earlier { "failed" } else { "stale" };
    receipt_is(&*ticket.receipt().await, status, true)?;
    unfinished_refused(&session).await?;
    script.plan(&[]);
    session.turn(FLIGHT, "ASKFLIGHT").await?;
    nanocode_platform::sleep(SETTLE).await;
    session.turn(LAST, "ASKLAST").await?;
    let asked = script.asked.read(Vec::len);
    if asked != 2 {
        return Err(format!(
            "after an unfinished turn overtook a summary the session asked for {asked}"
        ));
    }
    let sent = contents(&world.last()?);
    summarized(&sent[..1], &["ASKFIRST", "ASKFLIGHT"], &[])?;
    session.close().await
}

async fn unfinished(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    let ticket = session.begin().await?;
    script.asked(1).await;
    script.plan(
        &[Answer::Calls(SMALL)]
            .into_iter()
            .chain([Answer::Broken; 64])
            .collect::<Vec<_>>(),
    );
    if session.turn(FLIGHT, "ASKFLIGHT").await.is_ok() {
        return Err("the broken turn completed".to_owned());
    }
    let broken = world.last()?;
    script.plan(&[]);
    release.fire();
    receipt_is(&*ticket.receipt().await, "failed", true)?;
    unfinished_refused(&session).await?;
    session.close().await?;
    let session = world.open(false, Host::default()).await?;
    session.turn(FLIGHT, "ASKFLIGHT").await?;
    let sent = world.last()?;
    if contents(&sent) != contents(&broken) {
        return Err(format!(
            "an idle install changed an unfinished turn:\n {}\n {}",
            sent["contents"], broken["contents"]
        ));
    }
    session.close().await
}

async fn unsettled(world: &World, summed: Option<Summed>, ready: bool) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    script
        .summed
        .set(summed.into_iter().chain([Summed::Cut; 64]).collect());
    let release = script.hold();
    let ticket = session.begin().await?;
    script.asked(1).await;
    let (status, reported, exact) = match summed {
        Some(Summed::Empty) => ("failed", true, true),
        Some(Summed::Refused) => ("failed", false, true),
        Some(Summed::Cut) => ("failed", false, false),
        Some(Summed::Text) => ("cancelled", true, true),
        None => ("cancelled", false, false),
    };
    if ready {
        script.plan(&[Answer::Hang]);
        let turn = session
            .agent
            .prompt(PromptRequest::new("ASKCANCEL").request_id(CANCELLED))
            .await
            .map_err(failed(CANCELLED))?;
        script.turns_sent(2).await;
        release.fire();
        nanocode_platform::sleep(SETTLE).await;
        ticket.cancel();
        ticket.receipt().await;
        turn.cancel().await.map_err(failed("cancel"))?;
        drop(turn.result().await);
    } else if summed.is_some() {
        release.fire();
    } else {
        ticket.cancel();
    }
    let receipt = ticket.receipt().await;
    receipt_is(&receipt, status, reported)?;
    if receipt.usage.is_exact() != exact {
        return Err(format!(
            "a {status} summary ({summed:?}) reported {:?}",
            receipt.usage
        ));
    }
    if session
        .agent
        .last_compaction()
        .map_err(failed("last"))?
        .is_some()
    {
        return Err(format!("a {status} summary counts as installed"));
    }
    session.turn(LAST, "ASKLAST").await?;
    let sent = contents(&world.last()?);
    if holding(&sent, "ASKFIRST") != [0] || !holding(&sent, SUMMARY).is_empty() {
        return Err(format!("a {status} summary changed the history"));
    }
    session.close().await
}

async fn thresholds(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session
        .agent
        .set_auto_compact_token_limit(Some(TRIGGER))
        .await
        .map_err(failed("trigger"))?;
    script.plan(&[
        Answer::Calls(TRIGGER),
        Answer::Text(TRIGGER),
        Answer::Text(SMALL),
        Answer::Calls(TRIGGER),
        Answer::Text(TRIGGER),
        Answer::Text(SMALL),
    ]);
    for (index, text) in ["ASKA", "ASKB", "ASKC", "ASKD"].into_iter().enumerate() {
        session.turn(&format!("turn-{index}"), text).await?;
        nanocode_platform::sleep(SETTLE).await;
    }
    let asked = script.asked.read(Vec::len);
    if asked != 2 {
        return Err(format!(
            "two threshold compactions asked for {asked} summaries"
        ));
    }
    let last = session.agent.last_compaction().map_err(failed("last"))?;
    let sent = contents(&world.last()?);
    summarized(&sent[..1], &["ASKA", "ASKB", "ASKC"], &[])?;
    if holding(&sent, "ASKD") != [sent.len() - 1] {
        return Err(format!("the last request holds {}", Value::from(sent)));
    }
    session.close().await?;
    let session = world.open(false, Host::default()).await?;
    if session.agent.last_compaction().map_err(failed("stored"))? != last {
        return Err("the open reports another compaction than the last".to_owned());
    }
    session.close().await
}

async fn failed_once(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session
        .agent
        .set_auto_compact_token_limit(Some(TRIGGER))
        .await
        .map_err(failed("trigger"))?;
    script.summed.set([Summed::Refused].into_iter().collect());
    script.plan(&[Answer::Text(TRIGGER); 3]);
    for (index, text) in ["ASKA", "ASKB", "ASKC"].into_iter().enumerate() {
        session.turn(&format!("turn-{index}"), text).await?;
        nanocode_platform::sleep(SETTLE).await;
    }
    let asked = script.asked.read(Vec::len);
    if asked != 1 {
        return Err(format!(
            "one unchanged history was summarized {asked} times"
        ));
    }
    session.close().await
}

async fn closed(world: &World, dropped: bool) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    let ticket = session.begin().await?;
    script.asked(1).await;
    match dropped {
        true => {
            session.kept().await?;
            drop(session);
            nanocode_platform::sleep(SETTLE).await;
        }
        false => session.close().await?,
    }
    release.fire();
    receipt_is(&*ticket.receipt().await, "cancelled", false)?;
    let session = world.open(false, Host::default()).await?;
    session.turn(LAST, "ASKLAST").await?;
    let sent = contents(&world.last()?);
    if holding(&sent, "ASKFIRST") != [0] || !holding(&sent, SUMMARY).is_empty() {
        return Err("a summary of a closed session changed its history".to_owned());
    }
    session.close().await
}

async fn lost_write(world: &World, fault: Fault) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    let ticket = session.begin().await?;
    script.asked(1).await;
    session.kept().await?;
    world.memory.fault_next(fault);
    release.fire();
    let receipt = ticket.receipt().await;
    let installed = receipt.installed().is_some();
    if installed != (fault == Fault::After) {
        return Err(format!(
            "an install that lost its write {fault:?} settled as {}",
            receipt.status()
        ));
    }
    let session = match session.agent.is_stopped() {
        true => {
            drop(session);
            world.open(false, Host::default()).await?
        }
        false => session,
    };
    session.turn(LAST, "ASKLAST").await?;
    let live = contents(&world.last()?);
    let last = session.agent.last_compaction().map_err(failed("last"))?;
    session.close().await?;
    let session = world.open(false, Host::default()).await?;
    let stored = session.agent.last_compaction().map_err(failed("stored"))?;
    session.turn("turn-stored", "ASKSTORED").await?;
    let sent = contents(&world.last()?);
    if stored != last || last.is_some() != installed || !sent.starts_with(&live) {
        return Err(format!(
            "an install {} after losing its write {fault:?}, then live {last:?} {}, stored {stored:?} {}",
            receipt.status(),
            Value::from(live),
            Value::from(sent),
        ));
    }
    let ticket = session.begin().await?;
    receipt_is(&*ticket.receipt().await, "installed", true)?;
    session.turn("turn-listed", "ASKLISTED").await?;
    let sent = contents(&world.last()?);
    summarized(&sent[..1], &["ASKFIRST", "ASKLAST", "ASKSTORED"], &[])?;
    session.close().await
}

async fn unresolved(world: &World, landed: bool) -> Result<(), String> {
    let losing = Arc::new(losing::Losing::default());
    let world = World {
        media: Media {
            kv: world.media.kv.clone(),
            gates: Arc::clone(&losing) as _,
        },
        memory: Arc::clone(&world.memory),
        store: world.store,
        host: world.host,
        script: Arc::clone(&world.script),
    };
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    let ticket = session.begin().await?;
    script.asked(1).await;
    session.kept().await?;
    losing.lose_next(landed);
    release.fire();
    receipt_is(&*ticket.receipt().await, "unresolved", true)?;
    if !session.agent.is_stopped() {
        return Err("a session kept its driver after an unresolved install".to_owned());
    }
    drop(session);
    let session = world.open(false, Host::default()).await?;
    let installed = session.agent.last_compaction().map_err(failed("last"))?;
    session.turn(LAST, "ASKLAST").await?;
    let sent = contents(&world.last()?);
    let summaries = holding(&sent, SUMMARY).len();
    if installed.is_some() != landed || summaries != usize::from(landed) {
        return Err(format!(
            "an unresolved install that landed={landed} reopened as {installed:?} with {summaries} summaries"
        ));
    }
    session.close().await
}

async fn listed_once(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    let ticket = session.begin().await?;
    script.asked(1).await;
    session.turn("turn-one", "ASKONE").await?;
    release.fire();
    receipt_is(&*ticket.receipt().await, "installed", true)?;
    session.close().await?;
    let session = world.open(false, Host::default()).await?;
    let ticket = session.begin().await?;
    receipt_is(&*ticket.receipt().await, "installed", true)?;
    session.turn(LAST, "ASKLAST").await?;
    let sent = contents(&world.last()?);
    summarized(&sent[..1], &["ASKFIRST", "ASKONE"], &[])?;
    session.close().await
}

async fn installed_input(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    for text in [Some("ASKONE"), None] {
        let release = script.hold();
        let ticket = session.begin().await?;
        script.asked(1).await;
        if let Some(text) = text {
            session.turn("turn-one", text).await?;
        }
        release.fire();
        let receipt = ticket.receipt().await;
        receipt_is(&receipt, "installed", true)?;
        let installed = receipt.installed().map(|installed| installed.input_tokens);
        let budget = session
            .agent
            .context_budget()
            .await
            .map_err(failed("budget"))?
            .estimated_input;
        if installed != Some(budget) {
            return Err(format!(
                "a session holds {budget} tokens after an install of {installed:?}"
            ));
        }
    }
    session.close().await
}

async fn refused_request(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    script.hold();
    let ticket = session.begin().await?;
    script.asked(1).await;
    script.held.set(None);
    script.plan(&[Answer::TooLarge, Answer::Text(SMALL)]);
    session.turn(FLIGHT, "ASKFLIGHT").await?;
    let receipt = ticket.receipt().await;
    receipt_is(&receipt, "cancelled", false)?;
    let asked = script.asked.read(Vec::len);
    if asked != 2 || receipt.usage.is_exact() {
        return Err(format!(
            "a refused request led to {} overflow summaries beside {:?}",
            asked - 1,
            receipt.usage
        ));
    }
    let sent = contents(&world.last()?);
    summarized(&sent, &["ASKFIRST", "ASKFLIGHT"], &[])?;
    session.close().await
}

async fn preempted_retry(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    script.plan(&[Answer::TooLarge, Answer::Held(SMALL), Answer::TooLarge]);
    let (retry, _resume) = script.pause();
    let turn = session.prompt(FLIGHT, "ASKFLIGHT").await?;
    retry.wait().await;
    turn.steer_with_priority(
        "steer-now".to_owned(),
        Prompt::new(STEER),
        SteerPriority::Now,
    )
    .await
    .map_err(failed("steer"))?;
    let result = crate::mocks::drain_turn_usage(turn, "exceeds the maximum number of tokens").await;
    let summaries = script.asked.read(Vec::len);
    let sent = contents(&world.last()?);
    session.close().await?;
    if summaries != 1 || result != Err("too large") || holding(&sent, STEER).len() != 1 {
        return Err(format!(
            "preempted retry: {summaries} summaries, result {result:?}, request {sent:?}"
        ));
    }
    Ok(())
}

async fn overflow_after_install(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let ticket = session.begin().await?;
    receipt_is(&*ticket.receipt().await, "installed", true)?;
    session.turn("turn-one", "ASKONE").await?;
    let last = session.agent.last_compaction().map_err(failed("last"))?;
    script.plan(&[Answer::TooLarge, Answer::Text(SMALL)]);
    session.turn(FLIGHT, "ASKFLIGHT").await?;
    let live = contents(&world.last()?);
    let kept = session.agent.last_compaction().map_err(failed("last"))?;
    session.close().await?;
    let session = world.open(false, Host::default()).await?;
    let stored = session.agent.last_compaction().map_err(failed("stored"))?;
    if last.is_none() || kept.is_none() || kept == last || stored != kept {
        return Err(format!(
            "an overflow ticket after the install {last:?} left {kept:?} live and {stored:?} stored"
        ));
    }
    session.turn(LAST, "ASKLAST").await?;
    if !contents(&world.last()?).starts_with(&live) {
        return Err("a reopen after an overflow ticket changed the history".to_owned());
    }
    session.close().await
}

async fn over_window(world: &World) -> Result<(), String> {
    let script = &world.script;
    let host = Host {
        window: Some(TINY_WINDOW),
        ..Host::default()
    };
    let session = world.open(true, host).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    script.plan(&[Answer::Calls(SMALL); ROUNDS]);
    session.turn(FLIGHT, "ASKFLIGHT").await?;
    let (requests, paid) = (script.turns.read(Vec::len), script.asked.read(Vec::len));
    if requests <= ROUNDS || paid == 0 || paid > requests {
        return Err(format!(
            "{requests} requests over the window paid for {paid} summaries"
        ));
    }
    session.close().await
}

async fn other_login(world: &World) -> Result<(), String> {
    let on = |login| Host {
        login: Some(login),
        ..Host::default()
    };
    let session = world.open(true, on("first")).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    session.close().await?;
    let opened = world.script.signed.read(Vec::len);
    let session = world.open(false, on("second")).await?;
    let ticket = session.begin().await?;
    receipt_is(&*ticket.receipt().await, "installed", true)?;
    session.turn(LAST, "ASKLAST").await?;
    let signed = world.script.signed.get();
    let [(true, summary), (false, turn)] = &signed[opened..] else {
        return Err(format!("after the reopen the session sent {signed:?}"));
    };
    if summary != turn || summary.matches("second").count() != 2 || summary.contains("first") {
        return Err(format!(
            "the first summary on another login is signed {summary}, the next turn {turn}"
        ));
    }
    session.close().await
}

async fn install_inside(world: &World, session: Session, prompt: Prompt) -> Result<(), String> {
    let script = &world.script;
    script.plan(&[
        Answer::Calls(SMALL),
        Answer::Calls(SMALL),
        Answer::Text(SMALL),
    ]);
    let (reached, resume) = script.pause();
    let turn = session
        .agent
        .prompt(PromptRequest::new(prompt).request_id(FLIGHT))
        .await
        .map_err(failed(FLIGHT))?;
    reached.wait().await;
    let ticket = session.begin().await?;
    nanocode_platform::sleep(SETTLE).await;
    resume.fire();
    turn.result().await.map_err(failed(FLIGHT))?;
    receipt_is(&*ticket.receipt().await, "installed", true)?;
    session.turn("turn-one", "ASKONE").await?;
    session.close().await?;
    if let Ok(dropped) = world.rewind(FLIGHT).await {
        return Err(format!(
            "a rewind to a turn whose prompt is in the summary dropped {dropped:?}"
        ));
    }
    let dropped = world.rewind("turn-one").await?;
    if dropped != ["turn-one"] {
        return Err(format!("a rewind to the later turn dropped {dropped:?}"));
    }
    let session = world.open(false, Host::default()).await?;
    session.turn("turn-rewound", "ASKREWOUND").await?;
    let sent = contents(&world.last()?);
    if holding(&sent, SUMMARY) != [0]
        || holding(&sent, "ASKFLIGHT") != [0]
        || !holding(&sent, "ASKONE").is_empty()
        || holding(&sent, "ASKREWOUND") != [sent.len() - 1]
    {
        return Err(format!(
            "after the rewind the session sent {}",
            Value::from(sent)
        ));
    }
    session.close().await
}

async fn first_turn(world: &World) -> Result<(), String> {
    let session = world.open(true, Host::default()).await?;
    install_inside(world, session, Prompt::new("ASKFLIGHT")).await
}

async fn crash_inside(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    script.plan(&[Answer::Calls(SMALL), Answer::Hang]);
    let _turn = session.prompt(FLIGHT, "ASKFLIGHT").await?;
    script.turns_sent(3).await;
    session.kept().await
}

async fn resumed_turn(world: &World) -> Result<(), String> {
    let session = world.open(false, Host::default()).await?;
    let prompt = session
        .runtime
        .durable_prompt(&session.agent, FLIGHT)
        .await
        .map_err(failed("durable prompt"))?
        .ok_or("the crashed turn's prompt is not stored")?;
    install_inside(world, session, prompt).await
}

async fn crash_in_overflow(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    script.hold();
    script.plan(&[Answer::TooLarge]);
    let _turn = session.prompt(FLIGHT, "ASKFLIGHT").await?;
    script.asked(1).await;
    session.kept().await
}

async fn resumed_overflow(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(false, Host::default()).await?;
    let last = session.agent.last_compaction().map_err(failed("last"))?;
    if last.is_some() {
        return Err(format!(
            "after a crash in the summary the open reports {last:?}"
        ));
    }
    let prompt = session
        .runtime
        .durable_prompt(&session.agent, FLIGHT)
        .await
        .map_err(failed("durable prompt"))?
        .ok_or("the crashed turn's prompt is not stored")?;
    session
        .agent
        .prompt(PromptRequest::new(prompt).request_id(FLIGHT))
        .await
        .map_err(failed("resume"))?
        .result()
        .await
        .map_err(failed("resume"))?;
    if script.asked.read(Vec::len) != 2 {
        return Err("the resumed turn did not summarize its refused request once".to_owned());
    }
    summarized(&contents(&world.last()?), &["ASKFIRST", "ASKFLIGHT"], &[])?;
    session.close().await
}

async fn refused_fork(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let (fork, events) = session
        .agent
        .fork(nanocode::ForkRequest::latest().transient())
        .await
        .map_err(failed("fork"))?;
    drop(events);
    script.plan(&[Answer::TooLarge]);
    let asked = fork
        .prompt(PromptRequest::new("ASKFORK").request_id("turn-fork"))
        .await
        .map_err(failed("turn-fork"))?
        .result()
        .await;
    match asked {
        Err(error) if error.to_string().contains("input token count exceeds") => {}
        asked => {
            return Err(format!(
                "a transient fork's refused request ended {:?}",
                asked.map(|done| done.final_message)
            ));
        }
    }
    if script.asked.read(Vec::len) != 0 {
        return Err("a transient fork asked for a summary".to_owned());
    }
    fork.shutdown().await.map_err(failed("shutdown fork"))?;
    session.close().await
}

async fn full_window(world: &World) -> Result<(), String> {
    let script = &world.script;
    let host = Host {
        window: Some(WINDOW),
        ..Host::default()
    };
    let session = world.open(true, host).await?;
    session
        .agent
        .set_auto_compact_token_limit(Some(TRIGGER))
        .await
        .map_err(failed("trigger"))?;
    let release = script.hold();
    script.plan(&[Answer::Calls(WINDOW + 1), Answer::Text(SMALL)]);
    let turn = session.turn(FIRST, "ASKFIRST");
    let watched = async {
        script.asked(1).await;
        let ticket = session
            .agent
            .open_compaction()
            .map_err(failed("open ticket"))?
            .ok_or("no ticket is open")?;
        nanocode_platform::sleep(SETTLE).await;
        let sent = script.turns.read(Vec::len);
        release.fire();
        Ok::<_, String>((sent, ticket.receipt().await))
    };
    let (turn, watched) = nanocode_sync::join!(turn, watched);
    turn?;
    let (sent, receipt) = watched?;
    receipt_is(&receipt, "installed", true)?;
    if sent != 1 || receipt.waited_ms == 0 {
        return Err(format!(
            "a request over the window was sent before its summary: {sent} requests, {} ms waited",
            receipt.waited_ms
        ));
    }
    extends(
        &script.turns.get()[0],
        script
            .asked
            .get()
            .first()
            .ok_or("no summary was asked for")?,
    )?;
    summarized(&contents(&world.last()?), &["ASKFIRST"], &[])?;
    session.close().await
}

async fn full_request(world: &World, automatic: bool) -> Result<(), String> {
    let script = &world.script;
    let host = Host {
        window: Some(WINDOW),
        auto_compact: (!automatic).then_some(false),
        ..Host::default()
    };
    let session = world.open(true, host).await?;
    if automatic {
        session
            .agent
            .set_auto_compact_token_limit(Some(TRIGGER))
            .await
            .map_err(failed("trigger"))?;
    }
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    let ticket = session.begin().await?;
    script.asked(1).await;
    script.plan(&[Answer::Calls(WINDOW - 1), Answer::Text(SMALL)]);
    let turn = session.turn(FLIGHT, "ASKFLIGHT");
    let watched = async {
        script.turns_sent(2).await;
        nanocode_platform::sleep(SETTLE).await;
        let sent = script.turns.read(Vec::len);
        release.fire();
        (sent, ticket.receipt().await)
    };
    let (turn, (sent, receipt)) = nanocode_sync::join!(turn, watched);
    turn?;
    receipt_is(&receipt, "installed", true)?;
    let asked = script.asked.read(Vec::len);
    if sent != 2 || asked != 1 || receipt.waited_ms == 0 {
        return Err(format!(
            "a request that outgrew the window by its tool results went out before its summary: \
             {sent} requests, {asked} summaries, {} ms waited",
            receipt.waited_ms
        ));
    }
    let last = contents(&world.last()?);
    summarized(&last[..1], &["ASKFIRST"], &[])?;
    if last.len() != 4 || holding(&last, "ASKFLIGHT") != [1] {
        return Err(format!(
            "after the wait the turn sent {}",
            Value::from(last)
        ));
    }
    session.close().await
}

async fn split_content(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    script.plan(&[Answer::Hang, Answer::Calls(SMALL), Answer::Text(SMALL)]);
    let (reached, resume) = script.pause();
    let turn = session
        .agent
        .prompt(PromptRequest::new("ASKFLIGHT").request_id(FLIGHT))
        .await
        .map_err(failed(FLIGHT))?;
    script.turns_sent(2).await;
    let ticket = session.begin().await?;
    script.asked(1).await;
    turn.steer_with_priority(
        "steer-now".to_owned(),
        Prompt::new(STEER),
        SteerPriority::Now,
    )
    .await
    .map_err(failed("steer"))?;
    reached.wait().await;
    let whole = contents(&world.last()?);
    release.fire();
    nanocode_platform::sleep(SETTLE).await;
    resume.fire();
    turn.result().await.map_err(failed(FLIGHT))?;
    receipt_is(&*ticket.receipt().await, "installed", true)?;
    let sent = contents(&world.last()?);
    if holding(&whole, STEER) != [2] || holding(&whole, "ASKFLIGHT") != [2] {
        return Err("the steer did not join the open prompt".to_owned());
    }
    summarized(&sent[..1], &["ASKFIRST", "ASKFLIGHT"], &[])?;
    if holding(&sent, STEER) != [1] || holding(&sent, "ASKFLIGHT") != [0] {
        return Err(format!(
            "the steer is not once after the cut: {}",
            Value::from(sent)
        ));
    }
    session.close().await
}

async fn other_writers(world: &World, note: bool) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    let ticket = session.begin().await?;
    script.asked(1).await;
    let written = async {
        match note {
            true => session
                .agent
                .append_developer_message(NOTE)
                .await
                .map(drop)
                .map_err(failed("note")),
            false => session.turn(FLIGHT, "ASKFLIGHT").await.map(drop),
        }
    };
    let freed = async {
        if !note {
            script.turns_sent(2).await;
        }
        release.fire();
        ticket.receipt().await
    };
    let (written, receipt) = nanocode_sync::join!(written, freed);
    written?;
    receipt_is(&receipt, "installed", true)?;
    let mark = if note { NOTE } else { "ASKFLIGHT" };
    session.turn("turn-live", "ASKLIVE").await?;
    let live = contents(&world.last()?);
    session.close().await?;
    let session = world.open(false, Host::default()).await?;
    session.turn(LAST, "ASKLAST").await?;
    let stored = contents(&world.last()?);
    session.close().await?;
    if holding(&live, mark) != [1] || !stored.starts_with(&live) {
        return Err(format!(
            "a write beside an idle install left {mark:?} at {:?} live and {:?} stored",
            holding(&live, mark),
            holding(&stored, mark)
        ));
    }
    let open: Vec<String> = world
        .replay()
        .await?
        .prompt_turns()
        .into_iter()
        .filter(|turn| !turn.finished)
        .map(|turn| turn.request_id)
        .collect();
    if !open.is_empty() {
        return Err(format!(
            "an idle install left turns {open:?} without an end"
        ));
    }
    Ok(())
}

fn kept_order(whole: &[Value]) -> Result<(), String> {
    for (at, text) in [(1, "ASKONE"), (3, "ASKFLIGHT"), (5, "ASKLAST")] {
        if holding(whole, text) != [at] {
            return Err(format!(
                "a prompt beside an install left {}",
                Value::from(whole)
            ));
        }
    }
    Ok(())
}

async fn early_prompt(world: &World, polls: u64) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    let ticket = session.begin().await?;
    script.asked(1).await;
    session.turn("turn-one", "ASKONE").await?;
    let agent = session.agent.clone();
    let mut prompt = Box::pin(async move {
        agent
            .prompt(PromptRequest::new("ASKFLIGHT").request_id(FLIGHT))
            .await
    });
    let mut started = None;
    for _ in 0..polls {
        started = nanocode_sync::FutureExt::now_or_never(&mut prompt);
        if started.is_some() {
            break;
        }
        nanocode_platform::sleep(POLL).await;
    }
    release.fire();
    nanocode_platform::sleep(SETTLE).await;
    let turn = match started {
        Some(turn) => turn,
        None => prompt.await,
    }
    .map_err(failed(FLIGHT))?;
    turn.result().await.map_err(failed(FLIGHT))?;
    receipt_is(&*ticket.receipt().await, "installed", true)?;
    session.turn(LAST, "ASKLAST").await?;
    session.close().await?;
    let whole = contents(&world.last()?);
    kept_order(&whole)?;
    if world.store == Store::Kv {
        return Ok(());
    }
    let listed: Vec<(String, bool)> = world
        .replay()
        .await?
        .prompt_turns()
        .into_iter()
        .map(|turn| (turn.request_id, turn.finished))
        .collect();
    let want = ["turn-one", FLIGHT, LAST].map(|id| (id.to_owned(), true));
    if listed != want {
        return Err(format!("the log lists turns {listed:?}, not {want:?}"));
    }
    if world.rewind(FLIGHT).await? != [FLIGHT, LAST] {
        return Err("a rewind before the early prompt dropped other turns".to_owned());
    }
    let session = world.open(false, Host::default()).await?;
    session.turn("turn-rewound", "ASKREWOUND").await?;
    session.close().await?;
    let sent = contents(&world.last()?);
    if holding(&sent, "ASKONE") != [1]
        || !holding(&sent, "ASKFLIGHT").is_empty()
        || !whole.starts_with(&sent[..sent.len() - 1])
    {
        return Err(format!(
            "after the rewind a turn sent {}",
            Value::from(sent)
        ));
    }
    Ok(())
}

async fn queued_prompt(world: &World) -> Result<(), String> {
    let script = &world.script;
    let session = world.open(true, Host::default()).await?;
    session.turn(FIRST, "ASKFIRST").await?;
    let release = script.hold();
    let ticket = session.begin().await?;
    script.asked(1).await;
    script.plan(&[Answer::Held(SMALL)]);
    let (reached, resume) = script.pause();
    let mut turns = Vec::new();
    turns.push(session.prompt("turn-one", "ASKONE").await?);
    reached.wait().await;
    release.fire();
    nanocode_platform::sleep(SETTLE).await;
    turns.push(session.prompt(FLIGHT, "ASKFLIGHT").await?);
    resume.fire();
    for turn in turns {
        turn.result().await.map_err(failed("queued"))?;
    }
    receipt_is(&*ticket.receipt().await, "installed", true)?;
    session.turn(LAST, "ASKLAST").await?;
    session.close().await?;
    kept_order(&contents(&world.last()?))
}

async fn stored_template(world: &World, changed: Host, rendered: bool) -> Result<(), String> {
    let first = Host {
        instructions: Some("RULEONE be brief"),
        clearing: Some((1, 1)),
        ..Host::default()
    };
    let session = world.open(true, first).await?;
    world.script.plan(&[
        Answer::Calls(SMALL),
        Answer::Calls(SMALL),
        Answer::Text(SMALL),
    ]);
    session.turn(FIRST, "ASKFIRST").await?;
    session.close().await?;
    let sent = world.last()?;
    let session = world.open(false, changed).await?;
    if rendered {
        crate::hosttext::Host::of(&session.agent, "RULERENDERED be exact")?;
    }
    let ticket = session.begin().await?;
    receipt_is(&*ticket.receipt().await, "installed", true)?;
    let asked = world
        .script
        .asked
        .get()
        .last()
        .cloned()
        .ok_or("no summary was asked for")?;
    extends(&sent, &asked)?;
    let opened = changed.instructions.unwrap_or_default();
    let installed = match rendered {
        true => "RULERENDERED be exact",
        false => opened,
    };
    session.turn(LAST, "ASKLAST").await?;
    let live = world.last()?;
    let ticket = session.begin().await?;
    receipt_is(&*ticket.receipt().await, "installed", true)?;
    session.turn("turn-again", "ASKAGAIN").await?;
    let last = session.agent.last_compaction().map_err(failed("last"))?;
    session.close().await?;
    let again = world.last()?;
    let session = world.open(false, first).await?;
    let stored = session.agent.last_compaction().map_err(failed("stored"))?;
    if last.is_none() || stored != last {
        return Err(format!(
            "a reopen under other settings reports {stored:?} as its last compaction, not {last:?}"
        ));
    }
    session.close().await?;
    let session = world.open(false, changed).await?;
    session.turn("turn-reopened", "ASKREOPENED").await?;
    session.close().await?;
    let stored = world.last()?;
    for (sent, notices) in [(&live, 0), (&again, 0), (&stored, usize::from(rendered))] {
        if !sent["systemInstruction"].to_string().contains(installed) {
            return Err(format!(
                "after an install the instructions are not {installed:?}"
            ));
        }
        let carried = holding(&contents(sent), nanocode_agent_core::INSTRUCTIONS_CHANGED).len();
        if carried != notices {
            return Err(format!(
                "after an install of {installed:?} over {opened:?} a turn carries {carried} notices, not {notices}"
            ));
        }
    }
    Ok(())
}

struct Runs {
    seed: u64,
    calls: u64,
    epochs: u64,
    wrong: Vec<String>,
}

impl Runs {
    fn world(&self, clock: &Arc<Clock>, store: Store) -> World {
        let memory = Arc::new(MemoryGates::new());
        World {
            media: Media {
                gates: Arc::clone(&memory) as _,
                ..media(self.seed, clock)
            },
            memory,
            store,
            host: Host::default(),
            script: Arc::new(Script::default()),
        }
    }

    fn step<T>(
        &mut self,
        clock: &Arc<Clock>,
        label: &str,
        work: impl Future<Output = Result<T, String>>,
    ) -> Option<T> {
        self.epochs += 1;
        match epoch(
            self.seed,
            clock,
            &format!("antigravity prepared {label}"),
            work,
        ) {
            (Ended::Finished, Some(Ok(value))) => Some(value),
            (Ended::Finished, Some(Err(error))) => {
                self.wrong
                    .push(format!("antigravity_prepared {label}: {error}"));
                None
            }
            (ended, _) => {
                self.wrong
                    .push(format!("antigravity_prepared {label}: ended {ended:?}"));
                None
            }
        }
    }

    fn done(&mut self, world: &World) {
        self.calls += world.script.calls.load(Ordering::Acquire);
    }

    fn tail(&mut self, store: Store, tail: Tail, pick: u64) {
        let label = format!("{store:?} {tail:?}");
        let mut ran = Vec::new();
        for compacts in [false, true] {
            let clock = Clock::new();
            crate::host::enter(self.seed, &clock);
            let world = self.world(&clock, store);
            let usage = self.step(&clock, &label, tail_run(&world, tail, compacts));
            self.done(&world);
            let Some(usage) = usage else {
                return;
            };
            ran.push((world, usage, clock));
        }
        let (plain, prepared) = (&ran[0], &ran[1]);
        if plain.1 != prepared.1 {
            self.wrong.push(format!(
                "antigravity_prepared {label}: a turn's usage changed from {:?} to {:?}",
                plain.1, prepared.1
            ));
        }
        let bodies = plain.0.script.turns.get();
        if let Err(error) = tail_check(
            tail,
            &bodies,
            &prepared.0.script.turns.get(),
            &prepared.0.script.asked.get(),
        ) {
            self.wrong
                .push(format!("antigravity_prepared {label}: {error}"));
            return;
        }
        if store == Store::GateLog {
            crate::host::enter(self.seed, &prepared.2);
            let label = format!("{label} rewind");
            self.step(
                &prepared.2,
                &label,
                rewind_check(&prepared.0, tail, &bodies, pick),
            );
        }
    }

    fn alone(
        &mut self,
        label: &str,
        store: Store,
        work: impl AsyncFnOnce(&World) -> Result<(), String>,
    ) {
        let clock = Clock::new();
        crate::host::enter(self.seed, &clock);
        let world = self.world(&clock, store);
        self.step(&clock, &format!("{label} {store:?}"), work(&world));
        self.done(&world);
    }

    fn resumed_install(&mut self) {
        let clock = Clock::new();
        crate::host::enter(self.seed, &clock);
        let world = self.world(&clock, Store::GateLog);
        if self
            .step(&clock, "crash in a turn", crash_inside(&world))
            .is_some()
        {
            self.step(&clock, "install in a resumed turn", resumed_turn(&world));
        }
        self.done(&world);
    }

    fn crash_overflow(&mut self, store: Store) {
        let clock = Clock::new();
        crate::host::enter(self.seed, &clock);
        let world = self.world(&clock, store);
        let label = format!("crash in an overflow summary {store:?}");
        if self
            .step(&clock, &label, crash_in_overflow(&world))
            .is_some()
        {
            world.script.plan(&[Answer::TooLarge, Answer::Text(SMALL)]);
            world.script.held.set(None);
            self.step(
                &clock,
                &format!("{label} resumed"),
                resumed_overflow(&world),
            );
        }
        self.done(&world);
    }

    fn crash(&mut self, store: Store, installed: bool) {
        let clock = Clock::new();
        crate::host::enter(self.seed, &clock);
        let world = self.world(&clock, store);
        let label = format!("crash {store:?} installed={installed}");
        let ran = match installed {
            true => self.step(&clock, &label, crash_between(&world)),
            false => self.step(&clock, &label, crash_before(&world)),
        };
        if ran.is_some() {
            world.script.plan(&[]);
            world.script.held.set(None);
            self.step(
                &clock,
                &format!("{label} resumed"),
                resumed(&world, installed),
            );
        }
        self.done(&world);
    }
}

pub(crate) async fn golden_tail(gates: SharedGates, clock: &Arc<Clock>) -> Result<(), String> {
    let world = World {
        media: Media {
            gates,
            ..media(0, clock)
        },
        memory: Arc::default(),
        store: Store::GateLog,
        host: Host {
            instructions: Some("Answer briefly."),
            exact: true,
            ..Host::default()
        },
        script: Arc::new(Script::default()),
    };
    let tail = Tail {
        completed: 1,
        cancelled: true,
        reopened: false,
    };
    tail_run(&world, tail, true).await.map(drop)
}

pub(crate) async fn golden_reading(
    gates: SharedGates,
    clock: &Arc<Clock>,
) -> Result<String, String> {
    let media = Media {
        gates,
        ..media(0, clock)
    };
    let (_, facts) = media.open(Store::GateLog).await?;
    let log = facts
        .ok_or("a gate store serves no facts")?
        .scoped(SESSION, true);
    let replay = log
        .replay()
        .await
        .map_err(|error| format!("replay: {error}"))?;
    let fold = nanocode_durability_core::fold_facts::<AntigravityFold>(&*log)
        .await
        .map_err(|error| format!("fold: {error}"))?;
    let state = serde_json::to_value(fold.state()).map_err(|error| error.to_string())?;
    let mut lines = vec![format!("installed {}", state["installed"])];
    for turn in replay.prompt_turns() {
        lines.push(format!(
            "turn {} finished={}",
            turn.request_id, turn.finished
        ));
    }
    for request in state["requests"].as_array().into_iter().flatten() {
        lines.push(format!("request {request}"));
    }
    for content in state["contents"].as_array().into_iter().flatten() {
        lines.push(format!("content {content}"));
    }
    Ok(lines.join("\n") + "\n")
}

pub(super) fn simulate(seed: u64) -> (u64, u64, Vec<String>) {
    let mut rng = Rng::derive(seed, "antigravity prepared");
    let mut runs = Runs {
        seed,
        calls: 0,
        epochs: 0,
        wrong: Vec::new(),
    };
    for completed in 0..=LATER.len() {
        let tail = Tail {
            completed,
            cancelled: rng.below(2) == 0,
            reopened: rng.below(2) == 0,
        };
        runs.tail(Store::GateLog, tail, rng.below(16));
    }
    let tail = Tail {
        completed: 1,
        cancelled: true,
        reopened: true,
    };
    runs.tail(Store::Kv, tail, 0);
    runs.tail(Store::GateLog, tail, rng.below(16));
    runs.crash(Store::GateLog, false);
    runs.crash(Store::GateLog, true);
    runs.crash(Store::Kv, true);
    runs.crash_overflow(Store::GateLog);
    runs.crash_overflow(Store::Kv);
    runs.resumed_install();
    runs.alone("install in the first turn", Store::GateLog, first_turn);
    runs.alone("over the window", Store::GateLog, over_window);
    runs.alone("preempted retry", Store::GateLog, preempted_retry);
    runs.alone("other login", Store::GateLog, other_login);
    runs.alone("stale", Store::GateLog, stale);
    for store in [Store::GateLog, Store::Kv] {
        runs.alone("unfinished", store, unfinished);
        for earlier in [false, true] {
            runs.alone(
                &format!("overtaken earlier={earlier}"),
                store,
                async |world: &World| overtaken(world, earlier).await,
            );
        }
        runs.alone("overflow after an install", store, overflow_after_install);
    }
    for (summed, ready) in [
        (None, false),
        (Some(Summed::Text), true),
        (Some(Summed::Empty), false),
        (Some(Summed::Refused), false),
        (Some(Summed::Cut), false),
    ] {
        runs.alone(
            &format!("unsettled {summed:?}"),
            Store::GateLog,
            async |world: &World| unsettled(world, summed, ready).await,
        );
    }
    for store in [Store::GateLog, Store::Kv] {
        runs.alone("thresholds", store, thresholds);
    }
    runs.alone("failed once", Store::GateLog, failed_once);
    for dropped in [false, true] {
        runs.alone(
            &format!("closed dropped={dropped}"),
            Store::GateLog,
            async |world: &World| closed(world, dropped).await,
        );
    }
    for fault in [Fault::Before, Fault::After] {
        runs.alone(
            &format!("lost write {fault:?}"),
            Store::GateLog,
            async |world: &World| lost_write(world, fault).await,
        );
    }
    for landed in [false, true] {
        runs.alone(
            &format!("unresolved landed={landed}"),
            Store::GateLog,
            async |world: &World| unresolved(world, landed).await,
        );
    }
    runs.alone("listed once", Store::GateLog, listed_once);
    runs.alone("refused request", Store::GateLog, refused_request);
    runs.alone("refused fork", Store::GateLog, refused_fork);
    runs.alone("installed input", Store::GateLog, installed_input);
    runs.alone("full window", Store::GateLog, full_window);
    for automatic in [false, true] {
        runs.alone(
            &format!("full request automatic={automatic}"),
            Store::GateLog,
            async |world: &World| full_request(world, automatic).await,
        );
    }
    for store in [Store::GateLog, Store::Kv] {
        runs.alone("queued prompt", store, queued_prompt);
    }
    runs.alone("split content", Store::GateLog, split_content);
    for note in [false, true] {
        runs.alone(
            &format!("other writers note={note}"),
            Store::GateLog,
            async |world: &World| other_writers(world, note).await,
        );
    }
    for polls in 0..EARLY_POLLS {
        for store in [Store::GateLog, Store::Kv] {
            runs.alone(
                &format!("early prompt polls={polls}"),
                store,
                async |world: &World| early_prompt(world, polls).await,
            );
        }
    }
    let same = Host {
        instructions: Some("RULEONE be brief"),
        clearing: Some((1, 1)),
        ..Host::default()
    };
    for (label, changed) in [
        (
            "instructions",
            Host {
                instructions: Some("RULETWO be long"),
                ..same
            },
        ),
        (
            "tools",
            Host {
                extra_tool: true,
                ..same
            },
        ),
        (
            "clearing",
            Host {
                clearing: None,
                ..same
            },
        ),
    ] {
        for (settings, rendered) in [(false, true), (true, true), (false, false)] {
            runs.alone(
                &format!("template {label} settings={settings} rendered={rendered}"),
                Store::GateLog,
                async |world: &World| {
                    stored_template(
                        world,
                        Host {
                            settings,
                            ..changed
                        },
                        rendered,
                    )
                    .await
                },
            );
        }
    }
    (runs.calls, runs.epochs, runs.wrong)
}
