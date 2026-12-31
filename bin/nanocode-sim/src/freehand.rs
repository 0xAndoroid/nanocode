use std::{
    cell::Cell, future::Future, ops::Range, path::PathBuf, pin::Pin, process::ExitCode, rc::Rc,
    sync::Arc, time::Duration,
};

use nanocode::freehand::{
    AnthropicEndpoint, Freehand, FreehandBuilder, FreehandExtract, FreehandFold, FreehandHarness,
    HAND_TOOLS, OpenAiEndpoint, SpendCapReached, UsdAmount, host_tools,
};
use nanocode_agent_core::{NanocodeError, PromptRequest};
use nanocode_backend_freehand::sim::{Mutation as Rule, mutate};
use nanocode_durability::facts::{FactLogs, fold_facts};
use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, GateStateStore, Policy, SharedGates, Window};
use nanocode_http::{
    StatusCode,
    header::HeaderMap,
    layer::{BoxFuture, Error as HttpError, Request, Response, Sender},
};
use nanocode_process_contracts::{
    ExecCommand, ExecCommandResult, ProcessFuture, ShellExecutor, WriteStdin,
};
use nanocode_shell::{
    Commands, FileSystem, HostInfo, Identity, Limits, Machine, MemFs, NoCommands,
};
use nanocode_sync::future::{Either, select};
use nanocode_sync::{Atom, Signal, block_on};
use nanocode_workspace::{Config, Workspace};
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Executor, Task},
    host,
    rng::{FNV_OFFSET, Rng, fnv},
};

const ROOT: &str = "/w";
const SESSION: &str = "freehand-session";
const RUN_NS: u64 = 600_000_000_000;
const NANO_USD_PER_CENT: u64 = 10_000_000;
const STEPS_MAX: u64 = 40;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FreehandMutation {
    #[default]
    None,
    TranscriptEditDropped,
    TranscriptEditUnrecorded,
    RejectedEditKept,
    SpendCapIgnored,
    StatusLineOmitted,
    OpenCallUnsettled,
}

impl FreehandMutation {
    pub const ALL: &'static [Self] = &[
        Self::TranscriptEditDropped,
        Self::TranscriptEditUnrecorded,
        Self::RejectedEditKept,
        Self::SpendCapIgnored,
        Self::StatusLineOmitted,
        Self::OpenCallUnsettled,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::TranscriptEditDropped => "transcript_edit_dropped",
            Self::TranscriptEditUnrecorded => "transcript_edit_unrecorded",
            Self::RejectedEditKept => "rejected_edit_kept",
            Self::SpendCapIgnored => "spend_cap_ignored",
            Self::StatusLineOmitted => "status_line_omitted",
            Self::OpenCallUnsettled => "open_call_unsettled",
        }
    }

    const fn rule(self) -> Rule {
        match self {
            Self::None => Rule::None,
            Self::TranscriptEditDropped => Rule::TranscriptEditDropped,
            Self::TranscriptEditUnrecorded => Rule::TranscriptEditUnrecorded,
            Self::RejectedEditKept => Rule::RejectedEditKept,
            Self::SpendCapIgnored => Rule::SpendCapIgnored,
            Self::StatusLineOmitted => Rule::StatusLineOmitted,
            Self::OpenCallUnsettled => Rule::OpenCallUnsettled,
        }
    }

    pub fn names() -> String {
        Self::ALL
            .iter()
            .map(|entry| entry.name())
            .collect::<Vec<_>>()
            .join("|")
    }

    pub fn parse(raw: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|entry| entry.name() == raw)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FreehandStats {
    pub steps: u64,
    pub commands: u64,
    pub edits: u64,
    pub rejected: u64,
    pub restarts: u64,
    pub capped: u64,
    pub killed: u64,
}

impl FreehandStats {
    pub const fn add(&mut self, other: &Self) {
        self.steps += other.steps;
        self.commands += other.commands;
        self.edits += other.edits;
        self.rejected += other.rejected;
        self.restarts += other.restarts;
        self.capped += other.capped;
        self.killed += other.killed;
    }
}

struct ShellClock {
    ticks: Cell<u64>,
}

impl Machine for ShellClock {
    fn now(&self) -> Duration {
        self.ticks.set(self.ticks.get() + 1);
        Duration::from_millis(self.ticks.get())
    }

    fn sleep(&self, _duration: Duration) -> Pin<Box<dyn Future<Output = ()>>> {
        Box::pin(std::future::pending())
    }

    fn random(&self, bytes: &mut [u8]) {
        bytes.fill(0);
    }
}

fn workspace() -> Workspace {
    let clock = || {
        Rc::new(ShellClock {
            ticks: Cell::new(0),
        })
    };
    Workspace::start(Config {
        files: Arc::new(move || -> Rc<dyn FileSystem> { Rc::new(MemFs::new(clock())) }),
        machine: Arc::new(move || -> Rc<dyn Machine> { clock() }),
        fetch: None,
        credentials: None,
        commands: Arc::new(|| -> Rc<dyn Commands> { Rc::new(NoCommands) }),
        identity: Identity {
            info: HostInfo::default(),
            pid: 1,
            user: b"user".to_vec(),
            group: b"user".to_vec(),
            home: ROOT.as_bytes().to_vec(),
        },
        limits: Limits {
            fuel: u64::MAX,
            output: u64::MAX,
            file: u64::MAX,
            operations: u64::MAX,
            depth: nanocode_shell::DEFAULT_DEPTH,
            memory: u64::MAX,
        },
        env: Vec::new(),
        without: Vec::new(),
        strict: false,
        git: true,
        slice: 4096,
    })
    .expect("the workspace's worker starts")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kill {
    Never,
    InModelCall,
    InCommand,
}

struct Shell {
    workspace: Workspace,
    kills: Arc<Kills>,
}

struct Kills {
    next: Atom<Kill>,
    reached: Atom<Arc<Signal>>,
}

impl Kills {
    fn new() -> Self {
        Self {
            next: Atom::new(Kill::Never),
            reached: Atom::new(Arc::new(Signal::new())),
        }
    }

    fn arm(&self, kill: Kill) -> Arc<Signal> {
        let reached = Arc::new(Signal::new());
        self.reached.set(Arc::clone(&reached));
        self.next.set(kill);
        reached
    }

    fn reaches(&self, kill: Kill) -> bool {
        let due = self.next.read(|next| *next == kill);
        if due {
            self.next.set(Kill::Never);
            self.reached.get().fire();
        }
        due
    }
}

impl ShellExecutor for Shell {
    fn execute<'a>(
        &'a self,
        command: ExecCommand,
        workspace: &'a std::path::Path,
    ) -> ProcessFuture<'a, ExecCommandResult> {
        if self.kills.reaches(Kill::InCommand) {
            return Box::pin(std::future::pending());
        }
        let result = block_on(self.workspace.execute(command, workspace));
        Box::pin(std::future::ready(result))
    }

    fn write_stdin(&self, request: WriteStdin) -> ProcessFuture<'_, ExecCommandResult> {
        self.workspace.write_stdin(request)
    }

    fn terminate_all(&self) -> ProcessFuture<'_, ()> {
        self.workspace.terminate_all()
    }
}

struct NoTools;

impl nanocode_gates::Tools for NoTools {
    fn effect(&self, _tool: &str) -> nanocode_turnlog::EffectClass {
        nanocode_turnlog::EffectClass::External
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Protocol {
    Responses,
    Messages,
}

#[derive(Clone, Copy)]
struct Usage {
    input: u64,
    cached: u64,
    output: u64,
}

impl Usage {
    const fn cost_nano_usd(self) -> u64 {
        2_000 * (self.input - self.cached) + 100 * self.cached + 10_000 * self.output
    }
}

#[derive(Clone)]
enum Expected {
    Extends(Vec<Value>),
    Adopts {
        kept: Vec<Value>,
        before: Vec<Value>,
    },
}

#[derive(Clone)]
struct Play {
    rng: Rng,
    steps: u64,
    answered: u64,
    left: u64,
    unanswered: Option<u64>,
    expected: Expected,
    stats: FreehandStats,
    digest: u64,
    failure: Option<String>,
}

struct Model {
    protocol: Protocol,
    usage: Usage,
    play: Atom<Play>,
    kills: Arc<Kills>,
}

enum Reply {
    Bash(String),
    Text(String),
    Rejected,
}

fn item_text(item: &Value) -> String {
    match &item["content"] {
        Value::String(text) => text.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|block| block["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn blocks_of(items: &[Value]) -> Vec<Value> {
    let mut blocks = Vec::new();
    for item in items {
        match &item["content"] {
            Value::Array(content) if item["type"].is_null() => {
                for block in content {
                    let mut block = block.clone();
                    if let Some(block) = block.as_object_mut() {
                        block.remove("cache_control");
                    }
                    blocks.push(json!([item["role"], block]));
                }
            }
            Value::String(text) if item["type"].is_null() => {
                blocks.push(json!([item["role"], { "type": "text", "text": text }]));
            }
            _ => blocks.push(item.clone()),
        }
    }
    blocks
}

fn grouped(value: u64) -> String {
    let digits = value.to_string();
    let head = digits.len() % 3;
    let mut parts: Vec<&str> = Vec::new();
    if head > 0 {
        parts.push(&digits[..head]);
    }
    for start in (head..digits.len()).step_by(3) {
        parts.push(&digits[start..start + 3]);
    }
    parts.join(",")
}

impl Play {
    fn fail(&mut self, message: String) {
        self.failure.get_or_insert(message);
    }

    fn check_items(&mut self, items: &[Value]) {
        let sent = blocks_of(items);
        let (what, start) = match &self.expected {
            Expected::Extends(items) => ("the last request's transcript", items),
            Expected::Adopts { kept, .. } => ("the edited transcript", kept),
        };
        let start = blocks_of(start);
        if !sent.starts_with(&start) {
            let message = format!(
                "request {} does not start with {what}: sent {sent:?}, expected {start:?}",
                self.answered
            );
            self.fail(message);
        }
        if let Expected::Adopts { kept, before } = &self.expected {
            let kept = blocks_of(kept);
            let revived = blocks_of(before)
                .into_iter()
                .filter(|block| !block.to_string().contains("[harness]"))
                .find(|block| !kept.contains(block) && sent.contains(block));
            if let Some(block) = revived {
                self.fail(format!(
                    "request {} kept {block}, which the edit removed",
                    self.answered
                ));
            }
        }
    }

    fn check_unanswered(&mut self, items: &[Value]) {
        let Some(answered) = self.unanswered.take() else {
            return;
        };
        let results = json!(items)
            .to_string()
            .matches("[harness] this tool call has no result")
            .count();
        if results == 0 {
            self.fail(format!(
                "the command of request {answered} was killed and the resumed run sent no result for it"
            ));
        }
    }

    fn check_meter(&mut self, items: &[Value], usage: Usage) {
        if self.steps == 0 {
            return;
        }
        let steps = self.steps;
        let cents = (steps * usage.cost_nano_usd() + NANO_USD_PER_CENT / 2) / NANO_USD_PER_CENT;
        let line = format!(
            "[harness] turn {steps} | context {} tokens | total in {} (cached {}) out {} | ${}.{:02} | ",
            grouped(usage.input),
            grouped(steps * usage.input),
            grouped(steps * usage.cached),
            grouped(steps * usage.output),
            cents / 100,
            cents % 100
        );
        if !items.iter().any(|item| item_text(item).contains(&line)) {
            self.fail(format!("no status line {line:?} in {items:?}"));
        }
    }

    fn edit(&mut self, items: &[Value]) -> String {
        let bad = self.rng.chance(300_000);
        let mut kept: Vec<Value> = items.first().cloned().into_iter().collect();
        if self.rng.chance(500_000) {
            kept.push(json!({
                "role": "user",
                "content": format!("notes {}", self.answered),
            }));
        }
        if bad {
            kept.push(json!({ "role": "rejected", "content": "" }));
        }
        self.stats.edits += 1;
        self.expected = Expected::Adopts {
            kept: kept.clone(),
            before: items.to_vec(),
        };
        format!(
            "cat > \"$FREEHAND_SESSION/transcript.json\" <<'EDITED'\n{}\nEDITED",
            json!({ "items": kept })
        )
    }

    fn command(&mut self) -> String {
        match self.rng.pick(4) {
            0 => format!("echo out {}; exit 3", self.answered),
            1 => {
                "i=0; while [ $i -lt 3000 ]; do echo 0123456789abcdef; i=$((i+1)); done".to_owned()
            }
            2 => "printf 'it'\\''s \\036 raw\\n'".to_owned(),
            _ => "true".to_owned(),
        }
    }

    fn answer(&mut self, items: &[Value], usage: Usage) -> Reply {
        self.answered += 1;
        self.digest = fnv(self.digest, json!(items).to_string().as_bytes());
        if items.iter().any(|item| item["role"] == "rejected") {
            self.stats.rejected += 1;
            if let Expected::Adopts { before, .. } = &self.expected {
                self.expected = Expected::Extends(before.clone());
            }
            return Reply::Rejected;
        }
        self.check_items(items);
        self.check_unanswered(items);
        self.check_meter(items, usage);
        self.steps += 1;
        self.stats.steps += 1;
        self.expected = Expected::Extends(items.to_vec());
        if self.left == 0 {
            return Reply::Text(format!("done {}", self.answered));
        }
        self.left -= 1;
        self.stats.commands += 1;
        if items.len() > 3 && self.rng.chance(400_000) {
            return Reply::Bash(self.edit(items));
        }
        Reply::Bash(self.command())
    }
}

impl Model {
    fn items(&self, request: &Request) -> Vec<Value> {
        let body: Value = request
            .body
            .as_bytes()
            .and_then(|bytes| serde_json::from_slice(bytes).ok())
            .unwrap_or_default();
        let key = match self.protocol {
            Protocol::Responses => "input",
            Protocol::Messages => "messages",
        };
        let mut items = body[key].as_array().cloned().unwrap_or_default();
        if self.protocol == Protocol::Responses && !items.is_empty() {
            items.remove(0);
        }
        items
    }

    fn events(&self, call: u64, reply: &Reply) -> Vec<Value> {
        let Usage {
            input,
            cached,
            output,
        } = self.usage;
        let arguments = |command: &str| json!({ "command": command, "timeout_s": 60 });
        match self.protocol {
            Protocol::Responses => {
                let item = match reply {
                    Reply::Bash(command) => json!({
                        "type": "function_call",
                        "id": format!("fc_{call}"),
                        "call_id": format!("call_{call}"),
                        "name": "bash",
                        "arguments": arguments(command).to_string(),
                    }),
                    Reply::Text(text) => json!({
                        "type": "message",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": text }],
                    }),
                    Reply::Rejected => return Vec::new(),
                };
                let usage = json!({
                    "input_tokens": input,
                    "input_tokens_details": { "cached_tokens": cached },
                    "output_tokens": output,
                });
                vec![
                    json!({ "type": "response.output_item.done", "item": item }),
                    json!({
                        "type": "response.completed",
                        "response": { "status": "completed", "usage": usage },
                    }),
                ]
            }
            Protocol::Messages => {
                let (block, delta, stop) = match reply {
                    Reply::Bash(command) => (
                        json!({ "type": "tool_use", "id": format!("toolu_{call}"), "name": "bash", "input": {} }),
                        json!({ "type": "input_json_delta", "partial_json": arguments(command).to_string() }),
                        "tool_use",
                    ),
                    Reply::Text(text) => (
                        json!({ "type": "text", "text": "" }),
                        json!({ "type": "text_delta", "text": text }),
                        "end_turn",
                    ),
                    Reply::Rejected => return Vec::new(),
                };
                let usage = json!({
                    "input_tokens": input - cached,
                    "cache_read_input_tokens": cached,
                    "output_tokens": 0,
                });
                vec![
                    json!({ "type": "message_start", "message": { "usage": usage } }),
                    json!({ "type": "content_block_start", "index": 0, "content_block": block }),
                    json!({ "type": "content_block_delta", "index": 0, "delta": delta }),
                    json!({ "type": "content_block_stop", "index": 0 }),
                    json!({
                        "type": "message_delta",
                        "delta": { "stop_reason": stop },
                        "usage": { "output_tokens": output },
                    }),
                    json!({ "type": "message_stop" }),
                ]
            }
        }
    }
}

impl Sender for Model {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, HttpError>> {
        let items = self.items(&request);
        if self.kills.reaches(Kill::InModelCall) {
            return Box::pin(std::future::pending());
        }
        let (call, reply) = self
            .play
            .update(|play| (play.answered, play.answer(&items, self.usage)));
        let (status, body) = match reply {
            Reply::Rejected => (
                StatusCode::BAD_REQUEST,
                r#"{"error":{"message":"input[1]: unknown role"}}"#.to_owned(),
            ),
            reply => (
                StatusCode::OK,
                self.events(call, &reply)
                    .iter()
                    .map(|event| format!("data: {event}\n\n"))
                    .collect(),
            ),
        };
        Box::pin(async move {
            Ok(Response::new(
                status,
                HeaderMap::new(),
                Box::pin(nanocode_sync::stream::iter([Ok(body.into_bytes())])),
            ))
        })
    }
}

fn gates() -> Arc<GateFacts> {
    Arc::new(GateFacts::new(GateConfig {
        store: Arc::new(MemoryGates::new()) as SharedGates,
        policy: Policy {
            codec: Codec::Plain,
            at_risk: Default::default(),
            seen: Window::Turns(8),
            thinking: ThinkingRetention::Session,
        },
        extract: Arc::new(FreehandExtract::new(
            HAND_TOOLS.iter().map(|name| (*name).to_owned()).collect(),
        )),
        tools: Arc::new(NoTools),
        workspace: None,
    }))
}

struct Run<'a> {
    model: &'a Arc<Model>,
    facts: &'a Arc<GateFacts>,
    shell: &'a Arc<Shell>,
    cap: Option<UsdAmount>,
}

impl Run<'_> {
    fn harness(&self) -> Result<FreehandHarness, String> {
        let tools = host_tools(
            PathBuf::from(ROOT),
            Arc::new(self.shell.workspace.clone()),
            Arc::clone(self.shell) as Arc<dyn ShellExecutor>,
        )
        .map_err(|error| error.to_string())?;
        let harness = FreehandHarness::new()
            .sender(Arc::clone(self.model) as Arc<dyn Sender>)
            .tools(tools)
            .workspace(ROOT);
        let harness = match self.model.protocol {
            Protocol::Responses => harness.openai(OpenAiEndpoint::default()),
            Protocol::Messages => harness.anthropic(AnthropicEndpoint::default()),
        };
        Ok(match self.cap {
            Some(cap) => harness.spend_cap(cap),
            None => harness,
        })
    }

    async fn prompt(
        &self,
        index: u64,
        killed: &Signal,
    ) -> Result<Option<Result<String, NanocodeError>>, String> {
        let store = nanocode::session_store(GateStateStore::new(Arc::clone(self.facts)))
            .map_err(|error| error.to_string())?;
        let model = match self.model.protocol {
            Protocol::Responses => "gpt-6.2-sol",
            Protocol::Messages => "claude-sonnet-5-5",
        };
        let runtime = nanocode::Nanocode::builder(crate::context())
            .runner_management(false)
            .durability(store)
            .freehand(self.harness()?)
            .for_backend::<Freehand>()
            .model(model.to_owned())
            .workspace(ROOT)
            .build()
            .map_err(|error| error.to_string())?;
        let (agent, _events) = runtime
            .spawn()
            .session_id(SESSION)
            .build()
            .await
            .map_err(|error| error.to_string())?;
        let request = PromptRequest::new(format!("task {index}")).request_id(format!("r{index}"));
        let turn = agent
            .prompt(request)
            .await
            .map_err(|error| error.to_string())?;
        let outcome = match select(Box::pin(turn.result()), Box::pin(killed.wait())).await {
            Either::Left((outcome, _)) => Some(outcome.map(|result| result.final_message)),
            Either::Right(((), _)) => None,
        };
        agent.shutdown().await.map_err(|error| error.to_string())?;
        Ok(outcome)
    }

    async fn check(&self, prompts: u64) -> Result<(), String> {
        for index in 0..prompts {
            let commands = self.model.play.update(|play| {
                play.left = play.rng.range(1, 7);
                play.stats.restarts += 1;
                play.left
            });
            let outcome = self.finished(index).await?;
            if let Some(failure) = self.model.play.read(|play| play.failure.clone()) {
                return Err(failure);
            }
            match outcome {
                Ok(reply) if reply.starts_with("done ") => {}
                Ok(reply) => return Err(format!("the run ended with {reply:?}")),
                Err(error) => {
                    self.capped(&error)?;
                    self.model.play.update(|play| play.stats.capped += 1);
                    break;
                }
            }
            if commands > STEPS_MAX {
                return Err("a run passed its step bound".to_owned());
            }
        }
        self.settled().await
    }

    async fn finished(&self, index: u64) -> Result<Result<String, NanocodeError>, String> {
        let kill = self.model.play.update(|play| {
            let kills = [Kill::Never, Kill::InModelCall, Kill::InCommand];
            kills[play.rng.pick(kills.len())]
        });
        let killed = self.model.kills.arm(kill);
        if let Some(outcome) = self.prompt(index, &killed).await? {
            self.model.kills.next.set(Kill::Never);
            return Ok(outcome);
        }
        self.model.play.update(|play| {
            play.stats.killed += 1;
            if kill == Kill::InCommand
                && let Expected::Adopts { before, .. } = &play.expected
            {
                play.expected = Expected::Extends(before.clone());
            }
            play.unanswered = (kill == Kill::InCommand).then_some(play.answered);
        });
        let never = self.model.kills.arm(Kill::Never);
        self.prompt(index, &never)
            .await?
            .ok_or_else(|| "a resumed run was killed again".to_owned())
    }

    fn capped(&self, error: &NanocodeError) -> Result<(), String> {
        let NanocodeError::ExecutionPolicy { source, .. } = error else {
            return Err(format!("the run failed: {error}"));
        };
        match (source.downcast_ref::<SpendCapReached>(), self.cap) {
            (Some(SpendCapReached::Exceeded { .. }), Some(_)) => Ok(()),
            _ => Err(format!("the run failed: {error}")),
        }
    }

    async fn settled(&self) -> Result<(), String> {
        let log = self.facts.scoped(SESSION, true);
        let folded = fold_facts::<FreehandFold>(log.as_ref())
            .await
            .map_err(|error| error.to_string())?;
        let spent = self
            .model
            .play
            .read(|play| play.steps * self.model.usage.cost_nano_usd());
        if folded.state().spent_nano_usd != spent {
            return Err(format!(
                "the log holds {} nano USD spent of {spent}",
                folded.state().spent_nano_usd
            ));
        }
        match self.cap {
            Some(cap) if spent > cap.nano_usd() => Err(format!(
                "the run spent {spent} nano USD past its cap of {}",
                cap.nano_usd()
            )),
            _ => Ok(()),
        }
    }
}

fn simulate(seed: u64, mutation: FreehandMutation) -> Result<(u64, FreehandStats), String> {
    let clock = Arc::new(Clock::new());
    host::entered(seed, &clock, || simulate_inner(seed, &clock, mutation))
}

fn simulate_inner(
    seed: u64,
    clock: &Arc<Clock>,
    mutation: FreehandMutation,
) -> Result<(u64, FreehandStats), String> {
    let mut rng = Rng::derive(seed, "freehand");
    let protocol = if rng.chance(500_000) {
        Protocol::Responses
    } else {
        Protocol::Messages
    };
    let input = rng.range(1_000, 200_000);
    let usage = Usage {
        input,
        cached: rng.range(0, input),
        output: rng.range(1, 4_000),
    };
    let cap = rng
        .chance(400_000)
        .then(|| UsdAmount::from_nano_usd(usage.cost_nano_usd() * rng.range(1, 8)));
    let prompts = rng.range(1, 4);
    let kills = Arc::new(Kills::new());
    let model = Arc::new(Model {
        protocol,
        usage,
        kills: Arc::clone(&kills),
        play: Atom::new(Play {
            rng,
            steps: 0,
            answered: 0,
            left: 0,
            unanswered: None,
            expected: Expected::Extends(Vec::new()),
            stats: FreehandStats::default(),
            digest: FNV_OFFSET,
            failure: None,
        }),
    });
    let facts = gates();
    let shell = Arc::new(Shell {
        workspace: workspace(),
        kills,
    });
    mutate(mutation.rule());
    let outcome = std::cell::RefCell::new(None);
    let mut executor = Executor::new(Arc::clone(clock), Rng::derive(seed, "freehand_tasks"));
    let task: Task<'_> = Box::pin(async {
        let run = Run {
            model: &model,
            facts: &facts,
            shell: &shell,
            cap,
        };
        outcome.replace(Some(run.check(prompts).await));
    });
    let ended = executor.run(vec![task], Some(clock.now_ns() + RUN_NS));
    while !host::spawned().is_empty() {}
    mutate(Rule::None);
    outcome
        .into_inner()
        .ok_or_else(|| format!("the run did not complete: {ended:?}"))??;
    Ok(model.play.read(|play| (play.digest, play.stats)))
}

pub fn judge(
    seed: u64,
    mutation: FreehandMutation,
    twice: bool,
    verbose: bool,
    totals: &mut FreehandStats,
) -> Option<String> {
    let (digest, stats) = match simulate(seed, mutation) {
        Ok(ran) => ran,
        Err(error) => return Some(format!("freehand :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} freehand stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match simulate(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "freehand :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("freehand :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: FreehandMutation) -> String {
    let mut command = format!("nanocode-sim --scenario freehand --seed {seed}");
    if mutation != FreehandMutation::None {
        command.push_str(" --mutation ");
        command.push_str(mutation.name());
    }
    command
}

pub fn report(
    seeds: &Range<u64>,
    passed: u64,
    failed: u64,
    twice: bool,
    mutation: FreehandMutation,
    totals: &FreehandStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=freehand mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        FreehandMutation::None if failed == 0 => ExitCode::SUCCESS,
        FreehandMutation::None => ExitCode::FAILURE,
        _ if failed > 0 => {
            println!("MUTATION {} caught by {failed} seeds", mutation.name());
            ExitCode::SUCCESS
        }
        _ => {
            println!("MUTATION {} NOT caught", mutation.name());
            ExitCode::FAILURE
        }
    }
}
