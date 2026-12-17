use std::{collections::BTreeSet, sync::Arc};

use serde_json::{Value, json};

use crate::{
    httpd::WireMutation,
    rng::{FNV_OFFSET, Rng, fnv},
    world::{Stop, World},
};

pub const ROOT_MARK: &str = "SIMROOT";
pub const CHILD_MARK: &str = "SIMCHILD";
pub const EFFECT_TOOL: &str = "sim_effect";
const REWRITTEN_TEXT: &str = "rewritten";
const REMINDER_LEAD: &str = "Before finishing, call `submit_result`";
pub const EFFECTS_MAX: u64 = 2;
pub const CHILDREN_MAX: u64 = 3;
pub(crate) const MESSAGE_PEERS: usize = 2;
pub const WAIT_AGENT_TIMEOUT_MS: u64 = 300_000;
const SPAWN_PPM: u64 = 600_000;
const EFFECT_PPM: u64 = 700_000;
const MESSAGE_PPM: u64 = 400_000;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Action {
    Effects(Vec<String>),
    Spawn(Vec<String>),
    List,
    Message(Vec<u64>),
    Submit,
}

#[derive(Clone, Debug)]
enum Agent {
    Root { label: String, turn: u64 },
    Child { label: String, depth: u64 },
}

impl Agent {
    fn label(&self) -> &str {
        match self {
            Self::Root { label, .. } | Self::Child { label, .. } => label,
        }
    }
}

pub fn root_prompt(label: &str, turn: u64) -> String {
    format!("{ROOT_MARK} {label} turn {turn}")
}

pub fn final_text(label: &str, turn: u64) -> String {
    format!("done {label} turn {turn}")
}

pub fn child_task(label: &str, depth: u64) -> String {
    format!("{CHILD_MARK} {label} depth {depth}")
}

pub fn word_after<'a>(text: &'a str, marker: &str) -> Option<&'a str> {
    let at = text.find(marker)? + marker.len();
    text[at..].split_whitespace().next()
}

pub fn number_after(text: &str, marker: &str) -> Option<u64> {
    word_after(text, marker)?
        .trim_end_matches(|character: char| !character.is_ascii_digit())
        .parse()
        .ok()
}

pub fn text_of(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .map(|block| match block.get("type").and_then(Value::as_str) {
                Some("tool_result") => text_of(block.get("content").unwrap_or(&Value::Null)),
                _ => block
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn canonical(message: &Value) -> Value {
    let blocks = match message.get("content") {
        Some(Value::Array(blocks)) => blocks.clone(),
        Some(Value::String(text)) => vec![json!({"type": "text", "text": text})],
        _ => Vec::new(),
    };
    Value::Array(
        blocks
            .into_iter()
            .filter_map(|block| match block.get("type").and_then(Value::as_str) {
                Some("text") => Some(json!({"text": block.get("text")})),
                Some("tool_use") => Some(json!({
                    "id": block.get("id"),
                    "name": block.get("name"),
                    "input": block.get("input"),
                })),
                _ => None,
            })
            .collect(),
    )
}

pub fn message_digest(label: &str, message: &Value) -> u64 {
    fnv(
        fnv(FNV_OFFSET, label.as_bytes()),
        canonical(message).to_string().as_bytes(),
    )
}

struct Conversation {
    agent: Agent,
    results: Vec<Value>,
    reminded: bool,
    prefix: u64,
}

fn read(messages: &[Value]) -> Option<Conversation> {
    let first = text_of(messages.first()?.get("content")?);
    let agent = if let Some(label) = word_after(&first, CHILD_MARK) {
        Agent::Child {
            label: label.to_owned(),
            depth: number_after(&first, " depth ").unwrap_or(0),
        }
    } else {
        let label = word_after(&first, ROOT_MARK)?.to_owned();
        let turn = messages
            .iter()
            .rev()
            .filter(|message| message.get("role").and_then(Value::as_str) == Some("user"))
            .map(|message| text_of(message.get("content").unwrap_or(&Value::Null)))
            .find_map(|text| {
                let at = text.rfind(ROOT_MARK)?;
                number_after(&text[at..], " turn ")
            })?;
        Agent::Root { label, turn }
    };
    let opened = match &agent {
        Agent::Root { turn, label } => {
            let prompt = root_prompt(label, *turn);
            messages
                .iter()
                .rposition(|message| {
                    message.get("role").and_then(Value::as_str) == Some("user")
                        && text_of(message.get("content").unwrap_or(&Value::Null)).contains(&prompt)
                })
                .unwrap_or(0)
        }
        Agent::Child { .. } => 0,
    };
    let results = messages[opened..]
        .iter()
        .filter(|message| role(message) == Some("user"))
        .flat_map(blocks)
        .filter(|block| block["type"] == "tool_result")
        .cloned()
        .collect();
    let last = messages.last()?;
    let reminded = (last.get("role").and_then(Value::as_str) == Some("user"))
        && text_of(last.get("content").unwrap_or(&Value::Null))
            .trim_start()
            .starts_with(REMINDER_LEAD);
    let prefix = messages.iter().fold(FNV_OFFSET, |hash, message| {
        fnv(hash, canonical(message).to_string().as_bytes())
    });
    Some(Conversation {
        agent,
        results,
        reminded,
        prefix,
    })
}

fn plan(seed: u64, agent: &Agent, forced_spawn: bool) -> Vec<Action> {
    let mut rng = match agent {
        Agent::Root { label, turn } => Rng::derive(seed, &format!("plan {label} {turn}")),
        Agent::Child { label, .. } => Rng::derive(seed, &format!("plan {label}")),
    };
    let mut actions = Vec::new();
    let base = match agent {
        Agent::Root { label, turn } => format!("{label}.t{turn}"),
        Agent::Child { label, .. } => label.clone(),
    };
    if rng.chance(EFFECT_PPM) {
        let count = rng.range(1, EFFECTS_MAX);
        actions.push(Action::Effects(
            (0..count).map(|index| format!("{base}.e{index}")).collect(),
        ));
    }
    let depth = match agent {
        Agent::Root { .. } => 2,
        Agent::Child { depth, .. } => *depth,
    };
    let spawns = rng.chance(SPAWN_PPM) || forced_spawn;
    if depth > 0 && spawns {
        let count = rng.range(1, CHILDREN_MAX);
        actions.push(Action::Spawn(
            (0..count)
                .map(|index| child_task(&format!("{base}.c{index}"), depth - 1))
                .collect(),
        ));
    }
    if matches!(agent, Agent::Child { .. }) {
        if rng.chance(MESSAGE_PPM) {
            actions.push(Action::List);
        }
        actions.push(Action::Submit);
    }
    actions
}

fn tool(action: &Action, label: &str) -> (&'static str, Value) {
    let mut source = String::new();
    let output = match action {
        Action::Effects(keys) => {
            if let [key] = keys.as_slice() {
                return (EFFECT_TOOL, json!({"key":key}));
            }
            let calls = keys
                .iter()
                .map(|key| format!("tools.{EFFECT_TOOL}(key={key:?})"));
            format!("[{}]", calls.collect::<Vec<_>>().join(", "))
        }
        Action::Spawn(tasks) => {
            let mut waits = Vec::new();
            for (index, task) in tasks.iter().enumerate() {
                source.push_str(&format!(
                    "a{index} = tools.spawn_agent(role=\"worker\", task={task:?}, harness=None, \
                     model=None, thinking=None, reasoning_mode=None, \
                     output_contract={{\"kind\": \"string\"}})\n"
                ));
                waits.push(format!(
                    "tools.wait_agent(agent_ids=[a{index}[\"agent_id\"]], \
                     timeout_ms={WAIT_AGENT_TIMEOUT_MS})"
                ));
            }
            format!("[{}]", waits.join(", "))
        }
        Action::List => format!("tools.list_agents(limit={MESSAGE_PEERS})"),
        Action::Message(peers) => {
            let sends = peers.iter().map(|id| {
                format!("tools.send_agent_message(agent_id={id}, message=\"hello from {label}\")")
            });
            format!("[{}]", sends.collect::<Vec<_>>().join(", "))
        }
        Action::Submit => format!("tools.submit_result(output=\"{label} done\")"),
    };
    (
        "python",
        json!({"code":format!("{source}print(json.dumps({output}))")}),
    )
}

pub(crate) fn events(
    model: &str,
    id: &str,
    block: &Value,
    delta: Option<Value>,
    stop: &str,
) -> String {
    events_after(model, id, (block, delta), stop, 1)
}

pub(crate) fn events_after(
    model: &str,
    id: &str,
    (block, delta): (&Value, Option<Value>),
    stop: &str,
    input_tokens: u64,
) -> String {
    let mut list = vec![
        (
            "message_start",
            json!({"type":"message_start","message":{"id":format!("msg_{id}"),"type":"message","role":"assistant","model":model,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":input_tokens,"output_tokens":0}}}),
        ),
        (
            "content_block_start",
            json!({"type":"content_block_start","index":0,"content_block":block}),
        ),
    ];
    if let Some(delta) = delta {
        list.push((
            "content_block_delta",
            json!({"type":"content_block_delta","index":0,"delta":delta}),
        ));
    }
    list.push((
        "content_block_stop",
        json!({"type":"content_block_stop","index":0}),
    ));
    list.push((
        "message_delta",
        json!({"type":"message_delta","delta":{"stop_reason":stop,"stop_sequence":null},"usage":{"output_tokens":1}}),
    ));
    list.push(("message_stop", json!({"type":"message_stop"})));
    list.into_iter()
        .map(|(name, event)| format!("event: {name}\ndata: {event}\n\n"))
        .collect()
}

pub struct Reply {
    pub body: String,
    pub label: String,
}

pub struct ModelServer {
    seed: u64,
    world: Arc<World>,
    mutation: WireMutation,
}

fn blocks(message: &Value) -> &[Value] {
    message
        .get("content")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

fn role(message: &Value) -> Option<&str> {
    message.get("role").and_then(Value::as_str)
}

fn of_type<'a>(
    blocks: &'a [Value],
    kind: &'a str,
    key: &'a str,
) -> impl Iterator<Item = &'a str> + 'a {
    blocks
        .iter()
        .filter(move |block| block.get("type").and_then(Value::as_str) == Some(kind))
        .filter_map(move |block| block.get(key).and_then(Value::as_str))
}

fn drop_first_tool_result(messages: &mut [Value]) {
    for message in messages {
        let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        if let Some(at) = blocks
            .iter()
            .position(|block| block.get("type").and_then(Value::as_str) == Some("tool_result"))
        {
            blocks.remove(at);
            return;
        }
    }
}

fn rewrite_first_assistant(messages: &mut [Value]) {
    if let Some(blocks) = messages
        .iter_mut()
        .find(|message| role(message) == Some("assistant"))
        .and_then(|message| message.get_mut("content").and_then(Value::as_array_mut))
    {
        blocks.push(json!({"type": "text", "text": REWRITTEN_TEXT}));
    }
}

fn answers_only(message: &Value) -> bool {
    role(message) == Some("assistant")
        && blocks(message)
            .iter()
            .all(|block| block.get("type").and_then(Value::as_str) == Some("text"))
}

fn duplicate_first_tool_result(messages: &mut [Value]) {
    for message in messages {
        let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        if let Some(at) = blocks
            .iter()
            .position(|block| block.get("type").and_then(Value::as_str) == Some("tool_result"))
        {
            let copy = blocks[at].clone();
            blocks.insert(at + 1, copy);
            return;
        }
    }
}

fn positive_integer(text: &str) -> bool {
    matches!(text.as_bytes(), [b'1'..=b'9', ..]) && text.parse::<u64>().is_ok()
}

fn closed_before_start(text: &str) -> bool {
    text.strip_prefix("ToolCallError: agent ")
        .and_then(|id| id.strip_suffix(" closed before its turn started"))
        .is_some_and(positive_integer)
}

fn session_stopped(text: &str) -> bool {
    const REASON: &str = "s because nanocode stopped this session (the user quit nanocode or \
        the agent was closed); the call and the commands it started were stopped then. It may \
        have partly run: check its effects before relying on it, and do not automatically \
        repeat it.";
    let Some((seconds, tenths)) = text
        .strip_prefix("Tool execution stopped after ")
        .and_then(|time| time.strip_suffix(REASON))
        .and_then(|time| time.split_once('.'))
    else {
        return false;
    };
    (seconds == "0" || positive_integer(seconds)) && matches!(tenths.as_bytes(), [b'0'..=b'9'])
}

impl ModelServer {
    pub const fn new(seed: u64, world: Arc<World>, mutation: WireMutation) -> Self {
        Self {
            seed,
            world,
            mutation,
        }
    }

    fn check_tool_results(&self, label: &str, messages: &[Value]) {
        let mut pending: Vec<&str> = Vec::new();
        let mut answered: BTreeSet<&str> = BTreeSet::new();
        for message in messages {
            match role(message) {
                Some("assistant") => {
                    if let Some(id) = pending.first() {
                        self.world.wrong(format!(
                            "{label}'s request has an assistant message after tool_use {id} without its result"
                        ));
                    }
                    pending = of_type(blocks(message), "tool_use", "id").collect();
                }
                Some("user") => {
                    for id in of_type(blocks(message), "tool_result", "tool_use_id") {
                        if !answered.insert(id) {
                            self.world.wrong(format!(
                                "{label}'s request carries the result of tool_use {id} more than once"
                            ));
                        }
                        if !pending.contains(&id) {
                            self.world.wrong(format!(
                                "{label}'s request carries a result for tool_use {id}, which the message before did not call"
                            ));
                        }
                    }
                    if let Some(id) = pending.iter().find(|id| !answered.contains(*id)) {
                        self.world.wrong(format!(
                            "{label}'s request leaves tool_use {id} without a result in the next message"
                        ));
                    }
                    pending.clear();
                }
                _ => {}
            }
        }
    }

    fn check(&self, label: &str, messages: &[Value]) {
        for message in messages
            .iter()
            .filter(|message| message.get("role").and_then(Value::as_str) == Some("assistant"))
        {
            let digest = message_digest(label, message);
            if !self.world.was_sent(label, digest) {
                self.world.wrong(format!(
                    "{label}'s request carries an assistant message the model never sent: {}",
                    canonical(message)
                ));
            }
        }
    }

    fn check_root(&self, label: &str, turn: u64, messages: &[Value]) {
        let texts: Vec<String> = messages
            .iter()
            .map(|message| text_of(message.get("content").unwrap_or(&Value::Null)))
            .collect();
        for (acked, answer) in self.world.acked(label) {
            if acked >= turn {
                continue;
            }
            let prompt = root_prompt(label, acked);
            if !texts.iter().any(|text| text.contains(&prompt)) {
                self.world.wrong(format!(
                    "{label} turn {turn}'s request lost acknowledged turn {acked}'s prompt"
                ));
            }
            if !texts.iter().any(|text| text.contains(&answer)) {
                self.world.wrong(format!(
                    "{label} turn {turn}'s request lost acknowledged turn {acked}'s answer"
                ));
            }
        }
        for cancelled in self.world.cancelled_turns(label) {
            if cancelled >= turn {
                continue;
            }
            let prompt = root_prompt(label, cancelled);
            if !texts.iter().any(|text| text.contains(&prompt)) {
                self.world.wrong(format!(
                    "{label} turn {turn}'s request lost cancelled turn {cancelled}'s prompt"
                ));
            }
        }
    }

    fn drop_cancelled_prompts(&self, label: &str, messages: &mut [Value]) {
        for cancelled in self.world.cancelled_turns(label) {
            let prompt = root_prompt(label, cancelled);
            let dropped = format!("{ROOT_MARK} {label} turn-{cancelled}");
            for block in messages
                .iter_mut()
                .filter(|message| role(message) == Some("user"))
                .filter_map(|message| message.get_mut("content").and_then(Value::as_array_mut))
                .flatten()
            {
                if let Some(Value::String(text)) = block.get_mut("text") {
                    *text = text.replace(&prompt, &dropped);
                }
            }
        }
    }

    pub fn respond(&self, body: &str) -> Result<Reply, String> {
        let request: Value =
            serde_json::from_str(body).map_err(|error| format!("unparsable request: {error}"))?;
        let model = request
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("claude")
            .to_owned();
        let mut messages = request
            .get("messages")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        match self.mutation {
            WireMutation::ToolResultTwice => duplicate_first_tool_result(&mut messages),
            WireMutation::DropToolResult => drop_first_tool_result(&mut messages),
            WireMutation::RewriteAssistant => rewrite_first_assistant(&mut messages),
            WireMutation::DropAckedAnswer => messages.retain(|message| !answers_only(message)),
            _ => {}
        }
        let Some(conversation) = read(&messages) else {
            return Err("a request with no simulated agent in it".to_owned());
        };
        let label = conversation.agent.label().to_owned();
        if self.mutation == WireMutation::DropCancelledPrompt {
            self.drop_cancelled_prompts(&label, &mut messages);
        }
        self.world.count(|counts| counts.requests += 1);
        self.check(&label, &messages);
        self.check_tool_results(&label, &messages);
        if let Agent::Root { turn, .. } = conversation.agent {
            self.world.see(&label, turn);
            self.check_root(&label, turn, &messages);
        }
        let id = format!("{:016x}", fnv(conversation.prefix, label.as_bytes()));
        if request.get("max_tokens").and_then(Value::as_u64) != Some(0) {
            if matches!(conversation.agent, Agent::Child { .. }) {
                self.world.child_call(&label);
            }
            self.world.requested(
                format!("msg_{id}"),
                crate::claudefacts::normalized(request.clone()),
            );
        }
        let call = self
            .next_action(&conversation)
            .map(|action| tool(&action, &label));
        if let Some((name, _)) = &call
            && !request["tools"]
                .as_array()
                .is_some_and(|tools| tools.iter().any(|tool| tool["name"] == *name))
        {
            self.world.wrong(format!("{label} was not offered {name}"));
        }
        let (block, delta, stop, message) = decide(&conversation, &id, call);
        self.world.sent(&label, message_digest(&label, &message));
        self.world.trace(&format!(
            "model {label} successful results {} -> {}",
            conversation
                .results
                .iter()
                .filter(|result| result["is_error"] != true)
                .count(),
            canonical(&message)
        ));
        Ok(Reply {
            body: events(&model, &id, &block, delta, stop),
            label,
        })
    }

    fn interrupted(&self, agent: &Agent, action: Option<&Action>, text: &str) -> bool {
        const STOPPED: &str = "Tool execution stopped by the user. The cell was terminated and \
            no nested tool call was left running.";
        const UNKNOWN: &str = "Tool execution stopped by the user. The cell was terminated while a \
            nested tool call was still running; that call's outcome is unknown. Do not assume it \
            did not run or automatically repeat it.";
        const CLOSING: &str = "ToolCallError: subagent scope is closing and cannot spawn children";
        if self.world.epoch() > 0 && text == nanocode_gates::UNKNOWN_OUTCOME {
            return true;
        }
        if matches!(action, Some(Action::Spawn(_))) && crate::sqlstore::journal_losses() > 0
            && (text.ends_with("sim: commit_many landed a journal head and reported it lost")
                || text.ends_with("state update failed after acquiring its owner: durability state owner was fenced"))
        {
            return true;
        }
        let Some(action) = action else {
            return false;
        };
        if matches!(action, Action::Effects(keys) if keys.len() == 1) {
            return false;
        }
        let stop = self.world.stop_of(agent.label());
        if matches!(text, STOPPED | UNKNOWN) {
            return match agent {
                Agent::Root { label, turn } => self.world.cancelled_turns(label).contains(turn),
                Agent::Child { .. } => stop != Stop::Never,
            };
        }
        if stop == Stop::Close && matches!(agent, Agent::Child { .. }) && session_stopped(text) {
            return true;
        }
        matches!(action, Action::Spawn(_))
            && (text == "Python execution cancelled"
                || stop == Stop::Close && (closed_before_start(text) || text == CLOSING))
    }

    fn next_action(&self, conversation: &Conversation) -> Option<Action> {
        let label = conversation.agent.label();
        let forced = match &conversation.agent {
            Agent::Root { turn, .. } => {
                self.world.cancel_target() == Some(format!("{label}.t{turn}."))
            }
            Agent::Child { .. } => false,
        };
        let mut actions =
            std::collections::VecDeque::from(plan(self.seed, &conversation.agent, forced));
        let mut next = actions.pop_front();
        let mut durable = false;
        for block in &conversation.results {
            let Some(id) = block["tool_use_id"].as_str() else {
                self.world
                    .wrong(format!("{label} received a result without a call id"));
                return None;
            };
            let text = text_of(&block["content"]);
            if block["is_error"] == true {
                if self.interrupted(&conversation.agent, next.as_ref(), &text) {
                    self.world
                        .trace(&format!("{label} {id} interrupted: {text}"));
                } else {
                    self.world
                        .wrong(format!("{label} {id} {next:?} failed: {text}"));
                }
                next = None;
                actions.clear();
                continue;
            }
            let Ok(output) = serde_json::from_str::<Value>(&text) else {
                self.world
                    .wrong(format!("{label} {id} invalid tool output: {text}"));
                return None;
            };
            let follow = match next.as_ref() {
                Some(Action::Submit) | None
                    if matches!(conversation.agent, Agent::Child { .. })
                        && output["accepted"].is_boolean() =>
                {
                    if output["accepted"] == true {
                        self.world.receipt(label);
                        if output["durable"] == true {
                            self.world.durable_receipt(label);
                            durable = true;
                        }
                    }
                    Ok(None)
                }
                Some(action) => action.follow(&self.world, id, &output),
                None => Err("unexpected result"),
            };
            next = match follow {
                Ok(action) => action.or_else(|| actions.pop_front()),
                Err(error) => {
                    self.world
                        .wrong(format!("{label} {id} {next:?}: {error}: {text}"));
                    return None;
                }
            };
        }
        if !durable
            && let Some(epoch) = self.world.durable_receipt_epoch(label)
            && epoch < self.world.epoch()
        {
            self.world.wrong(format!(
                "durable_receipt_rewound: the model saw {label}'s submit_result receipt marked durable in epoch {epoch}, then after a restart got a request for {label} without it"
            ));
        }
        if conversation.reminded && matches!(conversation.agent, Agent::Child { .. }) {
            return Some(Action::Submit);
        }
        next
    }
}

impl Action {
    fn follow(
        &self,
        world: &World,
        id: &str,
        output: &Value,
    ) -> Result<Option<Self>, &'static str> {
        match self {
            Self::Spawn(tasks) => {
                let waits = output.as_array().ok_or("missing waits")?;
                if waits.len() != tasks.len() || waits.iter().any(|wait| !wait["agents"].is_array())
                {
                    return Err("invalid waits");
                }
                world.waited(id, waits.len());
            }
            Self::List => {
                let peers = output["agents"]
                    .as_array()
                    .ok_or("missing peers")?
                    .iter()
                    .map(|agent| agent["agent_id"].as_u64())
                    .collect::<Option<Vec<_>>>()
                    .ok_or("invalid peer id")?;
                if !peers.is_empty() {
                    return Ok(Some(Self::Message(peers)));
                }
            }
            Self::Effects(keys) => {
                let rows = match keys.as_slice() {
                    [_] => std::slice::from_ref(output),
                    _ => output.as_array().ok_or("missing effects")?.as_slice(),
                };
                if rows.len() != keys.len()
                    || rows
                        .iter()
                        .zip(keys)
                        .any(|(row, key)| row["applied"] != *key)
                {
                    return Err("wrong effect keys");
                }
            }
            Self::Message(peers) => {
                let sends = output.as_array().ok_or("missing sends")?;
                if sends.len() != peers.len()
                    || sends
                        .iter()
                        .zip(peers)
                        .any(|(send, id)| send["to_agent_id"] != *id)
                {
                    return Err("wrong message recipients");
                }
            }
            Self::Submit => return Err("missing submission receipt"),
        }
        Ok(None)
    }
}

fn decide(
    conversation: &Conversation,
    id: &str,
    call: Option<(&str, Value)>,
) -> (Value, Option<Value>, &'static str, Value) {
    if let Some((name, input)) = call {
        return tool_use(&format!("toolu_{id}"), name, &input);
    }
    let text = match &conversation.agent {
        Agent::Root { label, turn } => final_text(label, *turn),
        Agent::Child { label, .. } => format!("finished {label}"),
    };
    (
        json!({"type": "text", "text": ""}),
        Some(json!({"type": "text_delta", "text": text})),
        "end_turn",
        json!({"role": "assistant", "content": [{"type": "text", "text": text}]}),
    )
}

fn tool_use(id: &str, name: &str, input: &Value) -> (Value, Option<Value>, &'static str, Value) {
    (
        json!({"type": "tool_use", "id": id, "name": name, "input": {}}),
        Some(json!({"type": "input_json_delta", "partial_json": input.to_string()})),
        "tool_use",
        json!({"role": "assistant", "content": [{"type": "tool_use", "id": id, "name": name, "input": input}]}),
    )
}
