use std::{
    cell::Cell, future::Future, ops::Range, pin::Pin, process::ExitCode, rc::Rc, sync::Arc,
    time::Duration,
};

use nanocode::grok::{
    CompactionStrategy, DEFAULT_MODEL, Grok, GrokBuilder, GrokExtract, GrokFold, GrokHarness,
    HAND_TOOLS,
};
use nanocode::{GrokTokens, Thinking, estimate_grok_cost};
use nanocode_agent_core::PromptRequest;
use nanocode_agent_core::events::AgentEventKind;
use nanocode_backend_grok::sim::{Mutation as Rule, clear_mutation, set_mutation};
use nanocode_backend_grok_client::sim::{ClientMutation, mutate_client};
use nanocode_durability::facts::{FactLogs, fold_facts};
use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, GateStateStore, Policy, SharedGates, Window};
use nanocode_http::{
    StatusCode,
    header::HeaderMap,
    layer::{BoxFuture, Error as HttpError, Request, Response, Sender},
};
use nanocode_process_contracts::{
    ExecCommand, ExecCommandResult, FileHost, ProcessFuture, ShellExecutor, WriteStdin,
};
use nanocode_shell::{
    Commands, FileSystem, HostInfo, Identity, Limits, Machine, MemFs, NoCommands,
};
use nanocode_sync::{Atom, StreamExt, block_on};
use nanocode_workspace::{Config, Workspace};
use serde_json::{Value, json};

use crate::{
    executor::{Clock, Executor, Task},
    host,
    rng::{FNV_OFFSET, Rng, fnv},
};

const ROOT: &str = "/w";
const SESSION: &str = "grok-sim-session";
const RUN_NS: u64 = 600_000_000_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GrokMutation {
    #[default]
    None,
    StoreNotFalse,
    ReasoningEncryptedDropped,
    CompactionSummaryLeaked,
    CompactionUsageNotCounted,
    PromptCacheKeyOmitted,
    ToolSchemaNameMismatch,
    UserQueryUnwrapped,
}

impl GrokMutation {
    pub const ALL: &'static [Self] = &[
        Self::StoreNotFalse,
        Self::ReasoningEncryptedDropped,
        Self::CompactionSummaryLeaked,
        Self::CompactionUsageNotCounted,
        Self::PromptCacheKeyOmitted,
        Self::ToolSchemaNameMismatch,
        Self::UserQueryUnwrapped,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::StoreNotFalse => "store_not_false",
            Self::ReasoningEncryptedDropped => "reasoning_encrypted_dropped",
            Self::CompactionSummaryLeaked => "compaction_summary_leaked",
            Self::CompactionUsageNotCounted => "compaction_usage_not_counted",
            Self::PromptCacheKeyOmitted => "prompt_cache_key_omitted",
            Self::ToolSchemaNameMismatch => "tool_schema_name_mismatch",
            Self::UserQueryUnwrapped => "user_query_unwrapped",
        }
    }

    fn apply(self) {
        clear_mutation();
        mutate_client(ClientMutation::None);
        match self {
            Self::None => {}
            Self::StoreNotFalse => mutate_client(ClientMutation::StoreNotFalse),
            Self::ReasoningEncryptedDropped => {
                mutate_client(ClientMutation::ReasoningEncryptedDropped);
            }
            Self::PromptCacheKeyOmitted => mutate_client(ClientMutation::PromptCacheKeyOmitted),
            Self::CompactionSummaryLeaked => set_mutation(Rule::CompactionSummaryLeaked),
            Self::CompactionUsageNotCounted => set_mutation(Rule::CompactionUsageNotCounted),
            Self::ToolSchemaNameMismatch => set_mutation(Rule::ToolSchemaNameMismatch),
            Self::UserQueryUnwrapped => set_mutation(Rule::UserQueryUnwrapped),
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
pub struct GrokStats {
    pub requests: u64,
    pub tools_run: u64,
    pub compactions: u64,
    pub server_compactions: u64,
    pub resumes: u64,
}

impl GrokStats {
    pub const fn add(&mut self, other: &Self) {
        self.requests += other.requests;
        self.tools_run += other.tools_run;
        self.compactions += other.compactions;
        self.server_compactions += other.server_compactions;
        self.resumes += other.resumes;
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
    .expect("the workspace worker starts")
}

struct SimShell {
    workspace: Workspace,
}

impl ShellExecutor for SimShell {
    fn execute<'a>(
        &'a self,
        command: ExecCommand,
        workspace: &'a std::path::Path,
    ) -> ProcessFuture<'a, ExecCommandResult> {
        let result = block_on(self.workspace.execute(command, workspace));
        Box::pin(std::future::ready(result))
    }

    fn write_stdin(&self, request: WriteStdin) -> ProcessFuture<'_, ExecCommandResult> {
        let result = block_on(self.workspace.write_stdin(request));
        Box::pin(std::future::ready(result))
    }

    fn terminate_all(&self) -> ProcessFuture<'_, ()> {
        block_on(self.workspace.terminate_all());
        Box::pin(std::future::ready(()))
    }
}

impl FileHost for SimShell {
    fn read<'a>(
        &'a self,
        path: &'a std::path::Path,
    ) -> ProcessFuture<'a, Result<Option<String>, String>> {
        let result = block_on(FileHost::read(&self.workspace, path));
        Box::pin(std::future::ready(result))
    }

    fn write<'a>(
        &'a self,
        path: &'a std::path::Path,
        contents: &'a str,
    ) -> ProcessFuture<'a, Result<(), String>> {
        let result = block_on(FileHost::write(&self.workspace, path, contents));
        Box::pin(std::future::ready(result))
    }

    fn remove<'a>(&'a self, path: &'a std::path::Path) -> ProcessFuture<'a, Result<(), String>> {
        let result = block_on(FileHost::remove(&self.workspace, path));
        Box::pin(std::future::ready(result))
    }

    fn append<'a>(
        &'a self,
        path: &'a std::path::Path,
        contents: &'a str,
    ) -> ProcessFuture<'a, Result<(), String>> {
        let result = block_on(FileHost::append(&self.workspace, path, contents));
        Box::pin(std::future::ready(result))
    }

    fn read_bytes<'a>(
        &'a self,
        path: &'a std::path::Path,
    ) -> ProcessFuture<'a, Result<Option<Vec<u8>>, String>> {
        let result = block_on(FileHost::read_bytes(&self.workspace, path));
        Box::pin(std::future::ready(result))
    }

    fn write_bytes<'a>(
        &'a self,
        path: &'a std::path::Path,
        bytes: &'a [u8],
    ) -> ProcessFuture<'a, Result<(), String>> {
        let result = block_on(FileHost::write_bytes(&self.workspace, path, bytes));
        Box::pin(std::future::ready(result))
    }
}

struct NoTools;

impl nanocode_gates::Tools for NoTools {
    fn effect(&self, _tool: &str) -> nanocode_turnlog::EffectClass {
        nanocode_turnlog::EffectClass::External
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
        extract: Arc::new(GrokExtract::new(
            HAND_TOOLS.iter().map(|name| (*name).to_owned()).collect(),
        )),
        tools: Arc::new(NoTools),
        workspace: None,
    }))
}

#[derive(Clone)]
struct ScriptState {
    step: u64,
    strategy: CompactionStrategy,
    expected_input_tokens: u64,
    expected_cached_tokens: u64,
    expected_output_tokens: u64,
    expected_cost_nano: u64,
    saw_summary_compaction: bool,
    saw_server_compaction: bool,
    saw_post_compact_request: bool,
    digest: u64,
    stats: GrokStats,
    failure: Option<String>,
}

struct FakeGrokServer {
    state: Atom<ScriptState>,
}

impl FakeGrokServer {
    fn fail(&self, message: String) {
        self.state.update(|state| {
            if state.failure.is_none() {
                state.failure = Some(message.clone());
            }
        });
    }

    fn check_common_wire(&self, request: &Request, body: &Value, is_compact_endpoint: bool) {
        let header = |name: &str| {
            request
                .headers
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned)
        };
        if header("x-grok-conv-id").as_deref() != Some(SESSION) {
            self.fail(format!(
                "missing or wrong x-grok-conv-id: {:?}",
                header("x-grok-conv-id")
            ));
            return;
        }
        if !header("user-agent")
            .as_deref()
            .is_some_and(|ua| ua.starts_with("grok-shell/"))
        {
            self.fail(format!("unexpected user-agent: {:?}", header("user-agent")));
            return;
        }
        if body.get("model").and_then(Value::as_str) != Some(DEFAULT_MODEL) {
            self.fail(format!(
                "expected normalized model {DEFAULT_MODEL}, got {:?}",
                body.get("model")
            ));
            return;
        }
        if is_compact_endpoint {
            return;
        }
        if body.get("store").and_then(Value::as_bool) != Some(false) {
            self.fail(format!("store must be false, got {:?}", body.get("store")));
            return;
        }
        if body.get("prompt_cache_key").and_then(Value::as_str) != Some(SESSION) {
            self.fail(format!(
                "prompt_cache_key must match session id, got {:?}",
                body.get("prompt_cache_key")
            ));
            return;
        }
        let includes_encrypted =
            body.get("include")
                .and_then(Value::as_array)
                .is_some_and(|items| {
                    items
                        .iter()
                        .any(|item| item.as_str() == Some("reasoning.encrypted_content"))
                });
        if !includes_encrypted {
            self.fail("include missing reasoning.encrypted_content".to_owned());
            return;
        }
        if body.pointer("/reasoning/summary").and_then(Value::as_str) != Some("concise") {
            self.fail(format!(
                "reasoning.summary must be concise, got {:?}",
                body.pointer("/reasoning/summary")
            ));
            return;
        }
        let tool_names: Vec<&str> = body
            .get("tools")
            .and_then(Value::as_array)
            .map(|tools| {
                tools
                    .iter()
                    .filter_map(|tool| tool.get("name").and_then(Value::as_str))
                    .collect()
            })
            .unwrap_or_default();
        for required in HAND_TOOLS {
            if !tool_names.contains(&required) {
                self.fail(format!(
                    "missing Grok Build tool {required} in {tool_names:?}"
                ));
                return;
            }
        }
        let Some(input) = body.get("input").and_then(Value::as_array) else {
            self.fail("request missing input array".to_owned());
            return;
        };
        if input.len() < 3 {
            self.fail(format!("expected >= 3 input items, got {}", input.len()));
            return;
        }
        let sys = input[0]
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("");
        if input[0].get("role").and_then(Value::as_str) != Some("system")
            || !sys.contains("You are Grok 5 released by xAI")
        {
            self.fail(format!("invalid system item: {}", input[0]));
            return;
        }
        let user_info = input[1]
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("");
        if !user_info.contains("<user_info>") || !user_info.contains("Workspace Path:") {
            self.fail(format!("missing <user_info> in input[1]: {}", input[1]));
            return;
        }
        let has_wrapped_query = input.iter().any(|item| {
            item.get("role").and_then(Value::as_str) == Some("user")
                && item
                    .get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|text| {
                        text.starts_with("<user_query>\n") && text.ends_with("\n</user_query>")
                    })
        });
        let has_opaque_compaction = input
            .iter()
            .any(|item| item.get("type").and_then(Value::as_str) == Some("compaction"));
        if !has_wrapped_query && !has_opaque_compaction {
            self.fail("real user query was not wrapped in <user_query> tags".to_owned());
        }
    }
}

fn record_usage(state: &mut ScriptState, input: u64, cached: u64, output: u64) {
    state.expected_input_tokens += input;
    state.expected_cached_tokens += cached;
    state.expected_output_tokens += output;
    let step_cost = estimate_grok_cost(
        DEFAULT_MODEL,
        GrokTokens {
            input_tokens: input,
            cached_input_tokens: cached,
            output_tokens: output,
            reasoning_output_tokens: 0,
        },
    )
    .expect("grok-5-beta is priced")
    .amount()
    .nano_usd();
    state.expected_cost_nano += step_cost;
}

fn sse_response(events: &[Value]) -> Response {
    let body: String = events
        .iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect();
    Response::new(
        StatusCode::OK,
        HeaderMap::new(),
        Box::pin(nanocode_sync::stream::iter([Ok(body.into_bytes())])),
    )
}

fn make_long_summary() -> String {
    let detail = "Verified file layout, search_replace edits, read_file 10-line anchors, and todo_write progress. ".repeat(8);
    format!(
        "<analysis>Internal scratchpad to strip</analysis>\n<summary>\n1. Primary Request and Intent: Implement and verify Grok 5 workspace task.\n2. Key Technical Concepts: Rust, Grok Responses API, compaction.\n3. Files and Code Sections: /w/notes.txt created and updated. {detail}\n4. Errors and Fixes: None.\n5. Problem Solving: Completed file creation and verification.\n6. All User Messages: build workspace file; then verify.\n7. Pending Tasks: Finalize response.\n8. Current Work: Verifying compacted state.\n9. Optional Next Step: Confirm completion.\n</summary>"
    )
}

impl Sender for FakeGrokServer {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, HttpError>> {
        let raw = request
            .body
            .as_bytes()
            .map(|bytes| bytes.to_vec())
            .unwrap_or_default();
        let body: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
        let is_compact = request.url.ends_with("/responses/compact");
        self.check_common_wire(&request, &body, is_compact);

        let response = if is_compact {
            self.state.update(|state| {
                state.stats.requests += 1;
                state.stats.compactions += 1;
                state.stats.server_compactions += 1;
                state.saw_server_compaction = true;
                record_usage(state, 4_000, 1_000, 400);
                state.digest = fnv(state.digest, &9001_u64.to_le_bytes());
            });
            let payload = json!({
                "id": "cmp_1",
                "model": DEFAULT_MODEL,
                "output": [
                    { "type": "compaction", "id": "cmp_item_1", "encrypted_content": "ENC_COMPACT_BLOB_V1" }
                ],
                "usage": {
                    "input_tokens": 4_000,
                    "input_tokens_details": { "cached_tokens": 1_000 },
                    "output_tokens": 400,
                    "total_tokens": 4_400,
                    "dropped_message_count": 4
                }
            });
            Response::new(
                StatusCode::OK,
                HeaderMap::new(),
                Box::pin(nanocode_sync::stream::iter([Ok(payload
                    .to_string()
                    .into_bytes())])),
            )
        } else {
            let (step, strategy) = self.state.update(|state| {
                state.step += 1;
                state.stats.requests += 1;
                state.digest = fnv(state.digest, &state.step.to_le_bytes());
                (state.step, state.strategy)
            });
            let input = body
                .get("input")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let is_summary_compact_call = body.get("tool_choice").and_then(Value::as_str)
                == Some("none")
                && input
                    .last()
                    .and_then(|item| item.get("content"))
                    .and_then(Value::as_str)
                    .is_some_and(|text| text.contains("1. Primary Request and Intent"));

            if is_summary_compact_call {
                let summary = make_long_summary();
                self.state.update(|state| {
                    state.stats.compactions += 1;
                    state.saw_summary_compaction = true;
                    record_usage(state, 5_000, 2_000, 600);
                    state.digest = fnv(state.digest, &7001_u64.to_le_bytes());
                });
                sse_response(&[
                    json!({ "type": "response.output_text.delta", "delta": summary }),
                    json!({
                        "type": "response.completed",
                        "response": {
                            "id": "resp_compact",
                            "model": DEFAULT_MODEL,
                            "status": "completed",
                            "output": [{
                                "type": "message",
                                "role": "assistant",
                                "content": [{ "type": "output_text", "text": summary }]
                            }],
                            "usage": {
                                "input_tokens": 5_000,
                                "input_tokens_details": { "cached_tokens": 2_000 },
                                "output_tokens": 600,
                                "total_tokens": 5_600
                            }
                        }
                    }),
                ])
            } else {
                match step {
                    1 => {
                        let lines: String = (1..=12)
                            .map(|n| format!("line-{n}"))
                            .collect::<Vec<_>>()
                            .join("\n");
                        self.state.update(|state| {
                            state.stats.tools_run += 2;
                            record_usage(state, 1_200, 0, 180);
                        });
                        sse_response(&[
                            json!({
                                "type": "response.output_item.done",
                                "item": {
                                    "type": "reasoning",
                                    "id": "rs_1",
                                    "status": "completed",
                                    "encrypted_content": "ENC_REASONING_TOKEN_1",
                                    "content": [{ "text": "plan file and todos" }]
                                }
                            }),
                            json!({
                                "type": "response.output_item.done",
                                "item": {
                                    "type": "function_call",
                                    "call_id": "call_write",
                                    "name": "search_replace",
                                    "arguments": json!({
                                        "file_path": "notes.txt",
                                        "old_string": "",
                                        "new_string": lines
                                    }).to_string()
                                }
                            }),
                            json!({
                                "type": "response.output_item.done",
                                "item": {
                                    "type": "function_call",
                                    "call_id": "call_todo",
                                    "name": "todo_write",
                                    "arguments": json!({
                                        "merge": true,
                                        "todos": [{ "id": "t1", "content": "verify notes", "status": "in_progress" }]
                                    }).to_string()
                                }
                            }),
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "id": "resp_1",
                                    "model": DEFAULT_MODEL,
                                    "status": "completed",
                                    "usage": {
                                        "input_tokens": 1_200,
                                        "input_tokens_details": { "cached_tokens": 0 },
                                        "output_tokens": 180,
                                        "total_tokens": 1_380
                                    }
                                }
                            }),
                        ])
                    }
                    2 => {
                        let has_patched_reasoning = input.iter().any(|item| {
                            item.get("type").and_then(Value::as_str) == Some("reasoning")
                                && item.get("encrypted_content").and_then(Value::as_str)
                                    == Some("ENC_REASONING_TOKEN_1")
                                && item.get("status").is_none()
                                && item.pointer("/content/0/type").and_then(Value::as_str)
                                    == Some("reasoning_text")
                        });
                        if !has_patched_reasoning {
                            self.fail("encrypted reasoning item missing, unstripped status, or unpatched reasoning_text".to_owned());
                        }
                        self.state.update(|state| {
                            state.stats.tools_run += 2;
                            record_usage(state, 1_800, 600, 140);
                        });
                        sse_response(&[
                            json!({
                                "type": "response.output_item.done",
                                "item": {
                                    "type": "function_call",
                                    "call_id": "call_read",
                                    "name": "read_file",
                                    "arguments": json!({ "target_file": "notes.txt", "offset": 1, "limit": 20 }).to_string()
                                }
                            }),
                            json!({
                                "type": "response.output_item.done",
                                "item": {
                                    "type": "function_call",
                                    "call_id": "call_bash",
                                    "name": "run_terminal_command",
                                    "arguments": json!({ "command": "echo grok-ok", "description": "echo check" }).to_string()
                                }
                            }),
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "id": "resp_2",
                                    "model": DEFAULT_MODEL,
                                    "status": "completed",
                                    "usage": {
                                        "input_tokens": 1_800,
                                        "input_tokens_details": { "cached_tokens": 600 },
                                        "output_tokens": 140,
                                        "total_tokens": 1_940
                                    }
                                }
                            }),
                        ])
                    }
                    3 => {
                        let read_ok = input.iter().any(|item| {
                            item.get("type").and_then(Value::as_str) == Some("function_call_output")
                                && item.get("call_id").and_then(Value::as_str) == Some("call_read")
                                && item
                                    .get("output")
                                    .and_then(Value::as_str)
                                    .is_some_and(|text| {
                                        text.contains("1→line-1")
                                            && text.contains("10→line-10")
                                            && !text.contains("2→line-2")
                                    })
                        });
                        if !read_ok {
                            self.fail(
                                "read_file output did not match Grok Build 10-line anchor format"
                                    .to_owned(),
                            );
                        }
                        let bash_ok = input.iter().any(|item| {
                            item.get("type").and_then(Value::as_str) == Some("function_call_output")
                                && item.get("call_id").and_then(Value::as_str) == Some("call_bash")
                                && item
                                    .get("output")
                                    .and_then(Value::as_str)
                                    .is_some_and(|text| {
                                        text.starts_with("exit: 0\n") && text.contains("grok-ok")
                                    })
                        });
                        if !bash_ok {
                            self.fail(
                                "run_terminal_command output did not match exit: 0 format"
                                    .to_owned(),
                            );
                        }
                        self.state.update(|state| {
                            record_usage(state, 2_200, 1_000, 90);
                        });
                        sse_response(&[
                            json!({ "type": "response.output_text.delta", "delta": "turn1-complete" }),
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "id": "resp_3",
                                    "model": DEFAULT_MODEL,
                                    "status": "completed",
                                    "output": [{
                                        "type": "message",
                                        "role": "assistant",
                                        "content": [{ "type": "output_text", "text": "turn1-complete" }]
                                    }],
                                    "usage": {
                                        "input_tokens": 2_200,
                                        "input_tokens_details": { "cached_tokens": 1_000 },
                                        "output_tokens": 90,
                                        "total_tokens": 2_290
                                    }
                                }
                            }),
                        ])
                    }
                    4 => sse_response(&[json!({
                        "type": "response.incomplete",
                        "response": {
                            "id": "resp_4_overflow",
                            "model": DEFAULT_MODEL,
                            "status": "incomplete",
                            "incomplete_details": { "reason": "max_prompt_tokens" },
                            "output": []
                        }
                    })]),
                    _ => {
                        match strategy {
                            CompactionStrategy::Summary => {
                                let has_summary = input.iter().any(|item| {
                                    item.get("content").and_then(Value::as_str).is_some_and(
                                        |text| {
                                            text.starts_with("This session is being continued")
                                                && text.contains(
                                                    "Summary:\n1. Primary Request and Intent",
                                                )
                                                && !text.contains("<analysis>")
                                                && !text.contains("Internal scratchpad to strip")
                                        },
                                    )
                                });
                                if !has_summary {
                                    self.fail("post-compaction request missing cleaned Grok Build summary".to_owned());
                                }
                            }
                            CompactionStrategy::Server => {
                                let has_opaque = input.iter().any(|item| {
                                    item.get("type").and_then(Value::as_str) == Some("compaction")
                                        && item.get("encrypted_content").and_then(Value::as_str)
                                            == Some("ENC_COMPACT_BLOB_V1")
                                });
                                if !has_opaque {
                                    self.fail("post-compaction request missing opaque server compaction item".to_owned());
                                }
                            }
                        }
                        self.state.update(|state| {
                            state.saw_post_compact_request = true;
                            record_usage(state, 260_000, 10_000, 120);
                        });
                        sse_response(&[
                            json!({ "type": "response.output_text.delta", "delta": "turn2-complete" }),
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "id": "resp_5",
                                    "model": DEFAULT_MODEL,
                                    "status": "completed",
                                    "output": [{
                                        "type": "message",
                                        "role": "assistant",
                                        "content": [{ "type": "output_text", "text": "turn2-complete" }]
                                    }],
                                    "usage": {
                                        "input_tokens": 260_000,
                                        "input_tokens_details": { "cached_tokens": 10_000 },
                                        "output_tokens": 120,
                                        "total_tokens": 260_120
                                    }
                                }
                            }),
                        ])
                    }
                }
            }
        };
        Box::pin(async move { Ok(response) })
    }
}

async fn run_turn(
    server: &Arc<FakeGrokServer>,
    facts: &Arc<GateFacts>,
    shell: &Arc<SimShell>,
    strategy: CompactionStrategy,
    model_name: &str,
    request_id: &str,
    prompt_text: &str,
) -> Result<(String, u64, Vec<String>), String> {
    let store = nanocode::session_store(GateStateStore::new(Arc::clone(facts)))
        .map_err(|error| error.to_string())?;
    let harness = GrokHarness::new()
        .base_url("https://api.grok.com/v1")
        .api_key("test-grok-key")
        .sender(Arc::clone(server) as Arc<dyn Sender>)
        .shell(Arc::clone(shell) as Arc<dyn ShellExecutor>)
        .files(Arc::clone(shell) as Arc<dyn FileHost>)
        .compaction_strategy(strategy)
        .workspace(ROOT);
    let runtime = nanocode::Nanocode::builder()
        .runner_management(false)
        .durability(store)
        .grok(harness)
        .for_backend::<Grok>()
        .model(model_name.to_owned())
        .thinking(Thinking::Medium)
        .workspace(ROOT)
        .build()
        .map_err(|error| error.to_string())?;
    let (agent, mut events) = runtime
        .spawn()
        .session_id(SESSION)
        .build()
        .await
        .map_err(|error| error.to_string())?;
    let request = PromptRequest::new(prompt_text.to_owned()).request_id(request_id.to_owned());
    let turn = agent
        .prompt(request)
        .await
        .map_err(|error| error.to_string())?;
    let result = turn.result().await.map_err(|error| error.to_string())?;
    agent.shutdown().await.map_err(|error| error.to_string())?;
    drop(agent);
    drop(runtime);
    let mut deltas = Vec::new();
    while let Some(event) = events.next().await {
        if event.kind == AgentEventKind::AssistantDelta
            && let Ok(payload) = serde_json::to_value(&event.payload)
            && let Some(delta) = payload.get("delta").and_then(Value::as_str)
        {
            deltas.push(delta.to_owned());
        }
    }
    let input_tokens = result
        .usage
        .as_ref()
        .map_or(0, |usage| usage.input_tokens());
    Ok((result.final_message, input_tokens, deltas))
}

fn simulate(seed: u64, mutation: GrokMutation) -> Result<(u64, GrokStats), String> {
    let clock = Arc::new(Clock::new());
    host::entered(seed, &clock, || simulate_inner(seed, &clock, mutation))
}

fn simulate_inner(
    seed: u64,
    clock: &Arc<Clock>,
    mutation: GrokMutation,
) -> Result<(u64, GrokStats), String> {
    let mut rng = Rng::derive(seed, "grok");
    let strategy = if mutation == GrokMutation::CompactionSummaryLeaked {
        CompactionStrategy::Summary
    } else if rng.chance(300_000) {
        CompactionStrategy::Server
    } else {
        CompactionStrategy::Summary
    };
    let model_name = if rng.chance(500_000) {
        "grok-5"
    } else {
        DEFAULT_MODEL
    };
    let server = Arc::new(FakeGrokServer {
        state: Atom::new(ScriptState {
            step: 0,
            strategy,
            expected_input_tokens: 0,
            expected_cached_tokens: 0,
            expected_output_tokens: 0,
            expected_cost_nano: 0,
            saw_summary_compaction: false,
            saw_server_compaction: false,
            saw_post_compact_request: false,
            digest: FNV_OFFSET,
            stats: GrokStats::default(),
            failure: None,
        }),
    });
    let facts = gates();
    let shell = Arc::new(SimShell {
        workspace: workspace(),
    });
    mutation.apply();
    let outcome = std::cell::RefCell::new(None);
    let mut executor = Executor::new(Arc::clone(clock), Rng::derive(seed, "grok_tasks"));
    let task: Task<'_> = Box::pin(async {
        let res: Result<(), String> = async {
            let (reply1, _, _) = run_turn(
                &server,
                &facts,
                &shell,
                strategy,
                model_name,
                "r1",
                "build workspace file",
            )
            .await?;
            if reply1 != "turn1-complete" {
                return Err(format!("turn 1 ended with {reply1:?}"));
            }
            server.state.update(|state| state.stats.resumes += 1);
            let (reply2, turn2_input_tokens, deltas2) = run_turn(
                &server,
                &facts,
                &shell,
                strategy,
                model_name,
                "r2",
                "verify after cold resume and overflow",
            )
            .await?;
            if reply2 != "turn2-complete" {
                return Err(format!("turn 2 ended with {reply2:?}"));
            }
            for delta in &deltas2 {
                if delta.contains("Primary Request and Intent") || delta.contains("<summary>") {
                    return Err(format!("compaction summary leaked to AssistantDelta: {delta:?}"));
                }
            }
            if let Some(failure) = server.state.read(|state| state.failure.clone()) {
                return Err(failure);
            }
            let expected_turn2_input = match strategy {
                CompactionStrategy::Summary => 5_000 + 260_000,
                CompactionStrategy::Server => 4_000 + 260_000,
            };
            if turn2_input_tokens != expected_turn2_input {
                return Err(format!(
                    "turn 2 input_tokens={turn2_input_tokens}, expected {expected_turn2_input} (compaction usage must be counted)"
                ));
            }
            let log = facts.scoped(SESSION, true);
            let folded = fold_facts::<GrokFold>(log.as_ref())
                .await
                .map_err(|error| error.to_string())?;
            let (exp_in, exp_out, exp_cost, saw_post, saw_sum, saw_srv) = server.state.read(|s| {
                (
                    s.expected_input_tokens,
                    s.expected_output_tokens,
                    s.expected_cost_nano,
                    s.saw_post_compact_request,
                    s.saw_summary_compaction,
                    s.saw_server_compaction,
                )
            });
            if !saw_post {
                return Err("did not observe post-compaction follow-up request".to_owned());
            }
            match strategy {
                CompactionStrategy::Summary if !saw_sum => {
                    return Err("summary compaction never ran".to_owned());
                }
                CompactionStrategy::Server if !saw_srv => {
                    return Err("server compaction never ran".to_owned());
                }
                _ => {}
            }
            if folded.state().usage.input_tokens != exp_in {
                return Err(format!(
                    "folded input_tokens={}, expected {exp_in}",
                    folded.state().usage.input_tokens
                ));
            }
            if folded.state().usage.output_tokens != exp_out {
                return Err(format!(
                    "folded output_tokens={}, expected {exp_out}",
                    folded.state().usage.output_tokens
                ));
            }
            if folded.state().spent_nano_usd != exp_cost {
                return Err(format!(
                    "folded spent_nano_usd={}, expected {exp_cost}",
                    folded.state().spent_nano_usd
                ));
            }
            Ok(())
        }
        .await;
        outcome.replace(Some(res));
    });
    let ended = executor.run(vec![task], Some(clock.now_ns() + RUN_NS));
    while !host::spawned().is_empty() {}
    clear_mutation();
    mutate_client(ClientMutation::None);
    outcome
        .into_inner()
        .ok_or_else(|| format!("the run did not complete: {ended:?}"))??;
    Ok(server.state.read(|state| (state.digest, state.stats)))
}

pub fn judge(
    seed: u64,
    mutation: GrokMutation,
    twice: bool,
    verbose: bool,
    totals: &mut GrokStats,
) -> Option<String> {
    let (digest, stats) = match simulate(seed, mutation) {
        Ok(ran) => ran,
        Err(error) => return Some(format!("grok :: {error}")),
    };
    totals.add(&stats);
    if verbose {
        println!("seed {seed} digest {digest:016x} grok stats={stats:?}");
    }
    if !twice {
        return None;
    }
    match simulate(seed, mutation) {
        Ok((second, _)) if second == digest => None,
        Ok((second, _)) => Some(format!(
            "grok :: nondeterminism: digest {digest:016x} then {second:016x}"
        )),
        Err(error) => Some(format!("grok :: {error}")),
    }
}

pub fn replay(seed: u64, mutation: GrokMutation) -> String {
    let mut command = format!("nanocode-sim --scenario grok --seed {seed}");
    if mutation != GrokMutation::None {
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
    mutation: GrokMutation,
    totals: &GrokStats,
) -> ExitCode {
    println!(
        "RESULT seeds={}..{} scenario=grok mutation={} passed={passed} failed={failed} twice={twice} stats={totals:?}",
        seeds.start,
        seeds.end,
        mutation.name()
    );
    match mutation {
        GrokMutation::None if failed == 0 => ExitCode::SUCCESS,
        GrokMutation::None => ExitCode::FAILURE,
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
