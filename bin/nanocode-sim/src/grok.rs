use std::{
    cell::Cell, future::Future, ops::Range, pin::Pin, process::ExitCode, rc::Rc, sync::Arc,
    time::Duration,
};

use nanocode::antigravity::{AntigravityHarness, Auth, Endpoint, GoogleBuilder, Route};
use nanocode::claude::transport::{
    HttpError as ClaudeHttpError, HttpFuture as ClaudeHttpFuture, HttpRequest as ClaudeHttpRequest,
    HttpResponse as ClaudeHttpResponse, HttpTransport as ClaudeHttpTransport,
};
use nanocode::grok::{
    CompactionStrategy, DEFAULT_MODEL, Grok, GrokBuilder, GrokExtract, GrokFold, GrokHarness,
    HAND_TOOLS, MEDIA_TOOLS, RetryPolicy,
};
use nanocode::pi::{OpenAiEndpoint, PiBuilder, PiHarness};
use nanocode::{
    ClaudeClient, ClaudeHarness, CodexHarness, GrokTokens, ModelSelection, Thinking,
    estimate_grok_cost,
};
use nanocode_agent_core::backend::sim as agent_sim;
use nanocode_agent_core::events::AgentEventKind;
use nanocode_agent_core::{PromptRequest, SpawnOptions};
use nanocode_backend_grok::sim::{Mutation as Rule, clear_mutation, set_mutation};
use nanocode_backend_grok_client::sim::{ClientMutation, mutate_client};
use nanocode_backend_pi::sim as pi_sim;
use nanocode_durability::facts::{FactLogs, fold_facts};
use nanocode_durability::sim as store_sim;
use nanocode_gatelog::{Codec, MemoryGates, ThinkingRetention};
use nanocode_gates::{GateConfig, GateFacts, GateStateStore, Policy, SharedGates, Window};
use nanocode_http::{
    StatusCode,
    header::{HeaderMap, HeaderName, HeaderValue},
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
const DIRECT_SESSION: &str = "grok-sim-direct";
const NO_RETRY_SESSION: &str = "grok-sim-no-retry";
const RUN_NS: u64 = 600_000_000_000;
const PNG_32X32_BYTES: [u8; 32] = [
    0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D', b'R',
    0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x20, 0x08, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];
const PNG_32X32_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAAAAAA=";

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
    CodeModeDisabled,
    ToolImageDropped,
    TodoReminderNotReset,
    ContextDetailsIgnored,
    ShouldRetryIgnored,
    RoutedSameFamilyIgnored,
    InstructionRevisionDropped,
    HandleDepthDropped,
    BoundLineageDropped,
    ForkDropsDelegates,
    ReopenedChildTakesRoot,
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
        Self::CodeModeDisabled,
        Self::ToolImageDropped,
        Self::TodoReminderNotReset,
        Self::ContextDetailsIgnored,
        Self::ShouldRetryIgnored,
        Self::RoutedSameFamilyIgnored,
        Self::InstructionRevisionDropped,
        Self::HandleDepthDropped,
        Self::BoundLineageDropped,
        Self::ForkDropsDelegates,
        Self::ReopenedChildTakesRoot,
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
            Self::CodeModeDisabled => "code_mode_disabled",
            Self::ToolImageDropped => "tool_image_dropped",
            Self::TodoReminderNotReset => "todo_reminder_not_reset",
            Self::ContextDetailsIgnored => "context_details_ignored",
            Self::ShouldRetryIgnored => "should_retry_ignored",
            Self::RoutedSameFamilyIgnored => "routed_same_family_ignored",
            Self::InstructionRevisionDropped => "instruction_revision_dropped",
            Self::HandleDepthDropped => "handle_depth_dropped",
            Self::BoundLineageDropped => "bound_lineage_dropped",
            Self::ForkDropsDelegates => "fork_drops_delegates",
            Self::ReopenedChildTakesRoot => "reopened_child_takes_root",
        }
    }

    fn clear() {
        clear_mutation();
        mutate_client(ClientMutation::None);
        nanocode::router_sim::mutate(nanocode::router_sim::Mutation::None);
        agent_sim::mutate(agent_sim::Mutation::None);
        pi_sim::mutate(pi_sim::Mutation::None);
        store_sim::mutate(store_sim::Mutation::None);
    }

    fn apply(self) {
        Self::clear();
        match self {
            Self::None => {}
            Self::StoreNotFalse => mutate_client(ClientMutation::StoreNotFalse),
            Self::ReasoningEncryptedDropped => {
                mutate_client(ClientMutation::ReasoningEncryptedDropped);
            }
            Self::PromptCacheKeyOmitted => mutate_client(ClientMutation::PromptCacheKeyOmitted),
            Self::ContextDetailsIgnored => mutate_client(ClientMutation::ContextDetailsIgnored),
            Self::ShouldRetryIgnored => mutate_client(ClientMutation::ShouldRetryIgnored),
            Self::CompactionSummaryLeaked => set_mutation(Rule::CompactionSummaryLeaked),
            Self::CompactionUsageNotCounted => set_mutation(Rule::CompactionUsageNotCounted),
            Self::ToolSchemaNameMismatch => set_mutation(Rule::ToolSchemaNameMismatch),
            Self::UserQueryUnwrapped => set_mutation(Rule::UserQueryUnwrapped),
            Self::CodeModeDisabled => set_mutation(Rule::CodeModeDisabled),
            Self::ToolImageDropped => set_mutation(Rule::ToolImageDropped),
            Self::TodoReminderNotReset => set_mutation(Rule::TodoReminderNotReset),
            Self::RoutedSameFamilyIgnored => {
                nanocode::router_sim::mutate(
                    nanocode::router_sim::Mutation::RoutedSameFamilyIgnored,
                );
            }
            Self::InstructionRevisionDropped => set_mutation(Rule::InstructionRevisionDropped),
            Self::HandleDepthDropped => agent_sim::mutate(agent_sim::Mutation::HandleDepthDropped),
            Self::BoundLineageDropped => {
                agent_sim::mutate(agent_sim::Mutation::BoundLineageDropped);
            }
            Self::ForkDropsDelegates => pi_sim::mutate(pi_sim::Mutation::ForkDropsDelegates),
            Self::ReopenedChildTakesRoot => {
                store_sim::mutate(store_sim::Mutation::ReopenedChildTakesRoot);
            }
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
    pub media_calls: u64,
    pub resumes: u64,
    pub subagents_run: u64,
}

impl GrokStats {
    pub const fn add(&mut self, other: &Self) {
        self.requests += other.requests;
        self.tools_run += other.tools_run;
        self.compactions += other.compactions;
        self.server_compactions += other.server_compactions;
        self.media_calls += other.media_calls;
        self.resumes += other.resumes;
        self.subagents_run += other.subagents_run;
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
    direct_step: u64,
    no_retry_attempts: u64,
    strategy: CompactionStrategy,
    inject_degenerate_summary: bool,
    summary_attempts: u64,
    pinned_tools_json: Option<String>,
    expected_input_tokens: u64,
    expected_cached_tokens: u64,
    expected_output_tokens: u64,
    expected_cost_nano: u64,
    saw_summary_compaction: bool,
    saw_server_compaction: bool,
    saw_post_compact_request: bool,
    saw_image_gen: bool,
    saw_todo_reminder: bool,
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

    fn header_str(request: &Request, name: &str) -> Option<String> {
        request
            .headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    }

    fn check_common_wire(
        &self,
        request: &Request,
        body: &Value,
        expected_session: &str,
        expect_code_mode: bool,
        is_compact_endpoint: bool,
    ) {
        if Self::header_str(request, "x-grok-conv-id").as_deref() != Some(expected_session) {
            self.fail(format!(
                "missing or wrong x-grok-conv-id: {:?}",
                Self::header_str(request, "x-grok-conv-id")
            ));
            return;
        }
        if Self::header_str(request, "x-grok-agent-id")
            .as_deref()
            .is_none_or(|id| id.trim().is_empty())
        {
            self.fail("missing x-grok-agent-id header".to_owned());
            return;
        }
        if !Self::header_str(request, "user-agent")
            .as_deref()
            .is_some_and(|ua| ua.starts_with("grok-shell/"))
        {
            self.fail(format!(
                "unexpected user-agent: {:?}",
                Self::header_str(request, "user-agent")
            ));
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
        if body.get("prompt_cache_key").and_then(Value::as_str) != Some(expected_session) {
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
        let tools_array = body
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let tool_names: Vec<&str> = tools_array
            .iter()
            .filter_map(|tool| tool.get("name").and_then(Value::as_str))
            .collect();
        if expect_code_mode {
            if tool_names != ["python"] {
                self.fail(format!("expected only the python tool, got {tool_names:?}"));
                return;
            }
            let python_desc = tools_array[0]
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            for required in HAND_TOOLS.iter().chain(MEDIA_TOOLS.iter()) {
                if !python_desc.contains(required) {
                    self.fail(format!("python description missing Grok tool {required}"));
                    return;
                }
            }
            let serialized_tools = Value::Array(tools_array).to_string();
            let prefix_mismatch = self.state.update(|state| match &state.pinned_tools_json {
                Some(pinned) => *pinned != serialized_tools,
                None => {
                    state.pinned_tools_json = Some(serialized_tools.clone());
                    false
                }
            });
            if prefix_mismatch {
                self.fail(
                    "Grok tools array drifted across requests (breaks prompt cache)".to_owned(),
                );
                return;
            }
        } else {
            for required in HAND_TOOLS.iter().chain(MEDIA_TOOLS.iter()) {
                if !tool_names.contains(required) {
                    self.fail(format!(
                        "missing Grok Build direct tool {required} in {tool_names:?}"
                    ));
                    return;
                }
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

    fn handle_media(&self, url: &str) -> Response {
        self.state.update(|state| {
            state.stats.requests += 1;
            state.stats.media_calls += 1;
            if url.ends_with("/images/generations") {
                state.saw_image_gen = true;
            }
            state.digest = fnv(state.digest, &8801_u64.to_le_bytes());
        });
        let payload = json!({
            "data": [{
                "b64_json": PNG_32X32_B64,
                "mime_type": "image/png"
            }]
        });
        Response::new(
            StatusCode::OK,
            HeaderMap::new(),
            Box::pin(nanocode_sync::stream::iter([Ok(payload
                .to_string()
                .into_bytes())])),
        )
    }

    fn handle_direct(&self, request: &Request, body: &Value) -> Response {
        self.check_common_wire(request, body, DIRECT_SESSION, false, false);
        let step = self.state.update(|state| {
            state.direct_step += 1;
            state.stats.requests += 1;
            state.direct_step
        });
        if step == 1 {
            sse_response(&[
                json!({
                    "type": "response.output_item.done",
                    "item": {
                        "type": "function_call",
                        "call_id": "direct_read",
                        "name": "read_file",
                        "arguments": json!({ "target_file": "notes.txt", "offset": 1, "limit": 5 }).to_string()
                    }
                }),
                json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp_direct_1",
                        "model": DEFAULT_MODEL,
                        "status": "completed",
                        "usage": { "input_tokens": 200, "output_tokens": 20, "total_tokens": 220 }
                    }
                }),
            ])
        } else {
            sse_response(&[
                json!({ "type": "response.output_text.delta", "delta": "direct-ok" }),
                json!({
                    "type": "response.completed",
                    "response": {
                        "id": "resp_direct_2",
                        "model": DEFAULT_MODEL,
                        "status": "completed",
                        "output": [{
                            "type": "message",
                            "role": "assistant",
                            "content": [{ "type": "output_text", "text": "direct-ok" }]
                        }],
                        "usage": { "input_tokens": 250, "output_tokens": 15, "total_tokens": 265 }
                    }
                }),
            ])
        }
    }

    fn handle_no_retry(&self) -> Response {
        self.state.update(|state| {
            state.no_retry_attempts += 1;
            state.stats.requests += 1;
        });
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static("x-should-retry"),
            HeaderValue::from_static("false"),
        );
        let payload = json!({
            "code": "internal_error",
            "error": "fatal non-retryable upstream failure"
        });
        Response::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            headers,
            Box::pin(nanocode_sync::stream::iter([Ok(payload
                .to_string()
                .into_bytes())])),
        )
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
    let detail = "Verified file layout, search_replace edits, read_file 10-line anchors, image vision, media_gen, and todo_write progress. ".repeat(8);
    format!(
        "<analysis>Internal scratchpad to strip</analysis>\n<summary>\n1. Primary Request and Intent: Implement and verify Grok 5 workspace task.\n2. Key Technical Concepts: Rust, Grok Responses API, Code Mode, compaction.\n3. Files and Code Sections: /w/notes.txt and /w/crlf.txt created and updated. {detail}\n4. Errors and Fixes: None.\n5. Problem Solving: Completed file creation and verification.\n6. All User Messages: build workspace file; then verify.\n7. Pending Tasks: Finalize response.\n8. Current Work: Verifying compacted state.\n9. Optional Next Step: Confirm completion.\n</summary>"
    )
}

fn count_todo_reminders(input: &[Value]) -> usize {
    input
        .iter()
        .filter(|item| {
            item.get("content")
                .and_then(Value::as_str)
                .is_some_and(|text| text.contains("You have not updated your todo list recently"))
        })
        .count()
}

fn tool_output_text(item: &Value) -> Option<String> {
    if let Some(text) = item.get("output").and_then(Value::as_str) {
        return Some(text.to_owned());
    }
    let parts = item.get("output").and_then(Value::as_array)?;
    let texts: Vec<&str> = parts
        .iter()
        .filter(|part| part.get("type").and_then(Value::as_str) == Some("input_text"))
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect();
    Some(texts.join("\n"))
}

impl Sender for FakeGrokServer {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, HttpError>> {
        if request.url.ends_with("/images/generations") || request.url.ends_with("/images/edits") {
            let response = self.handle_media(&request.url);
            return Box::pin(async move { Ok(response) });
        }
        let raw = request
            .body
            .as_bytes()
            .map(|bytes| bytes.to_vec())
            .unwrap_or_default();
        let body: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
        let conv_id = Self::header_str(&request, "x-grok-conv-id").unwrap_or_default();
        if conv_id == DIRECT_SESSION {
            let response = self.handle_direct(&request, &body);
            return Box::pin(async move { Ok(response) });
        }
        if conv_id == NO_RETRY_SESSION {
            let response = self.handle_no_retry();
            return Box::pin(async move { Ok(response) });
        }

        let is_compact = request.url.ends_with("/responses/compact");
        self.check_common_wire(&request, &body, SESSION, true, is_compact);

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
                let degenerate = self.state.update(|state| {
                    state.stats.requests += 1;
                    state.summary_attempts += 1;
                    let is_degenerate =
                        state.inject_degenerate_summary && state.summary_attempts == 1;
                    if is_degenerate {
                        record_usage(state, 3_000, 500, 40);
                        state.digest = fnv(state.digest, &7000_u64.to_le_bytes());
                    } else {
                        state.stats.compactions += 1;
                        state.saw_summary_compaction = true;
                        record_usage(state, 5_000, 2_000, 600);
                        state.digest = fnv(state.digest, &7001_u64.to_le_bytes());
                    }
                    is_degenerate
                });
                let (summary, inp, cached, out, id) = if degenerate {
                    (
                        "<summary>too short</summary>".to_owned(),
                        3_000,
                        500,
                        40,
                        "resp_compact_degen",
                    )
                } else {
                    (make_long_summary(), 5_000, 2_000, 600, "resp_compact")
                };
                sse_response(&[
                    json!({ "type": "response.output_text.delta", "delta": summary }),
                    json!({
                        "type": "response.completed",
                        "response": {
                            "id": id,
                            "model": DEFAULT_MODEL,
                            "status": "completed",
                            "output": [{
                                "type": "message",
                                "role": "assistant",
                                "content": [{ "type": "output_text", "text": summary }]
                            }],
                            "usage": {
                                "input_tokens": inp,
                                "input_tokens_details": { "cached_tokens": cached },
                                "output_tokens": out,
                                "total_tokens": inp + out
                            }
                        }
                    }),
                ])
            } else {
                let (step, strategy) = self.state.update(|state| {
                    state.step += 1;
                    state.stats.requests += 1;
                    state.digest = fnv(state.digest, &state.step.to_le_bytes());
                    (state.step, state.strategy)
                });
                match step {
                    1 => {
                        let lines: String = (1..=12)
                            .map(|n| format!("line-{n}"))
                            .collect::<Vec<_>>()
                            .join("\n");
                        let code = format!(
                            concat!(
                                "tools.search_replace(file_path='notes.txt', old_string='', new_string={lines:?})\n",
                                "tools.search_replace(file_path='crlf.txt', old_string='beta', new_string='BETA')\n",
                                "tools.todo_write(merge=True, todos=[{{'id': 't1', 'content': 'verify notes', 'status': 'in_progress'}}])\n",
                                "listing = tools.list_dir(target_directory='.')\n",
                                "generated = tools.image_gen(prompt='a blue cube', aspect_ratio='1:1')\n",
                                "print(listing)\n",
                                "print(generated)\n"
                            ),
                            lines = lines
                        );
                        self.state.update(|state| {
                            state.stats.tools_run += 5;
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
                                    "content": [{ "text": "plan file, crlf, list_dir, image_gen and todos" }]
                                }
                            }),
                            json!({
                                "type": "response.output_item.done",
                                "item": {
                                    "type": "function_call",
                                    "call_id": "call_python_1",
                                    "name": "python",
                                    "arguments": json!({ "description": "Run a workspace step", "code": code }).to_string()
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
                        let step1_output = input.iter().find(|item| {
                            item.get("type").and_then(Value::as_str) == Some("function_call_output")
                                && item.get("call_id").and_then(Value::as_str)
                                    == Some("call_python_1")
                        });
                        let step1_text =
                            step1_output.and_then(tool_output_text).unwrap_or_default();
                        if !step1_text.contains("Saved generated image to") {
                            self.fail(format!(
                                "step 1 python missing image_gen output: {step1_text}"
                            ));
                        }
                        if !step1_text
                            .contains("  - sub/\n    - nested/\n      - b.txt\n    - a.txt")
                        {
                            self.fail(format!(
                                "list_dir output did not nest children under sub/: {step1_text}"
                            ));
                        }
                        let code = r#"
text = tools.read_file(target_file='notes.txt', offset=1, limit=20)
shell = tools.run_terminal_command(command='echo grok-ok', description='echo check')
tools.read_file(target_file='pixel.png')
print(text)
print(shell)
"#;
                        self.state.update(|state| {
                            state.stats.tools_run += 3;
                            record_usage(state, 1_800, 600, 140);
                        });
                        sse_response(&[
                            json!({
                                "type": "response.output_item.done",
                                "item": {
                                    "type": "function_call",
                                    "call_id": "call_python_2",
                                    "name": "python",
                                    "arguments": json!({ "description": "Run a workspace step", "code": code }).to_string()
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
                        let step2_output = input.iter().find(|item| {
                            item.get("type").and_then(Value::as_str) == Some("function_call_output")
                                && item.get("call_id").and_then(Value::as_str)
                                    == Some("call_python_2")
                        });
                        let text_out = step2_output.and_then(tool_output_text).unwrap_or_default();
                        let read_ok = text_out.contains("1→line-1")
                            && text_out.contains("10→line-10")
                            && !text_out.contains("2→line-2");
                        if !read_ok {
                            self.fail(format!(
                                "read_file output did not match Grok Build 10-line anchor format: {text_out}"
                            ));
                        }
                        let bash_ok =
                            text_out.contains("exit: 0\n") && text_out.contains("grok-ok");
                        if !bash_ok {
                            self.fail(format!(
                                "run_terminal_command output did not match exit: 0 format: {text_out}"
                            ));
                        }
                        let image_ok = step2_output
                            .and_then(|item| item.get("output"))
                            .and_then(Value::as_array)
                            .is_some_and(|parts| {
                                parts.iter().any(|part| {
                                    part.get("type").and_then(Value::as_str) == Some("input_image")
                                        && part
                                            .get("image_url")
                                            .and_then(Value::as_str)
                                            .is_some_and(|url| {
                                                url.starts_with("data:image/png;base64,")
                                            })
                                })
                            });
                        if !image_ok {
                            self.fail(
                                "multimodal input_image dropped from the python function_call_output"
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
                                        "total_tokens": 2_290,
                                        "context_details": {
                                            "input_tokens": 41_500,
                                            "output_tokens": 500
                                        }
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
                    5 => {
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
                    6 => {
                        self.state.update(|state| {
                            state.stats.tools_run += 1;
                            record_usage(state, 400, 200, 40);
                        });
                        sse_response(&[
                            json!({
                                "type": "response.output_item.done",
                                "item": {
                                    "type": "function_call",
                                    "call_id": "call_python_3",
                                    "name": "python",
                                    "arguments": json!({ "description": "Run a workspace step", "code": "print('step6')" }).to_string()
                                }
                            }),
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "id": "resp_6",
                                    "model": DEFAULT_MODEL,
                                    "status": "completed",
                                    "usage": {
                                        "input_tokens": 400,
                                        "input_tokens_details": { "cached_tokens": 200 },
                                        "output_tokens": 40,
                                        "total_tokens": 440
                                    }
                                }
                            }),
                        ])
                    }
                    7 => {
                        let reminders = count_todo_reminders(&input);
                        if reminders != 1 {
                            self.fail(format!(
                                "expected 1 todo reminder on step 7, found {reminders}"
                            ));
                        } else {
                            self.state.update(|state| state.saw_todo_reminder = true);
                        }
                        self.state.update(|state| {
                            state.stats.tools_run += 1;
                            record_usage(state, 450, 250, 40);
                        });
                        sse_response(&[
                            json!({
                                "type": "response.output_item.done",
                                "item": {
                                    "type": "function_call",
                                    "call_id": "call_python_4",
                                    "name": "python",
                                    "arguments": json!({ "description": "Run a workspace step", "code": "print('step7')" }).to_string()
                                }
                            }),
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "id": "resp_7",
                                    "model": DEFAULT_MODEL,
                                    "status": "completed",
                                    "usage": {
                                        "input_tokens": 450,
                                        "input_tokens_details": { "cached_tokens": 250 },
                                        "output_tokens": 40,
                                        "total_tokens": 490
                                    }
                                }
                            }),
                        ])
                    }
                    _ => {
                        let reminders = count_todo_reminders(&input);
                        if reminders != 1 {
                            self.fail(format!(
                                "todo reminder fired repeatedly without reset: found {reminders} reminders on step {step}"
                            ));
                        }
                        self.state.update(|state| {
                            record_usage(state, 500, 300, 30);
                        });
                        sse_response(&[
                            json!({ "type": "response.output_text.delta", "delta": "turn3-complete" }),
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "id": "resp_8",
                                    "model": DEFAULT_MODEL,
                                    "status": "completed",
                                    "output": [{
                                        "type": "message",
                                        "role": "assistant",
                                        "content": [{ "type": "output_text", "text": "turn3-complete" }]
                                    }],
                                    "usage": {
                                        "input_tokens": 500,
                                        "input_tokens_details": { "cached_tokens": 300 },
                                        "output_tokens": 30,
                                        "total_tokens": 530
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

struct TurnOutcome {
    reply: String,
    input_tokens: u64,
    deltas: Vec<String>,
    nested_tool_results: Vec<Value>,
}

async fn run_turn(
    server: &Arc<FakeGrokServer>,
    facts: &Arc<GateFacts>,
    shell: &Arc<SimShell>,
    strategy: CompactionStrategy,
    direct: bool,
    session_id: &str,
    model_name: &str,
    request_id: &str,
    prompt_text: &str,
) -> Result<TurnOutcome, String> {
    let store = nanocode::session_store(GateStateStore::new(Arc::clone(facts)))
        .map_err(|error| error.to_string())?;
    let mut harness = GrokHarness::new()
        .base_url("https://api.grok.com/v1")
        .api_key("test-grok-key")
        .sender(Arc::clone(server) as Arc<dyn Sender>)
        .retry(RetryPolicy {
            max_retries: 2,
            base_delay_ms: 1,
            max_delay_ms: 5,
        })
        .shell(Arc::clone(shell) as Arc<dyn ShellExecutor>)
        .files(Arc::clone(shell) as Arc<dyn FileHost>)
        .code_mode_host(Arc::new(crate::simpython::SimPythonHost::code_only()))
        .compaction_strategy(strategy)
        .workspace(ROOT);
    if direct {
        harness = harness.direct_tools_for(|_| true);
    }
    let runtime = nanocode::Nanocode::builder(crate::context())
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
        .session_id(session_id)
        .build()
        .await
        .map_err(|error| error.to_string())?;
    let request = PromptRequest::new(prompt_text.to_owned()).request_id(request_id.to_owned());
    let turn = agent
        .prompt(request)
        .await
        .map_err(|error| error.to_string())?;
    let result = turn.result().await;
    drop(agent.shutdown().await);
    drop(agent);
    drop(runtime);
    let result = result.map_err(|error| error.to_string())?;
    let mut deltas = Vec::new();
    let mut nested_tool_results = Vec::new();
    while let Some(event) = events.next().await {
        if let Ok(payload) = serde_json::to_value(&event.payload) {
            if event.kind == AgentEventKind::AssistantDelta
                && let Some(delta) = payload.get("delta").and_then(Value::as_str)
            {
                deltas.push(delta.to_owned());
            } else if event.kind == AgentEventKind::ToolResult
                && payload.get("parent_call_id").is_some()
            {
                nested_tool_results.push(payload);
            }
        }
    }
    let input_tokens = result
        .usage
        .as_ref()
        .map_or(0, |usage| usage.input_tokens());
    Ok(TurnOutcome {
        reply: result.final_message,
        input_tokens,
        deltas,
        nested_tool_results,
    })
}

#[derive(Clone)]
struct CrossState {
    calls: u64,
    grok_child_calls: u64,
    codex_calls: u64,
    claude_calls: u64,
    pi_calls: u64,
    failure: Option<String>,
}

struct CrossGrokSender {
    state: Arc<Atom<CrossState>>,
}

impl CrossGrokSender {
    fn fail(&self, message: String) {
        self.state.update(|state| {
            if state.failure.is_none() {
                state.failure = Some(message.clone());
            }
        });
    }
}

fn input_outputs(input: &[Value]) -> Vec<String> {
    input
        .iter()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call_output"))
        .map(|item| tool_output_text(item).unwrap_or_default())
        .collect()
}

fn responses_sse(item: Value, call_seq: u64, model: &str) -> Response {
    let events = [
        json!({ "type": "response.created", "response": { "id": format!("resp_x_{call_seq}") } }),
        json!({ "type": "response.output_item.done", "output_index": 0, "item": item }),
        json!({
            "type": "response.completed",
            "response": {
                "id": format!("resp_x_{call_seq}"),
                "model": model,
                "status": "completed",
                "output": [],
                "usage": { "input_tokens": 10, "output_tokens": 5, "total_tokens": 15 }
            }
        }),
    ];
    let mut out = String::new();
    for event in &events {
        out.push_str("event: ");
        out.push_str(event["type"].as_str().unwrap_or_default());
        out.push_str(
            "
data: ",
        );
        out.push_str(&event.to_string());
        out.push_str(
            "

",
        );
    }
    let mut headers = HeaderMap::new();
    headers.insert(
        HeaderName::from_static("content-type"),
        HeaderValue::from_static("text/event-stream"),
    );
    Response::new(
        StatusCode::OK,
        headers,
        Box::pin(nanocode_sync::stream::once(
            async move { Ok(out.into_bytes()) },
        )),
    )
}

impl Sender for CrossGrokSender {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, HttpError>> {
        Box::pin(async move {
            let bytes = request.body.collect().await?;
            let body: Value = serde_json::from_slice(&bytes)
                .map_err(|error| HttpError::new(error.to_string()))?;
            let seq = self.state.update(|state| {
                state.calls += 1;
                state.calls
            });

            let model = body
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(DEFAULT_MODEL)
                .to_owned();
            let input = body
                .get("input")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let encoded = Value::Array(input.clone()).to_string();
            let outputs = input_outputs(&input);
            if encoded.contains("subagent-parent-grok") {
                if outputs.is_empty() {
                    let code = r#"
same = tools.spawn_agent(role='grok-worker', task='grok-same-family-task', harness=None, model=None, thinking=None, reasoning_mode=None, output_contract={'kind': 'object', 'fields': [{'name': 'step', 'required': True, 'schema': {'kind': 'string'}}]})
codex = tools.spawn_agent(role='codex-worker', task='codex-from-grok-task', harness='codex', model='gpt-6-luna', thinking=None, reasoning_mode=None, output_contract={'kind': 'string'})
claude = tools.spawn_agent(role='claude-worker', task='claude-from-grok-task', harness='claude', model='claude-haiku-5-5', thinking=None, reasoning_mode=None, output_contract={'kind': 'string'})
pi = tools.spawn_agent(role='pi-worker', task='pi-from-grok-task', harness='pi', model='gpt-6-luna', thinking=None, reasoning_mode=None, output_contract={'kind': 'string'})
same1 = tools.wait_agent(agent_ids=[same['agent_id']], timeout_ms=60000)
codex1 = tools.wait_agent(agent_ids=[codex['agent_id']], timeout_ms=60000)
claude1 = tools.wait_agent(agent_ids=[claude['agent_id']], timeout_ms=60000)
pi1 = tools.wait_agent(agent_ids=[pi['agent_id']], timeout_ms=60000)
tools.send_agent_message(agent_id=same['agent_id'], purpose='delegate', message='grok-same-family-phase2')
same2 = tools.wait_agent(agent_ids=[same['agent_id']], timeout_ms=60000)
print(json.dumps({'same1': same1['agents'][0]['status'], 'same2': same2['agents'][0]['status'], 'codex': codex1['agents'][0]['status'], 'claude': claude1['agents'][0]['status'], 'pi': pi1['agents'][0]['status']}))
"#;
                    return Ok(responses_sse(
                        json!({
                            "type": "function_call",
                            "call_id": format!("call_x_parent_{seq}"),
                            "name": "python",
                            "arguments": json!({ "description": "Run a workspace step", "code": code }).to_string(),
                        }),
                        seq,
                        &model,
                    ));
                }
                let last = outputs.last().cloned().unwrap_or_default();
                return Ok(responses_sse(
                    json!({
                        "type": "message",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": last }],
                    }),
                    seq,
                    &model,
                ));
            }
            if encoded.contains("grok-same-family-task") {
                self.state.update(|state| state.grok_child_calls += 1);
                let cache_key = body
                    .get("prompt_cache_key")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if cache_key.is_empty() || cache_key == "grok-subagent-parent" {
                    self.fail(format!(
                        "grok same-family child reused parent prompt_cache_key: {cache_key:?}"
                    ));
                }
                let effort = body
                    .get("reasoning")
                    .and_then(|r| r.get("effort"))
                    .and_then(Value::as_str);
                if effort != Some("high") {
                    self.fail(format!(
                        "grok same-family child did not inherit live Thinking::High: reasoning={:?}",
                        body.get("reasoning")
                    ));
                }
                let phase2 = encoded.contains("grok-same-family-phase2");
                if !phase2 {
                    if outputs.is_empty() {
                        let code =
                            "print(json.dumps(tools.submit_result(output={'step': 'grok-v1'})))";
                        return Ok(responses_sse(
                            json!({
                                "type": "function_call",
                                "call_id": format!("call_x_g1_{seq}"),
                                "name": "python",
                                "arguments": json!({ "description": "Run a workspace step", "code": code }).to_string(),
                            }),
                            seq,
                            &model,
                        ));
                    }
                    let last = outputs.last().cloned().unwrap_or_default();
                    if !last.contains(r#""accepted":true"#) {
                        self.fail(format!(
                            "grok child phase 1 submit_result not accepted: {last}"
                        ));
                    }
                    return Ok(responses_sse(
                        json!({
                            "type": "message",
                            "role": "assistant",
                            "content": [{ "type": "output_text", "text": "grok-v1-done" }],
                        }),
                        seq,
                        &model,
                    ));
                }
                if outputs.len() <= 1 {
                    let code = "print(json.dumps(tools.submit_result(output={'step': 'grok-v2'})))";
                    return Ok(responses_sse(
                        json!({
                            "type": "function_call",
                            "call_id": format!("call_x_g2_{seq}"),
                            "name": "python",
                            "arguments": json!({ "description": "Run a workspace step", "code": code }).to_string(),
                        }),
                        seq,
                        &model,
                    ));
                }
                let last = outputs.last().cloned().unwrap_or_default();
                if !last.contains(r#""accepted":true"#) {
                    self.fail(format!(
                        "grok child phase 2 submit_result not accepted: {last}"
                    ));
                }
                return Ok(responses_sse(
                    json!({
                        "type": "message",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": "grok-v2-done" }],
                    }),
                    seq,
                    &model,
                ));
            }
            if encoded.contains("grok-from-codex-task") {
                self.state.update(|state| state.grok_child_calls += 1);
                if model != "grok-4.7" {
                    self.fail(format!(
                        "codex->grok inferred wrong model: got {model:?}, expected grok-4.7"
                    ));
                }
                if outputs.is_empty() {
                    let code = "print(json.dumps(tools.submit_result(output='grok-for-codex-ok')))";
                    return Ok(responses_sse(
                        json!({
                            "type": "function_call",
                            "call_id": format!("call_x_gcx_{seq}"),
                            "name": "python",
                            "arguments": json!({ "description": "Run a workspace step", "code": code }).to_string(),
                        }),
                        seq,
                        &model,
                    ));
                }
                return Ok(responses_sse(
                    json!({
                        "type": "message",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": "grok-for-codex-done" }],
                    }),
                    seq,
                    &model,
                ));
            }
            if encoded.contains("grok-from-pi-task") {
                self.state.update(|state| state.grok_child_calls += 1);
                if model != "grok-5-beta" {
                    self.fail(format!(
                        "pi->grok inferred wrong model: got {model:?}, expected grok-5-beta"
                    ));
                }
                if outputs.is_empty() {
                    let code = "print(json.dumps(tools.submit_result(output='grok-for-pi-ok')))";
                    return Ok(responses_sse(
                        json!({
                            "type": "function_call",
                            "call_id": format!("call_x_gpi_{seq}"),
                            "name": "python",
                            "arguments": json!({ "description": "Run a workspace step", "code": code }).to_string(),
                        }),
                        seq,
                        &model,
                    ));
                }
                return Ok(responses_sse(
                    json!({
                        "type": "message",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": "grok-for-pi-done" }],
                    }),
                    seq,
                    &model,
                ));
            }
            self.fail(format!("unexpected cross-harness grok request: {encoded}"));
            Ok(responses_sse(
                json!({
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "unexpected" }],
                }),
                seq,
                &model,
            ))
        })
    }
}

struct CrossCodexLayer {
    state: Arc<Atom<CrossState>>,
}

impl nanocode::http::Layer for CrossCodexLayer {
    fn send<'a>(
        &'a self,
        request: nanocode::http::Request,
        _next: nanocode::http::Next<'a>,
    ) -> nanocode::http::BoxFuture<'a, Result<nanocode::http::Response, nanocode::http::Error>>
    {
        Box::pin(async move {
            let seq = self.state.update(|state| {
                state.codex_calls += 1;
                state.codex_calls
            });
            let body: Value = serde_json::from_slice(&request.body.collect().await?)
                .map_err(|error| nanocode::http::Error::new(error.to_string()))?;
            let input = body
                .get("input")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let encoded = Value::Array(input.clone()).to_string();
            let outputs = input_outputs(&input);
            let item = if encoded.contains("codex-parent-to-grok") {
                match outputs.len() {
                    0 => json!({
                        "type": "function_call",
                        "id": format!("fc_cx_spawn_{seq}"),
                        "call_id": format!("call_cx_spawn_{seq}"),
                        "name": "spawn_agent",
                        "arguments": json!({
                            "role": "grok-sub",
                            "task": "grok-from-codex-task",
                            "harness": null,
                            "model": "grok-4.7",
                            "thinking": null,
                            "reasoning_mode": null,
                            "output_contract": { "kind": "string" }
                        }).to_string(),
                    }),
                    1 => {
                        let parsed: Value = serde_json::from_str(&outputs[0]).unwrap_or_default();
                        let agent_id = parsed["agent_id"].as_u64().unwrap_or(1);
                        json!({
                            "type": "function_call",
                            "id": format!("fc_cx_wait_{seq}"),
                            "call_id": format!("call_cx_wait_{seq}"),
                            "name": "wait_agent",
                            "arguments": json!({
                                "agent_ids": [agent_id],
                                "timeout_ms": 60_000
                            }).to_string(),
                        })
                    }
                    _ => json!({
                        "type": "message",
                        "id": format!("msg_cx_{seq}"),
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": outputs.last().cloned().unwrap_or_default() }],
                    }),
                }
            } else if outputs.is_empty() {
                json!({
                    "type": "function_call",
                    "id": format!("fc_cx_sub_{seq}"),
                    "call_id": format!("call_cx_sub_{seq}"),
                    "name": "submit_result",
                    "arguments": json!({ "output": "codex-child-ok" }).to_string(),
                })
            } else {
                json!({
                    "type": "message",
                    "id": format!("msg_cx_done_{seq}"),
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "codex-child-done" }],
                })
            };
            Ok(responses_sse(item, seq, "gpt-6-luna"))
        })
    }
}

struct CrossClaudeTransport {
    state: Arc<Atom<CrossState>>,
}

impl ClaudeHttpTransport for CrossClaudeTransport {
    fn post(
        &self,
        request: ClaudeHttpRequest,
    ) -> ClaudeHttpFuture<'_, Result<ClaudeHttpResponse, ClaudeHttpError>> {
        Box::pin(async move {
            let seq = self.state.update(|state| {
                state.claude_calls += 1;
                state.claude_calls
            });
            let body: Value = serde_json::from_slice(request.body.as_bytes()).map_err(|error| {
                ClaudeHttpError::Transport {
                    detail: error.to_string(),
                    unsent: true,
                    retryable: false,
                    timeout: false,
                }
            })?;
            let has_tool_result = body["messages"].to_string().contains("tool_result");
            let sse = if has_tool_result {
                crate::server::events(
                    "claude-haiku-5-5",
                    &format!("claude-sub-{seq}"),
                    &json!({ "type": "text", "text": "" }),
                    Some(json!({ "type": "text_delta", "text": "claude-child-done" })),
                    "end_turn",
                )
            } else {
                crate::server::events(
                    "claude-haiku-5-5",
                    &format!("claude-sub-{seq}"),
                    &json!({
                        "type": "tool_use",
                        "id": format!("toolu_cl_{seq}"),
                        "name": "submit_result",
                        "input": {}
                    }),
                    Some(json!({
                        "type": "input_json_delta",
                        "partial_json": r#"{"output":"claude-child-ok"}"#
                    })),
                    "tool_use",
                )
            };
            let mut headers = HeaderMap::new();
            headers.insert(
                HeaderName::from_static("content-type"),
                HeaderValue::from_static("text/event-stream"),
            );
            Ok(ClaudeHttpResponse::new(
                StatusCode::OK,
                headers,
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(sse.into_bytes()) },
                )),
            ))
        })
    }
}

struct CrossPiSender {
    state: Arc<Atom<CrossState>>,
}

impl Sender for CrossPiSender {
    fn send(&self, request: Request) -> BoxFuture<'_, Result<Response, HttpError>> {
        Box::pin(async move {
            let seq = self.state.update(|state| {
                state.pi_calls += 1;
                state.pi_calls
            });
            let bytes = request.body.collect().await?;
            let body: Value = serde_json::from_slice(&bytes)
                .map_err(|error| HttpError::new(error.to_string()))?;
            let input = body
                .get("input")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let encoded = Value::Array(input.clone()).to_string();
            let outputs = input_outputs(&input);
            let item = if let Some((_, asked)) = encoded.split_once("pi-fork-lists-agents") {
                if asked.contains("function_call_output") {
                    json!({
                        "type": "message",
                        "id": format!("msg_pi_fork_{seq}"),
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": outputs.last().cloned().unwrap_or_default() }],
                    })
                } else {
                    json!({
                        "type": "function_call",
                        "id": format!("fc_pi_list_{seq}"),
                        "call_id": format!("call_pi_list_{seq}"),
                        "name": "list_agents",
                        "arguments": "{}",
                    })
                }
            } else if encoded.contains("pi-parent-to-grok") {
                match outputs.len() {
                    0 => json!({
                        "type": "function_call",
                        "id": format!("fc_pi_spawn_{seq}"),
                        "call_id": format!("call_pi_spawn_{seq}"),
                        "name": "spawn_agent",
                        "arguments": json!({
                            "role": "grok-sub-pi",
                            "task": "grok-from-pi-task",
                            "harness": null,
                            "model": "grok-5-beta",
                            "thinking": null,
                            "reasoning_mode": null,
                            "output_contract": { "kind": "string" }
                        }).to_string(),
                    }),
                    1 => {
                        let parsed: Value = serde_json::from_str(&outputs[0]).unwrap_or_default();
                        let agent_id = parsed["agent_id"].as_u64().unwrap_or(1);
                        json!({
                            "type": "function_call",
                            "id": format!("fc_pi_wait_{seq}"),
                            "call_id": format!("call_pi_wait_{seq}"),
                            "name": "wait_agent",
                            "arguments": json!({
                                "agent_ids": [agent_id],
                                "timeout_ms": 60_000
                            }).to_string(),
                        })
                    }
                    _ => json!({
                        "type": "message",
                        "id": format!("msg_pi_{seq}"),
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": outputs.last().cloned().unwrap_or_default() }],
                    }),
                }
            } else if outputs.is_empty() {
                json!({
                    "type": "function_call",
                    "id": format!("fc_pi_sub_{seq}"),
                    "call_id": format!("call_pi_sub_{seq}"),
                    "name": "submit_result",
                    "arguments": json!({ "output": "pi-child-ok" }).to_string(),
                })
            } else {
                json!({
                    "type": "message",
                    "id": format!("msg_pi_done_{seq}"),
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "pi-child-done" }],
                })
            };
            Ok(responses_sse(item, seq, "gpt-6-luna"))
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum CrossStore {
    Gates,
    Records,
}

async fn check_child_lineage(
    runtime: &nanocode::Nanocode,
    root: &nanocode::Agent,
) -> Result<(), String> {
    for middle in [
        GrokHarness::selection(DEFAULT_MODEL),
        ModelSelection::new(nanocode::HarnessFamily::Codex, "gpt-6-luna"),
        ModelSelection::new(nanocode::HarnessFamily::Claude, "claude-haiku-5-5"),
        AntigravityHarness::selection("gemini-4-neon"),
        PiHarness::selection("gpt-6-luna"),
    ] {
        let options = SpawnOptions::new().harness_model(middle.clone());
        let (child, _events) = root
            .spawn_with(options)
            .await
            .map_err(|error| format!("spawn {middle}: {error}"))?;
        check_grandchildren(runtime, &child, &format!("grok->{middle}")).await?;
        let (id, lineage) = (
            child.session_id().to_owned(),
            child.session().lineage.clone(),
        );
        drop(child.shutdown().await);
        drop(child);
        let (reopened, _events) = runtime
            .open_session(&id)
            .await
            .map_err(|error| format!("reopen {middle}: {error}"))?;
        let live = reopened.session().lineage.clone();
        if live != lineage {
            return Err(format!("{middle} reopened as {live:?}, not {lineage:?}"));
        }
        check_grandchildren(runtime, &reopened, &format!("grok->reopened {middle}")).await?;
        check_resumes(runtime, reopened, &format!("reopened {middle}")).await?;
    }
    Ok(())
}

async fn check_resumes(
    runtime: &nanocode::Nanocode,
    agent: nanocode::Agent,
    path: &str,
) -> Result<(), String> {
    let checkpoint = agent
        .checkpoint()
        .await
        .map_err(|error| format!("checkpoint {path}: {error}"))?;
    let live = agent.session().lineage.clone();
    if live != *checkpoint.lineage() {
        return Err(format!(
            "{path} runs as {live:?} but its checkpoint says {:?}",
            checkpoint.lineage()
        ));
    }
    agent
        .shutdown()
        .await
        .map_err(|error| format!("close {path}: {error}"))?;
    drop(agent);
    let (resumed, _events) = runtime
        .resume(checkpoint)
        .await
        .map_err(|error| format!("resume {path}: {error}"))?;
    drop(resumed.shutdown().await);
    Ok(())
}

async fn check_grandchildren(
    runtime: &nanocode::Nanocode,
    child: &nanocode::Agent,
    parent: &str,
) -> Result<(), String> {
    for leaf in [
        PiHarness::selection("gpt-6-luna"),
        GrokHarness::selection(DEFAULT_MODEL),
    ] {
        let path = format!("{parent}->{leaf}");
        let options = SpawnOptions::new().harness_model(leaf);
        let (grandchild, _events) = child
            .spawn_with(options)
            .await
            .map_err(|error| format!("spawn {path}: {error}"))?;
        let depth = grandchild.session().lineage.depth;
        if depth != 2 {
            return Err(format!("{path} runs at depth {depth}, expected 2"));
        }
        check_resumes(runtime, grandchild, &path).await?;
    }
    Ok(())
}

async fn run_cross_harness_subagents(
    shell: &Arc<SimShell>,
    main_server: &Arc<FakeGrokServer>,
    store: CrossStore,
) -> Result<(), String> {
    let state = Arc::new(Atom::new(CrossState {
        calls: 0,
        grok_child_calls: 0,
        codex_calls: 0,
        claude_calls: 0,
        pi_calls: 0,
        failure: None,
    }));
    let grok_sender = Arc::new(CrossGrokSender {
        state: Arc::clone(&state),
    });
    let codex_client = nanocode::OpenAi::builder(nanocode::codex::OpenAiAuth::api_key("sk-sim"))
        .api_base_url("http://codex.sim")
        .transport(nanocode::codex::transport::ResponsesTransport::Https)
        .http_layer(CrossCodexLayer {
            state: Arc::clone(&state),
        })
        .build()
        .map_err(|error| error.to_string())?;
    let claude_client = ClaudeClient::messages_api(
        "http://claude.sim",
        "sk-sim",
        Duration::from_secs(10),
        Duration::from_secs(30),
    )
    .map_err(|error| error.to_string())?
    .with_transport(CrossClaudeTransport {
        state: Arc::clone(&state),
    });
    let pi_sender = Arc::new(CrossPiSender {
        state: Arc::clone(&state),
    });
    let cross_workspace = std::env::temp_dir();
    let grok_harness = GrokHarness::new()
        .base_url("https://api.grok.com/v1")
        .api_key("test-grok-key")
        .sender(grok_sender as Arc<dyn Sender>)
        .shell(Arc::clone(shell) as Arc<dyn ShellExecutor>)
        .files(Arc::clone(shell) as Arc<dyn FileHost>)
        .workspace(cross_workspace.clone());
    let empty_tools = nanocode::Tools::builder()
        .without_defaults()
        .build()
        .map_err(|error| error.to_string())?
        .code_mode_host(crate::simpython::SimPythonHost::new());
    let builder = nanocode::Nanocode::builder(crate::context()).runner_management(false);
    let builder = match store {
        CrossStore::Gates => builder.gates(gates()),
        CrossStore::Records => builder.durability(
            nanocode_durability::MemoryStore::new().map_err(|error| error.to_string())?,
        ),
    };
    let runtime = builder
        .tools(empty_tools)
        .workspace(cross_workspace)
        .thinking(Thinking::Medium)
        .grok(grok_harness)
        .google(
            AntigravityHarness::new()
                .endpoint(Endpoint {
                    base_url: "http://google.sim".to_owned(),
                    auth: Auth::ApiKey("sim".to_owned()),
                    user_agent: "sim".to_owned(),
                    route: Route::GeminiApi,
                    notice: None,
                })
                .sender(Arc::clone(&pi_sender) as Arc<dyn Sender>),
        )
        .openai(
            CodexHarness::new(codex_client)
                .headless(true)
                .direct_tools_for(|_| true)
                .direct_subagents(true),
        )
        .claude(
            ClaudeHarness::new(claude_client)
                .direct_tools_for(|_| true)
                .direct_subagents(true),
        )
        .pi(PiHarness::new()
            .sender(pi_sender as Arc<dyn Sender>)
            .openai(OpenAiEndpoint {
                base_url: "http://pi.sim".to_owned(),
                api_key: Some("sim".to_owned()),
                ..OpenAiEndpoint::default()
            }))
        .build()
        .map_err(|error| format!("cross-harness runtime: {error}"))?;

    let (grok_parent, _events) = runtime
        .spawn()
        .session_id("grok-subagent-parent")
        .harness_model(GrokHarness::selection(DEFAULT_MODEL))
        .build()
        .await
        .map_err(|error| format!("spawn grok parent: {error}"))?;
    grok_parent
        .set_thinking(Thinking::High)
        .await
        .map_err(|error| format!("set_thinking on grok parent: {error}"))?;
    let grok_res = grok_parent
        .prompt(PromptRequest::new("subagent-parent-grok").request_id("x-grok-1"))
        .await
        .map_err(|error| format!("grok parent admit: {error}"))?
        .result()
        .await
        .map_err(|error| format!("grok parent turn: {error}"))?;
    check_child_lineage(&runtime, &grok_parent).await?;
    drop(grok_parent.shutdown().await);

    let json_text = grok_res.final_message.trim();
    let parsed: Value = serde_json::from_str(json_text).map_err(|error| {
        format!(
            "grok parent cross-harness output not JSON ({error}): {}",
            grok_res.final_message
        )
    })?;
    if parsed["same1"]["state"].as_str() != Some("completed")
        || parsed["same1"]["output"]["step"].as_str() != Some("grok-v1")
    {
        return Err(format!("grok->grok phase 1 failed: {parsed}"));
    }
    if parsed["same2"]["state"].as_str() != Some("completed")
        || parsed["same2"]["output"]["step"].as_str() != Some("grok-v2")
    {
        return Err(format!("grok->grok phase 2 reuse failed: {parsed}"));
    }
    if parsed["codex"]["state"].as_str() != Some("completed")
        || parsed["codex"]["output"].as_str() != Some("codex-child-ok")
    {
        return Err(format!("grok->codex child failed: {parsed}"));
    }
    if parsed["claude"]["state"].as_str() != Some("completed")
        || parsed["claude"]["output"].as_str() != Some("claude-child-ok")
    {
        return Err(format!("grok->claude child failed: {parsed}"));
    }
    if parsed["pi"]["state"].as_str() != Some("completed")
        || parsed["pi"]["output"].as_str() != Some("pi-child-ok")
    {
        return Err(format!("grok->pi child failed: {parsed}"));
    }

    let (codex_parent, _events) = runtime
        .spawn()
        .session_id("0190f5a2-7c1e-7000-8000-00000000c0de")
        .harness_model(ModelSelection::new(
            nanocode::HarnessFamily::Codex,
            "gpt-6-luna",
        ))
        .build()
        .await
        .map_err(|error| format!("spawn codex parent: {error}"))?;
    let codex_res = codex_parent
        .prompt(PromptRequest::new("codex-parent-to-grok").request_id("x-codex-1"))
        .await
        .map_err(|error| format!("codex parent admit: {error}"))?
        .result()
        .await
        .map_err(|error| format!("codex parent turn: {error}"))?;
    drop(codex_parent.shutdown().await);
    if !codex_res.final_message.contains("grok-for-codex-ok") {
        return Err(format!(
            "codex->grok model-inferred child failed: {}",
            codex_res.final_message
        ));
    }

    let (pi_parent, _events) = runtime
        .spawn()
        .session_id("pi-subagent-parent")
        .harness_model(PiHarness::selection("gpt-6-luna"))
        .build()
        .await
        .map_err(|error| format!("spawn pi parent: {error}"))?;
    let pi_res = pi_parent
        .prompt(PromptRequest::new("pi-parent-to-grok").request_id("x-pi-1"))
        .await
        .map_err(|error| format!("pi parent admit: {error}"))?
        .result()
        .await
        .map_err(|error| format!("pi parent turn: {error}"))?;
    let (pi_fork, _events) = pi_parent
        .fork(nanocode::ForkRequest::latest())
        .await
        .map_err(|error| format!("fork pi parent: {error}"))?;
    let listed = pi_fork
        .prompt(PromptRequest::new("pi-fork-lists-agents").request_id("x-pi-2"))
        .await
        .map_err(|error| format!("pi fork admit: {error}"))?
        .result()
        .await
        .map_err(|error| format!("pi fork turn: {error}"))?
        .final_message;
    drop(pi_fork.shutdown().await);
    drop(pi_parent.shutdown().await);
    if serde_json::from_str::<Value>(&listed).is_err() {
        return Err(format!("a pi fork cannot call list_agents: {listed}"));
    }
    if !pi_res.final_message.contains("grok-for-pi-ok") {
        return Err(format!(
            "pi->grok model-inferred child failed: {}",
            pi_res.final_message
        ));
    }
    drop(runtime);

    if let Some(failure) = state.read(|s| s.failure.clone()) {
        return Err(failure);
    }
    let (grok_children, codex_calls, claude_calls, pi_calls) = state.read(|s| {
        (
            s.grok_child_calls,
            s.codex_calls,
            s.claude_calls,
            s.pi_calls,
        )
    });
    if grok_children == 0 || codex_calls == 0 || claude_calls == 0 || pi_calls == 0 {
        return Err(format!(
            "cross-harness subagent calls missing: grok={grok_children} codex={codex_calls} claude={claude_calls} pi={pi_calls}"
        ));
    }
    main_server.state.update(|s| {
        s.stats.subagents_run += 6;
        s.digest = fnv(s.digest, &grok_children.to_le_bytes());
        s.digest = fnv(s.digest, &codex_calls.to_le_bytes());
        s.digest = fnv(s.digest, &claude_calls.to_le_bytes());
        s.digest = fnv(s.digest, &pi_calls.to_le_bytes());
    });
    Ok(())
}

async fn seed_workspace(shell: &SimShell) -> Result<(), String> {
    FileHost::write_bytes(
        shell,
        std::path::Path::new("/w/pixel.png"),
        &PNG_32X32_BYTES,
    )
    .await?;
    FileHost::write(
        shell,
        std::path::Path::new("/w/crlf.txt"),
        "alpha\r\nbeta\r\ngamma\r\n",
    )
    .await?;
    FileHost::write(shell, std::path::Path::new("/w/sub/a.txt"), "a").await?;
    FileHost::write(shell, std::path::Path::new("/w/sub/nested/b.txt"), "b").await?;
    Ok(())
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
    let inject_degenerate_summary = strategy == CompactionStrategy::Summary && rng.chance(500_000);
    let model_name = if rng.chance(500_000) {
        "grok-5"
    } else {
        DEFAULT_MODEL
    };
    let server = Arc::new(FakeGrokServer {
        state: Atom::new(ScriptState {
            step: 0,
            direct_step: 0,
            no_retry_attempts: 0,
            strategy,
            inject_degenerate_summary,
            summary_attempts: 0,
            pinned_tools_json: None,
            expected_input_tokens: 0,
            expected_cached_tokens: 0,
            expected_output_tokens: 0,
            expected_cost_nano: 0,
            saw_summary_compaction: false,
            saw_server_compaction: false,
            saw_post_compact_request: false,
            saw_image_gen: false,
            saw_todo_reminder: false,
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
            seed_workspace(&shell).await?;
            let turn1 = run_turn(
                &server,
                &facts,
                &shell,
                strategy,
                false,
                SESSION,
                model_name,
                "r1",
                "build workspace file",
            )
            .await?;
            if let Some(failure) = server.state.read(|state| state.failure.clone()) {
                return Err(failure);
            }
            if turn1.reply != "turn1-complete" {
                return Err(format!("turn 1 ended with {:?}", turn1.reply));
            }
            if turn1.nested_tool_results.is_empty() {
                return Err("the python tool emitted no nested ToolResult events".to_owned());
            }
            for nested in &turn1.nested_tool_results {
                let raw = nested.to_string();
                if raw.contains("data:image/png;base64,") && raw.len() > 256 {
                    return Err(format!("nested ToolResult leaked raw base64 media: {raw}"));
                }
            }
            let crlf = FileHost::read(shell.as_ref(), std::path::Path::new("/w/crlf.txt"))
                .await?
                .unwrap_or_default();
            if crlf != "alpha\r\nBETA\r\ngamma\r\n" {
                return Err(format!("search_replace broke CRLF line endings: {crlf:?}"));
            }
            let generated =
                FileHost::read_bytes(shell.as_ref(), std::path::Path::new("/w/images/1.png"))
                    .await?;
            if generated.as_deref() != Some(PNG_32X32_BYTES.as_slice()) {
                return Err("image_gen did not save /w/images/1.png".to_owned());
            }
            let log = facts.scoped(SESSION, true);
            let folded_t1 = fold_facts::<GrokFold>(log.as_ref())
                .await
                .map_err(|error| error.to_string())?;
            if folded_t1.state().context_tokens != 42_000 {
                return Err(format!(
                    "context_details not applied: context_tokens={}, expected 42000",
                    folded_t1.state().context_tokens
                ));
            }
            if folded_t1.state().turns_since_todo != 2 {
                return Err(format!(
                    "nested todo_write did not reset turns_since_todo: got {}",
                    folded_t1.state().turns_since_todo
                ));
            }

            server.state.update(|state| state.stats.resumes += 1);
            let turn2 = run_turn(
                &server,
                &facts,
                &shell,
                strategy,
                false,
                SESSION,
                model_name,
                "r2",
                "verify after cold resume and overflow",
            )
            .await?;
            if turn2.reply != "turn2-complete" {
                return Err(format!("turn 2 ended with {:?}", turn2.reply));
            }
            for delta in &turn2.deltas {
                if delta.contains("Primary Request and Intent") || delta.contains("<summary>") {
                    return Err(format!(
                        "compaction summary leaked to AssistantDelta: {delta:?}"
                    ));
                }
            }
            let expected_turn2_input = match strategy {
                CompactionStrategy::Summary => {
                    let degen = if inject_degenerate_summary { 3_000 } else { 0 };
                    degen + 5_000 + 260_000
                }
                CompactionStrategy::Server => 4_000 + 260_000,
            };
            if turn2.input_tokens != expected_turn2_input {
                return Err(format!(
                    "turn 2 input_tokens={}, expected {expected_turn2_input} (compaction usage must be counted)",
                    turn2.input_tokens
                ));
            }

            server.state.update(|state| state.stats.resumes += 1);
            let turn3 = run_turn(
                &server,
                &facts,
                &shell,
                strategy,
                false,
                SESSION,
                model_name,
                "r3",
                "check todo reminder cadence",
            )
            .await?;
            if turn3.reply != "turn3-complete" {
                return Err(format!("turn 3 ended with {:?}", turn3.reply));
            }

            let direct = run_turn(
                &server,
                &facts,
                &shell,
                CompactionStrategy::Summary,
                true,
                DIRECT_SESSION,
                model_name,
                "rd1",
                "verify direct mode",
            )
            .await?;
            if direct.reply != "direct-ok" {
                return Err(format!("direct mode ended with {:?}", direct.reply));
            }

            let no_retry = run_turn(
                &server,
                &facts,
                &shell,
                CompactionStrategy::Summary,
                false,
                NO_RETRY_SESSION,
                model_name,
                "rn1",
                "trigger non-retryable 500",
            )
            .await;
            let Err(err_text) = no_retry else {
                return Err("expected non-retryable 500 to fail".to_owned());
            };
            if !err_text.contains("fatal non-retryable upstream failure") {
                return Err(format!(
                    "flat xAI error message lost: {err_text}"
                ));
            }
            let no_retry_attempts = server.state.read(|state| state.no_retry_attempts);
            if no_retry_attempts != 1 {
                return Err(format!(
                    "x-should-retry: false was ignored (saw {no_retry_attempts} attempts)"
                ));
            }

            if let Some(failure) = server.state.read(|state| state.failure.clone()) {
                return Err(failure);
            }
            let folded = fold_facts::<GrokFold>(log.as_ref())
                .await
                .map_err(|error| error.to_string())?;
            let (exp_in, exp_out, exp_cost, saw_post, saw_sum, saw_srv, saw_img, saw_todo) =
                server.state.read(|s| {
                    (
                        s.expected_input_tokens,
                        s.expected_output_tokens,
                        s.expected_cost_nano,
                        s.saw_post_compact_request,
                        s.saw_summary_compaction,
                        s.saw_server_compaction,
                        s.saw_image_gen,
                        s.saw_todo_reminder,
                    )
                });
            if !saw_post {
                return Err("did not observe post-compaction follow-up request".to_owned());
            }
            if !saw_img {
                return Err("image_gen media endpoint was never called".to_owned());
            }
            if !saw_todo {
                return Err("todo reminder never triggered".to_owned());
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

            for store in [CrossStore::Gates, CrossStore::Records] {
                run_cross_harness_subagents(&shell, &server, store)
                    .await
                    .map_err(|error| format!("{store:?}: {error}"))?;
            }
            Ok(())
        }
        .await;
        outcome.replace(Some(res));
    });
    let ended = executor.run(vec![task], Some(clock.now_ns() + RUN_NS));
    while !host::spawned().is_empty() {}
    GrokMutation::clear();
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
