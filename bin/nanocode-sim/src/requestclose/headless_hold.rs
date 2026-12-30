use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use nanocode::{ClaudeClient, ClaudeHarness, Nanocode, Tools};
use nanocode_code_mode::embedded::{
    CodeModeExecution, CodeModeHost, CodeModeHostError, JobNotices,
};
use nanocode_sync::Signal;
use serde_json::json;

use nanocode_http::types::StatusCode;
use nanocode_tool_host::{ToolContext, ToolDefinition, contract::ToolOutputBody};

use super::{HttpError, HttpFuture, HttpRequest, HttpResponse, HttpTransport};
use crate::steercarry::event_stream;

const MODEL: &str = "claude-haiku-5-5";
const START_JOB: &str = "print(tools.Bash(command='build', run_in_background=True))";
const STEER: &str = "Use the revised job instructions";
const NOTICE: &str = "The background job completed";
const DONE: &str = "Finished";
const WAIT_FOR_NOTICE_SECS: u64 = 30;
const STEER_TIMEOUT_SECS: u64 = 3;

#[derive(Default)]
struct Job {
    started: AtomicBool,
    holding: Signal,
    steered: Signal,
    holding_again: Signal,
    release: Signal,
    reported: AtomicBool,
}

struct Hand(Arc<Job>);

impl CodeModeHost for Hand {
    fn tool_definitions(
        &self,
        _session_id: &str,
    ) -> Result<Vec<ToolDefinition>, CodeModeHostError> {
        Ok(vec![ToolDefinition::function(
            "Bash",
            "Run a background job",
            json!({"type": "object"}),
        )])
    }

    fn execute<'a>(
        &'a self,
        code: &'a str,
        _context: ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<CodeModeExecution, CodeModeHostError>> {
        Box::pin(async move {
            if !code.contains(START_JOB) {
                return Err(CodeModeHostError::new(
                    "unexpected script for the simulated job",
                ));
            }
            self.0.started.store(true, Ordering::Release);
            Ok(CodeModeExecution {
                cell: None,
                output: ToolOutputBody::Text("Job started in the background".to_owned()),
                success: true,
                nested_calls: Vec::new(),
                notifications: Vec::new(),
                truncated: false,
                provider_media: false,
            })
        })
    }

    fn notices<'a>(
        &'a self,
        _session_id: &'a str,
        wait: Duration,
    ) -> nanocode::HostFuture<'a, Result<JobNotices, CodeModeHostError>> {
        Box::pin(async move {
            let job = &self.0;
            if !job.started.load(Ordering::Acquire) || job.reported.load(Ordering::Acquire) {
                return Ok(JobNotices::default());
            }
            job.holding.fire();
            if job.steered.is_fired() {
                job.holding_again.fire();
            }
            let notices = nanocode_sync::select! {
                () = job.release.wait() => {
                    job.reported.store(true, Ordering::Release);
                    JobNotices { busy: false, notices: vec![NOTICE.to_owned()] }
                },
                () = nanocode_platform::sleep(wait) => JobNotices { busy: true, notices: Vec::new() },
            };
            Ok(notices)
        })
    }
}

struct Model {
    job: Arc<Job>,
    calls: Arc<AtomicU64>,
}

impl HttpTransport for Model {
    fn post(&self, request: HttpRequest) -> HttpFuture<'_, Result<HttpResponse, HttpError>> {
        Box::pin(async move {
            let body = String::from_utf8_lossy(request.body.as_bytes());
            let call = self.calls.fetch_add(1, Ordering::AcqRel);
            let id = format!("headless_hold_{call}");
            let sse = if call == 0 {
                let args = json!({"description": "Start a job", "code": START_JOB});
                let block = json!({
                    "type": "tool_use", "id": "toolu_background", "name": "python", "input": {}
                });
                crate::server::events(
                    MODEL,
                    &id,
                    &block,
                    Some(json!({"type": "input_json_delta", "partial_json": args.to_string()})),
                    "tool_use",
                )
            } else {
                if body.contains(STEER) {
                    self.job.steered.fire();
                }
                let answer = if body.contains(NOTICE) {
                    DONE
                } else {
                    "Waiting"
                };
                crate::server::events(
                    MODEL,
                    &id,
                    &json!({"type": "text", "text": ""}),
                    Some(json!({"type": "text_delta", "text": answer})),
                    "end_turn",
                )
            };
            Ok(HttpResponse::new(
                StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(async { Ok(sse.into_bytes()) })),
            ))
        })
    }
}

pub(super) async fn run(calls: Arc<AtomicU64>) -> Result<(), String> {
    let job = Arc::new(Job::default());
    let client = ClaudeClient::messages_api(
        "http://claude-hold.sim/v1",
        "sk-sim",
        Duration::from_secs(STEER_TIMEOUT_SECS),
        Duration::from_secs(WAIT_FOR_NOTICE_SECS),
    )
    .map_err(|error| error.to_string())?
    .with_transport(Model {
        job: Arc::clone(&job),
        calls,
    });
    let tools = Tools::builder()
        .without_defaults()
        .code_mode_host(Hand(Arc::clone(&job)))
        .build()
        .map_err(|error| error.to_string())?;
    let memory = nanocode::durability::MemoryStore::new().map_err(|error| error.to_string())?;
    let store = nanocode::session_store(memory).map_err(|error| error.to_string())?;
    let runtime = Nanocode::builder(crate::context())
        .claude(
            ClaudeHarness::new(client)
                .headless(true)
                .configure(|builder| Ok(builder.finish_check(false))),
        )
        .tools(tools)
        .durability(store)
        .without_runners()
        .without_cua()
        .without_subagents()
        .workspace("/nonexistent/nanocode-sim")
        .build()
        .map_err(|error| error.to_string())?;
    let (agent, _) = runtime
        .spawn()
        .harness_model(nanocode::ModelSelection::new(
            nanocode::HarnessFamily::Claude,
            MODEL,
        ))
        .build()
        .await
        .map_err(|error| error.to_string())?;
    let turn = agent
        .prompt("Start the job")
        .await
        .map_err(|error| error.to_string())?;
    wait(
        &job.holding,
        "Claude never held the turn for the background job",
    )
    .await?;
    turn.steer(STEER).await.map_err(|error| error.to_string())?;
    wait(
        &job.holding_again,
        "Claude did not read the steer and return to the hold",
    )
    .await?;
    job.release.fire();
    let result = turn.result().await.map_err(|error| error.to_string())?;
    if result.final_message != DONE {
        return Err("Claude did not receive the background job completion".to_owned());
    }
    agent.shutdown().await.map_err(|error| error.to_string())
}

async fn wait(signal: &Signal, message: &str) -> Result<(), String> {
    nanocode_platform::timeout(Duration::from_secs(STEER_TIMEOUT_SECS), signal.wait())
        .await
        .map_err(|_| message.to_owned())
}
