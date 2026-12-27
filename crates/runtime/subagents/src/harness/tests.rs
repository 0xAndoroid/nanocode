use super::*;
use crate::{
    AgentDescriptor, AgentStatus, AgentUpdate, channel,
    durable::Unstarted,
    facts::{Calls, Host, Use},
    runtime::{OutputContract, SubmissionOutcome, UnstartedState},
};
use nanocode_agent_core::{
    AgentEvents, AgentSessionContext, Capabilities, ForkRequest, HarnessFamily, ModelSelection,
    ReasoningMode, SpawnOptions, Thinking,
    backend::{
        BackendFuture, BackendPrompt, BackendPromptRoute, BackendRuntime, BackendTurn,
        BackendTurnKey, LifecycleBackend,
    },
};
use nanocode_durability_core::{
    Append, Digest, Fact, FactLog, FactLogs, FactSink, FoldError, Marker, Replay, StoreError,
    StoreFuture, StoredFact, TurnStatus,
};
use nanocode_platform::{Duration, HostFuture, Instant, SystemTime, UNIX_EPOCH};
use nanocode_sync::{InOrder, StreamExt as _, block_on};
use serde_json::{json, value::RawValue};
use std::sync::OnceLock;

struct TestHost {
    now: Instant,
    tasks: mpsc::UnboundedSender<HostFuture>,
}

impl nanocode_platform::Host for TestHost {
    fn now(&self) -> Instant {
        self.now
    }

    fn system_time(&self) -> SystemTime {
        UNIX_EPOCH
    }

    fn sleep(&self, _: Duration) -> HostFuture {
        Box::pin(std::future::pending())
    }

    fn fill_random(&self, bytes: &mut [u8]) -> std::io::Result<()> {
        bytes.fill(0);
        Ok(())
    }

    fn spawn(&self, future: HostFuture) {
        self.tasks.send(future).unwrap();
    }
}

struct RejectFinish;

impl FactLogs for RejectFinish {
    fn scoped(&self, _: &str, _: bool) -> Arc<dyn FactLog> {
        Arc::new(Self)
    }
}

impl FactLog for RejectFinish {
    fn replay(&self) -> StoreFuture<'_, Result<Replay, StoreError>> {
        Box::pin(async {
            Ok(Replay {
                snapshot: None,
                facts: vec![],
                blobs: Default::default(),
            })
        })
    }

    fn append(&self, _: u64, write: Append) -> StoreFuture<'_, Result<u64, StoreError>> {
        Box::pin(async move {
            write(self.replay().await?, &mut Self)
                .map_err(|error| StoreError::Backend(error.to_string()))
        })
    }
}

impl FactSink for RejectFinish {
    fn next(&self) -> u64 {
        1
    }

    fn put_blob(&mut self, _: &Digest, _: &RawValue) -> Result<(), FoldError> {
        unreachable!()
    }

    fn append(&mut self, fact: StoredFact) -> Result<u64, FoldError> {
        match fact {
            Fact::Input(_) => Ok(1),
            Fact::Marker(Marker::Status {
                status: TurnStatus::Finished { .. },
                ..
            }) => Err(FoldError::Sink(StoreError::Backend(
                "injected close failure".into(),
            ))),
            _ => unreachable!(),
        }
    }
}

impl Calls for RejectFinish {
    fn uses(&self, _: &RawValue) -> Result<Vec<Use>, String> {
        unreachable!()
    }

    fn bytes(&self, _: &RawValue) -> Result<Vec<u8>, String> {
        unreachable!()
    }

    fn compaction(&self, _: &RawValue) -> bool {
        unreachable!()
    }
}

#[derive(Default)]
struct Submission {
    accepted: Signal,
    cancelled: Signal,
}

struct Child {
    submission: Option<(Arc<Registry>, Arc<Submission>)>,
}

impl LifecycleBackend for Child {
    fn harness_family(&self) -> HarnessFamily {
        HarnessFamily::Codex
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    fn settings(&self) -> BackendFuture<AgentResult<(ModelSelection, Thinking, ReasoningMode)>> {
        Box::pin(async {
            Ok((
                HarnessFamily::Codex.default_model(),
                Thinking::Low,
                ReasoningMode::Standard,
            ))
        })
    }

    fn submit(&self, prompt: BackendPrompt) -> BackendFuture<AgentResult<BackendTurn>> {
        let submission = self.submission.clone();
        Box::pin(async move {
            let request_id = prompt.request_id;
            Ok(BackendTurn {
                request_id: request_id.clone(),
                result: Box::pin(async move {
                    if let Some((registry, submission)) = submission {
                        let (outcome, _) = registry
                            .submit_result_durably(
                                "child",
                                prompt.prompt.instruction_revision(),
                                json!("submitted"),
                                false,
                            )
                            .await
                            .unwrap();
                        assert!(matches!(outcome, SubmissionOutcome::Accepted { .. }));
                        submission.accepted.fire();
                        submission.cancelled.wait().await;
                        return Err(NanocodeError::TurnCancelled);
                    }
                    Ok(TurnResult::from_backend(
                        request_id,
                        "answer".into(),
                        None,
                        None,
                    ))
                }),
            })
        })
    }

    fn shutdown(&self) -> BackendFuture<AgentResult<()>> {
        Box::pin(async { Ok(()) })
    }

    fn route(&self, _: BackendPrompt) -> BackendFuture<AgentResult<BackendPromptRoute>> {
        unreachable!()
    }
    fn steer(&self, _: BackendTurnKey, _: Prompt) -> BackendFuture<AgentResult<()>> {
        unreachable!()
    }
    fn cancel(&self, _: BackendTurnKey) -> BackendFuture<AgentResult<()>> {
        self.submission.as_ref().unwrap().1.cancelled.fire();
        Box::pin(async { Ok(()) })
    }
    fn set_harness_model(&self, _: ModelSelection) -> BackendFuture<AgentResult<()>> {
        unreachable!()
    }
    fn set_thinking(&self, _: Thinking) -> BackendFuture<AgentResult<()>> {
        unreachable!()
    }
    fn set_fast_mode(&self, _: bool) -> BackendFuture<AgentResult<()>> {
        unreachable!()
    }
    fn compactions(&self) -> AgentResult<Box<dyn nanocode_agent_core::compaction::Compactions>> {
        unreachable!()
    }
    fn append_developer_message(
        &self,
        _: String,
    ) -> BackendFuture<AgentResult<AgentSessionContext>> {
        unreachable!()
    }
    fn context(&self) -> BackendFuture<AgentResult<AgentSessionContext>> {
        unreachable!()
    }
    fn checkpoint(&self) -> BackendFuture<AgentResult<SessionCheckpoint>> {
        unreachable!()
    }
    fn spawn(&self, _: SpawnOptions) -> BackendFuture<AgentResult<(Agent, AgentEvents)>> {
        unreachable!()
    }
    fn fork(&self, _: ForkRequest) -> BackendFuture<AgentResult<(Agent, AgentEvents)>> {
        unreachable!()
    }
    fn flush(&self) -> BackendFuture<AgentResult<()>> {
        unreachable!()
    }
}

async fn completion(submit: bool, fail_close: bool) -> AgentStatus {
    let (registry, _, mut updates) = channel(1);
    let id = AgentId::new(1);
    if fail_close {
        registry.keep_facts(
            "root",
            Host {
                logs: Arc::new(RejectFinish),
                calls: Arc::new(RejectFinish),
                probe: None,
            },
        );
    }
    let descriptor = AgentDescriptor {
        id,
        session_id: "child".into(),
        role: "worker".into(),
        task: "answer".into(),
        parent: None,
        model: None,
        thinking: None,
        reasoning_mode: ReasoningMode::Standard,
        budget_usd: None,
    };
    let schema = json!({"type": "string"});
    registry
        .insert_unstarted(
            "root".into(),
            descriptor,
            None,
            OutputContract::compile(&schema).unwrap(),
            None,
            UnstartedState {
                runtime: Unstarted::of(&SpawnOptions::new()),
                start: false,
                usage: Default::default(),
            },
        )
        .await
        .unwrap();
    let (backend, _) = BackendRuntime::new("child");
    let submission = Arc::new(Submission::default());
    let agent = backend.bind(Child {
        submission: submit.then(|| (registry.clone(), submission.clone())),
    });
    let capacity = Capacity::new(1);
    let (handle, task) = spawn(
        "root".into(),
        id,
        None,
        agent,
        capacity.clone(),
        Arc::downgrade(&registry),
        schema.to_string(),
        Contract::Delivered,
    );
    handle
        .start("answer".into(), capacity.reserve().unwrap())
        .await
        .unwrap();
    if submit {
        submission.accepted.wait().await;
        handle.interrupt().await.unwrap();
    }
    let status = loop {
        if let AgentUpdate::Completion { status, .. } = updates.recv().await.unwrap().update {
            break status;
        }
    };
    handle.close().await.unwrap();
    task.await.unwrap();
    status
}

#[test]
fn failed_terminal_write_fails_parent_completion_even_after_submission() {
    static HOST: OnceLock<TestHost> = OnceLock::new();
    let now = nanocode_platform::now();
    let (send, mut incoming) = mpsc::unbounded_channel();
    nanocode_platform::install(HOST.get_or_init(|| TestHost { now, tasks: send })).unwrap();
    block_on(async {
        let drive = async {
            let mut tasks = InOrder::new();
            loop {
                nanocode_sync::select! {
                    task = incoming.recv() => tasks.push(task.unwrap()),
                    _ = tasks.next(), if !tasks.is_empty() => (),
                }
            }
        };
        let check = async {
            assert_eq!(
                completion(true, false).await,
                AgentStatus::Completed {
                    output: json!("submitted")
                }
            );
            let plain = completion(false, true).await;
            let submitted = completion(true, true).await;
            for status in [submitted, plain] {
                assert!(
                    matches!(&status, AgentStatus::Failed { error } if error.contains("injected close failure")),
                    "{status:?}"
                );
            }
        };
        nanocode_sync::select! {
            () = drive => unreachable!(),
            () = check => (),
        }
    });
}
