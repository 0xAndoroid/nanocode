use super::driver::unfinished_turn;
use super::*;
use crate::client::__private::{HistoryBoundary, ModelConfig};
use crate::model::run::{CompactionSnapshot, LiveHistory, Summary};
use nanocode_agent_core::{
    backend::BackendFuture,
    compaction::{
        Captured, CompactionCut, CompactionFuture, CompactionInstalled, CompactionRun, Compactor,
        Install, Preparation, PreparedCompaction, SummaryUsage, Ticket,
    },
};

#[derive(Clone, Default)]
pub(crate) struct LiveInstructions(Arc<nanocode_sync::Atom<Option<Arc<str>>>>);

impl LiveInstructions {
    pub(crate) fn set(&self, text: Arc<str>) {
        self.0.set(Some(text));
    }

    pub(crate) fn configured(&self, config: &Arc<ModelConfig>) -> Arc<ModelConfig> {
        let mut config = Arc::clone(config);
        if let Some(text) = &*self.0.get()
            && !crate::sim::mutated(crate::sim::Mutation::RenderedInstructionsForgotten)
        {
            Arc::make_mut(&mut config).system_prompt = Some(Arc::clone(text));
        }
        config
    }
}

pub(crate) struct Compactions {
    pub(super) compactor: Compactor<Self>,
    pub(super) commands: mpsc::WeakSender<Command>,
    pub(super) shutdown: super::driver::DriverShutdown,
    pub(crate) instructions: LiveInstructions,
}

pub(crate) struct IdleInstall<'a> {
    pub(crate) execution: &'a Execution,
    pub(super) lineage_id: &'a Arc<str>,
    pub(super) model: Model,
    pub(super) thinking: Thinking,
    pub(super) service_tier: ServiceTier,
    pub(super) reasoning_mode: ReasoningMode,
    pub(crate) logical_turn: u64,
}

fn behind_admitted_turn(error: &NanocodeError) -> bool {
    !crate::sim::mutated(crate::sim::Mutation::BlockedInstallCounts)
        && matches!(
            error,
            NanocodeError::ExecutionPolicy { source, .. }
                if matches!(
                    source.downcast_ref(),
                    Some(nanocode_durability::Error::OperationBlocked { .. })
                )
        )
}

impl IdleInstall<'_> {
    pub(crate) fn session(&self, checkpoint: ModelCheckpoint) -> CommittedSession {
        CommittedSession::new(
            Arc::clone(self.lineage_id),
            self.model,
            self.thinking,
            self.service_tier,
            self.reasoning_mode,
            checkpoint,
        )
    }

    pub(crate) async fn commit(&self, checkpoint: ModelCheckpoint) -> Result<()> {
        self.execution
            .commit_checkpoint(&self.session(checkpoint))
            .await
            .map_err(|error| match behind_admitted_turn(&error) {
                true => unfinished_turn(),
                false => error,
            })
    }
}

impl Compactions {
    pub(super) async fn shut_down(
        &self,
        commands: &mpsc::Sender<Command>,
    ) -> std::result::Result<(), ()> {
        self.compactor.close();
        self.shutdown.send(commands, Command::Shutdown).await
    }

    fn stop_session(self: Arc<Self>) {
        let ticket = self.compactor.open();
        nanocode_platform::spawn(async move {
            if let Some(ticket) = ticket {
                ticket.receipt().await;
            }
            if let Some(commands) = self.commands.upgrade() {
                let _ = self.shut_down(&commands).await;
            }
        });
    }

    async fn log_summary(&self, run: &CompactionRun) {
        let (result, logged) = oneshot::channel();
        if let Some(commands) = self.commands.upgrade() {
            let text = run.id().to_string();
            let result = super::turn::DeveloperMessageResult::Context(result);
            let command = Command::AppendDeveloperMessage { text, result };
            drop(commands.send(command).await);
        }
        drop(logged.await);
    }
}

impl PreparedCompaction for Compactions {
    type Revision = HistoryBoundary;
    type Snapshot = CompactionSnapshot;
    type Summary = Summary;
    type Live<'a> = LiveHistory<'a>;

    fn compactor(&self) -> &Compactor<Self> {
        &self.compactor
    }

    fn cut(&self, live: &LiveHistory<'_>, items: usize) -> Option<CompactionCut<HistoryBoundary>> {
        live.cut(items)
    }

    fn capture(&self, live: &LiveHistory<'_>) -> Option<Captured<Self>> {
        live.capture()
    }

    fn capture_last_boundary(self: Arc<Self>) -> BackendFuture<Result<Option<Captured<Self>>>> {
        Box::pin(async move {
            let (result, captured) = oneshot::channel();
            self.commands
                .upgrade()
                .ok_or(NanocodeError::AgentStopped)?
                .send(Command::CaptureCompaction { result })
                .await
                .map_err(|_| NanocodeError::AgentStopped)?;
            captured.await.map_err(|_| NanocodeError::AgentStopped)?
        })
    }

    fn prepare(
        self: Arc<Self>,
        ticket: Arc<Ticket<Self>>,
        run: CompactionRun,
    ) -> BackendFuture<Preparation<Summary>> {
        Box::pin(async move {
            if crate::sim::mutated(crate::sim::Mutation::SummaryLogged) {
                self.log_summary(&run).await;
            }
            let (result, prepared) = oneshot::channel();
            if let Some(commands) = self.commands.upgrade() {
                let command = Command::PrepareCompaction {
                    ticket,
                    run,
                    result,
                };
                drop(commands.send(command).await);
            }
            let prepared = prepared.await.unwrap_or_else(|_| Preparation {
                usage: SummaryUsage::AtLeast(TurnUsage::default()),
                summary: Err(NanocodeError::AgentStopped),
            });
            if let Err(error) = &prepared.summary
                && super::driver::error_requires_stop(error)
                && !crate::sim::mutated(crate::sim::Mutation::ViolationKeepsSession)
            {
                self.stop_session();
            }
            prepared
        })
    }

    fn install<'a>(
        &'a self,
        install: Install<'a, Self>,
        live: &'a mut LiveHistory<'_>,
    ) -> CompactionFuture<'a, Result<CompactionInstalled>> {
        Box::pin(live.install(install))
    }

    fn install_when_idle(self: Arc<Self>) -> BackendFuture<Result<()>> {
        Box::pin(async move {
            if !crate::sim::mutated(crate::sim::Mutation::RenderHoldsDriver) {
                self.compactor.rendered().await;
            }
            let Some(ticket) = self.compactor.open() else {
                return Ok(());
            };
            let (result, installed) = oneshot::channel();
            let ticket = ticket.id().clone();
            self.commands
                .upgrade()
                .ok_or(NanocodeError::AgentStopped)?
                .send(Command::InstallCompaction { ticket, result })
                .await
                .map_err(|_| NanocodeError::AgentStopped)?;
            installed.await.map_err(|_| NanocodeError::AgentStopped)?
        })
    }
}
