#[cfg(test)]
mod carry_tests;
mod compaction;
mod foreground;
mod hand;
use foreground::Settlement;
pub use hand::HandRefusal;
pub use nanocode_home::foreground::{ForegroundKind, ForegroundReceipt};
mod options;
mod rewind;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod transient_tests;

use std::{fmt, sync::Arc};

pub use compaction::CloseCompaction;
pub use nanocode;
pub use nanocode::compaction::{
    CompactionFailure, CompactionId, CompactionInstalled, CompactionOutcome, CompactionReceipt,
    CompactionTail, CompactionTicket, CompactionTrigger, InstalledCompaction, InstructionsFor,
    InstructionsSource, Stale, SummaryUsage,
};
use nanocode::{
    Agent, ForkRequest, ModelSelection, ModelTransport, PromptRequest, Turn,
    backend::CompactionResult,
};
pub use nanocode_agent::CompactionRefusal;
pub use nanocode_agent::events::{AttemptBoundary, AttemptDecision, BeforeAttempt};
pub use nanocode_home::{
    CommandPolicy, ContextStepPolicy, PolicyCommand, PythonLease, PythonWorker, SessionContext,
    SessionSettings,
};
use nanocode_sync::FutureExt;
pub use options::{Hand, OpenOptions};
pub use rewind::{PromptTurn, Refusal, Rewind, RewindError, Rewound, Trigger, rewind, turns};

pub use crate::continuation::CutAttestation;
use crate::{
    continuation::{self, Bound, Home, Receipt},
    host::{self, EmbedHost, apply_tier},
};

#[derive(Debug)]
pub enum Error {
    UnresolvedCompaction {
        usage: Box<nanocode_agent::TurnUsage>,
        source: Box<nanocode_agent::NanocodeError>,
    },
    CompactionRefused(CompactionRefusal),
    SessionNotFound,
    NoHand,
    HandChanged,
    HandRefused(HandRefusal),
    Host(host::Error),
    Rewind(RewindError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnresolvedCompaction { source, .. } => {
                write!(f, "compaction persistence unresolved: {source}")
            }
            Self::CompactionRefused(refusal) => refusal.fmt(f),
            Self::SessionNotFound => f.write_str("session not found"),
            Self::NoHand => f.write_str("the session has no hand connected"),
            Self::HandChanged => {
                f.write_str("the hand's workspace or platform is not this session's")
            }
            Self::HandRefused(refusal) => refusal.fmt(f),
            Self::Host(error) => error.fmt(f),
            Self::Rewind(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::UnresolvedCompaction { source, .. } => Some(source),
            Self::CompactionRefused(_)
            | Self::SessionNotFound
            | Self::NoHand
            | Self::HandChanged
            | Self::HandRefused(_) => None,
            Self::Host(error) => Some(error.as_ref()),
            Self::Rewind(error) => Some(error),
        }
    }
}

impl From<RewindError> for Error {
    fn from(error: RewindError) -> Self {
        Self::Rewind(error)
    }
}

impl From<host::Error> for Error {
    fn from(error: host::Error) -> Self {
        Self::Host(error)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForkCut {
    pub session_id: String,
    pub source_session_id: String,
    pub cut_token: String,
}

pub struct Compaction {
    pub result: Option<CompactionResult>,
    pub attestation: Result<CutAttestation, Error>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Carried {
    pub session_id: String,
    pub source_session_id: String,
    pub carried_turns: u64,
}

pub struct Session {
    settlement: Settlement,
    context: Arc<SessionContext>,
    host: EmbedHost,
    agent: Agent,
    model: ModelSelection,
    settings: host::TurnSettings,
    keep: Keep,
    forks: Arc<()>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Keep {
    Stored,
    Transient,
}

impl Session {
    pub async fn open(mut options: OpenOptions) -> Result<Self, Error> {
        let context = options.take_context()?;
        Self::open_in(context, options, None).boxed().await
    }

    pub(crate) async fn open_with_clients(
        mut options: OpenOptions,
        clients: host::EmbedClients,
    ) -> Result<Self, Error> {
        let context = options.take_context()?;
        Self::open_in(context, options, Some(clients)).boxed().await
    }

    async fn open_in(
        context: Arc<SessionContext>,
        options: OpenOptions,
        clients: Option<host::EmbedClients>,
    ) -> Result<Self, Error> {
        let model = options.selection()?;
        let (store, gates) = host::open_gate_store(&options.home, &model, true).await?;
        if let Some(id) = &options.resume_session_id
            && !gates.holds(id).await.map_err(host::Error::from)?
        {
            return Err(Error::SessionNotFound);
        }
        let prepare_context = Arc::clone(&context);
        let mut plan = nanocode_platform::spawn_blocking(move || {
            options.prepare(prepare_context, model, store, gates)
        })
        .await
        .map_err(host::Error::from)??;
        if let Some(clients) = clients {
            plan.config.clients = match plan.config.clients.mcp() {
                Some(dispatch) => clients.mcp_dispatch(dispatch.clone()),
                None => clients,
            };
        }
        let host = EmbedHost::build_inner(
            plan.config,
            &plan.model,
            plan.launch.thinking,
            host::EmbedHooks::default(),
            true,
        )
        .boxed()
        .await?;
        let settings = host::TurnSettings {
            thinking: plan.launch.thinking,
            tier: plan.launch.tier,
            compaction_trigger: plan.launch.compaction_trigger,
        };
        let agent = open_agent(&host, &plan.model, plan.launch).boxed().await;
        match agent {
            Ok(agent) => Ok(Self {
                settlement: Settlement::Fresh,
                context,
                host,
                agent,
                model: plan.model,
                settings,
                keep: Keep::Stored,
                forks: Arc::default(),
            }),
            Err(error) => {
                let _ = host.runtime.shutdown().await;
                Err(error.into())
            }
        }
    }

    #[must_use]
    pub fn id(&self) -> &str {
        self.agent.session_id()
    }

    #[must_use]
    pub const fn agent(&self) -> &Agent {
        &self.agent
    }

    pub async fn start(
        &mut self,
        prompt: String,
        request_id: String,
        thinking: Option<String>,
        instructions: Option<String>,
    ) -> Result<Turn, Error> {
        self.start_turn(prompt, request_id, thinking, instructions, None)
            .boxed()
            .await
    }

    pub async fn start_gated(
        &mut self,
        prompt: String,
        request_id: String,
        thinking: Option<String>,
        instructions: Option<String>,
        before_attempt: BeforeAttempt,
    ) -> Result<Turn, Error> {
        self.start_turn(
            prompt,
            request_id,
            thinking,
            instructions,
            Some(before_attempt),
        )
        .boxed()
        .await
    }

    async fn start_turn(
        &mut self,
        prompt: String,
        request_id: String,
        thinking: Option<String>,
        instructions: Option<String>,
        before_attempt: Option<BeforeAttempt>,
    ) -> Result<Turn, Error> {
        if prompt.trim().is_empty() || request_id.trim().is_empty() {
            return Err(Error::Host(
                "a turn requires a non-empty prompt and request ID".into(),
            ));
        }
        if before_attempt.is_some() {
            self.agent
                .require_attempt_gate()
                .map_err(|error| Error::Host(error.into()))?;
        }
        self.require_idle()?;
        let connected = self.hand_connected();
        self.require_hand().await?;
        self.prepare_turn(
            &request_id,
            thinking,
            instructions,
            before_attempt.is_some(),
        )
        .await
        .map_err(|error| {
            let lost = connected && !self.hand_connected();
            if lost && !crate::sim::mutated(crate::sim::Mutation::LostHandUnnamed) {
                Error::NoHand
            } else {
                Error::Host(error)
            }
        })?;
        let request = PromptRequest::new(prompt).request_id(request_id);
        let turn = match before_attempt {
            Some(check) => self.agent.prompt_gated(request, check).await,
            None => self.agent.prompt(request).await,
        }
        .map_err(|error| Error::Host(error.into()))?;
        self.settlement.started();
        Ok(turn)
    }

    async fn prepare_turn(
        &mut self,
        request_id: &str,
        thinking: Option<String>,
        instructions: Option<String>,
        gated: bool,
    ) -> host::Result<()> {
        let thinking = thinking.as_deref().map(host::parse_thinking).transpose()?;
        if let Some(level) = thinking {
            self.model
                .capabilities(ModelTransport::Native)
                .check_thinking(level)?;
        }
        match self.keep {
            Keep::Stored => {
                self.settings
                    .prepare(&self.host, &self.agent, &self.model, request_id, thinking)
                    .await?;
                if self.host.config.replace
                    && !crate::sim::mutated(crate::sim::Mutation::StartNamesNoHand)
                {
                    self.host.runtime.host().name_runners(self.id()).await?;
                }
            }
            Keep::Transient => {
                self.settings
                    .apply(&self.agent, &self.model, thinking, false)
                    .await?;
            }
        }
        if let Some(text) = instructions
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            self.agent.append_developer_message(text).await?;
        }
        self.prepare_foreground(gated).await
    }

    fn stored(&self) -> host::Result<()> {
        match self.keep {
            Keep::Stored => Ok(()),
            Keep::Transient => Err(
                "a transient session keeps nothing in the store to fork, compact or carry".into(),
            ),
        }
    }

    fn require_idle(&self) -> host::Result<()> {
        if !self.agent.turn_controls().is_empty() {
            return Err("a session turn is already active".into());
        }
        Ok(())
    }

    pub async fn context(&self) -> Result<nanocode::backend::ContextBudget, Error> {
        self.agent
            .context_budget()
            .await
            .map_err(|error| Error::Host(error.into()))
    }

    pub async fn fork(&mut self) -> Result<String, Error> {
        self.fork_latest().boxed().await.map_err(Error::Host)
    }

    async fn fork_latest(&self) -> host::Result<String> {
        self.stored()?;
        self.require_idle()?;
        self.describe_hand().await?;
        save(&self.host, &self.agent).await?;
        self.fork_child(ForkRequest::latest()).await
    }

    pub async fn fork_transient(&mut self) -> Result<Self, Error> {
        self.transient_child().boxed().await.map_err(Error::Host)
    }

    async fn transient_child(&self) -> host::Result<Self> {
        self.require_idle()?;
        self.describe_hand().await?;
        let (agent, events) = self.agent.fork(ForkRequest::latest().transient()).await?;
        drop(events);
        self.executors().pin_fork(agent.session_id());
        let configured = apply_tier(&agent, &self.model, self.settings.tier).await;
        if configured.is_err() {
            let shutdown = agent.shutdown().await;
            configured?;
            shutdown?;
        }
        Ok(Self {
            settlement: Settlement::Fresh,
            context: Arc::clone(&self.context),
            host: self.host.clone(),
            agent,
            model: self.model.clone(),
            settings: self.settings.clone(),
            keep: Keep::Transient,
            forks: Arc::clone(&self.forks),
        })
    }

    async fn fork_child(&self, request: ForkRequest) -> host::Result<String> {
        let (child, events) = self.agent.fork(request).await?;
        drop(events);
        let id = child.session_id().to_owned();
        let saved = save(&self.host, &child).await;
        let shutdown = child.shutdown().await;
        saved?;
        shutdown?;
        Ok(id)
    }

    pub fn stop_mcp(&self) -> Result<Vec<String>, Error> {
        if self.keep == Keep::Transient {
            return Err(Error::Host(
                "a transient session shares its source's MCP servers".into(),
            ));
        }
        match self.host.config.clients.mcp() {
            Some(dispatch) => dispatch
                .stop(None)
                .map_err(|error| Error::Host(error.into())),
            None => Ok(Vec::new()),
        }
    }

    fn home(&self) -> Home<'_> {
        Home {
            path: &self.context.nanocode_home,
            host: &self.host,
            model: &self.model,
        }
    }

    pub async fn fork_with_cut(&mut self) -> Result<ForkCut, Error> {
        self.fork_cut().boxed().await.map_err(Error::Host)
    }

    async fn fork_cut(&self) -> host::Result<ForkCut> {
        self.stored()?;
        self.require_idle()?;
        self.describe_hand().await?;
        let cut = continuation::capture(self.home(), &self.agent)
            .boxed()
            .await?;
        let session_id = self.fork_child(ForkRequest::compactable()).boxed().await?;
        let cut_token = Receipt::born(self.home(), self.id(), &session_id, cut)
            .boxed()
            .await?;
        Ok(ForkCut {
            session_id,
            source_session_id: self.id().to_owned(),
            cut_token,
        })
    }

    pub async fn compact(&mut self, instructions: Option<String>) -> Result<Compaction, Error> {
        self.compact_saved(instructions.as_deref())
            .boxed()
            .await
            .map_err(
                |error| match error.downcast::<nanocode_agent::NanocodeError>() {
                    Ok(error) => match *error {
                        nanocode_agent::NanocodeError::UnresolvedCompaction { usage, source } => {
                            Error::UnresolvedCompaction { usage, source }
                        }
                        nanocode_agent::NanocodeError::CompactionRefused(refusal) => {
                            Error::CompactionRefused(refusal)
                        }
                        other => Error::Host(Box::new(other)),
                    },
                    Err(other) => Error::Host(other),
                },
            )
    }

    async fn compact_saved(&self, instructions: Option<&str>) -> host::Result<Compaction> {
        self.stored()?;
        if !self.agent.turn_controls().is_empty() {
            return Err("a session turn is already active".into());
        }
        let (result, attested) = continuation::compact(self.home(), &self.agent, instructions)
            .boxed()
            .await?;
        let attestation = match attested {
            Ok(CutAttestation::Attested) => Ok(CutAttestation::Attested),
            Ok(other) => save(&self.host, &self.agent).await.map(|()| other),
            Err(error) => Err(error),
        };
        Ok(Compaction {
            result,
            attestation: attestation.map_err(Error::Host),
        })
    }

    pub async fn carry_closed(
        self,
        source_session_id: &str,
        cut_token: &str,
    ) -> Result<Carried, Error> {
        self.carry(source_session_id, cut_token)
            .boxed()
            .await
            .map_err(Error::Host)
    }

    async fn carry(self, source_session_id: &str, cut_token: &str) -> host::Result<Carried> {
        let session_id = self.id().to_owned();
        let bound = match self.stored() {
            Ok(()) if self.agent.turn_controls().is_empty() => {
                Bound::new(self.home(), &session_id, source_session_id, cut_token)
                    .boxed()
                    .await
            }
            Ok(()) => Err("cannot carry while a turn is active".into()),
            Err(error) => Err(error),
        };
        let closed = self.shutdown(false, CloseCompaction::Cancel).boxed().await;
        let bound = bound?;
        closed?;
        Ok(Carried {
            session_id,
            source_session_id: source_session_id.to_owned(),
            carried_turns: bound.seal().boxed().await?,
        })
    }

    pub async fn close(
        self,
        retire_pyrepl: bool,
        compaction: CloseCompaction,
    ) -> Result<Option<Arc<CompactionReceipt>>, Error> {
        self.shutdown(retire_pyrepl, compaction)
            .boxed()
            .await
            .map_err(Error::Host)
    }

    async fn shutdown(
        self,
        retire_pyrepl: bool,
        compaction: CloseCompaction,
    ) -> host::Result<Option<Arc<CompactionReceipt>>> {
        let ticket = self.agent.open_compaction()?;
        if let (Some(ticket), CloseCompaction::Cancel) = (&ticket, compaction) {
            ticket.cancel();
        }
        let mut receipt = None;
        let settled = async {
            for (request, _) in self.agent.turn_controls() {
                self.agent.cancel_request(&request).await?;
            }
            self.agent.requests_settled().await;
            if let Some(ticket) = self.agent.open_compaction()?.or(ticket) {
                receipt = Some(compaction.finish(&ticket).await);
            }
            match self.keep {
                Keep::Stored => save(&self.host, &self.agent).await,
                Keep::Transient => Ok(()),
            }
        }
        .await;
        let stopped = self.agent.shutdown().await;
        let (closed, servers) = match self.keep {
            Keep::Stored => (self.host.runtime.shutdown().await, self.stop_mcp()),
            Keep::Transient => (Ok(()), Ok(Vec::new())),
        };
        settled?;
        stopped?;
        closed?;
        servers.map_err(host::Error::from)?;
        if (retire_pyrepl || self.keep == Keep::Transient) && !self.host.config.replace {
            let id = self.id().to_owned();
            let context = Arc::clone(&self.context);
            nanocode_platform::spawn_blocking(move || {
                nanocode::code_mode::pyrepl::retire_lease(&context, &id)
            })
            .await??;
        }
        Ok(receipt)
    }
}

async fn save(host: &EmbedHost, agent: &Agent) -> host::Result<()> {
    agent.flush().await?;
    if let Some(gates) = &host.config.gates {
        gates.facts().log(agent.session_id()).ack().await?;
    }
    Ok(())
}

async fn open_agent(
    host: &EmbedHost,
    model: &ModelSelection,
    launch: options::Launch,
) -> host::Result<Agent> {
    if let Some((hand, cwd)) = launch.hand {
        host.runtime
            .runner_pool()
            .bind_replacement(hand.runner(), &hand.name, &cwd)
            .await?;
    }
    let (agent, events) = match &launch.resume {
        Some(id) => {
            host.reopen_gates(id, model, launch.thinking)
                .boxed()
                .await?
        }
        None => host.start(model, launch.thinking).boxed().await?,
    };
    drop(events);
    agent.leave_interrupted_turns_to_host();
    let configured: host::Result<()> = async {
        if let Some(id) = launch.resume {
            if id != agent.session_id() {
                return Err("resumed session has a different ID".into());
            }
        } else if let Some(gates) = &host.config.gates {
            gates.facts().log(agent.session_id()).claim().await?;
        }
        apply_tier(&agent, model, launch.tier).await?;
        if let Some(trigger) = launch.compaction_trigger {
            agent.set_auto_compact_token_limit(Some(trigger)).await?;
        }
        if let Some(gate) = launch.before_compaction_attempt {
            agent.set_compaction_gate(Some(gate))?;
        }
        if let Some(source) = launch.instructions_source {
            agent.set_instructions_source(source)?;
        }
        Ok(())
    }
    .await;
    if let Err(error) = configured {
        let _ = agent.shutdown().await;
        return Err(error);
    }
    Ok(agent)
}
