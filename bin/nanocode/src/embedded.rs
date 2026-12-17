#[cfg(test)]
mod carry_tests;
mod events;
mod options;
mod rewind;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod transient_tests;

use std::{fmt, path::PathBuf, sync::Arc};

pub use events::{LogPage, LoggedEvent};
pub use nanocode;
use nanocode::{
    Agent, ForkRequest, ModelSelection, ModelTransport, PromptRequest, Turn,
    backend::CompactionResult,
};
pub use nanocode_home::{ContextStepPolicy, PythonLease, PythonWorker, SessionSettings};
pub use nanocode_process::{CommandPolicy, PolicyCommand, SessionScope};
use nanocode_sync::FutureExt;
pub use options::{Cua, Hand, OpenOptions};
pub use rewind::{PromptTurn, Refusal, Rewind, RewindError, Rewound, Trigger, rewind, turns};

pub use crate::continuation::CutAttestation;
use crate::{
    app,
    continuation::{self, Bound, Home, Receipt},
    host::{self, Host, Route},
};

#[derive(Debug)]
pub enum Error {
    SessionNotFound,
    Host(host::Error),
    Rewind(RewindError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SessionNotFound => f.write_str("session not found"),
            Self::Host(error) => error.fmt(f),
            Self::Rewind(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::SessionNotFound => None,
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
    scope: Arc<SessionScope>,
    home: PathBuf,
    host: Host,
    agent: Agent,
    model: ModelSelection,
    settings: host::TurnSettings,
    keep: Keep,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Keep {
    Stored,
    Transient,
}

impl Session {
    pub async fn open(mut options: OpenOptions) -> Result<Self, Error> {
        let (scope, cua) = options.take_scope()?;
        scope
            .run(Self::open_in(
                Arc::clone(&scope),
                options,
                cua,
                #[cfg(test)]
                None,
            ))
            .await
    }

    #[cfg(test)]
    async fn open_with_clients(
        mut options: OpenOptions,
        clients: host::ModelClients,
    ) -> Result<Self, Error> {
        let (scope, cua) = options.take_scope()?;
        scope
            .run(Self::open_in(
                Arc::clone(&scope),
                options,
                cua,
                Some(clients),
            ))
            .await
    }

    async fn open_in(
        scope: Arc<SessionScope>,
        options: OpenOptions,
        cua: host::CuaMode,
        #[cfg(test)] clients_override: Option<host::ModelClients>,
    ) -> Result<Self, Error> {
        let model = options.selection()?;
        let (store, gates) = host::open_gate_store(&options.home, &model, true).await?;
        if let Some(id) = &options.resume_session_id
            && !gates.holds(id).await.map_err(host::Error::from)?
        {
            return Err(Error::SessionNotFound);
        }
        let home = options.home.clone();
        let plan =
            nanocode_platform::spawn_blocking(move || options.prepare(model, store, gates, cua))
                .await
                .map_err(host::Error::from)??;
        #[cfg(test)]
        let plan = {
            let mut plan = plan;
            if let Some(clients) = clients_override {
                plan.config.clients = match plan.config.clients.mcp() {
                    Some(dispatch) => clients.mcp_dispatch(dispatch.clone()),
                    None => clients,
                };
            }
            plan
        };
        let host = Host::build(plan.config, &plan.model, plan.launch.thinking)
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
                scope,
                home,
                host,
                agent,
                model: plan.model,
                settings,
                keep: Keep::Stored,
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

    #[must_use]
    pub fn scope(&self) -> Arc<SessionScope> {
        Arc::clone(&self.scope)
    }

    #[must_use]
    pub fn computer_use_unavailable(&self) -> Option<String> {
        self.host
            .cua_unavailable
            .clone()
            .or_else(|| self.host.runtime.computer_use_unavailable())
    }

    pub async fn start(
        &mut self,
        prompt: String,
        request_id: String,
        thinking: Option<String>,
        instructions: Option<String>,
    ) -> Result<Turn, Error> {
        self.scope()
            .run(self.start_turn(prompt, request_id, thinking, instructions))
            .await
            .map_err(Error::Host)
    }

    async fn start_turn(
        &mut self,
        prompt: String,
        request_id: String,
        thinking: Option<String>,
        instructions: Option<String>,
    ) -> host::Result<Turn> {
        if prompt.trim().is_empty() || request_id.trim().is_empty() {
            return Err("a turn requires a non-empty prompt and request ID".into());
        }
        self.require_idle().await?;
        let thinking = thinking.as_deref().map(host::parse_thinking).transpose()?;
        if let Some(level) = thinking {
            self.model
                .capabilities(ModelTransport::Native)
                .check_thinking(level)?;
        }
        match self.keep {
            Keep::Stored => {
                self.settings
                    .prepare(&self.host, &self.agent, &self.model, &request_id, thinking)
                    .await?;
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
        let turn = self
            .agent
            .prompt(PromptRequest::new(prompt).request_id(request_id))
            .await?;
        if let Err(error) = self.agent.acknowledge().await {
            let _ = turn.control().cancel().await;
            let _ = turn.await;
            return Err(error.into());
        }
        Ok(turn)
    }

    fn stored(&self) -> host::Result<()> {
        match self.keep {
            Keep::Stored => Ok(()),
            Keep::Transient => Err(
                "a transient session keeps nothing in the store to fork, compact or carry".into(),
            ),
        }
    }

    async fn require_idle(&self) -> host::Result<()> {
        if !self.agent.turn_controls().is_empty() {
            return Err("a session turn is already active".into());
        }
        self.host.replacement_hand().await
    }

    pub async fn context(&self) -> Result<nanocode::backend::ContextBudget, Error> {
        self.scope()
            .run(self.agent.context_budget())
            .await
            .map_err(|error| Error::Host(error.into()))
    }

    pub async fn fork(&mut self) -> Result<String, Error> {
        self.scope
            .run(self.fork_latest())
            .await
            .map_err(Error::Host)
    }

    async fn fork_latest(&self) -> host::Result<String> {
        self.stored()?;
        self.require_idle().await?;
        save(&self.host, &self.agent).await?;
        self.fork_child(ForkRequest::latest()).await
    }

    pub async fn fork_transient(&mut self) -> Result<Self, Error> {
        self.scope
            .run(self.transient_child())
            .await
            .map_err(Error::Host)
    }

    async fn transient_child(&self) -> host::Result<Self> {
        self.require_idle().await?;
        let (agent, events) = self.agent.fork(ForkRequest::latest().transient()).await?;
        drop(events);
        let configured: host::Result<()> = async {
            app::apply_tier(&agent, &self.model, self.settings.tier).await?;
            if let Some(trigger) = self.settings.compaction_trigger {
                agent.set_auto_compact_token_limit(Some(trigger)).await?;
            }
            Ok(())
        }
        .await;
        if configured.is_err() {
            let shutdown = agent.shutdown().await;
            configured?;
            shutdown?;
        }
        Ok(Self {
            scope: Arc::clone(&self.scope),
            home: self.home.clone(),
            host: self.host.clone(),
            agent,
            model: self.model.clone(),
            settings: self.settings.clone(),
            keep: Keep::Transient,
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

    pub fn stop_mcp(&self, server: Option<&str>) -> Result<Vec<String>, Error> {
        if self.keep == Keep::Transient {
            return Err(Error::Host(
                "a transient session shares its source's MCP servers".into(),
            ));
        }
        match (self.host.config.clients.mcp(), server) {
            (Some(dispatch), _) => dispatch
                .stop(server)
                .map_err(|error| Error::Host(error.into())),
            (None, None) => Ok(Vec::new()),
            (None, Some(name)) => Err(Error::Host(
                format!("no MCP server named `{name}` is configured for this session").into(),
            )),
        }
    }

    fn home(&self) -> Home<'_> {
        Home {
            path: &self.home,
            host: &self.host,
            model: &self.model,
        }
    }

    pub async fn fork_with_cut(&mut self) -> Result<ForkCut, Error> {
        self.scope.run(self.fork_cut()).await.map_err(Error::Host)
    }

    async fn fork_cut(&self) -> host::Result<ForkCut> {
        self.stored()?;
        self.require_idle().await?;
        let cut = continuation::capture(self.home(), &self.agent).await?;
        let session_id = self.fork_child(ForkRequest::compactable()).await?;
        let cut_token = Receipt::born(self.home(), self.id(), &session_id, cut).await?;
        Ok(ForkCut {
            session_id,
            source_session_id: self.id().to_owned(),
            cut_token,
        })
    }

    pub async fn compact(&mut self, instructions: Option<String>) -> Result<Compaction, Error> {
        self.scope
            .run(self.compact_saved(instructions.as_deref()))
            .await
            .map_err(Error::Host)
    }

    async fn compact_saved(&self, instructions: Option<&str>) -> host::Result<Compaction> {
        self.stored()?;
        if !self.agent.turn_controls().is_empty() {
            return Err("a session turn is already active".into());
        }
        let (result, attested) =
            continuation::compact(self.home(), &self.agent, instructions).await?;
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
        self.scope()
            .run(self.carry(source_session_id, cut_token))
            .await
            .map_err(Error::Host)
    }

    async fn carry(self, source_session_id: &str, cut_token: &str) -> host::Result<Carried> {
        let session_id = self.id().to_owned();
        let bound = match self.stored() {
            Ok(()) if self.agent.turn_controls().is_empty() => {
                Bound::new(self.home(), &session_id, source_session_id, cut_token).await
            }
            Ok(()) => Err("cannot carry while a turn is active".into()),
            Err(error) => Err(error),
        };
        let closed = self.shutdown(false).await;
        let bound = bound?;
        closed?;
        Ok(Carried {
            session_id,
            source_session_id: source_session_id.to_owned(),
            carried_turns: bound.seal().await?,
        })
    }

    pub async fn close(self, retire_pyrepl: bool) -> Result<(), Error> {
        self.scope()
            .run(self.shutdown(retire_pyrepl))
            .await
            .map_err(Error::Host)
    }

    async fn shutdown(self, retire_pyrepl: bool) -> host::Result<()> {
        let settled = async {
            for (request, _) in self.agent.turn_controls() {
                self.agent.cancel_request(&request).await?;
            }
            self.agent.requests_settled().await;
            match self.keep {
                Keep::Stored => save(&self.host, &self.agent).await,
                Keep::Transient => Ok(()),
            }
        }
        .await;
        let stopped = self.agent.shutdown().await;
        let (closed, servers) = match self.keep {
            Keep::Stored => (self.host.runtime.shutdown().await, self.stop_mcp(None)),
            Keep::Transient => (Ok(()), Ok(Vec::new())),
        };
        settled?;
        stopped?;
        closed?;
        servers.map_err(host::Error::from)?;
        if (retire_pyrepl || self.keep == Keep::Transient) && !self.host.config.replace {
            let id = self.id().to_owned();
            nanocode_platform::spawn_blocking(move || {
                nanocode::code_mode::pyrepl::retire_lease(&id)
            })
            .await??;
        }
        Ok(())
    }
}

async fn save(host: &Host, agent: &Agent) -> host::Result<()> {
    agent.flush().await?;
    if let Some(gates) = &host.config.gates {
        gates.facts().log(agent.session_id()).ack().await?;
    }
    Ok(())
}

async fn open_agent(
    host: &Host,
    model: &ModelSelection,
    launch: options::Launch,
) -> host::Result<Agent> {
    if let Some((hand, cwd)) = launch.hand {
        let runner = nanocode::Runner::connect(hand.endpoint)
            .token(hand.token)
            .replace()
            .call_timeout(hand.call_timeout)
            .connect_within(hand.connect_timeout);
        let runner = match hand.reconnect_within {
            Some(within) => runner.reconnect_within(within),
            None => runner,
        };
        host.runtime
            .runner_pool()
            .bind_replacement(runner, &hand.name, &cwd)
            .await?;
    }
    let (agent, events) = match &launch.resume {
        Some(id) => {
            host.reopen_gates(id, model, launch.thinking, Route::Native)
                .boxed()
                .await?
        }
        None => {
            host.start(model, launch.thinking, Route::Native)
                .boxed()
                .await?
        }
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
        app::apply_tier(&agent, model, launch.tier).await?;
        if let Some(trigger) = launch.compaction_trigger {
            agent.set_auto_compact_token_limit(Some(trigger)).await?;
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
