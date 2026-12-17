mod events;
mod options;
#[cfg(test)]
mod tests;

use std::{fmt, sync::Arc};

pub use events::{LogPage, LoggedEvent};
pub use nanocode;
use nanocode::{Agent, ForkRequest, ModelSelection, ModelTransport, PromptRequest, Turn};
pub use nanocode_home::{PythonLease, PythonWorker, SessionSettings};
pub use nanocode_process::{CommandPolicy, SessionScope};
use nanocode_sync::FutureExt;
pub use options::{Cua, Hand, OpenOptions};

use crate::{
    app,
    host::{self, Host, Route},
};

#[derive(Debug)]
pub enum Error {
    SessionNotFound,
    Host(host::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SessionNotFound => f.write_str("session not found"),
            Self::Host(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::SessionNotFound => None,
            Self::Host(error) => Some(error.as_ref()),
        }
    }
}

impl From<host::Error> for Error {
    fn from(error: host::Error) -> Self {
        Self::Host(error)
    }
}

pub struct Session {
    scope: Arc<SessionScope>,
    host: Host,
    agent: Agent,
    model: ModelSelection,
    settings: host::TurnSettings,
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
        let plan =
            nanocode_platform::spawn_blocking(move || options.prepare(model, store, gates, cua))
                .await
                .map_err(host::Error::from)??;
        #[cfg(test)]
        let plan = {
            let mut plan = plan;
            if let Some(clients) = clients_override {
                plan.config.clients = clients;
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
                host,
                agent,
                model: plan.model,
                settings,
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
        self.host.runtime.computer_use_unavailable()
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
        self.settings
            .prepare(&self.host, &self.agent, &self.model, &request_id, thinking)
            .await?;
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
        self.require_idle().await?;
        save(&self.host, &self.agent).await?;
        let (child, events) = self.agent.fork(ForkRequest::latest()).await?;
        drop(events);
        let id = child.session_id().to_owned();
        let saved = save(&self.host, &child).await;
        let shutdown = child.shutdown().await;
        saved?;
        shutdown?;
        Ok(id)
    }

    pub fn stop_mcp(&self, server: Option<&str>) -> Result<Vec<String>, Error> {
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

    pub async fn close(self, retire_pyrepl: bool) -> Result<(), Error> {
        self.scope()
            .run(self.shutdown(retire_pyrepl))
            .await
            .map_err(Error::Host)
    }

    async fn shutdown(self, retire_pyrepl: bool) -> host::Result<()> {
        let saved = async {
            for (request, _) in self.agent.turn_controls() {
                self.agent.cancel_request(&request).await?;
            }
            self.agent.requests_settled().await;
            save(&self.host, &self.agent).await
        }
        .await;
        let stopped = self.agent.shutdown().await;
        let closed = self.host.runtime.shutdown().await;
        let servers = self.stop_mcp(None);
        saved?;
        stopped?;
        closed?;
        servers.map_err(host::Error::from)?;
        if retire_pyrepl && !self.host.config.replace {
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
