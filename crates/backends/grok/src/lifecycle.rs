use crate::driver::{CLOSING, Inner, OPEN, Queued, STOPPED};
use crate::durability::{FAMILY, prompt_messages};
use crate::fold::GrokDecision;
use nanocode_agent_core::{
    Agent, AgentSessionContext, Capabilities, ForkRequest, HarnessFamily, ModelSelection,
    Mutability, NanocodeError, Persistence, Result, SessionCheckpoint, SideAnswer, SpawnOptions,
    Thinking,
    backend::{
        BackendFuture, BackendPrompt, BackendPromptRoute, BackendTurn, BackendTurnKey,
        LifecycleBackend,
    },
    events::AgentEvents,
    input::{Prompt, PromptMessage},
};
use nanocode_backend_grok_client::GrokItem;
use std::sync::Arc;
use std::sync::atomic::Ordering;

#[derive(Clone)]
pub(crate) struct Driver {
    inner: Arc<Inner>,
}

impl Driver {
    pub(crate) fn new(inner: Inner) -> Self {
        Self {
            inner: Arc::new(inner),
        }
    }

    fn steerable(&self, key: Option<&BackendTurnKey>) -> bool {
        self.inner.active.read(|active| {
            active.as_ref().is_some_and(|active| {
                !active.cancel.is_fired() && key.is_none_or(|key| active.key == key.0)
            })
        })
    }

    fn queue(&self, queued: Queued) {
        self.inner.queue.update(|queue| queue.push(queued.clone()));
    }

    fn unsupported<T: Send + 'static>(capability: &'static str) -> BackendFuture<Result<T>> {
        Box::pin(async move { Err(NanocodeError::UnsupportedCapability { capability }) })
    }

    fn session_context(&self) -> AgentSessionContext {
        AgentSessionContext::from_backend(
            self.inner.config.workspace.to_string_lossy().into_owned(),
            Vec::new(),
        )
    }
}

impl LifecycleBackend for Driver {
    fn harness_family(&self) -> HarnessFamily {
        HarnessFamily::new(FAMILY)
    }

    fn capabilities(&self) -> Capabilities {
        let mut capabilities = Capabilities::NONE;
        capabilities.checkpoint = true;
        capabilities.resume = self.inner.config.durable.is_some();
        capabilities.steering = true;
        capabilities.identified_steering = true;
        capabilities.developer_messages = true;
        capabilities.compaction = true;
        capabilities.thinking = Mutability::BetweenTurns;
        capabilities
    }

    fn persistence(&self) -> Option<Persistence> {
        self.inner
            .config
            .durable
            .as_ref()
            .map(|_| Persistence::durable(self.inner.config.session_id.clone()))
    }

    fn submit(&self, prompt: BackendPrompt) -> BackendFuture<Result<BackendTurn>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.start(prompt) })
    }

    fn route(&self, prompt: BackendPrompt) -> BackendFuture<Result<BackendPromptRoute>> {
        let driver = self.clone();
        Box::pin(async move {
            if driver.inner.life() != OPEN {
                return Err(NanocodeError::AgentStopped);
            }
            if driver.steerable(None) {
                driver.queue(Queued::Steer {
                    id: prompt.request_id,
                    prompt: prompt.prompt,
                });
                return Ok(BackendPromptRoute::Steered);
            }
            let begun = prompt.begun.clone();
            let turn = driver.inner.start(prompt)?;
            if let Some(begun) = begun {
                begun().await?;
            }
            Ok(BackendPromptRoute::Started(turn))
        })
    }

    fn steer(&self, key: BackendTurnKey, prompt: Prompt) -> BackendFuture<Result<()>> {
        let driver = self.clone();
        Box::pin(async move {
            if !driver.steerable(Some(&key)) {
                return Err(NanocodeError::TurnNotSteerable);
            }
            driver.queue(Queued::Steer { id: None, prompt });
            Ok(())
        })
    }

    fn steer_with_id(
        &self,
        key: BackendTurnKey,
        id: String,
        prompt: Prompt,
    ) -> BackendFuture<Result<()>> {
        let driver = self.clone();
        Box::pin(async move {
            if !driver.steerable(Some(&key)) {
                return Err(NanocodeError::TurnNotSteerable);
            }
            driver.queue(Queued::Steer {
                id: Some(id),
                prompt,
            });
            Ok(())
        })
    }

    fn withdraw_steer(&self, _key: BackendTurnKey, id: String) -> BackendFuture<Result<bool>> {
        let withdrawn = self.inner.queue.update(|queue| {
            let before = queue.len();
            queue.retain(
                |queued| !matches!(queued, Queued::Steer { id: Some(known), .. } if *known == id),
            );
            queue.len() != before
        });
        Box::pin(async move { Ok(withdrawn) })
    }

    fn cancel(&self, key: BackendTurnKey) -> BackendFuture<Result<()>> {
        let matched = self.inner.active.read(|active| {
            if let Some(active) = active.as_ref().filter(|active| active.key == key.0) {
                active.cancel.fire();
                true
            } else {
                false
            }
        });
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            if matched {
                inner.config.nano.cancel_turn().await;
            }
            Ok(())
        })
    }

    fn cancel_active(&self) -> BackendFuture<Result<()>> {
        self.inner.active.read(|active| {
            if let Some(active) = active {
                active.cancel.fire();
            }
        });
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            inner.config.nano.cancel_turn().await;
            Ok(())
        })
    }

    fn set_harness_model(&self, model: ModelSelection) -> BackendFuture<Result<()>> {
        let same = model == self.inner.config.model;
        Box::pin(async move {
            if same {
                return Ok(());
            }
            Err(NanocodeError::InvalidRequest(
                "the model is fixed for this grok session; start a new session to change models"
                    .into(),
            ))
        })
    }

    fn set_thinking(&self, thinking: Thinking) -> BackendFuture<Result<()>> {
        let driver = self.clone();
        Box::pin(async move {
            driver.inner.thinking.set(thinking);
            let decision = GrokDecision::Settings { thinking };
            if !driver.inner.decide_idle(decision).await? {
                driver.queue(Queued::Thinking(thinking));
            }
            Ok(())
        })
    }

    fn set_fast_mode(&self, _enabled: bool) -> BackendFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn set_auto_compact_token_limit(&self, limit: Option<u64>) -> BackendFuture<Result<()>> {
        self.inner.set_auto_compact_token_limit(limit);
        Box::pin(async { Ok(()) })
    }

    fn compact(&self) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.compact_idle(None).await })
    }

    fn compact_with(&self, instructions: String) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.compact_idle(Some(&instructions)).await })
    }

    fn generate_title_with_model(
        &self,
        content: String,
        model: ModelSelection,
    ) -> BackendFuture<Result<Option<String>>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.title(&content, &model).await })
    }

    fn side_question(&self, _question: String) -> BackendFuture<Result<SideAnswer>> {
        Self::unsupported("side_question")
    }

    fn transcript(&self) -> BackendFuture<Result<Vec<PromptMessage>>> {
        let messages = self.inner.published.read(|state| prompt_messages(state));
        Box::pin(async move { Ok(messages) })
    }

    fn append_developer_message(&self, text: String) -> BackendFuture<Result<AgentSessionContext>> {
        let driver = self.clone();
        Box::pin(async move {
            let items = vec![GrokItem::user_meta(text.clone())];
            let decision = GrokDecision::Appended { items };
            if !driver.inner.decide_idle(decision).await? {
                driver.queue(Queued::Note(text));
            }
            Ok(driver.session_context())
        })
    }

    fn context(&self) -> BackendFuture<Result<AgentSessionContext>> {
        let context = self.session_context();
        Box::pin(async move { Ok(context) })
    }

    fn checkpoint(&self) -> BackendFuture<Result<SessionCheckpoint>> {
        let checkpoint = self.inner.checkpoint();
        Box::pin(async move { Ok(checkpoint) })
    }

    fn spawn(&self, options: SpawnOptions) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        let handle = self.inner.config.handle.clone();
        Box::pin(async move { handle.spawn_with(options).await })
    }

    fn fork(&self, request: ForkRequest) -> BackendFuture<Result<(Agent, AgentEvents)>> {
        let handle = self.inner.config.handle.clone();
        Box::pin(async move { handle.fork(request).await })
    }

    fn flush(&self) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move { inner.persist().await })
    }

    fn shutdown(&self) -> BackendFuture<Result<()>> {
        let inner = Arc::clone(&self.inner);
        Box::pin(async move {
            inner.life.store(CLOSING, Ordering::Release);
            inner.stopped.store(true, Ordering::Release);
            inner.active.read(|active| {
                if let Some(active) = active {
                    active.cancel.fire();
                }
            });
            inner.config.nano.shutdown().await;
            let persisted = inner.persist().await;
            inner.life.store(STOPPED, Ordering::Release);
            persisted
        })
    }

    fn is_stopped(&self) -> bool {
        self.inner.life() == STOPPED
    }
}
