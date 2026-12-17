use std::{sync::Arc, time::Duration};

use nanocode_sync::{Signal, Slot, watch};

use super::{LOCAL_CLOSED, RemoteCatalog, RemoteDelivery, RemoteFrame, RemoteLink, Uptime};
use crate::embedded::{CodeModeHostError, HostFuture};

pub const IDENTITY_CHANGED: &str = "advertised hand identity or workspace does not match binding";
pub const RUNTIME_NOT_KEPT: &str =
    "the hand no longer keeps its runtime across connections, so its calls cannot be resumed";

pub enum Sent {
    All,
    Unsent(Vec<String>, CodeModeHostError),
    Partly(CodeModeHostError),
}

pub trait RedialLeg: Send + Sync + 'static {
    fn send(&self, texts: Vec<String>) -> Sent;
    fn receive(&self) -> HostFuture<'_, Result<Vec<String>, CodeModeHostError>>;
    fn close(&self) -> HostFuture<'_, ()>;
}

pub enum Redialed {
    Up(Box<dyn RedialLeg>, String),
    Retry(CodeModeHostError),
    Refused(CodeModeHostError),
}

pub type Redialer = Arc<dyn Fn() -> HostFuture<'static, Redialed> + Send + Sync>;

struct Wire {
    leg: Box<dyn RedialLeg>,
    greeting: Slot<String>,
}

#[derive(Clone)]
enum Leg {
    Up(Arc<Wire>),
    Down {
        since: nanocode_platform::Instant,
        issue: Arc<str>,
    },
    Gone(Arc<str>),
}

pub struct RedialLink {
    leg: watch::Sender<Leg>,
    dial: Redialer,
    within: Duration,
    stopped: Arc<Signal>,
    uptime: Uptime,
    name: Option<String>,
    workspace: Option<String>,
    resumes: Option<String>,
    max_frame_bytes: usize,
    tool_selection: bool,
    caches_local_tools: bool,
}

impl RedialLink {
    #[must_use]
    pub fn new(
        leg: Box<dyn RedialLeg>,
        catalog: &RemoteCatalog,
        max_frame_bytes: usize,
        dial: Redialer,
        within: Duration,
        stopped: Arc<Signal>,
    ) -> Self {
        Self {
            leg: watch::Sender::new(Leg::Up(Arc::new(Wire {
                leg,
                greeting: Slot::new(None),
            }))),
            dial,
            within,
            stopped,
            uptime: Uptime::connected(),
            name: catalog.name.clone(),
            workspace: catalog.workspace.clone(),
            resumes: catalog.resumes().map(str::to_owned),
            max_frame_bytes,
            tool_selection: catalog.tool_selection,
            caches_local_tools: catalog.caches_local_tools,
        }
    }

    fn lost(&self, wire: &Arc<Wire>, issue: &CodeModeHostError) {
        let since = nanocode_platform::now();
        let lost = self.leg.send_if_modified(|leg| match leg {
            Leg::Up(current) if Arc::ptr_eq(current, wire) => {
                *leg = Leg::Down {
                    since,
                    issue: Arc::from(issue.message()),
                };
                true
            }
            _ => false,
        });
        if lost {
            self.uptime.down();
            nanocode_trace::info!(target: "nanocode_code_mode::attachment",
                issue = issue.message(), within_ms = self.within.as_millis(),
                "hand link lost; redialing");
        }
    }

    fn give_up(&self, issue: Arc<str>) {
        nanocode_trace::info!(target: "nanocode_code_mode::attachment",
            issue = &*issue, "hand link not redialed");
        self.leg.send_replace(Leg::Gone(issue));
    }

    fn left(&self, since: nanocode_platform::Instant) -> Option<Duration> {
        self.within
            .checked_sub(nanocode_platform::now().saturating_duration_since(since))
            .filter(|left| !left.is_zero() && !self.stopped.is_fired())
    }

    async fn redial(&self, since: nanocode_platform::Instant, issue: Arc<str>) {
        let mut backoff = crate::attachment::INITIAL_TRANSPORT_BACKOFF;
        loop {
            let Some(left) = self.left(since) else {
                return self.give_up(issue);
            };
            let dialed = nanocode_sync::select! {
                dialed = nanocode_platform::timeout(left, (self.dial)()) => dialed,
                () = self.stopped.wait() => return self.give_up(issue),
            };
            match dialed {
                Ok(Redialed::Up(leg, text)) => {
                    let catalog = match RemoteCatalog::decode(&text, self.max_frame_bytes) {
                        Ok(catalog) => catalog,
                        Err(failure) => {
                            leg.close().await;
                            return self.give_up(Arc::from(failure.message()));
                        }
                    };
                    if catalog.name != self.name || catalog.workspace != self.workspace {
                        leg.close().await;
                        return self.give_up(Arc::from(IDENTITY_CHANGED));
                    }
                    if !catalog.keeps_runtime() {
                        leg.close().await;
                        return self.give_up(Arc::from(RUNTIME_NOT_KEPT));
                    }
                    self.leg.send_replace(Leg::Up(Arc::new(Wire {
                        leg,
                        greeting: Slot::new(Some(text)),
                    })));
                    self.uptime.up();
                    nanocode_trace::info!(target: "nanocode_code_mode::attachment",
                        "hand link redialed");
                    return;
                }
                Ok(Redialed::Refused(refusal)) => {
                    return self.give_up(Arc::from(refusal.message()));
                }
                Ok(Redialed::Retry(failure)) => {
                    nanocode_trace::debug!(target: "nanocode_code_mode::attachment",
                        failure = failure.message(), "hand redial failed");
                }
                Err(_) => continue,
            }
            let Some(left) = self.left(since) else {
                return self.give_up(issue);
            };
            let delay = crate::attachment::reconnect_delay(&mut backoff).min(left);
            nanocode_sync::select! {
                () = nanocode_platform::sleep(delay) => {}
                () = self.stopped.wait() => return self.give_up(issue),
            }
        }
    }

    async fn receive_texts(&self) -> Result<Vec<String>, CodeModeHostError> {
        loop {
            let leg = self.leg.borrow().clone();
            match leg {
                Leg::Gone(issue) => return Err(CodeModeHostError::new(&*issue)),
                Leg::Down { since, issue } => self.redial(since, issue).await,
                Leg::Up(wire) => {
                    if let Some(greeting) = wire.greeting.take() {
                        return Ok(vec![greeting]);
                    }
                    match wire.leg.receive().await {
                        Ok(texts) => return Ok(texts),
                        Err(issue) => self.lost(&wire, &issue),
                    }
                }
            }
        }
    }

    async fn send_texts(&self, mut texts: Vec<String>) -> Result<(), CodeModeHostError> {
        let mut changes = self.leg.subscribe();
        loop {
            let leg = changes.borrow_and_update().clone();
            match leg {
                Leg::Gone(issue) => return Err(CodeModeHostError::unsent(&*issue)),
                Leg::Down { issue, .. }
                    if super::sim::mutated(super::sim::Mutation::RedialFailsUnsent) =>
                {
                    return Err(CodeModeHostError::unsent(&*issue));
                }
                Leg::Down { .. } => {
                    if changes.changed().await.is_err() {
                        return Err(CodeModeHostError::unsent(LOCAL_CLOSED));
                    }
                }
                Leg::Up(wire) => match wire.leg.send(texts) {
                    Sent::All => return Ok(()),
                    Sent::Partly(issue) => {
                        self.lost(&wire, &issue);
                        return Ok(());
                    }
                    Sent::Unsent(unsent, issue) => {
                        self.lost(&wire, &issue);
                        texts = unsent;
                    }
                },
            }
        }
    }
}

impl RemoteLink for RedialLink {
    fn supports_tool_selection(&self) -> bool {
        self.tool_selection
    }

    fn caches_local_tools(&self) -> bool {
        self.caches_local_tools
    }

    fn send(
        &self,
        frames: Vec<RemoteFrame>,
        delivery: RemoteDelivery,
    ) -> HostFuture<'_, Result<(), CodeModeHostError>> {
        self.send_encoded(
            frames.into_iter().map(|frame| (frame, None)).collect(),
            delivery,
        )
    }

    fn send_encoded(
        &self,
        frames: Vec<(RemoteFrame, Option<String>)>,
        _delivery: RemoteDelivery,
    ) -> HostFuture<'_, Result<(), CodeModeHostError>> {
        let texts = frames
            .into_iter()
            .map(|(frame, text)| text.map_or_else(|| frame.encode(self.max_frame_bytes), Ok))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|issue| CodeModeHostError::unsent(issue.message()));
        Box::pin(async move { self.send_texts(texts?).await })
    }

    fn receive(&self) -> HostFuture<'_, Result<Vec<RemoteFrame>, CodeModeHostError>> {
        Box::pin(async move {
            self.receive_texts()
                .await?
                .iter()
                .map(|text| RemoteFrame::decode(text, self.max_frame_bytes))
                .collect()
        })
    }

    fn receive_raw(&self) -> Option<HostFuture<'_, Result<Vec<String>, CodeModeHostError>>> {
        Some(Box::pin(self.receive_texts()))
    }

    fn close<'a>(&'a self, _reason: &'a str) -> HostFuture<'a, ()> {
        Box::pin(async move {
            let previous = self.leg.send_replace(Leg::Gone(Arc::from(LOCAL_CLOSED)));
            self.uptime.down();
            if let Leg::Up(wire) = previous {
                wire.leg.close().await;
            }
        })
    }

    fn max_frame_bytes(&self) -> Option<usize> {
        Some(self.max_frame_bytes)
    }

    fn resumes(&self) -> Option<String> {
        if super::sim::mutated(super::sim::Mutation::RedialForgetsRuntime) {
            return None;
        }
        self.resumes.clone()
    }

    fn uptime(&self) -> Option<Uptime> {
        Some(self.uptime.clone())
    }
}
