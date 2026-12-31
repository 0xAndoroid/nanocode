use std::time::Duration;

use nanocode_mcp::{CallToolOutcome, CallToolResult, Error, RpcError, Session, TransportErrorKind};
use nanocode_platform::{Instant, elapsed, now, timeout};
use nanocode_sync::future::BoxFuture;

use super::McpCallError;

pub trait McpCallObserver: Send + Sync {
    fn begin<'a>(
        &'a self,
        tool: &'a str,
    ) -> BoxFuture<'a, Result<Box<dyn McpCallObservation>, String>>;
}

pub trait McpCallObservation: Send {
    fn end<'a>(self: Box<Self>, outcome: McpCallResponse<'a>) -> BoxFuture<'a, ()>;

    fn cancelled(self: Box<Self>) {}
}

#[derive(Clone, Copy, Debug)]
pub enum McpCallResponse<'a> {
    Result(&'a CallToolResult),
    Rpc(&'a RpcError),
    HttpStatus(u16),
    Transport,
    Timeout,
    Cancelled,
    Local,
    InvalidResult,
    Task,
}

impl<'a> McpCallResponse<'a> {
    fn failure(error: &'a Error, session: &Session) -> Self {
        match error {
            Error::Rpc(error) => Self::Rpc(error),
            Error::Cancelled(_) => Self::Cancelled,
            Error::Closed if session.is_retired() => Self::Local,
            Error::Closed if session.closed_by_client() => Self::Cancelled,
            Error::Closed => Self::Transport,
            Error::InvalidResult { .. } => Self::InvalidResult,
            Error::Transport(error) => match error.kind() {
                TransportErrorKind::HttpStatus(status) => Self::HttpStatus(status),
                TransportErrorKind::Timeout => Self::Timeout,
                TransportErrorKind::Transport => Self::Transport,
                TransportErrorKind::Local => Self::Local,
                TransportErrorKind::Cancelled => Self::Cancelled,
                TransportErrorKind::InvalidResponse => Self::InvalidResult,
            },
        }
    }
}

pub(super) trait Response {
    fn response(&self) -> McpCallResponse<'_>;
}

impl Response for CallToolResult {
    fn response(&self) -> McpCallResponse<'_> {
        McpCallResponse::Result(self)
    }
}

impl Response for CallToolOutcome {
    fn response(&self) -> McpCallResponse<'_> {
        match self {
            Self::Complete(result) => McpCallResponse::Result(result),
            Self::Task(_) => McpCallResponse::Task,
        }
    }
}

impl Response for Option<CallToolOutcome> {
    fn response(&self) -> McpCallResponse<'_> {
        self.as_ref()
            .map_or(McpCallResponse::Local, Response::response)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Call<'a> {
    observer: Option<&'a dyn McpCallObserver>,
    started: Instant,
    budget: Duration,
    limit: Duration,
}

impl<'a> Call<'a> {
    pub(super) fn new(
        observer: Option<&'a dyn McpCallObserver>,
        budget: Duration,
        limit: Duration,
    ) -> Self {
        Self {
            observer,
            started: now(),
            budget,
            limit,
        }
    }

    fn remaining(self) -> Duration {
        self.budget.saturating_sub(elapsed(self.started))
    }

    pub(super) async fn begin(self, tool: &str) -> Result<Attempt<'a>, String> {
        if self.observer.is_none() {
            return Ok(Attempt {
                call: self,
                observation: None,
            });
        }
        timeout(self.remaining(), self.start(tool))
            .await
            .map_err(|_| "MCP call observer timed out before dispatch".to_owned())?
    }

    pub(super) async fn start(self, tool: &str) -> Result<Attempt<'a>, String> {
        let observation = match self.observer {
            None => None,
            Some(observer) => Some(observer.begin(tool).await?),
        };
        Ok(Attempt {
            call: self,
            observation,
        })
    }

    pub(super) async fn timed<T>(self, future: impl Future<Output = T>) -> Result<T, McpCallError> {
        let remaining = self.remaining();
        if remaining.is_zero() {
            return Err(McpCallError::Timeout(self.limit));
        }
        timeout(remaining, future)
            .await
            .map_err(|_| McpCallError::Timeout(self.limit))
    }
}

pub(super) struct Attempt<'a> {
    pub(super) call: Call<'a>,
    observation: Option<Box<dyn McpCallObservation>>,
}

impl Attempt<'_> {
    pub(super) async fn end(mut self, response: McpCallResponse<'_>) {
        if let Some(observation) = self.observation.take() {
            observation.end(response).await;
        }
    }

    pub(super) async fn send<T: Response>(
        self,
        session: &Session,
        request: impl Future<Output = Result<T, Error>>,
    ) -> Result<T, McpCallError> {
        if self.call.remaining().is_zero() {
            self.end(McpCallResponse::Local).await;
            return Err(unsent("MCP tool timed out before dispatch"));
        }
        match self.call.timed(request).await {
            Ok(result) => self
                .complete(session, result)
                .await
                .map_err(McpCallError::Session),
            Err(error) => {
                self.end(McpCallResponse::Timeout).await;
                Err(error)
            }
        }
    }

    pub(super) async fn complete<T: Response>(
        self,
        session: &Session,
        result: Result<T, Error>,
    ) -> Result<T, Error> {
        self.end(match &result {
            Ok(value) => value.response(),
            Err(error) => McpCallResponse::failure(error, session),
        })
        .await;
        result
    }
}

impl Drop for Attempt<'_> {
    fn drop(&mut self) {
        if let Some(observation) = self.observation.take() {
            observation.cancelled();
        }
    }
}

pub(super) fn unsent(message: impl Into<String>) -> McpCallError {
    McpCallError::Session(Error::Transport(nanocode_mcp::TransportError::unsent(
        message,
    )))
}
