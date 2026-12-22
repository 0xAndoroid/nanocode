pub use nanocode_mcp::{Inbound, Message, RequestId, RpcError, jsonrpc, protocol};
use nanocode_mcp::{Outgoing, Session};
use nanocode_sync::StreamExt;

use super::McpServerError;

pub trait McpEmbeddedTransport: Send + Sync {
    fn start(&self, server: &str, connection: Connection) -> Result<(), McpServerError>;
}

pub struct Connection {
    outgoing: Outgoing,
    inbound: Inbound,
}

impl Connection {
    pub(crate) fn open(
        server: &str,
        transport: &dyn McpEmbeddedTransport,
    ) -> Result<Session, McpServerError> {
        let (session, outgoing, inbound) = Session::new();
        transport.start(server, Self { outgoing, inbound })?;
        Ok(session)
    }

    pub async fn recv(&mut self) -> Option<Message> {
        while let Some(message) = self.outgoing.next().await {
            if message
                .request_id()
                .is_none_or(|id| self.inbound.is_pending(id))
            {
                return Some(message);
            }
        }
        None
    }

    #[must_use]
    pub const fn inbound(&self) -> &Inbound {
        &self.inbound
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        self.inbound.close();
    }
}
