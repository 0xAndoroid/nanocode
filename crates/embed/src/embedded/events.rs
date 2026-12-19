use nanocode::gates::GateLog;
pub use nanocode::session_host::{LogPage, LoggedEvent};

use super::{Error, Session};
use crate::host;

impl Session {
    pub async fn turn_events(
        &self,
        request_id: &str,
        after: u64,
        limit: usize,
    ) -> Result<LogPage, Error> {
        let gates = self
            .host
            .config
            .gates
            .as_ref()
            .ok_or_else(|| Error::Host("this session keeps no gate log".into()))?;
        let id = self.id();
        let log = GateLog::open(gates.facts().log(id), id)
            .await
            .map_err(host::Error::from)?;
        Ok(log
            .turn_page(request_id, after, limit)
            .await
            .map_err(host::Error::from)?)
    }
}
