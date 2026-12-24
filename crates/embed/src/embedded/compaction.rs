use std::{sync::Arc, time::Instant};

use nanocode_agent::NanocodeError;

use super::{
    CompactionReceipt, CompactionTicket, Error, InstalledCompaction, RenderInstructions, Session,
    save,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseCompaction {
    Cancel,
    Settle { until: Instant },
}

impl CloseCompaction {
    pub(super) async fn finish(self, ticket: &CompactionTicket) -> Arc<CompactionReceipt> {
        if let Self::Settle { until } = self
            && let Ok(receipt) = nanocode_platform::timeout_at(until, ticket.receipt()).await
        {
            return receipt;
        }
        ticket.cancel();
        ticket.receipt().await
    }
}

impl Session {
    pub async fn begin_compaction(
        &self,
        focus: Option<String>,
        render: Option<RenderInstructions>,
    ) -> Result<Option<CompactionTicket>, Error> {
        self.stored().map_err(Error::Host)?;
        self.agent
            .begin_compaction(focus, render)
            .await
            .map_err(|error| match error {
                NanocodeError::CompactionRefused(refusal) => Error::CompactionRefused(refusal),
                error => Error::Host(error.into()),
            })
    }

    pub fn open_compaction(&self) -> Result<Option<CompactionTicket>, Error> {
        self.agent
            .open_compaction()
            .map_err(|error| Error::Host(error.into()))
    }

    pub fn last_compaction(&self) -> Result<Option<InstalledCompaction>, Error> {
        self.agent
            .last_compaction()
            .map_err(|error| Error::Host(error.into()))
    }

    pub async fn settle(&self) -> Result<Option<Arc<CompactionReceipt>>, Error> {
        let Some(ticket) = self.open_compaction()? else {
            return Ok(None);
        };
        let receipt = ticket.receipt().await;
        if receipt.installed().is_some() {
            save(&self.host, &self.agent).await.map_err(Error::Host)?;
        }
        Ok(Some(receipt))
    }
}
