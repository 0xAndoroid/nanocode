use std::{collections::BTreeMap, sync::Arc};

use nanocode_code_mode::code_mode::{
    CELL_JOURNAL_DROPPED, CELL_JOURNAL_VERSION, CellJournalHeader, CellJournalUpdate,
};
use nanocode_durability::{MemoryStore, SharedStore};
use nanocode_durability_core::Settle;
use nanocode_sync::Atom;

use super::ownership::{Observed, Trace};
use crate::{executor::Clock, rng::PPM, sqlstore, steercarry::epoch};

const SESSION: &str = "dropped-marker";

fn update(version: u32) -> CellJournalUpdate {
    CellJournalUpdate {
        session_id: SESSION.to_owned(),
        cell_id: 1,
        seq: 0,
        header: Some(CellJournalHeader {
            version,
            origin_call_id: format!("{SESSION}-exec"),
            script: String::new(),
            tools: Arc::from([]),
            stored: BTreeMap::new(),
            started_at_ms: None,
            prelude: false,
            yield_time_ms: 0,
            max_output_tokens: None,
        }),
        entries_from: 0,
        entries: Vec::new(),
        calls: Vec::new(),
        observer_call_id: None,
        observer_yield_ms: None,
        observer_since_ms: None,
        content_returned: 0,
        finished: false,
    }
}

pub(super) async fn check() -> Result<(), String> {
    let trace = Arc::new(Atom::new(Trace::default()));
    let store = SharedStore::new(Observed {
        store: MemoryStore::new().map_err(|error| error.to_string())?,
        trace: Arc::clone(&trace),
    })
    .map_err(|error| error.to_string())?;
    let sink = nanocode_agent_host::cell_journal_sink(store);
    sink.save(update(CELL_JOURNAL_VERSION)).await?;
    sink.save(update(CELL_JOURNAL_DROPPED)).await?;
    let settled = trace.read(|trace| trace.writes.last().copied());
    if settled != Some(Settle::Durable) {
        return Err(format!(
            "dropped_marker_ordered: the durable cell journals settled a dropped marker {settled:?}"
        ));
    }
    Ok(())
}

pub(super) fn check_lost_reply(seed: u64, clock: &Arc<Clock>) -> Result<(), String> {
    let sql = sqlstore::SimSql::losing(seed, PPM, clock);
    let (ended, result) = epoch(seed, clock, "lost cell journal reply", async {
        let store = SharedStore::new(sql.store()).map_err(|error| error.to_string())?;
        let sink = nanocode_agent_host::cell_journal_sink(store.clone());
        sink.save(update(CELL_JOURNAL_VERSION)).await?;
        let next = CellJournalUpdate {
            seq: 1,
            header: None,
            ..update(CELL_JOURNAL_VERSION)
        };
        let before = sqlstore::journal_losses();
        if sink.save(next).await.is_ok() || sqlstore::journal_losses() != before + 1 {
            return Err("the warmed cell journal did not lose its commit reply".to_owned());
        }
        sink.save(update(CELL_JOURNAL_DROPPED))
            .await
            .map_err(|error| format!("cell_journal_keeps_head: drop after lost reply: {error}"))?;
        let reopened = nanocode_agent_host::cell_journal_sink(store);
        let cells = reopened.load(SESSION).await?;
        if !matches!(cells.as_slice(), [cell] if cell.is_dropped()) {
            return Err("cell_journal_keeps_head: the drop did not survive a reopen".to_owned());
        }
        Ok(())
    });
    result.ok_or_else(|| format!("lost cell journal reply check ended {ended:?}"))?
}
