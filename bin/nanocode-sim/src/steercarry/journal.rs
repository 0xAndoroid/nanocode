use std::{collections::BTreeMap, sync::Arc};

use nanocode_durability_core::{
    Append, Digest, FactLog, FactLogs, FactSink, FoldError, Replay, StoreError, StoreFuture,
    StoredFact,
};
use nanocode_sync::Atom;
use serde_json::value::RawValue;

#[derive(Clone, Default)]
struct Entries {
    facts: Vec<(u64, StoredFact)>,
    blobs: BTreeMap<Digest, Box<RawValue>>,
}

impl Entries {
    fn after(&self, after: u64) -> Replay {
        Replay {
            snapshot: None,
            facts: self
                .facts
                .iter()
                .filter(|(seq, _)| *seq > after)
                .cloned()
                .collect(),
            blobs: self.blobs.clone(),
        }
    }
}

impl FactSink for Entries {
    fn next(&self) -> u64 {
        self.facts.last().map_or(1, |(seq, _)| seq + 1)
    }

    fn put_blob(&mut self, digest: &Digest, json: &RawValue) -> Result<(), FoldError> {
        self.blobs.insert(*digest, json.to_owned());
        Ok(())
    }

    fn append(&mut self, fact: StoredFact) -> Result<u64, FoldError> {
        let seq = self.next();
        self.facts.push((seq, fact));
        Ok(seq)
    }
}

#[derive(Clone, Default)]
pub(super) struct Journal(Arc<Atom<Entries>>);

impl FactLogs for Journal {
    fn scoped(&self, state: &str, _turns: bool) -> Arc<dyn FactLog> {
        assert_eq!(state, super::SESSION);
        Arc::new(self.clone())
    }
}

impl FactLog for Journal {
    fn replay(&self) -> StoreFuture<'_, Result<Replay, StoreError>> {
        Box::pin(async { Ok(self.0.read(|entries| entries.after(0))) })
    }

    fn append(&self, after: u64, write: Append) -> StoreFuture<'_, Result<u64, StoreError>> {
        Box::pin(async move {
            let prior = self.0.get();
            let mut next = (*prior).clone();
            let seq = write(prior.after(after), &mut next)?;
            assert!(Arc::ptr_eq(&self.0.set(next), &prior));
            Ok(seq)
        })
    }

    fn logs_facts(&self) -> StoreFuture<'_, Result<bool, StoreError>> {
        Box::pin(async { Ok(true) })
    }
}

impl Journal {
    pub(super) fn recovered(&self, wire: &super::Wire) -> Result<(), String> {
        use nanocode_durability_core::Fact;

        let replay = self.0.read(|entries| entries.after(0));
        let mut intents = Vec::new();
        let mut outcomes = Vec::new();
        replay
            .visit(|_, fact| match fact {
                Fact::Intent(intent) if intent.tool == super::TOOL => intents.push(intent.call_id),
                Fact::EffectResult(result) => {
                    outcomes.push((result.call_id, result.output.get().to_owned()))
                }
                _ => {}
            })
            .map_err(|error| format!("hold journal: {error}"))?;
        let [first, interrupted] = intents.as_slice() else {
            return Err(format!("the two holds left intents {intents:?}"));
        };
        let [(done, _), (id, result)] = outcomes.as_slice() else {
            return Err(format!("the two holds left {} results", outcomes.len()));
        };
        if first != done || interrupted != id || first == interrupted {
            return Err(format!(
                "hold intents {intents:?} ended with results for {done} and {id}"
            ));
        }
        let unknown = ["outcome unknown", "outcome is unknown"]
            .into_iter()
            .find(|text| result.contains(text));
        let Some(unknown) = unknown else {
            return Err(format!(
                "the interrupted hold {id} did not record an unknown outcome"
            ));
        };
        if !wire
            .bodies
            .read(|bodies| bodies.iter().any(|(body, _)| body.contains(unknown)))
        {
            return Err(format!(
                "the model never saw the unknown outcome of hold {id}"
            ));
        }
        Ok(())
    }
}
