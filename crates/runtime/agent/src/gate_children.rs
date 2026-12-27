use std::sync::Arc;

use crate::durability::{StoreError, StoreFuture};
use nanocode_gatelog::Block;
use nanocode_gates::{Decided, Extract, GateFacts, used};
use nanocode_subagents::facts::{Calls, Host, Probe, Use};
use serde_json::{Value, value::RawValue};

struct Extracted(Arc<GateFacts>);

impl Extracted {
    fn extract(&self, state: Option<&str>) -> Arc<dyn Extract> {
        if crate::gate_log::sim::mutated(crate::gate_log::sim::Mutation::ChildrenExtractDefault) {
            return self.0.extract();
        }
        match state {
            Some(state) => self.0.extract_for(state),
            None => self.0.extract(),
        }
    }

    fn uses_with(extract: &dyn Extract, response: &RawValue) -> Result<Vec<Use>, String> {
        let blocks = extract.blocks(response)?.blocks;
        (0..blocks.len())
            .filter_map(|at| {
                if matches!(blocks[at], Block::Native(_))
                    && crate::gate_log::sim::mutated(
                        crate::gate_log::sim::Mutation::UnlistedUsesDropped,
                    )
                {
                    return None;
                }
                let used = used(extract, &blocks, at)?;
                let input = match &blocks[at] {
                    Block::ToolUse { input, .. } => extract.arguments(input),
                    Block::Native(native) => extract.unlisted_arguments(native),
                    _ => return None,
                };
                Some(input.map(|input| Use {
                    id: used.id,
                    tool: used.tool,
                    input,
                }))
            })
            .collect()
    }
}

impl Calls for Extracted {
    fn uses(&self, response: &RawValue) -> Result<Vec<Use>, String> {
        Self::uses_with(&*self.extract(None), response)
    }

    fn uses_for(&self, state: &str, response: &RawValue) -> Result<Vec<Use>, String> {
        Self::uses_with(&*self.extract(Some(state)), response)
    }

    fn bytes(&self, output: &RawValue) -> Result<Vec<u8>, String> {
        let wire: Value = serde_json::from_str(output.get()).map_err(|error| error.to_string())?;
        let body = wire
            .get("output")
            .filter(|value| !value.is_null())
            .or_else(|| wire.get("content"))
            .unwrap_or(&Value::Null);
        match body {
            Value::String(text) => Ok(text.clone().into_bytes()),
            Value::Array(content) => Ok(content
                .iter()
                .filter_map(|item| item["text"].as_str())
                .collect::<String>()
                .into_bytes()),
            other => Err(format!("a tool output holds no text: {other}")),
        }
    }

    fn compaction(&self, decision: &RawValue) -> bool {
        self.extract(None).decided(decision) == Decided::Compaction
    }

    fn compaction_for(&self, state: &str, decision: &RawValue) -> bool {
        self.extract(Some(state)).decided(decision) == Decided::Compaction
    }
}

struct Tips(Arc<GateFacts>);

impl Probe for Tips {
    fn holds<'a>(&'a self, state: &'a str) -> StoreFuture<'a, Result<bool, StoreError>> {
        Box::pin(self.0.holds(state))
    }
}

#[must_use]
pub fn gate_children(facts: &Arc<GateFacts>) -> Host {
    Host {
        logs: Arc::clone(facts) as Arc<dyn crate::durability::facts::FactLogs>,
        calls: Arc::new(Extracted(Arc::clone(facts))),
        probe: Some(Arc::new(Tips(Arc::clone(facts)))),
    }
}
