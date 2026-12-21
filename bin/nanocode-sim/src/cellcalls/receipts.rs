use std::sync::Arc;

use nanocode_code_mode::{
    Tool, ToolContext, ToolDefinition, ToolInput, ToolOutput, ToolOutputBody, ToolResult,
    contract::ToolCallFuture, embedded::CodeModeHost,
};
use nanocode_sync::Atom;
use nanocode_types_core::tools::ToolReceipt;
use serde_json::json;

use super::{block, cell_context};

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    Wait { deferred: bool },
    Bound(Option<String>, Option<String>),
    Dropped,
}

struct Receipt(Arc<Atom<Vec<Event>>>);

impl ToolReceipt for Receipt {
    fn carried_by(&self, call: Option<&str>) {
        self.0
            .update(|events| events.push(Event::Bound(call.map(str::to_owned), None)));
    }

    fn carried_by_in_turn(&self, call: &str, turn: Option<&str>) {
        self.0.update(|events| {
            events.push(Event::Bound(Some(call.to_owned()), turn.map(str::to_owned)));
        });
    }
}

impl Drop for Receipt {
    fn drop(&mut self) {
        self.0.update(|events| events.push(Event::Dropped));
    }
}

struct Wait(Arc<Atom<Vec<Event>>>, &'static str);

impl Tool for Wait {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::function(self.1, "wait", json!({"type": "object"}))
    }

    fn execute<'a, 'b, 'c>(
        &'a self,
        _input: ToolInput,
        context: ToolContext<'b>,
    ) -> ToolCallFuture<'c, ToolResult>
    where
        'a: 'c,
        'b: 'c,
        Self: 'c,
    {
        Box::pin(async move {
            self.0.update(|events| {
                events.push(Event::Wait {
                    deferred: context.deferred_output(),
                });
            });
            let output = ToolOutput::json(&json!({"agents": [{"status": "completed"}]}));
            Ok(output.with_receipt(Arc::new(Receipt(Arc::clone(&self.0)))))
        })
    }
}

pub(super) fn check(seed: u64, host: &impl CodeModeHost) -> Result<(), String> {
    let context =
        cell_context(&format!("cell-receipt-{seed}"), "cell").with_turn_id(Some("t1".into()));
    for (expr, text, success) in [
        ("not_defined", "NameError: not_defined", false),
        ("w['agents'][0]['status']", "completed", true),
    ] {
        let source = format!(
            "m = tools.mcp__stub__probe()\nw = tools.wait_agent(agent_ids=[1], timeout_ms=300000)\nprint({expr})"
        );
        let events = Arc::new(Atom::default());
        let mut counted = super::Counted(0);
        let execution = block(host.execute_with_local_tools(
            &source,
            context.as_context(),
            vec![
                Arc::new(Wait(Arc::clone(&events), "wait_agent")),
                Arc::new(Wait(
                    Arc::clone(&events),
                    nanocode_code_mode::MCP_DISPATCH_TOOL,
                )),
            ],
            Some(&mut counted),
        ))
        .map_err(|error| format!("cell_receipt: {error}"))?;
        let mut expected = vec![Event::Wait { deferred: true }; 2];
        for _ in 0..2 {
            if success {
                expected.push(Event::Bound(Some("cell".into()), Some("t1".into())));
            }
            expected.push(Event::Dropped);
        }
        let observed = events.get();
        if execution.success != success
            || execution.truncated
            || counted.0 != 2
            || !matches!(&execution.nested_calls[..], [call] if call.name == "wait_agent" && call.call_id == "cell/code-1")
            || !matches!(&execution.output, ToolOutputBody::Text(output) if output == text)
            || *observed != expected
        {
            return Err(format!(
                "cell_receipt: expected {text:?} with {expected:?}, got {execution:?} with {observed:?}"
            ));
        }
    }
    Ok(())
}
