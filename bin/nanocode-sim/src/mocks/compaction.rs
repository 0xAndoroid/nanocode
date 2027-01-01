use std::{future::Future, time::Duration};

use nanocode::{
    AgentEvents, Turn,
    compaction::{CompactionOutcome, CompactionReceipt},
};
use nanocode_agent_core::events::{AgentEvent, AgentEventKind};
use serde_json::Value;

pub const SUMMARY_INPUT: u64 = 1_000;
pub const OUTPUT: u64 = 7;
pub const POLL: Duration = Duration::from_millis(5);

pub fn failed<E: std::fmt::Display>(what: &str) -> impl Fn(E) -> String + '_ {
    move |error| format!("{what}: {error}")
}

pub async fn until(done: impl Fn() -> bool) {
    while !done() {
        nanocode_platform::sleep(POLL).await;
    }
}

pub async fn both<A, B>(left: impl Future<Output = A>, right: impl Future<Output = B>) -> (A, B) {
    use nanocode_sync::future::{Either, select};
    let (left, right) = (std::pin::pin!(left), std::pin::pin!(right));
    match select(left, right).await {
        Either::Left((left, right)) => (left, right.await),
        Either::Right((right, left)) => (left.await, right),
    }
}

pub fn status(receipt: &CompactionReceipt) -> String {
    match &receipt.outcome {
        CompactionOutcome::Failed(failure) => format!("{} ({failure})", receipt.status()),
        _ => receipt.status().to_owned(),
    }
}

pub fn installed(receipt: &CompactionReceipt) -> Result<u64, String> {
    receipt
        .installed()
        .map(|installed| installed.tail.items)
        .ok_or_else(|| format!("the ticket ended {}, not installed", status(receipt)))
}

pub fn spent(receipt: &CompactionReceipt, calls: u64, exact: bool) -> Result<(), String> {
    let usage = receipt.usage.reported();
    let reported = (
        usage.input_tokens(),
        usage.output_tokens(),
        receipt.usage.is_exact(),
    );
    let expected = (calls * SUMMARY_INPUT, calls * OUTPUT, exact);
    if reported == expected {
        Ok(())
    } else {
        Err(format!(
            "the receipt reports (input, output, exact) {reported:?}, not {expected:?}"
        ))
    }
}

pub async fn ended(turn: Turn) -> Result<(Vec<AgentEvent>, u64), String> {
    let mut turn = turn;
    let mut events = Vec::new();
    while let Some(event) = nanocode_sync::StreamExt::next(&mut turn).await {
        events.push(event);
    }
    let result = turn.await.map_err(failed("turn"))?;
    let input = result
        .usage
        .as_ref()
        .map_or(0, nanocode::TurnUsage::input_tokens);
    Ok((events, input))
}

pub fn count(events: &[AgentEvent], kind: AgentEventKind) -> usize {
    events.iter().filter(|event| event.kind == kind).count()
}

pub fn settled(stream: &mut AgentEvents) -> (usize, Vec<String>) {
    let events: Vec<AgentEvent> = std::iter::from_fn(|| stream.try_recv()).collect();
    let statuses = events
        .iter()
        .filter(|event| event.kind == AgentEventKind::CompactionSettled)
        .filter_map(|event| {
            serde_json::from_str::<Value>(event.payload.get()).ok()?["status"]
                .as_str()
                .map(str::to_owned)
        })
        .collect();
    (count(&events, AgentEventKind::CompactionStarted), statuses)
}
