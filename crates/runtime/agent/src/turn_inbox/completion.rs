use super::{AgentEvent, AgentEventKind, COMPLETION_REQUEST_PREFIX, Identifiers};
use crate::events::{AgentEventData, EventUsage, ModelEvent, RunEvent};
use nanocode_agent_core::{CostStatus, EstimatedUsdCost, ReportedTurnUsage, TurnUsage};

#[derive(Clone, Default)]
pub(super) struct Completion {
    tokens: EventUsage,
    runs: u64,
    cost: Option<EstimatedUsdCost>,
    status: CostStatus,
}

impl Completion {
    pub(super) fn observe(&mut self, event: &AgentEvent) {
        if !matches!(
            event.kind,
            AgentEventKind::ModelCallCompleted | AgentEventKind::RunCompleted
        ) || !serde_json::from_str::<Identifiers>(event.payload.get())
            .ok()
            .and_then(|ids| ids.turn_id)
            .is_some_and(|id| id.starts_with(COMPLETION_REQUEST_PREFIX))
        {
            return;
        }
        match event.data() {
            Ok(AgentEventData::Model(ModelEvent::CallCompleted(call))) => {
                let Some(usage) = call.usage else { return };
                let input = usage.input_tokens_details.unwrap_or_default();
                let output = usage.output_tokens_details.unwrap_or_default();
                let tokens = &mut self.tokens;
                tokens.input_tokens = tokens.input_tokens.saturating_add(usage.input_tokens);
                tokens.output_tokens = tokens.output_tokens.saturating_add(usage.output_tokens);
                tokens.total_tokens = tokens.total_tokens.saturating_add(usage.total_tokens);
                tokens.cached_input_tokens = tokens
                    .cached_input_tokens
                    .saturating_add(input.cached_tokens);
                tokens.cache_write_input_tokens = tokens
                    .cache_write_input_tokens
                    .saturating_add(input.cache_write_tokens);
                tokens.reasoning_output_tokens = tokens
                    .reasoning_output_tokens
                    .saturating_add(output.reasoning_tokens);
            }
            Ok(AgentEventData::Run(RunEvent::Completed(run))) => {
                if self.runs == 0 {
                    self.cost = run.estimated_cost;
                    self.status = run.cost_status;
                } else {
                    self.cost = combined_cost(self.cost.take(), run.estimated_cost);
                    self.status =
                        combined_status(self.status, run.cost_status, self.cost.is_some());
                }
                self.runs += 1;
            }
            _ => {}
        }
    }

    pub(super) fn total(&self, parent: &TurnUsage) -> TurnUsage {
        if self.runs == 0 || super::sim::mutated(super::sim::Mutation::CompletionUsageDropped) {
            return parent.clone();
        }
        let cost = combined_cost(parent.estimated_cost().cloned(), self.cost.clone());
        let tokens = &self.tokens;
        TurnUsage::from_reported(ReportedTurnUsage {
            input_tokens: parent.input_tokens().saturating_add(tokens.input_tokens),
            output_tokens: parent.output_tokens().saturating_add(tokens.output_tokens),
            total_tokens: parent.total_tokens().saturating_add(tokens.total_tokens),
            cached_input_tokens: parent
                .cached_input_tokens()
                .saturating_add(tokens.cached_input_tokens),
            cache_write_input_tokens: parent
                .cache_write_input_tokens()
                .saturating_add(tokens.cache_write_input_tokens),
            reasoning_output_tokens: parent
                .reasoning_output_tokens()
                .saturating_add(tokens.reasoning_output_tokens),
            cost_status: combined_status(parent.cost_status(), self.status, cost.is_some()),
            estimated_cost: cost,
        })
        .with_hedge_input_tokens(parent.hedge_input_tokens())
    }
}

fn combined_cost(
    a: Option<EstimatedUsdCost>,
    b: Option<EstimatedUsdCost>,
) -> Option<EstimatedUsdCost> {
    Some(a?.saturating_add(b?))
}

fn combined_status(a: CostStatus, b: CostStatus, priced: bool) -> CostStatus {
    if !priced {
        CostStatus::Unpriced
    } else if a == b {
        a
    } else {
        CostStatus::EstimatedFromUsage
    }
}
