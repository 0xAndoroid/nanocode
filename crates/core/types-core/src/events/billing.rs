use super::{AgentEvent, AgentEventKind};
use crate::pricing::{CostStatus, ServiceTier};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ModelCallBilling {
    pub service_tier: ServiceTier,
    #[serde(flatten)]
    pub cost: ModelCallCost,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(
    try_from = "CostFields",
    tag = "cost_status",
    content = "cost_nano_usd",
    rename_all = "snake_case"
)]
#[non_exhaustive]
pub enum ModelCallCost {
    EstimatedFromUsage(u64),
    ReportedByProvider(u64),
    Unpriced,
    UsageNotReported,
    Other,
}

#[derive(Deserialize)]
struct CostFields {
    cost_status: CostStatus,
    cost_nano_usd: Option<u64>,
}

impl TryFrom<CostFields> for ModelCallCost {
    type Error = &'static str;

    fn try_from(fields: CostFields) -> Result<Self, Self::Error> {
        match (fields.cost_status, fields.cost_nano_usd) {
            (CostStatus::EstimatedFromUsage, Some(amount)) => Ok(Self::EstimatedFromUsage(amount)),
            (CostStatus::ReportedByProvider, Some(amount)) => Ok(Self::ReportedByProvider(amount)),
            (CostStatus::Unpriced, None) => Ok(Self::Unpriced),
            (CostStatus::UsageNotReported, None) => Ok(Self::UsageNotReported),
            (CostStatus::Other, _) => {
                if crate::sim::mutated(crate::sim::Mutation::UnknownCostStatusRefused) {
                    return Err("unknown cost status");
                }
                Ok(Self::Other)
            }
            (CostStatus::EstimatedFromUsage | CostStatus::ReportedByProvider, None) => {
                Err("a priced call has no cost_nano_usd")
            }
            (CostStatus::Unpriced | CostStatus::UsageNotReported, Some(_)) => {
                Err("a call without a price has a cost_nano_usd")
            }
        }
    }
}

impl ModelCallCost {
    #[must_use]
    pub const fn status(self) -> CostStatus {
        match self {
            Self::EstimatedFromUsage(_) => CostStatus::EstimatedFromUsage,
            Self::ReportedByProvider(_) => CostStatus::ReportedByProvider,
            Self::Unpriced => CostStatus::Unpriced,
            Self::UsageNotReported => CostStatus::UsageNotReported,
            Self::Other => CostStatus::Other,
        }
    }

    #[must_use]
    pub const fn nano_usd(self) -> Option<u64> {
        match self {
            Self::EstimatedFromUsage(amount) | Self::ReportedByProvider(amount) => Some(amount),
            Self::Unpriced | Self::UsageNotReported | Self::Other => None,
        }
    }
}

impl AgentEvent {
    pub fn model_call_billing(&self) -> Result<Option<ModelCallBilling>, serde_json::Error> {
        #[derive(Deserialize)]
        struct Payload {
            billing: Option<ModelCallBilling>,
        }
        if self.kind != AgentEventKind::ModelCallCompleted {
            return Ok(None);
        }
        self.decode_payload::<Payload>().map(|value| value.billing)
    }
}
