pub use nanocode_types::pricing::*;

#[must_use]
pub fn estimate_response(
    usage: &crate::responses::Usage,
    model: Option<crate::Model>,
    tier: ServiceTier,
) -> Option<EstimatedUsdCost> {
    match model {
        Some(model) => try_estimate_for_model(usage, model, tier),
        None => usage.provider_cost().map(|cost| cost.as_cost(tier)),
    }
}
