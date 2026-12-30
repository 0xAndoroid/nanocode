use crate::fold::FreehandFold;
use nanocode_agent_core::{
    ClaudeModel, ClaudeTokens, ExecutionPolicyDisposition, GeminiTokens, Model, NanocodeError,
    ServiceTier, UsdAmount, estimate_gemini_cost,
};
use nanocode_model_wire::types::{CacheRetention, PiUsage};
use nanocode_types::pricing::try_estimate_for_model;
use nanocode_types::responses::{InputTokenDetails, Usage};
use std::sync::Arc;

const NANO_USD_PER_CENT: u64 = 10_000_000;
const CENTS_PER_USD: u64 = 100;
const MS_PER_TENTH_MINUTE: u64 = 6_000;

pub trait Spend: Send + Sync {
    fn spent(&self) -> Option<UsdAmount>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpendCapReached {
    Exceeded {
        cap: UsdAmount,
        spent: UsdAmount,
        next_step: UsdAmount,
    },
    Unpriced {
        cap: UsdAmount,
        model: String,
    },
}

impl std::fmt::Display for SpendCapReached {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exceeded {
                cap,
                spent,
                next_step,
            } => write!(
                formatter,
                "spend cap reached: ${} of ${} is spent and the next step is estimated at ${}",
                spent.decimal(),
                cap.decimal(),
                next_step.decimal()
            ),
            Self::Unpriced { cap, model } => write!(
                formatter,
                "the ${} spend cap cannot be enforced: {model} has no list price and no payment \
                 events report its cost",
                cap.decimal()
            ),
        }
    }
}

impl std::error::Error for SpendCapReached {}

impl From<SpendCapReached> for NanocodeError {
    fn from(reached: SpendCapReached) -> Self {
        Self::ExecutionPolicy {
            layer: "spend cap",
            disposition: ExecutionPolicyDisposition::Fatal,
            source: Arc::new(reached),
        }
    }
}

pub(crate) fn admit(
    cap: Option<UsdAmount>,
    fold: &FreehandFold,
    model: &str,
) -> Result<(), SpendCapReached> {
    let Some(cap) = cap else {
        return Ok(());
    };
    if fold.unpriced {
        return Err(SpendCapReached::Unpriced {
            cap,
            model: model.to_owned(),
        });
    }
    let spent = UsdAmount::from_nano_usd(fold.spent_nano_usd);
    let next_step = UsdAmount::from_nano_usd(fold.last_step_nano_usd);
    let ignored = crate::sim::mutated(crate::sim::Mutation::SpendCapIgnored);
    let over = spent >= cap || spent.saturating_add(next_step) > cap;
    if over && !ignored {
        return Err(SpendCapReached::Exceeded {
            cap,
            spent,
            next_step,
        });
    }
    Ok(())
}

pub(crate) fn status_line(fold: &FreehandFold, window: Option<u64>, now_unix_ms: u64) -> String {
    let window = window.map_or_else(String::new, |window| format!(" / {}", grouped(window)));
    let cost = if fold.unpriced {
        String::new()
    } else {
        let cents = fold.spent_nano_usd.saturating_add(NANO_USD_PER_CENT / 2) / NANO_USD_PER_CENT;
        format!(" | ${}.{:02}", cents / CENTS_PER_USD, cents % CENTS_PER_USD)
    };
    let started = fold.started_unix_ms.unwrap_or(now_unix_ms);
    let tenths = now_unix_ms
        .saturating_sub(started)
        .saturating_add(MS_PER_TENTH_MINUTE / 2)
        / MS_PER_TENTH_MINUTE;
    format!(
        "[harness] turn {} | context {}{window} tokens | total in {} (cached {}) out {}{cost} | {}.{} min elapsed",
        fold.turn,
        grouped(fold.context_tokens),
        grouped(input_tokens(&fold.usage)),
        grouped(fold.usage.cached_input_tokens),
        grouped(fold.usage.output_tokens),
        tenths / 10,
        tenths % 10,
    )
}

pub(crate) const fn input_tokens(usage: &PiUsage) -> u64 {
    usage
        .input_tokens
        .saturating_add(usage.cached_input_tokens)
        .saturating_add(usage.cache_write_input_tokens)
}

fn grouped(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

#[must_use]
pub fn list_price(model: &str, usage: &PiUsage, retention: CacheRetention) -> Option<UsdAmount> {
    let name = model.rsplit('/').next().unwrap_or(model);
    if let Ok(claude) = name.replace('.', "-").parse::<ClaudeModel>() {
        let (short, long) = match retention {
            CacheRetention::Long => (0, usage.cache_write_input_tokens),
            CacheRetention::None | CacheRetention::Short => (usage.cache_write_input_tokens, 0),
        };
        let tokens = ClaudeTokens {
            input_tokens: usage.input_tokens,
            cache_read_input_tokens: usage.cached_input_tokens,
            cache_write_5m_input_tokens: short,
            cache_write_1h_input_tokens: long,
            output_tokens: usage.output_tokens,
        };
        return claude
            .estimate_cost(tokens, false)
            .map(|cost| cost.amount());
    }
    let gemini = GeminiTokens {
        input_tokens: input_tokens(usage),
        cached_input_tokens: usage.cached_input_tokens,
        output_tokens: usage.output_tokens,
    };
    if let Some(cost) = estimate_gemini_cost(name, gemini) {
        return Some(cost.amount());
    }
    let reported = Usage {
        input_tokens: input_tokens(usage),
        input_tokens_details: Some(InputTokenDetails {
            cached_tokens: usage.cached_input_tokens,
            cache_write_tokens: usage.cache_write_input_tokens,
        }),
        output_tokens: usage.output_tokens,
        ..Usage::default()
    };
    try_estimate_for_model(&reported, Model::known(name)?, ServiceTier::Standard)
        .map(|cost| cost.amount())
}
