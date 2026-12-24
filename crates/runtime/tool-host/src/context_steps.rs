use nanocode_home::ContextStepPolicy;
use serde::{Deserialize, Serialize};
use std::num::NonZeroU64;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextStepHeader {
    pub step: u8,
    pub line: String,
}

impl ContextStepHeader {
    pub fn prefixed(&self, text: &str) -> String {
        if text.is_empty() {
            self.line.clone()
        } else {
            format!("{}\n{text}", self.line)
        }
    }
}

pub const fn is_initial(step: &u8) -> bool {
    *step == 0
}

pub fn for_session(
    settings: &nanocode_home::SessionSettings,
    previous_step: u8,
    used: u64,
    window: u64,
) -> Option<ContextStepHeader> {
    let policy = settings.context_steps.as_ref()?;
    let previous_step = if crate::sim::mutated(crate::sim::Mutation::ContextStepRepeated) {
        0
    } else {
        previous_step
    };
    let window = policy
        .window
        .filter(|_| !crate::sim::mutated(crate::sim::Mutation::ContextStepWindowIgnored))
        .map_or(window, NonZeroU64::get);
    plan(policy, previous_step, used, window)
}

pub fn plan(
    policy: &ContextStepPolicy,
    previous_step: u8,
    used: u64,
    window: u64,
) -> Option<ContextStepHeader> {
    if used == 0 || window == 0 {
        return None;
    }
    let pct = u8::try_from((u128::from(used) * 100 / u128::from(window)).min(100)).ok()?;
    let step = policy
        .steps
        .iter()
        .copied()
        .filter(|&step| previous_step < step && step <= pct)
        .max()?;
    let mut line = format!(
        "[Context: {pct}% of window used ({} / {} tokens)",
        commas(used),
        commas(window)
    );
    if policy.hint_from_percent.is_some_and(|from| pct >= from)
        && let Some(hint) = policy.hint_text.as_deref().filter(|s| !s.trim().is_empty())
    {
        line.push_str(" — ");
        line.push_str(hint);
    }
    line.push(']');
    Some(ContextStepHeader { step, line })
}

fn commas(count: u64) -> String {
    let mut digits = count.to_string();
    let len = digits.len();
    for offset in (3..len).step_by(3) {
        digits.insert(len - offset, ',');
    }
    digits
}
