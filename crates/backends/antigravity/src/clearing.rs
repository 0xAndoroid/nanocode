use std::borrow::Cow;
use std::sync::Arc;

use nanocode_backend_antigravity_client::Content;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub(crate) const CLEARED: &str = "[Old tool result content cleared]";
const DEFAULT_KEEP: u32 = 12;
const MIN_AUTO_KEEP: u32 = 6;
const DEFAULT_AT_LEAST_TOKENS: u64 = 80_000;
const AUTO_TOKENS_PER_KEPT: u64 = 20_000;
const AUTO_LIMIT_DIVISOR: u64 = 4;
const AUTO_TRIGGER_NUMERATOR: u64 = 3;
const AUTO_TRIGGER_DENOMINATOR: u64 = 4;
const MIN_CLEARABLE_CHARS: u64 = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ClearingPolicy {
    #[default]
    Auto,
    Always {
        keep: u32,
        at_least_tokens: u64,
    },
    Above {
        trigger_tokens: u64,
        keep: u32,
        at_least_tokens: u64,
    },
    Disabled,
}

impl ClearingPolicy {
    pub(crate) const fn legacy(pair: Option<(u32, u64)>) -> Self {
        match pair {
            Some((keep, at_least_tokens)) => Self::Always {
                keep,
                at_least_tokens,
            },
            None => Self::Auto,
        }
    }

    pub(crate) const fn legacy_pair(self) -> Option<(u32, u64)> {
        match self {
            Self::Always {
                keep,
                at_least_tokens,
            } => Some((keep, at_least_tokens)),
            Self::Auto | Self::Above { .. } | Self::Disabled => None,
        }
    }

    pub(crate) fn auto_thresholds(compaction_limit: u64) -> (u64, u32, u64) {
        let trigger_tokens = compaction_limit
            .saturating_mul(AUTO_TRIGGER_NUMERATOR)
            / AUTO_TRIGGER_DENOMINATOR;
        let keep = u32::try_from(compaction_limit / AUTO_TOKENS_PER_KEPT)
            .unwrap_or(DEFAULT_KEEP)
            .clamp(MIN_AUTO_KEEP, DEFAULT_KEEP);
        let at_least_tokens = (compaction_limit / AUTO_LIMIT_DIVISOR)
            .clamp(1, DEFAULT_AT_LEAST_TOKENS);
        (trigger_tokens, keep, at_least_tokens)
    }
}

pub(crate) struct ClearingAdvance {
    pub(crate) cleared_through: usize,
    pub(crate) freed_tokens: u64,
}

fn estimate_text_tokens(text: &str) -> u64 {
    let units = if text.is_ascii() {
        text.len()
    } else {
        text.encode_utf16().count()
    };
    let tokens = (units as u64).div_ceil(4);
    assert!(tokens <= units as u64);
    assert!(text.is_empty() == (tokens == 0));
    tokens
}

fn is_clearable_text(text: &str) -> bool {
    let chars = text.chars().count() as u64;
    assert!(chars <= text.len() as u64);
    assert!(text.is_empty() == (chars == 0));
    chars >= MIN_CLEARABLE_CHARS
}

fn response_tokens(value: &Value) -> Option<u64> {
    let tokens = match value {
        Value::String(text) => is_clearable_text(text).then(|| estimate_text_tokens(text)),
        Value::Object(map) => {
            let mut total = 0_u64;
            let mut found = false;
            for field in map.values() {
                if let Value::String(text) = field
                    && is_clearable_text(text)
                {
                    total = total.saturating_add(estimate_text_tokens(text));
                    found = true;
                }
            }
            found.then_some(total)
        }
        _ => None,
    };
    assert!(tokens.is_none_or(|count| count > 0));
    assert!(tokens.is_some() || !matches!(value, Value::String(text) if is_clearable_text(text)));
    tokens
}

fn clear_value(value: &Value) -> Value {
    let cleared = match value {
        Value::String(text) if is_clearable_text(text) => Value::String(CLEARED.to_owned()),
        Value::Object(map) => {
            let mut next = Map::with_capacity(map.len());
            for (key, field) in map {
                let replacement = match field {
                    Value::String(text) if is_clearable_text(text) => {
                        Value::String(CLEARED.to_owned())
                    }
                    other => other.clone(),
                };
                next.insert(key.clone(), replacement);
            }
            Value::Object(next)
        }
        other => other.clone(),
    };
    assert!(matches!(value, Value::Object(_)) == matches!(cleared, Value::Object(_)));
    assert!(response_tokens(&cleared).is_none());
    cleared
}

fn cleared_through(tokens: &[u64], keep: u32, at_least_tokens: u64) -> usize {
    assert!(at_least_tokens > 0);
    let keep = usize::try_from(keep).unwrap_or(usize::MAX);
    if tokens.len() <= keep {
        return 0;
    }
    let limit = tokens.len() - keep;
    let mut cleared = 0;
    let mut pending = 0_u64;
    for (index, &count) in tokens.iter().take(limit).enumerate() {
        pending = pending.saturating_add(count);
        if pending >= at_least_tokens {
            cleared = index + 1;
            pending = 0;
        }
    }
    assert!(cleared <= limit);
    cleared
}

fn response_media_tokens(parts: &[nanocode_backend_antigravity_client::Part]) -> u64 {
    parts
        .iter()
        .filter_map(|part| part.inline_data.as_ref())
        .map(|blob| {
            if blob.mime_type.starts_with("image/")
                || nanocode_durability::BlobUrl::is_blob_url(&blob.data)
                || !crate::sim::mutated(crate::sim::Mutation::ClearingMediaEstimateDiverges)
            {
                1024
            } else {
                (blob.data.len() as u64) / 4 + 256
            }
        })
        .fold(0u64, u64::saturating_add)
}

fn clearable_positions(contents: &[Content]) -> (Vec<(usize, usize)>, Vec<u64>) {
    let mut entries = Vec::new();
    let mut tokens = Vec::new();
    for (content_index, content) in contents.iter().enumerate() {
        for (part_index, part) in content.parts.iter().enumerate() {
            if let Some(response) = part.function_response.as_ref() {
                let text_tokens = response_tokens(&response.response).unwrap_or(0);
                let media_tokens = response_media_tokens(&response.parts);
                let total = text_tokens.saturating_add(media_tokens);
                if total > 0 {
                    entries.push((content_index, part_index));
                    tokens.push(total);
                }
            }
        }
    }
    assert!(entries.len() == tokens.len());
    assert!(entries.iter().all(|&(index, _)| index < contents.len()));
    (entries, tokens)
}

fn apply_clearing(contents: &[Content], entries: &[(usize, usize)]) -> Vec<Content> {
    assert!(!entries.is_empty());
    let mut out = contents.to_vec();
    for &(content_index, part_index) in entries {
        if let Some(content) = out.get_mut(content_index)
            && let Some(part) = content.parts_mut().get_mut(part_index)
            && let Some(response) = part.function_response.as_mut()
        {
            response.response = clear_value(&response.response);
            response.parts.clear();
        }
    }
    assert!(out.len() == contents.len());
    out
}

fn clear_borrowed(contents: &[Content], policy: Option<(u32, u64)>) -> Cow<'_, [Content]> {
    if crate::sim::mutated(crate::sim::Mutation::ClearingSkipped) {
        return Cow::Borrowed(contents);
    }
    let Some((keep, at_least_tokens)) = policy else {
        return Cow::Borrowed(contents);
    };
    if at_least_tokens == 0 {
        return Cow::Borrowed(contents);
    }
    let (entries, tokens) = clearable_positions(contents);
    let cleared = cleared_through(&tokens, keep, at_least_tokens);
    assert!(cleared <= entries.len());
    let Some(slice) = entries.get(..cleared) else {
        return Cow::Borrowed(contents);
    };
    if slice.is_empty() {
        return Cow::Borrowed(contents);
    }
    let out = apply_clearing(contents, slice);
    assert!(out.len() == contents.len());
    Cow::Owned(out)
}

pub(crate) fn clear_contents(
    contents: &Arc<Vec<Content>>,
    policy: Option<(u32, u64)>,
) -> Arc<Vec<Content>> {
    let result = match clear_borrowed(contents.as_slice(), policy) {
        Cow::Borrowed(_) => Arc::clone(contents),
        Cow::Owned(cleared) => Arc::new(cleared),
    };
    assert!(result.len() == contents.len());
    assert!(
        !crate::sim::mutated(crate::sim::Mutation::ClearingSkipped)
            || Arc::ptr_eq(&result, contents)
    );
    result
}

pub(crate) fn plan_watermark_advance(
    contents: &[Content],
    policy: ClearingPolicy,
    prompt_tokens: u64,
    compaction_limit: u64,
    current_cleared_through: usize,
) -> Option<ClearingAdvance> {
    if crate::sim::mutated(crate::sim::Mutation::ClearingSkipped) {
        return None;
    }
    let (trigger_tokens, keep, at_least_tokens) = match policy {
        ClearingPolicy::Auto => ClearingPolicy::auto_thresholds(compaction_limit),
        ClearingPolicy::Above {
            trigger_tokens,
            keep,
            at_least_tokens,
        } => (trigger_tokens, keep, at_least_tokens),
        ClearingPolicy::Always { .. } | ClearingPolicy::Disabled => return None,
    };
    if at_least_tokens == 0 {
        return None;
    }
    let trigger_hit = prompt_tokens >= trigger_tokens
        || crate::sim::mutated(crate::sim::Mutation::ClearingIgnoresTrigger);
    if !trigger_hit {
        return None;
    }
    let (entries, tokens) = clearable_positions(contents);
    let keep = usize::try_from(keep).unwrap_or(usize::MAX);
    if entries.len() <= keep {
        return None;
    }
    let limit = entries.len() - keep;
    let watermark = current_cleared_through.min(entries.len());
    if limit <= watermark {
        return None;
    }
    let total_clearable: u64 = tokens[watermark..limit]
        .iter()
        .copied()
        .fold(0_u64, u64::saturating_add);
    if total_clearable < at_least_tokens {
        return None;
    }
    if prompt_tokens >= compaction_limit
        && prompt_tokens.saturating_sub(total_clearable) >= compaction_limit
        && !crate::sim::mutated(crate::sim::Mutation::ClearingCompactionDoubleBust)
    {
        return None;
    }
    let target = if crate::sim::mutated(crate::sim::Mutation::ClearingPartialSweep) {
        let mut pending = 0_u64;
        let mut stop = watermark;
        for (offset, &count) in tokens[watermark..limit].iter().enumerate() {
            pending = pending.saturating_add(count);
            if pending >= at_least_tokens {
                stop = watermark + offset + 1;
                break;
            }
        }
        stop
    } else {
        limit
    };
    if target <= watermark {
        return None;
    }
    let freed_tokens: u64 = tokens[watermark..target]
        .iter()
        .copied()
        .fold(0_u64, u64::saturating_add);
    Some(ClearingAdvance {
        cleared_through: target,
        freed_tokens,
    })
}

pub(crate) fn apply_policy(
    contents: &Arc<Vec<Content>>,
    policy: ClearingPolicy,
    cleared_through: usize,
) -> Arc<Vec<Content>> {
    if crate::sim::mutated(crate::sim::Mutation::ClearingSkipped) {
        return Arc::clone(contents);
    }
    match policy {
        ClearingPolicy::Disabled => Arc::clone(contents),
        ClearingPolicy::Always {
            keep,
            at_least_tokens,
        } => clear_contents(contents, Some((keep, at_least_tokens))),
        ClearingPolicy::Auto | ClearingPolicy::Above { .. } => {
            if cleared_through == 0 || contents.is_empty() {
                return Arc::clone(contents);
            }
            let (entries, _) = clearable_positions(contents.as_slice());
            let count = cleared_through.min(entries.len());
            if count == 0 {
                return Arc::clone(contents);
            }
            Arc::new(apply_clearing(contents.as_slice(), &entries[..count]))
        }
    }
}
